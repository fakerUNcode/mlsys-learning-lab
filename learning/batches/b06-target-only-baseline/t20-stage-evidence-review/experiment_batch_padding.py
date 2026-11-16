#!/usr/bin/env python
"""T20/T18 缺口补验：batch>1、左 padding 与离线多请求吞吐。

职责与全局位置：
    T18 runner 的设计范围是 B=1 无 padding（attention_mask=None 的正确性
    依赖这一前提），验收时"batch>1 / 左 padding"列为未覆盖。本脚本不改
    runner 一行代码，而是用同一个冻结模型直接驱动批量前向，回答三个问题：
      ① 批量正确吗：B=2 两条**相同** prompt（无 padding 干扰）逐行生成流
         是否与 B=1 参照一致——先把"批量化本身"的数值影响隔出来。
      ② 左 padding 正确吗：B=2 两条**不同长度** prompt，短的一条左侧补
         pad token，靠 attention_mask 屏蔽、position_ids 按"真实 token 数"
         编号；逐行生成流与各自"无 padding 单跑"参照比对。
      ③ 批量划算吗：B∈{1,2,4} 同长 prompt 的 decode 步时与聚合吞吐
         （B×步数/时间）——这是"多请求并发"的离线口径数据：一个批次一次
         前同时服务 B 条请求。在线服务（排队/调度/流式）仍属 S04+，不在本实验。

为什么位置编号是关键：无 padding 时"新 token 的位置 = 缓存长度"；左 padding
后缓存里混着 pad 槽位，位置必须改成"该行真实 token 数"，否则 RoPE 与因果
注意力都会错位——这正是 T18 教学里"position = cache.get_seq_length()"契约
在批量场景失效的地方，也是本实验要演示的机制。

输入：--output 必填（已存在则拒绝）。
GPU：需要 CUDA；加载 Qwen3-4B。bf16 数值下批量 GEMM 与单条 GEMM 的归约
顺序可能不同，逐位相等不必然成立——判据用"token 流一致 + 概率差 < 0.05"
（与 T18 真实模型检查同一容差量级），逐位差异数值如实记录。
用法（仓库根目录）：
    .venv/bin/python learning/batches/b06-target-only-baseline/t20-stage-evidence-review/experiment_batch_padding.py \
      --output reports/stage-02/2026-10-21-t20/t18_batch.json
并发要求：独占 GPU。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import statistics
import subprocess
import sys
from pathlib import Path

import torch
from transformers.cache_utils import DynamicCache

HERE = Path(__file__).resolve().parent
T18_DIR = (HERE / ".." / "t18-real-forward-cache-sampling").resolve()
sys.path.insert(0, str(T18_DIR))

import sampling_contract as sc  # noqa: E402
import target_runner as tr      # noqa: E402

MANIFEST_PATH = (HERE / ".." / "t17-model-selection" / "frozen_manifest.json").resolve()
Q_LONG = "请用一句话解释什么是 KV 缓存，并说明它省掉的是哪部分计算。"
Q_SHORT = "什么是因果掩码？"
STEPS_CORRECT = 8
STEPS_TIMING = 16
PROB_TOL = 0.05
CHECKS: list[dict] = []


def record(name: str, passed: bool, details: dict) -> None:
    CHECKS.append({"name": name, "passed": bool(passed), "details": details})
    print(f"  [{'PASS' if passed else 'FAIL'}] {name}")


def encode(runner: tr.TargetRunner, text: str) -> torch.Tensor:
    """聊天模板编码（enable_thinking=False，与 T18/T19 冻结口径一致）。"""
    return runner.apply_chat_template(text)


def greedy_argmax_row(logits_row: torch.Tensor) -> int:
    """单行 [V] logits 的 greedy 选择（与 sc.select_next_token greedy 分支同规则）。"""
    return int(torch.argmax(logits_row, dim=-1).item())


def single_reference(runner: tr.TargetRunner, ids1: torch.Tensor, steps: int) -> dict:
    """B=1 无 padding 参照：直接用 T18 runner 的 prefill/decode_step 原语。

    返回逐步 token 流与每步概率（softmax of raw logits，greedy 口径），
    作为批量路径的对照物——参照走的是已验收代码，不是本脚本新写的循环。
    """
    logits_full, cache, _ = runner.prefill(ids1)
    raw = logits_full[0, -1].clone()
    del logits_full
    tokens, probs_trace = [], []
    for _ in range(steps):
        probs = torch.softmax(raw, dim=-1)
        token = int(torch.argmax(raw, dim=-1).item())
        tokens.append(token)
        probs_trace.append(probs)
        raw, _ = runner.decode_step(cache, token)
    return {"tokens": tokens, "final_probs": probs_trace[-1], "all_probs": probs_trace}


def batched_generate(model, ids: torch.Tensor, mask: torch.Tensor, pad_count: torch.Tensor,
                     steps: int, device) -> dict:
    """批量 greedy 生成：左 padding 由调用方构造好的 ids/mask/pad_count 决定。

    ids [B,T] 已含左侧 pad；mask [B,T] 1=真实 token；pad_count[b] = 左侧 pad 数。
    每步：位置 id = 该行真实 token 数（T - pad + k），mask 右侧追加全 1。
    返回逐行 token 流与最后一步概率。
    """
    B, T = ids.shape
    cache = DynamicCache(config=model.config)
    # 初始位置：mask 的前缀和 - 1，再夹到 >=0——pad 槽位得到 0 但被 mask 屏蔽，
    # 真实 token 得到 0..n-1。这就是"位置跟真实 token 走，不跟缓存槽位走"。
    pos = (mask.cumsum(dim=-1) - 1).clamp(min=0)
    with torch.inference_mode():
        out = model(input_ids=ids, attention_mask=mask, position_ids=pos,
                    past_key_values=cache, use_cache=True)
    logits = out.logits.to(torch.float32)  # [B,T,V]
    rows_raw = logits[:, -1, :].clone()    # 只留末位，整段 [B,T,V] 随后可释放
    del logits, out
    tokens = [[None] * B for _ in range(steps)]
    probs_last = None
    cur_mask = mask
    for k in range(steps):
        probs = torch.softmax(rows_raw, dim=-1)          # [B,V]
        chosen = torch.argmax(rows_raw, dim=-1)          # [B]
        for b in range(B):
            tokens[k][b] = int(chosen[b].item())
        if k == steps - 1:
            probs_last = probs
            break
        cur_mask = torch.cat([cur_mask, torch.ones(B, 1, dtype=cur_mask.dtype, device=device)], dim=1)
        pos = (T - pad_count + k).unsqueeze(1)           # 该行第 k 个新 token 的真实位置
        with torch.inference_mode():
            out = model(input_ids=chosen.unsqueeze(1), attention_mask=cur_mask,
                        position_ids=pos, past_key_values=cache, use_cache=True)
        rows_raw = out.logits.to(torch.float32)[:, -1, :]
        del out
    streams = [[tokens[k][b] for k in range(steps)] for b in range(B)]
    return {"streams": streams, "final_probs": probs_last, "cache_len": cache.get_seq_length()}


def kv_bytes(cache) -> int:
    total = 0
    for layer in cache.layers:
        if layer.keys is not None:
            total += layer.keys.nbytes + layer.values.nbytes
    return total


def compare(name: str, batch_stream, ref_stream, batch_probs, ref_probs, tol=PROB_TOL):
    """一条行的对照：token 流是否一致 + 概率最大差。"""
    same = list(batch_stream) == list(ref_stream)
    diff = float((batch_probs - ref_probs).abs().max().item())
    record(name, same and diff <= tol,
           {"stream_match": same, "max_prob_diff": round(diff, 6), "tol": tol,
            "batch_head": list(batch_stream)[:6], "ref_head": list(ref_stream)[:6]})
    return same, diff


def time_batch(model, ids1: torch.Tensor, B: int, steps: int, device) -> dict:
    """B 条相同 prompt 的批量计时：CUDA event 窗口（与 T19 同款口径）。

    k=0 窗口是 prefill（整段 prompt 前向），k>=1 窗口是单步 decode。稳态
    decode 的 p50 只在 k>=1 上取——把 prefill 混进来会抬高"每步"口径。
    选择（argmax）留在 GPU 上排队、不落窗口，与 T19 的 gap 设计一致。
    """
    ids = ids1.repeat(B, 1)
    T = ids.shape[1]
    ones_T = torch.ones_like(ids)
    # 预热：先跑一个 2 步短批，消除首遇 [B,*] shape 的 cuBLAS 启发式开销
    batched_generate(model, ids, ones_T, torch.zeros(B, dtype=torch.long, device=device),
                     steps=2, device=device)
    ev = lambda: torch.cuda.Event(enable_timing=True)  # noqa: E731

    cache = DynamicCache(config=model.config)
    marks = []
    chosen = None
    torch.cuda.synchronize(device)
    for k in range(steps):
        s0, s1 = ev(), ev()
        s0.record()
        with torch.inference_mode():
            if k == 0:  # prefill 窗口
                out = model(input_ids=ids, attention_mask=ones_T,
                            position_ids=torch.arange(T, device=device).unsqueeze(0).expand(B, -1),
                            past_key_values=cache, use_cache=True)
            else:       # decode 窗口：输入是上一步 argmax 选出的 token
                out = model(input_ids=chosen.unsqueeze(1),
                            attention_mask=torch.ones(B, T + k, dtype=torch.long, device=device),
                            position_ids=torch.full((B, 1), T + k - 1, dtype=torch.long, device=device),
                            past_key_values=cache, use_cache=True)
            rows = out.logits.to(torch.float32)[:, -1, :]
            del out
        s1.record()
        marks.append((s0, s1))
        chosen = torch.argmax(rows, dim=-1)  # 不 .item()：避免窗口外的强制同步
    torch.cuda.synchronize(device)
    prefill_ms = marks[0][0].elapsed_time(marks[0][1])
    step_ms = [a.elapsed_time(b) for a, b in marks[1:]]
    med = statistics.median(step_ms)
    return {"B": B, "steps": steps, "prefill_ms": round(prefill_ms, 3),
            "decode_step_ms_p50": round(med, 3),
            "aggregate_tok_s": round(B * 1000.0 / med, 2),
            "step_ms_head": [round(x, 2) for x in step_ms[:6]]}


def main() -> int:
    parser = argparse.ArgumentParser(description="T18 batch/left-padding 补验与离线多请求吞吐")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out_path = Path(args.output)
    if out_path.exists():
        print(f"错误：输出已存在：{out_path}", file=sys.stderr)
        return 2

    runner = tr.TargetRunner.from_manifest(MANIFEST_PATH, device="cuda")
    device = runner.device
    model = runner.model
    pad_id = runner.manifest["tokenizer"]["pad_token_id"]

    ids_long = encode(runner, Q_LONG)     # [1,Tl]
    ids_short = encode(runner, Q_SHORT)   # [1,Ts], Ts < Tl
    Tl, Ts = int(ids_long.shape[1]), int(ids_short.shape[1])
    print(f"prompt 长度：长 {Tl} / 短 {Ts}；pad id {pad_id}")

    ref_long = single_reference(runner, ids_long, STEPS_CORRECT)
    ref_short = single_reference(runner, ids_short, STEPS_CORRECT)

    # ---- ① 批量 + 相同 prompt（无 padding） ----
    print("\n=== ① B=2 相同 prompt（无 padding）===")
    ids_same = ids_long.repeat(2, 1)
    mask_same = torch.ones_like(ids_same)
    pad0 = torch.zeros(2, dtype=torch.long, device=device)
    same_out = batched_generate(model, ids_same, mask_same, pad0, STEPS_CORRECT, device)
    compare("C1 相同 prompt 批量：行0 流==单跑参照", same_out["streams"][0], ref_long["tokens"],
            same_out["final_probs"][0], ref_long["final_probs"])
    compare("C2 相同 prompt 批量：行1 流==单跑参照", same_out["streams"][1], ref_long["tokens"],
            same_out["final_probs"][1], ref_long["final_probs"])

    # ---- ② 批量 + 左 padding（不同长度） ----
    print("\n=== ② B=2 左 padding（长+短）===")
    pad_len = Tl - Ts
    pads = torch.full((1, pad_len), pad_id, dtype=torch.long, device=device)
    ids_mix = torch.cat([torch.cat([pads, ids_short], dim=1), ids_long], dim=0)  # [2,Tl]
    mask_mix = torch.ones(2, Tl, dtype=torch.long, device=device)
    mask_mix[0, :pad_len] = 0
    pad_count = torch.tensor([pad_len, 0], dtype=torch.long, device=device)
    mix_out = batched_generate(model, ids_mix, mask_mix, pad_count, STEPS_CORRECT, device)
    compare("C3 左 padding 批量：短序列行（含 pad）流==其无 pad 单跑", mix_out["streams"][0],
            ref_short["tokens"], mix_out["final_probs"][0], ref_short["final_probs"])
    compare("C4 左 padding 批量：长序列行（无 pad）流==单跑", mix_out["streams"][1],
            ref_long["tokens"], mix_out["final_probs"][1], ref_long["final_probs"])

    # KV 记账：批量缓存对 B 行统一增长；字节数 = 单行公式 × B 行 × token 数。
    # batched_generate 不回传 cache（避免返回值膨胀），这里用同一形状重放一遍
    # 前向拿 cache 对象——KV 形状只取决于 token 数，与具体 token 值无关。
    per_token_row = 2 * model.config.num_hidden_layers * model.config.num_key_value_heads \
        * model.config.head_dim * 2
    cache_check = DynamicCache(config=model.config)
    pos0 = (mask_mix.cumsum(dim=-1) - 1).clamp(min=0)
    with torch.inference_mode():
        model(input_ids=ids_mix, attention_mask=mask_mix, position_ids=pos0,
              past_key_values=cache_check, use_cache=True)
        for k in range(STEPS_CORRECT - 1):
            mk = torch.cat([mask_mix, torch.ones(2, k + 1, dtype=torch.long, device=device)], dim=1)
            posk = (torch.tensor([Tl - pad_len, Tl], device=device) + k).unsqueeze(1)
            out = model(input_ids=torch.full((2, 1), 0, dtype=torch.long, device=device),
                        attention_mask=mk, position_ids=posk,
                        past_key_values=cache_check, use_cache=True)
            del out
    actual_kv = kv_bytes(cache_check)
    formula_kv = per_token_row * 2 * (Tl + STEPS_CORRECT - 1)
    record("C5 批量 KV 字节 == 公式（2 行 × 38 token）", actual_kv == formula_kv,
           {"actual": actual_kv, "formula": formula_kv,
            "per_token_per_row_bytes": per_token_row, "cache_len": cache_check.get_seq_length()})
    del cache_check

    # ---- ③ 吞吐：B ∈ {1,2,4}（相同 prompt，无 padding） ----
    print("\n=== ③ 离线多请求吞吐（相同 prompt 批）===")
    timing = [time_batch(model, ids_long, B, STEPS_TIMING, device) for B in (1, 2, 4)]
    for t in timing:
        print(f"  B={t['B']}: decode p50 {t['decode_step_ms_p50']} ms → 聚合 {t['aggregate_tok_s']} tok/s")

    env_snapshot = tr.manifest_snapshot(runner.manifest, runner)
    runner.release()

    result = {
        "task": "T20/T18-batch", "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE.parents[3],
                                   capture_output=True, text=True).stdout.strip(),
        "environment": env_snapshot,
        "prompts": {"long": {"text": Q_LONG, "tokens": Tl}, "short": {"text": Q_SHORT, "tokens": Ts},
                    "pad_len": pad_len, "pad_id": pad_id},
        "tolerance": {"prob_max_abs": PROB_TOL},
        "checks": CHECKS, "all_passed": all(c["passed"] for c in CHECKS),
        "timing_offline_batch": timing,
        "note_online_scope": "在线多请求（排队/调度/流式/前缀缓存）属 S04+ 服务任务，本数据仅为单进程离线批口径",
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n结果已写入 {out_path}")
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
