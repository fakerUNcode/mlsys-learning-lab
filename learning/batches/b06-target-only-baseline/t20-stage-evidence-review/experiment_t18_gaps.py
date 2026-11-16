#!/usr/bin/env python
"""T20/T18 缺口补验：thinking 模式行为 + 同 seed 跨实现采样序列对照。

职责与全局位置：
    T18 验收时明确留下两个"未覆盖"：① enable_thinking=True 的输出行为与
    EOS 时机未测（T18/T19 全部实验都显式关闭了 thinking）；② 我们的采样循环
    与安装版 transformers 的 generate(do_sample=True) 只证明了"变换逐元素
    相等"（结构性等价），同 seed 的**序列**是否逐位一致当时写的是"不承诺"。
    本脚本在冻结模型上把这两件事补上：
      实验 A（thinking）：同一问题分别用 enable_thinking=False/True 编码，
      greedy 生成 64 token，对比 prompt 差异、输出里 </think> 的位置、
      分段与停止原因——回答"开启后输出流程到底变成什么样"。
      实验 B（同 seed 序列对照）：我们的 generate（专用 torch.Generator 种子 S）
      vs model.generate(do_sample=True)（种子 S 播进全局 CUDA 随机流），同温度
      /top-k/top-p，比较每个 seed 的输出序列是否逐位相同。若相同，说明两套
      实现在"同 seed 同设备同版本"下 RNG 消费流一致，可把"不承诺"收窄为
      "本机本版本逐位一致"；若不同，记录首次分歧步，结论维持"结构性等价"。

输入：--output 必填（已存在则拒绝，沿用输出保护约定）。
GPU：需要 CUDA；加载 Qwen3-4B（约 7.5 GiB 权重）。
用法（仓库根目录）：
    .venv/bin/python learning/batches/b06-target-only-baseline/t20-stage-evidence-review/experiment_t18_gaps.py \
      --output reports/stage-02/2026-10-21-t20/t18_gaps.json
并发要求：独占 GPU；与其他 GPU 实验串行运行。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import subprocess
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
T18_DIR = (HERE / ".." / "t18-real-forward-cache-sampling").resolve()
sys.path.insert(0, str(T18_DIR))

import sampling_contract as sc  # noqa: E402
import target_runner as tr      # noqa: E402

MANIFEST_PATH = (HERE / ".." / "t17-model-selection" / "frozen_manifest.json").resolve()
QUESTION = "用一句话解释什么是 KV 缓存。"
SEEDS = (20261021, 7, 12345)
SAMPLE_TOKENS = 16
THINKING_TOKENS = 512
CHECKS: list[dict] = []


def record(name: str, passed: bool, details: dict) -> None:
    CHECKS.append({"name": name, "passed": bool(passed), "details": details})
    print(f"  [{'PASS' if passed else 'FAIL'}] {name}")


def gpu_snapshot() -> dict:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version,clocks.sm,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout.strip()
        d, sm, t, p = [x.strip() for x in out.split(",")]
        return {"driver_version": d, "sm_clock_mhz": int(sm), "temperature_c": int(t), "power_w": float(p)}
    except Exception as exc:
        return {"error": repr(exc)}


def encode_with_thinking(runner: tr.TargetRunner, text: str, enable_thinking: bool) -> torch.Tensor:
    """按指定 thinking 开关编码聊天 prompt（T18 runner 方法的对照版）。

    T18 的 apply_chat_template 硬编码 enable_thinking=False（契约：不把输入
    模式变化混进生成对照）；本实验要测的恰恰是开启后的差异，因此这里单独
    实现，不动 runner 一行代码。
    """
    prompt = runner.tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        add_generation_prompt=True, enable_thinking=enable_thinking,
        tokenize=True, return_tensors="pt",
    )
    if not torch.is_tensor(prompt):  # 5.20.1 返回 BatchEncoding
        prompt = prompt.input_ids
    return prompt.to(runner.device)


def experiment_thinking(runner: tr.TargetRunner) -> dict:
    """实验 A：thinking 开/关的 prompt 与输出行为对照（greedy）。"""
    print("\n=== 实验 A：thinking 模式 ===")
    cfg = sc.sampling_config_from_manifest(runner.manifest, mode=sc.MODE_GREEDY,
                                           max_new_tokens=THINKING_TOKENS)
    ids_off = encode_with_thinking(runner, QUESTION, enable_thinking=False)
    ids_on = encode_with_thinking(runner, QUESTION, enable_thinking=True)
    close_think_id = runner.tokenizer.convert_tokens_to_ids("</think>")

    res_off = runner.generate(ids_off, cfg)
    res_on = runner.generate(ids_on, cfg)

    out_on = res_on.output_ids
    has_close = close_think_id in out_on
    seg = "、".join(str(x) for x in out_on[:3])
    record("A1 thinking 改变 prompt（两份模板编码不同）", ids_off.shape != ids_on.shape
           or not torch.equal(ids_off, ids_on),
           {"prompt_tokens_off": int(ids_off.shape[1]), "prompt_tokens_on": int(ids_on.shape[1]),
            "close_think_token_id": close_think_id})
    record(f"A2 开启后输出包含 </think>（{THINKING_TOKENS} token 预算内出现思维段边界）", has_close,
           {"position_of_close_think": out_on.index(close_think_id) if has_close else None,
            "stop_reason": res_on.stop_reason, "output_tokens": len(out_on),
            "head3_tokens": seg})
    record("A3 关闭时输出不含 </think>（空 think 块已由模板写进 prompt）",
           close_think_id not in res_off.output_ids,
           {"stop_reason_off": res_off.stop_reason, "output_tokens_off": len(res_off.output_ids)})

    text_on = runner.tokenizer.decode(out_on, skip_special_tokens=False)
    think_part, answer_part = (text_on.split("</think>", 1) + [""])[:2] if has_close else ("", text_on)
    return {
        "prompt_tokens": {"off": int(ids_off.shape[1]), "on": int(ids_on.shape[1])},
        "off": {"output_tokens": len(res_off.output_ids), "stop_reason": res_off.stop_reason,
                "text": runner.tokenizer.decode(res_off.output_ids, skip_special_tokens=True)},
        "on": {"output_tokens": len(out_on), "stop_reason": res_on.stop_reason,
               "has_close_think": has_close,
               "think_segment_chars": len(think_part.strip()),
               "answer_preview": answer_part.strip()[:80],
               "text_full": text_on[:600]},
    }


def experiment_sampling_match(runner: tr.TargetRunner) -> dict:
    """实验 B：同 seed 下我们的采样循环 vs HF generate(do_sample=True)。"""
    print("\n=== 实验 B：同 seed 跨实现采样序列 ===")
    per_seed = []
    all_match = True
    for seed in SEEDS:
        cfg = sc.sampling_config_from_manifest(runner.manifest, mode=sc.MODE_SAMPLING,
                                               max_new_tokens=SAMPLE_TOKENS, seed=seed)
        ours = runner.generate(encode_with_thinking(runner, QUESTION, False), cfg)
        ours_twice = runner.generate(encode_with_thinking(runner, QUESTION, False), cfg)

        ids = encode_with_thinking(runner, QUESTION, False)
        torch.cuda.manual_seed(seed)  # HF 采样消费全局 CUDA 随机流；播同一 seed
        with torch.inference_mode():
            hf_out = runner.model.generate(
                input_ids=ids, attention_mask=torch.ones_like(ids),
                do_sample=True, temperature=cfg.temperature, top_k=cfg.top_k, top_p=cfg.top_p,
                max_new_tokens=SAMPLE_TOKENS,
                eos_token_id=list(cfg.eos_token_ids), pad_token_id=runner.manifest["tokenizer"]["pad_token_id"],
            )
        hf_new = hf_out[0, ids.shape[1]:].tolist()

        match = ours.output_ids == hf_new
        first_div = next((i for i, (a, b) in enumerate(zip(ours.output_ids, hf_new)) if a != b), None)
        reproducible = ours.output_ids == ours_twice.output_ids
        all_match &= match
        per_seed.append({"seed": seed, "match": match, "first_divergence_step": first_div,
                         "reproducible_self": reproducible,
                         "ours": ours.output_ids[:8], "hf": hf_new[:8],
                         "ours_len": len(ours.output_ids), "hf_len": len(hf_new)})
        print(f"  seed={seed}: match={match} self_reproducible={reproducible} first_div={first_div}")
    record("B1 我们 vs HF 同 seed 序列逐位一致（3 个 seed 全对）", all_match,
           {"seeds": list(SEEDS), "detail": per_seed})
    return {"seeds": list(SEEDS), "tokens": SAMPLE_TOKENS,
            "config": sc.describe_config(cfg), "per_seed": per_seed, "all_match": all_match}


def main() -> int:
    parser = argparse.ArgumentParser(description="T18 缺口补验：thinking + 同 seed 跨实现采样")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out_path = Path(args.output)
    if out_path.exists():
        print(f"错误：输出已存在：{out_path}", file=sys.stderr)
        return 2

    runner = tr.TargetRunner.from_manifest(MANIFEST_PATH, device="cuda")
    started = _dt.datetime.now()
    # 环境快照必须在 release() 之前取：release 会把 runner.model 置 None，
    # 之后 manifest_snapshot 再访问 model.config 就是 None 崩溃（首跑教训）。
    env_snapshot = {**tr.manifest_snapshot(runner.manifest, runner), "gpu": gpu_snapshot()}
    thinking = experiment_thinking(runner)
    sampling = experiment_sampling_match(runner)
    runner.release()

    result = {
        "task": "T20/T18-gaps", "generated_at": started.isoformat(timespec="seconds"),
        "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE.parents[3],
                                   capture_output=True, text=True).stdout.strip(),
        "environment": env_snapshot,
        "question": QUESTION, "checks": CHECKS,
        "all_passed": all(c["passed"] for c in CHECKS),
        "thinking_experiment": thinking, "sampling_experiment": sampling,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n结果已写入 {out_path}")
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
