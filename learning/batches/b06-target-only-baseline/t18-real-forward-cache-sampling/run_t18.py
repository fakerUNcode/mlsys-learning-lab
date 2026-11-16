# T18 验收实验入口：真实前向、缓存对照与采样契约的全部检查。
#
# 职责与全局位置：本文件是 B06/T18 的唯一实验编排。它不定义任何采样/缓存
# 语义（那在 sampling_contract.py / target_runner.py），只负责按 TASKS.md
# 的验收项逐条构造证据，并把全部数字写入 reports 下的原始 JSON：
#
#   A. 合成检查（无模型，秒级）：
#      A1 变换顺序：本模块实现的 temperature→top-k→top-p 与安装版
#         transformers 5.20.1 三个内置 warper 的组合逐元素一致（200 组随机
#         logits，float32 精确相等）；
#      A2 顺序敏感性：构造"top-p 先行"与契约顺序给出不同候选集的向量，
#         证明顺序不可交换；
#      A3 greedy 语义：greedy 下变换为恒等映射，与任何 temperature/top-k/
#         top-p 取值无关；
#      A4 EOS 列表语义：任一 id 命中即停；
#      A5 配置校验：非法字段全部被拒绝且消息含字段名（错误可定位）。
#   B. 真实模型检查（GPU bf16，Qwen3-4B @ 冻结 revision）：
#      B1 缓存对照：固定前缀下 prefill+decode 的逐步 logits 对照无缓存
#         完整前向（含 prefill 全位置对照），记录最大误差与 argmax 一致性；
#      B2 greedy 单独语义：多次运行确定性、对采样参数不敏感、逐步等于原始
#         logits 的 argmax、与 HF model.generate(do_sample=False) 序列一致；
#      B3 采样/EOS/输出上限：聊天模板采样运行命中 EOS 停止、同 seed 逐位
#         重放、tiny 上限触发 max_new_tokens 停止、位置严格递增；
#      B4 负面配置：篡改 manifest 的 revision/架构/dtype/EOS 字段，加载校验
#         必须逐字段报错（模型加载与错误配置可定位）；
#      B5 显存峰值：prefill 与生成的 torch.cuda 峰值（给 T16 预算回填实测）。
#   C. CPU float32 对照（紧容差参照，可用 --skip-cpu 跳过）：
#      同一 revision 权重以 float32 载入 CPU，重复 B1 的对照，把"缓存语义
#      正确"与"bf16 数值噪声"两个因素分开。
#
# 复现（仓库根目录）：
#   .venv/bin/python learning/batches/b06-target-only-baseline/t18-real-forward-cache-sampling/run_t18.py
#   # 跳过 CPU 参照：
#   .venv/bin/python .../run_t18.py --skip-cpu
#
# 输出：reports/stage-02/2026-10-20-t18/t18_measurements.json + 终端摘要。
# 退出码 0 = 全部检查通过；任一失败 = 非零，失败项在摘要中列出。

from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import date
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import sampling_contract as sc
import target_runner as tr

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
MANIFEST_PATH = HERE / ".." / "t17-model-selection" / "frozen_manifest.json"
RAW_DIR = REPO_ROOT / "reports" / "stage-02" / f"{date.today().isoformat()}-t18"
RAW_JSON = RAW_DIR / "t18_measurements.json"

# 验收容差与理由（数字来自本实验的实测，见 JSON 的 rows 字段）：
# - GPU bf16：prefill 缓存路径与完整前向逐位相同（同形状同 kernel）；差异只
#   出现在 decode 步——缓存路径是 1-query 注意力，完整前向是 T-query，
#   分块累加顺序不同。实测原始 logits 最大差 0.65625，恰为 bf16 在本模型
#   logit 量级（|x|≈22）下 ULP=0.0625 的约 10 倍（36 层逐层累积的量子台阶），
#   故 logits 判据取 1.0（约 16 ULP）；概率域实测最大 0.029，判据取 0.05。
#   契约级判据是 argmax 全步一致；top-20 候选集重叠如实记录（边界名次对
#   噪声敏感，头部稳定）。语义错误（位置/掩码/缓存错位）会造成 O(1)~O(10)
#   的 logits 差距与 argmax 翻转，与上述噪声量级可区分。
# - CPU float32：fp32 累加顺序差异的理论量级 ≤1e-5 相对；阈值放宽到 1e-3。
BF16_PROB_TOL = 0.05
BF16_LOGIT_TOL = 1.0
FP32_LOGIT_TOL = 1e-3

SEED_PRIMARY = 20261020
SEED_ALT = 1

CHECKS: list[dict] = []


def record(name: str, passed: bool, details: dict) -> bool:
    CHECKS.append({"name": name, "passed": bool(passed), "details": details})
    print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
    return passed


# ---------------------------------------------------------------- A. 合成检查


def hf_warper_pipeline(cfg: sc.SamplingConfig):
    """用安装版 transformers 5.20.1 的三个内置 warper 复现 HF 的变换顺序。

    HF 在 _get_logits_processor 里按 Temperature → TopK → TopP 的次序把
    warper 放进同一个 LogitsProcessorList；这里照抄该次序组合出参照管道，
    用于逐元素对照我们的实现（R07 的"以安装版源码为准"）。
    """
    from transformers.generation.logits_process import (
        TemperatureLogitsWarper,
        TopKLogitsWarper,
        TopPLogitsWarper,
    )

    return [
        TemperatureLogitsWarper(cfg.temperature),
        TopKLogitsWarper(top_k=cfg.top_k, min_tokens_to_keep=cfg.min_tokens_to_keep),
        TopPLogitsWarper(top_p=cfg.top_p, min_tokens_to_keep=cfg.min_tokens_to_keep),
    ]


def check_transform_hf_equivalence(cfg: sc.SamplingConfig) -> None:
    print("[A1] 变换顺序 vs 安装版 HF warper 组合（200 组随机 logits）")
    gen = torch.Generator().manual_seed(97)
    worst = 0.0
    for _ in range(200):
        logits = torch.randn(151936, generator=gen) * 5.0  # 与真实词表同宽
        ours = sc.apply_sampling_transforms(logits.clone(), cfg)
        # HF 的 warper 假定 [batch, vocab]（内部 scatter 按维度 1）；本实现
        # 面向生成循环的 [vocab]，对照时补一个 batch 维再比较。
        ref = logits.unsqueeze(0)
        for warper in hf_warper_pipeline(cfg):
            ref = warper(None, ref)
        worst = max(worst, float((ours.unsqueeze(0) - ref).abs().max()))
    record("A1 transform == HF warper pipeline", worst == 0.0, {"max_abs_diff": worst, "cases": 200})


def check_order_matters(cfg: sc.SamplingConfig) -> None:
    print("[A2] 顺序敏感性：top-p 先行 vs 契约顺序（temperature→top-k→top-p）")
    # 构造思想：让"top-p 在完整词表上算累计概率"与"top-p 在 top-k 掩码后的
    # 分布上算累计概率"产生不同的截断边界。第 20、21 名的概率差距要小到
    # 单看 top-p 分不开，但 top-k 的硬截断直接把第 21 名排除。
    from transformers.generation.logits_process import TopKLogitsWarper, TopPLogitsWarper

    n = 64
    logits = torch.zeros(n)
    logits[:21] = torch.tensor([3.5 - 0.05 * i for i in range(21)])  # 前 21 名平缓下滑
    logits[21:] = torch.tensor([1.0 - 0.01 * i for i in range(n - 21)])  # 长尾

    ours = sc.apply_sampling_transforms(logits.clone(), cfg)

    # 交换顺序的精确参照：同值 top-p 先做（在未截断分布上），同值 top-k 后做。
    swapped = TopKLogitsWarper(top_k=cfg.top_k)(
        None, TopPLogitsWarper(top_p=cfg.top_p)(None, logits.clone().unsqueeze(0))
    ).squeeze(0)

    kept_ours = int(torch.isfinite(ours).sum())
    kept_swapped = int(torch.isfinite(swapped).sum())
    diff_tokens = (torch.isfinite(ours) != torch.isfinite(swapped)).nonzero().flatten().tolist()
    record(
        "A2 order is not commutative",
        kept_ours != kept_swapped,
        {
            "kept_contract_order": kept_ours,
            "kept_topp_first": kept_swapped,
            "differing_token_ids": diff_tokens,
            "note": "top-p 先行在完整词表上算累计概率，第 21 名挤进候选集；契约顺序中 top-k 已把它截掉",
        },
    )


def check_greedy_identity() -> None:
    print("[A3] greedy 单独语义：变换必须为恒等，与采样参数取值无关")
    logits = torch.randn(1000) * 3.0
    base = sc.SamplingConfig(mode="greedy", max_new_tokens=1, eos_token_ids=(151645,))
    passthrough = sc.apply_sampling_transforms(logits.clone(), base, return_stages=True)
    identical = passthrough[0][0] == "greedy_passthrough" and torch.equal(passthrough[0][1], logits)
    # greedy 的选择不受"写了但无效"的采样参数影响。
    variants = []
    for temp, k, p in [(0.001, 1, 0.05), (100.0, 999, 0.999)]:
        cfg = sc.SamplingConfig(mode="greedy", max_new_tokens=1, eos_token_ids=(151645,),
                                temperature=temp, top_k=k, top_p=p)
        variants.append(sc.select_next_token(logits.clone(), cfg)[0])
    record(
        "A3 greedy ignores sampling params",
        identical and len(set(variants)) == 1,
        {"argmax": int(logits.argmax()), "variants": variants},
    )


def check_eos_semantics() -> None:
    print("[A4] EOS 列表语义：任一 id 命中即停")
    eos = sc.SamplingConfig(mode="greedy", max_new_tokens=1, eos_token_ids=(151645, 151643))
    cases = {
        "im_end(151645)": (151645, True),
        "endoftext(151643)": (151643, True),
        "normal(9707)": (9707, False),
    }
    ok = all(sc.hit_any_eos(tok, eos.eos_token_ids) == hit for tok, hit in cases.values())
    record("A4 any-of EOS list", ok, {k: v[1] for k, v in cases.items()})


def check_config_validation() -> None:
    print("[A5] 配置校验：非法字段必须带字段名报错")
    base = dict(mode="sampling", max_new_tokens=16, eos_token_ids=(151645, 151643))
    bad = [
        ("temperature=0", sc.SamplingConfig(temperature=0.0, top_k=20, top_p=0.95, **base), "temperature"),
        ("top_k=0", sc.SamplingConfig(temperature=0.6, top_k=0, top_p=0.95, **base), "top_k"),
        ("top_p=1.5", sc.SamplingConfig(temperature=0.6, top_k=20, top_p=1.5, **base), "top_p"),
        ("mode=typo", sc.SamplingConfig(mode="typo", max_new_tokens=16, eos_token_ids=(1,)), "mode"),
        ("max_new_tokens=0", sc.SamplingConfig(mode="greedy", max_new_tokens=0, eos_token_ids=(1,)), "max_new_tokens"),
        ("eos 空", sc.SamplingConfig(mode="greedy", max_new_tokens=1, eos_token_ids=()), "eos_token_ids"),
    ]
    results = {}
    ok = True
    for label, cfg, field_name in bad:
        try:
            sc.validate_sampling_config(cfg, max_position_embeddings=40960)
            results[label] = "未拒绝（错误）"
            ok = False
        except sc.SamplingConfigError as e:
            caught = field_name in str(e)
            results[label] = f"拒绝（含字段名={caught}）"
            ok = ok and caught
    record("A5 invalid configs rejected with field name", ok, results)


# -------------------------------------------------------------- B. 真实模型检查


def make_prefix(prompt: torch.Tensor, generated: list[int], t: int) -> torch.Tensor:
    """prompt + 前 t 个已生成 token 的 Long 张量。

    t=0 时必须直接返回 prompt：对空列表调用 torch.tensor 会得到 float32 的
    [1,0] 张量，cat 时把整条前缀提升成 float32（真实踩过的坑）。
    """
    if t == 0:
        return prompt
    tail = torch.tensor([generated[:t]], dtype=torch.long, device=prompt.device)
    return torch.cat([prompt, tail], dim=1)


def logits_compare(a: torch.Tensor, b: torch.Tensor) -> dict:
    """两条路径 logits 的全部对照量（fp32；支持 [vocab] 与 [T, vocab]）。

    argmax 逐位置比较（2-D 时报告不一致的位置，截取前 8 个）；top1 间隔取
    所有位置的最小值——它决定 argmax 结论对数值噪声的敏感程度（间隔小于
    噪声时 argmax 翻转不构成语义差异）。
    """
    if a.dim() == 1:
        a, b = a.unsqueeze(0), b.unsqueeze(0)
    top2_a = a.topk(2, dim=-1).values
    top2_b = b.topk(2, dim=-1).values
    mismatch = a.argmax(-1) != b.argmax(-1)
    # top-20 候选集重叠（每行取最小）：采样契约关心的是候选集与头部排序，
    # 截断边界上的名次互换单独展示，不并入 pass 判据。
    overlap = [
        len(set(a[i].topk(20).indices.tolist()) & set(b[i].topk(20).indices.tolist())) / 20
        for i in range(a.shape[0])
    ]
    return {
        "max_abs_diff": float((a - b).abs().max()),
        "mean_abs_diff": float((a - b).abs().mean()),
        "prob_max_abs_diff": float((torch.softmax(a, -1) - torch.softmax(b, -1)).abs().max()),
        "argmax_equal": bool(not mismatch.any()),
        "argmax_mismatch_positions": mismatch.nonzero().flatten().tolist()[:8],
        "min_top1_gap_a": float((top2_a[:, 0] - top2_a[:, 1]).min()),
        "min_top1_gap_b": float((top2_b[:, 0] - top2_b[:, 1]).min()),
        "min_top20_overlap": min(overlap),
    }


def check_cache_vs_full(runner: tr.TargetRunner, prompt: torch.Tensor, steps: int) -> bool:
    print(f"[B1] 缓存对照：prompt {prompt.shape[1]} token + {steps} 个 greedy 步")
    cfg = sc.sampling_config_from_manifest(
        json.load(MANIFEST_PATH.open()), mode="greedy", max_new_tokens=steps
    )
    result = runner.generate(prompt, cfg)
    generated = result.output_ids

    rows = []
    # (1) prefill 全位置对照：缓存 prefill 的每个位置 vs 无缓存完整前向。
    prefill_cached, _, _ = runner.prefill(prompt)
    prefill_full = runner.full_forward(prompt)
    rows.append({"stage": "prefill_all_positions", **logits_compare(prefill_cached[0], prefill_full[0])})

    # (2) 每个 decode 步：固定前缀 = prompt + 已生成部分；缓存路径的该步
    # logits 来自 result.raw_logits[t]，对照同前缀的完整前向末位 logits。
    for t in range(len(generated)):
        prefix = make_prefix(prompt, generated, t)
        full_last = runner.full_forward(prefix)[0, -1]
        rows.append({"stage": f"decode_step_{t}", **logits_compare(result.raw_logits[t], full_last)})

    all_argmax = all(r["argmax_equal"] for r in rows)
    worst_prob = max(r["prob_max_abs_diff"] for r in rows)
    worst_logit = max(r["max_abs_diff"] for r in rows)
    worst_top20 = min(r["min_top20_overlap"] for r in rows)
    ok = all_argmax and worst_prob <= BF16_PROB_TOL and worst_logit <= BF16_LOGIT_TOL
    record(
        "B1 cached logits == full forward",
        ok,
        {
            "rows": rows,
            "all_argmax_equal": all_argmax,
            "worst_prob_max_abs_diff": worst_prob,
            "worst_logit_max_abs_diff": worst_logit,
            "worst_top20_overlap": worst_top20,
            "tol_logit": BF16_LOGIT_TOL,
            "tol_prob": BF16_PROB_TOL,
            "tol_reason": "判据依据见文件头注释：bf16 ULP 台阶的实测外推；argmax 全步一致是契约级判据",
        },
    )


def check_greedy_semantics(runner: tr.TargetRunner, prompt: torch.Tensor, steps: int) -> None:
    print(f"[B2] greedy 单独语义（prompt {prompt.shape[1]} token，{steps} 步）")
    manifest = json.load(MANIFEST_PATH.open())
    cfg = sc.sampling_config_from_manifest(manifest, mode="greedy", max_new_tokens=steps)

    r1 = runner.generate(prompt, cfg)
    r2 = runner.generate(prompt, cfg)  # 不给 seed：greedy 不消费随机数，两次必须逐位相同
    deterministic = r1.output_ids == r2.output_ids

    # 逐步等于本步原始 logits 的 argmax（greedy 的定义式）。
    stepwise = all(
        int(r1.raw_logits[t].argmax()) == r1.output_ids[t] for t in range(len(r1.output_ids))
    )

    # 采样参数换成极端值，greedy 输出必须纹丝不动。
    cfg_hot = sc.SamplingConfig(mode="greedy", max_new_tokens=steps,
                                eos_token_ids=cfg.eos_token_ids,
                                temperature=7.0, top_k=3, top_p=0.1)
    r_hot = runner.generate(prompt, cfg_hot)
    param_invariant = r_hot.output_ids == r1.output_ids

    # 与安装版 HF generate（do_sample=False）序列完全一致。
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # generation_config 的 temperature 等在 greedy 下无效，HF 会告警
        hf_ids = runner.model.generate(
            prompt, do_sample=False, max_new_tokens=steps,
            pad_token_id=int(cfg.eos_token_ids[-1]), return_dict_in_generate=False,
        )
    hf_equal = hf_ids[0].tolist() == prompt[0].tolist() + r1.output_ids

    ok = deterministic and stepwise and param_invariant and hf_equal
    record(
        "B2 greedy semantics",
        ok,
        {
            "output_preview": runner.tokenizer.decode(r1.output_ids),
            "deterministic_rerun": deterministic,
            "stepwise_argmax": stepwise,
            "param_invariant": param_invariant,
            "equals_hf_generate": hf_equal,
            "new_tokens": len(r1.output_ids),
            "stop_reason": r1.stop_reason,
        },
    )


def check_sampling_eos_cap(runner: tr.TargetRunner) -> dict:
    print("[B3] 采样 + EOS 停止 + 输出上限（聊天模板，enable_thinking=False）")
    manifest = json.load(MANIFEST_PATH.open())
    prompt = runner.apply_chat_template("用一句话介绍你自己。")
    info = {"prompt_len": int(prompt.shape[1]), "prompt_tail_tokens": runner.tokenizer.convert_ids_to_tokens(prompt[0, -4:].tolist())}

    cfg = sc.sampling_config_from_manifest(
        manifest, mode="sampling", max_new_tokens=128, seed=SEED_PRIMARY
    )
    r_main = runner.generate(prompt, cfg)
    # 检查真实主循环留下的概率，而不只检查工具函数自身。直接使用安装版
    # Transformers 的三个处理器作为独立参照，漏接任一步都会改变分布。
    from transformers.generation.logits_process import (
        TemperatureLogitsWarper, TopKLogitsWarper, TopPLogitsWarper,
    )
    errors = []
    for raw, actual in zip(r_main.raw_logits, r_main.probs):
        reference = raw.unsqueeze(0).clone()
        for warper in (TemperatureLogitsWarper(cfg.temperature),
                       TopKLogitsWarper(cfg.top_k), TopPLogitsWarper(cfg.top_p)):
            reference = warper(prompt, reference)
        errors.append(float((actual - reference.softmax(-1)[0]).abs().max()))
    cache_ok = all(s["cache_len_after"] == s["cache_len_before"] + int(s["fed_back"])
                   for s in r_main.steps) and not r_main.steps[-1]["fed_back"]
    record("B6 generate / HF transformed probabilities / physical cache",
           len(errors) == r_main.new_token_count and max(errors) < 1e-6 and cache_ok,
           {"steps_compared": len(errors), "max_probability_error": max(errors),
            "physical_cache_consistent": cache_ok, "last_step": r_main.steps[-1]})
    eos_hit = r_main.stop_reason == "eos" and r_main.output_ids[-1] in cfg.eos_token_ids

    r_replay = runner.generate(prompt, cfg)  # 同 seed 重放
    replay_ok = r_replay.output_ids == r_main.output_ids

    cfg_alt = sc.sampling_config_from_manifest(
        manifest, mode="sampling", max_new_tokens=128, seed=SEED_ALT
    )
    r_alt = runner.generate(prompt, cfg_alt)
    alt_diff = r_alt.output_ids != r_main.output_ids  # 不同 seed：仅要求"非逐位相同"，不要求必然

    cfg_cap = sc.sampling_config_from_manifest(
        manifest, mode="sampling", max_new_tokens=8, seed=SEED_PRIMARY
    )
    r_cap = runner.generate(prompt, cfg_cap)
    cap_ok = r_cap.stop_reason == "max_new_tokens" and len(r_cap.output_ids) == 8

    # 位置契约：第 k 个新 token 的绝对位置 = prompt 长度 + k。
    expected_positions = list(range(int(prompt.shape[1]), int(prompt.shape[1]) + len(r_main.output_ids)))
    positions_ok = r_main.positions == expected_positions

    ok = eos_hit and replay_ok and cap_ok and positions_ok
    record(
        "B3 sampling / EOS / cap",
        ok,
        {
            **info,
            "eos_hit": eos_hit,
            "eos_token": r_main.output_ids[-1] if r_main.stop_reason == "eos" else None,
            "same_seed_replay": replay_ok,
            "alt_seed_differs": alt_diff,
            "cap_run": {"stop_reason": r_cap.stop_reason, "new_tokens": len(r_cap.output_ids)},
            "positions_sequential": positions_ok,
            "output_text": runner.tokenizer.decode(r_main.output_ids),
            "new_tokens_main": len(r_main.output_ids),
            "peak_memory_bytes": r_main.peak_memory_bytes,
        },
    )
    info["peak_generate_bytes"] = r_main.peak_memory_bytes
    return info


def check_misconfig(runner: tr.TargetRunner) -> None:
    print("[B4] 负面配置：篡改 manifest 的字段必须逐字段报错")
    manifest = json.load(MANIFEST_PATH.open())
    results, ok = {}, True

    def expect_violation(label: str, tampered: dict, match: str) -> None:
        nonlocal ok
        try:
            tr.validate_loaded_against_manifest(runner.model, runner.tokenizer, tampered)
            results[label] = "未拒绝（错误）"
            ok = False
        except tr.ContractViolationError as e:
            caught = match in str(e)
            results[label] = {"rejected": True, "field_mentioned": caught, "message": str(e)[:160]}
            ok = ok and caught

    m = json.loads(json.dumps(manifest)); m["revision"] = "main"
    results_rev, ok_rev = {}, True
    # revision 形态闸在 load_frozen_manifest（任何网络/IO 之前）。
    import os
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(m, f)
        bad_path = f.name
    try:
        sc.load_frozen_manifest(bad_path)
        results_rev["revision=main"] = "未拒绝（错误）"
        ok_rev = False
    except sc.SamplingConfigError as e:
        caught = "revision" in str(e)
        results_rev["revision=main"] = {"rejected": True, "field_mentioned": caught, "message": str(e)[:160]}
        ok_rev = ok_rev and caught
    finally:
        os.unlink(bad_path)
    results.update(results_rev)
    ok = ok and ok_rev

    m = json.loads(json.dumps(manifest)); m["config"]["num_key_value_heads"] = 16
    expect_violation("config.num_key_value_heads=16", m, "num_key_value_heads")

    m = json.loads(json.dumps(manifest)); m["config"]["dtype"] = "float16"
    expect_violation("dtype=float16", m, "dtype")

    m = json.loads(json.dumps(manifest)); m["generation_config"]["eos_token_id"] = [151645]
    expect_violation("eos 单 id", m, "eos_token_id")

    m = json.loads(json.dumps(manifest)); m["tokenizer"]["pad_token_id"] = 0
    expect_violation("tokenizer.pad_token_id=0", m, "pad_token_id")

    record("B4 misconfiguration locatable", ok, results)


def memory_snapshot(runner: tr.TargetRunner, generate_peak: int) -> dict:
    """权重驻留与生成峰值的实测（回填 T16 预算的规划输入）。"""
    weights = sum(p.numel() * p.element_size() for p in runner.model.parameters())
    prompt = runner.encode("The capital of France is")
    torch.cuda.reset_peak_memory_stats(runner.device)
    runner.prefill(prompt)
    prefill_peak = int(torch.cuda.max_memory_allocated(runner.device))
    free_b, total_b = torch.cuda.mem_get_info(runner.device)
    return {
        "weights_param_bytes": int(weights),
        "manifest_weight_file_bytes": runner.manifest["config"]["weight_bytes"],
        "prefill_peak_allocated_bytes": prefill_peak,
        "generate_peak_allocated_bytes": generate_peak,
        "vram_free_bytes": int(free_b),
        "vram_total_bytes": int(total_b),
    }


# -------------------------------------------------------------- C. CPU float32


def check_cpu_reference(manifest: dict, text: str, steps: int) -> None:
    print(f"[C1] CPU float32 对照：同一 revision，prompt 10 token + {steps} 步")
    tokenizer = AutoTokenizer.from_pretrained(manifest["repo_id"], revision=manifest["revision"])
    model = AutoModelForCausalLM.from_pretrained(
        manifest["repo_id"], revision=manifest["revision"], dtype=torch.float32, attn_implementation="sdpa"
    )
    model.eval()
    device = torch.device("cpu")
    runner = tr.TargetRunner(model, tokenizer, manifest, device)
    # 编码必须用本阶段的 runner（device=cpu）；复用 GPU 阶段的 runner 会把
    # 张量放在 cuda 上（真实踩过的坑）。
    prompt = runner.encode(text)[:, :10]

    cfg = sc.SamplingConfig(
        mode="greedy", max_new_tokens=steps,
        eos_token_ids=tuple(manifest["generation_config"]["eos_token_id"]),
    )
    result = runner.generate(prompt, cfg)
    rows = []
    prefill_cached, _, _ = runner.prefill(prompt)
    rows.append({"stage": "prefill_all_positions",
                 **logits_compare(prefill_cached[0], runner.full_forward(prompt)[0])})
    for t in range(len(result.output_ids)):
        prefix = make_prefix(prompt, result.output_ids, t)
        rows.append({"stage": f"decode_step_{t}",
                     **logits_compare(result.raw_logits[t], runner.full_forward(prefix)[0, -1])})
    del model
    all_argmax = all(r["argmax_equal"] for r in rows)
    worst = max(r["max_abs_diff"] for r in rows)
    ok = all_argmax and worst <= FP32_LOGIT_TOL
    record(
        "C1 cached == full (fp32 reference)",
        ok,
        {"rows": rows, "worst_max_abs_diff": worst, "tol": FP32_LOGIT_TOL,
         "tol_reason": "fp32 累加顺序差异的量级上限；语义错误（位置/掩码错位）会造成 O(1) 差距"},
    )


# ------------------------------------------------------------------------ main


def main() -> int:
    parser = argparse.ArgumentParser(description="T18 验收实验")
    parser.add_argument("--skip-cpu", action="store_true", help="跳过 CPU float32 参照（省时）")
    parser.add_argument("--output", type=Path, default=RAW_JSON)
    parser.add_argument("--overwrite", action="store_true", help="显式允许覆盖指定结果；默认保护已有证据")
    parser.add_argument("--prompt", type=str,
                        default="The little robot walked into the lab and", help="greedy 对照实验的 prompt")
    args = parser.parse_args()

    if args.output.exists() and not args.overwrite:
        parser.error(f"输出已存在：{args.output}；请选择新 --output，或明确 --overwrite")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    CHECKS.clear()
    manifest = json.load(MANIFEST_PATH.open())
    torch.manual_seed(0)

    print("== A. 合成检查（无模型） ==")
    cfg_sample = sc.sampling_config_from_manifest(manifest, mode="sampling", max_new_tokens=8, seed=1)
    check_transform_hf_equivalence(cfg_sample)
    check_order_matters(cfg_sample)
    check_greedy_identity()
    check_eos_semantics()
    check_config_validation()

    print("== B. 真实模型检查（GPU bf16） ==")
    runner = tr.TargetRunner.from_manifest(MANIFEST_PATH, device="cuda")
    env = tr.manifest_snapshot(manifest, runner)  # 在释放模型前采集环境快照
    prompt = runner.encode(args.prompt)
    check_cache_vs_full(runner, prompt, steps=12)
    check_greedy_semantics(runner, prompt, steps=12)
    generate_info = check_sampling_eos_cap(runner)
    check_misconfig(runner)

    print("[B5] 显存峰值")
    mem = memory_snapshot(runner, generate_peak=generate_info.get("peak_generate_bytes", 0))
    record("B5 memory snapshot captured", True, mem)

    ok_all = all(c["passed"] for c in CHECKS)

    if not args.skip_cpu:
        print("== C. CPU float32 对照 ==")
        runner.release()  # 释放 GPU bf16 权重，给 fp32 参照腾出系统内存
        check_cpu_reference(manifest, "The little robot walked into the lab and", steps=8)
        ok_all = all(c["passed"] for c in CHECKS)

    payload = {
        "task": "T18",
        "date": str(date.today()),
        "environment": env,
        "prompt_greedy": args.prompt,
        "seeds": {"primary": SEED_PRIMARY, "alt": SEED_ALT},
        "tolerances": {"bf16_logit": BF16_LOGIT_TOL, "bf16_prob": BF16_PROB_TOL, "fp32_logit": FP32_LOGIT_TOL},
        "checks": CHECKS,
        "all_passed": ok_all,
    }
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"\n原始数据已写入 {args.output}")
    print(f"共 {len(CHECKS)} 项检查：{'全部通过' if ok_all else '存在失败项'}")
    for c in CHECKS:
        if not c["passed"]:
            print(f"  FAIL: {c['name']} -> {json.dumps(c['details'], ensure_ascii=False)[:400]}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
