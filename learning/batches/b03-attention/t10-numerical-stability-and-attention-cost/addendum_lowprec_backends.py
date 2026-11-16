#!/usr/bin/env python
"""T10 补充实验：GPU 低精度 softmax 溢出 + 注意力后端真实计时。

职责与全局位置：
    T10（B03）2026-10-12 的实验在 CPU/GPU float64 上证明了"朴素 softmax 会
    溢出、减最大值后有限"，并把 FlashAttention 只作为资料结论引用；当时的
    待确认边界写着"低精度、真实后端性能未覆盖"。本脚本补这两件事：
      ① 低精度：同一组输入（含大 logit），分别用 float32/float16/bfloat16
         在 GPU 上跑朴素 softmax 与稳定 softmax，记录溢出/NaN 情况——回答
         "低精度下稳定写法还要不要、朴素写法坏成什么样"。
      ② 真实后端：同形状 Q/K/V（B=1、H=32、S=2048/4096、D=128，贴近
         Qwen3-4B 的注意力形状）分别用 SDPA 的 flash/efficient/math 后端
         计算，CUDA event 计时（预热 + 5 次重复，p50 口径）。回答"后端差别
         是真实计时差异还是文档话术"。flash 在内部做分块与在线 softmax，
         不物化 S×S 注意力矩阵；math 会物化——显存占用差异也一并记录。

输入：--output 必填（已存在则拒绝）。
用法（仓库根目录）：
    .venv/bin/python learning/batches/b03-attention/t10-numerical-stability-and-attention-cost/addendum_lowprec_backends.py \
      --output /tmp/t10_addendum.json
并发要求：独占 GPU（约 2 GiB 峰值，无需模型权重）。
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
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
CHECKS: list[dict] = []


def record(name: str, passed: bool, details: dict) -> None:
    CHECKS.append({"name": name, "passed": bool(passed), "details": details})
    print(f"  [{'PASS' if passed else 'FAIL'}] {name}")


def naive_softmax(x: torch.Tensor) -> torch.Tensor:
    """朴素 softmax：直接 exp(x) 再归一。T10 的结论是它在 float64 大输入下
    会溢出；这里看低精度 GPU 上的表现。"""
    e = torch.exp(x)
    return e / e.sum(dim=-1, keepdim=True)


def stable_softmax(x: torch.Tensor) -> torch.Tensor:
    """稳定 softmax：先减每行最大值再 exp（T10 主实验的实现，照搬对照）。"""
    return torch.softmax(x, dim=-1)  # torch 内置即"减最大值"实现


def experiment_lowprec(device) -> dict:
    print("\n=== ① 低精度 softmax 溢出 ===")
    # 溢出阈值随 dtype 不同：exp(x) 超过该 dtype 最大可表示数就变 inf。
    # ln(max)：float16≈11.09，bfloat16/float32≈88.7，float64≈709.8。
    # 因此取两档输入：±30（真实 logits 的常见量级；fp16 已破、fp32/bf16 未破）
    # 和 ±1000（覆盖 fp64 以内全部阈值；朴素写法全线崩溃）。首版误以为 fp32
    # 在 ±30 就会溢出——数学上 exp(30)≈1e13 远小于 fp32 上限 3.4e38，已更正。
    thresholds = {"float16": 11.09, "bfloat16": 88.7, "float32": 88.7, "float64": 709.8}
    rows = []
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        name = str(dtype).removeprefix("torch.")
        for amp in (30.0, 1000.0):
            x = torch.linspace(-amp, amp, 4096, device=device, dtype=torch.float32)
            xd = x.to(dtype)
            with torch.inference_mode():
                n = naive_softmax(xd)
                s = stable_softmax(xd)
            n_bad = bool(torch.isnan(n).any() or torch.isinf(n).any() or n.sum().isnan())
            s_bad = bool(torch.isnan(s).any() or torch.isinf(s).any() or s.sum().isnan())
            ref = torch.softmax(x.double(), dim=-1)
            err_s = float((s.double() - ref).abs().max())
            rows.append({"dtype": name, "input_range": f"±{amp:g}",
                         "naive_overflow_or_nan": n_bad, "naive_sum": float(n.sum()),
                         "stable_ok": not s_bad,
                         "stable_max_abs_err_vs_f64": err_s,
                         "dtype_exp_overflow_threshold": thresholds[name]})
            print(f"  {name:9} ±{amp:<5g} naive_bad={n_bad} (sum={float(n.sum()):.3g}) "
                  f"stable_ok={not s_bad} err={err_s:.3e}")
    fp16_30 = next(r for r in rows if r["dtype"] == "float16" and r["input_range"] == "±30")
    record("L1 float16 在真实量级（±30）朴素 softmax 已 NaN，稳定版有限",
           fp16_30["naive_overflow_or_nan"] and fp16_30["stable_ok"], {"row": fp16_30})
    all_bad_1000 = all(r["naive_overflow_or_nan"] and r["stable_ok"]
                       for r in rows if r["input_range"] == "±1000")
    record("L2 ±1000 下三种 dtype 朴素 softmax 全崩、稳定版全有限", all_bad_1000,
           {"rows_1000": [r for r in rows if r["input_range"] == "±1000"]})
    return rows


def experiment_backends(device) -> dict:
    print("\n=== ② SDPA 后端真实计时 ===")
    out = []
    ev = lambda: torch.cuda.Event(enable_timing=True)  # noqa: E731
    H, D = 32, 128  # Qwen3-4B 的查询头数与每头维度
    for S in (2048, 4096):
        q = torch.randn(1, H, S, D, device=device, dtype=torch.bfloat16)
        k = torch.randn(1, H, S, D, device=device, dtype=torch.bfloat16)
        v = torch.randn(1, H, S, D, device=device, dtype=torch.bfloat16)
        row = {"S": S, "H": H, "D": D}
        for backend in ("flash", "efficient", "math"):
            # sdpa_kernel：限定本次 SDPA 只允许指定后端（torch 2.x 标准 API）。
            # 不限定时 SDPA 自己挑，测量就不知道量的是谁。
            # 枚举成员名（torch 2.11）：FLASH_ATTENTION / EFFICIENT_ATTENTION / MATH。
            backend_enum = {"flash": "FLASH_ATTENTION", "efficient": "EFFICIENT_ATTENTION",
                            "math": "MATH"}[backend]
            backend_enum = getattr(torch.nn.attention.SDPBackend, backend_enum)
            with torch.nn.attention.sdpa_kernel([backend_enum]):
                try:
                    for _ in range(3):  # 预热：kernel 选择/显存池稳态
                        F.scaled_dot_product_attention(q, k, v, is_causal=True)
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats(device)
                    marks = []
                    with torch.inference_mode():
                        for _ in range(5):
                            a, b = ev(), ev()
                            a.record()
                            F.scaled_dot_product_attention(q, k, v, is_causal=True)
                            b.record()
                            marks.append((a, b))
                        torch.cuda.synchronize()
                        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                        peak = int(torch.cuda.max_memory_allocated(device))
                    ms = statistics.median([a.elapsed_time(b) for a, b in marks])
                    row[backend] = {"p50_ms": round(ms, 3),
                                    "peak_extra_bytes": peak,
                                    "out_finite": bool(torch.isfinite(o).all())}
                except RuntimeError as exc:  # 后端不支持该形状时如实记录
                    row[backend] = {"error": str(exc)[:120]}
        ok = all(("p50_ms" in row[b] and row[b]["out_finite"]) for b in ("flash", "efficient", "math"))
        if "flash" in row and "p50_ms" in row.get("flash", {}):
            ok &= row["flash"]["p50_ms"] <= row["math"]["p50_ms"] * 1.05
        record(f"B1 S={S} 三后端可用且 flash 不慢于 math", ok, {k: v for k, v in row.items() if k != "S"})
        out.append(row)
        print(f"  S={S}: " + " | ".join(
            f"{b} {row[b].get('p50_ms', 'ERR')} ms" for b in ("flash", "efficient", "math") if b in row))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="T10 补充：低精度 softmax + SDPA 后端计时")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out_path = Path(args.output)
    if out_path.exists():
        print(f"错误：输出已存在：{out_path}", file=sys.stderr)
        return 2
    if not torch.cuda.is_available():
        print("需要 CUDA", file=sys.stderr)
        return 2
    device = torch.device("cuda")

    lowprec = experiment_lowprec(device)
    backends = experiment_backends(device)

    result = {
        "task": "T20/T10-addendum", "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                                   capture_output=True, text=True).stdout.strip(),
        "environment": {"torch": torch.__version__, "device": torch.cuda.get_device_name(0),
                        "note": "无模型权重；softmax 输入为教学示意量级"},
        "checks": CHECKS, "all_passed": all(c["passed"] for c in CHECKS),
        "lowprec_softmax": lowprec, "sdpa_backends": backends,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n结果已写入 {out_path}")
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
