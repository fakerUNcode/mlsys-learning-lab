#!/usr/bin/env python
"""T20 时钟复诊断：perf_counter / CLOCK_MONOTONIC_RAW / CUDA event 三口径对照。

职责与全局位置：
    2026-10-21 的修复记录发现本机 perf_counter 与 GPU 事件约差 6%，而
    CLOCK_MONOTONIC_RAW 与事件接近（Linux 的 CLOCK_MONOTONIC 会被 NTP 式
    校准微调，perf_counter 在本机映射到它；RAW 不做频率校准）。待确认清单
    有一条"RAW 时钟结论仅本机有效"。本脚本用同一方法（三个同步事件夹一段
    固定 GPU 工作量）在当天复测三口径，回答"诊断今天是否仍然成立"——
    成立则 T19 的 RAW 选择继续有效；不成立说明时钟行为变了，须重新诊断。

输入：--output 必填（已存在则拒绝）。
GPU：需要 CUDA；只做矩阵乘（约 1 GiB 峰值，无模型权重）。
用法（仓库根目录）：
    .venv/bin/python learning/batches/b06-target-only-baseline/t20-stage-evidence-review/clock_rediagnostic.py \
      --output reports/stage-02/2026-10-21-t20/clock_rediagnostic.json
并发要求：独占 GPU；本测量对环境负载敏感，勿与其他实验并行。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import statistics
import sys
import time
from pathlib import Path

import torch

SAMPLES = 5
MATMUL_REPS = 40  # 4096³ 级 matmul ×40 ≈ 200+ ms，窗口足够大以压过计时器分辨率


def window_once(dev) -> dict:
    """一次三口径窗口：同一 GPU 工作量，perf_counter/RAW/event 各测一遍。"""
    a = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
    b = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
    for _ in range(3):  # 预热
        a @ b
    torch.cuda.synchronize(dev)
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    pc0 = time.perf_counter_ns()
    raw0 = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
    e0.record()
    for _ in range(MATMUL_REPS):
        a @ b
    e1.record()
    torch.cuda.synchronize(dev)
    pc1 = time.perf_counter_ns()
    raw1 = time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
    return {"perf_counter_ms": (pc1 - pc0) / 1e6,
            "raw_ms": (raw1 - raw0) / 1e6,
            "event_ms": e0.elapsed_time(e1)}


def main() -> int:
    parser = argparse.ArgumentParser(description="perf_counter/RAW/CUDA event 三口径复诊断")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out_path = Path(args.output)
    if out_path.exists():
        print(f"错误：输出已存在：{out_path}", file=sys.stderr)
        return 2
    if not torch.cuda.is_available() or not hasattr(time, "CLOCK_MONOTONIC_RAW"):
        print("需要 CUDA 与 CLOCK_MONOTONIC_RAW", file=sys.stderr)
        return 2
    dev = torch.device("cuda")

    samples = [window_once(dev) for _ in range(SAMPLES)]
    med = {k: round(statistics.median(s[k] for s in samples), 3) for k in samples[0]}
    # 判读基准（与 10-21 修复记录一致）：RAW 与 event 差 <2%，perf_counter 与
    # event 的偏差单独记录（历史约 -6%）。
    raw_vs_event = med["raw_ms"] / med["event_ms"]
    pc_vs_event = med["perf_counter_ms"] / med["event_ms"]
    ok = abs(raw_vs_event - 1.0) < 0.02
    print(f"p50: perf_counter {med['perf_counter_ms']} ms | RAW {med['raw_ms']} ms | event {med['event_ms']} ms")
    print(f"RAW/event = {raw_vs_event:.4f}（<2% 视为一致）| perf_counter/event = {pc_vs_event:.4f}")

    result = {
        "task": "T20/clock-rediagnostic", "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "environment": {"torch": torch.__version__, "device": torch.cuda.get_device_name(0)},
        "method": f"{MATMUL_REPS} 次 4096³ bf16 matmul；事件夹 GPU 窗口，CPU 时钟夹 同步窗口；{SAMPLES} 样本取 p50",
        "samples": [{k: round(v, 3) for k, v in s.items()} for s in samples],
        "median": med, "raw_vs_event": round(raw_vs_event, 4),
        "perf_counter_vs_event": round(pc_vs_event, 4),
        "historical_reference": {"perf_counter_vs_event": "≈0.94（2026-10-21 修复记录：约 -6%）",
                                  "raw_vs_event": "≈1.00"},
        "raw_agrees_with_event_within_2pct": ok,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"结果已写入 {out_path}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
