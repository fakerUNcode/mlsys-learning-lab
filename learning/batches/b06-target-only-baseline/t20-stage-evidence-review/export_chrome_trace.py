#!/usr/bin/env python
"""T20 时间线替代证据：用 torch.profiler 导出真实模型 prefill+decode 的 chrome trace。

职责与全局位置：
    nsys 在本机 WSL2（Toolkit 12.8 / nsys 2024.6.2 / 驱动 572.84）只能采到
    CUDA API 时间线，GPU kernel 活动表为空（见 nsys-run.log 与 nsys-stats.txt）；
    而 torch.profiler 走 kineto/CUPTI 能看到 GPU kernel（T01 检查已证明）。
    本脚本对与 nsys_target.py 相同的负载（prefill + 3 步 decode）导出
    Chrome Trace 格式的时间线 JSON，作为"GPU 时间线"的替代证据；S02 做
    完整服务时间线时再回到 nsys/原生环境。

用法（仓库根目录）：
    .venv/bin/python learning/batches/b06-target-only-baseline/t20-stage-evidence-review/export_chrome_trace.py \
      --output /tmp/t20_trace.json
输出：chrome trace JSON（自备 --output；含 GPU kernel 事件与 CPU 调用栈）。
并发要求：独占 GPU；profiler 有观测开销，数字不作性能结论。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

HERE = Path(__file__).resolve().parent
T18_DIR = (HERE / ".." / "t18-real-forward-cache-sampling").resolve()
sys.path.insert(0, str(T18_DIR))

import sampling_contract as sc  # noqa: E402
import target_runner as tr      # noqa: E402

MANIFEST_PATH = (HERE / ".." / "t17-model-selection" / "frozen_manifest.json").resolve()


def main() -> int:
    parser = argparse.ArgumentParser(description="导出 prefill+decode 的 chrome trace")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out_path = Path(args.output)
    if out_path.exists():
        print(f"错误：输出已存在：{out_path}", file=sys.stderr)
        return 2

    runner = tr.TargetRunner.from_manifest(MANIFEST_PATH, device="cuda")
    ids = runner.apply_chat_template("用一句话解释什么是显存带宽。")
    # 预热一次：把 cuBLAS 启发式/分配器稳态从 trace 里分离出去
    logits, cache, _ = runner.prefill(ids)
    del logits, cache
    torch.cuda.synchronize()

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        logits, cache, _ = runner.prefill(ids)
        raw = logits[0, -1].clone()
        del logits
        for _ in range(3):
            token = int(torch.argmax(raw).item())
            raw, _ = runner.decode_step(cache, token)
        torch.cuda.synchronize()

    prof.export_chrome_trace(str(out_path))
    events = prof.key_averages()
    gpu_kernels = [e for e in events if e.device_type == torch.autograd.DeviceType.CUDA]
    print(f"cuda_kernel_events: {len(gpu_kernels)}")
    for e in sorted(gpu_kernels, key=lambda x: -x.self_device_time_total)[:5]:
        print(f"  {e.key[:70]}  self_gpu_total_us={e.self_device_time_total:.0f}")
    runner.release()
    print(f"trace 已导出：{out_path}")
    return 0 if gpu_kernels else 1


if __name__ == "__main__":
    raise SystemExit(main())
