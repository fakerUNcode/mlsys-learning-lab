#!/usr/bin/env python
"""T01 profiler 可用性检查：一次 GPU 加法能否被同时看到 CPU 与 GPU 两侧活动。

职责与全局位置：2026-09-27 的 T01 验收用临时脚本确认了 torch.profiler 能
捕获 aten::add 与底层 CUDA kernel；源码未入库。本文件是 2026-10-21 重建的
入库版本。它只回答"观测通道是否通"，不输出性能结论（计时基准属于
benchmarks/ 与 T19 的协议，profiler 自身有开销，数字不可比）。

输入：无参数。
输出：终端打印捕获到的 CUDA kernel 名称数量与事件数；退出码 0 表示两侧都
      捕获到（至少 1 个 CUDA kernel 事件 + 至少 1 个 CPU 侧 aten 事件）。
用法：.venv/bin/python learning/batches/b01-environment-tensor-layout/t01-environment-verification/profile_gpu_add.py
并发要求：单进程使用 GPU。
"""

import sys

import torch
from torch.profiler import ProfilerActivity, profile


def main() -> int:
    if not torch.cuda.is_available():
        print("cuda 不可用，本检查需要 GPU", file=sys.stderr)
        return 2
    a = torch.arange(4096, dtype=torch.float32).cuda()
    b = torch.ones(4096, dtype=torch.float32).cuda()

    # activities 指定采集两侧：CPU 侧（Python/aten 调用）与 CUDA 侧（kernel）。
    # 只开 CPU 会看到 aten::add 却看不到 GPU kernel，等于只拍了半个现场。
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        c = a + b
        torch.cuda.synchronize()  # 不同步：kernel 可能还没执行，trace 里就没有 CUDA 段

    events = prof.key_averages()
    cuda_kernels = [e for e in events if e.device_type == torch.autograd.DeviceType.CUDA]
    aten_cpu = [e for e in events if "aten::add" in e.key]
    names = [e.key for e in cuda_kernels[:5]]

    print(f"cuda_kernel_events: {len(cuda_kernels)} {names}")
    print(f"aten_add_on_cpu: {[e.key for e in aten_cpu]}")
    ok = len(cuda_kernels) >= 1 and len(aten_cpu) >= 1
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
