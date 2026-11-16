#!/usr/bin/env python
"""T01 Triton 向量加法：验证"即时编译（JIT）自定义 kernel"路径可用。

职责与全局位置：2026-09-27 的 T01 验收用临时脚本通过了本检查，源码未入库。
本文件是 2026-10-21 按验收报告参数（N=10003、block=256、尾部 mask、与
PyTorch CUDA 加法逐位一致）重建的入库版本。它验证的路径与 vector_add.cu
不同：Triton 在运行时把 Python 写的 kernel 编译成 GPU 代码，不需要系统
安装 nvcc；两者共同覆盖"自定义设备核函数"的两条主流入口。

输入：无参数（常量内置）。
输出：终端打印最大绝对误差（期望 0.0）并以退出码表达通过与否。
用法：.venv/bin/python learning/batches/b01-environment-tensor-layout/t01-environment-verification/triton_vector_add.py
并发要求：单进程使用 GPU，勿与其他 GPU 实验同时运行。
"""

import sys

import torch
import triton
import triton.language as tl


# @triton.jit：标记本函数在"第一次被调用时"按当前 GPU 架构编译（JIT）。
# tl.program_id(0) 是当前程序实例在第一维上的编号，类比 CUDA 的 blockIdx.x。
# BLOCK 是编译期常量：一个程序实例处理的元素个数。
@triton.jit
def _vector_add_kernel(a_ptr, b_ptr, c_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    # 本实例负责的连续一段下标 [pid*BLOCK, pid*BLOCK+BLOCK)。
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    # 尾部 mask：n=10003 不被 256 整除，最后一段只有部分下标合法；
    # mask 为 False 的位置不读写——Triton 的保护方式，对应 .cu 里的 if (i < n)。
    valid = offs < n
    # tl.load/store 的第三个参数：越界位置读到的值填 other=0，写入被 mask 屏蔽。
    a = tl.load(a_ptr + offs, mask=valid, other=0.0)
    b = tl.load(b_ptr + offs, mask=valid, other=0.0)
    tl.store(c_ptr + offs, a + b, mask=valid)


def main() -> int:
    n = 10003
    block = 256
    if not torch.cuda.is_available():
        print("cuda 不可用，本检查需要 GPU", file=sys.stderr)
        return 2
    # 输入在 CPU 上独立构造，期望值也由 PyTorch 的 CPU 实现算出——
    # 不用 GPU 加法结果自证自身（T01 报告的"独立参考"原则）。
    a = torch.arange(n, dtype=torch.float32)
    b = torch.ones(n, dtype=torch.float32)
    expected = a + b

    # 分开写而不是一行三元组赋值：右侧元组会"先整体求值再绑定"，一行写法里
    # torch.empty_like(ga) 求值时 ga 还不存在（初学者常见的求值顺序陷阱）。
    ga = a.cuda()
    gb = b.cuda()
    gc = torch.empty_like(ga)
    grid = (triton.cdiv(n, block),)  # ceil(n/block) 个程序实例
    _vector_add_kernel[grid](ga, gb, gc, n, BLOCK=block)
    torch.cuda.synchronize()  # JIT 编译与 kernel 都是异步排队，同步后才算完成

    got = gc.cpu()
    max_diff = (got - expected).abs().max().item()
    print(f"n={n} block={block} grid={grid[0]} max_abs_diff={max_diff}")
    return 0 if max_diff == 0.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
