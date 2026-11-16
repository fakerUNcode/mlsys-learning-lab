#!/usr/bin/env python3
# 阅读位置：cuda_kernels/tests/torch_reference.py
# 职责与领读：独立梯度对照：PyTorch在主机以64位浮点自动求导，自写设备实现用32位；固定形状与遮罩逐项比较。
# 先从调用入口追完整输入输出，再读各助手；仅展开原语句并加注释，不改变数据、容差、随机种子或算法。
"""职责：用已安装PyTorch的float64自动求导交叉检查Attention三种前向与共同反向。

PyTorch在CPU计算参考，CUDA库执行自写实现；不改环境，不声称对照官方融合注意力性能。
"""
# 解析命令行选项，让版本、输入组、输出文件和采样次数由运行命令明确指定。
import argparse
# 读写JSON（JavaScript Object Notation，结构化文本）证据，保留参数与逐项结果而不只打印通过。
import json
# 用Path可靠拼接当前仓库位置，不要求读者从任意目录猜相对路径。
from pathlib import Path
# 使用主机数学参考，如平方根与误差函数；它不替代设备端算子。
import math
# 提供NumPy（Python数值数组库）主机数组、64位参考与误差检查，设备算子仍由共享库执行。
import numpy as np
# 使用已有PyTorch在主机做64位自动求导对照，不重新安装或更改环境。
import torch
# 引入本目录真实C接口包装Lab，让演示、验证与基准共用同一条设备调用。
from lab import Lab


# 函数领读：main。解析命令、准备当前任务、执行并打印/保存结果；只有这里承担脚本入口调度，助手不能冒充完整运行。
def main():
    # 创建命令行解析器p；它收集下面登记的选项，和设备算子中的概率p没有关系。
    p = argparse.ArgumentParser(description=__doc__)
    # 登记这一命令选项的类型/默认值/允许范围，让命令可按组与版本复现，不写死另一套参数。
    p.add_argument("--library")
    # 登记这一命令选项的类型/默认值/允许范围，让命令可按组与版本复现，不写死另一套参数。
    p.add_argument("--output", type=Path)
    # 解析用户明确传入的选项，后续使用这一份配置，不各函数另写一套默认参数。
    args = p.parse_args()
    # 创建已声明C签名的真实设备调用对象，不用主机参考代替实际被测程序。
    lab = Lab(args.library)
    # 固定随机种子20261101，所有版本看到相同规则的主机输入；不是控制GPU调度或功耗。
    rng = np.random.default_rng(20261101)
    # 收集逐案例原始记录，先保留输入/版本/误差/时间，再讨论结论。
    records = []
    # 覆盖多头、查询/键长度不同、非32倍数通道，检查真实注意力布局与边界。
    for BH, S, T, D in [(1, 3, 5, 7), (2, 5, 9, 33), (1, 17, 19, 64)]:
        # 为Q/K/V生成独立连续32位输入，并把这三份数组交给设备；64位参考复制相同数值。
        arrays = [
            rng.normal(size=shape).astype(np.float32)
            for shape in [(BH, S, D), (BH, T, D), (BH, T, D)]
        ]
        # 创建[BH,S,D]上游梯度；主机参考与自写反向必须接收完全同一份go。
        go = rng.normal(size=(BH, S, D)).astype(np.float32)
        # 分别验证允许全部键与左上因果遮罩，不把一种模式通过推断为另一种也通过。
        for causal in [False, True]:
            # 按右侧顺序解包配套输入/状态；这些数组各自的形状和所有权不同，不能只按下标位置混用。
            q, k, v = [
                torch.tensor(a, dtype=torch.float64, requires_grad=True) for a in arrays
            ]
            # 用PyTorch主机64位Q乘转置K，并除sqrt(D)得到[BH,S,T]分数；遮罩分支再覆盖未来键。
            score = (q @ k.transpose(-1, -2)) / math.sqrt(D)
            # 启用时在归一化前遮住未来键；关闭时保留全部真实键。
            if causal:
                # 用PyTorch主机64位Q乘转置K，并除sqrt(D)得到[BH,S,T]分数；遮罩分支再覆盖未来键。
                score = score.masked_fill(
                    torch.arange(T)[None, :] > torch.arange(S)[:, None], float("-inf")
                )
            # 沿最后的键轴归一化，再乘V得到[BH,S,D]主机参考；此张量仍保留自动求导计算图。
            ref = score.softmax(-1) @ v
            # 把同形上游梯度送入主机双精度自动求导，形成独立dQ/dK/dV参考，不调用自写梯度当参考。
            ref.backward(torch.tensor(go, dtype=torch.float64))
            # 保存独立对照输出或梯度；它来自64位计算，不读取设备实际结果再当参考。
            expected = [
                ref.detach().numpy(),
                q.grad.numpy(),
                k.grad.numpy(),
                v.grad.numpy(),
            ]
            # 遍历本组真实版本，用同一输入调用后对照；版本号不自动代表更快。
            for version in range(3):
                # 为完整算子结果准备独立32位主机数组，原输入继续只读，返回后逐项对照。
                out = np.empty_like(arrays[0])
                # 为每查询LSE（Log Sum Exp，对数指数和）准备独立数组，给反向重建概率使用。
                lse = np.empty((BH, S), np.float32)
                # 经过真实C接口执行本次设备算子，传入的out等对象会被原地填写，不能用参考结果替代调用。
                lab.call(
                    "attention", version, *arrays, out, lse, BH, S, T, D, int(causal)
                )
                # 分别分配dQ/dK/dV，与原Q/K/V形状一致，不能把三种梯度写入同一存储。
                grads = [np.empty_like(a) for a in arrays]
                # 经过真实C接口执行本次设备算子，传入的out等对象会被原地填写，不能用参考结果替代调用。
                lab.call(
                    "backward", *arrays, go, out, lse, *grads, BH, S, T, D, int(causal)
                )
                # 逐一处理当前label, actual, want分工，使用本轮配套输入与期望值，不把循环次数当独立算法数量。
                for label, actual, want in zip(
                    ["O", "dQ", "dK", "dV"], [out, *grads], expected
                ):
                    # 对完整数组同时应用明确绝对/相对容差，允许浮点舍入差但不只比均值或首项。
                    np.testing.assert_allclose(actual, want, atol=2e-5, rtol=5e-5)
                    # 把当前案例的版本、形状、误差或预期拒绝落到原始记录，结论可追溯回具体输入。
                    records.append(
                        dict(
                            shape=[BH, S, T, D],
                            causal=causal,
                            forward_version=version,
                            tensor=label,
                            max_abs_error=float(np.max(np.abs(actual - want))),
                        )
                    )
    # 组织本轮结论、设备/输入/版本/原始记录，不把成功打印等同于所有条件都验证。
    result = dict(
        status="passed",
        torch=torch.__version__,
        reference="CPU float64 autograd",
        checks=len(records),
        records=records,
    )
    # 只有显式给输出路径才创建记录，默认终端演示不改磁盘；写文件采用拒绝覆盖规则。
    if args.output:
        # 只在当前作用域持有输出文件；使用x新建模式时已有记录会报错，防止覆盖历史原始数据。
        with args.output.open("x") as f:
            # 把本轮原始结构化结果写入指定新文件，不覆盖旧实验记录。
            json.dump(result, f, indent=2)
    # 把本轮原始结构化结果写入指定新文件，不覆盖旧实验记录。
    print(json.dumps({k: v for k, v in result.items() if k != "records"}, indent=2))


# 只有作为脚本直接运行才调用main；被其他脚本导入时不自动执行整套设备实验。
if __name__ == "__main__":
    # 完成本阶段明确的主机调用/记录动作；实际对象与实参见本行，不据助手存在推断设备已执行。
    main()
