#!/usr/bin/env python3
# 阅读位置：cuda_kernels/tests/verify.py
# 职责与领读：正确性入口：固定随机种子生成边界输入，通过真实C接口比较完整输出、语义不变量和预期拒绝。
# 先从调用入口追完整输入输出，再读各助手；仅展开原语句并加注释，不改变数据、容差、随机种子或算法。
"""职责：从真实C ABI调用所有版本，按float64参考检查输出、边界和预期拒绝。

固定种子 -> 创建主机输入 -> CUDA完整调用 -> NumPy双精度参考 -> 误差/语义不变量。
输出JSON含逐案例shape、版本、误差与计时；计时单次仅证明路径执行，不作性能结论。
"""
# 解析命令行选项，让版本、输入组、输出文件和采样次数由运行命令明确指定。
import argparse
# 计算共享库摘要，把验证/时间与真正执行的二进制关联，避免文档引用另一构建。
import hashlib
# 读写JSON（JavaScript Object Notation，结构化文本）证据，保留参数与逐项结果而不只打印通过。
import json
# 使用主机数学参考，如平方根与误差函数；它不替代设备端算子。
import math
# 用Path可靠拼接当前仓库位置，不要求读者从任意目录猜相对路径。
from pathlib import Path
# 读取程序参数或退出码信息；这里不是设备内存管理。
import sys
# 记录验证进程整体耗时，区别于返回的设备事件毫秒。
import time
# 提供NumPy（Python数值数组库）主机数组、64位参考与误差检查，设备算子仍由共享库执行。
import numpy as np
# 引入本目录真实C接口包装Lab，让演示、验证与基准共用同一条设备调用。
from lab import Lab


# 函数领读：stable。x为主机矩阵，scale先乘输入；用64位稳定指数计算每行概率参考，输入不原地修改。
def stable(x, scale=1):
    # 先以64位计算当前缩放分数/仿射参考，保持输出轴顺序；输入数据仍不原地修改。
    z = x.astype(np.float64) * scale
    # 沿每行列轴求最大值，并保留轴维以广播；大分数先减它再取指数，避免溢出。
    m = z.max(axis=-1, keepdims=True)
    # 对已中心化分数取指数，再用同行总和归一化；这是主机64位参考，不是设备算法。
    e = np.exp(z - m)
    # 交回每行归一化的64位主机概率；分母沿最后列轴求和并广播。
    return e / e.sum(axis=-1, keepdims=True)


# 函数领读：attention_ref。q/k/v为主机数组，causal选择左上遮罩；返回64位O、每行LSE与概率，供不同设备实现独立对照。
def attention_ref(q, k, v, causal=False):
    # 先以64位计算当前缩放分数/仿射参考，保持输出轴顺序；输入数据仍不原地修改。
    z = (
        q.astype(np.float64)
        @ k.astype(np.float64).swapaxes(-1, -2)
        / math.sqrt(q.shape[-1])
    )
    # 启用时在归一化前遮住未来键；关闭时保留全部真实键。
    if causal:
        # 按查询/键位置关系把未来分数置负无穷，保持与设备左上因果定义一致。
        z = np.where(
            np.arange(k.shape[1])[None, :] <= np.arange(q.shape[1])[:, None], z, -np.inf
        )
    # 沿每行列轴求最大值，并保留轴维以广播；大分数先减它再取指数，避免溢出。
    m = z.max(-1, keepdims=True)
    # 对已中心化分数取指数，再用同行总和归一化；这是主机64位参考，不是设备算法。
    e = np.exp(z - m)
    # 按行把指数相加且保留长度为1的列轴，后面用广播给每列除同一个分母。
    d = e.sum(-1, keepdims=True)
    # 同时返回加权O、每行LSE与完整主机概率，给前向/反向不同检查使用。
    return e / d @ v.astype(np.float64), (m + np.log(d)).squeeze(-1), e / d


# 函数领读：dropout_mask。shape/p/seed定义与设备同一索引哈希；返回0或1/(1-p)乘子，方便按相同掩码核对融合前后。
def dropout_mask(shape, p, seed):
    # 与设备索引哈希逐位一致；uint64中间量后手动截32位，避免NumPy溢出警告。
    # 建立或截断逐元素索引哈希的位模式；固定32位规则必须与设备代码相同，不能改成另一随机发生器。
    h = np.arange(np.prod(shape), dtype=np.uint64) ^ seed
    # 以固定字宽哈希规则更新位模式，和设备索引发生器逐步一致；不是另抽一份随机掩码。
    h ^= h >> 16
    # 建立或截断逐元素索引哈希的位模式；固定32位规则必须与设备代码相同，不能改成另一随机发生器。
    h = (h * 0x7FEB352D) & 0xFFFFFFFF
    # 以固定字宽哈希规则更新位模式，和设备索引发生器逐步一致；不是另抽一份随机掩码。
    h ^= h >> 15
    # 建立或截断逐元素索引哈希的位模式；固定32位规则必须与设备代码相同，不能改成另一随机发生器。
    h = (h * 0x846CA68B) & 0xFFFFFFFF
    # 以固定字宽哈希规则更新位模式，和设备索引发生器逐步一致；不是另抽一份随机掩码。
    h ^= h >> 16
    # 把保留判定还原输入形状并除1-p；返回乘子，不和原输入原地混写。
    return ((h >> 8) / 16777216 >= p).reshape(shape) / (1 - p)


# 函数领读：run。lab是真实设备接口，groups选验证组；固定种子，返回逐案例记录，不把单次验证时间当性能排名。
def run(lab, groups):
    # 固定随机种子20261101，所有版本看到相同规则的主机输入；不是控制GPU调度或功耗。
    rng = np.random.default_rng(20261101)
    # 收集逐案例原始记录，先保留输入/版本/误差/时间，再讨论结论。
    records = []

    # 函数领读：check。actual/expected为完整输出与参考，atol/rtol明确误差约定；不通过立即抛断言，通过才把误差和形状记入记录。
    def check(
        family,
        version,
        shape,
        actual,
        expected,
        ms,
        atol=3e-6,
        rtol=4e-5,
        case="random",
    ):
        # 计算完整actual与expected的最大绝对差，保持64位比较，不能仅看首项误差。
        error = float(np.max(np.abs(actual.astype(np.float64) - expected), initial=0))
        # 对完整数组同时应用明确绝对/相对容差，允许浮点舍入差但不只比均值或首项。
        np.testing.assert_allclose(
            actual,
            expected,
            atol=atol,
            rtol=rtol,
            err_msg=f"{family} V{version} {shape} {case}",
        )
        # 把当前案例的版本、形状、误差或预期拒绝落到原始记录，结论可追溯回具体输入。
        records.append(
            dict(
                family=family,
                version=version,
                shape=list(shape),
                case=case,
                max_abs_error=error,
                ms=ms,
            )
        )

    # 函数领读：reject。fn是故意非法参数调用；必须抛运行错误才记为预期拒绝，没有失败反而报错，避免未检查路径被算通过。
    def reject(family, case, fn):
        # 把故意失败的调用/解析放在明确异常边界，区分预期拒绝与实现意外错误。
        try:
            # 执行这个故意非法的真实API调用；后面的except只有收到预期RuntimeError才会记录为通过。
            fn()
        except RuntimeError as e:
            # 把当前案例的版本、形状、误差或预期拒绝落到原始记录，结论可追溯回具体输入。
            records.append(dict(family=family, case=case, expected_rejection=str(e)))
        else:
            # 把实际失败以非零路径明确暴露，保存的结果不会把这个案例悄悄算作通过。
            raise AssertionError("expected rejection: " + case)

    # 函数领读：rand。shape明确输入尺寸，用当前固定随机发生器创建32位连续浮点主机输入，不在设备侧随机生成。
    def rand(shape):
        # 将当前助手结果交回调用者；资源由创建它的对象/作用域持有，不额外启动设备计算。
        return rng.normal(size=shape).astype(np.float32)

    # 只执行选中的功能组，未选择分组不冒充已经验证。
    if "reduce" in groups:
        # 按列数/长度选择边界案例，覆盖极小、线程块附近、向量尾部与容量上限。
        for n in [
            0,
            1,
            2,
            3,
            31,
            32,
            33,
            255,
            256,
            257,
            511,
            512,
            513,
            1023,
            1024,
            1025,
            65539,
            1048583,
        ]:
            # 让同一长度分别用随机、全1、正负相消等可辨认模式，不能只靠一种数据证明尾部。
            for case in ["random", "ones", "cancellation"]:
                # 为当前阶段保存独立的x；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
                x = rand((n,)) if case == "random" else np.ones(n, np.float32)
                # 按当前条件选择真实路径：case == 'cancellation'；分支只决定本阶段任务，不自动证明未执行分支。
                if case == "cancellation":
                    # 为当前阶段保存独立的x[::2]；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
                    x[::2] = -1
                # 计算当前输入/参数对应的独立主机参考，最后比较完整输出，不能只看首项或均值。
                ref = np.sum(x, dtype=np.float64)
                # 为当前阶段保存独立的tol；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
                tol = 2e-6 * max(1, float(np.abs(x).sum(dtype=np.float64)))
                # 遍历本组真实版本，用同一输入调用后对照；版本号不自动代表更快。
                for v in range(8):
                    # 为完整算子结果准备独立32位主机数组，原输入继续只读，返回后逐项对照。
                    out = np.empty(1, np.float32)
                    # 通过真实C接口执行当前算子，并接收每次设备事件毫秒列表；输出数组也在该调用中填写。
                    ms = lab.call("reduce", v, x, n, out)
                    # 将本次设备完整输出与对应64位参考交给检查，并按实际输入记录误差与执行样本。
                    check("reduce", v, (n,), out, ref, ms, atol=tol, rtol=0, case=case)
        # 为当前阶段保存独立的x；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
        x = rand((1,))
        # 经过真实C接口执行本次设备算子，传入的out等对象会被原地填写，不能用参考结果替代调用。
        reject("reduce", "negative size", lambda: lab.call("reduce", 0, x, -1, x))
    # 只执行选中的功能组，未选择分组不冒充已经验证。
    if "gemm" in groups:
        # 枚举方阵与长方形、非整除K片形状，防止小方阵掩盖行列/尾部错误。
        for M, N, K in [
            (1, 1, 1),
            (2, 3, 5),
            (7, 9, 3),
            (16, 16, 16),
            (17, 19, 17),
            (31, 33, 15),
            (64, 64, 32),
            (65, 67, 33),
            (127, 129, 63),
        ]:
            # 按右侧顺序解包配套输入/状态；这些数组各自的形状和所有权不同，不能只按下标位置混用。
            a, b, c = rand((M, K)), rand((K, N)), rand((M, N))
            # 逐一处理当前alpha, beta分工，使用本轮配套输入与期望值，不把循环次数当独立算法数量。
            for alpha, beta in [(1, 0), (0.75, -0.5), (0, 1)]:
                # 计算当前输入/参数对应的独立主机参考，最后比较完整输出，不能只看首项或均值。
                ref = alpha * (
                    a.astype(np.float64) @ b.astype(np.float64)
                ) + beta * c.astype(np.float64)
                # 遍历本组真实版本，用同一输入调用后对照；版本号不自动代表更快。
                for v in range(9):
                    # 为完整算子结果准备独立32位主机数组，原输入继续只读，返回后逐项对照。
                    out = np.empty_like(c)
                    # 通过真实C接口执行当前算子，并接收每次设备事件毫秒列表；输出数组也在该调用中填写。
                    ms = lab.call("gemm", v, a, b, c, out, M, N, K, alpha, beta)
                    # 将本次设备完整输出与对应64位参考交给检查，并按实际输入记录误差与执行样本。
                    check(
                        "gemm",
                        v,
                        (M, N, K),
                        out,
                        ref,
                        ms,
                        atol=6e-5,
                        case=f"alpha={alpha},beta={beta}",
                    )
    # 只执行选中的功能组，未选择分组不冒充已经验证。
    if "softmax" in groups or "online" in groups:
        # 按功能组选择独立输入与验证策略，稳定与在线归一化仍共用真实C入口。
        for family in ["softmax", "online"]:
            # 只执行选中的功能组，未选择分组不冒充已经验证。
            if family not in groups:
                # 当前组合不符合已声明的选择/容量条件，跳过这一组合；对应拒绝或其他版本仍单独检查。
                continue
            # 按列数/长度选择边界案例，覆盖极小、线程块附近、向量尾部与容量上限。
            for n in [
                1,
                2,
                3,
                7,
                31,
                32,
                33,
                127,
                255,
                256,
                257,
                1023,
                1024,
                1025,
                4096,
                8191,
                8192,
                8193,
            ]:
                # 为当前阶段保存独立的x；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
                x = rand((3, n))
                # 有意增加大正/负偏移或改相消模式，检验稳定性/尾部，输入对所有版本保持同条件。
                x[0] += 1000
                # 有意增加大正/负偏移或改相消模式，检验稳定性/尾部，输入对所有版本保持同条件。
                x[1] -= 1000
                # 为当前阶段保存独立的x[2]；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
                x[2] = 10000
                # 分别使用正、负、零输入缩放，确认最大值也来自缩放后的分数。
                for scale in [1, -0.75, 0]:
                    # 计算当前输入/参数对应的独立主机参考，最后比较完整输出，不能只看首项或均值。
                    ref = stable(x, scale)
                    # 遍历本组真实版本，用同一输入调用后对照；版本号不自动代表更快。
                    for v in range(5):
                        # 固定缓存版本对超限行明确跳过有效计算，另设拒绝案例；其他算法照常验证此尺寸。
                        if n > 8192 and (
                            (family == "softmax" and v == 4)
                            or (family == "online" and v == 3)
                        ):
                            # 当前组合不符合已声明的选择/容量条件，跳过这一组合；对应拒绝或其他版本仍单独检查。
                            continue
                        # 为完整算子结果准备独立32位主机数组，原输入继续只读，返回后逐项对照。
                        out = np.empty_like(x)
                        # 通过真实C接口执行当前算子，并接收每次设备事件毫秒列表；输出数组也在该调用中填写。
                        ms = lab.call(
                            "softmax", int(family == "online"), v, x, out, 3, n, scale
                        )
                        # 将本次设备完整输出与对应64位参考交给检查，并按实际输入记录误差与执行样本。
                        check(family, v, x.shape, out, ref, ms, case=f"scale={scale}")
                        # 对完整数组同时应用明确绝对/相对容差，允许浮点舍入差但不只比均值或首项。
                        np.testing.assert_allclose(
                            out.sum(-1),
                            1,
                            atol=4e-6,
                            rtol=0,
                            err_msg=f"{family} V{v}, n={n}, scale={scale}",
                        )
                        # 检查本案例的语义不变量或登记一致性；失败立即退出，不用更多通过数量掩盖它。
                        assert np.isfinite(out).all() and (out >= 0).all()
            # 为当前阶段保存独立的x；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
            x = rand((1, 8193))
            # 为当前阶段保存独立的v；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
            v = 3 if family == "online" else 4
            # 经过真实C接口执行本次设备算子，传入的out等对象会被原地填写，不能用参考结果替代调用。
            reject(
                family,
                "capacity exceeded",
                lambda: lab.call(
                    "softmax",
                    int(family == "online"),
                    v,
                    x,
                    np.empty_like(x),
                    1,
                    8193,
                    1,
                ),
            )
        # 只执行选中的功能组，未选择分组不冒充已经验证。
        if "online" in groups:
            # 为当前阶段保存独立的rows；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
            rows = lab.info()["sms"] * 4 + 3
            # 为当前阶段保存独立的x；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
            x = rand((rows, 9))
            # 为完整算子结果准备独立32位主机数组，原输入继续只读，返回后逐项对照。
            out = np.empty_like(x)
            # 通过真实C接口执行当前算子，并接收每次设备事件毫秒列表；输出数组也在该调用中填写。
            ms = lab.call("softmax", 1, 4, x, out, rows, 9, 1)
            # 将本次设备完整输出与对应64位参考交给检查，并按实际输入记录误差与执行样本。
            check(
                "online", 4, x.shape, out, stable(x), ms, case="grid stride second row"
            )
    # 只执行选中的功能组，未选择分组不冒充已经验证。
    if "fusion" in groups:
        # 逐一处理当前rows, n分工，使用本轮配套输入与期望值，不把循环次数当独立算法数量。
        for rows, n in [(1, 1), (3, 7), (5, 33), (2, 256), (3, 1025)]:
            # 按右侧顺序解包配套输入/状态；这些数组各自的形状和所有权不同，不能只按下标位置混用。
            x, w, b = rand((rows, n)), rand((n,)), rand((n,))
            # 遍历本组真实版本，用同一输入调用后对照；版本号不自动代表更快。
            for version in range(8):
                # 在入口通常是命令解析器，在运算内可表示概率/系数；按当前语句右侧含义读，不能仅凭变量名字。
                p = 0.25 if version in [4, 5] else -0.75
                # 为完整算子结果准备独立32位主机数组，原输入继续只读，返回后逐项对照。
                out = np.empty_like(x)
                # 通过真实C接口执行当前算子，并接收每次设备事件毫秒列表；输出数组也在该调用中填写。
                ms = lab.call("fusion", version, x, w, b, out, rows, n, p, 12345)
                # 按当前条件选择真实路径：version < 4；分支只决定本阶段任务，不自动证明未执行分支。
                if version < 4:
                    # 先以64位计算当前缩放分数/仿射参考，保持输出轴顺序；输入数据仍不原地修改。
                    z = x.astype(np.float64) + b
                    # 计算当前输入/参数对应的独立主机参考，最后比较完整输出，不能只看首项或均值。
                    ref = (
                        np.maximum(z, 0)
                        if version < 2
                        else 0.5 * z * (1 + np.vectorize(math.erf)(z / math.sqrt(2)))
                    )
                # 按当前条件选择真实路径：version < 6；分支只决定本阶段任务，不自动证明未执行分支。
                elif version < 6:
                    # 先以64位计算当前缩放分数/仿射参考，保持输出轴顺序；输入数据仍不原地修改。
                    z = x.astype(np.float64)
                    # 主机参考对整行求均值，保留行轴以便广播；不是每线程自己那几列的均值。
                    mean = z.mean(-1, keepdims=True)
                    # 计算当前输入/参数对应的独立主机参考，最后比较完整输出，不能只看首项或均值。
                    ref = (
                        (z - mean)
                        / np.sqrt(((z - mean) ** 2).mean(-1, keepdims=True) + 1e-5)
                        * w
                        + b
                    ) * dropout_mask(x.shape, p, 12345)
                else:
                    # 计算当前输入/参数对应的独立主机参考，最后比较完整输出，不能只看首项或均值。
                    ref = stable(x, p)
                # 将本次设备完整输出与对应64位参考交给检查，并按实际输入记录误差与执行样本。
                check("fusion", version, x.shape, out, ref, ms, atol=1e-5)
        # 为当前阶段保存独立的x；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
        x = rand((2, 33))
        # 为当前阶段保存独立的w；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
        w = np.ones(33, np.float32)
        # 为当前阶段保存独立的b；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
        b = np.zeros(33, np.float32)
        # 检查不同丢弃率边界，保留同一seed逐项比较，概率与缩放语义不能混用。
        for p in [0, 0.9]:
            # 为当前阶段保存独立的a；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
            a = np.empty_like(x)
            # 为当前阶段保存独立的z；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
            z = np.empty_like(x)
            # 经过真实C接口执行本次设备算子，传入的out等对象会被原地填写，不能用参考结果替代调用。
            lab.call("fusion", 4, x, w, b, a, 2, 33, p, 123)
            # 经过真实C接口执行本次设备算子，传入的out等对象会被原地填写，不能用参考结果替代调用。
            lab.call("fusion", 5, x, w, b, z, 2, 33, p, 123)
            # 成对路径使用同一掩码/定义时逐元素精确对照，避免随机差异掩盖接线问题。
            np.testing.assert_array_equal(a, z)
        # 经过真实C接口执行本次设备算子，传入的out等对象会被原地填写，不能用参考结果替代调用。
        reject("fusion", "p=1", lambda: lab.call("fusion", 5, x, w, b, z, 2, 33, 1, 0))
    # 只执行选中的功能组，未选择分组不冒充已经验证。
    if "attention" in groups:
        # 覆盖多头、查询/键长度不同、非32倍数通道，检查真实注意力布局与边界。
        for BH, S, T, D in [
            (1, 1, 1, 1),
            (1, 3, 5, 7),
            (2, 7, 19, 33),
            (1, 17, 31, 64),
            (2, 19, 17, 128),
            (1, 4, 33, 96),
            (1, 33, 65, 32),
        ]:
            # 按右侧顺序解包配套输入/状态；这些数组各自的形状和所有权不同，不能只按下标位置混用。
            q, k, v = rand((BH, S, D)), rand((BH, T, D)), rand((BH, T, D))
            # 分别验证允许全部键与左上因果遮罩，不把一种模式通过推断为另一种也通过。
            for causal in [False, True]:
                # 按右侧顺序解包配套输入/状态；这些数组各自的形状和所有权不同，不能只按下标位置混用。
                ref, ls, _ = attention_ref(q, k, v, causal)
                # 遍历本组真实版本，用同一输入调用后对照；版本号不自动代表更快。
                for version in range(3):
                    # 为完整算子结果准备独立32位主机数组，原输入继续只读，返回后逐项对照。
                    out = np.empty_like(q)
                    # 为每查询LSE（Log Sum Exp，对数指数和）准备独立数组，给反向重建概率使用。
                    lse = np.empty((BH, S), np.float32)
                    # 通过真实C接口执行当前算子，并接收每次设备事件毫秒列表；输出数组也在该调用中填写。
                    ms = lab.call(
                        "attention",
                        version,
                        q,
                        k,
                        v,
                        out,
                        lse,
                        BH,
                        S,
                        T,
                        D,
                        int(causal),
                    )
                    # 将本次设备完整输出与对应64位参考交给检查，并按实际输入记录误差与执行样本。
                    check(
                        "attention",
                        version,
                        (BH, S, T, D),
                        out,
                        ref,
                        ms,
                        atol=8e-6,
                        case=f"causal={causal}",
                    )
                    # 对完整数组同时应用明确绝对/相对容差，允许浮点舍入差但不只比均值或首项。
                    np.testing.assert_allclose(lse, ls, atol=1e-5, rtol=1e-5)
        # 相同分数和大分数都不应让exp溢出；尾部query不足4条覆盖无效warp。
        # 让同一长度分别用随机、全1、正负相消等可辨认模式，不能只靠一种数据证明尾部。
        for case in ["equal", "large"]:
            # 为当前阶段保存独立的q；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
            q = np.full((1, 5, 7), 1000 if case == "large" else 0, np.float32)
            # 为当前阶段保存独立的k；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
            k = np.full((1, 19, 7), 1000 if case == "large" else 0, np.float32)
            # 为当前阶段保存独立的v；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
            v = rand(k.shape)
            # 按右侧顺序解包配套输入/状态；这些数组各自的形状和所有权不同，不能只按下标位置混用。
            ref, ls, _ = attention_ref(q, k, v)
            # 遍历本组真实版本，用同一输入调用后对照；版本号不自动代表更快。
            for version in range(3):
                # 为完整算子结果准备独立32位主机数组，原输入继续只读，返回后逐项对照。
                out = np.empty_like(q)
                # 为每查询LSE（Log Sum Exp，对数指数和）准备独立数组，给反向重建概率使用。
                lse = np.empty((1, 5), np.float32)
                # 通过真实C接口执行当前算子，并接收每次设备事件毫秒列表；输出数组也在该调用中填写。
                ms = lab.call("attention", version, q, k, v, out, lse, 1, 5, 19, 7, 0)
                # 将本次设备完整输出与对应64位参考交给检查，并按实际输入记录误差与执行样本。
                check(
                    "attention",
                    version,
                    (1, 5, 19, 7),
                    out,
                    ref,
                    ms,
                    atol=1e-5,
                    case=case,
                )
    # 只执行选中的功能组，未选择分组不冒充已经验证。
    if "backward" in groups:
        # 覆盖多头、查询/键长度不同、非32倍数通道，检查真实注意力布局与边界。
        for BH, S, T, D in [(1, 1, 1, 1), (1, 3, 5, 7), (2, 5, 9, 33)]:
            # 按右侧顺序解包配套输入/状态；这些数组各自的形状和所有权不同，不能只按下标位置混用。
            q, k, v = rand((BH, S, D)), rand((BH, T, D)), rand((BH, T, D))
            # 为当前阶段保存独立的go；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
            go = rand(q.shape)
            # 分别验证允许全部键与左上因果遮罩，不把一种模式通过推断为另一种也通过。
            for causal in [False, True]:
                # 按右侧顺序解包配套输入/状态；这些数组各自的形状和所有权不同，不能只按下标位置混用。
                ref, ls, p = attention_ref(q, k, v, causal)
                # 为当前阶段保存独立的dp；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
                dp = go.astype(np.float64) @ v.astype(np.float64).swapaxes(-1, -2)
                # 为当前阶段保存独立的ds；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
                ds = p * (dp - (p * dp).sum(-1, keepdims=True))
                # 为当前阶段保存独立的refs；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
                refs = [
                    ds @ k / math.sqrt(D),
                    ds.swapaxes(-1, -2) @ q / math.sqrt(D),
                    p.swapaxes(-1, -2) @ go,
                ]
                # 逐一处理当前forward分工，使用本轮配套输入与期望值，不把循环次数当独立算法数量。
                for forward in range(3):
                    # 为完整算子结果准备独立32位主机数组，原输入继续只读，返回后逐项对照。
                    out = np.empty_like(q)
                    # 为每查询LSE（Log Sum Exp，对数指数和）准备独立数组，给反向重建概率使用。
                    lse = np.empty((BH, S), np.float32)
                    # 经过真实C接口执行本次设备算子，传入的out等对象会被原地填写，不能用参考结果替代调用。
                    lab.call(
                        "attention",
                        forward,
                        q,
                        k,
                        v,
                        out,
                        lse,
                        BH,
                        S,
                        T,
                        D,
                        int(causal),
                    )
                    # 分别分配dQ/dK/dV，与原Q/K/V形状一致，不能把三种梯度写入同一存储。
                    grads = [np.empty_like(q), np.empty_like(k), np.empty_like(v)]
                    # 通过真实C接口执行当前算子，并接收每次设备事件毫秒列表；输出数组也在该调用中填写。
                    ms = lab.call(
                        "backward",
                        q,
                        k,
                        v,
                        go,
                        out,
                        lse,
                        *grads,
                        BH,
                        S,
                        T,
                        D,
                        int(causal),
                    )
                    # 逐一处理当前name, actual, expected分工，使用本轮配套输入与期望值，不把循环次数当独立算法数量。
                    for name, actual, expected in zip(["dQ", "dK", "dV"], grads, refs):
                        # 将本次设备完整输出与对应64位参考交给检查，并按实际输入记录误差与执行样本。
                        check(
                            "backward",
                            0,
                            (BH, S, T, D),
                            actual,
                            expected,
                            ms,
                            atol=1e-5,
                            case=f"{name},forward={forward},causal={causal}",
                        )
    # 只执行选中的功能组，未选择分组不冒充已经验证。
    if "decode" in groups or "paged" in groups:
        # 逐一处理当前BH, T, D分工，使用本轮配套输入与期望值，不把循环次数当独立算法数量。
        for BH, T, D in [(1, 1, 1), (2, 7, 33), (1, 33, 128), (2, 65, 7), (1, 129, 64)]:
            # 按右侧顺序解包配套输入/状态；这些数组各自的形状和所有权不同，不能只按下标位置混用。
            q, k, v = rand((BH, 1, D)), rand((BH, T, D)), rand((BH, T, D))
            # 按右侧顺序解包配套输入/状态；这些数组各自的形状和所有权不同，不能只按下标位置混用。
            ref, _, _ = attention_ref(q, k, v)
            # 只执行选中的功能组，未选择分组不冒充已经验证。
            if "decode" in groups:
                # 改变分段数，含多于历史项数的空段，检验尺度合并与空单位元。
                for splits in [1, 2, 4, 16]:
                    # 为完整算子结果准备独立32位主机数组，原输入继续只读，返回后逐项对照。
                    out = np.empty_like(q)
                    # 通过真实C接口执行当前算子，并接收每次设备事件毫秒列表；输出数组也在该调用中填写。
                    ms = lab.call("decode", q, k, v, out, BH, T, D, splits)
                    # 将本次设备完整输出与对应64位参考交给检查，并按实际输入记录误差与执行样本。
                    check(
                        "decode",
                        0,
                        (BH, T, D),
                        out,
                        ref,
                        ms,
                        atol=1e-5,
                        case=f"splits={splits}",
                    )
            # 只执行选中的功能组，未选择分组不冒充已经验证。
            if "paged" in groups:
                # 改变页长，让尾页不整除并打乱物理页，区别寻址计算与连续布局。
                for page_size in [1, 4, 16]:
                    # 向上计算每头逻辑页数，尾页可不足page_size，不把填充算历史。
                    pages = (T + page_size - 1) // page_size
                    # 确定物理页总数并额外留未用页，测试能区分逻辑页与真实存储位置。
                    physical = BH * pages + 3
                    # 建立每头逻辑页到乱序物理页的整数映射，后面K/V装配必须共用这份页表。
                    table = (
                        rng.permutation(physical)[: BH * pages]
                        .astype(np.int32)
                        .reshape(BH, pages)
                    )
                    # 物理键缓存按乱序页表装入；未用位置放非数值是故意检测误读，不是合法逻辑输入。
                    pk = np.full((physical, page_size, D), np.nan, np.float32)
                    # 物理值缓存与K使用同一页表逐位置配对，否则权重会取到另一条内容。
                    pv = pk.copy()
                    # 按当前批次/历史位置逐项装配乱序物理缓存，确保K/V配对；这是主机测试准备。
                    for bh in range(BH):
                        # 按当前批次/历史位置逐项装配乱序物理缓存，确保K/V配对；这是主机测试准备。
                        for t in range(T):
                            # 故意将指定页表项改到合法范围外，只用于验证拒绝路径，不送入有效数值比较。
                            pk[table[bh, t // page_size], t % page_size] = k[bh, t]
                            # 故意将指定页表项改到合法范围外，只用于验证拒绝路径，不送入有效数值比较。
                            pv[table[bh, t // page_size], t % page_size] = v[bh, t]
                    # 为完整算子结果准备独立32位主机数组，原输入继续只读，返回后逐项对照。
                    out = np.empty_like(q)
                    # 通过真实C接口执行当前算子，并接收每次设备事件毫秒列表；输出数组也在该调用中填写。
                    ms = lab.call(
                        "paged", q, pk, pv, table, out, BH, T, D, page_size, physical
                    )
                    # 将本次设备完整输出与对应64位参考交给检查，并按实际输入记录误差与执行样本。
                    check(
                        "paged",
                        0,
                        (BH, T, D),
                        out,
                        ref,
                        ms,
                        atol=1e-5,
                        case=f"page_size={page_size}",
                    )
                    # 复制并故意破坏一项页号，确认API在设备启动前拒绝越界映射。
                    bad = table.copy()
                    # 为当前阶段保存独立的bad[0, 0]；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
                    bad[0, 0] = physical
                    # 经过真实C接口执行本次设备算子，传入的out等对象会被原地填写，不能用参考结果替代调用。
                    reject(
                        "paged",
                        "invalid physical page",
                        lambda: lab.call(
                            "paged", q, pk, pv, bad, out, BH, T, D, page_size, physical
                        ),
                    )
    # 空矩阵没有本实验定义的逐行统计量，除reduce外统一启动前拒绝。
    # 为当前阶段保存独立的tiny；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
    tiny = np.ones(1, np.float32)
    # 为当前阶段保存独立的output；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
    output = np.empty(1, np.float32)
    # 为当前阶段保存独立的invalid；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
    invalid = {
        "gemm": lambda: lab.call("gemm", 0, tiny, tiny, tiny, output, 0, 1, 1, 1, 0),
        "softmax": lambda: lab.call("softmax", 0, 0, tiny, output, 1, 0, 1),
        "online": lambda: lab.call("softmax", 1, 0, tiny, output, 0, 1, 1),
        "fusion": lambda: lab.call("fusion", 0, tiny, tiny, tiny, output, 0, 1, 0, 0),
        "attention": lambda: lab.call(
            "attention", 0, tiny, tiny, tiny, output, output, 1, 0, 1, 1, 0
        ),
        "backward": lambda: lab.call(
            "backward",
            tiny,
            tiny,
            tiny,
            tiny,
            tiny,
            tiny,
            output,
            output,
            output,
            1,
            1,
            0,
            1,
            0,
        ),
        "decode": lambda: lab.call("decode", tiny, tiny, tiny, output, 1, 0, 1, 1),
        "paged": lambda: lab.call(
            "paged", tiny, tiny, tiny, np.zeros(1, np.int32), output, 1, 0, 1, 1, 1
        ),
    }
    # 逐一处理当前family, fn分工，使用本轮配套输入与期望值，不把循环次数当独立算法数量。
    for family, fn in invalid.items():
        # 只执行选中的功能组，未选择分组不冒充已经验证。
        if family in groups:
            # 故意构造非法参数，并要求真实API拒绝；它与有效输入的数值检查是两类证据。
            reject(family, "empty matrix", fn)
    # 只执行选中的功能组，未选择分组不冒充已经验证。
    if "attention" in groups:
        # 经过真实C接口执行本次设备算子，传入的out等对象会被原地填写，不能用参考结果替代调用。
        reject(
            "attention",
            "D exceeds 128",
            lambda: lab.call(
                "attention", 2, tiny, tiny, tiny, output, output, 1, 1, 1, 129, 0
            ),
        )
    # 只执行选中的功能组，未选择分组不冒充已经验证。
    if "reduce" in groups:
        # 经过真实C接口执行本次设备算子，传入的out等对象会被原地填写，不能用参考结果替代调用。
        reject(
            "reduce", "invalid version", lambda: lab.call("reduce", 8, tiny, 1, output)
        )
    # 交回逐案例完整记录，汇总数字不能替代这些原始输入/误差信息。
    return records


# 函数领读：main。解析命令、准备当前任务、执行并打印/保存结果；只有这里承担脚本入口调度，助手不能冒充完整运行。
def main():
    # 构造命令解析器与说明，帮助初学者从--help看清输出/库路径/分组的意义。
    parser = argparse.ArgumentParser(description=__doc__)
    # 登记这一命令选项的类型/默认值/允许范围，让命令可按组与版本复现，不写死另一套参数。
    parser.add_argument("--library")
    # 登记这一命令选项的类型/默认值/允许范围，让命令可按组与版本复现，不写死另一套参数。
    parser.add_argument("--output", type=Path)
    # 登记这一命令选项的类型/默认值/允许范围，让命令可按组与版本复现，不写死另一套参数。
    parser.add_argument(
        "--group",
        choices=[
            "reduce",
            "gemm",
            "softmax",
            "online",
            "fusion",
            "attention",
            "backward",
            "decode",
            "paged",
        ],
        action="append",
    )
    # 解析用户明确传入的选项，后续使用这一份配置，不各函数另写一套默认参数。
    args = parser.parse_args()
    # 创建已声明C签名的真实设备调用对象，不用主机参考代替实际被测程序。
    lab = Lab(args.library)
    # 记录验证进程的主机墙钟起点；它和单个算子设备事件毫秒含义不同。
    started = time.time()
    # 选择真正要运行的验证组，未指定时走完整默认组，不仅检查文件是否存在。
    groups = args.group or [
        "reduce",
        "gemm",
        "softmax",
        "online",
        "fusion",
        "attention",
        "backward",
        "decode",
        "paged",
    ]
    # 收集逐案例原始记录，先保留输入/版本/误差/时间，再讨论结论。
    records = run(lab, groups)
    # 组织本轮结论、设备/输入/版本/原始记录，不把成功打印等同于所有条件都验证。
    result = dict(
        status="passed",
        device=lab.info(),
        seed=20261101,
        groups=groups,
        checks=len(records),
        elapsed_seconds=time.time() - started,
        library_sha256=hashlib.sha256(lab.path.read_bytes()).hexdigest(),
        numpy=np.__version__,
        records=records,
    )
    # 只有显式给输出路径才创建记录，默认终端演示不改磁盘；写文件采用拒绝覆盖规则。
    if args.output:
        # 完成本阶段明确的主机调用/记录动作；实际对象与实参见本行，不据助手存在推断设备已执行。
        args.output.parent.mkdir(parents=True, exist_ok=True)
        # 只在当前作用域持有输出文件；使用x新建模式时已有记录会报错，防止覆盖历史原始数据。
        with args.output.open("x") as f:
            # 把本轮原始结构化结果写入指定新文件，不覆盖旧实验记录。
            json.dump(result, f, ensure_ascii=False, indent=2)
    # 把本轮原始结构化结果写入指定新文件，不覆盖旧实验记录。
    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "records"},
            ensure_ascii=False,
            indent=2,
        )
    )


# 只有作为脚本直接运行才调用main；被其他脚本导入时不自动执行整套设备实验。
if __name__ == "__main__":
    # 完成本阶段明确的主机调用/记录动作；实际对象与实参见本行，不据助手存在推断设备已执行。
    main()
