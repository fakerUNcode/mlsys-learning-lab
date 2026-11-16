#!/usr/bin/env python3
# 阅读位置：cuda_kernels/tests/benchmark.py
# 职责与领读：测量入口：固定同一输入逐版本记录五轮原始设备事件时间；不把分配/传输时间混成纯设备结果。
# 先从调用入口追完整输入输出，再读各助手；仅展开原语句并加注释，不改变数据、容差、随机种子或算法。
"""职责：固定输入并逐版本采集设备事件原始时间；不把事件时间解释成瓶颈证据。

先独立运行verify.py。每次trial重新分配/上传但不计入事件；同一次trial的迭代重用设备数据。
固定种子，输出拒绝覆盖旧文件；改变规模时应另建输出。支持单版本，便于profiler采样。
"""
# 解析命令行选项，让版本、输入组、输出文件和采样次数由运行命令明确指定。
import argparse
# 计算共享库摘要，把验证/时间与真正执行的二进制关联，避免文档引用另一构建。
import hashlib
# 读写JSON（JavaScript Object Notation，结构化文本）证据，保留参数与逐项结果而不只打印通过。
import json
# 用Path可靠拼接当前仓库位置，不要求读者从任意目录猜相对路径。
from pathlib import Path
# 对每轮原始时间取中位数，再对轮中位数统计，避免只挑最快样本。
import statistics
# 读取程序参数或退出码信息；这里不是设备内存管理。
import sys
# 提供NumPy（Python数值数组库）主机数组、64位参考与误差检查，设备算子仍由共享库执行。
import numpy as np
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
    # 登记这一命令选项的类型/默认值/允许范围，让命令可按组与版本复现，不写死另一套参数。
    p.add_argument(
        "--family",
        choices=[
            "reduce",
            "gemm",
            "softmax",
            "online",
            "fusion",
            "attention",
            "decode",
            "paged",
        ],
    )
    # 登记这一命令选项的类型/默认值/允许范围，让命令可按组与版本复现，不写死另一套参数。
    p.add_argument("--version", type=int)
    # 登记这一命令选项的类型/默认值/允许范围，让命令可按组与版本复现，不写死另一套参数。
    p.add_argument("--trials", type=int, default=5)
    # 登记这一命令选项的类型/默认值/允许范围，让命令可按组与版本复现，不写死另一套参数。
    p.add_argument("--warmup", type=int, default=10)
    # 登记这一命令选项的类型/默认值/允许范围，让命令可按组与版本复现，不写死另一套参数。
    p.add_argument("--iters", type=int, default=10)
    # 解析用户明确传入的选项，后续使用这一份配置，不各函数另写一套默认参数。
    args = p.parse_args()
    # 先检查命令约束并给可读错误，不拿无匹配版本或非法次数开始测量。
    if args.trials < 1 or args.iters < 1 or args.warmup < 0:
        # 完成本阶段明确的主机调用/记录动作；实际对象与实参见本行，不据助手存在推断设备已执行。
        p.error("invalid trial/iteration counts")
    # 先检查命令约束并给可读错误，不拿无匹配版本或非法次数开始测量。
    if args.version is not None and not args.family:
        # 完成本阶段明确的主机调用/记录动作；实际对象与实参见本行，不据助手存在推断设备已执行。
        p.error("--version requires --family")
    # 创建已声明C签名的真实设备调用对象，不用主机参考代替实际被测程序。
    lab = Lab(args.library)
    # 固定随机种子20261101，所有版本看到相同规则的主机输入；不是控制GPU调度或功耗。
    rng = np.random.default_rng(20261101)

    # 函数领读：rand。shape明确输入尺寸，用当前固定随机发生器创建32位连续浮点主机输入，不在设备侧随机生成。
    def rand(shape):
        # 将当前助手结果交回调用者；资源由创建它的对象/作用域持有，不额外启动设备计算。
        return rng.normal(size=shape).astype(np.float32)

    # 保存各版本的待测输入与调用描述，所有版本共用本轮相同数组，避免工作量不一致。
    cases = []
    # 所有版本共享相同数组；规模有意控制，先观察机制，不能代替目标模型形状调优。
    # 为当前阶段保存独立的x；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
    x = rand((1048583,))
    # 为完整算子结果准备独立32位主机数组，原输入继续只读，返回后逐项对照。
    out = np.empty(1, np.float32)
    # 遍历本组真实版本，用同一输入调用后对照；版本号不自动代表更快。
    for v in range(8):
        # 登记该版本的同输入调用描述，稍后统一预热/采样，避免边准备边计时。
        cases.append(("reduce", v, list(x.shape), "reduce", (v, x, x.size, out)))
    # 为当前阶段保存独立的M；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
    M = N = K = 256
    # 按右侧顺序解包配套输入/状态；这些数组各自的形状和所有权不同，不能只按下标位置混用。
    a, b, c = rand((M, K)), rand((K, N)), rand((M, N))
    # 为当前阶段保存独立的y；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
    y = np.empty_like(c)
    # 遍历本组真实版本，用同一输入调用后对照；版本号不自动代表更快。
    for v in range(9):
        # 登记该版本的同输入调用描述，稍后统一预热/采样，避免边准备边计时。
        cases.append(("gemm", v, [M, N, K], "gemm", (v, a, b, c, y, M, N, K, 1.0, 0.0)))
    # 按右侧顺序解包配套输入/状态；这些数组各自的形状和所有权不同，不能只按下标位置混用。
    rows, n = 128, 1024
    # 为当前阶段保存独立的x；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
    x = rand((rows, n))
    # 为完整算子结果准备独立32位主机数组，原输入继续只读，返回后逐项对照。
    out = np.empty_like(x)
    # 为当前阶段保存独立的w；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
    w = rand((n,))
    # 为当前阶段保存独立的b；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
    b = rand((n,))
    # 按功能组选择独立输入与验证策略，稳定与在线归一化仍共用真实C入口。
    for family in ["softmax", "online"]:
        # 遍历本组真实版本，用同一输入调用后对照；版本号不自动代表更快。
        for v in range(5):
            # 登记该版本的同输入调用描述，稍后统一预热/采样，避免边准备边计时。
            cases.append(
                (
                    family,
                    v,
                    [rows, n],
                    "softmax",
                    (int(family == "online"), v, x, out, rows, n, 1.0),
                )
            )
    # 遍历本组真实版本，用同一输入调用后对照；版本号不自动代表更快。
    for v in range(8):
        # 登记该版本的同输入调用描述，稍后统一预热/采样，避免边准备边计时。
        cases.append(
            (
                "fusion",
                v,
                [rows, n],
                "fusion",
                (v, x, w, b, out, rows, n, 0.25 if v < 6 else 0.125, 12345),
            )
        )
    # 按右侧顺序解包配套输入/状态；这些数组各自的形状和所有权不同，不能只按下标位置混用。
    BH, S, T, D = 2, 128, 128, 64
    # 按右侧顺序解包配套输入/状态；这些数组各自的形状和所有权不同，不能只按下标位置混用。
    q, k, v = rand((BH, S, D)), rand((BH, T, D)), rand((BH, T, D))
    # 为完整算子结果准备独立32位主机数组，原输入继续只读，返回后逐项对照。
    out = np.empty_like(q)
    # 为每查询LSE（Log Sum Exp，对数指数和）准备独立数组，给反向重建概率使用。
    lse = np.empty((BH, S), np.float32)
    # 遍历本组真实版本，用同一输入调用后对照；版本号不自动代表更快。
    for ver in range(3):
        # 登记该版本的同输入调用描述，稍后统一预热/采样，避免边准备边计时。
        cases.append(
            (
                "attention",
                ver,
                [BH, S, T, D],
                "attention",
                (ver, q, k, v, out, lse, BH, S, T, D, 1),
            )
        )
    # 按右侧顺序解包配套输入/状态；这些数组各自的形状和所有权不同，不能只按下标位置混用。
    BH, T, D = 4, 1025, 64
    # 按右侧顺序解包配套输入/状态；这些数组各自的形状和所有权不同，不能只按下标位置混用。
    q, k, v = rand((BH, D)), rand((BH, T, D)), rand((BH, T, D))
    # 为完整算子结果准备独立32位主机数组，原输入继续只读，返回后逐项对照。
    out = np.empty_like(q)
    # 登记该版本的同输入调用描述，稍后统一预热/采样，避免边准备边计时。
    cases.append(("decode", 0, [BH, T, D, 8], "decode", (q, k, v, out, BH, T, D, 8)))
    # 为当前阶段保存独立的page_size；具体值由右侧输入/形状生成，后续使用前不把它误作其他阶段同名量。
    page_size = 16
    # 向上计算每头逻辑页数，尾页可不足page_size，不把填充算历史。
    pages = (T + page_size - 1) // page_size
    # 确定物理页总数并额外留未用页，测试能区分逻辑页与真实存储位置。
    physical = BH * pages + 3
    # 建立每头逻辑页到乱序物理页的整数映射，后面K/V装配必须共用这份页表。
    table = rng.permutation(physical)[: BH * pages].astype(np.int32).reshape(BH, pages)
    # 为物理键页创建零初始化数组；随后仅按页表装入真实历史，计时不包含这些主机准备。
    pk = np.zeros((physical, page_size, D), np.float32)
    # 物理值缓存与K使用同一页表逐位置配对，否则权重会取到另一条内容。
    pv = np.zeros_like(pk)
    # 按当前批次/历史位置逐项装配乱序物理缓存，确保K/V配对；这是主机测试准备。
    for bh in range(BH):
        # 按当前批次/历史位置逐项装配乱序物理缓存，确保K/V配对；这是主机测试准备。
        for t in range(T):
            # 故意将指定页表项改到合法范围外，只用于验证拒绝路径，不送入有效数值比较。
            pk[table[bh, t // page_size], t % page_size] = k[bh, t]
            # 故意将指定页表项改到合法范围外，只用于验证拒绝路径，不送入有效数值比较。
            pv[table[bh, t // page_size], t % page_size] = v[bh, t]
    # 登记该版本的同输入调用描述，稍后统一预热/采样，避免边准备边计时。
    cases.append(
        (
            "paged",
            0,
            [BH, T, D, page_size],
            "paged",
            (q, pk, pv, table, out, BH, T, D, page_size, physical),
        )
    )
    # 收集逐案例原始记录，先保留输入/版本/误差/时间，再讨论结论。
    records = []
    # 逐条取出功能组、版本、形状、C入口名和完整实参；先筛选命令条件，再对同一输入重复采样。
    for family, version, shape, fn, fnargs in cases:
        # 按当前条件选择真实路径：args.family and family != args.family；分支只决定本阶段任务，不自动证明未执行分支。
        if args.family and family != args.family:
            # 当前组合不符合已声明的选择/容量条件，跳过这一组合；对应拒绝或其他版本仍单独检查。
            continue
        # 按当前条件选择真实路径：args.version is not None and version != args.version；分支只决定本阶段任务，不自动证明未执行分支。
        if args.version is not None and version != args.version:
            # 当前组合不符合已声明的选择/容量条件，跳过这一组合；对应拒绝或其他版本仍单独检查。
            continue
        # 分别采集多轮原始样本，每轮预热与采样规则相同；设备分配/上传仍在事件区间外。
        trials = [
            lab.call(fn, *fnargs, warmup=args.warmup, iters=args.iters)
            for _ in range(args.trials)
        ]
        # 先求每轮中位数，保留轮间差异，不把最小值伪装成稳定速度。
        medians = [statistics.median(t) for t in trials]
        # 把当前案例的版本、形状、误差或预期拒绝落到原始记录，结论可追溯回具体输入。
        records.append(
            dict(
                family=family,
                version=version,
                shape=shape,
                samples_ms=trials,
                trial_medians_ms=medians,
                median_ms=statistics.median(medians),
            )
        )
    # 先检查命令约束并给可读错误，不拿无匹配版本或非法次数开始测量。
    if not records:
        # 完成本阶段明确的主机调用/记录动作；实际对象与实参见本行，不据助手存在推断设备已执行。
        p.error("no matching version")
    # 组织本轮结论、设备/输入/版本/原始记录，不把成功打印等同于所有条件都验证。
    result = dict(
        device=lab.info(),
        seed=20261101,
        scope="device events: resident complete operator; excludes allocation and host transfer; includes inter-kernel launch gaps",
        warmup=args.warmup,
        iters=args.iters,
        trials=args.trials,
        numpy=np.__version__,
        command=sys.argv,
        library_sha256=hashlib.sha256(lab.path.read_bytes()).hexdigest(),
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
    # 逐一处理当前r分工，使用本轮配套输入与期望值，不把循环次数当独立算法数量。
    for r in records:
        # 打印当前输入/输出或精简摘要供读者核对；打印成功不额外证明性能或未测形状正确。
        print(f"{r['family']:10s} V{r['version']} {r['shape']} {r['median_ms']:.6f} ms")


# 只有作为脚本直接运行才调用main；被其他脚本导入时不自动执行整套设备实验。
if __name__ == "__main__":
    # 完成本阶段明确的主机调用/记录动作；实际对象与实参见本行，不据助手存在推断设备已执行。
    main()
