# V5层归一化丢弃融合

## 术语对照

| 缩写 | 英文全称 | 中文大白话含义 |
|---|---|---|
| GPU | Graphics Processing Unit | 图形处理器，靠成千上万个并行线程同时算账的显卡 |
| CUDA | Compute Unified Device Architecture | 英伟达统一计算设备架构，编写显卡核函数的平台 |
| SM | Streaming Multiprocessor | 流式多处理器，显卡里调度和运行线程块的核心硬件 |
| Warp | 32-Thread Execution Group | 线程束，显卡硬件上 32 个步调一致的线程组成的最小调度组 |
| HBM | High Bandwidth Memory | 高带宽显存，显卡上容量大但读写昂贵的全局仓库 |
| FP32 | 32-bit Floating Point | 32 位单精度浮点数，每个数占 4 字节 |
| API | Application Programming Interface | 应用程序编程接口，本仓库指主机端 `api.cu` 的统一入口 |
| LayerNorm | Layer Normalization | 层归一化，按行减均值、除标准差并仿射变换的算子 |
| Dropout | Inverted Dropout | 反向随机丢弃，按概率把部分输出清零并把保留项除以 `1-p` |
| PRNG | Pseudorandom Number Generator | 伪随机数发生器，用确定性位混合产出可复现的小数 |
| RAII | Resource Acquisition Is Initialization | 资源获取即初始化，对象离开作用域时自动释放显存 |
| WSL | Windows Subsystem for Linux | 适用于 Linux 的 Windows 子系统运行环境 |
| WDDM | Windows Display Driver Model | Windows 显示驱动模型 |

---

## 全局主线定位

- **课题总目标**：弄清含跨线程行规约的算子究竟能融合到哪一步、又有哪些硬件同步屏障绝对动不得，建立起对“部分可融合、依赖不可删”的工程直觉。
- **上阶段遗留卡点**：[V4层归一化丢弃分离](../版本V4-层归一化丢弃分离/README.md) 钉死了总体方差、$\varepsilon$ 与索引哈希掩码，但仍把归一化结果整块写进 `work` 再整块读回做丢弃。不过这次没法照抄 V1 改成纯逐元素单遍扫描——因为算方差前必须先有全行均值，算归一化前必须先有全行方差。
- **本阶段核心问题与抽象思想**：用编译期模板实例 `lab::norm<true><<<rows, 256>>>` 一次启动完成全流程——**前两阶段（求均值、求方差的两次全行规约与块屏障）原样保留**，仅把“仿射归一化 → 索引哈希丢弃 → 写 `Y`”融合进第三阶段寄存器循环内，全程零访问 `work`。
- **本阶段完成后主线推进到哪里**：摸清了“规约依赖边界 + 逐元素尾声融合”的经典模式；下一对 [V6缩放归一化分离](../版本V6-缩放归一化分离/README.md) 将转向“前置轻量缩放 + 三遍安全归一化”，探索用片上即时重算换取零 `work` 落盘的新权衡。

> **交互仿真入口**：在浏览器打开本节专属光学亚克力交互实验室 [layernorm-dropout-fused-tutor.html](layernorm-dropout-fused-tutor.html)，交互回放 `norm<true>` 三阶段流程图与两道不可跨越的块屏障，亲自体验为何“先丢弃再统计”会毁掉正确性。

## 困境与核心思路

继续“全班标准分 + 抽样盖章”的类比：V4 里第一位老师算完标准分后，先整本誊进中转册子 `work`，再交给第二位老师翻册子盖章；V5 改成**同一位老师算完全班均分与波动幅度后，直接拿着每张卷子当场算标准分、按同一份座位暗号名单盖“保留放大”或“归零”章，直接发还到 `Y`**，中转册子翻都不翻。

- **类比落地**：全班统计的两轮收卷对应 `norm<true>` 里两次不可删减的 `block_reduce`（均值与中心化方差）；当场盖章对应第三阶段循环里编译期打开的 `if constexpr (Drop)` 分支，调用 `uniform(static_cast<unsigned>(off + j), seed)` 判定取舍并直接写 `y[off + j]`。
- **类比的边界**：（1）绝不能为了图省事先把“将会被抽掉的学生”从全班均分/方差统计里剔除——那样改变的是整个数学定义；（2）统一主机 API（Application Programming Interface，应用程序编程接口）依然分配了 `work` 册子，V5 省掉的是翻写册子的显存流量与一次核函数启动，而非当前接口的峰值显存分配。

### 参数三要素

| 参数 | 物理含义 | 为什么选这个教学数字 | 真实大模型或显卡尺度映射 |
|---|---|---|---|
| `X=[-2,1,3]`、`p=0.25/0.5`、`seed=12345` | 1 行 3 列，`w=[1,1,1]`、`b=[1,-3,0]` | 与 V4 输入、种子逐字相同，证明同一全局下标 `off + j` 在 V5 里的输出与 V4 一字不差 | 真实 Transformer 残差支路常将 `LayerNorm + Dropout` 融合进单核 |
| 网格 `<<<rows, 256>>>` | 每行固定由 1 个 256 线程块（8 个 Warp（32-Thread Execution Group，线程束））负责 | 行统计决定了不能像 V1 那样按总元素数切块；每个线程用 `off + j` 复原全局线性下标以对齐 V4 的 `dropout` | `[128, 1024]` 启动 `128` 个线程块，每个线程在每阶段循环处理 `1024 / 256 = 4` 列 |
| 模板参数 `Drop = true` | 编译期布尔开关（`if constexpr (Drop)`） | 编译期直接生成带丢弃的专属机器码，运行时零分支判断开销，同时与 V4（`Drop = false`）共享同一份源码防漂移 | 现代算子库普遍用编译期模板实现“尾声可插拔融合” |
| 共享数组 `scratch[32]` | 线程块内供两次 `block_reduce` 交换 8 个线程束小计的片上空间 | 仅占 `128 字节`，不存整行数据，保证任意行宽 $n$ 均可运行 | 远小于本机单块 `48 KB`（`49,152 B`）共享内存上限 |

### 方法全景定位

| 对比维度 | V4 分离对照 | V5 融合实验（本版） | 融合动了什么 / 没动什么 |
|---|---|---|---|
| 阶段 1 & 2（均值/方差规约） | `norm<false>` 内两次 `block_reduce` | `norm<true>` 内完全相同的两次 `block_reduce` | **没动**：数据依赖决定屏障不可省 |
| 阶段 3（仿射 + 丢弃） | 先写 `work`，第二核 `dropout` 读 `work` 写 `Y` | 同一寄存器循环内直接 `uniform(off+j, seed)` 后写 `Y` | **动了**：省去 `8L` 字节 `work` 往返与 1 次启动 |
| 随机掩码生成器 | 无状态索引哈希 PRNG（Pseudorandom Number Generator，伪随机数发生器） | 完全相同的索引哈希与全局索引 `off + j` | **没动**：确保逐位同掩码 |
| 主机 API（Application Programming Interface，应用程序编程接口）分配 `work` | 分配 | 仍分配 | **没动**：统一接口未按版本裁剪 |

## 四问讲透原理

在同一个 `norm<true>` 核函数内，第 $r$ 行的全部 256 个线程必须严格按三阶段顺序推进（两个屏障 $\xrightarrow{\text{barrier}}$ 绝不可跨越）：

$$\text{Phase 1: } \mu_r = \frac{1}{n}\sum_{j=0}^{n-1} X[\text{off}+j] \;\xrightarrow{\text{barrier}}\; \text{Phase 2: } \sigma_r^2 = \frac{1}{n}\sum_{j=0}^{n-1}(X[\text{off}+j]-\mu_r)^2 \;\xrightarrow{\text{barrier}}$$

$$\text{Phase 3: } v_j = \frac{X[\text{off}+j]-\mu_r}{\sqrt{\sigma_r^2 + \varepsilon}} w[j] + b[j], \quad Y[\text{off}+j] = \begin{cases}\dfrac{v_j}{1-p}, & u(\text{off}+j, \text{seed}) \ge p \\[6pt] 0, & u(\text{off}+j, \text{seed}) < p\end{cases}$$

### 公式四问拆解

1. **Q1 它是什么（零幽灵符号清单）**：$\text{off} = r \cdot n$ 是第 $r$ 行的全局偏移；$\mu_r$ 和 $\sigma_r^2$ 是经全块规约广播到所有 256 个线程的行均值与总体方差；$\varepsilon = 10^{-5}$ 是防除零常数；$v_j$ 是线程私有寄存器里的仿射归一化中间值（不再写进 `work`）；$u(\text{off}+j, \text{seed})$ 是以全局下标 `off + j` 算出的确定性哈希小数；$Y[\text{off}+j]$ 是最终输出。
2. **Q2 为什么这么设计 & 反面推演**：为什么融合后还要保留两道同步屏障，而且只能把丢弃放在 Phase 3？**反面推演**：（a）如果为了“提前省计算”先按掩码删掉输入再算 $\mu_r$ 和 $\sigma_r^2$，统计量本身就会剧烈偏移，既破坏了 LayerNorm（Layer Normalization，层归一化）接 Dropout（Inverted Dropout，反向随机丢弃）的数学语义，又让 V4/V5 对照彻底失效；（b）如果去掉 Phase 1 与 Phase 2 之间的 `block_reduce` 同步，线程会在均值未算齐时去读未就绪的共享小计，触发数据竞争；（c）如果忘记除以 `1 - p`，保留项幅度系统性偏小。
3. **Q3 解决什么具体硬件/数值故障**：把原本属于“两次独立核函数、两种不同网格划分”的后半段逐元素尾声，无缝吸纳进前半段规约核函数的输出写回循环里，在寄存器内一步完成“仿射 + 丢弃 + 写 `Y`”，省去整块 `work` 的 HBM（High Bandwidth Memory，高带宽显存）一写一读与一次核函数启动间隙。
4. **Q4 两组对比数值手算表 & 生活类比**：就像老师批改完一整班试卷并算出全班均分和标准差（这两遍全班统计省不掉），发卷时顺手把抽样盖章直接盖在原卷上发出去，省掉誊写中间成绩单再重发的一整趟功夫。

| 场景对比（`X=[1,3]`, `w=[1,1]`, `b=[0,0]`, `p=0.5`，假设掩码为 `[保留, 丢弃]`） | 统计均值 $\mu$ | 总体方差 $\sigma^2$ | 第 0 项最终输出 `Y[0]` | 第 1 项最终输出 `Y[1]` | 是否正确 |
|---|---|---|---|---|---|
| 正确顺序（V5：先全行统计，Phase 3 再丢弃） | $(1+3)/2 = 2$ | $((-1)^2+1^2)/2 = 1$ | $-0.999995 / 0.5 = -1.999990$ | `0.000000` | **与 V4 逐位一致** |
| 错误顺序（反面：先丢弃第 1 项为 0，再统计 `[1, 0]`） | $(1+0)/2 = 0.5$ | $(0.5^2+(-0.5)^2)/2 = 0.25$ | $+0.999980$（符号都反了！） | $-0.999980$ | **数学语义彻底错误** |

## 执行流与易混点

### 硬件执行周期

| 阶段 | 明确硬件/主机归属主体 | 操作的数据与具体用途 | 并发与生命周期边界 |
|---|---|---|---|
| 1. 校验与分配 | 主机端 `lab_fusion`（[api.cu](../../common/api.cu)） | 校验 `0 <= p < 1`，分配 `X/W/B/Y/work` 并上传输入 | 遵循 RAII（Resource Acquisition Is Initialization，资源获取即初始化）自动析构 |
| 2. Phase 1（均值规约） | 第 `row` 块 256 个 CUDA（Compute Unified Device Architecture，英伟达统一计算设备架构）线程（8 个 Warp（32-Thread Execution Group，线程束）） | 跨步读 `X[off + j]` 累加私有 `sum`，经 `block_reduce` 同步并广播 `mean` | 全块所有 256 线程必须共同到达块屏障 |
| 3. Phase 2（方差规约） | 同一线程块 256 线程 | 跨步重读 `X[off + j]` 算中心化偏差平方和，复用 `scratch[32]` 同步并广播 `inv` | 不可省略重读与同步；常量行因 `+ 1e-5f` 安全不除零 |
| 4. Phase 3（融合尾声） | 同一线程块各线程 | 寄存器内算 `v = (x - mean) * inv * w[j] + b[j]`，当场以全局索引 `off + j` 调用 `uniform` 决定保留（`/ (1-p)`）或置 `0`，直接写 `Y[off + j]` | 全程零访问 `work`；没有第二核启动 |
| 5. 下载与核验 | 主机事件同步与验证程序 | 仅等待单核完成后下载 `Y`，同 `seed` 下与 V4 及双精度参考逐项核对 | 计时不含主机分配与拷贝 |

### 易混边界辨析

| 容易混淆的误解 | 真实源码与硬件事实 |
|---|---|
| “融合了就不需要 `__syncthreads()` 同步了吧？” | 错！融合消除的是**核函数之间**经全局显存 `work` 交接的隐式网格屏障，**核函数内部**因行统计产生的两次块内规约屏障一个也省不了 |
| “`fusion_5` 里还算了 `blocks = ceil_div(size, 256)`，是不是启动了 `blocks` 个块？” | 仔细看 [kernel.cu](kernel.cu) 第 18 行：实际启动是 `lab::norm<true><<<rows, 256>>>`，用的是 `rows` 而非 `blocks` |
| “换了 `seed` 输出变了，是不是融合导致数值不稳定？” | 不是。换 `seed` 改变了确定性掩码输入；判断稳定性应在相同 `seed` 下比对 V4 与 V5 的逐项差异 |

## 交互演示导览

打开 [layernorm-dropout-fused-tutor.html](layernorm-dropout-fused-tutor.html) 可交互式体验：

1. **原理与参数透视**：拆解“规约不能删，尾声可融合”的架构边界与参数三要素。
2. **交互仿真实验室**：可视化 `norm<true>` 的 **3 阶段流水图与两道高亮同步屏障**，支持实时切换 `p` 与 `seed`，单步观察每个线程如何复原 `off + j` 并在寄存器里当场完成仿射 + 哈希丢弃 + 写 `Y`，同时实时对比 V4 vs V5 的显存流量表。
3. **对比与避坑指南**：内置“把丢弃提前到均值/方差之前”的交互反面实验按钮，立刻看到均值、方差与输出符号如何全盘错乱，并展示 V4/V5 实测对比卡片。

## 实验因果归因

数据取自既有实测报告 [正确性记录](../../reports/2026-11-01-delivery-correctness.json) 与 [基准记录](../../reports/2026-11-01-delivery-benchmark.json)（设备：`NVIDIA GeForce RTX 5080 Laptop GPU`，`cc=120`，`60` 个 SM（Streaming Multiprocessor，流式多处理器）；基准形状 `[128, 1024]`，5 轮 × 10 次样本）：

| 实测指标 | 真实历史数值 | 科学因果归因与硬件机理解释 |
|---|---|---|
| 正确性校验（5 项案例） | 最大绝对误差 `8.877893e-07` | 与 V4 的 `8.877893e-07` 逐位完全相同，证明 `norm<true>` 以 `off + j` 复原全局索引后与独立 `dropout` 核执行了完全等价的 FP32（32-bit Floating Point，单精度浮点数）计算与掩码判定 |
| 基准中位耗时（5 轮中位数） | `0.004848 ms`（5 轮分别为 `0.004592 / 0.004448 / 0.005856 / 0.004848 / 0.005392 ms`） | 较 V4 的 `0.008976 ms` 降低约 `46%`：在保留全部行规约的前提下，砍掉了 `1 MB` 的 `work` 显存往返与第二次核函数启动间隙，且 5 轮波动较小 |
| 动态安全检查状态 | 未完成（初始化失败） | 原实验环境 WSL（Windows Subsystem for Linux，适用于 Linux 的 Windows 子系统运行环境）下 WDDM（Windows Display Driver Model，Windows 显示驱动模型）调试接口初始化失败，动态越界/竞争/屏障检查均未通过 |

完整边界与日志见 [实验报告](../../reports/README.md)、[本轮报告](../../reports/2026-11-02-beginner-style.md) 与 [范围对照](../../SCOPE.md)。

## 源码导航索引

| 源码文件 | 核心位置与函数 | 职责说明 |
|---|---|---|
| [api.cu](../../common/api.cu) | 第 317–349 行 `lab_fusion` → `fusions[5]` | 校验 `0 <= p < 1`，统一分配（仍含 `work`）、计时与下载 |
| [kernel.cu](kernel.cu) | 第 13–21 行 `fusion_5` | 仅一次按行启动 `lab::norm<true><<<rows, 256>>>(x, w, b, y, n, p, seed)` |
| [fusion.cuh](../../common/fusion.cuh) | 第 57–72 行 `uniform`、第 87–132 行 `norm<true>` | 两遍行规约 + Phase 3 展开 `if constexpr (Drop)` 寄存器内完成丢弃 |
| [规约原语.md](../../common/规约原语.md) 与 [原文对照.md](../../原文对照.md) | `block_reduce` 与 AIInfraGuide 第 5 章对照 | 理解两次规约同步机制与来源范围 |

## 运行与下一步

先按 [构建说明](../../README.md#构建运行) 生成共享库，再从仓库根目录执行：

```bash
cd /home/alibaba/projects/mlsys-learning-lab
.venv/bin/python cuda_kernels/tests/demo.py --family fusion --version 5
.venv/bin/python cuda_kernels/tests/verify.py --group fusion
.venv/bin/python cuda_kernels/tests/benchmark.py --family fusion --version 5 --trials 5 --warmup 10 --iters 10
```

- **上一版对照**：[版本V4-层归一化丢弃分离](../版本V4-层归一化丢弃分离/README.md)（本版唯一公平对照，省去其 `work` 往返但保留其全部行统计）。
- **下一步**：本组最后一对进入注意力机制的经典前奏——“输入缩放 + 稳定概率归一化”，且参数 `p` 将切换身份为任意缩放系数。前往 [版本V6-缩放归一化分离](../版本V6-缩放归一化分离/README.md)。
- **延伸查阅**：[本组路线](../README.md) · [执行与内存](../../common/执行与内存.md) · [验证脚本](../../tests/verify.py) · [主机封装 lab.py](../../tests/lab.py)
