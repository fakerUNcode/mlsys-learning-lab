# GEMM演进总览

## 术语对照

| 缩写 | 英文全称 | 中文大白话含义 |
|---|---|---|
| GEMM | General Matrix Multiplication | 通用矩阵乘法，计算 $Y = \alpha A B + \beta C_0$ |
| GPU | Graphics Processing Unit | 图形处理器，靠数千线程同时干活的并行算力芯片 |
| CUDA | Compute Unified Device Architecture | 统一计算设备架构，编写与调度显卡核函数的平台 |
| SM | Streaming Multiprocessor | 流式多处理器，显卡里独立调度线程块与寄存器的计算车间 |
| Warp | 32-Thread Execution Group | 线程束，显卡硬件同拍执行同一条指令的 32 线程最小编队 |
| HBM | High Bandwidth Memory | 高带宽显存，容量大但往返延迟高达数百周期的主仓库 |
| SRAM | Static Random-Access Memory | 静态随机存取存储器，位于芯片内部的共享内存与寄存器堆 |
| FMA | Fused Multiply-Add | 融合乘加，一条硬件指令同步完成 $a \times b + c$ 且仅舍入一次 |
| FP32 | Single-Precision Floating-Point | 32 位单精度浮点数，每个元素占 4 字节 |
| PTX | Parallel Thread Execution | 并行线程执行虚拟汇编，跨代显卡通用的中间指令层 |
| SASS | Shader Assembly | 着色器原生机器汇编，显卡发射器实际执行的底层指令 |
| cuBLAS | CUDA Basic Linear Algebra Subprograms | 官方高性能基础线性代数库，用作独立对照基准 |
| WSL | Windows Subsystem for Linux | Windows 下的 Linux 子系统运行环境 |
| WDDM | Windows Display Driver Model | Windows 显示驱动模型 |

---

## 全局主线定位

- **课题总目标**：本专题聚焦深度学习最核心的算子 GEMM（General Matrix Multiplication，通用矩阵乘法），从“单线程算一格”的朴素基准出发，在 NVIDIA RTX 5080 Laptop 的 GPU（Graphics Processing Unit，图形处理器）上沿 9 个递进版本与 1 个底层汇编专题，系统拆解如何把重复的显存搬运一步步改造成多级片上数据复用与指令流水线。
- **上阶段遗留卡点**：在写第一个矩阵乘法核函数前，初学者通常会同时撞上两个障碍：一是分不清二维线程坐标、二维输出矩阵坐标与第三条点积求和轴 $K$ 的对应关系；二是即便算对了结果，也完全看不出为什么三千多万次单元素读取会把计算核心活活饿死。
- **本阶段核心问题与抽象思想**：如何用一套统一的小输入例子（$A[2,3] \times B[3,2]$）与固定教学模板（`64×64` 输出块、每线程 `4×4` 寄存器子块、切片步长 `BK=16`），让每一版只精准修复上一版暴露出的**一个**物理硬件瓶颈？
- **本阶段完成后主线推进到哪里**：走完 V0 到 V8 与专题 11 后，读者将完整贯通“线程块分块 → 线程寄存器外积 → 线程束重排 → `float4` 向量化 → 共享内存补齐去冲突 → 双缓冲乒乓流水 → `cp.async` 异步直通 → 官方库列主序对照 → 原生汇编寄存器悬崖与记分牌调度”的完整 GPU（Graphics Processing Unit，图形处理器）算子工程全景。

## 困境与核心思路

### 生活类比与边界

想象一座大型点心作坊接到一张大订单：同一批底料（矩阵 $A$）和配料（矩阵 $B$），要组合成成千上万盒点心（输出矩阵 $Y$）。

- **V0 朴素做法**：每个学徒只装 1 盒点心，每装一盒都自己跑一趟大仓库（全局显存）抄一份底料和配料，腿都跑断了；
- **V1 线程块分块**：每个班组（线程块）合力搬一小段货架到车间公共桌（共享内存）公用，大幅减少跑大仓库的次数；
- **V2–V3 寄存器与线程束分块**：每个学徒一次端 4 份底料、4 份配料到自己手边托盘（私有寄存器），一次交叉配对出 16 盒，再按 32 人小队把阵型排成紧凑胖矩形；
- **V4–V5 向量化与补齐**：把单瓶拿料升级成 4 瓶整箱搬（`float4`），再给每排桌面多留 1 个空位错开窗口，避免伸手撞车；
- **V6–V7 双缓冲与异步拷贝**：准备两张公共案板交替使用，先由学徒口袋预取下一批料，再升级为专职搬运传送带（`cp.async`）直接从仓库送进备用案板。

**类比的适用边界**：点心是离散整数个，怎么换顺序装盒都不变味；但本专题处理的是 FP32（Single-Precision Floating-Point，32 位单精度浮点数），改变累加顺序会产生微小的舍入误差，且片上共享内存与寄存器容量存在硬上限，并非分块越大越快。

### 参数三要素

| 关键参数 | 物理含义 | 为何在教学中选这个数字 | 真实大模型或显卡尺度映射 |
| --- | --- | --- | --- |
| $A[2,3], B[3,2]$ | 极简长方形手算验证矩阵 | 刻意不用 $2\times2$ 方阵，一旦把 $M/N/K$ 行列跨度写反就会立刻算错，且手算 6 步就能核对完 $Y=[[4,5],[10,11]]$ | 真实推理中对应任意非对称投影层形状，如 $[B\cdot S, d_{\text{in}}] \times [d_{\text{in}}, d_{\text{out}}]$ |
| $BM=64, BN=64$ | 单个线程块负责的输出矩阵块尺寸 | 配合 256 线程与每线程 $4\times4$ 刚好严丝合缝（$256\times16=4096=64\times64$），寄存器占用克制且不易溢出 | 工业级核函数常扩至 $128\times128$ 或 $256\times128$，原理完全同构 |
| $BK=16$ | 沿求和轴 $K$ 每次切进共享内存的薄片厚度 | 既能让 $64\times16$ 刚好占 4 KB，又能直观暴露 16 与 32 个存储体的整除碰撞，便于 V5 用 `+1` 变为 17 演示互质散列 | 工业级双缓冲常取 $BK=8, 16, 32$，受每个 SM（Streaming Multiprocessor，流式多处理器）共享内存上限约束 |
| $K=17$ | 教学演示用的非整除点积长度 | 因为 $17 = 16 \times 1 + 1$，它是同时覆盖“两片乒乓轮换”和“尾片 15 个越界槽位补零”的绝对最小整数 | 真实大模型中 $K=4096$ 或 $8192$，对应 $256$ 或 $512$ 片连续轮转，状态机规律完全相同 |
| `[256, 256, 256]` | 历史基准采样矩阵尺寸 | 既覆盖 4×4 个 `64×64` 输出块、16 轮 $K$ 切片，又能在笔记本显卡上快速完成多轮采样 | 生产级大矩阵常用 `4096×4096×4096`，大尺寸下延迟隐藏收益通常更明显 |

### 方法全景定位

下表是整个 GEMM（General Matrix Multiplication，通用矩阵乘法）专题的“问题接力棒”，每一版只盯住上一版留下的一个核心瓶颈：

| 版本入口 | 上版遗留瓶颈 | 本版核心机制与模板开关 | 配套光学亚克力交互页 |
| --- | --- | --- | --- |
| [版本V0-朴素矩阵乘法](版本V0-朴素矩阵乘法/README.md) | 尚未对齐二维线程与矩阵下标 | 16×16 线程块，一线程算 1 格顺序点积（独立核函数 `naive`） | [naive-gemm-tutor.html](版本V0-朴素矩阵乘法/naive-gemm-tutor.html) |
| [版本V1-线程块分块](版本V1-线程块分块/README.md) | 相邻线程反复从显存重读同行同列 | 16×16 共享内存协作复用与两道 `__syncthreads()`（独立核函数 `block_tile`） | [block-tiling-tutor.html](版本V1-线程块分块/block-tiling-tutor.html) |
| [版本V2-线程寄存器分块](版本V2-线程寄存器分块/README.md) | 共享内存每读 2 个数仅算 1 次乘加 | 每线程 4×4 外积 `acc[4][4]` 与寄存器片段 `ar/br`（`<false,false,0,1,false>`） | [thread-tiling-tutor.html](版本V2-线程寄存器分块/thread-tiling-tutor.html) |
| [版本V3-线程束分块](版本V3-线程束分块/README.md) | 16×16 扁平排布使单束跨度呈 8×64 瘦长条 | 8 个线程束按 4×2 排布，每束 4×8 覆盖 16×32 胖矩形（`<true,false,0,1,false>`） | [warp-tiling-tutor.html](版本V3-线程束分块/warp-tiling-tutor.html) |
| [版本V4-向量化访存](版本V4-向量化访存/README.md) | 逐个 `float` 搬运导致 32 位加载指令过多 | 对齐且完整时改用 `float4` 128 位读写，尾部标量降级（`<true,true,0,1,false>`） | [vectorized-tutor.html](版本V4-向量化访存/vectorized-tutor.html) |
| [版本V5-共享内存补齐](版本V5-共享内存补齐/README.md) | 共享内存行宽 16 导致跨行读触发 4 路冲突 | 物理行末补 1 个空位（`16→17`、`64→65`）利用互质散列（`<true,true,1,1,false>`） | [bank-conflict-tutor.html](版本V5-共享内存补齐/bank-conflict-tutor.html) |
| [版本V6-双缓冲流水线](版本V6-双缓冲流水线/README.md) | 单份共享区迫使搬运与计算串行排队 | 两份共享区乒乓切换 + 私有寄存器 `aheadA/B` 预取（`<true,true,1,2,false>`） | [double-buffering-tutor.html](版本V6-双缓冲流水线/double-buffering-tutor.html) |
| [版本V7-异步拷贝流水线](版本V7-异步拷贝流水线/README.md) | 寄存器中转占用额外 8 个寄存器并拖累驻留率 | `cp.async` 4 字节直通共享内存与硬件补零，寄存器回落 64（`<true,true,1,2,true>`） | [async-copy-tutor.html](版本V7-异步拷贝流水线/async-copy-tutor.html) |
| [版本V8-cuBLAS对照](版本V8-cuBLAS对照/README.md) | 同源手写代码可能共同犯布局或语义偏差 | 零搬运列主序转置调用官方库 + 独立 `add_c` 补 `beta*C0` | [cublas-compare-tutor.html](版本V8-cuBLAS对照/cublas-compare-tutor.html) |
| [专题11-SASS级优化与寄存器调度](专题11-SASS级优化与寄存器调度/README.md) | 源码层优化到顶后仍不知底层汇编差异 | 剖析 64→72 寄存器驻留悬崖、4-Bank `.reuse` 与真实 `&wr`/`&req` 记分牌 | [sass-register-tutor.html](专题11-SASS级优化与寄存器调度/sass-register-tutor.html) |

## 四问讲透原理

所有 9 个版本实现的是完全同一条数学契约：

$$Y_{r,c} = \alpha \sum_{k=0}^{K-1} A_{r,k} \cdot B_{k,c} + \beta C_{0,r,c}$$

### 公式四问拆解

1. **Q1 它是什么（零幽灵符号）**：
   - $A \in \mathbb{R}^{M\times K}$、$B \in \mathbb{R}^{K\times N}$、$C_0 \in \mathbb{R}^{M\times N}$ 均为只读行主序 FP32（Single-Precision Floating-Point，32 位单精度浮点数）输入矩阵；
   - $Y \in \mathbb{R}^{M\times N}$ 是独立输出矩阵，绝不与 $C_0$ 共用内存；
   - $r \in [0, M-1]$ 为输出行号，$c \in [0, N-1]$ 为输出列号，$k \in [0, K-1]$ 为点积求和索引；
   - $\alpha, \beta$ 为标量系数；当 $\beta = 0$ 时不读取 $C_0$。
2. **Q2 为什么这样设计（反面推演）**：
   - **如果不把 $C_0$ 和 $Y$ 分离**：在基准测试里连续跑 10 次迭代时，每一次都会把上一轮算出的 $Y$ 当成新初值反复叠加，结果失真且不可复现；
   - **如果用总浮点计算量除以总显存读写字节数（算术强度）衡量瓶颈**：V0 中每算 1 次 FMA（Fused Multiply-Add，融合乘加，2 FLOPs）就要从 HBM（High Bandwidth Memory，高带宽显存）读取 2 个 FP32（Single-Precision Floating-Point，32 位单精度浮点数，共 8 字节），算术强度仅 `0.25 FLOPs/Byte`，远远低于现代显卡几十 `FLOPs/Byte` 的屋顶线拐点，算力必然空转。
3. **Q3 解决什么硬件故障**：
   - 整条演进路线依次攻克**全局显存重复读取 → 共享内存端口拥堵 → 线程束广播低效 → 窄指令发射阻塞 → 共享内存 32 路存储体冲突 → 访存计算串行停顿 → 寄存器膨胀引发的驻留率悬崖**。
4. **Q4 两组对比手算表**：

| 对比维度 | 极简手算场景（$M=2, N=2, K=3, \alpha=1, \beta=0$） | 边界与工业尺度对照（$M=N=K=256$） |
| --- | --- | --- |
| 输入矩阵规模 | $A=[[1,2,3],[4,5,6]]$，$B=[[1,0],[0,1],[1,1]]$ | $A, B$ 各含 $65,536$ 个 FP32（Single-Precision Floating-Point，32 位单精度浮点数，各 256 KB） |
| 输出左上角手算 | $Y_{0,0} = 1\times1 + 2\times0 + 3\times1 = 4$；整矩阵 $[[4,5],[10,11]]$ | 共 $65,536$ 个输出格，总计 $256^3 = 16,777,216$ 次乘加（约 3,355 万 FLOPs） |
| V0 逻辑读取次数 | 4 个有效线程共发 $4\times3\times2 = 24$ 次显存读 | 65,536 线程共发 $33,554,432$ 次显存读（每元素被重复索要 256 遍） |
| V1–V7 分块后变化 | 仅跑 1 片（`base=0`），越界槽位全补 `0.f` 保持数学零误差 | 每块共享片把 $A/B$ 逻辑显存读取降至原来的 $1/16$～$1/64$，再利用寄存器外积把共享内存读再压低 75% |

## 执行流与易混点

### 硬件执行流

从 Python 测试脚本发起调用到显卡写回最终结果，完整路径经由 [lab.py](../tests/lab.py) 与 [api.cu](../common/api.cu) 统一管理：

| 阶段 | 负责的硬件或软件主体 | 操作的数据与用途 | 生命周期与同步约束 |
| --- | --- | --- | --- |
| 1. 入口校验 | 主机端 CPU 与 `api.cu` | 校验输入连续性，显式拒绝空矩阵与 $K=0$ | 避免核函数进入无意义的空点积路径 |
| 2. 显存准备 | 主机端 `Buffer` 局部对象 | 在 HBM（High Bandwidth Memory，高带宽显存）中分配独立设备缓冲并上传 $A, B, C_0$ | 遵循资源获取即初始化，离开作用域自动释放 |
| 3. 核函数调度 | `lab_gemm` 分发到 `gemm_0..7` 或 `gemm_blas` | 按版本启动二维 16×16 或一维 256 线程的线程块网格，或调用 cuBLAS（Basic Linear Algebra Subprograms，NVIDIA 官方线性代数库） | 默认 CUDA（Compute Unified Device Architecture，统一计算设备架构）流异步排队执行 |
| 4. 片上复用与计算 | 每个 SM（Streaming Multiprocessor，流式多处理器）内的线程块、Warp（32-Thread Execution Group，线程束）与单个线程 | 线程块协作搬运 $K$ 切片至 SRAM（Static Random-Access Memory，片上静态内存）共享区；单个线程在私有寄存器 `acc[4][4]` 内累计外积 | 共享区仅在本线程块存活，块内交接依赖 `__syncthreads()` |
| 5. 回传与清理 | 主机端事件同步与下载 | 等待默认流事件完成后将独立输出 $Y$ 拷回主机数组，随后释放设备显存 | 严禁把核函数启动返回误当成计算完成 |

### 易混边界辨析

| 常见误区 | 真实硬件与源码事实 |
| --- | --- |
| “版本号越大，运行时间一定越短” | **错**。在 `[256, 256, 256]` 这种偏小规模上，双缓冲与异步拷贝的控制指令与双倍共享内存开销可能超过延迟隐藏收益；版本号代表教学拆解顺序，不承诺小尺寸单调加速。 |
| “手写版本 V0–V7 用了张量核心” | **错**。本仓库 V0–V7 全程使用单精度标量 FMA（Fused Multiply-Add，融合乘加）单元，不使用张量核心，旨在让初学者纯粹看懂通用存储层级优化。 |
| “V7 一定比 V6 慢，说明异步拷贝没用” | **错**。V7 在本仓库为了兼容任意非 4 倍数行距使用了 4 字节 `cp.async` 而非 16 字节宽拷贝，发射指令数增多；但它成功把每线程寄存器从 72 压回 64，保住了 4 块驻留率，在大规模与 16 字节对齐场景价值巨大。 |

## 交互演示导览

本专题全部 10 个学习单元均已升级为统一的 **Optical Acrylic & Studio Lighting（光学厚磨砂亚克力与定向摄影棚光影）** 交互式实验室，支持系统明暗主题自动跟随、离线零依赖运行与“指哪讲哪”的 12 岁大白话实时旁白：

- **基础与分块（V0–V2）**：[V0 朴素网格](版本V0-朴素矩阵乘法/naive-gemm-tutor.html) · [V1 共享片滑动](版本V1-线程块分块/block-tiling-tutor.html) · [V2 寄存器外积](版本V2-线程寄存器分块/thread-tiling-tutor.html)
- **排布、带宽与去冲突（V3–V5）**：[V3 线程束映射](版本V3-线程束分块/warp-tiling-tutor.html) · [V4 向量化对齐](版本V4-向量化访存/vectorized-tutor.html) · [V5 32-Bank 散列](版本V5-共享内存补齐/bank-conflict-tutor.html)
- **流水线、工业对照与底层汇编（V6–专题11）**：[V6 双缓冲甘特图](版本V6-双缓冲流水线/double-buffering-tutor.html) · [V7 异步直通](版本V7-异步拷贝流水线/async-copy-tutor.html) · [V8 列主序眼镜](版本V8-cuBLAS对照/cublas-compare-tutor.html) · [专题11 汇编记分牌](专题11-SASS级优化与寄存器调度/sass-register-tutor.html)

## 实验因果归因

以下数据全部摘自本仓库真实历史实测记录（设备：`NVIDIA GeForce RTX 5080 Laptop GPU`，计算能力 `sm_120`，60 个 SM（Streaming Multiprocessor，流式多处理器），单块共享内存上限 `49,152 B`，详见 [正确性原始记录](../reports/2026-11-01-delivery-correctness.json)、[基准原始记录](../reports/2026-11-01-delivery-benchmark.json) 与 [资源账本](../reports/2026-11-01-delivery-resources.txt)）：

| 版本 | 每线程寄存器 | 每块共享内存 | 27 项最大绝对误差 | `[256,256,256]` 中位耗时 | 科学因果归因（机制 $\to$ 指标） |
| --- | :---: | :---: | :---: | :---: | --- |
| **V0** | 37 | 0 B | `9.0944342e-06` | `0.031392 ms` | 无显式共享复用，高度依赖硬件 L1/L2 缓存碰运气，256 尺寸尚能部分命中 L2 |
| **V1** | 40 | 3,072 B | `9.0944342e-06` | `0.028080 ms` | 引入 `16×16` 共享内存显式复用，相较 V0 降低约 10.6% 耗时 |
| **V2** | 56 | 9,216 B | `9.0944342e-06` | `0.040528 ms` | `64×64` 仅产生 `4×4=16` 个线程块，在 60 个 SM（Streaming Multiprocessor，流式多处理器）上严重吃不满，且未向量化/未去冲突 |
| **V3** | 56 | 9,216 B | `9.0944342e-06` | `0.031040 ms` | 仅开启 `WarpMap=true` 把单束访存跨度从 72 降至 48，同资源下耗时直降 23.4% |
| **V4** | 64 | 9,216 B | `9.0944342e-06` | `0.016976 ms` | 开启 `float4` 使显存加载与写回指令压缩至 1/4，耗时直接腰斩（较 V3 快 1.83 倍） |
| **V5** | 64 | 9,536 B | `9.0944342e-06` | `0.016608 ms` | 仅增加 320 B 共享补齐消除跨行 4 路冲突，成为手写 256 尺寸实测最稳低耗时点 |
| **V6** | 72 | 18,048 B | `9.0944342e-06` | `0.024896 ms` | `aheadA/B` 标量预取放弃 `float4` 且把每线程寄存器推至 72（驻留块数 4→3），小矩阵下负面代价高于掩盖收益 |
| **V7** | 64 | 18,048 B | `9.0944342e-06` | `0.027760 ms` | `cp.async` 虽将每线程寄存器压回 64 恢复 4 块驻留，但 4 字节标量直通指令多于 `float4`，在 16 轮小 $K$ 下控制开销显性化 |
| **V8** | `add_c`: 10 | 0 B | `3.5666595e-06` | `0.014544 ms` | 官方库针对架构深度调优 SASS（Shader Assembly，原生机器汇编）指令调度与微内核选择，且误差量级一致证实手写族无布局共错 |

**诚实边界声明**：动态内存越界、共享内存数据竞争与屏障检查在原 WSL（Windows Subsystem for Linux，Windows 下 Linux 子系统）环境的 WDDM（Windows Display Driver Model，Windows 显示驱动模型）调试接口下初始化失败，不能由数值验证通过倒推这些动态检查已通过；笔记本平台功耗与频率波动同样存在，详情见 [实验报告汇总](../reports/README.md)、[本轮注释报告](../reports/2026-11-02-beginner-style.md) 与 [范围对照](../SCOPE.md)。

## 源码导航索引

| 模块文件 | 核心职责 | 建议阅读时机 |
| --- | --- | --- |
| [common/gemm.cuh](../common/gemm.cuh) | V2–V7 共用模板 `tiled_gemm<WarpMap, Vector, Pad, Stages, Async>` 与 `copy_async`/`commit_async`/`wait_async` | 读 V2 起按当前版本对应的 `if constexpr` 分支对号入座 |
| [common/api.cu](../common/api.cu) | 主机端 C 接口 `lab_gemm`、`Buffer` 显存管理与 `cublasHandle_t` 生命周期管理 | 想搞懂 Python 如何把数组送进显卡时查阅 |
| [common/执行与内存.md](../common/执行与内存.md) | 零基础补齐线程坐标、显存层级与指针生命周期 | 读 V0–V1 卡在硬件概念时先看 |
| [common/规约原语.md](../common/规约原语.md) | 跨线程数据汇总与同步原语基础 | 需要对比归约与矩阵乘法同步模式时查阅 |
| [原文对照.md](../原文对照.md) 与 [SOURCE.json](../SOURCE.json) | 对应上游 [AIInfraGuide 4.1](https://github.com/caomaolufei/AIInfraGuide/blob/c09d316f677a3f0111d5a218da6f120bf527c40e/docs/guides/%E6%A8%A1%E5%9D%97%E4%BA%8C-CUDA%E7%BC%96%E7%A8%8B%E4%B8%8E%E7%AE%97%E5%AD%90%E4%BC%98%E5%8C%96/4.1-CUDA%20GEMM%E7%AE%97%E5%AD%90%E6%80%A7%E8%83%BD%E4%BC%98%E5%8C%96.md) 的教学简化范围与提交锚点 | 核对教学参数与原文差异时查阅 |

## 运行与下一步

先按 [总入口构建说明](../README.md#构建运行) 编译出共享库，然后在仓库根目录执行以下可复现命令：

```bash
cd /home/alibaba/projects/mlsys-learning-lab
.venv/bin/python cuda_kernels/tests/demo.py --family gemm --version 0
.venv/bin/python cuda_kernels/tests/demo.py --family gemm --version 1
.venv/bin/python cuda_kernels/tests/verify.py --group gemm
.venv/bin/python cuda_kernels/tests/benchmark.py --family gemm --trials 5 --warmup 10 --iters 10
```

- **下一步入口**：直接进入 [版本V0-朴素矩阵乘法](版本V0-朴素矩阵乘法/README.md)，从第一行二维线程坐标定位出发，走通整个 GEMM（General Matrix Multiplication，通用矩阵乘法）优化阶梯。
- **延伸参考**：[实验入口说明](../tests/README.md) · [原始报告目录](../reports/README.md) · [总仓库入口](../README.md)。
