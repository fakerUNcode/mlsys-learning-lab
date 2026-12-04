# V2寄存器分块

## 术语对照

| 缩写 | 英文全称 | 中文大白话含义 |
|---|---|---|
| GEMM | General Matrix Multiplication | 通用矩阵乘法，计算 $Y = \alpha A B + \beta C_0$ |
| GPU | Graphics Processing Unit | 图形处理器，靠分层存储与海量线程并行的计算芯片 |
| CUDA | Compute Unified Device Architecture | 统一计算设备架构，编写和调度显卡核函数的平台 |
| SM | Streaming Multiprocessor | 流式多处理器，内置 65,536 个 32 位物理寄存器的计算车间 |
| HBM | High Bandwidth Memory | 高带宽显存，最外层慢速大仓库 |
| SRAM | Static Random-Access Memory | 静态随机存取存储器，片上共享内存所在的高速区域 |
| FMA | Fused Multiply-Add | 融合乘加，单条指令完成 $a \times b + c$（共 2 次浮点运算） |
| FP32 | Single-Precision Floating-Point | 32 位单精度浮点数，每个占 4 字节 |
| ILP | Instruction-Level Parallelism | 指令级并行度，单线程内互不依赖、可同时发射的指令数 |
| WSL | Windows Subsystem for Linux | Windows 下的 Linux 子系统环境 |
| WDDM | Windows Display Driver Model | Windows 显示驱动模型 |

---

## 全局主线定位

- **课题总目标**：沿着 GEMM（General Matrix Multiplication，通用矩阵乘法）三级存储金字塔（全局显存 $\to$ 共享内存 $\to$ 线程私有寄存器），把数据搬到离算术单元最近的地方充分榨干。
- **上阶段遗留卡点**：V1 虽把数据搬上了共享内存公共盘，但每个线程只管 1 个输出格——每做 1 次 FMA（Fused Multiply-Add，融合乘加），都要伸手向共享内存读 1 个 $A$ 和 1 个 $B$（共 2 次片上读换 1 次乘加），256 个线程一齐抢读会立刻把共享内存读端口塞爆。
- **本阶段核心问题与抽象思想**：如何让**单个线程**从共享内存少伸手、却多算数？答案是**线程级寄存器分块 + 外积计算**：每个线程不再只管 1 格，而是包下结果矩阵里一整块 `4×4 = 16` 格（私有寄存器 `acc[4][4]`）；在第 $k$ 步只需从共享内存拿 4 个 $A$ 和 4 个 $B$（共 8 个数）放进寄存器，两两外积配对直接轰出 16 次乘加，共享内存访问量立砍 75%！
- **本阶段完成后主线推进到哪里**：本版正式启用公共模板 `tiled_gemm<false, false, 0, 1, false>`，把输出块从 `16×16` 升级到 `64×64` 并引入寄存器级预读 `ar[2][4]`/`br[2][4]`；留下的新问题是 256 个线程平铺成 `16×16` 时，单个 32 线程小队覆盖的形状过于瘦长（交由 V3 解决）。
- **推荐先玩交互页**：打开 [thread-tiling-tutor.html](thread-tiling-tutor.html)，亲眼对比“内积 32 次读 vs 外积 8 次读换 16 次乘加”动画，并拖动寄存器预算滑块观察驻留率与溢出警戒线。

## 困境与核心思路

### 生活类比与边界

把 V2 想象成**烘焙厨师制作 16 宫格点心盒**：
- **V1 老办法（内积）**：每位厨师只做 1 格点心，每加一次料就跑一趟车间公共物料台（共享内存）拿 1 勺面团和 1 勺果酱；为了 16 格点心，总共要跑 16 趟、伸手拿 32 勺料，公共台前挤得水泄不通。
- **V2 新办法（外积）**：每位厨师在自己面前的**专属高速托盘（私有寄存器）**上摆好 16 个小碗（`acc[4][4]`）。每一轮 $k$，厨师只跑一趟公共台，端回 **4 勺面团（`ar[f][0..3]`）和 4 勺果酱（`br[f][0..3]`）** 共 8 勺料，回到自己托盘上 1 个周期就两两配对，把 16 个小碗全部加满一勺！

**类比的适用边界**：专属托盘（每个线程最多 255 个物理寄存器、每个 SM（Streaming Multiprocessor，流式多处理器）共 65,536 个）极其金贵。如果贪心想一人包办 `16×16 = 256` 个小碗，托盘立刻爆仓，多出的碗被迫丢到高延迟的本地显存（寄存器溢出），速度反而雪崩。

### 参数三要素

| 关键参数 | 物理含义 | 为何在教学中选这个数字 | 真实大模型或显卡尺度映射 |
| --- | --- | --- | --- |
| `BM=64, BN=64` | 单个线程块覆盖的输出矩阵尺寸 | 256 线程 × 每线程 `4×4` 格 $= 4,096 = 64\times64$，既把块级显存复用提高到 V1 的 4 倍，又避免单块过大 | 工业级标准实现（如原文 §5）常取 `128×128` 配合每线程 `8×8` |
| `TM=4, TN=4` | 单个线程独占的寄存器累加子块尺寸 | `acc[4][4]` 仅占 16 个寄存器，加上 `ar[2][4]`/`br[2][4]` 与索引总计仅 56 寄存器/线程，在初学者显卡上零溢出且方便平滑过渡到 V3–V7 | 工业级常用 `TM=TN=8`（占 64 个累加寄存器，总计 ~128 寄存器/线程），算术强度再翻倍 |
| `BK=16` | 每次沿 $K$ 轴切入共享内存的厚度 | $64\times16 = 1024$ 个 $A$ 与 $16\times64 = 1024$ 个 $B$ 恰好让 256 线程每人各搬 4 个 $A$、4 个 $B$，且便于用 $K=17$（$16\times1+1$）验证两片边界 | 工业实现常选 `BK=8` 或 `16`，取决于共享内存与寄存器容量平衡 |

### 方法全景定位

| 对比维度 | V1 线程块分块 | V2 寄存器分块（本版） | 原文 §5 工业配置对照 |
| --- | --- | --- | --- |
| 模板实例化 | 独立 `block_tile` | `tiled_gemm<false, false, 0, 1, false>` | `BM=128, BN=128, BK=8, TM=8, TN=8` |
| 共享内存读/算比 | 2 次读 $\to$ 1 次乘加 | **8 次读 $\to$ 16 次乘加**（读量直降 75%） | 16 次读 $\to$ 64 次乘加（读量降 87.5%） |
| 寄存器片段机制 | 仅 `float sum`（1 个） | `acc[4][4]` + 交替预读 `ar[2][4], br[2][4]` | 单缓冲 `a_frag[8], b_frag[8], c_frag[8][8]` |
| 每线程寄存器实测 | 40 个 | **56 个**（零溢出，每块 14,336 寄存器） | 约 110–128 个（每 SM（Streaming Multiprocessor，流式多处理器）约 2 块） |

## 四问讲透原理

固定某一步 $k$ 时，单个线程从共享内存读取 $T_M$ 个 $A$ 元素与 $T_N$ 个 $B$ 元素执行外积更新，其共享内存算术强度公式如下：

$$I_{\text{smem}}(T_M, T_N) = \frac{2 \cdot T_M \cdot T_N}{4 \cdot (T_M + T_N)} = \frac{1}{2 \left(\frac{1}{T_M} + \frac{1}{T_N}\right)} \le \frac{\sqrt{T_M T_N}}{4} \text{ FLOPs/Byte}$$

### 公式四问拆解

1. **Q1 它是什么（零幽灵符号）**：
   - $T_M, T_N$ 分别是单个线程负责输出子块的行数与列数（本仓库固定 $T_M = T_N = 4$）；
   - 分子 $2 \cdot T_M \cdot T_N$ 是该线程在单步 $k$ 中执行的浮点运算数（每次 FMA（Fused Multiply-Add，融合乘加）含 1 乘 1 加共 2 FLOPs）；
   - 分母 $4 \cdot (T_M + T_N)$ 是该线程从共享内存 SRAM（Static Random-Access Memory，静态随机存取存储器）读取的字节数（每个 FP32（Single-Precision Floating-Point，32 位单精度浮点数）占 4 字节）。
2. **Q2 为什么这样设计（反面推演）**：
   - **为什么必须选正方形（$T_M = T_N$）？** 由基本不等式 $\frac{1}{T_M} + \frac{1}{T_N} \ge \frac{2}{\sqrt{T_M T_N}}$ 可知，在总累加器个数 $T_M \cdot T_N = 16$ 固定时，正方形 $4\times4$ 分母 $4+4=8$ 最小；如果改成瘦长条 $1\times16$，每步要读 $1+16=17$ 个数才能算 16 次，共享内存访问量暴增 2.125 倍！
   - **如果把 $k$ 循环放进 `i/j` 两层循环最里面会怎样？** 外积瞬间退化成内积，每更新 1 格都要重读 1 次 `sa` 和 `sb`，共享内存读取次数从 8 暴涨回 32，寄存器复用全功尽弃。
   - **如果盲目扩大到 $T_M = T_N = 16$ 会怎样？** 仅 `acc[16][16]` 就吃掉 256 个寄存器，超过每线程 255 个物理寄存器硬上限，触发灾难性的寄存器溢出（Local Memory Spill）。
3. **Q3 解决什么硬件故障**：
   - 缓解共享内存读带宽瓶颈，同时 16 个彼此独立的累加链条 `acc[0..3][0..3]` 为单个线程提供了极高的 ILP（Instruction-Level Parallelism，指令级并行度），配合 `ar[2][4]`/`br[2][4]` 预读下一步 $k+1$，隐藏 20–30 周期的共享内存读取延迟。
4. **Q4 两组对比手算表**：

| 对比维度 | 方形最优外积（本仓库 $T_M=4, T_N=4$） | 失衡长条反例（$T_M=1, T_N=16$） vs 爆仓反例（$T_M=16, T_N=16$） |
| --- | --- | --- |
| 单线程负责格数 | $4 \times 4 = 16$ 格 | 长条同样 16 格；爆仓为 256 格 |
| 每步 $k$ 共享内存读取 | $4 + 4 = 8$ 个 FP32（Single-Precision Floating-Point，32 位单精度浮点数，32 B） | 长条需 $1 + 16 = 17$ 个（68 B，多读 112.5%）；爆仓需 32 个 |
| 共享内存算术强度 | $32 / 32 = \mathbf{1.0\text{ FLOPs/Byte}}$（V1 仅 `0.25`） | 长条跌至 `0.47 FLOPs/Byte`；爆仓虽理论 `4.0` 但寄存器爆表溢出 |
| 物理寄存器可行性 | 累加器 16 + 片段 16 + 辅助 $\to$ 实测 **56 寄存器/线程** | 爆仓仅累加器就需 **256 寄存器 > 255 上限**，必然落盘显存 |

## 执行流与易混点

### 硬件执行流

分发路径：`lab_gemm` $\to$ `gemms[2]` $\to$ `gemm_2` $\to$ `tiled_gemm<false, false, 0, 1, false>`（[kernel.cu](kernel.cu) 调 [gemm.cuh](../../common/gemm.cuh)）：

| 阶段 | 硬件主体层级 | 操作的数据与用途 | 并发与同步要点 |
| --- | --- | --- | --- |
| 1. 扁平子块定位 | 单个 CUDA（Compute Unified Device Architecture，统一计算设备架构）线程（`tid = 0..255`） | 按 `16×16` 网格算起点 `tr = (tid/16)*4`, `tc = (tid%16)*4`，清零私有 `acc[4][4]` | 256 线程严丝合缝铺满 `64×64` 输出块 |
| 2. 协作装载分片 | 整个 256 线程块 | 走 `else` 标量分支：每线程循环 4 次搬 4 个 $A$ 进 `sa[0]`、4 个 $B$ 进 `sb[0]`，越界填 `0.f` | 装载分工按线性 `tid` 平摊，与输出 `tr/tc` 独立；装完必须 `__syncthreads()` |
| 3. 寄存器外积主循环 | 单个线程 | 先预读 `k=0` 进 `ar[0]`/`br[0]`；循环 `k=0..15` 内一边预读 `k+1` 进另一份片段 `ar[g]`/`br[g]`，一边用当前 `ar[f]`/`br[f]` 做 16 次 `fmaf` | 这层 `ar/br` 交替是片内寄存器预读，不是 V6 的共享双缓冲 |
| 4. 换片与写回 | 全块同步 + 单个线程 | 每轮算完过 `__syncthreads()` 才能重装 `sa[0]/sb[0]`；全 $K$ 结束按行逐项检查边界写回 `Y` | 绝不在 `K` 循环内提前 `return` |

### 易混边界辨析

| 容易混淆的概念 | 精准边界辨析 |
| --- | --- |
| 寄存器片段 `ar[2][4]`/`br[2][4]` 就是双缓冲吗？ | **不是一回事**。V2 的 `ar[2]/br[2]` 是**片内寄存器级预读**（隐藏共享内存 20 周期延迟）；V6 的 `Stages=2` 才是**共享内存级双缓冲**（隐藏 HBM（High Bandwidth Memory，高带宽显存）300+ 周期延迟）。 |
| 线程 `tid` 搬运的 $A/B$ 就是它自己算的那 4 行/4 列吗？ | **不是**。搬运按线性 `tid, tid+256...` 协作平摊全片，经 `__syncthreads()` 后各线程再按 `(tr, tc)` 自由读取自己所需数据。 |

## 交互演示导览

打开 [thread-tiling-tutor.html](thread-tiling-tutor.html)，沉浸式探索寄存器分块微架构：

- **原理与参数透视**：通过“烘焙 16 宫格”类比与三级金字塔（HBM（High Bandwidth Memory，高带宽显存） $\to$ 共享内存 $\to$ 寄存器）厘清搬运与复用层级。
- **交互仿真实验室**：内置**内积 vs 外积双模式步进动画**，点击每步看 4 个 `ar` 与 4 个 `br` 如何两两配对点亮 16 格 `acc[4][4]`，并可拖动 `TM/TN` 滑块实时核算单线程寄存器预算与 SM（Streaming Multiprocessor，流式多处理器）驻留块数。
- **对比与避坑指南**：拆解“循环顺序写反退化为内积”“盲目选 16×16 寄存器溢出”的灾难对比与真实实测解读。

## 实验因果归因

数据摘自 [完整输出记录](../../reports/2026-11-01-delivery-correctness.json)、[基准原始记录](../../reports/2026-11-01-delivery-benchmark.json) 与 [资源账本](../../reports/2026-11-01-delivery-resources.txt)（`RTX 5080 Laptop GPU`，`sm_120`，60 个 SM（Streaming Multiprocessor，流式多处理器））：

| 观测指标 | 历史实测数值 | 科学因果归因与诚实边界 |
| --- | :---: | --- |
| 正确性校验（27 项尺寸） | 最大绝对误差 `9.0944342e-06` | 与双精度 CPU 参考一致，验证 `4×4` 外积与尾部补零逻辑完全正确（见 [verify.py](../../tests/verify.py) 与 [本轮报告](../../reports/2026-11-02-beginner-style.md)） |
| `[256, 256, 256]` 中位耗时 | `0.040528 ms`（反慢于 V1 的 `0.028080 ms`） | **经典的科学负结果**：`256×256` 输出按 `64×64` 切块全网仅产生 **16 个线程块**，在拥有 **60 个 SM（Streaming Multiprocessor，流式多处理器）** 的 RTX 5080 Laptop 上整整 44 个车间闲置（波次严重不足），同时本版尚无束重排、无 `float4` 向量化、无共享补齐去冲突；当矩阵扩大至数千维喂满全部 60 个车间后，寄存器外积优势才会全面释放 |
| 编译资源账本 | `REG: 56`，`SHARED: 9,216 B`，`LOCAL: 0` | 零寄存器溢出，单 SM（Streaming Multiprocessor，流式多处理器）按寄存器上限可驻留 4 块（1,024 线程） |
| 动态安全检查边界 | 未通过初始化 | WSL（Windows Subsystem for Linux，Windows 下 Linux 子系统）下 WDDM（Windows Display Driver Model，Windows 显示驱动模型）调试接口未完成动态内存/竞争/屏障检查，见 [reports/README.md](../../reports/README.md) 与 [SCOPE.md](../../SCOPE.md) |

## 源码导航索引

| 文件与行段 | 模块职责 | 上游与扩展参考 |
| --- | --- | --- |
| [kernel.cu](kernel.cu) 第 14–20 行 | `gemm_2`：显式实例化 `tiled_gemm<false, false, 0, 1, false>` 并按 `64×64` 启动 256 线程块 | 对应 [AIInfraGuide 4.1](https://github.com/caomaolufei/AIInfraGuide/blob/c09d316f677a3f0111d5a218da6f120bf527c40e/docs/guides/%E6%A8%A1%E5%9D%97%E4%BA%8C-CUDA%E7%BC%96%E7%A8%8B%E4%B8%8E%E7%AE%97%E5%AD%90%E4%BC%98%E5%8C%96/4.1-CUDA%20GEMM%E7%AE%97%E5%AD%90%E6%80%A7%E8%83%BD%E4%BC%98%E5%8C%96.md) §5 线程级分块 |
| [common/gemm.cuh](../../common/gemm.cuh) 第 61–77 行 | 常量 `BM=BN=64, BK=16`、共享区 `sa/sb`、扁平映射 `tr/tc` 与累加器 `acc[4][4]` | 固定来源锚点见 [SOURCE.json](../../SOURCE.json) |
| [common/gemm.cuh](../../common/gemm.cuh) 第 170–189 行、241–275 行 | 标量协作装载分支与 `ar[2][4]`/`br[2][4]` 寄存器双缓冲 `4×4` 外积核心 | 结合 [common/api.cu](../../common/api.cu) 与 [执行与内存](../../common/执行与内存.md) 阅读 |

## 运行与下一步

先按 [构建说明](../../README.md#构建运行) 生成共享库，在仓库根目录运行：

```bash
cd /home/alibaba/projects/mlsys-learning-lab
.venv/bin/python cuda_kernels/tests/demo.py --family gemm --version 2
.venv/bin/python cuda_kernels/tests/verify.py --group gemm
.venv/bin/python cuda_kernels/tests/benchmark.py --family gemm --version 2 --trials 5 --warmup 10 --iters 10
```

- **下一步**：V2 的 `16×16` 扁平排布让第 0 个 32 线程小队横跨了 64 列宽、却只占 8 行高，每步 `k` 要读 72 个不同的共享数据。进入 [版本V3-线程束分块](../版本V3-线程束分块/README.md)，只改座位排布就把每步读取量直砍三分之一！
- **上下导航**：上一版 [版本V1-线程块分块](../版本V1-线程块分块/README.md) · 总览 [矩阵乘法优化路线图](../README.md)。
