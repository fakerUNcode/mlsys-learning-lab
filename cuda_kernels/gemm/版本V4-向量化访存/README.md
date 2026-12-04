# V4向量化访存

## 术语对照

| 缩写 | 英文全称 | 中文大白话含义 |
|---|---|---|
| GEMM | General Matrix Multiplication | 通用矩阵乘法，计算 $Y = \alpha A B + \beta C_0$ |
| GPU | Graphics Processing Unit | 图形处理器，支持 128 位宽总线一次搬运 4 个浮点数的并行硬件 |
| CUDA | Compute Unified Device Architecture | 统一计算设备架构，编写和调度显卡核函数的平台 |
| SM | Streaming Multiprocessor | 流式多处理器，内部包含指令发射单元与访存管线的核心车间 |
| Warp | 32-Thread Execution Group | 线程束，显卡同拍发射相同访存指令的 32 线程编队 |
| HBM | High Bandwidth Memory | 高带宽显存，外部大容量主显存 |
| SRAM | Static Random-Access Memory | 静态随机存取存储器，片上共享内存所在的高速内存 |
| FP32 | Single-Precision Floating-Point | 32 位单精度浮点数，每个元素占 4 字节 |
| DRAM | Dynamic Random-Access Memory | 动态随机存取存储器，片外显存物理介质 |
| WSL | Windows Subsystem for Linux | Windows 下的 Linux 子系统环境 |
| WDDM | Windows Display Driver Model | Windows 显示驱动模型 |

---

## 全局主线定位

- **课题总目标**：在完成块级、寄存器级与线程束级计算复用后，把全局显存到共享内存以及写回全局显存的搬运效率也推向硬件极限。
- **上阶段遗留卡点**：V3 理顺了 32 线程的 Warp（32-Thread Execution Group，线程束）排布，但搬运分片时每个线程依然执行标量单字加载（一次只搬 1 个 4 字节 `float`）。搬完一片 `64×16` 的 $A$ 和 `16×64` 的 $B$，整个 256 线程块要向硬件发射整整 **2,048 条 32 位全局加载指令**，把指令发射队列塞得水泄不通。
- **本阶段核心问题与抽象思想**：显卡内存总线原生支持 **128 位（16 字节）宽指令**。既然行主序矩阵里同一行的 4 个连续 `float` 本来就挨在一起，为什么不直接用 `float4` 一次性打包搬 4 个数？只需把原先的 4 条 `LDG.E.32` 合并成 1 条 `LDG.E.128`，指令发射量立减 75%，同时在地址未 16 字节对齐或行尾不足 4 项时优雅降级回标量循环保底。
- **本阶段完成后主线推进到哪里**：仅开启模板第 2 个开关 `Vector=true`（`tiled_gemm<true, true, 0, 1, false>`），实测耗时直接从 `0.031040 ms` 腰斩至 `0.016976 ms`（快 1.83 倍）；搬运通畅后，共享内存跨行取数撞车成为新瓶颈（交由 V5 补齐解决）。
- **推荐先玩交互页**：打开 [vectorized-tutor.html](vectorized-tutor.html)，体验 `4×LDG.32` vs `1×LDG.128` 指令压缩动画、16 字节行首对齐标尺（如测试 $K=7$ 奇数行宽为何翻车）与安全降级模拟器。

## 困境与核心思路

### 生活类比与边界

把 V4 想象成**超市仓库给货架补可乐**：
- **V3 标量搬运**：256 位理货员进仓库，每人每次只用单手抓 **1 瓶可乐（4 字节）**，每拿 1 瓶都要在仓库门口刷一次打卡机（指令发射单元）。拿 4 瓶要跑 4 趟、刷 4 次卡，门口打卡机瞬间排起长龙；
- **V4 `float4` 向量化**：理货员直接搬运 **4 瓶装整箱（16 字节）**，刷 1 次卡就一口气抱走 4 瓶，门口打卡频率直降 75%，货架补货速度成倍飙升！

**类比的适用边界**：抱整箱有两条硬前提——第一，当前行里必须真的还剩完整 4 瓶（不能跨到下一行甚至越过矩阵边界）；第二，箱子起点必须正好踩在 16 字节刻度线上（`pos % 4 == 0`）。只要货架边角只剩 1–3 瓶或箱子摆歪了，就必须老老实实拆箱按单瓶搬（标量后备路径）。

### 参数三要素

| 关键参数 | 物理含义 | 为何在教学中选这个数字 | 真实大模型或显卡尺度映射 |
| --- | --- | --- | --- |
| `float4`（16 字节） | 4 个连续 FP32（Single-Precision Floating-Point，32 位单精度浮点数）打包的内置向量类型 | 恰好匹配显卡单条 `LDG.E.128` / `STG.E.128` 硬件最宽加载存储指令，256 线程搬完 `1024` 项只需每人 **1 条**向量加载指令（$1024/4 = 256$） | 现代大语言模型算子（FP16/BF16）同样用 `int4`/`float4` 一次搬 8 个半精度数（同样 16 字节） |
| `K = 7` 或 `N = 17` | 演示“基址对齐不等于每行对齐”的反例行宽 | 第 0 行起点偏移 `0` 满足 `0 % 4 == 0`，但第 1 行起点偏移 `7` 满足 `7 % 4 == 3` 立刻失配，初学者一眼看懂为什么不能只检查 `cudaMalloc` 首地址 | 生产环境中任意非 4 倍数词表维度、注意力头数或非对齐切片都会触发此类行首错位 |
| `BM=BN=64, BK=16` | 固定共享分片尺寸 | `A` 片 1,024 项拆成 `256` 个 `float4`，`B` 片 1,024 项也拆成 `256` 个 `float4`，256 线程恰好每人 1 组 $A$ + 1 组 $B$，循环零余数 | 工业级 `128×128` 块会按同样思路让每线程承担多组 128 位向量加载 |

### 方法全景定位

| 对比维度 | V3 标量加载（`Vector=false`） | V4 向量化访存（`Vector=true`，本版） | 原文 §7 对照差异 |
| --- | --- | --- | --- |
| 每片 $A+B$ 全局加载指令数 | 256 线程 × 8 条 = **2,048 条** `LDG.32` | 256 线程 × 2 条 = **512 条** `LDG.128`（**压缩 75%**） | 原文同步在共享内存转置 $A$ 以加速 `LDS.128` |
| 输出写回指令数（每线程 `4×4`） | 16 条 32 位标量写 `STG.32` | 4 条 128 位向量写 `STG.128`（对齐完整时） | 本库同时覆盖全局加载与结果写回两端 |
| 非 4 倍数维度安全性 | 天然逐元素安全 | **三条件严格守卫 + 标量降级兜底** | 原文多假设尺寸已对齐，本库补齐工业级任意维度安全 |

## 四问讲透原理

行主序元素 `A[r, k]` 与 `B[k, c]` 启用 128 位向量化读取的充要对齐条件如下：

$$\text{pos}_A = (r_0 + r) \cdot K + \text{base} + k, \quad \text{ValidVec}_A \iff (r_0 + r < M) \land (\text{base} + k + 3 < K) \land (\text{pos}_A \bmod 4 = 0)$$

$$\text{InstrRatio} = \frac{N_{\text{elem}} / 4}{N_{\text{elem}}} = 25\% \quad (\text{单条 } \text{LDG.128} \text{ 替代 } 4 \text{ 条 } \text{LDG.32})$$

### 公式四问拆解

1. **Q1 它是什么（零幽灵符号）**：
   - `row0 + r` 为当前全局行号，`base + k` 为当前四元组在 $K$ 轴上的起始列号，`pos_A` 为以 `float` 个数计的一维偏移；
   - 由于每个 FP32（Single-Precision Floating-Point，32 位单精度浮点数）占 4 字节，物理字节偏移为 `4 * pos_A`，因此 `16 字节对齐` 严格等价于 `pos_A % 4 == 0`（前提是 `cudaMalloc` 提供的基地址已按 256 字节对齐）；
   - `base + k + 3 < K` 确保当前四元组内的第 0、1、2、3 个元素全部落在当前行内而不越界。
2. **Q2 为什么这样设计（反面推演）**：
   - **如果只检查 `base + k + 3 < K` 而漏掉 `pos % 4 == 0` 会怎样？** 当 $K=7$、第 1 行起点 `pos = 7` 时，字节偏移为 `28`（不是 16 的倍数），强行执行 `*reinterpret_cast<const float4*>(A + 7)` 在硬件上会直接触发 **Misaligned Address（未对齐内存访问非法异常）**，整个核函数崩溃！
   - **如果把 `A` 的对齐检查结果直接套用到 `B` 上会怎样？** `A` 的行距是 $K$，`B` 的行距是 $N$；可能 $K=16$ 全对齐而 $N=17$ 奇数行错位，必须分别为 $A$、$B$ 以及输出 $Y$ 独立核对对齐条件。
3. **Q3 解决什么硬件故障**：
   - 消除大量细碎 32 位全局访存指令造成的 SM（Streaming Multiprocessor，流式多处理器）指令发射管线拥塞，更充分地打满 DRAM（Dynamic Random-Access Memory，动态随机存取存储器）物理缓存行（32 字节扇区 / 128 字节缓存行）带宽。
4. **Q4 两组对比手算表**：

| 对比维度 | 完全对齐标准行（$K=16$，第 1 行起点 `r=1, base=0, k=0`） | 奇数行宽错位行（$K=7$，第 1 行起点 `r=1, base=0, k=0`） |
| --- | --- | --- |
| 线性偏移 `pos = r*K + base + k` | $1 \times 16 + 0 = 16$ | $1 \times 7 + 0 = 7$ |
| 字节偏移 `4 * pos` | `64 B`（`64 % 16 == 0`，完美踩中刻度线） | `28 B`（`28 % 16 == 12 != 0`，**未对齐！**） |
| 条件 `base+k+3 < K && pos%4 == 0` | `3 < 16` 且 `16 % 4 == 0` $\implies$ **True** | `3 < 7` 但 `7 % 4 == 3` $\implies$ **False** |
| 实际执行硬件指令 | 1 条 `LDG.E.128` 一次读入 4 个 `float` 至寄存器 `q` | 自动进入 `else` 标量循环，安全逐项读入 4 个有效元素，零异常零误差 |

## 执行流与易混点

### 硬件执行流

分发路径：`lab_gemm` $\to$ `gemms[4]` $\to$ `gemm_4` $\to$ `tiled_gemm<true, true, 0, 1, false>`（[kernel.cu](kernel.cu) 调 [gemm.cuh](../../common/gemm.cuh)）：

| 阶段 | 硬件主体层级 | 操作的数据与用途 | 安全与性能要点 |
| --- | --- | --- | --- |
| 1. 向量化装载 $A/B$ | 256 个 CUDA（Compute Unified Device Architecture，统一计算设备架构）线程 | 每线程仅跑 1 次循环体：先把 `float4 q{0,0,0,0}` 清零，满足三条件则 1 条 `float4` 读入，否则标量逐项补入有效位，再拆写进 `sa[0]`/`sb[0]` | `q` 预先清零保证越界尾槽自然补 `0.f`，绝不遗留垃圾值 |
| 2. 块屏障与外积计算 | 8 个 Warp（32-Thread Execution Group，线程束） | 经 `__syncthreads()` 后，沿用 V3 的 `4×8` 束映射与 `ar[2]/br[2]` 执行 `4×4` 外积 | 本版不改变共享内存读取逻辑 |
| 3. 向量化写回输出 | 每个有效线程 | 每行 4 列先在本地 `float4 q` 中算好 `alpha*acc + beta*C0`；若行有效、4 列完整且 `(r*N+c)%4 == 0`，则 1 条 `float4` 整行写出，否则退回标量写有效列 | 兼容任意非 4 倍数 $N$，绝不越界污染下一行 |

### 易混边界辨析

| 容易混淆的概念 | 精准边界辨析 |
| --- | --- |
| `reinterpret_cast<const float4*>` 会复制内存吗？ | **不会**。它只是告诉编译器把该已对齐地址按 16 字节向量解释从而生成 `LDG.128` 指令，既不分配显存也不修复错位地址。 |
| 把 `q` 的 4 个分量拆开写进 `sa`（`q.x, q.y, q.z, q.w`）会不会失去向量化意义？ | **不会**。核心省下的是面向高延迟 HBM（High Bandwidth Memory，高带宽显存）的 75% 全局加载指令发射量与总线事务数；拆写进片上 SRAM（Static Random-Access Memory，静态随机存取存储器）的代价低得多，且顺带兼容后续 V5 的 `Pad=1` 非对齐共享行距。 |

## 交互演示导览

打开 [vectorized-tutor.html](vectorized-tutor.html)，亲手测试对齐与降级边界：

- **原理与参数透视**：通过“单瓶 vs 4 瓶整箱补货”类比展示 `2,048 → 512` 条全局加载指令压缩全貌。
- **交互仿真实验室**：支持自由切换矩阵行宽 $K$（如 `16` 全对齐、`7` 行首错位、`17` 尾部残缺），实时在 16 字节对齐标尺上点击不同行号，观察哪些四元组走绿色 `LDG.128` 快车道、哪些触发黄色 `Fallback` 标量安全通道。
- **对比与避坑指南**：拆解“漏检 `pos % 4 == 0` 触发未对齐崩盘”和“误用 `A` 的对齐条件替代 `B`”两类经典工程事故，并呈现 V3 $\to$ V4 耗时腰斩的实测证据。

## 实验因果归因

数据摘自 [完整输出记录](../../reports/2026-11-01-delivery-correctness.json)、[基准原始记录](../../reports/2026-11-01-delivery-benchmark.json) 与 [资源账本](../../reports/2026-11-01-delivery-resources.txt)（`RTX 5080 Laptop GPU`，`sm_120`）：

| 观测指标 | 历史实测数值 | 科学因果归因与诚实边界 |
| --- | :---: | --- |
| 正确性校验（27 项尺寸） | 最大绝对误差 `9.0944342e-06` | 包含多种非 4 倍数奇偶尺寸全部通过，验证 `float4` 向量路径与标量降级分支数学完全等价（见 [verify.py](../../tests/verify.py) 与 [本轮报告](../../reports/2026-11-02-beginner-style.md)） |
| `[256, 256, 256]` 中位耗时 | `0.016976 ms`（较 V3 的 `0.031040 ms` **提速 1.83 倍**） | `256` 恰好是 4 的倍数，装载 $A/B$ 与写回 $Y$ 100% 命中 `128 位` 向量化快车道，全局访存指令发射量骤降 75%，带来本专题单步最显著的耗时跳降 |
| 编译资源账本 | `REG: 64`，`SHARED: 9,216 B`，`LOCAL: 0` | 为暂存 `float4 q` 与对齐判定，每线程寄存器从 56 增至 64，刚好严丝合缝卡在 4 块驻留生死线（$64 \times 256 \times 4 = 65,536$），未损失任何驻留率 |
| 动态安全检查边界 | 未通过初始化 | WSL（Windows Subsystem for Linux，Windows 下 Linux 子系统）下 WDDM（Windows Display Driver Model，Windows 显示驱动模型）调试接口限制导致动态检查未运行，见 [reports/README.md](../../reports/README.md) 与 [SCOPE.md](../../SCOPE.md) |

## 源码导航索引

| 文件与行段 | 模块职责 | 上游与扩展参考 |
| --- | --- | --- |
| [kernel.cu](kernel.cu) 第 14–20 行 | `gemm_4`：开启第 2 个模板开关 `Vector=true`，调用 `tiled_gemm<true, true, 0, 1, false>` | 对应 [AIInfraGuide 4.1](https://github.com/caomaolufei/AIInfraGuide/blob/c09d316f677a3f0111d5a218da6f120bf527c40e/docs/guides/%E6%A8%A1%E5%9D%97%E4%BA%8C-CUDA%E7%BC%96%E7%A8%8B%E4%B8%8E%E7%AE%97%E5%AD%90%E4%BC%98%E5%8C%96/4.1-CUDA%20GEMM%E7%AE%97%E5%AD%90%E6%80%A7%E8%83%BD%E4%BC%98%E5%8C%96.md) §7 向量化访存 |
| [common/gemm.cuh](../../common/gemm.cuh) 第 106–169 行 | `if constexpr (Vector)`：`A/B` 的 `float4` 向量化装载、三条件对齐校验与标量后备路径 | 固定来源见 [SOURCE.json](../../SOURCE.json) |
| [common/gemm.cuh](../../common/gemm.cuh) 第 305–337 行 | 输出 `Y` 的 4 列 `float4` 向量写回与尾列标量回退 | 配合 [common/api.cu](../../common/api.cu) 与 [执行与内存](../../common/执行与内存.md) 阅读 |

## 运行与下一步

先按 [构建说明](../../README.md#构建运行) 生成共享库，在仓库根目录运行：

```bash
cd /home/alibaba/projects/mlsys-learning-lab
.venv/bin/python cuda_kernels/tests/demo.py --family gemm --version 4
.venv/bin/python cuda_kernels/tests/verify.py --group gemm
.venv/bin/python cuda_kernels/tests/benchmark.py --family gemm --version 4 --trials 5 --warmup 10 --iters 10
```

- **下一步**：数据飞快地装进了共享内存，但在计算时同一列 4 个线程分别读取 `sa[0][k], sa[4][k], sa[8][k], sa[12][k]`，因为行宽 `16` 与 `32` 个物理存储体整除重合，瞬间触发 4 路排队冲突！进入 [版本V5-共享内存补齐](../版本V5-共享内存补齐/README.md)，只加 1 个空位就把冲突彻底清零！
- **上下导航**：上一版 [版本V3-线程束分块](../版本V3-线程束分块/README.md) · 总览 [矩阵乘法优化路线图](../README.md)。
