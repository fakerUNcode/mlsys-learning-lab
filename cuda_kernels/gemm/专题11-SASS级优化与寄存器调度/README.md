# SASS调度专题

## 术语对照

| 缩写 | 英文全称 | 中文大白话含义 |
|---|---|---|
| GEMM | General Matrix Multiplication | 通用矩阵乘法，本专题聚焦其编译后的底层机器指令行为 |
| GPU | Graphics Processing Unit | 图形处理器，底层由原生机器汇编直接驱动硬件发射器的芯片 |
| CUDA | Compute Unified Device Architecture | 统一计算设备架构，从 C++ 经虚拟汇编编译到机器码的软件栈 |
| SM | Streaming Multiprocessor | 流式多处理器，拥有 65,536 个 32 位寄存器与 4 路寄存器存储体的车间 |
| Warp | 32-Thread Execution Group | 线程束，发射器按记分牌状态动态挑选就绪指令的 32 线程小队 |
| PTX | Parallel Thread Execution | 并行线程执行虚拟汇编，假定无限虚拟寄存器的跨代中间指令层 |
| SASS | Shader Assembly | 着色器原生机器汇编，本机 `sm_120` 硬件实际执行的底层二进制指令 |
| SRAM | Static Random-Access Memory | 静态随机存取存储器，片上寄存器堆与共享内存的物理硬件 |
| FMA | Fused Multiply-Add | 融合乘加，原生机器指令写为 `FFMA`，单拍需同时读 3 个源寄存器 |
| ILP | Instruction-Level Parallelism | 指令级并行度，单线程内互不依赖、可交错隐藏延迟的指令数 |
| cuBLAS | CUDA Basic Linear Algebra Subprograms | 官方高性能基础线性代数库，依靠深度汇编微操榨出极限吞吐 |
| WSL | Windows Subsystem for Linux | Windows 下的 Linux 子系统环境 |
| WDDM | Windows Display Driver Model | Windows 显示驱动模型 |

---

## 全局主线定位

- **课题总目标**：穿透 CUDA（Compute Unified Device Architecture，统一计算设备架构）C++ 源码表象，直接剖析本仓库在 `sm_120` 架构上真实编译出的资源账本与原生汇编指令，彻底解开 GEMM（General Matrix Multiplication，通用矩阵乘法）最后 10%–20% 性能差距的硬件黑盒。
- **上阶段遗留卡点**：走完 V0–V8 后，两个只看 C++ 代码完全解释不了的谜题摆在眼前：第一，为什么 V6 **每个线程**多用区区 8 个寄存器（`64 → 72`），单个 SM（Streaming Multiprocessor，流式多处理器）的并发线程块数就暴跌 25%？第二，既然 V5 已经消除了共享内存存储体冲突，手写代码为何仍略慢于官方库 cuBLAS（Basic Linear Algebra Subprograms，NVIDIA 官方高性能基础线性代数库）？
- **本阶段核心问题与抽象思想**：围绕 `ptxas` 后端生成的 SASS（Shader Assembly，着色器原生机器汇编）三座隐形大山展开精准解构——**物理寄存器分配悬崖（64 vs 72）**、**寄存器堆 4-Bank 冲突与 `.reuse` 操作数重用缓存**、以及 **硬件记分牌依赖屏障 `&wr`/`&req`**，看懂编译器如何把多条 `LDS.128` 加载与 `FFMA` 外积严丝合缝地交错流水。
- **本阶段完成后主线推进到哪里**：完成从算法分块、访存对齐到机器指令调度的全栈闭环，能够读懂 `cuobjdump` 输出与真实硬件资源报告，不再盲目猜测编译器行为。
- **推荐先玩交互页**：打开 [sass-register-tutor.html](sass-register-tutor.html)，亲手拖动 **65,536 寄存器悬崖滑块** 看第 4 个块如何被踢出车间、点选 `FFMA` 观察 4-Bank 碰撞与 `.reuse` 救场，并单步追踪本仓库真实 `sm_120` 记分牌时间轴！

## 困境与核心思路

### 生活类比与边界

把每个 SM（Streaming Multiprocessor，流式多处理器）想象成一间**配有 65,536 个私人储物柜的自动化大厨房**：
- **机制一（64→72 储物柜悬崖）**：每个 256 人的厨师班组进场前必须领齐专属储物柜。每人领 64 个柜子时，4 个班组刚好占满 $4\times256\times64 = 65,536$ 个柜子；一旦 V6 每人多领 8 个临时柜子装 `aheadA/B`（变成 72 个），4 个班组就需要 `73,728` 个柜子装不下了，第 4 个班组直接被请出门外，厨房瞬间少掉四分之一人手！
- **机制二（4 窗口撞车与 `.reuse` 手边托盘）**：65,536 个柜子共用 **4 个物理取料窗口（4 个 Register Bank，按编号模 4 分配）**。炒一道 `FFMA` 菜要同拍拿 3 种调料，若落在同一窗口就要排队。聪明的帮厨第一次拿出高频调料 `R32` 时，给它贴上 **`.reuse`** 标签放进**手边托盘（Reuse Cache）**，接下来连续 3 道菜直接顺手抓走，再也不去堵 0 号窗口！
- **机制三（记分牌取货单 `&wr` / `&req`）**：厨师一口气向共享内存冷库连下 6 张 `LDS.128` 提货单，分别编号 `1` 到 `6`（`&wr=0x1..0x5`）。只要 1 号单的肉先到（`&req={1}`），立刻点火开炒前 4 道菜，绝不傻等 2–6 号单全部到齐才动勺！

**类比的适用边界**：并发班组数（Occupancy）不是越高就绝对越快——若强行用 `__launch_bounds__` 把寄存器压得太死，导致活跃变量塞不下而溢出到高延迟本地显存（`LOCAL > 0`），性能反而会断崖式崩塌。

### 参数三要素

| 关键参数 | 物理含义 | 为何在教学中选这个数字 | 真实大模型或显卡尺度映射 |
| --- | --- | --- | --- |
| `65,536` 寄存器/车间 | 单个 SM（Streaming Multiprocessor，流式多处理器）拥有的 32 位物理寄存器总容量 | 除以 256 线程/块 × 4 块刚好精确等于 **64 寄存器/线程**，是解释 V6（72）→ V7（64）驻留块数 `3 ↔ 4` 跳变的物理基石 | NVIDIA Volta / Ampere / Ada / Blackwell（含本机 `sm_120`）每车间均保持 65,536 个 32 位寄存器 |
| `4` 个寄存器 Bank | 物理寄存器堆按 `reg_id % 4` 划分的 SRAM（Static Random-Access Memory，静态随机存取存储器）读端口数 | `FFMA Rd, Ra, Rb, Rc` 单条指令同拍需读 3 个源操作数，最容易在 4 个端口上撞车；以真实指令 `0f60: FFMA R52, R32.reuse, R12, R53` 中 `R32` 与 `R12` 同落 Bank 0 为活样本 | 所有现代 GPU（Graphics Processing Unit，图形处理器）底层编译器寄存器染色均以消除 4-Bank 冲突为核心目标 |
| `&wr=0x1..0x5` | 硬件分配给长延迟 `LDS.128` 加载指令的记分牌屏障编号 | 本仓库 V7 真实反汇编片段 `0ef0–0f90` 恰好连发 6 条共享加载并仅靠 `&req={1}` 提前点火 4 条 `FFMA`，一屏看尽指令级延迟隐藏 | cuBLAS（Basic Linear Algebra Subprograms，NVIDIA 官方高性能基础线性代数库）等工业内核进一步把 `LDS.128` 穿插进 `FFMA` 之间，实现双发射零气泡 |

### 方法全景定位

| 优化层面 | CUDA（Compute Unified Device Architecture，统一计算设备架构）C++ 源码可见度 | 核心控制杠杆 | 解决的底层硬件瓶颈 |
| --- | --- | --- | --- |
| 寄存器数量预算 | 编译日志 `-v` / 资源账本可见 | 消除中转数组（如 V7 去掉 `aheadA/B`）或谨慎使用 `__launch_bounds__` | 守住 64 寄存器/线程生死线，防止驻留块数 4→3 悬崖与 `LOCAL` 溢出 |
| 寄存器 4-Bank 与 `.reuse` | 仅 SASS（Shader Assembly，着色器原生机器汇编）可见 | 保持 `4×4` 外积结构让编译器连续复用 `Ra`/`Rb` | 避免单条 `FFMA` 三操作数同 Bank 串行取数 |
| 记分牌 `&wr` / `&req` | 仅 SASS（Shader Assembly，着色器原生机器汇编）可见 | `#pragma unroll` 展开 + `ar[2]/br[2]` 双片段预读 | 批量前置发射多条 `LDS.128` 并分批精准等待，掩盖 20–30 周期共享延迟 |

## 四问讲透原理

驻留率台阶公式与寄存器堆 4-Bank 映射规则如下：

$$\text{ActiveBlocks}_{\text{reg}} = \left\lfloor \frac{65,536}{\text{align}_8(\text{REG}_{\text{thread}}) \times \text{ThreadsPerBlock}} \right\rfloor$$

$$\text{RegBank}(R_n) = n \bmod 4 \quad \Big(\text{例：} R_{32}\bmod 4 = 0,\; R_{12}\bmod 4 = 0 \implies \text{同落 Bank 0}\Big)$$

### 公式四问拆解

1. **Q1 它是什么（零幽灵符号）**：
   - `REG_thread` 是编译器为**单个线程**分配的 32 位物理寄存器数，`align_8` 表示硬件通常以 Warp（32-Thread Execution Group，线程束）为单位按 8 的倍数颗粒度向上对齐计费（如 65 个也按 72 计费）；
   - `ThreadsPerBlock = 256` 是本仓库每个线程块的固定线程数；
   - `RegBank(R_n)` 是编号为 $n$ 的物理寄存器所属的 4 个内部读取窗口编号（0, 1, 2, 3）。
2. **Q2 为什么这样设计（反面推演）**：
   - **如果单个线程只多写了一个临时变量，让寄存器从 64 变成 65 会怎样？** 受 8 粒度对齐规则影响，硬件直接按 **72 个/线程**扣费，每块需求跳至 `18,432`，单 SM（Streaming Multiprocessor，流式多处理器）立刻从 4 块掉成 3 块——区区 1 个临时变量就吃掉 25% 并发度！
   - **如果强行用编译参数把确实需要 72 个寄存器的核函数硬压到 48 个会怎样？** 编译器被迫插入 `STL`/`LDL` 指令将活跃累加器倒腾到高延迟本地显存（`LOCAL > 0`），寄存器溢出带来的几百周期延迟会把高驻留率的好处吞噬殆尽。
   - **如果 `0f60–0f90` 四条 `FFMA` 没有给 `R32` 打 `.reuse` 标签会怎样？** 每条指令都要重新去 Bank 0 争抢读端口，与同处 Bank 0 的 `R12` 发生撞车，算术流水线频频插气泡。
3. **Q3 解决什么硬件故障**：
   - 精准定位为何 V6 出现驻留率下跌、为何 `4×4` 外积在硬件上天然利于 `.reuse` 缓存命中、以及为什么无依赖批量发射 `LDS.128` 配合 `&req={1}` 能极大压缩算术单元等待时间。
4. **Q4 两组对比手算表**：

| 对比维度 | 驻留率生死线对照（V7 `64 REG` vs V6 `72 REG`） | 真实 `sm_120` 片段 `0f60–0f90` 端口与记分牌对照 |
| --- | --- | --- |
| 单个线程资源 / 源操作数 | V7：64 寄存器/线程；V6：72 寄存器/线程（多出 `aheadA/B` 8 个） | `0f60`: `FFMA R52, R32.reuse, R12, R53 &req={1}`；`0f70`: `FFMA R48, R32.reuse, R14.reuse, R51` |
| 单块需求 / Bank 分布 | V7：`16,384`/块；V6：`18,432`/块 | `R32`（Bank 0）首次载入后锁入 Reuse Cache，后续 `0f70/0f80/0f90` 均免访问 Bank 0，`0f90` 去掉 `.reuse` 释放槽位 |
| 单 SM（Streaming Multiprocessor，流式多处理器）并发能力 / 记分牌 | V7：$\lfloor 65536/16384 \rfloor = \mathbf{4}$ 块（1,024 线程）；V6：$\lfloor 65536/18432 \rfloor = \mathbf{3}$ 块（768 线程，**-25%**） | `0f00–0f50` 连发 6 条 `LDS.128` 挂 `&wr=0x1..0x5`；`0f60` 仅等 `&req={1}` 到货即点火，无需等 2–5 号加载完成 |
| 工程结论 | 省掉 8 个中转寄存器 = 零溢出夺回 25% 并发度 | 高 ILP（Instruction-Level Parallelism，指令级并行度）+ `.reuse` + 记分牌分批等待是接近硬件峰值的三大底层支柱 |

## 执行流与易混点

### 硬件执行流

直接摘自本仓库 V7 编译产物 `kernel.cu.o` 反汇编的真实 `sm_120` SASS（Shader Assembly，着色器原生机器汇编）执行流（地址 `0ef0`–`0f90`）：

| 指令地址与指令 | 硬件执行主体 | 操作的数据与记分牌行为 | 微架构目的 |
| --- | --- | --- | --- |
| `0ef0–0f50`（6 条 `LDS.128` + 1 条 `LDS`） | Warp（32-Thread Execution Group，线程束）发射器与共享内存管线 | 将共享内存中的 $A/B$ 片段批量载入各线程物理寄存器 `R12, R32, R4, R20, R24, R16, R30`，分别挂接 `&wr=0x1` 至 `0x5` | 连续前置发射多条独立加载，打满共享内存读流水线 |
| `0f60` `FFMA R52, R32.reuse, R12, R53 &req={1}` | 单精浮点核心 + 操作数收集器 | 检查 `&req={1}` 确认 `R32` 到货即执行首次乘加，并将 `R32` 锁入 Reuse Cache | 无需等待 2–5 号单到货即可提前点火计算 |
| `0f70–0f80` `FFMA ... R32.reuse ...` | 单精浮点核心 | 直接从 Reuse Cache 喂入 `R32` 与 `R14.reuse`，避开 Register File Bank 0 读端口冲突 | 消除 4-Bank 冲突并降低寄存器堆动态功耗 |
| `0f90` `FFMA R51, R32, R15, R54` | 单精浮点核心 | 第 4 次消费 `R32` 后取消 `.reuse` 后缀，释放重用缓存槽位给下一行外积寄存器 | 精准管理硬件稀缺的 Reuse Cache 槽位 |

### 易混边界辨析

| 容易混淆的概念 | 精准边界辨析 |
| --- | --- |
| PTX（Parallel Thread Execution，并行线程执行虚拟汇编）就是显卡最终执行的机器码吗？ | **不是**。PTX（Parallel Thread Execution，并行线程执行虚拟汇编）只是虚拟中间指令，假设无限寄存器；真正的物理寄存器分配、4-Bank 染色、`.reuse` 标记与记分牌控制码全部在 `ptxas` 生成 SASS（Shader Assembly，着色器原生机器汇编）阶段完成。 |
| 为什么手写 V7 已经有了 `.reuse` 和记分牌，依然略慢于 V8？ | 工业级库（如 cuBLAS（Basic Linear Algebra Subprograms，NVIDIA 官方高性能基础线性代数库））还有三项深度微操：跨 $k$ 步把 `LDS.128` 穿插进 16 条 `FFMA` 内部；用统一寄存器 `UR` 卸载地址算术指令；精细设定每条指令的 Stall 周期以消除写后读端口冲突。 |

## 交互演示导览

打开 [sass-register-tutor.html](sass-register-tutor.html)，亲手把玩显卡最底层的三个硬件调节器：

- **原理与参数透视**：展示本仓库 V0–V7 完整 `sm_120` 真实资源账本与“65,536 储物柜大厨房”全景类比。
- **交互仿真实验室**：三合一硬件微架构沙盒——① **65,536 寄存器悬崖滑块**（拖动 `REG/thread` 实时观察 8 粒度对齐与 64→72 跌块瞬间）；② **4-Bank 冲突与 `.reuse` 缓存步进器**（单步看 `0f60–0f90` 如何规避 Bank 0 拥堵）；③ **真实 `sm_120` 记分牌时间轴**（动态高亮 `&wr=0x1..0x5` 与 `&req={1}` 提前点火）。
- **对比与避坑指南**：深度拆解“强压 `__launch_bounds__` 导致 `LOCAL` 寄存器溢出灾难”与“为何手写 C++ 仍距官方库有最后 10%–20% 差距”。

## 实验因果归因

全部编译资源数据直接摘自本仓库真实构建产物 [2026-11-01-delivery-resources.txt](../../reports/2026-11-01-delivery-resources.txt)（目标架构 `sm_120`，每块 256 线程，`STACK=0` 且 `LOCAL=0` 零溢出）：

| 版本 | 对应内核机制 | 每线程寄存器 | 每块共享内存 | 每块总寄存器需求 | 65,536 上限下可驻留块数 | 因果归因 |
| --- | --- | :---: | :---: | :---: | :---: | --- |
| **V0** | 朴素矩阵乘法 | 37 | 0 B | `9,472` | 受线程上限而非寄存器制约 | 仅存坐标与单累加器 |
| **V1** | `16×16` 共享分块 | 40 | `3,072 B` | `10,240` | 6 块（1,536 线程） | 少量片上地址偏移增量 |
| **V2 / V3** | `4×4` 外积 / 束映射 | 56 | `9,216 B` | `14,336` | 4 块（1,024 线程） | `acc[4][4]` 与 `ar/br` 片段上寄存器 |
| **V4 / V5** | `float4` / 补齐 `+1` | **64** | `9,216` / `9,536 B` | `16,384` | **4 块（恰好踩住生死线）** | `float4 q` 占满至 64 但未越界 |
| **V6** | `aheadA/B` 双缓冲 | **72** | `18,048 B` | `18,432` | **3 块（768 线程，-25%！）** | 8 个中转寄存器击穿 64 生死线 |
| **V7** | `cp.async` 直通共享 | **64** | `18,048 B` | `16,384` | **4 块（1,024 线程，回升！）** | 绕过中转寄存器，精准夺回第 4 块 |

**诚实边界声明**：上表为编译器静态资源账本与反汇编证据，动态安全检查在 WSL（Windows Subsystem for Linux，Windows 下 Linux 子系统）的 WDDM（Windows Display Driver Model，Windows 显示驱动模型）环境下初始化失败，完整范围与报告说明见 [reports/README.md](../../reports/README.md) 与 [SCOPE.md](../../SCOPE.md)。

## 源码导航索引

| 文件与验证载体 | 模块职责 | 关联说明 |
| --- | --- | --- |
| [2026-11-01-delivery-resources.txt](../../reports/2026-11-01-delivery-resources.txt) 第 479–688 行 | 全族 V0–V8 的 `ptxas` 静态资源账本（`REG/SHARED/STACK/LOCAL`） | 64 vs 72 寄存器悬崖的一手实测证据 |
| [版本V7-异步拷贝流水线/kernel.cu](../版本V7-异步拷贝流水线/kernel.cu) 与 [common/gemm.cuh](../../common/gemm.cuh) | 生成真实 `0ef0–0f90` 汇编片段与 `LDGSTS`/`DEPBAR` 的 C++ 源码源头 | 对照 [版本V6](../版本V6-双缓冲流水线/README.md) 与 [版本V7](../版本V7-异步拷贝流水线/README.md) 阅读 |
| [reports/README.md](../../reports/README.md) 与 [SOURCE.json](../../SOURCE.json) | 完整硬件环境记录、导出方法与上游来源清单 | 配合 [执行与内存](../../common/执行与内存.md) 巩固体系结构 |

## 运行与下一步

不需要任何第三方剖析工具，本仓库编译出的中间 `.o` 文件与资源报告就在本地，可直接在仓库根目录执行以下命令亲眼核验：

```bash
cd /home/alibaba/projects/mlsys-learning-lab
# 1. 反汇编 V7 目标文件，查看真实 sm_120 的 LDS.128、FFMA、.reuse 与 &wr/&req 记分牌
/usr/local/cuda/bin/cuobjdump --dump-sass \
  cuda_kernels/build/CMakeFiles/cuda_lab.dir/gemm/版本V7-异步拷贝流水线/kernel.cu.o \
  | grep -E "LDS\.128|FFMA|LDGSTS|DEPBAR" | head -n 40

# 2. 对比 V6 与 V7 的编译期寄存器与共享内存账本（观察 72 -> 64 寄存器变化）
grep -A 6 "版本V[67]" cuda_kernels/reports/2026-11-01-delivery-resources.txt
```

- **下一步与回溯**：回到 [矩阵乘法优化路线图](../README.md) 统筹回顾 V0–V8 全链路，或重访 [版本V7-异步拷贝流水线](../版本V7-异步拷贝流水线/README.md) 与 [版本V8-cuBLAS对照](../版本V8-cuBLAS对照/README.md) 对照源码与汇编。
