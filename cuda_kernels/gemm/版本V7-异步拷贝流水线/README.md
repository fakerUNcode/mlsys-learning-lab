# V7异步拷贝流水

## 术语对照

| 缩写 | 英文全称 | 中文大白话含义 |
|---|---|---|
| GEMM | General Matrix Multiplication | 通用矩阵乘法，计算 $Y = \alpha A B + \beta C_0$ |
| GPU | Graphics Processing Unit | 图形处理器，在 SM80 及以上配备全局到共享异步直通硬件的芯片 |
| CUDA | Compute Unified Device Architecture | 统一计算设备架构，编写和调度显卡核函数的平台 |
| SM | Streaming Multiprocessor | 流式多处理器，内部拥有 65,536 个 32 位寄存器与异步拷贝引擎的车间 |
| HBM | High Bandwidth Memory | 高带宽显存，外部大容量主显存 |
| SRAM | Static Random-Access Memory | 静态随机存取存储器，片上双缓冲共享区所在的高速内存 |
| PTX | Parallel Thread Execution | 并行线程执行虚拟汇编，内联编写 `cp.async` 指令的虚拟指令层 |
| SASS | Shader Assembly | 着色器原生机器汇编，本版被编译为 `LDGSTS`/`DEPBAR` 等真实硬件指令 |
| DMA | Direct Memory Access | 直接内存访问，绕过计算寄存器直达片上内存的后台搬运机制 |
| FMA | Fused Multiply-Add | 融合乘加，单条指令完成 $a \times b + c$ |
| FP32 | Single-Precision Floating-Point | 32 位单精度浮点数，每个占 4 字节 |
| WSL | Windows Subsystem for Linux | Windows 下的 Linux 子系统环境 |
| WDDM | Windows Display Driver Model | Windows 显示驱动模型 |

---

## 全局主线定位

- **课题总目标**：彻底解除数据预取对线程私有寄存器的占用，打通“全局显存直通共享内存”的硬件异步搬运通道。
- **上阶段遗留卡点**：V6 的双缓冲虽然搭好了两块共享停机坪（`Stage 0` 与 `Stage 1`），但预取过程依然是**两段式手工接力**——先从显存读入每个线程私有的 8 个中转寄存器 `aheadA[4]`/`aheadB[4]`，算完当前片再由线程亲手写回共享区。这不仅占用线程执行周期，还把**每个线程**的寄存器用量推高到 **72**，导致每个 SM（Streaming Multiprocessor，流式多处理器）的驻留线程块数从 4 跌到 3（骤降 25%）！
- **本阶段核心问题与抽象思想**：利用 NVIDIA Ampere 及更新架构（`__CUDA_ARCH__ >= 800`，含本机 `sm_120`）的硬件异步直通引擎 **`cp.async`**，让下一片数据直接从全局显存穿越硬件 DMA（Direct Memory Access，直接内存访问）通路写进共享内存 `sa[next]`/`sb[next]`，**彻底跳过那 8 个中转寄存器**！线程只需“下单（`commit_group`）→ 专心算当前片 → 收货（`wait_group 0`）→ 全块验收（`__syncthreads()`）”，同时越界尾槽由硬件零填充自动填 `0.f`。
- **本阶段完成后主线推进到哪里**：开启第 5 参数 `Async = true`（`tiled_gemm<true, true, 1, 2, true>`），编译账本成功把**每个线程**的寄存器从 72 **压回 64**（赢回第 4 个并发块！）；至此手写优化阶梯收官，接下来进入 V8 请独立工业库对答案，并在专题 11 深入原生汇编层解剖全部底层真相。
- **推荐先玩交互页**：打开 [async-copy-tutor.html](async-copy-tutor.html)，直观对比 V6 绕道寄存器 vs V7 直通共享内存的物理数据通路、观察 `72 → 64` 寄存器释放动画与 $K=17$ 尾片 15 槽硬件零填充。

## 困境与核心思路

### 生活类比与边界

把 V7 想象成**餐馆请了直通冷库与备用案板的专职传送带**：
- **V6 围裙口袋接力**：厨师（每个线程）要先自己抱菜进围裙口袋（占用 8 个私有寄存器 `aheadA/B`），炒完手里这锅还得腾出手把口袋里的菜倒上备用案板；
- **V7 硬件直通传送带**：厨师根本不用碰菜！只需给传送带发一张订单（`copy_async` + `commit_async`），然后双手腾空全速炒当前案板 0 的菜；传送带在后台把下一批菜直接送进备用案板 1。炒完菜后厨师先确认“我下的单传送带全送到了没”（`wait_async`），最后全桌 256 位厨师击掌验收（`__syncthreads()`）再一起开炒案板 1！

**类比的适用边界**：下单（`commit`）绝不等于到货；确认自己的单到了（`wait_group 0`）也绝不等于另外 255 位同事的单全到了，因此 `wait_async()` 后面**必须**紧跟全块屏障 `__syncthreads()`；此外本仓库为了兼容任意非 4 倍数行距，使用的是 **4 字节** `cp.async` 而非 16 字节宽版本。

### 参数三要素

| 关键参数 | 物理含义 | 为何在教学中选这个数字 | 真实大模型或显卡尺度映射 |
| --- | --- | --- | --- |
| $K = 17$（$16 \times 1 + 1$） | 演示两片异步乒乓与尾部硬件补零的点积长度 | 共享内存仅几十 KB 塞不下 $K=4096$ 所需的 `2 MB` 整条 $A+B$，必须按 $BK=16$ 切片；$K=16$ 只有 1 片无法流水，$K=32$ 测不出越界；$K=17$ 切出**第 0 片（`k=0..15` 满载进 `Stage 0`）与第 1 片（仅 `k=16` 有效、15 槽越界硬件填零进 `Stage 1`）**，是同时验证双缓冲与零填充的最小模型 | 真实大模型（如 LLaMA）中 $K=4096$ 切出 256 片，往复运行完全相同的 `Stage 0 ↔ Stage 1` 状态机 |
| `4` 字节 `cp.async` | 单条 `cp.async.ca.shared.global` 搬运宽度 | 任意 `float` 行距（含 `Pad=1` 后的 17/65）天然满足 4 字节对齐，确保不整除尺寸也能全覆盖而不崩盘 | 工业级对齐矩阵（如 CUTLASS）使用 16 字节 `cp.async.cg` 进一步降低指令数并绕过 L1 污染 |
| `REG: 72 → 64` | **每个线程**占用的 32 位物理寄存器变化 | 绕过 `aheadA[4]`/`aheadB[4]` 省下 8 个私有寄存器，恰好从 `72×256=18,432`（每 SM（Streaming Multiprocessor，流式多处理器）仅 3 块）回到 `64×256=16,384`（每块占四分之一，单车间满容 **4 块**） | 寄存器压回 64 是 256 线程块在 65,536 寄存器车间保住 4 块驻留率的硬生死线 |

### 方法全景定位

| 对比维度 | V6 寄存器预取双缓冲（`Async=false`） | V7 异步拷贝流水线（`Async=true`，本版） |
| --- | --- | --- |
| 物理搬运路径 | 全局显存 $\to$ 私有寄存器 `aheadA/B` $\to$ 共享内存 | **全局显存 $\xrightarrow{\text{硬件 DMA 直通}}$ 共享内存** |
| 每线程寄存器实测 | **72 个**（单 SM（Streaming Multiprocessor，流式多处理器）仅驻留 3 块 / 768 线程） | **64 个**（单车间回升至 **4 块 / 1,024 线程**） |
| 越界尾槽补零方式 | 线程执行三目分支写 `0.f` | `cp.async` 传 `src-size = 0`，**硬件不发全局读且自动填零** |
| 编译期装载优先级 | 首片走 `Vector`，主循环 `ahead` 走标量 | **`if constexpr (Async)` 优先于 `Vector`**，全片均走 4 字节 `cp.async`（`Vector` 仅影响写回 `Y`） |

## 四问讲透原理

本版核心 PTX（Parallel Thread Execution，并行线程执行虚拟汇编）直通指令与硬件零填充协议如下：

$$\texttt{cp.async.ca.shared.global}\; [\text{smem\_addr}],\; [\text{gmem\_ptr}],\; 4,\; \underbrace{(\text{valid}\; ?\; 4 : 0)}_{\text{src-size}}$$

$$\text{SM 驻留块数} = \left\lfloor \frac{65,536}{\text{REG}_{\text{thread}} \times 256} \right\rfloor : \quad \text{V6}(72) \to 3\text{ 块},\quad \text{V7}(64) \to \mathbf{4\text{ 块}}$$

### 公式四问拆解

1. **Q1 它是什么（零幽灵符号）**：
   - `smem_addr` 是经 `__cvta_generic_to_shared(dst)` 转换得到的 32 位共享内存空间偏移编码（不是 64 位通用指针）；
   - `gmem_ptr` 是合法全局显存源地址（越界时传入矩阵基址 `A` 或 `B`，绝不传野指针）；
   - 常量 `4` 表示写入共享内存的槽位总宽为 4 字节；末尾操作数 `src-size` 在有效时为 `4`（真实拷贝 4 字节），无效时为 `0`（不读全局内存、硬件直接向目的共享槽填 `0.0f`）。
2. **Q2 为什么这样设计（反面推演）**：
   - **如果省略 `wait_async()` 直接消费 `Stage 1` 会怎样？** 硬件异步拷贝还在路上，线程立刻读到上一轮残余的旧垃圾值，答案随机出错；
   - **如果只做 `wait_async()` 却删掉紧随其后的 `__syncthreads()` 会怎样？** `cp.async.wait_group 0` 只保证**当前单个线程**提交的拷贝组完成了，同块另外 255 个线程搬的数据未必到位！跨线程共享必须过块屏障；
   - **如果把无效项的 `gmem_ptr` 随便传成越界野指针会怎样？** 哪怕 `src-size = 0`，非法计算或传递坏地址依然存在未定义风险，传合法基址 `A`/`B` 才是最稳健的防御写法。
3. **Q3 解决什么硬件故障**：
   - 斩断“预取必经寄存器中转”的耦合，消除每线程 8 个额外寄存器开销与 `STS` 写入指令，同时由底层硬件在 `sm_120` 上生成原生 SASS（Shader Assembly，着色器原生机器汇编）指令 `LDGSTS`、`LDGDEPBAR` 与 `DEPBAR`。
4. **Q4 两组对比手算表**：

追踪 $K = 17$（$BK = 16$ 切分为第 0 片与第 1 片）中，线程 `tid = 0` 与 `tid = 1` 在第 1 片（`base = 16`）的拷贝行为对比：

| 对比维度 | 有效槽位（第 1 片 `base=16`, `r=0, k=0` $\to$ 全局 $k=16$） | 越界尾槽（第 1 片 `base=16`, `r=0, k=1` $\to$ 全局 $k=17$） |
| --- | --- | --- |
| 边界判定 `ok` | `row0+0 < M && 16+0 < 17` $\implies$ **True** | `16+1 < 17` 为假 $\implies$ **False** |
| 传入源指针 `src` | `A + row0 * 17 + 16`（真实末列地址） | `A`（安全合法基址，防越界异常） |
| 传入 `src-size` | **`4`** 字节 | **`0`** 字节 |
| 硬件实际动作 | 通过 DMA（Direct Memory Access，直接内存访问）从 HBM（High Bandwidth Memory，高带宽显存）直搬 4 字节进 `sa[1][0][0]` | **不发起任何全局显存事务**，硬件直接将 `sa[1][0][1]` 置为 `0.0f` |

## 执行流与易混点

### 硬件执行流

分发路径：`lab_gemm` $\to$ `gemms[7]` $\to$ `gemm_7` $\to$ `tiled_gemm<true, true, 1, 2, true>`（[kernel.cu](kernel.cu) 调 [gemm.cuh](../../common/gemm.cuh)）：

| 阶段 | 硬件主体层级 | 操作的数据与用途 | 同步合同 |
| --- | --- | --- | --- |
| 1. 序幕初片加载 | 256 线程块 + 异步拷贝引擎 | `load(0, 0)` 每线程提交 4 项 $A$ + 4 项 $B$ 的 4 字节 `cp.async` 并执行 `commit_async()` 打包入组 | 必须依次过 `wait_async()` 与 `__syncthreads()` 后方可消费 `Stage 0` |
| 2. 异步提交下片 | 每个 CUDA（Compute Unified Device Architecture，统一计算设备架构）线程 | 进入主循环且 `base + BK < K` 时，立刻调用 `load(base + BK, next)` 向备用停机坪下单并 `commit_async()` | 此时绝不允许读取 `next`，硬件在后台静默搬运 |
| 3. 重叠外积计算 | 8 个线程束 | 全速消费当前 `sa[stage]`/`sb[stage]`，更新每线程私有 `acc[4][4]` | 与步骤 2 的 DMA（Direct Memory Access，直接内存访问）拷贝完全并行重叠 |
| 4. 收货与全块验收 | 单线程等待 + 全块同步 | 算完先过第 278 行 `__syncthreads()`，再调 `wait_async()` 等本线程拷贝组归零，最后过第 301 行 `__syncthreads()` 翻转 `stage = next` | 三步职责各异，缺一不可 |

### 易混边界辨析

| 容易混淆的概念 | 精准边界辨析 |
| --- | --- |
| 模板传了 `Vector=true, Async=true`，那加载数据是用 16 字节 `cp.async` 吗？ | **不是！** 对源 [gemm.cuh](../../common/gemm.cuh) 第 82 行：`if constexpr (Async)` 优先于 `else if constexpr (Vector)`，本版全局到共享装载固定走 **4 字节** `cp.async`；`Vector=true` 只对最后的输出写回 `Y` 生效。 |
| 本版是 3 级或工业级 CUTLASS 多级流水线吗？ | **不是**。本版是 2 份共享缓冲（`Stages = 2`）的教学实现；当编译目标低于 `SM80` 时，由 `#else` 退回同步标量拷贝，本机 `sm_120` 走的是真实异步分支。 |

## 交互演示导览

打开 [async-copy-tutor.html](async-copy-tutor.html)，沉浸式观察异步直通微架构：

- **原理与参数透视**：并排对比 V6 绕道寄存器通路与 V7 硬件直通通路，展示 `REG: 72 → 64` 如何救回第 4 个并发块，以及 $K=17$ 两片与真实大模型 $K=4096$ 的尺度对照。
- **交互仿真实验室**：完整步进演示 `load(0,0) → wait/sync → load(16,1) + Compute(Stage 0) → wait_group 0 → __syncthreads() → Compute(Stage 1)`，点击第 1 片任意槽位查看 `src-size = 4` vs `0` 硬件零填充详情。
- **对比与避坑指南**：拆解“省略 `wait_group`”“只 wait 不 sync”“误认 4 字节为 16 字节”三类易错点及真实 `sm_120` 实测分析。

## 实验因果归因

数据摘自 [完整输出记录](../../reports/2026-11-01-delivery-correctness.json)、[基准原始记录](../../reports/2026-11-01-delivery-benchmark.json) 与 [资源账本](../../reports/2026-11-01-delivery-resources.txt)（`RTX 5080 Laptop GPU`，`sm_120`）：

| 观测指标 | 历史实测数值 | 科学因果归因与诚实边界 |
| --- | :---: | --- |
| 正确性校验（27 项尺寸） | 最大绝对误差 `9.0944342e-06` | 包含多种非整除 $K$ 维度全通过，验证硬件零填充与 `commit/wait/sync` 时序 100% 严密（见 [verify.py](../../tests/verify.py) 与 [本轮报告](../../reports/2026-11-02-beginner-style.md)） |
| `[256, 256, 256]` 中位耗时 | `0.027760 ms`（慢于 V5 的 `0.016608 ms`） | **诚实因果拆解**：一是本版为兼容任意行距选用 **4 字节** `cp.async`，每片需发射 `2,048` 条 `LDGSTS`（4 倍于 V5 的 `float4` 指令数）；二是 `256` 尺寸全网仅 16 个块、16 轮切片，尚不足以体现 4 块驻留率与超长延迟掩盖的优势；该现象并非 `cp.async` 失效，而是“4 字节颗粒度 + 小矩阵规模”的真实物理后果 |
| 编译资源账本 | **`REG: 64`**，`SHARED: 18,048 B`，`LOCAL: 0` | **最硬核的微架构证据**：相比 V6（`REG: 72`）精准省下 8 个每线程寄存器，单 SM（Streaming Multiprocessor，流式多处理器）驻留能力从 3 块回升至 **4 块**；反汇编确认已生成原生 `LDGSTS`/`LDGDEPBAR`/`DEPBAR` 指令 |
| 动态安全检查边界 | 未通过初始化 | WSL（Windows Subsystem for Linux，Windows 下 Linux 子系统）下 WDDM（Windows Display Driver Model，Windows 显示驱动模型）调试接口未完成动态检查，详见 [reports/README.md](../../reports/README.md) 与 [SCOPE.md](../../SCOPE.md) |

## 源码导航索引

| 文件与行段 | 模块职责 | 上游与扩展参考 |
| --- | --- | --- |
| [kernel.cu](kernel.cu) 第 14–20 行 | `gemm_7`：将第 5 参数 `Async` 设为 `true`，调用 `tiled_gemm<true, true, 1, 2, true>` | 对应 [AIInfraGuide 4.1](https://github.com/caomaolufei/AIInfraGuide/blob/c09d316f677a3f0111d5a218da6f120bf527c40e/docs/guides/%E6%A8%A1%E5%9D%97%E4%BA%8C-CUDA%E7%BC%96%E7%A8%8B%E4%B8%8E%E7%AE%97%E5%AD%90%E4%BC%98%E5%8C%96/4.1-CUDA%20GEMM%E7%AE%97%E5%AD%90%E6%80%A7%E8%83%BD%E4%BC%98%E5%8C%96.md) §10 异步复制 |
| [common/gemm.cuh](../../common/gemm.cuh) 第 17–51 行 | 三个内联 PTX（Parallel Thread Execution，并行线程执行虚拟汇编）原语：`copy_async`、`commit_async`、`wait_async` 及低架构后备分支 | 固定来源见 [SOURCE.json](../../SOURCE.json) |
| [common/gemm.cuh](../../common/gemm.cuh) 第 82–105 行、192–238 行、296–302 行 | 异步装载分支、主循环前置下单与收货屏障编排 | 真实 `sm_120` 反汇编拆解见 [专题11](../专题11-SASS级优化与寄存器调度/README.md) |

## 运行与下一步

先按 [构建说明](../../README.md#构建运行) 生成共享库，在仓库根目录运行：

```bash
cd /home/alibaba/projects/mlsys-learning-lab
.venv/bin/python cuda_kernels/tests/demo.py --family gemm --version 7
.venv/bin/python cuda_kernels/tests/verify.py --group gemm
.venv/bin/python cuda_kernels/tests/benchmark.py --family gemm --version 7 --trials 5 --warmup 10 --iters 10
```

- **下一步**：V0–V7 全是同源手写代码，万一在矩阵布局或语义上犯了同一个隐蔽错误怎么办？进入 [版本V8-cuBLAS对照](../版本V8-cuBLAS对照/README.md)，引入一条从源码到指令完全独立的官方高性能库路径交叉验算！
- **上下导航**：上一版 [版本V6-双缓冲流水线](../版本V6-双缓冲流水线/README.md) · 总览 [矩阵乘法优化路线图](../README.md)。
