# V6双缓冲流水线

## 术语对照

| 缩写 | 英文全称 | 中文大白话含义 |
|---|---|---|
| GEMM | General Matrix Multiplication | 通用矩阵乘法，计算 $Y = \alpha A B + \beta C_0$ |
| GPU | Graphics Processing Unit | 图形处理器，靠流水线重叠掩盖数百周期显存延迟的硬件 |
| CUDA | Compute Unified Device Architecture | 统一计算设备架构，编写和调度显卡核函数的平台 |
| SM | Streaming Multiprocessor | 流式多处理器，内置 65,536 个 32 位物理寄存器与共享内存的车间 |
| HBM | High Bandwidth Memory | 高带宽显存，访问一次需 300–500 个时钟周期的外部大仓库 |
| SRAM | Static Random-Access Memory | 静态随机存取存储器，片上双缓冲共享区所在的高速内存 |
| FMA | Fused Multiply-Add | 融合乘加，单条计算仅需约 4 周期的算术核心指令 |
| FP32 | Single-Precision Floating-Point | 32 位单精度浮点数，每个占 4 字节 |
| WSL | Windows Subsystem for Linux | Windows 下的 Linux 子系统环境 |
| WDDM | Windows Display Driver Model | Windows 显示驱动模型 |

---

## 全局主线定位

- **课题总目标**：打破“先搬完、再算完、再搬下一片”的串行时间墙，在时间维度上实现全局显存预取与片上外积计算的重叠并行。
- **上阶段遗留卡点**：到 V5 为止，共享内存里只有**一套**公共盘（`Stages = 1`）。每算完一片后，必须先过屏障确保全块读完，再去苦等 HBM（High Bandwidth Memory，高带宽显存）长达 300–500 周期的下一片数据；搬数据期间强大的 FMA（Fused Multiply-Add，融合乘加）计算核心彻底停工挨饿。
- **本阶段核心问题与抽象思想**：为了不冲掉正在计算的数据，必须在共享内存里划出**两块独立的停机坪**（`sa[2]`、`sb[2]`，即 `Stage 0` 与 `Stage 1`）。开算第 `p` 片前，每个线程先把第 `p+1` 片的 4 个 $A$、4 个 $B$ 预先发往私有寄存器 `aheadA[4]`/`aheadB[4]`；在漫长的显存数据飞向寄存器的几百周期里，算术核心正好全速消费当前 `Stage` 的 16 步外积！算完再把 `ahead` 写入另一块停机坪 `next`，实现“乒乓交替”。
- **本阶段完成后主线推进到哪里**：开启模板第 4 参数 `Stages = 2`（`tiled_gemm<true, true, 1, 2, false>`），搭起完整的软件流水线骨架，但同时也亲手暴露出一个极其深刻的真实代价——为了存放 `aheadA[4]` 与 `aheadB[4]`，**每个线程**的寄存器用量从 **64 涨到 72**，且预取分支走标量而非 `float4`，直接为 V7 的 `cp.async` 硬件直通与专题 11 的寄存器悬崖埋下伏笔！
- **推荐先玩交互页**：打开 [double-buffering-tutor.html](double-buffering-tutor.html)，亲眼看清 `Stage 0 ↔ Stage 1` 乒乓切换、甘特图计算/访存重叠区域，以及 $K=17$ 两片流水线的逐拍轨迹。

## 困境与核心思路

### 生活类比与边界

把 V6 想象成**拥有两块案板（案板 0 和案板 1）的后厨流水线**：
- **V5 单案板**：学徒去冷库拿菜（300 秒），大厨干瞪眼；大厨炒完（100 秒），学徒才能再跑冷库。每道菜串行耗时 `400 秒`；
- **V6 双案板 + 围裙口袋**：
  1. **序幕预热**：学徒先把第 0 批菜铺满案板 0，全厨击掌确认（`__syncthreads()`）；
  2. **重叠主循环**：大厨刚要炒案板 0，学徒立刻下单把第 1 批菜从冷库先抱进自己的**围裙口袋（每线程私有寄存器 `aheadA[4]`/`aheadB[4]`）**，与此同时大厨全神贯注炒完案板 0 的 16 步外积；
  3. **乒乓交接**：案板 0 炒完后全厨同步，学徒把口袋里的第 1 批菜铺上案板 1，再次同步后大厨立刻转身炒案板 1，循环往复！

**类比的适用边界**：学徒的围裙口袋（`aheadA[4]` + `aheadB[4]` 共 8 个寄存器）会吃掉宝贵的每线程物理寄存器配额，导致单 SM（Streaming Multiprocessor，流式多处理器）同时能塞进的线程块从 4 块掉到 3 块；而且双份案板使每块共享内存翻倍至 `18,048 B`。

### 参数三要素

| 关键参数 | 物理含义 | 为何在教学中选这个数字 | 真实大模型或显卡尺度映射 |
| --- | --- | --- | --- |
| `Stages = 2`（`Stage 0 / Stage 1`） | 片上共享内存开辟的独立缓冲区套数 | 2 是实现“当前消费 + 下一片落位互不踩踏”乒乓交替的**最小缓冲级数**，单块共享内存 `18,048 B` 仍远低于 `49,152 B` 上限 | 工业级 Ampere/Hopper 算子常扩展至 3–4 级环形流水线（`Stages = 3/4`）以容纳更长显存延迟 |
| `K = 17`（$16 \times 1 + 1$） | 演示“两片乒乓 + 尾片截断”的极简点积长度 | `K=16` 只有 1 片无法触发预取交替，`K=32` 测不出尾部补零；`K=17` 恰好切出第 0 片（`base=0`，满 16 项进 `Stage 0`）和第 1 片（`base=16`，1 项真实 + 15 项越界补 `0.f` 进 `Stage 1`），用最少轮次走完序幕、重叠与收尾全生命周期 | 真实大模型中 $K=4096$ 切出 256 片，中间 254 轮都在完全相同的 `Stage 0 ↔ Stage 1` 之间往复乒乓 |
| `aheadA[4], aheadB[4]` | **每个线程**用于暂存下一片 $A/B$ 预取数据的 8 个私有寄存器 | 256 线程 × 每人 4 个 $A$ = 1,024 项刚好覆盖整张 `64×16` 下片；正是这额外的 8 个每线程寄存器，将编译账本从 64 推高至 **72 寄存器/线程** | 在支持 `cp.async` 的新架构（V7）中可彻底省掉这 8 个中转寄存器 |

### 方法全景定位

务必彻底区分本仓库中**两层不同尺度的双缓冲**：

| 缓冲层级 | 物理位置与归属主体 | 源码变量 | 掩盖的延迟目标 | 引入版本 |
| --- | --- | --- | --- | :---: |
| **内层：寄存器双缓冲** | 单个线程私有寄存器 | `ar[2][4]`, `br[2][4]` | 掩盖共享内存 SRAM（Static Random-Access Memory，静态随机存取存储器）约 20–30 周期延迟 | V2 起已有 |
| **外层：共享内存双缓冲** | 整个 256 线程块共享内存 + 私有 `ahead` | `sa[2]`, `sb[2]` + `aheadA[4]`, `aheadB[4]` | 掩盖外部 HBM（High Bandwidth Memory，高带宽显存）约 300–500 周期延迟 | **V6 新增（本版）** |

## 四问讲透原理

双缓冲流水线的理论总耗时下界（对比串行单缓冲）与停机坪翻转下标如下：

$$\text{next} = (\text{stage} + 1) \bmod 2, \quad T_{\text{serial}} = P \cdot (T_{\text{load}} + T_{\text{comp}})$$

$$T_{\text{pipe}} = T_{\text{load}} + (P - 1) \cdot \max(T_{\text{load}},\, T_{\text{comp}}) + T_{\text{comp}}$$

### 公式四问拆解

1. **Q1 它是什么（零幽灵符号）**：
   - $P = \lceil K / 16 \rceil$ 是沿 $K$ 轴切出的总片数（例如 $K=17$ 时 $P=2$，$K=4096$ 时 $P=256$）；
   - $T_{\text{load}}$ 是装载 1 片 $A/B$ 的显存延迟，$T_{\text{comp}}$ 是消费 1 片执行 16 步 `4×4` 外积的计算耗时；
   - `stage` 指向当前正在计算的共享缓冲区编号（0 或 1），`next` 指向下一片将要写入的备用缓冲区编号（1 或 0）。
2. **Q2 为什么这样设计（反面推演）**：
   - **如果忘了在预取前判断 `if (base + BK < K)` 会怎样？** 走到最后一片（例如 $K=17$ 的 `base=16`）时，程序会继续向 `base + BK = 32` 发起完全不存在的下一片越界读取，触发非法显存访问！
   - **为什么本仓库 V6 循环里仍然保留了 2 次 `__syncthreads()`（第 278 行与第 301 行），而不是某些教科书说的 1 次？** 仔细对源 [gemm.cuh](../../common/gemm.cuh)：本库 `aheadA/B` 是在循环开头读入私有寄存器，算完当前片后先过第 278 行屏障，再把 `aheadA/B` 写入 `sa[next]`/`sb[next]`，写完后必须再过第 301 行屏障才能让全块安全消费 `next`！文档绝不能把教科书理想化画法误写成当前源码行为。
   - **为什么实测 V6 反而比 V5 慢？** 对源可见两重硬原因：一是 V6 的 `ahead` 预取循环（第 211–230 行）走的是逐元素标量读而非 V4/V5 的 `float4` 向量读；二是 `aheadA[4]`/`aheadB[4]` 把**每个线程**的寄存器从 64 推高到 72，使单 SM（Streaming Multiprocessor，流式多处理器）驻留块数从 4 块跌至 3 块（跌 25%）！
3. **Q3 解决什么硬件故障**：
   - 建立“把长延迟全局访存指令提前发射到计算循环之前”的延迟隐藏骨架，让后续硬件流水线（V7 `cp.async`）能够无缝对接。
4. **Q4 两组对比手算表**：

以 $T_{\text{load}} = 300$ 周期、$T_{\text{comp}} = 200$ 周期估算理论隐藏潜力，并对照 $K=17$（2 片）与 $K=4096$（256 片）：

| 对比维度 | 极简两片场景（$K=17$, $P=2$ 片） | 工业大模型场景（$K=4096$, $P=256$ 片） |
| --- | --- | --- |
| 序幕与收尾状态 | 第 0 片（`k=0..15`）装 `Stage 0`；算 `Stage 0` 前预取第 1 片（仅 `k=16` 有效、15 槽填 `0.f`）进 `ahead`，算完写入 `Stage 1` 再消费 | 第 0 片装 `Stage 0`；中间 **254 轮**持续在 `Stage 0 ↔ Stage 1` 间重叠预取与计算；第 255 片停止预取安全收尾 |
| 串行理论耗时 $T_{\text{serial}}$ | $2 \times (300 + 200) = 1,000$ 周期 | $256 \times 500 = 128,000$ 周期 |
| 理想重叠耗时 $T_{\text{pipe}}$ | $300 + 1 \times 300 + 200 = 800$ 周期（省 20%） | $300 + 255 \times 300 + 200 = 77,000$ 周期（**省 39.8%，逼近理论极限**） |
| 实际源码关键制约 | 仅 1 次重叠机会，且 `[256,256,256]` 仅 16 片，寄存器膨胀代价占主导 | 大尺寸多片场景下，若改用向量化或异步预取，重叠红利全面盖过控制开销 |

## 执行流与易混点

### 硬件执行流

分发路径：`lab_gemm` $\to$ `gemms[6]` $\to$ `gemm_6` $\to$ `tiled_gemm<true, true, 1, 2, false>`（[kernel.cu](kernel.cu) 调 [gemm.cuh](../../common/gemm.cuh)）：

| 阶段 | 硬件主体层级 | 操作的数据与用途 | 真实源码同步点 |
| --- | --- | --- | --- |
| 1. 序幕冷启动 | 256 线程块 | 调用 `load(0, 0)`（走 `Vector=true` 的 `float4` 分支）填满 `sa[0]/sb[0]` | 第 198 行 `__syncthreads()` 确保 `Stage 0` 全员可见 |
| 2. 寄存器预取 | 每个 CUDA（Compute Unified Device Architecture，统一计算设备架构）线程 | 若 `base + BK < K`，将下一片分摊给自己的 4 个 $A$、4 个 $B$ 标量读入私有寄存器 `aheadA[4]`/`aheadB[4]`（越界补 `0.f`） | 仅写本线程私有寄存器，绝不触碰当前正在消费的共享区 |
| 3. 重叠外积计算 | 8 个线程束 | 消费当前 `sa[stage]`/`sb[stage]`，利用 `ar[2]/br[2]` 执行 16 步 `4×4` 外积累加进 `acc[4][4]` | 与步骤 2 发出的显存读取在时间轴上形成重叠窗口 |
| 4. 交接写入备用区 | 全块同步 + 每个线程 | 过第 278 行 `__syncthreads()` 后把 `aheadA/B` 写入 `sa[next]`/`sb[next]`，再过第 301 行 `__syncthreads()` 切换 `stage = next` | 尾片 `base + BK >= K` 自动跳过预取与回填 |

### 易混边界辨析

| 容易混淆的概念 | 精准边界辨析 |
| --- | --- |
| V6 既然开了 `Vector=true`，那所有循环都在用 `float4` 搬数据吗？ | **不是！** 核对 [gemm.cuh](../../common/gemm.cuh) 可知：只有第 0 片的 `load(0, 0)` 与最后的输出写回 `Y` 走了 `float4`；主循环里的 `aheadA/B` 预取（第 211–230 行）走的是逐项标量加载，这是 V6 实测慢于 V5 的直接机制原因之一。 |
| 只要用了双缓冲，寄存器用量就会保持不变吗？ | **不会**。本版每个线程额外持有 `aheadA[4]` + `aheadB[4]` 共 8 个寄存器，使单线程寄存器从 64 跃升至 72，直接踩下 SM（Streaming Multiprocessor，流式多处理器）驻留率悬崖（4 块 $\to$ 3 块）。 |

## 交互演示导览

打开 [double-buffering-tutor.html](double-buffering-tutor.html)，全方位拆解乒乓流水线：

- **原理与参数透视**：对比“单案板 vs 双案板 + 围裙口袋”与两层双缓冲对照表，附 $K=17$ 参数三要素解构看板。
- **交互仿真实验室**：支持单步推进 `Prologue → Prefetch(ahead) + Compute(Stage 0) → Commit(Stage 1) → Compute(Stage 1)`，同步高亮 **Stage 0 / Stage 1 状态卡**、**重叠甘特图时间轴** 与 `K=17` 第 1 片 15 槽补零明细。
- **对比与避坑指南**：深度剖析 V6 实测 `0.024896 ms` 慢于 V5 `0.016608 ms` 的双重真实原因（72 寄存器悬崖 + `ahead` 标量预取），建立不迷信“版本越大越快”的工程直觉。

## 实验因果归因

数据摘自 [完整输出记录](../../reports/2026-11-01-delivery-correctness.json)、[基准原始记录](../../reports/2026-11-01-delivery-benchmark.json) 与 [资源账本](../../reports/2026-11-01-delivery-resources.txt)（`RTX 5080 Laptop GPU`，`sm_120`）：

| 观测指标 | 历史实测数值 | 科学因果归因与诚实边界 |
| --- | :---: | --- |
| 正确性校验（27 项尺寸） | 最大绝对误差 `9.0944342e-06` | 包含奇数切片深度（如 $K=17, 33$）全通过，证明边界截断与乒乓交接严格保真（见 [verify.py](../../tests/verify.py) 与 [本轮报告](../../reports/2026-11-02-beginner-style.md)） |
| `[256, 256, 256]` 中位耗时 | `0.024896 ms`（慢于 V5 的 `0.016608 ms`；5 轮含 `0.014112 ms` 极值） | **极具教学价值的反直觉负结果**：一是主循环 `ahead` 预取走标量加载失去了 `float4` 红利；二是每线程寄存器 64 $\to$ 72 令单 SM（Streaming Multiprocessor，流式多处理器）驻留块数从 4 跌至 3；三是 `256` 尺寸仅 16 片且热身缓存命中高，延迟隐藏空间小 |
| 编译资源账本 | **`REG: 72`**，`SHARED: 18,048 B`，`LOCAL: 0` | 共享内存因 `Stages=2` 翻倍，每线程寄存器正好踩穿 64 块驻留生死线（$72 \times 256 = 18,432$，每 SM（Streaming Multiprocessor，流式多处理器）上限 65,536 仅容 3 块） |
| 动态安全检查边界 | 未通过初始化 | WSL（Windows Subsystem for Linux，Windows 下 Linux 子系统）下 WDDM（Windows Display Driver Model，Windows 显示驱动模型）调试接口未完成动态检查，详见 [reports/README.md](../../reports/README.md) 与 [SCOPE.md](../../SCOPE.md) |

## 源码导航索引

| 文件与行段 | 模块职责 | 上游与扩展参考 |
| --- | --- | --- |
| [kernel.cu](kernel.cu) 第 14–20 行 | `gemm_6`：将第 4 个模板参数 `Stages` 设为 `2`，调用 `tiled_gemm<true, true, 1, 2, false>` | 对应 [AIInfraGuide 4.1](https://github.com/caomaolufei/AIInfraGuide/blob/c09d316f677a3f0111d5a218da6f120bf527c40e/docs/guides/%E6%A8%A1%E5%9D%97%E4%BA%8C-CUDA%E7%BC%96%E7%A8%8B%E4%B8%8E%E7%AE%97%E5%AD%90%E4%BC%98%E5%8C%96/4.1-CUDA%20GEMM%E7%AE%97%E5%AD%90%E6%80%A7%E8%83%BD%E4%BC%98%E5%8C%96.md) §9 双缓冲流水线 |
| [common/gemm.cuh](../../common/gemm.cuh) 第 192–231 行 | 序幕 `load(0, 0)`、主循环 `stage`/`next` 切换与 `Stages == 2 && !Async` 的 `aheadA/B` 寄存器预取 | 固定来源见 [SOURCE.json](../../SOURCE.json) |
| [common/gemm.cuh](../../common/gemm.cuh) 第 278–302 行 | 消费后屏障、将 `aheadA/B` 写入 `sa[next]`/`sb[next]` 与第二道交接屏障 | 寄存器悬崖深度解析见 [专题11](../专题11-SASS级优化与寄存器调度/README.md) |

## 运行与下一步

先按 [构建说明](../../README.md#构建运行) 生成共享库，在仓库根目录运行：

```bash
cd /home/alibaba/projects/mlsys-learning-lab
.venv/bin/python cuda_kernels/tests/demo.py --family gemm --version 6
.venv/bin/python cuda_kernels/tests/verify.py --group gemm
.venv/bin/python cuda_kernels/tests/benchmark.py --family gemm --version 6 --trials 5 --warmup 10 --iters 10
```

- **下一步**：V6 靠每个线程的 8 个中转寄存器 `aheadA/B` 搬运下一片，既占用计算线程的手去写共享内存，又把每线程寄存器推上 72 踩塌了驻留率。进入 [版本V7-异步拷贝流水线](../版本V7-异步拷贝流水线/README.md)，召唤硬件直通指令 `cp.async` 绕过寄存器直达共享内存，把每线程寄存器重新压回 64！
- **上下导航**：上一版 [版本V5-共享内存补齐](../版本V5-共享内存补齐/README.md) · 总览 [矩阵乘法优化路线图](../README.md)。
