# V6线程束寄存器交换

## 术语对照

| 缩写 | 英文全称 | 中文大白话含义 |
|---|---|---|
| GPU | Graphics Processing Unit | 图形处理器，支持束内寄存器直连互传的并行硬件 |
| CUDA | Compute Unified Device Architecture | 统一计算设备架构，提供束洗牌原语的显卡编程平台 |
| Warp | 32-Thread Execution Group | 32 线程执行束，能够通过寄存器直连交换数据的 32 人班组 |
| HBM | High Bandwidth Memory | 高带宽全局显存，存储输入数组 `x` 与块和输出 `y` |
| SRAM | Static Random-Access Memory | 片上高速静态内存，本版仅用极少数槽位承接 8 束小计与广播 |
| FP32 | Single-Precision Floating Point | 32 位单精度浮点数，`float` 的存储精度 |
| FP64 | Double-Precision Floating Point | 64 位双精度浮点数，验证参考值精度 |
| RAII | Resource Acquisition Is Initialization | 资源获取即初始化，对象析构时自动释放显存 |
| WSL | Windows Subsystem for Linux | Windows 的 Linux 子系统 |
| WDDM | Windows Display Driver Model | Windows 显示驱动模型 |

---

## 全局主线定位

- **课题总目标**：用硬件级寄存器直连指令取代同束内部的共享内存读写中转，并把“两级块内归约”沉淀为全仓库复用的公共原语 `lab::block_reduce`（后续 V7、`softmax`、`online`、`fusion` 与 `attention` 全都依赖它）。
- **上阶段遗留卡点**：在 V5 中，哪怕数据已经收拢到同一个 32 线程 Warp（32-Thread Execution Group，32 线程执行束）内部，每做一次折半依然要先写进片上 SRAM（Static Random-Access Memory，片上高速静态内存）数组 `sm`、执行一次 `__syncwarp()`、再从 `sm` 读出来——同桌 32 人手里的数字本来就躺在各自超高速寄存器里，却要反复绕道共享公告板传纸条。
- **本阶段核心问题与抽象思想**：能否让同束 32 个线程跳过共享内存，直接读取右边邻居寄存器里的数值？V6 调用 [common/core.cuh](../../common/core.cuh) 的两级 `lab::block_reduce(value, sm)`——**第一层**由全块 8 个束各自并行调用 `warp_reduce`（用 `__shfl_down_sync(0xffffffffu, v, s)` 按 `s = 16, 8, 4, 2, 1` 寄存器直连求和），每束仅由组内 0 号座位 `lane 0` 把 1 份束和写入 `scratch[wid]`（仅 8 个槽位 `0..7`）；**第二层**过一次全块屏障后，仅由第 0 束读入这 8 份束和（其余 24 个座位补 `0.f`）再做一轮 `warp_reduce`，最后由块内线程 0 写入广播槽 `scratch[31]` 让全块所有线程读到一致的全块总和。
- **完成后主线推进**：块内归约彻底从“手写 256 槽共享树”升级为“高内聚、可复用的两级寄存器洗牌原语”；但块外网格仍随输入线性膨胀（每块最多 512 项），且每线程每次只读 1 个 `float`（4 字节），自然引出收官之作 V7 的 `float4` 向量化跨步循环。
- **交互实验室入口**：打开 [V6 光学亚克力交互仿真（warp-shuffle-reduce-tutor.html）](warp-shuffle-reduce-tutor.html)，亲眼跟踪 `__shfl_down_sync` 箭头如何在 32 个寄存器通道间直连跳跃、8 位桌长（`lane 0`）如何向 `scratch[0..7]` 交单，以及为何最终用 `scratch[31]` 全块广播！

## 困境与核心思路

### 12岁生活类比

把 256 线程想象成大食堂里的 8 张 32 人圆桌，从“贴公告板传纸条”升级为**“同桌口头报数 + 桌长交 8 张单”**：

- **V5 的旧流程**：每张桌都要把全员的数贴到大公告板（共享数组 `sm`），全厅等齐后一层层撕贴合并。
- **V6 的两级新流程**：
  1. **第一级（8 桌并行口头报数）**：每桌 32 人坐在各自座位（`lane = 0..31`），直接口头向右边第 16、8、4、2、1 位邻居问出对方手里的旧数加到自己心里（`__shfl_down_sync` 寄存器直连，一张纸条都不写）。5 轮口头报数后，每桌的**桌长（`lane == 0`）**手里攥着全桌 32 人的总和。
  2. **桌长交单 + 公告板集合**：8 位桌长各自只往公告板 `scratch[0..7]` 写 1 张小计，全厅敲钟等齐（第 1 次 `__syncthreads()`）。
  3. **第二级（第 0 桌汇总 8 张单 + 全厅广播）**：第 0 桌的前 8 人拿走 `scratch[0..7]`（第 8～31 位空座手拿中性值 `0.f` 凑齐 32 人），再做一轮 5 步口头报数得出全块总账；0 号桌长把总账抄在公告板角落的广播位 `scratch[31]`，全厅等齐读取后再确认读完（以便下次安全复用公告板）。
- **类比边界**：口头报数（寄存器交换）只能在**同桌 32 人之间**直接发生，跨桌依然需要共享内存公告板与全块屏障；此外 5 轮向下报数结束后，**只有桌长 `lane 0` 手里的数才是完整的全桌和**，`lane 1..31` 手里只是半成品，绝不能拿来重复相加。

### 参数三要素

| 参数 | 物理含义 | 教学选数理由 | 真实大模型尺度映射 |
| --- | --- | --- | --- |
| `s = 16, 8, 4, 2, 1` | `warp_reduce` 中 `__shfl_down_sync` 每次向右跨通道取值的偏移量 | 32 通道束恰好经 $\log_2 32 = 5$ 步在寄存器内把 32 个数汇聚到 `lane 0`，零共享内存访问 | 几乎所有现代大模型算子（FlashAttention、LayerNorm、RMSNorm、Softmax）的束内归约都以此 5 步循环为底座 |
| `0xffffffffu`（全 32 位掩码） | 标明本束 32 个线程全部活跃参与寄存器交换的位掩码 | 提醒初学者：即便第二层只有 8 份有效束和，其余 24 个座位也必须填 `0.f` 坐满参与，不能用 `if (lane < 8)` 把它们挡在洗牌指令外 | Volta 及之后独立线程调度硬件要求掩码与真实到达洗牌点的活跃线程集严格一致 |
| `scratch[0..7]` 与 `scratch[31]` | `block_reduce` 在共享内存中实际使用的 8 个束和槽与 1 个广播槽 | 256 线程恰好分成 `wid = 0..7` 共 8 束，特意区分“第 0～7 槽存束和”与“第 31 槽仅作广播”（绝不是第 31 束！） | 当块长升至 1024 线程（32 束）时，`scratch[0..31]` 刚好放满 32 束小计，再由第 0 束一次规约完成 |

### 方法全景

| 维度 | V5 编译期展开 | V6 线程束寄存器交换 | 留给 V7 的遗留卡点 |
| --- | --- | --- | --- |
| 块内归约载体 | 全程 256 槽片上共享数组 `sm[256]` | 束内全程寄存器 `__shfl_down_sync`，跨束仅写 8 槽 `scratch[0..7]` | 块内原语已高度模块化且可复用 |
| 块内全块屏障次数 | `3` 次（装载后 + 128 后 + 64 后）+ `6` 次束屏障 | `3` 次（写束和后 + 广播前 + 广播读完复用保护后，均藏于 `block_reduce` 内部） | 复用安全广播额外保留了末尾读完屏障 |
| 块外装载与网格策略 | 每块 512 项（每线程 2 个标量 `float`） | 沿用 V3～V5 双元素装载（每块 512 项） | 百万输入仍需 2049 块，且单次读 4 字节未向量化 |

## 四问讲透原理

本版的两级归约逻辑全部封装在 [common/core.cuh](../../common/core.cuh) 的 `warp_reduce` 与 `block_reduce` 中：

$$
\text{lane} = t \bmod 32 \in [0, 31], \quad \text{wid} = \lfloor t / 32 \rfloor \in [0, 7]
$$

$$
v_{\text{lane}} \leftarrow v_{\text{lane}} + \text{shfl\_down}(0\text{xffffffff},\, v,\, s), \quad s \in \{16, 8, 4, 2, 1\}
$$

### 四问拆解

- **Q1 它是什么（零幽灵符号清单）**：
  - `lane`：单个 CUDA（Compute Unified Device Architecture，统一计算设备架构）线程在所属 32 线程束内的座位号（`0..31`），绝不是输入数组下标。
  - `wid`：当前线程所属的线程束编号（`0..7`，因为 `256 / 32 = 8`）。
  - `shfl_down`：源码中的 `__shfl_down_sync(0xffffffffu, v, s)`，让座位 `lane` 直接读取同束座位 `lane + s` 寄存器中的旧 `v`（若 `lane + s >= 32` 则返回自身值，但最终只采纳 `lane 0` 的完整结果）。
  - `scratch[31]`：`block_reduce` 借用的共享数组 `sm` 中的第 31 号广播槽（源码 `kernel.cu` 仍声明 `__shared__ float sm[256]`，而 `block_reduce` 最低只需要 32 个槽）。
- **Q2 为什么这么设计 & 反面推演**：
  - 为什么 `block_reduce` 末尾在 `total = scratch[31];` 之后还要多加一道 `__syncthreads()`？因为 `block_reduce` 是给全仓库复用的公共原语（例如 Softmax 一行内要连续调用两次 `block_reduce` 先求最大值再求和）；如果不加读完屏障，跑得快的束可能提前进入下一次规约并覆盖 `scratch[31]`，导致慢束读错！
  - **反面灾难 1（把所有 `lane` 的返回值都当组和）**：走完 `s = 16..1` 后，仅 `lane 0` 汇总了 `0..31` 全部 32 项，`lane 1` 缺少 `0` 号项且包含重叠尾值；若不加 `if (lane == 0)` 就汇总全部返回值，结果会暴增十几倍。
  - **反面灾难 2（在部分活跃线程分支内调用 `0xffffffffu` 洗牌）**：若先写 `if (gid < n) v = warp_reduce(v);`，当尾块只有部分线程满足 `gid < n` 时，缺席线程未抵达全掩码洗牌指令，破坏硬件同步前提。
  - **反面灾难 3（删掉第一层写 `scratch[wid]` 后的 `__syncthreads()`）**：束内直连只管同束 32 人，管不到其他 7 束；不经过全块屏障，第 0 束会读到尚未写完的 `scratch[1..7]`。
- **Q3 解决什么具体故障**：消除束内 5 轮共享内存读/写指令、存储体访问与 `__syncwarp()`，并通过编译期模板 `template <bool Max = false>` 统一支持“求和”与“求最大值”两类规约原语（深度拆解见 [规约原语](../../common/规约原语.md)）。
- **Q4 两组对比数值手算**：

| 对比场景 | 阶段 | 硬件归属与具体动作 | 寄存器 / 共享槽 `scratch` 数值变化 |
| --- | --- | --- | --- |
| 满载场景 `N = 512`（全 `1`） | 装载结束 | 全块 256 线程各自在寄存器算 `value = x[gid] + x[gid+256]` | 256 个线程私有 `value` 均为 `2.0f` |
| 满载场景 `N = 512`（全 `1`） | 第 1 层 `warp_reduce` | 8 个束并行执行 5 步寄存器直连（`s=16,8,4,2,1`） | 每束 `lane 0` 寄存器值依次为 `4→8→16→32→64` |
| 满载场景 `N = 512`（全 `1`） | 桌长交单 + 屏障 1 | 每束 `lane == 0` 写 `scratch[wid] = 64`；全块过 `__syncthreads()` | `scratch[0..7] = [64, 64, 64, 64, 64, 64, 64, 64]` |
| 满载场景 `N = 512`（全 `1`） | 第 2 层 `warp_reduce` | 第 0 束 `lane 0..7` 读 `scratch[0..7]`（64），`lane 8..31` 补 `0.f`，5 步洗牌 | 第 0 束 `lane 0` 得 `total = 512` |
| 满载场景 `N = 512`（全 `1`） | 广播 + 输出 | 线程 0 写 `scratch[31] = 512` → 屏障 2 → 全块读 `512` → 屏障 3 → 线程 0 写 `y[0] = 512` | 全块所有线程的 `sum` 均为 `512`，仅线程 0 写 `y[blockIdx.x]` |
| 边界场景 `N = 8`（`[1..8]`） | 两层协同 | 束 0 的 `lane 0..7` 装 `1..8`、其余全补 `0.f`；束 0 `lane 0` 算得 `36`，束 `1..7` `lane 0` 算得 `0` | `scratch[0..7] = [36, 0, 0, 0, 0, 0, 0, 0]` → 第 2 层汇总得 `36` → 广播并输出 `36` |

## 执行流与易混点

### 硬件执行流

| 执行阶段 | 硬件归属主语 | 操作的数据与具体用途 | 同步与生命周期说明 |
| --- | --- | --- | --- |
| 1. 双项装载 | 全块 256 个 CUDA（Compute Unified Device Architecture，统一计算设备架构）线程 | 从 HBM（High Bandwidth Memory，高带宽全局显存）独立判界并预加两项到寄存器 `value` | 无需写进 `sm[t]`，省去装载后的全块屏障！ |
| 2. 束内直连（层 1） | 全块 8 个 Warp（32-Thread Execution Group，32 线程执行束）并行 | 每束 32 线程在寄存器内执行 5 次 `__shfl_down_sync`，各束 `lane 0` 写 `scratch[wid]` | 紧跟第 1 道 `__syncthreads()` 等待 8 束小计写齐 |
| 3. 跨束直连（层 2） | 仅第 0 束（`wid == 0`） | 低 8 通道读 `scratch[0..7]`、高 24 通道填 `0.f`，再经 5 次 `__shfl_down_sync` 得出全块总和 | 束 1～7 跳过第 2 层计算，直接前往广播屏障会合 |
| 4. 广播与写出 | 块内 0 号线程 → 全块 256 线程 → 0 号线程 | `t == 0` 写 `scratch[31]` → 屏障 2 → 全块读回私有 `total` → 屏障 3（复用保护）→ `t == 0` 写 `y[blockIdx.x]` | 外部仍由主机 `api.cu::lab_reduce` 的 RAII（Resource Acquisition Is Initialization，资源获取即初始化）`Buffer` 接力 |

### 易混边界

| 容易混淆的概念 | 错误直觉 | 正确物理边界 |
| --- | --- | --- |
| 源码声明 `sm[256]` vs 实际使用槽位 | 以为 V6 只分配了 32 个共享槽 | 真实 `kernel.cu` 第 17 行仍声明 `__shared__ float sm[256]`，只是 `block_reduce` 内部仅读写了 `scratch[0..7]` 与 `scratch[31]` |
| `scratch[31]` 的含义 | 以为它存的是第 31 个线程束的小计 | 256 线程一共只有 8 个线程束（`0..7`）；`31` 只是约定好的全块广播专用槽位 |
| 为何 `reduce` 只需要 `t == 0` 却还要全块广播 | 觉得 `block_reduce` 多此一举 | 因为 `block_reduce` 是仓库共享原语：在 `softmax` 与 `fusion` 里全部 256 线程都必须拿到全行最大值和分母才能继续算，本版为教学统一复用同一接口，也因此多付出了广播屏障代价 |

## 交互演示导览

打开 [V6 光学亚克力交互仿真（warp-shuffle-reduce-tutor.html）](warp-shuffle-reduce-tutor.html)，沉浸式观察寄存器直连如何替代共享内存：

1. **原理与参数透视**：拆解 `lane`、`wid`、`0xffffffffu` 掩码与 `scratch[0..7]` / `scratch[31]` 的分工地图。
2. **交互仿真实验室**：交互推演 5 步 `s = 16 → 8 → 4 → 2 → 1` 的 SVG 寄存器跨通道连线图 + 8 束交单至 `scratch[0..7]` + 第 0 束二层规约 + `scratch[31]` 广播全景，高亮区分“只有 `lane 0` 是完整和”与“其余 31 个通道为半成品”。
3. **对比与避坑指南**：可视化演示“把全部 32 个 lane 返回值都相加导致重算爆炸”和“漏掉跨束屏障读到未就绪束和”的故障，并解读 V6 实测耗时的真实原因。

## 实验因果归因

### 因果归因

原始证据采自 `NVIDIA GeForce RTX 5080 Laptop` GPU（Graphics Processing Unit，图形处理器）（计算能力 `120`，60 个流式多处理器，每块共享内存 `49152` 字节，运行时/驱动 `12080`）：

| 观测维度 | 真实历史数值 | 证据来源文件 | 因果解释（归因到具体算法与硬件机理） |
| --- | --- | --- | --- |
| 正确性校验（54 项形状） | 最大绝对误差 `4.5632308e-05`（V3～V5 为 `2.8290859e-05`） | [交付正确性记录](../../reports/2026-11-01-delivery-correctness.json) | 误差数值发生明确变化，直接印证底层加法树结构已从“256 宽半区对折树”变成了“8 组 32 通道束洗牌 + 8 项汇总树”，FP32（Single-Precision Floating Point，32 位单精度浮点数）舍入次序随之改变，但 54 项全部严格满足 FP64（Double-Precision Floating Point，64 位双精度浮点数）容差 |
| 基准耗时（`N = 1048583`） | 5 轮中位数 `0.042352` ms（各轮 `0.042384, 0.040880, 0.043392, 0.042352, 0.012672` ms） | [交付基准记录](../../reports/2026-11-01-delivery-benchmark.json) | 高频轮次（Trial 5）跑到 `0.012672` ms，与 V4/V5 高频档齐平；但前 4 轮均处于移动显卡降频档（`0.040`～`0.043` ms），且复用通用 `block_reduce` 多包含两次用于全块广播与复用保护的 `__syncthreads()`，在只需要 `t == 0` 写出的纯求和场景下并未比 V4 更省屏障 |

### 诚实边界

- **动态检查未通过**：在原 WSL（Windows Subsystem for Linux，Windows 的 Linux 子系统）环境下，动态内存、共享竞争与屏障检查均因 WDDM（Windows Display Driver Model，Windows 显示驱动模型）调试接口限制初始化失败。
- **原语复用权衡**：本版把广播留在了 `block_reduce` 中以保持与 `softmax`/`fusion` 的接口一致，没有为纯求和另写无广播特化版；详见 [初学者风格报告](../../reports/2026-11-02-beginner-style.md)、[实验报告总览](../../reports/README.md) 与 [SCOPE.md](../../SCOPE.md)。

## 源码导航索引

| 代码位置 | 核心职责 | 关键符号与阅读焦点 |
| --- | --- | --- |
| [kernel.cu](kernel.cu) 第 15～34 行 | 双元素装载、调用公共原语与 0 号线程写出 | `float sum = lab::block_reduce(value, sm);`、`if (t == 0) y[blockIdx.x] = sum;` |
| [common/core.cuh](../../common/core.cuh) 第 134～144 行 | 束内 5 步寄存器直连归约 | `warp_reduce<Max>` 与 `__shfl_down_sync(0xffffffffu, v, s)` |
| [common/core.cuh](../../common/core.cuh) 第 149～178 行 | 两级块内归约与全块广播原语 | `scratch[wid]`、`scratch[31]` 与三道 `__syncthreads()` |
| [common/api.cu](../../common/api.cu) 第 166～234 行 | 主机多轮接力 | `lab_reduce → reducers[6] → reduce_6`（每块容量 `512`） |
| [common/规约原语.md](../../common/规约原语.md) | 专门拆解两级规约与广播复用保护的配套专题 | 结合本页阅读效果最佳 |
| [原文对照](../../原文对照.md) / [AIInfraGuide 3.1](https://github.com/caomaolufei/AIInfraGuide/blob/c09d316f677a3f0111d5a218da6f120bf527c40e/docs/guides/%E6%A8%A1%E5%9D%97%E4%BA%8C-CUDA%E7%BC%96%E7%A8%8B%E4%B8%8E%E7%AE%97%E5%AD%90%E4%BC%98%E5%8C%96/3.1-CUDA%20Reduce%E7%AE%97%E5%AD%90%E4%BC%98%E5%8C%96.md) | 对应原文第 8 节（V6） | 束内 Shuffle 归约 + 统一原语抽象 |

## 运行与下一步

先按 [构建说明](../../README.md#构建运行) 编译共享库，从仓库根目录运行：

```bash
cd /home/alibaba/projects/mlsys-learning-lab
.venv/bin/python cuda_kernels/tests/demo.py --family reduce --version 6
.venv/bin/python cuda_kernels/tests/verify.py --group reduce
.venv/bin/python cuda_kernels/tests/benchmark.py --family reduce --version 6 \
  --trials 5 --warmup 10 --iters 10
```

- 调用链与辅助参考：[lab.py](../../tests/lab.py) → [api.cu](../../common/api.cu)；验证容差见 [verify.py](../../tests/verify.py)，原语详解见 [规约原语](../../common/规约原语.md) 与 [执行与内存](../../common/执行与内存.md)。
- **上一版**：[版本V5-编译期展开](../版本V5-编译期展开/README.md) | **下一版**：[版本V7-向量化跨步循环](../版本V7-向量化跨步循环/README.md)——把视角从块内推向全网格与显存总线：用 `float4` 一次吞下 16 字节、把网格封顶在 64 个块做网格跨步循环，并严密兜底最后 1～3 项标量零头！
- 返回 [reduce 本组总路线](../README.md) | 来源登记 [SOURCE.json](../../SOURCE.json)。
