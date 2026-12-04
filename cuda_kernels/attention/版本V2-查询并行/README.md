# V2查询并行

## 术语对照

| 缩写 | 英文全称 | 中文大白话含义 |
|---|---|---|
| GPU | Graphics Processing Unit | 图形处理器，拥有大量并行计算核心的加速芯片 |
| CUDA | Compute Unified Device Architecture | 英伟达统一计算设备架构，用于编写并行核函数的编程平台 |
| HBM | High Bandwidth Memory | 高带宽显存，容量大但读写延迟高的片外全局内存 |
| SRAM | Static Random-Access Memory | 静态随机存取存储器，位于芯片内部、速度极快但容量很小的共享内存 |
| SM | Streaming Multiprocessor | 流式多处理器，负责调度并执行线程块的硬件单元 |
| Warp | 32-Thread Execution Group | 线程束，由 32 个线程锁步同步执行的最小硬件小组 |
| FP32 | Single-Precision Floating-Point | 32 位单精度浮点数，每个数值占 4 字节 |
| FMA | Fused Multiply-Add | 融合乘加指令，一条指令同时完成乘法与加法 |
| LSE | Log-Sum-Exp | 对数指数和，记录每行分数最大值与指数和的单值凭证 |
| RAII | Resource Acquisition Is Initialization | 资源获取即初始化，把显存释放绑定到对象生命周期的机制 |
| WSL | Windows Subsystem for Linux | 微软视窗系统的 Linux 子系统运行环境 |
| WDDM | Windows Display Driver Model | 微软视窗显示驱动模型，用于管理图形与计算设备接口 |

---

## 全局主线定位

- **课题总目标**：在保持 V1 零二次方中间表优势的同时，把闲置的多处理器全部发动起来并消除每个键片向片外显存来回读写 `O/state` 的沉重代价，让前向注意力同时实现低显存与高速度。
- **上阶段遗留卡点**：[V1 键值外循环](../版本V1-键值外循环/README.md) 虽然砍掉了两张大表，但网格只启动 `BH` 个线程块（形状 `[2,128,128,64]` 时仅 2 块，60 个多处理器空转 58 个），且每算完 16 条键就把 `O` 和 `state` 落盘再读回，实测耗时 `0.604752` 毫秒，反比 V0 慢了约 11.3 倍。
- **本阶段核心问题与抽象思想**：将并行网格翻转成 FlashAttention V2 式“查询片铺网格、键片内循环”——网格按 `dim3(ceil_div(S, 4), BH)` 铺开，每个线程块终身包干固定的最多 4 条查询，提前把 `Q` 装入私有寄存器 `qreg[4]`，让未归一化分子 `a[4]` 与统计 `stat` 全程驻留寄存器不落盘，直到所有键片走完才除一次最终分母；同时在因果模式下引入“块级整片跳过 + 片内逐键遮罩”双层结构。
- **本阶段完成后主线推进到哪里**：前向主线在显存与速度两端同时立住（`0.037552` 毫秒，较 V1 快约 16.1 倍），随后自然引出三大工程延伸：[反向重计算梯度](../反向V0-重计算梯度/README.md)、[解码分段合并](../解码V0-分段合并/README.md) 与 [分页逻辑映射](../分页V0-逻辑物理映射/README.md)。
- **交互实验室入口**：推荐打开本单元专属光学亚克力交互网页 [V2 查询并行实验室](query-parallel-flash-tutor.html)，亲手点选不同查询块 `blockIdx.x` 与因果开关，实时观看哪些 16 键片被整片跳过、哪些对角线片在片内逐键屏蔽。

## 困境与核心思路

V1 的困境不是在线折算公式有问题，而是“工位排班排错了”。当输入为 `BH=2, S=128` 时，全芯片 60 个 SM（Streaming Multiprocessor，流式多处理器）上只有 2 个在拼命干活，且每看 16 条键就要把 128 条查询的账本搬回 HBM（High Bandwidth Memory，片外全局显存）再搬出来。

生活类比：V1 像整座商场每楼层只开 1 个总服务台，128 位顾客排长队轮流看 16 件货，看完一批全员把账存回后台大库；V2 则是**给每 4 位顾客单开一个独立小服务台**（1 个线程块独占固定查询 `fixed_q = blockIdx.x * 4 + warp`）。商品小推车仍分批（每批 16 件）送到各台，但 4 位顾客的个人诉求（`qreg`）与未结账总额（`a`）一直摊在自己台面的私人便签纸（寄存器）上，不再来回跑后台大库；直到所有该看的货都看完，才统一除一次总权重结账落盘。而且对于坐在前排的顾客（例如查询 0～3），在因果规则下他们只准看历史商品 0～3，所以第 1 批商品（16～31）根本不用推到他们台前（块级整片跳过）。类比边界：推迟结账（延迟归一化）绝不等于途中遇到更贵商品时可以不折算旧账，分子与分母仍需同乘 `correction`；另外服务台数量依赖查询条数 `S`，一旦进入 `S=1` 单查询解码，这套并行就会退化回每头 1 块，需要交给解码 V0 接棒。

### 参数三要素

| 关键参数 | 物理含义 | 教学演示选数理由 | 真实大模型尺度映射 |
| --- | --- | --- | --- |
| `grid = (ceil_div(S,4), BH)` | 二维网格：x 轴分查询片，y 轴分批次/头 | 在 `S=5, BH=1` 上产出 `2×1` 块，块 0 满载 4 查询、块 1 含 1 有效 + 3 无效束；在 `[2,128,128,64]` 上产出 `32×2 = 64` 块 | 64 块恰好填满 RTX 5080 的 60 个多处理器，长序列 `S=4096` 可铺出数万块 |
| `fixed_q = blockIdx.x*4 + warp` | 每个 Warp（Warp，32 线程束）终身绑定的查询编号 | 绑定后 `qreg[4]` 只需在循环外读 1 次全局显存并全程复用 | 工业实现把每块查询片扩大至 `Br = 64` 或 `128` 以提高算术强度 |
| `end = min(T, (blockIdx.x+1)*4)` | 因果模式下的外层键片上界 | 块 0（查询 0～3）把 `end` 收紧为 `4`，直接跳过 `start = 16, 32...` 全部未来整片，但仍进入 `start=0` 这一片做片内逐键遮罩 | 下三角矩阵约省去一半的无效键片装载与计算 |
| `a[4], stat` 作用域 | 声明在 `start` 循环之外的线程私有寄存器 | 跨片永不落盘 HBM（High Bandwidth Memory，片外全局显存），最后仅做 1 次 `a[h] / stat.d` | 每线程 48 寄存器（比 V1 仅多 4 个），彻底消除中间全局带宽开销 |

### 方法全景定位

| 对比维度 | V1 键值外循环 | V2 查询并行（本页） | 性能变化根因 |
| --- | --- | --- | --- |
| 网格维度与块数（`[2,128,128,64]`） | `<<<BH, 128>>>`（2 块） | `<<<dim3(32, 2), 128>>>`（64 块） | 多处理器利用率从 `3.3%` 跃升至满载 |
| `Q` 的全局读取次数 | 每 16 键片全查询重读 1 次 | 循环前预读 1 次到 `qreg[4]` 全程复用 | 省去 `ceil(T/16) - 1` 轮 `Q` 读取 |
| 跨片状态 `O/state` 往返 | 每片除分母写 `O` + `state`，下片乘 `d` 恢复 | 零中间读写，`a[4]` 与 `stat` 全程驻留寄存器 | 彻底消除全局显存往返与 `O*old_l` 恢复 |
| 因果遮罩优化层级 | 仅片内逐键 `continue` | 外层块级整片跳过 + 内层片内逐键屏蔽 | 前排查询块少搬大量未来键片 |

## 四问讲透原理

V2 使用编译期分支 `lab::flash<true>` 将未归一化分子全程留在寄存器中，只在所有有效键片结束时除以最终分母，并在因果模式下收缩键片循环上界：

$$
\text{end}_{\text{block}} = \begin{cases} \min\bigl(T,\; (\text{blockIdx.x} + 1) \times 4\bigr), & \text{causal} = \text{true} \\ T, & \text{causal} = \text{false} \end{cases}
$$

$$
a_h^{(t)} = a_h^{(t-1)} \cdot \exp(m^{(t-1)} - m^{(t)}) + \exp(z_t - m^{(t)}) \cdot V_{t, h}, \qquad O_{\text{fixed\_q}, h} = \frac{a_h^{(\text{final})}}{d^{(\text{final})}}
$$

### 问题一：是什么

- `end_block`：当前查询块在外层 `start += 16` 循环中的终止边界；块内查询编号最大为 `(blockIdx.x + 1) * 4 - 1`，任何起始位置大于等于该值的整片全都是未来键，绝无任何合法位置。
- `a_h^(t)`：单个线程私有寄存器 `a[h]` 维护的未归一化分子累加器，跨越所有键片持续存活，绝不在片间做除法。
- `O_{fixed_q, h}`：循环彻底结束后唯一一次执行除法 `a[h] / stat.d` 写回 HBM（High Bandwidth Memory，片外全局显存）的最终输出通道值；同时 `lane == 0` 一次性写出 `lse = stat.m + logf(stat.d)`。

### 问题二：为什么

1. **为什么“延迟归一化”仍然必须在每次最大值升高时乘 `correction`？**
   反面推演：延迟归一化只是推迟了最后的“除以 `stat.d`”，并非省掉“换尺度”。对 `Q=1, K=[0, ln(2)], V=[10, 20]`，如果以为最后才除分母就可以不修旧分子 `a`，那么 `a` 会直接算成 `10 + 20 = 30`，最终得 `30/1.5 = 20`，而非真实值 `25/1.5 ≈ 16.666667`。
2. **为什么块级因果跳过后，片内仍然不能删掉 `if (causal && start + t > s)`？**
   反面推演：共享内存装载按 `key_tile = 16` 整片推进。拿块 0（查询 `s = 0..3`）且 `T = 19` 举例：`end = min(19, 4) = 4`，所以 `start = 0` 会进入循环并把键 `0..15` 全部装进共享内存。对于查询 `s = 0` 而言，片里的键 `t = 1..15` 仍是未来键；如果不做片内逐键遮罩，查询 `0` 就会偷看到未来词元！
3. **为什么不能把 `stat` 和 `a[4]` 放进 `for (int start = 0; ...)` 循环内部声明？**
   反面推演：如果放进键片循环内部初始化，每换一个 16 键片旧账都会被清空归零，最终输出的只是最后一个键片的局部结果，整段历史全部丢失。

### 问题三：治什么病

本版同时根治 V1 的三大硬件病灶：第一，二维网格让线程块数量随查询长度 `S` 线性扩展，彻底解决 60 个 SM（Streaming Multiprocessor，流式多处理器）大面积空转；第二，寄存器驻留消除 `O/state` 的每片 HBM（High Bandwidth Memory，片外全局显存）往返与 `Q` 的反复重读；第三，块级因果上界削减下三角矩阵中约一半的无效共享内存装载。

### 问题四：数值对照

对比两组边界场景：场景 A 展示 `S=5, T=19, causal=true` 时两个查询块如何分别触发块级整片跳过与尾组无效束保护；场景 B 验证延迟归一化下 `m` 抬高的精确结果：

| 对比场景 | 块与查询划分 | 实际进入的外层键片 `start` | 片内有效键范围与关键动作 | 最终结果与核心验证点 |
| --- | --- | --- | --- | --- |
| 场景 A：`BH=1, S=5, T=19, causal=true` | 块 0 管 `s=0..3`；块 1 仅束 0 管 `s=4`，束 1～3 无效 | 块 0：`end=4`，仅进 `start=0`（跳过 `start=16` 整片）；块 1：`end=8`，也仅进 `start=0` | 块 0 中 `s=0` 仅算 `t=0`，`t=1..15` 片内跳过；块 1 束 1～3 虽无效但陪跑全部共享装载与 `__syncthreads()` | 证明“块级跳整片”与“片内逐键 mask”严格分层，且尾块无屏障死锁 |
| 场景 B：`D=1, Q=1, K=[0, ln(2)], V=[10, 20]` | 块 0 束 0 管 `s=0`，`qreg[0]=1` 预读一次 | `start=0` | 键 0 得 `m=0, d=1, a=10`；键 1 令 `m=ln2, corr=0.5, d=1.5, a=25`，全程不写 HBM（High Bandwidth Memory，片外全局显存） | 循环末唯一一次除法写出 `O = 25/1.5 ≈ 16.666667` |

## 执行流与易混点

### 硬件归属全流

调用链经 [tests/lab.py](../../tests/lab.py) 与 [common/api.cu](../../common/api.cu) 的 `lab_attention → attentions[2] → attention_2` 启动 `lab::flash<true><<<dim3(ceil_div(S,4), BH), 128>>>`，设备显存由 `Buffer` 按 RAII（Resource Acquisition Is Initialization，资源获取即初始化）管理。单个 128 线程块（4 个 Warp（Warp，32 线程束），每线程实测占 48 寄存器，每块占 `17408` 字节共享内存）的执行流如下：

| 阶段 | 执行主体（精确到硬件层级） | 操作的数据对象与用途 | 关键同步或保护机制 |
| --- | --- | --- | --- |
| 1. 预读查询与定界 | 块内 4 个 Warp（Warp，32 线程束）各自计算 `fixed_q = blockIdx.x*4 + warp`；每个 lane 负责最多 4 通道 `lane+32*h` | 合法查询且合法通道的线程从 HBM（High Bandwidth Memory，片外全局显存）一次性预读 `Q` 到私有寄存器 `qreg[h]`；在 `causal=true` 下计算块级上界 `end` | `if (fixed_q < S && lane + 32*h < D)` 严防尾查询块与非 32 倍数通道越界 |
| 2. 协作装片 | 单个线程块的**全部 128 个线程**（包含 `fixed_q >= S` 的无效尾束） | 跨步读取当前 16 条 `K/V` 写入片上 SRAM（Static Random-Access Memory，片上共享内存）数组 `keys[16][128]` 与 `values[16][128]` | 超出 `T` 补 `0.f`；装载后第 1 道 `__syncthreads()` 交接 |
| 3. 寄存器在线累计 | 同束 32 个 lane 用 FMA（Fused Multiply-Add，融合乘加指令）`fmaf` 算部分点积并经 `warp_dot` 广播完整分数 | 全束同步更新寄存器 `stat.m/stat.d`，各 lane 同步缩放并累加私有分子 `a[h]`，**全程不访问全局 `O` 与 `state`** | `if (!active || (causal && start + t > s)) continue` 完成片内逐键遮罩；片末第 2 道 `__syncthreads()` 保护换片 |
| 4. 终态一次写回 | 全部键片结束后，仅 `fixed_q < S` 的有效查询束写出结果 | 各有效 lane 仅做 1 次 `a[h] / stat.d` 写 HBM（High Bandwidth Memory，片外全局显存）中 `O`；**仅各束 0 号 lane** 写标量 LSE（Log-Sum-Exp，对数指数和） | 无效尾束全程陪跑屏障后安静退出，绝不触碰输出显存 |

### 易混边界辨析

| 易混淆概念 | 常见错误理解 | 源码真实机制与边界 |
| --- | --- | --- |
| V2 主机端是否还分配 `state` 临时区 | 误以为 V2 既然传 `nullptr` 给核函数，主机就一字节临时区都不分配 | [common/api.cu](../../common/api.cu) 的 `temp` 计算按统一入口保留了 `rows*2` 空间，但 `attention_2` 传 `nullptr`、`flash<true>` 核函数完全不读写该区——文档必须如实区分“主机分配”与“核函数访问” |
| “查询片”的尺寸含义 | 误以为 4 是特征维度 `D` 的切片大小 | 4 是 **4 条独立查询**（每束 1 条），每条仍拥有完整 `D` 个特征通道 |
| 块级跳整片 vs 共享装载条数 | 误以为块 0 只会往共享内存装 4 条键 | `end = 4` 仅决定进入哪些外层 `start` 迭代；只要进入 `start = 0`，协作装载仍按 `key_tile = 16` 检查 `T` 搬满 16 条键，再由片内逐键屏蔽 `t > s` |
| 用 `S=1` 的 V2 充当单查询解码 | 误以为单查询直接调 V2 即可 | 开启因果时 `s = 0` 只放行 `t = 0` 一条键，读不到历史；且 `ceil_div(1,4) = 1` 失去查询并行，单查询解码必须使用独立解码接口 |

## 交互演示导览

打开 [V2 查询并行实验室](query-parallel-flash-tutor.html) 可在浏览器内交互体验：

1. **原理与参数透视**：对比 V1 总服务台与 V2 独立小服务台模型，展示寄存器驻留与二维网格划分优势。
2. **交互仿真实验室**：内置 **SM（Streaming Multiprocessor，流式多处理器）并行网格 + 因果矩阵双层遮罩交互图**，支持自由切换因果开关、点击任意查询块 `Q-Block 0..3`、并单步/自动推演键片循环，用颜色直观区分“整片被 `end` 跳过（灰紫）”“对角片已装 SRAM（Static Random-Access Memory，片上共享内存）但片内逐键屏蔽（琥珀斜纹）”“合法计算区（翡翠绿）”，同步展示每个 Warp（32-Thread Execution Group，32 线程束）私有寄存器 `qreg/a/stat` 零 HBM（High Bandwidth Memory，片外全局显存）往返的实时状态。
3. **对比与避坑指南**：呈现 V0 vs V1 vs V2 三版实测耗时柱状图（`0.0535 ms` vs `0.6048 ms` vs `0.0376 ms`）以及 3 项反面故障交互诊断卡。

## 实验因果归因

以下数据严格来自 2026-11-01 留存的 [正确性原始记录](../../reports/2026-11-01-delivery-correctness.json) 与 [基准原始记录](../../reports/2026-11-01-delivery-benchmark.json)（设备：`NVIDIA GeForce RTX 5080 Laptop`，60 个 SM（Streaming Multiprocessor，流式多处理器），架构 `sm_120`，CUDA（Compute Unified Device Architecture，英伟达统一计算设备架构）12.8）：

| 实测指标 | 历史真实数值 | 背后硬件与算法因果解释 |
| --- | --- | --- |
| 数值正确性（16 项覆盖尺寸） | 最大绝对误差 `5.1595218e-07` | 与 V1 同源浮点累加次序，全部 16 项与 64 位浮点参考吻合；明细见 [验证脚本](../../tests/verify.py) |
| 基准耗时（形状 `[2, 128, 128, 64]`） | 5 轮中位数的中位数 `0.037552` 毫秒（5 轮：`0.037552 / 0.037008 / 0.048464 / 0.035216 / 0.046416` 毫秒） | **比 V1（`0.604752` ms）快约 16.1 倍，且反超 V0（`0.053520` ms）约 1.43 倍！** 原因双管齐下：二维网格铺出 `32×2 = 64` 块吃满 60 个多处理器；单次启动且分子常驻寄存器，既省下 V0 的 4 次启动与大表读写，又彻底消除 V1 的中间状态往返 |
| 资源占用（`sm_120` 编译报告） | `flash<true>` 每线程 48 寄存器、每块 `17408` 字节共享内存 | 比 V1（44 寄存器）仅多用 4 个寄存器（存放 `fixed_q` 与循环边界），就换来零片间全局读写与 16 倍提速 |

诚实边界：本实现是 FP32（Single-Precision Floating-Point，32 位单精度浮点数）教学核函数，未使用矩阵硬件单元，不可等同于工业官方 FlashAttention-2 的峰值算力；原实验在 WSL（Windows Subsystem for Linux，微软视窗系统的 Linux 子系统）下 WDDM（Windows Display Driver Model，微软视窗显示驱动模型）环境中动态内存、竞争与屏障检查均初始化失败，详见 [本轮结构报告](../../reports/2026-11-02-beginner-style.md)、[实验报告索引](../../reports/README.md) 与 [范围对照](../../SCOPE.md)。

## 源码导航索引

| 源码文件 | 关键函数与行号 | 核心职责 |
| --- | --- | --- |
| [kernel.cu](kernel.cu) | `attention_2`（第 10–15 行） | 启动二维网格 `lab::flash<true><<<dim3(ceil_div(S,4), BH), 128>>>`，传入 `nullptr` 跳过全局 `state` |
| [common/attention.cuh](../../common/attention.cuh) | `flash<true>` 预读与因果上界（第 100–122 行） | 绑定 `bh = blockIdx.y` 与 `fixed_q = blockIdx.x*4 + warp`，循环前预读 `qreg[h]`，因果模式下收紧 `end` |
| [common/attention.cuh](../../common/attention.cuh) | `flash<true>` 主循环（第 125–207 行） | 全块协作搬片 + 片内逐键遮罩 + 寄存器在线更新（编译期裁剪掉 `!V2` 恢复与写回分支） |
| [common/attention.cuh](../../common/attention.cuh) | `flash<true>` 终态写回（第 234–247 行） | 全部键片完成后仅做 1 次 `a[h] / stat.d` 写 `O`，束内 0 号 lane 写 LSE（Log-Sum-Exp，对数指数和） |
| [common/api.cu](../../common/api.cu) 与 [tests/lab.py](../../tests/lab.py) | `lab_attention → attentions[2] → attention_2` | 主机接口分发、显存托管与事件同步 |
| [SOURCE.json](../../SOURCE.json) 与 [原文对照](../../原文对照.md) | 对应 AIInfraGuide 6.2 查询并行、延迟归一化与因果处理 | 标注教学实现来源与边界 |

## 运行与下一步

先按 [构建说明](../../README.md#构建运行) 生成共享库，再从仓库根目录执行：

```bash
cd /home/alibaba/projects/mlsys-learning-lab
.venv/bin/python cuda_kernels/tests/demo.py --family attention --version 2
.venv/bin/python cuda_kernels/tests/verify.py --group attention
.venv/bin/python cuda_kernels/tests/benchmark.py --family attention --version 2 --trials 5 --warmup 10 --iters 10
```

- 硬件基础参考：[执行与内存](../../common/执行与内存.md) 与 [规约原语](../../common/规约原语.md)。
- 上一站：[版本V1-键值外循环](../版本V1-键值外循环/README.md)。
- 下一站：[反向V0-重计算梯度](../反向V0-重计算梯度/README.md)——前向把概率表省掉了，训练反向如何仅凭 `O` 与 LSE（Log-Sum-Exp，对数指数和）现算概率求梯度？
- 返回总览：[注意力算子族路线](../README.md)。
