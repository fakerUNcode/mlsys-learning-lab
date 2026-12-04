# V0物化注意力

## 术语对照

| 缩写 | 英文全称 | 中文大白话含义 |
|---|---|---|
| GPU | Graphics Processing Unit | 图形处理器，拥有大量并行计算核心的加速芯片 |
| CUDA | Compute Unified Device Architecture | 英伟达统一计算设备架构，用于编写并行核函数的编程平台 |
| HBM | High Bandwidth Memory | 高带宽显存，容量大但读写延迟高的片外全局内存 |
| SRAM | Static Random-Access Memory | 静态随机存取存储器，位于芯片内部、速度极快但容量很小的共享内存 |
| SM | Streaming Multiprocessor | 流式多处理器，负责调度与执行线程块的硬件单元 |
| Warp | Warp | 线程束，由 32 个线程锁步同步执行的最小硬件小组 |
| FP32 | Single-Precision Floating-Point | 32 位单精度浮点数，每个数值占 4 字节 |
| FMA | Fused Multiply-Add | 融合乘加指令，一条指令同时完成乘法与加法 |
| LSE | Log-Sum-Exp | 对数指数和，记录每行分数最大值与指数和的单值凭证 |
| RAII | Resource Acquisition Is Initialization | 资源获取即初始化，把显存释放绑定到对象生命周期的机制 |
| WSL | Windows Subsystem for Linux | 微软视窗系统的 Linux 子系统运行环境 |
| WDDM | Windows Display Driver Model | 微软视窗显示驱动模型，用于管理图形与计算设备接口 |

---

## 全局主线定位

- **课题总目标**：打造一条完全透明、每张中间表都能肉眼指认的注意力基线，先把“标准注意力究竟算了什么、显存为什么按二次方爆炸”算成明账，为后续 V1/V2 砍掉中间表立下精确对照组。
- **上阶段遗留卡点**：在归约与归一化章节中，我们只对单张二维矩阵做行内规约，尚未把“查询-键匹配打分 → 行内指数归一化 → 概率加权值矩阵 → 反向凭证留存”串成完整注意力流水线。
- **本阶段核心问题与抽象思想**：将标准注意力拆解为 4 次串行接力的核函数启动，在 HBM（High Bandwidth Memory，片外全局显存）工作区 `work` 中显式写出 `score` 分数表与 `probability` 概率表两张完整的 `[BH*S, T]` 矩阵，并额外扫描一次写入 LSE（Log-Sum-Exp，对数指数和）供反向重计算使用。
- **本阶段完成后主线推进到哪里**：读者能精确算出 $S \times T$ 中间表的字节消耗并看清四阶段数据接力，随后顺理成章进入 [V1 键值外循环](../版本V1-键值外循环/README.md) 消除这两张大表。
- **交互实验室入口**：推荐先打开本单元专属光学亚克力交互网页 [V0 物化注意力实验室](materialized-attention-tutor.html)，亲手拖动序列长度滑块观察 128 MiB 显存爆炸曲线与 4 阶段数据接力。

## 困境与核心思路

写注意力时最直觉的想法是“算一步、存一张表”。但算一笔硬账就会发现问题：当单头 `BH = 1`、查询数 `S = 4096`、键数 `T = 4096` 时，`score` 分数表包含 $4096 \times 4096 = 16,777,216$ 个 FP32（Single-Precision Floating-Point，32 位单精度浮点数）数值，占约 64 MiB；紧跟在后的 `probability` 概率表同样大，再占约 64 MiB。单这一头、还没算输入输出 `Q/K/V/O`，光两张临时中间表就吃掉约 128 MiB 的 HBM（High Bandwidth Memory，片外全局显存）；若把序列长度翻倍到 `8192`，中间表体积瞬间暴涨 4 倍至 512 MiB。

生活类比：这就像评委团给“每位顾客对每件商品的匹配度”打分并配货。第一步，全体评委把每对“顾客-商品”的原始分数卡铺满整个大厅地板（`scores` 写出 `score` 表）；第二步，另一拨人按顾客逐行把地板上的分数折算成百分比，再抄满第二块同样大的大厅（`safe_softmax<2>` 写出 `probability` 表）；第三步，专门派记分员再去扫一遍第一块大厅，给每位顾客抄一张“最高分+指数总和”的小纸条（`logsum` 写出 LSE（Log-Sum-Exp，对数指数和））；第四步，配货员按第二块大厅的百分比把商品装进购物篮（`apply_values` 用概率加权 `V` 得到 `O`）。类比边界：现实大厅面积固定，而 GPU（Graphics Processing Unit，图形处理器）里的显存工作区随 `BH × S × T` 二次方扩张，一旦超过物理显存上限程序直接崩溃，这就是 V1 必须放弃“大厅铺卡片”的物理根因。

### 参数三要素

| 关键参数 | 物理含义 | 教学演示选数理由 | 真实大模型尺度映射 |
| --- | --- | --- | --- |
| `S=1, T=2, D=1` | 单条查询、2 条键/值、1 维通道的极简形状 | 纸笔 4 步即可算清点积 `[0,0]` → 权重 `[0.5,0.5]` → 输出 `15`，零计算噪音 | 真实模型常为 `S=T=4096..128K`、`D=64` 或 `128` |
| `S=T=4096, BH=1` | 显存账本标准对照尺寸 | $4096^2 \times 4\text{B} = 64\text{ MiB}$，两张表刚好 `128 MiB`，一眼看清二次方增长 | 多头如 `BH=32` 时仅两张中间表就需 `4 GiB`，长上下文立刻显存耗尽 |
| `blockDim=256` | 每个线程块内的线程数 | 4 个核函数均固定一块负责 1 条查询行，256 线程正好是 8 个 Warp（Warp，32 线程束），沿键轴 `T` 或通道轴 `D` 跨步分工 | 工业内核按矩阵分块与寄存器预算灵活选用 128 或 256 线程 |
| `work = 2×BH×S×T` | 连续显存工作区浮点槽位数 | 前半 `[0, size)` 存 `score`，后半 `[size, 2*size)` 存 `probability`，由主机一次分配借用 | 后续 V1/V2 彻底取消该二次方工作区，仅保留线性状态空间 |

### 方法全景定位

| 对比维度 | V0 物化注意力（本页） | 后续 V1 键值外循环 | 后续 V2 查询并行 |
| --- | --- | --- | --- |
| 中间表显存复杂度 | $O(BH \cdot S \cdot T)$，显式写出两张大表 | $O(BH \cdot S)$，仅存每查询 `m/l` 状态 | $O(BH \cdot S)$，核函数不读写中间状态 |
| 单次调用核函数启动次数 | 4 次串行启动（打分/归一化/记日志和/加权值） | 1 次融合启动 | 1 次融合启动 |
| 网格并行规模（`[2,128,128,64]`） | 每次启动 `BH×S = 256` 个线程块 | 仅 `BH = 2` 个线程块 | `ceil(S/4)×BH = 64` 个线程块 |
| 教学价值 | 过程最透明，建立二次方显存与 4 阶段基准 | 展示分片与在线尺度修正 | 展示并行度与寄存器驻留 |

## 四问讲透原理

V0 把标准注意力拆成显式的三段数学变换外加一条反向凭证记录，每一段都落盘到 HBM（High Bandwidth Memory，片外全局显存）：

$$
S_{s,t} = \begin{cases} -\infty, & \text{causal} \land t > s \\ \dfrac{Q_s \cdot K_t}{\sqrt{D}}, & \text{otherwise} \end{cases}, \qquad P_{s,t} = \frac{\exp(S_{s,t} - m_s)}{\sum_{j=0}^{T-1}\exp(S_{s,j} - m_s)}, \qquad O_{s,d} = \sum_{t=0}^{T-1} P_{s,t} V_{t,d}
$$

$$
\text{LSE}_s = m_s + \ln\!\left(\sum_{t=0}^{T-1} \exp(S_{s,t} - m_s)\right)
$$

### 问题一：是什么

- `Q_s`、`K_t`、`V_t`：第 `s` 条查询向量（形状 `[BH,S,D]`）、第 `t` 条键向量与值向量（形状 `[BH,T,D]`），均存放于全局显存中且只读。
- `S_{s,t}`：缩放后的原始匹配分数，存放在 `work` 前半段，索引行距为 `T`。
- `m_s`：第 `s` 条查询行所有合法键分数的最大值基准，用于平移指数防止上溢。
- `P_{s,t}`：沿键轴 `T` 归一化后的注意力权重，存放在 `work + BH*S*T` 起始的后半段，每行之和严格等于 `1`。
- `LSE_s`：第 `s` 条查询的 LSE（Log-Sum-Exp，对数指数和）标量，供反向阶段用 `exp(score - LSE)` 重建概率。

### 问题二：为什么

1. **为什么因果遮罩必须写在 `scores` 阶段而不是 `safe_softmax<2>` 之后？**
   反面推演：如果在归一化之后才把未来键位置 `t > s` 的概率强行清零，而不重新除以剩余合法键的权重和，那么这一行所有合法键的权重之和就会严格小于 `1`，被遮挡的权重凭空蒸发，输出 `O` 整体缩水出错。在 `scores` 阶段直接写入 `-INFINITY`，下一步取指数时自然得到 `0`，剩余合法键会自动把总权重分满 `1`。
2. **为什么本版要启动 4 次核函数而不是 3 次？**
   第 3 次启动 `logsum` 是为了给反向重计算阶段提前保存每行的 LSE（Log-Sum-Exp，对数指数和）。如果直接复用只产出概率表的 `safe_softmax<2>` 而不补记这一步，后续反向验证就缺少折现底账，无法在不存概率表的前提下核对梯度。
3. **为什么 `work` 必须按 `2 * BH * S * T` 分配？**
   反面推演：若只分配一张表的容量，`probability = work + size` 的写入就会直接越界冲毁相邻显存块，轻则结果乱码，重则触发非法内存访问崩溃。

### 问题三：治什么病

本版专门治理“初学者看不见注意力内部数据结构”的认知盲区，同时用精确的实测与字节算账暴露标准实现的三大硬件病灶：第一，二次方 HBM（High Bandwidth Memory，片外全局显存）占用导致长序列显存溢出；第二，`score` 和 `probability` 两张巨表在 4 个核函数之间被反复写出又读回，消耗大量显存带宽；第三，`scores` 中单线程串行遍历 `D` 通道、无共享内存复用，也没有使用矩阵硬件指令。

### 问题四：数值对照

设极简输入 `BH=1, S=1, T=2, D=1`，`Q=[0]`，`K=[1, 2]`，`V=[10, 20]`，对比“关闭因果遮罩（温和全可见）”与“开启因果遮罩且 `s=0`（边界遮挡）”两组手算过程：

| 对比场景 | `scores` 产出分数 `S` | `safe_softmax<2>` 产出概率 `P` | `logsum` 产出 `LSE` | `apply_values` 产出 `O` | 关键差异机制 |
| --- | --- | --- | --- | --- | --- |
| 场景 A：无因果遮罩（`causal=false`） | `[0, 0]`（点积均为 `0`，除 `sqrt(1)` 不变） | `[0.5, 0.5]`（`e^0 / (1+1)`） | `0 + ln(2) ≈ 0.6931` | `0.5×10 + 0.5×20 = 15` | 两条键都参与分母与值加权 |
| 场景 B：左上因果遮罩（`causal=true, s=0`） | `[0, -inf]`（`t=1 > s=0` 被提前写负无穷） | `[1.0, 0.0]`（`e^-inf = 0`，全权重归 `t=0`） | `0 + ln(1) = 0` | `1.0×10 + 0.0×20 = 10` | `logsum` 遇到 `-INFINITY` 显式跳过，不把屏蔽位伪造成 0 分数 |

## 执行流与易混点

### 硬件归属全流

下表按真实启动顺序拆解 4 个核函数的硬件层级归属（明确到单个 CUDA（Compute Unified Device Architecture，英伟达统一计算设备架构）线程、Warp（Warp，32 线程束）、线程块与 SM（Streaming Multiprocessor，流式多处理器）），所有指针均由外层 `common/api.cu` 的 `Buffer` 借用管理，遵循 RAII（Resource Acquisition Is Initialization，资源获取即初始化）生命周期：

| 阶段 | 核函数与网格配置 | 硬件执行归属（谁操作什么数据） | 片上寄存器与共享内存（`sm_120` 实测） | 数据读写流向 |
| --- | --- | --- | --- | --- |
| 第 1 步 | `lab::scores<<<BH*S, 256>>>` | 每个线程块包干 1 条查询行 `row`；块内每个线程沿 `t = i, i+256...` 领取独立键位，私有寄存器 `dot` 顺序遍历 `0..D-1` 用 FMA（Fused Multiply-Add，融合乘加指令）`fmaf` 累乘 `Q` 与 `K` | 每线程 40 寄存器；每块 0 字节共享内存 | 读 HBM（High Bandwidth Memory，片外全局显存）中 `Q, K` → 写 `work[0..size)` |
| 第 2 步 | `lab::safe_softmax<2><<<BH*S, 256>>>` | 每个线程块包干 1 条分数行；块内 8 个 Warp（Warp，32 线程束）先各自规约行最大值与指数和，再经共享内存汇总广播，最后逐元素写回归一化权重 | 每线程 36 寄存器；每块 2048 字节共享内存 | 读 `work[0..size)` → 写 `work[size..2*size)` |
| 第 3 步 | `lab::logsum<<<BH*S, 256>>>` | 每个线程块包干 1 条分数行；256 线程跨步跳过 `-INFINITY` 合并局部 `State`，经共享数组 `scratch[32]` 块归约后，**仅块内 0 号线程**写出标量 `s.m + logf(s.d)` | 每线程 21 寄存器；每块 1280 字节共享内存 | 读 `work[0..size)` → 写 `lse[BH*S]` |
| 第 4 步 | `lab::apply_values<<<BH*S, 256>>>` | 每个线程块包干 1 条查询行；块内每个线程独占输出通道 `d = threadIdx.x, +256...`，私有 `sum` 顺序遍历 `t = 0..T-1` 累加 `p[row,t] * v[bh,t,d]`，无原子冲突 | 每线程 40 寄存器；每块 0 字节共享内存 | 读 `work[size..2*size)` 与 `V` → 写 `O[BH,S,D]` |

注意：每次启动后的 `lab::check(cudaGetLastError())` 只检查“主机向驱动提交核函数是否出错”，并不阻塞等待 GPU（Graphics Processing Unit，图形处理器）算完；四个阶段都在同一默认流中按提交顺序严格接力，最终在 `api.cu` 事件同步后才将输出 `O` 与 `LSE` 拷回主机。

### 易混边界辨析

| 易混淆概念 | 常见错误理解 | 源码真实机制与边界 |
| --- | --- | --- |
| `Q/K/V` 各自的角色 | 误以为 `V` 也参与打分，或 `K` 参与最终加权求和 | `scores` 只读 `Q` 和 `K` 算匹配分；`apply_values` 只用概率加权 `V`，同位置 `K/V` 必须成对 |
| 归一化求和轴 | 误沿查询轴 `S` 做归一化 | 必须沿键轴 `T` 归一化，使每条查询对所有键的权重和为 `1` |
| 左上对齐因果遮罩与解码 | 误以为传入 `S=1` 就能当单查询解码用 | 前向遮罩按 `t > s` 左上对齐，`s=0` 只放行 `t=0` 一条键，读不到完整历史；解码必须走独立接口 |
| `row` 行距拆解 | 把分数表行宽 `T` 和查询表行宽 `D` 混用 | `bh = row / S`、`s = row % S`；`Q` 每行宽 `D`，`score/probability` 每行宽 `T` |

## 交互演示导览

打开 [V0 物化注意力实验室](materialized-attention-tutor.html) 可在浏览器内交互体验以下三个视图：

1. **原理与参数透视**：展示超市大厅铺卡类比、参数三要素看板、四问公式拆解以及 4 个核函数的线程块归属图。
2. **交互仿真实验室**：内置 **$S \times T$ 二次方显存爆炸计算器**（自由调节 `S/T/BH`，实时对比 `S=T=4096 → 128 MiB` 等量级与 HBM（High Bandwidth Memory，片外全局显存）占用柱状图）以及 **4 阶段流水线推演器**（单步/自动/倍速推进 `scores → safe_softmax<2> → logsum → apply_values`，支持切换因果遮罩开关，并在点击任意阶段时显示该步精确的线程/块资源占用与数据读写说明）。
3. **对比与避坑指南**：呈现历史实测精度与耗时、以及“因果遮罩后置”“沿查询轴归一化”“work 只分配一张表”三类反面灾难推演开关。

## 实验因果归因

以下数据严格采自 2026-11-01 留存的 [正确性原始记录](../../reports/2026-11-01-delivery-correctness.json) 与 [基准原始记录](../../reports/2026-11-01-delivery-benchmark.json)（测试平台：`NVIDIA GeForce RTX 5080 Laptop`，60 个 SM（Streaming Multiprocessor，流式多处理器），架构 `sm_120`，CUDA（Compute Unified Device Architecture，英伟达统一计算设备架构）12.8）：

| 实测指标 | 历史真实数值 | 背后硬件与算法因果解释 |
| --- | --- | --- |
| 数值正确性（16 项覆盖尺寸） | 最大绝对误差 `7.1192353e-07` | 全部 16 项与 64 位浮点参考吻合在 FP32（Single-Precision Floating-Point，32 位单精度浮点数）舍入误差范围内；逐案例容差见 [验证脚本](../../tests/verify.py) |
| 基准耗时（形状 `[2, 128, 128, 64]`） | 5 轮中位数的中位数 `0.053520` 毫秒（5 轮分别为 `0.051984 / 0.053520 / 0.046096 / 0.074432 / 0.073280` 毫秒） | 在短序列 `128×128` 上，两张中间表仅占 `2×2×128×128×4B = 256 KiB`（可驻留高速二级缓存），且每次启动 `BH×S = 256` 个线程块足以填满 60 个多处理器，因此反而比单头单块的 V1（`0.604752` 毫秒）快约 11.3 倍 |
| 长序列扩展瓶颈（机理外推） | `S=T=4096, BH=1` 仅工作区就需 `128 MiB` | 中间表容量按 $O(BH \cdot S \cdot T)$ 膨胀且 4 次启动产生多次全局显存整表往返，超出片上缓存后带宽与容量同时撞墙 |

诚实边界：计时不含主机显存分配与拷入拷出，但包含 4 次核函数启动间隙；笔记本功耗与升频波动导致后两轮出现 `~0.073` 毫秒跳变。此外，原实验在 WSL（Windows Subsystem for Linux，微软视窗系统的 Linux 子系统）的 WDDM（Windows Display Driver Model，微软视窗显示驱动模型）环境下，动态内存检查、数据竞争检查与屏障检查均因调试接口初始化失败而未能执行，详见 [本轮结构报告](../../reports/2026-11-02-beginner-style.md)、[实验报告索引](../../reports/README.md) 与 [范围对照](../../SCOPE.md)。

## 源码导航索引

完整逐行注释代码直接保留在源文件中，此处提供模块级跳转索引（不重复堆砌整段源码）：

| 源码文件 | 关键函数与行号 | 核心职责 |
| --- | --- | --- |
| [kernel.cu](kernel.cu) | `attention_0`（第 10–32 行） | 计算 `size = BH*S*T`，切分 `work` 与 `probability = work + size`，顺序提交 4 个核函数并做启动检查 |
| [common/attention.cuh](../../common/attention.cuh) | `scores`（第 25–42 行） | 每块 1 查询、256 线程跨步键轴，点积乘 `rsqrtf(D)` 并先行写入因果 `-INFINITY` |
| [common/attention.cuh](../../common/attention.cuh) | `apply_values`（第 45–60 行） | 每块 1 查询、每线程独占通道 `d`，沿 `t = 0..T-1` 用 `fmaf` 累加概率加权 `V` |
| [common/attention.cuh](../../common/attention.cuh) | `logsum`（第 63–83 行） | 跨步跳过 `-INFINITY` 在线合并 `State`，经 `block_state` 归约后由 0 号线程写 LSE（Log-Sum-Exp，对数指数和） |
| [common/api.cu](../../common/api.cu) 与 [tests/lab.py](../../tests/lab.py) | `lab_attention` → `attentions[0]` → `attention_0` | 校验维度 `D <= 128`、通过 `Buffer` 分配 `work`、上传下载并同步计时 |
| [SOURCE.json](../../SOURCE.json) 与 [原文对照](../../原文对照.md) | 对应 AIInfraGuide 6.1 标准注意力流程 | 标注上游教学算法来源与本仓单精度 CUDA（Compute Unified Device Architecture，英伟达统一计算设备架构）讲读边界 |

## 运行与下一步

先按 [构建说明](../../README.md#构建运行) 编译共享库，再从仓库根目录执行（默认只打印，附加 `--output` 指定新文件名可保存结果且不覆盖旧报告）：

```bash
cd /home/alibaba/projects/mlsys-learning-lab
.venv/bin/python cuda_kernels/tests/demo.py --family attention --version 0
.venv/bin/python cuda_kernels/tests/verify.py --group attention
.venv/bin/python cuda_kernels/tests/benchmark.py --family attention --version 0 --trials 5 --warmup 10 --iters 10
```

- 遇到基础概念卡点可查阅 [执行与内存](../../common/执行与内存.md) 与 [规约原语](../../common/规约原语.md)。
- 下一站：[版本V1-键值外循环](../版本V1-键值外循环/README.md)——彻底砍掉 `score` 与 `probability` 两张大表，改用 16 键片上共享内存与在线尺度修正。
- 返回总览：[注意力算子族路线](../README.md)。
