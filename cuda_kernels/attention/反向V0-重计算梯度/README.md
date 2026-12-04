# 重计算梯度

## 术语对照

| 缩写 | 英文全称 | 中文大白话含义 |
|---|---|---|
| GPU | Graphics Processing Unit | 图形处理器，拥有大量并行计算核心的加速芯片 |
| CUDA | Compute Unified Device Architecture | 英伟达统一计算设备架构，用于编写并行核函数的编程平台 |
| HBM | High Bandwidth Memory | 高带宽显存，容量大但读写延迟高的片外全局内存 |
| SM | Streaming Multiprocessor | 流式多处理器，负责调度并执行线程块的硬件单元 |
| FP32 | Single-Precision Floating-Point | 32 位单精度浮点数，每个数值占 4 字节 |
| FP64 | Double-Precision Floating-Point | 64 位双精度浮点数，用于验证正确性的高精度参考基准 |
| FMA | Fused Multiply-Add | 融合乘加指令，一条指令同时完成乘法与加法 |
| LSE | Log-Sum-Exp | 对数指数和，前向留下的每行“最大值加相对指数和”单值凭证 |
| RAII | Resource Acquisition Is Initialization | 资源获取即初始化，把显存释放绑定到对象生命周期的机制 |
| WSL | Windows Subsystem for Linux | 微软视窗系统的 Linux 子系统运行环境 |
| WDDM | Windows Display Driver Model | 微软视窗显示驱动模型，用于管理图形与计算设备接口 |

---

## 全局主线定位

- **课题总目标**：在 V1/V2 前向彻底砍掉 $S \times T$ 概率矩阵的前提下，展示训练反向传播如何仅凭前向留存的输出 `O` 与每行标量 LSE（Log-Sum-Exp，对数指数和），不分配整张概率表就精确求出 `dQ`、`dK` 与 `dV` 三组梯度。
- **上阶段遗留卡点**：[V2 查询并行](../版本V2-查询并行/README.md) 已经省掉了概率表，但反向链式求导处处需要注意力概率 `P`。若为了求梯度把概率表重新存回显存，前面辛苦砍掉的二次方显存墙会立刻复活。
- **本阶段核心问题与抽象思想**：用“重计算”换显存——任何 `(s, t)` 位置的概率都能由 `Q_s · K_t / sqrt(D)` 减去该行 LSE（Log-Sum-Exp，对数指数和）后取指数瞬间重建；同时利用 `delta = go · O` 一举求出行内共同修正项，再以 `p * ds(...)` 合成真实分数梯度 `dS`，并采用“每个输出元素独占一个线程”的写法避免原子加法的不确定舍入顺序。
- **本阶段完成后主线推进到哪里**：训练闭环（前向无表 + 反向无表重计算）全部打通；下一步转向推理服务的两大核心难题：[解码分段合并](../解码V0-分段合并/README.md) 与 [分页逻辑映射](../分页V0-逻辑物理映射/README.md)。
- **交互实验室入口**：推荐打开本单元专属光学亚克力交互网页 [反向 V0 重计算实验室](recompute-backward-tutor.html)，逐步推演 `Q/K/LSE → P → dP/delta → dS → dQ/dK/dV` 梯度流，并亲眼验证 `ds()` 函数尚未乘 `p` 这一易错陷阱。

## 困境与核心思路

神经网络反向传播需要算出损失对 `Q`、`K`、`V` 的偏导数，而归一化（Softmax）的求导公式直接依赖前向算出的概率 `P_{s,t}`。前向为了省显存刚把这张 $S \times T$ 概率表扔掉，反向立刻面临两难：把表存回来就爆显存，不存回来怎么拿到 `P`？

生活类比：这就像商店月底盘账时不保存一屋子逐笔购物小票（概率表 `P`），只留两张薄薄的汇总凭证——每类商品的汇总金额（前向输出 `O`）和一本每单的汇率底账（LSE（Log-Sum-Exp，对数指数和））。审计时要查任意一笔的占比，不翻小票柜子，而是拿原始数量重算一次点积，对着汇率底账折现（减去 `LSE` 取指数），这笔占比立刻丝毫不差地复原出来；而所有小票共享的行内联动修正项 `delta`，直接用上游意见 `go` 和汇总金额 `O` 做一次点积就拿到。类比边界：省下了存小票的大仓库（零 $O(S \times T)$ 显存），代价是每算一个输出梯度元素都要把同一批点积重算一遍，因此本目录定位为**重计算正确性教学基线**，而非追求吞吐的官方分块优化反向。

### 参数三要素

| 关键参数 | 物理含义 | 教学演示选数理由 | 真实大模型尺度映射 |
| --- | --- | --- | --- |
| `Q=0, K=[1,2], V=[10,20], go=1` | 极简 `D=1` 默认演示例子 | 纸笔 6 步算清 `P=[0.5,0.5]`、`LSE=ln2`、`dP=[10,20]`、`delta=15`、`dS=[-2.5,2.5]`、`dQ=2.5`、`dV=[0.5,0.5]`、`dK=[0,0]` | 真实训练 `D=64..128`、`S=T=4096..32K`，每步按同样链式法则反传 |
| `O[BH,S,D]` 与 `LSE[BH,S]` | 前向必须额外保留的两份线性凭证 | 总显存仅 $O(BH \cdot S \cdot D)$，与 `Q` 同阶，彻底告别 $O(BH \cdot S \cdot T)$ | 工业级 FlashAttention 反向同样只依赖前向保存的 `O` 与 `LSE` |
| `dq_kernel` / `dkv_kernel` | 两次独立启动、每线程独占 1 输出元素 | 网格分别为 `ceil(BH*S*D/256)` 与 `ceil(BH*T*D/256)`，避免 `atomicAdd` 带来的浮点求和顺序不确定性 | 工业优化反向会在片上 SRAM 分块累加 `dK/dV` 并重用重算出的 `P` 块 |
| `ds()` 返回值 `dP - delta` | 源码内部设备助手的真实语义 | **故意提醒读者注意函数名陷阱**：`ds()` 只返回 `dP - delta`，还没乘 `p`，真正乘法在调用方 `p * ds(...)` | 读懂源码真语义而不被函数名误导，是底层算子审计的基本功 |

### 方法全景定位

| 对比维度 | 存表标准反向 | 反向 V0 重计算基线（本页） | 工业级分块优化反向 |
| --- | --- | --- | --- |
| 前向需保存中间表 | 完整 $S \times T$ 概率表（显存爆炸） | 仅 `O` 与每行标量 `LSE`（线性显存） | 仅 `O` 与每行标量 `LSE`（线性显存） |
| 概率获取方式 | 直接读 HBM（High Bandwidth Memory，片外全局显存） | 每次调用 `probability()` 现场用 `exp(score - LSE)` 重算 | 在片上共享内存按块重算并复用 |
| 写输出并发模式 | 需协调多矩阵乘法 | 每线程独占 1 个输出元素，零原子冲突 | 对 `dQ` 需原子加或二次规约 |
| 本仓角色 | 未采用 | 本仓补充的正确性教学基线（无独立性能基准） | 超出本仓教学范围，见 [SCOPE.md](../../SCOPE.md) |

## 四问讲透原理

反向重计算由“重建概率 → 求行内共同项 `delta` → 合成 `dS` → 分别沿键轴或查询轴累乘出 `dQ/dK/dV`”四条核心方程构成：

$$
P_{s,t} = \begin{cases} 0, & \text{causal} \land t > s \\ \exp\!\left(\dfrac{Q_s \cdot K_t}{\sqrt{D}} - \text{LSE}_s\right), & \text{otherwise} \end{cases}, \qquad \delta_s = \sum_{d=0}^{D-1} \text{go}_{s,d} \cdot O_{s,d}
$$

$$
dP_{s,t} = \sum_{d=0}^{D-1} \text{go}_{s,d} \cdot V_{t,d}, \qquad dS_{s,t} = P_{s,t} \cdot \bigl(dP_{s,t} - \delta_s\bigr)
$$

$$
dQ_{s,d} = \frac{1}{\sqrt{D}} \sum_{t=0}^{T-1} dS_{s,t} K_{t,d}, \qquad dK_{t,d} = \frac{1}{\sqrt{D}} \sum_{s=0}^{S-1} dS_{s,t} Q_{s,d}, \qquad dV_{t,d} = \sum_{s=0}^{S-1} P_{s,t} \text{go}_{s,d}
$$

### 问题一：是什么

- `go`：来自上游损失层对前向输出 `O` 的梯度（形状 `[BH,S,D]`），代表“拨动 `O` 的某通道一点点，总损失变化多少”，它既不是标签也不是概率。
- `P_{s,t}`：未曾存盘、由 `Q_s`、`K_t` 与前向 `LSE_s` 现场重建的注意力概率。
- `dP_{s,t}`：损失对概率 `P_{s,t}` 的直接梯度，等于 `go_s` 与 `V_t` 沿通道轴的点积。
- `delta_s`：归一化（Softmax）求导特有的整行耦合修正项 $\sum_j dP_{s,j} P_{s,j}$；因为 $O_s = \sum_j P_{s,j} V_j$，代入立刻得到 $\delta_s = \text{go}_s \cdot O_s$，无需遍历所有键就能一步算出。
- `dS_{s,t}`：损失对缩放前分数 `S_{s,t}` 的梯度，等于 `P_{s,t} * (dP_{s,t} - delta_s)`。

### 问题二：为什么

1. **为什么分数梯度必须减去 `delta_s`？**
   从商法则一步推到头：第 `i` 个分数变大不仅抬高自己对应的概率 $P_i$，还会抬高整行分母，把同行其他所有键的概率 $P_j$ 全部压低。链式求导合并后恰好出现公共减去项 $\delta_s = \sum_j dP_{s,j} P_{s,j}$。反面推演：如果漏减 `delta_s`，在默认例中 `dS` 会变成 `[5, 10]` 而非 `[-2.5, 2.5]`，连“两个概率之和恒为 1、所以 `dS` 行和必为 0”的守恒律都被打破！
2. **为什么 `dQ` 和 `dK` 最后要乘 `rsqrtf(D)`，而 `dV` 却不乘？**
   因为前向中 `Q` 和 `K` 参与了缩放点积 $S = Q \cdot K / \sqrt{D}$，链式求导必须把系数 $1/\sqrt{D}$ 原样乘回来；而 `V` 是在归一化之后才与概率 `P` 相乘，从未经过缩放，所以 `dV` 不乘该因子。
3. **为什么源码中 `ds()` 只返回 `dp - delta` 而把 `* p` 留在外面？**
   源码注释已显式标注：`ds()` 虽名 `ds`，实际只计算 `dP - delta`，真正完整的分数梯度是调用处的 `p * ds(...)`。反面推演：若误以为 `ds()` 已含 `p` 而漏乘一次（或重复多乘一次 `p`），梯度立刻严重失真。

### 问题三：治什么病

本版根治“前向省掉概率表后训练反向无米下锅”的困境，验证了仅靠线性显存的 `O` 与 LSE（Log-Sum-Exp，对数指数和）就能与 64 位自动求导精确对齐，同时用独占元素写入排除了原子加非确定性干扰。

### 问题四：数值对照

对极简输入 `BH=1, S=1, T=2, D=1`、`Q=[0]`、`K=[1, 2]`、`V=[10, 20]`、`go=[1]`，对比“无因果遮罩（全可见）”与“开启因果遮罩且 `s=0`（屏蔽 `t=1`）”两组手算全流程：

| 对比场景 | 重建概率 `P`（凭 `LSE`） | `dP` 与共同项 `delta` | 分数梯度 `dS = P*(dP-delta)` | 最终三组梯度 `dQ / dK / dV` | 核心守恒检查 |
| --- | --- | --- | --- | --- | --- |
| 场景 A：无因果（`O=15, LSE=ln2`） | `exp(0 - ln2) = [0.5, 0.5]` | `dP=[10, 20]`, `delta=1×15=15` | `[0.5×(-5), 0.5×5] = [-2.5, 2.5]` | `dQ = -2.5×1 + 2.5×2 = 2.5`；`dK=[0, 0]`；`dV=[0.5, 0.5]` | `dS` 行和 `-2.5+2.5 = 0`，严格守恒 |
| 场景 B：因果 `s=0`（`O=10, LSE=0`） | `t=0` 得 `1.0`；`t=1>s` 直接返回 `0.0` | `dP=[10, 20]`, `delta=1×10=10` | `[1.0×0, 0.0×10] = [0.0, 0.0]` | `dQ = 0`；`dK = [0, 0]`；`dV = [1.0, 0.0]` | 未来键 `t=1` 梯度严格为 `0`，无任何泄露 |

## 执行流与易混点

### 硬件归属全流

调用链经 [tests/lab.py](../../tests/lab.py) 与 [common/api.cu](../../common/api.cu) 的 `lab_backward → backward_launch` 顺序提交两个独立核函数，全部指针由 `Buffer` 按 RAII（Resource Acquisition Is Initialization，资源获取即初始化）管理，无共享内存与块屏障：

| 阶段 | 核函数与网格配置 | 硬件执行归属（谁操作什么数据） | 片上寄存器与共享内存（`sm_120` 实测） | 求和轴与缩放规则 |
| --- | --- | --- | --- | --- |
| 第 1 步 | `dq_kernel<<<ceil_div(BH*S*D,256), 256>>>` | **每个 CUDA（Compute Unified Device Architecture，英伟达统一计算设备架构）线程**独占 1 个输出元素 `dq[i]`，由线性号拆出 `d = i%D`、`s = (i/D)%S`、`bh = i/(S*D)`，超出 `size` 直接 `return` | 每线程 40 寄存器；每块 0 字节共享内存 | 固定 `(bh, s, d)`，沿键轴 `t = 0..T-1` 重算 `p` 与 `ds()` 并累加 `p*ds*K`，写出前乘 `rsqrtf(D)` |
| 第 2 步 | `dkv_kernel<<<ceil_div(BH*T*D,256), 256>>>` | **每个 CUDA（Compute Unified Device Architecture，英伟达统一计算设备架构）线程**独占同一键通道的两个输出 `dk[i]` 与 `dv[i]`，拆出 `d = i%D`、`t = (i/D)%T`、`bh = i/(T*D)` | 每线程 48 寄存器；每块 0 字节共享内存 | 固定 `(bh, t, d)`，沿查询轴 `s = 0..S-1` 重算 `p` 与 `ds()`；`sk` 乘 `rsqrtf(D)` 写 `dk`，`sv` 直接写 `dv` |

### 易混边界辨析

| 易混淆概念 | 常见错误理解 | 源码真实机制与边界 |
| --- | --- | --- |
| `ds()` 助手的返回值 | 按名字以为返回完整 `dS` | 仅返回 `dp - delta`，尚未乘 `p`；完整 `dS` 是在调用方由 `p * ds(...)` 拼出 |
| `dq_kernel` 与 `dkv_kernel` 的下标拆法 | 把 `S` 和 `T` 的行距混用 | `dQ` 形状 `[BH,S,D]` 按 `S` 拆；`dK/dV` 形状 `[BH,T,D]` 按 `T` 拆；`S != T` 时写反立刻越界错位 |
| 反向 `O` 与 `LSE` 的来源配对 | 误以为可以用别的因果开关算出的 `LSE` 拼进来 | `O` 与 `LSE` 必须来自同一次前向输入与同一 `causal` 开关，否则折现基准错乱，概率全错 |
| 是否存在独立反向性能基准 | 误用验证耗时当性能指标给反向排名 | **本单元无独立性能基准入口**，它是以高重复计算换极简可读的正确性教学基线，严禁拿验证时间伪造吞吐结论 |

## 交互演示导览

打开 [反向 V0 重计算实验室](recompute-backward-tutor.html) 可在浏览器内交互体验：

1. **原理与参数透视**：展示“不留小票凭汇率底账折现”类比、参数三要素看板与 `dS` 商法则链式求导要点。
2. **交互仿真实验室**：支持自由调节上游梯度 `go` 与切换因果开关，单步/自动推演 **`Q/K + LSE` → 重建 `P` → `dP` & `delta = go·O` → `ds() = dP - delta` → `dS = P * ds()` → `dQ/dK/dV`** 六阶段数据流，并在 SVG 中醒目标注 `ds()` 未乘 `p` 与 `dQ/dK` 乘 `1/√D`、`dV` 不乘的精确分叉。
3. **对比与避坑指南**：展示 54 项历史正确性对照与“漏减 delta”“误以为 ds() 已乘 p”“给 dV 多乘 1/√D”三类反面故障诊断。

## 实验因果归因

以下数据严格来自 2026-11-01 留存的 [正确性原始记录](../../reports/2026-11-01-delivery-correctness.json)（设备：`NVIDIA GeForce RTX 5080 Laptop`，60 个 SM（Streaming Multiprocessor，流式多处理器），架构 `sm_120`，CUDA（Compute Unified Device Architecture，英伟达统一计算设备架构）12.8）：

| 实测指标 | 历史真实数值 | 背后硬件与算法因果解释 |
| --- | --- | --- |
| 数值正确性（54 项覆盖尺寸，含接通 V0/V1/V2 三个前向及 72 项 FP64（Double-Precision Floating-Point，64 位双精度浮点数）自动求导对照） | 最大绝对误差 `6.4758613e-07` | 重建出的概率与 `go·O` 共同项在 FP32（Single-Precision Floating-Point，32 位单精度浮点数）下与双精度自动求导吻合；每线程独占输出无原子加抖动；明细见 [验证脚本](../../tests/verify.py) |
| 性能基准记录 | **无独立性能基准（未测）** | 源码每个输出元素都要沿 `T` 或 `S` 反复重算所有通道点积（复杂度达 $O(S \cdot T \cdot D^2)$），刻意牺牲算力以换取零原子冲突与零共享内存的极简正确性教学基线，**严禁虚构耗时** |
| 资源占用（`sm_120` 编译报告） | `dq_kernel` 每线程 40 寄存器、`dkv_kernel` 每线程 48 寄存器，共享内存均为 `0` 字节 | 纯逐元素标量循环，所有输入均直读全局显存经各级缓存命中，未使用片上分块复用 |

诚实边界：原实验在 WSL（Windows Subsystem for Linux，微软视窗系统的 Linux 子系统）下 WDDM（Windows Display Driver Model，微软视窗显示驱动模型）环境中，动态内存访问、共享竞争与屏障检查均因调试接口初始化失败而未能执行；不能由正确性通过推断这些检查通过，详见 [本轮结构报告](../../reports/2026-11-02-beginner-style.md)、[实验报告索引](../../reports/README.md) 与 [范围对照](../../SCOPE.md)。

## 源码导航索引

| 源码文件 | 关键函数与行号 | 核心职责 |
| --- | --- | --- |
| [kernel.cu](kernel.cu) | `probability`（第 13–27 行） | 因果禁止位返回 `0.f`；否则用 FMA（Fused Multiply-Add，融合乘加指令）`fmaf` 重算点积并返回 `expf(dot*rsqrtf(D) - lse)` |
| [kernel.cu](kernel.cu) | `ds`（第 30–45 行） | 沿 `D` 同步累计 `dp = go·V` 与 `delta = go·O`，返回尚未乘 `p` 的 `dp - delta` |
| [kernel.cu](kernel.cu) | `dq_kernel`（第 48–70 行） | 每线程独占 1 个 `dq[i]`，沿 `t = 0..T-1` 累加 `p * ds(...) * K`，末乘 `rsqrtf(D)` |
| [kernel.cu](kernel.cu) | `dkv_kernel`（第 73–99 行） | 每线程独占 `dk[i]` 与 `dv[i]`，沿 `s = 0..S-1` 累加；`dk` 乘 `rsqrtf(D)`，`dv` 不乘 |
| [kernel.cu](kernel.cu) | `backward_launch`（第 103–116 行） | 顺序提交 `dq_kernel` 与 `dkv_kernel` 并做启动错误检查 |
| [common/api.cu](../../common/api.cu) 与 [tests/lab.py](../../tests/lab.py) | `lab_backward → backward_launch` | 管理设备内存上传下载与默认流同步 |
| [SOURCE.json](../../SOURCE.json) 与 [原文对照](../../原文对照.md) | 对应 AIInfraGuide 第 6 章重计算反向机制概述（本仓补充） | 明确本目录为教学补充实现，非论文分块优化反向 |

## 运行与下一步

先按 [构建说明](../../README.md#构建运行) 生成共享库，再从仓库根目录运行（注意本组无独立基准命令）：

```bash
cd /home/alibaba/projects/mlsys-learning-lab
.venv/bin/python cuda_kernels/tests/demo.py --family backward --version 0
.venv/bin/python cuda_kernels/tests/verify.py --group backward
```

- 硬件基础参考：[执行与内存](../../common/执行与内存.md) 与 [规约原语](../../common/规约原语.md)。
- 上一站：[版本V2-查询并行](../版本V2-查询并行/README.md)。
- 下一站：[解码V0-分段合并](../解码V0-分段合并/README.md)——训练之外，推理解码只有 `S=1` 一条新查询，查询并行失效后如何拆历史键？
- 返回总览：[注意力算子族路线](../README.md)。
