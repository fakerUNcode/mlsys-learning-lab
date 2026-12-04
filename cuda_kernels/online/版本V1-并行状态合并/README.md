# V1并行状态合并

## 术语对照

| 缩写 | 英文全称 | 中文大白话含义 |
|---|---|---|
| GPU | Graphics Processing Unit | 图形处理器 |
| CUDA | Compute Unified Device Architecture | 英伟达并行计算平台 |
| Warp | 32-Thread Execution Group | 线程束，硬件上同拍执行的 32 线程小组 |
| SRAM | Static Random-Access Memory | 片上共享内存，同一线程块内交换状态的高速区 |
| HBM | High Bandwidth Memory | 显卡主显存，存放输入与输出矩阵 |
| FP32 | 32-bit Single-Precision Floating Point | 32 位单精度浮点数 |
| NaN | Not a Number | 非数值错误标记，比如负无穷减负无穷 |
| RAII | Resource Acquisition Is Initialization | 资源获取即初始化，对象析构自动释放显存 |
| WSL | Windows Subsystem for Linux | Windows 下的 Linux 子系统运行环境 |
| WDDM | Windows Display Driver Model | Windows 显示驱动模型 |

---

## 全局主线定位

- **课题总目标**：将在线归一化递推从单线程串行升级为 256 线程全块并发，同时守住“两段账本必须按共同最大值换尺度合并”的严格数学一致性。
- **上阶段遗留卡点**：[V0 单线程在线递推](../版本V0-单线程在线递推/README.md) 虽然验证了“1 遍统计 + 1 遍写回”的在线公式，但整行仍由 1 个线程苦苦串行推进，同块另外 255 个线程全程闲置。
- **本阶段核心问题与抽象思想**：让 1 个 256 线程的线程块共同处理 1 行——每个线程跨步读自己分到的列，各自攒出一本局部 `State{m, d}`；接着不再分别对 `m` 和 `d` 做普通归约，而是把 `State{m, d}` 当作一个不可分割的整体，在 `warp_state`（组内双字段寄存器洗牌 + `lane + s < 32` 边界保护）与 `block_state`（8 组写 `__shared__ State scratch[32]` + 广播槽 `scratch[31]`）里全程调用满足结合律的 `merge(a, b)` 逐层换尺度合账！
- **本阶段完成后主线推进到哪里**：本版把 `[128, 1024]` 中位数耗时从 V0 的 `0.211808 ms` 猛降到 `0.019792 ms`（提速约 `10.7x`）；随后把视线转向“每个线程每趟只标量读 1 个 `float`”的装载宽度问题，交给下一版 [V2 向量化在线递推](../版本V2-向量化在线递推/README.md)。

> **光学亚克力交互实验台**：打开本目录自包含交互教学页 [parallel-state-merge-tutor.html](parallel-state-merge-tutor.html)，亲手演练两段 `State(m, d)` 换汇率合账、触发关闭 `d == 0` 守卫后 `exp(-inf - (-inf)) → NaN` 的反面爆炸，并逐步追踪 `warp_state` 与 `block_state` 两级状态洗牌。

## 困境与核心思路

### 遇到什么具体麻烦

让 256 个线程分头读列很容易，真正棘手的是**把 256 份结果合在一起**。线程 0 只见过 `[1]`，手里是 `(m=1, d=1)`；线程 1 只见过 `[2]`，手里是 `(m=2, d=1)`；而线程 2～255 在 `n = 2` 时什么都没见到，手里是空状态 `(-INFINITY, 0)`。这里隐藏着三枚暗雷：
1. **不能直接把 256 个 `d` 普通相加**：大家的 `d` 站在不同 `m` 的汇率下，直接相加会把全行概率和搞崩。
2. **不能把空线程送进 `expf(a.m - m)`**：两个空线程相遇时 `a.m = -inf, m = -inf`，`-inf - (-inf)` 会当场产出 NaN（Not a Number，非数值）并像病毒一样传遍全块！
3. **组内寄存器洗牌越界问题**：普通加法归约里，越过 `lane 31` 的高位通道只要没人读 `lane != 0` 就无妨，或者靠中性值凑数；但在 `warp_state` 中，如果 `lane + s >= 32`，`__shfl_down_sync` 会原样返回本线程自己的值——若不加 `if (lane + s < 32)` 挡住，高半区线程会把自己和自己重复合并，把自身 `d` 翻倍污染！

### 生活类比与边界

**生活类比**：把 8 个 Warp（32-Thread Execution Group，线程束）想象成 8 家大区，每大区 32 家分店各自先记账本 `(m, d)`。合账时必须把“汇率纸 `m`”和“金额纸 `d`”用回形针别在一起成对上交（同一轮循环用两条 `__shfl_down_sync` 同时取出邻居的 `m` 和 `d`）。如果某家新分店今天一单没开（`d == 0`），合账员一眼认出这是空白账本，直接跳过不折算；如果某位店员已经坐在桌尾、右边再也没有下一家分店（`lane + s >= 32`），就绝不能把自己的账本复印一份再跟自己合并！8 位区长（`lane 0`）把区总账交到片上共享桌 `scratch[0..7]`，第 0 区合成全国总账放上广播格 `scratch[31]`，全员抄完再拉确认铃。

**类比的边界**：合并结合律在实数上精确成立，但在 FP32（32-bit Single-Precision Floating Point，32 位单精度浮点数）上不同合并树次序会有微小舍入差异；此外合并结束全员拿到的仍是 `(m, d)` 两个数，写概率时仍需第 2 遍重读 HBM（High Bandwidth Memory，显卡主显存）原输入。

### 参数三要素表

| 关键参数 | 物理含义 | 为何选它做教学演示 | 真实大模型与硬件尺度映射 |
| --- | --- | --- | --- |
| 双线程拆分 `[1]` 与 `[2]` | 线程 0 得 `(1, 1)`，线程 1 得 `(2, 1)`，线程 2..255 为空 `(-inf, 0)` | 同时验证“不同基准换尺度合并”与“254 个空线程零 NaN（Not a Number，非数值）陪跑” | 任何 `n < 256` 的短行或掩码稀疏行都会产生大量合法空状态线程 |
| `if (int(threadIdx.x % 32) + s < 32)` | `warp_state` 内屏蔽越过 `lane 31` 假右邻的边界守卫 | 直击初学者最易忽略的坑：普通标量 `warp_reduce` 没写它，但 `warp_state` 若删掉它会导致自我重复合并 | 凡是自定义结构体的洗牌归约（非幂等运算符如加法/合并），都必须严格校验源通道是否越界 |
| `__shared__ State scratch[32]`（`256` 字节） | 每槽存 1 对 `{float m, float d}`（8 字节），共 32 槽 | 槽 `0..7` 接 8 组总账，槽 `31` 广播全行唯一 `State`，绝不把 `m` 和 `d` 拆开分两趟广播 | FlashAttention 在分块在线归约中同样把 `(m, l)` 成对维护并联合同步 |

### 方法全景定位

| 对比维度 | 上一版 Online V0（单线程递推） | 本版 Online V1（并行状态合并） |
| --- | --- | --- |
| 行与硬件映射 | 1 线程负责 1 行 | 1 线程块（256 线程）协作负责 1 行 |
| 规约数据类型 | 无块内规约 | 双字段结构体 `State{m, d}` 整体两级洗牌合并 |
| 空线程保护机制 | 仅单线程起步遇到 1 次 `a.d == 0` | 全块 `n < 256` 时多达 255 个空线程全靠 `a.d == 0 / b.d == 0` 单位元护栏安全合账 |
| HBM（High Bandwidth Memory，显卡主显存）扫描次数 | 2 遍（串行） | 仍为 2 遍（256 线程合并访存并行平摊） |

## 四问讲透原理

`warp_state` 与 `block_state` 依靠 `merge` 的**严格结合律**，将长度为 $n$ 的整行拆分给 256 个线程的子集 $S_0, S_1, \dots, S_{255}$ 并行归约：

$$\text{State}(S_0 \cup \dots \cup S_{255}) = \text{merge}_{w=0}^{7} \Bigl( \text{merge}_{l=0}^{31} \text{State}(S_{32w+l}) \Bigr)$$

$$\text{warp\_state 单轮：}\quad b \leftarrow \bigl(\text{shfl\_down}(a.m, s),\; \text{shfl\_down}(a.d, s)\bigr),\qquad a \leftarrow \begin{cases} \text{merge}(a, b), & l + s < 32 \\ a, & l + s \ge 32 \end{cases}$$

1. **Q1 它是什么（零幽灵符号清单）**：$S_{32w+l}$ 是第 $w$ 组第 $l$ 号线程跨步认领到的列集合（无列时为空集，状态为 `{-INFINITY, 0}`）；$b$ 是在同一洗牌步长 $s \in \{16,8,4,2,1\}$ 下同时从右邻 `lane + s` 寄存器取回的完整配对状态；条件 $l + s < 32$ 保证只合并真实存在的右邻状态。
2. **Q2 为什么这么设计（反面推演）**：
   - **若删掉 `merge` 开头的 `if (a.d == 0) return b; if (b.d == 0) return a;`**：当 `n = 2` 时，线程 2 和线程 3 都是 `{-inf, 0}`，合并时计算 `a.m - m = -inf - (-inf) = NaN`，通过洗牌一路传染到 `lane 0`，整行变成 NaN（Not a Number，非数值）！
   - **若把空线程错当成“分数为 `0` 的单元素状态 `{0, 1}`”**：`n = 2` 时会凭空塞进 254 个值为 `0` 的幽灵分数，分母瞬间暴涨、概率彻底错误。
   - **若删掉 `if (int(threadIdx.x % 32) + s < 32)`**：`__shfl_down_sync` 对 `lane + s >= 32` 的高半区通道会返回本线程自己的旧值，导致高半区线程反复执行 `merge(a, a)` 把自己那份 `d` 成倍放大，虽然后续低通道可能覆盖部分位置，但当 `s = 16` 时 `lane 16..31` 自身翻倍后，下一轮 `s = 8` 会被 `lane 8..15` 吸收，最终直接把 `lane 0` 汇总出的总分母 `d` 算错成多倍！
3. **Q3 解决什么具体硬件与数值故障**：彻底把单线程 $O(n)$ 串行在线递推解放成 256 路并行 + 两级硬件洗牌，同时严防空线程 NaN（Not a Number，非数值）爆炸与洗牌越界双倍计数。
4. **Q4 两组对比数值手算表**：

| 对比场景 | 线程 0 状态 | 线程 1 状态 | 线程 2～255 状态 | 正确 `merge`（带 `d==0` 与 `l+s<32`） | 反面推演（去掉 `d==0` 守卫） |
| --- | --- | --- | --- | --- | --- |
| `n=2` 输入 `[1, 2]` | `(1, 1)` | `(2, 1)` | `(-inf, 0)` | 第 0 个 Warp（32-Thread Execution Group，线程束）得 `(2, 1.3679)`，空线程直通跳过 | 线程 2+3 算 `-inf - (-inf) = NaN`，全行崩溃 |
| 删掉 `l+s<32`（`n=32` 全 `0`） | `(0, 1)` | `(0, 1)` | 线程 2..31 为 `(0, 1)` | 正确分母 `d = 32.0` | `s=16` 时 `lane 16..31` 自我合并变 `d=2`，最终 `lane 0` 分母严重多算！ |

## 执行流与易混点

### 状态流转表

| 执行阶段 | 硬件执行主体 | 操作的数据与存储位置 | 精确动作与同步屏障 |
| --- | --- | --- | --- |
| 1. 局部在线递推 | 线程块内全部 `256` 个线程 | 标量 `visit<false>` 第 1 遍读 HBM（High Bandwidth Memory，显卡主显存）行 `x` | 初始化 `State s{-INFINITY, 0}`，逐列 `s = merge(s, State{scaled(v, scale), 1})` |
| 2. 一级组内状态洗牌 | 全部 8 个 Warp（32-Thread Execution Group，线程束）独立并行 | 各线程私有寄存器 `a.m, a.d` | `warp_state` 执行 5 轮双通道 `__shfl_down_sync`，仅 `lane + s < 32` 调用 `merge(a, b)` |
| 3. 跨组交账 | 8 个 `lane == 0` 写入，全块 256 线程过屏障 | 片上 SRAM（Static Random-Access Memory，片上共享内存）数组 `scratch[0..7]` | `scratch[wid] = a` 成对交出 `{m, d}` → **屏障 1** 确保 8 组状态写齐 |
| 4. 二级汇总与广播 | 第 0 组（`wid == 0`）做二次 `warp_state`，线程 0 发布 | 低 8 通道读 `scratch[0..7]`，高 24 通道填 `State{-INFINITY, 0}`；发布至 `scratch[31]` | 线程 0 写 `scratch[31] = a` → **屏障 2** → 全块 256 线程抄走 `scratch[31]` → **屏障 3（读完保护）** |
| 5. 第 2 遍写概率 | 全部 `256` 个线程 | 第 2 遍读 HBM（High Bandwidth Memory，显卡主显存）行 `x`，写 `y[j]` | 使用广播回来的全行最终 `s.m` 与 `s.d`，逐列写回 `expf(scaled(v, scale) - s.m) / s.d` |

### 易混边界辨析

| 易混点 | 错误理解 | 真实源码事实 |
| --- | --- | --- |
| `warp_state` 与标量 `warp_reduce` 是否代码一样 | 以为照抄标量 `warp_reduce` 换个结构体就行 | `warp_state` 必须额外加 `if (int(threadIdx.x % 32) + s < 32)` 防止高通道自我合并导致分母多算 |
| 空线程能不能不参加 `__shfl_down_sync` 提前 `return` | 以为 `n < 256` 时多余线程退出能省电 | 绝对禁止！`0xffffffffu` 要求全 32 通道齐步参与，且后续 `block_state` 有 3 道全块屏障 |
| `online_softmax<1>` 里的 `for (int row = ...)` 循环跑几轮 | 以为 V1 就已经一块算多行了 | V1 启动 `<<<rows, 256, 0>>>`，`gridDim.x == rows`，因此行循环实际上每块只跑 1 轮（多行复用留给 V4） |

主机分发路径为 `lab_softmax` → `onlines[1]` → `online_1` → `online_softmax<1>`，经 [lab.py](../../tests/lab.py) 与 [api.cu](../../common/api.cu) 的 RAII（Resource Acquisition Is Initialization，资源获取即初始化）`Buffer` 串行管理显存与事件同步。

## 交互演示导览

打开 [parallel-state-merge-tutor.html](parallel-state-merge-tutor.html) 体验 V1 并行合账实验室：
- **原理与参数透视**：看清“8 大区成对上交汇率与金额账本”类比、`d == 0` 单位元护栏与 `lane + s < 32` 边界守卫。
- **交互仿真实验室**：支持一键切换“正常合账 `[1, 2]`（带空线程守卫）”与两大反面实验室——“关闭 `d == 0` 守卫（目睹 `-inf - (-inf) → NaN` 病毒扩散）”和“关闭 `lane + s < 32`（目睹高通道自我翻倍算错分母）”！
- **对比与避坑指南**：对照 V0 → V1 的 `10.7x` 实测跃升，并解释为何 Online V1 略慢于传统 Softmax V2。

## 实验因果归因

历史实测来自 `NVIDIA GeForce RTX 5080 Laptop GPU`（`sm_120`，60 个流式多处理器），原始数据见 [正确性记录](../../reports/2026-11-01-delivery-correctness.json)、[基准记录](../../reports/2026-11-01-delivery-benchmark.json) 与 [逐行注释复验报告](../../reports/2026-11-02-beginner-style.md)：

| 观测维度 | 真实历史数值 | 科学因果解释 | 适用与诚实边界 |
| --- | --- | --- | --- |
| 正确性对照 | 54 项全过，最大绝对误差 `1.0171062e-05` | `merge` 结合律 + `d == 0` + `lane + s < 32` 严格守住数学等价性，跨多种非整除与极短行零 NaN（Not a Number，非数值） | 逐案例容差详见 [verify.py](../../tests/verify.py) |
| `[128, 1024]` 耗时 | 5 轮中位数 `0.019792 ms`（5 轮样本 `0.016352 / 0.020000 / 0.020224 / 0.019792 / 0.005760 ms`） | 较 Online V0（`0.211808 ms`）猛降 `10.7x`（高频轮跑至 `0.005760 ms`）；但每轮洗牌需双倍寄存器通信并附带 `expf` 重缩放运算，且受笔记本频点波动影响 | 与传统 Softmax V2（`0.005072 ms`）对比提醒我们：省一遍显存读的同时多出的 `expf` 算术在缓存命中场景下并不一定稳赢 |
| 动态内存/竞争检查 | 未通过（调试接口初始化失败） | 受 WSL（Windows Subsystem for Linux，Windows 下的 Linux 子系统运行环境）下 WDDM（Windows Display Driver Model，Windows 显示驱动模型）驱动限制 | 不可由数值通过反推无竞争，详见 [实验报告](../../reports/README.md) 与 [SCOPE.md](../../SCOPE.md) |

## 源码导航索引

上游章节对应 [AIInfraGuide 5.2 原文版本 V1](https://github.com/caomaolufei/AIInfraGuide/blob/c09d316f677a3f0111d5a218da6f120bf527c40e/docs/guides/%E6%A8%A1%E5%9D%97%E4%BA%8C-CUDA%E7%BC%96%E7%A8%8B%E4%B8%8E%E7%AE%97%E5%AD%90%E4%BC%98%E5%8C%96/5.2-CUDA%20Online%20Softmax%E5%AE%9E%E7%8E%B0.md)，完整逐行注释位于下列真实源码：

| 源码位置 | 关键符号与行段 | 这一段干什么 |
| --- | --- | --- |
| [kernel.cu](kernel.cu) 第 13～16 行 | `online_1` 启动 `online_softmax<1>` | 以 `<<<rows, 256, 0>>>` 启动，确立 1 线程块 = 1 行 |
| [common/core.cuh](../../common/core.cuh) 第 188～201 行 | `merge(State a, State b)` | `d == 0` 单位元短路 + 统一最大值的双段指数重缩放 |
| [common/core.cuh](../../common/core.cuh) 第 204～216 行 | `warp_state(State a)` | 双通道 `__shfl_down_sync` 同时取 `m/d` + `lane + s < 32` 防自我合并 |
| [common/core.cuh](../../common/core.cuh) 第 219～248 行 | `block_state(State a, State *scratch)` | 8 组写 `scratch[0..7]`、第 0 组二次 `warp_state` 与 `scratch[31]` 三道屏障广播 |

## 运行与下一步

先按 [构建说明](../../README.md#构建运行) 编译共享库，再从仓库根目录执行：

```bash
cd /home/alibaba/projects/mlsys-learning-lab
.venv/bin/python cuda_kernels/tests/demo.py --family online --version 1
.venv/bin/python cuda_kernels/tests/verify.py --group online
.venv/bin/python cuda_kernels/tests/benchmark.py --family online --version 1 \
  --trials 5 --warmup 10 --iters 10
```

- 上一版：[版本V0-单线程在线递推](../版本V0-单线程在线递推/README.md)；概念速查 [执行与内存](../../common/执行与内存.md) 与 [规约原语](../../common/规约原语.md)。
- 下一站：[版本V2-向量化在线递推](../版本V2-向量化在线递推/README.md)——把逐个标量取数换成 `float4` 一次搬 4 列，并看清为何“搬运可以打包、递推仍须串行”。
- 返回 [本组路线](../README.md) 或核对上游提交 [SOURCE.json](../../SOURCE.json)。
