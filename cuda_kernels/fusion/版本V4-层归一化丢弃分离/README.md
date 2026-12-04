# V4层归一化丢弃分离

## 术语对照

| 缩写 | 英文全称 | 中文大白话含义 |
|---|---|---|
| GPU | Graphics Processing Unit | 图形处理器，靠成千上万个并行线程同时算账的显卡 |
| CUDA | Compute Unified Device Architecture | 英伟达统一计算设备架构，编写显卡核函数的平台 |
| SM | Streaming Multiprocessor | 流式多处理器，显卡里实际调度和执行线程块的计算核心 |
| Warp | 32-Thread Execution Group | 线程束，显卡硬件上 32 个同拍执行的线程组成的最小调度组 |
| HBM | High Bandwidth Memory | 高带宽显存，显卡上容量大但读写昂贵的全局大仓库 |
| FP32 | 32-bit Floating Point | 32 位单精度浮点数，每个数占 4 字节 |
| API | Application Programming Interface | 应用程序编程接口，本仓库指主机端 `api.cu` 的统一入口 |
| LayerNorm | Layer Normalization | 层归一化，按每一行先减均值、再除标准差并仿射变换的算子 |
| Dropout | Inverted Dropout | 反向随机丢弃，按概率把部分输出清零并把保留项除以 `1-p` |
| PRNG | Pseudorandom Number Generator | 伪随机数发生器，用确定性数学规则产出看似随机的数 |
| RAII | Resource Acquisition Is Initialization | 资源获取即初始化，对象离开作用域时自动释放显存 |
| WSL | Windows Subsystem for Linux | 适用于 Linux 的 Windows 子系统运行环境 |
| WDDM | Windows Display Driver Model | Windows 显示驱动模型 |

---

## 全局主线定位

- **课题总目标**：跨出纯逐元素算子的舒适区，建立包含“全行跨线程规约”与“可复现随机掩码”的分离对照基准，为第三对融合实验立下铁打不动的数学与随机性标尺。
- **上阶段遗留卡点**：前两对（V0–V3）里每个线程只看自己一个数就能算完；到了第三对，LayerNorm（Layer Normalization，层归一化）需要全行一起求均值和方差，后面的 Dropout（Inverted Dropout，反向随机丢弃）又带随机性——如果分离版与融合版连抽中的掩码都不同，实验根本没法比。
- **本阶段核心问题与抽象思想**：先把两件事彻底钉死——（1）归一化采用**总体方差**（除以 $n$ 而非 $n-1$）、**中心化平方偏差**与固定 $\varepsilon = 10^{-5}$；（2）丢弃采用**无状态索引哈希** `uniform(global_index, seed)`，让同一个位置在分离版 V4 与融合版 V5 里必然抽中完全一致的掩码。
- **本阶段完成后主线推进到哪里**：把“按行分块的 `norm<false>` 写 `work`”与“按元素分块的 `dropout` 读 `work` 写 `Y`”拆解透彻，下一版 [V5层归一化丢弃融合](../版本V5-层归一化丢弃融合/README.md) 将揭示为何融合能省 `work` 却省不掉两次行规约。

> **交互仿真入口**：在浏览器打开本节专属光学亚克力交互实验室 [layernorm-dropout-unfused-tutor.html](layernorm-dropout-unfused-tutor.html)，自由调节丢弃概率 `p` 与随机种子 `seed`，实时观看中心化方差、索引哈希 `u` 与 `1/(1-p)` 反向放大如何联动。

## 困境与核心思路

把这两步想象成“先全班统一算标准分，再按固定座位暗号名单抽样发言”：第一位老师（`norm<false>` 核函数）把全班同学的成绩算好均分与波动幅度，换算成标准分再乘权重 `gamma` 加平移 `beta`，整套誊写进一本公用中转册子（`work`）；第二位老师（`dropout` 核函数）拿过这本册子，按“座位总编号 + 当天暗号（`seed`）”查出一张确定性的 0 到 1 抽签数 `u`，谁的 `u >= p` 就保留并把音量放大 `1/(1-p)` 倍（让留下来的人撑起原来的平均总音量），否则静音归零，写进最终表 `Y`。

- **类比落地**：全班统计对应 [fusion.cuh](../../common/fusion.cuh) 里一块管一行的 `norm<false>`（两次 `block_reduce`）；固定座位暗号查表对应无状态哈希函数 `uniform(index, seed)`；中转册子就是 `work` 数组。
- **类比的边界**：这套索引哈希是本仓库专为成对对照设计的教学计数器 PRNG（Pseudorandom Number Generator，伪随机数发生器），不是 PyTorch 的 Philox 实现——它保证 V4 与 V5 在同 `seed` 下逐位共享掩码，但不承诺与外部框架同 `seed` 逐位一致。

### 参数三要素

| 参数 | 物理含义 | 为什么选这个教学数字 | 真实大模型或显卡尺度映射 |
|---|---|---|---|
| 极小手算 `X=[1,3]`、`p=0.5` | 2 列向量，权重 `w=[1,1]`、平移 `b=[0,0]` | 均值恰好为 `2`、中心化 `[-1,1]`、总体方差恰好为 `1`，心算就能看懂 $\varepsilon = 10^{-5}$ 如何把输出微调成 `±0.999995` | 真实大模型隐藏维常为 `n=4096`～`8192`，本组基准用 `[128, 1024]` |
| 默认演示 `X=[-2,1,3]`、`p=0.25`、`seed=12345` | 1 行 3 列，`w=[1,1,1]`、`b=[1,-3,0]` | 展示真实 `uniform(0..2, 12345)` 产生的 `u ≈ [0.5671, 0.7032, 0.3806]` 全部大于 `0.25` 的保留情形；把 `p` 改到 `0.5` 立刻触发第 2 项丢弃 | 实际训练常见 `p=0.1`～`0.3`，且主机端 `api.cu` 严格拦截 $p < 0$ 或 $p \ge 1$ |
| 固定 `epsilon = 1e-5f` | 加在总体方差上的防除零微小正数 | 即使整行所有元素都相同（方差为 0），`rsqrtf(0 + 1e-5f)` 依然有限，不会炸出无穷大或 `NaN` | 主流 Transformer 层归一化默认 $\varepsilon = 10^{-5}$ 或 $10^{-6}$ |
| 两种不同网格：`<<<rows, 256>>>` 与 `<<<blocks, 256>>>` | 第一核按“行数”分配线程块（每块 256 线程 = 8 个 Warp（32-Thread Execution Group，线程束））；第二核按“总元素数 / 256”分块 | 第一核必须全行协作规约，第二核纯逐元素独立执行——网格维度不同是分离版最鲜明的架构特征 | `[128, 1024]` 下第一核 `128` 块、第二核 `512` 块 |

### 方法全景定位

| 对比维度 | V4 层归一化丢弃分离（本版） | V5 层归一化丢弃融合（下一版） |
|---|---|---|
| 核函数启动与网格 | 2 次：`norm<false><<<rows, 256>>>` 后 `dropout<<<blocks, 256>>>` | 1 次：`norm<true><<<rows, 256>>>` |
| 行均值与方差规约 | 两次 `block_reduce`（共用 `scratch[32]`） | 完全相同的两次 `block_reduce` |
| 随机掩码规则 | `uniform(i, seed) >= p` | `uniform(off + j, seed) >= p`（全局索引完全相等） |
| `work` 显存读写 | 写 `L` 项 + 读 `L` 项（理论 `8L` 字节） | `0` 字节（不访问 `work`，但主机仍分配） |

## 四问讲透原理

对第 $r$ 行（行起点偏移 $\text{off} = r \cdot n$）的每个列元素 $j \in \{0, \dots, n-1\}$，V4 依次完成行统计、仿射归一化落盘 `work`，再做反向丢弃写 `Y`：

$$\mu_r = \frac{1}{n}\sum_{j=0}^{n-1} X[\text{off}+j], \qquad \sigma_r^2 = \frac{1}{n}\sum_{j=0}^{n-1}\bigl(X[\text{off}+j] - \mu_r\bigr)^2$$

$$\text{work}[\text{off}+j] = \frac{X[\text{off}+j] - \mu_r}{\sqrt{\sigma_r^2 + \varepsilon}} \cdot w[j] + b[j], \qquad Y[i] = \begin{cases}\dfrac{\text{work}[i]}{1-p}, & u(i, \text{seed}) \ge p \\[6pt] 0, & u(i, \text{seed}) < p\end{cases}$$

### 公式四问拆解

1. **Q1 它是什么（零幽灵符号清单）**：$r$ 是行号（`blockIdx.x`）；$n$ 是每行列数；$\mu_r$ 是该行均值；$\sigma_r^2$ 是除以 $n$ 的**总体方差**；$\varepsilon = 10^{-5}$ 是防除零常数；$w[j]$（即 $\gamma_j$）与 $b[j]$（即 $\beta_j$）分别是按列共享的仿射缩放和平移参数；$i = \text{off} + j$ 是全局线性下标；$p \in [0, 1)$ 是丢弃概率；$u(i, \text{seed}) \in [0, 1)$ 是由 `uniform` 对全局下标与 `seed` 位混合后取高 24 位得到的确定性小数。
2. **Q2 为什么这么设计 & 反面推演**：（a）为何用两遍扫描算中心化平方 $(x - \mu)^2$ 而不偷懒用 $\mathbb{E}[x^2] - \mathbb{E}[x]^2$？**反面推演**：若一行元素都是 $10000 + \delta$，两个巨大近数相减会在 FP32（32-bit Floating Point，单精度浮点数）里产生灾难性有效位抵消，方差甚至会算出负数；（b）为何必须用全局索引 `off + j` 而非列号 `j` 喂给 `uniform`？若只用 `j`，所有行都会复制同一张掩码模板，破坏了逐位置独立性；（c）为何主机端 `api.cu` 严禁 $p = 1$？因为保留项缩放除以 $1 - p$ 会直接触发除零；（d）若改用除以 $n-1$ 的样本方差，或第二核误读 `X` 而非 `work`，都会与参考算子彻底背离。
3. **Q3 解决什么具体硬件/数值故障**：无状态哈希让每个线程仅凭自己的位置下标和 `seed` 就能独立算出同一个掩码，既无需在 HBM（High Bandwidth Memory，高带宽显存）里为每个元素维护庞大的随机状态数组，又确保分离与融合两版在不同网格划分下依然逐位同掩码。
4. **Q4 两组对比数值手算表 & 生活类比**：就像两次抽检同一批标准分成绩单——把淘汰门槛 `p` 从 `0.25` 提高到 `0.5` 时，被留下的成绩必须同时按更高的放大倍数 `1/(1-p)` 补足总音量（从 `1/0.75` 升至 `1/0.5`），门槛和放大倍数必须同步联动。

| 对比场景（`X=[-2,1,3]`, `w=[1,1,1]`, `b=[1,-3,0]`, `seed=12345`） | 全局下标 $i$ | 仿射归一化值 `work[i]` | 哈希值 $u(i, 12345)$ | 场景 A（$p=0.25$，缩放 $\div 0.75$） | 场景 B（$p=0.50$，缩放 $\div 0.50$） |
|---|---|---|---|---|---|
| 第 0 列（$\mu \approx 0.666667, \sigma^2 \approx 4.222222$） | $0$ | $-0.297770$ | $0.567123$ | 保留 → `-0.397026` | 保留 → `-0.595540` |
| 第 1 列 | $1$ | $-2.837779$ | $0.703228$ | 保留 → `-3.783705` | 保留 → `-5.675558` |
| 第 2 列 | $2$ | $+1.135549$ | $0.380564$ | 保留 → `+1.514065` | **丢弃（$0.3806 < 0.5$）→ `0.000000`** |

## 执行流与易混点

### 硬件执行周期

| 阶段 | 明确硬件/主机归属主体 | 操作的数据与具体用途 | 并发与生命周期边界 |
|---|---|---|---|
| 1. 校验与分配 | 主机端 `lab_fusion`（[api.cu](../../common/api.cu)） | 专门对 V4/V5 校验 `p >= 0 && p < 1`，分配 `X/W/B/Y/work` 并上传 | 遵循 RAII（Resource Acquisition Is Initialization，资源获取即初始化）自动释放 |
| 2. 第一核阶段一（求均值） | 第 `row` 个线程块全部 256 个 CUDA（Compute Unified Device Architecture，英伟达统一计算设备架构）线程（8 个 Warp（32-Thread Execution Group，线程束）） | 跨步 `j += 256` 累加本行局部和 `sum`，经 `block_reduce(sum, scratch)` 规约并广播全行 `mean` | 即使 $n < 256$，无列线程也以 `0` 参与块规约与屏障，严禁提前退出 |
| 3. 第一核阶段二（求方差） | 同一线程块全部 256 线程 | 重读本行 `X[off + j]` 算中心化偏差 `d = x - mean` 并累加 `d*d`，复用 `scratch[32]` 规约得 `inv = rsqrtf(var/n + 1e-5f)` | `block_reduce` 内置屏障保护 `scratch[32]` 复用不冲突 |
| 4. 第一核阶段三（落盘 `work`） | 同一线程块各线程 | 跨步算出 `(x - mean) * inv * w[j] + b[j]` 并写出到全局显存 `work[off + j]` | `Drop=false` 在编译期裁剪掉丢弃分支 |
| 5. 第二核 `dropout` | 按元素分块的 `blocks` 个线程块（每块 256 线程） | 经默认流顺序保障后，每线程读 `work[i]`、算 `uniform(i, seed)`，保留项除以 `1 - p` 写出 `Y[i]` | 与第一核分块粒度不同，但 `i` 与 `off + j` 严格等价 |

### 易混边界辨析

| 容易混淆的概念 | 真实源码与硬件事实 |
|---|---|
| `w` 和 `b` 在本对的角色 | 与 V0–V3 不同：本对中 `w` 扮演 LayerNorm（Layer Normalization，层归一化）的列缩放 `gamma`，`b` 扮演列平移 `beta` |
| `scratch[32]` 存的是整行输入吗？ | 不是！它只存 8 个 Warp（32-Thread Execution Group，线程束）规约出的局部小计，因此即便行宽 $n > 256$ 甚至数万也能正常工作 |
| Dropout（Inverted Dropout，反向随机丢弃）是不是把数变成和为 1 的概率？ | 不是！那是 V6/V7 归一化指数函数的职责；丢弃只是按概率把部分输出归零并对保留项乘 $1/(1-p)$ 以维持期望幅度 |

## 交互演示导览

打开 [layernorm-dropout-unfused-tutor.html](layernorm-dropout-unfused-tutor.html) 可交互式体验：

1. **原理与参数透视**：直观展示“全班标准分 + 座位暗号抽样”类比、总体方差与样本方差的差别、以及参数三要素。
2. **交互仿真实验室**：内置**与 C++ `uniform(index, seed)` 位运算逐位一致的 JavaScript 哈希引擎**！调节丢弃概率 `p`（`0.0`～`0.9`）与任意 `seed`，单步观察 Kernel 1 两次规约写 `work`、默认流交接、Kernel 2 按索引哈希保留/丢弃并放大 `1/(1-p)` 的全过程。
3. **对比与避坑指南**：展示 V4 实测误差与耗时，并提供“改用样本方差 `/(n-1)`”“只用列号 `j` 做哈希导致多行掩码重复”“忘记除以 `1-p`”等交互反例诊断。

## 实验因果归因

数据取自既有实测报告 [正确性记录](../../reports/2026-11-01-delivery-correctness.json) 与 [基准记录](../../reports/2026-11-01-delivery-benchmark.json)（设备：`NVIDIA GeForce RTX 5080 Laptop GPU`，`cc=120`，`60` 个 SM（Streaming Multiprocessor，流式多处理器）；基准形状 `[128, 1024]`，5 轮 × 10 次样本）：

| 实测指标 | 真实历史数值 | 科学因果归因与硬件机理解释 |
|---|---|---|
| 正确性校验（5 项案例） | 最大绝对误差 `8.877893e-07` | 含全行两次求和规约、开方倒数 `rsqrtf`、仿射变换及 `1/(1-p)` 除法（在 $p=0.9$ 时放大 10 倍误差），FP32（32-bit Floating Point，单精度浮点数）误差落在 $8.88 \times 10^{-7}$ 量级，且与融合版 V5 完全一致 |
| 基准中位耗时（5 轮中位数） | `0.008976 ms`（5 轮分别为 `0.008896 / 0.008976 / 0.009120 / 0.008592 / 0.010032 ms`） | 除归一化内部三遍读行与两次块规约外，还额外支付了写 `work`（`512 KB`）、读 `work`（`512 KB`）以及第二次 `dropout` 核函数启动开销 |
| 动态安全检查状态 | 未完成（初始化失败） | 原实验环境 WSL（Windows Subsystem for Linux，适用于 Linux 的 Windows 子系统运行环境）下 WDDM（Windows Display Driver Model，Windows 显示驱动模型）调试接口初始化失败，动态越界/竞争/屏障检查均未通过 |

完整边界与日志见 [实验报告](../../reports/README.md)、[本轮报告](../../reports/2026-11-02-beginner-style.md) 与 [范围对照](../../SCOPE.md)。

## 源码导航索引

| 源码文件 | 核心位置与函数 | 职责说明 |
|---|---|---|
| [api.cu](../../common/api.cu) | 第 317–349 行 `lab_fusion` → `fusions[4]` | 校验 `0 <= p < 1`，分配 `X/W/B/Y/work`，事件计时与下载 |
| [kernel.cu](kernel.cu) | 第 13–25 行 `fusion_4` | 先按行启动 `lab::norm<false><<<rows, 256>>>` 写 `work`，再按元素启动 `lab::dropout` 写 `Y` |
| [fusion.cuh](../../common/fusion.cuh) | 第 57–132 行 `uniform` / `dropout` / `norm<Drop>` | 索引哈希位运算、两遍中心化行规约与 `if constexpr (Drop)` 编译期开关 |
| [规约原语.md](../../common/规约原语.md) 与 [原文对照.md](../../原文对照.md) | `block_reduce` 实现与 AIInfraGuide 第 5 章来源对照 | 深入查阅两级线程束交换规约原理与来源边界 |

## 运行与下一步

先按 [构建说明](../../README.md#构建运行) 生成共享库，再从仓库根目录执行：

```bash
cd /home/alibaba/projects/mlsys-learning-lab
.venv/bin/python cuda_kernels/tests/demo.py --family fusion --version 4
.venv/bin/python cuda_kernels/tests/verify.py --group fusion
.venv/bin/python cuda_kernels/tests/benchmark.py --family fusion --version 4 --trials 5 --warmup 10 --iters 10
```

- **上一版**：[版本V3-偏置高斯激活融合](../版本V3-偏置高斯激活融合/README.md)。
- **下一步**：既然统计定义与确定性索引哈希已完全钉死，前往 [版本V5-层归一化丢弃融合](../版本V5-层归一化丢弃融合/README.md) 看 `norm<true>` 如何砍掉 `work` 往返，又为何必须把两次行规约与块屏障原样留下。
- **延伸查阅**：[本组路线](../README.md) · [执行与内存](../../common/执行与内存.md) · [验证脚本](../../tests/verify.py) · [主机封装 lab.py](../../tests/lab.py)
