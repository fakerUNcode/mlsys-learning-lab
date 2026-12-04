# V0单线程稳定实现

## 术语对照

| 缩写 | 英文全称 | 中文大白话含义 |
|---|---|---|
| GPU | Graphics Processing Unit | 图形处理器，擅长成千上万线程同时做简单算术 |
| CUDA | Compute Unified Device Architecture | 英伟达并行计算平台，控制线程、线程块与显存协作 |
| FP32 | 32-bit Single-Precision Floating Point | 32 位单精度浮点数，最大有限值约 3.4e38 |
| NaN | Not a Number | 非数值错误标记，无穷大除以无穷大会得到它 |
| HBM | High Bandwidth Memory | 显卡主显存，容量大但每次往返搬运成本高 |
| RAII | Resource Acquisition Is Initialization | 资源获取即初始化，用对象生命周期自动管显存释放 |
| WSL | Windows Subsystem for Linux | Windows 下的 Linux 子系统运行环境 |
| WDDM | Windows Display Driver Model | Windows 显示驱动模型 |

---

## 全局主线定位

- **课题总目标**：把任意一行大分数输入稳稳地变成和为 1 的合法概率，并在后续版本中逐步释放 GPU（Graphics Processing Unit，图形处理器）的并行吞吐潜力。
- **上阶段遗留卡点**：朴素课本公式直接计算 $e^{x_j} / \sum e^{x_k}$，遇到常见大模型高分（如 `1000`）时，FP32（32-bit Single-Precision Floating Point，32 位单精度浮点数）当场溢出成 $+\infty$，进而产生整行 NaN（Not a Number，非数值），连“算对”这一关都过不了。
- **本阶段核心问题与抽象思想**：V0 先不追求任何并行花样，只把一件事做到滴水不漏——用“每个线程独立负责一整行，顺序走完三遍循环”的最直白写法，把“先减本行最大值再取指数”的稳定数学公式落成全组可靠的对照标杆。
- **本阶段完成后主线推进到哪里**：数值爆炸问题在本版一次性根治并贯穿 V1～V4；同时本版刻意暴露出“单个线程包揽整行三遍扫描、其余线程大量闲置”的算力浪费，把接力棒交给下一版 [V1 共享内存三遍扫描](../版本V1-共享内存三遍扫描/README.md)。

> **光学亚克力交互实验台**：点击打开本目录自包含交互教学页 [naive-safe-softmax-tutor.html](naive-safe-softmax-tutor.html)，亲手对比朴素公式的指数爆炸与 V0 减最大值三遍扫描的状态机推演。

## 困境与核心思路

### 遇到什么具体麻烦

给定一行 3 个分数 `[1000, 1001, 1002]`。FP32（32-bit Single-Precision Floating Point，32 位单精度浮点数）的上限只有约 $3.4028 \times 10^{38}$，而自然指数 $e^{89} \approx 4.49 \times 10^{38}$ 就已经击穿上限。只要分数超过 `88.7`，`expf(x)` 就会变成 `INFINITY`（正无穷）。三项全变正无穷后，分母之和是正无穷，分子除以分母变成 `INFINITY / INFINITY`，硬件按 IEEE 754 规则只能返回 NaN（Not a Number，非数值），整行结果报废。

### 生活类比与边界

**生活类比**：想象给三座海拔 `1000` 米、`1001` 米、`1002` 米的高峰按“海拔的指数”分配补给权重。计算器按 $e^{1000}$ 直接报错死机。于是我们把最高峰 `1002` 米设为零点基准线，只记录每座山“比最高峰矮了几米”——立刻变成 `[-2, -1, 0]`。再按指数得到 `[0.135335, 0.367879, 1.0]`，最高峰永远恰好是 `1.0`，矮的山都在 `0` 和 `1` 之间，绝不可能撑爆计算器。对应源码：单个线程的私有寄存器变量 `m` 存最高峰海拔，`scaled(x[j], scale) - m` 算出相对落差，`d` 累加相对指数总和，最后 `expf(...) / d` 写出每个位置的权重 `y[j]`。

**类比的边界**：真实海拔相减是线性的，而归一化指数函数（Softmax）在相减之后套了指数函数，低 1 单位权重缩小约 `2.718` 倍；此外 V0 里由“一个人包揽一整条山脉巡查三遍”，只是为了把数学账本写清楚，不代表显卡应该这样低效干活。

### 参数三要素表

| 关键参数 | 物理含义 | 为何选它做教学演示 | 真实大模型与硬件尺度映射 |
|---|---|---| --- |
| 演示输入 `[1000, 1001, 1002]`（`n=3`） | 1 行 3 列的缩放分数，`scale=1.0` | `1000 > 88.7` 可立刻触发朴素公式溢出，且相对差 `[-2, -1, 0]` 仅 3 项，手算 10 秒即可核对完整三遍流程 | 真实大模型注意力分数或词表打分常见 `n = 4096`～`128000`，极端高分随处可见 |
| `m = -INFINITY` 与 `d = 0` | 最大值运算与加法运算的初始中性值（单位元） | 用两个极端边界对比，一眼看懂为何不能把 `m` 初始化成 `0`（全负输入会被幽灵 `0` 污染） | 任何并行归约（包括后续 V1～V4 与在线版本）都必须严格区分这两种中性值 |
| 网格 `ceil_div(rows, 256)` × 每块 `256` 线程 | V0 按“1 线程 = 1 行”切分网格 | 演示 `rows=3` 时只需 1 个块、仅前 3 个线程干活、其余 253 个线程立刻 `return`，直白暴露并行度不足 | 真实大批量输入当 `rows=128` 时仍仅占满半个线程块，远喂不饱拥有 60 个流式多处理器的现代 GPU（Graphics Processing Unit，图形处理器） |

### 方法全景定位

| 对比维度 | 朴素课本 Softmax（反面基线） | 本版 V0（单线程稳定三遍） |
|---|---|---|
| 数值稳定性 | 分数大于 `88.7` 即上溢变 NaN（Not a Number，非数值） | 减去全行最大值 `m`，最大指数恒为 `1.0`，永不上溢 |
| 线程分工粒度 | 无并行或单线程 | 1 个 CUDA（Compute Unified Device Architecture，统一计算设备架构）线程串行包办 1 整行 |
| HBM（High Bandwidth Memory，显卡主显存）读取遍数 | 2 遍（求分母 + 写输出） | 3 遍（求最大值 `m` + 求分母 `d` + 写输出 `y`） |
| `scale` 应用时机 | 若错误地乘在输出上会破坏概率和为 1 | 每次读入后立刻通过 `scaled(x[j], scale)`（`__fmul_rn` 单独舍入）统一缩放 |

## 四问讲透原理

设第 $j$ 列经 `scaled(x[j], scale)` 缩放后的值为 $x_j$，本行最大值为 $m = \max_j x_j$，原尺度分母记作 $D_0 = \sum_j e^{x_j}$，则有恒等变形：

$$e^{x_i} = e^{x_i - m} \cdot e^{m}, \qquad D_0 = e^{m} \sum_{j=0}^{n-1} e^{x_j - m}$$

$$p_i = \frac{e^{x_i}}{D_0} = \frac{e^{x_i - m} \cdot e^{m}}{e^{m} \sum_{j=0}^{n-1} e^{x_j - m}} = \frac{e^{x_i - m}}{\sum_{j=0}^{n-1} e^{x_j - m}}$$

1. **Q1 它是什么（零幽灵符号清单）**：$x_i$ 是缩放后第 $i$ 列分数；$m$ 是本行最大值；$e^m$ 是分子分母共享的巨大指数公因子（代码中**从不真正计算它**）；$d = \sum_{j=0}^{n-1} e^{x_j - m}$ 是代码中实际累加的相对指数和；$p_i$ 是写回输出数组 `y[i]` 的最终概率。
2. **Q2 为什么这么设计（反面推演）**：
   - 若去掉减 `m` 直接调 `expf`：遇到 `1000` 立即溢出成 `+inf`，最终整行变成 NaN（Not a Number，非数值）。
   - 若把 `m` 错初始化为 `0.0f`：遇到全负行 `[-1000, -1001, -1002]` 时，最大基准被幽灵 `0` 霸占，`expf(-1000 - 0)` 全部下溢成 `0.0f`，导致 `0 / 0 = NaN`。
   - 若不用 `scaled()`（内部调用 `__fmul_rn` 强制按单精度最近舍入）：编译器可能把三遍循环里不同的 `x[j] * scale - m` 融合成不同舍入路径，破坏三遍同尺度一致性。
3. **Q3 解决什么具体故障**：一次性解决大分数指数上溢与全负大数指数下溢除以零两大浮点崩溃，并严格守住 `softmax(x * scale)`（含负 `scale` 翻转序）的数学定义。
4. **Q4 两组对比数值手算表**：

| 对比场景 | 输入列 `j = 0, 1, 2` | 第 1 遍求得 `m` | 第 2 遍相对差 `x_j - m` | 相对指数 `e^(x_j - m)` 与分母 `d` | 第 3 遍最终概率 `y[j]` |
|---|---|---| --- | --- | --- |
| 大正数标准场景（`scale=1`） | `[1000, 1001, 1002]` | `1002` | `[-2, -1, 0]` | `[0.135335, 0.367879, 1.0]`，`d ≈ 1.503214` | `[0.090031, 0.244728, 0.665241]` |
| 全负大数边界场景（`scale=1`） | `[-1002, -1001, -1000]` | `-1000`（靠 `-INFINITY` 起步守住） | `[-2, -1, 0]` | `[0.135335, 0.367879, 1.0]`，`d ≈ 1.503214` | `[0.090031, 0.244728, 0.665241]` |

## 执行流与易混点

### 状态流转表

严格落到物理硬件层级（单个 CUDA（Compute Unified Device Architecture，统一计算设备架构）线程 / 256 线程的线程块）：

| 执行阶段 | 硬件执行主体 | 操作的数据与存储位置 | 具体动作与资源变化 |
|---|---|---| --- |
| 0. 网格分发 | 主机包装函数 `softmax_0` | 启动 `ceil_div(rows, 256)` 个线程块，每块 `256` 线程，动态共享内存 `0` 字节 | 实例化 `safe_softmax<0>`，每个全局线程号对应一行 |
| 1. 越界早退 | 每个 CUDA（Compute Unified Device Architecture，统一计算设备架构）线程 | 线程私有寄存器 `row = blockIdx.x * blockDim.x + threadIdx.x` | 若 `row >= rows`，该线程直接 `return`（本版无块屏障，早退合法） |
| 2. 定位行首 | 每个有效 CUDA（Compute Unified Device Architecture，统一计算设备架构）线程 | 线程私有只读指针 `x = X + size_t(row) * n` 与输出指针 `y` | 仅计算借用地址偏移，不复制 HBM（High Bandwidth Memory，显卡主显存）数据，初始化 `m = -INFINITY, d = 0` |
| 3. 第 1 遍扫描 | 每个有效 CUDA（Compute Unified Device Architecture，统一计算设备架构）线程 | 从 HBM（High Bandwidth Memory，显卡主显存）顺序读取 `x[0..n-1]` | 串行执行 `m = fmaxf(m, scaled(x[j], scale))`，得出全行最大值存入私有寄存器 `m` |
| 4. 第 2 遍扫描 | 每个有效 CUDA（Compute Unified Device Architecture，统一计算设备架构）线程 | 再次从 HBM（High Bandwidth Memory，显卡主显存）顺序读取 `x[0..n-1]` | 串行累加 `d += expf(scaled(x[j], scale) - m)`，得出全行分母存入私有寄存器 `d` |
| 5. 第 3 遍写回 | 每个有效 CUDA（Compute Unified Device Architecture，统一计算设备架构）线程 | 第 3 次从 HBM（High Bandwidth Memory，显卡主显存）读取 `x[0..n-1]`，写入 `y[0..n-1]` | 重算同一相对指数并除以 `d`，把最终概率逐列写回显存输出矩阵 |

### 易混边界辨析

| 易混点 | 错误理解 | 真实源码事实与后果 |
|---|---|---|
| 尾块多余线程早退 | 以为“所有版本都能直接 `if (row >= rows) return`” | V0 无 `__syncthreads()` 所以早退安全；从 V1 起的块协作版有全块屏障，空线程早退会直接死锁 |
| 三遍循环 vs 三次核函数 | 以为 V0 启动了 3 个核函数 | 仅 1 次 `safe_softmax<0>` 启动，3 个 `for (int j = 0; j < n; ++j)` 循环在单线程内顺序跑完 |
| 同一行两次 `expf` | 以为第 2 遍算出的指数会自动留给第 3 遍 | V0 没有整行缓存，第 2、3 遍对同一列各算一次 `expf`，这正是留给 V4 的优化伏笔 |

### 完整调用链路

主机侧调用路径由 Python 经 [lab.py](../../tests/lab.py) 进入 [api.cu](../../common/api.cu)，实际分发为：`lab_softmax` → `softs[0]` → `softmax_0` → `safe_softmax<0>`。`common/core.cuh` 中的 `Buffer` 采用 RAII（Resource Acquisition Is Initialization，资源获取即初始化）策略独占显存，在默认流顺序完成上传、预热、事件采样与下载，离开作用域（含异常路径）自动释放设备显存，绝不把“启动函数返回”当成“设备已算完”。

## 交互演示导览

打开 [naive-safe-softmax-tutor.html](naive-safe-softmax-tutor.html)，可在三个光学亚克力视图中交互体验：
- **原理与参数透视**：查看“高山相对海拔”生活类比、参数三要素看板与公式四问拆解。
- **交互仿真实验室**：一键切换“正常 `[0,1,2]` / 高分 `[1000,1001,1002]` / 全负 `[-1002,-1001,-1000]`”，对比朴素 `expf` 爆成 `INF/NaN` 与 V0 三遍扫描步进状态机（支持自动播放、单步、变速与点选高亮旁白）。
- **对比与避坑指南**：对照真实历史误差与耗时数据，体验“去掉减 `m` / 把 `m` 错设为 `0` / 错乘 `scale`”三大反面灾难卡片。

## 实验因果归因

历史实测硬件为 `NVIDIA GeForce RTX 5080 Laptop GPU`（`sm_120`，60 个流式多处理器），原始数据见 [正确性记录](../../reports/2026-11-01-delivery-correctness.json)、[基准记录](../../reports/2026-11-01-delivery-benchmark.json) 与 [逐行注释复验报告](../../reports/2026-11-02-beginner-style.md)：

| 观测维度 | 真实历史数值 | 科学因果解释 | 适用与诚实边界 |
|---|---|---| --- |
| 正确性全量对照 | 54 项全过，最大绝对误差 `5.8014718e-06` | `scaled()` 与减最大值 `m` 彻底消除指数溢出，单线程按固定顺序累加与 FP64 参考吻合 | 最大误差受输入量级与行宽影响，逐案例容差见 [verify.py](../../tests/verify.py) |
| `[128, 1024]` 耗时 | 5 轮中位数 `0.229280 ms`（5 轮分布 `0.217360`～`0.230592 ms`） | 仅启动 1 个块、仅 128 个线程激活，单线程串行跨步读 `1024` 列三遍，每个线程相邻访存间距达 `1024 × 4 B = 4 KB`，无法合并访存且算力极度闲置 | 计时仅含默认流设备事件区间，不含显存分配与主机拷贝；笔记本频点未锁死 |
| 动态内存/竞争检查 | 未通过（调试接口初始化失败） | 受限于 WSL（Windows Subsystem for Linux，Windows 下的 Linux 子系统运行环境）下 WDDM（Windows Display Driver Model，Windows 显示驱动模型）驱动限制 | 严禁由数值通过反推内存/竞争检查通过，详见 [实验报告](../../reports/README.md) 与 [SCOPE.md](../../SCOPE.md) |

## 源码导航索引

上游章节对应 [AIInfraGuide 5.1 原文版本 V0](https://github.com/caomaolufei/AIInfraGuide/blob/c09d316f677a3f0111d5a218da6f120bf527c40e/docs/guides/%E6%A8%A1%E5%9D%97%E4%BA%8C-CUDA%E7%BC%96%E7%A8%8B%E4%B8%8E%E7%AE%97%E5%AD%90%E4%BC%98%E5%8C%96/5.1-CUDA%20Softmax%E6%9C%B4%E7%B4%A0%E5%AE%9E%E7%8E%B0%E4%BC%98%E5%8C%96.md)，完整逐行三层注释位于真实源码文件中：

| 源码位置 | 关键符号与行段 | 这一段干什么 |
|---|---|---|
| [kernel.cu](kernel.cu) 第 13～16 行 | `softmax_0` 启动 `safe_softmax<0>` | 计算 `ceil_div(rows, 256)` 网格，以每块 256 线程、0 动态共享内存发射核函数 |
| [common/softmax.cuh](../../common/softmax.cuh) 第 15～18 行 | `scaled(float x, float scale)` | 用 `__fmul_rn` 强制独立单精度乘法舍入，保证三遍扫描缩放值严格一致 |
| [common/softmax.cuh](../../common/softmax.cuh) 第 92～116 行 | `safe_softmax<0>` 的 `Version == 0` 分支 | 映射“1 线程 = 1 行”、越界 `return`、依次执行三遍 `for (int j = 0; j < n; ++j)` 循环 |
| [common/api.cu](../../common/api.cu) 第 280～314 行 | `lab_softmax` 主机桥 | 维度检查、RAII（Resource Acquisition Is Initialization，资源获取即初始化）显存管理与事件采样 |

## 运行与下一步

先按 [构建说明](../../README.md#构建运行) 编译共享库，再从仓库根目录运行：

```bash
cd /home/alibaba/projects/mlsys-learning-lab
.venv/bin/python cuda_kernels/tests/demo.py --family softmax --version 0
.venv/bin/python cuda_kernels/tests/verify.py --group softmax
.venv/bin/python cuda_kernels/tests/benchmark.py --family softmax --version 0 \
  --trials 5 --warmup 10 --iters 10
```

- 基础知识卡壳：先读 [执行与内存](../../common/执行与内存.md) 或 [规约原语](../../common/规约原语.md)。
- 下一站：[版本V1-共享内存三遍扫描](../版本V1-共享内存三遍扫描/README.md)——彻底告别“1 个线程苦干 1 整行”，把一整行拆给 1 个 256 线程的线程块分工合作。
- 返回 [本组路线](../README.md) 或核对上游提交 [SOURCE.json](../../SOURCE.json)。
