# V0偏置激活分离

## 术语对照

| 缩写 | 英文全称 | 中文大白话含义 |
|---|---|---|
| GPU | Graphics Processing Unit | 图形处理器，靠大量并行线程同时计算的显卡 |
| CUDA | Compute Unified Device Architecture | 英伟达统一计算设备架构，编写显卡核函数的平台 |
| SM | Streaming Multiprocessor | 流式多处理器，显卡里实际调度和执行线程块的计算单元 |
| Warp | 32-Thread Execution Group | 线程束，显卡硬件上 32 个步调一致的线程组成的最小调度组 |
| HBM | High Bandwidth Memory | 高带宽显存，显卡上容量大但读写延迟高、带宽宝贵的全局仓库 |
| FP32 | 32-bit Floating Point | 32 位单精度浮点数，每个数占 4 字节 |
| API | Application Programming Interface | 应用程序编程接口，本仓库指 `api.cu` 里的统一主机调用入口 |
| ReLU | Rectified Linear Unit | 修正线性单元，负数截为 0、非负数保持原值的激活函数 |
| RAII | Resource Acquisition Is Initialization | 资源获取即初始化，对象离开作用域时自动释放显存 |
| WSL | Windows Subsystem for Linux | 适用于 Linux 的 Windows 子系统运行环境 |
| WDDM | Windows Display Driver Model | Windows 显示驱动模型 |

---

## 全局主线定位

- **课题总目标**：掌握算子融合为什么能减少 HBM（High Bandwidth Memory，高带宽显存）流量，并用严格成对的“分离对照 vs 融合实验”证明收益只来自省去中间落盘。
- **上阶段遗留卡点**：在讨论“融合到底省了什么、算得对不对”之前，必须先有一把每一步都看得见摸得着的基准尺子；没有分离对照组，就无法量化中间数组搬运的真实代价。
- **本阶段核心问题与抽象思想**：构建全组第一把对照尺子——把“加列偏置”与“激活”刻意拆成两次独立的 GPU（Graphics Processing Unit，图形处理器）核函数启动，让中间加法结果整块落进显存数组 `work`，再由第二次启动整块读回。
- **本阶段完成后主线推进到哪里**：把 `work` 这一去一回的显存流量与两次启动的账算得一清二楚，下一版 [V1偏置激活融合](../版本V1-偏置激活融合/README.md) 就会把这笔中间搬运完整省掉。

> **交互仿真入口**：立即在浏览器打开本节专属光学亚克力交互实验室 [bias-relu-unfused-tutor.html](bias-relu-unfused-tutor.html)，单步观察两次启动、`i % n` 列广播与 `work[i]` 显存往返账本。

## 困境与核心思路

把两步运算想象成厨房里的两道菜序：先给食材拌料，再下锅翻炒。分离对照的做法是——第一位师傅（`bias` 核函数）把料拌好后，必须整盆装进一只公用中转盘（显存里的 `work` 数组，这是一次全局写）；接着再喊第二位师傅重新开火（`activation` 核函数），端起那只中转盘倒进自己锅里（一次全局读），炒好后装盘上桌（写 `Y`）。

- **类比落地**：第一位师傅对应 `lab::bias<<<blocks, 256>>>`（读 `X[i]` 与 `b[i % n]`，写 `work[i]`）；第二位师傅对应 `lab::activation<<<blocks, 256>>>`（读 `work[i]`，用 `kind=0` 计算 ReLU（Rectified Linear Unit，修正线性单元），写 `Y[i]`）。中转盘就是 `api.cu` 分配的 `work` 数组。
- **类比的边界**：这只中转盘让两步的中间产物清晰可见，是对照实验不可或缺的标尺；但也要注意，本仓库统一 API（Application Programming Interface，应用程序编程接口）在下一版融合实验里依然会预先分配 `work`，因此“分离版用盘、融合版不用盘”只体现在**显存访问流量**上，而不体现在当前接口的**峰值显存分配**上。

### 参数三要素

| 参数 | 物理含义 | 为什么选这个教学数字 | 真实大模型或显卡尺度映射 |
|---|---|---|---|
| `X=[-2,1,3]`、`b=[1,-3,0]` | 1 行 3 列的输入矩阵与长度为 `n=3` 的列偏置向量 | 仅 3 个数就能同时覆盖“加完仍为负（-1）”“正变负（-2）”“保持正（3）”三种分支，手算一眼看清 | 真实大模型前馈层隐藏维常见 `n=4096`～`14336`，本组基准用 `n=1024` |
| `rows=128, n=1024` | 基准矩阵共有 `size = 131,072` 个 FP32（32-bit Floating Point，单精度浮点数） | 单张矩阵恰好占 `512 KB`，既能让 60 个 SM（Streaming Multiprocessor，流式多处理器）并行满载，又能直观核算 1 MB 的 `work` 往返流量 | 真实批量训练或推理的中间激活矩阵常达几十到几百 MB |
| 块大小 `256`、`blocks = ceil(size/256)` | 每个线程块含 256 个 CUDA（Compute Unified Device Architecture，英伟达统一计算设备架构）线程，即 8 个 Warp（32-Thread Execution Group，线程束） | 256 是 32 的 8 倍，硬件调度规整；当 `size=3` 时只需 `1` 个块，`3` 个线程干活、其余 `253` 个线程由 `if (i < size)` 拦截 | `[128,1024]` 时 `blocks = 512`，正好铺满全卡多轮调度 |
| 闲置签名参数 `w, p, seed` | 统一接口中给 V4–V7 预留的权重、概率/系数与种子 | 保持 8 个版本函数指针签名完全一致，V0 内部从不读取它们 | 工业算子库通常按算子拆独立签名；此处为统一测试脚手架的教学折中 |

### 方法全景定位

| 对比维度 | V0 偏置激活分离（本版） | V1 偏置激活融合（下一版） |
|---|---|---|
| 数学定义 | 先加列偏置 `b[i % n]`，再做 ReLU（Rectified Linear Unit，修正线性单元） | 完全相同 |
| 核函数启动次数 | 2 次（`bias` 后 `activation`） | 1 次（`bias_activation`） |
| `work` 显存读写 | 写 `L` 个数 + 读 `L` 个数（理论 `8L` 字节） | 0 字节（完全不碰 `work`） |
| 主机 API（Application Programming Interface，应用程序编程接口）分配 `work` | 分配（`size` 个单精度数） | 仍分配（统一接口未裁剪） |

## 四问讲透原理

对行主序平铺后的全局线性下标 $i \in \{0, 1, \dots, L-1\}$（其中 $L = R \cdot n$），V0 的两阶段计算定义为：

$$\text{work}[i] = X[i] + b[i \bmod n], \qquad Y[i] = \max(\text{work}[i], 0)$$

### 公式四问拆解

1. **Q1 它是什么（零幽灵符号清单）**：$i$ 是当前线程负责的全局一维元素下标（由 `blockIdx.x * 256 + threadIdx.x` 计算）；$R$ 和 $n$ 分别是矩阵行数 `rows` 与列数 `n`；$i \bmod n$（代码写作 `i % n`）把一维下标折回当前所在列号；$X[i]$ 是原始输入元素；$b[i \bmod n]$ 是该列共享的偏置项；$\text{work}[i]$ 是第一次核函数写入全局显存的中间结果；$Y[i]$ 是第二次核函数输出的最终结果。
2. **Q2 为什么这么设计 & 反面推演**：必须严格遵守“先加偏置，再截断负数”的顺序，且第二次核函数必须从 `work` 而非 `X` 读取。**反面推演**：（a）若颠倒成先激活再加偏置，对 $X[0]=-2, b[0]=1$ 会算出 $\max(-2,0)+1=1$，而正确值是 $\max(-2+1,0)=0$，算子语义彻底改变；（b）若第二次启动误传 `X` 代替 `work`，列偏置会被整体绕过，演示输入输出变成 `[0, 1, 3]` 而非 `[0, 0, 3]`；（c）若去掉 `if (i < size)`，尾块越界线程会读坏内存甚至触发非法地址故障。
3. **Q3 解决什么具体硬件/数值故障**：利用默认流的顺序语义保证第二次核函数一定能看到 `work` 写完后的值，无需在中间插入昂贵的主机端全卡同步；同时通过把两步拆开落盘，建立起可供 V1 逐位核对误差与测算 `work` 流量节省的黄金基线。
4. **Q4 两组对比数值手算表 & 生活类比**：就像两排课桌共用同一套列号门牌（第 0、1、2 列），第 2 排第 0 座（总编号 `i=3`）拿 `3 % 3 = 0` 仍找第 0 列偏置 `b[0]`，绝不会去敲不存在的 `b[3]`。

| 对比场景 | 线性下标 $i$ | 列号 $i \bmod 3$ | $X[i]$ | $b[i \bmod 3]$ | `work[i]`（第一核写出） | `Y[i]`（第二核写出） |
|---|---|---|---|---|---|---|
| 场景 A：默认演示第 0 行 | $0$ | $0$ | $-2$ | $+1$ | $-1$ | $0$ |
| 场景 A：默认演示第 0 行 | $1$ | $1$ | $+1$ | $-3$ | $-2$ | $0$ |
| 场景 A：默认演示第 0 行 | $2$ | $2$ | $+3$ | $0$ | $+3$ | $+3$ |
| 场景 B：多行折返第 1 行 | $3$ | $0$（$3 \bmod 3$） | $+0.5$ | $+1$（复用 `b[0]`） | $+1.5$ | $+1.5$ |
| 场景 B：多行折返第 1 行 | $4$ | $1$（$4 \bmod 3$） | $+2.0$ | $-3$（复用 `b[1]`） | $-1.0$ | $0$ |

## 执行流与易混点

### 硬件执行周期

| 阶段 | 明确硬件/主机归属主体 | 操作的数据与具体用途 | 并发与生命周期边界 |
|---|---|---|---|
| 1. 准备与上传 | 主机端 `lab_fusion`（[api.cu](../../common/api.cu)） | 用 `Buffer<float>` 在显存独占分配 `X/W/B/Y/work`，将主机输入上传到设备 | 采用 RAII（Resource Acquisition Is Initialization，资源获取即初始化），离开调用自动释放 |
| 2. 第一核 `bias` | 每个合法线程（`i < size`，每块 256 线程即 8 个 Warp（32-Thread Execution Group，线程束）） | 读取全局显存 `X[i]` 与 `b[i % n]` 到私有寄存器，相加后写入全局显存 `work[i]` | 线程间零通信、无共享内存、无块屏障；越界线程直接跳过 |
| 3. 隐式流序交接 | GPU（Graphics Processing Unit，图形处理器）默认流调度器 | 等待 `bias` 网格全部线程块完成 `work` 写入后，再在各 SM（Streaming Multiprocessor，流式多处理器）上派发第二核 | `cudaGetLastError()` 仅检查主机提交参数是否合法，不等待计算完成 |
| 4. 第二核 `activation` | 每个合法线程（`i < size`，同网格规模） | 从全局显存重新读取 `work[i]` 到私有寄存器，执行 `fmaxf(v, 0.f)` 后写入最终输出 `Y[i]` | 独立写入各自 `Y[i]`，无数据竞争 |
| 5. 下载与校验 | 主机端测量与 Python 验证器 | 事件同步完成后将设备 `Y` 下载回主机，逐项对照 64 位浮点参考答案 | 默认流串行语义，不支持多线程并发复用 |

### 易混边界辨析

| 容易混淆的概念 | 正确区分与硬件事实 |
|---|---|
| `cudaGetLastError()` vs 同步等待 | 前者只问 CUDA（Compute Unified Device Architecture，英伟达统一计算设备架构）运行时“刚才那条启动命令有没有被拒”；真正等待算完的是事件同步与 `Y.download()` |
| 程序流量 `8L` 字节 vs 实测总线流量 | `8L` 是 `work` 一写一读的理论程序访问量；实际 HBM（High Bandwidth Memory，高带宽显存）物理流量还会受 L2 缓存命中率（尤其是频繁复用的 `b[i % n]` 与小规模 `work`）影响 |
| 签名里的 `w, p, seed` | 它们出现在 `fusion_0` 参数列表里只为统一函数指针表 `fusions[8]`，V0 内部完全不使用 |

## 交互演示导览

打开 [bias-relu-unfused-tutor.html](bias-relu-unfused-tutor.html) 可直接体验三个视图：

1. **原理与参数透视**：看清“两口锅 + 中转盘”的生活类比、参数三要素面板与两阶段公式拆解。
2. **交互仿真实验室**：支持“默认单行（n=3）”与“多行折返（2×3）”场景切换，单步播放 Kernel 1 写入 `work[i]`、默认流交接、Kernel 2 读回 `work[i]` 的完整路径，实时累计 HBM（High Bandwidth Memory，高带宽显存）往返字节数，点击任意元素槽位可查看对应线程号、列号 `i % n` 与寄存器数值。
3. **对比与避坑指南**：内嵌真实历史误差/耗时看板，并可切换“颠倒顺序（先激活后加偏置）”“第二核误读 X”等反面故障模拟。

## 实验因果归因

数据取自既有实测报告 [正确性记录](../../reports/2026-11-01-delivery-correctness.json) 与 [基准记录](../../reports/2026-11-01-delivery-benchmark.json)（设备：`NVIDIA GeForce RTX 5080 Laptop GPU`，`cc=120`，`60` 个 SM（Streaming Multiprocessor，流式多处理器）；基准形状 `[128, 1024]`，5 轮 × 10 次样本）：

| 实测指标 | 真实历史数值 | 科学因果归因与硬件机理解释 |
|---|---|---|
| 正确性校验（5 项案例） | 最大绝对误差 `2.3841858e-07` | FP32（32-bit Floating Point，单精度浮点数）尾数精度约 $2^{-23} \approx 1.19 \times 10^{-7}$；单次加法后取最大值的舍入误差与双精度参考相差约 2 个最小步长，且与融合版 V1 完全一致 |
| 基准中位耗时（5 轮中位数） | `0.030720 ms`（5 轮分别为 `0.030448 / 0.030720 / 0.024144 / 0.031328 / 0.030768 ms`） | 包含两次核函数启动间隙与 `1 MB` 的 `work` 读写流量；同时作为整套基准的靠前运行项，笔记本显卡处于较低初始频点/功耗爬坡状态，故耗时明显高于后续已升频的 V2（`0.008560 ms`），不能据此误判 ReLU（Rectified Linear Unit，修正线性单元）比高斯激活更慢 |
| 动态安全检查状态 | 未完成（初始化失败） | 原实验环境 WSL（Windows Subsystem for Linux，适用于 Linux 的 Windows 子系统运行环境）下 WDDM（Windows Display Driver Model，Windows 显示驱动模型）调试接口拒绝初始化，动态越界/竞争/屏障检查均未通过；不得由数值通过反推内存安全已验证 |

详细环境与边界说明见 [实验报告](../../reports/README.md)、[本轮报告](../../reports/2026-11-02-beginner-style.md) 与 [范围对照](../../SCOPE.md)。

## 源码导航索引

完整逐行注释保留在对应源码文件中，按实际调用链定位阅读：

| 源码文件 | 核心位置与函数 | 职责说明 |
|---|---|---|
| [api.cu](../../common/api.cu) | 第 317–349 行 `lab_fusion` → `fusions[0]` | 主机参数校验、独占分配 `X/W/B/Y/work`、事件计时与下载 |
| [kernel.cu](kernel.cu) | 第 13–25 行 `fusion_0` | 计算 `size`/`blocks`，依次提交 `lab::bias` 与 `lab::activation(..., 0)` |
| [fusion.cuh](../../common/fusion.cuh) | 第 14–42 行 `activate` / `bias` / `activation` | `kind == 0` 走 `fmaxf(v, 0.f)`；两核各自逐元素处理并由 `i < size` 护尾 |
| [原文对照.md](../../原文对照.md) 与 [SOURCE.json](../../SOURCE.json) | 对应 AIInfraGuide 第 5 章融合主题 | 标明本对实验属于仓库补充对照，不冒称 5.2 原文逐字代码 |

## 运行与下一步

先按 [构建说明](../../README.md#构建运行) 生成共享库，再从仓库根目录执行：

```bash
cd /home/alibaba/projects/mlsys-learning-lab
.venv/bin/python cuda_kernels/tests/demo.py --family fusion --version 0
.venv/bin/python cuda_kernels/tests/verify.py --group fusion
.venv/bin/python cuda_kernels/tests/benchmark.py --family fusion --version 0 --trials 5 --warmup 10 --iters 10
```

- **下一步**：既然 `work` 里的每个数只用一次就被扔掉，前往 [版本V1-偏置激活融合](../版本V1-偏置激活融合/README.md) 看如何用单核寄存器接力直接抹掉这趟往返。
- **延伸查阅**：[本组路线](../README.md) · [执行与内存](../../common/执行与内存.md) · [验证脚本](../../tests/verify.py) · [主机封装 lab.py](../../tests/lab.py)
