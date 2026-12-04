# V2偏置高斯激活分离

## 术语对照

| 缩写 | 英文全称 | 中文大白话含义 |
|---|---|---|
| GPU | Graphics Processing Unit | 图形处理器，靠成千上万个并行线程同时算账的显卡 |
| CUDA | Compute Unified Device Architecture | 英伟达统一计算设备架构，编写显卡核函数的平台 |
| SM | Streaming Multiprocessor | 流式多处理器，显卡里实际调度并运行线程块的计算核心 |
| Warp | 32-Thread Execution Group | 线程束，显卡硬件上 32 个同拍执行的线程组成的最小调度组 |
| HBM | High Bandwidth Memory | 高带宽显存，显卡上容量大但读写昂贵的全局大仓库 |
| FP32 | 32-bit Floating Point | 32 位单精度浮点数，每个数占 4 字节 |
| API | Application Programming Interface | 应用程序编程接口，本仓库指主机端 `api.cu` 的统一入口 |
| ReLU | Rectified Linear Unit | 修正线性单元，负数直接清零的激活函数 |
| GELU | Gaussian Error Linear Unit | 高斯误差线性单元，按正态分布平滑缩放输入的激活函数 |
| CDF | Cumulative Distribution Function | 累积分布函数，表示标准正态曲线下某点左侧的面积 |
| RAII | Resource Acquisition Is Initialization | 资源获取即初始化，对象离开作用域时自动归还显存 |
| WSL | Windows Subsystem for Linux | 适用于 Linux 的 Windows 子系统运行环境 |
| WDDM | Windows Display Driver Model | Windows 显示驱动模型 |

---

## 全局主线定位

- **课题总目标**：当激活函数从极简的比较取大换成计算更重的精确误差函数激活时，坚持“先立分离对照、再做单核融合”的单变量控制纪律，检验计算强度上升后融合的真实收益。
- **上阶段遗留卡点**：[V1偏置激活融合](../版本V1-偏置激活融合/README.md) 仅验证了 ReLU（Rectified Linear Unit，修正线性单元）下的融合。真实大模型前馈层更常用 GELU（Gaussian Error Linear Unit，高斯误差线性单元），它计算更复杂且允许负输出；若把“换激活函数”与“做融合”混在同一版里改动，误差来源与耗时变化都会彻底糊成一锅粥。
- **本阶段核心问题与抽象思想**：保持与 V0 完全相同的双核分离骨架（先 `bias` 写 `work`，再 `activation` 读 `work` 写 `Y`），只把第二核的分支编号 `kind` 从 `0` 切换为 `1`（采用精确 `erff` 定义，绝不混用 `tanh` 近似），为 V3 立下干净的新基准标尺。
- **本阶段完成后主线推进到哪里**：把精确高斯误差激活的数学配方、负半轴凹陷特性与两核 `work` 搬运账目全部钉死，下一版 [V3偏置高斯激活融合](../版本V3-偏置高斯激活融合/README.md) 即可只改融合结构、不改一个字的数学定义。

> **交互仿真入口**：在浏览器打开本节专属光学亚克力交互实验室 [bias-gelu-unfused-tutor.html](bias-gelu-unfused-tutor.html)，拖动输入滑块亲眼观察精确 `erff` 曲线的负半轴凹陷，并单步回放两核经 `work` 往返搬运的全过程。

## 困境与核心思路

把本版想象成烘焙工坊里的“换配方对照实验”：上一对烤的是原味吐司（负数直接切掉扔了），这一对要换精细法式配方（负数不切光，而是按正态概率平滑保留一点）。为了后续能公平评估“一口锅省不省事”，现在必须先把新配方逐字写死（用 `erff` 精确定义），仍然老老实实走两道工序：第一位师傅拌好料装进中转盘 `work`，第二位师傅端盘进烤箱烤完装盘 `Y`。

- **类比落地**：新配方对应 [fusion.cuh](../../common/fusion.cuh) 第 21 行的 `.5f * v * (1.f + erff(v * .7071067811865475f))`；常量 `.7071067811865475f` 是 $1/\sqrt{2}$ 的 FP32（32-bit Floating Point，单精度浮点数）近似；两道工序对应 `fusion_2` 里先后提交的 `lab::bias` 与 `lab::activation(..., 1)`。
- **类比的边界**：“换配方（V0→V2）”与“省中转盘（V2→V3）”是两个彼此独立的实验变量。本版只动配方、不动中转盘；任何跨对比较（拿 V0 和 V2 比耗时）都不能解释为融合收益，且统一主机 API（Application Programming Interface，应用程序编程接口）在 V2 与 V3 中都会分配 `work`。

### 参数三要素

| 参数 | 物理含义 | 为什么选这个教学数字 | 真实大模型或显卡尺度映射 |
|---|---|---|---|
| `X=[-2,1,3]`、`b=[1,-3,0]` | 1 行 3 列输入矩阵与 `n=3` 列偏置，加完得 `z=[-1,-2,3]` | `z=-1` 落入负半轴明显凹陷区（输出约 `-0.158655`），`z=-2` 趋近于 0 但仍为负（约 `-0.045500`），`z=3` 逼近直线 `y=z`（约 `2.995950`），三个数完整展现曲线三段性格 | 真实大模型前馈层每行常达 `n=4096`～`14336`，本组基准取 `[128, 1024]` |
| `0.7071067811865475f` | 数学常数 $1/\sqrt{2}$ 的单精度表示 | 将 `z / sqrt(2)` 化为一次乘法再喂给硬件 `erff`，避免昂贵的浮点除法与开方 | GPU（Graphics Processing Unit，图形处理器）特殊函数单元指令数高于简单比较，但仍是逐元素无通信计算 |
| 块大小 `256`、`kind=1` | 每块 256 个 CUDA（Compute Unified Device Architecture，英伟达统一计算设备架构）线程（8 个 Warp（32-Thread Execution Group，线程束））；`kind=1` 选中高斯分支 | 网格划分与 V0 完全一致，保证 V0→V2 只变公式、V2→V3 只变融合 | `[128, 1024]` 共启动 `512` 个线程块，总计 `131,072` 个有效线程 |
| 未用参数 `w, p, seed` | 统一接口为 V4–V7 预留的参数槽 | V2 不访问权重、概率或随机种子，签名保留只为复用 `fusions[8]` 表 | 生产代码中通常为每个算子提供独立签名 |

### 方法全景定位

| 对比维度 | V0（ReLU（Rectified Linear Unit，修正线性单元）分离） | V2（精确 GELU（Gaussian Error Linear Unit，高斯误差线性单元）分离，本版） | V3（精确 `erff` 融合，下一版） |
|---|---|---|---|
| 激活公式 | `fmaxf(v, 0.f)` | `0.5 * v * (1 + erff(v / sqrt(2)))` | 与 V2 逐字相同 |
| 负半轴行为 | 一律归零 | 平滑微负（最小值在 $z \approx -0.75$ 处约 $-0.17$） | 与 V2 相同 |
| 启动次数与 `work` 访问 | 2 次启动，写读 `work` | 2 次启动，写读 `work`（理论 `8L` 字节） | 1 次启动，零访问 `work` |
| 可直接比较对象 | 只与 V1 比较融合 | **只与 V3 比较融合** | 只与 V2 比较融合 |

## 四问讲透原理

记第一核写出的加偏置中间值为 $z_i = \text{work}[i] = X[i] + b[i \bmod n]$，则第二核按精确 GELU（Gaussian Error Linear Unit，高斯误差线性单元）计算输出：

$$\Phi(z) = \frac{1 + \operatorname{erf}\!\left(z / \sqrt{2}\right)}{2}, \qquad Y[i] = g(z_i) = z_i \cdot \Phi(z_i)$$

### 公式四问拆解

1. **Q1 它是什么（零幽灵符号清单）**：$z_i$ 是第 $i$ 个元素加完列偏置后的实数值（落在 `work[i]` 中）；$\operatorname{erf}(\cdot)$ 是高斯误差函数（源码调用单精度 `erff`）；$\Phi(z)$ 是标准正态分布的 CDF（Cumulative Distribution Function，累积分布函数），把任意实数平滑映射到 $(0, 1)$ 之间，相当于“软门控开关”；$g(z_i)$ 是最终激活输出 $Y[i]$。
2. **Q2 为什么这么设计 & 反面推演**：为什么要给输入乘上一个平滑开关 $\Phi(z)$，而且必须钉死精确 `erff` 配方？**反面推演**：（a）如果把 V2 的输出拿 V0 的眼光审视，看到 `-0.158655` 就误判为“负数没截断算错了”，那是混淆了两种激活函数的定义；（b）如果把 V3 偷偷换成常见的 `tanh` 近似公式（$0.5 z [1 + \tanh(\sqrt{2/\pi}(z + 0.044715 z^3))]$）而 V2 仍用 `erff`，两版之间就会出现 $10^{-4}$ 级别的配方偏差，成对融合验证立刻失效。
3. **Q3 解决什么具体硬件/数值故障**：一方面，平滑过渡避免了负数区域梯度突然断崖归零；另一方面，在源码里把 $\Phi(z)$ 写成当前线程内的连续表达式 `.5f * v * (1.f + erff(...))`，绝不额外在显存里开辟一张“$\Phi$ 中间表”，且精确对齐 64 位浮点参考验证脚本。
4. **Q4 两组对比数值手算表 & 生活类比**：就像带调光旋钮的柔和台灯——数值越正灯光越接近全亮（$\Phi \to 1$），数值略负时还会留一丝微弱余光（$z \cdot \Phi < 0$），直到很负才彻底暗淡归零（$\Phi \to 0$）。

| 对比场景 | 偏置后 $z_i$ | $z_i / \sqrt{2}$ | $\Phi(z_i)$ 近似值 | $Y[i] = z_i \Phi(z_i)$ 近似值 | 与 ReLU（Rectified Linear Unit，修正线性单元）对比 |
|---|---|---|---|---|---|
| 场景 A：默认演示第 0 列 | $-1.0$ | $-0.707107$ | $0.158655$ | $-0.158655$ | ReLU（Rectified Linear Unit，修正线性单元）为 `0`，本版保留负凹陷 |
| 场景 A：默认演示第 1 列 | $-2.0$ | $-1.414214$ | $0.022750$ | $-0.045500$ | 越负越贴近 `0` 但仍带负号 |
| 场景 A：默认演示第 2 列 | $+3.0$ | $+2.121320$ | $0.998650$ | $+2.995950$ | 几乎等于线性直通 `+3.0` |
| 场景 B：极值与零点边界 | $0.0$ | $0.0$ | $0.500000$ | $0.000000$ | 零点处严格为 `0` |
| 场景 B：极值与零点边界 | $-5.0$ | $-3.535534$ | $2.87 \times 10^{-7}$ | $-1.43 \times 10^{-6}$ | 深负区几乎完全关闭 |

## 执行流与易混点

### 硬件执行周期

| 阶段 | 明确硬件/主机归属主体 | 操作的数据与具体用途 | 并发与生命周期边界 |
|---|---|---|---|
| 1. 准备与上传 | 主机端 `lab_fusion`（[api.cu](../../common/api.cu)） | 独占分配 `X/W/B/Y/work` 并上传主机输入 | 采用 RAII（Resource Acquisition Is Initialization，资源获取即初始化），自动析构回收 |
| 2. 第一核 `bias` | 每个合法线程（`i < size`，每块 256 线程 = 8 个 Warp（32-Thread Execution Group，线程束）） | 从全局显存读 `X[i]` 与 `b[i % n]`，相加后写出到 `work[i]` | 无共享内存、无块屏障；与 V0 第一核完全同构 |
| 3. 隐式流序交接 | GPU（Graphics Processing Unit，图形处理器）默认流调度器 | 保证 `bias` 全部线程块写完 `work` 后，再调度第二核到各 SM（Streaming Multiprocessor，流式多处理器） | 不依赖主机同步，`cudaGetLastError()` 只查提交错误 |
| 4. 第二核 `activation(kind=1)` | 每个合法线程（`i < size`，同网格规模） | 从 HBM（High Bandwidth Memory，高带宽显存）重新读回 `work[i]`，调用 `erff` 精确算完激活后写出 `Y[i]` | $\Phi$ 留在线程私有寄存器中，不额外落盘 |
| 5. 同步与校验 | 主机事件采样器与验证程序 | 同步下载 `Y`，对照 64 位浮点精确 `erf` 参考值检查全数组 | 必须检查全数组而非仅看均值，防止列索引错位漏检 |

### 易混边界辨析

| 容易混淆的问题 | 真实源码与硬件事实 |
|---|---|
| “输出出现负数是不是算错了？” | 不是。GELU（Gaussian Error Linear Unit，高斯误差线性单元）在 $(-\infty, 0)$ 上严格小于 0，约在 $z \approx -0.75$ 处达到极小值约 $-0.17$ |
| “`erff` 是不是查小表近似？” | 不是。每个线程对各自读到的实际 `work[i]` 现场执行单精度数学库函数 `erff`，与 64 位参考误差在 $10^{-7}$ 量级 |
| “为什么 V2 耗时 `0.008560 ms` 反而比 V0 的 `0.030720 ms` 快？” | 因为 V0 是基准序列首项，笔记本显卡尚处低频爬坡态；V2 运行时显卡已升频稳定。绝不能据此得出“算误差函数比比大小还快”的荒谬结论 |

## 交互演示导览

打开 [bias-gelu-unfused-tutor.html](bias-gelu-unfused-tutor.html) 可交互式体验：

1. **原理与参数透视**：直观对照 ReLU（Rectified Linear Unit，修正线性单元）硬拐点与精确 `erff` 平滑曲线，拆解 `0.70710678f` 的来源与参数三要素。
2. **交互仿真实验室**：内置**交互式精确 `erff` 曲线绘图仪**（拖动任意 $z$ 滑块实时标出 $\Phi(z)$、凹陷负输出与 ReLU（Rectified Linear Unit，修正线性单元）差值），下方同步单步演示两核读写 `work[i]` 的 HBM（High Bandwidth Memory，高带宽显存）流量计与线程归属旁白。
3. **对比与避坑指南**：展示 V2 实测 5 轮数据，并可模拟“误混入 `tanh` 近似导致配方漂移”与“把负输出误判为错”的避坑诊断。

## 实验因果归因

数据取自既有实测报告 [正确性记录](../../reports/2026-11-01-delivery-correctness.json) 与 [基准记录](../../reports/2026-11-01-delivery-benchmark.json)（设备：`NVIDIA GeForce RTX 5080 Laptop GPU`，`cc=120`，`60` 个 SM（Streaming Multiprocessor，流式多处理器）；基准形状 `[128, 1024]`，5 轮 × 10 次样本）：

| 实测指标 | 真实历史数值 | 科学因果归因与硬件机理解释 |
|---|---|---|
| 正确性校验（5 项案例） | 最大绝对误差 `4.0731895e-07` | 相比 V0 的单次加法，本版叠加了乘 $1/\sqrt{2}$、`erff` 特殊函数评估与乘 $0.5 z$ 的 FP32（32-bit Floating Point，单精度浮点数）舍入，误差略升至约 $4.07 \times 10^{-7}$，且与融合版 V3 完全一致 |
| 基准中位耗时（5 轮中位数） | `0.008560 ms`（5 轮分别为 `0.008448 / 0.008560 / 0.008480 / 0.008848 / 0.015344 ms`） | 前 4 轮稳定在 `~0.0085 ms`，主要花在两次核函数启动与 `1 MB` 的 `work` 显存往返上；第 5 轮跃升至 `0.015344 ms` 再次印证笔记本显卡动态功耗/频点波动 |
| 动态安全检查状态 | 未完成（初始化失败） | 原实验环境 WSL（Windows Subsystem for Linux，适用于 Linux 的 Windows 子系统运行环境）下 WDDM（Windows Display Driver Model，Windows 显示驱动模型）调试接口初始化失败，动态越界/竞争/屏障检查均未通过 |

完整边界与日志见 [实验报告](../../reports/README.md)、[本轮报告](../../reports/2026-11-02-beginner-style.md) 与 [范围对照](../../SCOPE.md)。

## 源码导航索引

| 源码文件 | 核心位置与函数 | 职责说明 |
|---|---|---|
| [api.cu](../../common/api.cu) | 第 317–349 行 `lab_fusion` → `fusions[2]` | 统一主机校验、显存分配（含 `work`）、计时与下载 |
| [kernel.cu](kernel.cu) | 第 13–25 行 `fusion_2` | 先提交 `lab::bias` 写 `work`，再提交 `lab::activation(..., 1)` 写 `Y` |
| [fusion.cuh](../../common/fusion.cuh) | 第 14–42 行 `activate` / `bias` / `activation` | `kind != 0` 分支执行 `.5f * v * (1.f + erff(v * .7071067811865475f))` |
| [原文对照.md](../../原文对照.md) 与 [SOURCE.json](../../SOURCE.json) | 对应 AIInfraGuide 第 5 章融合主题 | 标明本对为仓库补充的成对实验对照 |

## 运行与下一步

先按 [构建说明](../../README.md#构建运行) 生成共享库，再从仓库根目录执行：

```bash
cd /home/alibaba/projects/mlsys-learning-lab
.venv/bin/python cuda_kernels/tests/demo.py --family fusion --version 2
.venv/bin/python cuda_kernels/tests/verify.py --group fusion
.venv/bin/python cuda_kernels/tests/benchmark.py --family fusion --version 2 --trials 5 --warmup 10 --iters 10
```

- **上一版**：[版本V1-偏置激活融合](../版本V1-偏置激活融合/README.md)。
- **下一步**：既然新配方已经一字不差地钉死，前往 [版本V3-偏置高斯激活融合](../版本V3-偏置高斯激活融合/README.md) 看单核直算精确高斯激活时，计算与显存流量的天平如何变化。
- **延伸查阅**：[本组路线](../README.md) · [执行与内存](../../common/执行与内存.md) · [验证脚本](../../tests/verify.py) · [主机封装 lab.py](../../tests/lab.py)
