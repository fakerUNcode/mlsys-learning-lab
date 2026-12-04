# V6缩放归一化分离

## 术语对照

| 缩写 | 英文全称 | 中文大白话含义 |
|---|---|---|
| GPU | Graphics Processing Unit | 图形处理器，靠成千上万个并行线程同时算账的显卡 |
| CUDA | Compute Unified Device Architecture | 英伟达统一计算设备架构，编写显卡核函数的平台 |
| SM | Streaming Multiprocessor | 流式多处理器，显卡里实际调度和运行线程块的计算核心 |
| Warp | 32-Thread Execution Group | 线程束，显卡硬件上 32 个同拍执行的线程组成的最小调度组 |
| HBM | High Bandwidth Memory | 高带宽显存，显卡上容量大但读写昂贵的全局大仓库 |
| FP32 | 32-bit Floating Point | 32 位单精度浮点数，每个数占 4 字节 |
| API | Application Programming Interface | 应用程序编程接口，本仓库指主机端 `api.cu` 的统一入口 |
| Softmax | Normalized Exponential Function | 归一化指数函数，把一排实数转成和为 1 的正概率分布 |
| FMA | Fused Multiply-Add | 融合乘加，硬件把乘法与加减合为一步只舍入一次的指令 |
| IEEE-754 | IEEE Standard for Floating-Point Arithmetic | 国际电气电子工程师学会浮点数运算与舍入标准 |
| RAII | Resource Acquisition Is Initialization | 资源获取即初始化，对象离开作用域时自动释放显存 |
| WSL | Windows Subsystem for Linux | 适用于 Linux 的 Windows 子系统运行环境 |
| WDDM | Windows Display Driver Model | Windows 显示驱动模型 |

---

## 全局主线定位

- **课题总目标**：掌握注意力分数处理前奏（“输入缩放 → 稳定概率归一化”）的数学位置与分离落盘代价，为下一版“片上三遍即时缩放融合”建立精确的对照标尺。
- **上阶段遗留卡点**：[V5层归一化丢弃融合](../版本V5-层归一化丢弃融合/README.md) 处理的是“规约在前、逐元素在后”（尾声融合）；而注意力机制里恰恰相反——先对所有分数乘一个缩放系数（如 $1/\sqrt{d_k}$），再做按行三遍扫描的 Softmax（Normalized Exponential Function，归一化指数函数）。前置乘法非常轻，却要多落一整块中间矩阵 `work`，是否值得融合必须先立分离标尺。
- **本阶段核心问题与抽象思想**：用两次独立核函数启动建立严格基线——第 1 核 `lab::scale_input` 按元素把 `X[i] * p` 写进全局显存 `work[i]`（完成 FP32（32-bit Floating Point，单精度浮点数）单次舍入落盘）；第 2 核 `lab::safe_softmax<2>` 以 `scale = 1.f` 从 `work` 读取已缩放分数，做三遍稳定归一化并写出 `Y`。
- **本阶段完成后主线推进到哪里**：明确了缩放必须发生在最大值统计之前、参数 `p` 可取零或负值，并定格了 `work` 的舍入边界；下一版 [V7缩放归一化融合](../版本V7-缩放归一化融合/README.md) 将彻底撤掉 `scale_input` 与 `work` 往返，直面“三遍重算与统一舍入”的硬核细节。

> **交互仿真入口**：在浏览器打开本节专属光学亚克力交互实验室 [scale-softmax-unfused-tutor.html](scale-softmax-unfused-tutor.html)，自由调节缩放系数 `p`（支持正数、0 与负数翻转偏好），单步查看 `scale_input` 写 `work` 与 `safe_softmax<2>` 三遍读取全过程。

## 困境与核心思路

把这两步想象成录音棚调音：先统一拧动音量旋钮，把调好音量的音频**完整录制成一盘新中转磁带（`work`）**；接着再放着这盘中转磁带，分三遍听（第一遍找最响峰值、第二遍累算总响度、第三遍按比例输出各声道权重 `Y`）。

- **类比落地**：调音量并录中转磁带对应 [fusion.cuh](../../common/fusion.cuh) 第 135 行的 `scale_input<<<blocks, 256>>>`（写 `work[i] = x[i] * p`）；按中转磁带分三遍分配比例对应 [softmax.cuh](../../common/softmax.cuh) 的 `safe_softmax<2><<<rows, 256>>>(work, y, rows, n, 1.f)`——注意这里传入的缩放参数是 `1.f`，因为磁带里的音量已经拧过了，不能再乘一遍。
- **类比的边界**：本算子是“先调输入音量、再分配比例”（即 $\operatorname{softmax}(X \cdot p)$），绝不是“先分配比例、再把整组概率乘 $p$”（$\operatorname{softmax}(X) \cdot p$）。后者会把整行概率和破坏成 $p$ 而不再是 $1$。此外，统一主机 API（Application Programming Interface，应用程序编程接口）在 V6 与 V7 中都会预先分配 `work`。

### 参数三要素

| 参数 | 物理含义 | 为什么选这个教学数字 | 真实大模型或显卡尺度映射 |
|---|---|---|---|
| 手算极简向量 `X=[0, 2]`、`p = 0.5 / 0 / -1` | 1 行 2 列原始分数与任意有限缩放系数 `p` | 仅 2 个数就能一眼看透三个关键特性：`p=0.5` 让分布更平滑、`p=0` 压成严格均匀 `[0.5, 0.5]`、`p=-1` 反转大小偏好（原来大的 `2` 变 `-2` 反而概率小） | 注意力机制中常见 `p = 1/sqrt(64) = 0.125` 或温度倒数 `1/T`，本组基准形状 `[128, 1024]` |
| 默认演示 `X=[-2, 1, 3]`、`p=0.25` | 1 行 3 列原始分数，缩放后 `work=[-0.5, 0.25, 0.75]` | 与全组 `demo.py` 共享同一输入数组，方便对比 4 对不同算子的输出语义 | 注意力矩阵每行长度等于上下文序列长度 `T`（常见 `1024`～`131072`） |
| 两种不同网格：`<<<blocks, 256>>>` 与 `<<<rows, 256>>>` | 第 1 核按总元素数分块，第 2 核按行数分块（每块 256 线程 = 8 个 Warp（32-Thread Execution Group，线程束）） | `scale_input` 纯逐元素无通信，`safe_softmax<2>` 必须全行协作规约最大值与指数和 | `[128, 1024]` 下第 1 核 `512` 块、第 2 核 `128` 块 |
| 闲置参数 `w, b, seed` | 统一接口传入但本对完全不读的参数 | 提醒读者：参数 `p` 在本对已从丢弃概率切换为**任意有限缩放系数**，主机 `api.cu` 仅校验 `std::isfinite(p)` | 生产注意力算子中只接收 `scale` 标量，不带 `w/b/seed` |

### 方法全景定位

| 对比维度 | V6 缩放归一化分离（本版） | V7 缩放归一化融合（下一版） |
|---|---|---|
| 核函数启动与网格 | 2 次：`scale_input<<<blocks, 256>>>` 后 `safe_softmax<2><<<rows, 256>>>(..., 1.f)` | 1 次：`safe_softmax<2><<<rows, 256>>>(x, y, rows, n, p)` |
| 每个元素乘 `p` 的次数 | 1 次（结果按单精度舍入后存入 `work`） | 3 次（三遍读取 `X` 时各用 `__fmul_rn(x, p)` 即时重算） |
| `work` 显存读写流量 | 写 1 遍 `work` + `safe_softmax<2>` 读 3 遍 `work` | `0` 字节（改为直接读 3 遍 `X`，零 `work` 写读） |
| 主机 API（Application Programming Interface，应用程序编程接口）分配 `work` | 分配 | 仍分配（统一接口未裁剪） |

## 四问讲透原理

对第 $r$ 行（行偏移 $\text{off} = r \cdot n$）的每个列 $j \in \{0, \dots, n-1\}$，V6 先将单精度缩放结果落盘至 `work`，再按三遍稳定 Softmax（Normalized Exponential Function，归一化指数函数）计算概率：

$$\text{work}[\text{off}+j] = \operatorname{rn}\bigl(X[\text{off}+j] \cdot p\bigr), \qquad m_r = \max_{0 \le j < n} \text{work}[\text{off}+j]$$

$$d_r = \sum_{j=0}^{n-1} \exp\bigl(\text{work}[\text{off}+j] - m_r\bigr), \qquad Y[\text{off}+j] = \frac{\exp\bigl(\text{work}[\text{off}+j] - m_r\bigr)}{d_r}$$

### 公式四问拆解

1. **Q1 它是什么（零幽灵符号清单）**：$X[\text{off}+j]$ 是原始未缩放输入分数；$p \in \mathbb{R}$ 是任意有限缩放系数（允许 $0$ 或负数）；$\operatorname{rn}(\cdot)$ 表示按 IEEE-754（IEEE Standard for Floating-Point Arithmetic，国际电气电子工程师学会浮点数运算与舍入标准）向最近偶数舍入为 FP32（32-bit Floating Point，单精度浮点数）后存入 `work`；$m_r$ 是缩放后该行的最大值；$d_r$ 是减去 $m_r$ 后的相对指数和分母；$Y[\text{off}+j]$ 是最终输出的概率权重（整行之和严格为 $1$）。
2. **Q2 为什么这么设计 & 反面推演**：（a）为何必须先乘 $p$ 再求最大值 $m_r$？**反面推演**：若先对原输入 $X=[0, 2]$ 求最大值 $2$、再去减 $p=-1$ 缩放后的 $[0, -2]$，参考基准彻底选错；若先做归一化再整体乘 $p=0.5$，整行和变成 $0.5$ 破坏概率公理；（b）为何 `safe_softmax<2>` 必须传入 `scale = 1.f`？若误传 `p`，就会变成 $X \cdot p^2$ 二次缩放；（c）为何不能对 V6/V7 沿用 V4/V5 的 $p \in [0, 1)$ 检查？否则会错误拒绝合法的 $p=0$、$p=-1$ 或 $p=2$。
3. **Q3 解决什么具体硬件/数值故障**：减去缩放后的行最大值 $m_r$ 保证了指数自变量 $\text{work}[\text{off}+j] - m_r \le 0$，防止大分数直接取 $\exp$ 发生单精度上溢成 `Inf`；同时 `work` 充当了天然的单精度舍入定格点，为 V7 解释为何必须显式调用 `__fmul_rn` 防止编译器乱融 FMA（Fused Multiply-Add，融合乘加）埋下关键伏笔。
4. **Q4 两组对比数值手算表 & 生活类比**：就像比赛评分先乘“难度权重系数 $p$”再算胜率——系数为正拉开差距，系数为 $0$ 全员平手，系数为负变成“分越低越赢”（如高尔夫计分）。

| 场景（输入 `X = [0, 2]`） | 缩放系数 $p$ | `work = X * p` | 行最大值 $m_r$ | 相对指数 $\exp(\text{work}-m_r)$ | 最终输出 `Y`（行和 = 1） |
|---|---|---|---|---|---|
| 场景 A：正缩放平滑 | $+0.5$ | `[0, 1]` | $1$ | `[0.367879, 1.000000]` | `[0.268941, 0.731059]` |
| 场景 B：零缩放退化 | $0.0$ | `[0, 0]` | $0$ | `[1.000000, 1.000000]` | `[0.500000, 0.500000]` |
| 场景 C：负缩放反转 | $-1.0$ | `[0, -2]` | $0$（第 0 列变最大！） | `[1.000000, 0.135335]` | `[0.880797, 0.119203]` |

## 执行流与易混点

### 硬件执行周期

| 阶段 | 明确硬件/主机归属主体 | 操作的数据与具体用途 | 并发与生命周期边界 |
|---|---|---|---|
| 1. 校验与分配 | 主机端 `lab_fusion`（[api.cu](../../common/api.cu)） | 校验 `std::isfinite(p)`（不限制在 `[0,1)`），分配 `X/W/B/Y/work` 并上传 | 遵循 RAII（Resource Acquisition Is Initialization，资源获取即初始化）自动释放 |
| 2. 第 1 核 `scale_input` | 按元素分块的 `blocks` 个线程块（每块 256 个 CUDA（Compute Unified Device Architecture，英伟达统一计算设备架构）线程） | 每个合法线程读 `X[i]`，算单精度乘 `x[i] * p` 并写入全局显存 `work[i]` | 无共享内存、无跨线程通信；默认流确保写完再进第 2 核 |
| 3. 第 2 核 Pass 1（求最大值） | `safe_softmax<2>` 第 `row` 块 256 线程（8 个 Warp（32-Thread Execution Group，线程束）） | 跨步读 `work[off + j]`（以 `scale=1.f` 过 `scaled`），经 `block_reduce<true>` 规约广播行最大值 `m` | 无列线程以 `-INFINITY` 参与块规约，严禁提前返回 |
| 4. 第 2 核 Pass 2（求分母） | 同一线程块 256 线程 | 第二遍读 `work[off + j]`，累计 `expf(v - m)`，经 `block_reduce` 广播共同分母 `d` | `safe_softmax<2>` 不缓存整行指数，共享数组 `scratch[256]` 仅存统计量 |
| 5. 第 2 核 Pass 3（写概率） | 同一线程块 256 线程 | 第三遍读 `work[off + j]`，计算 `expf(v - m) / d` 并写出到最终数组 `Y[off + j]` | 全部 SM（Streaming Multiprocessor，流式多处理器）执行完后主机同步下载 |

### 易混边界辨析

| 容易混淆的问题 | 真实源码与硬件答案 |
|---|---|
| “`safe_softmax<2>` 是在线单遍归一化还是三遍稳定归一化？” | 是三遍稳定归一化（两级线程束交换规约，不缓存整行指数），见 [softmax.cuh](../../common/softmax.cuh) 第 88–175 行 |
| “分离版总共读写了多少遍全局显存？” | `scale_input` 读 `X` 1 遍、写 `work` 1 遍；`safe_softmax<2>` 读 `work` 3 遍、写 `Y` 1 遍——共 6 遍矩阵级访问（其中写 `work` 1 遍是 V7 彻底省掉的额外写，且 `X` 无需经过 `work` 即可直接读 3 遍） |
| “`p` 只要有限就绝不会溢出吗？” | 不是！若 `X` 与 `p` 极大导致 `x * p` 本身超出单精度范围，依然会溢出；本实验约定缩放中间值在 FP32（32-bit Floating Point，单精度浮点数）可表示范围内 |

## 交互演示导览

打开 [scale-softmax-unfused-tutor.html](scale-softmax-unfused-tutor.html) 可交互式体验：

1. **原理与参数透视**：对比“先缩放再归一化”与“先归一化再缩放”的本质差别，展示 `p` 取正、零、负时的分布变化与参数三要素。
2. **交互仿真实验室**：支持一键切换 `p = +0.5 / +0.25 / 0 / -1.0` 或拖动滑块，单步播放 Kernel 1（`scale_input` 写入 `work`）、默认流交接与 Kernel 2（`safe_softmax<2>` 三遍读取 `work` 求 `m`、求 `d`、写 `Y`），实时展示每遍 HBM（High Bandwidth Memory，高带宽显存）流量统计与整行概率和校验。
3. **对比与避坑指南**：展示 V6 实测 5 轮数据，并可点击模拟“先归一化再乘 p（行和坏掉）”“用未缩放最大值减负缩放值”等典型陷阱。

## 实验因果归因

数据取自既有实测报告 [正确性记录](../../reports/2026-11-01-delivery-correctness.json) 与 [基准记录](../../reports/2026-11-01-delivery-benchmark.json)（设备：`NVIDIA GeForce RTX 5080 Laptop GPU`，`cc=120`，`60` 个 SM（Streaming Multiprocessor，流式多处理器）；基准形状 `[128, 1024]`，5 轮 × 10 次样本）：

| 实测指标 | 真实历史数值 | 科学因果归因与硬件机理解释 |
|---|---|---|
| 正确性校验（5 项案例） | 最大绝对误差 `3.5077555e-08` | 概率输出值域落在 `[0, 1]` 之间，绝对量级小且 `work` 提前定格了单精度缩放结果，与 64 位浮点参考的最大绝对误差仅约 $3.51 \times 10^{-8}$，且与融合版 V7 逐位一致 |
| 基准中位耗时（5 轮中位数） | `0.009120 ms`（5 轮分别为 `0.009200 / 0.009088 / 0.011328 / 0.008464 / 0.009120 ms`） | 两核启动间隙 + `scale_input` 额外读 `X` 写 `work` 共 `1 MB` 流量，使整体耗时停留在 `~0.0091 ms`；其中 5 轮结果集中在 `0.0085`～`0.0113 ms` |
| 动态安全检查状态 | 未完成（初始化失败） | 原实验环境 WSL（Windows Subsystem for Linux，适用于 Linux 的 Windows 子系统运行环境）下 WDDM（Windows Display Driver Model，Windows 显示驱动模型）调试接口初始化失败，动态越界/竞争/屏障检查均未通过 |

完整边界与日志见 [实验报告](../../reports/README.md)、[本轮报告](../../reports/2026-11-02-beginner-style.md) 与 [范围对照](../../SCOPE.md)。

## 源码导航索引

| 源码文件 | 核心位置与函数 | 职责说明 |
|---|---|---|
| [api.cu](../../common/api.cu) | 第 317–349 行 `lab_fusion` → `fusions[6]` | 校验 `std::isfinite(p)`（允许 0 与负值），分配 `X/W/B/Y/work` 并计时 |
| [kernel.cu](kernel.cu) | 第 13–25 行 `fusion_6` | 先提交 `lab::scale_input<<<blocks, 256>>>` 写 `work`，再提交 `lab::safe_softmax<2><<<rows, 256>>>(work, y, rows, n, 1.f)` |
| [fusion.cuh](../../common/fusion.cuh) | 第 135–142 行 `scale_input` | 逐元素计算 `y[i] = x[i] * scale` 并按单精度落盘 |
| [softmax.cuh](../../common/softmax.cuh) | 第 15–18 行 `scaled`、第 88–175 行 `safe_softmax<2>` | 三遍扫描 + 两级线程束规约（`block_reduce`）完成稳定归一化 |
| [原文对照.md](../../原文对照.md) 与 [SOURCE.json](../../SOURCE.json) | 对应 AIInfraGuide 第 5 章归一化与融合主题 | 标明本仓库成对补充对照范围 |

## 运行与下一步

先按 [构建说明](../../README.md#构建运行) 生成共享库，再从仓库根目录执行：

```bash
cd /home/alibaba/projects/mlsys-learning-lab
.venv/bin/python cuda_kernels/tests/demo.py --family fusion --version 6
.venv/bin/python cuda_kernels/tests/verify.py --group fusion
.venv/bin/python cuda_kernels/tests/benchmark.py --family fusion --version 6 --trials 5 --warmup 10 --iters 10
```

- **上一版**：[版本V5-层归一化丢弃融合](../版本V5-层归一化丢弃融合/README.md)。
- **下一步**：只为乘一次系数 `p` 就专门录一盘 `512 KB` 的中转磁带 `work` 实在太奢侈。前往全组收官之作 [版本V7-缩放归一化融合](../版本V7-缩放归一化融合/README.md)，看如何用三遍即时 `__fmul_rn` 重算省掉整块 `work` 搬运，同时守住单精度舍入一致与整行概率和 `4e-6` 的底线！
- **延伸查阅**：[本组路线](../README.md) · [执行与内存](../../common/执行与内存.md) · [规约原语](../../common/规约原语.md) · [验证脚本](../../tests/verify.py)
