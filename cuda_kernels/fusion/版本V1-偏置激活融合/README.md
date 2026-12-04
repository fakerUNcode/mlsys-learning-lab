# V1偏置激活融合

## 术语对照

| 缩写 | 英文全称 | 中文大白话含义 |
|---|---|---|
| GPU | Graphics Processing Unit | 图形处理器，靠成千上万个并行线程同时计算的显卡 |
| CUDA | Compute Unified Device Architecture | 英伟达统一计算设备架构，编写显卡核函数的平台 |
| SM | Streaming Multiprocessor | 流式多处理器，显卡中调度和运行线程块的核心硬件 |
| Warp | 32-Thread Execution Group | 线程束，32 个同拍执行的线程组成的最小硬件调度单位 |
| HBM | High Bandwidth Memory | 高带宽显存，显卡上容量大但读写昂贵的全局大仓库 |
| FP32 | 32-bit Floating Point | 32 位单精度浮点数，每个数占 4 字节 |
| API | Application Programming Interface | 应用程序编程接口，本仓库指 `api.cu` 里的统一主机入口 |
| ReLU | Rectified Linear Unit | 修正线性单元，负数截为 0、非负数保持原值的激活函数 |
| RAII | Resource Acquisition Is Initialization | 资源获取即初始化，离开作用域时自动归还显存 |
| WSL | Windows Subsystem for Linux | 适用于 Linux 的 Windows 子系统运行环境 |
| WDDM | Windows Display Driver Model | Windows 显示驱动模型 |

---

## 全局主线定位

- **课题总目标**：掌握算子融合的核心机制——把相邻逐元素步骤拼进同一次 GPU（Graphics Processing Unit，图形处理器）核函数启动，让只消费一次的中间值留在线程私有寄存器里直接接力。
- **上阶段遗留卡点**：在 [V0偏置激活分离](../版本V0-偏置激活分离/README.md) 中，加偏置生成的 `work` 数组共有 `131,072` 个数（基准形状 `[128,1024]`），每个数只被后续激活读一次，却白白耗费 `1 MB` 的全局显存往返流量与一次额外的核函数启动。
- **本阶段核心问题与抽象思想**：使用单核函数 `lab::bias_activation(..., 0)`，让每个线程在读入 `X[i]` 与 `b[i % n]` 后，在寄存器里当场算完加法并立即接入 ReLU（Rectified Linear Unit，修正线性单元），直接把最终结果写进 `Y[i]`，全程零访问 `work`。
- **本阶段完成后主线推进到哪里**：拿下纯逐元素算子融合的最小闭环；下一对 [V2偏置高斯激活分离](../版本V2-偏置高斯激活分离/README.md) 将把激活函数换成计算更重的精确高斯激活，检验不同计算强度下的融合规律。

> **交互仿真入口**：在浏览器打开本节专属光学亚克力交互实验室 [bias-relu-fused-tutor.html](bias-relu-fused-tutor.html)，与 V0 并排对照，亲眼看中间值如何在单个线程寄存器里完成零落盘接力。

## 困境与核心思路

厨房类比接着讲：V0 里两位师傅各开一口锅，中间必须用一只中转大盘（`work`）倒腾一遍；V1 改成**一位师傅一口锅干到底**——下料（读 `X[i]` 与 `b[i % n]`）、拌匀（在寄存器里完成加法）、翻炒定型（立即执行激活函数）、直接装盘上桌（写 `Y[i]`）。

- **类比落地**：这位一口锅的师傅就是 [fusion.cuh](../../common/fusion.cuh) 里的 `bias_activation` 核函数；“拌好的料不装中转盘”对应代码表达式 `activate(x[i] + b[i % n], 0)` 中的临时求值结果 `v`，它仅短暂存活在单个 CUDA（Compute Unified Device Architecture，英伟达统一计算设备架构）线程的私有寄存器里，从不写回 HBM（High Bandwidth Memory，高带宽显存）。
- **类比的边界**：厨房角落里那只公用中转盘（由 `api.cu` 分配的 `work`）依然摆在原地，因为统一主机 API（Application Programming Interface，应用程序编程接口）为了 8 个版本签名兼容没有删掉 `work` 的分配语句；因此本版减少的是**显存读写流量与一次核函数启动**，不是当前接口的**峰值显存分配**。

### 参数三要素

| 参数 | 物理含义 | 为什么选这个教学数字 | 真实大模型或显卡尺度映射 |
|---|---|---|---|
| `X=[-2,1,3]`、`b=[1,-3,0]` | 1 行 3 列输入矩阵与长度为 `n=3` 的列偏置 | 与 V0 逐字相同，保证演示输出 `[0, 0, 3]` 逐项对齐，直观证明融合不改数学 | 真实神经网络偏置维常见 `n=4096`～`14336`，本组基准用 `n=1024` |
| `rows=128, n=1024` | `size = 131,072` 个 FP32（32-bit Floating Point，单精度浮点数） | 与 V0 同基准形状，V1 恰好省去 `work` 的 `512 KB` 写 + `512 KB` 读 = `1 MB` 显存流量 | 生产训练中单个隐藏层融合常可省去数十 MB 中间激活落盘 |
| 块大小 `256`、`kind=0` | 每块 256 线程（8 个 Warp（32-Thread Execution Group，线程束））；`kind=0` 选择修正线性分支 | 与 V0 保持完全相同的网格划分与激活分支编号，控制单一变量“是否融合” | 真实编译框架（如 TorchInductor）常按逐元素模板自动融合整串点算子 |
| 未用参数 `w, work, p, seed` | 统一接口传入但本核函数完全忽略的指针与标量 | 维持 `fusions[8]` 统一调用约定，显式提醒“签名存在 ≠ 实际访问” | 生产代码中会彻底移除 `work` 缓冲以同步节省显存容量 |

### 方法全景定位

| 对比维度 | 分离对照 V0 | 融合实验 V1（本版） | 变化原因 |
|---|---|---|---|
| 数学顺序 | 先加 `b[i % n]` 后做 ReLU（Rectified Linear Unit，修正线性单元） | 完全一致 | 融合绝不能改变算子数学语义 |
| 核函数启动次数 | 2 次 | 1 次 | `bias` 与 `activation` 合并进 `bias_activation` |
| `work` 显存访问 | 写 `L` 项 + 读 `L` 项（`8L` 字节） | `0` 字节 | 中间值驻留单线程私有寄存器 |
| 主机 API（Application Programming Interface，应用程序编程接口）分配 `work` | 分配 | 仍分配 | 统一主机桥 `api.cu` 尚未按版本裁剪 |
| 实测最大绝对误差 | `2.3841858e-07` | `2.3841858e-07` | 两版逐位执行完全相同的单精度算术 |

## 四问讲透原理

对任意全局线性下标 $i \in \{0, 1, \dots, L-1\}$，单个线程在私有寄存器中连续完成两步计算：

$$v_i = X[i] + b[i \bmod n] \quad \xrightarrow{\text{寄存器直通}} \quad Y[i] = \max(v_i, 0)$$

### 公式四问拆解

1. **Q1 它是什么（零幽灵符号清单）**：$i$ 是单线程对应的全局一维元素下标；$n$ 是矩阵列数；$X[i]$ 是来自显存的输入标量；$b[i \bmod n]$ 是按列广播的偏置值；$v_i$ 是仅存活在当前线程寄存器里的中间标量（不再落盘到 `work[i]`）；$Y[i]$ 是写回显存的最终输出。
2. **Q2 为什么这么设计 & 反面推演**：为什么这两个算子能无痛合并？因为每个元素 $i$ 的加法与激活都**只依赖自己这一条数据线**，不需要偷看相邻线程的算术结果（无跨线程依赖）。**反面推演**：（a）若误把代码写成 `activate(x[i], 0) + b[i % n]`，对 $X[0]=-2, b[0]=1$ 会得到 $0 + 1 = 1$ 而非 $0$，融合直接算错；（b）若把 `b[i % n]` 误写成按行索引 `b[row]`，单行测试或全常数偏置测试会侥幸蒙混过关，直到多行多列不同偏置时才暴露错位。
3. **Q3 解决什么具体硬件/数值故障**：解决小算子连串执行时的 **内存墙瓶颈**——对 ReLU（Rectified Linear Unit，修正线性单元）这类极轻量计算，把中间结果写进 HBM（High Bandwidth Memory，高带宽显存）再读回，耗费的时间远超算一次加法和比较大小本身；寄存器传递延迟仅几个时钟周期，彻底消除这趟无效搬运与第二次启动调度开销。
4. **Q4 两组对比数值手算表 & 生活类比**：就像收银员扫码加完包装费后顺手打折直接出小票，不必先打印一张“含包装费临时小票”塞进柜子，再换第二位收银员翻柜子打折。

| 场景 | 元素下标 $i$ | 读取 `X[i]` 与 `b[i % 3]` | 寄存器暂存 $v_i$ | 写出 `Y[i]` | `work[i]` 状态 |
|---|---|---|---|---|---|
| 场景 A：默认演示（1×3） | $0, 1, 2$ | `(-2,+1)`, `(+1,-3)`, `(+3,0)` | `-1`, `-2`, `+3` | `0`, `0`, `+3` | 全程未触碰（0 字节访问） |
| 场景 B：基准规模（128×1024） | $0 \dots 131071$ | 共读 `X` 512 KB + `b` 4 KB（L2 缓存高命中） | 131,072 个寄存器暂存值 | 共写 `Y` 512 KB | 省掉 `512 KB` 写 + `512 KB` 读 |

## 执行流与易混点

### 硬件执行周期

| 阶段 | 明确硬件/主机归属主体 | 操作的数据与具体用途 | 并发与生命周期边界 |
|---|---|---|---|
| 1. 准备与上传 | 主机端 `lab_fusion`（[api.cu](../../common/api.cu)） | 用 `Buffer<float>` 分配 `X/W/B/Y/work` 并上传输入 | 遵循 RAII（Resource Acquisition Is Initialization，资源获取即初始化），自动清理 |
| 2. 单核融合执行 | 单个核函数 `bias_activation` 内的每个合法线程（每块 256 线程 = 8 个 Warp（32-Thread Execution Group，线程束）） | 从全局显存读取 `X[i]` 与 `b[i % n]` 到私有寄存器，算完 `v = x[i] + b[i % n]` 后直接调用 `fmaxf(v, 0.f)`，把结果写出到 `Y[i]` | 全程无共享内存、无 `__syncthreads()`、无 `work` 访存；尾块越界线程由 `if (i < size)` 跳过 |
| 3. 事件采样与下载 | GPU（Graphics Processing Unit，图形处理器）流事件与主机端 | SM（Streaming Multiprocessor，流式多处理器）执行完所有线程块后，事件同步记录单核耗时，主机下载 `Y` | 仅统计设备执行时间，不含分配与传输 |

### 易混边界辨析

| 容易混淆的问题 | 真实源码与硬件答案 |
|---|---|
| “融合是不是少算了数学步骤？” | 不是。每个元素的加法和 `fmaxf` 一次都没少，省掉的只是两次全局显存访问与一次核函数启动 |
| “融合版是不是永远比分离版快固定倍数？” | 不是。在极小形状下启动和计时开销占主导；在笔记本显卡上还受动态升频影响，必须结合多轮中位数与硬件瓶颈分析 |
| “不访问 `work` 是否代表显存占用已减半？” | 在当前 `api.cu` 统一实现里不是，`work` 缓冲仍被分配；唯有按算子定制内存规划器后，融合才能同时兑现“零分配” |

## 交互演示导览

打开 [bias-relu-fused-tutor.html](bias-relu-fused-tutor.html) 可交互式体验：

1. **原理与参数透视**：对比 V0/V1 数据通路差异，查看单线程寄存器接力的微观视角与参数三要素。
2. **交互仿真实验室**：支持一键对比 V0 分离与 V1 融合的实时 HBM（High Bandwidth Memory，高带宽显存）流量条，单步跟踪线程 `i` 如何把 `X[i] + b[i % n]` 留在私有寄存器里直接通过 ReLU（Rectified Linear Unit，修正线性单元）写进 `Y[i]`，并用醒目徽标提示 `work` 处于“已分配但零访问”状态。
3. **对比与避坑指南**：展示 V0 vs V1 实测 5 轮数据分布（直观看到笔记本显卡升频波动），并提供“先激活后加偏置”等错误变体演示。

## 实验因果归因

数据取自既有实测报告 [正确性记录](../../reports/2026-11-01-delivery-correctness.json) 与 [基准记录](../../reports/2026-11-01-delivery-benchmark.json)（设备：`NVIDIA GeForce RTX 5080 Laptop GPU`，`cc=120`，`60` 个 SM（Streaming Multiprocessor，流式多处理器）；基准形状 `[128, 1024]`，5 轮 × 10 次样本）：

| 实测指标 | 真实历史数值 | 科学因果归因与硬件机理解释 |
|---|---|---|
| 正确性校验（5 项案例） | 最大绝对误差 `2.3841858e-07` | 与 V0 的 `2.3841858e-07` 逐位完全相同，证明单线程寄存器接力与双核经 `work` 落盘执行了等价的 FP32（32-bit Floating Point，单精度浮点数）运算序列 |
| 基准中位耗时（5 轮中位数） | `0.005072 ms`（5 轮分别为 `0.019952 / 0.020288 / 0.004320 / 0.004160 / 0.005072 ms`） | 第 3～5 轮显卡升频稳定后，单核耗时落在 `0.00416`～`0.00507 ms`；融合砍掉了 `1 MB` 的 `work` 读写与一次核函数启动间隙。但前两轮约 `0.020 ms` 清楚暴露了笔记本功耗/频率爬坡现象，因而不能用单轮数字断言固定加速倍数 |
| 动态安全检查状态 | 未完成（初始化失败） | 原实验环境 WSL（Windows Subsystem for Linux，适用于 Linux 的 Windows 子系统运行环境）下 WDDM（Windows Display Driver Model，Windows 显示驱动模型）调试接口初始化失败，动态越界/竞争/屏障检查未能执行 |

完整日志与实现边界见 [实验报告](../../reports/README.md)、[本轮报告](../../reports/2026-11-02-beginner-style.md) 与 [范围对照](../../SCOPE.md)。

## 源码导航索引

| 源码文件 | 核心位置与函数 | 职责说明 |
|---|---|---|
| [api.cu](../../common/api.cu) | 第 317–349 行 `lab_fusion` → `fusions[1]` | 统一主机桥：校验、分配（仍含 `work`）、计时与下载 |
| [kernel.cu](kernel.cu) | 第 13–21 行 `fusion_1` | 仅启动一次 `lab::bias_activation<<<blocks, 256>>>(x, b, y, size, n, 0)` |
| [fusion.cuh](../../common/fusion.cuh) | 第 14–22 行 `activate`、第 45–53 行 `bias_activation` | 单线程内完成 `y[i] = activate(x[i] + b[i % n], kind)`，零访问 `work` |
| [原文对照.md](../../原文对照.md) 与 [SOURCE.json](../../SOURCE.json) | 对应 AIInfraGuide 第 5 章融合主题 | 记录上游参考来源与本仓库补充实验边界 |

## 运行与下一步

先按 [构建说明](../../README.md#构建运行) 生成共享库，再从仓库根目录执行：

```bash
cd /home/alibaba/projects/mlsys-learning-lab
.venv/bin/python cuda_kernels/tests/demo.py --family fusion --version 1
.venv/bin/python cuda_kernels/tests/verify.py --group fusion
.venv/bin/python cuda_kernels/tests/benchmark.py --family fusion --version 1 --trials 5 --warmup 10 --iters 10
```

- **上一版对照**：[版本V0-偏置激活分离](../版本V0-偏置激活分离/README.md)（本版省掉的正是它落盘的 `work`）。
- **下一步**：V1 验证了最简单激活下的融合。换成大模型里广泛使用、计算更重且允许负输出的高斯误差激活会怎样？前往 [版本V2-偏置高斯激活分离](../版本V2-偏置高斯激活分离/README.md) 先建立新配方的分离标尺。
- **延伸查阅**：[本组路线](../README.md) · [执行与内存](../../common/执行与内存.md) · [验证脚本](../../tests/verify.py) · [主机封装 lab.py](../../tests/lab.py)
