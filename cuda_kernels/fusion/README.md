# 算子融合总览

## 术语对照

| 缩写 | 英文全称 | 中文大白话含义 |
|---|---|---|
| GPU | Graphics Processing Unit | 图形处理器，靠成千上万个线程并行算账的显卡 |
| CUDA | Compute Unified Device Architecture | 英伟达统一计算设备架构，给显卡写并行程序的平台 |
| HBM | High Bandwidth Memory | 高带宽显存，显卡上容量大但来回搬运很慢的大仓库 |
| FP32 | 32-bit Floating Point | 32 位单精度浮点数，每个数占 4 字节 |
| API | Application Programming Interface | 应用程序编程接口，本仓库指主机端 `api.cu` 统一入口 |
| ReLU | Rectified Linear Unit | 修正线性单元，负数变 0、正数不变的激活函数 |
| GELU | Gaussian Error Linear Unit | 高斯误差线性单元，按正态分布平滑缩放输入的激活函数 |
| LayerNorm | Layer Normalization | 层归一化，按每一行减均值再除标准差的统计变换 |
| Dropout | Inverted Dropout | 反向随机丢弃，按概率把部分输出置 0 并放大保留项 |
| Softmax | Normalized Exponential Function | 归一化指数函数，把一排实数转成和为 1 的正概率 |
| WSL | Windows Subsystem for Linux | 适用于 Linux 的 Windows 子系统运行环境 |
| WDDM | Windows Display Driver Model | Windows 显示驱动模型 |

---

## 全局主线定位

- **课题总目标**：弄清为什么把相邻的小算子合进同一次 GPU（Graphics Processing Unit，图形处理器）核函数启动，就能砍掉“只用一次却整块落盘”的 HBM（High Bandwidth Memory，高带宽显存）搬运流量，并学会用严格的成对对照实验验证融合的正确性与收益边界。
- **上阶段遗留卡点**：在完成 `reduce`、`gemm`、`softmax`、`online` 单个算子的并行优化后，真实神经网络层里往往是多步串联（加偏置接激活、归一化接随机丢弃、缩放接概率归一化）；若每步单独启动核函数，整块中间矩阵就要反复写入再读回显存，搬运时间快超过计算本身。
- **本阶段核心问题与抽象思想**：用 **4 对共 8 个版本** 严格执行成对控制纪律——偶数版本（V0/V2/V4/V6）故意把中间结果写入 `work` 数组作为对照标尺，奇数版本（V1/V3/V5/V7）在完全相同的数学公式与输入下把中间值留在线程寄存器或片上即时重算，确保差异只来自“中间结果落不落地”。
- **本阶段完成后主线推进到哪里**：从纯逐元素融合（V0/V1、V2/V3），进阶到含行规约与确定性随机掩码的融合边界（V4/V5），最后攻克三遍扫描中的即时缩放与舍入一致（V6/V7），直接衔接下一组 [注意力](../attention/README.md) 中的大规模融合设计。

> 交互式学习提示：本组 8 个版本均配备了基于光学厚磨砂亚克力风格的离线交互仿真网页，可在下方“交互演示导览”一键打开，按单步观看每个线程与显存的真实数据流动。

## 困境与核心思路

设想一间餐厅后厨要连做两道工序：先给食材拌料，再下锅翻炒。分离做法是第一位师傅拌完料，必须把整盆菜装进一个公用中转大盘（对应显存里的 `work` 数组，装盘是一次全局显存写入），再去喊第二位师傅重新开火（第二次核函数启动），把中转大盘里的菜整盆倒进另一口锅（一次全局显存读取），炒好后装盘上桌（写最终输出 `Y`）。融合做法则是同一位师傅一口锅：下料、拌匀、翻炒、出锅一气呵成，中转大盘碰都不碰。

- **类比落地**：两位师傅分别开火对应 `fusion_0` / `fusion_2` / `fusion_4` / `fusion_6` 中的两次核函数启动；中转大盘对应由 `common/api.cu` 统一分配的 `work` 数组；菜谱的先后顺序完全不变，省掉的只是装盘与倒盘这两趟显存搬运。
- **类比的边界**：本仓库的统一主机 API（Application Programming Interface，应用程序编程接口）为了 8 个版本签名一致，对融合版也照样在 GPU（Graphics Processing Unit，图形处理器）上分配了 `work` 这只大盘（见 [api.cu](../common/api.cu) 第 335 行）；融合版只是**不读写**它，绝不能据此宣称“当前统一接口的峰值显存分配已经下降”。

### 参数三要素

| 参数 | 物理含义 | 为什么选这个教学数字 | 真实大模型或显卡尺度映射 |
|---|---|---|---|
| 演示向量 `X=[-2,1,3]`、`n=3` | 一行 3 列的输入矩阵与列参数长度 | 仅 3 个元素同时覆盖负数、正数与不同列偏置，草稿纸 30 秒即可手算走通全部 4 对实验 | 真实大模型隐藏维常见 `n=4096` 或 `8192`，本组主基准采用 `n=1024` |
| 基准矩阵 `[128, 1024]` | `rows=128` 行、每行 `n=1024` 列，共 `131,072` 个 FP32（32-bit Floating Point，单精度浮点数） | 单张矩阵恰好占 `512 KB`，在 60 个多处理器的显卡上既能铺满并行线程块，又不会让单次基准跑太久 | 真实推理批量乘序列长常达数千行、数千万元素，中间矩阵流量可达数百 MB |
| 线程块宽度 `256` | 每个线程块固定启动 `256` 个 CUDA（Compute Unified Device Architecture，英伟达统一计算设备架构）线程 | `256` 恰好是 `8` 个 32 线程执行束，既是逐元素分块的整倍粒度，又满足整行树/束规约的 2 的幂要求 | 工业算子常在 `128`～`1024` 线程块间调优，教学版固定 `256` 便于横向对照 |
| 统一标量 `p` 与 `seed` | V4/V5 为丢弃率与随机种子；V6/V7 中 `p` 改作缩放系数 | 8 个版本共享同一个 C 接口签名，方便用同一套验证脚本做对照 | 生产框架中不同算子有独立签名；本仓库靠文档与源码显式标明每版实际消费哪些参数 |

### 方法全景定位

| 实验对 | 分离对照版 | 融合实验版 | 核心数学算子 | 融合能否消掉跨线程同步 |
|---|---|---|---|---|
| 第一对（V0/V1） | [V0偏置激活分离](版本V0-偏置激活分离/README.md) | [V1偏置激活融合](版本V1-偏置激活融合/README.md) | 列偏置 + ReLU（Rectified Linear Unit，修正线性单元） | 本身无跨线程同步，纯逐元素寄存器直通 |
| 第二对（V2/V3） | [V2偏置高斯激活分离](版本V2-偏置高斯激活分离/README.md) | [V3偏置高斯激活融合](版本V3-偏置高斯激活融合/README.md) | 列偏置 + 精确 `erff` GELU（Gaussian Error Linear Unit，高斯误差线性单元） | 本身无跨线程同步，检验计算变重后融合仍省流量 |
| 第三对（V4/V5） | [V4层归一化丢弃分离](版本V4-层归一化丢弃分离/README.md) | [V5层归一化丢弃融合](版本V5-层归一化丢弃融合/README.md) | LayerNorm（Layer Normalization，层归一化） + 索引哈希 Dropout（Inverted Dropout，反向随机丢弃） | **不能**：均值与方差两次全行规约与块屏障必须保留 |
| 第四对（V6/V7） | [V6缩放归一化分离](版本V6-缩放归一化分离/README.md) | [V7缩放归一化融合](版本V7-缩放归一化融合/README.md) | 输入缩放 + 三遍稳定 Softmax（Normalized Exponential Function，归一化指数函数） | **不能**：三次扫描中用 `__fmul_rn` 即时重算以换取零 `work` 读写 |

## 四问讲透原理

设输入矩阵 $X \in \mathbb{R}^{R \times n}$ 共含 $L = R \cdot n$ 个 FP32（32-bit Floating Point，单精度浮点数）元素（每元素 4 字节）。把两步相邻算子从“分离落地 `work`”改为“单核融合直通”时，程序层面的中间显存流量变化为：

$$\Delta B_{\text{work}} = 2 \times 4 \times L = 8L \text{ 字节}$$

### 公式四问拆解

1. **Q1 它是什么（零幽灵符号清单）**：$R$ 是矩阵行数（代码中的 `rows`）；$n$ 是每行列数（代码中的 `n`）；$L = R \cdot n$ 是矩阵总元素数（代码中的 `size`）；系数 $4$ 是每个单精度浮点数占用的字节数；系数 $2$ 代表分离版必须先向 `work` 写一遍（$4L$ 字节）、下一核函数再从 `work` 读一遍（$4L$ 字节）；$\Delta B_{\text{work}}$ 是融合省掉的理论中间读写字节数。
2. **Q2 为什么这么设计 & 反面推演**：为什么本组坚持成对写 8 个版本而不是只写 4 个融合版？**反面推演**：如果只写融合版，或者在融合时顺手把精确 `erff` 换成 `tanh` 近似、把随机种子换成不同规则，那么结果对不上时根本分不清是“接线写错”还是“数学配方变了”，耗时变化也分不清归功于融合还是归功于简化数学。
3. **Q3 解决什么具体硬件/数值故障**：解决两类核心故障——（1）硬件带宽浪费：只消费一次的中间结果在 HBM（High Bandwidth Memory，高带宽显存）上白跑一去一回，且多付一次核函数启动间隙；（2）实验归因失真：通过成对固定相同数学顺序、相同索引哈希掩码与相同单精度乘法舍入，让每对分离/融合版在 5 项测试上的最大绝对误差逐位对齐。
4. **Q4 两组对比数值手算表 & 生活类比**：就像寄同一份快递，小件只多跑两步路，大件却要多装卸整整一卡车货。

| 场景维度 | 行数 $R$ × 列数 $n$ | 总元素数 $L$ | 分离版 `work` 额外流量 $8L$ | 融合版 `work` 实际访问 | 核函数启动次数对比 |
|---|---|---|---|---|---|
| 教学极小演示 | $1 \times 3$ | $3$ | $24\text{ B}$ | $0\text{ B}$ | 2 次 → 1 次 |
| 本组基准矩阵 | $128 \times 1024$ | $131,072$ | $1,048,576\text{ B} = 1\text{ MB}$ | $0\text{ B}$ | 2 次 → 1 次 |

## 执行流与易混点

### 硬件执行周期

| 执行阶段 | 硬件与主机归属主体 | 具体操作与数据流向 | 本阶段不做什么 |
|---|---|---|---|
| 1. 参数校验与分配 | 主机端 `lab_fusion`（[api.cu](../common/api.cu)） | 校验指针、维度与 `p` 合法性（仅 V4/V5 要求 $0 \le p < 1$），独占分配设备数组 `X/W/B/Y/work` 并上传输入 | 不在计时事件内分配显存；不对融合版省略 `work` 分配 |
| 2. 分离版双核启动 | 多个 CUDA（Compute Unified Device Architecture，英伟达统一计算设备架构）线程块（每块 256 线程） | 第 1 个核函数读写全局显存并把中间结果写入 `work`；默认流保证完成后，第 2 个核函数从 `work` 读回并写出 `Y` | 不插主机全设备同步，`cudaGetLastError()` 只查提交错误 |
| 3. 融合版单核启动 | 单个核函数内的线程块（每块 256 线程） | 每个线程在私有寄存器或行内规约后直接接力完成第二步并写出 `Y`，全程零访问 `work` | 不删除必要的数学步骤或行内块屏障同步 |
| 4. 同步下载与释放 | 主机端事件采样器与 RAII 析构 | 事件同步记录设备耗时，将 `Y` 从显存下载回主机，离开作用域自动释放全部设备缓冲 | 不保留跨调用的持久设备状态 |

### 易混边界辨析

| 常见误区 | 真实源码与硬件事实 | 违反后的可观察后果 |
|---|---|---|
| “融合版不访问 `work`，所以峰值显存已经减少” | `api.cu` 第 335 行对 8 个版本统一执行 `Buffer<float> ... work(size)` | 只能断言“减少了 `work` 的设备访问流量与一次启动”，不能宣称已降低当前接口峰值显存 |
| “拿 V0 和 V2 比耗时可以评估融合效果” | V0/V1 用 ReLU（Rectified Linear Unit，修正线性单元），V2/V3 用精确 GELU（Gaussian Error Linear Unit，高斯误差线性单元），数学不同 | 跨实验对比较混入了函数复杂度差异，融合收益只能在同对（V0 vs V1、V2 vs V3 等）内比较 |
| “V4/V5 同 `seed` 应该与 PyTorch 逐位一致” | `fusion.cuh` 的 `uniform` 是教学用无状态索引哈希，并非 Philox 生成器 | 仅保证本仓库 V4 与 V5 逐位共享同一掩码，跨框架同 `seed` 不会产生同一掩码 |
| “所有版本的 `p` 都必须在 `[0,1)` 之间” | 仅 V4/V5 把 `p` 当丢弃率校验 `[0,1)`；V6/V7 把 `p` 当任意有限缩放系数（可为 0 或负） | 若错加 `[0,1)` 限制，V6/V7 的零缩放与负缩放反转偏好测试将被误拒 |

## 交互演示导览

本组 4 对 8 个版本全部提供离线自包含的光学亚克力交互实验室，支持浅色/深色/跟随系统三态切换与单步微架构推演：

- **V0 偏置激活分离**：[bias-relu-unfused-tutor.html](版本V0-偏置激活分离/bias-relu-unfused-tutor.html) — 观察两次启动、`i % n` 列广播与 `work[i]` 显存往返流量。
- **V1 偏置激活融合**：[bias-relu-fused-tutor.html](版本V1-偏置激活融合/bias-relu-fused-tutor.html) — 对比 V0/V1，观察单线程寄存器接力与零 `work` 访问。
- **V2 偏置高斯激活分离**：[bias-gelu-unfused-tutor.html](版本V2-偏置高斯激活分离/bias-gelu-unfused-tutor.html) — 交互探索精确 `erff` 曲线的负半轴凹陷与两核 `work` 落地。
- **V3 偏置高斯激活融合**：[bias-gelu-fused-tutor.html](版本V3-偏置高斯激活融合/bias-gelu-fused-tutor.html) — 展示计算更重时融合仍省去整块 `work` 读写与一次启动。
- **V4 层归一化丢弃分离**：[layernorm-dropout-unfused-tutor.html](版本V4-层归一化丢弃分离/layernorm-dropout-unfused-tutor.html) — 调节 `p` 与 `seed`，追踪总体方差、`epsilon` 与索引哈希掩码。
- **V5 层归一化丢弃融合**：[layernorm-dropout-fused-tutor.html](版本V5-层归一化丢弃融合/layernorm-dropout-fused-tutor.html) — 演示 `norm<true>` 三阶段流程，看清为何行规约屏障仍不可省。
- **V6 缩放归一化分离**：[scale-softmax-unfused-tutor.html](版本V6-缩放归一化分离/scale-softmax-unfused-tutor.html) — 支持 `p` 取正、零、负值，观察 `scale_input` 落盘与三遍安全归一化。
- **V7 缩放归一化融合**：[scale-softmax-fused-tutor.html](版本V7-缩放归一化融合/scale-softmax-fused-tutor.html) — 拆解三遍即时 `__fmul_rn` 缩放、显存流量账本与舍入一致检验。

## 实验因果归因

以下数据全部取自既有实测记录 [正确性报告](../reports/2026-11-01-delivery-correctness.json) 与 [基准报告](../reports/2026-11-01-delivery-benchmark.json)（设备：`NVIDIA GeForce RTX 5080 Laptop GPU`，计算能力 `cc=120`，`60` 个多处理器；基准形状 `[128, 1024]`，5 轮 × 10 次样本取中位数的中位数）：

| 实验对与版本 | 正确性案例数与最大绝对误差 | 基准中位耗时（ms） | 科学因果归因与硬件机理解释 |
|---|---|---|---|
| V0 分离 vs V1 融合 | 各 5 项，均为 `2.3841858e-07` | `0.030720` vs `0.005072` | 误差完全一致证明融合未改数学；V1 省掉 1 MB `work` 读写与 1 次启动，但 V0 与 V1 前两轮（`~0.020 ms`）含笔记本显卡初始升频抖动，不能直接断言固定 6 倍加速 |
| V2 分离 vs V3 融合 | 各 5 项，均为 `4.0731895e-07` | `0.008560` vs `0.004400` | 同用 `erff` 精确配方故误差逐位对齐；虽然单元素计算变重，但 `[128,1024]` 下带宽与二次启动仍占主导，融合耗时约减半（V3 首轮 `0.024032 ms` 亦见频率抖动） |
| V4 分离 vs V5 融合 | 各 5 项，均为 `8.877893e-07` | `0.008976` vs `0.004848` | 同索引哈希掩码与两次行规约确保误差一致；V5 省掉 `work` 写读与独立 `dropout` 启动，耗时从 `0.008976 ms` 降至 `0.004848 ms` |
| V6 分离 vs V7 融合 | 各 5 项，均为 `3.5077555e-08` | `0.009120` vs `0.004384` | `__fmul_rn` 锁死三遍乘法舍入使误差逐位一致；尽管 V7 多算两次轻量乘法，但省掉 1 MB `work` 流量与一次启动，5 轮耗时稳定在 `0.00426`～`0.00446 ms` |

**诚实边界**：动态内存越界检查、共享内存数据竞争检查与屏障检查在原实验中均因 WSL（Windows Subsystem for Linux，适用于 Linux 的 Windows 子系统运行环境）下 WDDM（Windows Display Driver Model，Windows 显示驱动模型）调试接口初始化失败而未能完成，不能从数值对照通过推断动态检查通过；详细日志见 [实验报告](../reports/README.md) 与 [本轮报告](../reports/2026-11-02-beginner-style.md)。

## 源码导航索引

| 模块文件 | 职责与核心函数 | 阅读关注点 |
|---|---|---|
| [fusion.cuh](../common/fusion.cuh) | `activate`、`bias`、`activation`、`bias_activation`、`uniform`、`dropout`、`norm<Drop>`、`scale_input` | 所有成对实验共享的真实设备数学定义 |
| [softmax.cuh](../common/softmax.cuh) | `scaled`（`__fmul_rn`）、`safe_softmax<2>` | V6/V7 复用的三遍稳定归一化与统一舍入乘 |
| [api.cu](../common/api.cu) | `lab_fusion`（第 317–349 行）、`fusions[8]` 函数指针表 | 统一参数校验、`work` 分配与事件计时边界 |
| [原文对照.md](../原文对照.md) 与 [SOURCE.json](../SOURCE.json) | 对应 AIInfraGuide 第 5 章融合背景与本仓库补充实验范围说明 | 区分上游背景章节与本仓库补充的成对验证程序 |
| [执行与内存.md](../common/执行与内存.md) 与 [规约原语.md](../common/规约原语.md) | 线程/块/共享内存与 `block_reduce` 公共基础 | 读 V4–V7 跨线程规约前随时查阅 |

## 运行与下一步

先按 [总入口构建说明](../README.md#构建运行) 编译共享库，再从仓库根目录运行第一对演示与全组验证：

```bash
.venv/bin/python cuda_kernels/tests/demo.py --family fusion --version 0
.venv/bin/python cuda_kernels/tests/demo.py --family fusion --version 1
.venv/bin/python cuda_kernels/tests/verify.py --group fusion
.venv/bin/python cuda_kernels/tests/benchmark.py --family fusion --trials 5 --warmup 10 --iters 10
```

- **从第一版开始精读**：[版本V0-偏置激活分离](版本V0-偏置激活分离/README.md)
- **延伸参考**：[实验入口说明](../tests/README.md) · [范围与路线 SCOPE.md](../SCOPE.md) · 下一组 [注意力](../attention/README.md)
