# V4共享缓存两遍扫描

## 术语对照

| 缩写 | 英文全称 | 中文大白话含义 |
|---|---|---|
| GPU | Graphics Processing Unit | 图形处理器 |
| CUDA | Compute Unified Device Architecture | 英伟达并行计算平台 |
| HBM | High Bandwidth Memory | 显卡主显存，往返读写最慢 |
| SRAM | Static Random-Access Memory | 片上共享内存，速度极快但每块总容量只有几十 KB |
| FP32 | 32-bit Single-Precision Floating Point | 32 位单精度浮点数，占 4 字节 |
| API | Application Programming Interface | 应用程序编程接口，这里指主机校验入口 |
| RAII | Resource Acquisition Is Initialization | 资源获取即初始化，对象析构自动释放显存 |
| WSL | Windows Subsystem for Linux | Windows 下的 Linux 子系统运行环境 |
| WDDM | Windows Display Driver Model | Windows 显示驱动模型 |

---

## 全局主线定位

- **课题总目标**：在传统稳定归一化算法框架内，尽最大可能削减对 HBM（High Bandwidth Memory，显卡主显存）的重复读取与昂贵指数函数 `expf` 的重复计算。
- **上阶段遗留卡点**：到 [V3 向量化加载](../版本V3-向量化加载/README.md) 为止，一个明晃晃的浪费始终没动——第 2 遍里每个线程已经辛辛苦苦算出了每一列的相对指数 `e = expf(scaled(v, scale) - m)`，却只把它加进分母 `d` 就随手扔掉；第 3 遍写概率时，又不得不从显存把原始 `X` 重新读第 3 遍，再把完全相同的 `expf` 重算第 2 遍。
- **本阶段核心问题与抽象思想**：在第 2 遍算出 `e` 时，顺手将其写进按行宽动态申请的片上 SRAM（Static Random-Access Memory，片上共享内存）数组 `extern __shared__ float cached[]`；等全行分母 `d` 规约完成（顺带借用 `block_reduce` 的块级屏障确保所有 `cached[j]` 写入可见）后，第 3 阶段彻底告别原始输入 `X` 与 `expf`，直接从 `cached[j] / d` 写出概率。同时在主机入口明确立下 `n <= 8192` 的共享内存红线，超限直接拒绝。
- **本阶段完成后主线推进到哪里**：本版把传统稳定写法的全局显存读次数从 3 遍压到极限 2 遍、指数运算从 2 遍压到 1 遍；但也撞上两堵无法逾越的墙——“必须先知 `m` 才能算 `e`，因此前两遍合不了一遍”以及“整行缓存受限于共享内存大小 `n <= 8192`”。下一组 [在线归一化组](../../online/README.md) 将彻底打破这两堵墙。

> **光学亚克力交互实验台**：打开本目录自包含交互教学页 [smem-cache-softmax-tutor.html](smem-cache-softmax-tutor.html)，拖动行宽滑块 `n = 3 .. 8193`，实时观察 `cached[n]` 与静态 `scratch[256]` 的片上内存占用仪表盘、跨阶段写入与标量输出线程映射变化，以及撞破 `8192` 红线时的主机拒收拦截。

## 困境与核心思路

### 遇到什么具体麻烦

想省下第 3 遍读显存和重算 `expf`，最直接的办法是在片上找个地方把第 2 遍算出的 `n` 个相对指数存下来。但这里立刻冒出两个硬工程约束：第一，行宽 `n` 在编译期未知，静态数组没法写死大小，只能用 `extern __shared__ float cached[]` 在核函数启动尖括号的第三参数里动态申请 `n * sizeof(float)` 字节；第二，每块片上 SRAM（Static Random-Access Memory，片上共享内存）容量非常娇贵（本机默认每块 `49152` 字节即 48 KB），一行如果太长，根本装不下整行缓存——此时是该偷偷回退到 V3，还是光明正大地报错拒绝？本项目选择在 `common/api.cu` 里**显式拒绝 `n > 8192`**，绝不污染逐版本实验对比。

### 生活类比与边界

**生活类比**：HBM（High Bandwidth Memory，显卡主显存）就像远处的仓库，里面堆着原始账单 `X`；片上 SRAM（Static Random-Access Memory，片上共享内存）就像手边的办公室桌面，虽然小但伸手就能拿到。V3 的工人第 2 趟算完每张单据的指数权重后直接把草稿揉了扔掉，第 3 趟又跑回仓库重搬原单、重按一遍计算器。V4 的工人在桌面上额外铺了一张按单据数量定制长度的便签纸 `cached[]`，第 2 趟算完顺手把每列指数抄在便签上；等总分母 `d` 在旁边固定小计格 `scratch[256]` 里算好后，第 3 趟直接低头看桌面便签做一次除法就写完输出，再也不用跑仓库、再也不用按 `expf`。

**类比的边界**：桌面空间硬上限摆在那儿——`n = 8192` 时便签纸占 `32768` 字节，加上固定小计格 `1024` 字节共 `33792` 字节；一旦 `n = 8193`，入口直接拒收。而且**注意**：便签上记的是“尚未除以分母的相对指数 `e`”，不是原始输入分数，也不是最终概率。

### 参数三要素表

| 关键参数 | 物理含义 | 为何选它做教学演示 | 真实大模型与硬件尺度映射 |
| --- | --- | --- | --- |
| 启动第三参数 `n * sizeof(float)` | 运行时为每个线程块申请的动态共享内存字节数 | 清晰区分静态 `scratch[256]`（固定 `1024 B`）与动态 `cached[n]`（随 `n` 线性增长）两块独立共享区 | CUDA（Compute Unified Device Architecture，统一计算设备架构）规定动态共享内存容量由调用方在 `<<<grid, block, smem_bytes>>>` 第三参数传入 |
| 容量红线 `n <= 8192` | 主机侧 `api.cu` 强制校验的最大允许行宽 | `8192 × 4 B + 1024 B = 33792 B`（约 33 KB），安全低于每块 `49152 B`（48 KB）默认上限；`n = 8193` 演示明确拒收而不静默降级 | 真实大模型长序列（如 `32K / 128K`）无法整行放进单块共享内存，工业算子只对短行开启共享缓存，长行切换在线两遍或分块策略 |
| `cached[j]` 跨线程复用 | 第 2 遍按 `visit<true>`（`float4`）写，第 3 遍按 `j = t + 256k` 标量读 | 刻意揭示同一列 `j` 在两遍中可能由不同线程经手，证明中间 `block_reduce` 的全块屏障一石二鸟同时保护了 `cached[]` 可见性 | 任何跨阶段改变线程-列映射关系的共享缓存复用，都必须有显式全块内存屏障隔开读写 |

### 方法全景定位

| 对比维度 | 上一版 V3（向量化三遍扫描） | 本版 V4（动态共享缓存两遍扫描） |
| --- | --- | --- |
| 读取显存 `X` 的遍数 | `3` 遍 | **`2` 遍**（第 3 阶段完全不读 `X`） |
| 计算 `expf()` 的遍数 | `2` 遍（第 2 遍和第 3 遍各算 1 次） | **`1` 遍**（仅第 2 遍算 1 次，结果存入 `cached[]`） |
| 单块共享内存占用 | 仅静态 `scratch[256]`（`1024 B`） | 静态 `1024 B` + 动态 `4n B`（最大 `33792 B`） |
| 行宽 `n` 支持范围 | 任意合法正整数（受 `int` 总量限制） | 主机硬限制 `n <= 8192`，超限显式报错 |

## 四问讲透原理

V4 的片上共享内存总预算与两遍计算流如下（设每项 FP32（32-bit Single-Precision Floating Point，32 位单精度浮点数）占 $4$ 字节）：

$$B_{\text{smem}}(n) = \underbrace{256 \times 4}_{\text{静态 } \text{scratch}[256]} + \underbrace{4n}_{\text{动态 } \text{cached}[n]} = 1024 + 4n \;\text{Bytes} \le 49152\;\text{Bytes}$$

$$\text{Pass 2: } \text{cached}[j] \leftarrow e^{x_j - m},\quad d = \sum_{j=0}^{n-1} \text{cached}[j] \qquad \xrightarrow{\;\text{block\_reduce 屏障}\;} \qquad \text{Pass 3: } y_j = \frac{\text{cached}[j]}{d}$$

1. **Q1 它是什么（零幽灵符号清单）**：$B_{\text{smem}}(n)$ 是单个线程块实际占用的片上共享内存总字节数；`1024` 字节归静态规约区 `scratch[256]`；$4n$ 字节归动态指数缓存区 `cached[0..n-1]`；`49152` 字节是本机每块默认共享内存硬件上限；$\text{cached}[j]$ 存第 $j$ 列的相对指数 $e^{x_j - m}$；$d$ 是规约出的全行分母；$y_j$ 是最终概率。
2. **Q2 为什么这么设计（反面推演）**：
   - **若启动时第三参数错填成 `0` 却执行 `cached[j] = e`**：动态共享内存容量为 0 字节，一写立刻越界踩坏未知共享区。
   - **若第 2 遍写完 `cached[j]` 后没有全块屏障就直接进入第 3 遍标量循环**：因为第 2 遍走 `float4` 向量分工（线程 0 写列 `0,1,2,3`），而第 3 遍走标量跨步分工（线程 1 读列 `1`），没有屏障就会让线程 1 读到线程 0 还没写进去的未初始化内存！好在源码中间的 `block_reduce(d, scratch)` 内部包含 3 道 `__syncthreads()`，顺带为 `cached[]` 提供了严格的全块可见性屏障。
   - **若对 `n > 8192` 静默切回 V3**：基准实验里测 V4 时就会在不知情下跑出 V3 的行为，彻底破坏科学对照。
3. **Q3 解决什么具体硬件故障**：砍掉一整遍 HBM（High Bandwidth Memory，显卡主显存）读取与一整遍特殊函数单元（SFU）`expf` 重算，同时以显式容量红线防止超宽行触发运行时共享内存申请失败或静默越界。
4. **Q4 两组对比数值手算表**：

| 对比场景 | 行宽 `n` | 动态 `cached[]` 字节数 | 加上静态 `scratch[256]` 总字节 | 主机 `api.cu` 入口判定 | 阶段 2→3 省下的工作量 |
| --- | --- | --- | --- | --- | --- |
| 最大合法行宽场景 | `n = 8192` | `8192 × 4 = 32768 B`（32 KB） | `33792 B`（占 48 KB 上限的 `68.8%`） | **接受并启动** | 省去 `32768 B` 全局读与 `8192` 次 `expf` 重算 |
| 超限边界场景 | `n = 8193` | 需 `32772 B`（超过本项目 8192 红线） | 不尝试启动核函数 | **API（Application Programming Interface，应用程序编程接口）明确拒绝并报错** | 提示改用不缓存整行的 V2/V3 或在线版本 |

## 执行流与易混点

### 状态流转表

| 执行阶段 | 硬件执行主体 | 操作的数据与存储位置 | 具体动作与同步保障 |
| --- | --- | --- | --- |
| 0. 主机红线校验 | 主机侧 `common/api.cu` 的 `lab_softmax` | 检查 `n <= 8192` | 若超限立即抛 `invalid_argument`，绝不启动核函数、绝不静默切换其他版本 |
| 1. 第 1 遍求最大值 | 256 线程的线程块 | 通过 `visit<true>` 第 1 次读 HBM（High Bandwidth Memory，显卡主显存）行 `x` | 局部求最大后调 `block_reduce<true>(m, scratch)`，全块拿到同一全行最大值 `m` |
| 2. 第 2 遍算指数并留底 | 256 线程的线程块 | 通过 `visit<true>` 第 2 次读 HBM（High Bandwidth Memory，显卡主显存）行 `x`，写 `cached[j]` | 对每列算 `e = expf(scaled(v, scale) - m)`，同步执行 `d += e` 与 `cached[j] = e` |
| 3. 规约分母兼作缓存屏障 | 256 线程的线程块 | `block_reduce(d, scratch)`（含 3 道 `__syncthreads()`） | 合成并广播全行分母 `d`，同时保证全块所有线程写入的 `cached[0..n-1]` 全部对全块可见 |
| 4. 第 3 阶段直读缓存写出 | 256 线程的线程块 | **不读 `X`**，按标量跨步 `j = t + 256k` 读片上 `cached[j]`，写 `y[j]` | 直接执行 `y[j] = cached[j] / d`，一次除法完成概率写出 |

### 易混边界辨析

| 易混点 | 错误理解 | 真实源码事实 |
| --- | --- | --- |
| `cached[]` 里存的是什么 | 以为存的是原始输入 `x[j]` 或最终概率 `y[j]` | 存的是相对指数 `e = expf(scaled(v, scale) - m)`，既省去重读 `X` 又省去重算 `expf` |
| `extern __shared__` 会不会影响 V1～V3 | 以为模板里写了 `extern __shared__ float cached[]`，V1～V3 也会消耗动态共享内存 | V1～V3 启动时第三参数都是 `0` 且 `if constexpr (Version == 4)` 裁剪掉访问代码，动态共享占用为 `0 B` |
| 为什么第 3 阶段列归属不同却没出错 | 以为“各线程只读自己写的 `cached`” | 第 2 遍用 `float4`、第 3 遍用标量跨步，列归属确实变了；全靠中间 `block_reduce` 的全块屏障保证了跨线程读写安全 |

主机侧分发路径为 `lab_softmax` → `softs[4]` → `softmax_4` → `safe_softmax<4>`，经 [lab.py](../../tests/lab.py) 与 [api.cu](../../common/api.cu) 的 RAII（Resource Acquisition Is Initialization，资源获取即初始化）`Buffer` 串行管理显存与事件同步。

## 交互演示导览

打开 [smem-cache-softmax-tutor.html](smem-cache-softmax-tutor.html) 体验 V4 动态共享缓存与红线实验室：
- **原理与参数透视**：看清 `scratch[256]` 与动态 `cached[n]` 的物理分区图、容量预算公式与两遍扫描优势。
- **交互仿真实验室**：拖动行宽滑块在 `n = 3 / 1024 / 4096 / 8192 / 8193` 之间切换，实时观察 48 KB 共享内存水位条与 `8192` 红线报警；步进演示第 2 遍 `float4` 写 `cached[j]` → `block_reduce` 屏障交接 → 第 3 遍标量跨步读 `cached[j] / d` 的跨线程接力。
- **对比与避坑指南**：直观比较 V0～V4 扫描次数与实测耗时，并展示“漏传第三参数 / 删掉屏障 / 静默回退污染实验”三大陷阱。

## 实验因果归因

历史实测来自 `NVIDIA GeForce RTX 5080 Laptop GPU`（`sm_120`，60 个流式多处理器，每块默认共享内存 `49152` 字节），数据来源 [正确性记录](../../reports/2026-11-01-delivery-correctness.json)、[基准记录](../../reports/2026-11-01-delivery-benchmark.json) 与 [逐行注释复验报告](../../reports/2026-11-02-beginner-style.md)：

| 观测维度 | 真实历史数值 | 科学因果解释 | 适用与诚实边界 |
| --- | --- | --- | --- |
| 正确性对照 | **51 项**全过（较 V0～V3 的 54 项少 3 项超限用例），最大绝对误差 `5.8014718e-06` | `verify.py` 中 3 项 `n > 8192` 用例被主机红线按设计拒收，其余 51 项缓存结果与三遍算法严格一致 | 逐案例容差与拒收断言见 [verify.py](../../tests/verify.py) |
| `[128, 1024]` 耗时 | 5 轮中位数 `0.005728 ms`（5 轮样本 `0.005792 / 0.018592 / 0.005728 / 0.005440 / 0.005632 ms`） | 5 轮中 4 轮稳定在 `5.4`～`5.8 微秒`：第 3 阶段省去 1 遍显存读与 `1024` 次 `expf` 重算；但动态申请 `4 KB` 共享内存写入与更高单块共享占用，使它在 `[128, 1024]` 小尺寸下与 V2（`0.005072 ms`）处于同一微秒梯队 | 笔记本动态频点导致第 2 轮出现 `0.018592 ms` 尖峰；更高行宽（如 `4096 / 8192`）时省一遍显存与指数的收益更明显，但同时单块共享占用上升可能降低流式多处理器驻留块数 |
| 动态内存/竞争检查 | 未通过（调试接口初始化失败） | 受 WSL（Windows Subsystem for Linux，Windows 下的 Linux 子系统运行环境）下 WDDM（Windows Display Driver Model，Windows 显示驱动模型）调试限制 | 不可由数值通过推断共享内存无越界或竞争，详见 [实验报告](../../reports/README.md) 与 [SCOPE.md](../../SCOPE.md) |

## 源码导航索引

上游章节对应 [AIInfraGuide 5.1 原文版本 V4](https://github.com/caomaolufei/AIInfraGuide/blob/c09d316f677a3f0111d5a218da6f120bf527c40e/docs/guides/%E6%A8%A1%E5%9D%97%E4%BA%8C-CUDA%E7%BC%96%E7%A8%8B%E4%B8%8E%E7%AE%97%E5%AD%90%E4%BC%98%E5%8C%96/5.1-CUDA%20Softmax%E6%9C%B4%E7%B4%A0%E5%AE%9E%E7%8E%B0%E4%BC%98%E5%8C%96.md)，完整逐行注释位于下列真实源码：

| 源码位置 | 关键符号与行段 | 这一段干什么 |
| --- | --- | --- |
| [common/api.cu](../../common/api.cu) 第 298～300 行 | `if (!online && version == 4) require(n <= 8192, ...)` | 启动前强制校验共享内存预算红线，超限直接报错拒收 |
| [kernel.cu](kernel.cu) 第 13～16 行 | `softmax_4` 启动 `safe_softmax<4>` | 第三启动参数传入 `n * sizeof(float)`，为每块分配动态共享内存 |
| [common/softmax.cuh](../../common/softmax.cuh) 第 123 行 | `extern __shared__ float cached[];` | 声明动态共享指数缓存数组，容量由启动第三参数决定 |
| [common/softmax.cuh](../../common/softmax.cuh) 第 151～169 行 | `if constexpr (Version == 4)` 写缓存与读缓存输出 | 第 2 遍顺手写 `cached[j] = e`，经 `block_reduce` 屏障后第 3 遍直接 `y[j] = cached[j] / d` |

## 运行与下一步

先按 [构建说明](../../README.md#构建运行) 编译共享库，再从仓库根目录执行：

```bash
cd /home/alibaba/projects/mlsys-learning-lab
.venv/bin/python cuda_kernels/tests/demo.py --family softmax --version 4
.venv/bin/python cuda_kernels/tests/verify.py --group softmax
.venv/bin/python cuda_kernels/tests/benchmark.py --family softmax --version 4 \
  --trials 5 --warmup 10 --iters 10
```

- 上一版：[版本V3-向量化加载](../版本V3-向量化加载/README.md)；概念速查 [执行与内存](../../common/执行与内存.md) 与 [规约原语](../../common/规约原语.md)。
- 下一组跃迁：本组把传统“先最大值、后分母”的稳定路线走到了极致，但前两遍扫描仍被“必须先知 `m` 才能算 `d`”锁死。立即前往 [在线归一化组（Online Softmax）](../../online/README.md)，学习如何用 `(m, d)` 汇率折算把统计合并进一遍扫描！
- 返回 [本组路线](../README.md) 或核对上游提交 [SOURCE.json](../../SOURCE.json)。
