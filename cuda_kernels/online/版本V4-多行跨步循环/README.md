# V4多行跨步循环

## 术语对照

| 缩写 | 英文全称 | 中文大白话含义 |
|---|---|---|
| GPU | Graphics Processing Unit | 图形处理器 |
| CUDA | Compute Unified Device Architecture | 英伟达并行计算平台 |
| SM | Streaming Multiprocessor | 流式多处理器，显卡实际驻留并执行线程块的硬件核心群 |
| HBM | High Bandwidth Memory | 显卡主显存，输入矩阵与输出矩阵存放处 |
| FP32 | 32-bit Single-Precision Floating Point | 32 位单精度浮点数 |
| RAII | Resource Acquisition Is Initialization | 资源获取即初始化，对象析构自动释放显存 |
| WSL | Windows Subsystem for Linux | Windows 下的 Linux 子系统运行环境 |
| WDDM | Windows Display Driver Model | Windows 显示驱动模型 |

---

## 全局主线定位

- **课题总目标**：解决超多行数场景下“一行开一个线程块导致网格规模失控”的调度问题，同时解除 V3 的 `n <= 8192` 行宽上限，以“固定上限块数 + 跨行循环复用 + 每行清零状态”完成在线归一化家族的收官。
- **上阶段遗留卡点**：到 [V3 寄存器缓存](../版本V3-寄存器缓存/README.md) 为止遗留两大限制——第一，输入有 `10 万` 行就提交 `10 万` 个线程块，远远超出硬件 SM（Streaming Multiprocessor，流式多处理器）同时驻留能力，排队与块起停开销随行数暴涨；第二，32 槽缓存把行宽锁死在 `8192` 以内。
- **本阶段核心问题与抽象思想**：主机侧先动态查询当前设备的 SM（Streaming Multiprocessor，流式多处理器）数量 `sms`（本机为 `60`），把网格块数封顶在 `grid = min(rows, sms * 4)`（本机最多 `240` 块）；核函数内部让每个线程块沿 `for (int row = blockIdx.x; row < rows; row += gridDim.x)` 网格跨步循环接力处理多行，**每进新行第一件事就是把 `State s` 重置为空状态 `{-INFINITY, 0}`** 并重算行首指针 `x / y`，行内改回 V2 式的 `visit<true>` 两遍向量化扫描（**不继承 V3 的 `cache[32]`，无 8192 上限**），行尾再落一道保守块屏障 `__syncthreads()` 隔开相邻行。
- **本阶段完成后主线推进到哪里**：Online Softmax 家族圆满收官！这套 `(m, d)` 换尺度合并原语将直接跃迁到 [注意力组](../../attention/README.md) 的分块前向（FlashAttention）与 [融合组](../../fusion/README.md) 的跨算子中间结果消除。

> **光学亚克力交互实验台**：打开本目录自包含交互教学页 [grid-stride-online-tutor.html](grid-stride-online-tutor.html)，自由调节总行数 `rows`（含关键验证点 `rows = 128` 与 `rows = 243`），实时观察 `min(rows, SM*4)` 网格封顶、块 0/1/2 如何跳过 240 行接力处理行 240/241/242，以及每行 `State` 重置与行尾屏障的精确节奏！

## 困境与核心思路

### 遇到什么具体麻烦

假设推理批大小乘序列长度一共有 `rows = 100000` 行。如果像 V1～V3 那样死板地“一行开一个线程块”，就要提交 `100000` 个线程块。可显卡上只有有限个 SM（Streaming Multiprocessor，流式多处理器）（本机 RTX 5080 Laptop 为 `60` 个），硬件调度器同时只能装下几百个活跃块，剩下九万多个块只能排队等着前面块销毁、再重新分配资源启动。如果让活跃在芯片上的固定一批线程块**不退场，干完一行直接原地循环去领下一行**，就要严防两个致命错误：第一，上一行的 `(m, d)` 账本绝不能漏进下一行；第二，步长必须严格等于实际网格数 `gridDim.x`，不能错写成每块线程数 `256`！

### 生活类比与边界

**生活类比**：政务大厅最多只开 **240 个常驻服务窗口**——因为实验设备有 `60` 个 SM（Streaming Multiprocessor，流式多处理器），按每单元驻留 4 块封顶得 `60 × 4 = 240`，工单按行号 `0, 1, 2, ...` 排队。当今天只有 `128` 张工单（`rows = 128`）时，只开 `128` 个窗口、每人办 1 单就下班；当来了 `243` 张工单（`rows = 243`）时，开满 `240` 个窗口——窗口 0 办完 0 号工单后不关窗，直接跨步 `+240` 接着办 `240` 号工单；窗口 1 办完 `1` 号接着办 `241` 号；窗口 2 办完 `2` 号接着办 `242` 号；窗口 3～239 发现 `+240` 已经超出 `243`，办完第 1 单就收工！每接一张新工单前，窗口必须彻底清空桌面（把 `State` 复位为 `{-INFINITY, 0}` 并换上新行首地址），绝不把上一位顾客的账混进下一位。

**类比的边界**：`SM × 4` 中的倍率 `4` 是当前教学实验固定参数，并非显卡硬件硬规定；而且当 `rows <= 240`（例如基准测试形状 `[128, 1024]`）时，网格数 `min(128, 240) = 128` 完全退化为“1 块 1 行”，**并没有真正跑出多行循环复用**！另外 V4 放弃了 V3 的 `cache[32]`，行内回到两遍向量化扫描，所以长行不再受 `8192` 限制，但也没省第 2 遍显存读。

### 参数三要素表

| 关键参数 | 物理含义 | 为何选它做教学演示 | 真实大模型与硬件尺度映射 |
| --- | --- | --- | --- |
| 设备查询 `sms = 60`，封顶 `sms * 4 = 240` | 动态查询本机 SM（Streaming Multiprocessor，流式多处理器）数并限制最大网格块数 | 用 `cudaDeviceGetAttribute` 动态读取而非写死 `60`，确保换任何显卡都能自适应封顶 | 工业持久核函数普遍查询设备 SM 数，按每 SM 驻留 `2～8` 块设置网格上限 |
| 专项验证行数 `rows = 243`（`60 × 4 + 3`） | `verify.py` 专门为 V4 追加的第 55 号测试用例 | 刚好比封顶块数 `240` 多出 `3` 行，精确迫使 Block 0/1/2 执行第二轮循环（行 `240/241/242`），真刀真枪检验跨行状态清零 | 如果只测 `rows = 1` 或 `rows = 128`，永远暴露不出“忘记重置 `State`”的跨行污染漏洞 |
| 跨行步长 `row += gridDim.x` | 同一线程块连续认领工单的行号步距 | 明确区分“列内跨步 `+256`（线程数）”与“行间跨步 `+gridDim.x`（网格块数）”两大高频易混维度 | 所有网格跨步循环（Grid-Stride Loop）都严格遵守按 `gridDim.x` 步进的通用范式 |

### 方法全景定位

| 对比维度 | 上一版 Online V3（寄存器缓存） | 本版 Online V4（多行跨步循环） |
| --- | --- | --- |
| 启动网格块数 `gridDim.x` | `rows`（一行固定一块） | **`std::min(rows, sms * 4)`**（本机封顶 `240` 块） |
| 单块处理行数 | 恒为 `1` 行 | `1` 行或**多行**（按 `row += gridDim.x` 接力） |
| 行内扫描与缓存策略 | 标量 `cache[32]` 源码 1 遍读 `X` | 改回 `visit<true>` 向量化 **2 遍读 `X`**（不继承 `cache[32]`） |
| 行宽 `n` 支持上限 | `n <= 8192`（超限拒收） | **无 `8192` 限制**（通吃任意合法长行） |

## 四问讲透原理

V4 的网格封顶与单块跨行任务集合可精确表示为（设设备流式多处理器数为 $S$，实际网格块数为 $G = \min(\text{rows}, 4S)$，线程块编号为 $b \in [0, G-1]$）：

$$G = \min(\text{rows},\; 4S), \qquad \mathcal{R}_b = \{\, b + r \cdot G \;\mid\; r \in \mathbb{N},\; b + r \cdot G < \text{rows} \,\}$$

$$\forall\,\text{row} \in \mathcal{R}_b:\quad s \leftarrow \{-\infty, 0\} \;\xrightarrow{\;\text{visit<true> + block\_state}\;}\; y_{\text{row}, j} = \frac{e^{x_{\text{row}, j} - s.m}}{s.d} \;\xrightarrow{\;\text{row-tail barrier}\;}\; \text{next row}$$

1. **Q1 它是什么（零幽灵符号清单）**：$S$ 是运行时通过 `cudaDeviceGetAttribute` 查询到的本机 SM（Streaming Multiprocessor，流式多处理器）数量（本机 `60`）；$G$ 是本次启动实际发射的线程块数 `gridDim.x`；$\mathcal{R}_b$ 是第 $b$ 号线程块按网格跨步领到的全部行号集合；$r$ 是该块执行跨行循环的轮次（$r = 0, 1, \dots$）；每一轮进入新行前，全块 256 线程一致把 `s` 复位为空状态 `{-INFINITY, 0}`。
2. **Q2 为什么这么设计（反面推演）**：
   - **若把 `State s{-INFINITY, 0}` 错放到 `for (int row = ...)` 循环外面**：当 `rows = 243` 时，Block 0 算完行 `0` 留下的最大值和分母会直接带进第 `240` 行，两行完全无关的数据被强行合并进同一个 Softmax，第 `240` 行输出全毁！
   - **若把行步长 `row += gridDim.x` 错抄成 `row += 256`**：当 `gridDim.x = 240` 时，行 `240..255` 永远没有任何线程块认领，整整 16 行输出变成未写入垃圾！
   - **关于行尾 `__syncthreads()` 的诚实审视**：源码行循环末尾保留了一道 `__syncthreads()` 作为保守行间阶段边界。诚实分析数据依赖：`block_state` 内部末尾已有第 3 道读完保护屏障，写 `y[j]` 时各线程只读私有寄存器 `s`、不碰共享 `scratch`，因此删掉行尾屏障未必在当前实现立刻出错；但一旦后续演进让行内写回阶段也复用共享内存，这道行尾屏障就是防止跨行踩踏的最后防线。
3. **Q3 解决什么具体硬件故障**：将海量行数（如 `100000` 行）时的网格块数锁定在硬件驻留甜蜜区 `4 × SM`，避免数万块反复创建/退场开销，同时摆脱单行 `8192` 列缓存限制。
4. **Q4 两组对比数值手算表**：

| 对比场景（本机 `SM = 60`，封顶 `240` 块） | 实际网格 `gridDim.x` | Block 0 负责的行序列 | Block 2 负责的行序列 | Block 3 负责的行序列 | 是否真正触发跨行循环？ |
| --- | --- | --- | --- | --- | --- |
| 基准测试形状 `[128, 1024]`（`rows = 128`） | `min(128, 240) = 128` | 仅 `[0]` | 仅 `[2]` | 仅 `[3]` | **否**（`rows < 240`，退化为 1 块 1 行） |
| 专项验证形状 `rows = 243`（`240 + 3`） | `min(243, 240) = 240` | **`[0, 240]`**（2 轮） | **`[2, 242]`**（2 轮） | 仅 `[3]`（`3+240=243` 越界） | **是**（块 0/1/2 完整走两轮并验证状态复位） |

## 执行流与易混点

### 状态流转表

| 执行阶段 | 硬件执行主体 | 操作的数据与存储位置 | 精确动作与一致性保证 |
| --- | --- | --- | --- |
| 0. 动态查 SM（Streaming Multiprocessor，流式多处理器）并封顶发射 | 主机包装函数 `online_4` | 查询 `cudaDevAttrMultiProcessorCount` 得 `sms` | 以 `<<<std::min(rows, sms * 4), 256, 0>>>` 启动 `online_softmax<4>` |
| 1. 块级一致行循环 | 线程块内全部 `256` 个线程（共享相同 `blockIdx.x` 与 `gridDim.x`） | 块级一致循环变量 `row = blockIdx.x; row < rows; row += gridDim.x` | 同块 256 线程经过完全相同的循环轮数，绝不会有人提前退出卡死在屏障 |
| 2. 行首复位与指针切换 | 全部 `256` 个线程 | 重算 `x = X + size_t(row)*n` 与 `y`，重置 `State s{-INFINITY, 0}` | 彻底隔绝上一行的最大基准与分母残留 |
| 3. 行内两遍向量化计算 | 全部 `256` 个线程 | 走 `Version != 3` 分支：第 1 遍 `visit<true>` + `block_state`，第 2 遍 `visit<true>` 写 `y` | 复用 V2 的 128 位加载与 V1 的双字段状态合并，不受 `8192` 列限制 |
| 4. 行尾保守阶段屏障 | 全部 `256` 个线程 | `__syncthreads()` | 整块 256 线程全部写完当前行后，齐步迈入下一行循环 |

### 易混边界辨析

| 易混点 | 错误理解 | 真实源码事实 |
| --- | --- | --- |
| 为什么基准 `[128, 1024]` 上 V4 没拉开差距 | 以为网格跨步循环完全没用 | 本机 `60 × 4 = 240 > 128`，在 `128` 行基准上 V4 退化为 `128` 块每块 1 行，与 V2 几乎跑的完全一样的代码路径！ |
| V4 是否继承了 V3 的 `cache[32]` | 以为 V4 = V3 + 跨行循环 | **不是！** `if constexpr (Version == 3)` 把 `cache[32]` 严格隔离在 V3 内，V4 走 `else` 分支回到两遍 `visit<true>` |
| `verify.py` 为什么偏偏给 V4 多跑 1 项（55 项） | 以为是多跑了一遍重复用例 | 第 55 项正是专门构造的 `rows = SM * 4 + 3 = 243` 行跨行用例，用来实际击穿单轮循环、检验块 0/1/2 处理第二行时的状态重置 |

主机分发路径为 `lab_softmax` → `onlines[4]` → `online_4` → `online_softmax<4>`，经 [lab.py](../../tests/lab.py) 与 [api.cu](../../common/api.cu) 的 RAII（Resource Acquisition Is Initialization，资源获取即初始化）`Buffer` 串行管理显存与事件同步。

## 交互演示导览

打开 [grid-stride-online-tutor.html](grid-stride-online-tutor.html) 体验 V4 政务大厅常驻窗口仿真：
- **原理与参数透视**：看清“60 个 SM（Streaming Multiprocessor，流式多处理器）× 4 = 240 常驻窗口”生活类比、为何 V4 不继承 V3 缓存与 `rows = 243` 专项测试由来。
- **交互仿真实验室**：自由切换 `rows = 128`（退化为每块 1 行）、`rows = 243`（块 0/1/2 精确触发第 2 轮行 240/241/242）与 `rows = 500`（全部 240 块连跑 2～3 轮），步进观察每轮 `State` 清零重置、行内两遍扫描与行尾 `__syncthreads()` 节奏，点击任意线程块立即显示它的完整认领行清单！
- **对比与避坑指南**：可视化揭示 `[128, 1024]` 实测中 V4（`0.019296 ms`）与 V2（`0.019488 ms`）几乎等价的真实原因，并演示把 `State` 放在循环外或把步长错写成 `256` 的灾难后果。

## 实验因果归因

历史实测来自 `NVIDIA GeForce RTX 5080 Laptop GPU`（`sm_120`，共 60 个 SM（Streaming Multiprocessor，流式多处理器）），原始数据见 [正确性记录](../../reports/2026-11-01-delivery-correctness.json)、[基准记录](../../reports/2026-11-01-delivery-benchmark.json) 与 [逐行注释复验报告](../../reports/2026-11-02-beginner-style.md)：

| 观测维度 | 真实历史数值 | 科学因果解释 | 适用与诚实边界 |
| --- | --- | --- | --- |
| 正确性对照 | **55 项**全过（含专项 `rows = 243` 跨行案例），最大绝对误差 `1.0171062e-05` | 块 0/1/2 在处理第 `240/241/242` 行时成功重置 `State` 并精确匹配 FP64 参考，且顺利通过 3 项 `n > 8192` 长行测试 | 逐案例容差详见 [verify.py](../../tests/verify.py) |
| `[128, 1024]` 耗时 | 5 轮中位数 `0.019296 ms`（5 轮样本 `0.019296 / 0.022768 / 0.020768 / 0.007616 / 0.014016 ms`） | 与 V2（`0.019488 ms`）几乎完全一致——因为 `rows = 128 <= 240`，`min(128, 240) = 128`，本形状下根本未进入多行循环，执行路径与 V2 几乎等价（仅多一次主机查询 `cudaDeviceGetAttribute` 与行尾一道屏障） | 网格封顶的真实收益需在 `rows >> SM * 4`（例如上万行）且大吞吐稳定频点下才显现 |
| 动态内存/竞争检查 | 未通过（调试接口初始化失败） | 受 WSL（Windows Subsystem for Linux，Windows 下的 Linux 子系统运行环境）下 WDDM（Windows Display Driver Model，Windows 显示驱动模型）驱动限制 | 不可由数值通过推断无竞争，详见 [实验报告](../../reports/README.md) 与 [SCOPE.md](../../SCOPE.md) |

## 源码导航索引

上游章节对应 [AIInfraGuide 5.2 原文版本 V4](https://github.com/caomaolufei/AIInfraGuide/blob/c09d316f677a3f0111d5a218da6f120bf527c40e/docs/guides/%E6%A8%A1%E5%9D%97%E4%BA%8C-CUDA%E7%BC%96%E7%A8%8B%E4%B8%8E%E7%AE%97%E5%AD%90%E4%BC%98%E5%8C%96/5.2-CUDA%20Online%20Softmax%E5%AE%9E%E7%8E%B0.md)，完整逐行注释位于下列真实源码：

| 源码位置 | 关键符号与行段 | 这一段干什么 |
| --- | --- | --- |
| [kernel.cu](kernel.cu) 第 13～20 行 | `online_4` 查询 `sms` 并发射 `online_softmax<4>` | 调用 `cudaDeviceGetAttribute` 读取 SM（Streaming Multiprocessor，流式多处理器）数，以 `std::min(rows, sms * 4)` 封顶发射网格 |
| [common/softmax.cuh](../../common/softmax.cuh) 第 209～218 行 | `for (int row = blockIdx.x; row < rows; row += gridDim.x)` | 块级跨行循环，每轮重算 `x/y` 行首指针并将 `State s` 复位为 `{-INFINITY, 0}` |
| [common/softmax.cuh](../../common/softmax.cuh) 第 235～261 行 | `visit<true>` 两遍扫描 + 行尾 `__syncthreads()` | 绕过 V3 缓存分支、两遍向量化扫描无 8192 限制，末尾以块屏障分隔相邻行 |

## 运行与下一步

先按 [构建说明](../../README.md#构建运行) 编译共享库，再从仓库根目录执行：

```bash
cd /home/alibaba/projects/mlsys-learning-lab
.venv/bin/python cuda_kernels/tests/demo.py --family online --version 4
.venv/bin/python cuda_kernels/tests/verify.py --group online
.venv/bin/python cuda_kernels/tests/benchmark.py --family online --version 4 \
  --trials 5 --warmup 10 --iters 10
```

- 上一版：[版本V3-寄存器缓存](../版本V3-寄存器缓存/README.md)；概念速查 [执行与内存](../../common/执行与内存.md) 与 [规约原语](../../common/规约原语.md)。
- 下一组跃迁：本组收官！现在带着这套 `(m, d)` 换尺度合账发动机，前往 [注意力组](../../attention/README.md) 见证它如何在不物化 $N \times N$ 巨型分数矩阵的情况下流式算出 FlashAttention，或前往 [融合组](../../fusion/README.md) 探索跨算子显存写回消除！
- 返回 [本组路线](../README.md) 或核对上游提交 [SOURCE.json](../../SOURCE.json)。
