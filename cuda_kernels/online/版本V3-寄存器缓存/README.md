# V3寄存器缓存

## 术语对照

| 缩写 | 英文全称 | 中文大白话含义 |
|---|---|---|
| GPU | Graphics Processing Unit | 图形处理器 |
| CUDA | Compute Unified Device Architecture | 英伟达并行计算平台 |
| HBM | High Bandwidth Memory | 显卡主显存，输入矩阵与输出矩阵存放处 |
| FP32 | 32-bit Single-Precision Floating Point | 32 位单精度浮点数，每项占 4 字节 |
| API | Application Programming Interface | 应用程序编程接口，这里指主机校验入口 |
| RAII | Resource Acquisition Is Initialization | 资源获取即初始化，对象析构自动释放显存 |
| WSL | Windows Subsystem for Linux | Windows 下的 Linux 子系统运行环境 |
| WDDM | Windows Display Driver Model | Windows 显示驱动模型 |

---

## 全局主线定位

- **课题总目标**：在源码层面彻底消除在线归一化第 2 遍回 HBM（High Bandwidth Memory，显卡主显存）重读原始输入 `X` 的带宽浪费，探索“单遍读入 `X` + 线程私有缓存写回 `Y`”的极限路径与真实硬件代价。
- **上阶段遗留卡点**：到 [V2 向量化在线递推](../版本V2-向量化在线递推/README.md) 为止，第 1 遍读进来的每个缩放分数只拿来更新完 `State{m, d}` 就随手丢弃，等全块合并完最终 `m` 与 `d`，写出概率时不得不跑回显存再把整行 `X` 原样重读第 2 遍。
- **本阶段核心问题与抽象思想**：为线程块内的**每个 CUDA（Compute Unified Device Architecture，统一计算设备架构）线程**开辟一个私有 32 槽局部数组 `float cache[32]`。第 1 遍用固定跨步 `j = threadIdx.x + k * 256`（`k = 0..31`）从显存读入缩放值，**顺手抄进 `cache[k]` 并同步 `merge` 进局部 `State`**；等 `block_state` 广播全行最终 `(s.m, s.d)` 后，第 2 阶段直接从自己的 `cache[k]` 算概率写出 `y[j]`，源码层面只读 1 遍 `X`！代价是行宽被刚性钉死在 `256 × 32 = 8192`（超限由主机拒绝），且本版走标量缓存分支、**不继承 V2 的 `float4`**。
- **本阶段完成后主线推进到哪里**：本版展示了“线程私有缓存换显存读遍数”的精准权衡（容量红线 `8192` + 潜在寄存器溢出风险）；下一版 [V4 多行跨步循环](../版本V4-多行跨步循环/README.md) 将主动卸下 32 槽私有缓存与 8192 行宽枷锁，转向解决海量行数下的线程块调度问题。

> **光学亚克力交互实验台**：打开本目录自包含交互教学页 [register-cache-online-tutor.html](register-cache-online-tutor.html)，交互探查 `j = threadIdx.x + k * 256` 的槽位映射（如 `n = 257` 时线程 0 的 `cache[0]` 与 `cache[1]` 如何分别存列 0 与列 256），并拖动行宽撞击 `8192 → 8193` 主机拒收红线！

## 困境与核心思路

### 遇到什么具体麻烦

相比传统 Softmax V4 把整行相对指数缓存在**全块共用的片上共享内存 `cached[n]`** 里，Online Softmax 第 1 遍扫完前**根本还不知道全行最大值 `m`**，所以第 1 遍算不出最终相对指数，只能缓存“已经缩放好的原始分数 `scaled(x[j], scale)`”。而且我们想试试不占片上共享内存，直接让每个线程把自己的列揣进**线程私有兜里**（`float cache[32]`）。这立刻带来三个必须直面的事实：第一，256 线程每人 32 格，最多只能装下 `256 × 32 = 8192` 列，第 `8193` 列根本没地方放；第二，为了下标简单直接对应槽号 `k = 0..31`，源码对 `Version == 3` 单独写了标量循环而没混用 `float4`；第三，C++ 里的局部数组 `float cache[32]` 名义上叫“寄存器缓存”，但**物理上是否全部留在寄存器、会不会溢出到慢速局部内存，完全由编译器决定**，不能单凭变量名字拍胸脯！

### 生活类比与边界

**生活类比**：HBM（High Bandwidth Memory，显卡主显存）就像库房，里面放着整行原始账单 `X`。256 个员工每人领一张恰好印了 **32 个方格的随身便笺**（`float cache[32]`）。第 1 趟巡库时，员工 `t` 依次去看第 `t + 0×256`、第 `t + 1×256`……直到第 `t + 31×256` 号账单，把缩放后的数字抄进自己便笺第 `k` 格，顺手记入随身账本 `State{m, d}`。等全员合完总账拿到统一 `(s.m, s.d)` 后，每人只需低头看自己的 32 格便笺就能算出各自负责列的最终概率并写回 `Y`，彻底不用跑第二趟库房！

**类比的边界**：便笺纸只有 32 格（`k = 0..31`），来了一单 `8193` 列的业务时，列 `8192` 落到第 `k = 32` 格（根本不存在），因此入口 `api.cu` 必须整单拒收；而且便笺名义上揣在上衣口袋（硬件寄存器），如果口袋塞不下 32 个浮点数，编译器会把一部分格悄悄挪到慢速抽屉（设备局部内存 Local Memory）里——**“源代码读 1 遍 `X`”不等于“物理硬件零额外访存”**。

### 参数三要素表

| 关键参数 | 物理含义 | 为何选它做教学演示 | 真实大模型与硬件尺度映射 |
| --- | --- | --- | --- |
| 槽位映射 `j = threadIdx.x + k * 256` | 第 `t` 号线程的第 `k` 个私有缓存槽对应的真实列号 | 拿 `n = 257` 一眼戳破常见错觉：线程 0 的 `cache[1]` 存的是**列 256**，不是列 1！ | 跨步映射保证同批 `k` 下 32 个相邻线程访问连续 32 列，维持硬件合并访存 |
| 容量硬红线 `256 × 32 = 8192` | 整块 256 线程 × 每线程 32 槽所能覆盖的最大行宽 | 用 `n = 8192`（满槽通过）对照 `n = 8193`（列 `8192` 无槽可放、主机报错），彻底讲清固定私有缓存的天花板 | 单线程物理寄存器上限仅 255 个 32 位槽，工业算子不可能无限制加大私有数组，超宽行必须放弃全行私有缓存 |
| 局部数组 `float cache[32]` | 每线程声明的 32 项 FP32（32-bit Single-Precision Floating Point，32 位单精度浮点数）私有缓存 | 跨 `block_state()` 生命周期保持存活，展示私有状态生命周期与寄存器溢出边界 | 真实调优需结合 `cuobjdump` / `ptxas -v` 核查 `LOCAL` 溢出字节与 `REG` 数量 |

### 方法全景定位

| 对比维度 | 上一版 Online V2（向量化两遍） | 本版 Online V3（32 槽寄存器缓存） | 传统 Softmax V4（动态共享缓存） |
| --- | --- | --- | --- |
| 源码层面读取 `X` 遍数 | `2` 遍 | **`1` 遍**（唯一单遍读 `X` 版本） | `2` 遍 |
| 缓存存放内容与位置 | 无整行缓存 | 每线程私有 `cache[32]` 存**缩放分数** | 全块共享 `cached[n]` 存**相对指数 `e`** |
| 是否使用 `float4` 加载 | 是（`visit<true>`） | **否**（独立标量 `k = 0..31` 循环） | 是（第 2 遍走 `visit<true>`） |
| 行宽硬上限 | 无 `8192` 限制 | **`n <= 8192`**（`api.cu` 明确拒绝） | **`n <= 8192`**（`api.cu` 明确拒绝） |

## 四问讲透原理

V3 的列号-槽位双射与两阶段单遍读流程如下（设线程号 $t \in [0, 255]$，槽号 $k \in [0, 31]$）：

$$j(t, k) = t + 256k, \qquad \max_{t, k} j(t, k) = 255 + 256 \times 31 = 8191 \implies n_{\max} = 8192$$

$$\text{Pass 1 (仅 } j < n\text{): } \text{cache}[k] \leftarrow \text{scaled}(x_j, \text{scale}),\; s \leftarrow \text{merge}(s, \{\text{cache}[k], 1\}) \;\xrightarrow{\;\text{block\_state}\;}\; \text{Pass 2: } y_j = \frac{e^{\text{cache}[k] - s.m}}{s.d}$$

1. **Q1 它是什么（零幽灵符号清单）**：$t$ 是块内线程编号；$k$ 是该线程私有数组 `cache[32]` 的第 $k$ 个槽位；$j(t, k)$ 是该槽位负责的真实列号；$n_{\max} = 8192$ 是全部 $256 \times 32$ 个槽位覆盖列 `0..8191` 的最大合法行宽；`cache[k]` 存放已经独立舍入好的缩放分数，跨过 `block_state` 后直接供写出阶段消费。
2. **Q2 为什么这么设计（反面推演）**：
   - **若放宽主机 `n <= 8192` 限制而不扩大 `cache` 数组**：当 `n = 8193` 时，第 8193 列（列下标 `8192`）永远不会被任何 `k < 32` 循环访问到，最大值与分母全漏掉这列，输出 `y[8192]` 根本没写！
   - **若写出阶段漏写 `if (j < n)` 守卫**：当 `n = 257` 时，线程 1 的 `cache[1]` 从未初始化，漏写守卫不仅会读取未初始化垃圾值，还会越界写入 `y[257]` 踩坏下一行显存！
   - **若盲目把 `cache[32]` 改成 `cache[128]` 强撑更宽行**：每线程私有变量暴增 128 个浮点，极易触发严重寄存器溢出到慢速局部内存并把流式多处理器并发驻留线程数压垮。
3. **Q3 解决什么具体硬件故障**：用每线程 32 个私有槽位吸收整行数据，在 `n <= 8192` 范围内彻底消灭源码级第 2 遍回 HBM（High Bandwidth Memory，显卡主显存）重读 `X` 的流量，同时不消耗片上动态共享内存。
4. **Q4 两组对比数值手算表**：

| 对比场景 | 行宽 `n` | 线程 0 的有效槽与对应列号 | 线程 1 的有效槽与对应列号 | 主机 `api.cu` 入口判定 |
| --- | --- | --- | --- | --- |
| 跨步非整除场景 | `n = 257` | `cache[0] → 列 0`，`cache[1] → 列 256`（仅线程 0 用 2 槽） | `cache[0] → 列 1`，`cache[1]` 对应列 `257 >= n` 跳过 | **接受**（`257 <= 8192`） |
| 满载 vs 超限临界 | `n = 8192` vs `n = 8193` | `8192` 时 `cache[31] → 列 7936`（线程 255 存列 `8191`） | `8193` 时列 `8192` 需 `k = 32` 槽（数组仅 `0..31`！） | `8192` **接受**；`8193` **API（Application Programming Interface，应用程序编程接口）明确报错拒绝** |

## 执行流与易混点

### 状态流转表

| 执行阶段 | 硬件执行主体 | 操作的数据与存储位置 | 具体动作与生命周期 |
| --- | --- | --- | --- |
| 0. 主机红线校验 | 主机 `common/api.cu` 的 `lab_softmax` | 检查 `if (online && version == 3) require(n <= 8192, ...)` | 超限立即抛 `invalid_argument`，绝不漏算尾部，绝不悄悄切回 V2 |
| 1. 第 1 遍读 `X` 并留底 | 线程块内全部 `256` 个线程 | 标量读 HBM（High Bandwidth Memory，显卡主显存）行 `x[j]`，写私有 `cache[k]` 与 `State s` | `for (int k = 0; k < 32; ++k)` 计算 `j = t + k*256`，仅 `j < n` 时存 `cache[k] = scaled(x[j], scale)` 并 `merge` |
| 2. 全块状态合并 | 全部 `256` 个线程 | 寄存器洗牌 + 共享 `State scratch[32]` | 调 `s = block_state(s, scratch)` 得出全行 `(s.m, s.d)`；此间各线程的 `cache[32]` 保持存活 |
| 3. 写回阶段（免读 `X`） | 全部 `256` 个线程 | **不读 `X`**，读各自私有 `cache[k]`，写 HBM（High Bandwidth Memory，显卡主显存）行 `y[j]` | 复用同一 `k = 0..31` 与 `if (j < n)` 守卫，直接算 `y[j] = expf(cache[k] - s.m) / s.d` 写出 |

### 易混边界辨析

| 易混点 | 错误理解 | 真实源码事实 |
| --- | --- | --- |
| V3 有没有用到 V2 的 `float4` | 以为 V3 顺理成章叠加了 `float4` | **没有！** `if constexpr (Version == 3)` 完全绕开了 `visit<true>`，采用纯标量 `j = t + k * 256` 循环 |
| “寄存器缓存”是不是 100% 物理上全在寄存器里 | 以为声明 `float cache[32]` 就绝不会碰显存局部区 | 物理放置由编译器决定；带动态下标或压力高时可能溢出到局部内存，源码“1 遍读 `X`”不自动等价于物理零溢出 |
| 对比 Softmax V4：两个 `8192` 上限原因一样吗 | 以为都是因为共享内存不够 | Softmax V4 的 `8192` 来自单块片上共享内存容量预算（`32 KB` 留给 `cached[n]`）；Online V3 的 `8192` 来自固定槽数 `256 线程 × 32 槽`！ |

主机分发路径为 `lab_softmax` → `onlines[3]` → `online_3` → `online_softmax<3>`，经 [lab.py](../../tests/lab.py) 与 [api.cu](../../common/api.cu) 的 RAII（Resource Acquisition Is Initialization，资源获取即初始化）`Buffer` 串行管理显存与事件同步。

## 交互演示导览

打开 [register-cache-online-tutor.html](register-cache-online-tutor.html) 体验 V3 私有便笺与容量红线实验室：
- **原理与参数透视**：对比 Softmax V4 共享缓存与 Online V3 私有缓存的本质差异，直观拆解 `j = t + k * 256` 映射。
- **交互仿真实验室**：支持一键切换 `n = 257`（观察线程 0 独领 2 槽）、`n = 1024`（每人 4 槽）、`n = 8192`（32 槽 100% 满载）与 `n = 8193`（第 33 槽爆表被 `api.cu` 拦截），点击任意线程的 `cache[k]` 格子立即播报对应列号与生命周期状态！
- **对比与避坑指南**：展示 V3 实测中位数 `0.018496 ms` 为 Online 家族最低的因果解释，并剖析寄存器溢出与漏写 `j < n` 灾难。

## 实验因果归因

历史实测来自 `NVIDIA GeForce RTX 5080 Laptop GPU`（`sm_120`，60 个流式多处理器），原始数据见 [正确性记录](../../reports/2026-11-01-delivery-correctness.json)、[基准记录](../../reports/2026-11-01-delivery-benchmark.json) 与 [逐行注释复验报告](../../reports/2026-11-02-beginner-style.md)：

| 观测维度 | 真实历史数值 | 科学因果解释 | 适用与诚实边界 |
| --- | --- | --- | --- |
| 正确性对照 | **51 项**全过（较 V0～V2 少 3 项超限用例），最大绝对误差 `1.0171062e-05` | `verify.py` 中 3 项 `n > 8192` 用例被主机红线按设计拒收，其余 51 项单遍缓存输出与两遍版严格一致 | 逐案例容差与拒收断言详见 [verify.py](../../tests/verify.py) |
| `[128, 1024]` 耗时 | 5 轮中位数 `0.018496 ms`（5 轮样本 `0.008832 / 0.018496 / 0.020160 / 0.010272 / 0.019088 ms`） | 中位数在 Online 家族五版中最快：省去源码第 2 遍从 HBM（High Bandwidth Memory，显卡主显存）重读 `X` 与重复 `scaled()` 乘法；但 32 槽局部数组增加每线程资源占用，且 `[128, 1024]` 小矩阵下改善幅度有限 | 5 轮中 2 轮跑进 `0.0088`～`0.0103 ms`、3 轮在 `0.0185`～`0.0202 ms`，不可仅凭局部数组名称断言无物理溢出 |
| 动态内存/竞争检查 | 未通过（调试接口初始化失败） | 受 WSL（Windows Subsystem for Linux，Windows 下的 Linux 子系统运行环境）下 WDDM（Windows Display Driver Model，Windows 显示驱动模型）驱动限制 | 不可由数值通过推断无越界，详见 [实验报告](../../reports/README.md) 与 [SCOPE.md](../../SCOPE.md) |

## 源码导航索引

上游章节对应 [AIInfraGuide 5.2 原文版本 V3](https://github.com/caomaolufei/AIInfraGuide/blob/c09d316f677a3f0111d5a218da6f120bf527c40e/docs/guides/%E6%A8%A1%E5%9D%97%E4%BA%8C-CUDA%E7%BC%96%E7%A8%8B%E4%B8%8E%E7%AE%97%E5%AD%90%E4%BC%98%E5%8C%96/5.2-CUDA%20Online%20Softmax%E5%AE%9E%E7%8E%B0.md)，完整逐行注释位于下列真实源码：

| 源码位置 | 关键符号与行段 | 这一段干什么 |
| --- | --- | --- |
| [common/api.cu](../../common/api.cu) 第 294～296 行 | `if (online && version == 3) require(n <= 8192, ...)` | 启动前硬校验 32 槽容量天花板，超限明确拒收 |
| [kernel.cu](kernel.cu) 第 13～16 行 | `online_3` 启动 `online_softmax<3>` | 以 `<<<rows, 256, 0>>>` 启动，动态共享为 `0 B` |
| [common/softmax.cuh](../../common/softmax.cuh) 第 219～233 行 | `float cache[32]` 与第 1 遍 `Version == 3` 标量循环 | 按 `j = threadIdx.x + k * 256` 存入缩放分数并同步 `merge` |
| [common/softmax.cuh](../../common/softmax.cuh) 第 243～252 行 | 第 2 阶段从 `cache[k]` 写回 `y[j]` | 复用同一 `j < n` 守卫，直接 `expf(cache[k] - s.m) / s.d` 写输出，不再读 `X` |

## 运行与下一步

先按 [构建说明](../../README.md#构建运行) 编译共享库，再从仓库根目录执行：

```bash
cd /home/alibaba/projects/mlsys-learning-lab
.venv/bin/python cuda_kernels/tests/demo.py --family online --version 3
.venv/bin/python cuda_kernels/tests/verify.py --group online
.venv/bin/python cuda_kernels/tests/benchmark.py --family online --version 3 \
  --trials 5 --warmup 10 --iters 10
```

- 上一版：[版本V2-向量化在线递推](../版本V2-向量化在线递推/README.md)；概念速查 [执行与内存](../../common/执行与内存.md) 与 [规约原语](../../common/规约原语.md)。
- 下一站：[版本V4-多行跨步循环](../版本V4-多行跨步循环/README.md)——解除 `n <= 8192` 行宽枷锁，把网格大小封顶在 `SM × 4` 个常驻线程块，让每个线程块像政务大厅窗口一样循环跨行领任务！
- 返回 [本组路线](../README.md) 或核对上游提交 [SOURCE.json](../../SOURCE.json)。
