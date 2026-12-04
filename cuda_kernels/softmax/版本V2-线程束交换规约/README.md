# V2线程束交换规约

## 术语对照

| 缩写 | 英文全称 | 中文大白话含义 |
|---|---|---|
| GPU | Graphics Processing Unit | 图形处理器 |
| CUDA | Compute Unified Device Architecture | 英伟达并行计算平台 |
| Warp | 32-Thread Execution Group | 线程束，显卡硬件上同频步调一致的 32 线程小组 |
| SRAM | Static Random-Access Memory | 片上共享内存，同一线程块内线程交换数据的白板 |
| HBM | High Bandwidth Memory | 显卡主显存，存放输入与输出矩阵 |
| FP32 | 32-bit Single-Precision Floating Point | 32 位单精度浮点数 |
| RAII | Resource Acquisition Is Initialization | 资源获取即初始化，对象析构时自动归还显存 |
| WSL | Windows Subsystem for Linux | Windows 下的 Linux 子系统运行环境 |
| WDDM | Windows Display Driver Model | Windows 显示驱动模型 |

---

## 全局主线定位

- **课题总目标**：在数值稳定公式与“1 线程块 = 1 行”并行骨架不变的前提下，把块内统计通信的开销压到最低。
- **上阶段遗留卡点**：[V1 共享内存三遍扫描](../版本V1-共享内存三遍扫描/README.md) 里的 `tree()` 每次归约要走 8 层共享内存读写与 10 道 `__syncthreads()` 全块屏障；一行要算最大值 `m` 和分母 `d` 两次，一共强制 256 个线程集体停等 20 次，越到高层干活的线程越少，大部分线程都在空等。
- **本阶段核心问题与抽象思想**：利用硬件天然以 32 线程为单位同步执行的 Warp（32-Thread Execution Group，线程束）特性，改用两级规约 `block_reduce`——第一级在每个 32 线程小组内部直接通过寄存器洗牌指令 `__shfl_down_sync` 完成 5 轮零共享内存、零块屏障的组内归约；第二级仅让 8 个小组的 `lane 0` 把 8 份小组结果写进片上 SRAM（Static Random-Access Memory，片上共享内存）数组 `scratch[0..7]`，由第 0 组再做一次洗牌算出全行结果并经 `scratch[31]` 广播给全块。
- **本阶段完成后主线推进到哪里**：本版把每次块规约的 `__syncthreads()` 从 10 次压缩到 3 次，`[128, 1024]` 中位数耗时从 V1 的 `0.018928 ms` 跃降至 `0.005072 ms`（提速约 `3.7x`）；接下来规约已不再是首要瓶颈，目光转向“单线程逐个 `float` 读输入”的访存指令开销，由下一版 [V3 向量化加载](../版本V3-向量化加载/README.md) 接力解决。

> **光学亚克力交互实验台**：打开本目录自包含交互教学页 [warp-shuffle-softmax-tutor.html](warp-shuffle-softmax-tutor.html)，交互追踪 8 个线程束如何通过 `__shfl_down_sync` 寄存器洗牌、`scratch[0..7]` 交账、第 0 组二轮汇总与 `scratch[31]` 三道屏障广播完成全行统计。

## 困境与核心思路

### 遇到什么具体麻烦

在 V1 中，为了把 256 个线程手里的局部最大值合成 1 个数，每走一层折半就要经历“写片上共享内存 → 256 人全员停在屏障前 → 读片上共享内存”，8 层总共 10 道屏障。可显卡硬件本来就是把 32 个相邻线程捆成一个 Warp（32-Thread Execution Group，线程束）同拍推进的——同组 32 个线程之间互相看一眼寄存器只需要一条寄存器洗牌指令，根本不必绕道共享内存、更不必拉响全块 256 人的集合铃。

### 生活类比与边界

**生活类比**：256 个工人坐在 8 张大圆桌旁（每桌 32 人，桌号 `wid = 0..7`，桌内座号 `lane = 0..31`）合算整行最高分。V1 的做法是每比一轮大小，256 人就全体起身跑到教室中央黑板前抄写再坐下，连跑 8 趟。V2 改成：每桌 32 人先在桌内直接口头报数传递（`__shfl_down_sync` 寄存器洗牌），既不碰黑板也不惊动别的桌；5 轮口头传递后，只有每桌桌长（`lane == 0`）起身把本桌最高分写到黑板前 8 格（`scratch[0..7]`），拉响第 1 道铃。随后第 0 桌的前 8 个座位把黑板上这 8 个数抄回桌内（其余 24 个座位拿中性值陪跑），口头 5 轮合并出全场冠军，由总代表（`threadIdx.x == 0`）写进黑板专用广播格 `scratch[31]`，拉响第 2 道铃。全员 256 人来抄走 `scratch[31]` 到自己草稿纸，最后拉响第 3 道“抄完确认铃”，确保人人抄完后黑板才能安全留给下一遍求分母复用。

**类比的边界**：桌内口头传数（寄存器洗牌）只限于同一张 32 人圆桌内部，跨桌交接仍必须借助片上共享内存白板与全块屏障；此外桌内 5 轮传完后，**只有桌长 `lane 0` 手里的数是全桌完整结果**，其他 31 个座位手里只是半成品，绝不能直接拿来当组统计。

### 参数三要素表

| 关键参数 | 物理含义 | 为何选它做教学演示 | 真实大模型与硬件尺度映射 |
| --- | --- | --- | --- |
| `lane = threadIdx.x % 32`，`wid = threadIdx.x / 32` | 线程束内座位号（`0..31`）与线程束编号（`0..7`） | `256 / 32 = 8`，恰好构成 8 桌 × 32 人的规整两级层次，方便完整画在一张屏上 | 英伟达全系架构的 Warp（32-Thread Execution Group，线程束）宽度均固定为 `32`，这是硬件级常量 |
| 洗牌跨距 `s = 16, 8, 4, 2, 1` 与掩码 `0xffffffffu` | 32 线程组内 5 轮折半交换步长与全员参与位掩码 | `2^5 = 32`，5 条指令即可把 32 个寄存器收敛到 `lane 0`，完整掩码要求组内 32 线程齐步参与 | 几乎所有现代高性能归约与注意力核函数底层都依赖这 5 步寄存器洗牌 |
| `scratch[0..7]` 与广播槽 `scratch[31]` | 8 份小组统计暂存槽与全块最终广播槽 | 明确区分“8 组交账区”与“第 31 号独立广播格”，源码中 `scratch[256]` 声明未缩减但仅使用极少槽位 | `block_reduce` 只需至少 32 个 `float` 槽即可支持多达 `1024` 线程的线程块 |

### 方法全景定位

| 对比维度 | 上一版 V1（共享树规约） | 本版 V2（两级线程束交换规约） |
| --- | --- | --- |
| 单次规约的 `__syncthreads()` 次数 | `10` 次（写槽 1 + 8 层树 8 + 读完保护 1） | `3` 次（写组槽后 1 + 写广播槽后 1 + 全员读完后 1） |
| 共享内存读写次数（每线程块单次规约） | 全块 256 线程写入 + 8 层反复读写 | 仅 8 个 `lane 0` 写 `scratch[0..7]` + 8 线程读 + 线程 0 写 `scratch[31]` + 全块广播读 |
| 规约核心指令 | 片上 SRAM（Static Random-Access Memory，片上共享内存）数组读写 | 寄存器直连 `__shfl_down_sync(0xffffffffu, v, s)` |
| HBM（High Bandwidth Memory，显卡主显存）扫描次数 | 3 遍（标量逐列） | 仍为 3 遍（标量逐列，仅改通信路径） |

## 四问讲透原理

V2 将 256 线程块内规约分解为两级（记 $w = \lfloor t / 32 \rfloor \in [0, 7]$ 为线程束编号，$l = t \bmod 32 \in [0, 31]$ 为组内座位号，运算 $\oplus$ 为 $\max$ 或 $+$，中性元为 $e_\oplus \in \{-\infty, 0\}$）：

$$g_w = \bigoplus_{l=0}^{31} v_{32w + l} \quad (\text{由 5 轮 } \text{shuffle 步长 } s \in \{16,8,4,2,1\} \text{ 汇入 } l=0)$$

$$G = \bigoplus_{w=0}^{7} g_w \oplus \bigoplus_{l=8}^{31} e_\oplus \quad (\text{由第 0 组再次 5 轮 } \text{shuffle 汇入 } t=0 \text{ 并写入 } \text{scratch}[31])$$

1. **Q1 它是什么（零幽灵符号清单）**：$v_{32w+l}$ 是第 $w$ 组第 $l$ 号线程扫完自己名下列后的私有统计量；$g_w$ 是第 $w$ 组 `lane 0` 汇总出的组统计；$e_\oplus$ 是中性值（求最大值时为 `-INFINITY`，求和时为 `0.f`），用来填充第 0 组高 24 个未对应真实小组的通道；$G$ 是全行最终最大值 `m` 或分母 `d`。
2. **Q2 为什么这么设计（反面推演）**：
   - **若删掉第 3 道 `__syncthreads()`（读完广播槽保护屏障）**：跑得快的线程读完 `scratch[31]` 拿到 `m` 后，立刻冲进第 2 遍求分母的 `block_reduce`，并往 `scratch[0..7]` / `scratch[31]` 写入新数据，直接覆盖掉慢线程还没读走的 `m`。
   - **若第 0 组里高 24 个 `lane` 不填中性值，而是随手填 `0`**：求全负行最大值时，24 个 `0` 会把真实负最大值完全盖死。
   - **若没分到列的线程直接 `return` 退出而不参加洗牌**：`0xffffffffu` 全参与掩码要求 32 线程齐步到达 `__shfl_down_sync`，缺席会破坏硬件执行契约并导致块屏障死锁。
3. **Q3 解决什么具体硬件故障**：用单周期级寄存器互连替代多轮共享内存往返与 7 道冗余块级全员停等屏障，大幅释放流式多处理器的指令发射带宽。
4. **Q4 两组对比数值手算表**：

| 对比场景 | 第 0 组 `lane 0..31` 输入 | 第 1～7 组 `lane 0` 输出 | `scratch[0..7]` 内容 | 第 0 组二轮洗牌输入（`lane 0..7` / `8..31`） | `scratch[31]` 广播值 |
| --- | --- | --- | --- | --- | --- |
| 短行场景（`n=3`，`[1000,1001,1002]`） | `lane 0..2` 为 `1000,1001,1002`，`lane 3..31` 为 `-inf` | 全部为 `-inf` | `[1002, -inf, -inf, ..., -inf]` | 前 8 位读 `scratch[0..7]`，后 24 位补 `-inf` | `1002`（全块 256 线程一致读到） |
| 跨组分布场景（`n=256`，仅列 `160` 为 `50`，其余为 `10`） | 组 0 全 `10` → `lane 0` 得 `10` | 组 5（`160/32=5`）得 `50`，其余 6 组得 `10` | `[10, 10, 10, 10, 10, 50, 10, 10]` | 前 8 位读到含 `50` 的 8 组小计，后 24 位补 `-inf` | `50`（跨组正确汇总并广播） |

## 执行流与易混点

### 状态流转表

| 执行阶段 | 硬件执行主体 | 操作的数据与存储位置 | 精确职责与屏障编号 |
| --- | --- | --- | --- |
| 1. 一级组内洗牌 | 全部 8 个 Warp（32-Thread Execution Group，线程束）独立并行 | 各线程私有寄存器 `v` | 执行 5 轮 `__shfl_down_sync(0xffffffffu, v, s)`，结果汇聚到每组 `lane == 0` 的寄存器 `v` |
| 2. 跨组交账 | 仅 8 个 `lane == 0` 线程写，全块 256 线程同步 | 片上 SRAM（Static Random-Access Memory，片上共享内存）数组 `scratch[0..7]` | `scratch[wid] = v` 后触发 **屏障 1**，确保 8 份小组结果全部落地可读 |
| 3. 二级全块汇总 | 仅第 0 组（`wid == 0` 的 32 个线程）洗牌 | 低 8 线程读 `scratch[lane]`，高 24 线程填 `-INFINITY` 或 `0.f` | 第 0 组再做 5 轮 `warp_reduce`，仅 `threadIdx.x == 0` 拿到全块唯一结果 `total` |
| 4. 写广播槽 | 仅线程 `threadIdx.x == 0` 写，全块 256 线程同步 | 共享槽 `scratch[31]` | `scratch[31] = total` 后触发 **屏障 2**，向其余 255 个线程发布全行统计 |
| 5. 广播读取与保护 | 全部 256 个 CUDA（Compute Unified Device Architecture，统一计算设备架构）线程 | 从 `scratch[31]` 抄到各自私有寄存器 `total` | 全块抄走后触发 **屏障 3**，确认人人读完再放行，保护 `scratch` 供下一次 `block_reduce` 安全复用 |

### 易混边界辨析

| 易混点 | 错误理解 | 真实源码事实 |
| --- | --- | --- |
| `scratch[256]` 声明大小 | 以为 V2 源码已经把共享内存声明改成了 `scratch[8]` | `safe_softmax` 模板共享同一句 `__shared__ float scratch[256]`（兼容 V1），V2 只是实际只使用 `scratch[0..7]` 与 `scratch[31]` |
| `scratch[31]` 的下标含义 | 以为 `31` 代表有 31 个线程束 | `256` 线程只有 `8` 个线程束（`0..7`），选 `31` 只是避开交账区且落在最小 32 槽契约内的固定广播槽位 |
| 三道屏障是否多余 | 以为第 3 道屏障只是冗余保险 | 第 1 道保护“写组槽→读组槽”，第 2 道保护“写广播槽→全员读”，第 3 道保护“本轮全员读完→下轮覆写 `scratch`”，缺一不可 |

主机侧分发路径为 `lab_softmax` → `softs[2]` → `softmax_2` → `safe_softmax<2>`，经 [lab.py](../../tests/lab.py) 与 [api.cu](../../common/api.cu) 的 RAII（Resource Acquisition Is Initialization，资源获取即初始化）`Buffer` 串行管理显存与事件同步。

## 交互演示导览

打开 [warp-shuffle-softmax-tutor.html](warp-shuffle-softmax-tutor.html) 可直观拆解 V2 两级归约：
- **原理与参数透视**：对比 V1“8 趟黑板”与 V2“桌内口头传数 + 8 桌长交账”，清晰展示 `lane / wid` 坐标与参数三要素。
- **交互仿真实验室**：自定义或一键切换“短行 `n=3` / 跨组峰值在 5 号线程束”，动态演示 5 轮寄存器洗牌、`scratch[0..7]` 写入、第 0 组 24 通道中性值补位、`scratch[31]` 广播与 3 道 `__syncthreads()` 同步栅栏，支持点击任意 Warp（32-Thread Execution Group，线程束）或共享槽触发指哪讲哪旁白。
- **对比与避坑指南**：可视化展示 V2 耗时从 `0.018928 ms` 降到 `0.005072 ms` 的屏障削减因果，并交互剖析删掉第 3 道屏障导致的数据竞争。

## 实验因果归因

历史实测来自 `NVIDIA GeForce RTX 5080 Laptop GPU`（`sm_120`，60 个流式多处理器），数据来源 [正确性记录](../../reports/2026-11-01-delivery-correctness.json)、[基准记录](../../reports/2026-11-01-delivery-benchmark.json) 与 [逐行注释复验报告](../../reports/2026-11-02-beginner-style.md)：

| 观测维度 | 真实历史数值 | 科学因果解释 | 适用与诚实边界 |
| --- | --- | --- | --- |
| 正确性对照 | 54 项全过，最大绝对误差 `5.8014718e-06` | 两级规约严格等价于全块最大值/求和，误差稳定在 FP32（32-bit Single-Precision Floating Point，32 位单精度浮点数）允许范围内 | 逐案例容差见 [verify.py](../../tests/verify.py) |
| `[128, 1024]` 耗时 | 5 轮中位数 `0.005072 ms`（5 轮样本 `0.005072 / 0.004272 / 0.020416 / 0.004208 / 0.026528 ms`） | 单行两轮规约总屏障次数从 V1 的 20 次直降至 6 次，且 87.5% 以上的数据交换留在寄存器互连内完成，未触碰共享内存，高频轮次跑进 `4.2`～`5.1 微秒` | 5 轮中仍有 2 轮受笔记本降频/调度跳至 `0.020`～`0.026 ms`，说明微秒级内核极易受供电频点波动影响 |
| 动态内存/竞争检查 | 未通过（调试接口初始化失败） | 受 WSL（Windows Subsystem for Linux，Windows 下的 Linux 子系统运行环境）下 WDDM（Windows Display Driver Model，Windows 显示驱动模型）驱动限制 | 不可由数值通过反推无竞争，详见 [实验报告](../../reports/README.md) 与 [SCOPE.md](../../SCOPE.md) |

## 源码导航索引

上游章节对应 [AIInfraGuide 5.1 原文版本 V2](https://github.com/caomaolufei/AIInfraGuide/blob/c09d316f677a3f0111d5a218da6f120bf527c40e/docs/guides/%E6%A8%A1%E5%9D%97%E4%BA%8C-CUDA%E7%BC%96%E7%A8%8B%E4%B8%8E%E7%AE%97%E5%AD%90%E4%BC%98%E5%8C%96/5.1-CUDA%20Softmax%E6%9C%B4%E7%B4%A0%E5%AE%9E%E7%8E%B0%E4%BC%98%E5%8C%96.md)，完整逐行注释位于下列真实源码：

| 源码位置 | 关键符号与行段 | 这一段干什么 |
| --- | --- | --- |
| [kernel.cu](kernel.cu) 第 13～16 行 | `softmax_2` 启动 `safe_softmax<2>` | 以 `<<<rows, 256, 0>>>` 启动，激活 `Version >= 2` 的两级规约分支 |
| [common/core.cuh](../../common/core.cuh) 第 134～144 行 | `warp_reduce<Max>(float v)` | 32 线程组内 5 轮 `__shfl_down_sync(0xffffffffu, v, s)` 寄存器洗牌 |
| [common/core.cuh](../../common/core.cuh) 第 149～178 行 | `block_reduce<Max>(float v, float *scratch)` | `lane/wid` 拆解、`scratch[0..7]` 跨组交账、第 0 组二次洗牌与 `scratch[31]` 三屏障广播 |
| [common/softmax.cuh](../../common/softmax.cuh) 第 138～162 行 | `safe_softmax<2>` 调用 `block_reduce` | 第 1 遍用 `block_reduce<true>` 求 `m`，第 2 遍用默认 `block_reduce` 求 `d` |

## 运行与下一步

先按 [构建说明](../../README.md#构建运行) 编译共享库，再从仓库根目录执行：

```bash
cd /home/alibaba/projects/mlsys-learning-lab
.venv/bin/python cuda_kernels/tests/demo.py --family softmax --version 2
.venv/bin/python cuda_kernels/tests/verify.py --group softmax
.venv/bin/python cuda_kernels/tests/benchmark.py --family softmax --version 2 \
  --trials 5 --warmup 10 --iters 10
```

- 上一版：[版本V1-共享内存三遍扫描](../版本V1-共享内存三遍扫描/README.md)；概念速查 [执行与内存](../../common/执行与内存.md) 与 [规约原语](../../common/规约原语.md)。
- 下一站：[版本V3-向量化加载](../版本V3-向量化加载/README.md)——规约已经很轻了，现在把“一次读 1 个 `float`”打包成“一次读 4 个 `float` 的 `float4` 向量加载”。
- 返回 [本组路线](../README.md) 或核对上游提交 [SOURCE.json](../../SOURCE.json)。
