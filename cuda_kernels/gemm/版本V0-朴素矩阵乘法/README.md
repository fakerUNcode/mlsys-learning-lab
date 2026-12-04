# V0朴素矩阵乘法

## 术语对照

| 缩写 | 英文全称 | 中文大白话含义 |
|---|---|---|
| GEMM | General Matrix Multiplication | 通用矩阵乘法，计算 $Y = \alpha A B + \beta C_0$ |
| GPU | Graphics Processing Unit | 图形处理器，靠数千并发线程同时计算的硬件 |
| CUDA | Compute Unified Device Architecture | 统一计算设备架构，编写和启动显卡核函数的平台 |
| HBM | High Bandwidth Memory | 高带宽显存，容量大但往返延迟数百周期的全局显存 |
| FMA | Fused Multiply-Add | 融合乘加，单条指令完成 $a \times b + c$ 且仅舍入一次 |
| FP32 | Single-Precision Floating-Point | 32 位单精度浮点数，每个数占 4 字节 |
| SM | Streaming Multiprocessor | 流式多处理器，负责并发调度线程块的显卡核心车间 |
| RAII | Resource Acquisition Is Initialization | 资源获取即初始化，对象析构时自动归还显存的编程机制 |
| WSL | Windows Subsystem for Linux | Windows 下的 Linux 子系统环境 |
| WDDM | Windows Display Driver Model | Windows 显示驱动模型 |

---

## 全局主线定位

- **课题总目标**：掌握 GEMM（General Matrix Multiplication，通用矩阵乘法）从零到工业级调优的完整演进，第一站先建立绝对正确的数学与坐标基准。
- **上阶段遗留卡点**：初学者在 GPU（Graphics Processing Unit，图形处理器）上首次写矩阵乘法时，最容易把“网格的 `x/y` 轴”和“矩阵的行 `r`/列 `c`”对调，或者把沿求和轴 $K$ 的循环错当成输出维度，导致程序照常编译却悄悄算错。
- **本阶段核心问题与抽象思想**：如何让二维线程网格中的**每一个线程**严格认领且只认领**一个**输出格 $(r, c)$，沿 $K$ 轴在私有寄存器中独立累加点积并安全写回？
- **本阶段完成后主线推进到哪里**：得到结果 100% 正确的基准实现，同时用精确数字把“每个元素被重复从全局显存搬运几百遍”的浪费赤裸裸地暴露出来，引出下一站 V1 的共享内存分块。
- **推荐先玩交互页**：在浏览器打开 [naive-gemm-tutor.html](naive-gemm-tutor.html)，亲手点击 2D 网格格子观察坐标定位、点积步进与重复读取计数器。

## 困境与核心思路

### 生活类比与边界

把朴素矩阵乘法想象成**全班合填一张大乘法表**：教室按 16 行 × 16 列摆好座位，每位同学（单个 CUDA（Compute Unified Device Architecture，统一计算设备架构）线程）只负责填自己面前那 **1 个格子** $(r, c)$。为了算出这一格，同学得自己跑去教室后面的大仓库（全局显存）抄下第 $r$ 行的所有底料（$A$ 的一行）和第 $c$ 列的所有权重（$B$ 的一列），在自己的私有草稿纸（寄存器变量 `sum`）上逐项相乘累加，最后把结果抄进成品表 $Y$。

**类比的适用边界**：全班没人共享草稿纸，坐同一排的同学会把同一行 $A$ 反复抄 16 遍甚至 256 遍——这正是 V0 的性能硬伤；同时草稿纸用的是 FP32（Single-Precision Floating-Point，32 位单精度浮点数），改顺序累加会产生微小舍入偏差，不能拿整数精确相等的直觉去要求逐位一致。

### 参数三要素

| 关键参数 | 物理含义 | 为何在教学中选这个数字 | 真实大模型或显卡尺度映射 |
| --- | --- | --- | --- |
| `blockDim = (16, 16)` | 单个线程块内的二维线程排布 | $16 \times 16 = 256$ 个线程，恰好是 8 个 32 线程小队，既对齐二维矩阵直觉，又与后续 V1 的 `16×16` 共享块无缝衔接 | 真实算子常用 128 或 256 线程每块，保证足够并发度又不过度挤占寄存器 |
| $A[2,3], B[3,2]$ | 极简长方形教学验证输入 | 故意让 $M=2, N=2, K=3$ 三轴不全等，一旦把 `B[k*N+c]` 错写成转置下标 `B[c*K+k]` 立刻暴雷，且手算 3 步就能看清全过程 | 大语言模型全连接层中矩阵几乎全是非方阵，例如 `[4096, 4096] × [4096, 11008]` |
| `[256, 256, 256]` | 历史基准测试矩阵维度 | 恰好划分为 `16×16=256` 个线程块，总计 $256^3 \approx 1677$ 万次乘加，足以直观算出三千多万次重复读取的账 | 真实大模型单层 GEMM（General Matrix Multiplication，通用矩阵乘法）常达 `4096×4096×4096`，朴素写法会慢出数十倍 |

### 方法全景定位

| 对比维度 | CPU 串行三重循环 | V0 朴素并行（本版） | V1 共享内存分块（下一站） |
| --- | --- | --- | --- |
| 谁负责输出 $(r, c)$ | 单核依次遍历 $r, c, k$ | 1 个独立线程永久独占 1 格 $(r, c)$ | 仍为 1 线程 1 格，但全块 256 线程先合搬共享片 |
| 每算 1 次乘加的逻辑显存读 | 顺序扫描靠缓存 | 直接向 HBM（High Bandwidth Memory，高带宽显存）发 2 次标量读 | 每块先搬 16×16 小片，逻辑显存读骤降至 $1/16$ |
| 越界尾线程能否提前 `return` | 无越界线程 | **可以**，因为后续没有全块屏障 | **禁止**，尾线程必须参与装载补零与两次屏障 |

## 四问讲透原理

行主序坐标映射与逐项融合乘加公式如下：

$$r = \text{blockIdx.y} \times 16 + \text{threadIdx.y}, \quad c = \text{blockIdx.x} \times 16 + \text{threadIdx.x}$$

$$\text{sum}_K = \sum_{k=0}^{K-1} A[r \cdot K + k] \cdot B[k \cdot N + c], \quad Y[r \cdot N + c] = \alpha \cdot \text{sum}_K + \beta \cdot C_0[r \cdot N + c]$$

### 公式四问拆解

1. **Q1 它是什么（零幽灵符号）**：
   - `blockIdx.y`、`blockIdx.x` 是当前线程块在网格中的行块号与列块号；`threadIdx.y`、`threadIdx.x` 是当前线程在 `16×16` 线程块内的局部行号与列号；
   - `r * K + k` 是行主序矩阵 $A[M, K]$ 中第 $r$ 行第 $k$ 列的线性元素下标，`k * N + c` 是 $B[K, N]$ 中第 $k$ 行第 $c$ 列的线性下标（均以元素个计，不是字节数）；
   - `sum` 是单个线程私有的累加寄存器，源码中用 `fmaf` 执行 FMA（Fused Multiply-Add，融合乘加）。
2. **Q2 为什么这样设计（反面推演）**：
   - **为什么 `blockIdx.x` 对应列 $c$、而不是行 $r$？** 因为 GPU（Graphics Processing Unit，图形处理器）硬件把 `threadIdx.x` 连续的 32 个线程绑成同一小队执行。当 `c` 随 `threadIdx.x` 连续递增时，同一排线程在同一 $k$ 步访问的 `B[k*N + c]` 在物理显存里刚好紧密相邻，能够触发硬件合并访存；如果把 `x/y` 对调，相邻线程会跳着跨行读 $B$，带宽暴跌。
   - **如果把 `size_t(r) * K + k` 改成普通 32 位 `int` 乘法会怎样？** 面对几十亿元素的大矩阵，`int` 乘法会悄无声息地溢出变成负数下标，直接越界崩溃。
   - **如果把输出 `Y` 本身当成 `C0` 反复传入会怎样？** 重复基准采样时每轮都在旧输出上累加，破坏实验可比性。
3. **Q3 解决什么具体问题**：
   - 彻底解决“多线程如何无锁、无写冲突地覆盖任意非 16 整除尺寸矩阵”的正确性基准问题；边缘超出 $M$ 或 $N$ 的多余线程通过 `if (r >= M || c >= N) return;` 安全早退，且写回时用 `beta == 0 ? 0.f : beta * C[...]` 避免 $\beta=0$ 时多余读取 $C_0$。
4. **Q4 两组对比手算表**：

| 对比维度 | 标准小例（$A[2,3]\times B[3,2]$，线程 `(y=0,x=0)` 与 `(y=0,x=1)`） | 边界越界案例（同一 `16×16` 块中的线程 `(y=0,x=2)` 与 `(y=5,x=0)`） |
| --- | --- | --- |
| 坐标计算 `(r, c)` | `(0,0)` 与 `(0,1)`，均满足 $r<2$ 且 $c<2$ | `(0,2)` 满足 $c \ge N$；`(5,0)` 满足 $r \ge M$ |
| 沿 $K$ 访问下标 | 线程 `(0,0)` 读 $A$ 偏移 `0,1,2`、$B$ 偏移 `0,2,4`；线程 `(0,1)` **再次重读** $A$ 偏移 `0,1,2`、$B$ 偏移 `1,3,5` | 直接命中 `if (r >= M || c >= N) return;` 提前退出，不发任何显存读写 |
| 逐步累加过程 | 线程 `(0,0)`：`0 → +1×1=1 → +2×0=1 → +3×1=4`；线程 `(0,1)`：`0 → +1×0=0 → +2×1=2 → +3×1=5` | 无计算，保护矩阵尾外内存安全 |
| 暴露的瓶颈 | 相邻两个线程把 $A$ 第 0 行 `[1,2,3]` 从 HBM（High Bandwidth Memory，高带宽显存）原封不动各读了一遍 | 提醒读者：V0 能早退是因为没有块屏障，切勿照搬到 V1 |

## 执行流与易混点

### 硬件执行流

实际分发链为 `lab_gemm` $\to$ `gemms[0]` $\to$ `gemm_0` $\to$ `naive`（位于 [kernel.cu](kernel.cu)）：

| 执行阶段 | 硬件主体层级 | 具体操作的数据与用途 | 并发与资源说明 |
| --- | --- | --- | --- |
| 1. 网格切分 | 主机端 `gemm_0` | 按 `ceil_div(N,16) × ceil_div(M,16)` 启动线程块，每块 `dim3(16,16)` 共 256 线程 | 默认流异步提交，设备指针仅借用 |
| 2. 坐标定位与早退 | 每个 CUDA（Compute Unified Device Architecture，统一计算设备架构）线程 | 计算唯一输出坐标 `(r, c)`，越界线程立即结束 | 无需共享内存（`SHARED: 0 B`），每线程仅占 37 个寄存器 |
| 3. 串行点积循环 | 每个有效线程 | 在私有寄存器 `sum` 中执行 $K$ 次 `fmaf`，每次直接从全局显存读 1 个 $A$、1 个 $B$ | 线程间零数据交换，每线程独立写回自己的 `Y[r*N+c]` |
| 4. 缩放写回与清理 | 有效线程与主机 `Buffer` | 完成 `alpha * sum + beta * C0` 写回后，主机事件同步并靠 RAII（Resource Acquisition Is Initialization，资源获取即初始化）析构释放显存 | 保证输入 `A/B/C0` 全程只读不被改写 |

### 易混边界辨析

| 容易混淆的概念 | 精准边界辨析 |
| --- | --- |
| `dim3(16, 16)` 是 `16+16=32` 线程吗？ | **不是**。二维线程块的总线程数是乘积 $16 \times 16 = 256$ 线程。 |
| 源码里的 `r*K+k` 是字节地址吗？ | **不是**。它是 `float` 元素偏移量；C++ 指针算术会自动乘以 `sizeof(float)=4` 字节。 |
| 为什么本版能直接 `return`，V1 就不行？ | 本版没有任何 `__syncthreads()` 块屏障，早退线程不欠别人共享数据；V1 以后必须等全块 256 线程到齐同步，早退会导致永久死锁。 |

## 交互演示导览

打开 [naive-gemm-tutor.html](naive-gemm-tutor.html)，你可以在三个视图中深度体验 V0 的运行原理：

- **原理与参数透视**：对比教室抄乘法表类比与 `256×256×256` 场景下的三千多万次重复读取账本。
- **交互仿真实验室**：点击任意 `(r, c)` 线程格，实时看到该线程如何高亮扫描 $A$ 的一行与 $B$ 的一列、私有寄存器 `sum` 逐步累加以及“重复读取红牌计数器”一路飙升。
- **对比与避坑指南**：切换“对调 `x/y` 轴”“写错 $B$ 转置下标”“早退陷阱”等反面故障卡片，对照历史实测数据。

## 实验因果归因

数据摘自 [完整输出记录](../../reports/2026-11-01-delivery-correctness.json)、[基准原始记录](../../reports/2026-11-01-delivery-benchmark.json) 与 [资源账本](../../reports/2026-11-01-delivery-resources.txt)（测试卡：`RTX 5080 Laptop GPU`，`sm_120`，60 个 SM（Streaming Multiprocessor，流式多处理器））：

| 观测指标 | 历史实测数值 | 科学因果归因与诚实边界 |
| --- | :---: | --- |
| 正确性校验（27 项尺寸） | 最大绝对误差 `9.0944342e-06` | `fmaf` 单次舍入与 64 位 CPU 参考的累加顺序差异处于 FP32（Single-Precision Floating-Point，32 位单精度浮点数）正常容差内，详查 [verify.py](../../tests/verify.py) 与 [本轮报告](../../reports/2026-11-02-beginner-style.md) |
| `[256, 256, 256]` 中位耗时 | `0.031392 ms`（5 轮 × 10 次） | 虽然源码发出 3,355 万次全局读，但 `256×256` 的 $A, B$ 合计仅 512 KB，大量重复读被现代显卡庞大的 L2 缓存被动兜住，因此小尺寸下没有立刻慢成灾难；矩阵放大到 4096 撑爆 L2 后会急剧恶化 |
| 编译资源账本 | `REG: 37`，`SHARED: 0 B`，`LOCAL: 0` | 每个线程只维护坐标与 1 个 `sum`，极度省资源，但算术强度极低 |
| 动态安全检查边界 | 未通过初始化 | 原实验在 WSL（Windows Subsystem for Linux，Windows 下 Linux 子系统）的 WDDM（Windows Display Driver Model，Windows 显示驱动模型）环境下动态内存/竞争/屏障检查初始化失败，详见 [reports/README.md](../../reports/README.md) 与 [SCOPE.md](../../SCOPE.md) |

## 源码导航索引

| 文件与行段 | 模块职责 | 上游与扩展参考 |
| --- | --- | --- |
| [kernel.cu](kernel.cu) 第 15–31 行 | 核函数 `naive`：二维坐标映射、越界早退、`K` 轴 `fmaf` 点积与 `alpha/beta` 写回 | 对应 [AIInfraGuide 4.1](https://github.com/caomaolufei/AIInfraGuide/blob/c09d316f677a3f0111d5a218da6f120bf527c40e/docs/guides/%E6%A8%A1%E5%9D%97%E4%BA%8C-CUDA%E7%BC%96%E7%A8%8B%E4%B8%8E%E7%AE%97%E5%AD%90%E4%BC%98%E5%8C%96/4.1-CUDA%20GEMM%E7%AE%97%E5%AD%90%E6%80%A7%E8%83%BD%E4%BC%98%E5%8C%96.md) §3 朴素实现 |
| [kernel.cu](kernel.cu) 第 36–41 行 | 启动函数 `gemm_0`：计算 `ceil_div` 网格并启动 `16×16` 线程块 | 固定来源锚点见 [SOURCE.json](../../SOURCE.json) |
| [common/api.cu](../../common/api.cu) 与 [tests/lab.py](../../tests/lab.py) | 主机端输入校验、设备显存分配与 `lab_gemm` 统一分发入口 | 基础硬件术语查阅 [执行与内存](../../common/执行与内存.md) |

## 运行与下一步

先按 [构建说明](../../README.md#构建运行) 生成共享库，在仓库根目录运行：

```bash
cd /home/alibaba/projects/mlsys-learning-lab
.venv/bin/python cuda_kernels/tests/demo.py --family gemm --version 0
.venv/bin/python cuda_kernels/tests/verify.py --group gemm
.venv/bin/python cuda_kernels/tests/benchmark.py --family gemm --version 0 --trials 5 --warmup 10 --iters 10
```

- **下一步**：V0 暴露了相邻线程反复重读同一行 $A$ 与同一列 $B$ 的致命浪费。进入 [版本V1-线程块分块](../版本V1-线程块分块/README.md)，让全块 256 个线程合力把一小片数据搬上共享内存公共盘。
- **回到总览**：[矩阵乘法优化路线图](../README.md) · [原文来源清单](../../SOURCE.json)。
