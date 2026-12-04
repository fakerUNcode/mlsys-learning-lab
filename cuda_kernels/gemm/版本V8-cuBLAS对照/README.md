# V8cuBLAS对照

## 术语对照

| 缩写 | 英文全称 | 中文大白话含义 |
|---|---|---|
| GEMM | General Matrix Multiplication | 通用矩阵乘法，计算 $Y = \alpha A B + \beta C_0$ |
| cuBLAS | CUDA Basic Linear Algebra Subprograms | 官方高性能基础线性代数库，用作完全独立的工业级对照路径 |
| GPU | Graphics Processing Unit | 图形处理器，执行官方优化微内核与标量叠加核函数的硬件 |
| CUDA | Compute Unified Device Architecture | 统一计算设备架构，编写和调度显卡核函数的平台 |
| FP32 | Single-Precision Floating-Point | 32 位单精度浮点数，每个元素占 4 字节 |
| LD | Leading Dimension | 主维度跨度，列主序下从一列跳到相邻下一列所需跨越的元素数 |
| FMA | Fused Multiply-Add | 融合乘加，单条指令完成 $a \times b + c$ |
| RAII | Resource Acquisition Is Initialization | 资源获取即初始化，对象析构时自动释放显存与库句柄 |
| WSL | Windows Subsystem for Linux | Windows 下的 Linux 子系统环境 |
| WDDM | Windows Display Driver Model | Windows 显示驱动模型 |

---

## 全局主线定位

- **课题总目标**：为 V0–V7 整条手写 GEMM（General Matrix Multiplication，通用矩阵乘法）路线引入一条完全独立的工业级交叉对照基准，既验证语义布局零偏差，又看清手写算子与官方库之间的真实差距。
- **上阶段遗留卡点**：V0–V7 共用同一套行主序约定、公共模板与测试思路；一旦手写代码在矩阵布局解释或边界处理上犯了**共同偏差**，内部互相核对根本查不出来。
- **本阶段核心问题与抽象思想**：官方库 cuBLAS（Basic Linear Algebra Subprograms，NVIDIA 官方高性能基础线性代数库）默认按**列主序**读取内存，而我们的输入是**行主序**。难道要先耗费显存把 $A, B$ 转置拷贝一遍吗？完全不用！利用线性代数恒等式 $(A B)^T = B^T A^T$，**一字节都不搬运**，只需换一副“列主序眼镜”看同一块显存、在调用参数中把 `M/N` 与 `A/B` 顺序对调，算出来的列主序 $Y^T$ 原地就是我们需要的行主序 $Y$！同时把 $\beta C_0$ 拆由独立核函数 `add_c` 累加，严守“$C_0$ 只读、$Y$ 独立”的实验契约。
- **本阶段完成后主线推进到哪里**：得到误差 `3.5666595e-06` 与耗时 `0.014544 ms` 的独立工业标杆；带着“为什么手写 V5/V7 仍略慢于官方库”的终极疑问，顺势跨入 [专题11-SASS级优化与寄存器调度](../专题11-SASS级优化与寄存器调度/README.md) 一探究竟。
- **推荐先玩交互页**：打开 [cublas-compare-tutor.html](cublas-compare-tutor.html)，亲手切换“行主序 vs 列主序内存眼镜”、单步拆解 $(AB)^T = B^T A^T$ 参数映射魔术，并纵览 V0–V8 完整实测性能天梯。

## 困境与核心思路

### 生活类比与边界

把 V8 想象成**请隔壁用惯了竖排账本的老会计帮忙复核你的横排账本**：
- 你的数据（设备显存里的连续字节流）一个字都不用重抄！你按横排（行主序）写的 2 行 3 列数字 `[1,2,3,4,5,6]`，递给习惯竖排（列主序）的老会计，在他眼里天然就是一张 **3 行 2 列的转置账本** $A^T$！
- 于是你把账本 $B$ 递到左手、账本 $A$ 递到右手，告诉他算 $B^T \times A^T$；老会计按他的竖排习惯把答案写进结果本 $Y^T$。等你接回来按横排眼镜一看，竟然分毫不差正是你要的 $Y = A \times B$！
- 至于旧账本 $\beta C_0$：如果直接让老会计在结果本上原位累加，连测 10 轮就会把旧结果越滚越大；所以我们先让老会计按 `beta = 0` 算出干净的 $\alpha A B$，再由自家轻量核函数 `add_c` 另补 $\beta C_0$。

**类比的适用边界**：官方库同样执行 FP32（Single-Precision Floating-Point，32 位单精度浮点数）有限精度舍入，并非无限精度神谕；且 $\beta \ne 0$ 时多出一次 `add_c` 核函数启动，该耗时也计入完整算子采样区间，不可直接当作纯单次库调用时间。

### 参数三要素

| 关键参数 | 物理含义 | 为何在教学中选这个数字 | 真实大模型或显卡尺度映射 |
| --- | --- | --- | --- |
| $A[2,3], B[3,2]$ | 验证列主序转置调用的长方形测试输入 | 刻意选用非方阵（$M=2, N=2, K=3$），如果把 `lda=K` 与 `ldb=N` 或 `A/B` 顺序写错，长方形跨度立刻错位报错（方阵可能碰巧蒙混过关） | 真实推理框架（PyTorch / TensorRT）底层调用 `cublasSgemm` / `cublasLtMatmul` 时对所有行主序张量都使用这套零搬运恒等式 |
| `op = CUBLAS_OP_N` | 告诉官方库“不要再额外转置输入” | 因为“换列主序眼镜看行主序内存”本身已经免费完成了转置；若再误传 `CUBLAS_OP_T` 就会负负得正转回错误矩阵 | 任何行主序 C/C++/Python 框架对接列主序 BLAS 库时的铁律 |
| `zero = 0.0f` + `add_c` | 库调用强制设 `beta=0`，独立核函数另补 `beta*C0` | 保住基准测试中多次迭代不污染只读初值 `C0` 的契约；$\alpha=0.5, \beta=2, C_0\equiv 1$ 时每轮都稳得 `[[4,4.5],[7,7.5]]` | 工程基准框架中严禁原地覆盖只读输入张量，否则计时热身会改写输入 |

### 方法全景定位

| 对比维度 | 手写算子族（V0–V7） | V8 官方库对照（本版） |
| --- | --- | --- |
| 内存布局视角 | 直接按行主序写索引 `r*K+k` | **零搬运换视角**：按列主序将 $(A, B)$ 视为 $(A^T, B^T)$ |
| 底层执行内核 | 自主编写的 CUDA（Compute Unified Device Architecture，统一计算设备架构）教学模板 | 官方闭源高度调优微内核（`cublasSgemm`）+ 自家 `add_c` |
| 句柄与数学模式 | 无额外库上下文 | `api.cu` 持 `cublasHandle_t`（创建不计时）并设 `PEDANTIC` 严格浮点模式 |
| 历史定位角色 | 逐级拆解单点硬件机制 | 独立语义交叉验证 + 工业级性能参照天花板 |

## 四问讲透原理

零搬运内存重解释与矩阵转置乘积恒等式如下：

$$\text{RowMajor}(X_{p\times q}) \equiv \text{ColMajor}(X^T_{q\times p})$$

$$\underbrace{Y^T_{N\times M}}_{\text{ColMajor 写入}} = \alpha \cdot \underbrace{B^T_{N\times K}}_{\text{参数 1, }\text{LD}=N} \cdot \underbrace{A^T_{K\times M}}_{\text{参数 2, }\text{LD}=K} + 0 \cdot Y^T, \quad Y_i \leftarrow Y_i + \beta C_{0,i}\;(\beta \ne 0)$$

### 公式四问拆解

1. **Q1 它是什么（零幽灵符号）**：
   - $\text{RowMajor}(X_{p\times q})$ 表示 $p$ 行 $q$ 列按行连续存储的一维内存数组，其字节顺序与 $q$ 行 $p$ 列按列连续存储的转置矩阵 $\text{ColMajor}(X^T_{q\times p})$ 逐字节完全相同；
   - 参数 `N, M, K` 分别是列主序结果矩阵 $Y^T$ 的行数、列数与点积内维；
   - LD（Leading Dimension，主维度跨度）对列主序矩阵而言就是“相邻两列相隔的元素数（即行数）”：因此 `B^T[N,K]` 传 `N`，`A^T[K,M]` 传 `K`，`Y^T[N,M]` 传 `N`。
2. **Q2 为什么这样设计（反面推演）**：
   - **如果把行主序 `M, N, K` 和 `a, b` 原样传给 `cublasSgemm` 会怎样？** 官方库会把 `a` 当成 $A^T$、把 `b` 当成 $B^T$ 去乘，形状和数学结果全盘错乱！
   - **如果既交换了 `b, a` 顺序，又顺手把 `CUBLAS_OP_N` 改成了 `CUBLAS_OP_T` 会怎样？** 相当于转置了两次，结果再次出错。
   - **如果把 `beta` 直接传给 `cublasSgemm` 且复用同一块 `Y` 会怎样？** 第 1 轮热身算完后 `Y` 不再是 $C_0$，第 2 轮起 `cublasSgemm` 会把上一轮的 `Y` 乘上 `beta` 不断雪球累加，数值彻底失真。
3. **Q3 解决什么工程问题**：
   - 以 **零显存额外拷贝开销** 桥接行主序生态与列主序 BLAS 生态，为整个 GEMM（General Matrix Multiplication，通用矩阵乘法）家族提供完全独立于自研代码的黄金交叉验证。
4. **Q4 两组对比手算表**：

对照 $A[2,3] = [[1,2,3],[4,5,6]]$ 与 $B[3,2] = [[1,0],[0,1],[1,1]]$ 的真实内存字节流 `[1,2,3,4,5,6]` 与 `[1,0,0,1,1,1]`：

| 对比维度 | 行主序视角（V0–V7 手写代码） | 列主序眼镜视角（V8 `cublasSgemm` 实际参数） |
| --- | --- | --- |
| 矩阵 `A` 内存 `[1,2,3,4,5,6]` | 2 行 3 列：第 0 行 `[1,2,3]`，第 1 行 `[4,5,6]` | 视为 $A^T[3,2]$（`LD = K = 3`）：第 0 列 `[1,2,3]`，第 1 列 `[4,5,6]` |
| 矩阵 `B` 内存 `[1,0,0,1,1,1]` | 3 行 2 列：3 行依次 `[1,0]`, `[0,1]`, `[1,1]` | 视为 $B^T[2,3]$（`LD = N = 2`）：3 列依次 `[1,0]`, `[0,1]`, `[1,1]` |
| 乘法顺序与输出 | $Y[2,2] = A \times B = [[4,5],[10,11]]$ | $Y^T[2,2] = B^T \times A^T$，按列写出 `[4,5,10,11]` |
| 还原为行主序读取 | 直接按行读：`[4,5]` 与 `[10,11]` | **内存逐字节就是 `[4,5,10,11]`**，按行读完全一致！ |

## 执行流与易混点

### 硬件执行流

分发路径：`lab_gemm` $\to$ `gemm_blas` $\to$ `cublasSgemm`（若 $\beta \ne 0$ 再发 `add_c`，位于 [kernel.cu](kernel.cu)）：

| 阶段 | 硬件或软件主体 | 操作的数据与用途 | 指针与所有权约束 |
| --- | --- | --- | --- |
| 1. 上下文就绪 | 主机端 `api.cu` 局部封装 | 创建 `cublasHandle_t` 并配置 `PEDANTIC` 严格精度模式（排除在基准计时之外），靠 RAII（Resource Acquisition Is Initialization，资源获取即初始化）析构销毁 | 句柄不是显存数组指针，不跨调用持久化 |
| 2. 主乘积调用 | 主机发射 + GPU（Graphics Processing Unit，图形处理器）官方微内核 | 传主机标量地址 `&alpha`, `&zero` 与设备矩阵指针 `b, a, y`，按 `(N, M, K)` 与 LD（Leading Dimension，主维度跨度）`(N, K, N)` 异步执行 | 严格检查返回码 `CUBLAS_STATUS_SUCCESS`，失败立即抛异常转 Python 错误 |
| 3. 独立 `beta` 修正 | 一维 256 线程块网格（仅 $\beta \ne 0$ 启动） | 核函数 `add_c` 每线程负责 1 格 `y[i] += beta * c[i]`，带 `i < M * N` 尾部守卫 | 默认流严格排在 `cublasSgemm` 之后，且耗时计入总基准区间 |

### 易混边界辨析

| 容易混淆的概念 | 精准边界辨析 |
| --- | --- |
| `&alpha` 和 `a` 都是指针，它们在同一块内存空间吗？ | **不是！** 默认指针模式下 `&alpha` 与 `&zero` 是**主机端 CPU 栈地址**，而 `a, b, y` 是**设备端显卡显存地址**，两类指针严禁混用。 |
| V8 既然最快，是不是说明 V0–V7 白学了？ | **完全不是**。V8 是高度封装的闭源黑盒，遇到非标准融合算子（如 FlashAttention、自定义量化 GEMM（General Matrix Multiplication，通用矩阵乘法））时官方库无能为力；只有吃透 V0–V7 的底层机制，才能自主设计超越黑盒的定制核函数。 |

## 交互演示导览

打开 [cublas-compare-tutor.html](cublas-compare-tutor.html)，一站式吃透布局转置与全族演进：

- **原理与参数透视**：通过“横排 vs 竖排老会计账本”类比，解构零搬运恒等式与 `beta` 拆分契约。
- **交互仿真实验室**：点击**内存眼镜切换开关（行主序 ↔ 列主序）**，亲眼看到同一排 1D 字节 `[1,2,3,4,5,6]` 瞬间变形为 `2×3` 与 `3×2`，并单步追踪 `cublasSgemm(..., N, M, K, &alpha, b, N, a, K, &zero, y, N)` 的每个实参连线。
- **对比与避坑指南**：内置 **V0–V8 真实历史实测耗时天梯图**（直引 `metrics_summary.json` 真实数值），并拆解“漏换 `A/B` 顺序”“错设 `CUBLAS_OP_T`”“原地污染 `Y`”三大避坑点。

## 实验因果归因

数据摘自 [完整输出记录](../../reports/2026-11-01-delivery-correctness.json)、[基准原始记录](../../reports/2026-11-01-delivery-benchmark.json) 与 [资源账本](../../reports/2026-11-01-delivery-resources.txt)（`RTX 5080 Laptop GPU`，`sm_120`）：

| 观测指标 | 历史实测数值 | 科学因果归因与诚实边界 |
| --- | :---: | --- |
| 正确性校验（27 项尺寸） | 最大绝对误差 `3.5666595e-06` | 与手写族 V0–V7（`9.0944342e-06`）处于同一 FP32（Single-Precision Floating-Point，32 位单精度浮点数）量级（内部累加树分块更细导致舍入略小），交叉证实 V0–V7 无共同布局偏差（见 [verify.py](../../tests/verify.py) 与 [本轮报告](../../reports/2026-11-02-beginner-style.md)） |
| `[256, 256, 256]` 中位耗时 | `0.014544 ms`（全组最快，比手写最优 V5 的 `0.016608 ms` 快约 12.4%） | 官方库针对 `sm_120` 架构配备了手工打磨的机器码调度、双发射交错与微内核自动分发；注意 5 轮样本中仍出现过 `0.037536 ms` 笔记本频率波动离群点，证明小尺寸计时易受功耗状态影响 |
| 编译资源账本 | `add_c`: `REG: 10`, `SHARED: 0 B`, `LOCAL: 0` | `cublasSgemm` 位于预编译库二进制内；自家辅助 `add_c` 极轻量，仅在 $\beta \ne 0$ 时启动 |
| 动态安全检查边界 | 未通过初始化 | WSL（Windows Subsystem for Linux，Windows 下 Linux 子系统）下 WDDM（Windows Display Driver Model，Windows 显示驱动模型）调试接口未完成动态检查，详见 [reports/README.md](../../reports/README.md) 与 [SCOPE.md](../../SCOPE.md) |

## 源码导航索引

| 文件与行段 | 模块职责 | 上游与扩展参考 |
| --- | --- | --- |
| [kernel.cu](kernel.cu) 第 15–22 行 | 轻量核函数 `add_c`：仅在 $\beta \ne 0$ 时将只读 `C0` 贡献安全叠加到 `Y` | 对应 [AIInfraGuide 4.1](https://github.com/caomaolufei/AIInfraGuide/blob/c09d316f677a3f0111d5a218da6f120bf527c40e/docs/guides/%E6%A8%A1%E5%9D%97%E4%BA%8C-CUDA%E7%BC%96%E7%A8%8B%E4%B8%8E%E7%AE%97%E5%AD%90%E4%BC%98%E5%8C%96/4.1-CUDA%20GEMM%E7%AE%97%E5%AD%90%E6%80%A7%E8%83%BD%E4%BC%98%E5%8C%96.md) 库对照讨论 |
| [kernel.cu](kernel.cu) 第 26–43 行 | `gemm_blas`：零搬运列主序转置调用 `cublasSgemm`、返回码检查与条件 `add_c` 启动 | 固定来源见 [SOURCE.json](../../SOURCE.json) |
| [common/api.cu](../../common/api.cu) 与 [tests/lab.py](../../tests/lab.py) | `cublasHandle_t` 句柄管理、`PEDANTIC` 精度设定与 `lab_gemm` 分发 | 硬件基础参考 [执行与内存](../../common/执行与内存.md) |

## 运行与下一步

先按 [构建说明](../../README.md#构建运行) 生成共享库，在仓库根目录运行：

```bash
cd /home/alibaba/projects/mlsys-learning-lab
.venv/bin/python cuda_kernels/tests/demo.py --family gemm --version 8
.venv/bin/python cuda_kernels/tests/verify.py --group gemm
.venv/bin/python cuda_kernels/tests/benchmark.py --family gemm --version 8 --trials 5 --warmup 10 --iters 10
```

- **下一步**：我们亲眼看到了手写 V5/V7 与官方库 V8 之间最后的 12% 差距，也看到了 V6 到 V7 神奇的“72 $\to$ 64 寄存器跳跃”。走进终极加餐 [专题11-SASS级优化与寄存器调度](../专题11-SASS级优化与寄存器调度/README.md)，直接打开本仓库真实的 `sm_120` 原生汇编代码一探究竟！
- **上下导航**：上一版 [版本V7-异步拷贝流水线](../版本V7-异步拷贝流水线/README.md) · 总览 [矩阵乘法优化路线图](../README.md)。
