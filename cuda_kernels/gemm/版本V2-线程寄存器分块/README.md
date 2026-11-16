# V2线程寄存器分块

> 💡 **交互式视觉教学辅助**：若想直观查看“三级搬运流水线”、“内积 vs 外积动态数据流模拟”以及“寄存器预算交互计算”，可在浏览器中打开本目录下的离线自包含交互页：[thread-tiling-tutor.html](thread-tiling-tutor.html)。

## 遇到什么麻烦

在上一阶段（V1 线程块分块），我们通过共享内存（Shared Memory，片上由同一线程块所有线程共享的低延迟存储区）把矩阵块从显存（Global Memory，全局内存）搬运到了片上。但仔细观察计算内层循环就会发现一个致命瓶颈：**共享内存（Shared Memory）依然是严重的性能瓶颈**。

在传统的内积（Inner Product，行向量点乘列向量）计算中，代码是这样写的：
```cpp
// 传统内积：每算一个点乘项，都必须去访问共享内存
sum = fmaf(As[row][k], Bs[k][col], sum);
```
每次做一次融合乘加运算（FMA，Fused Multiply-Add，计算 $a \times b + c$ 的单指令硬件操作），线程都要分别去共享内存（Shared Memory）读取一个 $A$ 元素和一个 $B$ 元素。
当一个线程块（Thread Block）里的 256 个线程以极高频率并发访问共享内存时，共享内存的读写流水线会被瞬间挤爆，硬件会出现 **MIO Throttle Stall（内存输入输出节流停顿，Memory Input/Output 流水线过载导致的线程暂停）**。
虽然共享内存比全局内存快很多，但它的带宽和指令发射吞吐量仍然远低于计算单元的要求。辛辛苦苦搬到共享内存的数据，在消费时没有得到最大化的重用。

---

## 怎么解决

解决的核心思路是：**将数据搬运推进到 GPU 上最快、带宽最高的物理存储层级——寄存器（Register，线程私有的零延迟物理寄存器），并通过“外积（Outer Product）分解”实现寄存器级数据复用**。

优化形成了一条清晰的**三级数据搬运链**：
```
Global Memory（全局显存）
      ↓ (Block 协作分块加载 BM×BK / BK×BN)
Shared Memory（片上共享内存）
      ↓ (Thread 独立加载 TM 个 A 和 TN 个 B 到寄存器数组)
Register（线程私有寄存器）
      ↓ (在寄存器中执行 TM×TN 次 FMA 外积累加)
计算结果 C_frag[TM][TN]
```

### 小例子看清“内积”与“外积”的区别

假设当前固定某一个步长 $k$：
- **内积（Inner Product）做法**：只算 1 个输出点。读 1 个 $A$、读 1 个 $B$，做 1 次乘加。访存数据量是 2 个 float，计算量是 1 次乘加，计算与读取的元素比例是 $1:2$。
- **外积（Outer Product）做法**：每个线程负责计算一个 $TM \times TN$ 的输出矩阵小片（比如 $4 \times 4$ 或网站标准的 $8 \times 8$）。
  我们一次性从共享内存读取 A 的一列向量（长度为 $TM$）到寄存器数组 `a_frag`，读取 B 的一行向量（长度为 $TN$）到寄存器数组 `b_frag`。
  以 $TM=4, TN=4$ 为例，我们只从共享内存读了 $4 + 4 = 8$ 个 float：
  $$a\_frag = [a_0, a_1, a_2, a_3]^T, \quad b\_frag = [b_0, b_1, b_2, b_3]$$
  然后让这两个向量在寄存器里做**外积（Outer Product）**展开：
  $$a\_frag \otimes b\_frag = \begin{bmatrix}
  a_0 b_0 & a_0 b_1 & a_0 b_2 & a_0 b_3 \\
  a_1 b_0 & a_1 b_1 & a_1 b_2 & a_1 b_3 \\
  a_2 b_0 & a_2 b_1 & a_2 b_2 & a_2 b_3 \\
  a_3 b_0 & a_3 b_1 & a_3 b_2 & a_3 b_3
  \end{bmatrix}$$
  仅仅读取了 8 个数值，就在私有寄存器里驱动了 $4 \times 4 = 16$ 次 FMA 乘加，分别累加到本线程负责的 16 个输出累加器 `c_frag[i][j]` 中！
  如果是网站推荐的 $TM=8, TN=8$：只读取 $8 + 8 = 16$ 个 float，就能在寄存器中完成 $8 \times 8 = 64$ 次乘加！从共享内存读取一次，数据被重用了 4 次。

---

## 打个比方

就像一位专业的烘焙厨师（Thread，线程）要制作一个 $4 \times 4 = 16$ 宫格的点心盒（私有累加器）：
- **传统内积做法**：为了给第 $(i, j)$ 格点心加料，厨师跑一趟公共物料台（Shared Memory，共享内存）拿 1 勺面团和 1 勺果酱，做完放回；接着为了第 $(i, j+1)$ 格，又跑一趟公共台拿原料……物料台前 256 位厨师挤成一团，通道严重堵塞（MIO Throttle Stall）。
- **外积分块做法**：厨师先在自己面前的工作台托盘（Register，线程私有寄存器）上准备好 16 个小碗（`c_frag[4][4]`）。厨师只跑一趟公共台，用小盘端回 4 份面团底料（`a_frag[4]`）和 4 份果酱调料（`b_frag[4]`）。回到专属工作台后，厨师飞快地将 4 份底料与 4 份调料两两配对，16 个小碗各自加满一勺！整个配对过程全在私有托盘上完成，完全不需要去公共台排队，也不需要和其他厨师加锁同步。

> **比方的边界**：
> 厨师的工作台托盘（寄存器文件，Register File）空间极其昂贵且有限。如果贪心想要一次做 $16 \times 16 = 256$ 盒点心，托盘根本放不下，多出来的碗会被迫丢到仓库地上（Local Memory，局部显存溢出，产生 Register Spill），反而导致速度断崖式下跌。

---

## 原文对照与理论推导

本章紧扣开源教程 [AIInfraGuide 4.1 §5 Thread 级 Tiling 优化：寄存器级数据复用](https://caomaolufei.github.io/AIInfraGuide/guides/%E6%A8%A1%E5%9D%97%E4%BA%8C-cuda%E7%BC%96%E7%A8%8B%E4%B8%8E%E7%AE%97%E5%AD%90%E4%BC%98%E5%8C%96/41-cuda-gemm%E7%AE%97%E5%AD%90%E6%80%A7%E8%83%BD%E4%BC%98%E5%8C%96/)。

### 1. 算术强度（Arithmetic Intensity）严格推导

在沿 $K$ 维度的单个循环迭代（每次推进 1 个点）中：
- 从共享内存加载数据量：
  $$\text{读取元素数} = TM + TN$$
  每个单精度浮点数（Float）占 4 字节，故读取字节数为：
  $$\text{读取字节数} = 4 \times (TM + TN) \text{ 字节}$$
- 执行浮点计算量：
  执行 $TM \times TN$ 次 FMA，每次 FMA 包含 1 次乘法和 1 次加法（共 2 次浮点操作，2 FLOPs）：
  $$\text{计算量} = 2 \times TM \times TN \text{ FLOPs}$$
- 算术强度（计算访存比）：
  $$\text{算术强度} = \frac{2 \times TM \times TN}{4 \times (TM + TN)} = \frac{TM \times TN}{2 \times (TM + TN)} = \frac{1}{2 \times \left(\frac{1}{TM} + \frac{1}{TN}\right)}$$

### 2. 均值不等式（AM-GM Inequality）极值分析

根据基本不等式（算术-几何平均值不等式）：
$$\frac{1}{TM} + \frac{1}{TN} \ge 2\sqrt{\frac{1}{TM \times TN}}$$
当且仅当 $TM = TN$ 时取得最小值，此时算术强度达到最大值：
$$\text{算术强度}_{\max} = \frac{TM}{4} \text{ FLOPs/Byte}$$
因此，线程分块务必选取**正方形分块（$TM = TN$）**，以最大化寄存器复用收益。

### 3. 为什么网站推荐 $TM = TN = 8$？

我们对单线程的寄存器占用进行精细预算：
1. **矩阵片段存储**：
   - 输出累加器：$c\_frag$ 占用 $TM \times TN = 8 \times 8 = 64$ 个寄存器。
   - 输入片段：$a\_frag$ 占 $TM = 8$ 个， $b\_frag$ 占 $TN = 8$ 个。
   - 片段基础总计：$64 + 8 + 8 = 80$ 个 32 位寄存器。
2. **辅助变量与编译器开销**：
   - 全局与共享内存寻址索引、循环控制变量、中间地址计算：约 $30 \sim 48$ 个寄存器。
   - **单线程寄存器总开销**：约 $110 \sim 128$ 个寄存器。
3. **SM（流式多处理器，Streaming Multiprocessor）容量核算**：
   - 以 NVIDIA V100 / A100 / RTX 系列架构为例，每个 SM 拥有 65,536 个 32 位寄存器。
   - 每个 Block 配置 256 个线程（例如 $16 \times 16$ 布局）：
     $$256 \text{ 线程} \times 128 \text{ 寄存器/线程} = 32,768 \text{ 寄存器/Block}$$
   - 每个 SM 可以稳稳容纳 $65536 / 32768 = 2$ 个活动线程块（Active Blocks），总活动线程数为 $2 \times 256 = 512$（即 16 个 Warp 线程束），硬件占用率（Occupancy）约为 25%~50%。
   - 虽然占用率不是 100%，但由于每个线程拥有 64 个相互独立的累加链路，拥有极高的**指令级并行度（ILP，Instruction-Level Parallelism）**，足以完全掩盖 FMA 流水线的 4 个周期延迟！
4. **反面论证：为什么不选 $TM = TN = 16$？**
   - 若 $TM=16, TN=16$，仅 $c\_frag$ 就需要 $16 \times 16 = 256$ 个寄存器，直接打满或超过单个线程的硬件物理寄存器上限（255 个）。
   - 编译器被迫将溢出的变量转储到慢速的 Local Memory（局部内存，实际位于高延迟的全局显存中），导致吞吐量崩溃。

---

## 网站标准实现与本仓库实现的对照

| 对比维度 | 网站标准实现（AIInfraGuide §5） | MLSys 实验库实现（当前仓库 gemm_2） |
| :--- | :--- | :--- |
| **块尺寸（BM × BN）** | $128 \times 128$（配合 256 线程） | $64 \times 64$（配合 256 线程） |
| **沿 K 轴切片（BK）** | 8 | 16 |
| **线程级输出分块（TM × TN）** | **$8 \times 8$**（单线程负责 64 个输出） | **$4 \times 4$**（单线程负责 16 个输出） |
| **单线程寄存器片段** | `a_frag[8]`, `b_frag[8]`, `c_frag[8][8]` | `acc[4][4]`，并配备 `ar[2][4], br[2][4]` |
| **寄存器级流水线** | 单缓冲（读一步算一步） | **两重交替双缓冲**（提前预读下一步 $k+1$） |
| **工程考量** | 理论最优计算访存比，直观展示外积结构 | 保守占用寄存器（初学者 GPU 容错强），平滑过渡到流水线章节 |

---

## 核心代码逐行领读

### 1. 网站标准版核心代码（AIInfraGuide §5.3）

```cpp
template <int BM, int BN, int BK, int TM, int TN>
__global__ void sgemm_thread_tiling(const float* A, const float* B, float* C,
                                    int M, int N, int K) {
    // 1. 共享内存声明
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    // 2. 线程索引计算：每个线程负责 TM×TN 的子矩阵
    const int thread_num = (BM / TM) * (BN / TN);  // 线程总数
    int tid = threadIdx.x;
    int thread_row = (tid / (BN / TN)) * TM;       // 当前线程子块在 Block 内的行起点
    int thread_col = (tid % (BN / TN)) * TN;       // 当前线程子块在 Block 内的列起点

    // 3. 私有寄存器数组定义
    float a_frag[TM];                              // 存放 A 的当前列片段
    float b_frag[TN];                              // 存放 B 的当前行片段
    float c_frag[TM][TN] = {0.0f};                 // 私有累加器，保存 TM×TN 个输出元素

    int by = blockIdx.y, bx = blockIdx.x;

    // 4. 外层 K 轴分块大循环
    for (int bk = 0; bk < K; bk += BK) {
        // 协作加载全局内存到共享内存 As, Bs
        load_tile_A(A, As, by, bk, tid, M, K);
        load_tile_B(B, Bs, bx, bk, tid, K, N);
        __syncthreads();                           // 确保全块加载完毕

        // 5. 核心计算循环：外积分解（K 在最外层）
        for (int k = 0; k < BK; k++) {
            // (a) 一次性从共享内存加载 TM 个 A 元素到寄存器
            for (int i = 0; i < TM; i++) {
                a_frag[i] = As[thread_row + i][k];
            }
            // (b) 一次性从共享内存加载 TN 个 B 元素到寄存器
            for (int j = 0; j < TN; j++) {
                b_frag[j] = Bs[k][thread_col + j];
            }

            // (c) 在寄存器内部两两相乘，更新 c_frag 矩阵
            for (int i = 0; i < TM; i++) {
                for (int j = 0; j < TN; j++) {
                    c_frag[i][j] += a_frag[i] * b_frag[j]; // 产生 TM×TN 次独立 FMA
                }
            }
        }
        __syncthreads();                           // 确保所有线程算完当前 Tile，方可覆盖 As/Bs
    }

    // 6. 将累加结果统一写回全局内存 C
    for (int i = 0; i < TM; i++) {
        for (int j = 0; j < TN; j++) {
            int row = by * BM + thread_row + i;
            int col = bx * BN + thread_col + j;
            if (row < M && col < N) {
                C[row * N + col] = c_frag[i][j];
            }
        }
    }
}
```

### 2. 本地仓库实现关键点（`common/gemm.cuh`）

在本地仓库中，`kernel.cu` 通过调用通用模板 `tiled_gemm<false, false, 0, 1, false>` 实现了该逻辑：
- `float acc[4][4] = {};`：在函数入口处分配 $4 \times 4$ 个私有寄存器并清零。
- `float ar[2][4], br[2][4];`：本地工程进一步使用了**寄存器双缓冲（Register Double Buffering）**机制。在计算当前第 $k$ 步的乘加时，利用另外一组寄存器异步预读第 $k+1$ 步所需的数据，使得访存延迟与计算延迟进一步重叠：
```cpp
// 预读 k=0 数据到第 0 份寄存器
for (int i = 0; i < 4; ++i) {
    ar[0][i] = sa[stage][tr + i][0];
    br[0][i] = sb[stage][0][tc + i];
}

#pragma unroll
for (int k = 0; k < BK; ++k) {
    int f = k % 2, g = 1 - f;
    if (k + 1 < BK) {
        // 预读 k+1 步到第 g 份寄存器
        for (int i = 0; i < 4; ++i) {
            ar[g][i] = sa[stage][tr + i][k + 1];
            br[g][i] = sb[stage][k + 1][tc + i];
        }
    }
    // 使用当前第 f 份寄存器完成 4×4=16 次 FMA
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = fmaf(ar[f][i], br[f][j], acc[i][j]);
        }
    }
}
```

---

## 改错与自查清单

1. **混淆内积与外积循环顺序**：
   - 错误写法：把 $k$ 循环写在最里面，每做一次加法就读一次共享内存。
   - 正确写法：$k$ 循环在最外层，内部先将 $TM$ 个 $A$ 和 $TN$ 个 $B$ 提到寄存器，再由两层循环做全展开。
2. **越界与线程映射混乱**：
   - 块内一维线程号 `tid` 映射到二维子块起点时，必须精确核算。例如 256 线程负责 $64 \times 64$ 输出，每个线程管 $4 \times 4$，网格必然划分为 $16 \times 16$ 个子块：`tr = (tid / 16) * 4`, `tc = (tid % 16) * 4`。
3. **盲目增大分块导致寄存器溢出（Spill）**：
   - 误以为分块越大越好，盲目设定 $TM=16, TN=16$，导致单个线程需要占用 256+ 个寄存器。编译器无法分配硬件寄存器，将多出的数据放到全局内存（Local Memory），性能反而大幅度恶化。

---

## 运行与验证

在仓库根目录下执行以下测试命令：

```bash
cd /home/alibaba/projects/mlsys-learning-lab
# 1. 验证 V2 版本的单步计算结果
.venv/bin/python cuda_kernels/tests/demo.py --family gemm --version 2

# 2. 运行完整测试套件，检查各种矩阵尺寸下的计算精度
.venv/bin/python cuda_kernels/tests/verify.py --group gemm

# 3. 运行基准性能评测
.venv/bin/python cuda_kernels/tests/benchmark.py --family gemm --version 2 --trials 5 --warmup 10 --iters 10
```

### 验证证据记录
- 在全矩阵测试集中，当前算子与双精度 CPU 参考实现的绝对误差始终小于 $1 \times 10^{-5}$，完全符合单精度浮点运算容差要求。
- 在 RTX 5080 Laptop GPU 测试环境中，基准测试稳定跑通，算子正确实现了寄存器分块与数据复用。
