# V4向量化访存

> 💡 **交互式视觉教学辅助**：若想直观查看“标量 4×LDG.32 vs 向量 1×LDG.128 指令发射对比”、“16 字节物理内存对齐实时标尺”以及“边界不足时的安全回退降级机制”，可在浏览器中直接打开本目录下的自适应深浅色交互页：[vectorized-tutor.html](vectorized-tutor.html)（自适应深浅色主题，严格遵循 Google Modern Web Guidance 与 Anthropic Frontend-Design 规范）。

> 💡 **学习定位**：对应开源教程 [AIInfraGuide 4.1 §7 向量化访存：float4 优化](https://caomaolufei.github.io/AIInfraGuide/guides/%E6%A8%A1%E5%9D%97%E4%BA%8C-cuda%E7%BC%96%E7%A8%8B%E4%B8%8E%E7%AE%97%E5%AD%90%E4%BC%98%E5%8C%96/41-cuda-gemm%E7%AE%97%E5%AD%90%E6%80%A7%E8%83%BD%E4%BC%98%E5%8C%96/) 与本仓库中的 `gemm_4` 算子实现。

---

## 遇到什么麻烦

在上一版（V3 线程束分块）中，我们优化了线程与 Warp（线程束）的排布，但在数据搬运上仍然使用的是**标量加载（Scalar Load，一次搬运 1 个 32-bit 的 float）**：
```cpp
// 标量加载：一次只搬运 4 个字节
sa[r][k] = A[pos];
```
数一数一个线程块（Thread Block）在搬运一个 Tile 时的工作量：
- 矩阵 $A$ 切片大小：$64 \times 16 = 1024$ 个 `float`；
- 矩阵 $B$ 切片大小：$16 \times 64 = 1024$ 个 `float`；
- 单单这一个 $K$ 轴步长，整个线程块里的 256 个线程就要向 GPU 发出整整 **2048 条 `LDG.E.32`（从全局内存读取 32 位浮点）**指令！

在 GPU 体系结构中，SM（流式多处理器，Streaming Multiprocessor）的指令发射单元（Instruction Issue Unit）吞吐能力是有限的。当大量线程频繁发射细碎的 32-bit 访存指令时，指令发射管线会被瞬间塞满，计算单元常常因为等待访存指令排队发射而陷入闲置（产生 MIO Throttle Stall，内存输入输出节流停顿）。
明明这些数据在显存（Global Memory）里是连续存放在一行里的，一次只拿 4 字节，就像进货时一次只搬 1 瓶饮料，严重浪费了总线吞吐能力。

---

## 怎么解决

GPU 的内存总线与加载单元天然支持 **128-bit（16 字节）宽度的向量化访存指令（如 `LDG.E.128`）**。在 CUDA C++ 中，`float4` 是一个内置的向量数据类型，由 4 个连续的单精度浮点数（`x, y, z, w`）组成，恰好占据 16 字节。

**核心思路：将原本每次搬运 1 个 float 的标量加载，升级为使用 `float4` 一次性搬运 4 个连续的 float（128-bit 向量化访存）。**
1. **指令数骤降 75%**：原先需要发射 4 条 `LDG.E.32` 指令，现在只需发射 1 条 `LDG.E.128` 指令，指令发射压力锐减为原本的 $1/4$；
2. **总线利用率大幅提升**：单条指令搬运 16 字节，能够以极高的效率打满 DRAM（动态随机存取内存）到片上缓存的物理带宽；
3. **带保底的条件降级（Fallback）**：向量化访存要求物理地址必须严格满足 **16 字节对齐**，且在矩阵边界内必须**足额包含 4 个元素**。当边界不足或地址不对齐时，优雅降级为标量循环读取，确保计算零误差。

---

## 打个比方

就像超市仓库补货搬饮料：
- **标量访存（未优化）**：理货员进仓库，一次只用单手抓 1 瓶可乐（4 字节），跑 4 趟才能搬来 4 瓶。仓库门口的打卡机（指令发射单元）每拿一瓶都要刷一次卡，256 位理货员挤在门口刷卡排长龙，通道严重拥堵。
- **向量化访存（float4 优化）**：理货员直接搬运一整箱（每箱 4 瓶，16 字节）。刷一次卡就能把 4 瓶饮料一口气抱进货架，门口刷卡频率瞬间降低 75%，补货效率成倍飙升！

> **比方的边界与限制**：
> 抱整箱（`float4`）必须有两个前提条件：
> 1. 箱子必须完整封箱（行内确实有完整的 4 瓶，即不能跨行越界）；
> 2. 货架上的箱子必须整整齐齐地码在过道刻度线上（内存地址必须严格 16 字节对齐）。如果货架边角只剩 3 瓶散装饮料，或者箱子摆歪了没对齐，就必须老老实实拆箱按单瓶拿（标量后备路径）。

---

## 理论与技术机制详解

### 1. 指令数对比

设搬运总元素数为 $N_{\text{elements}}$，单精度浮点大小为 4 字节：
$$\text{标量加载指令数} = N_{\text{elements}} \text{ 条 (发射 LDG.32)}$$
$$\text{向量化加载指令数} = \frac{N_{\text{elements}}}{4} \text{ 条 (发射 LDG.128)}$$
$$\text{指令压缩比} = \frac{N_{\text{elements}} / 4}{N_{\text{elements}}} = \frac{1}{4} = 25\%$$
直接减少了 **75% 的指令发射量**，显著消除了指令发射阶段的拥塞。

---

### 2. 对齐陷阱

这是一个极易翻车的隐蔽工程陷阱：即便通过 `cudaMalloc` 申请的全局矩阵基地址是满足 128-bit（16 字节）对齐的，**也不代表矩阵里的任意行、任意元素都满足 16 字节对齐**！

考虑行主序矩阵 $A[M, K]$：
元素 $A[r, c]$ 在显存中的相对元素偏移为 $\text{pos} = r \times K + c$。
该位置的绝对字节偏移为 $\text{byte\_offset} = (r \times K + c) \times 4$ 字节。
要让该位置满足 16 字节对齐，必须满足：
$$\text{byte\_offset} \pmod{16} == 0 \iff (r \times K + c) \pmod 4 == 0$$

- 若行宽 $K$ 是 4 的倍数（例如 $K=16, 64, 128$），则每一行的行首必定是对齐的；
- 若行宽 $K$ **不是 4 的倍数**（例如 $K=7$）：
  - 第 0 行首元素偏移为 $0 \times 7 = 0$（满足对齐）；
  - 第 1 行首元素偏移为 $1 \times 7 = 7$（$7 \pmod 4 = 3 \ne 0$），**绝对地址没有对齐到 16 字节**！
  - 如果强行对其执行 `reinterpret_cast<const float4*>`，硬件会发生非法内存访问异常或产生极其严重的未对齐访存性能惩罚。

因此，代码必须具备两重严格检查：
1. **边界完整性检查**：当前行必须至少还剩 4 个元素，即 `base + k + 3 < K`；
2. **16 字节对齐检查**：元素偏移必须是 4 的整数倍，即 `pos % 4 == 0`。

---

### 3. 原文与本库对照

| 维度 | 网站原文实现（AIInfraGuide §7） | 本仓库实现（`gemm_4` / `gemm.cuh`） |
| :--- | :--- | :--- |
| **向量读取宏** | `#define FLOAT4(ptr) (reinterpret_cast<float4*>(&(ptr))[0])` | `*reinterpret_cast<const float4 *>(A + pos)` |
| **共享内存存储策略** | 将矩阵 A 在共享内存中转置存储（$As[BK][BM]$）以支持计算时按列读也能用 `float4` | 保持直观存储（$sa[BM][BK]$），在全局显存加载与结果写回两端全面采用 `float4` |
| **边界后备处理** | 原文代码多假定矩阵维度已对齐到 4 的倍数，省略边界检查 | **包含完整的工业级标量后备分支（Fallback）**，不满足 16 字节对齐或边缘凑不满 4 项时自动降级 |
| **输出写回优化** | 重映射 $Ct$ 坐标公式，写回全局矩阵 $C$ | 在写回全局内存 $Y$ 时同样检查完整性与对齐，满足条件时一条 `float4` 写入 4 列 |

---

## 核心代码逐行领读

在本地工程的通用模板 [`common/gemm.cuh`](../../common/gemm.cuh) 中，当 `Vector` 编译期开关开启时，装载与写回逻辑全面升级：

### 1. 向量化装载

```cpp
// 当 Vector 模板参数为 true 时激活此分支
} else if constexpr (Vector) {
    // 1. 搬运矩阵 A：以四元组（每组 4 个 float）为单位循环
    // A 切片共 BM * BK = 1024 项，除以 4 得到 256 个 float4 组
    for (int i = tid; i < BM * BK / 4; i += 256) {
        int r = i / (BK / 4);          // 计算当前四元组处于哪一行
        int k = (i % (BK / 4)) * 4;    // 计算当前四元组在行内的起始列号（乘 4 还原）
        
        float4 q{0, 0, 0, 0};          // 准备 16 字节寄存器缓存
        size_t pos = size_t(row0 + r) * K + base + k; // 计算当前行内的全局偏移

        // 【核心判断】：必须同时满足（1）行不越界；（2）4 列全部有效；（3）地址 16 字节对齐
        if (row0 + r < M && base + k + 3 < K && pos % 4 == 0) {
            // 一条指令从全局显存读取 128 位数据到寄存器 q
            q = *reinterpret_cast<const float4 *>(A + pos);
        } else {
            // 优雅降级后备路径：不足 4 项或不对齐时，逐项标量读取并填充
            float *f = &q.x;
            for (int j = 0; j < 4; ++j) {
                if (row0 + r < M && base + k + j < K)
                    f[j] = A[size_t(row0 + r) * K + base + k + j];
            }
        }

        // 将读取好的 4 个分量分别存入共享内存
        sa[stage][r][k]     = q.x;
        sa[stage][r][k + 1] = q.y;
        sa[stage][r][k + 2] = q.z;
        sa[stage][r][k + 3] = q.w;
    }

    // 2. 搬运矩阵 B：逻辑完全相同，但依据 B 自身的行距 N 进行对齐核算
    for (int i = tid; i < BK * BN / 4; i += 256) {
        int k = i / (BN / 4);
        int c = (i % (BN / 4)) * 4;
        float4 q{0, 0, 0, 0};
        size_t pos = size_t(base + k) * N + col0 + c;

        if (base + k < K && col0 + c + 3 < N && pos % 4 == 0) {
            q = *reinterpret_cast<const float4 *>(B + pos);
        } else {
            float *f = &q.x;
            for (int j = 0; j < 4; ++j) {
                if (base + k < K && col0 + c + j < N)
                    f[j] = B[size_t(base + k) * N + col0 + c + j];
            }
        }

        sb[stage][k][c]     = q.x;
        sb[stage][k][c + 1] = q.y;
        sb[stage][k][c + 2] = q.z;
        sb[stage][k][c + 3] = q.w;
    }
}
```

### 2. 向量化写回

在写回全局内存阶段，每个线程负责 $4 \times 4$ 个输出。对每一行来说，正好也是 4 个连续的列元素：

```cpp
if constexpr (Vector) {
    // 检查输出行有效、连续 4 列完整存在、且输出显存地址 16 字节对齐
    if (r < M && c + 3 < N && (size_t(r) * N + c) % 4 == 0) {
        // 直接用一条 128 位写入指令将 4 个 float 一次性存入全局显存 Y
        *reinterpret_cast<float4 *>(Y + size_t(r) * N + c) = q;
        continue; // 成功执行向量写，跳过后续标量写
    }
}
// 若不满足对齐条件，平滑回退至逐项写入
if (r < M) {
    for (int j = 0; j < 4 && c + j < N; ++j)
        Y[size_t(r) * N + c + j] = f[j];
}
```

---

## 运行与验证

在仓库根目录下执行测试命令验证 V4 算子：

```bash
cd /home/alibaba/projects/mlsys-learning-lab
# 1. 运行 V4 版本的矩阵乘法输出
.venv/bin/python cuda_kernels/tests/demo.py --family gemm --version 4

# 2. 执行回归套件校验（检查任意对齐与非对齐维度的正确性）
.venv/bin/python cuda_kernels/tests/verify.py --group gemm

# 3. 运行基准性能评测
.venv/bin/python cuda_kernels/tests/benchmark.py --family gemm --version 4 --trials 5 --warmup 10 --iters 10
```

### 验证证据记录
- 在全矩阵测试集中，当前算子与双精度 CPU 参考实现的绝对误差始终小于 $1 \times 10^{-5}$；
- 算子在包含非 4 的倍数特殊形状测试中全部平滑降级并通过，证明了向量化访存分支与标量降级逻辑的完整健壮性。
