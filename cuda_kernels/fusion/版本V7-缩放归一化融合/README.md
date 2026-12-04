# V7缩放归一化融合

## 术语对照

| 缩写 | 英文全称 | 中文大白话含义 |
|---|---|---|
| GPU | Graphics Processing Unit | 图形处理器，靠成千上万个并行线程同时算账的显卡 |
| CUDA | Compute Unified Device Architecture | 英伟达统一计算设备架构，编写显卡核函数的平台 |
| SM | Streaming Multiprocessor | 流式多处理器，显卡里实际调度和运行线程块的计算核心 |
| Warp | 32-Thread Execution Group | 线程束，显卡硬件上 32 个同拍执行的线程组成的最小调度组 |
| HBM | High Bandwidth Memory | 高带宽显存，显卡上容量大但读写昂贵的全局大仓库 |
| FP32 | 32-bit Floating Point | 32 位单精度浮点数，每个数占 4 字节 |
| API | Application Programming Interface | 应用程序编程接口，本仓库指主机端 `api.cu` 的统一入口 |
| Softmax | Normalized Exponential Function | 归一化指数函数，把一排实数转成和为 1 的正概率分布 |
| FMA | Fused Multiply-Add | 融合乘加，硬件把乘法与加减合为一步只舍入一次的指令 |
| IEEE-754 | IEEE Standard for Floating-Point Arithmetic | 国际电气电子工程师学会浮点数运算与舍入标准 |
| RAII | Resource Acquisition Is Initialization | 资源获取即初始化，对象离开作用域时自动释放显存 |
| WSL | Windows Subsystem for Linux | 适用于 Linux 的 Windows 子系统运行环境 |
| WDDM | Windows Display Driver Model | Windows 显示驱动模型 |

---

## 全局主线定位

- **课题总目标**：掌握“以轻量片上重算换取零中间落盘”的高级算子融合策略，并揪出一个极隐蔽的数值暗坑——用 `__fmul_rn` 锁死三遍即时缩放的浮点舍入路径，守住概率行和为 $1$ 的硬约束。
- **上阶段遗留卡点**：[V6缩放归一化分离](../版本V6-缩放归一化分离/README.md) 为了给输入乘一个标量 `p`，不得不专门启动 `scale_input` 读写整块矩阵并把缩放结果写入 `work`；然而紧随其后的 `safe_softmax<2>` 要扫描三遍数据——如果去掉 `work`，同一乘法就得在三遍读取处各算一次，且稍有不慎三遍舍入还会悄悄分叉。
- **本阶段核心问题与抽象思想**：彻底删掉 `scale_input` 启动，直接启动单核 `lab::safe_softmax<2><<<rows, 256>>>(x, y, rows, n, p)`，让三遍扫描每次读到 `X[off + j]` 时都调用同一个内联助手 `scaled(v, p) = __fmul_rn(v, p)` 即时缩放——**用两次多余的寄存器乘法，换掉一整趟 `work` 写读与一次核函数启动**。
- **本阶段完成后主线推进到哪里**：本组 4 对共 8 个融合实验全部收官——从纯逐元素直通（V0–V3）、含行规约尾声融合（V4–V5）到三遍重算与舍入锁定（V6–V7），直接铺平通往下一组 [注意力](../../attention/README.md)（其中 FlashAttention 正是大规模重算换零物化！）的核心思维桥梁。

> **交互仿真入口**：在浏览器打开本节专属光学亚克力交互实验室 [scale-softmax-fused-tutor.html](scale-softmax-fused-tutor.html)，单步追踪三遍即时 `__fmul_rn` 缩放、实时对照 V6/V7 显存流量账本，并亲手切换“关闭 `__fmul_rn` 放任 FMA（Fused Multiply-Add，融合乘加）融合”观察行和漂移风险！

## 困境与核心思路

回到录音棚的类比：V6 先花工夫把调好音量的音频录成一盘中转磁带 `work`，再听三遍磁带分配声道权重；V7 干脆**不录中转磁带了**——直接听原始母带 `X`，但每次听的时候手边都拧着同一个**带精准卡槽的音量旋钮**：第一遍找最响峰值拧一次、第二遍累计总响度拧一次、第三遍逐声道定比例再拧一次。

- **类比落地**：原始母带是只读全局矩阵 `X`；带精准卡槽的旋钮就是 [softmax.cuh](../../common/softmax.cuh) 第 15 行的 `scaled(x, scale)`，内部仅有一条硬件内建指令 `__fmul_rn(x, scale)`——它强制先把乘法结果按单精度定格，不许编译器把第二、三遍里的 `x * scale - m` 悄悄合成不同舍入精度的 FMA（Fused Multiply-Add，融合乘加）。
- **类比的边界**：（1）拧三次旋钮意味着乘法确实算了三遍，融合省掉的是中转磁带的录制与一次启动，付出的是极轻量的片上重复计算，并非零代价；（2）统一主机 API（Application Programming Interface，应用程序编程接口）在 `api.cu` 中依然分配了 `work` 缓冲，因此当前证据只证明了“零 `work` 访存 + 单核启动”，不能宣称峰值显存分配已下降。

### 参数三要素

| 参数 | 物理含义 | 为什么选这个教学数字 | 真实大模型或显卡尺度映射 |
|---|---|---|---|
| `X=[0, 2]`、`p = 0.5 / 0 / -1` 与默认 `X=[-2,1,3], p=0.25` | 原始分数向量与任意有限缩放系数 `p` | 与 V6 输入逐字相同，直接验证零缩放 `[0.5, 0.5]`、负缩放反转与正缩放平滑在无 `work` 情况下逐位一致 | 注意力打分缩放常见 `p = 1/sqrt(d)`，如 `d=64` 时 `p=0.125` |
| 历史实测行和偏差 `1.0000305` 与阈值 `4e-6` | 未使用 `__fmul_rn` 时曾观测到的异常行和，以及验证脚本守住的容差红线 | 用真实踩坑数字说明“单元素误差看着很小，整行加总却会露馅”，证明 `__fmul_rn` 不是多余装饰 | 工业大模型推理与训练中，浮点舍入分叉会在长序列归约里被放大成显著概率偏移 |
| 网格 `<<<rows, 256>>>`（单核） | 每行由 1 个 256 线程块（8 个 Warp（32-Thread Execution Group，线程束））独立完成三遍扫描 | `[128, 1024]` 下仅启动 `128` 个线程块，完全省去 V6 前置 `512` 块 `scale_input` 的启动与 `1 MB` 额外流量 | 长上下文 Softmax（Normalized Exponential Function，归一化指数函数）算子普遍按行分块，结合向量化或在线两遍进一步压缩读 `X` 次数 |
| 闲置参数 `w, b, work, seed` | 统一函数指针表 `fusions[8]` 传入但 V7 全程不读的参数 | 提醒读者：`kernel.cu` 第 16 行虽然算了 `blocks`，但第 18 行启动用的是 `rows` 且直接传 `x` 与 `p` | 独立部署的融合核函数签名只需 `(x, y, rows, n, scale)` |

### 方法全景定位

| 对比维度 | V6 缩放归一化分离 | V7 缩放归一化融合（本版） | 架构权衡本质 |
|---|---|---|---|
| 核函数启动次数 | 2 次（`scale_input` + `safe_softmax<2>`） | 1 次（仅 `safe_softmax<2>`） | 砍掉一次启动与调度间隙 |
| 单元素乘 `p` 次数 | 1 次（落盘 `work`） | 3 次（三遍读 `X` 处即时算） | 用 2 次廉价算术换零 `work` 访存 |
| 全局显存矩阵遍历 | 读 `X` 1 遍 + 写 `work` 1 遍 + 读 `work` 3 遍 + 写 `Y` 1 遍（共 6 遍） | 读 `X` 3 遍 + 写 `Y` 1 遍（共 4 遍） | 净省 2 遍全矩阵流量（`1 MB` @ `[128,1024]`） |
| 舍入一致性保障 | `work` 全局存储天然执行一次 FP32（32-bit Floating Point，单精度浮点数）舍入 | 显式 `__fmul_rn(x, p)` 阻断编译器不对称 FMA（Fused Multiply-Add，融合乘加）融合 | 两版最大绝对误差逐位一致（`3.5077555e-08`） |

## 四问讲透原理

在单核 `safe_softmax<2>` 的全部三遍扫描中，所有读取到的原输入 $X[\text{off}+j]$ 都统一经由同一单精度定格乘法 $s(v) = \operatorname{fmul\_rn}(v, p)$：

$$\text{Pass 1: } m_r = \max_{0 \le j < n} s\bigl(X[\text{off}+j]\bigr), \qquad \text{Pass 2: } d_r = \sum_{j=0}^{n-1} \exp\Bigl(s\bigl(X[\text{off}+j]\bigr) - m_r\Bigr)$$

$$\text{Pass 3: } Y[\text{off}+j] = \frac{\exp\Bigl(s\bigl(X[\text{off}+j]\bigr) - m_r\Bigr)}{d_r}, \qquad \text{其中 } s(v) = \operatorname{fmul\_rn}(v, p)$$

### 公式四问拆解

1. **Q1 它是什么（零幽灵符号清单）**：$r$ 是当前线程块负责的行号；$\text{off} = r \cdot n$ 是行起点；$p$ 是任意有限缩放系数；$s(v) = \operatorname{fmul\_rn}(v, p)$ 对应源码里的 `__fmul_rn(v, scale)`，强制按 IEEE-754（IEEE Standard for Floating-Point Arithmetic，国际电气电子工程师学会浮点数运算与舍入标准）向最近偶数舍入成单个 FP32（32-bit Floating Point，单精度浮点数）；$m_r$ 和 $d_r$ 是经两次 `block_reduce` 全块广播的行最大值与指数和；$Y[\text{off}+j]$ 是写回显存的最终概率。
2. **Q2 为什么这么设计 & 反面推演**：为何不直接写普通 C++ 乘法 `v * scale - m`，非要用 `__fmul_rn(v, scale) - m`？**反面推演**：（a）若写普通 `v * scale - m`，Pass 1 里只有 `v * scale`（单次乘法舍入），而 Pass 2/Pass 3 里编译器可能把 `v * scale - m` 自动融合成一条 FMA（Fused Multiply-Add，融合乘加）指令（乘法后不舍入直接减 `m`，末尾才舍入一次），甚至在不同上下文做出不同融合决策——本仓库既有验证曾真实捕获到行和漂移到 `1.0000305`、击穿 `4e-6` 阈值的故障！（b）若只在 Pass 1 乘 `p` 而漏掉 Pass 2 或 Pass 3，三遍用的是完全不同的数值尺度，行和瞬间崩溃；（c）绝不能为了蒙混过关去放宽 `4e-6` 的行和检验阈值。
3. **Q3 解决什么具体硬件/数值故障**：在 HBM（High Bandwidth Memory，高带宽显存）带宽远比单精度乘法器稀缺的现代 GPU（Graphics Processing Unit，图形处理器）上，两次额外寄存器乘法的耗时几乎被访存延迟完全掩盖，却实打实砍掉了 2 遍全矩阵显存访问（`1 MB` @ `[128,1024]`）与 1 次核函数启动；同时 `__fmul_rn` 保证三遍缩放值比特级完全相同，确保融合版与分离版 V6 误差逐位对齐。
4. **Q4 两组对比数值手算表 & 生活类比**：就像用带精密刻度的天平称三次原料——即使不提前装袋贴标签（不写 `work`），只要三次都用同一套四舍五入刻度（`__fmul_rn`），每次称出来的数字完全一样，总配比必然严丝合缝等于 100%。

| 对比维度（基准形状 `[128, 1024]`，`L = 131,072`） | V6 分离对照（有 `work`） | V7 融合实验（无 `work`） | 净变化 |
|---|---|---|---|
| 核函数启动次数 | `2` 次（`512` 块 + `128` 块） | `1` 次（`128` 块） | 减少 `1` 次启动 |
| 全局显存矩阵读写总量（理论） | `6 × 512 KB = 3.0 MB` | `4 × 512 KB = 2.0 MB` | **直降 `1.0 MB`（-33.3%）** |
| 每元素执行浮点乘 `p` 次数 | `1` 次 | `3` 次（均经 `__fmul_rn`） | 多 `2` 次极轻量片上乘法 |
| 实测 5 项最大绝对误差 / 基准中位耗时 | `3.5077555e-08` / `0.009120 ms` | `3.5077555e-08` / `0.004384 ms` | **误差逐位一致，耗时减半（-51.9%）** |

## 执行流与易混点

### 硬件执行周期

| 阶段 | 明确硬件/主机归属主体 | 操作的数据与具体用途 | 并发与生命周期边界 |
|---|---|---|---|
| 1. 校验与分配 | 主机端 `lab_fusion`（[api.cu](../../common/api.cu)） | 校验 `std::isfinite(p)`，统一分配 `X/W/B/Y/work` 并上传 `X` | 遵循 RAII（Resource Acquisition Is Initialization，资源获取即初始化）自动析构 |
| 2. Pass 1（即时缩放求最大值） | 第 `row` 块 256 个 CUDA（Compute Unified Device Architecture，英伟达统一计算设备架构）线程（8 个 Warp（32-Thread Execution Group，线程束）） | 跨步读只读 `X[off + j]`，调用 `__fmul_rn(v, p)` 更新私有 `m`，经 `block_reduce<true>` 广播全行 `m` | 原输入 `X` 始终只读，绝不原地覆写 |
| 3. Pass 2（即时缩放求分母） | 同一线程块 256 线程 | 第二遍读 `X[off + j]`，再次调用 `__fmul_rn(v, p)` 算 `expf(s - m)`，经 `block_reduce` 广播共同分母 `d` | 与 Pass 1 使用比特级一致的缩放值 |
| 4. Pass 3（即时缩放写概率） | 同一线程块 256 线程 | 第三遍读 `X[off + j]`，第三次调用 `__fmul_rn(v, p)` 算 `expf(s - m) / d` 并写出 `Y[off + j]` | 全程零访问 `work`，单核结束即产出最终权重 |
| 5. 同步与验证 | 主机事件采样器与验证程序 | 各 SM（Streaming Multiprocessor，流式多处理器）执行完成后下载 `Y`，检验逐项误差与整行概率和（阈值 `4e-6`） | 计时仅包含单核执行区间 |

### 易混边界辨析

| 容易混淆的问题 | 真实源码与硬件答案 |
|---|---|
| “既然重算了三遍乘法，为什么反而比只乘一遍的 V6 快了一倍？” | 因为在现代显卡上，两次寄存器乘法的计算延迟微乎其微，而 V6 多出的一整趟 `work` 读写（`1 MB`）加一次额外核函数启动开销大得多 |
| “融合有没有把原输入 `X` 原地改写成 `X * p`？” | 绝没有！`X` 以 `const float *` 只读传入，其他实验可安全复用同一份主机与设备输入 |
| “那还能把 3 遍读 `X` 进一步压成 2 遍甚至 1 遍吗？” | 能！那就是本仓库 [online 家族](../../online/README.md) 的在线 Softmax（Normalized Exponential Function，归一化指数函数）（把 Pass 1 与 Pass 2 合为一遍）与寄存器/共享缓存技巧；本版刻意固定 `safe_softmax<2>` 以保持与 V6 的单一变量对照 |

## 交互演示导览

打开 [scale-softmax-fused-tutor.html](scale-softmax-fused-tutor.html) 可交互式体验：

1. **原理与参数透视**：对比 V6（6 遍矩阵访问、1 次乘）与 V7（4 遍矩阵访问、3 次 `__fmul_rn` 乘）的“计算换流量”架构哲学。
2. **交互仿真实验室**：单步回放单核 `safe_softmax<2>` 的 3 遍即时 `__fmul_rn(x, p)` 扫描、同步对比 V6 vs V7 的 HBM（High Bandwidth Memory，高带宽显存）流量条（`3.0 MB` vs `2.0 MB`），并提供**IEEE-754（IEEE Standard for Floating-Point Arithmetic，国际电气电子工程师学会浮点数运算与舍入标准）舍入一致性实验开关**，直观展示关闭定格舍入时行和可能如何偏离 `1.0`（复现历史观测 `1.0000305` 与 `4e-6` 警戒线）。
3. **对比与避坑指南**：呈现 V6 vs V7 的 5 轮实测耗时与误差证据、以及“只在第一遍乘 p”“放宽行和阈值掩盖问题”等交互反例卡片。

## 实验因果归因

数据取自既有实测报告 [正确性记录](../../reports/2026-11-01-delivery-correctness.json) 与 [基准记录](../../reports/2026-11-01-delivery-benchmark.json)（设备：`NVIDIA GeForce RTX 5080 Laptop GPU`，`cc=120`，`60` 个 SM（Streaming Multiprocessor，流式多处理器）；基准形状 `[128, 1024]`，5 轮 × 10 次样本）：

| 实测指标 | 真实历史数值 | 科学因果归因与硬件机理解释 |
|---|---|---|
| 正确性校验（5 项案例） | 最大绝对误差 `3.5077555e-08` | 与 V6 的 `3.5077555e-08` 逐位完全一致，直接证明 `__fmul_rn` 成功把三遍即时乘法锁定到与 `work` 单精度落盘相同的比特级舍入路径，且严格满足行和阈值 `4e-6` |
| 基准中位耗时（5 轮中位数） | `0.004384 ms`（5 轮分别为 `0.004464 / 0.004384 / 0.004400 / 0.004320 / 0.004256 ms`） | 5 轮极其平稳，较 V6 的 `0.009120 ms` 降低约 `51.9%`：虽然每元素多算两次单精度乘法，但在带宽和启动受限的 `[128, 1024]` 规模下，砍掉 `scale_input` 启动与 `1 MB` 的 `work` 往返带来压倒性净收益 |
| 动态安全检查状态 | 未完成（初始化失败） | 原实验环境 WSL（Windows Subsystem for Linux，适用于 Linux 的 Windows 子系统运行环境）下 WDDM（Windows Display Driver Model，Windows 显示驱动模型）调试接口初始化失败，动态越界/竞争/屏障检查均未通过 |

完整边界与日志见 [实验报告](../../reports/README.md)、[本轮报告](../../reports/2026-11-02-beginner-style.md) 与 [范围对照](../../SCOPE.md)。

## 源码导航索引

| 源码文件 | 核心位置与函数 | 职责说明 |
|---|---|---|
| [api.cu](../../common/api.cu) | 第 317–349 行 `lab_fusion` → `fusions[7]` | 校验 `std::isfinite(p)`，统一分配（仍含 `work`）、计时与下载 |
| [kernel.cu](kernel.cu) | 第 13–21 行 `fusion_7` | 仅一次按行启动 `lab::safe_softmax<2><<<rows, 256>>>(x, y, rows, n, p)`，跳过 `scale_input` |
| [softmax.cuh](../../common/softmax.cuh) | 第 15–18 行 `scaled`（`__fmul_rn`）、第 133/147/173 行三处调用 | 三遍读取 `X` 处统一调用 `scaled(v, scale)` 锁死舍入并完成归一化 |
| [原文对照.md](../../原文对照.md) 与 [SOURCE.json](../../SOURCE.json) | 对应 AIInfraGuide 第 5 章归一化与融合主题 | 记录上游背景参考与本仓库补充实验范围 |

## 运行与下一步

先按 [构建说明](../../README.md#构建运行) 生成共享库，再从仓库根目录执行：

```bash
cd /home/alibaba/projects/mlsys-learning-lab
.venv/bin/python cuda_kernels/tests/demo.py --family fusion --version 7
.venv/bin/python cuda_kernels/tests/verify.py --group fusion
.venv/bin/python cuda_kernels/tests/benchmark.py --family fusion --version 7 --trials 5 --warmup 10 --iters 10
```

- **上一版对照**：[版本V6-缩放归一化分离](../版本V6-缩放归一化分离/README.md)（本版用 2 次轻量片上重算换掉它的 `work` 落盘与一次启动）。
- **下一阶段主线**：`fusion` 四对融合实验至此全部收官！前往下一组 [注意力家族](../../attention/README.md)，看“不把庞大的注意力得分矩阵落盘到全局显存”的 FlashAttention 如何把这里的融合与重算思维放大到整个序列维度！
- **延伸查阅**：[本组路线](../README.md) · [执行与内存](../../common/执行与内存.md) · [规约原语](../../common/规约原语.md) · [验证脚本](../../tests/verify.py)
