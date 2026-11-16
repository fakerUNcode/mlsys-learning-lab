# T19 target-only 初始 benchmark：Qwen3-4B prefill / decode / 完整请求

> 2026-10-21 更新：容量/种子/输出速率与时间源已修复，完整三档 21 项复测通过，见[新报告](../2026-10-21-program-fixes.md)。以下为旧程序与旧时间的历史测量。

> 后续审阅更正：本文保留当时的原始记录与分析；当前结论以[学习材料审阅](../2026-10-20-beginner-notes-review.md)为准。T18 真实采样变换未接入，原通过数量不能覆盖这项遗漏；T19 的贪心数据保留，但计时边界、缓存终长与瓶颈推断须按重写章节收窄解释。

## 问题

T18 建立了语义正确的 target runner（缓存、采样、停止契约），但没有任何速度与显存数据。阶段 3 要回答"推测解码是否加速"，前提是先知道 target-only 自己跑多快、瓶颈在哪、显存还剩多少。本实验回答三件事：

1. prefill、decode、完整请求三种口径各自的时间量级与吞吐，且分阶段计时量的是完整请求的同一条计算路径；
2. 这些量随上下文长度（64 / 1024 / 4096）如何变化；
3. 计时与显存数字的可信度由什么保证（同步、预热、重复、全样本留档），以及本机（RTX 5080 Laptop + WSL2）数字的适用边界。

## 假设

- H1（带宽假设）：decode 每步读全部权重，步时应接近"权重字节 ÷ 有效显存带宽"，且随上下文只有缓增（KV 读取量远小于权重）。
- H2（线性假设）：prefill 时间随 prompt 长度近线性增长（注意力二次项在 ≤4096 时次要）。
- H3（结构假设）：分阶段路径（prefill + 128 步 decode）与 `generate()` 完整请求是同一计算，token 流逐位一致、总时长在抖动范围内一致。
- H4（预算假设）：4096 上下文的实测峰值不超过 T17 冻结预算 11.647 GiB。

## 环境

| 项 | 值 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5080 Laptop GPU（驱动 572.84，WSL2） |
| 模型 | Qwen/Qwen3-4B @ `1cfa9a7208912126459214e8b04321603b3df60c`（T17 冻结 manifest），bf16，sdpa，B=1 |
| 软件 | Python 3.12.3、torch 2.11.0+cu128、transformers 5.20.1、huggingface_hub 2.2.0 |
| 采样 | greedy（无随机数；seed 20261020 记录不消费）；EOS 列表 `[151645, 151643]` |
| 显存 | 实验开始 free 14.608 GiB / total 15.920 GiB；加载后权重驻留 8,101,709,824 B（7.545 GiB，含少量非权重缓冲，manifest 纯权重 8,044,982,000 B） |
| 状态 | 实验开始 SM 时钟读数 1500 MHz、42 °C、36 W；结束 1500 MHz、54 °C、129 W |
| Git | `edcea49c27ce31937c4d2fddae005ba9fc299841` |

## 方法

执行入口是 T18 的 `TargetRunner`（未改动一行），协议见[章节 README](../../learning/batches/b06-target-only-baseline/t19-initial-benchmark/README.md)，全部命令与参数写入原始 JSON 的 `protocol` 段：

- **计时器**：`torch.cuda.Event(enable_timing=True)`（GPU 时钟，R09），每次重复以 `torch.cuda.synchronize()` 收尾后读 `elapsed_time`；`time.perf_counter` 包夹同步的墙钟做交叉核对（P7）。窗口划分：prefill 窗口 = `runner.prefill`；decode 窗口 = 单次 `runner.decode_step`（含 1 token H2D）；窗口之间的 `select_next_token`（含 `.item()` 同步）以 gap 单独量化。
- **上下文构造**：聊天模板（37 token 骨架，`enable_thinking=False`）+ 指令（"写 600 字以上科幻短篇"）+ 填充 token 插在最后一个 `<|im_end|>` 之前，精确补到 64/1024/4096；填充过滤全部特殊 id（≥151643）。
- **输出预算**：phased 路径精确 128 步 decode（有意忽略 EOS，token 仅作计时载体）；full-request 路径 `max_new_tokens=128` 且 EOS 生效，实际输出数逐次记录。
- **预热与重复**：每档 phased ×2 + full ×1 预热（不计时），随后 phased ×5 + full ×5 测量；全部原始样本入 JSON（含 3 档 × 640 = 1920 个逐步 decode 样本）。
- **显存**：每次重复前 `reset_peak_memory_stats`；档位间 `empty_cache()`；KV 逐层 `nbytes` 求和与 T16 公式（144 KiB/token）对照；每档记录 free/total 与权重驻留。
- **命令**：`.venv/bin/python learning/batches/b06-target-only-baseline/t19-initial-benchmark/run_t19.py`（退出码 0 = 21 项检查全过；总用时 152 s）。

## 正确性

P1～P7 每档 7 项、共 21 项全部 PASS（原始 `checks` 段见 [t19_benchmark.json](2026-10-20-t19/t19_benchmark.json)）：

| 检查 | 断言与实测 |
| --- | --- |
| P1 prompt 构造 | 三档长度逐档精确相等；填充无特殊 token（模板 37 + 填充 18/978/4050） |
| P2 位置/缓存/KV | decode 位置 = T+k 全部成立；缓存终长 = T+128；KV 实际字节 = 公式值，4096 档终值 622,854,144 B = 4224 × 144 KiB 精确一致 |
| P3 phased 确定性 | 每档 5 次重复 token 流逐位相同 |
| P4 桥接 | phased token 流 = `generate()` 输出前缀，逐位一致——分阶段计时量的就是完整请求的路径（H3 前半成立） |
| P5 完整请求确定性 | 每档 5 次重复输出与停止原因完全一致：全部 128 token、`max_new_tokens` 停止 |
| P6 阶段和 | gap = e2e − prefill − Σdecode ∈ [0, 25% e2e]：实测 p50 19.2～20.3 ms，占比 0.49%～0.59% |
| P7 事件 vs 墙钟 | 每档最大差 0.167～0.197 ms ≪ max(5 ms, 1% e2e)——两个独立计时口径一致，同步正确 |

冒烟测试暴露并修复的 bug：显存护栏原本放在模型加载之后，free 已被权重占掉 ~7.5 GiB 时仍按"权重+激活"估需求（重复计数），误报显存不足。已改为加载前检查，并写入代码注释。

## 性能

p50 [min, max]，5 次重复，完整原始样本见 [t19_benchmark.json](2026-10-20-t19/t19_benchmark.json)：

| 指标 | ctx64 | ctx1024 | ctx4096 |
| --- | --- | --- | --- |
| prefill（ms） | 34.0 [33.1, 35.1] | 167.0 [166.7, 167.3] | 693.3 [692.5, 694.5] |
| prefill 吞吐（tok/s） | 1884 | 6133 | 5908 |
| decode 步时 p50 / p95（ms） | 22.56 / 33.9 | 26.84 / 34.3 | 25.07 / 34.3 |
| decode 步时 std（ms，n=640） | 4.40 | 4.70 | 4.01 |
| decode GPU 吞吐（tok/s，窗口口径） | 44.3 | 37.3 | 39.9 |
| decode 循环含 gap（ms） | 3276.5 | 3587.2 | 3455.5 |
| 完整请求 e2e（ms） | 3679 [3303, 3845] | 3537 [3453, 3819] | 4443 [4308, 4785] |
| 完整请求吞吐（tok/s） | 34.8 | 36.2 | 28.8 |
| 输出数 / 停止原因 | 128 / max_new_tokens | 128 / max_new_tokens | 128 / max_new_tokens |
| 显存峰值 phased / full（GiB） | 7.619 / 7.761 | 8.587 / 8.587 | 11.594 / 11.594 |
| KV 终值（B） | 28,311,552 | 169,869,312 | 622,854,144 |
| 档末 free（GiB） | 6.733 | 5.692 | 1.702 |

## 分析

**观测事实**（直接来自数据）：

1. decode 步时 p50 随上下文缓增（22.6 → 26.8 → 25.1 ms），p95 在三档几乎相同（≈34 ms）；单步 std 4～4.7 ms，单次完整请求的总时长在重复间波动 ±400 ms 量级。
2. prefill 时间近线性（64/1024/4096 → 34/167/693 ms），但吞吐非单调：1024 最高（6133 tok/s），64 骤降（1884 tok/s），4096 略降（5908 tok/s）。
3. gap 占 e2e 不足 0.6%；P7 墙钟与 event 一致到亚毫秒。
4. 4096 档峰值 11.594 GiB，档末 free 1.702 GiB；KV 终值与公式逐字节一致。
5. 输出内容合理：三档的 greedy 输出都是连贯的中文科幻短篇开头（JSON `decoded_text`），证明合成填充 prompt 没有把模型带出正常分布。

**基于证据的推断**：

- **decode 是显存带宽主导**（支持 H1）：每步必须读全部 8.045 GB 权重，按 p50 步时折算等效带宽 357/300/321 GB/s，为 896 GB/s 规格的 33%～40%。该估计只计权重读取（忽略 KV/激活/输出），真实利用率略高。KV 读取量即便在 4096 档也只有权重的 ~7%（594 MiB vs 8045 MB），解释了步时为何只缓增。这段带宽差距就是后续一切优化（含推测解码）的空间上限证据：理想情况下一次前向读一遍权重已不可避免，复用权重一次验证多个 token 正是推测解码的收益来源。
- **prefill 是计算主导**（支持 H2 但有修正）：时间近线性成立；4096 档吞吐略降与注意力二次项及 lm_head 大 GEMM（[4096,2560]×[2560,151936]）有关；64 档骤降 3.3 倍说明短序列喂不饱 GPU，固定开销（launch、低占用率小 GEMM）占比高——短 prompt 的 prefill 不适合用吞吐口径评价。
- **p50 与 p95 的 ~10 ms 尾部不是上下文的函数**：三档 p95 几乎相同，指向环境噪声（笔记本功耗状态、WSL2 调度）而非被测对象。这就是协议要求多次重复 + 全样本留档 + p50 口径的直接依据。
- **CPU 侧不是该 runner decode 循环的瓶颈**：gap < 0.6%。每步一次 `.item()` 同步的循环结构（与 HF `_sample` 同构）在这个量级的模型上不构成可观测的拖累。

**H3 的后半（两条路径时长一致）只得到弱支持**：ctx64/4096 的 full e2e 比 phased p50 高 369/294 ms，ctx1024 反而低 217 ms，方向不一致且都在重复间波动范围内。T18 `generate()` 的逐步 trace（topk + 5 次 `.item()`）机械上每步多 1～2 次同步，本组 5 次重复不足以把它从 ±3 ms/步的抖动中分离——不给出该开销的数值结论。

**H4 成立但余量很小**：实测峰值 11.594 GiB < 预算 11.647 GiB（余量 0.053 GiB）。注意构成：峰值含 runner 为验证保留的全位置 logits（4096 档 bf16+fp32 合计约 3.7 GiB 瞬时）；生产式 `logits_to_keep=1` 写法只保留末位 logits，可把峰值压到 ~9 GiB 量级。T17 预算含 2 GiB 激活预留与 10% safety，与实测的接近是两种构成方式的巧合，不是互相验证。阶段 3 加入 draft 模型时必须按 T30 重新预算，不能沿用本余量。

## 局限

- 本机（RTX 5080 Laptop、WSL2、驱动 572.84、负载中 129 W / 54 °C）数字不外推到服务器卡；SM 时钟读数在负载中恒为 1500 MHz，可能受功耗墙限制，未做锁频或性能 counter 分析（profiler 采集属 T24 范围，本任务未运行任何 profiler）。
- 抖动不可归零：单步 p95 ≈ 34 ms 的尾部环境来源未逐个排除；结论以 p50 + 全样本呈现，读者可自行重算任意分位数。
- greedy-only：采样模式吞吐未测（量级相同，差异仅在 argmax vs multinomial 的一次算子）；batch>1、CUDA graph、torch.compile、非默认 stream、多请求并发均未覆盖。
- 合成填充 prompt：计时结论有效（对内容不敏感的量），输出文本不作为质量结论；EOS 触发路径在本 benchmark 中未出现（全部顶满 128），EOS 语义证据在 T18。
- 单日单次完整测量：未做跨日重复；温度/功耗状态只记录首尾两点，不能解释逐样本抖动。

## 结论

T19 建立了 B06 的 target-only 初始基线：Qwen3-4B @ 冻结 revision 在本机的 decode 步时 p50 22.6～26.8 ms（37～44 tok/s，GPU 窗口口径），完整请求 28.8～36.2 tok/s（输出 128 token），prefill 34～693 ms（1884～6133 tok/s），4096 上下文峰值显存 11.594 GiB（T17 预算成立，余量 0.053 GiB）。21 项正确性检查全过：分阶段与完整请求 token 流逐位一致，CUDA event 与同步墙钟交叉核对一致到亚毫秒，KV 字节与 T16 公式精确相等。decode 等效带宽为规格的 33%～40%，是后续推测解码收益空间的一阶证据。数字适用于"本机 + bf16 + sdpa + greedy + B=1"口径；原始样本全部保留在 [t19_benchmark.json](2026-10-20-t19/t19_benchmark.json)。

## 复现

```bash
# 从仓库根目录；T17 manifest 与权重已就位（下载命令见 T18 README）
.venv/bin/python learning/batches/b06-target-only-baseline/t19-initial-benchmark/run_t19.py

# 自定义协议示例
.venv/bin/python learning/batches/b06-target-only-baseline/t19-initial-benchmark/run_t19.py \
  --contexts 64,4096 --reps 3 --reps-full 3 --budget 64
```

退出码 0 = P1～P7 全过；原始 JSON 默认写入 `reports/stage-02/2026-10-20-t19/t19_benchmark.json`（`--output` 可改）。比较任何两次结果时，设备、驱动、dtype、attention 实现、上下文档位、输出预算、预热与重复数必须一致。
