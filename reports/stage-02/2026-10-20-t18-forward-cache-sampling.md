# T18 验证报告：真实前向、缓存与采样契约

> 2026-10-21 修复：漏接变换已接通，真实 GPU/CPU 12 项检查通过，见[修复与新测量](../2026-10-21-program-fixes.md)。下文保留历史记录，不能用旧 11 项单独证明集成。

> 后续审阅更正：本文保留当时的原始记录与分析；当前结论以[学习材料审阅](../2026-10-20-beginner-notes-review.md)为准。T18 真实采样变换未接入，原通过数量不能覆盖这项遗漏；T19 的贪心数据保留，但计时边界、缓存终长与瓶颈推断须按重写章节收窄解释。

## 问题

在 T17 冻结的 Qwen/Qwen3-4B（revision `1cfa9a7208912126459214e8b04321603b3df60c`）上验证：固定前缀的 KV 缓存前向与完整前向 logits 一致；采样变换顺序、greedy 语义、EOS 双停止符与输出上限成为显式契约；模型加载与错误配置的错误可定位到字段级。对应 TASKS.md T18 的全部验收项。

## 环境与依赖

| 项 | 值 |
| --- | --- |
| 设备 | NVIDIA GeForce RTX 5080 Laptop GPU；total 17,094,475,776 B；实验时段 free 7.3～7.6 GB（共享 GPU 时点值） |
| 软件 | Python 3.12.3；torch 2.11.0+cu128；transformers 5.20.1；huggingface_hub 2.2.0；注意力实现 sdpa（显式钉死） |
| 权重 | Qwen3-4B 三个 safetensors 分片共 8,044,982,000 B（与 T17 manifest 逐字节一致），2026-10-20 按 manifest 命令以 `--revision` 下载 |
| 脚本 | `learning/batches/b06-target-only-baseline/t18-real-forward-cache-sampling/` 下的 `sampling_contract.py`、`target_runner.py`、`run_t18.py` |
| 随机性 | 采样 seed：主 20261020、对照 1；合成检查 seed 97/固定构造；greedy 无随机数 |

## 方法

1. **契约先行**：采样语义（变换顺序/greedy/EOS/上限）集中在 `sampling_contract.py`，与安装版 transformers 5.20.1 的 `logits_process.py`（三个 warper）、`utils.py`（`_get_logits_processor` 组装顺序、`_sample` 循环）、`stopping_criteria.py`（`EosTokenCriteria`）逐条对齐后独立实现。
2. **加载即校验**：`target_runner.py` 按 manifest 加载（revision 钉死、dtype=bfloat16、sdpa），加载后七项架构字段、dtype 三方一致（manifest↔config↔参数存储）、tie_word_embeddings 存储共享（data_ptr 相等）、tokenizer 三字段、generation_config EOS 列表逐一复核。
3. **显式前向原语**：prefill（整段 + 填缓存，位置 0..T-1）与 decode_step（单 token，位置 = `cache.get_seq_length()`）位置 id 显式传入并逐断校验；`full_forward`（无缓存）作为对照物。
4. **三层检查**：A 合成（无模型，变换/Greedy/EOS/配置校验 + 与 HF warper 逐元素对照）；B 真实 GPU bf16（缓存对照、greedy 语义、采样/EOS/上限、负面配置、显存峰值）；C CPU float32 参照（同一 revision fp32 重跑缓存对照，分离语义与 dtype 噪声）。
5. **容差**：GPU bf16——argmax 全步一致（契约级）+ logits ≤1.0、概率 ≤0.05（实测 bf16 ULP 台阶外推，依据见 `run_t18.py` 文件头）；CPU fp32——logits ≤1e-3。全部实测数字随检查记录，不在结论中隐藏。

## 正确性（验收逐条）

| TASKS.md 验收项 | 结果 | 证据 |
| --- | --- | --- |
| 固定前缀缓存 logits 对照完整前向 | 通过 | **prefill 全位置逐位相等**（max diff 0.0）；12 个 decode 步（prompt 8 token，greedy）argmax 全部一致，logits 最大差 0.65625、概率最大差 0.0288、top-20 候选集最小重叠 19/20。CPU fp32 参照（prompt 10 + 8 步，9 行对照）最大差 1.078e-4 且 argmax 全一致——差异来源确证为 bf16 而非缓存语义。测量 JSON 的 `checks[B1]/[C1]` |
| 明确变换顺序 | 通过 | 契约顺序 temperature→top-k→top-p（HF 5.20.1 组装顺序）；200 组全词表随机 logits 与安装版三个 warper 组合逐元素相等（max diff 0.0）；顺序敏感性实验：同值参数下契约顺序保留 18 候选、top-p 先行保留 20，第 18/19 名归属不同 |
| greedy 单独语义 | 通过 | 变换为恒等（passthrough）；温度 0.001/100、top-k/top-p 极端值下输出不变；两次运行逐位相同；逐步等于原始 logits argmax；与 `model.generate(do_sample=False)` 序列完全一致（12 token） |
| EOS 语义 | 通过 | 双停止符 `[151645, 151643]` 任一命中即停（单元级）；真实聊天生成 31 token 后命中 `<\|im_end\|>` 停止，EOS 进入输出序列 |
| 输出上限 | 通过 | `max_new_tokens` 必须显式给出（缺失即拒）；上限 8 的运行在 8 token 触发 `max_new_tokens` 停止；加载时校验 prompt+上限 ≤ max_position_embeddings(40960) |
| 模型加载与错误配置可定位 | 通过 | 5 种篡改全部字段级拒绝（消息含字段名 + 双方取值）：revision=main（40 位形态闸，网络之前）、num_key_value_heads 16≠8、dtype float16≠bfloat16、EOS 单 id≠双 id、pad_token_id 0≠151643。原消息全文见测量 JSON `checks[B4]` |
| 可复现性 | 通过 | 采样同 seed（20261020）逐位重放；异 seed 输出不同；greedy 天然确定 |

## 性能

非 benchmark 任务（速度属于 T19），仅记录本章实测的显存账，用于替换 T16 预算中的规划输入：

| 量 | 实测值 | 说明 |
| --- | --- | --- |
| 权重驻留 | 8,044,936,192 B（参数×2B） | 与 manifest 文件口径 8,044,982,000 B 差 45,808 B（safetensors 头部），口径自洽 |
| prefill 峰值（T=8） | 8,115,526,656 B | 权重 + ~70 MB 激活 |
| 生成峰值（17+31 token） | 8,165,175,296 B | KV 缓存 48 token 仅 ~6.9 MB，占比可忽略 |
| 对照 T17 预算 | 11.647 GiB（含 4096 KV 603,979,776 B + 2 GiB 激活预留 + 10% safety） | 实测短上下文峰值 7.604 GiB + 4096 长 KV 0.563 GiB ≈ 8.17 GiB，预算成立且 2 GiB 激活预留偏保守；4096 上下文的真实峰值由 T19 实测 |

## 分析

- **prefill 与 decode 的差异结构**：prefill 缓存路径与完整前向张量形状一致（同一 kernel），逐位相等；decode 步缓存路径是 1-query 注意力、完整前向是 T-query，分块累加顺序不同。实测最大 logit 差 0.65625 恰为 bf16 在 |x|≈22 量级下 ULP=0.0625 的约 10 倍（36 层逐层累积的台阶），且全部落在 2 的幂量子边界上——这是 dtype 噪声的特征指纹，而 C1 的 fp32 参照（1.08e-4）从另一 dtype 复证了语义一致。
- **顺序不可交换的原因**：top-p 的截断边界取决于在哪个分布上算累计概率。top-k 先行时，top-p 在 20 个候选内归一化；top-p 先行时在 15 万词表上归一化，尾部概率质量的归属不同（A2：第 18/19 名互换，候选数 18↔20）。
- **greedy 的"死参数"**：HF 在 `do_sample=False` 时根本不挂载 warper；本契约用一等参数 `mode` 表达同一语义。实用含义：greedy 输出与温度/top-k/top-p 取值无关（B2 的 param_invariant），调试时"调温度没反应"应先确认是否处于 greedy 模式。
- **契约显式化的两处落地**：EOS 用 generation_config 的双 id 列表而非 tokenizer 单 id（两者在本模型上确实不一致）；thinking 开关显式传 `enable_thinking=False`（模板把空 `<think>\n\n</think>` 块写进 prompt，B3 实测 prompt 尾部 4 token 为 `<think>ĊĊ</think>ĊĊ`）。
- **失败案例（均已修复并记录在代码注释）**：① HF warper 的 `scatter(1, ...)` 假定 [batch, vocab]，1-D 输入需补 batch 维；② `torch.tensor([[]])` 产生 float32 空张量，cat 时把整条前缀提升成 float32，t=0 分支必须单独处理；③ transformers 5.20.1 的 `apply_chat_template(tokenize=True, return_tensors="pt")` 返回 BatchEncoding 而非张量；④ CPU 阶段复用 GPU runner 编码导致张量落在 cuda。四个都是"错误配置/隐式默认可定位"验收项的反面教材。

## 局限

- 上下文长度 ≤48 token；4096 上下文的显存峰值与 KV 增长、prefill/decode 速度属 T19。
- 采样与 HF 的等价是结构级（变换逐元素相等 + 选择规则同构），同 seed 下两边的 RNG 消费流不同，不承诺采样序列逐位一致；greedy 有逐位一致证据。
- 容差绑定本次实测的 logit 量级（|x|≈22）与 bf16；换 dtype、量化或超长上下文须按同样方法重定。
- B=1、无 padding；`attention_mask=None` 的正确性依赖此前提，batch/左 padding 未支持。
- thinking 模式（enable_thinking=True）的多段输出与 EOS 时机未测；chat template 行为绑定 transformers 5.20.1。

## 结论

T18 验收项全部通过：Qwen3-4B @ 冻结 revision 在本机的缓存前向与完整前向语义一致（prefill 逐位相等，decode 差异确证为 bf16 噪声）；采样变换顺序、greedy 独立语义、双 EOS、显式输出上限已冻结在 [sampling_contract.py](../../learning/batches/b06-target-only-baseline/t18-real-forward-cache-sampling/sampling_contract.py) 并与安装版 transformers 5.20.1 逐元素对齐；模型加载与错误配置可定位到字段级。target runner 与采样配置即为 T19 benchmark 的执行入口。原始数据：[t18_measurements.json](2026-10-20-t18/t18_measurements.json)。

## 复现

```bash
# 完整验收（A + B + C，约 4 分钟，产出测量 JSON）
.venv/bin/python learning/batches/b06-target-only-baseline/t18-real-forward-cache-sampling/run_t18.py

# 权重下载（新机器；必须带 --revision）
.venv/bin/hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c
```

11 项检查（A1–A5、B1–B5、C1）以退出码与 `all_passed` 字段表达总判定；任一失败时 JSON 中的 `checks` 数组保留逐项数字与真实错误消息。
