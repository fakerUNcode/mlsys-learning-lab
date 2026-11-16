# T17 选型报告

## 问题

按 T16 实测设备预算选择 B06 阶段的真实 target 模型，冻结不可变 40 位 revision、tokenizer/特殊 token、dtype、依赖与许可，产出机器可读的准备 manifest，使 T18 的前向/缓存/采样契约有唯一权威配置来源。

本实验解决后续真实基线的对象选择与配置追溯问题：预算不满足就无法进入真实加载，版本或生成规则不一致就难以比较解码方法的效果。本报告中的“通过”指选型与记录项完成，不代表已测得真实前向峰值或加速收益。2026-10-20 补充问题、依据与结论边界；历史读数仍为 2026-10-19，详见[文档复核](2026-10-20-t17-doc-rewrite.md)。

## 环境与依赖

| 项 | 值 |
| --- | --- |
| 设备 | NVIDIA GeForce RTX 5080 Laptop GPU；total 17,094,475,776 B（15.920 GiB）；选型时 free 15,685,648,384 B（14.608 GiB） |
| 软件 | Python 3.12.3；torch 2.11.0+cu128；transformers 5.20.1；huggingface_hub 2.2.0（本次新装入 `.venv`） |
| 网络 | HF Hub 匿名访问（未配置 HF_TOKEN）；选型与冻结全程未遇到限速失败 |
| 脚本 | `learning/batches/b06-target-only-baseline/t17-model-selection/select_and_freeze.py` |

## 方法

1. 预算口径逐项沿用 T16：BF16 权重+KV、context 4096、verify 5 token、激活预留 2 GiB、safety 10% total。判定线取实测 free（严于 total）。
2. 7 个候选（5 target + 2 同家族 draft）全部从 HF API `model_info(files_metadata=True)` 取 40 位 sha、许可与文件字节；架构字段从 pinned revision 的 `config.json` 解析。权重字节 = `model*.safetensors` 文件求和，多分片与 index `total_size` 交叉核对。
3. 对 target 候选计算 target-only（B=1, S=4096）与 pair（含同家族 draft，S=4101/4096）两套预算，取双口径均装入 free 的最大权重者为 target。
4. 冻结：按选定 sha 下载 8 个小文件（config/generation_config/tokenizer 三件套/LICENSE 等，不含权重），计算 sha256 指纹；离线加载 tokenizer 核验特殊 token 与词表；解析 generation_config。
5. 历史独立交叉验证：用 `curl` 直连 HF REST API 核对 sha、许可、gated 状态；当时二次运行记录为同 sha。脚本每次重新解析默认分支并采样设备，不能据此宣称长期幂等或完整输出始终一致。

## 验收记录

| TASKS.md 验收项 | 结果 | 证据 |
| --- | --- | --- |
| 目标模型按实测预算选择 | 通过 | 8B 权重 15.256 GiB 单独超 free 14.608 GiB 被排除；选定 Qwen3-4B target-only 11.647 GiB、pair 13.485 GiB，均 ≤ free。见[原始 JSON](2026-10-19-t17/selection_measurements.json) 的 evaluations 字段 |
| 记录不可变 40 位 revision | 通过 | `1cfa9a7208912126459214e8b04321603b3df60c`，脚本内正则断言 40 位十六进制；REST API 独立返回同一 sha |
| tokenizer/特殊 token | 通过 | vocab 151643 / len 151669；eos `<\|im_end\|>`=151645，pad `<\|endoftext\|>`=151643，bos 无，`<\|im_start\|>`=151644；generation_config eos 列表 `[151645, 151643]` 已单列。manifest tokenizer/generation_config 字段 |
| dtype | 通过 | config `torch_dtype: bfloat16`；权重 8,044,982,000 B（≈4.02B 参数） |
| 依赖 | 通过 | Python 3.12.3 / torch 2.11.0+cu128 / transformers 5.20.1（模型卡要求 ≥4.51.0）/ huggingface_hub 2.2.0，记入 manifest dependencies |
| 确认许可 | 通过 | cardData `apache-2.0`，REST API 同值，`gated: false`；LICENSE 文件为 Apache License 全文（11,343 B，sha256 见 manifest） |
| 不使用浮动版本加载 | 通过 | 配置文件下载传 `revision=<sha>`，冻结产物记录 40 位提交版本；候选发现仍读取默认分支，因此重跑选型不等于重放冻结实验 |

## 分析

- **容量决策**：T16 的 7B+1B 是假设配置，不能将本次结果视为该组合的真实加载对照。T17 另选真实的 4B 目标与 0.6B 草稿候选，在相同精度、上下文和预留规则下，单模型预算余量 2.961 GiB、配对预算余量 1.123 GiB；这是规划上的可行性，不是实测运行承诺。
- **权重口径**：`tie_word_embeddings: true` 表示输入词嵌入与输出词表投影共享权重，粗略计数可能重复。本报告采用文件字节作为权重本体的近似预算（含文件头），不等于加载后参数张量的精确字节数或进程显存峰值。
- **契约风险提前暴露**：generation_config 的 EOS 是双 id 列表且带非中性采样默认（do_sample/0.6/20/0.95），tokenizer eos 与其不完全一致——T18 必须显式传入停止符与采样参数，不能依赖隐式默认。thinking 开关（聊天模板 `enable_thinking`）同样留给 T18 显式冻结。
- **失败案例记录**：首次运行因单分片仓库（Qwen3-0.6B）没有 `model.safetensors.index.json` 而 404 退出；修复为文件清单求和 + 多分片才交叉核对的口径，并把该约束写成脚本内注释。该失败不影响结论，但说明了为什么权重字节来源选文件清单。

## 局限

- 未下载 8 GB 权重、未跑前向或生成；激活预留 2 GiB 仍是规划输入，待 T18/T19 实测替换后复核预算结论。
- free 是时点采样；配对余量 1.123 GiB 偏紧，T30 前必须重测，降级路径（Qwen3-1.7B）已在候选表留出。
- transformers 5.20.1 与模型卡基线 4.51.0 有大版本差；T18 遇到行为差异时以安装版源码为准并回写 manifest。
- 候选范围限定在可公开下载的 Apache 系小模型；未评估闭源许可或更大设备方案。
- 现有脚本会吞掉索引读取与差值校验异常，索引阈值也未按实际分片数计算；不能声称已提供严格的自动交叉校验。冻结小文件的部分下载异常同样会被记录后继续，许可仅记录、不自动筛选。2026-10-20 仅同步注释和说明，未修改逻辑。
- 本章只核验目标分词器，没有逐项比对两模型分词器、词表和特殊编号；同家族仅是草稿候选理由，完整兼容检查留给 T30。

## 结论

Qwen/Qwen3-4B @ `1cfa9a7208912126459214e8b04321603b3df60c`（apache-2.0）冻结为 B06 阶段 target；后续草稿候选预留 Qwen3-0.6B（同家族，兼容性与实际配对峰值待 T30 正式验收）。冻结配置与准备 manifest：[frozen_manifest.json](../../learning/batches/b06-target-only-baseline/t17-model-selection/frozen_manifest.json)。T17 的选型与记录项已有历史证据，真实加载与生成验证由 T18 接续。

## 复现

```bash
# 重新选型并覆盖产物；请在独立工作副本执行，不能用于重放已有冻结实验
.venv/bin/python learning/batches/b06-target-only-baseline/t17-model-selection/select_and_freeze.py

# 独立核对固定提交的 revision/许可/gated；本次文档修订未执行联网核验
curl -fsS https://huggingface.co/api/models/Qwen/Qwen3-4B/revision/1cfa9a7208912126459214e8b04321603b3df60c | jq '.sha, .cardData.license, .gated'

# T18 权重下载（必须带 --revision）
.venv/bin/hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c
```

原始数据：[selection_measurements.json](2026-10-19-t17/selection_measurements.json)（设备快照、7 个候选的 revision/许可/架构/权重字节、两口径预算与判定）。
