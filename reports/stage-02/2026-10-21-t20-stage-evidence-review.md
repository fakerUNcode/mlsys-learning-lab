# T20 阶段报告：阶段 1 证据复核（T01～T19）

- 日期：2026-10-21
- 仓库 HEAD：`edcea49c27ce31937d4d2fddae005ba9fc299841`（工作区含未提交改动，对账 JSON 已记录 `git_dirty=true`）
- 任务：TASKS.md T20（L/P）。资料：R21（[模型基础通过标准](../../learning/batches/README.md)）、R23（[阶段出口](../../Infra%20Introduction.md)）
- 配套初学者导读：[T20 章节 README](../../learning/batches/b06-target-only-baseline/t20-stage-evidence-review/README.md)（含全仓库"每个小仓库在干什么"的地图）

## 问题

阶段 1（T01～T19）已全部勾选，但证据分散在 6 个批次目录、14 份验证报告和多个原始 JSON 中，且性质不一：部分可重跑、部分仅历史记录、部分手续文件缺失。按 R23 的阶段出口（"T20 证据收尾"后进入 S01），进入五个月服务计划前必须回答三件事：每个任务凭什么算完成；T01 GPU 与 T18～T19 的关键证据是否在库；哪些部分没有覆盖、需保留待确认。T20 不重做 T01～T19 的实验。

## 方法

三步复核，全部只读或新增文件，不修改任何历史数据：

1. **对账**：[audit_evidence.py](../../learning/batches/b06-target-only-baseline/t20-stage-evidence-review/audit_evidence.py) 把 TASKS.md 与各报告引用的证据路径集中为 47 项检查（存在性 + JSON 关键字段断言 + manifest revision 形态），输出 [evidence_audit.json](2026-10-21-t20/evidence_audit.json)。
2. **抽查复跑**：复跑 T18 修复配套的 15 项离线回归（`test_regressions.py`，替身前向、无需 GPU）；执行一次 T01 口径的最小 GPU 快查（CPU 独立参考加法 ↔ GPU 加法逐位比对）。
3. **错误案例整理**：从 2026-10-21 修复记录中整理 cache 记账错误的复现与修复证据链。

## 环境

| 项 | 值 |
| --- | --- |
| 设备 | NVIDIA GeForce RTX 5080 Laptop GPU，total 17,094,475,776 B，驱动 572.84，WSL2 |
| 软件 | Python 3.12.3；torch 2.11.0+cu128（`cuda_available=True`） |
| 复核脚本 | `audit_evidence.py`（本日新增）、`test_regressions.py`（10-21 修复时新增） |

## 结果

### ① 对账：47 项，44 项通过

- 44 项证据文件在库且断言全部成立（含 1 项自引用检查：本报告自身，脚本将其设为可选项，缺席只警告；存档 JSON 为报告写完后生成的最终状态）。
- **3 项缺失（真实欠条）**：`plan/completed/T01.md`、`T05.md`、`T07.md` 三份完成记录不存在。对应验证报告（T01：[2026-09-27 报告](2026-09-27-t01-environment.md)；T05：[2026-10-08](2026-10-08-t05-validation.md)；T07：[2026-10-10](2026-10-10-t07-validation.md)）均在库，缺的是 TASKS.md 约定的手续文件；补写需要原始执行的资料范围记录，不由复核代笔，保留待确认。
- JSON 断言全部成立：T18 修复测量 `all_passed=true`（12 项）、T19 RAW 时钟复测 `all_passed=true`（21 项）、T18 旧测量（11 项）与 T19 旧样本、首轮失败样本（`all_passed=false`）均按历史原样保留；manifest `revision` 为 40 位十六进制。

### ② T01 GPU 证据：历史在库 + 当日快查通过

- 历史验收（2026-09-27）：GPU 张量加法、Triton、`nvcc` 编译 `.cu`、profiler 均通过，CUDA Toolkit 12.8；临时脚本未入库，完整重放受限（报告已注明）。
- 当日快查（[gpu-recheck.log](2026-10-21-t20/gpu-recheck.log)）：`torch.cuda.is_available()=True`；3000 元素 float32 加法，GPU 结果与**独立计算的 CPU 参考**逐位相等（max diff 0.0）。快查仅覆盖最小框架路径，不等于 T01 全项重验。

### ③ T18～T19 证据：在库且当日复跑成立

- T18：修复后测量（12 项全过，B6 真实生成 31 步概率与独立 Transformers 处理器最大误差 0）与原始 JSON 在库；**当日复跑 15 项离线回归全部通过**（[regressions-rerun.log](2026-10-21-t20/regressions-rerun.log)，`Ran 15 tests ... OK`，退出码 0）。
- T19：初始 21 项（旧时钟）、RAW 时钟复测 21 项（`all_passed=true`）与首轮失败样本三份数据齐全，含 1920 个逐步 decode 样本；本轮未重跑 benchmark（约 152 s/轮，抽查以回归与 JSON 断言为准）。

## 错误案例：cache 记账"选出≠送回"（含复现与修复证据）

**问题**：2026-10-20 版 T18 生成循环中，每"选出"一个 token，trace 即记缓存长度 +1；实际只有该 token 被送回模型执行 `decode_step` 后缓存才增长。命中 EOS 停止的那一步不送回、缓存不增长，日志却虚报 +1。缓存长度决定后续 token 的位置编号与注意力可见历史，账错一拍会误导排障，且若下游从缓存长度推位置则直接算错。同轮修复的伴生问题：末行 logits 视图钉住整段 prompt 分数存储（显存驻留）、采样变换函数的一维输入缺 batch 维（shape）。

**复现**（无需 GPU）：`test_regressions.py::GenerationRegression::test_generate_applies_top_k_and_records_real_cache`（变换真实生效 + 仅 `fed_back` 步缓存增长）与 `::test_first_trace_does_not_pin_all_prompt_logits`（首步后整段 prompt logits 不再驻留）。当日复跑 15/15 通过。

**修复**：[target_runner.py](../../learning/batches/b06-target-only-baseline/t18-real-forward-cache-sampling/target_runner.py) `generate()`：先 `apply_sampling_transforms` 再选择（真实调用接线）；`fed_back`/`cache_len_after` 仅在 `decode_step` 返回后写入；末行 `clone()` 后删除整段引用。修复记录与全部证据见[历史问题修复](../2026-10-21-program-fixes.md)；历史 SHA-256 指纹存档，旧数据未删改。

**边界**：回归为替身前向，覆盖循环逻辑；真实模型数值证据在 GPU 测量 B6（12 项）。

## 待确认清单的销项（2026-10-21 同日第二轮，按用户要求全部处理）

首轮复核登记的待确认清单，同日第二轮逐项补验或明确移交。原始登记保留在 [evidence_audit.json](2026-10-21-t20/evidence_audit.json)（生成于销项前），销项后的对账见 [evidence_audit_after_fixes.json](2026-10-21-t20/evidence_audit_after_fixes.json)。

| 原待确认条目 | 处置 | 证据 | 状态 |
| --- | --- | --- | --- |
| 1. 完成记录缺失（T01/T05/T07） | 按历史报告与任务清单补录三份完成记录，文件头标注"补录说明：来源为历史报告，未经原作者当日记录逐条复核" | [T01](../../plan/completed/T01.md)、[T05](../../plan/completed/T05.md)、[T07](../../plan/completed/T07.md) | 已销项 |
| 2. T01 历史源码未入库、完整重放受限 | 按历史参数（N=10003/block 256/`-O2 -arch=sm_120`/尾部保护/独立参考）重建三份源码入库并在当前机器复验：Triton max_abs_diff=0.0、`.cu` mismatches=0、profiler 双侧捕获 PASS | [triton_vector_add.py](../../learning/batches/b01-environment-tensor-layout/t01-environment-verification/triton_vector_add.py)、[vector_add.cu](../../learning/batches/b01-environment-tensor-layout/t01-environment-verification/vector_add.cu)、[profile_gpu_add.py](../../learning/batches/b01-environment-tensor-layout/t01-environment-verification/profile_gpu_add.py)、[t01-replay.log](2026-10-21-t20/t01-replay.log) | 已销项（重建版≠历史原件找回） |
| 3a. T19 Nsight 时间线 | nsys 2024.6.2 实采：CUDA **API** 时间线可用（16,298 次 launch、513 次 memcpyAsync，`.nsys-rep` 已归档），但 **GPU kernel 活动表在本机 WSL2 为空**（sqlite 仅含 RUNTIME/SYNCHRONIZATION 表）——记录阻塞，不以替代品冒充完整 trace。替代证据：torch.profiler（kineto/CUPTI）对同一负载（prefill+3 步 decode）导出 chrome trace，42 种 CUDA kernel（首位 cutlass bf16 GEMM） | [nsys-run.log](2026-10-21-t20/nsys-run.log)、[nsys-stats.txt](2026-10-21-t20/nsys-stats.txt)、t20_nsys.nsys-rep（1.7 MB）、[chrome-trace.log](2026-10-21-t20/chrome-trace.log)、prefill_decode_trace.json.gz（1.1 MB） | 部分销项：API 线 + 替代 trace 在库；完整 GPU 时间线随 S02 在可用环境重试 |
| 3b. T19 随机采样吞吐 | `run_t19.py` 新增可选 `--sampling 温度,top_k,top_p`（缺省 greedy，默认路径行为不变并经回归确认）；0.6/20/0.95 两档 14 项检查全过，decode p50 29.2/24.1 ms（34.2/41.5 tok/s）与 greedy（40.8/34.4）同量级 | [t19_sampling.json](2026-10-21-t20/t19_sampling.json)、greedy 回归 [t19_greedy_regression.json](2026-10-21-t20/t19_greedy_regression.json)（ALL PASSED） | 已销项 |
| 3c. T19 多请求/在线并发 | 离线批口径补齐：B=1/2/4 相同 prompt 批，decode 聚合吞吐 30.9/63.5/133.9 tok/s（近线性）；**在线**并发（排队/调度/流式/前缀缓存）按原计划属 S04/S07 服务任务，不提前冒充 | [t18_batch.json](2026-10-21-t20/t18_batch.json) ③ 段 | 离线已销项；在线移交 S04（原边界） |
| 3d. T19 跨日重复 | 10-20 与 10-21 两轮同协议 event 口径对照：ctx1024/4096 p50 稳定（比值 0.993/1.051）；ctx64 p50 +23.8% 且 10-21 全档尾部抬高（max 36～43 → 55～59 ms）——与"当天机器更忙/更热"的环境解释一致，协议与模型行为无变化证据 | [t19_cross_day.json](2026-10-21-t20/t19_cross_day.json) | 已销项（结论含环境方差量化） |
| 4a. T18 batch>1 | B=2 相同 prompt：两行生成流与 B=1 单跑逐 token 一致、概率差 <0.05 | [t18_batch.json](2026-10-21-t20/t18_batch.json) C1/C2 | 已销项 |
| 4b. T18 左 padding | B=2 长短混合（左补 pad 14 个）：短序列行与"无 padding 单跑"逐 token 一致（位置按真实 token 数编号、mask 屏蔽 pad 槽位）；批量 KV 字节与公式精确一致 | 同上 C3/C4/C5 | 已销项 |
| 4c. T18 thinking 模式 | enable_thinking=True：prompt 少 4 token（无空 think 块）；输出 `<think>` 开头，第 382 token 出现 `</think>`，随后一句话作答、415 token 处命中 EOS；关闭时输出无 `</think>` | [t18_gaps.json](2026-10-21-t20/t18_gaps.json) A1～A3 | 已销项 |
| 4d. T18 跨实现采样序列 | 同 seed（3 个）下我们的采样循环与 `model.generate(do_sample=True)` 输出**逐位一致**（且自身可重放）——原"不承诺逐位一致"收窄为"本机 + torch 2.11/transformers 5.20.1 下逐位一致"；vLLM/SGLang 跨框架仍留 S13/S16 | 同上 B1 | 已销项（收窄表述） |
| 5a. T10 低精度/真实后端 | fp16 在 ±30 logits 下朴素 softmax 即 NaN（exp 溢出阈值 ≈11；fp32/bf16 ≈88.7——首版误断 fp32 ±30 溢出，已按数学更正）；±1000 下三种 dtype 朴素全崩、稳定版全有限。SDPA 实测（B=1,H=32,D=128）：S=2048 flash 0.61 ms / efficient 1.23 / math 15.8；S=4096 flash 3.14 / efficient 5.66 / math 70.0——"不物化 S×S"从资料结论变为实测 | [addendum_lowprec_backends.py](../../learning/batches/b03-attention/t10-numerical-stability-and-attention-cost/addendum_lowprec_backends.py)、[t10_addendum.json](2026-10-21-t20/t10_addendum.json) | 已销项 |
| 5b. T17 网络选型/权重未重跑 | 未重跑选型（避免引入新候选集）；改为冻结幂等复验：HF API 读取该 revision 当前 3 个分片的内容 sha256 与本地文件逐一相同，本地总字节 8,044,982,000 == manifest | [t17_reverify.py](../../learning/batches/b06-target-only-baseline/t20-stage-evidence-review/t17_reverify.py)、[t17_reverify.json](2026-10-21-t20/t17_reverify.json) | 已销项（口径为哈希一致，非重新下载） |
| 5c. RAW 时钟仅本机 | 当日复诊断：RAW/event=1.0013（一致），perf_counter/event=0.9294（≈−7%，与历史 −6% 相符）——诊断今天仍成立；"仅本机"是本方法的固有边界（换机按 S02 重新诊断，脚本已内置可移植回退） | [clock_rediagnostic.py](../../learning/batches/b06-target-only-baseline/t20-stage-evidence-review/clock_rediagnostic.py)、[clock_rediagnostic.json](2026-10-21-t20/clock_rediagnostic.json) | 已销项（边界声明保留） |

**销项过程中新增的一个真实错误案例（顺带记录）**：给 `run_t19.py` 接采样模式时，首轮运行 P4 桥接检查失败——phased 路径把**未变换**的原始 logits 直接喂给选择函数（greedy 下 argmax 不受影响，采样下等于从未经温度/截断的分布抽签）。这正是 10-21 上午修复的"先变换再选择"接线错误在新代码里的复发，被桥接检查当场拦截；修复后全过。中间失败样本未归档（开发期产物），修复与教训已写入脚本注释与本节。

## 仍然开放的边界（移交，非欠账）

- 完整 GPU kernel 级 Nsight 时间线：本机 WSL2 采不到（已存 sqlite 证据），S02 在可用环境重试。
- 在线多请求/服务并发与排队：S04/S07 的服务任务，离线批数据不外推。
- vLLM/SGLang 跨框架采样序列对照：S13/S16。
- T17 幂等复验口径为"内容哈希一致"，非全量重新下载；重建的 T01 源码是参数等价复现，非历史原件。

## 结论

T20 验收项逐条满足：错误案例（cache 记账"选出≠送回"，外加销项中复发的同型案例）有复现命令、修复代码与当日复跑证据；T01 GPU 与 T18～T19 证据在库且当日抽查成立；待确认清单经同日第二轮**全部销项或明确移交**（11 项销项、4 项移交 S 系列并保留边界声明）。阶段 1 出口（R23 依赖路径）收尾：T01～T19 保留，T18 已修复补验，下一步进入 S01。全仓库的初学者导读（每个独立小仓库在干什么）随 [T20 章节 README](../../learning/batches/b06-target-only-baseline/t20-stage-evidence-review/README.md) 交付。

## 复现

```bash
# 对账（只读；输出路径自选，已存在则拒绝覆盖）
.venv/bin/python learning/batches/b06-target-only-baseline/t20-stage-evidence-review/audit_evidence.py \
  --output /tmp/my-t20-audit.json        # 三份完成记录缺失 → 退出码 1，属预期欠条

# 15 项离线回归（含错误案例两条测试）
.venv/bin/python learning/batches/b06-target-only-baseline/t18-real-forward-cache-sampling/test_regressions.py

# 销项轮实验（均需 GPU 与冻结权重；输出自选新文件名）
T20=learning/batches/b06-target-only-baseline/t20-stage-evidence-review
.venv/bin/python $T20/t17_reverify.py --output /tmp/t17-reverify.json
.venv/bin/python $T20/experiment_t18_gaps.py --output /tmp/t18-gaps.json
.venv/bin/python $T20/experiment_batch_padding.py --output /tmp/t18-batch.json
.venv/bin/python $T20/clock_rediagnostic.py --output /tmp/clock.json
.venv/bin/python learning/batches/b03-attention/t10-numerical-stability-and-attention-cost/addendum_lowprec_backends.py --output /tmp/t10.json
.venv/bin/python learning/batches/b06-target-only-baseline/t19-initial-benchmark/run_t19.py \
  --contexts 64,1024 --sampling 0.6,20,0.95 --output /tmp/t19-sampling.json
# 4096 档当日因空闲显存低 2.2 GiB 被护栏拒绝，属环境边界；该档证据以 10-21
# RAW 复测（21 项）为准。

# 本轮存档
ls reports/stage-02/2026-10-21-t20/
```
