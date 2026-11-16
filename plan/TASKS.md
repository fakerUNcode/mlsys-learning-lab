# 当前任务清单

当前路线见[五个月计划](README.md)，执行窗口为 2026-10-20～2027-03-20。T01～T20 保留完成状态；T18 真实采样变换接线已修复补验，T20 已完成阶段证据复核与同日销项；2026-10-26 S01 环境冻结完成，下一步 S02。原 T21～T84 与 O01～O06 已移至[旧研究计划](ARCHIVED_RESEARCH_TASKS.md)，不再计入必修。服务项目使用 S01～S20，避免复用旧编号造成证据串线。

L 表示学习与验证；P 表示项目实现（历史记录中的 P 曾指独立模型级实现）；L/P 同时涉及两者。所有条目的“资料”编号见[参考资料索引](REFERENCES.md)。完成任务后，补[完成记录](COMPLETION_TEMPLATE.md)，记录资料范围、版本、证据和解释，再勾选。清单不意味着已有结果。

数值任务默认以 CPU float64 小输入建立 reference，float32 起步可用 `atol=1e-5, rtol=1e-4`；它们是初始容差，不是所有模型/dtype 的统一结论。记录最大误差，低精度与长序列另定容差并说明原因。性能任务不得要求预定加速倍数；正确性、可信计时和可解释证据才是基本验收。

## 基础留存

### B01 环境与布局

- [x] T01 当前设备环境验收（L）。资料：R08 的 WSL 支持/限制与安装兼容，R09 的设备查询，R11 的工具可用性。产物：[问题、检查理由与执行路径](../learning/batches/b01-environment-tensor-layout/t01-environment-verification/README.md)、[环境验收报告](../reports/stage-02/2026-09-27-t01-environment.md)。2026-09-27 历史记录：GPU Tensor 加法、Triton 与原生 CUDA `.cu` kernel、PyTorch profiler 均通过，CUDA Toolkit 12.8 已安装；不代表当前机器重新验收。2026-10-20 补齐各层检查目的、独立 CPU 参考加法与后续任务衔接；2026-10-21 历史临时脚本按原参数重建入库（triton_vector_add.py / vector_add.cu / profile_gpu_add.py）并复验三项全过，完成记录同日补录，完整重放限制销项（重建版为参数等价复现，非历史原件）。
- [x] T02 Tensor 创建、索引与广播（L）。资料：R01 Tensors；R02 Broadcasting 全部基本规则。产物：[分章教程与练习](../learning/batches/b01-environment-tensor-layout/t02-tensor-basics/README.md)。12 题预测与脚本运行核对；记录索引 shape 和广播失败轴的更正。
- [x] T03 stride、连续性与别名（L）。资料：R02 Tensor Views 的 view/reshape/transpose/contiguous；R01 的 dtype/device。产物：[布局实验与批阅](../learning/batches/b01-environment-tensor-layout/t03-tensor-layout-and-storage/README.md)、[完成记录](completed/T03.md)。2026-10-08 验收：现有脚本复测通过；新尺寸收尾题的 shape/stride/连续性、转置展开顺序和修改传播均答对；CPU/GPU 与 dtype 转换通过。批阅补充已连续输入的 contiguous 可返回原 Tensor。
- [x] T04 C++ 既有能力短验收（L）。资料：R21 C++ RAII、移动、智能指针、模板小节。产物：[Buffer 所有权练习](../learning/batches/b01-environment-tensor-layout/t04-cpp-buffer-ownership/README.md)、[完成记录](completed/T04.md)。2026-10-08 构建、CTest 1/1、ASan/UBSan 与禁止拷贝编译检查通过；工程验证范围和来源见报告。

### B02 梯度与训练

- [x] T05 链式法则与有限差分（L）。资料：R01 Autograd；R03 计算图、gradcheck 的数值思想。产物：[手算与代码](../learning/batches/b02-gradients-training-loop/t05-chain-rule-and-finite-differences/README.md)、[数值验证报告](../reports/stage-02/2026-10-08-t05-validation.md)。标量复合函数和小线性层的 float64 有限差分/autograd 对照、步长/误差已验证。
- [x] T06 梯度累积与推理模式（L）。资料：R03 梯度累积、no-grad/inference mode；R01 Optimization。产物：[故障对照实验](../learning/batches/b02-gradients-training-loop/t06-gradient-accumulation-and-inference-modes/README.md)、[完成记录](completed/T06.md)、[验证报告](../reports/stage-02/2026-10-09-t06-validation.md)。验收：重复 backward 的累积、正确/遗漏 zero_grad 的 SGD 结果、detach、no-grad/inference mode 和 eval/autograd 独立行为均有可运行对照与证据；笔记补充 Dropout、Parameter、BatchNorm 与模块模式/梯度模式的职责边界。
- [x] T07 MLP 训练循环（L）。资料：R01 DataLoaders、Build Model、Optimization、Save & Load。产物：[详细笔记与训练步骤](../learning/batches/b02-gradients-training-loop/t07-mlp-training-loop/README.md)、[小合成数据训练脚本](../learning/batches/b02-gradients-training-loop/t07-mlp-training-loop/train_mlp.py)、[程序验证报告](../reports/stage-02/2026-10-10-t07-validation.md)。程序预设损失目标达成、保存/加载后 eval logits 完全一致且种子有记录。批阅补充适用范围：logit 梯度符号描述直接对 logits 做梯度下降，不保证共享参数更新后每个样本的 logit 都按同方向变化；交叉熵梯度趋近零也不保证参数或 logits 在一般训练中有限步停止增长。不要求训练高质量大模型。

### B03 注意力

- [x] T08 单头缩放点积 Attention（L）。资料：R04 原论文 §3.2.1 与 SDPA 的基本参数。产物：[带三维形状标注的 reference 与初学笔记](../learning/batches/b03-attention/t08-scaled-dot-product-attention/README.md)、[完成记录](completed/T08.md)、[验证报告](../reports/stage-02/2026-10-11-t08-validation.md)。2026-10-11 验收：未调用封装 Attention 实现 QKᵀ、缩放、稳定 softmax、乘 V；CPU float64 三组尺寸与 PyTorch SDPA 对照通过，最大绝对误差不超过 6.661e-16；已解释 FLOPs 与 scores/weights 矩阵存储。
- [x] T09 因果 mask 与多头（L）。资料：R04 §3.2.2、多头图和 SDPA mask/is_causal/dropout 语义。产物：[多头因果实现与教学笔记](../learning/batches/b03-attention/t09-causal-mask-and-multihead/README.md)、[完成记录](completed/T09.md)、[验证报告](../reports/stage-02/2026-10-11-t09-validation.md)。2026-10-11 验收：6 项 CPU 检查通过；明确 SDPA bool mask 中 True=允许，改位置 4 之后 token 时位置 0～3 输出逐元素不变；覆盖 S=1/5/7、B=1/2/3、H=1/2/4；spy 确认 eval 实际传 `dropout_p=0.0`；笔记说明 QKV reshape、头/序列 transpose、连续化与合头。
- [x] T10 数值稳定性与 Attention 成本（L）。资料：R04 §3.2.1；R18 §3.1～3.2；R21 服务讲义 04～05。产物：[CPU/GPU 实验与笔记](../learning/batches/b03-attention/t10-numerical-stability-and-attention-cost/README.md)、[完成记录](completed/T10.md)、[验证报告](../reports/stage-02/2026-10-12-t10-validation.md)。2026-10-12 验收：CPU 与 GPU float64 均显示朴素 softmax 溢出、减最大值后有限；全 mask 行显式返回零；S=4096→8192 时 score/probability/mask/FLOPs 为 4 倍，QKVO/KV cache 为 2 倍；FlashAttention 避免完整 S×S 矩阵的 HBM 写出与读回，运算量仍为二次。CPU 5 项和 CUDA 2 项检查通过；低精度、真实后端性能未覆盖。

### B04 解码器块

- [x] T11 Embedding、残差、RMSNorm、SwiGLU（L）。资料：R01 Module/Parameter；R05 对应类与 forward。产物：[四个可单独运行的小模块与详细笔记](../learning/batches/b04-decoder-block/t11-embedding-residual-rmsnorm-swiglu/README.md)、[完成记录](completed/T11.md)、[验证报告](../reports/stage-02/2026-10-13-t11-validation.md)。2026-10-13 验收：CPU float64 reference 检查 6 项通过；shape、归一化最后一轴、Llama epsilon=1e-6、SiLU gate/up 乘法、残差同形约束与参数计数均有代码/笔记证据。未覆盖低精度、GPU、反向与性能。
- [x] T12 RoPE、GQA 与位置语义（L）。资料：R05 的 rotary embedding、KV head 扩展与 attention 实现；R06 位置/mask。产物：[旋转与头映射练习、位置实验及笔记](../learning/batches/b04-decoder-block/t12-rope-gqa-position/README.md)、[完成记录](completed/T12.md)、[验证报告](../reports/stage-02/2026-10-14-t12-validation.md)。2026-10-14 验收：四个例子运行成功、12 项 CPU 检查通过；二维手算、查询头/键值头映射、五组整段/增量位置与注意力一致、错误位置和矩形掩码反例、固定 TinyLlama 配置对应项均有证据。SDPA 对照最大误差 4.996e-16；未覆盖 GPU、低精度、反向、性能或真实模型生成。
- [x] T13 简化 Decoder 前向与第一月复盘（L）。资料：R04 §3；R05 decoder layer；R13 算法导读；R19 第 2～3 章模型/负载相关小节。产物：[小型前向与数据流图](../learning/batches/b04-decoder-block/t13-small-decoder-forward/README.md)、[完成记录](completed/T13.md)、[验证报告](../reports/stage-02/2026-10-14-t13-validation.md)。2026-10-15 验收（实验完成于 10-14）：CPU float64 小模型覆盖 token IDs `[1,4]` 到 logits `[1,4,17]`，记录 embedding、Q `[1,4,4,2]`、KV `[1,2,4,2]`、attention、残差与最终 shape；5 项检查通过，未来 token 改动不影响之前 logits。导读说明 target/draft/验证/首拒绝纠正/bonus token 职责，未实现推测采样。第一月日志跨度 9/27–10/14，共 7 个阶段 1 日期条目；净小时未记录，因此 B05 暂按每个任务 2–3 次会话估算，并从 T14 起记录净分钟后滚动校准。

### B05 生成与缓存

第一月复盘预算：T14～T16 暂各留 2～3 次有记录的工作会话（总计 6～9 次）；这不是小时换算。T14 起记录净投入分钟，完成一项后调整余下预算，B05 末据此复核 B06。

- [x] T14 小语言模型训练与逐 token 生成（L）。资料：R01 训练闭环；R05 decoder/LM head；R07 greedy/sampling。产物：[玩具 decoder LM 与详细笔记](../learning/batches/b05-generation-kv-resources/t14-tiny-lm-training-generation/README.md)、[完成记录](completed/T14.md)、[验证报告与逐步 logits](../reports/stage-02/2026-10-15-t14-validation.md)。2026-10-15 验收：标签右移切片通过；T13 小模型 CPU float32 对固定 8 个 next-token 标签过拟合，最终交叉熵 0.00848716、argmax 全命中；greedy/sampling 生成均逐步记录 prefix 与完整词表 logits，检查选择规则、EOS 停止和固定 seed 重放；5 项 CPU 测试通过。未覆盖真实语料/tokenizer、KV Cache、GPU/低精度或性能。
- [x] T15 KV Cache reference（L）。资料：R06 缓存解释、mask 和位置；R05 attention forward。产物：[prefill/decode 有无缓存对照与逐步记录](../learning/batches/b05-generation-kv-resources/t15-kv-cache-reference/README.md)、[完成记录](completed/T15.md)、[验证报告与 51 条逐步结果](../reports/stage-02/2026-10-17-t15-validation.md)。2026-10-17 验收：CPU float64 单层 reference 对 prompt 长度 1/3/5 各跑 16 个增量步；所有 next-token logits 在 `atol=1e-12` 下通过，最大误差 `2.220446049250313e-16`；缓存从 P 增长到 P+16，旧 cache 不变；覆盖 prefill/单步 decode、绝对位置和矩形因果 mask，并解释只保留历史 K/V。未覆盖真实模型、GPU、低精度或性能。
- [x] T16 权重/KV/激活预算（L/P）。资料：R06 cache；R19 第 1、3 章资源与负载小节；R21 服务讲义 03 回查。产物：[公式、CUDA 实测和双模型容量表](../learning/batches/b05-generation-kv-resources/t16-memory-budget/README.md)、[完成记录](completed/T16.md)、[验证报告与原始数据](../reports/stage-02/2026-10-17-t16-validation.md)。2026-10-17 验收：通用公式含层数/KV heads/head dim/dtype/batch/cache 长度；toy CUDA 审计的 KV Tensor 逻辑字节与实际 `nbytes` 精确一致，记录 allocated/reserved 与 prefill/verifier reference peak；假设 BF16 7B+1B 双模型的表格单列双 cache、2 GiB 验证 activation reserve 和 10% total runtime/safety reserve，并指出本机容量缺口。未加载真实大模型或验证生产 verifier activation。

### B06 真实基线

- [x] T17 选择模型、冻结许可与版本（P）。资料：R07 加载/生成；选用模型官方 model card/config/tokenizer 文件；R22 来源要求。产物：[问题、检查目的与选型依据](../learning/batches/b06-target-only-baseline/t17-model-selection/README.md)、[冻结 manifest](../learning/batches/b06-target-only-baseline/t17-model-selection/frozen_manifest.json)、[完成记录](completed/T17.md)、[验证报告](../reports/stage-02/2026-10-19-t17-model-selection.md)。2026-10-19 验收：按 T16 实测预算在 5 个 target 候选中选定 Qwen/Qwen3-4B（apache-2.0；权重 7.492 GiB，target-only 11.647 GiB、含 Qwen3-0.6B draft 的配对口径 13.485 GiB，两套预算均未超当时实测 free 14.608 GiB；8B 权重单独超 free 被排除）；冻结 40 位 revision `1cfa9a7208912126459214e8b04321603b3df60c`（历史 REST API 独立核对同值，当时二次运行同 sha）；tokenizer/特殊 token（含 generation_config 双 EOS 列表）、bfloat16、依赖四项版本与许可全部入 manifest，无 latest/main 浮动引用。T17 时未下载权重，T18 按冻结 revision 获取。2026-10-20 补齐实验目的与研究衔接，区分预算可行/实测运行、重新选型/固定版本复现；同日二次同 sha 不保证长期幂等，草稿分词器兼容性未验；原 T30 已归档，见[文档复核](../reports/stage-02/2026-10-20-t17-doc-rewrite.md)。
- [x] T18 真实前向、缓存与采样契约（P）。资料：R05 换成所选模型实现；R06 cache API；R07 温度/top-k/top-p/EOS。产物：[章节](../learning/batches/b06-target-only-baseline/t18-real-forward-cache-sampling/README.md)、[target_runner.py](../learning/batches/b06-target-only-baseline/t18-real-forward-cache-sampling/target_runner.py)、[sampling_contract.py](../learning/batches/b06-target-only-baseline/t18-real-forward-cache-sampling/sampling_contract.py)、[完成记录](completed/T18.md)、[验证报告](../reports/stage-02/2026-10-20-t18-forward-cache-sampling.md)。2026-10-20 验收：按 manifest 下载 3 分片权重（8,044,982,000 B 逐字节一致）并加载即校验七项架构/dtype 三方/tie 存储/tokenizer/EOS 列表字段；prefill 缓存前向与完整前向逐位相等，12 个 decode 步 argmax 全一致，bf16 差异 0.65625≈10×ULP、fp32 参照 1.078e-4 支持所测缓存/精度解释，并非普遍语义证明；变换顺序 temperature→top-k→top-p 与安装版 5.20.1 warper 逐元素相等（200 组 0 误差）且顺序不可交换（候选 18↔20）；greedy 独立语义（变换恒等、参数不变性、逐步 argmax、与 HF generate 序列一致）；EOS 双停止符任一命中即停、输出上限显式必填（上限 8 实测触发）；5 种篡改 manifest 错误字段级可定位；同 seed 逐位重放。11 项检查全过，原始数据 [t18_measurements.json](../reports/stage-02/2026-10-20-t18/t18_measurements.json)。
- [x] T19 target-only 初始 benchmark（P）。资料：R09 event/同步；R11 时间线；R22 计时协议。产物：[章节与协议](../learning/batches/b06-target-only-baseline/t19-initial-benchmark/README.md)、[benchmark 脚本](../learning/batches/b06-target-only-baseline/t19-initial-benchmark/run_t19.py)、[初始报告](../reports/stage-02/2026-10-20-t19-initial-benchmark.md)、[完成记录](completed/T19.md)、[原始样本](../reports/stage-02/2026-10-20-t19/t19_benchmark.json)。2026-10-20 验收：T18 runner 未改动，作为唯一执行入口；CUDA event（GPU 时钟）+ 同步墙钟双口径；64/1024/4096 三档 ×（预热 2+1、phased 5 + 完整请求 5 次重复）× 固定 128 token 输出预算，全样本入 JSON（含 1920 个逐步 decode 样本）。decode 步时 p50 22.56～26.84 ms（37～44 tok/s），完整请求 28.8～36.2 tok/s（输出全部 128、max_new_tokens 停止），prefill 34～693 ms，4096 上下文峰值显存 11.594 GiB（T17 预算 11.647 GiB 成立，余量 0.053 GiB），KV 终值与 144 KiB/token 公式逐字节一致。21 项检查（P1～P7 × 3 档）全过：分阶段与完整请求 token 流逐位一致（桥接）、event 与墙钟差 <0.2 ms、阶段和 gap 占比 <0.6%；decode 等效读取带宽为规格 896 GB/s 的 33%～40%，仅作后续优化的线索，不能据此确定服务瓶颈或加速上限。Nsight 时间线采集未做，新计划由 S02/S08 接续。
- [x] T20 阶段 1 证据复核（L/P）。资料：R21 模型基础通过标准；R23 阶段出口。产物：[阶段报告](../reports/stage-02/2026-10-21-t20-stage-evidence-review.md)、[任务/证据对照与仓库导览](../learning/batches/b06-target-only-baseline/t20-stage-evidence-review/README.md)、[对账脚本](../learning/batches/b06-target-only-baseline/t20-stage-evidence-review/audit_evidence.py)、[完成记录](completed/T20.md)。2026-10-21 验收：47 项对账 44 项在库，`all_passed` 断言全部成立；T01 GPU 历史报告在库 + 当日最小快查（独立 CPU 参考逐位一致）；T18 12 项/T19 21 项修复后数据在库，15 项离线回归当日复跑全过。cache 记账错误案例（"选出≠送回"）含复现命令、修复代码与证据链。同日第二轮按用户要求处理全部待确认：11 项销项（T01/T05/T07 完成记录补录、T01 源码重建入库复验、T18 batch/左 padding/thinking/同 seed 跨实现采样逐位一致、T19 采样吞吐与跨日对照、T10 低精度与后端实测、T17 分片哈希幂等复验、时钟复诊）+ 4 项按原计划移交（S02 完整 GPU 时间线——本机 WSL2 nsys 采不到 GPU 活动表已存证、S04/S07 在线并发、S13/S16 跨框架采样），明细见报告销项表。

**T18 修复：2026-10-21 接入 `apply_sampling_transforms()`，纠正缓存摘要与视图驻留，新增输入/配置校验；真实 GPU/CPU 共 12 项全过，B6 对照 31 步实际概率最大误差 0，15 项离线回归通过。旧 11 项与缺口复现保留，见[修复与新证据](../reports/2026-10-21-program-fixes.md)。不增加用户学习门槛。T19 同日修正容量/种子/速率口径与墙钟来源，完整三档 21 项复测通过；保留时钟修复前失败样本。**

**衔接：T18 集成补验、T20 阶段复核与 S01 环境冻结完成，下一步 S02。T20 未重做 T01～T19，未增加独立复写或口述检查；"说人话"导读准则已入 [AGENTS.md](../AGENTS.md) 第六节，T17～T19 章节保留为待重写警示参照。**

## 第一个月

2026-10-20～11-19；B07，基础补缺与服务基线。依赖 T20；S01 环境只读检查可与 T20 收尾交错。

- [x] S01 环境与版本冻结（L/P）。资料：R08、R26～R28 安装、硬件与模型支持。产物：[导读](../learning/batches/b07-serving-foundation/s01-environment-freeze/README.md)、[设备/兼容/实测报告](../reports/2026-10-26-s01-environment-freeze.md)、[两个项目源文件](../inference/projects/README.md)、[完成记录](completed/S01.md)。验收：先确认两个框架均有可执行安装路径；vLLM 最小加载/退出通过，版本和日志可追溯，不改现有 `.venv`；SGLang 的完整服务验证归 S13。兼容性受阻先按计划的模型/环境回退规则处理。2026-10-26：两套独立环境安装通过；vLLM 0.10.2 / SGLang 0.5.2，均为 PyTorch 2.8.0+cu128；Qwen3-4B 固定 revision/13 文件哈希核对，vLLM 真加载生成 `2.` 后退出 0、进程组无存活；SGLang Qwen3 注册及 `[2,128]` BF16 原生算子通过；旧 `.venv` 36,476 文件树状态与包版本一致。两个独立本地仓库已交付；15 项核对通过。保留 vLLM NCCL 退出警告与 SGLang CUTLASS 回调异常，分别移交 S17/S13，不称完整服务或无告警退出通过。
- [ ] S02 计时与 GPU 执行（L）。资料：R09 stream/event/异步执行；R11 profiler。产物：最小 CUDA event 与同步墙钟对照、一次时间线及导读。验收：区分 CPU 发起、GPU 完成、服务端和客户端边界；有预热、原始样本和同步位置。采集受限则记录错误与替代证据，不声称取得硬件计数器或完整 trace。
- [ ] S03 CUDA 最小补缺（L）。资料：R09 线程映射、内存、归约；R10 错误检查。产物：Vector Add 与 Reduce 两个小实验（复用已有实现后补缺），对应 reference、运行方法和分段注释。验收：覆盖 0/1/非整除/尾块，解释所有权和同步；适用的 Compute Sanitizer 检查无已知错误。性能只辅助理解；Transpose/GEMM/完整扩展注册移为选学，不阻塞服务任务。
- [ ] S04 vLLM 服务基线（P）。资料：R26 服务启动/模型加载、R27 压测入口。产物：启动、健康检查、停止脚本与最小流式请求数据。验收：冻结模型 revision/精度/上下文/停止符与生成规则，短/长请求成功，记录冷启动和稳态；有单并发及低并发服务数据，明确与 T19 离线 runner 的边界不同。

## 第二个月

2026-11-20～12-19；B08，统一评测与执行路径。依赖 S04；S05/S06 为 S07 前置。

- [ ] S05 负载与协议（P）。资料：R22、R27、R29。产物：可重放请求 manifest、调参/最终评测分离、停止与缓存协议。验收：覆盖短入短出、长入短出、短入长出、共享前缀；记录实际 token 数与精度，输出预算和 EOS 规则一致；正式评测集不用于选参。先用每档少量请求检查成本，再冻结样本数与时长。
- [ ] S06 压测工具与指标（P）。资料：R27/R29 指标定义和实际版本源码；R22。产物：一个可复用客户端及两个后端适配、逐请求结果 schema、离线汇总与数据校验。验收：支持固定到达速率和最大在途请求数，区分开环/闭环；记录提交/首段/末段时间、实际 token 数、失败/超时。TTFT（Time to First Token，首 token 延迟）、TPOT（Time per Output Token，首 token 后平均耗时）、ITL（Inter-Token Latency，流式输出间隔）按测量点说明；单 token 输出的 TPOT 记不适用，流式块不冒充单 token。
- [ ] S07 基线与稳定性（P）。资料：R27、R22/R24。产物：vLLM 低/中/接近饱和负载曲线与原始结果。验收：预热后核心配置至少 5 轮，交错运行前后配置以减小温度/功耗漂移；报告样本数、延迟分布、吞吐、错误/超时率和显存。检查客户端是否饱和；分别处理冷/热前缀缓存，避免重复 prompt 意外命中。冻结 SLO（Service Level Objective，服务等级目标）阈值与有效吞吐口径后再调参。
- [ ] S08 源码与瓶颈（L/P）。资料：R26/R30 与冻结 commit；R11。产物：请求→调度→KV 分配→执行→流式返回→释放的函数/文件导航、trace 与一个可检验瓶颈假设。验收：真实请求串联队列、批次、缓存 token 数和输出时间；结合可用 profiler 验证，采集开销与最终计时分开；资料不能采集时写清替代证据和限制。只追踪相关路径，不通读整个框架。

## 第三个月

2026-12-20～2027-01-19；B09，vLLM 深入调优。依赖 S05～S08；当月完成可展示版本。

- [ ] S09 调度与显存调优（P）。资料：R26 调优与引擎参数；R30 实际源码。产物：有上限的配置扫描与结果。验收：最多选择 2～3 个主参数，先单因素，再少量组合；例如批次 token 预算、最大序列数、显存比例或分块 prefill，实际名字/默认值以冻结版本为准。调参集选配置，最终集验证；保存 OOM（Out of Memory，显存不足）和退化配置，禁止只报最好吞吐。
- [ ] S10 前缀与执行开销（P）。资料：R26 前缀缓存/执行模式；R11/R30。产物：冷/热缓存、共享/非共享前缀和一个执行开关的受控对照。验收：固定其他变量，说明缓存重置方法、命中率与内存代价；执行开关按证据从 CUDA Graph 或 eager 等选择，单列初始化/捕获与稳态。不得直接套用大显存服务器参数。
- [ ] S11 工程改动与验证（P）。资料：S08 trace、R30 对应实现与接口。产物：一个有复现步骤的工程改动、自动检查和前后对照。验收：针对已定位问题修改压测客户端、服务包装层或框架局部路径；例如排队观测、超时后在途请求释放、取消时资源清理或已证实热路径问题。范围由证据决定，不能虚构 bug 或仅改日志凑项；覆盖正常/失败路径和回退，不强制上游 PR 合并或性能增益。
- [ ] S12 vLLM 项目验收（P）。资料：R22/R24、S07～S11。产物：baseline/调优配置、消融报告、运行演示与复现入口。验收：统一语义与最终负载，原始结果可重算；解释吞吐/尾延迟/显存取舍，至少一个失败或无收益场景；源码定位与工程改动证据齐全。若无加速，报告证据及原因，不预设倍数、不换基线制造收益。

## 第四个月

2027-01-20～02-19；B10，SGLang 迁移与对照。依赖 S12，复用工具链。

- [ ] S13 SGLang 服务接入（P）。资料：R28/R29 安装、服务与接口。产物：独立环境、版本锁、启动/停止/健康检查与客户端适配。验收：同模型 revision/精度/生成规则/负载完成流式请求；核对 tokenizer、聊天模板、特殊 token 和实际输出长度。浮点路径可能导致 token 差异，使用语义检查与小规模质量样例，不要求两框架随机输出逐字一致；差异较大先定位后比较性能。

  S01 已交付独立安装路径；完整服务前先处理/回退并复验 [CUTLASS 退出回调异常](../reports/2026-10-26-s01-environment-freeze.md)，不把原生小算子通过当作整模型服务通过。
- [ ] S14 缓存与源码迁移（L/P）。资料：R28/R30 的 Radix Cache（基数树前缀缓存）、调度与内存管理。产物：SGLang 请求执行路径、与 vLLM 的机制映射及冷/热缓存数据。验收：函数名对应冻结 commit，解释前缀共享、驱逐、批次与内存变化；实测支持差异结论，不能仅凭机制名称判断快慢。
- [ ] S15 SGLang 调优（P）。资料：R28 超参数调优、R29 压测。产物：同协议 baseline/调优配置与重复结果。验收：先基线后扫描，最多 2～3 个主参数，例如内存比例、分块 prefill、最大在途请求；名字按实际版本核对。复用调参/最终集、SLO（Service Level Objective，服务等级目标）及缓存约定，不重新实现工具链。
- [ ] S16 框架受控对照（P）。资料：R27/R29 指标定义、R22。产物：每框架自身前后结果、跨框架对照和不可比项清单。验收：同设备、权重、精度、请求清单、采样/停止规则和客户端；先统一语义/功能对照，再列各自推荐配置。不同优化后端单列；输出有效吞吐、尾延迟、错误率、显存和初始化成本，无通用赢家结论。

## 第五个月

2027-02-20～03-20；B11，工程收束。S17～S19 主要在前半月推进，S20 与最后约两周用于复现补验；不新增大型功能。

- [ ] S17 稳定性与回退（P）。资料：R26/R28 错误处理、R30 取消/缓存清理。产物：两框架的并发持续运行、超时、取消、过长输入与资源压力记录，以及回退配置。验收：先做 30 分钟混合负载，按预算延长；确认失败统计、请求结束后资源恢复、重启可恢复和日志定位。仅代表该时长/设备，不称生产 SLA（Service Level Agreement，服务等级协议）保证。

  复核 S01 中 vLLM 的 NCCL `destroy_process_group()` 退出警告：S01 已证进程组无存活，但未证明完整无告警分布式清理路径。
- [ ] S18 干净环境复现（P）。资料：R24 与两框架安装文档。产物：锁定依赖或镜像、最小复现命令、数据 manifest 和检查清单。验收：新虚拟环境/容器中，使用明确来源或校验过的权重缓存，重跑两框架各一组 baseline/调优结果；清楚记录网络、缓存和 GPU 前提，另一人或第二设备复现不作硬门槛。
- [ ] S19 项目与求职材料（P）。资料：S12/S16～S18 原始数据与实际目标岗位要求。产物：项目 README、架构/执行路径、技术报告、演示命令、简历项目描述和面试复习清单。验收：每个数字链接到可复算结果；说明个人实现、框架已有能力、适用条件和失败边界，不能把配置扫描包装为自研框架。复习按需进行，不新增口述或答题验收。
- [ ] S20 最终验收（L/P）。资料：完成记录、报告、每日投入与[五个月计划](README.md)。产物：任务/证据矩阵、复现结论和未完成项。验收：T20 与 S01～S19 的必交证据齐全，新任务逐项据实勾选；两框架调优、统一工具、源码追踪、工程改动和复现均有证据。2027-03-20 前收束，未达项目标记未完成，不能自动勾选或无限延长。

## 条件选学

以下不计入 20 项主线。只在主线按期且有明确证据/设备时选一项；先写资料范围、产物、预算和验收，不提前建空目录。

- 量化：显存成为限制且两框架支持时，独立模型/精度配置，另做质量评估。
- 推测解码：仅调用框架已支持路径并测端到端收益，不自研 target/draft 完整算法。
- 局部 CUDA/Triton：仅在 trace 确认热点时做一个算子，不追平通用库。
- 多卡/分布式：仅在已有设备和主线结果齐全时，补通信/并行实验。

## 推进约定

一次只推进一个主任务；阅读按实际接口补缺。每次记录净投入、命令、版本、原始结果、失败和下一项。材料作者按[学习写作约定](../learning/AUTHORING.md)审阅每个新机制的动机、后果、小例子和实际调用。超过 3 次会话仍阻塞就拆分或缩小范围，不能把教程阅读扩大成新课程。完成验收只看材料与可复现证据，不安排独立复写、口述或测验；不要求论文、预定加速倍数或上游接收。
