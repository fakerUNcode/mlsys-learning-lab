# 旧研究计划

2026-10-20 调整前的任务快照。仅供历史追溯，所有未完成条目均不再是当前必修任务；当前安排见[五个月计划](README.md)与[任务清单](TASKS.md)。旧文中的周数、未来任务和独立能力检查均不适用当前验收约定。

---

# 全部剩余任务清单

L 表示本仓库内的学习与验证工作；P 表示需要独立模型级实现的扩展工作；L/P 表示两类工作都涉及。所有条目的“资料”编号见[参考资料索引](REFERENCES.md)。完成任务后，补[完成记录](COMPLETION_TEMPLATE.md)，记录资料范围、版本、证据和解释，再勾选。清单不意味着已有结果。

数值任务默认以 CPU float64 小输入建立 reference，float32 起步可用 `atol=1e-5, rtol=1e-4`；它们是初始容差，不是所有模型/dtype 的统一结论。记录最大误差，低精度与长序列另定容差并说明原因。性能任务不得要求预定加速倍数；正确性、可信计时和可解释证据才是基本验收。

## 阶段 1：模型基础，第 1～8 周

### B01：环境、Tensor 与布局，第 1 周

- [x] T01 当前设备环境验收（L）。资料：R08 的 WSL 支持/限制与安装兼容，R09 的设备查询，R11 的工具可用性。产物：[问题、检查理由与执行路径](../learning/batches/b01-environment-tensor-layout/t01-environment-verification/README.md)、[环境验收报告](../reports/stage-02/2026-09-27-t01-environment.md)。2026-09-27 历史记录：GPU Tensor 加法、Triton 与原生 CUDA `.cu` kernel、PyTorch profiler 均通过，CUDA Toolkit 12.8 已安装；不代表当前机器重新验收。2026-10-20 补齐各层检查目的、独立 CPU 参考加法与后续任务衔接；历史自定义 kernel 源码和 profiler 临时脚本未入库，完整重放仍受限，详见报告。
- [x] T02 Tensor 创建、索引与广播（L）。资料：R01 Tensors；R02 Broadcasting 全部基本规则。产物：[分章教程与练习](../learning/batches/b01-environment-tensor-layout/t02-tensor-basics/README.md)。12 题预测与脚本运行核对；记录索引 shape 和广播失败轴的更正。
- [x] T03 stride、连续性与别名（L）。资料：R02 Tensor Views 的 view/reshape/transpose/contiguous；R01 的 dtype/device。产物：[布局实验与批阅](../learning/batches/b01-environment-tensor-layout/t03-tensor-layout-and-storage/README.md)、[完成记录](completed/T03.md)。2026-10-08 验收：现有脚本复测通过；新尺寸收尾题的 shape/stride/连续性、转置展开顺序和修改传播均答对；CPU/GPU 与 dtype 转换通过。批阅补充已连续输入的 contiguous 可返回原 Tensor。
- [x] T04 C++ 既有能力短验收（L）。资料：R21 C++ RAII、移动、智能指针、模板小节。产物：[Buffer 所有权练习](../learning/batches/b01-environment-tensor-layout/t04-cpp-buffer-ownership/README.md)、[完成记录](completed/T04.md)。2026-10-08 构建、CTest 1/1、ASan/UBSan 与禁止拷贝编译检查通过；工程验证范围和来源见报告。

### B02：梯度与训练闭环，第 2 周；依赖 T02～T03

- [x] T05 链式法则与有限差分（L）。资料：R01 Autograd；R03 计算图、gradcheck 的数值思想。产物：[手算与代码](../learning/batches/b02-gradients-training-loop/t05-chain-rule-and-finite-differences/README.md)、[数值验证报告](../reports/stage-02/2026-10-08-t05-validation.md)。标量复合函数和小线性层的 float64 有限差分/autograd 对照、步长/误差已验证。
- [x] T06 梯度累积与推理模式（L）。资料：R03 梯度累积、no-grad/inference mode；R01 Optimization。产物：[故障对照实验](../learning/batches/b02-gradients-training-loop/t06-gradient-accumulation-and-inference-modes/README.md)、[完成记录](completed/T06.md)、[验证报告](../reports/stage-02/2026-10-09-t06-validation.md)。验收：重复 backward 的累积、正确/遗漏 zero_grad 的 SGD 结果、detach、no-grad/inference mode 和 eval/autograd 独立行为均有可运行对照与证据；笔记补充 Dropout、Parameter、BatchNorm 与模块模式/梯度模式的职责边界。
- [x] T07 MLP 训练循环（L）。资料：R01 DataLoaders、Build Model、Optimization、Save & Load。产物：[详细笔记与训练步骤](../learning/batches/b02-gradients-training-loop/t07-mlp-training-loop/README.md)、[小合成数据训练脚本](../learning/batches/b02-gradients-training-loop/t07-mlp-training-loop/train_mlp.py)、[程序验证报告](../reports/stage-02/2026-10-10-t07-validation.md)。程序预设损失目标达成、保存/加载后 eval logits 完全一致且种子有记录。批阅补充适用范围：logit 梯度符号描述直接对 logits 做梯度下降，不保证共享参数更新后每个样本的 logit 都按同方向变化；交叉熵梯度趋近零也不保证参数或 logits 在一般训练中有限步停止增长。不要求训练高质量大模型。

### B03：Attention，第 3 周；依赖 B02

- [x] T08 单头缩放点积 Attention（L）。资料：R04 原论文 §3.2.1 与 SDPA 的基本参数。产物：[带三维形状标注的 reference 与初学笔记](../learning/batches/b03-attention/t08-scaled-dot-product-attention/README.md)、[完成记录](completed/T08.md)、[验证报告](../reports/stage-02/2026-10-11-t08-validation.md)。2026-10-11 验收：未调用封装 Attention 实现 QKᵀ、缩放、稳定 softmax、乘 V；CPU float64 三组尺寸与 PyTorch SDPA 对照通过，最大绝对误差不超过 6.661e-16；已解释 FLOPs 与 scores/weights 矩阵存储。
- [x] T09 因果 mask 与多头（L）。资料：R04 §3.2.2、多头图和 SDPA mask/is_causal/dropout 语义。产物：[多头因果实现与教学笔记](../learning/batches/b03-attention/t09-causal-mask-and-multihead/README.md)、[完成记录](completed/T09.md)、[验证报告](../reports/stage-02/2026-10-11-t09-validation.md)。2026-10-11 验收：6 项 CPU 检查通过；明确 SDPA bool mask 中 True=允许，改位置 4 之后 token 时位置 0～3 输出逐元素不变；覆盖 S=1/5/7、B=1/2/3、H=1/2/4；spy 确认 eval 实际传 `dropout_p=0.0`；笔记说明 QKV reshape、头/序列 transpose、连续化与合头。
- [x] T10 数值稳定性与 Attention 成本（L）。资料：R04 §3.2.1；R18 §3.1～3.2；R21 服务讲义 04～05。产物：[CPU/GPU 实验与笔记](../learning/batches/b03-attention/t10-numerical-stability-and-attention-cost/README.md)、[完成记录](completed/T10.md)、[验证报告](../reports/stage-02/2026-10-12-t10-validation.md)。2026-10-12 验收：CPU 与 GPU float64 均显示朴素 softmax 溢出、减最大值后有限；全 mask 行显式返回零；S=4096→8192 时 score/probability/mask/FLOPs 为 4 倍，QKVO/KV cache 为 2 倍；FlashAttention 避免完整 S×S 矩阵的 HBM 写出与读回，运算量仍为二次。CPU 5 项和 CUDA 2 项检查通过；低精度、真实后端性能未覆盖。

### B04：Decoder Block，第 4 周；依赖 B03

- [x] T11 Embedding、残差、RMSNorm、SwiGLU（L）。资料：R01 Module/Parameter；R05 对应类与 forward。产物：[四个可单独运行的小模块与详细笔记](../learning/batches/b04-decoder-block/t11-embedding-residual-rmsnorm-swiglu/README.md)、[完成记录](completed/T11.md)、[验证报告](../reports/stage-02/2026-10-13-t11-validation.md)。2026-10-13 验收：CPU float64 reference 检查 6 项通过；shape、归一化最后一轴、Llama epsilon=1e-6、SiLU gate/up 乘法、残差同形约束与参数计数均有代码/笔记证据。未覆盖低精度、GPU、反向与性能。
- [x] T12 RoPE、GQA 与位置语义（L）。资料：R05 的 rotary embedding、KV head 扩展与 attention 实现；R06 位置/mask。产物：[旋转与头映射练习、位置实验及笔记](../learning/batches/b04-decoder-block/t12-rope-gqa-position/README.md)、[完成记录](completed/T12.md)、[验证报告](../reports/stage-02/2026-10-14-t12-validation.md)。2026-10-14 验收：四个例子运行成功、12 项 CPU 检查通过；二维手算、查询头/键值头映射、五组整段/增量位置与注意力一致、错误位置和矩形掩码反例、固定 TinyLlama 配置对应项均有证据。SDPA 对照最大误差 4.996e-16；未覆盖 GPU、低精度、反向、性能或真实模型生成。
- [x] T13 简化 Decoder 前向与第一月复盘（L）。资料：R04 §3；R05 decoder layer；R13 算法导读；R19 第 2～3 章模型/负载相关小节。产物：[小型前向与数据流图](../learning/batches/b04-decoder-block/t13-small-decoder-forward/README.md)、[完成记录](completed/T13.md)、[验证报告](../reports/stage-02/2026-10-14-t13-validation.md)。2026-10-15 验收（实验完成于 10-14）：CPU float64 小模型覆盖 token IDs `[1,4]` 到 logits `[1,4,17]`，记录 embedding、Q `[1,4,4,2]`、KV `[1,2,4,2]`、attention、残差与最终 shape；5 项检查通过，未来 token 改动不影响之前 logits。导读说明 target/draft/验证/首拒绝纠正/bonus token 职责，未实现推测采样。第一月日志跨度 9/27–10/14，共 7 个阶段 1 日期条目；净小时未记录，因此 B05 暂按每个任务 2–3 次会话估算，并从 T14 起记录净分钟后滚动校准。

### B05：生成、KV 与资源估算，第 5～6 周；依赖 B04

第一月复盘预算：T14～T16 暂各留 2～3 次有记录的工作会话（总计 6～9 次）；这不是小时换算。T14 起记录净投入分钟，完成一项后调整余下预算，B05 末据此复核 B06。

- [x] T14 小语言模型训练与逐 token 生成（L）。资料：R01 训练闭环；R05 decoder/LM head；R07 greedy/sampling。产物：[玩具 decoder LM 与详细笔记](../learning/batches/b05-generation-kv-resources/t14-tiny-lm-training-generation/README.md)、[完成记录](completed/T14.md)、[验证报告与逐步 logits](../reports/stage-02/2026-10-15-t14-validation.md)。2026-10-15 验收：标签右移切片通过；T13 小模型 CPU float32 对固定 8 个 next-token 标签过拟合，最终交叉熵 0.00848716、argmax 全命中；greedy/sampling 生成均逐步记录 prefix 与完整词表 logits，检查选择规则、EOS 停止和固定 seed 重放；5 项 CPU 测试通过。未覆盖真实语料/tokenizer、KV Cache、GPU/低精度或性能。
- [x] T15 KV Cache reference（L）。资料：R06 缓存解释、mask 和位置；R05 attention forward。产物：[prefill/decode 有无缓存对照与逐步记录](../learning/batches/b05-generation-kv-resources/t15-kv-cache-reference/README.md)、[完成记录](completed/T15.md)、[验证报告与 51 条逐步结果](../reports/stage-02/2026-10-17-t15-validation.md)。2026-10-17 验收：CPU float64 单层 reference 对 prompt 长度 1/3/5 各跑 16 个增量步；所有 next-token logits 在 `atol=1e-12` 下通过，最大误差 `2.220446049250313e-16`；缓存从 P 增长到 P+16，旧 cache 不变；覆盖 prefill/单步 decode、绝对位置和矩形因果 mask，并解释只保留历史 K/V。未覆盖真实模型、GPU、低精度或性能。
- [x] T16 权重/KV/激活预算（L/P）。资料：R06 cache；R19 第 1、3 章资源与负载小节；R21 服务讲义 03 回查。产物：[公式、CUDA 实测和双模型容量表](../learning/batches/b05-generation-kv-resources/t16-memory-budget/README.md)、[完成记录](completed/T16.md)、[验证报告与原始数据](../reports/stage-02/2026-10-17-t16-validation.md)。2026-10-17 验收：通用公式含层数/KV heads/head dim/dtype/batch/cache 长度；toy CUDA 审计的 KV Tensor 逻辑字节与实际 `nbytes` 精确一致，记录 allocated/reserved 与 prefill/verifier reference peak；假设 BF16 7B+1B 双模型的表格单列双 cache、2 GiB 验证 activation reserve 和 10% total runtime/safety reserve，并指出本机容量缺口。未加载真实大模型或验证生产 verifier activation。

### B06：真实 target-only baseline，第 7～8 周；依赖 B05 与 GPU 可用

- [x] T17 选择模型、冻结许可与版本（P）。资料：R07 加载/生成；选用模型官方 model card/config/tokenizer 文件；R22 来源要求。产物：[问题、检查目的与选型依据](../learning/batches/b06-target-only-baseline/t17-model-selection/README.md)、[冻结 manifest](../learning/batches/b06-target-only-baseline/t17-model-selection/frozen_manifest.json)、[完成记录](completed/T17.md)、[验证报告](../reports/stage-02/2026-10-19-t17-model-selection.md)。2026-10-19 验收：按 T16 实测预算在 5 个 target 候选中选定 Qwen/Qwen3-4B（apache-2.0；权重 7.492 GiB，target-only 11.647 GiB、含 Qwen3-0.6B draft 的配对口径 13.485 GiB，两套预算均未超当时实测 free 14.608 GiB；8B 权重单独超 free 被排除）；冻结 40 位 revision `1cfa9a7208912126459214e8b04321603b3df60c`（历史 REST API 独立核对同值，当时二次运行同 sha）；tokenizer/特殊 token（含 generation_config 双 EOS 列表）、bfloat16、依赖四项版本与许可全部入 manifest，无 latest/main 浮动引用。T17 时未下载权重，T18 按冻结 revision 获取。2026-10-20 补齐实验目的与研究衔接，区分预算可行/实测运行、重新选型/固定版本复现；同日二次同 sha 不保证长期幂等，草稿分词器兼容性仍待 T30 核验，见[文档复核](../reports/stage-02/2026-10-20-t17-doc-rewrite.md)。
- [x] T18 真实前向、缓存与采样契约（P）。资料：R05 换成所选模型实现；R06 cache API；R07 温度/top-k/top-p/EOS。产物：[章节](../learning/batches/b06-target-only-baseline/t18-real-forward-cache-sampling/README.md)、[target_runner.py](../learning/batches/b06-target-only-baseline/t18-real-forward-cache-sampling/target_runner.py)、[sampling_contract.py](../learning/batches/b06-target-only-baseline/t18-real-forward-cache-sampling/sampling_contract.py)、[完成记录](completed/T18.md)、[验证报告](../reports/stage-02/2026-10-20-t18-forward-cache-sampling.md)。2026-10-20 验收：按 manifest 下载 3 分片权重（8,044,982,000 B 逐字节一致）并加载即校验七项架构/dtype 三方/tie 存储/tokenizer/EOS 列表字段；prefill 缓存前向与完整前向逐位相等，12 个 decode 步 argmax 全一致，bf16 差异 0.65625≈10×ULP、fp32 参照 1.078e-4 确证语义一致；变换顺序 temperature→top-k→top-p 与安装版 5.20.1 warper 逐元素相等（200 组 0 误差）且顺序不可交换（候选 18↔20）；greedy 独立语义（变换恒等、参数不变性、逐步 argmax、与 HF generate 序列一致）；EOS 双停止符任一命中即停、输出上限显式必填（上限 8 实测触发）；5 种篡改 manifest 错误字段级可定位；同 seed 逐位重放。11 项检查全过，原始数据 [t18_measurements.json](../reports/stage-02/2026-10-20-t18/t18_measurements.json)。
- [x] T19 target-only 初始 benchmark（P）。资料：R09 event/同步；R11 时间线；R22 计时协议。产物：[章节与协议](../learning/batches/b06-target-only-baseline/t19-initial-benchmark/README.md)、[benchmark 脚本](../learning/batches/b06-target-only-baseline/t19-initial-benchmark/run_t19.py)、[初始报告](../reports/stage-02/2026-10-20-t19-initial-benchmark.md)、[完成记录](completed/T19.md)、[原始样本](../reports/stage-02/2026-10-20-t19/t19_benchmark.json)。2026-10-20 验收：T18 runner 未改动，作为唯一执行入口；CUDA event（GPU 时钟）+ 同步墙钟双口径；64/1024/4096 三档 ×（预热 2+1、phased 5 + 完整请求 5 次重复）× 固定 128 token 输出预算，全样本入 JSON（含 1920 个逐步 decode 样本）。decode 步时 p50 22.56～26.84 ms（37～44 tok/s），完整请求 28.8～36.2 tok/s（输出全部 128、max_new_tokens 停止），prefill 34～693 ms，4096 上下文峰值显存 11.594 GiB（T17 预算 11.647 GiB 成立，余量 0.053 GiB），KV 终值与 144 KiB/token 公式逐字节一致。21 项检查（P1～P7 × 3 档）全过：分阶段与完整请求 token 流逐位一致（桥接）、event 与墙钟差 <0.2 ms、阶段和 gap 占比 <0.6%；decode 等效读取带宽为规格 896 GB/s 的 33%～40%，作为推测解码收益空间的一阶证据。Nsight 时间线采集未做，归 T24。
- [ ] T20 阶段 1 证据复核（L/P）。资料：R21 模型基础通过标准；R23 阶段出口。产物：阶段报告与任务/证据对照。验收：报告包含一个 shape/mask/cache 错误案例及其复现和修复证据；T01 GPU 与 T18～T19 有证据；未覆盖部分保留待确认。

**出口：训练循环、Attention、KV 与真实 target-only 各有独立证据。GPU 阻塞先修环境，不进入真实推测性能实验。**

## 阶段 2：GPU 与概率基础，第 9～14 周

### B07：CUDA 基础，第 9～10 周；依赖阶段 1

- [ ] T21 Vector Add、ReLU 与线程映射（L）。资料：R09 线程层次、global memory、kernel launch；R10 错误检查。产物：reference、naive kernel。验收：复查历史 Vector Add 后补当前设备结果；覆盖 0/1/非 block 整除/大输入，越界保护、launch 与异步错误检查；能解释 grid/block 与合并访存。
- [ ] T22 Reduce 与同步（L）。资料：R09 shared memory、block/warp 同步、归约；R10 memcheck/racecheck/synccheck。产物：sum/max 归约。验收：非二次幂与尾块正确，多种规模对照；Sanitizer 无已知错误，能定位一次故意引入的同步错误，解释浮点求和顺序。
- [ ] T23 Transpose 与访存布局（L）。资料：R09 合并访存、shared memory bank conflict；R11 Memory Workload。产物：naive/tiled transpose。验收：长方形及非 tile 整除尺寸正确，计时对比并解释读写合并/冲突；不把单次最快值当结论。

### B08：可靠测量与数值算子，第 11～12 周；依赖 B07

- [ ] T24 stream/event 与计时工具（L）。资料：R09 streams/events；R10 Runtime API；R11 时间线。产物：benchmark 工具。验收：区分 H2D/kernel/D2H/端到端，解释异步 launch 与同步；输出 warmup、重复数及原始样本，用 CUDA Event 与同步墙钟交叉核对，支持非默认 stream。
- [ ] T25 Softmax/RMSNorm 教学 kernel（L）。资料：R09 归约与布局；R05 RMSNorm；R18 在线 softmax 思路。产物：一个稳定 softmax 和 RMSNorm。验收：小/大/非整除维度、大 logits、浮点误差对照；说明支持 dtype/布局和拒绝条件；性能只作分析，不要求替换模型。
- [ ] T26 教学 GEMM 与 Roofline（L）。资料：R09 tiling/复用；R11 Roofline；R19 第 4～5 章对应主题。产物：naive/tiled GEMM 与库实现对照。验收：边界尺寸正确，估算 FLOPs/字节/算术强度，比较 cuBLAS 或 PyTorch 并解释差距；不以追平库实现为前置关卡。

### B09：精确推测采样数学，第 13 周；GPU 练习之外先用 CPU 完成

- [ ] T27 精读原论文与单步证明（L/P）。资料：R13 算法、分布保持证明及相关附录；R22 §1。产物：自己的证明与符号表。验收：推导接受质量 `min(p,q)`、纠正质量 `(p-q)+` 与输出 p，说明 q=0、拒绝质量为零和 bonus token；不靠背公式通过。
- [ ] T28 有限词表精确枚举（L/P）。资料：R13 接受/纠正算法；R22 正确性；R17 置信区间只作随机补验。产物：小词表 reference 与测试。验收：逐项质量分解等于 p；覆盖 p=q、支持不重叠、零/极小概率与非法输入；经验频率带区间，但不替代精确枚举。
- [ ] T29 TV、熵、KL 与接受前缀（L/P）。资料：R13 接受率/收益推导；R22 §1；R15 熵相关方法。产物：推导与反例。验收：推导 `alpha=1-TV` 和 `E[Y_K]=1+ΣP(前i个均接受)`；给出同熵不同重叠反例，解释 KL 零支持边界及不能默认独立同分布。

### B10：模型配对与阶段验收，第 14 周

- [ ] T30 target/draft 配对兼容检查（P）。资料：R06～R07；两模型官方卡/config/tokenizer；R22 项目范围。产物：配对报告。验收：逐项比对 tokenizer、token ID/词表/特殊 token，冻结 revision；两模型同时加载且显存有余量，量化不混入当前 baseline。
- [ ] T31 草稿成本与验证并行预算（P）。资料：R13 成本分析；R22 §4；R24 报告。产物：长度/上下文成本小表。验收：实测草稿单步和 target 不同验证长度的成本、双模型 prefill/缓存；判断有没有收益空间，小模型无空间时记录换配对或缩小结论的依据。
- [ ] T32 阶段 2 验收（L/P）。资料：R09 必要主题；R13 证明；R23 里程碑。产物：阶段汇总。验收：基础 kernel 有边界/测量证据，能解释 TV/纠正与成本模型，配对预算通过；无 profiler 权限写替代测量及限制，不能声称已取得硬件计数器证据。

**出口：计时可信、数学正确、双模型预算可行；没有收益空间先排查配对和成本，不强行开发复杂策略。**

## 阶段 3：固定 K 真实推测解码，第 15～22 周

### B11：runner 契约与固定 K，第 15～16 周

- [ ] T33 runner 与配置契约（P）。资料：R05～R07 的 forward/cache/generation；R22 实验来源。产物：target/draft runner 和配置 schema。验收：统一 logits/cache/position/output 接口，增加 draft/K/策略字段及非法配置校验；两个仓库不互相导入，环境和来源可追溯。
- [ ] T34 草稿生成与批量验证（P）。资料：R13 Algorithm 1；R06 cache/mask；所选模型源码。产物：固定 K proposer/verifier。验收：明确每个候选对应哪个 target logit，验证长度与位置不偏一；K=1/2/4/8 和短剩余预算可运行，逐位置对照独立完整前向。
- [ ] T35 接受、首拒绝纠正与 bonus（P）。资料：R13 算法与证明；R22 §1；T28 reference。产物：精确采样集成。验收：注入可控 p/q 覆盖首拒绝、中拒绝、全接受；每轮只纠正首个拒绝，bonus 分布正确；所有路径使用同一目标采样变换。

### B12：缓存与终止，第 17～18 周；依赖 B11

- [ ] T36 target/draft KV 回滚与提交（P）。资料：R06 实际 cache crop/更新 API；R13 算法；R22 正确性。产物：缓存状态测试。验收：每类拒绝位置后，下一步 logits 对照 committed prefix 的无缓存 reference；target/draft 长度、位置与补 token 一致，无隐藏重复 token。
- [ ] T37 EOS、输出截断与 greedy（P）。资料：R07 EOS/stopping/sampling；R22 正确性与 benchmark EOS 约定。产物：终止测试。验收：覆盖草稿 EOS 被拒/接受、纠正/bonus EOS、剩余 0/1/不足 K；greedy 与 target-only 一致，随机模式不要求同种子逐字一致。
- [ ] T38 真实模型正确性矩阵（P）。资料：R22 正确性协议；R24 实验模板。产物：正确性报告。验收：多个 prompt/长度/K/两种非零温度，含 top-k/top-p 支持边界；保留 logits/cache 误差和失败定位，有限词表证明、真实缓存证据与随机补验分开报告。

### B13：最小框架扩展，第 19～20 周；依赖基础 CUDA

- [ ] T39 C++/CUDA 算子注册与构建（L）。资料：R12 构建/注册/Tensor 检查；R21 ABI/动态链接按需补缺。产物：已有基础 kernel 的最小扩展。验收：独立 editable 安装，检查 shape/device/dtype/layout/错误路径，声明 alias/mutation；推理范围明确，不增加无需求 backward。
- [ ] T40 当前 stream 与框架契约（L）。资料：R12 FakeTensor/opcheck 与注册；R09 stream；实际 PyTorch 当前 stream API。产物：扩展接口验证。验收：默认/非默认 stream 正确，无强制全局同步；非连续输入处理清楚，opcheck 适用检查通过，解释它与数值正确性测试的区别。
- [ ] T41 模型调用链接入实验（L/P）。资料：R05 选用模块；R12 扩展；R24 来源记录。产物：可切换小接入实验。验收：在小 Block 或 runner 辅助路径调用扩展并与原路径对照；主模型替换须先有瓶颈证据，否则只完成学习实验，结论写明未获端到端收益。

### B14：profiling 与阶段验收，第 21～22 周

- [ ] T42 固定 K 成本拆分（P）。资料：R11 PyTorch/Nsight 时间线；R22 计时。产物：独立计时数据与 profiler trace。验收：拆 draft/verify/sample/cache/control/prefill，记录同步与 CPU launch；profiler 不与最终计时混用，能解释分项与端到端差额。
- [ ] T43 固定 K 初始性能报告（P）。资料：R13 收益分析；R22 benchmark；R24 模板。产物：K 扫描报告。验收：对 target-only 公平比较，记录接受前缀、target 调用、延迟、显存、退化负载；不能仅用平均接受率判断收益。
- [ ] T44 阶段 3 证据复核（L/P）。资料：R23 里程碑；R22 正确性/计时。产物：运行演示与证据索引。验收：演示和报告覆盖 token 到回滚的数据流，并包含 off-by-one 案例的复现与修复记录；T34～T38 全通过，至少一组真实固定 K 完整请求可复现，列出尚未实现的策略。

**出口：固定 K 完整闭环正确，且可解释真实成本。再进入动态对照，不边修缓存边宣称策略收益。**

## 阶段 4：强对照与半年研究检查点，第 23～28 周

### B15：冻结实验与强固定对照，第 23～24 周；依赖阶段 3

- [ ] T45 数据划分与评测协议（P）。资料：R22 数据/benchmark；选定数据集官方 card、许可与 revision；R24 模板。产物：数据 manifest 与冻结协议。验收：按 prompt/来源划分校准/评测，避免近重复泄漏；自然语言/代码两类负载、至少两种非零温度与代表性长度，输出预算及 EOS mask 一致；实际样本量与成本记录。
- [ ] T46 统一 target-only 与最佳固定 K（P）。资料：R22 baseline；R13 算法；R07 采样配置。产物：统一 benchmark。验收：只在校准集扫描 K=0/1/2/4/8 并选固定 K；冻结后评测，不在评测集挑最好 K；实际 backend/dtype/cache/编译状态相同或差异明确。
- [ ] T47 重复测量与统计（P）。资料：R17 paired bootstrap；R22 计时；R24 报告。产物：统计脚本与原始数据。验收：起步每配置至少 5 轮配对重复，按波动决定增样；请求级配对/重采样说明清楚，报告延迟分布及 speedup 区间；区间过宽标证据不足，不将 token 当独立请求扩样。

### B16：已有动态对照，第 25 周；依赖 B15

- [ ] T48 接受历史启发式（P）。资料：R14 动态长度对照；R22 在线信息边界。产物：简单 history baseline。验收：K 范围、更新与重置规则明确，只用之前验证历史；调参在校准集，控制开销计入，精确采样和回退语义通过。
- [ ] T49 官方置信度动态策略（P）。资料：R14 HF 说明与冻结版本的 assisted generation 源码；R07 实际支持。产物：对照适配报告。验收：核对随机采样、tokenizer/cache/停止语义和代码版本；同负载公平运行。不可运行时保留原因/复现尝试，给替代 baseline 与结论限制，不把不可比数据列为公平对照。
- [ ] T50 相关工作差异矩阵（L/P）。资料：R13～R15 方法/实验/附录；R23 相关工作入口并检索新论文。产物：论文对照表。验收：逐项列问题、在线信号、采样语义、成本、实验场景、开源版本和本项目差异；明确动态长度/熵/成本的一般方向已有工作，避免自动宣称原创。

### B17：数据分析与第六个月评审，第 26 周

- [ ] T51 接受日志与截断标签（P）。资料：R22 §3、§5 及实验协议的 censoring；R13 首拒绝机制。产物：日志 schema 和核对样例。验收：记录 prefix/位置/接受/停止原因/信号可得时刻；未验证位置标未知或截断，不能标拒绝；小样本手工逐轮审计通过。
- [ ] T52 盈亏边界与实际发现（P）。资料：R13 收益；R22 §4；R11 成本 trace。产物：成本曲线与 1～2 项发现。验收：按上下文/K/负载解释高接受但变慢及 target-only 回退价值；每个发现连接原始数据并区分事实、解释与假设，hindsight 仅作离线诊断。
- [ ] T53 正式研究检查点（P）。资料：R23 检查点全部栏目；R22 贡献标准。产物：填写 `docs/RESEARCH_CHECKPOINT.md` 或对应报告。验收：可信复现、强对照、统计/成本、候选差异与剩余预算齐全；只选一条可检验切口。证据不足则列补验计划，不强行起论文题目。

### B18：补阻塞并发布可展示版本，第 27～28 周

- [ ] T54 半年补验与演示包（L/P）。资料：R23 检查点缺项；R24 环境/命令/来源。产物：演示配置、报告索引与补验清单。验收：修复 T53 的阻塞，干净 checkout 能重现至少一组正确性/性能结果；讲清复现、分析、候选研究和未完成项，阶段报告可给同学审阅。

**出口：可信复现和强对照成立，研究切口由数据支持。证据不足先补本阶段；工程合格不等于论文创新成立。**

## 阶段 5：选择一条研究假设并验证，第 29～36 周

本阶段执行 T53 选定主线。T56～T57 是“接受概率预测/校准”路线的条件任务；若选其他切口，先写有同等资料范围和验收标准的替代任务，再执行，不同时开展两条研究主线。

### B19：研究问题、信号与学习数据，第 29～30 周

- [ ] T55 冻结可证伪假设（P）。资料：R23 检查点结论；R22 研究设计；所选切口最接近的原论文方法与实验。产物：更新研究设计。验收：写清问题、与已有工作具体差异、成功/失败判断、必要对照/消融、预算和信息边界；成功阈值按基线波动确定，不事后改目标。
- [ ] T56 候选信号与偏差审计（P，校准路线适用）。资料：R16 校准定义；R22 §2～§5；R15 熵方法。产物：最大概率/熵/接受历史的有限候选分析。验收：只从校准/探索数据选信号，处理选择偏差与截断，不利用当前轮未来 target；完整词表特征与读回成本单列，禁止无限加特征。
- [ ] T57 轻量接受/前缀预测器（P，校准路线适用）。资料：R16 可靠性图与校准；R17 Brier；R22 校准假设。产物：一个简单预测/校准模型。验收：按 prompt 分拟合与校准内部验证，记录 Brier/可靠性和前缀生存误差；与未校准同信号比较，避免单步 alpha 的独立幂假设，报告样本覆盖。

### B20：策略正确性与成本决策，第 31～32 周

- [ ] T58 所选方法的推导与实现（P）。资料：R13 精确算法；R22 §3～§4；所选主线原论文。产物：方法说明与最小控制器。验收：明确输入、决策时刻、K 候选和计算成本；成本路线实测上下文/验证长度依赖并加入 K=0，局部效用不宣称全局最优；其他路线给出对应可执行方法与复杂度。
- [ ] T59 自适应停止与回退正确性（P）。资料：R13 证明；R22 在线边界；T28 有限词表 reference。产物：停止规则论证与枚举测试。验收：优先在下一候选抽样前决策，已抽候选不随意丢弃；验证 K=0、停止/EOS/截断、纠正及缓存；不能只凭“因果”宣称精确。
- [ ] T60 控制器开销与故障处理（P）。资料：R11 同步/CPU 时间线；R22 成本；R24 报告。产物：开销表和 fallback 测试。验收：计入熵归约、标量读回、预测与调度成本，测短/长上下文；非法概率/模型失败处理明确，不用隐藏同步换表面加速。

### B21：独立评测与机制消融，第 33～34 周；依赖 B20

- [ ] T61 冻结配置后的最终评测（P）。资料：R22 数据与 baseline；R17 统计；R24 模板。产物：评测结果。验收：与 target-only/校准集最佳固定 K/history/可比官方动态策略对照，两类负载和两种非零温度；原始请求数据、区间和控制开销齐全，不能按结果回调评测集。
- [ ] T62 有限机制消融（P）。资料：R22 假设与消融；R16 校准。产物：消融表。验收：围绕所选假设预先选择 3～5 个必要对照；校准/成本路线至少同信号无校准、无成本项、信号替换、开销对照，所有采样语义一致；解释机制而不只贴速度表。

### B22：研究迭代决策，第 35～36 周

- [ ] T63 独立复验与负结果复盘（P）。资料：R22 验收；R17 区间；R23 迭代规则。产物：复验报告。验收：用新批次/独立评测确认结论；连续两轮无收益则保留反例，检查信号/成本/控制，不反复在同一评测集调参。
- [ ] T64 贡献成立与否的阶段决策（P）。资料：R23 论文/项目分别验收；R22 §6～§7；T50 差异矩阵。产物：贡献清单与下一阶段方案。验收：每条主张连接推导/实验/对照，写清与最接近方法差异；若假设失败，明确工程成果和负结果，不包装成领先方法，再按瓶颈决定有限补救。

**出口：方法正确、冻结评测和消融支持结论；结果无提升也要如实完成验证任务，论文贡献另行判断。**

## 阶段 6：证据深化与投稿评估，第 37～44 周

### B23：外部验证，第 37～39 周

- [ ] T65 第二配对或第二设备验证（P）。资料：R22 泛化/成本边界；新增模型官方 card/设备文档。产物：外部验证报告。验收：优先择一而非同时扩展两者；冻结版本和调整规则，再做强对照，报告迁移/重新校准成本。预算不可行写限制和可替代独立负载验证，不声称跨模型/设备泛化。
- [ ] T66 失效、鲁棒性与资源边界（P）。资料：R22 实验协议；R11 显存与时间线。产物：边界图表。验收：覆盖短输出、长上下文、低重叠、不同温度、显存逼近预算；记录退化/失败率和 fallback，说明有何适用条件。
- [ ] T67 实验样本量与统计复查（P）。资料：R17 bootstrap；R22 配对计时。产物：统计复查报告。验收：检查置信区间宽度、重复间波动、prompt 相关性；不足项补采，不只展示显著点；图表可由原始数据重建。

### B24：按瓶颈补系统证据，第 40～42 周

- [ ] T68 局部优化的必要性决策（P）。资料：R11 profiler；R22 CUDA 地位；R23 停止扩展规则。产物：瓶颈决策记录。验收：由 trace 选一个真实开销点，估算可改善上限；无可行动瓶颈时写理由并结束决策任务，有瓶颈才触发 O01，不为凑算子扩展范围。
- [ ] T69 最新相关工作与新颖性复核（L/P）。资料：R13～R15 加所选方向新论文/官方代码；R23 相关工作。产物：更新差异矩阵。验收：记录检索日期/关键词/渠道，精读最近最接近方法，重述实际区别；已有工作覆盖时缩小或调整贡献，不能维持过时主张。
- [ ] T70 外部审阅与问题修复（P）。资料：R24 报告；R22 贡献与复现。产物：审阅问题表。验收：请导师/同学检查证明、代码或报告，记录实际反馈并处理；无人可审时独立重推/干净复验并明确自审限制，不虚构外部验证。

### B25：投稿或技术报告路径，第 43～44 周

- [ ] T71 项目与论文分别验收（P）。资料：R23 完成标准；R22 §6～§7。产物：两份验收结论。验收：项目评估正确性/强对照/复现/独立能力；论文评估原创性、重要性、证据、泛化与局限，不把工程完成等同论文贡献。
- [ ] T72 投稿契合度与写作方案（P）。资料：目标会议当期官方 CFP、作者指南、匿名/双盲/开源规定；R23 投稿评估。产物：候选 venue 对照与大纲。验收：依据成熟度选择论文稿或技术报告，明确还缺的证据与时间预算；顶会只作有证据支撑的冲刺，不承诺录用。

**出口：贡献范围和证据一致，外部验证或其限制透明，发布/写作路径明确。**

## 阶段 7：收束、写作与发布准备，第 45～48 周

### B26：干净复现与发布准备，第 45 周

- [ ] T73 干净环境重现（P）。资料：R24 环境/命令/来源；R22 实验协议。产物：从新 checkout 开始的运行日志。验收：不依赖学习仓库或隐藏文件，依赖/配置/数据可获取，正确性检查和一组代表性 benchmark 可重复，结果差异有解释。
- [ ] T74 代码、文档、许可与数据整理（P）。资料：R24 provenance；所用第三方许可/model card/dataset card；选定开源协议官方文本。产物：README、复现入口和来源说明。验收：明确实现/未实现、支持范围、架构和运行命令；确认代码许可与权重/数据各自条款，报告索引可导航。是否公开及核心研究发布时间另作明确决策，不由此清单自动发布。
- [ ] T75 发布验收包（P）。资料：R22 验收；R24 报告模板。产物：可审阅 release 候选。验收：版本/commit/配置/原始数据索引、性能表、关键 trace、失败边界齐全；公开内容与研究/投稿规则一致，远程发布只在明确授权后执行。

### B27：论文稿或技术报告，第 46～47 周

- [ ] T76 完整写作与主张审计（P）。资料：R13～R16 引用原文；R24 实验；T72 当期作者指南。产物：论文稿或技术报告。验收：问题/方法/正确性/实验/消融/相关工作/局限齐全，每个数字有数据来源、每个贡献有证据；负结果如实表述，不要求无证据的创新故事。
- [ ] T77 图表与复现材料复核（P）。资料：R17 统计；R22 实验语义；T72 格式指南。产物：最终图表脚本及补充材料。验收：从原始数据生成图表，模型/设备/配置/样本量/区间注明，正文与表格一致；投稿适用时检查匿名和代码链接泄漏，修复审阅问题。

### B28：项目讲解与复现材料，第 48 周

- [ ] T78 3 分钟/10 分钟项目讲稿（L/P）。资料：T71 贡献结论、T76 报告、实际 trace。产物：讲稿和演示。验收：讲清问题→方法→正确性→成本→结果→边界，能回答高接受率为何变慢、拒绝后缓存如何回滚、如何公平对照；不混淆复现与原创。
- [ ] T79 关键概念与证据复核（L）。资料：T20/T69 阶段记录；R21 C++/服务讲义 07～09；R09 CUDA。产物：薄弱项清单与对应补验计划。验收：清单标出资源生命周期、stream/同步、缓存/调度与采样证明的资料和证据位置；以针对性实验补足技术证据缺口。
- [ ] T80 发布后复现与反馈整理（L/P）。资料：T74 发布材料；R24 环境和报告规范。产物：复现记录与问题清单。验收：记录复现环境、命令、结果差异和可操作的文档/代码修正；不包含个人账号或联系信息。

**出口：项目可复现、报告主张可信，关键设计与限制能由证据说明。论文发表不是项目完成的前置。**

## 阶段 8：缓冲与迭代，第 49～52 周

### B29：必要补验与下一年选择

- [ ] T81 关闭关键阻塞（L/P）。资料：前期失败/审阅记录及对应官方文档小节。产物：阻塞关闭表。验收：按正确性→复现→核心结论排序，逐项补证据；无法关闭项注明影响，不无目的加功能。
- [ ] T82 论文/面试反馈驱动补验（L/P）。资料：实际审阅/面试反馈、相关原文与源码。产物：有限补验报告。验收：每项补验说明回应的问题、对照与结论变化；无反馈则复查关键限制，不制造虚拟反馈。
- [ ] T83 年度证据归档与复盘（L/P）。资料：completed 记录、daily-record、阶段报告、R24。产物：年度能力/成果报告。验收：核对所有勾选项有完成记录，区分掌握/代码验证/研究贡献；统计投入与阻塞，保存可用复现入口。
- [ ] T84 下一条 ML Systems 主线决策（L）。资料：R19 第 5/9/11 章按实际发现择读；R25～R26 对应方向入口。产物：下一阶段 4 周计划。验收：从 runtime/服务调度/分布式/编译择一，给出真实问题、资料范围、最小实验与验收，不同时开启四条专项。

## 条件任务与暂缓范围

以下不计入必修进度。触发后也按完成模板记录；若不触发，标“不适用及原因”。第二配对/第二设备外部验证已在 T65 择一安排，不重复要求全部完成。

- [ ] O01 一个真实瓶颈的局部优化（P）。触发：T68 有明确证据且预算允许。资料：R09/R11/R12 的相关主题和所选代码。验收：语义/缓存正确性不退化，微基准与完整请求都测，给出开销减少及无收益场景；加速未成立则保留结论，不替换成熟路径。
- [ ] O02 受控量化实验（P）。触发：显存/草稿成本成为关键限制，主线已经正确。资料：所选量化后端官方文档与模型卡；R22 量化边界。验收：单独冻结 dtype/backend，比对成本、接受率与质量；目标量化后定义新目标分布，不声称保持原目标，不能混进公平 baseline。
- [ ] O03 torch.compile/Triton 或 CUDA Graph 实验（L/P）。触发：launch/控制或特定 shape kernel 成为瓶颈。资料：R25 对应基础教程，CUDA Graph 则查 R09 graph 主题。验收：先做一个最小实验，分开编译/捕获启动成本和稳态，cache/动态 shape/别名契约明确，测真实端到端收益及回退。
- [ ] O04 服务调度专项（L，通常下一年）。触发：T84 选择服务方向。资料：R26 vLLM 官方入门/指标/调度；R21 服务 07～09；R19 第 11 章。验收：固定到达模式与并发做最小压测，区分排队/TTFT/TPOT/ITL/吞吐，记录尾延迟和 KV 压力；单请求推测实验不冒充服务结果。
- [ ] O05 分布式推理专项（L，通常下一年）。触发：单卡容量限制且有设备预算。资料：R26 PyTorch Distributed 进程组/collectives；R19 第 9 章。验收：最小多进程 collective 正确并测通信；模型切分实验另立任务，不能只跑 all-reduce 就声称分布式推理完成。
- [ ] O06 技术主题针对性补缺（L）。触发：实验或代码审查发现 ABI、Linux 性能工具、编译器或 CUDA 方面的知识缺口。资料：对应官方文档/课程具体章节，开始前写入记录。验收：每个缺口有一个独立小实现/诊断任务，明确退出标准；不把“学完所有 AI Infra”设为目标。

## 每周与阶段结束检查

- 本周只推进了哪一个批次，当前阻塞是什么？
- 每个已勾任务是否有准确资料范围、代码/推导、复现命令和基本验收结果？
- 能否不看答案解释或复写一个核心部分？
- 是否混入未来 target 信息、评测集调参、隐藏同步或不公平 baseline？
- 是否对失败与未实现项如实标注？下一次只做哪一个任务？

每月按实际投入与验收调整周数；新增/替代任务必须沿用资料范围、产物、基本验收和完成记录四项要求。研究方向改变时同步更新 R22/R23 对应文档，保留决策原因。
