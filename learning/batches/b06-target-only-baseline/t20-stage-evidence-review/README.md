# T20 阶段收尾：给整个阶段查一次账，给仓库画一张地图

## 这次要解决什么问题

阶段 1 做完了 19 个任务（T01～T19）。它们分散在 6 个批次目录、十几份验证报告和二十多个 JSON 数据文件里。在进入五个月服务调优计划（S01 起）之前，有两个具体的麻烦必须先处理掉：

**麻烦一：账对不上会迷路。**"都通过了吗"这句话现在没法一口回答——因为证据分三种：有的脚本就在仓库里、随时能重跑（比如 T18 的 15 项回归测试）；有的只有当时留下的报告和数据、源码并没入库（比如 T01 的自定义 kernel 临时脚本存在 `/tmp`，机器一重启就没了）；还有的按仓库规矩"该有一份完成记录"却一直没补。现在不逐项对清楚，等两三个月后 vLLM 实验出了问题、想回头找"当时 GPU 的基准数是哪个文件"时，就要在十几个目录里瞎翻。

**麻烦二：新读者（包括几个月后的自己）看不懂仓库结构。**这个仓库不是一个程序，而是**十几个各自独立的小仓库拼成的一个实验室**：每个任务目录自带脚本、教材和证据，能单独进去跑；顶层还有计划、报告、基准、网站这些"职能部门"。缺一张"每个小仓库是干什么用的"的地图，初学者打开仓库第一眼就是十几块路牌，每块都写着字，但不知道该先去哪。

所以 T20 只做三件事，**不重做任何 T01～T19 的实验**（这是任务清单的约定）：**对账**（核对每项证据是否真的在库里）、**抽查**（复跑不依赖 GPU 的回归测试、做一次最小的 GPU 快查）、**画地图**（写你正在看的这份文档）。打个比方：一栋楼装修完工要交工，物业做的事不是把每个房间重新装修一遍，而是逐项核对验收单（哪些发票在、哪些丢了要登记），再画一张管线图贴在门口，后来的人哪儿坏了知道去哪找。

正式的阶段报告（对账明细、环境、复现命令）在[这里](../../../../reports/stage-02/2026-10-21-t20-stage-evidence-review.md)；本文负责把同一件事讲成人话。

## 先说结论

- **对账 47 项：44 项通过、3 项缺失**。缺的是 `plan/completed/T01.md`、`T05.md`、`T07.md` 三份完成记录——**同日第二轮已补录销项**（文件头标注补录来源）。
- **T01 GPU 证据在**：2026-09-27 的历史验收报告在库；今天（2026-10-21）另做了一次最小 GPU 快查——用 CPU 独立算出参考答案再和 GPU 结果逐位比对，一致。**历史临时脚本未入库的限制也已销项**：按原参数重建了 Triton/原生 `.cu`/profiler 三份源码入库，当天复验三项全过。
- **T18～T19 证据在**：10-21 修复后的测量 JSON（T18 共 12 项、T19 共 21 项，`all_passed` 均为 true）和原始样本都在库；15 项离线回归测试今天复跑全过。
- **一个缓存记账错误案例**（"选出来了"≠"已放进缓存"）有完整的问题、复现与修复证据，下文专讲；销项过程中同类接线错误在新代码里复发一次，被桥接检查当场抓住（见[阶段报告](../../../../reports/stage-02/2026-10-21-t20-stage-evidence-review.md)）。
- **待确认清单已全部处理**：11 项销项、4 项按原计划移交 S 系列任务（完整 GPU 时间线→S02，在线并发→S04，跨框架采样→S13/S16），明细见下文"还欠什么"。

## 阶段 1 到底干了什么：四个台阶

如果只允许用一段话概括这 19 个任务：**从"会写 PyTorch 小程序"走到"在一块真实显卡上，让一个 40 亿参数的真实模型端到端生成文字，并且能可信地计时"。**这段路分四个台阶，每个台阶解决上一个台阶留下的具体问题：

| 台阶 | 任务 | 解决的问题 | 一句话比喻 |
| --- | --- | --- | --- |
| ① 认识工具 | T01～T04 | 机器的 GPU 能不能用？Tensor 的形状、索引、存储布局是什么？C++ 里谁负责释放内存？ | 开工前先体检、认积木 |
| ② 让程序从错误中学习 | T05～T07 | 误差是怎么一层层分摊回去的（链式法则）？一个完整训练循环长什么样？ | 教会程序"错了怎么改" |
| ③ 亲手搭一遍 Transformer | T08～T13 | 注意力、因果 mask、多头、RMSNorm、RoPE、GQA 每个零件是什么？拼起来数据怎么流？ | 把黑盒子拆开逐个零件摸一遍 |
| ④ 从玩具到真实 | T14～T19 | 怎么生成 token？KV 缓存省在哪？显存装不装得下？真实模型的缓存、采样、速度怎样？ | 用真食材真灶台做一道菜 |

台阶④内部有个重要的接力关系：T16 算显存账（按公式估），T17 按账本选定 Qwen3-4B 并把实验条件冻结成一份机器可读的清单（manifest），T18 用这份清单检查"缓存与采样在真实模型上是否正确"，T19 拿 T18 的运行器测速度和显存。**每一步都踩在上一步的产物上**——所以 T20 查账时也是顺着这条链查的。

## 仓库地图：每个独立小仓库在干什么

这个仓库像一所实验学校：顶层每个目录是一个"职能部门"，`learning/` 里每个任务目录是一间"独立实验室"。下面两张表分别讲清楚。

### 顶层：职能部门

| 目录 | 它在解决什么问题 | 里面最该看的 |
| --- | --- | --- |
| [plan/](../../../../plan/README.md) | 指挥部：五个月干什么、每步怎么才算完成。任务清单是"合同"，勾选必须配证据 | [TASKS.md](../../../../plan/TASKS.md) |
| [learning/](../../../../learning/README.md) | 教科书：19 章课程，每章配一个能独立运行的小实验 | [batches/ 目录](../../README.md) |
| [reports/](../../../../reports/README.md) | 实验记录本：每章的验收报告和原始数据（JSON）都在这，结论必须能对回数据 | [阶段导航表](../../../../reports/README.md#阶段导航) |
| [daily-record/](../../../../daily-record/README.md) | 工作日记：每天干了什么、净投入几分钟 | 按日期命名的文件 |
| [benchmarks/](../../../../benchmarks/README.md) | 秒表规范：怎样计时才算数（预热、同步、多采样），附一个向量加法示例 | 目录内 README |
| [scripts/](../../../../scripts/README.md) | 体检处：一键检查当前环境 | `check_environment.sh` |
| [cuda_kernels/](../../../../cuda_kernels/README.md) | 2026-11-01已加入41个教学/对照版本：从规约走到矩阵乘法、归一化、融合与注意力；每版都有源码与笔记 | [构建与实验](../../../../cuda_kernels/README.md) |
| [pytorch_extensions/](../../../../pytorch_extensions/README.md)、[compiler/](../../../../compiler/README.md)、[inference/](../../../../inference/README.md) | 扩展、编译器与推理服务的主题入口；当前实现范围以各自README为准 | 各自 README |
| [tests/](../../../../tests/README.md) | 跨模块测试的约定入口 | 目录内 README |
| [Operator-notes/](../../../../Operator-notes/) | 手册架：CUDA 与 GPU 架构的专题笔记，查漏时翻 | 按主题分目录 |
| [website/](../../../../website/README.md) | 交互复习室的源码：静态网页，本地也能跑，不动任何实验程序 | 目录内 README |
| [build/](../../../../build/) | C++ 练习的构建产物，可随时重新生成，不手改 | — |

### 每章一个的小仓库（B01～B06）

每个任务目录都是"进门就能跑"的：README 讲清问题和步骤，脚本做实验，报告存证据。下表是每间实验室的一句话介绍——想深入哪间，点章节链接。

| 小仓库 | 在解决什么问题 | 留下的关键产物 |
| --- | --- | --- |
| [T01 环境验收](../../b01-environment-tensor-layout/t01-environment-verification/README.md) | 这台 WSL 机器到底能不能用 GPU、能不能编译 CUDA？先把环境疑点排掉，以后出错才知道查哪层 | 环境快照 + GPU 加法/Triton/nvcc/profiler 通过记录 |
| [T02 Tensor 基础](../../b01-environment-tensor-layout/t02-tensor-basics/README.md) | Tensor 的形状、索引、广播规则——所有后续代码的地基 | 12 道预测题 + 脚本核对 |
| [T03 布局与存储](../../b01-environment-tensor-layout/t03-tensor-layout-and-storage/README.md) | 为什么转置不复制数据？view/reshape/连续性是怎么回事——"同一柜子、不同摆法" | stride 实验 + 批阅 |
| [T04 C++ 所有权](../../b01-environment-tensor-layout/t04-cpp-buffer-ownership/README.md) | C++ 里谁负责释放内存——"谁拿钥匙谁锁门" | Buffer 练习 + ASan/UBSan 检查 |
| [T05 链式法则](../../b02-gradients-training-loop/t05-chain-rule-and-finite-differences/README.md) | 误差怎么一层层分摊回每个参数 | 手算 + 有限差分对照 |
| [T06 梯度累积与推理模式](../../b02-gradients-training-loop/t06-gradient-accumulation-and-inference-modes/README.md) | 重复反向传播会发生什么？推理时为什么要关梯度 | 故障对照实验 |
| [T07 训练循环](../../b02-gradients-training-loop/t07-mlp-training-loop/README.md) | 把数据、模型、损失、优化器串成完整闭环 | [train_mlp.py](../../b02-gradients-training-loop/t07-mlp-training-loop/train_mlp.py) |
| [T08 单头注意力](../../b03-attention/t08-scaled-dot-product-attention/README.md) | 注意力=按相关程度加权查字典，亲手乘一遍 | 与 PyTorch SDPA 对照，误差 1e-16 级 |
| [T09 因果 mask 与多头](../../b03-attention/t09-causal-mask-and-multihead/README.md) | "考试不许看后面答案"的 mask；多本字典并行 | 6 项 CPU 检查 |
| [T10 数值稳定与成本](../../b03-attention/t10-numerical-stability-and-attention-cost/README.md) | softmax 为什么会溢出？注意力为什么是平方贵 | CPU/GPU 溢出对照 + 成本记账 |
| [T11 四个基础模块](../../b04-decoder-block/t11-embedding-residual-rmsnorm-swiglu/README.md) | Embedding、残差、RMSNorm、SwiGLU 每个小零件 | 可单独运行的四个小模块 |
| [T12 RoPE 与 GQA](../../b04-decoder-block/t12-rope-gqa-position/README.md) | 位置信息怎么进模型；KV 头怎么分组省缓存 | 旋转/头映射实验 + 反例 |
| [T13 小型 Decoder](../../b04-decoder-block/t13-small-decoder-forward/README.md) | 把零件拼成一整个解码器，数据怎么流 | token 到 logits 的全链路记录 |
| [T14 训练并生成](../../b05-generation-kv-resources/t14-tiny-lm-training-generation/README.md) | 训练一个小语言模型，逐 token 生成并看清每步 logits | 过拟合 8 标签 + 逐步生成记录 |
| [T15 KV Cache](../../b05-generation-kv-resources/t15-kv-cache-reference/README.md) | 生成时为什么不用重算历史——"听写时已写的字不用重写" | 有/无缓存 51 步对照，误差 1e-16 级 |
| [T16 显存预算](../../b05-generation-kv-resources/t16-memory-budget/README.md) | 权重、KV、激活各占多少——先算账再买东西 | 通用公式 + CUDA 实测审计 + 容量表 |
| [T17 选型与冻结](../t17-model-selection/README.md) | 按账本选模型，并把"不许偷偷变"的条件写死成清单 | [frozen_manifest.json](../t17-model-selection/frozen_manifest.json) |
| [T18 真实前向与采样](../t18-real-forward-cache-sampling/README.md) | 真实模型上：缓存对不对、采样规则对不对 | [target_runner.py](../t18-real-forward-cache-sampling/target_runner.py) + 12 项检查 |
| [T19 初始基准](../t19-initial-benchmark/README.md) | 这台机器跑这个模型多快、多占显存——秒表该放哪 | 21 项检查 + 全样本 JSON |
| T20（本章） | 交工查账 + 画地图 | 本文 + [阶段报告](../../../../reports/stage-02/2026-10-21-t20-stage-evidence-review.md) |

## 一个真实的错误案例："选出来了"不等于"已放进缓存"

T20 的验收要求里专门有一条：**报告必须包含一个 shape/mask/cache 错误案例，并给出复现和修复的证据。**这不是走形式——阶段 1 真的出过这样的错误，而且它的伪装性值得每个初学者见识一次。

### 当时发生了什么

T18 的生成循环本来应该是这个顺序（对照 [target_runner.py](../t18-real-forward-cache-sampling/target_runner.py) 的 `generate` 函数）：

```text
prefill（读入整段提示词，缓存记下全部历史）
循环：
  ① 拿到最后一步的原始分数（logits，15 万维，每个词一个分）
  ② 做采样变换（温度 → top-k → top-p），决定"下一个词在哪些候选里挑"
  ③ 选出下一个 token —— 注意：此刻它只是被"选出来"，还没送回模型
  ④ 把它送回模型做一次前向（decode_step）—— 这一步执行完，缓存长度才 +1
```

2026-10-20 之前的程序有两个错（同一轮修复解决，[修复报告](../../../../reports/2026-10-21-program-fixes.md)）：

**错误一（本案例的主角，cache 类）：日志把第③步当成了第④步。**每选出一个 token，运行日志就立刻把缓存长度记成 +1。可是如果这个 token 恰好命中停止符（EOS），循环到此为止，第④步根本不会执行——缓存实际上没有变长，日志却写着变长了。用"听写"的比喻：你刚在草稿上圈定了下一个字（③），还没抄到正文里（④），记账本就已经把这个字算进正文长度了。差一拍的危害不小：缓存长度直接决定下一个 token 的位置编号、决定注意力掩码能看到哪些历史。账错一拍，轻则排障时被日志带偏，重则后续所有"位置从缓存长度推算"的代码跟着错，生成结果悄悄变味。

**错误二（配角，但同样是真金白银的代价）：一个"末行视图"把整段提示词的分数钉在显存里。**prefill 返回的是整段提示词、每个位置、15 万维的完整分数表；生成循环只需要最后一行。Python 切片默认不复制数据、只留一个"看进原表的窗口"（这正是 T03 讲的视图概念）——于是为了捏着一行的数据，整张表在整场生成期间都释放不掉。修复是把最后一行 `clone()` 成独立副本、然后立刻删掉对整张表的引用（见 `generate` 里的注释）。这个案例说明 T03 学的"存储与视图"不是纸上谈兵：一个不起眼的视图引用，能白白占住几个 GB 的显存。

顺带一提，同一批修复里还有一个典型 shape 错误：采样变换函数直接喂了一维分数，而库函数默认输入有 batch 维（形状 `[批, 词表]`），要先把一维补成 `[1, 词表]` 才能对上——形状差一维，程序不是报错就是算错。

### 怎么复现（不需要 GPU，一分钟）

修复的同时给这三个错误各配了一条"永远盯住它"的回归测试，在 [test_regressions.py](../t18-real-forward-cache-sampling/test_regressions.py) 里。和真实测量的区别：回归测试用"替身前向"（一个假的、行为可控的模型函数）把生成循环套住，专门观察循环本身怎么记账——所以不需要下载 8 GB 权重，任何机器都能跑：

```bash
# 仓库根目录；15 项全部通过时输出 OK、退出码 0
.venv/bin/python learning/batches/b06-target-only-baseline/t18-real-forward-cache-sampling/test_regressions.py
```

和本案例直接相关的两条：`test_generate_applies_top_k_and_records_real_cache`（变换确实在真实生成里生效；缓存长度只在 token 真正送回后才增长）与 `test_first_trace_does_not_pin_all_prompt_logits`（第一步之后整段提示词的分数不再被钉在内存里）。**T20 今天（2026-10-21）复跑了这套测试：15 项全过**，[运行日志](../../../../reports/stage-02/2026-10-21-t20/regressions-rerun.log)已存档。

### 修复后真实模型上的证据

替身测试证明"循环逻辑对了"，还要证明"真模型上数值也对"。修复后的 GPU 测量（[t18_measurements.json](../../../../reports/2026-10-21-program-fixes/t18_measurements.json)，12 项全过）里有一项 B6 对照：让修好的生成循环真实生成 31 步，每一步变换后的概率分布，与独立调用安装版 Transformers 库的处理链逐个比对——**最大误差为 0**，且物理缓存长度逐层一致。旧的错误数据没有被删掉或改写：2026-10-20 的旧测量和 10-21 修复后首轮失败样本都原样保留，用来对照"修复前后到底差在哪"。

这个案例给初学者的教训只有一句话：**检查"零件对不对"（单独函数通过）不能代替检查"装配线接没接上"（真实调用路径）**——三个处理函数各自全过，主循环却没接它们，这种错靠看通过数量是发现不了的。

## 对账单：每个任务凭什么算完成

下面是 T20 逐项核对后的结果（完整机器可读版在 [evidence_audit.json](../../../../reports/stage-02/2026-10-21-t20/evidence_audit.json)，47 项）。状态含义：**可重跑**=脚本/数据在库，按报告命令能再执行；**历史记录**=结论有效但当时的源码或环境不可完整重放；**待确认**=按约定该有而目前没有的东西。

| 任务 | 核心结论（一句话） | 关键证据 | 状态 |
| --- | --- | --- | --- |
| T01 | 2026-09-27 环境/GPU/CUDA Toolkit 12.8 验收通过 | [报告](../../../../reports/stage-02/2026-09-27-t01-environment.md) + 2026-10-21 快查与源码复验 | 可重跑 ✅（重建源码入库；完成记录已补录） |
| T02～T04 | Tensor/广播/布局/C++ 所有权练习完成 | 各章 README + 完成记录 T02～T04 | 可重跑 ✅ |
| T05～T07 | 链式法则、梯度模式、训练循环验证通过 | [T05 报告](../../../../reports/stage-02/2026-10-08-t05-validation.md)、[T06 报告](../../../../reports/stage-02/2026-10-09-t06-validation.md)、[T07 报告](../../../../reports/stage-02/2026-10-10-t07-validation.md) + train_mlp.py | 可重跑 ✅（T05/T07 完成记录缺，见下） |
| T08～T10 | 注意力、mask、数值稳定；T10 另有 GPU float64 检查 | 各验证报告 | 可重跑 ✅ |
| T11～T13 | Decoder 零件与小型前向，数据流有逐步记录 | 各验证报告 + 原始数据目录 | 可重跑 ✅ |
| T14～T16 | 生成、KV Cache 对照（误差 2.2e-16）、显存预算审计 | 各验证报告 | 可重跑 ✅ |
| T17 | 选定并冻结 Qwen3-4B（40 位 revision 入 manifest） | [manifest](../t17-model-selection/frozen_manifest.json) + [报告](../../../../reports/stage-02/2026-10-19-t17-model-selection.md) | 可重跑（选型网络查询未重跑）✅ |
| T18 | 真实前向/缓存/采样正确；10-21 修复后 12 项全过 | [修复测量 JSON](../../../../reports/2026-10-21-program-fixes/t18_measurements.json) + 今日回归复跑 | 可重跑 ✅ |
| T19 | 三档上下文计时/显存基线；RAW 时钟复测 21 项全过 | [修复复测 JSON](../../../../reports/2026-10-21-program-fixes/t19_benchmark_rawclock.json) | 可重跑（约 152 秒/轮）✅ |

## 还欠什么：原待确认清单的去向

查账亮出的欠条，同日第二轮已逐项处理完——**11 项销项、4 项按原计划移交**。给初学者一句话版：

- **补上的手续与源码**：三份完成记录补录（T01/T05/T07）；T01 的 Triton/`.cu`/profiler 源码按历史参数重建入库并复验全过——"完整重放受限"不再是欠条（但重建版是等价复现，不是历史原件找回）。
- **补上的实验**（全部当天真实运行、原始 JSON 存档在[报告目录](../../../../reports/stage-02/2026-10-21-t20/)）：T18 的 batch>1、左 padding、thinking 模式、同 seed 跨实现采样对照；T19 的采样吞吐（新增 `--sampling` 开关，与 greedy 同量级）与跨日对照；T10 的低精度 softmax 溢出与 SDPA 三后端实测（S=4096：flash 3.14 ms 对 math 70 ms）；T17 的冻结幂等复验（本地与远端分片内容哈希逐一相同）；时钟口径当日复诊（RAW 与 GPU 事件一致、perf_counter 偏慢 7%）。
- **两个值得记住的数字**：批处理 B=4 时聚合吞吐 134 tok/s，约为单请求的 4.3 倍——"一次前向读一遍权重、顺便服务 4 条请求"的摊薄效应；thinking 模式下模型先"想"了 382 个 token 才开始正面回答——这也是为什么 T18/T19 默认关闭它做对照。
- **仍然移交的**（不是欠账，是本就属于后面任务的活）：GPU kernel 级完整时间线→S02（本机 WSL2 的 nsys 采不到 GPU 活动表，阻塞证据已存，API 时间线与 chrome trace 作替代）；在线多请求/排队→S04/S07；跨 vLLM/SGLang 的采样对照→S13/S16。

## 自己动手复核（约三分钟）

```bash
# ① 证据对账：核对本文引用的所有文件是否在库（只读，输出 JSON）
.venv/bin/python learning/batches/b06-target-only-baseline/t20-stage-evidence-review/audit_evidence.py \
  --output /tmp/my-t20-audit.json

# ② 复跑 15 项离线回归（含本文错误案例的两条测试；不需要 GPU）
.venv/bin/python learning/batches/b06-target-only-baseline/t18-real-forward-cache-sampling/test_regressions.py

# ③ 只看现成结论：打开两个 JSON 的 all_passed 字段
.venv/bin/python -c "import json; print(json.load(open('reports/2026-10-21-program-fixes/t18_measurements.json'))['all_passed'], json.load(open('reports/2026-10-21-program-fixes/t19_benchmark_rawclock.json'))['all_passed'])"
```

命令①核对本文引用的证据文件（含销项后补录的三份完成记录与重建源码，应全部 OK；可选项缺席只警告）。销项轮的全部实验命令见[阶段报告](../../../../reports/stage-02/2026-10-21-t20-stage-evidence-review.md)的"复现"一节。
