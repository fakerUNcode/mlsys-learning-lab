# 学习进度

这里是全仓库的实验记录索引。状态描述仓库内材料、代码与验证证据，不代表任何读者的个人能力评价；目录或讲义已经存在本身不代表结论已验证。

## 当前进度

更新日期：2026-10-26。

| 项目 | 最新状态 | 证据与边界 | 下一步 |
| --- | --- | --- | --- |
| 环境与计时 | S01 当前环境冻结完成 | [双框架实测报告](../reports/2026-10-26-s01-environment-freeze.md)，旧环境保留，完整服务未验 | S02 计时与 GPU 执行 |
| C++ 第 00～03 节 | 已完成 | 既有 runtime、智能指针与 STL 程序及 CTest | 保留，按需回查 |
| C++ 模板与现代类型 | T04 工程与自动验证通过 | [Buffer 练习](../learning/batches/b01-environment-tensor-layout/t04-cpp-buffer-ownership/README.md)与[验证报告](../reports/stage-02/2026-10-08-t04-validation.md)；实现来源与自动检查范围见报告 | 保留回查 |
| C++20、ABI 等专题 | 按需补缺 | 不将讲义存在视为已掌握或必修 | 遇到扩展构建等问题再补 |
| PyTorch、梯度、模型前向 | B01/T01～T04 已验收；T05 数值验证通过；T06/T07 有程序证据；T08～T15 CPU 检查通过，T10 另有 GPU float64 检查；T16 有 toy GPU memory audit；T17 冻结真实 target（Qwen3-4B @ 40 位 revision）；T18 旧数据保留；2026-10-21 真实采样接线修复、12 项 GPU/CPU 检查通过 | [B 批次章节索引](../learning/batches/README.md)、[T08 Attention](../learning/batches/b03-attention/t08-scaled-dot-product-attention/README.md)、[T09 Attention](../learning/batches/b03-attention/t09-causal-mask-and-multihead/README.md)、[T10 数值与成本](../learning/batches/b03-attention/t10-numerical-stability-and-attention-cost/README.md)、[T11 四个 Decoder 模块](../learning/batches/b04-decoder-block/t11-embedding-residual-rmsnorm-swiglu/README.md)、[T11 报告](../reports/stage-02/2026-10-13-t11-validation.md)、[T12 位置与头映射](../learning/batches/b04-decoder-block/t12-rope-gqa-position/README.md)、[T12 报告](../reports/stage-02/2026-10-14-t12-validation.md)、[T13 小型 Decoder](../learning/batches/b04-decoder-block/t13-small-decoder-forward/README.md)、[T13 报告](../reports/stage-02/2026-10-14-t13-validation.md)、[T14 toy LM 与生成](../learning/batches/b05-generation-kv-resources/t14-tiny-lm-training-generation/README.md)、[T14 报告](../reports/stage-02/2026-10-15-t14-validation.md)、[T15 KV Cache](../learning/batches/b05-generation-kv-resources/t15-kv-cache-reference/README.md)、[T16 显存预算](../learning/batches/b05-generation-kv-resources/t16-memory-budget/README.md)、[T17 选型冻结](../learning/batches/b06-target-only-baseline/t17-model-selection/README.md)、[T18 前向缓存采样契约](../learning/batches/b06-target-only-baseline/t18-real-forward-cache-sampling/README.md) | T18 集成补验通过；T19 三档复测通过；下一步 S02 |
| LLM 推理服务 00～06 | 讲义与记录已保存 | 不等同模型部署或性能实验 | 用后续模型实现补充验证 |
| CUDA 与扩展优化 | 待推进 | 笔记与模块约定；无成熟自定义 kernel 项目 | B07/S02～S03 最小补缺，其余按瓶颈选学 |
| 模型级推理实验 | 已有真实模型 target runner（Qwen3-4B @ 冻结 revision，bf16/sdpa） | [T18 章节](../learning/batches/b06-target-only-baseline/t18-real-forward-cache-sampling/README.md)：缓存对照 11 项检查通过；T19 已有速度与 4096 上下文显存证据 | T18 采样集成已补验；T20 汇总后 S04 另建服务基线 |

目录编号沿用历史；新版五个月计划不回写旧日期。学习验收按仓库约定处理，状态索引记录任务产物与程序证据。

## 当前主线

当前按[五个月 vLLM/SGLang 服务调优](../plan/README.md)推进，截止 2027-03-20。T01～T20 已完成，2026-10-26 S01 独立环境、两项目及 vLLM 最小加载/退出验收完成，S02～S20 待推进。方向采用 vLLM 深做、SGLang 共用评测对照，下一步 S02；完整服务分别归 S04/S13。CUDA 仅做必要补缺，信息论研究与自研完整框架不扩为必修。继续记录实际净投入，预算暂按每周 12～15 小时滚动校准。

> 历史材料审阅：T17～T19 已按“具体问题→为什么→小例子→真实执行→证据”重写；当时 T18 未接入采样变换，不能用旧通过数量替代调用级证据；2026-10-21 已修复并完成真实模型补验，见[修复报告](../reports/2026-10-21-program-fixes.md)。详见[审阅与最小复现](../reports/2026-10-20-beginner-notes-review.md)。2026-10-21 又按同一约定重写 T16～T19 四章的行文（困境开场、连贯叙事、类比落地、边界集中），事实与证据范围不变，见[重写报告](../reports/2026-10-21-t16-t19-notes-rewrite.md)。

## 每日记录

| 日期 | 学习主题 | 结果 |
| --- | --- | --- |
| [2026-09-08](2026-09-08.md) | 建仓与环境入口 | 建立最小工程骨架 |
| [2026-09-09](2026-09-09.md) | 阶段 0 与性能基线 | 完成环境报告和 Vector Add 基准 |
| [2026-09-10](2026-09-10.md) | 路线收缩与 Stage 1 实验 | 跑通 C++、CTest 和 Sanitizer 闭环 |
| [2026-09-11](2026-09-11.md) | C++ 语法地基 | 修正引用、所有权和生命周期认识 |
| [2026-09-12](2026-09-12.md) | 智能指针与 STL | 第 02、03 节完成，下一步进入模板与类型特性 |
| [2026-09-14](2026-09-14.md) | LLM 推理服务前置知识 | 完成 00～03，下一步学习注意力复杂度与 FlashAttention |
| [2026-09-15](2026-09-15.md) | LLM 推理服务：注意力、带宽与调度 | 完成 04～06，下一步进入系统总览 |
| [2026-09-26](2026-09-26.md) | 年度路线与仓库职责更新 | 基础学习与年度项目拆分；学习成果保持原路径 |
| [2026-09-27](2026-09-27.md) | T01 设备验收与 T02 Tensor shape | CUDA Toolkit/kernel 验收通过；完成 Tensor、索引、广播练习及独立复写 |
| [2026-10-08](2026-10-08.md) | T03/T04 收尾、T05 数值验证与程序导读重写 | T03/T04 已验收；T05 float64 对照与 gradcheck 通过；T04/T05 已补齐前置知识、设计决策和证据映射 |
| [2026-10-09](2026-10-09.md) | Stage-02 章节目录整理与 T06 梯度模式实验 | 章节入口按 `tNN-章节名` 归整；T06 实验与术语说明复核通过；T05 数值验证记录完成 |
| [2026-10-11](2026-10-11.md) | T08 单头与 T09 因果多头 Attention | T08 三组 CPU float64 reference/SDPA 对照及 T09 六项 CPU 语义检查通过 |
| [2026-10-12](2026-10-12.md) | T10 数值稳定性与 Attention 成本 | 朴素 softmax 溢出与减最大值对照、全 mask 行约定、序列翻倍资源账；5 项 CPU 检查通过 |
| [2026-10-13](2026-10-13.md) | T11 Decoder Block 基础模块 | Embedding、残差、RMSNorm、SwiGLU 四个独立模块；6 项 CPU reference 检查通过 |
| [2026-10-14](2026-10-14.md) | T12 位置语义、T13 小型 Decoder 前向与第一月复盘 | T12 四个例子和 12 项 CPU 检查；T13 token IDs→logits shape 路径及 5 项 CPU 检查 |
| [2026-10-15](2026-10-15.md) | T14 小模型训练与逐 token 生成 | 固定样本 next-token loss 过拟合、两个 greedy prefix、sampling 重放及 4 项 CPU 检查 |
| [2026-10-17](2026-10-17.md) | T15 KV Cache reference 与 T16 显存预算 | 51 步缓存对照 atol=1e-12；权重/KV/激活 CUDA 审计与假设容量表 |
| [2026-10-19](2026-10-19.md) | T17 模型选型、许可与版本冻结 | 选定并冻结 Qwen3-4B（apache-2.0，40 位 revision，REST API 独立核对）；manifest 含 tokenizer/双 EOS/dtype/依赖 |
| [2026-10-20](2026-10-20.md) | T18 真实前向、缓存与采样契约 | 旧 11 项检查保留；独立变换函数通过，当时真实生成未接入变换并重新待补验；2026-10-21 已修复，见新报告 |
| [2026-10-21](2026-10-21.md) | 交互复习网站与 T16～T19 笔记重写 | 网站覆盖 T01～T19；四章笔记按“先讲为什么”重写行文，内嵌示例实际执行通过，事实与原始数据不变 |
| [2026-10-26](2026-10-26.md) | S01 双框架环境与方向评估 | 两项目独立安装、模型/依赖冻结、vLLM 最小加载/退出与 15 项核对；上游退出诊断保留，完整服务未验 |

## 更新规则

每天结束学习时记录四项内容：

1. 今天实际完成了什么；
2. 哪些命令、测试或输出可以证明；
3. 哪些概念仍然不会；
4. 下一次只推进哪一个明确任务。

总路线和阶段验收标准见 [Infra 学习指南](../Infra%20Introduction.md)，当前课程入口见 [PyTorch 与模型基础](../learning/batches/README.md)。

## 网站复习

[2026-10-21](2026-10-21.md)：把 T01～T19 做成可继续扩展的交互教学网站；[源码与运行说明](../website/README.md)、[交付验证](../reports/2026-10-21-interactive-review-site.md)。本机复习记录与仓库工程验收分开。
