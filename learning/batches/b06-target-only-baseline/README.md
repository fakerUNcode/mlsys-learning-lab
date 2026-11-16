# B06 真实模型基线

B06 把玩具模型实验接到真实模型：先决定用谁和固定哪些条件，再检查缓存与生成，最后测执行成本。它是后续 vLLM/SGLang 服务调优的语义起点，不等于已经有在线服务结果。

为什么不能直接启动框架压测？输入模板、模型版本、精度或停止条件偷偷变了，都可能看起来“更快”，却不是同一份工作；缓存若省错了，速度数字也没有正确性基础。本批次先把这些关系讲清，之后框架实验仍需建立自己的版本条件和在线基线。

## 阅读顺序

| 章节 | 在解决什么困境 | 从哪里看起 |
| --- | --- | --- |
| T17 | 模型可能装不下；不同脚本重复抄参数可能偷偷换题 | [选型与实验配置清单](t17-model-selection/README.md)：为什么记录、谁读取、哪些只是记录 |
| T18 | 能生成文本不代表缓存与选择规则都对 | [从分数到生成](t18-real-forward-cache-sampling/README.md)：三输入编号走一遍真实状态 |
| T19 | 按下提交键的时间不等于计算完成的时间 | [怎样可信计时](t19-initial-benchmark/README.md)：秒表放在哪里、两条路径为何工作量不同 |
| T20 | 分散检查不容易看出整个阶段还缺哪项证据 | [阶段收尾与仓库导览](t20-stage-evidence-review/README.md)：查账、抽查，再画一张"每个小仓库在干什么"的地图 |

## 当前证据

- **T17**：历史选中并冻结 Qwen3-4B；单模型预算约 11.647 GiB。预算不是加载结果，manifest（实验配置清单）也不自动让全部字段生效。
- **T18**：2026-10-21 已接入 `apply_sampling_transforms()`；GPU/CPU 12 项检查通过，31 步实际概率与安装版 Transformers 对照误差 0，缓存摘要按实际送回记录。见[修复报告](../../../reports/2026-10-21-program-fixes.md)。
- **T19**：保留单请求贪心数据，三档上下文的分阶段计时、完整生成、显存与原始样本；未测随机采样、多请求在线排队或框架收益。
- **T20**：2026-10-21 完成（含同日销项轮）。47 项证据对账 44 项在库；T01 GPU（历史报告 + 当日快查 + 源码重建复验）、T18 12 项、T19 21 项（RAW 时钟复测）证据确认；cache 记账错误案例（"选出≠送回"）有复现与修复证据。原待确认清单 11 项销项（含 T18 batch/左 padding/thinking/跨实现采样、T19 采样吞吐与跨日、T10 低精度与后端、T17 哈希复验、时钟复诊、三份完成记录补录），4 项按原计划移交 S 系列。见[阶段报告](../../../reports/stage-02/2026-10-21-t20-stage-evidence-review.md)与[仓库导览章节](t20-stage-evidence-review/README.md)。T18 的更正只针对实现与证据，不要求用户重学、口述或独立复写。

## 证据入口

| 任务 | 配置/实现 | 记录 |
| --- | --- | --- |
| T17 | [配置清单](t17-model-selection/frozen_manifest.json)、[选型脚本](t17-model-selection/select_and_freeze.py) | [完成记录](../../../plan/completed/T17.md)、[旧选型报告](../../../reports/stage-02/2026-10-19-t17-model-selection.md) |
| T18 | [运行器](t18-real-forward-cache-sampling/target_runner.py)、[采样函数](t18-real-forward-cache-sampling/sampling_contract.py) | [完成与补验记录](../../../plan/completed/T18.md)、[旧测量](../../../reports/stage-02/2026-10-20-t18/t18_measurements.json) |
| T19 | [计时脚本](t19-initial-benchmark/run_t19.py) | [完成记录](../../../plan/completed/T19.md)、[旧报告](../../../reports/stage-02/2026-10-20-t19-initial-benchmark.md)、[原始样本](../../../reports/stage-02/2026-10-20-t19/t19_benchmark.json) |
| T20 | [对账脚本](t20-stage-evidence-review/audit_evidence.py) | [完成记录](../../../plan/completed/T20.md)、[阶段报告](../../../reports/stage-02/2026-10-21-t20-stage-evidence-review.md)、[对账 JSON](../../../reports/stage-02/2026-10-21-t20/evidence_audit.json) |

本次教学重写、实际调用核对和 CPU 最小复现见[审阅报告](../../../reports/2026-10-20-beginner-notes-review.md)。写作与审阅遵循[全局约定](../../AUTHORING.md)，不拿函数名和通过数量代替原因解释。

## 后续路线

B06 至此收尾，下一步进入[五个月服务计划](../../../plan/README.md)的 S01。原双模型预算与自研推测解码安排保留在[旧计划](../../../plan/ARCHIVED_RESEARCH_TASKS.md)，不再是本批次后续必修，也不改动历史冻结配置。
