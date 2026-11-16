# 学习入口

本目录保存基础学习材料与独立验证。新增和修订内容统一遵循[学习写作约定](AUTHORING.md)：具体困境先于术语，设计原因、真实执行与证据必须连起来。建议顺序与实验边界见[学习路线](../Infra%20Introduction.md)。

## 交互复习

[T01～T19 交互复习室](https://mlsys-learning-room.sweetpuppy129.chatgpt.site)（公开；域名被拦截时用[本机入口](http://localhost:4173)，[启动与扩展](../website/README.md)）按原课程批次组织，每章先解释原因，再操作示意，最后可读原文与源码。复习标记和个人提醒只保存在本机，不设考试/解锁门槛；后续章节按稳定 ID 加入。上线与检查范围见[交付记录](../reports/2026-10-21-interactive-review-site.md)。

## 当前任务

T01～T20 已完成；T18 真实采样接线修复与 GPU/CPU 集成补验见[修复报告](../reports/2026-10-21-program-fixes.md)。2026-10-26 [S01 环境冻结](batches/b07-serving-foundation/s01-environment-freeze/README.md)完成：两套独立环境与项目、vLLM 最小加载/退出证据在库，下一步 S02。按[五个月计划](../plan/README.md)推进 vLLM 深入调优与 SGLang 对照，截止 2027-03-20；已完成章节无需重学。新读者仍可从[模型基础章节](batches/README.md)开始。

| 材料 | 状态与使用方式 |
| --- | --- |
| [stage-00](stage-00/README.md) | 既有环境、CUDA 资料与可信计时入口，持续复用 |
| [stage-01 历史材料](stage-01/README.md) | 旧编号下的 C++ 讲义、程序和练习，按实际缺口回查 |
| [按 B 批次组织的章节](batches/README.md) | B01～B06 完成；B07/S01 已落地，后续逐任务增加 |
| [stage-02 历史入口](stage-02/README.md) | 兼容说明；新章节请使用 B 批次目录 |
| [LLM 推理服务技术详解](LLM推理服务技术详解/README.md) | 已学 00～06 的记录保留；概念阅读与模型实现分开验收 |

stage-01/stage-02 是历史目录编号，不对应 TASKS 当前同号阶段。stage-02 保留兼容说明；新的模型基础材料按 TASKS 的 B 批次归档。后续 B07～B11 按实际任务增加材料，量化为条件选学，不预建空目录。

## 验证如何进入主项目

学习实验至少留下 reference、边界测试、运行命令与自己的解释。服务项目按 2026-10-26 的决定拆为 vLLM/SGLang 两个独立仓库与环境；[可导出源文件](../inference/projects/README.md)与[方向评估](../reports/2026-10-26-serving-direction.md)在库，`SOURCE.json` 记录来源 commit 和内容哈希。统一评测工具与跨框架报告继续放在本仓库 `benchmarks/` 和 `reports/`，后续跨仓接口需记录工具版本，不依赖本机私有路径。
