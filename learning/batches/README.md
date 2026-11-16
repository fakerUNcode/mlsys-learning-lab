# 按 B 批次学习

本目录按 [任务清单](../../plan/TASKS.md) 的 B 批次组织章节。任务清单的 Stage 是路线大阶段，B 是学习/交付批次，T 是可独立阅读和验收的任务。仓库原有的 `learning/stage-02` 是历史路径，不能据此判断当前路线处于 Stage 2；旧入口保留在[兼容说明](../stage-02/README.md)。

## 基础留存

模型基础保留 B01～B06，原任务编号不变。当前进度：B06 全部完成（T20 于 2026-10-21 收尾阶段复核并同日销项全部待确认：11 项补验/补录、4 项移交 S 系列）。T08～T10 有 CPU 程序证据，T10 另有 CUDA GPU 数值检查；T11～T13 的模块、位置实验与小型 Decoder 前向有 CPU 证据；T14 有固定样本训练和逐 token 生成 CPU 证据；T15 有单层 CPU float64 prefill/decode 缓存对照；T16 有 toy 双模型 CUDA 显存审计和假设容量表；T17 已按实测预算选定并冻结真实 target（Qwen/Qwen3-4B @ 40 位 revision，许可/依赖/tokenizer 契约入 manifest）。T18 真实采样接线已修复，GPU/CPU 共 12 项检查通过；T19 已有单请求离线 benchmark。T13 的推测解码算法仅作历史职责导读，当前项目改为[五个月服务调优](../../plan/README.md)。

| 批次 | 主题 | 任务 | 章节入口 | 状态 |
| --- | --- | --- | --- | --- |
| B01 | 环境、Tensor 与布局 | T01～T04 | [B01 目录](b01-environment-tensor-layout/README.md) | 现有材料已迁入 |
| B02 | 梯度与训练闭环 | T05～T07 | [B02 目录](b02-gradients-training-loop/README.md) | 现有材料已迁入 |
| B03 | Attention | T08～T10 | [B03 目录](b03-attention/README.md) | T08～T10 均有 CPU 证据；T10 另有 GPU float64 检查，未测低精度/性能 |
| B04 | Decoder Block | T11～T13 | [B04 目录](b04-decoder-block/README.md) | T11～T13 完成；T13 未测真实模型、GPU、低精度、缓存及性能 |
| B05 | 生成、KV 与资源估算 | T14～T16 | [B05 目录](b05-generation-kv-resources/README.md) | T14～T16 完成 |
| B06 | 真实 target-only baseline | T17～T20 | [B06 目录](b06-target-only-baseline/README.md) | T17～T20 完成；T20 含全仓库初学者导览 |

后续阶段按同样方式逐批增加 B 目录；没有实际章节时不预先创建空任务目录。每个 B 目录保留任务清单对应的 T/S 子目录，便于独立运行、复用与验收。

## 服务主线

| 批次 | 时间 | 主题 | 任务 |
| --- | --- | --- | --- |
| B07 | 第 1 月 | [服务起步](b07-serving-foundation/README.md)：S01 环境冻结完成；最小 CUDA/计时与服务待做 | S01～S04 |
| B08 | 第 2 月 | 统一压测与源码瓶颈 | S05～S08 |
| B09 | 第 3 月 | vLLM 调优与工程改动 | S09～S12 |
| B10 | 第 4 月 | SGLang 迁移与对照 | S13～S16 |
| B11 | 第 5 月 | 稳定性、复现与求职材料 | S17～S20 |

B07/S01 已有[导读与实测](b07-serving-foundation/s01-environment-freeze/README.md)，2026-10-26 完成；S02～S20 仍为计划，未预建空实现。旧 B07～B29/T21～T84 的含义见[归档](../../plan/ARCHIVED_RESEARCH_TASKS.md)，不再计入当前必修。

阶段计划与目录入口分开维护：任务顺序、依赖和验收要求以 TASKS 为准；已落地材料以对应 B 目录为准。
