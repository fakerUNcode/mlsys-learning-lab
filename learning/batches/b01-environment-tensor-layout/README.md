# B01：环境、Tensor 与布局

B01 属于 TASKS 阶段 1 的第 1 周，包含 T01～T04。它覆盖设备环境、Tensor 形状与广播、存储布局，以及已有 C++ 所有权能力的短验收。

| 任务 | 主题 | 章节 |
| --- | --- | --- |
| T01 | 环境分层检查：问题、理由、证据边界 | [T01](t01-environment-verification/README.md) |
| T02 | Tensor 创建、索引与广播 | [T02](t02-tensor-basics/README.md) |
| T03 | stride、连续性与别名 | [T03](t03-tensor-layout-and-storage/README.md) |
| T04 | C++ Buffer 所有权与移动 | [T04](t04-cpp-buffer-ownership/README.md) |

T02/T03 共用术语表见[terms.md](terms.md)，配图索引见[figure-index.md](figure-index.md)。完成证据集中在 [plan/completed](../../../plan/completed/) 和 [reports/stage-02](../../../reports/stage-02/)。
