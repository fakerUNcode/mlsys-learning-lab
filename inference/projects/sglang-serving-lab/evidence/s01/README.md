# 插头检查

等到完整服务阶段才发现 GPU 原生扩展不能执行，会让后面的调优计划失去起点。本目录保存 2026-10-26 的完整依赖安装、命令入口和小型 GPU 算子结果；先读 `runtime-check.json`，再对照原始日志。

像先给电机接电、观察能否转动，`runtime-check.json` 记录 `[2,128]` 的 BF16 根均方归一化实际误差为 0，Qwen3 已注册；这只验所测算子，不是完整模型与 HTTP 服务。`help.log` 是命令入口退出码 0 的输出，`pip-check.log` 记录 151 项依赖相容。

**已知问题保留：** `runtime-check.log` 有 Torch 2.8/CUTLASS 退出回调异常，最小重现为 `cutlass-exit-repro.log`。计算检查进程退出码仍为 0，但不能把它称作无错误退出；S13 服务实验前优先处理或回退并重验。未改写第三方源码、未屏蔽该异常。

`install.log` 展示分步构建 FlashInfer 的实际路径。完整条件在项目根目录 `manifest.json` / `requirements.lock`；新的复跑输出放到新的 `artifacts/` 文件中。
