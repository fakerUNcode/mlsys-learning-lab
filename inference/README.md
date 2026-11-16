# 推理项目

T18 的 Transformers 程序能生成文字，但不能说明另一个框架能在本机启动；把两个框架装进同一环境，又可能让它们互相替换依赖。本模块将 vLLM/SGLang 的运行入口和条件分别保存，各用独立环境，共享冻结模型与后续评测协议。

像两间独立厨房用同一批食材试菜：各自 `requirements.lock` 管工具，`manifest.json` 管模型、输入规则和启动参数。边界是，共用 GPU 仍会互相干扰，实验要顺序运行；同一食材也不代表两道菜用了同样的份量，后续必须核对实际 token 数和缓存冷热。

## 当前入口

- [两个项目](projects/README.md)：可导出源文件、模型/依赖锁与 S01 原始结果；实际独立本地仓库位于学习仓库旁边，以 `SOURCE.json` 记录导出内容。
- [S01 导读](../learning/batches/b07-serving-foundation/s01-environment-freeze/README.md)与[实测报告](../reports/2026-10-26-s01-environment-freeze.md)：安装、vLLM 最小加载/退出、SGLang 原生算子与已知退出诊断。完整服务分别归 S04/S13。
- [T18 真实模型 runner](../learning/batches/b06-target-only-baseline/t18-real-forward-cache-sampling/README.md)与[T19 离线 benchmark](../learning/batches/b06-target-only-baseline/t19-initial-benchmark/README.md)：基础证据保留；T18 采样接线已于 2026-10-21 修复补验，T19 不是在线服务压测。

## 后续约定

服务启动/停止、健康检查、配置与工程改动各归框架独立项目；本目录保留 S01 可审阅快照。统一客户端与指标由本仓库 `benchmarks/` 维护，报告由 `reports/` 索引，跨仓使用必须记录协议与工具版本，不复制两套基础设施。

先验证模型/生成语义和错误路径，再讨论性能。区分输入预填充、已有缓存的逐 token 解码与完整请求；记录设备、模型 revision、精度、seed、实际输出长度和原始结果。不把一个算子、一次加载或退出码 0 外推为完整服务、无告警清理或生产稳定性。
