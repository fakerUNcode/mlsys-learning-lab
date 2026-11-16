# Benchmarks

统一保存可复现的性能基准。这里负责输入生成、正确性校验、warmup、计时、统计与结果输出；被测实现应放在所属模块中。

## 当前状态

| 项目 | 状态 | 说明 |
| --- | --- | --- |
| 向量加法 | 可运行 | 使用 PyTorch 比较 CPU 或 CUDA 路径 |
| 自写CUDA算子 | 40个前向/库对照版本可测 | [独立基准](../cuda_kernels/tests/README.md)，五轮原始设备事件时间；反向仅验证正确性 |
| 公共计时器 | 待实现 | 后续抽取同步和统计逻辑 |
| 结果格式 | 待实现 | 后续增加 JSON/CSV schema |
| target-only 离线基线 | 已有独立章节 | [T19](../learning/batches/b06-target-only-baseline/t19-initial-benchmark/README.md)，尚非在线服务指标 |
| vLLM/SGLang 统一压测 | 计划中 | [S05～S07/S16](../plan/TASKS.md)，逐请求数据、速率/并发、尾延迟与失败统计 |

当前按[五个月计划](../plan/README.md)新增服务压测：客户端墙钟与 GPU 计时分开，固定负载/输出/缓存协议，支持两个框架并复用统计。服务端配置由两个独立框架项目维护，S01 可导出源文件见 [inference/projects/](../inference/projects/README.md)；统一客户端仍在本模块维护，跨仓使用时记录工具版本。报告和原始结果归 `reports/`。开始 S05/S06 时再创建实现，不把既有向量加法当服务性能证据。

## 快速运行

从仓库根目录执行：

```bash
python benchmarks/benchmark_vector_add.py \
  --device cpu --n 1048576 --warmup 5 --iters 20
```

GPU 示例：

```bash
python benchmarks/benchmark_vector_add.py \
  --device cuda --n 16777216 --warmup 20 --iters 100 \
  --dtype float32
```

该脚本测量 PyTorch 已有向量加法，不是自定义 `.cu` kernel。GPU 路径使用 CUDA Event 并进行必要同步。

## 指标解释

- `p50_ms`：中位延迟，描述典型运行。
- `p95_ms`、`p99_ms`：尾延迟，帮助观察抖动。
- `std_ms`：采样离散程度。
- `effective_read_write_bandwidth_GB_s`：按两次读取、一次写入估算的有效带宽，不等于硬件峰值。

比较两个实现时，设备、dtype、输入规模、warmup、迭代次数和同步方式必须一致。

## 目录约定

```text
benchmarks/
├── README.md
├── common.py              # 规划：计时与结果 schema
├── benchmark_<topic>.py   # 每个主题一个入口
└── results/               # 规划：摘要可提交，大文件忽略
```

新增脚本应支持适用的 `--device`、`--warmup`、`--iters`、`--seed` 和 `--output` 参数，并在计时前完成正确性检查。

## 完成标准

每个主题至少包含 baseline、候选实现、自动正确性检查、重复测量和可复现结果。报告需要解释性能变化，不能只展示单个最快数字。
