# Reports

保存基础学习与验证的环境快照、实验方法、证据和结论。真实模型优化与低精度报告尚未在本仓库形成完整结果；历史报告保留原位置。

当前主线为[五个月 vLLM/SGLang 调优](../plan/README.md)。2026-10-26 已完成 [S01 环境冻结与实测](2026-10-26-s01-environment-freeze.md)，包括两框架独立安装、vLLM 最小加载/退出及已知退出诊断；[项目方向评估](2026-10-26-serving-direction.md)确定 vLLM 主线、SGLang 对照与两个独立仓库。完整 HTTP 服务和性能结论尚未形成，不将 T19 离线数据当作在线服务结果。原计划调整依据见[2026-10-20 记录](2026-10-20-five-month-replan.md)。

阶段性与月度复盘见[月度报告目录](monthly/README.md)。

## 算子实验

[2026-11-01 CUDA算子报告](../cuda_kernels/reports/README.md)：按来源第3～6章登记41个教学/对照版本，包含数值、自动求导、原始计时、资源与计数器证据；内存/竞争/同步动态检查因调试接口初始化失败而未完成。

## 网站交付

[T01～T19 交互复习室](2026-10-21-interactive-review-site.md)：19 个交互入口、101 份真实材料快照、原文/源码、离线数学与中文字体、本地复习记录，以及未来章节扩展方式。网页数值为教学示意；T18 已修复并补验，网站按用户要求公开，见[修复报告](2026-10-21-program-fixes.md)。

## 最新审阅

[T17～T19 初学者笔记重写与更正](2026-10-20-beginner-notes-review.md)：全局写作规则、机制原因、小例子与真实调用审阅。已复现 T18 随机采样接线缺口；历史 11 项通过只代表其检查范围，当时完整集成重新标待补验，2026-10-21 已修复，见[新报告](2026-10-21-program-fixes.md)。T19 贪心数据保留，性能归因收窄。

## 阶段导航

| 阶段 | 状态 | 报告 |
| --- | --- | --- |
| 阶段 0 | 已有 | [环境报告](stage0_environment.md) |
| 历史阶段 1 | 程序保留，按需回查 | [C++ 实验](stage-01/README.md) |
| 学习目录阶段 2 | T04 工程检查通过；T05 数值验证通过；T08～T15 CPU 程序检查通过；T10 另有 GPU float64 检查；T16 有 toy GPU memory audit；T17 冻结真实 target 选型/许可/revision；T18 旧数据保留，修复后真实 GPU/CPU 12 项全过；T19 target-only 初始 benchmark 21 项检查通过；T20 阶段复核完成（47 项对账 44 项在库；同日销项轮 11 项补验/补录、4 项移交 S 系列） | [T04 Buffer 构建与内存检查](stage-02/2026-10-08-t04-validation.md)、[T05 链式法则与有限差分](stage-02/2026-10-08-t05-validation.md)、[T08 单头 Attention](stage-02/2026-10-11-t08-validation.md)、[T09 因果多头 Attention](stage-02/2026-10-11-t09-validation.md)、[T10 数值稳定性与成本](stage-02/2026-10-12-t10-validation.md)、[T11 Decoder Block 基础模块](stage-02/2026-10-13-t11-validation.md)、[T12 旋转、头映射与位置语义](stage-02/2026-10-14-t12-validation.md)、[T13 小型 Decoder 前向](stage-02/2026-10-14-t13-validation.md)、[T14 训练与逐 token 生成](stage-02/2026-10-15-t14-validation.md)、[T15 KV Cache reference](stage-02/2026-10-17-t15-validation.md)、[T16 权重/KV/激活预算](stage-02/2026-10-17-t16-validation.md)、[T17 模型选型与版本冻结](stage-02/2026-10-19-t17-model-selection.md)、[T18 真实前向、缓存与采样契约](stage-02/2026-10-20-t18-forward-cache-sampling.md)、[T19 target-only 初始 benchmark](stage-02/2026-10-20-t19-initial-benchmark.md)、[T20 阶段证据复核](stage-02/2026-10-21-t20-stage-evidence-review.md) |
| 仓库职责更新 | 已验证基础程序兼容 | [2026-09-26 调整记录](../daily-record/2026-09-26.md) |

阶段 0 的旧报告保留在原位置，避免已有链接失效。从阶段 1 起，每个阶段建立独立目录，并按实验章节拆分。

T14 的系统基础笔记重写、源码逐行注释与复测证据另见 [2026-10-16 修订记录](stage-02/2026-10-16-t14-doc-rewrite.md)。

## 文件约定

```text
reports/
├── README.md
├── stage0_environment.md        # 旧报告，保留路径
├── stage-01/
│   ├── README.md                # 阶段索引
│   └── <NN>-<chapter>.md        # 分章报告
├── stage-<NN>/
│   └── <YYYY-MM-DD>-<topic>/    # 后续复杂实验可独立建目录
├── figures/
└── data/
```

图表和小型结果摘要可以提交。大型 profiler 输出、模型权重和可再生成的构建产物应存放在外部 artifact，并在报告中记录获取方法。

## 报告模板

```markdown
# 实验名称
## 问题
## 假设
## 环境
## 方法
## 正确性
## 性能
## 分析
## 局限
## 结论
## 复现
```

至少记录 Git commit、完整命令、输入参数、随机种子、GPU、驱动、CUDA、PyTorch、编译器、warmup、采样次数和统计方式。

## 证据要求

- 原始数据与正文数字能够对应。
- baseline 和候选版本使用相同实验条件。
- 失败实验也记录原因，避免重复走弯路。
- 区分观测事实、基于证据的推断和仍需验证的猜想。
- 结论注明适用的硬件、shape、dtype 和软件版本范围。
