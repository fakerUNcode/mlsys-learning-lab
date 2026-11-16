# 两个项目

把两个框架塞进同一个 Python 环境，安装后者可能替换前者依赖的 PyTorch 或原生扩展，昨天能跑的实验便失去条件。这里把 vLLM 和 SGLang 的启动代码、版本和结果分别保存；同一份模型快照按内容哈希共享，后续请求清单和指标定义也共用一套协议。

可以把它看成两间独立厨房：各有工具箱 `requirements.lock`，按同一份食材清单 `manifest.json` 做实验。边界是：两间厨房仍共用一张 GPU，不能同时跑来比较速度；清单也必须被程序读取才有约束作用。

- [vLLM 项目](vllm-serving-lab/README.md)：主项目，S01 检查最小加载/退出，S04 起接服务。
- [SGLang 项目](sglang-serving-lab/README.md)：迁移对照，S01 检查安装，S13 才验完整服务。
- [S01 导读](../../learning/batches/b07-serving-foundation/s01-environment-freeze/README.md)：设备、方向取舍、展开与复现命令。

这里保存可审阅、可导出的源文件；实际独立 Git 仓库展开到学习仓库旁边。源文件与展开副本的 SHA256 见各独立仓库的 `SOURCE.json`。它们是调优实验项目，不是复制上游框架源码，也不宣称已有框架改进。
