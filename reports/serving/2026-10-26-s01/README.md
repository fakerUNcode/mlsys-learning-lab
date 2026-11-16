# 原始证据

单看一份成功日志，不知道前面是否换过模型、改过环境，也不知道进程后来是否退出。这里保留 S01 的来源核对、安装重试和父子进程运行记录；先读[实验报告](../../2026-10-26-s01-environment-freeze.md)，再按问题查下面的文件。

像把试车配置、途中故障和最终停车照片装进同一档案袋：`manifest.json` 是配置，`engine.log` 是过程，父进程 `result.json` 才核对退出。照片不能证明整车永远可靠，这些日志也只支持本次输入和设备。

| 文件类别 | 回答的问题 | 边界 |
| --- | --- | --- |
| `upstream-sources.json` / `pypi-current.json` | 读了哪个上游 commit、当时 PyPI 最新是什么 | 源码存在不是运行证据 |
| `model-remote-files.json` | 官方固定 revision 的三个分片字节和哈希 | 还需对照本地内容 |
| `cached-wheels.json` / `downloads-*.json` | 使用了哪些官方分发包、是否匹配锁文件哈希 | 原始包缓存本身不进 Git |
| `*-resolve-*.log` / `*-install-*.log` | 解析、下载、安装遇到什么情况 | 中断下载不是 GPU 不兼容；看报告中的退出码 |
| `protected-venv-before.json` / `protected-venv-after.json` / `protected-venv-final.json` | 学习仓库旧环境是否被触动 | 中途及所有实验后均对照；比较文件树状态与包版本，不声称遍历哈希了所有大文件内容 |
| `device.json` | 当前驱动、Runtime、架构、显存和小矩阵结果 | 不证明框架全部原生算子可用 |
| `freeze-*/` | 本次实际依赖与模型清单 | 清单必须由入口脚本真实消费 |
| `vllm-smoke-*/` | 加载、短生成、显式关闭与父进程退出核对 | 不包含 HTTP/并发/性能验收 |
| `sglang-*-check*` / `sglang-help*` | GPU 运行时、模型注册、一个算子与 CLI 导入 | 不包含完整模型/服务运行 |

每次实验使用新文件或新目录。失败原件保留，报告标明最终有效运行；不编辑历史日志把失败变成成功。
