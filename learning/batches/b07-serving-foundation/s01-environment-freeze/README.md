# 环境冻结

昨天的 Transformers 程序能用 Qwen3-4B，不代表今天 `pip install vllm` 就能工作：它可能带来另一个 PyTorch、另一套 CUDA 二进制；再装 SGLang，还可能替换依赖，连昨天的实验也跑不回去了。S01 解决的就是这个问题：**先查设备和两个框架的安装条件，各建独立环境，固定同一份模型，真实验 vLLM 加载与退出，再把实际用过的版本和日志保存下来。**

T20 留下了模型和离线证据，本章把它们接到推理框架，尚不做服务压测。比如同样请求 `What is 1 + 1? Answer briefly.`，我们关心它是否能读入冻结权重、生成少量 token、释放自己创建的进程，而不是这次比 T19 快几倍。两个任务测量的系统边界不同，速度不能直接相除。

## 从哪进入

- [vLLM 项目](../../../../inference/projects/vllm-serving-lab/README.md)：主项目入口、安装命令与真实加载脚本。
- [SGLang 项目](../../../../inference/projects/sglang-serving-lab/README.md)：运行时安装、模型注册和小型 GPU 算子检查。
- [方向评估](../../../../reports/2026-10-26-serving-direction.md)：为何采用两个仓库，nano-vLLM / DeepInfer / 自研框架放在哪。
- [本次报告](../../../../reports/2026-10-26-s01-environment-freeze.md)：当前设备、实际结果、失败与证据清单。

本章三个系统 Python 脚本分别负责：`capture_device.py` 在框架环境采设备并实测小矩阵，`freeze_environment.py` 调用两个独立解释器读取实际依赖并哈希权重，`materialize_projects.py` 将仓库内项目源文件展开成外部 Git 仓库。它们不向学习仓库 `.venv` 安装任何包。

## 三层版本

把版本看成插座、厨具和食材：Windows NVIDIA 驱动是系统提供的接口，Python 包携带的 CUDA Runtime（CUDA 运行时）是程序实际使用的工具，模型 revision 是食材批次。生活类比的边界是：软件还有二进制接口与 GPU 指令架构约束，版本号“差不多”不能代替实测。

| 真实字段 | 它说明什么 | 不能推出什么 |
| --- | --- | --- |
| `nvidia-smi` driver / CUDA Version | 驱动版本及其报告的 CUDA 支持能力 | 不等于 Python 使用了该 Runtime，不等于系统装了编译器 |
| `nvcc --version` | 本机 CUDA Toolkit（CUDA 开发工具包）的编译器版本 | 不等于下载的框架 wheel 用它编译 |
| `torch.version.cuda` | 当前 PyTorch 包的 CUDA 构建版本 | 不证明所有第三方原生算子支持本机架构 |
| `get_device_capability()` | 本机 GPU 的 Compute Capability（计算能力） | 同叫 Blackwell 不等于 SM100 与 SM120 二进制通用 |
| `model.revision` + `model.files` | 来源 commit 和本地文件内容指纹 | 仅写下清单不会校验文件；调用方还要真实读取 |

本机驱动报告 CUDA 12.8，因此先选官方有 CUDA 12.8 路径的 vLLM 0.10.2 / SGLang 0.5.2，配 PyTorch 2.8.0+cu128；不是把最新版静默降级后仍称“最新”。CUDA 12.x 有条件的次版本兼容，不应仅凭 `nvidia-smi` 就断言任何 CUDA 12.9 程序一定失败；本章选择已明确匹配的路径以减少变量。CUDA 13 则需要重新评估驱动与框架，不能靠换容器跳过宿主驱动要求。

SM120 在这里表示 CUDA 编译目标对应 Compute Capability（计算能力）12.0，不表示“有 120 个计算单元”。本机消费级 Blackwell 与 DeepInfer 当前列出的 SM100 目标不同，这正是为什么不能只看 GPU 系列名称决定兼容性。

## 隔离办法

两个环境像两间各有工具箱的厨房：安装 SGLang 可以改变它自己的包，不能碰 vLLM 的工具。真实目录分别为同级项目的 `.venv`；模型缓存共享，启动前按固定 revision 和内容哈希读取。只共享下载缓存，不共享可变 Python 环境；GPU 仍只有一张，测试顺序执行。

这不是抽象担忧：本次 vLLM 0.10.2 要求 `xgrammar==0.1.23`，SGLang 0.5.2 要求 `xgrammar==0.1.24`，同一环境无法同时满足两项精确约束。独立环境隔开的是这类真实冲突；它们碰巧都能选 PyTorch 2.8，也不能因此合并。

安装命令的 `--torch-backend cu128` 指定 PyTorch 的 CUDA 包来源，`--require-hashes` 要求下载内容匹配锁文件；`--link-mode copy` 让两个环境的安装文件各有副本，避免将来原地修改共享硬链接时牵动另一环境。Transformers 4.56.1 服从 SGLang 的精确约束，也满足该版 vLLM 的最低要求；NumPy 2.2.6 避开 vLLM 所需 Numba 0.61.2 的 `<2.3` 上界。这些是版本相容选择，不是速度优化。

| 环境 | 用途 | 安装或运行边界 |
| --- | --- | --- |
| 学习仓库 `.venv` | T01～T20 历史实验 | 不安装、不升级；前后记录版本与文件树状态 |
| `vllm-serving-lab/.venv` | vLLM 0.10.2 / PyTorch 2.8 | 先最小加载，S04 再 HTTP |
| `sglang-serving-lab/.venv` | SGLang 0.5.2 / PyTorch 2.8 | S01 不做完整服务，S13 再接入 |
| 仓库外的 `mlsys-tools` | `uv==0.9.5` 依赖管理器 | 不写入上述框架环境 |

本次用虚拟环境而非容器：已有 WSL2 Linux 和 CUDA 12.8 工具，安装 wheel 能直接验真实路径，容器不能替本机补 SM100 或 CUDA 13 驱动。没有拉取/运行容器，不宣称容器路径通过。若以后改容器，记录实际镜像 digest，重新验 GPU 和模型，不使用漂移的 `latest` 作为完成证据。

还要防止“临时工另带工具箱”：FlashInfer 0.3.1 的源码包在隔离构建时会请求未锁定的 `torch`，运行时的版本锁并不自动传入这个临时构建环境。SGLang 的 `install.py` 先安装锁定运行时与构建工具，再用 `--no-build-isolation` 在同一环境构建该源包；具体顺序和字段消费见该项目 README。这个选择只约束本次构建依赖，不表示其全部 GPU kernel 已通过。

## 清单为何

设想两次试验，第一次包版本相同但模型下载跟着 `main` 走，第二次模型相同但 `pip install -U` 换了 Transformers；即使文字输出一样，也不知道差异从哪来。我们把条件分成“想装什么”和“实际装了什么”，再让运行脚本消费它们。

| 文件 | 谁读取，做什么 | 不做的后果 |
| --- | --- | --- |
| `requirements.in` | `uv pip compile` 解析直接依赖和兼容约束 | 无界上游依赖会随日期变化 |
| `requirements.lock` | `uv pip sync --require-hashes` 校验分发包哈希并安装精确版本 | 版本记录只说明过去，不能指导重装 |
| `requirements.freeze` | 来自实际解释器的全量包枚举，用于对账 | 只写几个顶层包会漏传递依赖 |
| `manifest.json.dependencies` | vLLM `verify_snapshot` / SGLang `main` 核对实际版本 | 写了清单但没接入检查，不会约束运行 |
| `manifest.json.model.files` | vLLM 逐文件校验配置、tokenizer、许可、分片哈希 | 同名目录混入不同权重可能被误当原模型 |
| `manifest.json.smoke` | vLLM worker 展开传给 `LLM` / `SamplingParams` | 文档里写的上下文、停止符未必真的生效 |

`freeze_environment.py` 不是复制 T17 的旧依赖表：它保留模型 revision，重新枚举两个框架环境；先对照 T17 已冻结的配置/分词器文件，再按权重索引找齐所有分片并核对总字节，计算全部文件 SHA256，并逐个对照独立查询的官方固定 revision 权重哈希。官方查询原件为报告目录的 `model-remote-files.json`，脚本默认读取该记录；需要换模型时用 `--model-reference` 传入新记录，不能只给本地未知权重自制一个指纹就宣称来源已验。SGLang 在本章只消费依赖字段，其模型清单给 S13 使用，不假装已校验/加载。

清单像配方，真正约束做菜的是脚本读字段、校验并把参数传给框架。边界也要明确：锁文件不固定 Windows 驱动、桌面显存占用和所有 GPU 数值路径；本机首次安装与 S18 干净环境复现是不同证据。

## 一次请求

| 顺序 | 执行位置 | 输入和状态变化 | 证据 |
| --- | --- | --- | --- |
| 1 | `smoke.main` | 创建新结果目录；父进程不预先初始化 CUDA；新建工作进程组 | 父进程 `result.json` |
| 2 | `worker → verify_snapshot` | 固定 revision 找本地缓存，逐文件哈希；依赖版本不符即停止 | 成功时 `files_verified`；失败时 traceback |
| 3 | `AutoTokenizer.apply_chat_template` | 一条用户问题变成角色标记与整数序列；thinking 关闭 | `prompt_token_ids` |
| 4 | `LLM` | 读入约 7.49 GiB 权重；按上下文/批次预算初始化缓存 | `engine.log` 的加载和缓存记录 |
| 5 | `generate` | 一条输入，最多 8 个输出 token；命中任一冻结结束标记可提前停 | `output_token_ids` / `finish_reason` |
| 6 | `engine_core.shutdown` | 关闭引擎；释放本进程对象；子进程退出 | `explicit_shutdown_returned` |
| 7 | 父进程 | 收退出码，核对本次进程组无存活成员，记录设备显存 | `result.json.passed` |

不要把“选出下一个 token”当作“它已写入键值缓存”：这里没有逐层缓存长度 trace，不推断每一轮物理长度。启动可能还有框架内部预热；本章也没有把初始化/生成耗时作为可信性能指标。

本次 V1（Version 1，版本 1 引擎）实际另起 `EngineCore_DP0` 进程持有模型和缓存，前端工作进程只持有 `LLM` 客户端对象。所以 `worker.json` 的本进程 allocated/reserved 为 0，不能读成模型显存为 0；引擎日志记录了真实加载与缓存预算，父进程则检查整个新进程组结束。

`worker.json` 写出不代表程序成功退出，所以父进程继续等退出码。像工厂给货物盖合格章后，还要确认设备停机与人员离场；对应真实检查是子进程退出码和自己创建的进程组，而不是只看一句“loaded”。WSL 的 `nvidia-smi` 进程列表不完整，设备前后显存还受桌面干扰，不拿其空列表证明没有泄漏。

## 复现顺序

已有两个外部项目时，直接进入各项目按 README 检查或运行；不要重建现有环境。换机器时可从本仓库导出源文件，目标目录需在仓库外。以下只写新项目文件和本地 `.git`，不推送远端；目标已有异内容文件会拒绝覆盖。

```bash
# 学习仓库根目录；目标选一个新的外部父目录
python3 learning/batches/b07-serving-foundation/s01-environment-freeze/materialize_projects.py \
  --destination-root /tmp/my-serving-projects
```

随后进入 `/tmp/my-serving-projects/vllm-serving-lab` 与 `sglang-serving-lab`，用各自 `requirements.lock` 安装，先 `uv pip check`，再依次运行各项目 README 的检查。下载缓存不足时先按固定 revision 下载；模型权重不进 Git。GPU 检查顺序执行，不同时运行两个引擎。

需要采新设备报告时，在学习仓库根目录使用独立解释器，输出文件必须不存在：

```bash
../vllm-serving-lab/.venv/bin/python \
  learning/batches/b07-serving-foundation/s01-environment-freeze/capture_device.py \
  --output /tmp/my-s01-device.json
```

`freeze_environment.py` 用于**首次建立新清单**，会同时写两个项目的 `manifest.json` 和 `requirements.freeze`，已有文件即拒绝；普通复跑无需执行。要换版本，先建新项目/新环境、使用新输出目录，不把现有清单覆盖成新版本。

```bash
python3 learning/batches/b07-serving-foundation/s01-environment-freeze/freeze_environment.py \
  --projects-root /tmp/my-new-projects --output /tmp/my-new-s01-freeze
```

## 受阻回退

先判问题在哪一层，再按计划处理，失败日志保留，禁止循环试无界版本。

1. 依赖冲突或 GPU 原生导入失败：先检查选中的 wheel、PyTorch/CUDA 与架构；在独立环境收紧对应发布版的依赖，保存每次退出码和错误。不改学习 `.venv`，不先换模型掩盖二进制问题。
2. Qwen3-4B 显存或后端受阻：在 1～2 次会话内限制上下文、并发、执行模式并试版本支持的后端。本次最小配置为 1024、1、eager；它们是安装验收条件，不是性能调优结论。
3. 仍不通：选两个框架共同支持且本机可容纳的较小模型，例如先评估 Qwen3-0.6B，另建 40 位 revision 和文件哈希清单；不把换模型数据算成同模型提速。
4. 系统仍不支持：记录阻塞，再评估已经有的 Linux 环境；没有落实的外部设备不能算完成。DeepInfer 的 SM100 需求也不能通过“换小模型”消除。

## 读过什么

R08：[NVIDIA CUDA on WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) 的驱动/Toolkit 与限制、[CUDA 12.8 发布说明](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html)。R26：[vLLM 0.10.2 GPU 安装](https://docs.vllm.ai/en/v0.10.2/getting_started/installation/gpu.html)及该 tag 的 Qwen3 注册。R27：仅核对 0.10.2 的[调优入口](https://docs.vllm.ai/en/v0.10.2/configuration/optimization.html)和[压测入口](https://docs.vllm.ai/en/v0.10.2/cli/bench/serve.html)，本章没有做优化/压测。R28：[SGLang 0.5.2 安装](https://github.com/sgl-project/sglang/blob/b0d25e72c401f37b55d689ddbf05b8c583afe854/docs/get_started/install.md)、Blackwell 页面与 Qwen3 源码。访问日期 2026-10-26；具体 commit 与 blob 指纹在报告的来源清单。

S01 验收聚焦这些程序、原始日志和可复现文件；不增加用户口述、独立复写或答题门槛。S04 负责 vLLM 完整服务基线，S13 负责 SGLang 完整服务，S18 才做干净环境复现。
