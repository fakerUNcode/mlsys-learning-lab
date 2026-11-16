# 环境验收

T20 的 Transformers 实验已能使用 Qwen3-4B，但换推理框架后，原生扩展、PyTorch/CUDA 版本和缓存预算都可能改变。S01 先把两框架分到独立环境，固定同一模型来源并检查真实安装路径，再用短请求检验 vLLM 加载和退出；保留原学习环境作为历史实验的对照。

**实验日期：2026-10-26（Asia/Shanghai）。S01 按约定范围通过。** 两框架安装路径已实际执行，vLLM 最小加载/生成/退出通过，原学习 `.venv` 前后状态一致；[15 项交付核对](serving/2026-10-26-s01/verification.json)全通过。日志仍有两项上游退出诊断，范围与后续处理见下文，不能把本次写成完整服务或无告警清理验收。

## 设备条件

实测为 Ubuntu 24.04.4 / WSL2 / x86_64，Intel Core Ultra 9 275HX，WSL 可见 24 个逻辑 CPU、31.08 GiB 系统内存。RTX 5080 Laptop GPU 的计算能力为 12.0（SM120），总显存 17,094,475,776 B，约 15.92 GiB；驱动 572.84，Toolkit 12.8.93，Python 3.12.3，框架 PyTorch 2.8.0+cu128 的 Runtime 为 12.8。完整原件见 [device.json](serving/2026-10-26-s01/device.json)。

BF16 小矩阵与独立 CPU float32 参考对照通过，最大绝对误差 2.0（本例容差 `atol=4, rtol=0.01`）。这说明所测 PyTorch GPU 路径可执行，不证明所有第三方扩展。原件同时记录 CUDA `mem_get_info` 的 free 14.575 GiB 与 `nvidia-smi` 的 free 12137 MiB，两工具在 WSL 下的本次读数不一致，分别保留，不拼成统一可用预算；最终可运行性以真实框架初始化/生成结果判断。

不要把三层版本相加或混用：驱动提供设备接口，Toolkit 提供编译器，PyTorch wheel 带来其构建对应的 CUDA 运行库。设备空闲显存是共享快照，PyTorch allocated 是本进程活跃张量，reserved 包含 allocated，二者不能相加。

## 框架选择

采用 vLLM 0.10.2 与 SGLang 0.5.2，各配 PyTorch 2.8.0+cu128、Transformers 4.56.1。它们是本次按 CUDA 12.8 条件选择的冻结起点，不是最新版：当日 PyPI 查询为 vLLM 0.32.0、SGLang 0.5.22，原始依赖元数据见 [pypi-current.json](serving/2026-10-26-s01/pypi-current.json)。不从一次旧版安装推断新版不能运行，也不把旧版结果当未来版本的性能结论。

| 检查层 | vLLM | SGLang |
| --- | --- | --- |
| 上游固定源码 | 0.10.2，commit `01efc7ef781391e744ed08c3292817a773d654e6` | 0.5.2，commit `b0d25e72c401f37b55d689ddbf05b8c583afe854` |
| 模型静态支持 | 注册 `Qwen3ForCausalLM` | 有 Qwen3 实现与注册入口 |
| 依赖差异 | `xgrammar==0.1.23` | `xgrammar==0.1.24`，不能合并环境 |
| 依赖锁 | 157 包，实际安装与锁/清单一致 | 151 包，含冻结构建工具，实际安装与锁/清单一致 |
| 本机动态结果 | 依赖检查 0；Qwen3-4B 真加载/生成；关闭返回、进程退出 0 | 安装/依赖/`--help` 退出 0；Qwen3 已注册；原生算子通过；完整服务仍归 S13 |

上游文档、模型注册与 blob 指纹见 [upstream-sources.json](serving/2026-10-26-s01/upstream-sources.json)。SGLang 0.5.2 的 Blackwell 页面未提供完备 SM120 结论，因此用实际 GPU 算子检查补一层证据；一个算子通过也不会自动补上完整注意力/服务验证。

## 模型条件

沿用 T17 的 `Qwen/Qwen3-4B`，revision `1cfa9a7208912126459214e8b04321603b3df60c`，Apache-2.0，BF16（Brain Floating Point 16，16 位浮点）。三个权重分片共 8,044,982,000 B，约 7.49 GiB。本次另查官方固定 revision 的文件列表与哈希，见 [model-remote-files.json](serving/2026-10-26-s01/model-remote-files.json)。

清单生成程序会核对 T17 配置/分词器/许可指纹、权重索引、三个分片字节与官方哈希，再记录所有本地文件的 SHA256。像先对采购单，再对每袋原料的批次和封条；对上封条仍不能证明做出的菜一定好吃，模型内容一致也不证明所有生成语义正确。

最终有效清单见 [vLLM manifest](../inference/projects/vllm-serving-lab/manifest.json) / [SGLang manifest](../inference/projects/sglang-serving-lab/manifest.json)。两份模型字段完全一致，13 个本地文件核对通过；原清单与最终生成原件分别保存在 `freeze-manifests/`、`freeze-manifests-attempt2/`。前者含下文所述的工作目录元数据误计，**不是有效复现清单**；最终 manifest 指纹已由 `verification.json` 固定。

## 安装经过

1. 在仓库外创建 `mlsys-tools`，安装 `uv==0.9.5`；两个框架项目各建自己的 `.venv`。
2. SGLang 首次宽松依赖解析拉入新一代 CUDA 13 DSL 组件。按其 0.5.2 官方 `blackwell` 附加依赖的约束，固定 `nvidia-cutlass-dsl==4.1.0`，重新锁定；没有因此换模型或修改原 `.venv`。
3. 完整网络下载多次缓慢/超时，中断并保留日志。找到本机既有 pip 下载缓存中的 13 个匹配 wheel，共 1,844,505,654 B，逐个检查 SHA256 在官方来源解析出的锁文件中，然后安装到新环境；没有复制旧 `.venv` 的已安装文件。
4. 其余大包按官方 URL 分段获取、合并后再校验整包哈希。曾遇到 PyPI 与 PyTorch 索引同版本分发包哈希不同，拒绝不匹配候选后按锁文件来源获取；原始失败保留。
5. 核心 wheel 先以 `--no-deps` 装入新环境用于缓存恢复，再由带哈希锁文件同步完整依赖。**单独完成第 5 步前半段不是安装通过。** 安装中曾提前试导入 PyTorch，因 `typing_extensions` 尚未装入而失败，日志 [torch-preflight.log](serving/2026-10-26-s01/torch-preflight.log)只表示未完成安装，不判 GPU 不兼容。
6. FlashInfer 0.3.1 的隔离构建会另请求未锁定的 PyTorch。最终 `install.py` 先按锁装好其余运行时及 Setuptools 78.1.0 / Wheel 0.48.0，再用 `--no-build-isolation` 构建锁定源包。第 5 次安装使用了当前 uv 不支持的参数，错误原件保留；交付脚本改为已核对的参数，[第 6 次安装](serving/2026-10-26-s01/sglang-install-attempt6.log)构建及 151 包一致性检查通过。
7. 初版冻结查询在仓库根目录运行，`importlib.metadata` 把源码目录里的 `mlsys-learning-lab.egg-info` 误计为独立环境已安装包。独立项目检查立即拒绝该假条目，未进入 GPU 算子。生成器改用 Python `-I` 隔离查询，保留错误清单，重新生成后实际版本、全量 freeze 和哈希锁逐项一致，见 [freeze-attempt2.log](serving/2026-10-26-s01/freeze-attempt2.log)。

下载缓存清单见 [cached-wheels.json](serving/2026-10-26-s01/cached-wheels.json)，其余官方 URL/哈希见原始目录 `downloads-*.json`。失败和中断的退出码在最终核验记录中单列，不能计入动态通过项。

## 原环境

[前快照](serving/2026-10-26-s01/protected-venv-before.json)与[所有实验后的快照](serving/2026-10-26-s01/protected-venv-final.json)一致：36,476 个文件，树状态 SHA256 `6a9dcb77f192d674431b1429f59017f8b97caec3ae40c0669efe45bd41ac5274`，包列表与 `pyvenv.cfg` 也一致；中途快照 `protected-venv-after.json` 同样保留。

这里的树指纹包含路径、文件大小、修改时间与符号链接目标，**不是重新读取旧环境所有大文件的内容哈希**。本次没有向原环境安装/升级包；仅用其解释器读取包列表，后次查询关闭字节码写入。原环境 PyTorch 2.11.0+cu128 / Transformers 5.20.1 不被替换成框架依赖。

## 动态证据

| 实际入口 | 检查与结果 | 原件 |
| --- | --- | --- |
| vLLM `smoke.py` | 校验 13 个文件；23 个 prompt token；输出 `[17,13,151645]`，显示文本 `2.`，因结束标记停止 | [worker.json](serving/2026-10-26-s01/vllm-smoke-attempt1/worker.json) |
| vLLM 父进程 | 显式关闭返回；工作子进程退出码 0；未超时；新进程组无存活成员 | [result.json](serving/2026-10-26-s01/vllm-smoke-attempt1/result.json) |
| vLLM EngineCore | 日志报告加载约 7.5552 GiB，建立缓存并完成实际生成；配置为 BF16、1024、单请求、eager、0.70 显存比例 | [engine.log](serving/2026-10-26-s01/vllm-smoke-attempt1/engine.log) |
| SGLang `check_install.py` | 导入运行时/扩展/FlashInfer；Qwen3 注册；SM120 上 `[2,128]` BF16 原生根均方归一化与参考最大绝对误差 0 | [结果](serving/2026-10-26-s01/sglang-runtime-check-attempt2.json)、[含退出诊断的日志](serving/2026-10-26-s01/sglang-runtime-check-attempt2.log) |
| SGLang CLI | `python -m sglang.launch_server --help` 退出码 0，未启动服务 | [help 原件](serving/2026-10-26-s01/sglang-help-attempt1.log) |
| 反例检查 | 改配置文件哈希、改 torch 版本均在加载前拒绝；已有结果目录拒绝覆盖 | [错误模型](serving/2026-10-26-s01/vllm-reject-model/engine.log)、[错误依赖](serving/2026-10-26-s01/vllm-reject-dependency/engine.log)、[拒绝覆盖](serving/2026-10-26-s01/vllm-reject-overwrite.log) |

V1 的实际链路是父进程 → 前端工作进程持有 `LLM` → `EngineCore_DP0` 持有模型/KV。`worker.json` 的 PyTorch allocated/reserved 是**前端**进程的 0，不是引擎的显存占用或峰值。原始引擎日志给出的缓存容量也不能当成实测并发吞吐；本次只发一条请求。

## 已知限制

- vLLM 退出码 0、进程组无存活成员，但引擎日志仍有未调用 `destroy_process_group()` 的 NCCL 警告。本次支持进程完成最小加载/退出，不证明框架已走完整无告警分布式清理路径；S17 复核退出与持续负载资源恢复。
- SGLang 算子检查退出码 0，但有 `cutlass.CACHE_FILE` 缺失的退出回调异常。仅导入 Torch Inductor 的 CUTLASS 工具和 DSL 的 `cutlass` 模块即可复现，见 [最小重现](serving/2026-10-26-s01/sglang-cutlass-exit-repro.log)。安装文件中回调直接访问旧模块属性，而 DSL 的同名模块没有该属性；未修改第三方源码、未屏蔽异常。S13 在完整服务前处理或按环境回退规则重验，不称已实现无错误退出。
- `pynvml` 弃用、未设置架构列表、WSL 禁用 pinned memory 等其他原始诊断均保留；未据此推断量化、编译或全部后端已经支持。
- 本次没有 HTTP、流式、并发、长时稳定性、完整性能对照或 S18 干净环境重建；未触发更换 Qwen3-4B 的模型回退。1024/单请求/eager 是最小安装验收配置，不替代 S04 的服务基线。
- 使用冻结旧版本验证本机可行性；未来升级需另建环境/清单并重建基线。本次不做容器运行验证、DeepInfer 安装或 nano-vLLM 性能实验。

## 项目分工

采纳两个独立本地仓库，分别承载框架运行时与实现，统一评测协议继续由学习仓库维护。理由与 nano-vLLM、DeepInfer、自研框架的比较见[方向评估](2026-10-26-serving-direction.md)。DeepInfer 当前官方支持 SM100、CUDA 13 和 DeepSeek 模型，本机 SM120 与之不匹配；本次只作静态评估，没有安装并伪称实测失败。

各项目源文件与清单存于 [inference/projects/](../inference/projects/README.md)，导出后 `SOURCE.json` 同时记录学习仓库 HEAD 和每个文件的内容哈希，因为 HEAD 不包含当前未提交交付。两个项目不复制统一客户端；S05 起记录跨仓工具版本与请求/指标协议。

两个本地仓库位于 `/home/alibaba/projects/vllm-serving-lab`（初始提交 `8cf1183`）与 `/home/alibaba/projects/sglang-serving-lab`（初始提交 `eb1c507`），S01 初始交付时分支为 `codex/s01-environment`。随后按用户要求改用 `main` 并推送到对应 GitHub 仓库；远端旧分支因仍是 GitHub 默认分支，暂待将默认分支切换为 `main` 后删除。各自包含 S01 运行原件、完整清单、依赖锁和可运行入口；源码/文档空白检查与语法检查另验，原始日志中的工具尾空格照原样保留，不清洗成假原件。

完整仓库提交与干净状态见 [project-repositories.json](serving/2026-10-26-s01/project-repositories.json)，实际命令结果/预期反例退出码见 [execution-summary.json](serving/2026-10-26-s01/execution-summary.json)，309 个本地链接、Markdown 围栏和 Python 语法检查见 [document-check.json](serving/2026-10-26-s01/document-check.json)。学习仓库其他未提交工作保持原样，本次不提交或推送它们。

## 复现入口

- [章节导读](../learning/batches/b07-serving-foundation/s01-environment-freeze/README.md)：先说明问题、选择、完整路径与回退，再给命令。
- [vLLM 安装运行](../inference/projects/vllm-serving-lab/README.md)：新环境按锁文件安装，固定 revision 获取缓存，`smoke.py` 写新目录。
- [SGLang 安装检查](../inference/projects/sglang-serving-lab/README.md)：独立环境检查运行时、模型注册和小算子；不启动完整服务。
- [原始证据导航](serving/2026-10-26-s01/README.md)：成功、失败、中断及来源记录按类别保留。

复现需要网络或校验过的包/模型缓存、兼容 NVIDIA 驱动及空闲 GPU。原始包和约 8 GB 权重不放 Git；不要复用已有输出文件名盖掉历史。S18 的干净环境完整复现尚未执行。

## 资料审阅

R08 核对 WSL 驱动/Toolkit/进程观测限制；R26 核对冻结版安装、Qwen3 注册和实际关闭接口；R27 本次只核对入口，不做调优结论；R28 核对 0.5.2 安装、Blackwell 专页限制、运行时附加依赖和 Qwen3 源码。

材料按 `learning/AUTHORING.md` 自查：本章开头明确“换框架可能破坏什么、怎样隔离”；三个版本层与双环境各有具体例子；清单字段逐项接到读取函数；vLLM 请求路径追到父进程退出；SGLang 小算子示例明确不能代表整条服务。所有模型/性能结论只按对应动态证据范围解释，不转为用户口述或复写任务。
