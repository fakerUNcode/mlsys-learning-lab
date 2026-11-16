# vLLM 实验

我们已有 Transformers 离线生成程序，但它不能证明 vLLM 在这张 GPU 上加载得了同一模型。这个项目先把原框架视为一台待验收的发动机：核对权重和依赖，真实读入 Qwen3-4B，发一个短请求，再确认发动机和子进程都停下。入口是 `smoke.py`；输出是原始日志、生成 token 和父进程退出报告。服务与调优从 S04 继续。

## 安装运行

前提：Linux/WSL2、Python 3.12.3、支持 CUDA 12.8 的 NVIDIA 驱动、`uv==0.9.5`。清单会核对 Python 精确版本，换补丁版本也应另建清单而非静默冒充同环境。在本项目目录运行，`.venv` 仅指本项目环境。不要在学习仓库根目录执行。

```bash
uv venv --python /usr/bin/python3 .venv
uv pip sync --python .venv/bin/python --torch-backend cu128 --link-mode copy --require-hashes requirements.lock
uv pip check --python .venv/bin/python
.venv/bin/hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c
.venv/bin/python smoke.py --manifest manifest.json --output artifacts/my-first-run
```

下载仅在本机缓存缺失时需要，约 8 GB 权重；`smoke.py` 本身只读缓存，缺失即失败。每次换新的输出目录，重复使用已有目录会报错，历史失败日志不会被盖掉。已有环境不要再运行建环境命令，只需检查或运行。

## 请求路径

例如请求 `What is 1 + 1? Answer briefly.`：`verify_snapshot` 先校验 manifest 中每个文件的 SHA256（内容指纹），再由 `AutoTokenizer.apply_chat_template` 插入聊天角色标记并关闭 thinking，得到一条整数 token 序列。`LLM` 读取清单中的 BF16（Brain Floating Point 16，16 位浮点）、1024 上下文上限、单请求预算；`generate` 最多产出 8 个 token。最后显式关闭引擎，由父进程检查退出码和本次进程组残留。

`manifest.json` 像实验配方：固定 `revision` 防止下载时换食材，`dependencies` 防止换厨具，`smoke.engine` 与 `smoke.sampling` 真正展开传给框架。配方不能证明装盘质量；生成非空只验程序链路，不验模型答题能力或服务性能。

## 参数理由

| 字段 | 解决什么 | 换掉会怎样 |
| --- | --- | --- |
| `dtype=bfloat16` | 沿用 T17 的权重精度 | 换量化会引入新数值条件，不能冒充同模型改进 |
| `max_model_len=1024` | 先验一条短请求，限制缓存需求 | 直接用模型最大上下文可能让初始化预算超显存 |
| `max_num_seqs=1` | 隔离安装问题与并发资源问题 | 并发升高会增加缓存和峰值激活 |
| `gpu_memory_utilization=0.70` | 为 Windows 桌面保留空间 | 这是总显存比例，不是当前空闲比例；仍需看日志实测 |
| `enforce_eager=true` | 首次只检普通执行，排除图捕获变量 | 不能拿这次结果评判 CUDA Graph 的收益 |
| `enable_prefix_caching=false` | 避免重复输入借缓存少做工作 | 开启后需要另记冷/热缓存状态 |
| `generation_config=vllm` | 不隐式套模型默认温度/长度 | 停止 token 与输出上限由 `SamplingParams` 明确传入 |
| `spawn` | 工作进程重新启动解释器 | 复制已初始化 CUDA 的进程可能触发 fork 错误 |

## 证据边界

`requirements.in` 说明选型；`requirements.freeze` 是实际安装全量版本；`requirements.lock` 固定版本并带分发包哈希。`manifest.json` 固定模型全部本地文件哈希并记录实际依赖。`SOURCE.json` 标识本项目源文件来自哪个学习仓库导出。

`worker.json` 说明加载、生成和显式关闭返回；`result.json` 由父进程确认退出码、超时与残留。设备显存前后还受 Windows 桌面影响，不能要求逐字节恢复。单次离线短请求不证明 HTTP、流式输出、持续负载或调优收益。

V1 引擎的模型与缓存实际由另起的 `EngineCore_DP0` 进程持有。`worker.json` 中 `cuda_memory_allocated_bytes` / `cuda_memory_reserved_bytes` 仅属于前端工作进程，本次均为 0，不能当成模型显存或显存峰值；引擎分配看 `engine.log`。本次退出码为 0、进程组无存活成员，但日志仍有框架未显式调用 `destroy_process_group()` 的警告，不能称无告警或完整清理路径已验收；后续稳定性任务继续检查。
