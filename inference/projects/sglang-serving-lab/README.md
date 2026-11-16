# SGLang 实验

若等到 S13 才安装第二个框架，可能做到第四个月才发现本机不能运行它。本项目现在先检查 GPU 运行时的依赖、模型注册和一个原生算子，把硬件兼容风险提前暴露；完整模型加载、HTTP 服务和流式请求仍在 S13 做。入口 `check_install.py`，产出可核对的版本与算子误差 JSON。

## 安装运行

前提：Linux/WSL2、Python 3.12.3、CUDA 12.8 驱动与 Toolkit、`uv==0.9.5`。清单核对 Python 精确版本，版本变化要另建清单。在本项目目录运行，与 vLLM 的环境分开。

```bash
python3 install.py --uv uv --python /usr/bin/python3
uv pip check --python .venv/bin/python
CUDA_HOME=/usr/local/cuda-12.8 .venv/bin/python check_install.py --output artifacts/my-install.json
CUDA_HOME=/usr/local/cuda-12.8 .venv/bin/python -m sglang.launch_server --help
```

已有环境不重建；重复检查换新的输出文件。这里没有启动服务。安装使用 `sglang[srt]`；SRT（SGLang Runtime，SGLang 运行时）附加依赖才包括 GPU 执行后端，单装 `sglang` 的前端成功不足以完成本检查。

`install.py` 还有一个必要的分步：FlashInfer 0.3.1 在本次索引上来自源代码分发包，其隔离构建会另请求未锁定的 PyTorch。脚本先按完整锁中除 FlashInfer 外的条目装好 PyTorch、NumPy、Ninja、Requests、Setuptools 和 Wheel，再用 `--no-build-isolation` 在同一环境构建 FlashInfer，仍校验源包哈希。像工具和材料已验过，却不能让临时承包商换一套工具；关闭隔离在这里是使用已冻结工具，不是放任浮动版本。构建不等于所有注意力 kernel 都已编译执行，S13 仍要验真实模型路径。

## 小例子

将来模型会调用很多 GPU 算子，现在先送一张 `[2,128]` 的小表给 `sgl_kernel.rmsnorm`：每行除以根均方值，再乘 128 个通道权重；同时用 PyTorch 浮点运算计算参考。比较二者误差，检测二进制是否真的能在本机 SM120 上执行。像先试插头和电机转动，再装整条生产线；能转一个算子，仍不能推出注意力后端、整模型和服务都能跑。

先用两项示意：一行 `[3,4]` 的平方是 `[9,16]`，均值 12.5，均方根约 3.536；通道权重都是 1 时，归一化后约为 `[0.849,1.131]`，不是把整行除以它的和。真实检查把每行扩到 128 项、共两行，并加 `1e-6` 避免零行的除零问题；示意数值不是实验输出。

脚本先读取 `manifest.json.dependencies` 核对版本，然后导入 `sglang`、`sgl_kernel`、`flashinfer` 和模型注册表，确认 `Qwen3ForCausalLM` 存在，最后实测小算子。容差 `atol=rtol=0.02` 只适用于这组 BF16（Brain Floating Point 16，16 位浮点）输入，不是全模型统一容差。

## 后续边界

`manifest.json` 沿用与 vLLM 相同的 Qwen3-4B revision 和文件哈希；当前脚本只核对依赖，尚未加载或校验这些模型文件，S13 接入时必须真实读取并校验。S13 先用同模型、相同生成规则接流式服务；FlashInfer 若受阻，按冻结版文档评估 `--attention-backend triton --sampling-backend pytorch`，所有回退要另记配置与证据。这个回退命令在 S01 没有被冒充为已通过的服务配置。

`requirements.in` 是选型，`requirements.freeze` 是实际全量依赖，带哈希的 `requirements.lock` 用于重装；安装日志、`--help` 与算子检查仅支持 S01 的安装可执行性结论。

S01 实测算子最大绝对误差为 0，检查进程退出码为 0；完整注册表导入后，退出仍有 Torch 2.8 的 CUTLASS 缓存回调 `AttributeError: module 'cutlass' has no attribute 'CACHE_FILE'`。独立两次 import 即可复现，原因是该回调把 DSL 的同名模块当作带 `CACHE_FILE` 的旧接口。本次不改第三方发布版源码、不屏蔽错误；S13 在服务实验前优先处理或明确回退，并复验模型执行与退出。这不影响本次所测算子结果，也不构成服务已可用的证据。
