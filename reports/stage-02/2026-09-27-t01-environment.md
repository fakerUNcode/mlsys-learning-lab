# T01：环境验收报告

- 日期：2026-09-27
- 仓库 commit：`aa877158ce061e566c73517f8e6e97e2eb4850c`（验收开始时）
- 状态：**历史验收通过。** 下述环境和实验结果均为 2026-09-27 的记录。
- 文档补充：2026-10-20 增补目的与证据边界；未将本轮文档修改当作历史实验的重新验收。

## 验收目标

记录当前 WSL/GPU/PyTorch 环境；验证 GPU Tensor 加法、最小自定义 GPU kernel 和 profiler。需要区分“运行 PyTorch/Triton 已编译或 JIT kernel”与“系统安装完整 CUDA Toolkit、可用 `nvcc` 编译 `.cu` 文件”。

## 问题与用途

本实验要排除后续算法调试中的环境干扰：系统能查询设备、框架能算对、自定义设备核函数能编译执行、采集工具能看到设备活动，是四类不同的证据。提前逐项检查，后续发生错误时才知道应先复查哪一层。

| 检查 | 要解决的问题 | 结果用途 |
| --- | --- | --- |
| 环境快照与系统设备查询 | 这次结果来自哪个解释器、源码、驱动和设备？ | 保存可比对的运行背景，避免换环境后误把差异归因于算法 |
| PyTorch 设备加法 | 框架能否实际分配设备内存、完成计算并给出正确结果？ | 为后续张量与模型程序提供最小排障参照 |
| Triton 自定义向量加法 | 即时编译、索引与尾部保护能否在这次输入上正常工作？ | 验证一条自定义设备核函数路径，不据此推断 `nvcc` 工具链可用 |
| 原生 `.cu` 编译与运行 | 开发工具包能否为被测架构生成并运行正确程序？ | 为后续原生设备核函数学习留下独立工具链证据 |
| PyTorch 性能采集 | 能否同时观察框架调用与对应的设备活动？ | 为后续耗时定位检查观测通道，不据此声称性能达标 |

选择加法是因为正确答案容易独立构造，不依赖模型、权重和训练。自定义实验的长度 10003 不能被块大小 256 整除，最后一块只有 19 个有效位置，可检查尾部保护；该输入不能替代完整边界测试。

各层职责、完整数据流和可运行的最小加法见 [T01 章节](../../learning/batches/b01-environment-tensor-layout/t01-environment-verification/README.md)。本报告保存历史结果，章节负责解释为何这样检查。

## 必要概念

- **NVIDIA 驱动**负责让操作系统和程序访问 GPU；WSL 使用 Windows 主机驱动提供的 GPU 接口。
- **CUDA Runtime / Driver API**负责在程序运行时分配设备内存并提交 kernel。
- **CUDA Toolkit / `nvcc`**提供开发工具；`nvcc` 把 `.cu` 源码编译为可执行程序。仅能运行 PyTorch GPU 运算，不足以证明 `nvcc` 已安装。
- `nvidia-smi` 显示的 CUDA 版本代表驱动支持的 CUDA 版本；要确认 Toolkit 是否安装，需另查 `nvcc --version`。


![CUDA 源码编译路径与 PyTorch/Triton 运行路径汇合到 WSL GPU 驱动和设备的示意图](figures/t01_cuda_paths.svg)

## 环境快照

| 项目 | 实测 |
| --- | --- |
| OS | Ubuntu 24.04.4 LTS，WSL2；内核 `6.18.33.2-microsoft-standard-WSL2` |
| GPU | NVIDIA GPU |
| GPU 架构 | Compute Capability 12.0 |
| 总显存 | 16,303 MiB（约 15.92 GiB） |
| 检查时显存占用 | 2,932 MiB；该值会随其他进程变化 |
| NVIDIA 驱动 | 572.84（`nvidia-smi` 报告 CUDA 12.8） |
| GCC / G++ | 13.3.0 |
| CUDA Toolkit / `nvcc` | CUDA Toolkit 12.8 已安装；`/usr/local/cuda-12.8/bin/nvcc`，版本 12.8.93 |
| Python（系统） | 3.12.3；没有安装 PyTorch |
| Python（项目 `.venv`） | 3.12；PyTorch 2.11.0+cu128 |
| PyTorch CUDA Runtime | 12.8；`torch.cuda.is_available()` 为 True |
| cuDNN | 91900 |
| Triton | 已安装，可用于 JIT kernel 验证 |
| CMake / Ninja | 3.28.3 / 1.11.1 |

环境检查命令：

```bash
PYTHON_BIN=.venv/bin/python bash scripts/check_environment.sh --purpose=stage-0
nvidia-smi
```

说明：用户的交互式 Bash 在 `~/.bashrc` 中设置了 `/usr/local/cuda-12.8/bin`，交互 shell 可直接运行 `nvcc`。本次自动化工具使用的非交互 shell 未加载 `.bashrc`，所以裸命令 `nvcc` 曾显示 not found；Toolkit 本身并未缺失。可使用绝对路径，或在需要 CUDA 的非交互命令前显式设置 `PATH=/usr/local/cuda-12.8/bin:$PATH`。无需重新安装 Toolkit。

## 验证结果

### 框架加法

在项目 `.venv` 中创建 CUDA float32 Tensor，执行 `c = a + b`，显式同步，并与期望值逐元素比较，结果一致。设备为 NVIDIA GPU。

### 自定义核函数

使用 Triton JIT 编写向量加法 kernel，输入长度 `N=10003`，block 大小 256，覆盖非整 block 的尾部 mask。结果与 PyTorch CUDA 加法严格一致，最大绝对误差为 0。

另用 CUDA Toolkit 12.8 的 `nvcc` 编译并运行独立 `.cu` 向量加法程序。编译参数为 `-O2 -arch=sm_120`，输入长度 `N=10003`、block 大小 256；程序报告设备 `NVIDIA GPU (sm_120)`、`mismatches=0`。编译和 kernel 执行均成功。

历史编译命令（测试源码当时保存在 `/tmp/b01_t01_vector_add.cu`，未入库；仅有本命令不足以在干净环境复现）：

```bash
/usr/local/cuda-12.8/bin/nvcc -O2 -arch=sm_120 \
  /tmp/b01_t01_vector_add.cu -o /tmp/b01_t01_vector_add
/tmp/b01_t01_vector_add
```

### 性能采集

用 `torch.profiler.profile` 采集一次 GPU 加法，CPU 与 CUDA activity 均启用。成功捕获 `aten::add` 和底层 CUDA elementwise kernel。该次采样用于工具可用性检查，不作为性能基准。

## 验收结论

- **已通过：** WSL 可见 NVIDIA GPU；项目虚拟环境中的 PyTorch CUDA Runtime 可用；GPU Tensor 加法正确；Triton 与原生 CUDA 自定义 kernel 正确；PyTorch profiler 能采集 CUDA 活动；CUDA Toolkit 12.8 可编译面向 `sm_120` 的 kernel。
- **阻塞：** 无。裸 `nvcc` 在非交互 shell 中不可见是 PATH 初始化差异；绝对路径和交互 shell 均已验证可用。
- **T01 状态：** 通过。可以进入 B01 后续 Tensor 与布局任务。若从非交互脚本调用 CUDA 编译器，使用绝对路径或显式添加 Toolkit 的 `bin` 目录。

以上为历史验收结论，不表示当前机器重新通过。它也不覆盖真实模型加载、低精度计算、稳定耗时、峰值显存或所有输入尺寸的正确性。

## 复查入口

以下命令用于采集当前环境和查看已知位置的编译器版本，不会执行全部历史实验。环境脚本会继续记录部分失败项，退出码为 0 不等于所有检查通过；编译器的绝对路径也只对应历史安装位置。

```bash
PYTHON_BIN=.venv/bin/python bash scripts/check_environment.sh --purpose=stage-0
/usr/local/cuda-12.8/bin/nvcc --version
```

最小框架加法请使用 [T01 章节的运行检查](../../learning/batches/b01-environment-tensor-layout/t01-environment-verification/README.md#运行检查)：先在中央处理器独立计算参考，再与设备输出比较。原命令中的 `torch.equal(y,x+2)` 重复执行待验证的设备运算，不能提供独立参考，故不再保留为复查命令；这一修正不追溯补足历史临时脚本的证据。

**2026-10-21 更新：历史临时脚本未入库的限制已销项。**按本报告记录的参数（N=10003、block 256、`-O2 -arch=sm_120`、尾部保护、CPU 独立参考）重建了三份可入库源码并在当前机器复验通过（[triton_vector_add.py](../../learning/batches/b01-environment-tensor-layout/t01-environment-verification/triton_vector_add.py) max_abs_diff=0.0、[vector_add.cu](../../learning/batches/b01-environment-tensor-layout/t01-environment-verification/vector_add.cu) mismatches=0、[profile_gpu_add.py](../../learning/batches/b01-environment-tensor-layout/t01-environment-verification/profile_gpu_add.py) 双侧捕获 PASS；复验日志 [t01-replay.log](2026-10-21-t20/t01-replay.log)）。重建版是按历史参数重写的等价实现，不是当时原件的找回；历史验收记录保持原样。
