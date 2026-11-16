"""S01 当前设备报告：在待验收环境运行，读设备信息并实测一次 BF16 矩阵乘。

本脚本不加载模型；小矩阵仅证明 PyTorch 在该 GPU 可执行，不证明框架兼容。
输出不包含账户、主机名、环境变量或令牌。每次必须提供新的输出文件。
"""

import argparse
from datetime import datetime, timezone
import json
import platform
from pathlib import Path
import shutil
import subprocess
import sys


def query(command):
    """只读外部工具查询；保留退出码，使不存在的工具不能被误记为可用。"""
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=20)
        return {"exit_code": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
    except FileNotFoundError:
        return {"exit_code": 127, "stdout": "", "stderr": "command not found"}


def main():
    """独立单进程；输出工具版本、GPU 快照、运算误差与当前设备空闲量。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch

    x = torch.arange(16, device="cuda", dtype=torch.bfloat16).reshape(4, 4)
    actual = x @ x.T
    reference = x.cpu().float() @ x.cpu().float().T
    torch.cuda.synchronize()
    torch.testing.assert_close(actual.cpu().float(), reference, atol=4, rtol=0.01)
    free, total = torch.cuda.mem_get_info()
    result = {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "os_release": platform.freedesktop_os_release(), "kernel": platform.release(),
        "machine": platform.machine(), "python": platform.python_version(),
        "cpu": query(["lscpu", "--json"]),
        "memory_kib": {
            line.split(":")[0]: int(line.split()[1])
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.split(":")[0] in {"MemTotal", "MemAvailable", "SwapTotal", "SwapFree"}
        },
        "python_environment": Path(sys.prefix).parent.name,
        "torch": torch.__version__, "torch_cuda_runtime": torch.version.cuda,
        "torch_compiled_arches": torch.cuda.get_arch_list(),
        "gpu_name": torch.cuda.get_device_name(),
        "compute_capability": list(torch.cuda.get_device_capability()),
        "device_free_bytes": free, "device_total_bytes": total,
        "pytorch_allocated_bytes": torch.cuda.memory_allocated(),
        "pytorch_reserved_bytes": torch.cuda.memory_reserved(),
        "bf16_matmul_passed": True,
        "bf16_matmul_max_abs_error": (actual.cpu().float() - reference).abs().max().item(),
        "nvidia_smi": query(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,memory.free", "--format=csv"]),
        "nvcc": query(["/usr/local/cuda-12.8/bin/nvcc", "--version"]),
        "gcc": query(["gcc", "--version"]), "glibc": platform.libc_ver(),
        "disk_free_bytes": shutil.disk_usage(Path.cwd()).free,
        "wsl_process_accounting_note": "nvidia-smi process list can be incomplete under WSL",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
