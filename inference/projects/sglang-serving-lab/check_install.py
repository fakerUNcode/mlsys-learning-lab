"""S01 安装检查：实测 SGLang GPU 运行时的导入和一个原生归一化算子。

本文件处于独立的 SGLang 项目入口。检查通过只证明安装和所测算子可用，
不启动模型/HTTP 服务；完整服务、调度与注意力执行仍需 S13 验证。
"""

import argparse
import importlib.metadata
import json
from pathlib import Path
import platform


def main():
    """单进程/单 GPU；输入环境和清单，输出版本、架构注册与算子误差。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("manifest.json"))
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if platform.python_version() != manifest["python"]:
        raise ValueError("Python version mismatch; freeze a new environment manifest")
    for section in ("dependencies", "all_dependencies"):
        for name, version in manifest[section].items():
            if importlib.metadata.version(name) != version:
                raise ValueError(f"dependency mismatch: {name}")
    import torch
    import sglang
    import sgl_kernel
    import flashinfer
    from sglang.srt.models.registry import ModelRegistry

    registered = "Qwen3ForCausalLM" in ModelRegistry.models
    if not registered:
        raise RuntimeError("Qwen3ForCausalLM not registered")
    # 先用很小的 [2,128] 数据检测二进制能否在 SM120 上执行。
    # 根均方归一化：每行除以均方根，再乘逐通道权重；不涉及模型权重。
    torch.manual_seed(42)
    x = torch.randn(2, 128, device="cuda", dtype=torch.bfloat16)
    weight = torch.ones(128, device="cuda", dtype=x.dtype)
    actual = sgl_kernel.rmsnorm(x, weight, 1e-6)
    reference = (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)).to(x.dtype)
    torch.cuda.synchronize()
    error = (actual.float() - reference.float()).abs().max().item()
    torch.testing.assert_close(actual, reference, atol=0.02, rtol=0.02)
    result = {
        "passed": True, "qwen3_registered": registered,
        "compute_capability": list(torch.cuda.get_device_capability()),
        "torch_cuda": torch.version.cuda, "rmsnorm_max_abs_error": error,
        "shape": [2, 128], "dtype": str(x.dtype),
        "tolerance": {"atol": 0.02, "rtol": 0.02},
        "dependencies": manifest["dependencies"],
        "scope": "runtime imports, architecture registration and one CUDA kernel; not model serving",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
