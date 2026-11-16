"""S01 清单生成入口：读取 T17 固定版本，只读校验本地权重并冻结两个环境。

本脚本用系统 Python 调度两个独立解释器，不激活或安装到学习仓库 .venv。
输出 manifest 被各项目检查脚本真实消费；requirements.freeze 记录全部传递依赖。
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess


REPO = Path(__file__).resolve().parents[4]


def run(command):
    """执行只读查询，失败立即停止；不把查询失败当作空依赖环境。"""
    return subprocess.check_output([str(x) for x in command], text=True)


def main():
    """单写者入口；输入外部项目父目录/输出目录，不覆盖已经冻结的清单。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projects-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--framework", choices=("vllm", "sglang", "both"), default="both")
    parser.add_argument("--model-reference", type=Path,
                        default=REPO / "reports/serving/2026-10-26-s01/model-remote-files.json")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    t17_path = REPO / "learning/batches/b06-target-only-baseline/t17-model-selection/frozen_manifest.json"
    t17 = json.loads(t17_path.read_text())
    python = args.projects_root / "vllm-serving-lab/.venv/bin/python"
    # 在实际框架环境中解析缓存位置；不依赖 T17 写死的本机 snapshot_dir。
    resolver = (
        "from huggingface_hub import snapshot_download; "
        f"print(snapshot_download({t17['repo_id']!r}, revision={t17['revision']!r}, local_files_only=True))"
    )
    snapshot = Path(run([python, "-I", "-c", resolver]).strip())
    files = {}
    for path in sorted(snapshot.iterdir()):
        if path.is_file():
            with path.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            files[path.name] = {"bytes": path.stat().st_size, "sha256": digest}
    # 先检查 T17 已冻结的配置/tokenizer/许可，再检查分片索引没有漏权重。
    for name, expected in t17["frozen_files"].items():
        if files.get(name) != expected:
            raise ValueError(f"T17 file mismatch: {name}")
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    shards = sorted(set(index["weight_map"].values()))
    if any(name not in files for name in shards):
        raise ValueError("missing weight shard")
    if sum(files[name]["bytes"] for name in shards) != t17["config"]["weight_bytes"]:
        raise ValueError("T17 weight byte count mismatch")
    # 对照单独查询的官方固定 revision 文件列表，而不是只给本机内容自制指纹。
    reference = json.loads(args.model_reference.read_text())
    if reference["revision"] != t17["revision"]:
        raise ValueError("model reference revision mismatch")
    for name in shards:
        if files[name] != reference["weight_files"].get(name):
            raise ValueError(f"official weight hash mismatch: {name}")
    model = {
        "repo_id": t17["repo_id"], "revision": t17["revision"],
        "license": t17["license"]["card_data"], "architecture": "Qwen3ForCausalLM",
        "dtype": "bfloat16", "files": files,
        "weight_shards": shards, "weight_bytes": sum(files[n]["bytes"] for n in shards),
        "source_manifest_sha256": hashlib.sha256(t17_path.read_bytes()).hexdigest(),
        "weight_reference_sha256": hashlib.sha256(args.model_reference.read_bytes()).hexdigest(),
    }
    selected = ("vllm", "sglang") if args.framework == "both" else (args.framework,)
    commits = {"vllm": "01efc7ef781391e744ed08c3292817a773d654e6",
               "sglang": "b0d25e72c401f37b55d689ddbf05b8c583afe854"}
    for framework in selected:
        project = args.projects_root / f"{framework}-serving-lab"
        python = project / ".venv/bin/python"
        query = "import importlib.metadata as m,json; print(json.dumps({d.metadata['Name']:d.version for d in m.distributions()}))"
        # -I 是 Python 的隔离模式：不把当前源码目录和 PYTHONPATH 混入查询。
        # 否则仓库根目录的 egg-info 也会被误计为独立环境中已安装的发行版。
        packages = json.loads(run([python, "-I", "-c", query]))
        names = [framework, "torch", "torchvision", "torchaudio", "transformers", "huggingface-hub", "numpy"]
        if framework == "sglang":
            names += ["sgl-kernel", "flashinfer-python", "cuda-python"]
        normalized = {name.lower().replace("_", "-"): version for name, version in packages.items()}
        manifest = {
            "schema_version": 1, "task": "S01",
            "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
            "framework": framework, "python": "3.12.3", "model": model,
            "upstream_source_commit": commits[framework],
            "dependencies": {name: normalized[name] for name in names},
            "all_dependencies": dict(sorted(normalized.items())),
            "scope": "S01 environment freeze; HTTP serving not yet validated",
        }
        if framework == "vllm":
            manifest["smoke"] = {
                "prompt": "What is 1 + 1? Answer briefly.",
                "environment": {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                                "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                                "CUDA_VISIBLE_DEVICES": "0", "VLLM_USE_V1": "1"},
                "engine": {"dtype": "bfloat16", "max_model_len": 1024,
                           "max_num_seqs": 1, "max_num_batched_tokens": 1024,
                           "gpu_memory_utilization": 0.70, "enforce_eager": True,
                           "enable_prefix_caching": False, "seed": 42,
                           "generation_config": "vllm"},
                "sampling": {"temperature": 0.0, "max_tokens": 8,
                             "stop_token_ids": t17["generation_config"]["eos_token_id"]},
            }
        for path in [project / "manifest.json", args.output / f"{framework}-manifest.json"]:
            with path.open("x") as handle:
                json.dump(manifest, handle, ensure_ascii=False, indent=2)
                handle.write("\n")
        # 使用解释器枚举版本，避免依赖未安装的 pip，也不向环境加装 pip。
        freeze = "".join(f"{name}=={version}\n" for name, version in sorted(normalized.items()))
        with (project / "requirements.freeze").open("x") as handle:
            handle.write(freeze)
        print(framework, len(normalized), "packages frozen")
    print("model", model["revision"], "files", len(files), "weight bytes", model["weight_bytes"])


if __name__ == "__main__":
    main()
