"""S01 入口：校验冻结权重，在子进程内发起加载/生成，再由父进程核对退出。

这是离线安装验收，不提供 HTTP 服务或性能结论。父进程不先初始化 CUDA；
工作子进程持有 LLM 对象，V1 引擎另起 EngineCore 进程持有模型/缓存显存。
工作子进程退出后，父进程继续核对整个新进程组的存活状态。
"""

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time


def write_json(path, value):
    """写新证据文件；调用方必须分配新目录，避免覆盖历史运行。"""
    with Path(path).open("x") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def verify_snapshot(manifest):
    """读 manifest，返回已逐文件 SHA256 校验的本地快照；不下载或修改权重。

    缓存可被两个项目共享，但实验时禁止其他程序改写相同快照。
    40 位 revision 固定来源，内容哈希再核实本机文件确实来自该配方。
    """
    from huggingface_hub import snapshot_download

    if platform.python_version() != manifest["python"]:
        raise ValueError("Python version mismatch; freeze a new environment manifest")
    if manifest["model"]["dtype"] != manifest["smoke"]["engine"]["dtype"]:
        raise ValueError("model dtype and engine dtype disagree")
    revision = manifest["model"]["revision"]
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("revision must be a full 40-character commit SHA")
    snapshot = Path(snapshot_download(
        manifest["model"]["repo_id"], revision=revision, local_files_only=True
    ))
    for name, expected in manifest["model"]["files"].items():
        path = snapshot / name
        # 分块读权重，避免一次把约 8 GB 权重复制进 Python 内存。
        with path.open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != expected["sha256"] or path.stat().st_size != expected["bytes"]:
            raise ValueError(f"model file mismatch: {name}")
    for section in ("dependencies", "all_dependencies"):
        for package, expected in manifest[section].items():
            if importlib.metadata.version(package) != expected:
                raise ValueError(f"dependency mismatch: {package}")
    return snapshot


def worker(manifest, output):
    """子进程独占一个引擎；输入 manifest，输出加载/生成证据，异常向上传播。"""
    snapshot = verify_snapshot(manifest)
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    spec = manifest["smoke"]
    prompt_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": spec["prompt"]}],
        tokenize=True, add_generation_prompt=True, enable_thinking=False,
    )
    engine = None
    try:
        # ** 将清单的参数字典展开为 LLM 的具名参数，配置不只写在文档里。
        engine = LLM(model=str(snapshot), tokenizer=str(snapshot),
                     revision=manifest["model"]["revision"],
                     tokenizer_revision=manifest["model"]["revision"],
                     trust_remote_code=False, **spec["engine"])
        params = SamplingParams(**spec["sampling"])
        results = engine.generate(
            [{"prompt_token_ids": prompt_ids}], params, use_tqdm=False
        )
        candidate = results[0].outputs[0]
        if not candidate.token_ids or len(candidate.token_ids) > spec["sampling"]["max_tokens"]:
            raise RuntimeError("empty output or output exceeds frozen limit")
        torch.cuda.synchronize()
        result = {
            "model_loaded": True, "prompt_token_ids": prompt_ids,
            "output_token_ids": list(candidate.token_ids), "text": candidate.text,
            "finish_reason": candidate.finish_reason,
            "engine_args": spec["engine"], "sampling_args": spec["sampling"],
            "model_revision": manifest["model"]["revision"],
            "files_verified": len(manifest["model"]["files"]),
            # 这里查的是前端工作进程的分配器；V1 的模型/KV 在另一个
            # EngineCore 进程里，所以读到 0 不能解释成模型不占显存。
            "cuda_memory_allocated_bytes": torch.cuda.memory_allocated(),
            "cuda_memory_reserved_bytes": torch.cuda.memory_reserved(),
        }
    finally:
        if engine is not None:
            # 该接口针对已冻结的 vLLM 0.10.2；升级时须重新核对关闭路径。
            engine.llm_engine.engine_core.shutdown()
            del engine
        gc.collect()
        torch.cuda.empty_cache()
    result["explicit_shutdown_returned"] = True
    write_json(output / "worker.json", result)


def group_members(group):
    """仅查本次新建的进程组，不把桌面或其他用户的 GPU 程序算作残留。"""
    import psutil
    members = []
    for process in psutil.process_iter(["pid", "status"]):
        try:
            if os.getpgid(process.pid) == group and process.status() != psutil.STATUS_ZOMBIE:
                members.append(process.pid)
        except (ProcessLookupError, PermissionError, psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return members


def gpu_memory():
    """记录设备级已用/总显存；WSL 桌面占用会波动，不充当进程内存账。"""
    return subprocess.check_output([
        "nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"
    ], text=True).strip()


def main():
    """命令行父进程入口；每次写新目录，超时仅终止自己创建的进程组。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("manifest.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    if args.worker:
        worker(manifest, args.output)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    before = gpu_memory()
    env = dict(os.environ, **manifest["smoke"]["environment"])
    command = [sys.executable, str(Path(__file__).resolve()), "--manifest",
               str(args.manifest.resolve()), "--output", str(args.output.resolve()), "--worker"]
    started = time.monotonic()
    timed_out = False
    with (args.output / "engine.log").open("x") as log:
        child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                 env=env, start_new_session=True)
        try:
            code = child.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(child.pid, signal.SIGKILL)
            code = child.wait()
    for _ in range(50):
        if not group_members(child.pid):
            break
        time.sleep(0.1)
    survivors = group_members(child.pid)
    if survivors:
        os.killpg(child.pid, signal.SIGKILL)
    worker_path = args.output / "worker.json"
    result = {
        "passed": code == 0 and not timed_out and not survivors and worker_path.exists(),
        "child_exit_code": code, "timed_out": timed_out,
        "surviving_process_group_members": survivors,
        "device_used_total_mib_before": before,
        "device_used_total_mib_after": gpu_memory(),
        "elapsed_seconds_observed": time.monotonic() - started,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "scope": "offline load, bounded generation, explicit shutdown and process exit only",
    }
    write_json(args.output / "result.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
