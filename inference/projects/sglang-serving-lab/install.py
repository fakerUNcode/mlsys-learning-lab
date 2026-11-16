"""S01 安装入口：先装冻结运行时，再用同一环境构建 FlashInfer 0.3.1。

FlashInfer 的隔离构建另请求未锁定的 torch，运行时锁不会自动约束它。
本脚本只操作自己所在项目的 .venv；临时剔除 FlashInfer 的锁文件用后删除，
最终仍按完整带哈希锁文件同步。不能与本项目其他安装进程并发运行。
"""

import argparse
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile


def main():
    """输入 uv 路径、Python 和 Toolkit；返回安装进程状态，失败即退出。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uv", default="uv")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--cuda-home", default="/usr/local/cuda-12.8")
    args = parser.parse_args()
    project = Path(__file__).resolve().parent
    venv = project / ".venv"
    if venv.is_symlink():
        raise ValueError("refusing a symlinked .venv: it could target another project")
    python = venv / "bin/python"
    env = dict(os.environ, CUDA_HOME=args.cuda_home)
    env.setdefault("UV_HTTP_TIMEOUT", "300")

    def execute(command):
        # 参数列表直接交给 subprocess，不交给 shell 解释路径中的特殊字符。
        print(shlex.join([str(x) for x in command]), flush=True)
        subprocess.run([str(x) for x in command], cwd=project, env=env, check=True)

    if not python.exists():
        execute([args.uv, "venv", "--python", args.python, venv])
    lock = project / "requirements.lock"
    content = lock.read_text()
    blocks = re.split(r"(?m)(?=^[A-Za-z0-9][A-Za-z0-9_.-]*==)", content)
    excluded = [part for part in blocks if part.startswith("flashinfer-python==")]
    if len(excluded) != 1 or not excluded[0].startswith("flashinfer-python==0.3.1 "):
        raise ValueError("expected exactly the frozen FlashInfer 0.3.1 block")
    base_command = [args.uv, "pip", "sync", "--python", python,
                    "--torch-backend", "cu128", "--link-mode", "copy", "--require-hashes"]
    with tempfile.TemporaryDirectory(prefix="sglang-s01-build-") as folder:
        runtime_lock = Path(folder) / "runtime.lock"
        runtime_lock.write_text("".join(part for part in blocks if part not in excluded))
        # 先安装其余精确依赖，包括 torch、numpy、ninja、requests 和构建工具。
        execute(base_command + [runtime_lock])
        # 构建只使用上一步的工具；sdist 来源内容仍由完整锁中的哈希核验。
        execute(base_command + ["--no-build-isolation", lock])
    execute([args.uv, "pip", "check", "--python", python])


if __name__ == "__main__":
    main()
