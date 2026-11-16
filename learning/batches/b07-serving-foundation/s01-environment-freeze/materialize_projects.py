"""把学习仓库内可审阅的项目源文件展开成两个独立本地 Git 仓库。

只复制模板中明确存在的普通文件，不复制 .venv/模型/日志，不覆盖异内容文件。
两个运行环境分别由各仓库持有，共同的模型缓存通过固定 revision 只读访问。
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


REPO = Path(__file__).resolve().parents[4]


def main():
    """单写者入口；输入目标父目录，不创建远端、不自动提交用户现有工作。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination-root", type=Path, required=True)
    args = parser.parse_args()
    destination = args.destination_root.resolve()
    if destination == REPO or REPO in destination.parents:
        raise ValueError("independent repositories must be outside learning repository")
    for framework in ("vllm", "sglang"):
        name = f"{framework}-serving-lab"
        source, target = REPO / "inference/projects" / name, destination / name
        target.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for path in sorted(source.rglob("*")):
            relative = path.relative_to(source)
            if (not path.is_file() or path.suffix == ".pyc"
                    or any(part in {".venv", ".git", "__pycache__", "artifacts"} for part in relative.parts)):
                continue
            output = target / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            if output.exists() and output.read_bytes() != path.read_bytes():
                raise FileExistsError(f"refusing different existing file: {output}")
            if not output.exists():
                shutil.copyfile(path, output)
            hashes[str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
        if not (target / ".git").exists():
            subprocess.run(["git", "init", "-b", "main", str(target)], check=True)
        provenance = {
            "source_repository": "mlsys-learning-lab", "source_directory": f"inference/projects/{name}",
            "source_head": subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
            "source_worktree_may_be_dirty": True, "sha256": hashes,
            "note": "file hashes identify this export; HEAD alone does not include uncommitted S01 work",
        }
        receipt = target / "SOURCE.json"
        payload = json.dumps(provenance, ensure_ascii=False, indent=2) + "\n"
        if receipt.exists() and receipt.read_text() != payload:
            raise FileExistsError(f"refusing different source receipt: {receipt}")
        if not receipt.exists():
            receipt.write_text(payload)
        print(name, len(hashes), "files matched/copied; no remote configured")


if __name__ == "__main__":
    main()
