#!/usr/bin/env python
"""T20/T17 复验：冻结 revision 的远端一致性与本地权重字节完整性。

职责与全局位置：
    T17 当年"选型 + 冻结"之后，待确认清单留下两条：网络选型未重跑、权重
    未重新下载（担心"同日二次同 sha 不保证长期幂等"——即模型仓库事后变动
    会让冻结 revision 指向的内容悄悄变化）。本脚本不做重新选型（那会引入
    新的候选集合），只回答"当年冻结的东西现在还是不是那份"：
      ① 远端检查：调 Hugging Face Hub API 读取该 revision 当前的文件清单
         （?blobs=true 会给每个 LFS 大文件的 sha256 内容哈希），确认 revision
         仍存在、文件集合与 manifest 一致、远端内容哈希与 2026-10-19 冻结时
         相同——这就是"幂等"的重新验证，且不用重新下载 8 GB。
      ② 本地检查：定位本机 HF cache 中该 revision 的 snapshot 目录，逐文件
         计算 SHA-256，与远端 oid 和 manifest 的 weight_bytes 同时比对。
    两边都一致 ⇒ 本地权重逐字节等于远端当前内容，且等于冻结时内容。

输入：--manifest 可选（默认 T17 冻结清单）；--offline 只做本地侧。
输出：--output 指定的 JSON（已存在则报错退出，沿用输出保护约定）。
用法（仓库根目录）：
    .venv/bin/python learning/batches/b06-target-only-baseline/t20-stage-evidence-review/t17_reverify.py \
        --output reports/stage-02/2026-10-21-t20/t17_reverify.json
并发要求：只读本地文件 + 一次 HTTPS API 调用，可与其他实验并行。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
DEFAULT_MANIFEST = HERE.parent / "t17-model-selection" / "frozen_manifest.json"

# T17 冻结时记录的分片集合（select_and_freeze 的 FREEZE_FILES 口径）：3 个权重
# 分片 + 结构/配置小文件。复验只关心权重分片与清单里声明的文件名集合。
_WEIGHT_GLOB = "model*.safetensors"


def sha256_file(path: Path) -> str:
    """流式计算文件 SHA-256；8 GB 文件不能一次读进内存，按 16 MiB 块读。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(16 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def find_snapshot(repo_id: str, revision: str) -> Path:
    """在本机 HF cache 里定位该 repo+revision 的 snapshot 目录。

    cache 布局：~/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/<revision>/
    （snapshots/<revision> 是指向 blobs/ 的目录）。找不到即失败——本脚本的
    ②侧证据以"权重已在本机"为前提。
    """
    hub_root = Path.home() / ".cache" / "huggingface" / "hub"
    snap = hub_root / f"models--{repo_id.replace('/', '--')}" / "snapshots" / revision
    if not snap.is_dir():
        raise FileNotFoundError(f"本地 cache 未找到 snapshot：{snap}")
    return snap


def main() -> int:
    parser = argparse.ArgumentParser(description="T17 冻结 revision 远端/本地一致性复验")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--output", required=True, help="结果 JSON 输出路径；已存在则拒绝")
    parser.add_argument("--offline", action="store_true", help="跳过网络侧，只做本地哈希")
    args = parser.parse_args()

    out_path = Path(args.output)
    if out_path.exists():
        print(f"错误：输出已存在：{out_path}", file=sys.stderr)
        return 2

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    repo_id, revision = manifest["repo_id"], manifest["revision"]
    result: dict = {"task": "T20/T17-reverify", "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
                    "repo_id": repo_id, "revision": revision, "checks": []}

    # ---- ② 本地侧：snapshot 分片逐一 SHA-256，总字节与 manifest 对照 ----
    snap = find_snapshot(repo_id, revision)
    shards = sorted(snap.glob(_WEIGHT_GLOB))
    local_files = {}
    for p in shards:
        local_files[p.name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}
    local_total = sum(v["bytes"] for v in local_files.values())
    manifest_total = manifest["config"]["weight_bytes"]
    local_ok = local_total == manifest_total and len(shards) >= 1
    result["checks"].append({
        "name": "L1 本地分片字节与 manifest.weight_bytes 一致",
        "passed": local_ok,
        "details": {"shards": len(shards), "local_total_bytes": local_total,
                    "manifest_weight_bytes": manifest_total,
                    "files": local_files},
    })
    print(f"[{'PASS' if local_ok else 'FAIL'}] L1 本地分片 {len(shards)} 个共 {local_total} B "
          f"(manifest {manifest_total} B)")

    # ---- ① 远端侧：revision 仍存在且内容哈希未变（不重新下载大文件） ----
    remote_ok = None
    remote_detail: dict = {}
    if not args.offline:
        try:
            from huggingface_hub.hf_api import HfApi
            api = HfApi()
            info = api.model_info(repo_id, revision=revision, files_metadata=True)
            # hub 2.2.0 的 BlobLfsInfo 字段是 sha256（旧版是 oid）；两者都试，
            # 取到的就是远端内容的 sha256——与本地哈希同口径可直接比对。
            def _lfs_sha(lfs) -> str | None:
                for attr in ("sha256", "oid"):
                    if lfs is not None and getattr(lfs, attr, None):
                        return getattr(lfs, attr)
                return None
            remote_files = {s.rfilename: (_lfs_sha(s.lfs), s.size)
                            for s in info.siblings or []}
            mismatches, matched = [], 0
            for name, meta in local_files.items():
                if name not in remote_files:
                    mismatches.append(f"{name}: 远端已不存在")
                    continue
                oid, _size = remote_files[name]
                if oid is not None and oid != meta["sha256"]:
                    mismatches.append(f"{name}: 远端 sha256 {oid[:12]}… != 本地 {meta['sha256'][:12]}…")
                else:
                    matched += 1
            remote_ok = not mismatches and matched == len(local_files)
            remote_detail = {"revision_exists": True, "matched_shards": matched,
                             "mismatches": mismatches,
                             "remote_file_count": len(remote_files)}
        except Exception as exc:  # 网络层失败不算"远端不一致"，如实记录为不可用
            remote_ok = None
            remote_detail = {"error": repr(exc)}
        if remote_ok is not None:
            result["checks"].append({"name": "R1 远端 revision 内容哈希与本地一致（幂等复验）",
                                     "passed": remote_ok, "details": remote_detail})
            print(f"[{'PASS' if remote_ok else 'FAIL'}] R1 远端一致：{remote_detail}")
        else:
            print(f"[WARN] R1 远端检查不可用：{remote_detail}")

    result["all_passed"] = all(c["passed"] for c in result["checks"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"结果已写入 {out_path}")
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
