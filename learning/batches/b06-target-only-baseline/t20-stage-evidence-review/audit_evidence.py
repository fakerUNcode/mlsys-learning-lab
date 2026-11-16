#!/usr/bin/env python
"""T20 阶段证据对账：核对 T01～T19 引用的证据文件是否真的在仓库里。

职责与全局位置：
    T20 是阶段收尾任务，不做新实验，只回答"每个任务声称的证据现在是否还在、
    还能不能打开、关键判定字段是什么"。本脚本把[任务清单](../../../../../plan/TASKS.md)
    与各报告里引用的证据路径集中成一张清单，逐项检查存在性与 JSON 关键字段，
    输出一份机器可读的 JSON 对账单，供阶段报告引用。它是"查账"，不是"重跑"：
    脚本不加载模型、不上 GPU、不修改任何被检查的文件。

输入：无命令行输入也必须可运行（检查表内置）。
输出：--output 指定的 JSON 文件（默认 /tmp/t20-evidence-audit.json）。
      文件已存在时直接报错退出，防止覆盖历史对账结果（与 T17～T19 修复后的
      输出保护约定一致）；要重跑请换一个新文件名，或先显式删除旧文件。

用法（仓库根目录）：
    .venv/bin/python learning/batches/b06-target-only-baseline/t20-stage-evidence-review/audit_evidence.py \
        --output reports/stage-02/2026-10-21-t20/evidence_audit.json

并发要求：只读操作，可与其他实验并行。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import subprocess
import sys
from pathlib import Path

# 脚本文件自身在 .../t20-stage-evidence-review/ 下，向上四级回到仓库根目录。
ROOT = Path(__file__).resolve().parents[4]

# 每条检查项的字段：
#   task    任务编号（对齐 plan/TASKS.md）
#   kind    这份证据属于哪一类（chapter=教材章节 / script=可重跑脚本 / record=完成记录 /
#           report=验证报告 / raw=原始数据 JSON / manifest=冻结清单 / fixlog=修复日志）
#   path    相对仓库根的路径
#   expect  额外断言：None=只要求存在；{"json_all_passed": true}=还要求 JSON 的
#           all_passed 为真；{"json_field": ["字段名", 值]} 泛化版；{"json_checks": 数量}
#           =同时核对 checks 数组长度；{"manifest_revision": true}=revision 必须是 40 位十六进制。
#   note    一句话说明这份证据支撑什么结论（写进对账单，方便脱离上下文阅读）。
CHECKS: list[dict] = [
    # ---- B01 环境与布局 ----
    dict(task="T01", kind="chapter", path="learning/batches/b01-environment-tensor-layout/t01-environment-verification/README.md",
         expect=None, note="环境验收章节：分层检查目的与执行路径"),
    dict(task="T01", kind="report", path="reports/stage-02/2026-09-27-t01-environment.md",
         expect=None, note="T01 历史验收报告（GPU/Toolkit 12.8 通过；临时 kernel 源码未入库）"),
    # ---- B02 梯度与训练 ----
    dict(task="T05", kind="report", path="reports/stage-02/2026-10-08-t05-validation.md",
         expect=None, note="链式法则/有限差分验证报告"),
    dict(task="T06", kind="report", path="reports/stage-02/2026-10-09-t06-validation.md",
         expect=None, note="梯度累积/推理模式对照报告"),
    dict(task="T07", kind="script", path="learning/batches/b02-gradients-training-loop/t07-mlp-training-loop/train_mlp.py",
         expect=None, note="MLP 训练脚本（在库，可重跑）"),
    dict(task="T07", kind="report", path="reports/stage-02/2026-10-10-t07-validation.md",
         expect=None, note="训练循环验证报告"),
    # ---- B03 注意力 ----
    dict(task="T08", kind="report", path="reports/stage-02/2026-10-11-t08-validation.md",
         expect=None, note="单头 SDPA 对照报告（CPU float64）"),
    dict(task="T09", kind="report", path="reports/stage-02/2026-10-11-t09-validation.md",
         expect=None, note="因果 mask/多头 6 项检查报告"),
    dict(task="T10", kind="report", path="reports/stage-02/2026-10-12-t10-validation.md",
         expect=None, note="数值稳定性与成本报告（含 GPU float64 检查）"),
    # ---- B04 解码器块 ----
    dict(task="T11", kind="report", path="reports/stage-02/2026-10-13-t11-validation.md",
         expect=None, note="四模块 CPU reference 检查报告"),
    dict(task="T12", kind="report", path="reports/stage-02/2026-10-14-t12-validation.md",
         expect=None, note="RoPE/GQA/位置语义验证报告"),
    dict(task="T12", kind="raw", path="reports/stage-02/2026-10-14-t12",
         expect=None, note="T12 原始数据目录"),
    dict(task="T13", kind="report", path="reports/stage-02/2026-10-14-t13-validation.md",
         expect=None, note="小型 decoder 前向数据流报告"),
    # ---- B05 生成与缓存 ----
    dict(task="T14", kind="report", path="reports/stage-02/2026-10-15-t14-validation.md",
         expect=None, note="玩具 LM 训练/生成验证报告"),
    dict(task="T15", kind="report", path="reports/stage-02/2026-10-17-t15-validation.md",
         expect=None, note="KV Cache reference 51 步对照报告"),
    dict(task="T16", kind="report", path="reports/stage-02/2026-10-17-t16-validation.md",
         expect=None, note="权重/KV/激活预算与 CUDA 审计报告"),
    # ---- B06 真实基线 ----
    dict(task="T17", kind="manifest", path="learning/batches/b06-target-only-baseline/t17-model-selection/frozen_manifest.json",
         expect={"manifest_revision": True}, note="冻结 manifest：Qwen3-4B 40 位 revision"),
    dict(task="T17", kind="report", path="reports/stage-02/2026-10-19-t17-model-selection.md",
         expect=None, note="选型与冻结验收报告"),
    dict(task="T18", kind="script", path="learning/batches/b06-target-only-baseline/t18-real-forward-cache-sampling/target_runner.py",
         expect=None, note="真实模型运行器（含修复后的采样接线与缓存记账）"),
    dict(task="T18", kind="script", path="learning/batches/b06-target-only-baseline/t18-real-forward-cache-sampling/sampling_contract.py",
         expect=None, note="采样契约实现（temperature→top-k→top-p）"),
    dict(task="T18", kind="raw", path="reports/stage-02/2026-10-20-t18/t18_measurements.json",
         expect={"json_all_passed": True, "json_checks": 11}, note="T18 历史测量（旧 11 项，采样接线缺口的更正见 10-21 报告）"),
    dict(task="T18", kind="raw", path="reports/2026-10-21-program-fixes/t18_measurements.json",
         expect={"json_all_passed": True, "json_checks": 12}, note="T18 修复后测量：GPU/CPU 12 项全过"),
    dict(task="T18", kind="fixlog", path="reports/2026-10-21-program-fixes/regressions-final.log",
         expect=None, note="15 项离线回归通过日志（修复证据）"),
    dict(task="T19", kind="script", path="learning/batches/b06-target-only-baseline/t19-initial-benchmark/run_t19.py",
         expect=None, note="benchmark 脚本（T18 runner 为唯一执行入口）"),
    dict(task="T19", kind="raw", path="reports/stage-02/2026-10-20-t19/t19_benchmark.json",
         expect={"json_all_passed": True, "json_checks": 21}, note="T19 初始 benchmark（旧时钟，21 项历史通过）"),
    dict(task="T19", kind="raw", path="reports/2026-10-21-program-fixes/t19_benchmark_rawclock.json",
         expect={"json_all_passed": True, "json_checks": 21}, note="T19 RAW 时钟修复复测：21 项全过"),
    dict(task="T19", kind="raw", path="reports/2026-10-21-program-fixes/t19_benchmark.json",
         expect={"json_all_passed": False}, note="T19 首轮失败样本（all_passed=false 被保留，不美化历史）"),
    dict(task="T20", kind="report", path="reports/stage-02/2026-10-21-t20-stage-evidence-review.md",
         expect=None, note="本阶段报告（自引用：脚本运行时可能尚未写完，缺失只警告）",
         optional=True),
    # ---- 2026-10-21 销项轮新增证据（同日第二轮） ----
    dict(task="T01", kind="script", path="learning/batches/b01-environment-tensor-layout/t01-environment-verification/triton_vector_add.py",
         expect=None, note="T01 重建 Triton kernel（参数等价复现，当日复验 max_abs_diff=0）"),
    dict(task="T01", kind="script", path="learning/batches/b01-environment-tensor-layout/t01-environment-verification/vector_add.cu",
         expect=None, note="T01 重建原生 CUDA 源码（当日复验 mismatches=0）"),
    dict(task="T01", kind="script", path="learning/batches/b01-environment-tensor-layout/t01-environment-verification/profile_gpu_add.py",
         expect=None, note="T01 重建 profiler 检查（当日双侧捕获 PASS）"),
    dict(task="T10", kind="script", path="learning/batches/b03-attention/t10-numerical-stability-and-attention-cost/addendum_lowprec_backends.py",
         expect=None, note="T10 补充：低精度 softmax + SDPA 后端计时"),
    dict(task="T10", kind="raw", path="reports/stage-02/2026-10-21-t20/t10_addendum.json",
         expect={"json_all_passed": True}, note="T10 补充测量（4 项检查全过）"),
    dict(task="T17", kind="raw", path="reports/stage-02/2026-10-21-t20/t17_reverify.json",
         expect={"json_all_passed": True}, note="T17 冻结幂等复验（本地=远端内容哈希）"),
    dict(task="T18", kind="raw", path="reports/stage-02/2026-10-21-t20/t18_gaps.json",
         expect={"json_all_passed": True}, note="T18 缺口补验：thinking + 同 seed 跨实现采样"),
    dict(task="T18", kind="raw", path="reports/stage-02/2026-10-21-t20/t18_batch.json",
         expect={"json_all_passed": True}, note="T18 batch/左 padding 补验 + 离线批吞吐"),
    dict(task="T19", kind="raw", path="reports/stage-02/2026-10-21-t20/t19_greedy_regression.json",
         expect={"json_all_passed": True}, note="T19 --sampling 改动后的 greedy 默认路径回归"),
    dict(task="T19", kind="raw", path="reports/stage-02/2026-10-21-t20/t19_sampling.json",
         expect={"json_all_passed": True}, note="T19 采样模式吞吐（14 项全过）"),
    dict(task="T19", kind="raw", path="reports/stage-02/2026-10-21-t20/t19_cross_day.json",
         expect=None, note="T19 跨日对照；all_stable=False 属实测结论（ctx64 p50 +24%，环境方差），不是证据缺失"),
    dict(task="T20", kind="raw", path="reports/stage-02/2026-10-21-t20/clock_rediagnostic.json",
         expect=None, note="RAW 时钟当日复诊（RAW/event=1.0013）；raw_agrees 字段为 True"),
]

# 每个任务的完成记录也应存在；单独一档检查，缺了记为 MISS。
RECORDS = [f"plan/completed/T{n:02d}.md" for n in range(1, 21)]


def check_one(item: dict) -> dict:
    """检查单条证据：文件存在性 + 按需解析 JSON 关键字段。

    返回的 dict 会原样写入对账单；status 取 ok / warn / miss 三种。
    warn 用于"文件在但内容与预期不符"或"可选项缺失"，miss 用于"文件不存在"。
    """
    path = ROOT / item["path"]
    result = {"task": item["task"], "kind": item["kind"], "path": item["path"],
              "note": item["note"], "status": "ok", "detail": None}
    if not path.exists():
        result["status"] = "warn" if item.get("optional") else "miss"
        result["detail"] = "文件不存在" + ("（可选项）" if item.get("optional") else "")
        return result

    expect = item.get("expect")
    if not expect:
        return result

    # JSON 断言：任何解析/断言失败都降级为 warn 并写明原因，不让脚本中途崩溃——
    # 对账的价值在于把"证据不符合"如实记下来，而不是假装一切都好。
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        result["status"], result["detail"] = "warn", f"JSON 解析失败：{exc}"
        return result
    if "json_all_passed" in expect:
        actual = bool(data.get("all_passed"))
        if actual is not expect["json_all_passed"]:
            result["status"] = "warn"
            result["detail"] = f"all_passed 实测 {actual}，预期 {expect['json_all_passed']}"
    if "json_checks" in expect:
        checks = data.get("checks")
        actual = len(checks) if isinstance(checks, list) else None
        if actual != expect["json_checks"]:
            result["status"] = "warn"
            result["detail"] = (result["detail"] or "") + f" checks 数量实测 {actual}，预期 {expect['json_checks']}"
    if expect.get("manifest_revision"):
        rev = str(data.get("revision", ""))
        if len(rev) != 40 or any(c not in "0123456789abcdef" for c in rev.lower()):
            result["status"], result["detail"] = "warn", f"revision 不是 40 位十六进制：{rev!r}"
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="T20 阶段证据对账（只读检查，输出 JSON）")
    parser.add_argument("--output", default="/tmp/t20-evidence-audit.json",
                        help="对账单 JSON 输出路径；已存在则报错退出")
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        print(f"错误：输出已存在，不覆盖历史对账结果：{output}", file=sys.stderr)
        return 2

    entries = [check_one(item) for item in CHECKS]
    # 完成记录单独核对（T01～T19 每个任务一份）。
    for rel in RECORDS:
        exists = (ROOT / rel).exists()
        entries.append({"task": rel.split("T")[-1].split(".")[0], "kind": "record",
                        "path": rel, "note": "完成记录（plan/completed）",
                        "status": "ok" if exists else "miss",
                        "detail": None if exists else "文件不存在"})

    def git_head() -> str:
        try:
            return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                  capture_output=True, text=True, check=True).stdout.strip()
        except subprocess.CalledProcessError:
            return "unknown"

    def git_dirty() -> bool:
        try:
            out = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                                 capture_output=True, text=True, check=True).stdout
            return bool(out.strip())
        except subprocess.CalledProcessError:
            return True  # 查不到时按"有未提交改动"处理，宁可保守。

    summary = {
        "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "git_head": git_head(),
        "git_dirty_at_generation": git_dirty(),
        "total": len(entries),
        "ok": sum(e["status"] == "ok" for e in entries),
        "warn": sum(e["status"] == "warn" for e in entries),
        "miss": sum(e["status"] == "miss" for e in entries),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"summary": summary, "entries": entries},
                                 ensure_ascii=False, indent=2), encoding="utf-8")

    for e in entries:
        mark = {"ok": "OK  ", "warn": "WARN", "miss": "MISS"}[e["status"]]
        print(f"[{mark}] {e['task']:>3} {e['kind']:<8} {e['path']}"
              + (f"  <- {e['detail']}" if e["detail"] else ""))
    print(f"\n合计 {summary['total']} 项：ok={summary['ok']} warn={summary['warn']} miss={summary['miss']}")
    print(f"对账单已写入：{output}")
    print("git_head=%s dirty=%s" % (summary["git_head"], summary["git_dirty_at_generation"]))
    # 任一必查项 miss/warn 都以退出码 1 提示，但 JSON 仍完整写出（可选项 warn 不算失败）。
    hard_fail = [e for e in entries if e["status"] in ("miss", "warn") and "（可选项）" not in (e["detail"] or "")]
    return 1 if hard_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
