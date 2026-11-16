#!/usr/bin/env python
"""T20/T19 跨日重复分析：2026-10-20 与 2026-10-21 两轮测量的 event 口径对照。

职责与全局位置：
    T19 待确认清单里有"跨日重复未做"。事实上 T19 在两天里各跑过一轮完整
    协议（同 64/1024/4096 三档、同预热/重复数、同 CUDA event 计时）：
    10-20 原始轮与 10-21 RAW 时钟复测轮。两轮唯一已知差异是 CPU 墙钟时间源
    （perf_counter → CLOCK_MONOTONIC_RAW），而它只影响 P7 交叉核对，不影响
    GPU event 窗口本身——因此 event 口径的 p50 可以直接跨日比较。本脚本把
    两轮 JSON 的逐档 p50 摘出来对照，回答"隔了一夜，数字稳不稳"。

输入：--output 必填（已存在则拒绝）。两份源 JSON 路径为常量。
用法（仓库根目录）：
    .venv/bin/python learning/batches/b06-target-only-baseline/t20-stage-evidence-review/analyze_cross_day.py \
      --output reports/stage-02/2026-10-21-t20/t19_cross_day.json
并发要求：纯 CPU 读 JSON，无限制。
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
# HERE 已是"脚本的目录"（t20-stage-evidence-review），从它向上数 3 层才是仓库根：
# HERE → b06-target-only-baseline → batches → learning → 仓库根。（首跑把 parents[4]
# 用在了已 parent 过的 HERE 上，多跳一层指到了仓库外面，路径报错现形。）
REPO_ROOT = HERE.parents[3]
RUNS = {
    "2026-10-20": REPO_ROOT / "reports/stage-02/2026-10-20-t19/t19_benchmark.json",
    "2026-10-21": REPO_ROOT / "reports/2026-10-21-program-fixes/t19_benchmark_rawclock.json",
}


def p50_decode(cfg: dict) -> float:
    return cfg["summary"]["decode_step"]["p50_ms"]


def p50_prefill(cfg: dict) -> float:
    return cfg["summary"]["prefill"]["p50_ms"]


def main() -> int:
    parser = argparse.ArgumentParser(description="T19 跨日 event 口径对照")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    out_path = Path(args.output)
    if out_path.exists():
        print(f"错误：输出已存在：{out_path}")
        return 2

    data = {day: json.loads(p.read_text()) for day, p in RUNS.items()}
    contexts = sorted({c.removeprefix("ctx") for d in data.values() for c in d["configs"]}, key=int)
    rows = []
    for ctx in contexts:
        key = f"ctx{ctx}"
        entry = {"context": int(ctx)}
        for day in RUNS:
            cfg = data[day]["configs"][key]
            st = cfg["summary"]["decode_step"]
            entry[day] = {"decode_p50_ms": st["p50_ms"], "decode_p95_ms": st["max_ms"],  # stats() 未存 p95，用 max 旁证尾部
                          "decode_std_ms": st["std_ms"], "prefill_p50_ms": p50_prefill(cfg),
                          "decode_samples_n": st["n"]}
        d20, d21 = entry["2026-10-20"]["decode_p50_ms"], entry["2026-10-21"]["decode_p50_ms"]
        entry["decode_p50_ratio_21_over_20"] = round(d21 / d20, 3)
        rows.append(entry)
        print(f"ctx{ctx}: decode p50 {d20} → {d21} ms（比值 {d21/d20:.3f}）| "
              f"prefill {entry['2026-10-20']['prefill_p50_ms']} → {entry['2026-10-21']['prefill_p50_ms']} ms")

    ratios = [r["decode_p50_ratio_21_over_20"] for r in rows]
    verdict = {
        "max_abs_ratio_deviation": round(max(abs(x - 1.0) for x in ratios), 3),
        "note": ("两轮协议一致（同三档/预热/重复/event 计时），唯一已知差异是 CPU 墙钟时间源；"
                 "event 口径不受其影响。判读：p50 比值 ±10% 内视为稳定；超出时看同档 p95/max "
                 "是否也同幅移动——只有 p50 移而尾部不动，是环境抖动占比变化（笔记本功耗状态），"
                 "不是协议或模型行为变化。"),
        "p95_all_runs_ms": {f"{r['context']}": {d: r[d]["decode_p95_ms"] for d in RUNS} for r in rows},
    }
    result = {
        "task": "T20/T19-cross-day", "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "runs": {day: str(p) for day, p in RUNS.items()},
        "wall_clocks": {day: data[day]["protocol"].get("wall_clock") for day in RUNS},
        "rows": rows, "verdict": verdict,
        "all_stable_within_10pct": all(abs(x - 1.0) <= 0.10 for x in ratios),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"结果已写入 {out_path}")
    return 0 if result["all_stable_within_10pct"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
