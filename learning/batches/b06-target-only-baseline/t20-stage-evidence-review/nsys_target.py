#!/usr/bin/env python
"""T20 Nsight 采集目标：一段可被 nsys 完整包住的最小真实负载。

职责与全局位置：
    待确认清单的"Nsight 时间线未采集"需要一个真实模型的时间线。直接包住
    run_t19.py 会把 5 次重复 × 128 步全部录进去，报告巨大且绝大多数是重复
    模式；本脚本只保留一个最小剖面：加载（含权重 H2D 拷贝）→ 1 次 prefill
    → 3 次 decode_step → 结束。时间线里应能看到：cudaMemcpyH2D（权重）、
    prefill 的一串 GEMM/attention kernel、3 个 decode 步各自的 kernel 组、
    以及步间的同步（cudaStreamSynchronize / event）。S02 的完整服务时间线
    分析以此为起点，不在此重复。

用法（仓库根目录；nsys 路径视 Toolkit 安装位置而定）：
    /usr/local/cuda-12.8/bin/nsys profile -t cuda,nvtx,osrt -o /tmp/t20_nsys \
      --force-overwrite=true .venv/bin/python learning/batches/b06-target-only-baseline/t20-stage-evidence-review/nsys_target.py
并发要求：独占 GPU；nsys 会让整体变慢（观测开销），计时数字不作性能结论。
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
T18_DIR = (HERE / ".." / "t18-real-forward-cache-sampling").resolve()
sys.path.insert(0, str(T18_DIR))

import sampling_contract as sc  # noqa: E402
import target_runner as tr      # noqa: E402

MANIFEST_PATH = (HERE / ".." / "t17-model-selection" / "frozen_manifest.json").resolve()


def main() -> int:
    runner = tr.TargetRunner.from_manifest(MANIFEST_PATH, device="cuda")
    ids = runner.apply_chat_template("用一句话解释什么是显存带宽。")
    cfg = sc.sampling_config_from_manifest(runner.manifest, mode=sc.MODE_GREEDY, max_new_tokens=8)
    result = runner.generate(ids, cfg)  # 1 次 prefill + 若干 decode；thinking 关闭、greedy
    print(f"generated {result.new_token_count} tokens, stop={result.stop_reason}")
    runner.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
