"""T17～T19 文档审阅的 CPU 证据入口。

职责：复查独立采样函数，使用替身模型隔离真实 generate 调用接线，运行笔记
中的小例子；不下载权重、不调用 GPU、不覆盖历史测量或生产代码。
从仓库根目录执行：.venv/bin/python reports/2026-10-20-beginner-notes-review/audit_notes.py
输出：由 --output 指定，默认当天 reports 目录；历史 audit-results.json 保留。
"""
from __future__ import annotations

import contextlib
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from datetime import date
from types import SimpleNamespace

# __file__ 是当前脚本路径；parents[2] 回到仓库根目录，不依赖调用者的工作目录。
ROOT = Path(__file__).resolve().parents[2]
MODULE_DIR = ROOT / "learning/batches/b06-target-only-baseline/t18-real-forward-cache-sampling"
sys.path.insert(0, str(MODULE_DIR))
import torch
import sampling_contract as sc
import target_runner as tr
import run_t18 as old_checks


class SyntheticRunner(tr.TargetRunner):
    """只替换模型前向，保留原 generate；用五个分数看清配置是否真的生效。

    模型不持有权重，仅提供 generate 检查所需的位置上限。单请求、CPU 执行；
    替身预填充的缓存对象只记录输入长度。预算为一时不会走增量前向。
    """

    def __init__(self, manifest: dict):
        model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=64, vocab_size=5))
        super().__init__(model, None, manifest, torch.device("cpu"))

    def prefill(self, input_ids: torch.Tensor):
        # 选择五项是因为真实过程记录会取 top-5；这里只关心最后位置的分数。
        raw = torch.arange(5, dtype=torch.float32).reshape(1, 1, 5)
        cache = SimpleNamespace(get_seq_length=lambda: input_ids.shape[1])
        return raw, cache, torch.arange(input_ids.shape[1]).unsqueeze(0)


def main() -> None:
    """无参数；保存审阅 JSON，断言失败时抛异常。不要与同路径的写入并发运行。

    先确认工具函数自身通过，再检查修复后的真实循环，历史复现 JSON 不覆盖。
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / f"{date.today().isoformat()}-program-fixes" / "audit-results.json")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("输出已存在，请选择新的 --output；不覆盖历史审阅")
    manifest_path = MODULE_DIR.parent / "t17-model-selection/frozen_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cfg = sc.sampling_config_from_manifest(manifest, mode="sampling", max_new_tokens=8, seed=1)
    old_checks.CHECKS.clear()
    old_checks.check_transform_hf_equivalence(cfg)
    old_checks.check_order_matters(cfg)
    old_checks.check_greedy_identity()
    old_checks.check_eos_semantics()
    old_checks.check_config_validation()
    assert all(item["passed"] for item in old_checks.CHECKS)

    # top_k=1 的无并列输入只应给最高分编号概率一；这样无需依赖抽到了哪项，
    # 直接比较整个概率向量就能确定变换有没有发生，避免靠随机一次结果判断。
    tiny_manifest = {"repo_id": "synthetic", "revision": "0" * 40,
                     "generation_config": {"eos_token_id": [0]}}
    runner = SyntheticRunner(tiny_manifest)
    tiny_cfg = sc.SamplingConfig(mode="sampling", max_new_tokens=1,
                                 eos_token_ids=(0,), temperature=1.0,
                                 top_k=1, top_p=1.0, seed=7)
    actual = runner.generate(torch.tensor([[1, 2]], dtype=torch.long), tiny_cfg).probs[0]
    raw = torch.arange(5, dtype=torch.float32)
    expected = sc.apply_sampling_transforms(raw, tiny_cfg).softmax(dim=-1)
    assert not torch.allclose(actual, raw.softmax(dim=-1))
    assert torch.allclose(actual, expected)

    # 逐个运行三章中的 Python 代码围栏。它们只读文件或计算小张量；不执行
    # bash 下载/模型命令，不触碰任何历史测量。相对路径要求暂在仓库根目录运行。
    examples = []
    for chapter in sorted(MODULE_DIR.parent.glob("t*/README.md")):
        for index, snippet in enumerate(re.findall(r"^```python\n(.*?)^```", chapter.read_text(), re.M | re.S), 1):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                exec(compile(snippet, str(chapter), "exec"), {})
            examples.append({"chapter": str(chapter.relative_to(ROOT)), "block": index,
                             "stdout": output.getvalue(), "passed": True})

    # 哈希为下一次复核提供源内容指纹，不声称测试证明所有输入或真实模型正确。
    payload = {
        "scope": "CPU synthetic regression of repaired generate; no model/GPU run in this script",
        "torch": torch.__version__,
        "unit_checks": old_checks.CHECKS,
        "integration_gap": {
            "reproduced": False, "actual_probabilities": actual.tolist(),
            "expected_top_k_1_probabilities": expected.tolist(),
            "historical_cause": "generate called select_next_token(raw) without apply_sampling_transforms",
            "implementation_fixed": True,
        },
        "readme_examples": examples,
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(MODULE_DIR.parent.glob("t*/*.py"))},
    }
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("CPU 单元与真实循环接线回归通过；三章示例已运行；历史复现保留。")
    print(out.relative_to(ROOT))


if __name__ == "__main__":
    main()
