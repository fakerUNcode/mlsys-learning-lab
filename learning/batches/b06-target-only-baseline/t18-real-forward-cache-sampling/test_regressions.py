"""B06 历史缺口的离线回归入口，不下载模型、不使用 GPU。

职责：保留 generate 真循环，只替换前向；复现漏变换、缓存虚报与视图驻留。
另用临时目录和远端替身检查 T17 吞错、T19 参数与证据保护。每例独立运行，
不并发改全局模块路径；从根目录执行 .venv/bin/python <本文件>。
"""
from __future__ import annotations

from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
import sampling_contract as sc
import target_runner as tr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def load_sibling(name: str, folder: str, filename: str):
    """按文件加载相邻章节，避免把学习目录名中的连字符当 Python 包名。"""
    spec = importlib.util.spec_from_file_location(name, HERE.parent / folder / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


selection = load_sibling("selection", "t17-model-selection", "select_and_freeze.py")
benchmark = load_sibling("benchmark", "t19-initial-benchmark", "run_t19.py")


class SyntheticRunner(tr.TargetRunner):
    """前向替身只给出五个固定分数；继承真实 generate 和所有入口检查。

    cache 对象归本次生成所有，长度只由 decode_step 改。保留整段张量的弱引用
    不适合检查共享存储，所以用返回 trace 的 storage 字节数查视图驻留问题。
    """
    def __init__(self):
        model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=64, vocab_size=5))
        super().__init__(model, None, {"repo_id": "synthetic", "revision": "0" * 40,
                                     "generation_config": {"eos_token_id": [0]}}, torch.device("cpu"))
        self.decode_calls = 0

    def prefill(self, ids):
        raw = torch.arange(5, dtype=torch.float32).repeat(1, ids.shape[1], 1)
        cache = SimpleNamespace(length=ids.shape[1])
        cache.get_seq_length = lambda: cache.length
        return raw, cache, torch.arange(ids.shape[1]).unsqueeze(0)

    def decode_step(self, cache, token_id):
        position = cache.length
        cache.length += 1
        self.decode_calls += 1
        return torch.arange(5, dtype=torch.float32), position


class GenerationRegression(unittest.TestCase):
    def setUp(self):
        self.runner = SyntheticRunner()
        self.ids = torch.tensor([[1, 2, 3]])
        self.cfg = sc.SamplingConfig("sampling", 3, (0,), 1.0, 1, 1.0, seed=7)

    def test_generate_applies_top_k_and_records_real_cache(self):
        result = self.runner.generate(self.ids, self.cfg)
        self.assertEqual(result.output_ids, [4, 4, 4])
        self.assertEqual(result.probs[0].tolist(), [0, 0, 0, 0, 1])
        self.assertEqual([(s["cache_len_before"], s["cache_len_after"], s["fed_back"])
                          for s in result.steps], [(3, 4, True), (4, 5, True), (5, 5, False)])
        self.assertEqual(result.positions, [3, 4, 5])
        self.assertEqual(self.runner.decode_calls, 2)

    def test_temperature_and_top_p_reach_generate(self):
        cfg = replace(self.cfg, max_new_tokens=1, top_k=5, temperature=2.0, top_p=.6)
        actual = self.runner.generate(self.ids, cfg).probs[0]
        # [0,.5,1,1.5,2] 的前两大项已超过 .6 概率；独立手算保留 id 3/4。
        expected = torch.tensor([0., 0., 0., 1 / (1 + torch.exp(torch.tensor(.5))),
                                 1 / (1 + torch.exp(torch.tensor(-.5)))])
        torch.testing.assert_close(actual, expected)

    def test_stop_includes_eos_without_an_extra_forward(self):
        result = self.runner.generate(self.ids, replace(self.cfg, eos_token_ids=(4,)))
        self.assertEqual((result.output_ids, result.stop_reason, self.runner.decode_calls), ([4], "eos", 0))
        self.assertEqual(result.steps[0]["cache_len_after"], 3)

    def test_first_trace_does_not_pin_all_prompt_logits(self):
        raw = self.runner.generate(self.ids, self.cfg).raw_logits[0]
        self.assertEqual(raw.untyped_storage().nbytes(), 5 * 4)

    def test_greedy_ignores_sampling_parameters(self):
        result = self.runner.generate(self.ids, replace(self.cfg, mode="greedy", temperature=.1, top_p=.01))
        torch.testing.assert_close(result.probs[0], torch.arange(5, dtype=torch.float32).softmax(-1))

    def test_invalid_inputs_fail_before_prefill(self):
        bad = [torch.tensor(1), torch.tensor([1]), torch.empty((1, 0), dtype=torch.long),
               torch.tensor([[1.]]), torch.tensor([[5]]), torch.tensor([[-1]]), torch.tensor([[1], [2]])]
        with patch.object(self.runner, "prefill", side_effect=AssertionError("前向不应执行")):
            for ids in bad:
                with self.subTest(shape=ids.shape), self.assertRaises(tr.ContractViolationError):
                    self.runner.generate(ids, self.cfg)

    def test_invalid_config_is_not_silently_coerced(self):
        for change in ({"top_k": 1.5}, {"top_k": True}, {"temperature": float("inf")},
                       {"top_p": float("nan")}, {"seed": -1}, {"max_new_tokens": True}, {"eos_token_ids": (-1,)}):
            with self.subTest(change=change), self.assertRaises(sc.SamplingConfigError):
                sc.validate_sampling_config(replace(self.cfg, **change))
        manifest = {"generation_config": {"eos_token_id": [0], "temperature": 1, "top_k": 1.9, "top_p": 1}}
        with self.assertRaisesRegex(sc.SamplingConfigError, "top_k"):
            sc.sampling_config_from_manifest(manifest, mode="sampling", max_new_tokens=1)

    def test_missing_architecture_field_is_rejected(self):
        manifest = json.loads((HERE.parent / "t17-model-selection/frozen_manifest.json").read_text())
        model = SimpleNamespace(config=SimpleNamespace(**manifest["config"]))
        del model.config.head_dim
        with self.assertRaisesRegex(tr.ContractViolationError, "head_dim"):
            tr.validate_loaded_against_manifest(model, None, manifest)


class EvidenceRegression(unittest.TestCase):
    def test_t17_index_mismatch_and_download_failure_are_visible(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            config = {"num_hidden_layers": 1, "num_key_value_heads": 1, "num_attention_heads": 1,
                      "hidden_size": 4, "vocab_size": 5, "dtype": "bfloat16"}
            (temp / "config.json").write_text(json.dumps(config))
            (temp / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 1},
                "weight_map": {f"tensor{i}": "model-00001-of-00001.safetensors" for i in range(100)}}))
            info = SimpleNamespace(sha="0" * 40, cardData={}, siblings=[
                SimpleNamespace(rfilename="model-00001-of-00001.safetensors", size=1000000),
                SimpleNamespace(rfilename="model.safetensors.index.json", size=50)])
            api = Mock(); api.model_info.return_value = info
            def download(repo, name, **kwargs):
                return str(temp / name)
            with patch.object(selection, "hf_hub_download", side_effect=download):
                with self.assertRaisesRegex(RuntimeError, "头部"):
                    selection.fetch_candidate(api, {"repo_id": "synthetic"})
            def index_offline(repo, name, **kwargs):
                if name.endswith("index.json"):
                    raise ConnectionError("index offline")
                return str(temp / name)
            with patch.object(selection, "hf_hub_download", side_effect=index_offline):
                with self.assertRaises(ConnectionError):
                    selection.fetch_candidate(api, {"repo_id": "synthetic"})

    def test_t17_declared_small_file_failure_is_not_optional(self):
        chosen = {"repo_id": "synthetic", "revision": "0" * 40, "filenames": selection.FREEZE_FILES}
        with patch.object(selection, "hf_hub_download", side_effect=ConnectionError("offline")):
            with self.assertRaises(ConnectionError):
                selection.freeze_small_files(chosen)
        with self.assertRaisesRegex(RuntimeError, "必要文件"):
            selection.freeze_small_files({**chosen, "filenames": ["config.json"]})

    def test_t19_capacity_scales_with_context_and_budget_in_bytes(self):
        manifest = {"config": {"weight_bytes": 100, "vocab_size": 5, "dtype": "bfloat16",
                               "num_hidden_layers": 2, "num_key_value_heads": 1, "head_dim": 4}}
        # 10 输入/3 输出：权重100 + logits300 + cache416 + 一GiB。
        self.assertEqual(benchmark.estimate_required_bytes(manifest, 10, 3), 2**30 + 816)
        self.assertEqual(benchmark.estimate_required_bytes(manifest, 20, 3)
                         - benchmark.estimate_required_bytes(manifest, 10, 3), 620)

    def test_t19_seed_reaches_real_config_constructor(self):
        manifest = json.loads((HERE.parent / "t17-model-selection/frozen_manifest.json").read_text())
        runner = SimpleNamespace(device=torch.device("cpu"), manifest=manifest)
        with patch.object(benchmark.sc, "sampling_config_from_manifest", wraps=sc.sampling_config_from_manifest) as constructor:
            with patch.object(benchmark, "build_prompt_ids", side_effect=RuntimeError("stop before forward")):
                with self.assertRaisesRegex(RuntimeError, "stop before forward"):
                    benchmark.run_config(runner, 64, 8, 1, 0, 0, 1, seed=20261021)
            self.assertEqual(constructor.call_args.kwargs["seed"], 20261021)

    def test_t19_raw_clock_and_portable_fallback(self):
        with patch.object(benchmark, "WALL_CLOCK", "CLOCK_MONOTONIC_RAW"):
            with patch.object(benchmark.time, "clock_gettime_ns", return_value=123) as clock:
                self.assertEqual(benchmark.wall_time_ns(), 123)
                clock.assert_called_once_with(benchmark.time.CLOCK_MONOTONIC_RAW)
        with patch.object(benchmark, "WALL_CLOCK", "perf_counter"):
            with patch.object(benchmark.time, "perf_counter_ns", return_value=456):
                self.assertEqual(benchmark.wall_time_ns(), 456)

    def test_clis_protect_existing_outputs_before_loading(self):
        scripts = [(HERE / "run_t18.py", "--output"),
                   (HERE.parent / "t19-initial-benchmark/run_t19.py", "--output"),
                   (HERE.parent / "t17-model-selection/select_and_freeze.py", "--manifest-out")]
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "existing.json"; output.write_text("historical")
            for script, flag in scripts:
                proc = subprocess.run([sys.executable, str(script), flag, str(output)], capture_output=True, text=True)
                with self.subTest(script=script.name):
                    self.assertEqual(proc.returncode, 2, proc.stderr)
                    self.assertIn("输出已存在", proc.stderr)
                    self.assertEqual(output.read_text(), "historical")

    def test_t19_invalid_protocol_is_rejected_before_cuda(self):
        for args in (["--contexts", "1,1"], ["--budget", "0"], ["--reps", "0"],
                     ["--contexts", "no,64"], ["--warmup", "-1"]):
            proc = subprocess.run([sys.executable, str(HERE.parent / "t19-initial-benchmark/run_t19.py"), *args],
                                  capture_output=True, text=True)
            with self.subTest(args=args):
                self.assertEqual(proc.returncode, 2)
                self.assertIn("error:", proc.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
