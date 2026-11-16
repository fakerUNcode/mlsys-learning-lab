# T18 target runner：冻结模型的真实前向、KV 缓存与生成循环。
#
# 职责与全局位置：本文件是 B06/T18 的模型运行入口。它做四件事：
#   1. 按 T17 冻结 manifest（revision/dtype/架构字段/tokenizer/特殊 token）
#      加载 Qwen/Qwen3-4B 到 GPU，并在"加载后、使用前"做一遍契约校验——
#      任何字段对不上都抛 ContractViolationError，消息同时给出 manifest 值
#      与模型实际值（验收项"模型加载与错误配置可定位"的落点）；
#   2. 提供显式的 prefill（整段 prompt 一次前向，填 KV 缓存）与
#      decode_step（单 token 增量前向，读缓存）两个原语，位置 id 由调用方
#      显式传入并逐断校验，不依赖框架隐式推断；
#   3. 用这两个原语 + sampling_contract 的选择/停止函数组成生成循环，
#      2026-10-21 修复：先变换再选择，温度/top-k/top-p 真正进入调用路径。
#      逐步记录原始 logits、变换后概率与选中 token（供缓存对照与复现）；
#   4. 提供 full_forward（无缓存整段前向）作为缓存正确性的对照物。
#
# 全局契约（与安装版 transformers 5.20.1 对齐）：
#   - KV 缓存用 transformers 的 DynamicCache(config=model.config)，每层形状
#     [batch, kv_heads, seq_len, head_dim] = [1, 8, N, 128]，随生成增长；
#   - prefill 位置 id 是 [0..T-1]，第 k 个 decode 步的位置是 T+k，必须等于
#     cache.get_seq_length()（缓存里已有的 token 数）；两者不一致立即报错；
#   - attention_mask 传 None：本 runner 的设计范围为 B=1 无 padding 的右端生成，
#     因果掩码由模型内部按"新 token 看得见全部历史"构造；一旦有 padding
#     这个前提失效；调用方不得传填充序列，本接口不接收 attention_mask。
#
# 复现（仓库根目录，需先完成 T17 manifest 与权重下载）：
#   .venv/bin/python learning/batches/b06-target-only-baseline/t18-real-forward-cache-sampling/run_t18.py
#
# 已知边界：不支持 batch>1 / 左 padding / 流式输出；显存峰值实测见
# reports/stage-02/2026-10-20-t18-forward-cache-sampling.md。

from __future__ import annotations

import gc
import json
from dataclasses import dataclass, field
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

import sampling_contract as sc

# manifest 里的 dtype 字符串 → torch dtype 的映射。只放项目实际用到的项，
# 未收录的 dtype 显式报错而不是静默退回 float32。
_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

# T17 冻结的架构字段清单：加载后逐一与模型 config 比对，防"manifest 说一套、
# 权重是另一套"的漂移（例如 HF 仓库 force-push 重传）。
_VALIDATED_CONFIG_FIELDS = (
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "hidden_size",
    "vocab_size",
    "tie_word_embeddings",
)


class ContractViolationError(RuntimeError):
    """模型实际状态与冻结 manifest 不一致时抛出；消息带字段与双方取值。"""


@dataclass
class GenerationResult:
    """一次生成的完整痕迹（trace），同时服务运行与验收。

    output_ids 含 prompt 之后的全部新 token；命中 EOS 时 EOS 本身也在序列里
    （与 HF generate 的行为一致：先追加、后判停）。raw_logits/probs 每步一个
    [vocab] 的 float32 张量，只留在内存供对照实验，不写入 JSON。
    """

    prompt_ids: list[int]
    output_ids: list[int]
    stop_reason: str  # "eos" | "max_new_tokens"
    positions: list[int]
    steps: list[dict] = field(default_factory=list)
    raw_logits: list[torch.Tensor] = field(default_factory=list)
    probs: list[torch.Tensor] = field(default_factory=list)
    peak_memory_bytes: int = 0

    @property
    def new_token_count(self) -> int:
        return len(self.output_ids)


class TargetRunner:
    """冻结 revision 的 Qwen3-4B 前向与生成封装（B=1）。"""

    def __init__(self, model, tokenizer, manifest: dict, device: torch.device):
        self.model = model
        self.tokenizer = tokenizer
        self.manifest = manifest
        self.device = device
        self.repo_id = manifest["repo_id"]
        self.revision = manifest["revision"]
        gen_cfg = manifest["generation_config"]
        # 停止语义以 generation_config 的 EOS 列表为权威（T17 契约提醒第 1 条）。
        self.eos_token_ids = tuple(gen_cfg["eos_token_id"]) if isinstance(gen_cfg["eos_token_id"], list) else (gen_cfg["eos_token_id"],)

    # ---------- 加载与校验 ----------

    @classmethod
    def from_manifest(cls, manifest_path: str | Path, device: str = "cuda") -> "TargetRunner":
        """按冻结 manifest 加载模型并完成全部契约校验。

        实际顺序：读 manifest（含 revision 形式检查）→ 装 tokenizer →
        装模型/权重 → 搬设备 → 逐字段复核。只有 revision 形式和 dtype
        映射可在加载前拒绝；架构检查发生在模型已加载之后。
        """
        manifest = sc.load_frozen_manifest(manifest_path)
        dev = torch.device(device)
        dtype_str = manifest["config"]["dtype"]
        if dtype_str not in _DTYPE_MAP:
            raise ContractViolationError(
                f"manifest.config.dtype={dtype_str!r} 不在支持列表 {sorted(_DTYPE_MAP)}；"
                "如需新增 dtype，先确认显存预算再扩表"
            )
        dtype = _DTYPE_MAP[dtype_str]

        load_kwargs = dict(revision=manifest["revision"], local_files_only=False)
        tokenizer = AutoTokenizer.from_pretrained(manifest["repo_id"], **load_kwargs)
        # dtype=：权重加载即转该精度（5.20.1 的参数名，torch_dtype 已弃用）；
        # attn_implementation 显式钉 sdpa：默认值随版本漂移，对照实验要求两次
        # 前向用同一注意力实现，不能留给隐式选择。
        model = AutoModelForCausalLM.from_pretrained(
            manifest["repo_id"],
            dtype=dtype,
            attn_implementation="sdpa",
            **load_kwargs,
        )
        model.to(dev)
        model.eval()  # 关闭 dropout 等训练态行为；Qwen3 无 BatchNorm，但 eval 是推理的必要动作
        runner = cls(model, tokenizer, manifest, dev)
        validate_loaded_against_manifest(model, tokenizer, manifest)
        return runner

    # ---------- 前向原语 ----------

    def _validate_input(self, input_ids: torch.Tensor) -> None:
        """单请求入口检查；在索引 shape 或分配缓存之前拒绝空输入和错误设备。

        不凭 pad token 编号猜测填充：该编号也可能是合法的结束符。此接口的
        调用方负责提供无填充的单序列；支持填充需要同时增加掩码与位置规则。
        """
        if (input_ids.ndim != 2 or input_ids.shape[0] != 1
                or input_ids.shape[1] < 1 or input_ids.dtype != torch.long):
            raise ContractViolationError(f"input_ids 必须是非空 [1,T] Long，当前 {tuple(input_ids.shape)},{input_ids.dtype}")
        expected_device = self.device
        if expected_device.type == "cuda" and expected_device.index is None:
            expected_device = torch.device("cuda", torch.cuda.current_device())
        if input_ids.device != expected_device:
            raise ContractViolationError(f"input_ids.device={input_ids.device} != runner.device={expected_device}")
        if input_ids.shape[1] > self.model.config.max_position_embeddings:
            raise ContractViolationError("input_ids 长度超过 max_position_embeddings")
        if bool(((input_ids < 0) | (input_ids >= self.model.config.vocab_size)).any()):
            raise ContractViolationError("input_ids 包含词表范围以外的 token id")

    def _forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor,
                 past_key_values: DynamicCache | None, use_cache: bool) -> torch.Tensor:
        """共享前向：返回 float32 的全位置 logits [1, T, vocab]。

        input_ids/position_ids 必须同为 [1, T] 的 Long 张量并已在本设备上。
        torch.inference_mode() 关闭 autograd 追踪：推理不需要反向图，省下
        每个中间张量的版本计数与引用，也杜绝意外 build graph。
        """
        self._validate_input(input_ids)
        if (position_ids.dtype != torch.long or input_ids.shape != position_ids.shape
                or position_ids.device != input_ids.device):
            raise ContractViolationError(
                f"input_ids({tuple(input_ids.shape)},{input_ids.dtype}) 与 "
                f"position_ids({tuple(position_ids.shape)},{position_ids.dtype}) 必须同为 [1,T] Long"
            )
        start = past_key_values.get_seq_length() if past_key_values is not None else 0
        expected = torch.arange(start, start + input_ids.shape[1], device=self.device).unsqueeze(0)
        if start + input_ids.shape[1] > self.model.config.max_position_embeddings or not torch.equal(position_ids, expected):
            raise ContractViolationError(f"position_ids 必须从缓存长度 {start} 连续增长且不超位置上限")
        with torch.inference_mode():
            out = self.model(
                input_ids=input_ids,
                attention_mask=None,  # B=1 无 padding；因果性由模型内部构造
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
            )
        return out.logits.to(torch.float32)

    def prefill(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, DynamicCache, torch.Tensor]:
        """整段 prompt 一次前向，填充 KV 缓存。

        返回 (logits [1,T,V] float32, cache, positions)。位置 id 是 0..T-1：
        prefill 时缓存为空，prompt 的第一个 token 就在位置 0。
        """
        self._validate_input(input_ids)
        seq_len = input_ids.shape[1]
        positions = torch.arange(seq_len, device=self.device).unsqueeze(0)
        cache = DynamicCache(config=self.model.config)
        logits = self._forward(input_ids, positions, cache, use_cache=True)
        if cache.get_seq_length() != seq_len:
            raise ContractViolationError(
                f"prefill 后 cache 长度 {cache.get_seq_length()} != prompt 长度 {seq_len}"
            )
        return logits, cache, positions

    def decode_step(self, cache: DynamicCache, token_id: int) -> tuple[torch.Tensor, int]:
        """单 token 增量前向：读缓存、追加本 token 的 K/V、返回下一 token 的 logits。

        位置 = cache.get_seq_length()（追加前的已有长度）。这就是 KV cache 的
        核心契约：新 token 的绝对位置不是 0，而是缓存里已有 token 的数目。
        返回 (logits [V] float32, 本 token 使用的绝对位置)。
        """
        position = cache.get_seq_length()
        token = torch.tensor([[token_id]], dtype=torch.long, device=self.device)
        pos = torch.tensor([[position]], dtype=torch.long, device=self.device)
        logits = self._forward(token, pos, cache, use_cache=True)
        if cache.get_seq_length() != position + 1:
            raise ContractViolationError(
                f"decode 后 cache 长度 {cache.get_seq_length()} != {position + 1}"
            )
        return logits[0, -1], position

    def full_forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """无缓存的完整前向（对照物）：每次都从头算全部位置的注意力。

        返回 [1,T,V] float32 logits。它与 prefill+decode 的组合互为对照：
        在已测输入上，两条路径接近是缓存语义的检查证据，不是对所有输入的证明。
        """
        self._validate_input(input_ids)
        positions = torch.arange(input_ids.shape[1], device=self.device).unsqueeze(0)
        return self._forward(input_ids, positions, None, use_cache=False)

    # ---------- 生成循环 ----------

    def generate(self, prompt_ids: torch.Tensor, cfg: sc.SamplingConfig) -> GenerationResult:
        """按冻结采样契约生成；逐步记录 logits/概率/位置/缓存长度。

        实际循环结构：
          prefill → [变换 raw → 选 token → 追加 → 判停/继续前向] × max_new_tokens
        原始分数保留作对照；选择函数只接收变换后分数，防止参数形同虚设。
        判停通过后不再多做前向；命中 EOS 时该 EOS 已在 output_ids 里。
        """
        self._validate_input(prompt_ids)
        sc.validate_sampling_config(cfg, self.model.config.max_position_embeddings)
        if any(e >= self.model.config.vocab_size for e in cfg.eos_token_ids):
            raise sc.SamplingConfigError("eos_token_ids 超过模型词表范围")
        if prompt_ids.shape[1] + cfg.max_new_tokens > self.model.config.max_position_embeddings:
            raise ContractViolationError(
                f"prompt 长度 {prompt_ids.shape[1]} + max_new_tokens {cfg.max_new_tokens} "
                f"> max_position_embeddings {self.model.config.max_position_embeddings}"
            )
        generator = sc.make_generator(cfg, self.device)

        result = GenerationResult(
            prompt_ids=prompt_ids[0].tolist(), output_ids=[], stop_reason="max_new_tokens", positions=[]
        )
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        logits_full, cache, _ = self.prefill(prompt_ids)
        # 切片默认共享存储；clone 只保留末位，随后释放整段 [1,T,V]。
        # 否则一个 [V] 视图会让所有 prompt logits 在整次生成中继续占显存。
        raw = logits_full[0, -1].clone()
        del logits_full

        for step in range(cfg.max_new_tokens):
            scores = sc.apply_sampling_transforms(raw, cfg)
            token, probs = sc.select_next_token(scores, cfg, generator)
            result.output_ids.append(token)
            result.positions.append(prompt_ids.shape[1] + step)
            result.raw_logits.append(raw)
            result.probs.append(probs)
            record = _step_record(step, token, raw, probs, cache.get_seq_length())
            record["logical_position"] = prompt_ids.shape[1] + step
            result.steps.append(record)
            # 判停放在追加之后：EOS 本身进入输出序列，之后不再前向。
            if sc.hit_any_eos(token, cfg.eos_token_ids):
                result.stop_reason = "eos"
                break
            if step + 1 == cfg.max_new_tokens:
                break
            raw, _ = self.decode_step(cache, token)
            record["fed_back"] = True
            record["cache_len_after"] = int(cache.get_seq_length())

        if self.device.type == "cuda":
            result.peak_memory_bytes = int(torch.cuda.max_memory_allocated(self.device))
        return result

    def encode(self, text: str) -> torch.Tensor:
        """文本 → [1,T] Long 张量（本设备）。"""
        ids = self.tokenizer(text, return_tensors="pt").input_ids.to(self.device)
        return ids

    def apply_chat_template(self, user_text: str) -> torch.Tensor:
        """聊天模板编码（Qwen3 后训练模型的标准入口）。

        enable_thinking=False 显式关闭思维链段：Qwen3 模板默认开启，开启时
        会改变输入前缀和潜在输出流程；本实验未测开启后的完整行为。
        明确这个开关，是为了不把输入模式变化混进生成对照。
        """
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}],
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=True,
            return_tensors="pt",
        )
        if not torch.is_tensor(prompt):  # 5.20.1 返回 BatchEncoding（.input_ids 才是张量）
            prompt = prompt.input_ids
        return prompt.to(self.device)

    def release(self) -> None:
        """丢弃 GPU 模型并清理缓存（CPU float32 对照阶段开始前调用）。

        置 None 而不是 .to("cpu")：bf16 权重再搬回内存会白占 8 GB，fp32
        参照还要 16 GB；释放后 runner 只剩 tokenizer 可用。
        """
        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _step_record(step: int, token: int, raw: torch.Tensor, probs: torch.Tensor, cache_len: int) -> dict:
    """把一步的关键量压缩成 JSON 可写的摘要（只留 top-5，避免 15 万维）。"""
    top5 = torch.topk(raw, min(5, raw.numel()))
    return {
        "step": step,
        "cache_len_before": int(cache_len),
        "cache_len_after": int(cache_len),
        "fed_back": False,  # 只有 decode_step 真执行后才改为 True；停止项不增长。
        "chosen_token": int(token),
        "chosen_prob": float(probs[token]),
        "top5_tokens": top5.indices.tolist(),
        "top5_raw_logits": [round(float(x), 6) for x in top5.values],
    }


def validate_loaded_against_manifest(model, tokenizer, manifest: dict) -> None:
    """加载后契约复核：模型/tokenizer 的每个关键字段逐一对 manifest。

    全部通过才允许进入生成流程；任何一处不一致立即抛
    ContractViolationError 并同时写出 manifest 值与模型实际值——
    这就是"错误配置可定位"的实现方式：定位到字段级，而不是一句笼统的
    "load failed"。
    """
    cfg = model.config
    frozen = manifest["config"]
    for name in _VALIDATED_CONFIG_FIELDS:
        actual = getattr(cfg, name, None)
        expected = frozen.get(name)
        if actual is None or expected is None or actual != expected:
            raise ContractViolationError(
                f"契约字段 config.{name} 不一致：manifest={expected!r}，模型实际={actual!r}"
                f"（repo={manifest['repo_id']}，revision={manifest['revision']}）"
            )
    # dtype 三方一致：manifest ↔ 模型 config ↔ 真实参数存储。
    config_dtype = str(getattr(cfg, "dtype", None) or getattr(cfg, "torch_dtype", None)).replace("torch.", "")
    if config_dtype != frozen["dtype"]:
        raise ContractViolationError(
            f"契约字段 dtype 不一致：manifest={frozen['dtype']!r}，模型 config={config_dtype!r}"
        )
    param_dtype = str(next(model.parameters()).dtype).replace("torch.", "")
    if param_dtype != frozen["dtype"]:
        raise ContractViolationError(
            f"权重实际存储 dtype={param_dtype!r} 与 manifest {frozen['dtype']!r} 不一致"
            "（检查 from_pretrained 的 dtype 参数是否被覆盖）"
        )
    # tie_word_embeddings：weight tying 的实质是两个张量共享同一块存储。
    if frozen.get("tie_word_embeddings"):
        lm_w, emb_w = model.lm_head.weight, model.model.embed_tokens.weight
        if lm_w.data_ptr() != emb_w.data_ptr():
            raise ContractViolationError(
                "manifest 声明 tie_word_embeddings=true，但 lm_head 与 embed_tokens "
                "不共享存储（data_ptr 不同），词表投影会走独立权重"
            )
    # tokenizer 特殊 token 与词表规模。
    tok_frozen = manifest["tokenizer"]
    checks = (
        ("eos_token_id", tokenizer.eos_token_id, tok_frozen["eos_token_id"]),
        ("pad_token_id", tokenizer.pad_token_id, tok_frozen["pad_token_id"]),
        ("len(tokenizer)", len(tokenizer), tok_frozen["len_tokenizer"]),
    )
    for name, actual, expected in checks:
        if actual != expected:
            raise ContractViolationError(
                f"tokenizer 字段 {name} 不一致：manifest={expected!r}，实际={actual!r}"
            )
    # 停止语义权威：generation_config 的 EOS 列表必须与 manifest 冻结值相等。
    gen_eos = model.generation_config.eos_token_id
    gen_eos = tuple(gen_eos) if isinstance(gen_eos, list) else (gen_eos,)
    frozen_eos = manifest["generation_config"]["eos_token_id"]
    frozen_eos = tuple(frozen_eos) if isinstance(frozen_eos, list) else (frozen_eos,)
    if gen_eos != frozen_eos:
        raise ContractViolationError(
            f"generation_config.eos_token_id 不一致：manifest={list(frozen_eos)}，模型={list(gen_eos)}；"
            "停止语义以冻结 manifest 为准，请检查仓库 revision 是否漂移"
        )


def manifest_snapshot(manifest: dict, runner: TargetRunner) -> dict:
    """汇总一次实验的环境快照（写入原始数据 JSON 的 environment 段）。"""
    snap = {
        "repo_id": manifest["repo_id"],
        "revision": manifest["revision"],
        "attn_implementation": runner.model.config._attn_implementation,
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "device": torch.cuda.get_device_name(runner.device) if runner.device.type == "cuda" else "cpu",
        "dtype": str(next(runner.model.parameters()).dtype),
    }
    if runner.device.type == "cuda":
        free_b, total_b = torch.cuda.mem_get_info(runner.device)
        snap["vram_free_bytes"] = int(free_b)
        snap["vram_total_bytes"] = int(total_b)
    return snap
