# T18 采样契约模块（sampling contract）。
#
# 职责与全局位置：本文件是 B06/T18 的采样语义唯一定义点。target_runner.py 的
# 生成循环每一步都调用这里的 transform / select / stop 函数；run_t18.py 用
# 合成 logits 对本模块做单元级验证（含与安装版 transformers 5.20.1 内置
# warper 的逐元素对照）。T17 冻结的 frozen_manifest.json 是本模块全部默认值
# 的唯一来源；本模块不读网络、不加载模型，可在 CPU 上独立测试。
#
# 契约内容（与安装版 transformers/generation/utils.py 的 _get_logits_processor
# 和 _sample 逐条对齐，版本 5.20.1）：
#   1. 采样模式下的变换顺序固定为：temperature（除法）→ top-k（掩码）→
#      top-p（掩码），全部作用在 float32 的原始 logits 上；HF 在 5.20.1 的
#      warper 组装顺序同样是 Temperature → TopK → TopP（utils.py 组装段），
#      顺序不可交换，因为 top-p 的累计概率是在 top-k 掩码后的分布上算的；
#   2. greedy 是独立语义：mode="greedy" 时不做任何变换（temperature/top-k/
#      top-p 即使写在配置里也不生效），直接对原始 logits 取 argmax；这与 HF
#      一致（do_sample=False 时 warper 根本不会被加进 processor 列表）；
#   3. 停止条件有两个且都要显式写出：EOS（任一 id 命中 generation_config 的
#      eos_token_id 列表即停，Qwen3-4B 是 [151645, 151643] 两个）和输出上限
#      max_new_tokens（生成满即停，两个条件谁先到谁触发）。
#
# 语法说明（初学者向）：本文件用 dataclass（数据类）—— 用装饰器
# @dataclass(frozen=True) 声明的类，Python 会自动生成 __init__，把构造参数
# 逐个存成同名属性；frozen=True 表示属性不可再赋值（防止生成中途被改配置）。
# tuple[int, ...] 是"元素为 int 的不定长元组"的类型标注。
#
# 复现：本模块无副作用，import 后直接调用即可；单元验证见 run_t18.py 的
# check_transform / check_eos 部分。

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch

NEG_INF = float("-inf")

# 采样模式名。用常量而不是裸字符串，防止调用方拼写错误被静默接受。
MODE_GREEDY = "greedy"
MODE_SAMPLING = "sampling"
_VALID_MODES = (MODE_GREEDY, MODE_SAMPLING)


class SamplingConfigError(ValueError):
    """采样配置不合法时抛出；消息必须包含字段名与非法值，便于定位。"""


@dataclass(frozen=True)
class SamplingConfig:
    """一次生成任务的完整采样契约。

    字段分三组：
      - mode：greedy（确定性 argmax）或 sampling（温度+截断+多项式采样）；
      - temperature/top_k/top_p：仅 sampling 模式生效（greedy 下被忽略，
        这是契约而不是疏忽）；None 表示必须由调用方或 manifest 提供；
      - eos_token_ids/max_new_tokens/seed：停止与可复现性，两种模式都必须
        显式给出（eos 由 manifest 冻结，上限由调用方决定，不允许隐式默认）。
    """

    mode: str
    max_new_tokens: int
    eos_token_ids: tuple[int, ...]
    temperature: float | None = None
    top_k: int | None = None
    top_p: float | None = None
    min_tokens_to_keep: int = 1
    seed: int | None = None


def load_frozen_manifest(manifest_path: str | Path) -> dict:
    """读取 T17 冻结 manifest 并做最低限度的结构校验。

    输入：manifest 文件路径。输出：manifest 字典。
    失败（文件缺失/revision 不是 40 位十六进制）立即抛错，错误消息带路径与
    字段名——这是"错误配置可定位"的第一道闸，发生在任何网络/模型加载之前。
    """
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"frozen manifest 不存在: {path}")
    with path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)
    revision = manifest.get("revision", "")
    # 40 位十六进制是 HF commit hash 的固定形态；分支/tag/缩写 sha 一律拒绝。
    if not (isinstance(revision, str) and len(revision) == 40 and all(c in "0123456789abcdef" for c in revision)):
        raise SamplingConfigError(
            f"manifest[{path}] 字段 revision 必须是 40 位十六进制 commit hash，"
            f"当前值 {revision!r}；禁止 main/latest 等浮动引用（T17 冻结规则）"
        )
    return manifest


def sampling_config_from_manifest(
    manifest: dict,
    *,
    mode: str,
    max_new_tokens: int,
    seed: int | None = None,
    temperature: float | None = None,
    top_k: int | None = None,
    top_p: float | None = None,
) -> SamplingConfig:
    """从冻结 manifest 构造 SamplingConfig。

    契约要点：
      - eos_token_ids 只取 manifest.generation_config.eos_token_id（T17 已记录
        Qwen3-4B 是 [151645, 151643] 双停止符），不读 tokenizer.eos_token——
        两者不一致时（本模型正是如此：tokenizer eos 只有 151645）以
        generation_config 为停止语义权威；
      - temperature/top_k/top_p 默认继承 manifest 的冻结值（thinking 推荐值
        0.6/20/0.95），但调用方可以显式覆盖；继承是显式传参的结果，而不是
        隐式读 do_sample——本函数根本不看 do_sample 字段，采样与否由 mode
        这个一等参数决定，这正是 R07 教训（默认值有契约地位，必须显式化）；
      - greedy 模式仍然要求 eos 与 max_new_tokens：停止语义与采样语义独立。
    """
    gen_cfg = manifest.get("generation_config", {})
    raw_eos = gen_cfg.get("eos_token_id")
    if isinstance(raw_eos, int):
        eos_ids: tuple[int, ...] = (raw_eos,)
    elif isinstance(raw_eos, list) and raw_eos:
        eos_ids = tuple(raw_eos)
    else:
        raise SamplingConfigError(
            f"manifest.generation_config.eos_token_id 缺失或为空（当前值 {raw_eos!r}），"
            "停止语义必须有非空 id 列表"
        )
    cfg = SamplingConfig(
        mode=mode,
        max_new_tokens=max_new_tokens,
        eos_token_ids=eos_ids,
        temperature=temperature if temperature is not None else _as_float(gen_cfg.get("temperature"), "temperature"),
        top_k=top_k if top_k is not None else _as_int(gen_cfg.get("top_k"), "top_k"),
        top_p=top_p if top_p is not None else _as_float(gen_cfg.get("top_p"), "top_p"),
        seed=seed,
    )
    validate_sampling_config(cfg, max_position_embeddings=manifest.get("config", {}).get("max_position_embeddings"))
    return cfg


def _as_float(value, name: str) -> float:
    if value is None:
        raise SamplingConfigError(f"manifest 缺少字段 generation_config.{name}，采样契约不允许隐式默认")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SamplingConfigError(f"generation_config.{name} 必须为数值，当前 {value!r}")
    return float(value)


def _as_int(value, name: str) -> int:
    if value is None:
        raise SamplingConfigError(f"manifest 缺少字段 generation_config.{name}，采样契约不允许隐式默认")
    if type(value) is not int:
        raise SamplingConfigError(f"generation_config.{name} 必须为整数，当前 {value!r}；禁止截断小数")
    return value


def validate_sampling_config(cfg: SamplingConfig, max_position_embeddings: int | None = None) -> None:
    """校验采样契约的每个字段；错误消息一律带 字段名+当前值+合法范围。

    max_position_embeddings 来自模型 config，用于在生成开始前就把
    "prompt 长度 + 输出上限超过模型位置编码范围"这类必然失败拦下来。
    """
    if cfg.mode not in _VALID_MODES:
        raise SamplingConfigError(
            f"字段 mode 必须是 {'/'.join(_VALID_MODES)} 之一，当前值 {cfg.mode!r}"
        )
    if type(cfg.max_new_tokens) is not int or cfg.max_new_tokens < 1:
        raise SamplingConfigError(
            f"字段 max_new_tokens 必须是 >=1 的整数，当前值 {cfg.max_new_tokens!r}"
        )
    if not cfg.eos_token_ids or not all(type(e) is int and e >= 0 for e in cfg.eos_token_ids):
        raise SamplingConfigError(
            f"字段 eos_token_ids 必须是非空非负整数列表，当前值 {cfg.eos_token_ids!r}"
        )
    if cfg.seed is not None and (type(cfg.seed) is not int or not 0 <= cfg.seed < 2**64):
        raise SamplingConfigError(f"字段 seed 必须是 [0,2**64) 整数，当前值 {cfg.seed!r}")
    if cfg.mode == MODE_SAMPLING:
        # temperature 必须是严格正的 float：0 会让 softmax 全部质量压到 argmax，
        # 负数没有定义；想要确定性输出请直接用 greedy 模式，而不是 temperature=0。
        if cfg.temperature is None or not (type(cfg.temperature) in (int, float) and math.isfinite(cfg.temperature) and cfg.temperature > 0):
            extra = "；若想要确定性输出请改用 mode='greedy'" if cfg.temperature == 0 else ""
            raise SamplingConfigError(
                f"字段 temperature 必须是 >0 的 float，当前值 {cfg.temperature!r}{extra}"
            )
        if type(cfg.top_k) is not int or cfg.top_k < 1:
            raise SamplingConfigError(
                f"字段 top_k 必须是 >=1 的整数，当前值 {cfg.top_k!r}（0 表示截断全部 token，无意义）"
            )
        if type(cfg.top_p) not in (int, float) or not (0.0 < cfg.top_p <= 1.0):
            raise SamplingConfigError(
                f"字段 top_p 必须在 (0, 1] 区间，当前值 {cfg.top_p!r}"
            )
        if type(cfg.min_tokens_to_keep) is not int or cfg.min_tokens_to_keep < 1:
            raise SamplingConfigError(
                f"字段 min_tokens_to_keep 必须是 >=1 的整数，当前值 {cfg.min_tokens_to_keep!r}"
            )
    if max_position_embeddings is not None and cfg.max_new_tokens > max_position_embeddings:
        raise SamplingConfigError(
            f"字段 max_new_tokens={cfg.max_new_tokens} 超过模型 max_position_embeddings="
            f"{max_position_embeddings}，必然触发位置编码越界，请调小输出上限"
        )


def make_generator(cfg: SamplingConfig, device: torch.device) -> torch.Generator | None:
    """按契约构造随机数生成器；greedy 或未给 seed 时返回 None。

    torch.Generator 是 PyTorch 的随机数流对象：传入 multinomial 后，采样
    使用局部随机数流，减少与全局随机状态相互干扰。重放还依赖相同输入、
    实现、设备与随机调用顺序；相同 seed 不保证跨框架序列逐位一致。
    """
    if cfg.mode != MODE_SAMPLING or cfg.seed is None:
        return None
    gen = torch.Generator(device=device)
    gen.manual_seed(cfg.seed)
    return gen


def apply_sampling_transforms(
    logits: torch.Tensor,
    cfg: SamplingConfig,
    return_stages: bool = False,
) -> torch.Tensor | list[tuple[str, torch.Tensor]]:
    """对单步 logits 施加采样变换；顺序固定 temperature → top-k → top-p。

    参数：
      logits: [batch, vocab] 或 [vocab] 的 float32 张量，是模型本步的原始
        输出（未 softmax）。必须在调用前已转 float32——bf16 下做 top-p 的
        累计概率会把截断边界算糊，HF 在 5.20.1 也是先 .to(float32) 再进
        processor 列表。
      return_stages: True 时返回 [(阶段名, 张量), ...]，供验收实验展示每一步
        的掩码变化；False 时只返回最终 scores。

    greedy 分支：直接原样返回。temperature/top_k/top_p 在 greedy 下是死配置，
    这是有意为之（与 HF do_sample=False 行为一致），不是遗漏。
    """
    if cfg.mode == MODE_GREEDY:
        return ([("greedy_passthrough", logits)] if return_stages else logits)

    scores = logits
    stages: list[tuple[str, torch.Tensor]] = [("raw_logits", scores)]
    if return_stages:
        stages = [("raw_logits", scores.clone())]

    # ---- 阶段 1：temperature。logits 除以 T：T<1 拉大间隔（更尖），T>1 压平
    # （更随机）。作用在 log 域等价于对概率做幂变换，且保持 argmax 不变。
    if cfg.temperature != 1.0:
        scores = scores / cfg.temperature
        stages.append(("after_temperature", scores.clone()))

    # ---- 阶段 2：top-k。只保留分值最高的 k 个 token，其余写成 -inf（softmax
    # 后概率严格为 0）。k 超过词表时等价于不截断。
    k = min(max(cfg.top_k, cfg.min_tokens_to_keep), scores.size(-1))
    if k < scores.size(-1):
        # torch.topk 不排序邻近元素时也保证第 k 大的值；scores < 第 k 大的值
        # 的位置全部掩掉——恰好并列第 k 名的 token 保留（与 HF 一致）。
        kth_value = torch.topk(scores, k, dim=-1).values[..., -1, None]
        scores = scores.masked_fill(scores < kth_value, NEG_INF)
        stages.append(("after_top_k", scores.clone()))

    # ---- 阶段 3：top-p。在 top-k 已掩码的分布上，按升序做 softmax 再累加，
    # 砍掉"累计概率尚未达到 1-p 之间"的尾部，使剩余集合的总概率 >= p。
    # 注意：这里的 softmax 只看未被掩码的 token（-inf → 概率 0），所以
    # top-p 的边界受 top-k 结果影响——顺序不可交换。
    if cfg.top_p < 1.0:
        sorted_scores, sorted_indices = torch.sort(scores, descending=False)
        cumulative_probs = sorted_scores.softmax(dim=-1).cumsum(dim=-1)
        sorted_indices_to_remove = cumulative_probs <= (1.0 - cfg.top_p)
        # 至少保留 min_tokens_to_keep 个 token（写在排序末尾 = 分值最高的那几个）。
        sorted_indices_to_remove[..., -cfg.min_tokens_to_keep :] = False
        # scatter 把"升序位置上的布尔值"搬回"原始 token 位置"：
        # indices_to_remove[b, token_id] = sorted_indices_to_remove[b, 该 token 的升序位置]。
        indices_to_remove = sorted_indices_to_remove.scatter(
            -1, sorted_indices, sorted_indices_to_remove
        )
        scores = scores.masked_fill(indices_to_remove, NEG_INF)
        stages.append(("after_top_p", scores.clone()))

    return stages if return_stages else scores


def select_next_token(
    scores: torch.Tensor, cfg: SamplingConfig, generator: torch.Generator | None = None
) -> tuple[int, torch.Tensor]:
    """从传入的 scores 中选出下一个 token。

    本函数不调用 apply_sampling_transforms；调用方须先处理温度与候选截断。
    TargetRunner.generate 在选择前调用本变换；原始 logits 另留作模型对照。

    返回 (token_id, 概率分布)。greedy：argmax；sampling：softmax 后按多项式
    分布抽一个（torch.multinomial 是"按概率放回抽 1 个球"的离散采样）。
    torch.argmax 并列时取更小的 id——这是 torch 的确定性行为，写入契约。
    """
    if cfg.mode == MODE_GREEDY:
        token = int(torch.argmax(scores, dim=-1).item())
        return token, torch.softmax(scores, dim=-1)
    probs = torch.softmax(scores, dim=-1)
    token = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
    return token, probs


def hit_any_eos(token_id: int, eos_token_ids: tuple[int, ...]) -> bool:
    """停止判据：本 token 命中 eos 列表中的任意一个 id 即停。

    HF 5.20.1 的 EosTokenCriteria 用 torch.isin(last_token, eos_list) 实现
    同一语义；Qwen3-4B 的列表有两个 id（<|im_end|> 与 <|endoftext|>），
    任何一个出现都要停——只比较单个 eos id 是真实模型上的常见错误。
    """
    return token_id in eos_token_ids


def describe_config(cfg: SamplingConfig) -> dict:
    """把契约转成 JSON 可写的摘要（写入原始数据文件用）。"""
    return {
        "mode": cfg.mode,
        "temperature": cfg.temperature,
        "top_k": cfg.top_k,
        "top_p": cfg.top_p,
        "eos_token_ids": list(cfg.eos_token_ids),
        "max_new_tokens": cfg.max_new_tokens,
        "min_tokens_to_keep": cfg.min_tokens_to_keep,
        "seed": cfg.seed,
    }
