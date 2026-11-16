# T19 target-only 初始 benchmark：Qwen3-4B @ 冻结 revision 的 prefill / decode /
# 完整请求计时协议与原始样本采集。
#
# 职责与全局位置：本文件是 B06/T19 的唯一实验编排。模型加载、前向原语与生成
# 循环全部复用 T18 的 target_runner.py（B06 批次约定：T19 以该 runner 为唯一
# 执行入口，保证与 T18 的正确性证据同配置）；本文件不定义任何采样/缓存语义，
# 只负责按 TASKS.md 验收项构造计时证据：
#
#   1. 分开 prefill / decode / 完整请求三种口径：
#      - phased（分阶段）路径：直接驱动 runner.prefill() + 固定 K 步
#        runner.decode_step()，每段用独立的 CUDA Event 窗口计时；
#      - full-request（完整请求）路径：runner.generate() 一次调用端到端计时，
#        EOS 语义生效，如实记录实际输出 token 数与停止原因；
#      - 两条路径用同一 prompt、同一 greedy 契约，token 流必须逐位一致
#        （"桥接检查"），检验输出前缀；phased 比 generate 多一次末项前向，
#        不能凭输出相等就声称两条路径计算量相等。
#   2. 固定输出预算：phased 路径精确 K=128 个 decode 步（忽略 EOS——喂给
#      decode_step 的 token 只是计时载体，EOS id 也是合法 embedding，不会
#      崩溃）；full-request 路径 max_new_tokens=128 且 EOS 生效，实际输出数
#      逐次记录。prompt 构造成"要求写 600 字以上故事"，greedy 输出在 128
#      预算内自然写不完，两条路径的输出预算因此一致。
#   3. 预热与重复：每档上下文先做 2 次 phased 预热 + 1 次完整请求预热（触发
#      cuBLAS shape 启发式、kernel 自动选择与显存分配器稳态），再测 5 次
#      phased + 5 次完整请求；全部原始样本（含 128×5 个逐步 decode 样本）
#      写入 JSON，不 trimmed、不取单次最快值。
#   4. 同步与计时器：R09（CUDA Best Practices "Measure Performance"）——
#      kernel launch 是异步的，CPU 裸计时只量到 launch 开销；本脚本全部用
#      torch.cuda.Event(enable_timing=True)（GPU 时钟，约 0.5 µs 分辨率），
#      每次重复结尾 torch.cuda.synchronize() 后才读 elapsed_time；同时用
#      wall_time_ns() 包夹 synchronize 的墙钟做交叉核对（两者差值
#      应在毫秒级，见 event_vs_wall 检查）。每步 decode 之间本来就有
#      select_next_token 的 .item() 同步点（与 T18 生成循环同构），窗口外
#      的选择/同步开销以 gap 形式单独量化，不混进 GPU 窗口。
#   5. 上下文长度 ≥2：64 / 1024 / 4096 三档。4096 档同时补上 T18 留下的
#      "4096 上下文真实显存峰值"实测（T18 只测了 ≤48 token 短上下文）。
#   6. 显存：每档记录权重驻留、KV cache 实际字节（逐层 nbytes 求和，与
#      公式对照）、每次重复的 max_memory_allocated 峰值与 free/total。
#   7. 版本与命令：manifest snapshot（torch/transformers/GPU/revision/dtype）
#      + 驱动/SM 时钟 + git commit + 完整协议参数全部写入 JSON。
#
# 正确性门槛（任一失败退出码非 0）：
#   P1 prompt 构造：三档 token 数逐档精确相等，填充不含任何特殊 token；
#   P2 位置与缓存：decode 位置 = T+k（runner 逐断已校验），结束时缓存长度
#      = T+K，KV 实际字节 = 公式值（36 层 × 2 × 8 × 128 × 2 B × N）；
#   P3 phased 确定性：5 次重复 token 流逐位相同（greedy 无随机数）；
#   P4 桥接：phased token 流 == runner.generate() 输出前缀（逐位）；
#   P5 完整请求确定性：5 次重复输出与停止原因完全一致；
#   P6 阶段和：prefill + Σdecode窗口 ≤ e2e 窗口，且 gap/e2e ≤ 25%
#      （gap 是窗口间的选择/同步间隙；远超 25% 说明计时结构有错）；
#   P7 事件 vs 墙钟：|event − wall| ≤ max(5 ms, 1% × e2e)。
#
# 复现（仓库根目录；需 T17 manifest 与权重已就位）：
#   .venv/bin/python learning/batches/b06-target-only-baseline/t19-initial-benchmark/run_t19.py
#   # 自定义协议（例：只跑两档、每档 3 次重复）：
#   .venv/bin/python .../run_t19.py --contexts 64,4096 --reps 3
#
# 输出：当天 reports/stage-02/YYYY-MM-DD-t19/t19_benchmark.json + 终端摘要。
# 退出码 0 = P1～P7 全部通过。

from __future__ import annotations

import argparse
import gc
import json
import statistics
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
# T18 的 runner/契约模块在隔壁目录：python 只把"脚本所在目录"放进 sys.path，
# 跨目录复用必须显式插入（行为：sys.path 是 import 的模块搜索路径列表）。
T18_DIR = (HERE / ".." / "t18-real-forward-cache-sampling").resolve()
sys.path.insert(0, str(T18_DIR))

import sampling_contract as sc  # noqa: E402  （T18 采样语义唯一定义点）
import target_runner as tr      # noqa: E402  （T18 加载/前向/生成入口）

MANIFEST_PATH = (HERE / ".." / "t17-model-selection" / "frozen_manifest.json").resolve()
RAW_DIR = REPO_ROOT / "reports" / "stage-02" / f"{date.today().isoformat()}-t19"

# ---- 协议常量（可用命令行覆盖，覆盖值写入 JSON 的 protocol.overrides） ----
CONTEXT_LENGTHS = (64, 1024, 4096)   # prompt token 数（精确）；4096 补 T18 留下的峰值实测
OUTPUT_BUDGET = 128                  # 固定输出预算：phased 精确步数 / full 的 max_new_tokens
WARMUP_PHASED = 2                    # 每档 phased 预热次数
REPS_PHASED = 5                      # 每档 phased 测量重复数
WARMUP_FULL = 1                      # 每档完整请求预热次数
REPS_FULL = 5                        # 每档完整请求测量重复数
SEED = 20261020                      # greedy 不消费随机数，记录仅为满足可复现约定
# 采样模式默认 greedy：确定性（P3/P5 才可能成立），且是后续推测解码对比的
# 标准 target-only 基线。2026-10-21 起支持 --sampling T,K,P 显式切换采样模式
# （温度/top-k/top-p）：每个 phased/full 重复前用 cfg.seed 重建专用
# torch.Generator，因此 P3/P5 检查的语义变为"同 seed 可重放"而非"无随机数"；
# 未传 --sampling 时走 greedy 原路径，行为与历史协议逐字节一致。
MODE = sc.MODE_GREEDY
SAMPLING_ARGS: tuple | None = None  # main() 里按 --sampling 设置 (T, K, P)

# 特殊 token 过滤下界：Qwen3 的常规词表 id < 151643（<|endoftext|>），
# 151643 起全是控制/特殊 token——填充文本里出现任何一个都会改变模板语义。
_SPECIAL_ID_FLOOR = 151643
# 用户指令：要求 600 字以上，128 token 预算内写不完 → full-request 自然顶到
# max_new_tokens 停止（实际停止原因与输出数仍逐次记录，不作假设）。
_INSTRUCTION = (
    "请写一篇不少于600字的科幻短篇，主题是“深空信号”。"
    "要求情节连续、细节丰富，不要提前结束，不要总结。"
)
_FILLER_TEXT = (
    "飞船的传感器阵列在第四十七个值班日捕获到一段重复的窄带信号，"
    "调制方式不属于任何已知档案，重复周期恰好是四百零九十六秒。"
)

CHECKS: list[dict] = []

# Linux/WSL 的 CLOCK_MONOTONIC 可受时钟校准影响；本机诊断中 perf_counter
# 与 GPU 事件相差约 6%，RAW 时钟与事件接近。使用未经频率校准的单调时钟
# 交叉计量；没有 RAW 的平台保留 perf_counter，并继续用 P7 拦截不可信计时。
WALL_CLOCK = "CLOCK_MONOTONIC_RAW" if hasattr(time, "CLOCK_MONOTONIC_RAW") else "perf_counter"


def wall_time_ns() -> int:
    """返回计时窗口的单调纳秒，不接收参数；跨两次调用相减才是持续时间。

    不与 date/time 的日历时间混算。只更换交叉检查的 CPU 时间源，不修改
    GPU 事件、同步边界或 P7 误差阈值；同一进程的窗口必须使用同一时间源。
    """
    if WALL_CLOCK == "CLOCK_MONOTONIC_RAW":
        return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)
    return time.perf_counter_ns()


def record(name: str, passed: bool, details: dict) -> bool:
    CHECKS.append({"name": name, "passed": bool(passed), "details": details})
    print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
    return passed


def stats(samples: list[float]) -> dict:
    """一组原始样本的摘要统计。全部样本保留在 JSON 里，这只是它们的索引。"""
    n = len(samples)
    return {
        "n": n,
        "p50_ms": round(statistics.median(samples), 3),
        "mean_ms": round(statistics.fmean(samples), 3),
        "std_ms": round(statistics.stdev(samples), 3) if n > 1 else 0.0,
        "min_ms": round(min(samples), 3),
        "max_ms": round(max(samples), 3),
    }


def summarize_ms(samples: list[float], counts: list[int] | None = None) -> dict:
    """延迟样本 → 摘要；给出对应 token 数时附吞吐（token/s = count / 秒）。"""
    out = stats(samples)
    if counts is not None:
        rates = [c / (ms / 1000.0) for c, ms in zip(counts, samples)]
        out["token_s_p50"] = round(statistics.median(rates), 2)
        out["token_s_mean"] = round(statistics.fmean(rates), 2)
    return out


def gpu_snapshot() -> dict:
    """驱动侧状态快照（WSL 下 nvidia-smi 可用）：时钟/温度用于解释抖动。"""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version,clocks.sm,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        driver, sm_mhz, temp_c, power_w = [x.strip() for x in out.split(",")]
        return {"driver_version": driver, "sm_clock_mhz": int(sm_mhz),
                "temperature_c": int(temp_c), "power_w": float(power_w)}
    except Exception as exc:  # nvidia-smi 缺失不让实验失败，只少一份背景信息
        return {"error": repr(exc)}


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                              capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return None


def kv_cache_bytes(cache) -> tuple[int, int]:
    """返回 (实际字节, 公式字节)。逐层累加 K/V 张量的 nbytes（真实存储占用），
    与 Qwen3-4B 的解析公式对照：36 层 × 2(K,V) × 8(kv_heads) × 128(head_dim)
    × 2 B(bf16) × N(token) = 144 KiB/token（T16 公式的逐位复核）。"""
    actual = 0
    n_layers = 0
    for layer in cache.layers:  # 5.20.1：DynamicCache.layers[i] 是 DynamicLayer
        if layer.keys is not None:
            actual += layer.keys.nbytes + layer.values.nbytes
            n_layers += 1
    seq_len = cache.get_seq_length()
    formula = n_layers * 2 * 8 * 128 * 2 * seq_len
    return actual, formula


def build_prompt_ids(runner: tr.TargetRunner, target_len: int) -> tuple[torch.Tensor, dict]:
    """构造精确 target_len 个 token 的聊天 prompt：模板 + 用户内容内嵌填充。

    做法：先用 apply_chat_template 编码指令（得到模板骨架），找到最后一个
    <|im_end|>(151645)——它是用户回合的结束符——把填充 token 恰好插在它前面。
    这样填充只进入用户内容，assistant 头部（含空 <think></think> 块）原样
    保留在末尾，生成起点与自然聊天完全一致。
    """
    base = runner.apply_chat_template(_INSTRUCTION)  # [1, T0]，Long，本设备
    ids = base[0].tolist()
    im_end_id = runner.manifest["tokenizer"]["control_token_ids"]["<|im_end|>"]
    # rindex：从右往左找第一个 <|im_end|>（模板里用户回合的结束符）。
    last = len(ids) - 1 - ids[::-1].index(im_end_id)
    filler = runner.tokenizer(_FILLER_TEXT, add_special_tokens=False).input_ids
    # 排除特殊 token 后循环平铺，截到精确需要的数量。
    filler = [i for i in filler if i < _SPECIAL_ID_FLOOR]
    if not filler:
        raise RuntimeError("填充文本分词后为空，无法构造目标长度")
    need = target_len - len(ids)
    if need < 0:
        raise RuntimeError(f"模板骨架 {len(ids)} token 已超过目标长度 {target_len}，请加长目标或缩短指令")
    padded = (filler * (need // len(filler) + 1))[:need]
    ids = ids[:last] + padded + ids[last:]
    assert len(ids) == target_len, f"拼接后 {len(ids)} != 目标 {target_len}"
    info = {
        "template_tokens": last,
        "filler_tokens": need,
        "filler_has_special": any(i >= _SPECIAL_ID_FLOOR for i in padded),
        "prompt_ids_head20": ids[:20],
    }
    return torch.tensor([ids], dtype=torch.long, device=runner.device), info


def phased_pass(runner: tr.TargetRunner, ids: torch.Tensor, cfg: sc.SamplingConfig,
                k_steps: int) -> dict:
    """一次分阶段计时：prefill 窗口 + K 个 decode 窗口 + e2e 窗口。

    窗口内容（R09 的 event 语义：record 把时间戳打进当前流，GPU 时钟计量）：
      - prefill 窗口 = runner.prefill 全部 GPU 工作（含 [1,T,V] logits 上转）；
      - decode 窗口 k = runner.decode_step 的一次调用（含 1 token 的 H2D 与
        该步全部 kernel）；窗口之间是 select_next_token（argmax + .item()
        同步点，与 T18 生成循环同构）——这部分以 gap 单独量化，不进窗口；
      - e2e 窗口 = prefill + K 步 + 全部间隙，与墙钟交叉核对。
    忽略 EOS 是有意的固定预算设计：喂给 decode_step 的 token 只是计时载体。
    """
    dev = runner.device
    ev = lambda: torch.cuda.Event(enable_timing=True)  # noqa: E731

    torch.cuda.synchronize(dev)                      # 清空在途工作，窗口从零开始
    torch.cuda.reset_peak_memory_stats(dev)          # 峰值只统计本次重复
    # 每次重复重建同 seed 生成器：各重复的随机流从同一起点重放（P3/P5 的
    # "同 seed 可重放"语义）；greedy 时 make_generator 返回 None，零开销。
    step_generator = sc.make_generator(cfg, dev)
    e2e0, e2e1 = ev(), ev()
    p0, p1 = ev(), ev()
    wall0 = wall_time_ns()                           # 未校准的单调墙钟，先同步再起表
    e2e0.record()

    p0.record()
    logits_full, cache, _ = runner.prefill(ids)
    p1.record()
    raw = logits_full[0, -1]                         # [V] fp32，最后一个位置的 logits
    prompt_len = ids.shape[1]

    step_pairs: list[tuple] = []
    tokens: list[int] = []
    positions: list[int] = []
    for k in range(k_steps):
        # 先变换再选择（与 runner.generate 相同顺序）。greedy 的变换是恒等
        # passthrough；sampling 下漏掉这一步会从"未经温度/截断的原始分布"
        # 抽签——首版采样接线正是这样被 P4 桥接检查当场抓到的。
        scores = sc.apply_sampling_transforms(raw, cfg)
        token, _ = sc.select_next_token(scores, cfg, step_generator)
        s0, s1 = ev(), ev()
        s0.record()
        raw, pos = runner.decode_step(cache, token)
        s1.record()
        step_pairs.append((s0, s1))
        tokens.append(token)
        positions.append(pos)
    e2e1.record()
    torch.cuda.synchronize(dev)                      # 全部落账后才能读 elapsed_time
    wall_ms = (wall_time_ns() - wall0) / 1e6

    prefill_ms = p0.elapsed_time(p1)
    step_ms = [a.elapsed_time(b) for a, b in step_pairs]
    e2e_ms = e2e0.elapsed_time(e2e1)
    peak_bytes = int(torch.cuda.max_memory_allocated(dev))
    kv_actual, kv_formula = kv_cache_bytes(cache)
    cache_len = cache.get_seq_length()
    del logits_full, raw, cache                      # 显式释放：fp32 全位置 logits 在
    gc.collect()                                     # 4096 档约 2.5 GB，不能拖进下一次重复
    return {
        "prefill_ms": prefill_ms,
        "decode_step_ms": step_ms,
        "decode_total_ms": sum(step_ms),
        "e2e_ms": e2e_ms,
        "gap_ms": e2e_ms - prefill_ms - sum(step_ms),  # 选择/同步/launch 间隙
        "wall_ms": wall_ms,
        "peak_mem_bytes": peak_bytes,
        "kv_cache_bytes": kv_actual,
        "kv_formula_bytes": kv_formula,
        "cache_len_end": cache_len,
        "positions_ok": positions == list(range(prompt_len, prompt_len + k_steps)),
        "tokens": tokens,
    }


def full_request_pass(runner: tr.TargetRunner, ids: torch.Tensor, cfg: sc.SamplingConfig) -> dict:
    """一次完整请求计时：runner.generate() 端到端（EOS 语义生效）。"""
    dev = runner.device
    ev = lambda: torch.cuda.Event(enable_timing=True)  # noqa: E731
    torch.cuda.synchronize(dev)
    # generate() 内部会再 reset 一次峰值并把结果写进 result.peak_memory_bytes。
    e0, e1 = ev(), ev()
    wall0 = wall_time_ns()
    e0.record()
    result = runner.generate(ids, cfg)
    e1.record()
    torch.cuda.synchronize(dev)
    wall_ms = (wall_time_ns() - wall0) / 1e6
    e2e_ms = e0.elapsed_time(e1)
    n_out = result.new_token_count
    return {
        "e2e_ms": e2e_ms,
        "wall_ms": wall_ms,
        "output_tokens": n_out,
        "stop_reason": result.stop_reason,
        "token_s": n_out / (e2e_ms / 1000.0),        # 完整请求吞吐：实际输出数 / 端到端
        "peak_mem_bytes": result.peak_memory_bytes,
        "output_ids": result.output_ids,
        "decoded_text": runner.tokenizer.decode(result.output_ids, skip_special_tokens=True),
    }


def free_bytes(dev: torch.device) -> int:
    return int(torch.cuda.mem_get_info(dev)[0])


def run_config(runner: tr.TargetRunner, ctx_len: int, k_steps: int, reps: int,
               warmup_phased: int, warmup_full: int, reps_full: int, seed: int = SEED) -> tuple[dict, bool]:
    """一档上下文的完整流程：构造 prompt → 预热 → phased 重复 → 完整请求重复。"""
    dev = runner.device
    ok = True
    print(f"\n=== 上下文 {ctx_len} token ===")

    cfg = sc.sampling_config_from_manifest(
        runner.manifest, mode=MODE, max_new_tokens=k_steps, seed=seed,
        **({"temperature": SAMPLING_ARGS[0], "top_k": SAMPLING_ARGS[1],
            "top_p": SAMPLING_ARGS[2]} if SAMPLING_ARGS else {}),
    )
    ids, pinfo = build_prompt_ids(runner, ctx_len)
    ok &= record(f"P1 prompt[{ctx_len}]", ids.shape[1] == ctx_len and not pinfo["filler_has_special"], pinfo)

    # ---- 预热：不计时。首遇 shape 会触发 cuBLAS 启发式与分配器扩容，
    # 不预热的首个样本会混入一次性成本，污染 p50（R22：预热后才算数）。
    for _ in range(warmup_phased):
        phased_pass(runner, ids, cfg, k_steps)
    for _ in range(warmup_full):
        runner.generate(ids, cfg)

    # ---- phased 测量重复 ----
    phased_reps = []
    for r in range(reps):
        rep = phased_pass(runner, ids, cfg, k_steps)
        phased_reps.append(rep)
        print(f"  phased #{r}: prefill {rep['prefill_ms']:.1f} ms | "
              f"decode {rep['decode_total_ms']:.1f} ms ({k_steps} 步, "
              f"p50 {statistics.median(rep['decode_step_ms']):.2f} ms/步) | "
              f"e2e {rep['e2e_ms']:.1f} ms | peak {rep['peak_mem_bytes']/2**30:.3f} GiB")
    torch.cuda.empty_cache()

    # ---- 完整请求测量重复 ----
    full_reps = []
    for r in range(reps_full):
        rep = full_request_pass(runner, ids, cfg)
        full_reps.append(rep)
        print(f"  full   #{r}: e2e {rep['e2e_ms']:.1f} ms (wall {rep['wall_ms']:.1f} ms) | "
              f"输出 {rep['output_tokens']} token ({rep['stop_reason']}) | "
              f"{rep['token_s']:.1f} tok/s")
    free_b, total_b = torch.cuda.mem_get_info(dev)

    # ---- 本档正确性检查 ----
    last = phased_reps[-1]
    ok &= record(f"P2 位置/缓存/KV[{ctx_len}]", all(
        r["positions_ok"] and r["cache_len_end"] == ctx_len + k_steps
        and r["kv_cache_bytes"] == r["kv_formula_bytes"] for r in phased_reps
    ), {"cache_len_end": last["cache_len_end"], "kv_actual": last["kv_cache_bytes"],
        "kv_formula": last["kv_formula_bytes"]})

    streams_identical = all(r["tokens"] == phased_reps[0]["tokens"] for r in phased_reps)
    ok &= record(f"P3 phased 确定性[{ctx_len}]", streams_identical,
                 {"reps": reps, "first8_tokens": phased_reps[0]["tokens"][:8]})

    # 桥接：完整请求（EOS 生效）输出是 phased 流的前缀 → 两条路径逐位同流。
    gen_out = full_reps[0]["output_ids"]
    m = min(len(gen_out), k_steps)
    ok &= record(f"P4 桥接[{ctx_len}]", phased_reps[0]["tokens"][:m] == gen_out[:m],
                 {"full_output_tokens": len(gen_out), "compared_prefix": m})

    full_identical = all(
        r["output_ids"] == full_reps[0]["output_ids"] and r["stop_reason"] == full_reps[0]["stop_reason"]
        for r in full_reps
    )
    ok &= record(f"P5 完整请求确定性[{ctx_len}]", full_identical,
                 {"reps": reps_full, "stop_reason": full_reps[0]["stop_reason"],
                  "output_tokens": full_reps[0]["output_tokens"]})

    gap_ok = all(0.0 <= r["gap_ms"] <= 0.25 * r["e2e_ms"] for r in phased_reps)
    ok &= record(f"P6 阶段和[{ctx_len}]", gap_ok,
                 {"gap_ms_p50": round(statistics.median([r["gap_ms"] for r in phased_reps]), 3),
                  "gap_share_p50": round(statistics.median([r["gap_ms"] / r["e2e_ms"] for r in phased_reps]), 5)})

    wall_ok = all(abs(r["e2e_ms"] - r["wall_ms"]) <= max(5.0, 0.01 * r["e2e_ms"])
                  for r in phased_reps + full_reps)
    ok &= record(f"P7 事件vs墙钟[{ctx_len}]", wall_ok, {
        "phased_max_diff_ms": round(max(abs(r["e2e_ms"] - r["wall_ms"]) for r in phased_reps), 3),
        "full_max_diff_ms": round(max(abs(r["e2e_ms"] - r["wall_ms"]) for r in full_reps), 3),
    })

    # ---- 汇总统计（原始样本原样保留在上层 JSON） ----
    all_steps = [ms for r in phased_reps for ms in r["decode_step_ms"]]
    summary = {
        "prefill": summarize_ms([r["prefill_ms"] for r in phased_reps],
                                counts=[ctx_len] * reps),
        "decode_step": stats(all_steps),
        "decode_gpu_total": summarize_ms([r["decode_total_ms"] for r in phased_reps],
                                         counts=[k_steps] * reps),
        "decode_loop_incl_gap": summarize_ms([r["e2e_ms"] - r["prefill_ms"] for r in phased_reps],
                                             counts=[k_steps] * reps),
        "e2e_phased": summarize_ms([r["e2e_ms"] for r in phased_reps],
                                   counts=[k_steps] * reps),
        "full_request": summarize_ms([r["e2e_ms"] for r in full_reps],
                                     counts=[r["output_tokens"] for r in full_reps]),
        "peak_mem_bytes_phased_p50": int(statistics.median([r["peak_mem_bytes"] for r in phased_reps])),
        "peak_mem_bytes_full_p50": int(statistics.median([r["peak_mem_bytes"] for r in full_reps])),
    }
    config_out = {
        "prompt_tokens": ctx_len,
        "output_budget_tokens": k_steps,
        "seed": cfg.seed,
        "phased_decode_calls": k_steps,
        "full_decode_calls": [max(0, r["output_tokens"] - 1) for r in full_reps],
        "rate_units": {"prefill": "input token/s", "e2e_phased": "output token/s", "full_request": "output token/s"},
        "prompt_construction": pinfo,
        "phased_reps": phased_reps,
        "full_request_reps": full_reps,
        "summary": summary,
        "vram_free_bytes_end": free_b,
        "vram_total_bytes_end": int(total_b),
        "kv_cache_bytes_end": last["kv_cache_bytes"],
    }
    return config_out, ok


def estimate_required_bytes(manifest: dict, max_ctx: int, budget: int) -> int:
    """加载前容量护栏，单位全部为 byte；不是实测峰值或显存可行的证明。

    权重文件字节 + 同时存在的模型精度/float32 全位置分数 + 最大缓存
    + 1 GiB 临时空间。长上下文改变分数大小，不能对所有输入套 4096 的常数。
    """
    c = manifest["config"]
    element_bytes = {"bfloat16": 2, "float16": 2, "float32": 4}[c["dtype"]]
    logits = max_ctx * c["vocab_size"] * (element_bytes + 4)
    cache = 2 * c["num_hidden_layers"] * c["num_key_value_heads"] * (max_ctx + budget) * c["head_dim"] * element_bytes
    return c["weight_bytes"] + logits + cache + 2**30


def main() -> int:
    parser = argparse.ArgumentParser(description="T19 target-only 初始 benchmark")
    parser.add_argument("--contexts", default=",".join(map(str, CONTEXT_LENGTHS)))
    parser.add_argument("--budget", type=int, default=OUTPUT_BUDGET, help="固定输出预算（token 数）")
    parser.add_argument("--warmup", type=int, default=WARMUP_PHASED)
    parser.add_argument("--warmup-full", type=int, default=WARMUP_FULL)
    parser.add_argument("--reps", type=int, default=REPS_PHASED)
    parser.add_argument("--reps-full", type=int, default=REPS_FULL)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--sampling", default=None, metavar="T,K,P",
                        help="采样模式：温度,top_k,top_p（如 0.6,20,0.95）；缺省 greedy")
    parser.add_argument("--output", default=str(RAW_DIR / "t19_benchmark.json"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    # --sampling 解析放在全局：run_config/phased_pass 按 MODE/SAMPLING_ARGS 分派；
    # 三个数都必须合法（契约校验在 SamplingConfig 构造时还会再拦一道）。
    global MODE, SAMPLING_ARGS
    if args.sampling is not None:
        parts = args.sampling.split(",")
        if len(parts) != 3:
            parser.error("--sampling 必须为 温度,top_k,top_p 三个数，如 0.6,20,0.95")
        try:
            SAMPLING_ARGS = (float(parts[0]), int(parts[1]), float(parts[2]))
        except ValueError:
            parser.error("--sampling 的温度/top_p 必须是数，top_k 必须是整数")
        MODE = sc.MODE_SAMPLING

    if args.device != "cuda":
        print("T19 benchmark 只支持 cuda：target 是 bf16 的 4B 模型，CPU 口径不属于本任务", file=sys.stderr)
        return 2
    try:
        contexts = [int(x) for x in args.contexts.split(",")]
    except ValueError:
        parser.error("--contexts 必须为逗号分隔的整数")
    if len(set(contexts)) < 2 or len(set(contexts)) != len(contexts) or min(contexts) < 1:
        parser.error("--contexts 必须至少两档不同的正整数")
    if min(args.budget, args.reps, args.reps_full) < 1 or min(args.warmup, args.warmup_full) < 0:
        parser.error("budget/reps/reps-full 必须 >=1，warmup/warmup-full 必须 >=0")
    if not 0 <= args.seed < 2**64:
        parser.error("seed 必须在 [0,2**64)")
    out_path = Path(args.output)
    if out_path.exists() and not args.overwrite:
        parser.error(f"输出已存在：{out_path}；请选择新 --output，或明确 --overwrite")
    CHECKS.clear()

    dev = torch.device(args.device)

    # 先读同一冻结清单，全部用 byte 求和，再换 GiB 展示，避免十进制 GB 混用。
    max_ctx = max(contexts)
    manifest = sc.load_frozen_manifest(MANIFEST_PATH)
    rough_need = estimate_required_bytes(manifest, max_ctx, args.budget) / 2**30
    free_b, total_b = torch.cuda.mem_get_info(dev)
    if rough_need * 2**30 > free_b:
        print(f"显存不足：粗估需要 {rough_need:.2f} GiB，当前 free {free_b/2**30:.3f} GiB", file=sys.stderr)
        return 2

    print(f"加载模型（revision 冻结，见 T17 manifest）…… {time.strftime('%H:%M:%S')}")
    runner = tr.TargetRunner.from_manifest(MANIFEST_PATH, device=args.device)
    torch.cuda.synchronize(dev)

    weights_resident = int(torch.cuda.memory_allocated(dev))
    after_load = gpu_snapshot()
    print(f"权重驻留 {weights_resident/2**30:.3f} GiB | {after_load}")
    if max(contexts) + args.budget > runner.model.config.max_position_embeddings:
        runner.release()
        parser.error("contexts + budget 超过模型 max_position_embeddings")

    all_ok = True
    configs: dict[str, dict] = {}
    t_start = time.perf_counter()
    for ctx_len in contexts:
        cfg_out, ok = run_config(runner, ctx_len, args.budget, args.reps,
                                 args.warmup, args.warmup_full, args.reps_full, seed=args.seed)
        configs[f"ctx{ctx_len}"] = cfg_out
        all_ok &= ok
        gc.collect()
        torch.cuda.empty_cache()  # 档位之间归还分配器缓存，下一档从干净的 free 起步

    elapsed_s = time.perf_counter() - t_start
    snap_end = gpu_snapshot()

    result = {
        "task": "T19",
        "date": date.today().isoformat(),
        "git_commit": git_commit(),
        "environment": {
            **tr.manifest_snapshot(runner.manifest, runner),
            "after_load_gpu": after_load,
            "at_end_gpu": snap_end,
            "weights_resident_bytes": weights_resident,
            "estimated_required_bytes_before_load": int(rough_need * 2**30),
            "vram_free_bytes_start": int(free_b),
            "vram_total_bytes": int(total_b),
        },
        "protocol": {
            "mode": MODE,
            "sampling_args": {"temperature": SAMPLING_ARGS[0], "top_k": SAMPLING_ARGS[1],
                              "top_p": SAMPLING_ARGS[2]} if SAMPLING_ARGS else None,
            "determinism_note": ("greedy：无随机数" if SAMPLING_ARGS is None
                                 else "sampling：每次重复前按 seed 重建 Generator，P3/P5 检查=同 seed 重放"),
            "seed": args.seed,
            "context_lengths_tokens": contexts,
            "output_budget_tokens": args.budget,
            "warmup": {"phased": args.warmup, "full_request": args.warmup_full},
            "reps": {"phased": args.reps, "full_request": args.reps_full},
            "timer": f"torch.cuda.Event(enable_timing=True)（GPU 时钟）+ torch.cuda.synchronize + {WALL_CLOCK} 墙钟交叉核对",
            "wall_clock": WALL_CLOCK,
            "phased_eos": "忽略（固定步数预算；token 仅作计时载体）",
            "full_request_eos": "生效（manifest 双停止符），实际输出数逐次记录",
            "windows": "prefill 窗口=runner.prefill；decode 窗口=单次 runner.decode_step；窗口之间的 select_next_token/.item() 同步以 gap 量化",
            "command": " ".join(sys.argv),
        },
        "checks": CHECKS,
        "all_passed": all_ok,
        "wall_time_s": round(elapsed_s, 1),
        "configs": configs,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(f"\n原始样本已写入 {out_path}")

    # ---- 终端摘要 ----
    print(f"\n=== 摘要（p50 [min,max]，phased {args.reps} 次 / full {args.reps_full} 次）===")
    for name, cfg_out in configs.items():
        s = cfg_out["summary"]
        print(f"{name}: prefill {s['prefill']['p50_ms']:.1f} ms "
              f"({s['prefill']['token_s_p50']:.0f} tok/s) | "
              f"decode {s['decode_step']['p50_ms']:.2f} ms/步 → "
              f"{1000.0 / s['decode_step']['p50_ms']:.1f} tok/s | "
              f"full {s['full_request']['p50_ms']:.1f} ms / "
              f"{s['full_request']['token_s_p50']:.1f} tok/s | "
              f"peak {s['peak_mem_bytes_phased_p50']/2**30:.3f} GiB")
    print(f"\n{'ALL PASSED' if all_ok else 'FAILED'}（用时 {elapsed_s:.0f} s）")
    runner.release()
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
