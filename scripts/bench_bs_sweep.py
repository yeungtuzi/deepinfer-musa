#!/usr/bin/env python3
"""8-GPU aggregate batch-size sweep benchmark (DP=8, EP=8, CP=1)."""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(REPO_ROOT, "examples"), os.path.join(REPO_ROOT, "scripts"), REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _config import setup_common_env  # noqa: E402
from t13_entry_io import run_rank  # noqa: E402

MODEL_DIR = os.environ.get("DEEPINFER_HF_MODEL_DIR", "/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017")
SEQ_LEN = int(os.environ.get("P7_SEQ_LEN", "16384"))
INPUT_LEN = int(os.environ.get("SWEEP_INPUT_LEN", "1024"))
DECODE_STEPS = int(os.environ.get("SWEEP_DECODE_STEPS", "32"))
MAX_BATCHED_TOKENS = int(os.environ.get("SWEEP_MAX_BATCHED_TOKENS", "16384"))
GPU_MEM_UTIL = float(os.environ.get("SWEEP_GPU_UTIL", "0.80"))
PROMPT_MODE = os.environ.get("SWEEP_PROMPT_MODE", "realistic").strip().lower()
OUT_JSON = os.environ.get("SWEEP_OUT_JSON", "").strip()
_NEXTN_CFG = int(os.environ.get("DEEPINFER_USE_NEXTN_DECODE", "0"))
STEADY_START_TOK = int(os.environ.get("SWEEP_STEADY_START", "8" if _NEXTN_CFG > 0 else "4"))
STEADY_END_TOK = int(os.environ.get("SWEEP_STEADY_END", "64" if _NEXTN_CFG > 0 else "36"))
DECODE_MAX_TOKENS = int(os.environ.get("SWEEP_DECODE_MAX_TOKENS", "72" if _NEXTN_CFG > 0 else "38"))
_LAST_STEADY_STATS: dict[str, float | int] = {}

_REALISTIC_TOPICS = (
    ("distributed consensus", "Compare Raft leader election and Multi-Paxos pipelining under asymmetric network partitions, focusing on tail latency."),
    ("cache coherence", "Explain how false sharing degrades multi-core scaling and show two structural techniques to isolate hot atomic counters."),
    ("数值线性代数", "请说明共轭梯度法在病态对称正定矩阵下的收敛速度问题，并比较不完全 Cholesky 预处理与对角缩放的适用条件。"),
    ("Python concurrency", "Write a concise Python asyncio bounded worker-pool class supporting clean cancellation, backpressure, and per-task timeout tracking."),
    ("B-tree storage", "Analyze write amplification in B+Trees versus LSM-Trees for mixed point-lookup and range-scan workloads on NVMe SSDs."),
    ("编译优化", "请结合寄存器压力与指令级并行，分析循环展开和软件流水在 GPU SIMT 内核中的利弊权衡。"),
    ("probability theory", "Derive the expected number of trials until k consecutive heads appear with coin probability p, and verify for k=2, p=0.5."),
    ("operating systems", "Describe how Linux io_uring eliminates syscall overhead with shared ring buffers and when SQPOLL helps or hurts CPU efficiency."),
    ("系统设计", "设计一个支持千万级并发连接的心跳检测与过期清理组件，比较时间轮与最小堆在内存与 CPU 开销上的差异。"),
    ("graph algorithms", "Explain Tarjan's strongly connected components algorithm, why low-link updates require active-stack checks, and prove its O(V+E) bound."),
    ("cryptography", "Contrast AES-GCM and ChaCha20-Poly1305 in terms of nonce-reuse failure modes, hardware instruction support, and constant-time safety."),
    ("体系结构", "分析现代处理器分支预测器（如 TAGE）的历史长度折叠机制，并讨论高误预测率对乱序执行重排序缓冲区的冲击。"),
)
_REALISTIC_FACTS = (
    "Observation {sid}.{idx}: Memory bandwidth utilization on stream #{h1} reached {v1}.{v2}% with {v3} active warps per multiprocessor.",
    "记录 {sid}.{idx}：在第 {h1} 号分片节点上，事务提交延迟呈长尾分布，第 99 百分位约为 {v1}.{v2} 毫秒，队列深度 {v3}。",
    "Measurement {sid}.{idx}: TCP congestion window stabilized at {v3} segments while packet pacing jitter remained under {v2} microseconds.",
    "样本 {sid}.{idx}：编译器对标量归纳变量 {h1} 执行强度削减后，共享内存 Bank 冲突次数由 {v1} 次下降至 {v2} 次。",
    "Telemetry {sid}.{idx}: NVMe submission queue #{h1} completed {v1}{v2} IOPS at queue depth {v3} using 4 KiB direct unbuffered transfers.",
    "实验 {sid}.{idx}：采用分块粒度 {v3} 进行矩阵面板分解时，二级缓存命中率稳定在 {v1}.{v2}%，无明显预取抖动。",
)


def _make_realistic_prompt_ids(tok: Any, length: int, salt: int) -> list[int]:
    bos = getattr(tok, "bos_token_id", None)
    eos = getattr(tok, "eos_token_id", None)
    topic, question = _REALISTIC_TOPICS[salt % len(_REALISTIC_TOPICS)]
    q_ids = [
        t
        for t in tok.encode(
            f"\nTask #{salt} [{topic}]: {question}\nDetailed answer:\n",
            add_special_tokens=False,
        )
        if t != eos and t != bos
    ]
    prefix = ([bos] if bos is not None else [])
    ctx_budget = max(0, length - len(prefix) - len(q_ids))
    ctx_ids: list[int] = []
    idx = 0
    while len(ctx_ids) < ctx_budget:
        tmpl = _REALISTIC_FACTS[(salt + idx * 5) % len(_REALISTIC_FACTS)]
        h1 = (salt * 131 + idx * 17 + 7) % 97 + 1
        v1 = (salt * 29 + idx * 11 + 13) % 89 + 10
        v2 = (salt * 53 + idx * 23 + 3) % 90 + 10
        v3 = (salt * 71 + idx * 31 + 19) % 256 + 4
        line = tmpl.format(sid=salt, idx=idx, h1=h1, v1=v1, v2=v2, v3=v3) + "\n"
        ctx_ids.extend(t for t in tok.encode(line, add_special_tokens=False) if t != eos and t != bos)
        idx += 1
    combined = prefix + ctx_ids[:ctx_budget] + q_ids
    return combined[:length]

os.environ.setdefault("DEEPINFER_INDEX_ATTN_MEMORY_LIMIT", str(16 * 2**20))


def _devices() -> list[str]:
    raw = os.environ.get("MUSA_VISIBLE_DEVICES") or os.environ.get("CUDA_VISIBLE_DEVICES") or ""
    return [c for c in raw.replace(" ", ",").split(",") if c]


def _make_cold_prompt_ids(tok: Any, length: int, salt: int) -> list[int]:
    bos = getattr(tok, "bos_token_id", None)
    eos = getattr(tok, "eos_token_id", None)
    head = tok.encode(
        f"样本#{salt}#批次性能压测前缀去重校验：请直接阅读下文并继续回答问题，编号{salt * 7919 % 100003}：",
        add_special_tokens=False,
    )
    body_text = (
        "人工智能与高性能计算正在推动科学发现与工程系统的快速演进。"
        "在分布式推理架构中，计算与通信的重叠、量化格式的精确反量化、以及显存访问带宽的充分利用，"
        "共同决定了大语言模型在首字延迟与解码吞吐上的最终表现。"
    )
    body = [t for t in tok.encode(body_text, add_special_tokens=False) if t != eos and t != bos]
    ids = ([bos] if bos is not None else []) + [t for t in head if t != eos]
    while len(ids) < length:
        ids.extend(body)
    return ids[:length]


def _run_batch(llm: Any, prompt_token_ids: list[list[int]], max_tokens: int) -> tuple[float, int]:
    import torch
    import torch.distributed as dist
    from deepinfer.sampling_params import SamplingParams

    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True)
    for pids in prompt_token_ids:
        llm._add_request(None, sp, pids, None)

    if dist.is_initialized():
        dist.barrier()
    torch.musa.synchronize()
    t0 = time.perf_counter()

    steps = 0
    local_emitted = 0
    while True:
        unfinished = llm.llm_engine.has_unfinished_requests()
        step_outputs = llm.llm_engine.step() if unfinished else llm.llm_engine.flush_inflight_reqs()
        steps += 1
        local_emitted += len(step_outputs)
        if not unfinished:
            break

    torch.musa.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if dist.is_initialized():
        dist.barrier()

    expected = len(prompt_token_ids) * max_tokens
    if local_emitted != expected:
        raise RuntimeError(f"emitted token mismatch: got {local_emitted}, expected {expected}")
    return elapsed_ms, steps


def _run_decode_steady(
    llm: Any,
    prompt_token_ids: list[list[int]],
    *,
    is_driver: bool,
) -> dict[str, Any]:
    from collections import defaultdict
    import torch
    import torch.distributed as dist
    from deepinfer._C.engine import RequestOutput  # pyright: ignore[reportMissingModuleSource]
    from deepinfer.sampling_params import SamplingParams

    sp = SamplingParams(temperature=0.0, max_tokens=DECODE_MAX_TOKENS, ignore_eos=True)
    for pids in prompt_token_ids:
        llm._add_request(None, sp, pids, None)

    if dist.is_initialized():
        dist.barrier()
    torch.musa.synchronize()
    t0 = time.perf_counter()

    steps = 0
    local_emitted = 0
    req_emitted: dict[str, int] = defaultdict(int)
    started = False
    stopped = False
    t_dec0 = 0.0
    t_dec1 = 0.0
    dec_step0 = 0
    dec_step1 = 0
    tok0 = 0
    tok1 = 0
    local_n = len(prompt_token_ids)

    while True:
        unfinished = llm.llm_engine.has_unfinished_requests()
        step_outputs = llm.llm_engine.step() if unfinished else llm.llm_engine.flush_inflight_reqs()
        steps += 1
        local_emitted += len(step_outputs)
        if is_driver:
            for raw_out in step_outputs:
                out = RequestOutput.clone(raw_out)
                req_emitted[out.request_id] += 1
            if (
                not started
                and len(req_emitted) == local_n
                and len(llm.llm_engine.scheduler.waiting) == 0
                and min(req_emitted.values()) >= STEADY_START_TOK
            ):
                t_dec0 = time.perf_counter()
                dec_step0 = steps
                tok0 = min(req_emitted.values())
                emitted_total0 = sum(req_emitted.values())
                started = True
            elif started and not stopped and max(req_emitted.values()) >= STEADY_END_TOK:
                t_dec1 = time.perf_counter()
                dec_step1 = steps
                tok1 = max(req_emitted.values())
                emitted_total1 = sum(req_emitted.values())
                stopped = True
        if not unfinished:
            break

    torch.musa.synchronize()
    full_ms = (time.perf_counter() - t0) * 1000.0
    if dist.is_initialized():
        dist.barrier()

    expected = local_n * DECODE_MAX_TOKENS
    if local_emitted != expected:
        raise RuntimeError(f"decode emitted mismatch: got {local_emitted}, expected {expected}")

    steady_steps = (dec_step1 - dec_step0) if (started and stopped) else 0
    steady_ms = ((t_dec1 - t_dec0) * 1000.0) if (started and stopped) else 0.0
    steady_emitted_total = (emitted_total1 - emitted_total0) if (started and stopped) else 0
    avg_toks_per_req = (steady_emitted_total / local_n) if (started and stopped and local_n > 0) else 0.0
    steady_toks = round(avg_toks_per_req, 2) if avg_toks_per_req > 0 else 0
    _LAST_STEADY_STATS["local_n"] = local_n
    _LAST_STEADY_STATS["steady_emitted_total"] = steady_emitted_total
    _LAST_STEADY_STATS["avg_toks_per_req"] = avg_toks_per_req
    _LAST_STEADY_STATS["span_toks"] = (tok1 - tok0) if (started and stopped) else 0
    return {
        "full_ms": full_ms,
        "full_steps": steps,
        "steady_steps": steady_steps,
        "steady_ms": steady_ms,
        "steady_toks": steady_toks,
    }


def main(dp_size: int, dp_rank: int) -> None:
    rank, world = dp_rank, dp_size
    cards = _devices()
    if len(cards) != world:
        raise RuntimeError(f"rank {rank}: {len(cards)} visible cards for world={world}")
    card = cards[rank]
    os.environ["MUSA_VISIBLE_DEVICES"] = card
    os.environ["CUDA_VISIBLE_DEVICES"] = card
    os.environ.setdefault("DEEPINFER_ENFORCE_EAGER", "0")
    os.environ.setdefault("DEEPINFER_USE_NEXTN_DECODE", "0")
    if PROMPT_MODE == "realistic":
        globals()["_make_cold_prompt_ids"] = _make_realistic_prompt_ids
    setup_common_env(model_name=MODEL_DIR, sampler_force_topk=4096, set_override_experts=True, enable_eplb=False)
    os.environ.setdefault("DEEPINFER_PREFILL_ATTEMPT_INTERVAL", "1")
    os.environ.setdefault("DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL", "1")

    import torch  # noqa: E402
    from deepinfer.entrypoints.llm import LLM  # noqa: E402

    t_build = time.perf_counter()
    llm = LLM(
        model=MODEL_DIR,
        trust_remote_code=True,
        expert_parallel_size=world,
        context_parallel_size=1,
        data_parallel_size=0,
        engine_rank=rank,
        chunked_prefill=True,
        decode_sequence=False,
        disable_log_stats=True,
        max_num_batched_tokens=MAX_BATCHED_TOKENS,
        max_model_len=SEQ_LEN,
        max_num_seqs=32,
        gpu_memory_utilization=GPU_MEM_UTIL,
        lookahead_tokens=0,
    )
    t_build = time.perf_counter() - t_build
    tok = llm.llm_engine.tokenizer

    if rank == 0:
        free, total = torch.musa.mem_get_info()
        print(
            f"[SWEEP] READY world={world} llm_init={t_build:.2f}s vram_used={(total - free) / 2**30:.2f} GiB "
            f"input_len={INPUT_LEN} decode_steps={DECODE_STEPS}",
            flush=True,
        )

    # Warmup small (BS_total=8) and multi-expert/TC (BS_total=64) to compile Triton & warm pools
    if rank == 0:
        print("[SWEEP_DBG] warmup1 start (bs_total=8, len=128)", flush=True)
    _run_batch(llm, [_make_cold_prompt_ids(tok, 128, 10000 + rank * 10 + i) for i in range(1)], max_tokens=2)
    if rank == 0:
        print("[SWEEP_DBG] warmup2 start (bs_total=64, len=1024)", flush=True)
    _run_batch(llm, [_make_cold_prompt_ids(tok, INPUT_LEN, 20000 + rank * 100 + i) for i in range(8)], max_tokens=2)
    if rank == 0:
        print("[SWEEP_DBG] warmup done", flush=True)

    results: list[dict[str, Any]] = []
    salt_base = 100000
    bs_list = [int(x) for x in os.environ.get("SWEEP_BS_LIST", "1,8,16,32,64,128,192,256").split(",") if x.strip()]

    for bs_total in bs_list:
        if bs_total == 1:
            local_bs = 1 if rank == 0 else 0
        else:
            assert bs_total % world == 0, f"bs_total={bs_total} not divisible by world={world}"
            local_bs = bs_total // world

        salt_base += 10000
        pids_p = [
            _make_cold_prompt_ids(tok, INPUT_LEN, salt_base + rank * 100 + i)
            for i in range(local_bs)
        ]
        pids_d = [
            _make_cold_prompt_ids(tok, INPUT_LEN, salt_base + 5000 + rank * 100 + i)
            for i in range(local_bs)
        ]

        if rank == 0:
            print(f"[SWEEP_DBG] bs_total={bs_total} before_prefill", flush=True)
        prefill_ms, prefill_steps = _run_batch(llm, pids_p, max_tokens=1)
        if rank == 0:
            print(f"[SWEEP_DBG] bs_total={bs_total} after_prefill ({prefill_ms:.1f}ms) before_decode", flush=True)
        dec = _run_decode_steady(llm, pids_d, is_driver=(rank == 0))

        prefill_tokens = bs_total * INPUT_LEN
        prefill_agg_tok_s = prefill_tokens / (prefill_ms / 1000.0) if prefill_ms > 0 else 0.0
        steady_steps = dec["steady_steps"]
        steady_ms = dec["steady_ms"]
        avg_toks_per_req = float(_LAST_STEADY_STATS.get("avg_toks_per_req", 0.0)) or float(dec["steady_toks"])
        steady_emitted_total = int(_LAST_STEADY_STATS.get("steady_emitted_total", 0))
        tpot_ms = (steady_ms / avg_toks_per_req) if (avg_toks_per_req > 0 and steady_ms > 0) else 0.0
        step_ms = (steady_ms / steady_steps) if (steady_steps > 0 and steady_ms > 0) else 0.0
        mean_accept_len = (avg_toks_per_req / steady_steps) if steady_steps > 0 else 0.0
        per_req_tok_s = (1000.0 / tpot_ms) if tpot_ms > 0 else 0.0
        decode_agg_tok_s = (bs_total * 1000.0 / tpot_ms) if tpot_ms > 0 else 0.0

        row = {
            "bs_total": bs_total,
            "dp_local_bs": bs_total if bs_total == 1 else bs_total // world,
            "input_len": INPUT_LEN,
            "prompt_mode": PROMPT_MODE,
            "decode_window_tokens": dec["steady_toks"],
            "steady_emitted_total": steady_emitted_total,
            "avg_toks_per_req": round(avg_toks_per_req, 3),
            "steady_steps": steady_steps,
            "step_ms": round(step_ms, 2),
            "mean_accept_len": round(mean_accept_len, 3),
            "prefill_tokens_total": prefill_tokens,
            "prefill_ms": round(prefill_ms, 2),
            "prefill_steps": prefill_steps,
            "prefill_agg_tok_s": round(prefill_agg_tok_s, 2),
            "full_ms": round(dec["full_ms"], 2),
            "full_steps": dec["full_steps"],
            "steady_decode_ms": round(steady_ms, 2),
            "tpot_ms": round(tpot_ms, 2),
            "per_req_tok_s": round(per_req_tok_s, 2),
            "decode_agg_tok_s": round(decode_agg_tok_s, 2),
        }
        results.append(row)
        if rank == 0:
            print(
                f"[SWEEP] bs_total={bs_total:3d} (local={local_bs:2d}) | "
                f"Prefill({INPUT_LEN}): {prefill_ms:7.1f}ms ({prefill_steps} steps) -> {prefill_agg_tok_s:9.2f} tok/s | "
                f"Decode({steady_steps} steps, step={step_ms:6.2f}ms, avg_tok={avg_toks_per_req:5.2f}, accept={mean_accept_len:4.2f}): "
                f"{steady_ms:7.1f}ms, TPOT={tpot_ms:6.2f}ms/tok ({per_req_tok_s:5.2f} tok/s/req) -> {decode_agg_tok_s:8.2f} tok/s",
                flush=True,
            )

    # Extra single-request 8192 prefill readout
    if rank == 0:
        print("[SWEEP_DBG] before extra_8k", flush=True)
    pids_8k = [_make_cold_prompt_ids(tok, 8192, 990001)] if rank == 0 else []
    p8k_ms, p8k_steps = _run_batch(llm, pids_8k, max_tokens=1)
    p8k_tok_s = 8192.0 / (p8k_ms / 1000.0) if p8k_ms > 0 else 0.0
    extra_8k = {
        "bs_total": 1,
        "input_len": 8192,
        "prefill_ms": round(p8k_ms, 2),
        "prefill_steps": p8k_steps,
        "prefill_agg_tok_s": round(p8k_tok_s, 2),
    }
    if rank == 0:
        print(
            f"[SWEEP] EXTRA bs_total=1 input_len=8192: {p8k_ms:.1f}ms ({p8k_steps} steps) -> {p8k_tok_s:.2f} tok/s",
            flush=True,
        )
        out_path = OUT_JSON if OUT_JSON else os.path.join(REPO_ROOT, "notes", "bench_bs_sweep.json")
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "world": world,
                    "input_len": INPUT_LEN,
                    "prompt_mode": PROMPT_MODE,
                    "nextn": int(os.environ.get("DEEPINFER_USE_NEXTN_DECODE", "0")),
                    "mtp_varlen": int(os.environ.get("DEEPINFER_ENABLE_MTP_VARLEN", "0")),
                    "dflash_max_local_seqs": int(os.environ.get("DEEPINFER_MUSA_DFLASH_MAX_LOCAL_SEQS", "0")),
                    "max_batched_tokens": MAX_BATCHED_TOKENS,
                    "gpu_util": GPU_MEM_UTIL,
                    "rows": results,
                    "extra_bs1_8k": extra_8k,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        print(f"[SWEEP] SAVED -> {out_path}", flush=True)

    llm.close()
    print(f"[SWEEP] RANK {rank} CLOSE OK", flush=True)


def _entry(dp_size: int, dp_rank: int) -> None:
    log_dir = os.environ.get("T13_LOG_DIR") or os.path.join(REPO_ROOT, "notes")
    run_rank(dp_rank, log_dir, lambda: main(dp_size, dp_rank))


def _run_dp(world: int) -> int:
    from multiprocessing import get_context

    os.environ.setdefault("T13_LOG_PREFIX", "bs_sweep")
    os.environ.setdefault("T13_FAULTHANDLER_SEC", "0")
    ctx = get_context("spawn")
    log_dir = os.environ.get("T13_LOG_DIR") or os.path.join(REPO_ROOT, "notes")
    os.makedirs(log_dir, exist_ok=True)
    prefix = os.environ["T13_LOG_PREFIX"]
    for rank in range(world):
        lp = os.path.join(log_dir, f"{prefix}_rank{rank}.log")
        if os.path.exists(lp):
            os.remove(lp)
    cards = _devices()
    procs = []
    for rank in range(world):
        p = ctx.Process(target=_entry, args=(world, rank))
        p.start()
        procs.append(p)
        print(f"[T13D] RANKMAP rank={rank} pid={p.pid} card={cards[rank] if rank < len(cards) else '?'}", flush=True)
    for rank, p in enumerate(procs):
        p.join()
        print(f"[T13D] RANKEXIT rank={rank} pid={p.pid} exitcode={p.exitcode}", flush=True)
    return 1 if any(p.exitcode != 0 for p in procs) else 0


if __name__ == "__main__":
    raise SystemExit(_run_dp(len(_devices())))
