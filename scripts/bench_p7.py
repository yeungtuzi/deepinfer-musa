#!/usr/bin/env python3
"""8-GPU MUSA P5 correctness + P7 throughput benchmark and step profiler."""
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
os.environ.setdefault("DEEPINFER_INDEX_ATTN_MEMORY_LIMIT", str(16 * 2**20))

P5_PROMPTS = [
    "请用一句话介绍你自己",
    "中国的首都是哪里？请简要介绍。",
    "Write a Python function to compute the nth Fibonacci number.",
    "123 + 456 等于多少？请一步步计算。",
    "Explain the difference between TCP and UDP in two sentences.",
    "请列举三种常见的排序算法并简述其时间复杂度。",
    "What is the capital of France and why is it famous?",
    "用通俗的语言解释什么是量子纠缠。",
]


def _devices() -> list[str]:
    raw = os.environ.get("MUSA_VISIBLE_DEVICES") or os.environ.get("CUDA_VISIBLE_DEVICES") or ""
    return [c for c in raw.replace(" ", ",").split(",") if c]


def _make_cold_prompt_ids(tok: Any, length: int, salt: int) -> list[int]:
    bos = getattr(tok, "bos_token_id", None)
    eos = getattr(tok, "eos_token_id", None)
    head = tok.encode(f"第{salt}轮性能测试样本，请直接阅读下文并回答问题：", add_special_tokens=False)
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


def _decode_outputs(tok: Any, outs: list[list[Any]]) -> list[dict[str, Any]]:
    records = []
    for seq in outs:
        tids = [int(x.token_id) for x in seq]
        records.append({"token_ids": tids, "text": tok.decode(tids)})
    return records


def _timed_generate(llm: Any, **kwargs: Any) -> tuple[list[Any], float]:
    import torch
    import torch.distributed as dist

    prompts = kwargs.get("prompts")
    prompt_token_ids = kwargs.get("prompt_token_ids")
    sampling_params = kwargs.get("sampling_params")
    multi_modal_data = kwargs.get("multi_modal_data")
    if isinstance(prompts, str):
        prompts = [prompts]
        multi_modal_data = [multi_modal_data]
    if sampling_params is None:
        from deepinfer.sampling_params import SamplingParams

        sampling_params = SamplingParams()

    num_requests = len(prompts) if prompts is not None else len(prompt_token_ids)
    for i in range(num_requests):
        prompt = prompts[i] if prompts is not None else None
        token_ids = None if prompt_token_ids is None else prompt_token_ids[i]
        sp = sampling_params if not isinstance(sampling_params, list) else sampling_params[i]
        mm = None if multi_modal_data is None else multi_modal_data[i]
        llm._add_request(prompt, sp, token_ids, mm)

    if dist.is_initialized():
        dist.barrier()
    torch.musa.synchronize()
    t0 = time.perf_counter()
    outs = llm._run_engine(use_tqdm=False)
    torch.musa.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if dist.is_initialized():
        dist.barrier()
    return outs, elapsed_ms


def main(dp_size: int, dp_rank: int) -> None:
    rank, world = dp_rank, dp_size
    cards = _devices()
    if len(cards) != world:
        raise RuntimeError(f"rank {rank}: {len(cards)} visible cards for world={world}")
    card = cards[rank]
    os.environ["MUSA_VISIBLE_DEVICES"] = card
    os.environ["CUDA_VISIBLE_DEVICES"] = card
    os.environ.setdefault("DEEPINFER_ENFORCE_EAGER", "1")
    os.environ.setdefault("DEEPINFER_USE_NEXTN_DECODE", "0")
    setup_common_env(model_name=MODEL_DIR, sampler_force_topk=4096, set_override_experts=True, enable_eplb=False)
    os.environ.setdefault("DEEPINFER_PREFILL_ATTEMPT_INTERVAL", "1")
    os.environ.setdefault("DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL", "1")

    import deepinfer  # noqa: E402
    from deepinfer.musa_ops import step_profiler  # noqa: E402

    step_profiler.install(enable=False, sync=True)

    import torch  # noqa: E402
    from deepinfer.entrypoints.llm import LLM  # noqa: E402
    from deepinfer.sampling_params import SamplingParams  # noqa: E402

    mode = os.environ.get("P7_BENCH_MODE", "fast_check").strip().lower()
    round_tag = os.environ.get("P7_ROUND_TAG", "round0")
    golden_path = os.path.join(REPO_ROOT, "notes", "p5_golden_3d0f34c.json")
    profile_path = os.path.join(REPO_ROOT, "notes", f"p7_profile_{round_tag}.json")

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
        max_num_batched_tokens=SEQ_LEN,
        max_model_len=SEQ_LEN,
        max_num_seqs=4,
        gpu_memory_utilization=0.90,
        lookahead_tokens=0,
    )
    t_build = time.perf_counter() - t_build
    step_profiler.PROFILER.wrap_llm(llm)
    if os.environ.get("P7_DISABLE_MM", "0") == "1":
        llm.llm_engine.multi_modal_processor = None
    tok = llm.llm_engine.tokenizer

    if rank == 0:
        free, total = torch.musa.mem_get_info()
        print(f"[P7] READY rank=0/{world} llm_init={t_build:.2f}s vram_used={(total - free) / 2**30:.2f} GiB", flush=True)

    # 1. Warmup
    _timed_generate(llm, prompts=["你好"], sampling_params=SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True))

    bs1_dpt_ms = bs1_tok_s = bs4_step_ms = bs4_tok_s = 0.0
    prefill_stats: dict[str, dict[str, float]] = {}
    golden_cmp: dict[str, Any] = {}

    if mode != "profile_only":
        # 2. BS=1 decode (16 tok + 1 tok TTFT)
        outs_b1_16, wall_b1_16_ms = _timed_generate(
            llm, prompts=[P5_PROMPTS[0]], sampling_params=SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True)
        )
        _, ttft_b1_ms = _timed_generate(
            llm, prompts=[P5_PROMPTS[0] + "。"], sampling_params=SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
        )
        bs1_dpt_ms = (wall_b1_16_ms - ttft_b1_ms) / 15.0
        bs1_tok_s = 1000.0 / bs1_dpt_ms if bs1_dpt_ms > 0 else 0.0
        b1_rec = _decode_outputs(tok, outs_b1_16)[0]
        if rank == 0:
            print(
                f"[P7] BS1 wall16={wall_b1_16_ms:.1f}ms ttft={ttft_b1_ms:.1f}ms decode={bs1_dpt_ms:.2f}ms/tok ({bs1_tok_s:.2f} tok/s) out={b1_rec['text']!r}",
                flush=True,
            )

        # 3. BS=4 decode (prompts 0..3) + prompts 4..7 (max_tokens=16 greedy for 8-prompt check)
        sp4 = [SamplingParams(temperature=0.0, max_tokens=16, ignore_eos=True) for _ in range(4)]
        outs_b4_a, wall_b4_16_ms = _timed_generate(llm, prompts=P5_PROMPTS[:4], sampling_params=sp4)
        sp4_1 = [SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True) for _ in range(4)]
        _, ttft_b4_ms = _timed_generate(llm, prompts=[p + " " for p in P5_PROMPTS[:4]], sampling_params=sp4_1)
        bs4_step_ms = (wall_b4_16_ms - ttft_b4_ms) / 15.0
        bs4_tok_s = 4000.0 / bs4_step_ms if bs4_step_ms > 0 else 0.0
        outs_b4_b, _ = _timed_generate(llm, prompts=P5_PROMPTS[4:8], sampling_params=sp4)
        recs_8 = _decode_outputs(tok, outs_b4_a + outs_b4_b)
        if rank == 0:
            print(
                f"[P7] BS4 wall16={wall_b4_16_ms:.1f}ms ttft4={ttft_b4_ms:.1f}ms step={bs4_step_ms:.2f}ms ({bs4_tok_s:.2f} tok/s)",
                flush=True,
            )

        # 4. 64-token greedy trajectory on prompt 0
        outs_64, wall_64_ms = _timed_generate(
            llm, prompts=[P5_PROMPTS[0] + "："], sampling_params=SamplingParams(temperature=0.0, max_tokens=64, ignore_eos=True)
        )
        rec_64 = _decode_outputs(tok, outs_64)[0]
        if rank == 0:
            print(f"[P7] GREEDY64 wall={wall_64_ms:.1f}ms len={len(rec_64['token_ids'])} out={rec_64['text']!r}", flush=True)

        # 5. Cold Prefill benchmark (skipped in golden_only mode)
        if mode != "golden_only":
            prefill_lengths = tuple(int(x) for x in os.environ.get("P7_PREFILL_LENS", "").split(",") if x) or (
                (1024, 4096, 8192) if mode == "profile_baseline" else (1024, 8192)
            )
            for plen in prefill_lengths:
                pids = _make_cold_prompt_ids(tok, plen, salt=plen + (1 if mode == "profile_baseline" else 2))
                _ct_print = os.environ.get("P7_CPU_TIMER", "0") == "1" and rank == 0
                if _ct_print:
                    from deepinfer.timer import cpu_timer as _ct
                    _ct.clear()
                _op_prof = os.environ.get("P7_PREFILL_OPS", "0") == "1"
                if _op_prof:
                    step_profiler.PROFILER.reset()
                    step_profiler.PROFILER.enabled = True
                _sc = os.environ.get("P7_STEP_COUNT", "0") == "1"
                _sc_cnt = [0]
                if _sc and rank == 0:
                    try:
                        print(f"[P7] CFG num_gpu_blocks={llm.llm_engine.cache_config.num_gpu_blocks}", flush=True)
                    except Exception:
                        pass
                    print(f"[P7] PRE T={plen} decode_step={int(getattr(llm.llm_engine.scheduler, 'decode_step', -1))} "
                          f"free_blocks={int(llm.llm_engine.scheduler.get_num_free_gpu_blocks())} "
                          f"unfinished={int(llm.llm_engine.scheduler.get_num_unfinished_seqs())}", flush=True)
                if _sc:
                    _eng = llm.llm_engine
                    if not hasattr(_eng, "_p7_orig_step"):
                        _eng._p7_orig_step = _eng.step
                        _eng._p7_sc_cnt = [0]
                        _eng._p7_sc_lens = []
                        _eng._p7_sc_aux = []
                        def _step_cnt(*a, **k):
                            _eng._p7_sc_cnt[0] += 1
                            try:
                                _sc = _eng.scheduler
                                _wl = _sc.waiting
                                _sched = -1
                                if len(_wl) > 0:
                                    try:
                                        _sched = int(bool(_wl[0].schedulable))
                                    except Exception:
                                        _sched = -2
                                _eng._p7_sc_aux.append((
                                    int(_sc.get_num_free_gpu_blocks()),
                                    int(_sc.get_sum_prompt_len_waiting()[1]) if isinstance(_sc.get_sum_prompt_len_waiting(), tuple) else -1,
                                    int(_sc.get_num_unfinished_seqs()),
                                    int(getattr(_sc, "decode_step", -1)),
                                    _sched,
                                ))
                            except Exception:
                                _eng._p7_sc_aux.append((-1, -1, -1, -1, -1))
                            return _eng._p7_orig_step(*a, **k)
                        _eng.step = _step_cnt
                        _orig_async = _eng._execute_model_async_step
                        def _async_wrap(sml, so, *a, **k):
                            try:
                                _eng._p7_sc_lens.append([int(m.seqlen_q) for m in sml])
                            except Exception:
                                _eng._p7_sc_lens.append([-1] * len(sml))
                            return _orig_async(sml, so, *a, **k)
                        _eng._execute_model_async_step = _async_wrap
                    _eng._p7_sc_cnt[0] = 0
                    _eng._p7_sc_lens.clear()
                    _eng._p7_sc_aux.clear()
                    _sc_cnt = _eng._p7_sc_cnt
                _, p_ms = _timed_generate(
                    llm, prompt_token_ids=[pids], sampling_params=SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
                )
                p_tok_s = plen / (p_ms / 1000.0) if p_ms > 0 else 0.0
                prefill_stats[str(plen)] = {"wall_ms": round(p_ms, 2), "tok_s": round(p_tok_s, 2)}
                if rank == 0:
                    print(f"[P7] PREFILL T={plen} wall={p_ms:.1f}ms tok_s={p_tok_s:.2f}", flush=True)
                if _ct_print:
                    _top = sorted(_ct.times.items(), key=lambda kv: -kv[1])[:14]
                    print("[P7] CT " + " ".join(f"{k}={v*1000:.1f}" for k, v in _top), flush=True)
                if _sc and rank == 0:
                    _ds = int(getattr(llm.llm_engine.scheduler, "decode_step", -1))
                    _fb = int(llm.llm_engine.scheduler.get_num_free_gpu_blocks())
                    print(f"[P7] STEPS T={plen} count={_sc_cnt[0]} decode_step={_ds} free_blocks={_fb} lens={llm.llm_engine._p7_sc_lens[:8]} aux={llm.llm_engine._p7_sc_aux[:8]}", flush=True)
                if _op_prof:
                    step_profiler.PROFILER.enabled = False
                    if rank == 0:
                        _rep = step_profiler.PROFILER.report_dict("prefill", top_k=40)
                        _ops = " ".join(f"{o['op']}={o['excl_ms']:.1f}" for o in _rep["ops"][:24])
                        print(f"[P7] OPS T={plen} steps={_rep['steps']} total={_rep['step_total_ms']:.1f} " + _ops, flush=True)

        # 6. Save/check P5 golden on rank 0
        if mode == "profile_baseline" and rank == 0:
            golden = {"prompts": P5_PROMPTS, "greedy64": rec_64, "prompts8_tok16": recs_8}
            with open(golden_path, "w", encoding="utf-8") as f:
                json.dump(golden, f, ensure_ascii=False, indent=2)
            print(f"[P7] SAVED P5 GOLDEN -> {golden_path}", flush=True)
        elif os.path.exists(golden_path) and rank == 0:
            with open(golden_path, encoding="utf-8") as f:
                ref = json.load(f)
            g_cur = rec_64["token_ids"]
            g_ref = ref["greedy64"]["token_ids"]
            g64_prefix = next((idx for idx, (a, b) in enumerate(zip(g_cur, g_ref)) if a != b), min(len(g_cur), len(g_ref)))
            g64_exact_pos = sum(a == b for a, b in zip(g_cur, g_ref))
            p8_first_match = sum(
                r["token_ids"][0] == g["token_ids"][0] for r, g in zip(recs_8, ref["prompts8_tok16"])
            )
            p8_exact = sum(r["token_ids"] == g["token_ids"] for r, g in zip(recs_8, ref["prompts8_tok16"]))
            golden_cmp = {
                "greedy64_prefix_match": g64_prefix,
                "greedy64_pos_match": g64_exact_pos,
                "greedy64_len": len(g_cur),
                "p8_first_tok_match": p8_first_match,
                "p8_exact_16tok_match": p8_exact,
            }
            print(f"[P7] GOLDEN CHECK {golden_cmp}", flush=True)
            if p8_exact < 8 or g64_prefix < 64:
                for pi, (r, g) in enumerate(zip(recs_8, ref["prompts8_tok16"])):
                    if r["token_ids"] != g["token_ids"]:
                        pm = next((k for k, (a, b) in enumerate(zip(r["token_ids"], g["token_ids"])) if a != b), 16)
                        print(f"[P7] GOLDEN DIFF prompt[{pi}] div@{pm}: cur={r['text']!r} vs ref={g['text']!r}", flush=True)

    # 7. Synchronized step breakdown (when profiling requested or profile_baseline/profile_only)
    prof_summary: dict[str, Any] = {}
    if mode in ("profile_baseline", "profile_only") or (mode != "golden_only" and os.environ.get("DEEPINFER_MUSA_PROFILE_STEP") == "1"):
        prof = step_profiler.PROFILER
        prof.reset()
        prof.sync = True
        prof.enabled = True
        if os.environ.get("P7_PROF_ONLY", "0") != "1":
            _timed_generate(
                llm, prompts=[P5_PROMPTS[0] + "！"], sampling_params=SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True)
            )
        pids_prof = _make_cold_prompt_ids(tok, int(os.environ.get("P7_PROF_LEN", "1024")), salt=9991)
        _timed_generate(
            llm, prompt_token_ids=[pids_prof], sampling_params=SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
        )
        prof.enabled = False
        if rank == 0:
            dec_rep = prof.report_dict("decode", top_k=30)
            pre_rep = prof.report_dict("prefill", top_k=30)
            ph_rep = prof.report_dict("placeholder", top_k=15)
            prof_summary = {"decode": dec_rep, "prefill": pre_rep, "placeholder": ph_rep}
            print(prof.format_table("decode", top_k=30), flush=True)
            print(prof.format_table("prefill", top_k=30), flush=True)
            if ph_rep["steps"] > 0:
                print(prof.format_table("placeholder", top_k=15), flush=True)
            with open(profile_path, "w", encoding="utf-8") as f:
                json.dump(prof_summary, f, ensure_ascii=False, indent=2)

    if rank == 0:
        summary = {
            "round": round_tag,
            "bs1_decode_ms": round(bs1_dpt_ms, 2),
            "bs1_tok_s": round(bs1_tok_s, 2),
            "bs4_step_ms": round(bs4_step_ms, 2),
            "bs4_tok_s": round(bs4_tok_s, 2),
            "prefill": prefill_stats,
            "golden": golden_cmp,
        }
        print(f"[P7_SUMMARY] {json.dumps(summary, ensure_ascii=False)}", flush=True)

    llm.close()
    print(f"[P7] RANK {rank} CLOSE OK", flush=True)


def _entry(dp_size: int, dp_rank: int) -> None:
    log_dir = os.environ.get("T13_LOG_DIR") or os.path.join(REPO_ROOT, "notes")
    run_rank(dp_rank, log_dir, lambda: main(dp_size, dp_rank))


def _run_dp(world: int) -> int:
    from multiprocessing import get_context

    os.environ.setdefault("T13_LOG_PREFIX", os.environ.get("P7_ROUND_TAG", "p7_round0"))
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
