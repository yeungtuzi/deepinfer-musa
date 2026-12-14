"""T13 entry: EP8 eager bring-up and one real generation on MUSA.

Launched by `scripts/run_ep8_eager.sh` through the upstream launcher
(`examples/_launch.py: launch_dp -> run_dp`), which spawns one process per data-parallel engine
rank.  Each engine rank is the driver worker of its own single-card world, so rank `i` selects
card `i`; this happens *before* `import deepinfer` because the MUSA bridge and the weight
residency bind the current device at import / plan time.

STAGE=1 stops after the weights are loaded (build -> materialize -> engram_preallocate ->
load_hf_checkpoint), STAGE=2 additionally runs one greedy request and prints latency.
"""
from __future__ import annotations

import os
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(REPO_ROOT, "examples"), REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from t13_entry_io import run_rank  # noqa: E402  (same directory; no deepinfer import)

from _config import setup_common_env  # noqa: E402  (env only, never imports deepinfer)

MODEL_DIR = os.environ.get("DEEPINFER_HF_MODEL_DIR", "/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017")

STAGE = int(os.environ.get("STAGE", "2"))
PROMPT = os.environ.get("PROMPT", "请用一句话介绍你自己")
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "16"))
EP, CP = 8, 1
# T13N: entry width. The upstream indexer asserts ``candidate_topk_blocks <= ceil(p_sum_w / block)``
# (refs 8b16149 index_attn.py:213; local :247) with 2048 blocks x 8 = 16384 from the model config.
# Source layers call ``fp8_fp4_mqa_logits(..., max_seqlen_k=self.max_kv_len)`` where
# ``max_kv_len = runtime_max_model_len // kv_compress_ratio`` and compress_ratios[20]=1, so
# max_model_len >= 16384 satisfies the assert regardless of compute_chunk_size.
# DEEPINFER_INDEX_ATTN_MEMORY_LIMIT=16 MiB gives compute_chunk_size=512 (p_sum ~ 16 MiB).
SEQ_LEN = int(os.environ.get("T13_SEQ_LEN", "16384"))
os.environ.setdefault("DEEPINFER_INDEX_ATTN_MEMORY_LIMIT", str(16 * 2**20))


def _devices() -> list[str]:
    raw = os.environ.get("MUSA_VISIBLE_DEVICES") or os.environ.get("CUDA_VISIBLE_DEVICES") or ""
    cards = [c for c in raw.replace(" ", ",").split(",") if c]
    return cards


def main(dp_size: int, dp_rank: int) -> None:
    rank, world = dp_rank, dp_size
    cards = _devices()
    if len(cards) != world:
        raise RuntimeError(f"rank {rank}: {len(cards)} visible cards for world size {world}")
    card = cards[rank]
    # One card per rank, renumbered locally; set before any accelerator initialisation.
    os.environ["MUSA_VISIBLE_DEVICES"] = card
    os.environ["CUDA_VISIBLE_DEVICES"] = card
    os.environ.setdefault("DEEPINFER_ENFORCE_EAGER", "1")
    os.environ.setdefault("DEEPINFER_USE_NEXTN_DECODE", "0")  # eager, no speculation for the first run (must precede setup_common_env)

    setup_common_env(model_name=MODEL_DIR, sampler_force_topk=4096, set_override_experts=True, enable_eplb=False)
    # Offline two-call entry (max_num_seqs=1): default 70 burns ~55 empty placeholder decode steps
    # (~240s) before the second llm.generate(max_tokens=1) can prefill (scheduler.hpp:308-311),
    # tripping the 420s gate cap and inflating TTFT.
    os.environ.setdefault("DEEPINFER_PREFILL_ATTEMPT_INTERVAL", "1")

    t_import = time.perf_counter()
    import torch  # noqa: E402

    from deepinfer.entrypoints.llm import LLM  # noqa: E402

    if os.environ.get("DEEPINFER_MUSA_ALIGN_NAN") == "1":
        from deepinfer.musa_ops.align_hooks import install_on_model_runner  # noqa: E402

        install_on_model_runner(rank)

    t_import = time.perf_counter() - t_import

    t_build = time.perf_counter()
    llm = LLM(
        model=MODEL_DIR,
        trust_remote_code=True,
        expert_parallel_size=EP,
        context_parallel_size=CP,
        data_parallel_size=0,  # derived: max(1, ep // cp) == 8
        engine_rank=rank,
        chunked_prefill=True,
        decode_sequence=False,
        disable_log_stats=True,
        max_num_batched_tokens=SEQ_LEN,
        max_model_len=SEQ_LEN,
        max_num_seqs=1,
        gpu_memory_utilization=0.90,
        lookahead_tokens=0,
    )
    t_build = time.perf_counter() - t_build
    free, total = torch.musa.mem_get_info()
    rss = int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30
    vram = (total - free) / 2**30
    print(
        f"[T13] RANK {rank}/{world} card={card} MODEL READY stage=1 import={t_import:.2f}s llm_init={t_build:.2f}s "
        f"vram_used={vram:.2f} GiB rss={rss:.2f} GiB cuda_alloc={torch.musa.memory_allocated() / 2**30:.2f} GiB",
        flush=True,
    )

    if STAGE >= 2:
        from deepinfer.sampling_params import SamplingParams  # noqa: E402

        params = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS, ignore_eos=True)
        t0 = time.perf_counter()
        outs = llm.generate(prompts=[PROMPT], sampling_params=params, use_tqdm=False)
        wall = time.perf_counter() - t0
        seq = outs[0] if outs else []
        text = llm.llm_engine.tokenizer.decode([x.token_id for x in seq])
        n_tok = len(seq)
        # Prefill-only wall clock for the same prompt = time to first token (driver-side, gross).
        t1 = time.perf_counter()
        llm.generate(prompts=[PROMPT], sampling_params=SamplingParams(temperature=0.0, max_tokens=1), use_tqdm=False)
        ttft = (time.perf_counter() - t1) * 1000
        print(
            f"[T13] RANK {rank} GEN OK prompt={PROMPT!r} tokens={n_tok} wall={wall * 1000:.1f} ms "
            f"first_token_latency={ttft:.1f} ms decode_ms_per_token={((wall * 1000 - ttft) / max(1, n_tok - 1)):.2f} "
            f"OUTPUT={text!r}",
            flush=True,
        )
    llm.close()
    print(f"[T13] RANK {rank} CLOSE OK", flush=True)


def _entry(dp_size: int, dp_rank: int) -> None:
    """Rank body. Log/vitals/faulthandler plumbing lives in `t13_entry_io.run_rank`."""
    log_dir = os.environ.get("T13_LOG_DIR") or os.path.join(REPO_ROOT, "notes")
    run_rank(dp_rank, log_dir, lambda: main(dp_size, dp_rank))


def _run_dp(world: int) -> int:
    """Same shape as `examples/_launch.py: run_dp` (spawn, non-daemon, join), plus per-rank records.

    `run_dp` drops a child's stdout/stderr on failure and only reports exit codes; T13 needs each
    rank's exit code next to its card, so the PID <-> rank <-> card mapping is written before the
    first join and every exit code (including negative ones for a killed rank) is reported.
    """
    from multiprocessing import get_context

    ctx = get_context("spawn")
    log_dir = os.environ.get("T13_LOG_DIR") or os.path.join(REPO_ROOT, "notes")
    os.makedirs(log_dir, exist_ok=True)
    cards = _devices()
    procs = []
    for rank in range(world):
        p = ctx.Process(target=_entry, args=(world, rank))
        p.start()
        procs.append(p)
        # Card is what the child will bind (`main`: cards[rank]); PID is the parent's only handle
        # on a rank that dies before it can write its own log header.
        print(f"[T13D] RANKMAP rank={rank} pid={p.pid} card={cards[rank] if rank < len(cards) else '?'}", flush=True)
    for rank, p in enumerate(procs):
        p.join()
        print(f"[T13D] RANKEXIT rank={rank} pid={p.pid} exitcode={p.exitcode}", flush=True)
    failed = [(i, p.exitcode) for i, p in enumerate(procs) if p.exitcode != 0]
    if failed:
        print(f"[T13] FAILED ranks {failed}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_dp(int(_devices().__len__())))
