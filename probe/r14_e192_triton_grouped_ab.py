"""Same-process interleaved A/B: fp8 tilelang vs bf16 path for prefill 1024/8192 on 4-GPU e192.

Switches DEEPINFER_MUSA_TRITON_GROUPED_FP4 between "1" and "0" per trial so both modes are measured
back-to-back under the same system state. Run on 4 cards (EP=4, pruned e192 model).
"""
import os, sys, time, statistics

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(REPO_ROOT, "examples"), os.path.join(REPO_ROOT, "scripts"), REPO_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)
MODEL = os.environ.get("DEEPINFER_HF_MODEL_DIR", "/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017-e192")
os.environ.setdefault("DEEPINFER_ENFORCE_EAGER", "0")
os.environ.setdefault("DEEPINFER_USE_NEXTN_DECODE", "0")

def main(dp_size: int, dp_rank: int) -> None:
    rank, world = dp_rank, dp_size
    cards = os.environ["MUSA_VISIBLE_DEVICES"].replace(" ", ",").split(",")
    os.environ["MUSA_VISIBLE_DEVICES"] = cards[rank]
    os.environ["CUDA_VISIBLE_DEVICES"] = cards[rank]
    os.environ.setdefault("DEEPINFER_PREFILL_ATTEMPT_INTERVAL", "1")
    os.environ.setdefault("DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL", "1")
    from bench_p7 import setup_common_env
    setup_common_env(model_name=MODEL, sampler_force_topk=4096, set_override_experts=True, enable_eplb=False)
    import torch
    from deepinfer.entrypoints.llm import LLM
    from deepinfer.sampling_params import SamplingParams
    from bench_p7 import _make_cold_prompt_ids, _timed_generate
    llm = LLM(model=MODEL, trust_remote_code=True, expert_parallel_size=world, context_parallel_size=1,
              data_parallel_size=0, engine_rank=rank, chunked_prefill=True, decode_sequence=False,
              disable_log_stats=True, max_num_batched_tokens=16384, max_model_len=16384,
              max_num_seqs=4, gpu_memory_utilization=0.90, lookahead_tokens=0)
    tok = llm.llm_engine.tokenizer
    sp1 = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
    # warm up both modes (compile / cache) on all lengths
    for mode in ("1", "0"):
        os.environ["DEEPINFER_MUSA_TRITON_GROUPED_FP4"] = mode
        for plen in (1024, 8192):
            pids = _make_cold_prompt_ids(tok, plen, salt=77)
            _timed_generate(llm, prompt_token_ids=[pids], sampling_params=sp1)
    rows = []
    for r in range(3):
        for plen in (1024, 8192):
            pids = _make_cold_prompt_ids(tok, plen, salt=1000 + r)
            for mode in ("1", "0"):
                os.environ["DEEPINFER_MUSA_TRITON_GROUPED_FP4"] = mode
                _, ms = _timed_generate(llm, prompt_token_ids=[pids], sampling_params=sp1)
                if rank == 0:
                    rows.append((r, plen, mode, ms))
                    print(f"[AB] round={r} len={plen} mode={'fp8' if mode=='1' else 'bf16'} {ms:.1f} ms", flush=True)
    if rank == 0:
        for plen in (1024, 8192):
            f = [ms for (r, l, m, ms) in rows if l == plen and m == "1"]
            b = [ms for (r, l, m, ms) in rows if l == plen and m == "0"]
            print(f"[AB_SUMMARY] len={plen} fp8={statistics.median(f):.1f} bf16={statistics.median(b):.1f} "
                  f"fp8/bf16={statistics.median(f)/statistics.median(b):.3f}", flush=True)

if __name__ == "__main__":
    cards = os.environ["MUSA_VISIBLE_DEVICES"].replace(" ", ",").split(",")
    from multiprocessing import get_context
    ctx = get_context("spawn")
    procs = [ctx.Process(target=main, args=(len(cards), i)) for i in range(len(cards))]
    [p.start() for p in procs]
    [p.join() for p in procs]
    raise SystemExit(0 if all(p.exitcode == 0 for p in procs) else 1)
