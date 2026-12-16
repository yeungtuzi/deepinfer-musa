"""Record per-step scheduler seqlen_q during 1024 prefill (fresh LLM) to see chunk sizes."""
import os, sys, time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(REPO_ROOT, "examples"), os.path.join(REPO_ROOT, "scripts"), REPO_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)
MODEL = os.environ.get("DEEPINFER_HF_MODEL_DIR", "/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017-e192")
os.environ.setdefault("DEEPINFER_ENFORCE_EAGER", "0")
os.environ.setdefault("DEEPINFER_USE_NEXTN_DECODE", "0")

def main(dp_size, dp_rank):
    cards = os.environ["MUSA_VISIBLE_DEVICES"].replace(" ", ",").split(",")
    os.environ["MUSA_VISIBLE_DEVICES"] = cards[dp_rank]
    os.environ["CUDA_VISIBLE_DEVICES"] = cards[dp_rank]
    from bench_p7 import setup_common_env, _make_cold_prompt_ids, _timed_generate
    setup_common_env(model_name=MODEL, sampler_force_topk=4096, set_override_experts=True, enable_eplb=False)
    import torch
    from deepinfer.entrypoints.llm import LLM
    from deepinfer.sampling_params import SamplingParams
    llm = LLM(model=MODEL, trust_remote_code=True, expert_parallel_size=dp_size, context_parallel_size=1,
              data_parallel_size=0, engine_rank=dp_rank, chunked_prefill=True, decode_sequence=False,
              disable_log_stats=True, max_num_batched_tokens=16384, max_model_len=16384,
              max_num_seqs=4, gpu_memory_utilization=0.90, lookahead_tokens=0)
    eng = llm.llm_engine
    sizes = []
    orig = eng._execute_model_async_step
    def _sw(sml, so, *a, **k):
        try:
            sizes.append(([int(m.seqlen_q) for m in sml], bool(getattr(so, "prompt_run", None)), bool(so.is_empty())))
        except Exception:
            sizes.append(([-1] * len(sml), None, None))
        return orig(sml, so, *a, **k)
    eng._execute_model_async_step = _sw
    tok = eng.tokenizer
    sp1 = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
    for i in range(3):
        pids = _make_cold_prompt_ids(tok, 1024, salt=9200 + i)
        sizes.clear()
        _, ms = _timed_generate(llm, prompt_token_ids=[pids], sampling_params=sp1)
        nz = [j for j, x in enumerate(sizes) if x[0]]
        print(f"[SL] i={i} rank={dp_rank} wall={ms:.1f}ms nstep={len(sizes)} nonempty_idx={nz[:5]} sizes_at_nz={[sizes[j] for j in nz[:3]]}", flush=True)

if __name__ == "__main__":
    cards = os.environ["MUSA_VISIBLE_DEVICES"].replace(" ", ",").split(",")
    from multiprocessing import get_context
    ctx = get_context("spawn")
    procs = [ctx.Process(target=main, args=(len(cards), i)) for i in range(len(cards))]
    [p.start() for p in procs]; [p.join() for p in procs]
    raise SystemExit(0 if all(p.exitcode == 0 for p in procs) else 1)
