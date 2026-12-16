"""Per-step wall times inside the measured 1024 prefill (to identify fast/slow state structure)."""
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
    from bench_p7 import setup_common_env, _make_cold_prompt_ids
    setup_common_env(model_name=MODEL, sampler_force_topk=4096, set_override_experts=True, enable_eplb=False)
    import torch
    from deepinfer.entrypoints.llm import LLM
    from deepinfer.sampling_params import SamplingParams
    llm = LLM(model=MODEL, trust_remote_code=True, expert_parallel_size=dp_size, context_parallel_size=1,
              data_parallel_size=0, engine_rank=dp_rank, chunked_prefill=True, decode_sequence=False,
              disable_log_stats=True, max_num_batched_tokens=16384, max_model_len=16384,
              max_num_seqs=4, gpu_memory_utilization=0.90, lookahead_tokens=0)
    tok = llm.llm_engine.tokenizer
    sp1 = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
    for i in range(6):
        pids = _make_cold_prompt_ids(tok, 1024, salt=8000 + i)
        llm._add_request(prompt=None, sampling_params=sp1, prompt_token_ids=pids, multi_modal_data=None)
        torch.distributed.barrier() if torch.distributed.is_initialized() else None
        torch.musa.synchronize()
        t0 = time.perf_counter()
        steps = []
        while True:
            unfinished = llm.llm_engine.has_unfinished_requests()
            ta = time.perf_counter()
            st = llm.llm_engine.step() if unfinished else llm.llm_engine.flush_inflight_reqs()
            torch.musa.synchronize()
            steps.append(round((time.perf_counter() - ta) * 1000.0, 1))
            if not unfinished:
                break
        tot = (time.perf_counter() - t0) * 1000.0
        if dp_rank == 0:
            print(f"[STEPS] i={i} total={tot:.1f}ms nsteps={len(steps)} steps={steps}", flush=True)

if __name__ == "__main__":
    cards = os.environ["MUSA_VISIBLE_DEVICES"].replace(" ", ",").split(",")
    from multiprocessing import get_context
    ctx = get_context("spawn")
    procs = [ctx.Process(target=main, args=(len(cards), i)) for i in range(len(cards))]
    [p.start() for p in procs]; [p.join() for p in procs]
    raise SystemExit(0 if all(p.exitcode == 0 for p in procs) else 1)
