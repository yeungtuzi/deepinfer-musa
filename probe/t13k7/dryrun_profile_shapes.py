"""T13k7 B: print the sequence lengths `model_runner.profile_run` would build for a given entry
configuration, without any model, GPU or weight load.

Reproduces `worker/model_runner.py:405 _build_prompt_profile_seq_lens` and the `assert` at
`model_executor/models/v4_modules/index_attn.py:262`, so a configuration can be checked before an
8-rank run is paid for. Env: MAX_MODEL_LEN (default 32768), MAX_NUM_BATCHED_TOKENS (32768),
MAX_NUM_SEQS (1), CP (1), NEXTN (0), ZERO_OVERHEAD (0).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", "32768"))
MAX_NUM_BATCHED_TOKENS = int(os.environ.get("MAX_NUM_BATCHED_TOKENS", "32768"))
MAX_NUM_SEQS = int(os.environ.get("MAX_NUM_SEQS", "1"))
CP = int(os.environ.get("CP", "1"))
NEXTN = int(os.environ.get("NEXTN", "0"))
ZERO_OVERHEAD = int(os.environ.get("ZERO_OVERHEAD", "0"))
TOPK_BLOCKS = int(os.environ.get("CAND_TOPK_BLOCKS", "2048"))
BLOCK = int(os.environ.get("CAND_BLOCK_SIZE", "8"))


def runtime_max_model_len(m: int) -> int:          # deepinfer/config.py:11
    sched = NEXTN + (NEXTN + 1 if ZERO_OVERHEAD else 0)
    return m + sched + NEXTN


def profile_lens() -> tuple[list[int], list[int]]:  # worker/model_runner.py:405
    q = [MAX_NUM_BATCHED_TOKENS // MAX_NUM_SEQS + (i < MAX_NUM_BATCHED_TOKENS % MAX_NUM_SEQS)
         for i in range(MAX_NUM_SEQS)]
    k = q.copy()
    k[0] = runtime_max_model_len(MAX_MODEL_LEN)
    return q, k


def index_attn_chunk_size(dim: int, env_limit: int | None = None) -> int:   # index_attn.py:151
    limit = int(os.environ.get("DEEPINFER_INDEX_ATTN_MEMORY_LIMIT", 10 * 2 ** 30)) \
        if env_limit is None else env_limit
    psum_row_bytes = int(runtime_max_model_len(MAX_MODEL_LEN)) * 2
    return min(8192, limit // psum_row_bytes // 8 * 8)


q, k = profile_lens()
q_row = q[0] // CP                                  # prepare_cp_mirror: query is split over CP ranks
chunk = index_attn_chunk_size(128)
psum_w = min(q_row, chunk)
print(f"max_model_len={MAX_MODEL_LEN} max_num_batched_tokens={MAX_NUM_BATCHED_TOKENS} "
      f"max_num_seqs={MAX_NUM_SEQS} nextn={NEXTN} zero_overhead={ZERO_OVERHEAD}")
print(f"runtime_max_model_len={runtime_max_model_len(MAX_MODEL_LEN)} "
      f"index_attn_memory_limit={int(os.environ.get('DEEPINFER_INDEX_ATTN_MEMORY_LIMIT', 10 * 2 ** 30)) / 2**30:.1f} GiB")
print(f"profile seqlen_q={q} seqlen_k={k}  -> per-CP-rank query width={q_row}, "
      f"index-attn chunk={chunk} -> p_sum width={psum_w}")
ok = 0 < TOPK_BLOCKS <= (psum_w + BLOCK - 1) // BLOCK
print(f"assert 0 < {TOPK_BLOCKS} <= ceil({psum_w}/{BLOCK})={(psum_w + BLOCK - 1) // BLOCK} -> "
      f"{'PASS' if ok else 'FAIL (AssertionError at index_attn.py:262)'}")
sys.exit(0 if ok else 1)
