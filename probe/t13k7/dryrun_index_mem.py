"""T13k7 B: how wide a p_sum chunk must be for the upstream candidate assertion, and what the
`DEEPINFER_INDEX_ATTN_MEMORY_LIMIT` that produces it means for a single 128 GiB MUSA card.

`index_attn.py:151`: compute_chunk_size = min(8192, LIMIT // (runtime_max_model_len * 2) // 8 * 8)
`index_attn.py:262`: assert 0 < candidate_topk_blocks <= ceil(p_sum_width / candidate_block_size)
"""
import os
import sys

CAND_BLOCKS = int(os.environ.get("CAND_TOPK_BLOCKS", "2048"))
BLOCK = int(os.environ.get("CAND_BLOCK_SIZE", "8"))
NEED_W = CAND_BLOCKS * BLOCK                      # the widest chunk never helps below this
CARD_GIB = float(os.environ.get("CARD_GIB", "79.912"))
for R in (16384, 4096):
    need = NEED_W * (R * 2) * 8                   # bytes allocated for one p_sum chunk
    print(f"runtime_max_model_len={R:6d}  need_limit={need / 2**30:7.2f} GiB  "
          f"(chunk={min(8192, need // (R * 2) // 8 * 8)})")
    free = CARD_GIB - 77.224                      # T13k6: GPU Occupied 77.224 / 79.912 GiB before KV
    print(f"   = {need / 2**30 / CARD_GIB:.1%} of one card; free KV headroom before profile run = {free:.2f} GiB"
          f" -> {'fits' if need / 2**30 <= free else 'OOM'}")
