"""Minimal prefill gate graph repro: capture bf16_mega_gate once and replay."""
import torch
from deepinfer.musa_ops.shims import deep_gemm_shim

T, E, H, K = int(__import__("os").environ.get("T", "1024")), 192, 7168, 6
dev = "musa"
hidden = torch.randn(T, H, dtype=torch.bfloat16, device=dev)
weight = torch.randn(E, H, dtype=torch.bfloat16, device=dev)
bias = torch.zeros(E, dtype=torch.float32, device=dev)
img_bias = torch.zeros(E, dtype=torch.float32, device=dev)
img_mask = torch.zeros(T, dtype=torch.bool, device=dev)
fr = torch.zeros(T, dtype=torch.bool, device=dev)
pm = torch.arange(E * 33, dtype=torch.int32, device=dev).reshape(E, 33)
lc = torch.full((E,), 2, dtype=torch.int32, device=dev)

def call(idx, w):
    return deep_gemm_shim.bf16_mega_gate(
        hidden, weight, num_topk=K, routed_scaling_factor=1.0, ep_rank=0, mask=None,
        bias=bias, image_bias=img_bias, image_token_mask=img_mask, force_random=fr,
        to_physical_map=pm, logical_count=lc, scoring_func="sqrtsoftplus",
        out=(idx, w),
    )

# mimic the model: topk buffers are row slices of a shared (sym) buffer
big_idx = torch.empty((T + 512, K), dtype=torch.int32, device=dev)
big_w = torch.empty((T + 512, K), dtype=torch.float32, device=dev)
idx = big_idx[:T]
w = big_w[:T]
call = (lambda idx_, w_: deep_gemm_shim.bf16_mega_gate(
    hidden, weight, num_topk=K, routed_scaling_factor=1.0, ep_rank=0, mask=None,
    bias=bias, image_bias=img_bias, image_token_mask=img_mask, force_random=fr,
    to_physical_map=pm, logical_count=lc, scoring_func="sqrtsoftplus",
    out=(idx_, w_),
))
call(idx, w)
torch.cuda.synchronize()
print("[REPRO] warmup ok", flush=True)

g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    call(idx, w)
torch.cuda.synchronize()
print("[REPRO] captured", flush=True)
g.instantiate()
torch.cuda.synchronize()
print("[REPRO] instantiated", flush=True)
g.replay()
torch.cuda.synchronize()
print("[REPRO] REPLAY OK", flush=True)
