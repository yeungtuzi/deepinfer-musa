"""T13Y: same helper, two cold-torch levels — is the closure write lost because torch never ran before?"""
import sys

import torch

sys.path.insert(0, "/h/deepinfer-musa")
import deepinfer.model_executor.layers.tilelang_ops.ops as _o  # noqa: F401
from deepinfer.model_executor.layers.tilelang_ops import ops

D = "musa"
torch.musa.set_device(0)


def build(n_seq, max_q):
    lens = torch.full((n_seq,), max_q, dtype=torch.int32, device=D)
    cum = lens.cumsum(0, dtype=torch.int32)
    tok = torch.arange(n_seq * max_q, dtype=torch.int32, device=D).reshape(n_seq, max_q) + 100
    mp = torch.full((n_seq,), -1, dtype=torch.int32, device=D)
    out = torch.full((int(cum[-1]),), -7, dtype=torch.int32, device=D)
    return tok, mp, lens, cum, out


print("=== plain closure reference")

def factory_plain():
    def _run(tok, samp, pred, mp, lens, cum, out):
        f = out.reshape(-1)
        f[0] = 4242
        print("  inside plain write:", f[0].item())
    return _run

C = build(4, 1)
factory_plain()(C[0], None, None, C[1], C[2], C[3], C[4])
torch.musa.synchronize()
print("plain closure result:", C[4].tolist())

print("=== op factory (ops.gather_...)" )
A = build(8, 1)
ops.gather_input_ids_zos_tl(1)(A[0], torch.zeros(1, dtype=torch.int32, device=D),
                               torch.zeros((1, 0), dtype=torch.int32, device=D), A[1], A[2], A[3], A[4])
torch.musa.synchronize()
print("cold result:", A[4].tolist())

print("=== warm (a torch op first)")
B = build(8, 1)
torch.musa.synchronize()
ops.gather_input_ids_zos_tl(1)(B[0], torch.zeros(1, dtype=torch.int32, device=D),
                               torch.zeros((1, 0), dtype=torch.int32, device=D), B[1], B[2], B[3], B[4])
torch.musa.synchronize()
print("warm result:", B[4].tolist())
