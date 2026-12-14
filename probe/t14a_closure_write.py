"""T14A: which forms of "write a device tensor from inside a ``*_tl`` factory closure" survive on MUSA?

One card only (default card 1; card 0 is held by a driver leak).  Every case prints
pre-write value, immediate in-closure read, post-``synchronize()`` read, and a PASS/FAIL verdict, plus the
final value of the caller's buffer.  Effectively sync-only: the wrapper-defined kernels here are pure torch, so
an immediate read is an *async* read (no synchronize) while the second one follows ``torch.musa.synchronize()``.

Usage (inside container deepinfer-musa, repo root):
    MUSA_VISIBLE_DEVICES=1 python probe/t14a_closure_write.py
"""
import os
import sys

import torch

sys.path.insert(0, "/h/deepinfer-musa")
import deepinfer.model_executor.layers.tilelang_ops.ops as _o  # noqa: F401,E402  (registers musa ops)
from deepinfer.model_executor.layers.tilelang_ops import ops  # noqa: E402

D = "musa"
DEV = torch.device(f"musa:{os.environ.get('T14A_CARD', '0')}")
torch.musa.set_device(DEV.index if DEV.index is not None else 0)
RESULTS = []


def sync_read(t):
    torch.musa.synchronize()
    return t.detach().cpu().clone()


def report(name, pre, inner, post, final, ok):
    RESULTS.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}\n"
          f"    pre={pre}  in-closure={inner}  after-sync={post}  final={final}", flush=True)


def _mk(n=4, fill=-7):
    return torch.full((n,), fill, dtype=torch.int32, device=DEV)


def case(name, make_out, write, expect):
    """Factory closure writes ``out``; the caller supplied ``out`` (or not, for the return path)."""
    def factory():
        def _run(*a):
            out = make_out(*a)
            pre = None if out is None else sync_read(out).tolist()
            if out is None:  # closure allocates: nothing to pre-read, it is the *returned* tensor
                out = torch.full((4,), -7, dtype=torch.int32, device=DEV)
                pre = sync_read(out).tolist()
            write(out)
            return out, pre
        return _run
    outs = [torch.full((4,), -7, dtype=torch.int32, device=DEV) for _ in range(1)]
    out = outs[0]
    got, pre = factory()(out)
    owner = out if got is out else got
    inner = sync_read(owner).tolist()  # read before any further device work is queued
    post = sync_read(owner).tolist()
    ok = post == expect and pre == [-7] * 4
    report(name, pre, inner, post, out.tolist(), ok)
    return out


x = torch.tensor([11, 12, 13, 14], dtype=torch.int32, device=DEV)
idx = torch.tensor([0, 2], dtype=torch.int64, device=DEV)
vals = torch.tensor([21, 23], dtype=torch.int32, device=DEV)

# 1 copy_ whole tensor
case("01 out.copy_(x)", lambda o: o, lambda o: o.copy_(x), [11, 12, 13, 14])
# 2 slice assign
case("02 out[0:2] = x[0:2]", lambda o: o, lambda o: o.__setitem__(slice(0, 2), x[0:2]), [11, 12, -7, -7])
# 3 scalar write (python int)
case("03 out[0] = 4242", lambda o: o, lambda o: o.__setitem__(0, 4242), [4242, -7, -7, -7])
# 4 functional fill_
case("04 torch.Tensor.fill_(out, 7)", lambda o: o, lambda o: torch.Tensor.fill_(o, 7), [7, 7, 7, 7])
# 5 index_copy_
case("05 out.index_copy_(0, idx, vals)", lambda o: o, lambda o: o.index_copy_(0, idx, vals), [21, -7, 23, -7])

# 6 non-contiguous view base[:, ::2]
base = torch.full((2, 4), -7, dtype=torch.int32, device=DEV)


def _nc_write(out):
    out.copy_(torch.tensor([[1, 3], [5, 7]], dtype=torch.int32, device=DEV))


def _nc_factory():
    return lambda: _nc_write(base[:, ::2])


_nc_factory()()
torch.musa.synchronize()
_nc = sync_read(base).tolist()
report("06 non-contiguous view copy_", sync_read(base).tolist(), _nc, _nc,
       _nc, _nc == [[1, -7, 3, -7], [5, -7, 7, -7]])

# 7a caller-allocated vs 7b closure-allocated-and-returned
o1 = torch.full((4,), -7, dtype=torch.int32, device=DEV)
case("07a out from caller", lambda o: o, lambda o: o.copy_(x), [11, 12, 13, 14])


def _alloc_write(*a):
    out = torch.full((4,), -7, dtype=torch.int32, device=DEV)
    out.copy_(x)
    return out


ret = _alloc_write()
report("07b out allocated inside closure", [-7] * 4, sync_read(ret).tolist(), sync_read(ret).tolist(),
       sync_read(ret).tolist(), sync_read(ret).tolist() == [11, 12, 13, 14])

# 8 caller del + rebind of the captured tensor after the closure was built (factory takes ``out`` by name;
#   the caller's binding is dropped and a fresh tensor is allocated before the closure runs)
def _cap_factory():
    def _run(out):
        out.copy_(x)
    return _run


cap8 = _cap_factory()
old8 = _mk()
old_id = id(old8)
del old8
rebuilt = _mk()  # may or may not reuse the freed storage
cap8(rebuilt)
torch.musa.synchronize()
report("08 caller del/new out after factory built", [-7] * 4, sync_read(rebuilt).tolist(), sync_read(rebuilt).tolist(),
       f"rebuilt_is_same_obj={id(rebuilt) == old_id} rebuilt={rebuilt.tolist()}",
       sync_read(rebuilt).tolist() == [11, 12, 13, 14])

# 9 factory writes a tensor built with torch.device("musa") (default card) while the caller is on musa:1
def _default_card():
    out = torch.full((4,), -7, dtype=torch.int32, device=torch.device("musa"))
    out.copy_(x)
    return out


dflt = _default_card()
report("09 device='musa' inside closure", [-7] * 4, f"same_card={dflt.device == DEV}",
       sync_read(dflt).tolist(), dflt.tolist(), sync_read(dflt).tolist() == [11, 12, 13, 14])

# 10 same as 1/2/3 under torch.no_grad()
with torch.no_grad():
    case("10a no_grad copy_", lambda o: o, lambda o: o.copy_(x), [11, 12, 13, 14])
    case("10b no_grad slice", lambda o: o, lambda o: o.__setitem__(slice(0, 2), x[0:2]), [11, 12, -7, -7])
    case("10c no_grad scalar", lambda o: o, lambda o: o.__setitem__(0, 4242), [4242, -7, -7, -7])

# 11: the T13Y shape — an *op factory* whose closure does the write (musa/spec_ops.py pattern), not a bare closure
def _op_factory_like():
    def _run(dst):
        dst.copy_(x)
    return _run


op_out = _mk()
_op_factory_like()(op_out)
torch.musa.synchronize()
report("11 op-factory closure copy_", [-7] * 4, sync_read(op_out).tolist(), sync_read(op_out).tolist(),
       op_out.tolist(), sync_read(op_out).tolist() == [11, 12, 13, 14])

# 12: gather_input_ids_zos — routed host entry vs. the (raising) *_tl slot; both on the same inputs
n_seq, max_q = 4, 3
lens = torch.full((n_seq,), 3, dtype=torch.int32, device=DEV)
cum = lens.cumsum(0, dtype=torch.int32)
fresh = (torch.arange(n_seq * max_q, dtype=torch.int32, device=DEV).reshape(n_seq, max_q) + 100)
samp = torch.tensor([900], dtype=torch.int32, device=DEV)
pred = torch.tensor([[901, 902]], dtype=torch.int32, device=DEV)
remap = torch.tensor([0, -1, 0, -1], dtype=torch.int32, device=DEV)
want_host = [900, 901, 902, 103, 104, 105, 900, 901, 902, 109, 110, 111]
out_h = torch.full((int(cum[-1]),), -7, dtype=torch.int32, device=DEV)
from deepinfer.model_executor.layers.tilelang_ops.musa import spec_ops  # noqa: E402

t0 = sync_read(fresh)
spec_ops.gather_input_ids_zos_host(fresh, samp, pred, remap, lens, cum, out_h)
torch.musa.synchronize()
h = sync_read(out_h).tolist()
report("12a gather_input_ids_zos_host", [-7] * 12, h, h, h, h == want_host)

err = ""
try:
    ops.gather_input_ids_zos_tl(max_q)(fresh, samp, pred, remap, lens, cum, _mk(12))
except Exception as e:  # noqa: BLE001
    err = f"{type(e).__name__}: {str(e)[:60]}"
report("12b gather_input_ids_zos_tl (op slot)", "n/a", err or "-", "-", "-", "unavailable" in err)

print(f"\nT14A SUMMARY: {sum(ok for _, ok in RESULTS)}/{len(RESULTS)} PASS; "
      f"FAIL={[n for n, ok in RESULTS if not ok]}")
