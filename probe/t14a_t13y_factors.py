"""T14A-2: replicate T13Y's ``probe/t13y_gather5.py`` exactly (devices as written, i.e. ``set_device(0)``)
and then vary one factor at a time.  Purpose: separate "closure write is lost" from "the call wrote to a card
the reader never reads".  Card 0 is occupied by a driver leak, so the original script is also run verbatim with
``MUSA_VISIBLE_DEVICES=1`` (its ``set_device(0)`` then means the only visible card) and with ``=2`` to show the
card identity is what moves.

Usage: MUSA_VISIBLE_DEVICES=1 python probe/t14a_t13y_factors.py
"""
import subprocess  # noqa: S404 - runs the pinned sibling probe in a fresh process, card-by-card
import sys

import torch

sys.path.insert(0, "/h/deepinfer-musa")
import deepinfer.model_executor.layers.tilelang_ops.ops as _o  # noqa: F401,E402
from deepinfer.model_executor.layers.tilelang_ops import ops  # noqa: E402

DEV = torch.device(f"musa:{torch.musa.current_device()}")


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=140).stdout.strip()  # noqa: S603


print("### A: verbatim T13Y probe, one visible card per run (its own set_device(0) picks that card)")
for card in ("1", "2"):
    out = run(["bash", "-c", "source /h/deepinfer-musa/scripts/env_musa.sh >/dev/null 2>&1; "
               f"MUSA_VISIBLE_DEVICES={card} MUSA_LAUNCH_BLOCKING=1 python /h/deepinfer-musa/probe/t13y_gather5.py"])
    print(f"-- VISIBLE={card} --\n{out}")

print("\n### B: factory closure writes ``out`` handed in by the caller, while caller/closure are on different cards")
ops.__dict__.setdefault("_t14a_noop", None)


def build(dev, n_seq=4, max_q=1):
    lens = torch.full((n_seq,), max_q, dtype=torch.int32, device=dev)
    cum = lens.cumsum(0, dtype=torch.int32)
    tok = torch.arange(n_seq * max_q, dtype=torch.int32, device=dev).reshape(n_seq, max_q) + 100
    mp = torch.full((n_seq,), -1, dtype=torch.int32, device=dev)
    out = torch.full((int(cum[-1]),), -7, dtype=torch.int32, device=dev)
    return tok, mp, lens, cum, out


n_cards = torch.musa.device_count()
mine = torch.musa.current_device()
other = (mine + 1) % n_cards
print(f"caller card={mine} ({DEV}), other card available={'yes' if n_cards > 1 else 'NO (single visible)'}")


def factory():
    def _run(tok, mp, lens, cum, out):
        f = out.reshape(-1)
        f[0] = 4242
        return f[0].item()
    return _run


# B1: the factors T13Y mixed — closure executes with the *other* (blocked) card current, buffers on ``mine``
A = build(DEV)  # buffers allocated on the caller's card
saved = torch.musa.current_device()
torch.musa.set_device(other)  # stream/context now belongs to the other card, like card 0's leak would leave it
try:
    inner = factory()(*A)
    torch.musa.synchronize()
    res = A[4].tolist() if True else []
    err = ""
except Exception as e:  # noqa: BLE001
    inner, res, err = "-", "?", f"{type(e).__name__}: {str(e)[:80]}"
finally:
    torch.musa.set_device(saved)
print(f"B1 buffers on card {mine}, closure ran under set_device({other}) (caller/closure card mismatch): "
      f"inner={inner} out={res} {('ERR=' + err) if err else ''}")

B = build(DEV)  # control: same card throughout
inner = factory()(*B)
torch.musa.synchronize()
print(f"B2 control, buffers and closure both on card {mine}: inner={inner} out={B[4].tolist()}")

print("\n### C: cold first MUSA use (the T13Y script's op-factory line) in a fresh process")
child = (
    f"MUSA_VISIBLE_DEVICES={mine} python -c \""
    "import sys;sys.path.insert(0,'/h/deepinfer-musa');"
    "import torch,deepinfer.model_executor.layers.tilelang_ops.ops as _o;"
    "from deepinfer.model_executor.layers.tilelang_ops import ops;"
    "D=torch.device('musa:0');torch.musa.set_device(0);"
    "lens=torch.full((4,),1,dtype=torch.int32,device=D);cum=lens.cumsum(0,dtype=torch.int32);"
    "tok=torch.arange(4,dtype=torch.int32,device=D).reshape(4,1)+100;"
    "mp=torch.full((4,),-1,dtype=torch.int32,device=D);"
    "o=torch.full((4,),-7,dtype=torch.int32,device=D);"
    "ops.gather_input_ids_zos_tl(1)(tok,torch.zeros(1,dtype=torch.int32,device=D),"
    "torch.zeros((1,0),dtype=torch.int32,device=D),mp,lens,cum,o);"
    "print('cold op-factory closure write ->', o.tolist())\"")
out = run(["bash", "-c", "source /h/deepinfer-musa/scripts/env_musa.sh >/dev/null 2>&1; " + child])
print(out or "(no stdout; the op factory raised — check stderr below)")
