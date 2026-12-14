"""T14C probe: ``get_accept_result_tl`` device result vs a pure-host reference over three request layouts.

Records the fault the review flags (row 1): ``token_ids_out`` is exact, ``accept_out`` / ``is_final_out``
collapse to the first row of the first request once the layout has more than one row per request. The host
reference below follows ``cuda/sampler.py:248-276`` exactly, including ``prev < row`` (the loop stops *before*
the current row), which differs from ``get_accept_result_ref`` (``sampler.py:227-248``, inclusive prefix over
the whole packed batch). The device result is read back after ``synchronize()``.

Run: ``MUSA_VISIBLE_DEVICES=0 MUSA_LAUNCH_BLOCKING=1 python probe/t14c_accept_op.py``
"""

import torch

import deepinfer.model_executor.layers.tilelang_ops.ops as _ops  # noqa: F401
from deepinfer.model_executor.layers.tilelang_ops import ops

torch.musa.set_device(0)
D = "musa"


def kernel_host(raw, golden, draft, cand, isv, ftp, r2r):
    tok, acc, fin = [], [], []
    for row in range(len(raw)):
        accept = bool(raw[row])
        token = cand[row]
        if golden is not None and golden[row] != -1:
            accept = golden[row] == draft[row]
            token = golden[row]
        alive, prev = True, ftp[r2r[row]]
        while alive and prev < row:
            pacc = bool(raw[prev])
            if golden is not None and golden[prev] != -1:
                pacc = golden[prev] == draft[prev]
            alive = bool(isv[prev]) and pacc
            prev += 1
        tok.append(token)
        acc.append(int(alive and bool(isv[row]) and accept))
        fin.append(int(alive and (not bool(isv[row]) or not accept)))
    return tok, acc, fin


LAYOUTS = {
    "1 row/req  (8 req)": ([0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 5, 6, 7], [False] * 8),
    "2 rows/req (4 req)": ([0, 2, 4, 6], [0, 0, 1, 1, 2, 2, 3, 3], [True, False] * 4),
    "3 rows/req (4 req)": ([0, 3, 6, 9], [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], [True, True, False] * 4),
}
fails = 0
for name, (ftp_l, r2r_l, isv_l) in LAYOUTS.items():
    n = len(r2r_l)
    raw_l = [i % 3 != 1 for i in range(n)]
    cand_l = [100 + i for i in range(n)]
    draft_l = [9 + i for i in range(n)]
    golden_l = [-1] * n
    golden_l[0], golden_l[n * 2 // 3] = draft_l[0], 13  # forced accept / forced reject, rest padding -1
    ftp = torch.tensor(ftp_l, dtype=torch.int32, device=D)
    r2r = torch.tensor(r2r_l, dtype=torch.int32, device=D)
    raw = torch.tensor(raw_l, device=D)
    isv = torch.tensor(isv_l, device=D)
    cand = torch.tensor(cand_l, dtype=torch.int32, device=D)
    pool = torch.tensor(draft_l, dtype=torch.int32, device=D)
    rows = torch.arange(n, dtype=torch.int32, device=D)
    for golden_on in (False, True):
        gold = torch.tensor(golden_l, dtype=torch.int32, device=D) if golden_on else cand
        t_out = torch.full((n,), -7, dtype=torch.int32, device=D)
        a_out = torch.full((n,), True, device=D)
        f_out = torch.full((n,), True, device=D)
        ops.get_accept_result_tl(golden_on)(raw, gold, pool, rows, cand, isv, ftp, r2r, t_out, a_out, f_out)
        torch.musa.synchronize()
        dev = (t_out.cpu().tolist(), [int(v) for v in a_out.cpu().tolist()], [int(v) for v in f_out.cpu().tolist()])
        h = kernel_host(raw_l, golden_l if golden_on else None, draft_l, cand_l, isv_l, ftp_l, r2r_l)
        tok_ok, acc_ok, fin_ok = dev[0] == h[0], dev[1] == h[1], dev[2] == h[2]
        fails += 0 if (tok_ok and acc_ok and fin_ok) else 1
        print(f"{name} golden={golden_on!s:5s} token_ids={'PASS' if tok_ok else 'FAIL'} "
              f"accept={'PASS' if acc_ok else 'FAIL'} is_final={'PASS' if fin_ok else 'FAIL'}")
        if not (acc_ok and fin_ok):
            print(f"    dev accept  ={dev[1]}\n    host accept ={h[1]}")
            print(f"    dev is_final={dev[2]}\n    host is_final={h[2]}")
print(f"\n{fails} of 6 calls wrong")
