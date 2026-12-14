# SPDX-License-Identifier: Apache-2.0
"""Unit tests for ``deepinfer.musa_ops.align_hooks`` (non-consuming Movable, FP8/BF16 stats, NaN tracer)."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_musa")

from deepinfer.model_executor.utils import Movable
from deepinfer.musa_ops.align_hooks import _tensor_stats, _unwrap, audit_model_parameters, install_nan_hooks


def test_unwrap_preserves_movable_and_unpacks_tuples():
    t = torch.tensor([1.0, 2.0], device="musa")
    m = Movable(t)
    pairs = _unwrap((m, [torch.tensor([3.0], device="musa"), None]))
    assert len(pairs) == 2
    assert pairs[0][1].data_ptr() == t.data_ptr()
    # Critical invariant: hook inspection must NOT consume Movable.
    assert bool(m)
    assert m.move().data_ptr() == t.data_ptr()


def test_tensor_stats_handles_nan_inf_and_fp8_bytes():
    bf = torch.tensor([1.0, float("nan"), float("inf"), -2.0], dtype=torch.bfloat16, device="musa")
    st = _tensor_stats(bf)
    assert st["nan"] == 1 and st["inf"] == 1 and st["absmax"] == pytest.approx(2.0)

    e4m3_dtype = getattr(torch, "float8_e4m3fn", None)
    if e4m3_dtype is not None:
        u8 = torch.tensor([0x38, 0x7F, 0xFF, 0x00], dtype=torch.uint8, device="musa")
        fp8 = u8.view(e4m3_dtype)
        st_fp8 = _tensor_stats(fp8)
        assert st_fp8["nan"] == 2 and st_fp8["inf"] == 0

    e8m0_dtype = getattr(torch, "float8_e8m0fnu", None)
    if e8m0_dtype is not None:
        u8s = torch.tensor([127, 0xFF, 128], dtype=torch.uint8, device="musa")
        sf = u8s.view(e8m0_dtype)
        st_sf = _tensor_stats(sf)
        assert st_sf["nan"] == 1 and st_sf["inf"] == 0


def test_audit_and_install_nan_hooks_pinpoints_first_bad_layer(capsys):
    class _SubAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16, device="musa")

        def forward(self, hidden_states):
            x = hidden_states.move() if isinstance(hidden_states, Movable) else hidden_states
            return self.proj(x)

    class _SubMLP(torch.nn.Module):
        def __init__(self, inject_nan: bool):
            super().__init__()
            self.gate = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16, device="musa")
            self.inject_nan = inject_nan

        def forward(self, x):
            y = self.gate(x)
            if self.inject_nan:
                y = y * 0.0 + float("nan")
            return y

    class _Layer(torch.nn.Module):
        def __init__(self, inject_nan: bool):
            super().__init__()
            self.self_attn = _SubAttn()
            self.mlp = _SubMLP(inject_nan)

        def forward(self, x):
            x = x.move() if isinstance(x, Movable) else x
            h = self.self_attn(hidden_states=Movable(x))
            return self.mlp(h)

    class _Inner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(16, 4, dtype=torch.bfloat16, device="musa")
            self.layers = torch.nn.ModuleList([_Layer(False), _Layer(True)])
            self.output_norm = torch.nn.Identity()

        def forward(self, ids):
            h = self.embed_tokens(ids)
            for layer in self.layers:
                h = layer(Movable(h))
            return self.output_norm(h)

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _Inner()

        def forward(self, ids):
            return self.model(ids)

    m = _Model()
    with torch.no_grad():
        for p in m.parameters():
            p.fill_(0.1)
    audit = audit_model_parameters(m)
    assert audit["checked"] > 0 and audit["bad"] == []

    state = install_nan_hooks(m)
    ids = torch.tensor([[1, 2]], dtype=torch.long, device="musa")
    _ = m(ids)
    err = capsys.readouterr().err
    assert state["first_bad_layer"] == 1
    assert state["first_bad_tag"] == "L1.mlp.post"
    assert "[ALIGN] L0.self_attn.pre" in err
    assert "[ALIGN_PREV_CLEAN] L1.mlp.gate.post" in err
    assert "[ALIGN_FIRST_BAD] L1.mlp.post" in err
