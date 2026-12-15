# SPDX-License-Identifier: Apache-2.0
"""Round 8 unit tests for MTT S5000 (MP31) Prefill acceleration kernels."""
from __future__ import annotations

import os
import pytest
import torch
import torch.nn.functional as F


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    if af.numel() == 0:
        return 1.0
    if float(af.norm()) == 0.0 and float(bf.norm()) == 0.0:
        return 1.0
    return float(F.cosine_similarity(af, bf, dim=0).item())


class _EnvGuard:
    def __init__(self, key: str, value: str) -> None:
        self.key = key
        self.value = value
        self.prev: str | None = None

    def __enter__(self) -> None:
        self.prev = os.environ.get(self.key)
        os.environ[self.key] = self.value

    def __exit__(self, *args) -> None:
        if self.prev is None:
            os.environ.pop(self.key, None)
        else:
            os.environ[self.key] = self.prev


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device required")
def test_round8_bmm_sparse_mla_parity():
    from deepinfer.musa_ops.shims.flash_mla_shim import flash_mla_sparse_fwd

    dev = torch.device("musa:0")
    torch.manual_seed(801)

    cases = [
        (128, 64, 512, 512, 64, False, False, False),
        (128, 64, 512, 512, 72, True, True, False),
        (256, 64, 512, 512, 100, True, True, True),
        (300, 64, 512, 512, 512, True, True, True),
        (512, 64, 576, 512, 512, True, False, True),
        (512, 64, 512, 512, 512, False, True, True),
        (128, 64, 512, 512, 640, False, True, False),
        (512, 64, 512, 512, 640, True, True, True),
        (128, 64, 512, 512, 2048, True, True, False),
    ]
    for B, H, D, dv, C, use_sink, use_lens, all_invalid_row0 in cases:
        q = torch.randn((B, H, D), dtype=torch.bfloat16, device=dev) * 0.1
        total_k = max(B, C + 16)
        kv = torch.randn((total_k, 1, D), dtype=torch.bfloat16, device=dev) * 0.1
        idx = torch.randint(0, total_k, (B, C), dtype=torch.int32, device=dev)
        idx[:, -3:] = -1
        if all_invalid_row0:
            idx[0, :] = -1
        sink = torch.randn((H,), dtype=torch.float32, device=dev) * 0.5 if use_sink else None
        lens = torch.randint(1, C + 1, (B,), dtype=torch.int32, device=dev) if use_lens else None
        if use_lens and B > 2:
            lens[1] = 0
        scale = D**-0.5

        with _EnvGuard("DEEPINFER_MUSA_BMM_SPARSE_MLA", "0"):
            out_ref, _, lse_ref = flash_mla_sparse_fwd(
                q, kv, idx, sm_scale=scale, d_v=dv, attn_sink=sink, topk_length=lens
            )
        with _EnvGuard("DEEPINFER_MUSA_BMM_SPARSE_MLA", "1"):
            out_new, _, lse_new = flash_mla_sparse_fwd(
                q, kv, idx, sm_scale=scale, d_v=dv, attn_sink=sink, topk_length=lens
            )

        assert _cos(out_new, out_ref) >= 0.9999
        assert (out_new.float() - out_ref.float()).abs().max().item() < 2e-2
        neg_inf_new = torch.isinf(lse_new) & (lse_new < 0)
        neg_inf_ref = torch.isinf(lse_ref) & (lse_ref < 0)
        assert torch.equal(neg_inf_new, neg_inf_ref)
        fin_mask = torch.isfinite(lse_ref)
        if fin_mask.any():
            assert (lse_new[fin_mask] - lse_ref[fin_mask]).abs().max().item() < 5e-3
        if all_invalid_row0:
            assert (out_new[0] == 0).all().item()
            if not use_sink:
                assert neg_inf_new[0].all().item()
            else:
                assert torch.allclose(lse_new[0], sink, atol=1e-4, rtol=0.0)
        if use_lens and B > 2 and not use_sink:
            assert (out_new[1] == 0).all().item()
            assert neg_inf_new[1].all().item()


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device required")
def test_round8_fast_topk_bit_exact():
    from deepinfer.musa_ops.shims import deep_select_shim as ds

    dev = torch.device("musa:0")
    torch.manual_seed(802)

    def assert_topk_exact(
        scores: torch.Tensor,
        k: int,
        *,
        sorted: bool,
        sorted_index: bool | None,
        end: torch.Tensor | None = None,
        offset: torch.Tensor | None = None,
        return_value: bool = True,
        in_place: bool = False,
    ) -> None:
        with _EnvGuard("DEEPINFER_MUSA_FAST_TOPK", "0"):
            v_ref, i_ref = ds.topk(
                scores,
                k=k,
                sorted=sorted,
                end=end,
                sorted_index=sorted_index,
                output_idx_offset=offset,
                return_value=return_value,
            )
        out_buf = torch.empty_like(i_ref, dtype=torch.int32) if in_place else None
        with _EnvGuard("DEEPINFER_MUSA_FAST_TOPK", "1"):
            v_new, i_new = ds.topk(
                scores,
                k=k,
                sorted=sorted,
                end=end,
                sorted_index=sorted_index,
                output_idx=out_buf,
                output_idx_offset=offset,
                return_value=return_value,
            )
        if in_place:
            assert i_new.data_ptr() == out_buf.data_ptr()
        if sorted or sorted_index:
            assert torch.equal(i_new, i_ref)
        else:
            assert torch.equal(i_new.sort(-1).values, i_ref.sort(-1).values)
        if not return_value:
            assert v_new is None and v_ref is None
        else:
            assert torch.equal(torch.isnan(v_new), torch.isnan(v_ref))
            if sorted:
                assert torch.equal(torch.nan_to_num(v_new, nan=999.0), torch.nan_to_num(v_ref, nan=999.0))
            else:
                v_new_s = torch.sort(torch.nan_to_num(v_new, nan=999.0), dim=-1).values
                v_ref_s = torch.sort(torch.nan_to_num(v_ref, nan=999.0), dim=-1).values
                assert torch.equal(v_new_s, v_ref_s)

    for R, N, k in [(1, 33, 16), (17, 65, 32), (128, 1024, 256), (256, 8192, 512)]:
        sc = torch.randn((R, N), dtype=torch.float32, device=dev)
        end_c = torch.arange(1, R + 1, dtype=torch.int32, device=dev)
        assert_topk_exact(sc, k, sorted=False, sorted_index=True, end=end_c, return_value=False, in_place=True)
        assert_topk_exact(sc, k, sorted=True, sorted_index=False, end=None, return_value=True, in_place=False)

    ties = torch.randint(-4, 5, (64, 65), dtype=torch.float32, device=dev)
    ties[0, 1] = float("nan")
    ties[0, 2] = float("inf")
    ties[0, 3] = float("-inf")
    ties[0, 4] = -0.0
    ties[0, 5] = 0.0
    ties[1, :] = 3.0  # all-equal row
    end_edge = torch.randint(0, 80, (64,), dtype=torch.int32, device=dev)
    end_edge[2] = 0
    end_edge[3] = 5  # end < k
    end_edge[4] = 120  # end > N
    off_edge = torch.randint(0, 1000, (64,), dtype=torch.int32, device=dev)

    assert_topk_exact(
        ties, 16, sorted=False, sorted_index=True, end=end_edge, offset=off_edge, return_value=True, in_place=True
    )
    assert_topk_exact(
        ties, 16, sorted=True, sorted_index=False, end=end_edge, offset=off_edge, return_value=True, in_place=False
    )
    assert_topk_exact(
        ties, 16, sorted=False, sorted_index=False, end=end_edge, offset=off_edge, return_value=False, in_place=False
    )


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device required")
def test_round8_ep_combine_fast_parity_and_overflow():
    from deepinfer.musa_ops.kernels import mp31_gemm_musa as mp31

    dev = torch.device("musa:0")
    torch.manual_seed(803)

    cases = [
        (64, 0, 5120, False),
        (1024, 128, 5120, True),    # adversarial cnt=25 > 8 overflow
        (1024, 256, 5123, True),    # scalar fallback H=5123 + overflow
        (65536, 49152, 5120, False),
    ]
    for N_tok, M, H, force_overflow in cases:
        x = torch.randn((M, H), dtype=torch.bfloat16, device=dev) * 0.5
        mine_tok = torch.randint(0, N_tok, (M,), dtype=torch.int64, device=dev)
        if M > 0:
            mine_tok[0] = -1
        if force_overflow and M >= 30:
            mine_tok[1:26] = 7
        work_i32 = torch.empty((N_tok * 9 + 1,), dtype=torch.int32, device=dev)
        out_fast = torch.empty((N_tok, H), dtype=torch.bfloat16, device=dev)
        assert mp31.ep_combine_scatter_add_bf16_fast_musa(x, mine_tok, work_i32, out_fast)

        ref_f32 = torch.zeros((N_tok, H), dtype=torch.float32, device=dev)
        valid = (mine_tok >= 0) & (mine_tok < N_tok)
        if valid.any():
            ref_f32.index_add_(0, mine_tok[valid], x[valid].float())
        ref = ref_f32.to(torch.bfloat16)
        assert _cos(out_fast, ref) >= 0.999999


@pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA device required")
def test_round8_prefill_grouped_mm_parity():
    from deepinfer.musa_ops.shims import deep_gemm_shim as dg

    dev = torch.device("musa:0")
    torch.manual_seed(804)

    E, N, K = 48, 512, 512
    bq = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8, device=dev)
    bsf = torch.randint(123, 129, (E, N, ((K // 32) + 3) // 4 * 4), dtype=torch.uint8, device=dev).view(torch.int32)

    # 1. All-inactive (act = 0)
    psum0 = torch.zeros((E,), dtype=torch.int32, device=dev)
    # 2. Single active expert + 47 empty experts (M = 301)
    counts1 = torch.zeros((E,), dtype=torch.int32, device=dev)
    counts1[17] = 301
    psum1 = torch.cumsum(counts1, 0, dtype=torch.int32)
    # 3. Large Prefill multi-expert (M = 5888)
    counts2 = torch.randint(60, 180, (E,), dtype=torch.int32, device=dev)
    M2 = 5888
    scale_f = M2 / float(counts2.sum().item())
    counts2 = (counts2.float() * scale_f).to(torch.int32)
    counts2[-1] += M2 - int(counts2.sum().item())
    psum2 = torch.cumsum(counts2, 0, dtype=torch.int32)

    for M, psum, tot in [(301, psum0, 0), (301, psum1, 301), (M2, psum2, M2)]:
        a = torch.randn((M, K), dtype=torch.bfloat16, device=dev) * 0.5
        d_new = torch.zeros((M, N), dtype=torch.bfloat16, device=dev)
        d_ref = torch.zeros((M, N), dtype=torch.bfloat16, device=dev)
        with _EnvGuard("DEEPINFER_MUSA_PREFILL_GROUPED_MM", "1"):
            dg.m_grouped_fp8_fp4_gemm_nt_contiguous(a, (bq, bsf), d_new, psum, use_psum_layout=True)
        with _EnvGuard("DEEPINFER_MUSA_PREFILL_GROUPED_MM", "0"):
            dg.m_grouped_fp8_fp4_gemm_nt_contiguous(a, (bq, bsf), d_ref, psum, use_psum_layout=True)
        if tot > 0:
            assert _cos(d_new[:tot], d_ref[:tot]) >= 0.9999
