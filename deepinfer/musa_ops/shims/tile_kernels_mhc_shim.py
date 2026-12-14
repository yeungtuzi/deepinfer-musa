# SPDX-License-Identifier: Apache-2.0
"""MUSA reference shim for ``tile_kernels.mhc`` (8+1) and ``tile_kernels.engram`` (3)."""
from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from types import ModuleType
from typing import Any, Optional

import torch


def _sinkhorn_body(x: torch.Tensor, repeat: int, eps: float) -> torch.Tensor:
    y = torch.softmax(x.float(), dim=-1) + float(eps)
    y = y / (y.sum(dim=-2, keepdim=True) + float(eps))
    for _ in range(max(0, int(repeat) - 1)):
        y = y / (y.sum(dim=-1, keepdim=True) + float(eps))
        y = y / (y.sum(dim=-2, keepdim=True) + float(eps))
    return y


def _sinkhorn(x: torch.Tensor, repeat: int, eps: float, out_buf: torch.Tensor | None = None) -> torch.Tensor:
    if x.device.type == "musa" and x.ndim == 3 and x.shape[1] == x.shape[2]:
        from deepinfer.musa_ops.kernels import mp31_gemm_musa
        from deepinfer.musa_ops.kernels.mhc_triton_musa import mhc_sinkhorn_triton

        target = out_buf if (out_buf is not None and out_buf.shape == x.shape and out_buf.device == x.device) else torch.empty(x.shape, dtype=torch.float32, device=x.device)
        if os.environ.get("DEEPINFER_MUSA_FAST_MHC", "1") != "0" and mp31_gemm_musa.mhc_sinkhorn_musa(x, target, repeat, eps):
            return target
        if mhc_sinkhorn_triton(x, target, repeat, eps):
            return target
    if x.device.type == "musa":
        cur = torch.musa.current_stream(x.device)
        dflt = torch.musa.default_stream(x.device)
        if cur != dflt:
            dflt.wait_stream(cur)
            with torch.musa.stream(dflt):
                out = _sinkhorn_body(x, repeat, eps)
            cur.wait_stream(dflt)
            if out_buf is not None:
                out_buf.copy_(out)
                return out_buf
            return out
    out = _sinkhorn_body(x, repeat, eps)
    if out_buf is not None:
        out_buf.copy_(out)
        return out_buf
    return out


def _split_mixes(
    inp: torch.Tensor, mhc_scale: torch.Tensor, mhc_base: torch.Tensor, mhc_mult: int, mhc_post_mult_value: float, mhc_pre_eps: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sc, bs = mhc_scale.float(), mhc_base.float()
    pre = torch.sigmoid(inp[:, :mhc_mult] * sc[0] + bs[:mhc_mult]) + float(mhc_pre_eps)
    post = torch.sigmoid(inp[:, mhc_mult : 2 * mhc_mult] * sc[1] + bs[mhc_mult : 2 * mhc_mult]) * float(mhc_post_mult_value)
    comb = inp[:, 2 * mhc_mult : 2 * mhc_mult + mhc_mult * mhc_mult] * sc[2] + bs[2 * mhc_mult : 2 * mhc_mult + mhc_mult * mhc_mult]
    return pre, post, comb


def expand_to_mhc_fwd(x: torch.Tensor, o: torch.Tensor) -> None:
    if x.shape[0] > 0:
        o.copy_(x.unsqueeze(-2).expand_as(o))


def mhc_head_compute_mix_fwd(
    input_mix: torch.Tensor, mhc_scale: torch.Tensor, mhc_base: torch.Tensor, output_mix: torch.Tensor, mhc_pre_eps: float, token_block_size: int = 0
) -> None:
    if input_mix.shape[0] > 0:
        output_mix.copy_(torch.sigmoid(input_mix.float() * mhc_scale.float() + mhc_base.float()) + float(mhc_pre_eps))


def mhc_fn_normw_merge_fwd(fn: torch.Tensor, normw: torch.Tensor, out_fn: torch.Tensor) -> None:
    out_fn.copy_(fn.float() * normw.float().unsqueeze(0))


def mhc_reduce_partials_and_rmsnorm_fwd(
    out_mul_splitted: torch.Tensor,
    sqrsum_splitted: torch.Tensor,
    out_mul: torch.Tensor,
    sqrsum: torch.Tensor,
    out: torch.Tensor,
    rms_group_size: int,
    rms_eps: float,
    n_splits: int,
) -> None:
    if out.shape[0] == 0:
        return
    if out.device.type == "musa":
        from deepinfer.musa_ops.kernels import mp31_gemm_musa
        from deepinfer.musa_ops.kernels.mhc_triton_musa import mhc_reduce_partials_and_rmsnorm_triton

        if os.environ.get("DEEPINFER_MUSA_FAST_MHC", "1") != "0" and mp31_gemm_musa.mhc_reduce_rmsnorm_musa(
            out_mul_splitted, sqrsum_splitted, out_mul, sqrsum, out, rms_group_size, rms_eps, n_splits
        ):
            return
        if mhc_reduce_partials_and_rmsnorm_triton(out_mul_splitted, sqrsum_splitted, out_mul, sqrsum, out, rms_group_size, rms_eps, n_splits):
            return
    sq = sqrsum_splitted[:n_splits].float().sum(dim=0)
    mul = out_mul_splitted[:n_splits].float().sum(dim=0)
    sqrsum.copy_(sq)
    out_mul.copy_(mul)
    rstd = torch.rsqrt(sq / float(rms_group_size) + float(rms_eps))
    scaled = mul * rstd.unsqueeze(-1)
    out.copy_(scaled if mul.ndim == 2 else scaled.sum(dim=-2))


def mhc_post_fwd(
    x: torch.Tensor, residual: torch.Tensor, post_layer_mix: torch.Tensor, comb_res_mix: torch.Tensor, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    if residual.numel() == 0:
        res = torch.empty_like(residual)
    else:
        if residual.device.type == "musa" and os.environ.get("DEEPINFER_MUSA_FAST_MHC", "1") != "0":
            from deepinfer.musa_ops.kernels import mp31_gemm_musa

            fast = mp31_gemm_musa.mhc_post_fwd_musa(x, residual, post_layer_mix, comb_res_mix, out=out)
            if fast is not None:
                return fast
        cr = comb_res_mix if comb_res_mix.dtype == torch.float32 else comb_res_mix.float()
        pm = post_layer_mix if post_layer_mix.dtype == torch.float32 else post_layer_mix.float()
        if pm.ndim == x.ndim:
            pm = pm.unsqueeze(-1)
        term2 = torch.matmul(cr.transpose(-1, -2), residual.float())
        res = (x.float().unsqueeze(-2) * pm + term2).to(residual.dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


def mhc_pre_apply_mix_fwd(x: torch.Tensor, mix: torch.Tensor, o: torch.Tensor) -> None:
    if x.shape[0] > 0:
        if x.device.type == "musa" and os.environ.get("DEEPINFER_MUSA_FAST_MHC", "1") != "0":
            from deepinfer.musa_ops.kernels import mp31_gemm_musa

            if mp31_gemm_musa.mhc_pre_apply_mix_musa(x, mix, o):
                return
        mf = mix if mix.dtype == torch.float32 else mix.float()
        o.copy_((x.float() * mf.unsqueeze(-1)).sum(dim=-2).to(o.dtype))


def mhc_pre_split_mixes_fwd(
    input_mixes: torch.Tensor,
    mhc_scale: torch.Tensor,
    mhc_base: torch.Tensor,
    pre_layer_mix: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    mhc_post_mult_value: float,
    mhc_pre_eps: float,
) -> None:
    if input_mixes.shape[0] == 0:
        return
    if input_mixes.device.type == "musa":
        from deepinfer.musa_ops.kernels import mp31_gemm_musa
        from deepinfer.musa_ops.kernels.mhc_triton_musa import mhc_pre_split_mixes_triton

        if os.environ.get("DEEPINFER_MUSA_FAST_MHC", "1") != "0" and mp31_gemm_musa.mhc_pre_split_mixes_musa(
            input_mixes, mhc_scale, mhc_base, pre_layer_mix, post_layer_mix, comb_res_mix, mhc_post_mult_value, mhc_pre_eps
        ):
            return
        if mhc_pre_split_mixes_triton(
            input_mixes, mhc_scale, mhc_base, pre_layer_mix, post_layer_mix, comb_res_mix, mhc_post_mult_value, mhc_pre_eps
        ):
            return
    pre, post, comb = _split_mixes(input_mixes.float(), mhc_scale, mhc_base, pre_layer_mix.shape[-1], mhc_post_mult_value, mhc_pre_eps)
    pre_layer_mix.copy_(pre)
    post_layer_mix.copy_(post)
    comb_res_mix.copy_(comb)


def mhc_sinkhorn_fwd(comb_res_mix: torch.Tensor, comb_res_mix_out: torch.Tensor, repeat: int, eps: float) -> None:
    if comb_res_mix.shape[0] > 0:
        _sinkhorn(comb_res_mix, repeat, eps, out_buf=comb_res_mix_out)


def mhc_pre_big_fuse_fwd(
    gemm_out_mul: torch.Tensor,
    gemm_out_sqrsum: torch.Tensor,
    mhc_scale: torch.Tensor,
    mhc_base: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    layer_input: torch.Tensor,
    rms_eps: float,
    mhc_pre_eps: float,
    mhc_sinkhorn_eps: float,
    mhc_post_mult_value: float,
    sinkhorn_repeat: int,
    n_splits: int = 16,
) -> None:
    num_tokens, mhc_mult, hidden_size = residual.shape
    if num_tokens == 0:
        return
    rstd = torch.rsqrt(gemm_out_sqrsum[:n_splits].float().sum(dim=0) / float(mhc_mult * hidden_size) + float(rms_eps))
    mixes = gemm_out_mul[:n_splits].float().sum(dim=0) * rstd.unsqueeze(-1)
    pre, post, comb = _split_mixes(mixes, mhc_scale, mhc_base, mhc_mult, mhc_post_mult_value, mhc_pre_eps)
    post_mix.copy_(post)
    comb_mix.copy_(_sinkhorn(comb.view(num_tokens, mhc_mult, mhc_mult), sinkhorn_repeat, mhc_sinkhorn_eps).reshape(num_tokens, mhc_mult * mhc_mult))
    layer_input.copy_((residual.float() * pre.unsqueeze(-1)).sum(dim=-2).to(layer_input.dtype))


def fused_weight(weight_hidden: torch.Tensor, weight_embed: torch.Tensor) -> torch.Tensor:
    return (weight_hidden.float() * weight_embed.float()).contiguous()


def engram_gate_fwd(
    hidden_states: torch.Tensor,
    kv: torch.Tensor,
    weight_fused: torch.Tensor,
    eps: float,
    clamp_value: float,
    save_for_backward: bool = True,
    image_token_mask: Optional[torch.Tensor] = None,
    inplace: bool = False,
) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    assert not (inplace and save_for_backward), "inplace destroys hidden_states, which backward reads"
    num_tokens, hc_mult, hidden_size = hidden_states.shape
    if num_tokens == 0:
        out = hidden_states if inplace else torch.empty_like(hidden_states)
        if not save_for_backward:
            return out, None, None, None, None
        empty_s = torch.empty((0, hc_mult), dtype=torch.float32, device=hidden_states.device)
        return out, empty_s, empty_s.clone(), empty_s.clone(), empty_s.clone()
    x = hidden_states.float()
    k = kv[:, :hc_mult, :].float()
    v = kv[:, hc_mult, :].float()
    wf = weight_fused.float().unsqueeze(0)
    rstd_x = torch.rsqrt(x.square().mean(dim=-1) + float(eps))
    rstd_k = torch.rsqrt(k.square().mean(dim=-1) + float(eps))
    raw_dot = (x * wf * k).sum(dim=-1)
    dot = raw_dot * rstd_x * rstd_k * (hidden_size**-0.5)
    gate_score = torch.sigmoid(dot.abs().clamp_min(float(clamp_value)).sqrt() * dot.sign())
    gated = (x + gate_score.unsqueeze(-1) * v.unsqueeze(-2)).to(hidden_states.dtype)
    if image_token_mask is not None:
        mask = image_token_mask.to(device=hidden_states.device, dtype=torch.bool)
        assert mask.shape == (num_tokens,)
        gated = torch.where(mask[:, None, None], hidden_states, gated)
    if inplace:
        hidden_states.copy_(gated)
        out = hidden_states
    else:
        out = gated
    return (out, raw_dot, gate_score, rstd_x, rstd_k) if save_for_backward else (out, None, None, None, None)


def engram_hash(
    ngram_token_ids: torch.Tensor,
    multipliers: torch.Tensor,
    vocab_sizes: torch.Tensor,
    offsets: torch.Tensor,
    image_token_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    num_tokens, max_ngram_size = ngram_token_ids.shape
    num_ngram_layers, _, num_embed_table_per_ngram = vocab_sizes.shape
    num_out_cols = (max_ngram_size - 1) * num_embed_table_per_ngram
    if num_tokens == 0:
        return torch.empty((num_ngram_layers, 0, num_out_cols), dtype=torch.int32, device=ngram_token_ids.device)
    prod = ngram_token_ids.to(torch.int64).unsqueeze(0) * multipliers.unsqueeze(1)
    hashes = prod[:, :, 0].clone()
    parts = []
    for i in range(1, max_ngram_size):
        hashes = torch.bitwise_xor(hashes, prod[:, :, i])
        parts.append(torch.remainder(hashes.unsqueeze(-1), vocab_sizes[:, i - 1, :].to(torch.int64).unsqueeze(1)).to(torch.int32))
    output = torch.cat(parts, dim=-1) + offsets.unsqueeze(1).to(torch.int32)
    if image_token_mask is not None:
        mask = image_token_mask.to(device=output.device, dtype=torch.bool)
        assert mask.shape == (num_tokens,)
        output = output.masked_fill(mask.view(1, -1, 1), -1)
    return output


_PACKAGES = {
    "mhc": {
        "expand_kernel": ("expand_to_mhc_fwd",),
        "head_compute_mix_kernel": ("mhc_head_compute_mix_fwd",),
        "norm_fn_kernel": ("mhc_fn_normw_merge_fwd", "mhc_reduce_partials_and_rmsnorm_fwd"),
        "post_kernel": ("mhc_post_fwd",),
        "pre_apply_mix_kernel": ("mhc_pre_apply_mix_fwd",),
        "pre_split_mixes_kernel": ("mhc_pre_split_mixes_fwd",),
        "sinkhorn_kernel": ("mhc_sinkhorn_fwd",),
        "pre_big_fuse_kernel": ("mhc_pre_big_fuse_fwd",),
    },
    "engram": {
        "engram_fused_weight_kernel": ("fused_weight",),
        "engram_gate_fwd_kernel": ("engram_gate_fwd",),
        "engram_hash_kernel": ("engram_hash",),
    },
}


def register(registry: Any = None, *, force: bool = True) -> Any:
    if not force and importlib.util.find_spec("tile_kernels") is not None:
        return None
    shim_mod = sys.modules[__name__]
    tk_root = sys.modules.get("tile_kernels")
    if tk_root is None:
        try:
            tk_root = importlib.import_module("tile_kernels")
        except ImportError:
            tk_root = ModuleType("tile_kernels")
            tk_root.__file__, tk_root.__path__ = __file__, []
            sys.modules["tile_kernels"] = tk_root
    for pkg_name, submods in _PACKAGES.items():
        pkg_full = f"tile_kernels.{pkg_name}"
        pkg = ModuleType(pkg_full)
        real_pkg = sys.modules.get(pkg_full)
        if real_pkg is not None:
            pkg.__dict__.update({k: v for k, v in real_pkg.__dict__.items() if not k.startswith("__")})
        pkg.__file__, pkg.__path__ = __file__, []
        for sub_name, fn_names in submods.items():
            sub_full = f"{pkg_full}.{sub_name}"
            sub = ModuleType(sub_full)
            real_sub = sys.modules.get(sub_full)
            if real_sub is not None:
                sub.__dict__.update({k: v for k, v in real_sub.__dict__.items() if not k.startswith("__")})
            sub.__file__ = __file__
            for fn in fn_names:
                val = getattr(shim_mod, fn)
                setattr(sub, fn, val)
                setattr(pkg, fn, val)
            sys.modules[sub_full] = sub
            setattr(pkg, sub_name, sub)
        sys.modules[pkg_full] = pkg
        setattr(tk_root, pkg_name, pkg)
        setattr(shim_mod, pkg_name, pkg)
    if isinstance(registry, dict):
        registry["tile_kernels"] = tk_root
        registry["tile_kernels.mhc"] = tk_root.mhc
        registry["tile_kernels.engram"] = tk_root.engram
    return tk_root
