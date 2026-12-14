# SPDX-License-Identifier: Apache-2.0
"""Zero-intrusion P5-A2 forward NaN/Inf tracer and parameter finiteness auditor.

Activated on rank 0 when ``DEEPINFER_MUSA_ALIGN_NAN=1`` via ``install_on_model_runner(rank)``.
Never consumes ``Movable`` wrappers (reads ``_value`` directly without calling ``.move()``),
and runs all float reductions on CPU to avoid MUSA device boolean/reduction defects (AGENTS §2.15).
"""
from __future__ import annotations

import os
import sys
from typing import Any

import torch

_CHUNK_ELEMS = 8_388_608  # 32 MiB fp32 ceiling per chunk during CPU D2H audit
_PATCHED = False


def _unwrap(obj: Any, prefix: str = "x") -> list[tuple[str, torch.Tensor]]:
    """Extract tensors recursively without consuming ``Movable`` instances."""
    if obj is None:
        return []
    if isinstance(obj, torch.Tensor):
        return [(prefix, obj)]
    if type(obj).__name__ == "Movable" or (hasattr(obj, "_value") and not isinstance(obj, torch.nn.Module)):
        return _unwrap(getattr(obj, "_value", None), prefix)
    if type(obj).__name__ == "HCLazyPostData" or (
        hasattr(obj, "residual") and hasattr(obj, "post_layer_mix") and hasattr(obj, "comb_res_mix")
    ):
        out: list[tuple[str, torch.Tensor]] = []
        for field in ("residual", "post_layer_mix", "comb_res_mix", "pre_layer_mix"):
            val = getattr(obj, field, None)
            if val is not None:
                out.extend(_unwrap(val, f"{prefix}.{field}"))
        return out
    if hasattr(obj, "hidden_states") and isinstance(getattr(obj, "hidden_states"), torch.Tensor):
        return [(f"{prefix}.hidden_states", obj.hidden_states)]
    if isinstance(obj, (tuple, list)):
        out = []
        for idx, item in enumerate(obj):
            out.extend(_unwrap(item, f"{prefix}[{idx}]"))
        return out
    if isinstance(obj, dict):
        out = []
        for k, v in obj.items():
            out.extend(_unwrap(v, f"{prefix}.{k}"))
        return out
    return []


def _tensor_stats(t: torch.Tensor) -> dict[str, Any]:
    """Compute CPU-safe finiteness & magnitude statistics for a tensor."""
    numel = int(t.numel())
    dt_full = str(t.dtype)
    dt = dt_full.replace("torch.", "")
    shape = tuple(int(d) for d in t.shape)
    if numel == 0:
        return {"shape": shape, "dtype": dt, "numel": 0, "nan": 0, "inf": 0, "absmax": 0.0, "mean_abs": 0.0}

    flat = t.detach().reshape(-1)
    if dt_full == "torch.float8_e4m3fn":
        nan_cnt = 0
        for start in range(0, numel, _CHUNK_ELEMS):
            u8 = flat[start : start + _CHUNK_ELEMS].contiguous().view(torch.uint8).cpu()
            nan_cnt += int(((u8 == 0x7F) | (u8 == 0xFF)).sum().item())
        return {"shape": shape, "dtype": dt, "numel": numel, "nan": nan_cnt, "inf": 0, "absmax": None, "mean_abs": None}

    if dt_full == "torch.float8_e8m0fnu":
        nan_cnt = 0
        for start in range(0, numel, _CHUNK_ELEMS):
            u8 = flat[start : start + _CHUNK_ELEMS].contiguous().view(torch.uint8).cpu()
            nan_cnt += int((u8 == 0xFF).sum().item())
        return {"shape": shape, "dtype": dt, "numel": numel, "nan": nan_cnt, "inf": 0, "absmax": None, "mean_abs": None}

    if t.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        nan_cnt = 0
        inf_cnt = 0
        fin_cnt = 0
        absmax = 0.0
        sum_abs = 0.0
        for start in range(0, numel, _CHUNK_ELEMS):
            c = flat[start : start + _CHUNK_ELEMS].float().cpu()
            nan_cnt += int(torch.isnan(c).sum().item())
            inf_cnt += int(torch.isinf(c).sum().item())
            fin = torch.isfinite(c)
            cnt = int(fin.sum().item())
            if cnt > 0:
                vals = c[fin].abs()
                cur_max = float(vals.max().item())
                if fin_cnt == 0 or cur_max > absmax:
                    absmax = cur_max
                sum_abs += float(vals.sum().item())
                fin_cnt += cnt
        return {
            "shape": shape,
            "dtype": dt,
            "numel": numel,
            "nan": nan_cnt,
            "inf": inf_cnt,
            "absmax": absmax if fin_cnt > 0 else float("nan"),
            "mean_abs": (sum_abs / fin_cnt) if fin_cnt > 0 else float("nan"),
        }

    return {"shape": shape, "dtype": dt, "numel": numel, "nan": 0, "inf": 0, "absmax": None, "mean_abs": None}


def _fmt_stats(pairs: list[tuple[str, dict[str, Any]]]) -> str:
    parts = []
    for name, st in pairs:
        if st["absmax"] is None:
            parts.append(f"{name}{st['shape']}:{st['dtype']}(nan={st['nan']},inf={st['inf']})")
        else:
            parts.append(
                f"{name}{st['shape']}:{st['dtype']}(nan={st['nan']},inf={st['inf']},"
                f"absmax={st['absmax']:.4g},mean={st['mean_abs']:.4g})"
            )
    return " ".join(parts)


def audit_model_parameters(model: torch.nn.Module) -> dict[str, Any]:
    """Audit all float/float8 parameters, buffers, and known plain-tensor layer attrs for NaN/Inf."""
    checked = 0
    bad: list[tuple[str, dict[str, Any]]] = []
    seen: set[tuple[int, int, str]] = set()

    def _check_tensor(full_name: str, tensor: Any) -> None:
        nonlocal checked
        if not isinstance(tensor, torch.Tensor):
            return
        if not (tensor.is_floating_point() or "float8" in str(tensor.dtype)):
            return
        key = (int(tensor.data_ptr()), int(tensor.numel()), str(tensor.dtype))
        if key in seen:
            return
        seen.add(key)
        checked += 1
        st = _tensor_stats(tensor)
        if st["nan"] > 0 or st["inf"] > 0:
            bad.append((full_name, st))

    for name, p in model.named_parameters():
        _check_tensor(name, p)
        sf = getattr(p, "sf", None)
        if isinstance(sf, torch.Tensor):
            if sf.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                _check_tensor(f"{name}.sf", sf)
            elif sf.dtype == torch.int32:
                key = (int(sf.data_ptr()), int(sf.numel()), "int32_sf")
                if key not in seen:
                    seen.add(key)
                    checked += 1
                    flat = sf.detach().reshape(-1)
                    ff_cnt = 0
                    for start in range(0, int(flat.numel()), _CHUNK_ELEMS // 4):
                        u8 = flat[start : start + _CHUNK_ELEMS // 4].contiguous().view(torch.uint8).cpu()
                        ff_cnt += int((u8 == 0xFF).sum().item())
                    if ff_cnt > 0:
                        bad.append(
                            (
                                f"{name}.sf",
                                {
                                    "shape": tuple(int(d) for d in sf.shape),
                                    "dtype": "int32(ue8m0_bytes)",
                                    "numel": int(sf.numel()),
                                    "nan": ff_cnt,
                                    "inf": 0,
                                    "absmax": None,
                                    "mean_abs": None,
                                },
                            )
                        )
    for name, b in model.named_buffers():
        _check_tensor(name, b)
    for mod_name, mod in model.named_modules():
        for attr in ("hc_attn", "hc_attn_fn", "hc_attn_scale", "hc_ffn", "hc_ffn_fn", "hc_ffn_scale", "wv_weight"):
            val = getattr(mod, attr, None)
            if isinstance(val, torch.Tensor):
                _check_tensor(f"{mod_name}.{attr}" if mod_name else attr, val)

    print(f"[ALIGN_PARAM_AUDIT] checked={checked} bad_params={len(bad)}", file=sys.stderr, flush=True)
    for full_name, st in bad[:25]:
        print(
            f"[ALIGN_PARAM_BAD] {full_name} shape={st['shape']} dtype={st['dtype']} "
            f"nan={st['nan']} inf={st['inf']} absmax={st['absmax']}",
            file=sys.stderr,
            flush=True,
        )
    return {"checked": checked, "bad": bad}


def install_nan_hooks(model: torch.nn.Module) -> dict[str, Any]:
    """Attach non-intrusive forward pre/post hooks to locate the first NaN/Inf boundary."""
    state: dict[str, Any] = {
        "first_bad_tag": None,
        "first_bad_layer": None,
        "prev_clean": None,
        "passes": 0,
        "done": False,
        "handles": [],
    }

    def _record(tag: str, layer_idx: int | None, payload: Any, always_print: bool = False) -> None:
        if state["done"]:
            return
        first_l = state["first_bad_layer"]
        if first_l is not None and layer_idx is not None and layer_idx > first_l:
            return
        pairs = _unwrap(payload)
        if not pairs:
            return
        stats_list = [(n, _tensor_stats(t)) for n, t in pairs]
        has_bad = any(st["nan"] > 0 or st["inf"] > 0 for _, st in stats_list)
        summary = _fmt_stats(stats_list)
        if has_bad and state["first_bad_tag"] is None:
            state["first_bad_tag"] = tag
            state["first_bad_layer"] = layer_idx if layer_idx is not None else -1
            if state["prev_clean"] is not None:
                print(f"[ALIGN_PREV_CLEAN] {state['prev_clean']}", file=sys.stderr, flush=True)
            print(f"[ALIGN_FIRST_BAD] {tag} {summary}", file=sys.stderr, flush=True)
        elif has_bad or always_print or layer_idx in (0, 1) or (first_l is not None and layer_idx == first_l):
            print(f"[ALIGN] {tag} {summary}", file=sys.stderr, flush=True)
        if not has_bad and state["first_bad_tag"] is None:
            state["prev_clean"] = f"{tag} {summary}"

    inner = getattr(model, "model", model)
    embed = getattr(inner, "embed_tokens", None)
    if embed is not None:
        state["handles"].append(
            embed.register_forward_hook(lambda _m, _inp, out: _record("embed_tokens.post", None, out, always_print=True))
        )

    def _pre_hook(tag: str, idx: int | None):
        def _fn(_m: Any, args: Any, kwargs: Any) -> None:
            _record(tag, idx, (args, kwargs))

        return _fn

    detail_full = os.environ.get("DEEPINFER_MUSA_ALIGN_FULL") == "1"
    detail_layers = {0, 1}
    extra_layer = os.environ.get("DEEPINFER_MUSA_ALIGN_DETAIL_LAYER")
    if extra_layer:
        detail_layers.update(int(tok) for tok in extra_layer.split(",") if tok.strip().isdigit())

    def _layer_post(idx: int, is_detail: bool):
        def _fn(_m: Any, _inp: Any, out: Any) -> None:
            if state["done"]:
                return
            if not is_detail and isinstance(out, (tuple, list)) and len(out) > 0 and isinstance(out[0], torch.Tensor):
                # Audit only the primary hidden output on non-detail layers to avoid copying 4-way
                # HC residuals to CPU on all 43 layers unless a bad layer triggers fallback.
                st0 = _tensor_stats(out[0])
                if st0["nan"] == 0 and st0["inf"] == 0:
                    _record(f"L{idx}.post", idx, out[0], always_print=True)
                    return
            _record(f"L{idx}.post", idx, out, always_print=True)

        return _fn

    layers = getattr(inner, "layers", [])
    for i, layer in enumerate(layers):
        is_detail = detail_full or (i in detail_layers)
        if is_detail:
            state["handles"].append(layer.register_forward_pre_hook(_pre_hook(f"L{i}.pre", i), with_kwargs=True))
            engram = getattr(layer, "engram", None)
            if engram is not None:
                state["handles"].append(engram.register_forward_pre_hook(_pre_hook(f"L{i}.engram.pre", i), with_kwargs=True))
                state["handles"].append(
                    engram.register_forward_hook(lambda _m, _inp, out, idx=i: _record(f"L{idx}.engram.post", idx, out))
                )
            attn = getattr(layer, "self_attn", None)
            if attn is not None:
                state["handles"].append(attn.register_forward_pre_hook(_pre_hook(f"L{i}.self_attn.pre", i), with_kwargs=True))
                for cname, child in attn.named_children():
                    state["handles"].append(
                        child.register_forward_hook(
                            lambda _m, _inp, out, idx=i, cn=cname: _record(f"L{idx}.self_attn.{cn}.post", idx, out)
                        )
                    )
                state["handles"].append(
                    attn.register_forward_hook(lambda _m, _inp, out, idx=i: _record(f"L{idx}.self_attn.post", idx, out))
                )
            mlp = getattr(layer, "mlp", None)
            if mlp is not None:
                state["handles"].append(mlp.register_forward_pre_hook(_pre_hook(f"L{i}.mlp.pre", i), with_kwargs=True))
                for cname, child in mlp.named_children():
                    state["handles"].append(
                        child.register_forward_hook(
                            lambda _m, _inp, out, idx=i, cn=cname: _record(f"L{idx}.mlp.{cn}.post", idx, out)
                        )
                    )
                state["handles"].append(
                    mlp.register_forward_hook(lambda _m, _inp, out, idx=i: _record(f"L{idx}.mlp.post", idx, out))
                )
        state["handles"].append(layer.register_forward_hook(_layer_post(i, is_detail)))

    for attr in ("hc_head", "output_norm"):
        mod = getattr(inner, attr, None)
        if mod is not None:
            state["handles"].append(
                mod.register_forward_hook(lambda _m, _inp, out, a=attr: _record(f"{a}.post", None, out, always_print=True))
            )

    def _model_post(_m: Any, _inp: Any, out: Any) -> None:
        _record("model_out.post", None, out, always_print=True)
        state["passes"] += 1
        max_passes = int(os.environ.get("DEEPINFER_MUSA_ALIGN_MAX_PASSES", "2"))
        if state["first_bad_tag"] is not None or state["passes"] >= max_passes:
            state["done"] = True

    state["handles"].append(model.register_forward_hook(_model_post))
    return state


def install_on_model_runner(rank: int) -> None:
    """Wrap ``ModelRunner.load_model`` on rank 0 when ``DEEPINFER_MUSA_ALIGN_NAN=1``."""
    global _PATCHED
    if rank != 0 or os.environ.get("DEEPINFER_MUSA_ALIGN_NAN") != "1" or _PATCHED:
        return
    from deepinfer.worker.model_runner import ModelRunner

    orig_load = ModelRunner.load_model

    def _wrapped_load_model(self: Any, skip_load: bool = False) -> None:
        orig_load(self, skip_load=skip_load)
        if self.model is not None:
            audit_model_parameters(self.model)
            self._musa_align_state = install_nan_hooks(self.model)

    ModelRunner.load_model = _wrapped_load_model
    _PATCHED = True
