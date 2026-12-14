# SPDX-License-Identifier: Apache-2.0
"""Lightweight hierarchical MUSA step/operator profiler for P5/P7 optimization.

Measures both inclusive (``incl_ms``) and exclusive/self (``excl_ms``) latencies across
MUSA shims, ``tilelang_ops/musa`` kernels, EP communication, and Engram host fetches.
When ``DEEPINFER_MUSA_PROFILE_SYNC=1``, issues ``torch.musa.synchronize()`` on frame
boundaries so async GPU launches are attributed to the exact calling op.

Disabled by default; zero overhead unless ``install()`` is explicitly invoked.
"""
from __future__ import annotations

import contextlib
import functools
import importlib
import os
import sys
import time
from collections import defaultdict
from typing import Any

import torch


def _musa_sync(sync: bool) -> None:
    if sync and hasattr(torch, "musa") and torch.musa.is_available():
        torch.musa.synchronize()


class StepProfiler:
    """Call-stack profiler separating inclusive and self time per phase."""

    def __init__(self) -> None:
        self.phase: str = "default"
        self.sync: bool = os.environ.get("DEEPINFER_MUSA_PROFILE_SYNC", "1") == "1"
        self.enabled: bool = False
        self._stack: list[list[Any]] = []
        self._incl: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self._excl: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self._calls: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._steps: dict[str, int] = defaultdict(int)
        self._restores: list[tuple[Any, str, Any]] = []
        self._installed: bool = False

    def reset(self) -> None:
        """Clear accumulated timings and step counters."""
        self._stack.clear()
        self._incl.clear()
        self._excl.clear()
        self._calls.clear()
        self._steps.clear()

    def set_phase(self, phase: str) -> None:
        self.phase = phase

    def count_step(self, phase: str | None = None) -> None:
        self._steps[phase or self.phase] += 1

    @contextlib.contextmanager
    def scope(self, name: str):
        """Time a named scope, subtracting nested child scopes from exclusive time."""
        if not self.enabled:
            yield
            return
        _musa_sync(self.sync)
        frame = [name, time.perf_counter(), 0.0]
        self._stack.append(frame)
        try:
            yield
        finally:
            _musa_sync(self.sync)
            dt = time.perf_counter() - frame[1]
            self._stack.pop()
            self_dt = max(0.0, dt - frame[2])
            ph = self.phase
            self._incl[ph][name] += dt
            self._excl[ph][name] += self_dt
            self._calls[ph][name] += 1
            if self._stack:
                self._stack[-1][2] += dt

    def wrap_fn(self, fn: Any, name: str) -> Any:
        """Return a profiled wrapper preserving function attributes."""
        prof = self

        @functools.wraps(fn)
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            with prof.scope(name):
                return fn(*args, **kwargs)

        _wrapped.__step_profiler_orig__ = fn  # type: ignore[attr-defined]
        return _wrapped

    def _patch_attr(self, obj: Any, attr: str, name: str, wrap_fn_override: Any = None) -> None:
        if obj is None or not hasattr(obj, attr):
            return
        orig = getattr(obj, attr)
        if getattr(orig, "__step_profiler_orig__", None) is not None:
            return
        wrapped = wrap_fn_override(orig, name) if wrap_fn_override is not None else self.wrap_fn(orig, name)
        self._restores.append((obj, attr, orig))
        setattr(obj, attr, wrapped)

    def _patch_factory(self, obj: Any, attr: str, name: str) -> None:
        def _factory_wrap(factory: Any, op_name: str) -> Any:
            prof = self

            @functools.wraps(factory)
            def _wrapped_factory(*args: Any, **kwargs: Any) -> Any:
                kernel = factory(*args, **kwargs)
                if callable(kernel):
                    return prof.wrap_fn(kernel, op_name)
                return kernel

            _wrapped_factory.__step_profiler_orig__ = factory  # type: ignore[attr-defined]
            return _wrapped_factory

        self._patch_attr(obj, attr, name, wrap_fn_override=_factory_wrap)

    def _patch_ep_buffer(self, ep_mod: Any) -> None:
        cls = getattr(ep_mod, "EPBuffer", None)
        if cls is None:
            return
        self._patch_attr(cls, "_dispatch", "deep_ep.dispatch")
        orig_combine = getattr(cls, "combine", None)
        if orig_combine is None or getattr(orig_combine, "__step_profiler_orig__", None) is not None:
            return
        prof = self

        @functools.wraps(orig_combine)
        def _combine_wrap(self_buf: Any, *args: Any, **kwargs: Any) -> Any:
            overlap = orig_combine(self_buf, *args, **kwargs)
            if hasattr(overlap, "_thunk") and callable(overlap._thunk):
                overlap._thunk = prof.wrap_fn(overlap._thunk, "deep_ep.combine")
            return overlap

        _combine_wrap.__step_profiler_orig__ = orig_combine  # type: ignore[attr-defined]
        self._restores.append((cls, "combine", orig_combine))
        setattr(cls, "combine", _combine_wrap)

    def _patch_engram_buffer(self, eng_mod: Any) -> None:
        cls = getattr(eng_mod, "HostEngramBuffer", None)
        if cls is None:
            return
        orig_fetch = getattr(cls, "fetch", None)
        if orig_fetch is None or getattr(orig_fetch, "__step_profiler_orig__", None) is not None:
            return
        prof = self

        @functools.wraps(orig_fetch)
        def _fetch_wrap(self_buf: Any, *args: Any, **kwargs: Any) -> Any:
            with prof.scope("engram.fetch_stage"):
                ret = orig_fetch(self_buf, *args, **kwargs)
            if isinstance(ret, tuple) and len(ret) >= 1 and callable(ret[0]):
                hook = prof.wrap_fn(ret[0], "engram.fetch_hook")
                return (hook, *ret[1:])
            return ret

        _fetch_wrap.__step_profiler_orig__ = orig_fetch  # type: ignore[attr-defined]
        self._restores.append((cls, "fetch", orig_fetch))
        setattr(cls, "fetch", _fetch_wrap)

    def install(self, *, enable: bool = True, sync: bool | None = None) -> None:
        """Instrument all MUSA shims and tilelang_ops entries (idempotent)."""
        if sync is not None:
            self.sync = bool(sync)
        self.enabled = bool(enable)
        if self._installed:
            return

        # Import target modules carefully; register_shims is expected to have run.
        with contextlib.suppress(Exception):
            from deepinfer.musa_ops import patch_imports

            patch_imports.install_shims(force=False)

        with contextlib.suppress(Exception):
            dg = importlib.import_module("deepinfer.musa_ops.shims.deep_gemm_shim")
            for fn_name in (
                "bf16_gemm_nt",
                "fp8_fp4_gemm_nt",
                "m_grouped_fp8_fp4_gemm_nt_contiguous",
                "m_grouped_bf16_gemm_nt_contiguous",
                "tf32_hc_prenorm_gemm",
                "bf16_mega_gate",
                "fp8_einsum",
                "fp8_fp4_mqa_logits",
                "fp8_fp4_sparse_mqa_logits",
                "fp8_fp4_paged_mqa_logits",
                "fp8_fp4_paged_sparse_mqa_logits",
                "get_paged_sparse_mqa_logits_metadata",
                "get_sparse_mqa_logits_metadata",
                "get_paged_mqa_logits_metadata",
            ):
                self._patch_attr(dg, fn_name, f"deep_gemm.{fn_name}")
            if "deep_gemm" in sys.modules:
                dsys = sys.modules["deep_gemm"]
                if dsys is not dg:
                    for fn_name in dir(dg):
                        if hasattr(getattr(dg, fn_name), "__step_profiler_orig__"):
                            self._restores.append((dsys, fn_name, getattr(dsys, fn_name, None)))
                            setattr(dsys, fn_name, getattr(dg, fn_name))

        with contextlib.suppress(Exception):
            ep = importlib.import_module("deepinfer.musa_ops.shims.deep_ep_shim")
            self._patch_ep_buffer(ep)

        with contextlib.suppress(Exception):
            eng = importlib.import_module("deepinfer.musa_ops.shims.engram_buffer")
            self._patch_engram_buffer(eng)

        with contextlib.suppress(Exception):
            fm = importlib.import_module("deepinfer.musa_ops.shims.flash_mla_shim")
            self._patch_attr(fm, "flash_mla_with_kvcache", "flash_mla.with_kvcache")
            self._patch_attr(fm, "flash_mla_sparse_fwd", "flash_mla.sparse_fwd")
            fused_nr = getattr(fm, "fused_norm_rope_attn_rope_cast", None)
            if fused_nr is not None:
                self._patch_attr(fused_nr, "prefill", "flash_mla.fused_nrarc_prefill")
                self._patch_attr(fused_nr, "decode", "flash_mla.fused_nrarc_decode")
                self._patch_attr(fused_nr, "permute_q_b_proj", "flash_mla.permute_q_b_proj")
                self._patch_attr(fused_nr, "permute_wv_proj", "flash_mla.permute_wv_proj")

        with contextlib.suppress(Exception):
            ds = importlib.import_module("deepinfer.musa_ops.shims.deep_select_shim")
            self._patch_attr(ds, "topk", "deep_select.topk")
            if "deep_select.interface" in sys.modules:
                self._patch_attr(sys.modules["deep_select.interface"], "topk", "deep_select.topk")

        with contextlib.suppress(Exception):
            tk = importlib.import_module("deepinfer.musa_ops.shims.tile_kernels_shim")
            for fn_name in ("per_token_cast", "swiglu_forward_and_per_token_cast", "moe_topk_gate", "apply_rotary"):
                self._patch_attr(tk, fn_name, f"tile_kernels.{fn_name}")

        with contextlib.suppress(Exception):
            tkm = importlib.import_module("deepinfer.musa_ops.shims.tile_kernels_mhc_shim")
            for fn_name in (
                "mhc_pre_big_fuse_fwd",
                "mhc_post_fwd",
                "mhc_sinkhorn_fwd",
                "mhc_reduce_partials_and_rmsnorm_fwd",
                "mhc_pre_apply_mix_fwd",
                "mhc_pre_split_mixes_fwd",
                "expand_to_mhc_fwd",
                "mhc_head_compute_mix_fwd",
                "mhc_fn_normw_merge_fwd",
                "engram_gate_fwd",
                "engram_hash",
                "fused_weight",
            ):
                self._patch_attr(tkm, fn_name, f"tile_kernels_mhc.{fn_name}")
            # Also sync submodule mirrors inside sys.modules["tile_kernels.*"]
            for pkg_name, submods in getattr(tkm, "_PACKAGES", {}).items():
                for sub_name, fn_names in submods.items():
                    for mod_key in (f"tile_kernels.{pkg_name}", f"tile_kernels.{pkg_name}.{sub_name}"):
                        mod_obj = sys.modules.get(mod_key)
                        if mod_obj is not None:
                            for fn_name in fn_names:
                                if hasattr(mod_obj, fn_name):
                                    setattr(mod_obj, fn_name, getattr(tkm, fn_name))

        with contextlib.suppress(Exception):
            ops = importlib.import_module("deepinfer.model_executor.layers.tilelang_ops.ops")
            for fac_name in (
                "fused_norm_rope_hadamard_cast_store_kvcache_tl",
                "store_kv_cache_tl",
                "load_paged_kv_cache_tl",
                "compress_and_update_state_decode_tl",
                "compress_and_update_state_prefill_tl",
                "candidate_block_max_tl",
                "get_candidate_compact_lens_tl",
                "restore_candidate_indices_inplace_tl",
                "convert_kv_index_tl",
                "norm_tl",
                "fused_sample_tl",
                "prepare_v4_decode_metadata_tl",
                "copy_block_tables_tl",
                "load_kv_index_tl",
                "gather_tl",
                "kv_index_cat_tl",
                "remap_draft_topk_tl",
                "map_lookup_tl",
                "random_sampling_tl",
                "sum_smaller_probs_tl",
                "detect_outlier_and_abort_tl",
                "expand_sampling_params_tl",
                "prepare_verification_metadata_tl",
                "finalize_verification_tl",
            ):
                self._patch_factory(ops, fac_name, f"tilelang.{fac_name}")
            # Patch routed interface functions from gather_patch as well.
            spec_ops = importlib.import_module("deepinfer.model_executor.layers.tilelang_ops.musa.spec_ops")
            for fn_name in ("gather_input_ids_zos_host", "gather_engram_tokens_zos_host", "get_accept_result_host"):
                self._patch_attr(spec_ops, fn_name, f"tilelang.{fn_name}")

        self._installed = True

    def wrap_llm(self, llm: Any) -> None:
        """Hook driver_worker step entry to classify prefill vs decode and measure total step time."""
        engine = getattr(llm, "llm_engine", None)
        worker = getattr(engine, "driver_worker", None)
        if worker is None:
            executor = getattr(engine, "model_executor", None)
            worker = getattr(executor, "driver_worker", None)
        if worker is None:
            return
        prof = self
        if hasattr(worker, "execute_model_step"):
            orig_step = worker.execute_model_step
            if getattr(orig_step, "__step_profiler_orig__", None) is None:

                @functools.wraps(orig_step)
                def _step_wrap(is_prompt: bool, is_placeholder: bool, *args: Any, **kwargs: Any) -> Any:
                    prev_phase = prof.phase
                    ph = "placeholder" if is_placeholder else ("prefill" if is_prompt else "decode")
                    prof.set_phase(ph)
                    if prof.enabled:
                        prof.count_step(ph)
                    try:
                        with prof.scope("worker.execute_model_step"):
                            return orig_step(is_prompt, is_placeholder, *args, **kwargs)
                    finally:
                        prof.set_phase(prev_phase)

                _step_wrap.__step_profiler_orig__ = orig_step  # type: ignore[attr-defined]
                self._restores.append((worker, "execute_model_step", orig_step))
                worker.execute_model_step = _step_wrap

        runner = getattr(worker, "model_runner", None)
        if runner is not None:
            self._patch_attr(runner, "execute_main_model", "runner.execute_main_model")
            self._patch_attr(runner, "execute_sample", "runner.execute_sample")
            self._patch_attr(runner, "post_process", "runner.post_process")
        if hasattr(worker, "_post_process_step"):
            self._patch_attr(worker, "_post_process_step", "worker.post_process_step")

    def uninstall(self) -> None:
        """Restore every patched attribute."""
        for obj, attr, orig in reversed(self._restores):
            with contextlib.suppress(Exception):
                setattr(obj, attr, orig)
        self._restores.clear()
        self._installed = False
        self.enabled = False

    def report_dict(self, phase: str, top_k: int = 30) -> dict[str, Any]:
        """Return structured per-step breakdown for ``phase``."""
        steps = max(1, int(self._steps.get(phase, 0)))
        incl = self._incl.get(phase, {})
        excl = self._excl.get(phase, {})
        calls = self._calls.get(phase, {})
        step_total_ms = (incl.get("worker.execute_model_step", 0.0) * 1000.0) / steps
        if step_total_ms <= 0.0:
            step_total_ms = sum(excl.values()) * 1000.0 / steps
        rows = []
        for name in sorted(excl, key=lambda k: excl[k], reverse=True):
            ex_ms = (excl[name] * 1000.0) / steps
            in_ms = (incl[name] * 1000.0) / steps
            c = calls[name] / steps
            pct = (100.0 * ex_ms / step_total_ms) if step_total_ms > 0 else 0.0
            rows.append({
                "op": name,
                "calls_per_step": round(c, 2),
                "excl_ms": round(ex_ms, 3),
                "incl_ms": round(in_ms, 3),
                "pct": round(pct, 2),
            })
        return {
            "phase": phase,
            "steps": int(self._steps.get(phase, 0)),
            "step_total_ms": round(step_total_ms, 3),
            "ops": rows[:top_k],
            "all_ops_count": len(rows),
        }

    def format_table(self, phase: str, top_k: int = 25) -> str:
        """Format a readable breakdown table for ``phase``."""
        rep = self.report_dict(phase, top_k=top_k)
        lines = [
            f"=== STEP PROFILE phase={phase} steps={rep['steps']} step_total={rep['step_total_ms']:.2f} ms ===",
            f"{'op':48s} | {'calls':>6s} | {'excl(ms)':>9s} | {'incl(ms)':>9s} | {'%':>6s}",
            "-" * 89,
        ]
        for r in rep["ops"]:
            lines.append(
                f"{r['op']:48s} | {r['calls_per_step']:6.1f} | {r['excl_ms']:9.3f} | {r['incl_ms']:9.3f} | {r['pct']:5.1f}%"
            )
        return "\n".join(lines)


PROFILER = StepProfiler()


def install(*, enable: bool = True, sync: bool | None = None) -> StepProfiler:
    PROFILER.install(enable=enable, sync=sync)
    return PROFILER


def uninstall() -> None:
    PROFILER.uninstall()


__all__ = ["StepProfiler", "PROFILER", "install", "uninstall"]
