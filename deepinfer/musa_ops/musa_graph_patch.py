# SPDX-License-Identifier: Apache-2.0
"""MUSA Graph capture & HostEngramBuffer static-prefetch patch (zero upstream edits)."""
from __future__ import annotations

import functools
import logging
import os
from typing import Any

import torch

logger = logging.getLogger(__name__)
_INSTALLED = False

_FP4_LUT_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def _patch_fp4_unpack_capture_safe() -> None:
    """Replace ``tile_kernels.quant.common.unpack_from_e2m1fn_x2`` with a LUT gather.

    The original builds scalar tensors with ``torch.tensor(..., device=n.device)`` (host copy), which MUSA
    rejects inside graph capture (``operation not permitted when stream is capturing``). The LUT is cached
    per device and is first built on the (eager) warmup call.
    """
    try:
        from tile_kernels.quant import common as tk_common
    except Exception as exc:  # pragma: no cover - partial environments
        logger.debug("tile_kernels fp4 unpack patch skipped: %s", exc)
        return
    if getattr(tk_common, "_musa_capture_safe_fp4_unpack", False):
        return
    lut_cache: dict = {}

    def _lut(device: torch.device) -> torch.Tensor:
        t = lut_cache.get(device)
        if t is None:
            t = torch.tensor(_FP4_LUT_VALUES, dtype=torch.float32, device=device)
            lut_cache[device] = t
        return t

    def unpack_from_e2m1fn_x2(x: torch.Tensor, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
        lut = _lut(x.device)
        lo = lut[(x & 0x0F).to(torch.int64)]
        hi = lut[((x >> 4) & 0x0F).to(torch.int64)]
        y = torch.stack([lo, hi], dim=-1).reshape(*x.shape[:-1], x.shape[-1] * 2)
        return y.to(out_dtype)

    tk_common.unpack_from_e2m1fn_x2 = unpack_from_e2m1fn_x2
    tk_common._musa_capture_safe_fp4_unpack = True
    # NOTE: `tile_kernels.torch.cast` is also re-exported as the *function* `cast`, so get the module from
    # sys.modules (never `from tile_kernels.torch import cast`).
    import sys as _sys

    try:
        import tile_kernels.torch.cast  # noqa: F401  (ensures the module is loaded)
    except Exception:  # pragma: no cover
        pass
    tk_cast = _sys.modules.get("tile_kernels.torch.cast")
    if tk_cast is not None:
        tk_cast.unpack_from_e2m1fn_x2 = unpack_from_e2m1fn_x2


def install() -> None:
    """Wrap ``CudaGraphRunner.{capture,replay}`` to pre-allocate and prefetch host Engram tables."""
    global _INSTALLED
    if _INSTALLED:
        return
    _patch_fp4_unpack_capture_safe()
    try:
        from deepinfer.worker.cuda_graph_runner import CudaGraphRunner
    except Exception as exc:  # pragma: no cover - partial environments
        logger.debug("musa_graph_patch skipped: %s", exc)
        return

    if getattr(CudaGraphRunner.capture, "_musa_graph_patched", False):
        _INSTALLED = True
        return

    try:
        from deepinfer.timer import CUDAGraphTimer

        # MUSA `_C.graph_timer` rejects capture_external=True (PRB-07); match C++ `supported() -> false`.
        CUDAGraphTimer.supported = staticmethod(lambda: False)  # type: ignore[method-assign]
    except Exception as exc:  # pragma: no cover - partial environments
        logger.debug("musa_graph_patch CUDAGraphTimer patch skipped: %s", exc)

    orig_capture = CudaGraphRunner.capture
    orig_replay = CudaGraphRunner.replay

    @functools.wraps(orig_capture)
    def _capture_wrap(
        self: Any,
        model: Any,
        kv_caches: Any,
        prepare_input_fn: Any,
        padding_seq_metadata: Any,
    ) -> Any:
        inner = getattr(model, "model", model)
        engram_rt = getattr(inner, "engram_runtime", None)
        engram_buf = getattr(engram_rt, "_buffer", None) if engram_rt is not None else None
        self._musa_orig_max_batch_size = int(getattr(self, "max_batch_size", 0))
        if (
            os.environ.get("DEEPINFER_MUSA_MEGA_MOE", "1") != "0"
            and getattr(self, "batch_sizes", None)
            and any(int(b) > 128 for b in self.batch_sizes)
        ):
            filtered = [int(b) for b in self.batch_sizes if int(b) <= 128]
            if not filtered:
                filtered = [1]
            if filtered[-1] < 128:
                filtered.append(128)
            self.batch_sizes = filtered
            self.max_batch_size = filtered[-1]
            logger.info(
                "MUSA graph capture capped main batch_sizes to <=128 (orig_max=%d -> %s)",
                self._musa_orig_max_batch_size,
                self.batch_sizes,
            )
        if engram_buf is not None:
            self._musa_engram_buf = engram_buf
            self._musa_engram_mult = inner.ngram_multipliers.detach().cpu()
            self._musa_engram_vocab = inner.ngram_vocab_sizes.detach().cpu()
            self._musa_engram_off = inner.ngram_offsets.detach().cpu()
            engram_buf._capturing_warmup = True
        else:
            self._musa_engram_buf = None
        try:
            return orig_capture(self, model, kv_caches, prepare_input_fn, padding_seq_metadata)
        finally:
            if engram_buf is not None:
                engram_buf._capturing_warmup = False

    @functools.wraps(orig_replay)
    def _replay_wrap(self: Any, cuda_graph_data: Any) -> Any:
        buf = getattr(self, "_musa_engram_buf", None)
        src_meta = getattr(cuda_graph_data, "input_metadata_source", None)
        if buf is not None and src_meta is not None:
            ng = getattr(src_meta, "ngram_token_ids", None)
            if ng is not None:
                from deepinfer.musa_ops import step_profiler
                from deepinfer.musa_ops.shims import tile_kernels_mhc_shim

                def _prefetch() -> None:
                    ng_cpu = ng if ng.device.type == "cpu" else ng.detach().cpu()
                    img_m = getattr(src_meta, "images_seq_mask", None)
                    img_cpu = None if img_m is None else (img_m if img_m.device.type == "cpu" else img_m.detach().cpu())
                    hashes_cpu = tile_kernels_mhc_shim.engram_hash(
                        ng_cpu,
                        self._musa_engram_mult,
                        self._musa_engram_vocab,
                        self._musa_engram_off,
                        img_cpu,
                    )
                    dev = cuda_graph_data.input_metadata_device.input_ids.device
                    buf.prefetch_graph_static(hashes_cpu, dev)

                prof = step_profiler.PROFILER
                if prof.enabled and not (hasattr(torch, "musa") and torch.musa.is_current_stream_capturing()):
                    with prof.scope("engram.fetch_stage"):
                        _prefetch()
                else:
                    _prefetch()
        return orig_replay(self, cuda_graph_data)

    _capture_wrap._musa_graph_patched = True  # type: ignore[attr-defined]
    _replay_wrap._musa_graph_patched = True  # type: ignore[attr-defined]
    CudaGraphRunner.capture = _capture_wrap  # type: ignore[method-assign]
    CudaGraphRunner.replay = _replay_wrap  # type: ignore[method-assign]

    try:
        from deepinfer.worker.dflash_cuda_graph_runner import DFlashCudaGraphRunner

        if not getattr(DFlashCudaGraphRunner.capture, "_musa_dflash_cap_patched", False):
            orig_dflash_capture = DFlashCudaGraphRunner.capture

            @functools.wraps(orig_dflash_capture)
            def _dflash_capture_wrap(
                self: Any,
                module: Any,
                nextn_kv_caches: Any,
                main_input_metadata: Any,
                graph_memory_pool: Any,
                graph_stream: Any,
            ) -> Any:
                self._musa_orig_max_num_seqs = int(getattr(self, "max_num_seqs", 0))
                nextn = max(1, int(getattr(module, "max_MTP_value", 1)))
                max_dflash_seqs = max(1, 128 // nextn)
                if (
                    os.environ.get("DEEPINFER_MUSA_MEGA_MOE", "1") != "0"
                    and getattr(self, "batch_sizes", None)
                    and any(int(b) > max_dflash_seqs for b in self.batch_sizes)
                ):
                    filtered = [int(b) for b in self.batch_sizes if int(b) <= max_dflash_seqs]
                    if not filtered:
                        filtered = [1]
                    self.batch_sizes = filtered
                    logger.info(
                        "MUSA graph capture capped DFlash batch_sizes to <=%d (nextn=%d -> %s)",
                        max_dflash_seqs,
                        nextn,
                        self.batch_sizes,
                    )
                return orig_dflash_capture(
                    self,
                    module,
                    nextn_kv_caches,
                    main_input_metadata,
                    graph_memory_pool,
                    graph_stream,
                )

            _dflash_capture_wrap._musa_dflash_cap_patched = True  # type: ignore[attr-defined]
            DFlashCudaGraphRunner.capture = _dflash_capture_wrap  # type: ignore[method-assign]
    except Exception as exc:
        logger.debug("musa_graph_patch DFlashCudaGraphRunner.capture skipped: %s", exc)

    # Enforce monotonic decode_perf_curve for MTP_VARLEN so zero-confidence states cleanly select seqlen_q=1,
    # and optionally enable EP-unanimous high-concurrency DFlash draft bypass.
    try:
        from deepinfer.worker.model_runner import ModelRunner

        if not getattr(ModelRunner.profile_decode_perf, "_musa_varlen_patched", False):
            orig_prof = ModelRunner.profile_decode_perf

            @functools.wraps(orig_prof)
            def _prof_wrap(self: Any) -> list[tuple[int, float]]:
                curve = orig_prof(self)
                if not curve:
                    return curve
                mono: list[tuple[int, float]] = []
                prev_ms = 0.0
                for bsz, ms in curve:
                    ms_f = float(ms)
                    if mono and ms_f <= prev_ms:
                        ms_f = prev_ms + 1e-4
                    mono.append((int(bsz), ms_f))
                    prev_ms = ms_f
                return mono

            _prof_wrap._musa_varlen_patched = True  # type: ignore[attr-defined]
            ModelRunner.profile_decode_perf = _prof_wrap  # type: ignore[method-assign]
    except Exception as exc:
        logger.debug("musa_graph_patch profile_decode_perf skipped: %s", exc)

    try:
        import os
        import torch.distributed as dist
        from deepinfer.model_executor.parallel_utils.parallel_state import PG
        from deepinfer.worker.worker import Worker

        if not getattr(Worker.execute_model_step, "_musa_mega_guard_patched", False):
            orig_worker_exec = Worker.execute_model_step

            @functools.wraps(orig_worker_exec)
            def _worker_exec_wrap(self: Any, *args: Any, **kwargs: Any) -> Any:
                is_prompt = kwargs["is_prompt"] if "is_prompt" in kwargs else args[0]
                is_placeholder = kwargs["is_placeholder"] if "is_placeholder" in kwargs else args[1]
                seq_metadata_list = kwargs["seq_metadata_list"] if "seq_metadata_list" in kwargs else args[2]
                scheduler_outputs = (
                    kwargs["scheduler_outputs"]
                    if "scheduler_outputs" in kwargs
                    else (args[3] if len(args) > 3 else None)
                )
                mr = self.model_runner
                cg = getattr(mr, "cuda_graph_runner", None)
                bs_list = getattr(cg, "batch_sizes", None) if cg is not None else None
                mega_off = os.environ.get("DEEPINFER_MUSA_MEGA_MOE", "1") == "0"
                orig_max_bs = int(getattr(cg, "_musa_orig_max_batch_size", bs_list[-1])) if bs_list else 0
                sched_cfg = getattr(mr, "scheduler_config", None)
                sched_max_q = int(getattr(sched_cfg, "max_num_seqs", 0)) * (1 + int(getattr(mr, "nextn", 0)))
                need_guard = (
                    not is_prompt
                    and getattr(mr, "use_cuda_graph", False)
                    and bs_list is not None
                    and len(bs_list) > 0
                    and (max(int(bs_list[-1]), orig_max_bs, sched_max_q) > 128 or mega_off)
                )
                if need_guard:
                    cpu_ep = getattr(PG, "cpu_ep_in_dp", None)
                    ep_grp = PG.expert_parallel_group() if hasattr(PG, "expert_parallel_group") else None
                    if (
                        cpu_ep is not None
                        and ep_grp is not None
                        and cpu_ep.size() == ep_grp.size()
                        and cpu_ep.size() > 1
                    ):
                        if mega_off:
                            force_eager = True
                        else:
                            if is_placeholder:
                                local_q = 1
                            elif scheduler_outputs is not None:
                                local_q = int(scheduler_outputs.num_batched_tokens)
                            else:
                                local_q = sum(int(s.seqlen_q) for s in seq_metadata_list)
                            padded_q = (
                                int(cg.select(local_q)[0])
                                if local_q <= int(bs_list[-1])
                                else int(bs_list[-1]) + 1
                            )
                            q_cpu = torch.tensor([padded_q], dtype=torch.int32, device="cpu")
                            dist.all_reduce(q_cpu, op=dist.ReduceOp.MAX, group=cpu_ep)
                            force_eager = int(q_cpu.item()) > 128
                        if force_eager:
                            mr.use_cuda_graph = False
                            try:
                                return orig_worker_exec(self, *args, **kwargs)
                            finally:
                                mr.use_cuda_graph = True
                return orig_worker_exec(self, *args, **kwargs)

            _worker_exec_wrap._musa_mega_guard_patched = True  # type: ignore[attr-defined]
            Worker.execute_model_step = _worker_exec_wrap  # type: ignore[method-assign]
    except Exception as exc:
        logger.debug("musa_graph_patch Worker.execute_model_step guard skipped: %s", exc)

    try:
        import os
        import torch.distributed as dist
        from deepinfer import envs
        from deepinfer.model_executor.models.mtp.dflash import DFlash
        from deepinfer.model_executor.parallel_utils.parallel_state import PG
        from deepinfer.sequence import MTPPredictInfo

        if not getattr(DFlash.decode_forward, "_musa_dflash_bypass_patched", False):
            orig_dflash_decode = DFlash.decode_forward

            @functools.wraps(orig_dflash_decode)
            def _dflash_decode_wrap(
                self: Any,
                main_input_metadata: Any,
                nextn_kv_caches: Any,
                decode_input: Any,
            ) -> Any:
                max_local_seqs = int(os.environ.get("DEEPINFER_MUSA_DFLASH_MAX_LOCAL_SEQS", "0"))
                dgr = getattr(self, "decode_graph_runner", None)
                dflash_bs_list = getattr(dgr, "batch_sizes", None) if dgr is not None else None
                mega_off = os.environ.get("DEEPINFER_MUSA_MEGA_MOE", "1") == "0"
                nextn = int(self.max_MTP_value)
                orig_max_seqs = (
                    int(getattr(dgr, "_musa_orig_max_num_seqs", getattr(dgr, "max_num_seqs", 0)))
                    if dgr is not None
                    else 0
                )
                bypass_active = bool(max_local_seqs > 0 and envs.DEEPINFER_ENABLE_MTP_VARLEN)
                mega_guard_active = bool(
                    dflash_bs_list is not None
                    and len(dflash_bs_list) > 0
                    and (max(int(dflash_bs_list[-1]), orig_max_seqs) * nextn > 128 or mega_off)
                )
                if (bypass_active or mega_guard_active) and not (
                    hasattr(torch, "musa") and torch.musa.is_current_stream_capturing()
                ):
                    req_cnt = int(decode_input.req_cnt)
                    global_max = req_cnt
                    cpu_ep = getattr(PG, "cpu_ep_in_dp", None)
                    ep_grp = PG.expert_parallel_group() if hasattr(PG, "expert_parallel_group") else None
                    if (
                        cpu_ep is not None
                        and ep_grp is not None
                        and cpu_ep.size() == ep_grp.size()
                        and cpu_ep.size() > 1
                    ):
                        cnt_cpu = torch.tensor([req_cnt], dtype=torch.int32, device="cpu")
                        dist.all_reduce(cnt_cpu, op=dist.ReduceOp.MAX, group=cpu_ep)
                        global_max = int(cnt_cpu.item())
                    if bypass_active and global_max > max_local_seqs:
                        if decode_input.driver is None:
                            return None
                        dev = decode_input.first_token_positions.device
                        pad_tok = int(self.vocab_size) - 1
                        buf_key = (int(self.vocab_size), nextn, str(dev))
                        cached = getattr(self, "_musa_bypass_bufs", None)
                        max_seqs = max(req_cnt, int(getattr(dgr, "max_num_seqs", req_cnt)))
                        if cached is None or cached[0] != buf_key or int(cached[1].shape[0]) < max_seqs:
                            tok_buf = torch.full((max_seqs, nextn), pad_tok, dtype=torch.int32, device=dev)
                            conf_buf = (
                                torch.zeros((max_seqs, nextn), dtype=torch.float32, device=dev)
                                if self.enable_confidence
                                else None
                            )
                            self._musa_bypass_bufs = (buf_key, tok_buf, conf_buf)
                        _, tok_buf, conf_buf = self._musa_bypass_bufs
                        return MTPPredictInfo(
                            token_ids=tok_buf[:req_cnt],
                            confidence_rates=conf_buf[:req_cnt] if conf_buf is not None else None,
                        )
                    if mega_guard_active and dgr is not None:
                        if mega_off or global_max > int(dflash_bs_list[-1]) or (int(dgr.select(global_max)[0]) * nextn > 128):
                            return self.run_drafts(main_input_metadata, decode_input, nextn_kv_caches)
                return orig_dflash_decode(self, main_input_metadata, nextn_kv_caches, decode_input)

            _dflash_decode_wrap._musa_dflash_bypass_patched = True  # type: ignore[attr-defined]
            DFlash.decode_forward = _dflash_decode_wrap  # type: ignore[method-assign]
    except Exception as exc:
        logger.debug("musa_graph_patch dflash bypass skipped: %s", exc)

    _INSTALLED = True
