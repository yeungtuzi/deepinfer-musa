# SPDX-License-Identifier: Apache-2.0
"""Unit tests for ``deepinfer.musa_ops.step_profiler``."""
from __future__ import annotations

import time
from types import SimpleNamespace

import pytest


def test_step_profiler_nested_excl_vs_incl():
    from deepinfer.musa_ops.step_profiler import StepProfiler

    prof = StepProfiler()
    prof.sync = False
    prof.enabled = True
    prof.set_phase("decode")
    prof.count_step()

    def leaf():
        time.sleep(0.015)

    def parent():
        time.sleep(0.005)
        w_leaf()

    w_leaf = prof.wrap_fn(leaf, "leaf")
    w_parent = prof.wrap_fn(parent, "parent")

    with prof.scope("worker.execute_model_step"):
        w_parent()

    rep = prof.report_dict("decode")
    by_op = {r["op"]: r for r in rep["ops"]}
    assert rep["steps"] == 1
    assert by_op["leaf"]["excl_ms"] >= 12.0
    assert by_op["parent"]["incl_ms"] > by_op["leaf"]["incl_ms"]
    assert by_op["parent"]["excl_ms"] < by_op["leaf"]["excl_ms"]
    assert abs(by_op["worker.execute_model_step"]["excl_ms"]) < 2.0
    table = prof.format_table("decode")
    assert "leaf" in table and "STEP PROFILE phase=decode" in table


def test_install_uninstall_idempotent_and_restores():
    from deepinfer.musa_ops import patch_imports
    from deepinfer.musa_ops.shims import deep_gemm_shim, tile_kernels_mhc_shim
    from deepinfer.musa_ops.step_profiler import StepProfiler

    patch_imports.install_shims(force=True)
    orig_bf16 = deep_gemm_shim.bf16_gemm_nt
    orig_mhc = tile_kernels_mhc_shim.mhc_post_fwd

    prof = StepProfiler()
    prof.install(enable=True, sync=False)
    prof.install(enable=True, sync=False)  # idempotent
    assert deep_gemm_shim.bf16_gemm_nt is not orig_bf16
    assert tile_kernels_mhc_shim.mhc_post_fwd is not orig_mhc
    import deep_gemm
    assert deep_gemm.bf16_gemm_nt is deep_gemm_shim.bf16_gemm_nt

    prof.uninstall()
    assert deep_gemm_shim.bf16_gemm_nt is orig_bf16
    assert tile_kernels_mhc_shim.mhc_post_fwd is orig_mhc
    assert deep_gemm.bf16_gemm_nt is orig_bf16


def test_wrap_llm_phase_routing():
    from deepinfer.musa_ops.step_profiler import StepProfiler

    prof = StepProfiler()
    prof.sync = False
    prof.enabled = True

    class FakeWorker:
        def execute_model_step(self, is_prompt, is_placeholder):
            return (is_prompt, is_placeholder)

    worker = FakeWorker()
    fake_llm = SimpleNamespace(llm_engine=SimpleNamespace(driver_worker=worker))
    prof.wrap_llm(fake_llm)
    assert worker.execute_model_step(True, False) == (True, False)
    assert worker.execute_model_step(False, False) == (False, False)
    assert prof.report_dict("prefill")["steps"] == 1
    assert prof.report_dict("decode")["steps"] == 1
    prof.uninstall()
