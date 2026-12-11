"""Tests for T12b EP8 hybrid weight residency loader on MUSA."""
from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

import pytest
import torch

from deepinfer.musa_ops.hybrid_weight_loader import (
    DEFAULT_MODEL_DIR,
    GpuBudgetExceededError,
    MusaHybridWeightLoader,
)

MODEL_EXISTS = Path(DEFAULT_MODEL_DIR, "model.safetensors.index.json").is_file()
HAS_MUSA = hasattr(torch, "musa") and torch.musa.is_available()
GIB = float(1 << 30)


@pytest.mark.skipif(not MODEL_EXISTS, reason="DeepSeek-V4.1-Flash-1017 checkpoint not present")
def test_dry_run_ep8_matches_t3c_ledger() -> None:
    loader = MusaHybridWeightLoader(DEFAULT_MODEL_DIR, world_size=8, rank=0)
    plan = loader.plan()
    assert sum(plan.count_by_cat.values()) == 96085
    assert abs(plan.full_bytes / GIB - 475.241) < 0.05
    assert abs(plan.gpu_by_cat["routed_experts"] / GIB - 33.618) < 0.05
    assert abs(plan.gpu_by_cat["mtp_experts"] / GIB - 0.840) < 0.02
    assert abs(plan.gpu_bytes / GIB - 45.197) < 0.1
    assert abs(plan.host_bytes / GIB - 23.604) < 0.1
    assert plan.engram_layers == [1, 14]
    loader.check_budget(plan)

    # Disjoint union of expert indices across ranks 0..7 covers 0..383 on layer 0.
    seen: set[int] = set()
    for r in range(8):
        p = MusaHybridWeightLoader(DEFAULT_MODEL_DIR, world_size=8, rank=r).plan()
        l0 = {sp.expert_id for sp in p.specs if sp.residency == "gpu_expert" and sp.layer_id == 0}
        assert len(l0) == 48
        assert seen.isdisjoint(l0)
        seen.update(l0)
    assert seen == set(range(384))


@pytest.mark.skipif(not MODEL_EXISTS, reason="DeepSeek-V4.1-Flash-1017 checkpoint not present")
def test_gpu_budget_guardrail() -> None:
    p1 = MusaHybridWeightLoader(DEFAULT_MODEL_DIR, world_size=1, rank=0)
    plan1 = p1.plan()
    with pytest.raises(GpuBudgetExceededError, match="routed_experts="):
        p1.check_budget(plan1)

    p8 = MusaHybridWeightLoader(DEFAULT_MODEL_DIR, world_size=8, rank=0, gpu_budget_gib=10.0)
    plan8 = p8.plan()
    with pytest.raises(GpuBudgetExceededError, match="exceeds budget|GPU .* > budget"):
        p8.check_budget(plan8)


@pytest.mark.skipif(not MODEL_EXISTS, reason="DeepSeek-V4.1-Flash-1017 checkpoint not present")
def test_debug_layers_2_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEEPINFER_MUSA_DEBUG_LAYERS", "2")
    loader = MusaHybridWeightLoader(DEFAULT_MODEL_DIR, world_size=8, rank=0)
    plan = loader.plan()
    assert plan.debug_layers == 2
    assert plan.engram_layers == [1]
    assert "layers.2.attn.wq_a.weight" in plan.dense_meta
    assert "layers.14.engram.embed.weight" in plan.dense_meta
    assert all(sp.layer_id in (None, 0, 1) for sp in plan.specs if sp.residency == "gpu_expert")


@pytest.mark.skipif(not (MODEL_EXISTS and HAS_MUSA), reason="Requires checkpoint and MUSA GPU")
def test_real_load_2_layers_and_md5_verify() -> None:
    loader = MusaHybridWeightLoader(
        DEFAULT_MODEL_DIR,
        world_size=8,
        rank=0,
        device="musa:0",
        debug_layers=2,
        load_engram=False,
    )
    res = loader.load()
    plan = res["plan"]
    tensors = res["gpu_tensors"]
    try:
        assert tensors["layers.0.ffn.experts.0.w1.weight"].dtype == torch.int8
        assert tensors["layers.0.ffn.experts.0.w1.scale"].dtype == getattr(torch, "float8_e8m0fnu", torch.uint8)
        assert res["stats"]["gpu_alloc_bytes"] >= plan.gpu_bytes
        samples = loader.verify_samples(tensors, plan, n_samples=8)
        assert len(samples) == 8
        assert all(s["ok"] for s in samples), f"Sample mismatch: {samples}"
    finally:
        tensors.clear()
        torch.musa.empty_cache()


def test_model_loader_musa_hook_wiring() -> None:
    import deepinfer.model_executor.model_loader as ml
    from deepinfer.platform import PlatformEnum

    fake_plat = mock.Mock(enum=PlatformEnum.MUSA)
    with mock.patch("deepinfer.platform.get_platform", return_value=fake_plat), mock.patch(
        "deepinfer.musa_ops.hybrid_weight_loader.load_hf_checkpoint_musa"
    ) as hook:
        gpt = mock.Mock()
        cov = mock.Mock()
        ml.load_hf_checkpoint(gpt, hf_dir=Path("/tmp/model"), hf_coverage=cov)
        hook.assert_called_once_with(gpt, hf_dir=Path("/tmp/model"), hf_coverage=cov)
