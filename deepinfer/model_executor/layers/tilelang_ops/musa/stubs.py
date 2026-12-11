"""Unavailable tilelang_ops stubs raising KernelUnavailableError on MUSA."""

from typing import Any


def _unavailable(name: str) -> Any:
    def _raise(*args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        from deepinfer.model_executor.layers.tilelang_ops.ops import KernelUnavailableError

        raise KernelUnavailableError(f"tilelang_ops backend 'musa' has not implemented {name!r}")

    _raise.__name__ = name
    return _raise


_STUB_NAMES = (
    "compute_seqlens_k_zos_tl",
    "confidence_head_fused_tl",
    "dflash_input_store_tl",
    "copy_dflash_decode_input_tl",
    "fused_sample_tl",
    "gather_engram_tokens_zos_tl",
    "gather_input_ids_zos_tl",
    "load_kv_index_tl",
    "get_fused_dflash_get_input_tl",
    "replace_input_embeds_tl",
    "rgb_pad_to_patches_tl",
    "batch_downsample_tl",
    "norm_tl",
    "detect_outlier_and_abort_tl",
    "prepare_cp_mirror_tl",
    "yoco_cp_boundary_fused_tl",
    "prepare_v4_decode_metadata_tl",
    "copy_block_tables_tl",
    "random_sampling_tl",
    "prepare_verification_metadata_tl",
    "expand_sampling_params_tl",
    "map_lookup_tl",
    "remap_draft_topk_tl",
    "get_accept_result_tl",
    "finalize_verification_tl",
    "compute_seqlens_q_by_confidence_rates_tl",
    "select_state_slice_tl",
    "load_state_to_cache_tl",
    "store_mtp_info_tl",
    "apply_token_bitmask_by_step_inplace_tl",
    "sum_smaller_probs_tl",
    "expand_swa_index_tl",
)

for _n in _STUB_NAMES:
    globals()[_n] = _unavailable(_n)
