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
    "gather_engram_tokens_zos_tl",
    "replace_input_embeds_tl",
    "rgb_pad_to_patches_tl",
    "batch_downsample_tl",
    "prepare_cp_mirror_tl",
    "yoco_cp_boundary_fused_tl",
)

for _n in _STUB_NAMES:
    globals()[_n] = _unavailable(_n)
