"""``deep_select.interface`` node: the only symbol upstream imports (``topk``)."""

from deepinfer.musa_ops.shims.deep_select_shim import topk as topk

__all__ = ["topk"]
