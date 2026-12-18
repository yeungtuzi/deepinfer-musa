"""Record host-read values during the eager (warmup) pass and replay them in order during graph capture.

MUSA graph capture forbids host syncs (``tensor.tolist()`` / ``.item()``), yet some prefill ops derive
loop bounds from device tensors. ``PrefillCudaGraphRunner`` warms up once on identical inputs, so the
values seen during that pass are replayed in call order while capturing.
"""

from __future__ import annotations


class HostValueReplay:
    def __init__(self, name: str) -> None:
        self.name = name
        self._frames: list = []
        self._idx = 0
        self.capturing = False

    def reset(self) -> None:
        self._frames = []
        self._idx = 0

    def begin(self) -> None:
        # NOTE: keep the frames recorded by the preceding eager pass; only rewind the read cursor.
        self._idx = 0
        self.capturing = True

    def end(self) -> None:
        self.capturing = False
        self.reset()

    def get(self, compute):
        if self.capturing:
            if self._idx >= len(self._frames):
                raise RuntimeError(f"{self.name}: capture replay ran out of recorded values")
            value = self._frames[self._idx]
            self._idx += 1
            return value
        value = compute()
        self._frames.append(value)
        return value


compress_prefill_replay = HostValueReplay("compress_prefill")
mqa_logits_replay = HostValueReplay("mqa_logits")
kv_load_replay = HostValueReplay("kv_load")
