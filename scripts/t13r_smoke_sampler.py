"""T13R smoke test: prepare_sampler_inputs must not allocate CUDA-pinned memory on MUSA.

Reproduces the T13Q crash path without an 8-rank engine: one decode-batch SequenceMetadata
(the minimum shape the gate reached: model_runner.py:511 -> :294 -> :348 -> :244) is fed to
the compiled prepare_sampler_inputs. Before T13R the call failed on this torch build with
    RuntimeError: PyTorch is not linked with support for cuda devices
raised from the host allocations (TensorOptions::pinned_memory(true)) and from the H2D copies
(copy_to_default_device() -> .to(torch::kCUDA), since cuda_utils get_default_device() answers
kCUDA unless WITH_NPU is defined; see docs/musa/T13R_PINNED.md).

The second patched site, BlockLoadPlanBuilder::build() (csrc/.../block_load_plan.cpp:52),
has no Python binding of its own; it is reached only through the tensor-input path, so this
script checks the sampler site only. criterion: accelerator=musa => the call completes, every
prepared buffer is on the accelerator (`musa`) and keeps its declared dtype.

Usage (inside container, repo root):  MUSA_VISIBLE_DEVICES=0 bash -c \
    'DEEPINFER_ACCELERATOR=musa python3 scripts/t13r_smoke_sampler.py'
"""
import os
import sys

import torch

from deepinfer._C.engine import SequenceData, SequenceMetadata, prepare_sampler_inputs
from deepinfer.sampling_params import SamplingParams


def make_seq(is_prompt: bool) -> SequenceMetadata:
    return SequenceMetadata(
        request_id="t13r-smoke",
        seq_id=0,
        is_prompt=is_prompt,
        seq_data=SequenceData([1, 2, 3]),
        compressed_seq_data=SequenceData([1, 2, 3]),
        multi_modal_data=None,
        sampling_params=SamplingParams(temperature=0.0),
        block_table=[0],
        seqlen_q=1,
        seqlen_k=3,
        last_output_token=2,
        last_accepted_token=[],
        last_next_n_token=[],
    )


def main() -> int:
    accel = os.environ.get("DEEPINFER_ACCELERATOR")
    out = prepare_sampler_inputs([make_seq(is_prompt=False)], 0)
    sel = out.selected_token_indices
    temps = out.driver.kernel.logits.temperatures
    print(f"[t13r-smoke] accel={accel} selected_token_indices={tuple(sel.shape)} dev={sel.device.type} "
          f"pinned={sel.is_pinned()} temperatures={tuple(temps.shape)} dev={temps.device.type} "
          f"top_ks_dev={out.driver.kernel.logits.top_ks.device.type} sample_positions_dev={out.driver.kernel.sample_positions.device.type}")
    # criterion: the call completes, every buffer lands on the accelerator, and dtypes survive
    # (a MUSA .to() that erased the scalar type made the sampler fail with UNKNOWN_SCALAR).
    want = {sel: torch.int32, temps: torch.float32, out.driver.kernel.logits.top_ps: torch.float32,
            out.driver.kernel.logits.top_ks: torch.int32, out.driver.kernel.seq_seeds: torch.uint64,
            out.driver.kernel.sample_positions: torch.int32}
    ok = all(t.device.type == "musa" and t.dtype == dt for t, dt in want.items())
    print("SMOKE OK" if ok else "SMOKE FAIL: unexpected device/dtype " + str({str(t.device): str(t.dtype) for t in want}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
