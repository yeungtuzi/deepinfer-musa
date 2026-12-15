# DeepInfer

DeepInfer is the high-performance inference framework that powers DeepSeek's large-scale production services. This open-source release provides offline inference with the core features needed for serving at scale.

Supported models:

- DeepSeek-V4.1-Flash

Supported features:

- Optimized kernels, model and sampler runtime
- Parallelism: Attention DP / balanced CP, MoE EP + EPLB
- DSpark and confidence-scheduled verification
- SWA bounded replay
- Asynchronous scheduling (zero-overhead batch scheduler)
- Batch-invariant inference
- Deterministic sampling
- Structured outputs

<details>
<summary>Feature details and configuration</summary>

- **Optimized kernels:** [FlashMLA](https://github.com/deepseek-ai/FlashMLA), [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM), [DeepEP](https://github.com/deepseek-ai/DeepEP), [TileKernels](https://github.com/deepseek-ai/TileKernels), [DeepSelect](https://github.com/deepseek-ai/DeepSelect), and custom [TileLang kernels](deepinfer/model_executor/layers/tilelang_ops).
- **DSpark and confidence-scheduled verification:** accelerate decoding with draft tokens and use confidence estimates to schedule verification. Set `DEEPINFER_ENABLE_MTP_VARLEN=1`; `DEEPINFER_USE_NEXTN_DECODE` controls the maximum draft length (default: 5).
- **Decoder SWA bounded replay:** reduce decoder prefill work by replaying only a bounded suffix. Set `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=compact` and `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=140` for the default V4.1 settings; the retained suffix must cover the SWA window plus the maximum backtracking length.
- **Asynchronous scheduling:** overlap CPU batch scheduling with device execution. Enabled by default.
- **Batch-invariant inference:** keep model results identical across different batch compositions. Enable with `DEEPINFER_BATCH_INVARIANT=1` (NVIDIA only).
- **Deterministic sampling:** produce identical outputs for identical input tokens and sampling parameters. Set `DEEPINFER_BATCH_INVARIANT=1 DEEPINFER_ENABLE_MTP_VARLEN=0` and pass a fixed `seq_seed` to `SamplingParams` (NVIDIA only).
- **Structured outputs:** constrain generation to a regex, JSON schema, or EBNF grammar. Pass `so_args={"schema_type": ..., "schema": ...}` to `SamplingParams`; see [examples](examples/_structured_output.py).

</details>

Supported hardware:

- NVIDIA SM100 GPUs
- Huawei Ascend 950 NPUs
- Moore Threads MTT S5000 GPUs (MUSA `mp_31`, 8-GPU `DP=8 / EP=8 / CP=1` port on branch `musa-port`)

Required for a complete inference service (not included in this release):

- A KV cache system
- VE/Prefill/Decode disaggregation (most required engine functionality is already implemented)
- Load balancing across data-parallel replicas for both prefill and decode

## Getting started

### Prerequisites

- Linux
- GCC >= 13.0
- Python 3.12
- CUDA 13 (NVIDIA only)
- CANN 9.2 (Ascend only)
- MUSA SDK, `torch_musa` 2.9.1, and Triton-MUSA 3.2.0 (MUSA only)

### Build from source

Before building DeepInfer, please create and activate an empty Python 3.12 environment.

``` bash
# Use `ascend` instead for the Ascend platform
# Keep it exported in the environment where you run DeepInfer
export DEEPINFER_ACCELERATOR=nvidia
./build.sh
```

``` bash
# For Moore Threads MTT S5000 (MUSA mp_31):
source scripts/env_musa.sh
bash scripts/build_musa_kernels.sh
```

### Offline inference

The default checkpoint, [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), is
downloaded into the Hugging Face cache on the first run; set `DEEPINFER_HF_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017` to
run from a local copy instead.

``` bash
python examples/offline_inference.py
```

See [examples](examples/README.md) for details.

## Performance benchmarks

| Prefill | Decode |
| :---: | :---: |
| [![Prefill: non-cached input throughput vs. latency](doc/images/prefill_pareto.png)](doc/images/prefill_pareto.png) | [![Decode: output throughput vs. per-user speed](doc/images/decode_pareto.png)](doc/images/decode_pareto.png) |

Measured on 4 SM100 GPUs for prefill and 64 for decode — each within one scale-up domain. To reproduce the benchmarks, see [run_sweep.sh](examples/sweep/run_sweep.sh).

### Moore Threads MTT S5000 (8× GPU, MUSA `mp_31`)

- **Test configuration:** 8× MTT S5000 (`mp_31`, 80 GiB/GPU), `DeepSeek-V4.1-Flash-1017`, `DP=8, EP=8, CP=1` (DeepInfer uses Attention DP + MoE EP without Attention TP; MUSA `CP > 1` ops remain stubbed), MUSA Graph `[1, 2, 4, 8, 16, 24, 32]`, `max_num_batched_tokens=16384`, `max_num_seqs=32`, `gpu_memory_utilization=0.80`, cold prompts (prefix cache bypassed), `input_len=1024`, steady `32`-step Decode window (`token 4 -> 36`).

#### 8-GPU Aggregate Prefill & Decode Throughput (`BS_total = 1..256`)

| Total Batch Size (`BS`) | Seqs / GPU | Total Prefill Tokens | Prefill Latency (`steps`) | **8-GPU Aggregate Prefill** | Steady 32-Step Decode | TPOT (Per-User Speed) | **8-GPU Aggregate Decode** |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** *(1K)* | 1 *(rank 0)* | 1,024 | 746.89 ms (5) | **1,371.02 tok/s** | 2,013.95 ms | 62.94 ms/tok (`15.89 tok/s`) | **15.89 tok/s** |
| **1** *(8K)* | 1 *(rank 0)* | 8,192 | 2,379.30 ms (4) | **3,443.03 tok/s** | — | — | — |
| **8** | 1 | 8,192 | 831.02 ms (4) | **9,857.80 tok/s** | 2,175.58 ms | 67.99 ms/tok (`14.71 tok/s`) | **117.67 tok/s** |
| **16** | 2 | 16,384 | 1,200.26 ms (4) | **13,650.37 tok/s** | 2,482.38 ms | 77.57 ms/tok (`12.89 tok/s`) | **206.25 tok/s** |
| **32** | 4 | 32,768 | 1,906.36 ms (4) | **17,188.78 tok/s** | 2,851.55 ms | 89.11 ms/tok (`11.22 tok/s`) | **359.10 tok/s** |
| **64** | 8 | 65,536 | 3,298.28 ms (4) | **19,869.73 tok/s** | 4,504.19 ms | 140.76 ms/tok (`7.10 tok/s`) | **454.69 tok/s** |
| **128** | 16 | 131,072 | 7,946.83 ms (6) | **16,493.62 tok/s** | 6,141.22 ms | 191.91 ms/tok (`5.21 tok/s`) | **666.97 tok/s** |
| **192** | 24 | 196,608 | 9,342.17 ms (5) | **21,045.23 tok/s** | 7,524.37 ms | 235.14 ms/tok (`4.25 tok/s`) | **816.55 tok/s** |
| **256** | 32 | 262,144 | 12,089.25 ms (5) | **21,684.06 tok/s** | 8,896.70 ms | 278.02 ms/tok (`3.60 tok/s`) | **920.79 tok/s** |

#### MUSA Optimization Progression (`scripts/bench_p7.py`, per-GPU readout on 8× MTT S5000)

| Milestone | Decode BS=1 (steady / step) | Decode BS=4 (per-GPU) | Cold Prefill `T=8192` (per-GPU / ~8-GPU agg) | Prefill `T=1024` (per-GPU) | Golden Accuracy (`p8_first` / `p8_16tok`) |
|---|---:|---:|---:|---:|---|
| **Round 0** (`3d0f34c` initial P4 port) | 1,533.94 ms/tok (`0.65 tok/s`) | 2,141.23 ms/step (`1.87 tok/s`) | 353.69 tok/s (~2.83K agg) | 100.86 tok/s | Baseline |
| **Round 6** (`d87a5f4`, tag `正确性验证，待优化`) | 99.40 ms/tok (`10.06 tok/s`) | 177.34 ms/step (`22.56 tok/s`) | 1,560.68 tok/s (~12.49K agg) | 883.28 tok/s | `8/8` / `6/8` |
| **Round 11** (`5837b73`, 50 native MP31 `.mu` ops + SWAR112 FP8 TC MoE) | **61.90 ms/step (`16.15 tok/s`)** (`GREEDY64=4,482.0 ms`) | **105.04 ms/step (`38.08 tok/s`, 20.38× vs R0)** | **2,408.61 tok/s** (R9 peak; R10 `2,386.81`, ~`19.1K–19.3K` agg; R11 cold `2,071.12`) | **1,242.29 tok/s** | **`8/8` / `7/8`** |

- **Reproduce & Docs:** Run [bench_bs_sweep.py](scripts/bench_bs_sweep.py) (`source scripts/env_musa.sh && python3 scripts/bench_bs_sweep.py`) for 8-GPU aggregate `BS=1..256` sweeps, or [bench_p7.py](scripts/bench_p7.py) for per-GPU P7 suites and golden checks. See [MP31_KERNEL_DEV_GUIDE.md](docs/musa/MP31_KERNEL_DEV_GUIDE.md) and [P7_OPTIMIZATION_LOG.md](docs/musa/P7_OPTIMIZATION_LOG.md) for MUSA kernel architecture details and full optimization logs.

## Evaluation benchmarks

See [eval/README.md](eval/README.md).

## License

DeepInfer is released under the Apache License 2.0. See [LICENSE](LICENSE) for details.

## Acknowledgments

DeepInfer was originally built primarily on [vLLM](https://github.com/vllm-project/vllm), with additional inspiration from [SGLang](https://github.com/sgl-project/sglang) and [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM). We thank their developers.

## Citation

```bibtex
@misc{deepinfer2026,
  title = {DeepInfer: High-performance, large-scale inference framework for DeepSeek models},
  author = {DeepSeek-AI},
  year = {2026},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/deepseek-ai/DeepInfer}},
}
```
