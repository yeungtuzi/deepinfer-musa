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
- **DSpark and confidence-scheduled verification:** accelerate decoding with draft tokens and use confidence estimates to schedule verification (`dspark_*` config fields / `DFlash` runtime module). Set `DEEPINFER_ENABLE_MTP_VARLEN=1`; `DEEPINFER_USE_NEXTN_DECODE` controls the maximum draft length (default: 5; on MUSA MP31, use `3` for low/mid concurrency & `BS=256`, or `5` + `DEEPINFER_ENABLE_MTP_VARLEN=1` for `BS=128..192`).
- **Decoder SWA bounded replay:** reduce decoder prefill work by replaying only a bounded suffix. Set `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=compact` and `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=140` for the default V4.1 settings; the retained suffix must cover the SWA window plus the maximum backtracking length.
- **Asynchronous scheduling:** overlap CPU batch scheduling with device execution. Enabled by default.
- **Batch-invariant inference:** keep model results identical across different batch compositions. Enable with `DEEPINFER_BATCH_INVARIANT=1` (NVIDIA only).
- **Deterministic sampling:** produce identical outputs for identical input tokens and sampling parameters. Set `DEEPINFER_BATCH_INVARIANT=1 DEEPINFER_ENABLE_MTP_VARLEN=0` and pass a fixed `seq_seed` to `SamplingParams` (NVIDIA only).
- **Prefill CUDA graph (MUSA):** capture prefill forwards for a few token buckets and replay them instead of launching kernels one by one. Set `DEEPINFER_PREFILL_CUDA_GRAPH=1` and `DEEPINFER_PREFILL_CUDA_GRAPH_BUCKETS=1024,4096,8192` (defaults `1024,4096,8192`); prompts whose `total_q` matches a bucket and that have no multimodal rows are replayed, others stay eager. See [Round 15](#round-15-prefill-cuda-graph-4-mtt-s5000-pruned-checkpoint-e192-ep4).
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

| Prefill (MUSA) | Decode (MUSA) |
| :---: | :---: |
| [![Prefill: non-cached input throughput vs. latency (MUSA)](doc/images/musa_prefill_pareto.png)](doc/images/musa_prefill_pareto.png) | [![Decode: output throughput vs. interactivity (MUSA)](doc/images/musa_decode_pareto.png)](doc/images/musa_decode_pareto.png) |

- **Test configuration:** 8× MTT S5000 (`mp_31`, 80 GiB/GPU), `DeepSeek-V4.1-Flash-1017`, `DP=8, EP=8, CP=1` (DeepInfer uses Attention DP + MoE EP without Attention TP; MUSA `CP > 1` ops remain stubbed), **Scheme B Native MP31 MXFP4 MegaMoE** (`DEEPINFER_MUSA_MEGA_MOE=1` default for main & DFlash `T<=128`, `0` to revert to `EPBuffer`), MUSA Graph (`<=128` main / `<=128//nextn` DFlash), `max_num_batched_tokens=16384`, `max_num_seqs=32`, `gpu_memory_utilization=0.80`, cold prompts (prefix cache bypassed), `input_len=1024`. The MUSA Pareto figures above reflect realistic 12-domain non-repeating prompts (`SWEEP_PROMPT_MODE=realistic`) comparing No-DSpark (`nextn=0`) vs. DSpark (`nextn=3`, `nextn=3 + MTP_VARLEN=1`, `nextn=5 + MTP_VARLEN=1`).

#### 8-GPU Aggregate Prefill & Decode Throughput (`BS_total = 1..256`, Round 12 MegaMoE)

| Total Batch Size (`BS`) | Seqs / GPU | Total Prefill Tokens | Prefill Latency (`steps`) | **8-GPU Aggregate Prefill** | Steady 32-Step Decode | TPOT (Per-User Speed) | **8-GPU Aggregate Decode** |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** *(1K)* | 1 *(rank 0)* | 1,024 | 694.36 ms (4) | **1,474.74 tok/s** | 1,766.02 ms | 55.19 ms/tok (`18.12 tok/s`) | **18.12 tok/s** |
| **1** *(8K)* | 1 *(rank 0)* | 8,192 | 2,386.99 ms (4) | **3,431.94 tok/s** | — | — | — |
| **8** | 1 | 8,192 | 821.74 ms (4) | **9,969.14 tok/s** | 1,875.05 ms | 58.60 ms/tok (`17.07 tok/s`) | **136.53 tok/s** |
| **16** | 2 | 16,384 | 1,184.31 ms (4) | **13,834.19 tok/s** | 2,116.87 ms | 66.15 ms/tok (`15.12 tok/s`) | **241.87 tok/s** |
| **32** | 4 | 32,768 | 1,890.83 ms (4) | **17,329.93 tok/s** | 2,397.09 ms | 74.91 ms/tok (`13.35 tok/s`) | **427.18 tok/s** |
| **64** | 8 | 65,536 | 3,332.94 ms (4) | **19,663.13 tok/s** | 3,287.43 ms | 102.73 ms/tok (`9.73 tok/s`) | **622.98 tok/s** |
| **128** | 16 | 131,072 | 6,566.73 ms (4) | **19,960.00 tok/s** | 4,368.31 ms | 136.51 ms/tok (`7.33 tok/s`) | **937.66 tok/s** |
| **192** | 24 | 196,608 | 9,344.11 ms (5) | **21,040.85 tok/s** | 5,056.16 ms | 158.00 ms/tok (`6.33 tok/s`) | **1,215.15 tok/s** |
| **256** | 32 | 262,144 | 12,143.97 ms (5) | **21,586.34 tok/s** | 5,760.58 ms | 180.02 ms/tok (`5.55 tok/s`) | **1,422.08 tok/s** |

#### MUSA Optimization Progression (`scripts/bench_p7.py`, per-GPU readout on 8× MTT S5000)

| Milestone | Decode BS=1 (steady / wall16) | Decode BS=4 (per-GPU) | Cold Prefill `T=8192` (per-GPU / ~8-GPU agg) | Prefill `T=1024` (per-GPU) | Golden Accuracy (`p8_first` / `p8_16tok`) |
|---|---:|---:|---:|---:|---|
| **Round 0** (`3d0f34c` initial P4 port) | 1,533.94 ms/tok (`0.65 tok/s`) | 2,141.23 ms/step (`1.87 tok/s`) | 353.69 tok/s (~2.83K agg) | 100.86 tok/s | Baseline |
| **Round 6** (`d87a5f4`, tag `正确性验证，待优化`) | 99.40 ms/tok (`10.06 tok/s`) | 177.34 ms/step (`22.56 tok/s`) | 1,560.68 tok/s (~12.49K agg) | 883.28 tok/s | `8/8` / `6/8` |
| **Round 11** (`5837b73`, 50 native MP31 `.mu` ops + SWAR112 FP8 TC MoE) | 61.90 ms/step (`16.15 tok/s`) / `87.49 ms` | 105.04 ms/step (`38.08 tok/s`) | 2,408.61 tok/s (R9 peak; R11 cold `2,071.12`) | **1,242.29 tok/s** | **`8/8` / `7/8`** |
| **Round 12 (Scheme B)** (Native MP31 MXFP4 MegaMoE + 9.5 KB SMEM LUT) | **53.37 ms/step (`18.74 tok/s`) / `56.19 ms` (`17.80 tok/s`)** (`GREEDY64=3,761.6 ms`) | **79.20 ms/step (`50.50 tok/s`, 27.0× vs R0)** | **2,411.44 tok/s** (~19.3K agg; `BS=256` agg `21.59K`) | 1,223.10 tok/s | **`8/8`** first (`GREEDY64 pos=12/64`) / `4/8` |
| **Round 13 (DSpark + DFlash MegaMoE)** (Native MP31 sample/verify ops + `E=128/160` MegaMoE + `<=128` Graph + `MTP_VARLEN`) | **35.87 ms/tok (`27.88 tok/s`, `+55.8%`)** (`nextn=3` realistic sweep; `bench_p7` `n=3` `56.66 ms`) | **95.15 ms/step (`42.04 tok/s`)** (`bench_p7` `BS=4`); **`BS=8` (1/GPU) `42.25 ms/tok` (`189.36 tok/s`, `+57.1%`)** | **2,417.83 tok/s** (`bench_p7` `T=8192`; `BS=1` 8K sweep `3,311.84 tok/s`; `BS=256` agg `21,713.49`) | **1,388.74 tok/s** at `BS=256` (`n=3+varlen`, `+10.3%` vs `n=0` realistic `1,258.78`); **`1,283.30 tok/s`** at `BS=192` (`n=5+varlen`, `+24.2%`, 4.89× vs fixed `n=5` eager) | **`8/8`** first / **`6/8`** exact (`nextn=5, varlen=1` on `bench_p7`) |

#### Round 14: Full-FP8 Tensor-Core Path — A/B on 4× MTT S5000 with Pruned Model (`n_routed_experts` 384→192, EP=4)

> Today's optimization A/B on a **single-state baseline** (same machine, same pruned checkpoint `/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017-e192`, 4× MTT S5000, EP=4, `bench_p7.py` graph mode, `DEEPINFER_PREFILL_ATTEMPT_INTERVAL=1`). Median of 3 interleaved runs (A,B,A,B,A,B), each after warm-up and clean GPU. Golden is not comparable (pruned model).

| Milestone | Decode BS=1 | Decode BS=4 | Cold Prefill `T=8192` | Prefill `T=1024` | Golden |
|---|---:|---:|---:|---:|---|
| **A: baseline** (`2ef9c9f` R14 fp8 tilelang path) | 68.05 ms/tok (`14.70 tok/s`) | 125.22 ms/step (`31.94 tok/s`) | 3,327.6 ms (`2,462 tok/s`) | 850.2 ms (`1,204 tok/s`) | n/a (pruned) |
| **B: + in-place C GEMM, grouped `BIG_M` SWAR fp8 (M≤4096), W8 dequant cache** (today) | 68.77 ms/tok (`14.54 tok/s`) | **122.99 ms/step (`32.52 tok/s`)** | **3,260.5 ms (`2,513 tok/s`)** | **818.7 ms (`1,251 tok/s`)** | n/a (pruned) |

- **A→B changes**: tilelang fp8 GEMM writes `C` in place (microbench M=1024 0.174→0.1555 ms, M≥2048 1.18–1.19×); MoE grouped tc_graph fp8 SWAR path enabled for large `aq_rows` via `DEEPINFER_MUSA_GROUPED_TC_BIG_M=1`; W8 fp4→fp8 dequant cache (`DEEPINFER_MUSA_SWAR_W8_CACHE`, microbench 2.63×).
- **Stability fix (this round)**: the prefill slow state (~1.7×) was **extra placeholder steps** — text-only prompts were given a non-None `multi_modal_data` dict, so the sequence stayed `schedulable=false` until the multimodal worker returned through its process queue → 1–3 extra placeholder model forwards. Fixed in `deepinfer/ve/multimodal_processor.py` (`MultimodalProcessor.add`: text-only requests run `multi_modal_mapper` synchronously and `set_schedulable`). After the fix every prefill step is 2 steps (no placeholder), 1024 ≈ 820–880 ms / 8192 ≈ 3,250–3,370 ms, no two-state switching.
- **A/B result on the fixed baseline**: B −3.7% prefill 1024 (850.2 → 818.7 ms), −2.0% prefill 8192 (3,327.6 → 3,260.5 ms), −1.8% BS4 step, BS1 ≈ flat; B faster in 3/3 interleaved pairs for both prefill lengths. This is consistent with the micro-level gains: linear fp8 is ~7% of prefill time (same-process fp8/tilelang on/off A/B: −3.1%/−3.4%), MoE grouped is ~26%.


#### Round 15: Prefill CUDA Graph (4× MTT S5000, pruned checkpoint `e192`, EP=4)

> Same machine/checkpoint as Round 14. `scripts/bench_p7.py`, graph mode, three buckets `1024,4096,8192`
> (`DEEPINFER_PREFILL_CUDA_GRAPH=1 DEEPINFER_PREFILL_CUDA_GRAPH_BUCKETS=1024,4096,8192
> DEEPINFER_MUSA_TL_GROUPED=1 DEEPINFER_MUSA_TL_GROUPED_MAX=262144`). Golden is not comparable (pruned model).

| run | Prefill `T=1024` | Prefill `T=8192` | Decode BS=1 | `GREEDY64` wall | Golden (`greedy64_prefix` / `p8_first`) |
|---|---:|---:|---:|---:|---|
| **graph off** (eager, same session) | 805.4 ms (`1,271 tok/s`) | 3,246.7 ms (`2,523 tok/s`) | — | — | — |
| **graph on** (`pfg99`) | **480.3 ms** (`2,132 tok/s`) | **3,004.2 ms** (`2,727 tok/s`) | 60.78 ms/tok | 3,988.1 ms | `0` / `2` |
| **graph on** repeat (`pfg101`) | **487.0 ms** (`2,103 tok/s`) | **3,010.6 ms** (`2,721 tok/s`) | 60.40 ms/tok | 3,958.5 ms | `0` / `2` |

- **What is captured:** one graph per bucket (`DEEPINFER_PREFILL_CUDA_GRAPH_BUCKETS`); a prefill step is
  replayed when `total_q` equals a captured bucket, the request is a single fresh prompt
  (`seqlen_q == seqlen_k == total_q`) and it carries no multimodal rows. Otherwise the step runs eager;
  set `DEEPINFER_MUSA_PFG_DEBUG=1` to print the `[PFG] miss ...` reason.
- **Capture-time host reads** (`cu_seqlens` of the compressor, MQA-logits `ks_min/ks_max/klen_max`, KV-load
  `sum(seg_lens)`, EP `t_max`) are recorded during the warmup forward and replayed at capture time
  (`deepinfer/musa_ops/capture_cache.py`); timers/events created inside the capture are kept alive.
- **MP31 gate fallback:** on MUSA the mp31 `gate_topk_post` kernel faults on prefill graph replay
  (isolated single-rank repro passes, so the trigger is the multi-rank graph context; unresolved).
  `PrefillCudaGraphRunner.capture` therefore sets `DEEPINFER_MUSA_PPF_FALLBACK_GATE=1` around the prefill
  capture, so the captured graph uses the torch gate fallback; decode graphs and eager steps keep the fast gate.
- **Gains:** `T=1024` ×1.65–1.68 (805 → 480/487 ms), `T=4096` ×1.21 (1,900 → 1,568 ms),
  `T=8192` ~8% (3,247 → 3,004/3,011 ms), decode and `GREEDY64` unchanged.
- **Bucket choice (measured 2026-12-18, 4× S5000, `P7_PREFILL_LENS=1024,4096,4500,8192`):** the first captured
  prefill bucket must be a small one — capturing 4096 or 8192 alone hangs in the EP `reduce_scatter` during
  capture (MCCL "unhandled musa error", ~330 s), a 1024 anchor fixes it. With the anchor kept:

  | buckets | Prefill 1024 | 4096 | 4500 | 8192 | VRAM | capture |
  |---|---:|---:|---:|---:|---:|---:|
  | eager (graph off) | 805 ms | 1,900 ms | 2,065 ms | 3,247 ms | — | — |
  | `1024,4096` (+chunk) | 478 ms | **1,558 ms** | 2,132 ms | 3,845 ms | 73.7 GiB | 9.2 s |
  | `1024,8192` (+chunk) | 474 ms | 1,906 ms | 2,074 ms | **3,000 ms** | 78.1 GiB | 13.6 s |
  | `1024,4096,8192` | 479 ms | 1,563 ms | 2,065 ms | 2,999 ms | 78.7 GiB | 19.2 s |

  **Recommended: `DEEPINFER_PREFILL_CUDA_GRAPH_BUCKETS=1024,8192`** (fixed 8K shape): it wins on the expensive
  8K case (3,000 vs 3,845 ms, 22% faster than the fixed-4K config) and ties at 4.5K; 4K prompts pay +350 ms.
- **Bucket-aligned splitting (experimental, off by default):** `LLMEngine._prefill_graph_chunk_checkpoints`
  writes `chunk_checkpoints` so a prompt longer than the largest bucket is chunked at that bucket
  (`DEEPINFER_PREFILL_GRAPH_CHUNK=1`). Only the largest bucket is used as a chunk size; smaller buckets are
  exact-size hits. The fresh chunk replays its graph, but the tail runs eager with context: 4,500 → 4,096+404
  costs 2,132–2,181 ms vs 2,055–2,110 ms for one eager step (~5% slower), and 8,192 under a 4K config costs
  3,845 ms vs 3,247 ms eager, so splitting stays off until a context-aware tail graph exists. A single
  13,000-token step OOMs with the current KV budget (814 MiB request, 361 MiB free).

- **Reproduce & Docs:** Run [bench_bs_sweep.py](scripts/bench_bs_sweep.py) (`source scripts/env_musa.sh && SWEEP_PROMPT_MODE=realistic DEEPINFER_USE_NEXTN_DECODE=3 DEEPINFER_ENABLE_MTP_VARLEN=1 python3 scripts/bench_bs_sweep.py`) for 8-GPU aggregate `BS=1..256` sweeps, [plot_musa_pareto.py](scripts/plot_musa_pareto.py) to regenerate the MUSA Pareto charts, or [bench_p7.py](scripts/bench_p7.py) for per-GPU P7 suites and golden checks (`DEEPINFER_MUSA_MEGA_MOE=0` toggles back to MCCL/EP). See [MP31_KERNEL_DEV_GUIDE.md](docs/musa/MP31_KERNEL_DEV_GUIDE.md) and [P7_OPTIMIZATION_LOG.md](docs/musa/P7_OPTIMIZATION_LOG.md) for MUSA kernel architecture details and full optimization logs.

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
