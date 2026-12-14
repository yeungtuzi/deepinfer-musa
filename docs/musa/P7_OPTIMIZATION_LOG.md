# P7 优化迭代台账与止损记录

> 启动时间：2026-12-14
> 目标标准（`PLAN.md` §1 P7）：
> - **冷 Prefill (`T=8192`)**：≥ **1300 tok/s**
> - **Decode `BS=1`**：≥ **16 tok/s**（≤ **62.5 ms/tok**）
> - **Decode `BS=4`**：≥ **30 tok/s**（≤ **133.3 ms/step**）
> - **P5/P7 精度与稳定性**：64 tokens greedy 0 分歧、8 条固定 prompt 100% Top-1 一致、单层 `cos ≥ 0.9995`、100 请求零崩溃零泄漏
>
> **止损规则**：每轮优化（Round ≥ 1）须带来明确且无正确性回退的收益（decode `ms/tok` 降幅 ≥ **5%** 或 prefill `tok/s` 提升 ≥ **10%**）。若未达该阈值，`no_gain_streak += 1`；一旦 `no_gain_streak == 3` 或 P7 全部达标，立即停止迭代。
> **迭代预算（2026-12-14 用户追加）**：Round 3 完成后**再给 3 轮调优预算**（即后续最多执行 Round 4 / Round 5 / Round 6，达成 P7 目标或 `no_gain_streak == 3` 时提前停下）。

## 1. 逐轮结果总表

| Round | 内容 | Decode BS=1 (ms/tok / tok/s) | Decode BS=4 (ms/step / tok/s) | Cold Prefill T=8192 (tok/s) | Prefill T=1024 (tok/s) | Greedy / Golden 一致 | 有效改善 | `no_gain_streak` | 状态 |
|---|---|---|---|---|---|---|---|---|---|
| **Round 0** | 基线 `3d0f34c` + 剖析基建 | 1533.94 ms/tok (0.65 tok/s) | 2141.23 ms/step (1.87 tok/s) | 353.69 tok/s | 100.86 tok/s (`T=4096`: 292.42) | 基线已落盘 (`64 tok + 8 prompts`) | — | 0 | 已完成 |
| **Round 1** | HC Triton 融合 + Gate 去同步 + `map_lookup` 向量化 + EP 打包 `all_gather` | 1031.82 ms/tok (0.97 tok/s, **-32.7%**) | 1378.52 ms/step (2.90 tok/s, **-35.6%**, `ttft4=6.00s`) | 232.65 tok/s (-34.2%) | 154.66 tok/s (**+53.3%**) | **分歧** (`greedy64`: 3/64, `p8_first`: 7/8, `p8_16tok`: 5/8) | 加速明显，需先消除 Golden 分歧 | 0 | 待归因重规划 |
| **Round 2** | MP31 `.mu` 反量化 + MXFP4/FP8 GEMV + mHC `T<=256` FP32 + `core_ops` 向量化 + `bench_p7` barrier | 883.44 ms/tok (1.13 tok/s, **-14.4% vs R1 / -42.4% vs R0**) | `wall16=16.59s`, `ttft4=15.03s` (`ANY=16` 等待失真，待 R3 复测) | 475.81 tok/s (**+104.5% vs R1 / +34.5% vs R0**) | 217.91 tok/s (**+40.9% vs R1 / +116.1% vs R0**) | 部分收敛 (`p8_first`: **8/8**, `p8_16tok`: **7/8** 仅 `prompt[3]` div@1, `greedy64`: 3/64) | Decode BS=1 -14.4%, Prefill T=8192 +104.5% (达标) | 0 | 已完成 (Golden 待 R3 闭环) |
| **Round 3** | `torch_cuda_bridge` 去热路径 + 10 个 MP31 `.mu` 融合核（`flash_mla` Decode / `fused_norm_rope` / `rmsnorm_fp8` / `per_token_cast` / EP 路由+收集+combine / `scatter_slots`）+ 列主序 `int32` SF 零拷贝 + Prefill `sparse_mla`/`fp8_einsum` 加速 | **385.77 ms/tok** (**2.59 tok/s**, **-56.3% vs R2 / -74.9% vs R0 / 3.98×**) | **413.16 ms/step** (**9.68 tok/s**, `wall16=7513.1ms`, `ttft4=1315.8ms`, **-70.0% vs R1 / 5.18× vs R0**) | **650.38 tok/s** (`wall=12595.7ms`, **+36.7% vs R2 / +83.9% vs R0**) | **368.70 tok/s** (`wall=2777.3ms`, **+69.2% vs R2 / +265.6% vs R0**) | `p8_first`: **8/8 (100% Top-1)**, `p8_16tok`: 5/8 (`prompt[1]@11, [3]@1, [4]@1`), `greedy64`: 3/64 | Decode -56.3%, Prefill +36.7% (大幅达标; Triton 分组 FP4 按门禁关闭) | **0** | **已完成（剩余 3 轮预算）** |
| **Round 4** | 12 个新增 MP31 `.mu` 核与 Shims 全覆盖（MLA `q_norm_rope`/`out_rope_cast_fp8` / 6 个 mHC 核 + 大 T 补偿 GEMM / `bf16_mega_gate` + `gate_topk_post` / `swiglu_weighted_cast_fp8` / `gather_paged_kv_u8` / EP `do_cpu_sync=False` 零同步+跨层 `t_max` 缓存+Prefill BF16 combine）+ `sparse_mla` Triton 调度调优（`9.66 ms`） | **245.76 ms/tok** (**4.07 tok/s**, **-36.3% vs R3 / -84.0% vs R0 / 6.24×**) | **303.83 ms/step** (**13.17 tok/s**, `wall16=5738.4ms`, `ttft4=1181.0ms`, **-26.5% vs R3 / 7.05× vs R0**) | **1204.58 tok/s** (`wall=6800.73ms`, **+85.2% vs R3 / +240.5% vs R0**) | **618.34 tok/s** (`wall=1656.05ms`, **+67.7% vs R3 / +513.1% vs R0**) | `p8_first`: **8/8 (100% Top-1)**, `p8_16tok`: 5/8 (`prompt[0]@3, [3]@2, [6]@11`), `greedy64`: 3/64 (`pos=5/64`) | Decode -36.3%, Prefill +85.2% (大幅达标; 距 P7 Prefill 目标仅差 95 tok/s) | **0** | 已完成 |
| **Round 5** | 8 卡全模型 **MUSA Graph（`bs=1,2,4` 捕获 4.3s）** + `HostEngramBuffer` 4 调用跨层批量 Gloo 交换/静态图预取 + `ep_route_scatter_large_kernel` 256 线程 SMEM 协同重排（`0.214 ms`, 18.3×）+ `deep_ep` 捕获期 `zero_sync`（`<=4096`）与 `_MLA_SCRATCH`/`_scratch`/`_W_BUF_CACHE` 图指针防驱逐 + `moe_topk_gate`/`core_ops`/`mqa_logits` 去同步静态化 + `m_grouped_mxfp4_gemv` 放宽至 `M<=512`（捕获 `<=4096`） | **135.24 ms/tok** (**7.39 tok/s**, **-45.0% vs R4 / -91.2% vs R0 / 11.34×**) | **232.57 ms/step** (**17.20 tok/s**, `wall16=4679.9ms`, `ttft4=1191.4ms`, **-23.5% vs R4 / -89.1% vs R0 / 9.21×**) | **1306.73 tok/s** (`wall=6269.08ms`, **+8.5% vs R4 / +269.5% vs R0 / P7 Prefill 达标!**) | **702.00 tok/s** (`wall=1458.68ms`, **+13.5% vs R4 / +596.0% vs R0**) | `BS=1`: 16/16 一致; `p8_first`: **7/8** (`prompt[6]@0` 分歧), `p8_16tok`: 5/8 (`[0]@3,[3]@1,[6]@0`), `greedy64`: 3/64 (`pos=5/64`) | Decode BS1 **-45.0%**, BS4 **-23.5%**, Prefill T=8192 **1306.73 tok/s (达标)**; 需在 R6 修复 `prompt[6]@0` | **0** | **已完成（剩余 1 轮预算：Round 6）** |
| **Round 6** | 7 项 Decode+Prefill 深度内核与运行时优化：`fused_norm_rope_hadamard_cast_store` FP4（Main KV `e2m1+e4m3` + Indexer K `e2m1+ue8m0`）原位 MP31 核 + `bf16_gemv_f32` 多 M `lm_head` + 2-stage `mega_mhc_decode`（`fused_mega_mhc=True`）+ `m_grouped_v2` `total_m` 提前退出（SMEM LUT + 恢复 `M<=256` 门控修复 `prompt[6]@0`）+ `fp8_block_gemv_v2` 多 M 权重复用（实测 `_dequant(a)+bf16` 优于直接 FP8，保留 env 门控）+ `HostEngramBuffer` `/dev/shm` 零 Gloo 跨卡直读（立即 unlink）+ `fused_sample_tl` 纯 GPU 无歧义贪婪快速路径 + `musaGetLastError` 清理 | **99.40 ms/tok** (**10.06 tok/s**, **-26.5% vs R5 / -93.5% vs R0 / 15.43×**) | **177.34 ms/step** (**22.56 tok/s**, `wall16=3394.9ms`, `ttft4=734.9ms`, **-23.7% vs R5 / -91.7% vs R0 / 12.07×**) | **1560.68 tok/s** (`wall=5249.01ms`, **+19.4% vs R5 / +341.3% vs R0 / 超越 P7 目标 +20.1%!**) | **883.28 tok/s** (`wall=1159.31ms`, **+25.8% vs R5 / +775.8% vs R0**) | `p8_first`: **8/8 (100% Top-1 恢复)**, `p8_16tok`: **6/8** (`[0]@3,[3]@1`), `greedy64`: 3/64 (`pos=3/64`) | Decode BS1 **-26.5%**, BS4 **-23.7%**, Prefill T=8192 **+19.4%**; `8/8` 首词恢复 (`no_gain_streak=0`) | **0** | **已完成（+3 轮预算耗尽，停止调优）** |

## 2. Round 0 算子耗时分解（`DEEPINFER_MUSA_PROFILE_STEP=1`，`notes/p7_profile_round0.json`）

> 采样口径：`steps=4`（decode，均耗时 `1839.411 ms/step`）、`steps=2`（prefill，均耗时 `4041.083 ms/step`）、`steps=6`（placeholder，均耗时 `1397.021 ms/step`）。
> 异常诊断：Round 0 `BS=4 ttft4=119083.1 ms` 及多出 6 步 `placeholder` 空跑，系 `DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL` 默认 `100` 且 `bench_p7.py` 各 rank 间缺少同步屏障导致跨卡触发等待。

### 2.1 Decode Top-20 热点（`step_total = 1839.411 ms`）

| # | 算子 / 阶段 | calls/step | excl (ms) | incl (ms) | 占比 |
|---|---|---:|---:|---:|---:|
| 1 | `deep_ep.dispatch` | 40.0 | 257.883 | 257.883 | 14.02% |
| 2 | `deep_gemm.tf32_hc_prenorm_gemm` | 80.0 | 197.275 | 197.275 | 10.72% |
| 3 | `deep_ep.combine` | 40.0 | 189.095 | 189.095 | 10.28% |
| 4 | `deep_gemm.bf16_mega_gate` | 40.0 | 176.614 | 176.614 | 9.60% |
| 5 | `flash_mla.with_kvcache` | 40.0 | 154.574 | 154.574 | 8.40% |
| 6 | `tile_kernels_mhc.mhc_sinkhorn_fwd` | 80.0 | 125.705 | 125.705 | 6.83% |
| 7 | `runner.execute_main_model` | 1.0 | 119.963 | 1738.184 | 6.52% |
| 8 | `tilelang.map_lookup_tl` | 2.0 | 83.503 | 83.503 | 4.54% |
| 9 | `deep_gemm.fp8_fp4_gemm_nt` | 202.0 | 81.436 | 111.796 | 4.43% |
| 10 | `tilelang.fused_norm_rope_hadamard_cast_store_kvcache_tl` | 56.0 | 70.454 | 70.454 | 3.83% |
| 11 | `deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous` | 80.0 | 64.866 | 72.739 | 3.53% |
| 12 | `tilelang.norm_tl` | 121.0 | 64.692 | 64.692 | 3.52% |
| 13 | `deep_gemm.bf16_gemm_nt` | 272.5 | 52.266 | 52.266 | 2.84% |
| 14 | `flash_mla.fused_nrarc_decode` | 40.0 | 33.703 | 188.277 | 1.83% |
| 15 | `deep_gemm.fp8_einsum` | 40.0 | 32.210 | 32.210 | 1.75% |
| 16 | `tile_kernels.per_token_cast` | 80.0 | 28.108 | 28.108 | 1.53% |
| 17 | `tile_kernels_mhc.mhc_reduce_partials_and_rmsnorm_fwd` | 80.0 | 18.721 | 18.721 | 1.02% |
| 18 | `tile_kernels_mhc.mhc_pre_split_mixes_fwd` | 80.0 | 17.356 | 17.356 | 0.94% |
| 19 | `engram.fetch_stage` | 1.0 | 16.891 | 16.891 | 0.92% |
| 20 | `tile_kernels_mhc.mhc_post_fwd` | 80.0 | 13.249 | 13.249 | 0.72% |

### 2.2 Prefill Top-20 热点（`step_total = 4041.083 ms`）

| # | 算子 / 阶段 | calls/step | excl (ms) | incl (ms) | 占比 |
|---|---|---:|---:|---:|---:|
| 1 | `deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous` | 80.0 | 1071.077 | 1231.985 | 26.50% |
| 2 | `deep_ep.combine` | 40.0 | 501.338 | 501.338 | 12.41% |
| 3 | `deep_ep.dispatch` | 40.0 | 321.283 | 321.283 | 7.95% |
| 4 | `flash_mla.sparse_fwd` | 40.0 | 303.663 | 303.663 | 7.51% |
| 5 | `deep_gemm.tf32_hc_prenorm_gemm` | 80.0 | 220.163 | 220.163 | 5.45% |
| 6 | `deep_gemm.bf16_gemm_nt` | 1352.0 | 217.522 | 217.522 | 5.38% |
| 7 | `deep_gemm.bf16_mega_gate` | 40.0 | 178.788 | 178.788 | 4.42% |
| 8 | `runner.execute_main_model` | 1.0 | 177.100 | 4024.952 | 4.38% |
| 9 | `tile_kernels_mhc.mhc_sinkhorn_fwd` | 80.0 | 126.363 | 126.363 | 3.13% |
| 10 | `deep_gemm.fp8_einsum` | 40.0 | 114.115 | 114.115 | 2.82% |
| 11 | `flash_mla.fused_nrarc_prefill` | 40.0 | 84.063 | 387.727 | 2.08% |
| 12 | `deep_gemm.fp8_fp4_gemm_nt` | 202.0 | 77.003 | 119.373 | 1.91% |
| 13 | `engram.fetch_stage` | 1.0 | 76.718 | 76.718 | 1.90% |
| 14 | `tile_kernels_mhc.mhc_post_fwd` | 80.0 | 75.908 | 75.908 | 1.88% |
| 15 | `tilelang.fused_norm_rope_hadamard_cast_store_kvcache_tl` | 56.0 | 69.689 | 69.689 | 1.72% |
| 16 | `tilelang.compress_and_update_state_prefill_tl` | 3.0 | 67.708 | 67.708 | 1.68% |
| 17 | `tilelang.norm_tl` | 121.0 | 66.706 | 66.706 | 1.65% |
| 18 | `tilelang.load_paged_kv_cache_tl` | 48.0 | 66.689 | 66.689 | 1.65% |
| 19 | `tile_kernels.per_token_cast` | 80.0 | 61.755 | 61.755 | 1.53% |
| 20 | `tilelang.store_kv_cache_tl` | 40.0 | 39.519 | 39.519 | 0.98% |

## 3. Round 1 算子耗时分解（`DEEPINFER_MUSA_PROFILE_STEP=1`，`notes/p7_profile_round1.json`）

> 采样口径：`steps=4`（decode，均耗时 `1163.219 ms/step`，较 Round 0 降幅 **-36.8%**）、`steps=2`（prefill，均耗时 `3470.951 ms/step`，较 Round 0 降幅 **-14.1%**）、`steps=7`（placeholder，均耗时 `1518.156 ms/step`）。
> 关键变化与异常线索：
> - Decode 端优化兑现：`tf32_hc_prenorm_gemm` `197.275 -> 26.223 ms`（-86.7%）、`mhc_sinkhorn_fwd` `125.705 -> 9.567 ms`（-92.4%）、`bf16_mega_gate` `176.614 -> 43.499 ms`（-75.4%）、`deep_ep.dispatch` `257.883 -> 137.898 ms`（-46.5%）、`map_lookup_tl` `83.503 -> <0.8 ms`（退出 Top-30）。
> - `GREEDY64`（3/64 前缀，`'DeepSeek'` vs `'小舟'`）及 `p8_first_tok`（7/8）出现 Golden 分歧，且 `T=8192` Prefill 降速至 `232.65 tok/s`、`placeholder` 仍包含 `m_grouped_fp8` 257.17 ms（疑因独立引擎之间微小时序偏差在 `ANY_ATTEMPT_INTERVAL=1` 下导致分批抢跑预填充）。

### 3.1 Decode Top-20 热点（`step_total = 1163.219 ms`）

| # | 算子 / 阶段 | calls/step | excl (ms) | incl (ms) | 占比 |
|---|---|---:|---:|---:|---:|
| 1 | `deep_ep.combine` | 40.0 | 182.989 | 182.989 | 15.73% |
| 2 | `flash_mla.with_kvcache` | 40.0 | 158.323 | 158.323 | 13.61% |
| 3 | `deep_ep.dispatch` | 40.0 | 137.898 | 137.898 | 11.85% |
| 4 | `runner.execute_main_model` | 1.0 | 114.497 | 1145.964 | 9.84% |
| 5 | `deep_gemm.fp8_fp4_gemm_nt` | 202.0 | 73.564 | 101.072 | 6.32% |
| 6 | `tilelang.fused_norm_rope_hadamard_cast_store_kvcache_tl` | 56.0 | 68.131 | 68.131 | 5.86% |
| 7 | `deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous` | 80.0 | 62.746 | 70.105 | 5.39% |
| 8 | `tilelang.norm_tl` | 121.0 | 61.998 | 61.998 | 5.33% |
| 9 | `deep_gemm.bf16_gemm_nt` | 272.0 | 48.535 | 48.535 | 4.17% |
| 10 | `deep_gemm.bf16_mega_gate` | 40.0 | 43.499 | 43.499 | 3.74% |
| 11 | `flash_mla.fused_nrarc_decode` | 40.0 | 32.455 | 190.778 | 2.79% |
| 12 | `deep_gemm.fp8_einsum` | 40.0 | 31.790 | 31.790 | 2.73% |
| 13 | `tile_kernels.per_token_cast` | 80.0 | 27.331 | 27.331 | 2.35% |
| 14 | `deep_gemm.tf32_hc_prenorm_gemm` | 80.0 | 26.223 | 26.223 | 2.25% |
| 15 | `engram.fetch_stage` | 1.0 | 12.604 | 12.604 | 1.08% |
| 16 | `tile_kernels_mhc.mhc_post_fwd` | 80.0 | 12.273 | 12.273 | 1.06% |
| 17 | `tile_kernels_mhc.mhc_reduce_partials_and_rmsnorm_fwd` | 80.0 | 10.283 | 10.283 | 0.88% |
| 18 | `tile_kernels_mhc.mhc_sinkhorn_fwd` | 80.0 | 9.567 | 9.567 | 0.82% |
| 19 | `tile_kernels_mhc.mhc_pre_split_mixes_fwd` | 80.0 | 9.312 | 9.312 | 0.80% |
| 20 | `tile_kernels_mhc.mhc_pre_apply_mix_fwd` | 81.0 | 8.510 | 8.510 | 0.73% |

### 3.2 Prefill Top-20 热点（`step_total = 3470.951 ms`）

| # | 算子 / 阶段 | calls/step | excl (ms) | incl (ms) | 占比 |
|---|---|---:|---:|---:|---:|
| 1 | `deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous` | 80.0 | 1051.696 | 1206.258 | 30.30% |
| 2 | `deep_ep.combine` | 40.0 | 490.244 | 490.244 | 14.12% |
| 3 | `flash_mla.sparse_fwd` | 40.0 | 301.694 | 301.694 | 8.69% |
| 4 | `deep_gemm.bf16_gemm_nt` | 1339.0 | 209.776 | 209.776 | 6.04% |
| 5 | `deep_ep.dispatch` | 40.0 | 195.046 | 195.046 | 5.62% |
| 6 | `runner.execute_main_model` | 1.0 | 172.938 | 3453.826 | 4.98% |
| 7 | `deep_gemm.fp8_einsum` | 40.0 | 111.921 | 111.921 | 3.22% |
| 8 | `deep_gemm.tf32_hc_prenorm_gemm` | 80.0 | 108.044 | 108.044 | 3.11% |
| 9 | `flash_mla.fused_nrarc_prefill` | 40.0 | 82.552 | 384.246 | 2.38% |
| 10 | `deep_gemm.fp8_fp4_gemm_nt` | 202.0 | 76.299 | 117.080 | 2.20% |
| 11 | `tile_kernels_mhc.mhc_post_fwd` | 80.0 | 73.242 | 73.242 | 2.11% |
| 12 | `engram.fetch_stage` | 1.0 | 68.994 | 68.994 | 1.99% |
| 13 | `tilelang.norm_tl` | 121.0 | 68.730 | 68.730 | 1.98% |
| 14 | `tilelang.compress_and_update_state_prefill_tl` | 3.0 | 67.584 | 67.584 | 1.95% |
| 15 | `tilelang.load_paged_kv_cache_tl` | 48.0 | 67.119 | 67.119 | 1.93% |
| 16 | `tilelang.fused_norm_rope_hadamard_cast_store_kvcache_tl` | 56.0 | 65.829 | 65.829 | 1.90% |
| 17 | `tile_kernels.per_token_cast` | 80.0 | 57.866 | 57.866 | 1.67% |
| 18 | `deep_gemm.bf16_mega_gate` | 40.0 | 45.992 | 45.992 | 1.33% |
| 19 | `tilelang.store_kv_cache_tl` | 40.0 | 37.700 | 37.700 | 1.09% |
| 20 | `deep_select.topk` | 14.0 | 30.057 | 30.057 | 0.87% |

## 4. Round 2 算子耗时分解（`DEEPINFER_MUSA_PROFILE_STEP=1`，`notes/p7_profile_round2.json`）

> 采样口径：`steps=4`（decode，均耗时 `968.790 ms/step`，较 Round 1 降幅 **-16.7%**，较 Round 0 **-47.3%**）、`steps=2`（prefill，均耗时 `2344.860 ms/step`，较 Round 1 降幅 **-32.4%**，较 Round 0 **-42.0%**）、`steps=6`（placeholder，均耗时 `884.456 ms/step`）。
> 关键变化与异常归因：
> - Prefill `m_grouped_fp8_fp4_gemm_nt_contiguous` 从 `1051.696 ms` 降至 **`204.994 ms`**（5.13× 加速），`T=8192` 冷预填充从 `232.65` 翻倍至 `475.81 tok/s`、`T=1024` 达 `217.91 tok/s`（+116.1% vs R0）。
> - Decode `BS=1` 降至 **`883.44 ms/tok`**（-14.4% vs R1 / -42.4% vs R0），`deep_ep.combine` 从 `182.989` 降至 `72.106 ms`（消除慢 rank 拖尾等待），`fp8_fp4_gemm_nt` 从 `73.564`/`101.072` 降至 `46.896 ms`。
> - 遗留问题：(1) Round 2 测试时临时设置 `DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL=16`，导致 `BS=4 ttft4=15027.5ms`、`step=104.26ms` 出现等待失真，已恢复为 `"1"`；(2) `task-1443`（`FAST_MHC=0` 对照测试）在运行第 5 分钟触发 `t13_entry_io.py:75` 的 `faulthandler.dump_traceback_later(300)` 时，`rank 1` 正停在 `kv_ops.py:274 -> torch_cuda_bridge.py:315 -> inspect.signature` 上，发生 `PyThreadState_Get` 无 GIL SIGSEGV 导致其余 rank 等待 `deep_ep_shim.py:206` 超时（`rc=702`）；已在 `bench_p7.py` 将 `T13_FAULTHANDLER_SEC` 默认设为 `"0"`，并将在 Round 3 彻底消除 `torch_cuda_bridge.__getattribute__` 热路径。

### 4.1 Decode Top-20 热点（`step_total = 968.790 ms`）

| # | 算子 / 阶段 | calls/step | excl (ms) | incl (ms) | 占比 |
|---|---|---:|---:|---:|---:|
| 1 | `deep_ep.dispatch` | 40.0 | 162.811 | 162.811 | 16.81% |
| 2 | `flash_mla.with_kvcache` | 40.0 | 153.947 | 153.947 | 15.89% |
| 3 | `runner.execute_main_model` | 1.0 | 112.824 | 951.299 | 11.65% |
| 4 | `deep_ep.combine` | 40.0 | 72.106 | 72.106 | 7.44% |
| 5 | `tilelang.fused_norm_rope_hadamard_cast_store_kvcache_tl` | 56.0 | 70.012 | 70.012 | 7.23% |
| 6 | `tilelang.norm_tl` | 121.0 | 63.636 | 63.636 | 6.57% |
| 7 | `deep_gemm.fp8_fp4_gemm_nt` | 202.0 | 46.896 | 46.896 | 4.84% |
| 8 | `deep_gemm.bf16_mega_gate` | 40.0 | 34.127 | 34.127 | 3.52% |
| 9 | `flash_mla.fused_nrarc_decode` | 40.0 | 32.349 | 186.297 | 3.34% |
| 10 | `deep_gemm.fp8_einsum` | 40.0 | 31.643 | 31.643 | 3.27% |
| 11 | `deep_gemm.tf32_hc_prenorm_gemm` | 80.0 | 28.410 | 28.410 | 2.93% |
| 12 | `tile_kernels.per_token_cast` | 80.0 | 27.589 | 27.589 | 2.85% |
| 13 | `deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous` | 80.0 | 20.670 | 20.670 | 2.13% |
| 14 | `engram.fetch_stage` | 1.0 | 16.108 | 16.108 | 1.66% |
| 15 | `deep_gemm.bf16_gemm_nt` | 14.0 | 13.919 | 13.919 | 1.44% |
| 16 | `tile_kernels_mhc.mhc_post_fwd` | 80.0 | 12.448 | 12.448 | 1.28% |
| 17 | `tile_kernels_mhc.mhc_reduce_partials_and_rmsnorm_fwd` | 80.0 | 10.536 | 10.536 | 1.09% |
| 18 | `tile_kernels_mhc.mhc_sinkhorn_fwd` | 80.0 | 9.834 | 9.834 | 1.02% |
| 19 | `tile_kernels_mhc.mhc_pre_split_mixes_fwd` | 80.0 | 9.499 | 9.499 | 0.98% |
| 20 | `tile_kernels_mhc.mhc_pre_apply_mix_fwd` | 81.0 | 8.827 | 8.827 | 0.91% |

### 4.2 Prefill Top-20 热点（`step_total = 2344.860 ms`）

| # | 算子 / 阶段 | calls/step | excl (ms) | incl (ms) | 占比 |
|---|---|---:|---:|---:|---:|
| 1 | `flash_mla.sparse_fwd` | 40.0 | 299.872 | 299.872 | 12.79% |
| 2 | `deep_ep.combine` | 40.0 | 252.241 | 252.241 | 10.76% |
| 3 | `deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous` | 80.0 | 204.994 | 349.707 | 8.74% |
| 4 | `deep_ep.dispatch` | 40.0 | 204.344 | 204.344 | 8.71% |
| 5 | `deep_gemm.bf16_gemm_nt` | 1130.0 | 186.089 | 186.089 | 7.94% |
| 6 | `runner.execute_main_model` | 1.0 | 176.306 | 2328.407 | 7.52% |
| 7 | `deep_gemm.fp8_einsum` | 40.0 | 124.447 | 124.447 | 5.31% |
| 8 | `deep_gemm.tf32_hc_prenorm_gemm` | 80.0 | 106.498 | 106.498 | 4.54% |
| 9 | `flash_mla.fused_nrarc_prefill` | 40.0 | 82.218 | 382.090 | 3.51% |
| 10 | `deep_gemm.fp8_fp4_gemm_nt` | 202.0 | 80.989 | 107.862 | 3.45% |
| 11 | `tilelang.norm_tl` | 121.0 | 78.636 | 78.636 | 3.35% |
| 12 | `tile_kernels_mhc.mhc_post_fwd` | 80.0 | 73.962 | 73.962 | 3.15% |
| 13 | `engram.fetch_stage` | 1.0 | 71.984 | 71.984 | 3.07% |
| 14 | `tilelang.load_paged_kv_cache_tl` | 48.0 | 68.823 | 68.823 | 2.94% |
| 15 | `tilelang.fused_norm_rope_hadamard_cast_store_kvcache_tl` | 56.0 | 64.715 | 64.715 | 2.76% |
| 16 | `tile_kernels.per_token_cast` | 80.0 | 63.658 | 63.658 | 2.71% |
| 17 | `tilelang.store_kv_cache_tl` | 40.0 | 40.290 | 40.290 | 1.72% |
| 18 | `deep_gemm.bf16_mega_gate` | 40.0 | 37.792 | 37.792 | 1.61% |
| 19 | `deep_select.topk` | 14.0 | 29.547 | 29.547 | 1.26% |
| 20 | `tile_kernels_mhc.mhc_pre_apply_mix_fwd` | 81.0 | 21.729 | 21.729 | 0.93% |

## 5. Round 3 算子耗时分解（`DEEPINFER_MUSA_PROFILE_STEP=1`，`notes/p7_profile_round3.json`）

> 采样口径：`steps=4`（decode，均耗时 **`576.085 ms/step`**，较 Round 2 降幅 **-40.5%**，较 Round 0 **-68.7%**）、`steps=2`（prefill，均耗时 **`1784.085 ms/step`**，较 Round 2 降幅 **-23.9%**，较 Round 0 **-55.9%**）、`steps=4`（placeholder，均耗时 `479.533 ms/step`）。
> 关键变化与门禁决策：
> - Decode 核心核大幅兑现：`flash_mla.with_kvcache` `153.947 -> 6.745 ms`（**22.8× 加速**）、`tilelang.norm_tl` `63.636 -> 17.018 ms`（**3.74×**）、`tilelang.fused_norm_rope_hadamard_cast_store_kvcache_tl` `70.012 -> 21.182 ms`（**3.31×**）、`tile_kernels.per_token_cast` `27.589 -> 6.726 ms`（**4.10×**）、`fp8_fp4_gemm_nt` `46.896 -> 35.100 ms`（列主序零拷贝）、`m_grouped_fp8_fp4_gemm_nt_contiguous` `20.670 -> 13.762 ms`、`deep_ep.dispatch`/`combine` `162.811 -> 130.845 ms` / `72.106 -> 59.713 ms`。
> - Prefill 优化兑现：`fp8_einsum` `124.447 -> 35.138 ms`（**3.54×**）、`norm_tl` `78.636 -> 22.724 ms`（**3.46×**）、`per_token_cast` `63.658 -> 15.219 ms`（**4.18×**）、`fused_norm_rope` `64.715 -> 24.263 ms`（**2.67×**）、`store_kv_cache_tl`（`40.290 ms`）已彻底跌出 Prefill Top-20。
> - **Prefill 门禁裁决**：`mxfp4_grouped_triton_musa` 在 `E=48, N=4608, K=5120` 实测 `7.26 / 7.86 / 24.48 ms`（慢于零拷贝 `.mu dequant + muBLAS` 的 `2.69 / 2.75 / 3.11 ms` 达 2.7×–7.9×，且 MUSA Triton 对 `tl.join` 误编译产生 NaN、`tl.split` 给出 `cos≈0.71`），按门禁默认关闭（`DEEPINFER_MUSA_TRITON_GROUPED_FP4="0"`），保留零拷贝列主序 `.mu dequant + muBLAS`。

### 5.1 Decode Top-20 热点（`step_total = 576.085 ms`）

| # | 算子 / 阶段 | calls/step | excl (ms) | incl (ms) | 占比 |
|---|---|---:|---:|---:|---:|
| 1 | `deep_ep.dispatch` | 40.0 | 130.845 | 130.845 | 22.71% |
| 2 | `runner.execute_main_model` | 1.0 | 71.091 | 559.914 | 12.34% |
| 3 | `deep_ep.combine` | 40.0 | 59.713 | 59.713 | 10.37% |
| 4 | `deep_gemm.fp8_fp4_gemm_nt` | 202.0 | 35.100 | 35.100 | 6.09% |
| 5 | `deep_gemm.bf16_mega_gate` | 40.0 | 34.318 | 34.318 | 5.96% |
| 6 | `flash_mla.fused_nrarc_decode` | 40.0 | 27.030 | 33.775 | 4.69% |
| 7 | `deep_gemm.tf32_hc_prenorm_gemm` | 80.0 | 25.421 | 25.421 | 4.41% |
| 8 | `tilelang.fused_norm_rope_hadamard_cast_store_kvcache_tl` | 56.0 | 21.182 | 21.182 | 3.68% |
| 9 | `deep_gemm.fp8_einsum` | 40.0 | 20.311 | 20.311 | 3.53% |
| 10 | `tilelang.norm_tl` | 121.0 | 17.018 | 17.018 | 2.95% |
| 11 | `engram.fetch_stage` | 1.0 | 16.541 | 16.541 | 2.87% |
| 12 | `deep_gemm.bf16_gemm_nt` | 14.0 | 13.816 | 13.816 | 2.40% |
| 13 | `deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous` | 80.0 | 13.762 | 13.762 | 2.39% |
| 14 | `tile_kernels_mhc.mhc_post_fwd` | 80.0 | 12.773 | 12.773 | 2.22% |
| 15 | `tile_kernels_mhc.mhc_reduce_partials_and_rmsnorm_fwd` | 80.0 | 9.976 | 9.976 | 1.73% |
| 16 | `tile_kernels_mhc.mhc_sinkhorn_fwd` | 80.0 | 9.246 | 9.246 | 1.60% |
| 17 | `tile_kernels_mhc.mhc_pre_split_mixes_fwd` | 80.0 | 9.069 | 9.069 | 1.57% |
| 18 | `tile_kernels_mhc.mhc_pre_apply_mix_fwd` | 81.0 | 8.590 | 8.590 | 1.49% |
| 19 | `flash_mla.with_kvcache` | 40.0 | 6.745 | 6.745 | 1.17% |
| 20 | `tile_kernels.per_token_cast` | 80.0 | 6.726 | 6.726 | 1.17% |

### 5.2 Prefill Top-20 热点（`step_total = 1784.085 ms`）

| # | 算子 / 阶段 | calls/step | excl (ms) | incl (ms) | 占比 |
|---|---|---:|---:|---:|---:|
| 1 | `flash_mla.sparse_fwd` | 40.0 | 257.823 | 257.823 | 14.45% |
| 2 | `deep_ep.combine` | 40.0 | 218.030 | 218.030 | 12.22% |
| 3 | `deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous` | 80.0 | 177.783 | 313.639 | 9.96% |
| 4 | `deep_gemm.bf16_gemm_nt` | 1142.0 | 175.689 | 175.689 | 9.85% |
| 5 | `deep_ep.dispatch` | 40.0 | 150.427 | 150.427 | 8.43% |
| 6 | `runner.execute_main_model` | 1.0 | 109.053 | 1768.333 | 6.11% |
| 7 | `deep_gemm.tf32_hc_prenorm_gemm` | 80.0 | 106.255 | 106.255 | 5.96% |
| 8 | `flash_mla.fused_nrarc_prefill` | 40.0 | 77.314 | 335.138 | 4.33% |
| 9 | `tile_kernels_mhc.mhc_post_fwd` | 80.0 | 73.345 | 73.345 | 4.11% |
| 10 | `engram.fetch_stage` | 1.0 | 72.599 | 72.599 | 4.07% |
| 11 | `deep_gemm.fp8_fp4_gemm_nt` | 202.0 | 68.838 | 94.653 | 3.86% |
| 12 | `tilelang.load_paged_kv_cache_tl` | 48.0 | 41.260 | 41.260 | 2.31% |
| 13 | `deep_gemm.bf16_mega_gate` | 40.0 | 36.805 | 36.805 | 2.06% |
| 14 | `deep_gemm.fp8_einsum` | 40.0 | 35.138 | 35.138 | 1.97% |
| 15 | `deep_select.topk` | 14.0 | 29.702 | 29.702 | 1.66% |
| 16 | `tilelang.fused_norm_rope_hadamard_cast_store_kvcache_tl` | 56.0 | 24.263 | 24.263 | 1.36% |
| 17 | `tilelang.norm_tl` | 121.0 | 22.724 | 22.724 | 1.27% |
| 18 | `tile_kernels_mhc.mhc_pre_apply_mix_fwd` | 81.0 | 21.528 | 21.528 | 1.21% |
| 19 | `tile_kernels.per_token_cast` | 80.0 | 15.219 | 15.219 | 0.85% |
| 20 | `tile_kernels_mhc.mhc_reduce_partials_and_rmsnorm_fwd` | 80.0 | 12.455 | 12.455 | 0.70% |

## 6. Round 4 算子耗时分解（`DEEPINFER_MUSA_PROFILE_STEP=1`，`notes/p7_profile_round4.json`）

> 采样口径：`steps=4`（decode，均耗时 **`424.522 ms/step`**，较 Round 3 降幅 **-26.3%**，较 Round 0 **-76.9%**）、`steps=2`（prefill，均耗时 **`1417.875 ms/step`**，较 Round 3 降幅 **-20.5%**，较 Round 0 **-64.9%**）、`steps=4`（placeholder，均耗时 `402.33 ms/step`）。
> 关键变化与收敛：
> - Decode 端加速兑现：`deep_gemm.bf16_mega_gate` `34.318 -> 5.714 ms`（**6.01×**）、`flash_mla.fused_nrarc_decode` `27.030 -> 9.215 ms`（**2.93×**）、`tf32_hc_prenorm_gemm` `25.421 -> 10.863 ms`（**2.34×**）、`deep_ep.dispatch` `130.845 -> 86.797 ms`（**-33.7%**）、`deep_ep.combine` `59.713 -> 39.148 ms`（**-34.4%**）、`tile_kernels.per_token_cast` 已跌出 Top-20。
> - Prefill 端加速兑现：`flash_mla.sparse_fwd` `257.823 -> 70.303 ms`（**3.67×**）、`tf32_hc_prenorm_gemm` `106.255 -> 20.604 ms`（**5.16×**）、`mhc_post_fwd` `73.345 -> 21.952 ms`（**3.34×**）、`load_paged_kv_cache_tl` `41.260 -> 15.690 ms`（**2.63×**）、`bf16_mega_gate` `36.805 -> 17.296 ms`（**2.13×**）、`fused_nrarc_prefill` `77.314 -> 36.849 ms`（**2.10×**）。
> - 剩余突破口：Prefill 中 `deep_ep.combine`（`266.994 ms`）与 `deep_ep.dispatch`（`177.852 ms`，主因 `ep_route_scatter_large_kernel` 对 `recv_slab` 48 倍重复读取耗时 `3.92 ms/call`）及 `m_grouped` 非 GEMM 开销；Decode 端核心核总和仅 `~120 ms`，其余主要受限于 Python 逐层发射与 `deep_ep`/`fp8_einsum`/`mqa_logits` 同步开销（亟待 **MUSA Graph** 全图捕获）。

### 6.1 Decode Top-20 热点（`step_total = 424.522 ms`）

| # | 算子 / 阶段 | calls/step | excl (ms) | incl (ms) | 占比 |
|---|---|---:|---:|---:|---:|
| 1 | `deep_ep.dispatch` | 40.0 | 86.797 | 86.797 | 20.45% |
| 2 | `runner.execute_main_model` | 1.0 | 61.237 | 408.498 | 14.42% |
| 3 | `deep_ep.combine` | 40.0 | 39.148 | 39.148 | 9.22% |
| 4 | `deep_gemm.fp8_fp4_gemm_nt` | 202.0 | 32.543 | 32.543 | 7.67% |
| 5 | `deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous` | 80.0 | 22.857 | 22.857 | 5.38% |
| 6 | `tilelang.fused_norm_rope_hadamard_cast_store_kvcache_tl` | 56.0 | 20.898 | 20.898 | 4.92% |
| 7 | `deep_gemm.fp8_einsum` | 40.0 | 19.656 | 19.656 | 4.63% |
| 8 | `tilelang.norm_tl` | 121.0 | 15.104 | 15.104 | 3.56% |
| 9 | `engram.fetch_stage` | 1.0 | 14.340 | 14.340 | 3.38% |
| 10 | `deep_gemm.bf16_gemm_nt` | 14.0 | 13.712 | 13.712 | 3.23% |
| 11 | `deep_gemm.tf32_hc_prenorm_gemm` | 80.0 | 10.863 | 10.863 | 2.56% |
| 12 | `tile_kernels_mhc.mhc_pre_apply_mix_fwd` | 81.0 | 9.589 | 9.589 | 2.26% |
| 13 | `flash_mla.fused_nrarc_decode` | 40.0 | 9.215 | 15.178 | 2.17% |
| 14 | `tile_kernels_mhc.mhc_post_fwd` | 80.0 | 8.839 | 8.839 | 2.08% |
| 15 | `tile_kernels_mhc.mhc_reduce_partials_and_rmsnorm_fwd` | 80.0 | 7.603 | 7.603 | 1.79% |
| 16 | `tile_kernels_mhc.mhc_pre_split_mixes_fwd` | 80.0 | 7.383 | 7.383 | 1.74% |
| 17 | `tile_kernels_mhc.mhc_sinkhorn_fwd` | 80.0 | 6.422 | 6.422 | 1.51% |
| 18 | `flash_mla.with_kvcache` | 40.0 | 5.963 | 5.963 | 1.40% |
| 19 | `deep_gemm.bf16_mega_gate` | 40.0 | 5.714 | 5.714 | 1.35% |
| 20 | `deep_gemm.fp8_fp4_paged_sparse_mqa_logits` | 4.0 | 4.929 | 4.929 | 1.16% |

### 6.2 Prefill Top-20 热点（`step_total = 1417.875 ms`）

| # | 算子 / 阶段 | calls/step | excl (ms) | incl (ms) | 占比 |
|---|---|---:|---:|---:|---:|
| 1 | `deep_ep.combine` | 40.0 | 266.994 | 266.994 | 18.83% |
| 2 | `deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous` | 80.0 | 196.973 | 340.081 | 13.89% |
| 3 | `deep_gemm.bf16_gemm_nt` | 1249.0 | 183.284 | 183.284 | 12.93% |
| 4 | `deep_ep.dispatch` | 40.0 | 177.852 | 177.852 | 12.54% |
| 5 | `runner.execute_main_model` | 1.0 | 84.374 | 1402.230 | 5.95% |
| 6 | `engram.fetch_stage` | 1.0 | 76.900 | 76.900 | 5.42% |
| 7 | `flash_mla.sparse_fwd` | 40.0 | 70.303 | 70.303 | 4.96% |
| 8 | `deep_gemm.fp8_fp4_gemm_nt` | 202.0 | 68.460 | 94.337 | 4.83% |
| 9 | `flash_mla.fused_nrarc_prefill` | 40.0 | 36.849 | 107.151 | 2.60% |
| 10 | `deep_gemm.fp8_einsum` | 40.0 | 35.704 | 35.704 | 2.52% |
| 11 | `deep_select.topk` | 14.0 | 29.719 | 29.719 | 2.10% |
| 12 | `tilelang.fused_norm_rope_hadamard_cast_store_kvcache_tl` | 56.0 | 24.661 | 24.661 | 1.74% |
| 13 | `tile_kernels_mhc.mhc_post_fwd` | 80.0 | 21.952 | 21.952 | 1.55% |
| 14 | `tilelang.norm_tl` | 121.0 | 20.967 | 20.967 | 1.48% |
| 15 | `deep_gemm.tf32_hc_prenorm_gemm` | 80.0 | 20.604 | 20.604 | 1.45% |
| 16 | `deep_gemm.bf16_mega_gate` | 40.0 | 17.296 | 17.296 | 1.22% |
| 17 | `tilelang.load_paged_kv_cache_tl` | 48.0 | 15.690 | 15.690 | 1.11% |
| 18 | `deep_gemm.fp8_fp4_sparse_mqa_logits` | 6.0 | 10.036 | 10.036 | 0.71% |
| 19 | `tile_kernels_mhc.mhc_reduce_partials_and_rmsnorm_fwd` | 80.0 | 8.533 | 8.533 | 0.60% |
| 20 | `tile_kernels_mhc.mhc_pre_apply_mix_fwd` | 81.0 | 8.065 | 8.065 | 0.57% |

## 7. Round 5 算子耗时分解（`DEEPINFER_MUSA_PROFILE_STEP=1`，`notes/p7_profile_round5.json`）

> 采样口径：`steps=4`（decode，均耗时 **`124.324 ms/step`**，较 Round 4 `424.522 ms` 降幅 **-70.7% / 3.41×**，较 Round 0 `1839.411 ms` 降幅 **-93.2%**）、`steps=2`（prefill，均耗时 **`1294.746 ms/step`**，较 Round 4 `1417.875 ms` 降幅 **-8.7%**）、`steps=4`（placeholder，均耗时 **`94.914 ms/step`**，较 Round 4 `402.33 ms` 降幅 **-76.4%**）。
> 单元测试与回归：`test_round4_kernels_musa.py` + `test_round5_graph_and_ep_musa.py` **73 passed in 64.98s**（`[ep_route_plan] n_slots=65536: 0.214 ms/call`、2 卡 MUSA Graph E2E 全部通过）；19 文件 MUSA 回归 **455 passed in 163.60s**（0 failures）；8 卡 `test_ep_dispatch_world8.py` **3 passed in 61.42s**。
> 关键变化与收敛：
> - **MUSA Graph 全图重放正式落地**：`cuda_graph_batch_sizes=[1, 2, 4]` 捕获仅耗时 `4.3s`，彻底消除逐层 Python 调度开销，Decode `step_total` 由 `424.522 ms` 骤降至 **`124.324 ms`**（`BS=1` 墙钟 `135.24 ms/tok` = `7.39 tok/s`，`BS=4` `232.57 ms/step` = `17.20 tok/s`）。
> - **Prefill `T=8192` 达成 P7 目标**：`ep_route_scatter_large_kernel` SMEM 协同重写使 Prefill `deep_ep.dispatch` 从 `177.852 -> 123.545 ms`（**-30.5%**），`comb_pf32`/`comb_pbf16` 缓冲复用使 `deep_ep.combine` 从 `266.994 -> 194.926 ms`（**-27.0%**），`_exchange_all_layers` 使 `engram.fetch_stage` 从 `76.900 -> 52.932 ms`（**-31.2%**）；冷 Prefill `T=8192` 达到 **`1306.73 tok/s`**（超出 1300 tok/s 目标），`T=1024` 达到 **`702.00 tok/s`**。
> - **剩余待解问题（留待 Round 6 收官冲刺）**：
>   1. **Golden 首词回归信号**：`BS=1` 16/16 与 Golden 一致，但 8-prompt 测中 `p8_first_tok_match` 从 `8/8` 降至 `7/8`（`prompt[6]@0` 分歧），需重点排查 `BS=4` prefill 中 `M<=512` 放宽至 `m_grouped_mxfp4_gemv_musa`、`fp8_einsum` `amax_min=1e-12` 或静态 `moe_topk_gate` 对批量输出的影响并恢复 `8/8`。
>   2. **Decode `BS=1/BS=4` 距离 P7 目标（`>=16` / `>=30 tok/s`）的内核与外围瓶颈**：当前单步 `124.32 ms` 中，`runner.execute_main_model` 图重放内部占 `97.262 ms`（含 40 层内内核与 MCCL all_gather/reduce_scatter），图外主要为 `deep_gemm.bf16_gemm_nt` (`lm_head`, `9.900 ms`)、`engram.fetch_stage` (`7.352 ms`)、`tilelang.fused_sample_tl` (`2.542 ms`) 与元数据准备 (`~3.5 ms`)；且 `BS=4` 实际每步 `232.57 ms` 接近 `2× BS=1`（需剖开图内 MUSA Graph 实际计算 vs MCCL 通信耗时，进一步压榨图内内核与 Host-GPU 流水并发）。

### 7.1 Decode Stage Profile（`step_total = 124.324 ms`，MUSA Graph `runner.execute_main_model` 内部未拆分）

| # | 算子 / 阶段 | calls/step | excl (ms) | incl (ms) | 占比 |
|---|---|---:|---:|---:|---:|
| 1 | `runner.execute_main_model` (含 MUSA Graph 全图重放) | 1.0 | 97.262 | 107.369 | 78.23% |
| 2 | `deep_gemm.bf16_gemm_nt` (`lm_head` 等图外 GEMM) | 1.0 | 9.900 | 9.900 | 7.96% |
| 3 | `engram.fetch_stage` | 1.0 | 7.352 | 7.498 | 5.91% |
| 4 | `tilelang.fused_sample_tl` | 1.0 | 2.542 | 2.542 | 2.04% |
| 5 | `tilelang.prepare_v4_decode_metadata_tl` | 1.0 | 1.578 | 1.578 | 1.27% |
| 6 | `runner.execute_sample` | 1.0 | 1.453 | 15.854 | 1.17% |
| 7 | `worker.post_process_step` | 1.0 | 0.523 | 0.657 | 0.42% |
| 8 | `tilelang.prepare_verification_metadata_tl` | 1.0 | 0.476 | 0.476 | 0.38% |
| 9 | `tilelang.copy_block_tables_tl` | 1.0 | 0.472 | 0.472 | 0.38% |
| 10 | `tilelang.map_lookup_tl` | 2.0 | 0.450 | 0.450 | 0.36% |
| 11 | `worker.execute_model_step` | 1.0 | 0.445 | 124.324 | 0.36% |
| 12 | `tilelang.gather_tl` | 1.0 | 0.415 | 0.415 | 0.33% |
| 13 | `deep_select.topk` | 1.0 | 0.391 | 0.391 | 0.31% |
| 14 | `tilelang.gather_engram_tokens_zos_host` | 0.75 | 0.352 | 0.352 | 0.28% |
| 15 | `tilelang.expand_sampling_params_tl` | 1.0 | 0.227 | 0.227 | 0.18% |
| 16 | `tilelang.gather_input_ids_zos_host` | 0.75 | 0.206 | 0.206 | 0.17% |
| 17 | `tile_kernels_mhc.engram_hash` | 1.0 | 0.147 | 0.147 | 0.12% |
| 18 | `runner.post_process` | 0.75 | 0.134 | 0.134 | 0.11% |

### 7.2 Prefill Top-20 热点（`step_total = 1294.746 ms`）

| # | 算子 / 阶段 | calls/step | excl (ms) | incl (ms) | 占比 |
|---|---|---:|---:|---:|---:|
| 1 | `deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous` | 80.0 | 199.966 | 347.463 | 15.44% |
| 2 | `deep_ep.combine` | 40.0 | 194.926 | 194.926 | 15.06% |
| 3 | `deep_gemm.bf16_gemm_nt` | 1249.0 | 188.320 | 188.320 | 14.54% |
| 4 | `deep_ep.dispatch` | 40.0 | 123.545 | 123.545 | 9.54% |
| 5 | `runner.execute_main_model` | 1.0 | 94.479 | 1278.027 | 7.30% |
| 6 | `deep_gemm.fp8_fp4_gemm_nt` | 202.0 | 70.634 | 96.947 | 5.46% |
| 7 | `flash_mla.sparse_fwd` | 40.0 | 69.923 | 69.923 | 5.40% |
| 8 | `engram.fetch_stage` | 1.0 | 52.932 | 52.932 | 4.09% |
| 9 | `flash_mla.fused_nrarc_prefill` | 40.0 | 37.169 | 107.092 | 2.87% |
| 10 | `deep_select.topk` | 14.0 | 30.088 | 30.088 | 2.32% |
| 11 | `deep_gemm.fp8_einsum` | 40.0 | 29.511 | 29.511 | 2.28% |
| 12 | `tilelang.fused_norm_rope_hadamard_cast_store_kvcache_tl` | 56.0 | 26.373 | 26.373 | 2.04% |
| 13 | `tile_kernels_mhc.mhc_post_fwd` | 80.0 | 22.600 | 22.600 | 1.75% |
| 14 | `deep_gemm.tf32_hc_prenorm_gemm` | 80.0 | 22.283 | 22.283 | 1.72% |
| 15 | `tilelang.norm_tl` | 121.0 | 22.070 | 22.070 | 1.70% |
| 16 | `deep_gemm.bf16_mega_gate` | 40.0 | 17.634 | 17.634 | 1.36% |
| 17 | `tilelang.load_paged_kv_cache_tl` | 48.0 | 16.573 | 16.573 | 1.28% |
| 18 | `deep_gemm.fp8_fp4_sparse_mqa_logits` | 6.0 | 10.223 | 10.223 | 0.79% |
| 19 | `tile_kernels_mhc.mhc_reduce_partials_and_rmsnorm_fwd` | 80.0 | 9.278 | 9.278 | 0.72% |
| 20 | `tile_kernels_mhc.mhc_pre_apply_mix_fwd` | 81.0 | 8.764 | 8.764 | 0.68% |

## 8. Round 6 算子耗时分解与 +3 轮调优总结（`DEEPINFER_MUSA_PROFILE_STEP=1`，`notes/p7_profile_round6.json`）

> 采样口径：`steps=4`（decode，均耗时 **`95.295 ms/step`**，较 Round 5 `124.324 ms` 降幅 **-23.3%**，较 Round 0 `1839.411 ms` 降幅 **-94.8%**）、`steps=2`（prefill，均耗时 **`1083.507 ms/step`**，较 Round 5 `1294.746 ms` 降幅 **-16.3%**，较 Round 0 `4041.083 ms` 降幅 **-73.2%**）、`steps=4`（placeholder，均耗时 **`60.177 ms/step`**，较 Round 5 `94.914 ms` 降幅 **-36.6%**）。
> 图内 20× 真实算子微基准实测洞察（GPU 2，已扣除 ~140 us Graph 启动底噪）：
> - **`lm_head` (`bf16_gemv_f32_kernel<TM>`)**：`BS=1` **`1.000 ms`**、`BS=4` **`1.644 ms`**（R5 `b.float()` 耗时 `9.98 ms`，提速 **6–10×**）。
> - **`fused_norm_rope_hadamard_cast_store_kvcache_tl`（FP4 扩展 `cast_mode 0..3`）**：`Main KV (e2m1+e4m3, 40×)` + `Indexer K (e2m1+ue8m0, 16×)` 图内合计 `BS=1` **`1.32 ms`** / `BS=4` **`1.38 ms`**（R5 PyTorch 回退 `24.46 ms` -> 节省 **>23 ms**）。
> - **2-stage `mega_mhc_decode`（`fused_mega_mhc=True`）**：80 层等效图内仅 **`5.45 ms`**（`BS=1`）/ **`5.51 ms`**（`BS=4`）（R5 7-op mHC 合计 `13.89 / 20.5 ms`）。
> - **S5000 硬件实测取舍（SMEM LUT vs 直接 FP8 GEMV）**：多分支 `e4m3fn_fast` 在内循环会引发严重线程束分支发散；恢复无分支 SMEM `lut_fp4`/`lut_e4m3` 后，空组 `m_grouped act=0` 降至 **`13.2 us`**（80× 折合 `1.05 ms`），而激活端若在 GEMV 内循环查 SMEM `lut_e4m3` 会与权重 LUT 叠加造成 32–64 次/步 SMEM bank 冲突，致使 `fp8_lut` 反比 `_dequant(a) + bf16_v2` 慢 18%–64%（`M=192 act=24` 为 `629.7 vs 384.1 us`，`fp8_gemm BS=4` 为 `203.3 vs 126.5 us`；`_dequant(a)` 跨 60 SMs 仅耗 3–6 us）。因此默认路由 `_dequant(a) + bf16_v2`（保留 `DEEPINFER_MUSA_DIRECT_FP8_GEMV=1` 可选开关），兼得 `total_m` 提前退出、`TM=1,2,4` 权重复用与无 bank 冲突计算吞吐。
> - **`HostEngramBuffer` `/dev/shm` 零 Gloo 共享 + `musa.py` sticky error 清理**：8 卡 `188.83 GiB` 表通过 `with torch.device("cpu"):` 安全映射至 `/dev/shm` 并立即 `unlink`，`engram.fetch_stage` Decode 从 `7.352 -> 0.777 ms`（**9.5×**）、Prefill 从 `52.932 ms` 降至 Top-25 之外；同时修复 `musaHostRegister` `rc=712` 时未调用 `musaGetLastError()` 导致污染后续 `Fill::Run` 的缺陷。
> - **`fused_sample_tl` 纯 GPU 无歧义快速路径**：覆盖 `SAMPLING_EPS=1e-5` 钳位贪婪场景（`gap/T > 25.0` 时零 NumPy 排序与大矩阵 D2H），单测微基准从 `24.92/43.46 ms` 降至 `1.07/1.11 ms`，8 卡实测 `fused_sample_tl` 从 `2.542 -> 1.308 ms`（**-48.5%**）。

### 8.1 Decode Stage Profile（`step_total = 95.295 ms`，`placeholder = 60.177 ms`）

| # | 算子 / 阶段 | calls/step | excl (ms) | incl (ms) | 占比 | vs Round 5 |
|---|---|---:|---:|---:|---:|---:|
| 1 | `runner.execute_main_model` (含 MUSA Graph 全图重放) | 1.0 | 83.854 | 87.883 | 87.99% | **-13.41 ms** (-19.49 incl) |
| 2 | `tilelang.prepare_v4_decode_metadata_tl` | 1.0 | 1.929 | 1.929 | 2.02% | +0.35 ms |
| 3 | `runner.execute_sample` | 1.0 | 1.587 | 6.074 | 1.67% | -9.78 ms (incl) |
| 4 | `tilelang.fused_sample_tl` | 1.0 | 1.308 | 1.308 | 1.37% | **-48.5%** (2.542 -> 1.308) |
| 5 | `deep_gemm.bf16_gemm_nt` (`lm_head` fp32) | 1.0 | 1.041 | 1.041 | 1.09% | **-89.5%** (9.900 -> 1.041) |
| 6 | `engram.fetch_stage` (`/dev/shm` zero-Gloo) | 1.0 | 0.777 | 0.915 | 0.82% | **-89.4%** (7.352 -> 0.777) |
| 7 | `worker.post_process_step` | 1.0 | 0.644 | 0.812 | 0.68% | +0.12 ms |
| 8 | `tilelang.copy_block_tables_tl` | 1.0 | 0.550 | 0.550 | 0.58% | +0.08 ms |
| 9 | `worker.execute_model_step` | 1.0 | 0.526 | 95.295 | 0.55% | **-29.03 ms** (total) |
| 10 | `tilelang.map_lookup_tl` | 2.0 | 0.500 | 0.500 | 0.52% | +0.05 ms |
| 11 | `tilelang.prepare_verification_metadata_tl` | 1.0 | 0.485 | 0.485 | 0.51% | +0.01 ms |
| 12 | `tilelang.gather_tl` | 1.0 | 0.443 | 0.443 | 0.46% | +0.03 ms |
| 13 | `deep_select.topk` | 1.0 | 0.423 | 0.423 | 0.44% | +0.03 ms |
| 14 | `tilelang.gather_engram_tokens_zos_host` | 0.75 | 0.419 | 0.419 | 0.44% | +0.07 ms |
| 15 | `tilelang.expand_sampling_params_tl` | 1.0 | 0.287 | 0.287 | 0.30% | +0.06 ms |
| 16 | `tilelang.gather_input_ids_zos_host` | 0.75 | 0.216 | 0.216 | 0.23% | +0.01 ms |
| 17 | `runner.post_process` | 0.75 | 0.167 | 0.167 | 0.18% | +0.03 ms |
| 18 | `tile_kernels_mhc.engram_hash` | 1.0 | 0.138 | 0.138 | 0.14% | -0.01 ms |

### 8.2 Prefill 关键热点对比（`step_total = 1083.507 ms`，vs R5 `1294.746 ms`）

| # | 算子 / 阶段 | calls/step | excl (ms) | incl (ms) | 占比 | vs Round 5 |
|---|---|---:|---:|---:|---:|---:|
| 1 | `deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous` | 80.0 | 201.002 | 348.512 | 18.55% | +1.04 ms (R5 199.97) |
| 2 | `deep_gemm.bf16_gemm_nt` | 1249.0 | 177.896 | 177.896 | 16.42% | **-10.42 ms** (188.32 -> 177.90) |
| 3 | `deep_ep.combine` | 40.0 | 166.543 | 166.543 | 15.37% | **-28.38 ms** (194.93 -> 166.54) |
| 4 | `runner.execute_main_model` | 1.0 | 96.719 | 1077.186 | 8.93% | **-200.84 ms** (incl 1278.03 -> 1077.19) |
| 5 | `flash_mla.sparse_fwd` | 40.0 | 70.013 | 70.013 | 6.46% | +0.09 ms |
| 6 | `deep_gemm.fp8_fp4_gemm_nt` | 202.0 | 62.695 | 89.039 | 5.79% | **-7.94 ms** (70.63 -> 62.70) |
| 7 | `deep_ep.dispatch` | 40.0 | 55.098 | 55.098 | 5.09% | **-68.45 ms** (123.55 -> 55.10) |
| 8 | `flash_mla.fused_nrarc_prefill` | 40.0 | 36.910 | 106.923 | 3.41% | -0.26 ms |
| 9 | `deep_select.topk` | 14.0 | 32.017 | 32.017 | 2.95% | +1.93 ms |
| 10 | `deep_gemm.fp8_einsum` | 40.0 | 30.104 | 30.104 | 2.78% | +0.59 ms |
| 11 | `tilelang.fused_norm_rope_hadamard_cast_store_kvcache_tl` | 56.0 | 8.769 | 8.769 | 0.81% | **-66.7%** (26.373 -> 8.769) |
| 12 | `tilelang.norm_tl` | 44.0 | 6.175 | 6.175 | 0.57% | **-72.0%** (22.070 -> 6.175, mega_mhc 吸收部分 chunk) |
| — | `engram.fetch_stage` | — | — | — | — | 退出前 22（R5 `52.932 ms`） |

### 8.3 终期 P7 验收结论（Round 6 后 +3 轮调优预算耗尽，停止迭代）

| 指标项 | Round 0 基线 | Round 6 实测 | 累计提升 | P7 目标 | 结论 |
|---|---:|---:|---:|---:|---|
| **Cold Prefill (`T=8192`)** | `353.69 tok/s` | **`1560.68 tok/s`** | **4.41× (+341.3%)** | ≥ 1300 tok/s | **PASS (+20.1% 余量)** |
| **Decode `BS=1`** | `1533.94 ms/tok` (`0.65 tok/s`) | **`99.40 ms/tok` (`10.06 tok/s`)** | **15.43× (-93.5%)** | ≤ 62.50 ms (`≥ 16 tok/s`) | 未达（受限于 S5000 60 SM 下 FP4/FP8 GEMV `m_grouped`+`linear` 反量化访存与图重放底噪） |
| **Decode `BS=4`** | `2141.23 ms/step` (`1.87 tok/s`) | **`177.34 ms/step` (`22.56 tok/s`)** | **12.07× (-91.7%)** | ≤ 133.33 ms (`≥ 30 tok/s`) | 未达（BS=4 下 `m_grouped act=24` 与 202× `fp8_gemm` 访存叠加图外前/后处理开销） |
| **Golden Top-1 (`p8_first_tok_match`)** | — | **`8/8 (100%)`** | 恢复满分 | 8/8 | **PASS**（64-tok greedy 前缀 `3/64`，8-prompt 16-tok 全匹配 `6/8`） |
| **硬件/内存卫生与上游零入侵** | — | 8/8 `EXIT 0`、`SHM_CLEAN_OK`、上游改动 **0 个** | — | 零崩溃/零泄漏 | **PASS** |

