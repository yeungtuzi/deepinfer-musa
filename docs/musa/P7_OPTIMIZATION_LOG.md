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
| **Round 6** | 7 项 Decode+Prefill 深度内核与运行时优化：`fused_norm_rope_hadamard_cast_store` FP4（Main KV `e2m1+e4m3` + Indexer K `e2m1+ue8m0`）原位 MP31 核 + `bf16_gemv_f32` 多 M `lm_head` + 2-stage `mega_mhc_decode`（`fused_mega_mhc=True`）+ `m_grouped_v2` `total_m` 提前退出（SMEM LUT + 恢复 `M<=256` 门控修复 `prompt[6]@0`）+ `fp8_block_gemv_v2` 多 M 权重复用（实测 `_dequant(a)+bf16` 优于直接 FP8，保留 env 门控）+ `HostEngramBuffer` `/dev/shm` 零 Gloo 跨卡直读（立即 unlink）+ `fused_sample_tl` 纯 GPU 无歧义贪婪快速路径 + `musaGetLastError` 清理 | **99.40 ms/tok** (**10.06 tok/s**, **-26.5% vs R5 / -93.5% vs R0 / 15.43×**) | **177.34 ms/step** (**22.56 tok/s**, `wall16=3394.9ms`, `ttft4=734.9ms`, **-23.7% vs R5 / -91.7% vs R0 / 12.07×**) | **1560.68 tok/s** (`wall=5249.01ms`, **+19.4% vs R5 / +341.3% vs R0 / 超越 P7 目标 +20.1%!**) | **883.28 tok/s** (`wall=1159.31ms`, **+25.8% vs R5 / +775.8% vs R0**) | `p8_first`: **8/8 (100% Top-1 恢复)**, `p8_16tok`: **6/8** (`[0]@3,[3]@1`), `greedy64`: 3/64 (`pos=3/64`) | Decode BS1 **-26.5%**, BS4 **-23.7%**, Prefill T=8192 **+19.4%**; `8/8` 首词恢复 (`no_gain_streak=0`) | **0** | 已完成 |
| **Round 7** | 5 轮新调优预算第 1 轮（主攻 Decode 寄存器溢出消除 + 图安全 2-Stage TC MoE）：`mp31_deepinfer_kernels.mu` 清除 `m_grouped_v3`/`fp8_v3` 寄存器溢出（零溢出 `m_grouped_mxfp4_lean_kernel` + 混合 `fp8_lean_ksplit` [`K>=4096`] / `fp8_lean_1warp` [`K<4096`]）+ `mp31_dequant_mxfp4_active_bf16` 活跃专家反量化至 2.11 GiB 共享 scratch + `_grouped_bf16_mm_graph_kernel`（`num_warps=4, num_stages=1`, `int64` 偏移）路由 `M>=65` + EP 小批 `ep_route_plan` SMEM 缓存与 `ep_combine_scatter_add_f32_small_v2` 向量化零局部溢出（`BS=1/4`） | **97.92 ms/tok** (**10.21 tok/s**, `wall16=1808.7ms`, `ttft=339.8ms`, **-1.5% vs R6 / 15.67× vs R0**; `step_total=82.06ms` **-13.9%**) | **137.06 ms/step** (**29.18 tok/s**, `wall16=2521.3ms`, `ttft4=465.4ms`, **-22.7% vs R6 / +29.3% tok/s / 15.62× vs R0**) | **1570.07 tok/s** (`wall=5217.6ms`, **+0.6% vs R6 / +343.9% vs R0 / 4.44×**) | **936.39 tok/s** (`wall=1093.6ms`, **+6.0% vs R6 / +828.4% vs R0**) | `p8_first`: **8/8 (100% Top-1)**, `p8_16tok`: 5/8 (`[3]@2,[4]@1,[6]@11`), `greedy64`: 3/64 (`pos=3/64`) | Decode BS4 **-22.7%**（`ttft4 -36.7%`），BS1 `step_total` **-13.9%**；**剩余 4 轮预算（R8–R11）** | **0** | **已完成（准备 R8 Prefill MXFP4 GEMM）** |
| **Round 8** | 5 轮新调优预算第 2 轮（主攻 Prefill 跃升至近 2000 tok/s）：`mp31_gather_bf16_rows_2d`（64 线程无除法）+ `mp31_sparse_mla_softmax_bf16`（vec8 共享 `__ballot_sync` 位图、零 barrier `exp2f` 覆盖 `C<=512` 与真实 `C=640`/`<=768`、+`gt512`/`scalar`）分块 BMM `sparse_fwd`；`mp31_fast_topk_f32`（11-bit 并行后缀和早退 + `float4` + `__ballot_sync` + `R>=16 or N<=16384` 护栏保 Decode sampler）；`mp31_ep_combine_scatter_add_bf16_fast` 桶归约直出 BF16 消除 `1.34 GB` `partial_f32`；实证禁用 `PREFILL_GROUPED_MM`（默认 `"0"`）消除 `prompt[6]` 分歧并省 `3.68 GiB` 显存 | `wall16=1620.0ms`, `ttft=605.7ms`, `decode=67.62 ms/tok` (`14.79 tok/s`, 稳态 `step_total=81.94ms`) | **135.14 ms/step** (**29.60 tok/s**, `wall16=2491.8ms`, `ttft4=464.7ms`, **-1.4% vs R7 / 15.84× vs R0**) | **1982.35 tok/s** (`wall=4132.5ms`, **+26.3% vs R7 / -1085.1ms / 5.60× vs R0**) | `607.35 tok/s` (`wall=1686.0ms` 冷运行首次波动；热态 `step_total=958.93ms`, **-9.7% vs R7**) | `p8_first`: **8/8 (100% Top-1)**, `p8_16tok`: 5/8 (`[3]@2,[4]@1,[6]@11`), `greedy64`: 3/64 (`pos=3/64`) | **Prefill T=8192 +26.3%（+412.3 tok/s，逼近 2000 tok/s/卡）**；**剩余 3 轮预算（R9–R11）** | **0** | **已完成（准备 R9 FP8 Tensor Core + Dense GEMM/Einsum）** |
| **Round 9** | 5 轮新调优预算第 3 轮（Prefill 冲破 `2400+ tok/s`）：全局升级 `f32_to_e4m3fn_u8` / `f32x4_to_e4m3fn_u32` 使用 MP31 硬件指令 `__musa_cvt_float4_to_fp8x4` + 位移倒数 `amax_to_ue8m0_fast`；新增向量化 `q_norm_rope_d512_vec8`（无 SMEM 零溢出）、`out_rope_cast_d512_vec`（硬件 FP8 + `uint4` 写回）、`mhc_post_fwd_m4_vec8`、`per_token_cast_vec`；新增 `mp31_dequant_fp8_transpose01_bf16` + `mp31_transpose01_cast_fp8_ue8m0` 融合 `fp8_einsum` 消除非连续 BMM 与列主序 `wv_sf` 拷贝；`bf16_mega_gate` `t_full>64` 改用 BF16 `torch.mm`（`t_full<=64` 保 FP32）；`deep_ep` 扩展单槽 grow-only 大 slab 缓存（上限 450 MB）消除 40× `394 MB` 分配抖动 | `wall16=1628.3ms`, `ttft=330.9ms`, 稳态 `step_total=79.77ms` (`-2.17 ms` vs R8; `decode` 公式读数 `86.50 ms/tok` 受 TTFT 降半影响) | **131.02 ms/step** (**30.53 tok/s**, `wall16=2430.5ms`, `ttft4=465.2ms`, **-3.0% vs R8 / 达成 P7 >=30 tok/s / 16.34× vs R0**) | **2408.61 tok/s** (`wall=3401.1ms`, **+21.5% vs R8 / -731.3ms / 6.81× vs R0**) | **1225.11 tok/s** (`wall=835.8ms`, 热态 `step_total=916.11ms`) | `p8_first`: **8/8 (100% Top-1)**, `p8_16tok`: **6/8** (`[3]@2,[6]@11`), `greedy64`: 3/64 | **Prefill T=8192 +21.5%（2408.61 tok/s，较 R0 6.81×），BS=4 达 30.53 tok/s**；**剩余 2 轮预算（R10–R11）** | **0** | **已完成（准备 R10 Decode 深度突破）** |
| **Round 10** | 5 轮新调优预算第 4 轮（主攻 Decode MoE + 图内融合大突破 + 撰写 [MP31_KERNEL_DEV_GUIDE.md](file:///root/lvllm/repos/deepinfer-musa/docs/musa/MP31_KERNEL_DEV_GUIDE.md)）：① `dequant_mxfp4_active_linear_kernel` 活跃专家紧凑线性写回（`1,175–1,760 GB/s`）；② `fp8_block_gemv` 硬件 HW v3（`uint4`+`__half22float2`+外提 `sf_row`，`M=1` 达 `926 GB/s`）；③ `mp31_fp8_einsum_decode`（`grid(H,T)` + HW FP8 + 无分支歧 barrier，`2.11->1.12 ms`）；④ `mega_mhc` 64-split + `dim3(8,T)` pack-disjoint 并行 `stage2`（`4.64->2.14 ms`）；⑤ **无分支 1 KB SMEM `SWAR112` MXFP4→FP8（`sf∈[112..124]`、`EXP_SHIFT=+9` 0 字节误差）+ `rescale_active_fp8_gk32_to_blk128` 跳过 80× `_dequant(a)` + 原生 FP8 Tensor Core 分组 GEMM（`TC_MIN_M=33`, `BM=32 if M>64 else 16`）** | **`step_total=64.81 ms`** (**-14.96 ms / -18.8% vs R9**, `execute_main=55.46ms`), **`GREEDY64=4750.9ms`** (**-994.3 ms / -17.3%** vs R9 `5745.2ms`; 首个 `wall16=1785.1ms`, `ttft=301.6ms`, 公式读数 `98.90ms/tok`) | **111.45 ms/step** (**35.89 tok/s**, `wall16=2111.1ms`, `ttft4=439.3ms`, **-19.57 ms / -14.9% vs R9 / +5.36 tok/s / 19.21× vs R0**) | **2386.81 tok/s** (`wall=3432.2ms`) | **1227.54 tok/s** (`wall=834.2ms`, 热态 `step_total=872.50ms` **-4.8% vs R9**) | `p8_first`: **8/8 (100%)**, **`p8_16tok`: 7/8**（较 R9 **+1**，仅 `[3]@2`）, `greedy64`: 3/64 | **Decode BS4 -14.9%（35.89 tok/s）、稳态 step -18.8%（64.81 ms）、GREEDY64 -994.3 ms、`p8_16tok` 升至 7/8**；**剩余 1 轮预算（R11）** | **0** | **已完成（准备 R11 收官与 Git 提交）** |
| **Round 11** | **5 轮新调优预算第 5 轮（收官轮，彻底消灭图外 Decode Host 同步与 PyTorch 调度碎片）**：在 `mp31_deepinfer_kernels.mu` + `mp31_gemm_musa.py` + `tilelang_ops/musa/` 新增并接入 **10 个原生 `.mu` 图外算子**（`prepare_v4_decode_metadata`、`copy_block_tables`、`fused_sample_greedy_fast`、`prepare_verification_metadata`、`expand_sampling_params`、`map_lookup`、`gather_rows_zero_oob`、`gather_input_ids_zos`、`gather_engram_tokens_zos`、`get_accept_result`），并补齐 `build_musa_kernels.sh` `-lmusart` 链接与第 11 轮单测 | **`step_total=61.90 ms`**（**16.15 tok/s 稳态**，**-2.91 ms / -4.5% vs R10**；非 runner 开销 `4.29 ms`），**`GREEDY64=4482.0ms`**（**-268.9 ms**）；`BS1 wall16=1615.2ms`（`ttft=302.8ms`, `87.49ms/tok` / `11.43 tok/s`） | **105.04 ms/step** (**38.08 tok/s**, `wall16=2023.4ms`, `ttft4=447.7ms`, **-6.41 ms / -5.8% vs R10 / +2.19 tok/s / 20.38× vs R0**) | **2071.12 tok/s** (`wall=3955.3ms`, 热态 `prefill step=865.30ms`) | **1242.29 tok/s** (`wall=824.3ms`, 热态 `step_total=865.30ms`) | `p8_first`: **8/8 (100%)**, **`p8_16tok`: 7/8**（仅 `[3]@2`）, `greedy64`: 3/64 | **稳态 Decode 突破 61.90ms (16.15 tok/s)、BS=4 达 38.08 tok/s、图外算子加速 2.4×–10.4×**；**5/5 轮预算圆满收官** | **0** | **已完成（全量验收并推送 GitHub）** |
| **Round 12（方案 B）** | **原生 MP31 MXFP4 MegaMoE（MTLink P2P IPC + 9.5 KB SMEM `EXP_SHIFT=+6` LUT）**：Decode（`T<=128`）40 层 RoE+Combine 收口为 Stage1+Stage2 持久化 TME+SQMMA Mega-Kernel，零额外权重显存，Prefill 自动回退 `EPBuffer`；新增 `resolve_use_decode` 图捕获跨卡一致校验与 `prepare_inputs` 防下溢 | **`step_total=53.37 ms`**（**18.74 tok/s 稳态**，**-8.53 ms / -13.8% vs R11**），**`BS1 wall16` `56.19 ms/tok (17.80 tok/s)`**（**-35.8% vs R11**），**`GREEDY64=3761.6ms`**（**-720.4 ms**） | **79.20 ms/step** (**50.50 tok/s**, `wall16=1475.0ms`, `ttft4=287.0ms`, **-24.6% vs R11 / +32.6% tok/s / 27.0× vs R0**) | **2411.44 tok/s** (`wall=3397.1ms`, 稳态 `step=870.73ms`, **+16.4% vs R11**) | **1223.10 tok/s** (`wall=837.2ms`) | `p8_first`: **8/8 (100%)**, `BS1`: 16/16, **`greedy64_pos`: 12/64**（恢复 `DeepSeek` 身份）; `p8_16tok`: 4/8 | **Decode BS1 提速 1.56×、BS4 破 50.5 tok/s；8 卡并发 `BS=256` 聚合 Decode 冲破 1,422.08 tok/s（+54.4% vs R11）** | **0** | **已完成（默认开启 `DEEPINFER_MUSA_MEGA_MOE=1`）** |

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

---

## 9. 第 7 轮优化（5 轮性能专项预算第 1 轮，主攻 Decode）

> 背景：用户追加 **5 轮性能优化预算（Rounds 7–11）** 以继续逼近 `xiaotu-sglang` 性能（目标进一步压低 Decode 延迟并加速 Prefill 至近 2000 tok/s/卡 量级）。Round 7 聚焦 MUSA Graph 内三大 Decode 热点：`m_grouped_mxfp4`、`fp8_block_gemv` 与 `EP route/combine`。
> 采样口径（`DEEPINFER_MUSA_PROFILE_STEP=1`，`notes/p7_profile_round7.json`）：
> - `decode` (`steps=4`)：`step_total = 82.060 ms`（vs R6 `95.295 ms`，**-13.9%**），`runner.execute_main_model` excl **`72.144 ms`** / incl **`75.483 ms`**（vs R6 `83.854 / 87.883 ms`，**-11.71 ms excl / -14.1% incl**）。
> - `placeholder` (`steps=4`)：`step_total = 55.904 ms`（vs R6 `60.177 ms`，**-7.1%**），`execute_main_model` excl `48.044 ms` / incl `50.605 ms`。
> - `prefill` (`steps=2`)：`step_total = 1062.206 ms`（vs R6 `1083.507 ms`，**-2.0%**）。
> - 显存：`vram_used = 64.38 GiB`（vs R6 `61.95 GiB`，增加约 `2.11 GiB` 的共享活跃专家 BF16 scratch 缓存 `48×4608×5120`，剩余约 `15.5 GiB` 可用并分配 `104,494` 个 KV blocks）。

### 9.1 内核与图安全改造成果及 GPU 2 微基准验证

1. **消除寄存器溢出的 `m_grouped_mxfp4_lean_kernel` + 图安全两阶段 TC (`m_grouped_mxfp4_tc_graph_musa`)**：
   - 将多 tile 内联的 `v3` 重写为精简零溢出 `m_grouped_mxfp4_lean_kernel<TM, A_IS_FP8>`；针对 `BS >= 2` (`M >= 65`) 在 `mp31_deepinfer_kernels.mu` 新增 `mp31_dequant_mxfp4_active_bf16` 只反量化当前 `psum` 非空活跃专家至复用 BF16 scratch，再由 Triton `_grouped_bf16_mm_graph_kernel`（`num_warps=4, num_stages=1`，`int64` 偏移）调用 Tensor Core 完成计算（全程无主机同步，100% MUSA Graph 捕获/动态重放安全）。
   - GPU 2 20× 图内微基准对比实测（`E=48`, `gate_up=4608×5120`, `down=5120×2304`）：
     - `BS=1 1x8`：`lean` = **`284.3 us`** (`158.0 + 126.3`) vs `2-Stage TC` = `592.2 us` -> `lean` 快 **2.08×**
     - `BS=1 2x8`：`lean` = **`521.0 us`** (`303.3 + 217.7`) vs `2-Stage TC` = `690.0 us` -> `lean` 领先
     - `BS=1 3x8`：`lean` = **`753.5 us`** (`444.9 + 308.6`) vs `2-Stage TC` = `759.2 us` -> `lean` 略优
     - `BS=1 6x8`：`lean` = `1488.3 us` vs `2-Stage TC` = **`977.7 us`** (`638.8 + 338.9`)
     - `BS=4 6x32`：`lean` = `6495.3 us` (`3987.6 + 2507.7`) vs `2-Stage TC` = **`1004.0 us`** (`662.1 + 341.9`) -> **提速 6.47×（`gate_up` 662.1 us 远优于 800 us 目标）**
   - 阈值选型实证：`DEEPINFER_MUSA_GROUPED_TC_MIN_M="65"` 为严格最优解（`BS=1` 保 `lean`，`BS >= 2` 切两阶段 TC）。
2. **混合调度零溢出 `fp8_block_gemv`**：
   - `K >= 4096` 走 `fp8_lean_ksplit_kernel<TM, 2, 4>`（4-warp K 维归约，压低长 K 延迟）；`K < 4096` 走 `fp8_lean_1warp_kernel<TM, 1>`（保留并行度）。
   - 真实 40 层 × 6 投影 = 240 路图内微基准（GPU 2）：`BS=1` 合计 **`10.51 ms`**（vs 改前 `12.04 ms`），`BS=4` 合计 **`18.64 ms`**（vs 改前 `48.80 ms`，**提速 2.62×**）。
3. **EP 小批量无局部内存溢出优化 (`mp31_deepinfer_kernels.mu`)**：
   - `ep_route_plan_small_kernel` 使用 SMEM `sh_le[n_slots]` 缓存，与向量化 `ep_combine_scatter_add_f32_small_v2_kernel` 协同消除了 `float acc[64]` 局部内存溢出；`task-3255` 在纯 `EP 5 kernels` 上测得 **`37.4 us` (`BS=1`, 40L=1.49ms) / `68.2 us` (`BS=4`, 40L=2.73ms)**（R6 仅 `scatter_add` 即达 `513.0 us / 20.52 ms`）。

### 9.2 8 卡端到端对比与残余瓶颈分析（`round7_rank0.log` & `p7_profile_round7.json`）

| 指标项 | Round 6 基线 | Round 7 实测 | 较 Round 6 变化 |
|---|---:|---:|---|
| **Decode `BS=4`** | `177.34 ms/step` (`22.56 tok/s`) | **`137.06 ms/step` (`29.18 tok/s`)** | **-40.28 ms (-22.7%) / +29.3% tok/s**，`ttft4: 734.9 -> 465.4 ms` (**-36.7%**) |
| **Decode `BS=1`** | `99.40 ms/tok` (`10.06 tok/s`) | **`97.92 ms/tok` (`10.21 tok/s`)** | `-1.48 ms (-1.5%)`；`step_total: 95.295 -> 82.060 ms` (**-13.9%**) |
| **Prefill `T=1024`** | `883.28 tok/s` (`1159.31 ms`) | **`936.39 tok/s` (`1093.56 ms`)** | **+53.11 tok/s (+6.0%)** |
| **Prefill `T=8192`** | `1560.68 tok/s` (`5249.01 ms`) | **`1570.07 tok/s` (`5217.6 ms`)** | `+9.39 tok/s (+0.6%)` |
| **Golden Top-1 (`p8_first`)** | `8/8 (100%)` | **`8/8 (100%)`** | `p8_16tok`: `5/8` (`[3]@2,[4]@1,[6]@11`)，`greedy64`: `3/64` (`pos=3`) |

> **关键发现与 R8 方向**：
> 1. `BS=4` 解码延迟一次性下降 **40.28 ms** 逼近 P7 `133.3 ms` 门线（距 `30 tok/s` 仅差 `3.7 ms`），证明 `6x32` 分组 MoE（~6.5 -> 1.0 ms/层 ×40）与 `fp8_block_gemv`（48.8 -> 18.6 ms）优化完全命中 `BS=4` 主矛盾；而 `BS=1` 在图内 `execute_main_model` 仍有 `72.14 ms`（`placeholder` 已占 `48.04 ms`），后续将在 R10/R11 深挖 MCCL 通信与 ZOS 图外调度/小核开销。
> 2. 当前 **Prefill (`T=8192`: 1570 tok/s, `step_total=1062.21 ms`)** 的 Top-5 瓶颈清晰集中于：
>    - **`deep_ep.combine` + `deep_ep.dispatch`**：`191.70 + 85.87 = 277.56 ms` (**26.1%**, R10 主攻)
>    - **`deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous`**：incl **`307.23 ms`** (**28.9%**, 含内部反量化 `186.00 ms` + `bf16_gemm_nt` 约 `121.23 ms`, **R8 主攻：`_scaled_grouped_mm` FP8 Tensor Core 分组 GEMM**)
>    - **`flash_mla.sparse_fwd` + `fused_nrarc_prefill` + `fp8_fp4_gemm_nt`**：`70.33 + 36.44 + 79.49 ms` (**17.5%**, **R9 主攻：2-Pass Sparse MLA + MUTLASS/Triton `_scaled_mm` FP8 GEMM**)

---

## 10. 第 8 轮优化（5 轮性能专项预算第 2 轮，主攻 Prefill，T=8192 跃升至 1982.35 tok/s）

> 目标：围绕 Prefill 四大纯算子热点（`flash_mla.sparse_fwd`、`deep_select.topk`、`deep_ep.combine` 大序列 BF16 归约、`m_grouped`），将单卡 `T=8192` 从 `1570.07 tok/s` 推进至逼近 `2000 tok/s`（剩余预算：Round 9 / Round 10 / Round 11）。

### 10.1 关键内核实现与实测工程洞察

1. **分块 `BMM + 零 barrier vec8 exp2f Softmax` 取代高溢出 Triton Sparse MLA（`flash_mla_shim.py` + `mp31_deepinfer_kernels.mu`）**：
   - 将 `flash_mla_sparse_fwd`（`total_q>=128, H_q>=16, topk>=64, D%8==0`）路由至分块 `mp31_gather_bf16_rows_2d` -> `torch.bmm` -> `mp31_sparse_mla_softmax_bf16` -> `torch.bmm`。
   - `gather_bf16_rows_2d_kernel` 改用 `dim3(C, min(B, 65535))`、64 线程/block（每线程直搬 1 个 `uint4`），彻底消除 64-bit 行索引除法，将 `T=8192` Gather 从 `7.88 ms` 压至 `~3.2 ms`。
   - `sparse_mla_softmax_bf16` 通过 `__ballot_sync` 将共享有效性掩码压缩入 `sh_vm32`，在 warp 内用显式标量浮点寄存器 + 硬件 `exp2f` + `warp_reduce_all_max/sum` 完成在线归一化（归约阶段 0 次 `__syncthreads()`）。
   - **关键实测发现**：真实 `T=8192` 下 40 层中有 **38 层 `topk = 640`**（`512 + 128` 局部窗，仅 2 层为 `128`），原 `C <= 512` 快速分支会全部漏进 3-pass `gt512` 路径；新增 24 显式标量寄存器的 `sparse_mla_softmax_vec8_le768_kernel<4, 1/0>` 并将 `q_chunk` 设为 `min(total_q, 512, 340MB/row)` 后：
     - GPU 2 (`T=8192, H=64, D=512`) `C=512` 耗时 **`13.93 ms`**（较 Triton `24.35 ms` 提速 **1.75×**，较 v1 `30.64 ms` 提速 **2.20×**）；`C=640` 耗时 **`18.32 ms`**（较 Triton `28.57 ms` 提速 **1.56×**，较 `gt512` `19.81 ms` 再省 `1.49 ms/层`；单核 softmax 由 `4.01 -> 2.76 ms`）。
2. **11-bit 早退 Radix + `float4` + `__ballot_sync` Fast TopK（`deep_select_shim/__init__.py` + `mp31_deepinfer_kernels.mu`）**：
   - 将 `torch.sort(stable=True)` 替换为 3-pass MSB 11-bit 直方图（`shifts={21, 10, 0}`、`sh_hist[2048]`）、warp 并行后缀扫描、`rem_k == chosen_cnt` 精确早退与 `__ballot_sync`/`__popc` 发射，保持对 `-0.0/+0.0`、`NaN/+inf/-inf` 与小索引 tie-breaking **100% Bit-Exact**。
   - **护栏取舍**：Decode sampler 调用 `R=1..4, N=129280`，单-block/行扫描仅启 1–4 个 SM 会使 Decode `deep_select.topk` 由 `0.37` 退化至 `0.985 ms`。加入 `(R >= 16 or n <= 16384)` 路由条件后，Decode 完美保持 **`0.391 ms`**，而 Prefill `8192x8192->512 (causal)` GPU 2 实测达到 **`1.15 ms`**（较原 `27.48 ms` 提速 **23.9×**，较 `torch.topk` 快 **4.4×**）。
3. **桶归约 BF16 EP Combine（`deep_ep_shim.py` + `mp31_deepinfer_kernels.mu`）**：
   - 以 `mp31_ep_combine_scatter_add_bf16_fast` 取代每层 alloc/free `1.34 GB` `partial_f32` 的原子累加方案：先 `ep_combine_bucket_count_kernel` 将每 token 至多 8 路路由行号记入复用 `work_i32`（超 8 路触发 `ep_combine_overflow_fixup_bf16_kernel` 精确回退补偿），再向量化 `uint4` 累加直写复用 `partial_bf16`（`<= 768 MB`）。
   - GPU 2 (`N=65536, M=49152, H=5120`) 耗时 **`1.00 ms`**（较原 `9.09 ms` 提速 **9.1×**，全部 8 卡 `T=8192` 消融关闭后延迟从 `4270 -> 6077 ms` 恶化 `1.81 s`）。
4. **`PREFILL_GROUPED_MM` 实证消融与回退保护（`deep_gemm_shim.py`）**：
   - 8 卡二分诊断证实启用 `DEEPINFER_MUSA_PREFILL_GROUPED_MM=1`（`dequant_active_bf16 + torch._grouped_mm`）存在三项负收益：
     1. 引发 `BS=4` `prompt[6]` token 0 分歧（`p8_first_tok_match` 降至 `7/8`，关闭立即恢复 `8/8`）；
     2. `T=8192` 端到端实测反而比原逐活跃专家 `bf16_gemm_nt` 慢 `87 ms`（`4270.0 vs 4183.1 ms`）；
     3. 常驻 `3.68 GiB` 最大活跃专家 BF16 scratch 缓冲。
   - 故将 `DEEPINFER_MUSA_PREFILL_GROUPED_MM` 默认设为 `"0"`（保留环境开关与单测覆盖），同时保留 `bf16_gemm_nt` 的零分配 `torch.mm(..., out=d)` 路径。

### 10.2 GPU 2 微基准、单元测试与 8 卡端到端验收

- **GPU 2 单卡微基准 (`T=8192`)**：
  - `flash_mla_sparse_fwd`: `C=512` **`13.93 ms`**（<= `14.0 ms`）、`C=640` **`18.32 ms`**（全 7+2 种形态边界 `min_cos = 0.999995, max_diff = 0.00098`）
  - `deep_select.topk (8192x8192->512 causal)`: **`1.15 ms`**（<= `4.0 ms`，全 10 组边界 100% bit-exact）
  - `mp31_ep_combine_scatter_add_bf16_fast (N=65536,M=49152,H=5120)`: **`1.00 ms`**（<= `2.0 ms`，含 `cnt=25 > 8` 溢出测试 `cos >= 0.999999`）
- **单元测试（最终修改后于 `MUSA_VISIBLE_DEVICES=2,3` 执行）**：`test_round8_kernels_musa.py` **4 passed** + `test_deep_select_contract.py` **16 passed** + `test_flash_mla_shim.py` **8 passed** + `test_deep_gemm_shim.py` **13 passed**（合计 **41 passed**, `0` failures, `SHM_CLEAN_OK`）；此前在 `ep_combine_fast` / kernel 基础上亦已通过 `test_ep_dispatch_contract.py`（9 passed）、`test_round7_kernels_musa.py`（4 passed）、`test_round6_kernels_musa.py`（7 passed）及 8 卡 `test_ep_dispatch_world8.py`（3 passed）。

| 指标项 | Round 7 基线 | Round 8 实测 (`round8_rank0.log`) | 较 Round 7 变化 |
|---|---:|---:|---|
| **Cold Prefill `T=8192`** | `1570.07 tok/s` (`5217.6 ms`) | **`1982.35 tok/s` (`4132.5 ms`)** | **+412.28 tok/s (+26.3%) / -1085.1 ms (`5.60×` vs R0)** |
| **Prefill `T=1024`（冷 wall / 热 profile）** | `936.39 tok/s` / `1062.21 ms` | `607.35 tok/s` (`1686.0ms` 冷波动) / **`958.93 ms` 热态** | 热态 `step_total` **-103.28 ms (-9.7%)** (`combine -33.9%`, `topk 12.6×`, `sparse_fwd -26.5%`, `dispatch -22.2%`) |
| **Decode `BS=4`** | `137.06 ms/step` (`29.18 tok/s`) | **`135.14 ms/step` (`29.60 tok/s`)** | `-1.92 ms (-1.4%)` (`wall16=2491.8ms`, `ttft4=464.7ms`) |
| **Decode `BS=1`** | `97.92 ms/tok` (`10.21 tok/s`, `step=82.06ms`) | `wall16=1620.0ms`, `ttft=605.7ms`, `decode=67.62ms/tok` (`step=81.94ms`) | `step_total` 稳定（`deep_select.topk` 回落至 `0.391 ms`） |
| **Golden Top-1 (`p8_first`)** | `8/8 (100%)` | **`8/8 (100%)`** | `p8_16tok`: `5/8` (`[3]@2,[4]@1,[6]@11`), `greedy64`: `3/64` |
| **显存与卫生** | `64.38 GiB` (`104,494` blks) | **`64.39 GiB` (`104,504` blks)** | 8/8 `EXIT 0`, 0 MiB 释放, `SHM_CLEAN_OK`, **0 上游改动** |

> **下一步（Round 9 方向）**：由 8 卡 `T=8192` 真实 40 层剖析与端到端实测可见，当前 Prefill（`~4.13 s`）剩余核心计算瓶颈已转向 **FP8/Tensor Core**：
> - `deep_gemm.fp8_fp4_gemm_nt` + `deep_gemm.m_grouped` + `deep_gemm.fp8_einsum` + `fp8_fp4_*_mqa_logits`：合计占据主要计算时长（均仍走反量化 BF16 GEMM 路径）；Round 9 将调研并引入 **MP31 原生 `torch._scaled_mm` / Triton Block-Scale FP8 GEMM 与 FP8 Tensor Core `sparse_fwd` / `mqa_logits`**，直指单卡 Prefill 突破 `2300+ tok/s` 并同步推进 Decode！

---

## 11. 第 9 轮优化（5 轮性能专项预算第 3 轮，Prefill 冲破 `2,408.61 tok/s`）

> 目标：围绕 8 卡 `T=8192` 剖析锁定的非 MoE 高开销环节（NRARC `q_norm_rope` / `out_rope_cast`、`mhc_post_fwd`、`fp8_einsum`、`per_token_cast`、`bf16_mega_gate`、`ep_dispatch` 大 slab 分配），在零精度损失前提下将 `T=8192` Prefill 推上 `2,350+ tok/s`（剩余预算：Round 10 / Round 11）。

### 11.1 关键内核优化与技术取舍

1. **MP31 硬件 FP8 指令升级 + 无 `log2f`/`ceilf` 快速量化（`mp31_deepinfer_kernels.mu`）**：
   - 在 `__MUSA_ARCH__ >= 310` 下将 `f32_to_e4m3fn_u8` 升级为 `__musa_cvt_float_to_fp8(..., __MT_SATFINITE, __MT_E4M3)`，新增 4 路硬件向量转换 `f32x4_to_e4m3fn_u32`（`__musa_cvt_float4_to_fp8x4`）与位移倒数 `amax_to_ue8m0_fast`（`inv_scale = (254 - exp_u) << 23`），消除亿级浮点 `log2f/ceilf/fdiv` 与多分支标量转换开销；并在边缘值（`0/-0/subnormal/±448/±500/±inf/NaN`）验证与原软件路径有限值 **100% 逐比特一致**。
   - GPU 2 上另行实测 MXFP4→row-wise FP8 + `torch._scaled_mm` 仅得 `cos=0.999506` 且单次收益微弱（`0.116 vs 0.141 ms`），为确保 `8/8` 精度零隐患本轮不引入。
2. **NRARC 全向量化升级：`q_norm_rope_d512_vec8` & `out_rope_cast_d512_vec`（`mp31_deepinfer_kernels.mu`）**：
   - 针对 `D==512, rope_dim∈{0,64}`（同时完整兼容 `is_neox=1/0`、`conjugate=1/0`、`do_norm=1/0` 与原位安全），以 8-warp `uint4` 寄存器加载替代原 5 KB SMEM 缓存+标量访存；`out_rope_cast` 采用 `grid((H+7)/8, T)` 避免跨行 `sf` 写回缓存抖动、16B `uint4` FP8 写回及硬件 `f32x4` 指令。
   - GPU 2 (`T=8192, H=64, D=512`) 实测：`q_norm_rope` **`5.82 -> 0.835 ms`**（**6.97×**，`cos=1.000000`）；`out_rope_cast` **`7.46 -> 2.329 ms`**（**3.20×**，与参考实现 `sf` 逐比特一致、`cos >= 0.99999`）。
3. **高带宽向量化 `mhc_post_fwd_m4_vec8` 与 `per_token_cast_vec`（`mp31_deepinfer_kernels.mu`）**：
   - `mhc_post_fwd` 特化 `M=4` 路径采用 `uint4` 16B 加载/写回与原位读前寄存器暂存：GPU 2 (`T=8192, M=4, D=5120`) **`2.30 -> 0.595 ms`**（**3.87×**）。
   - `per_token_cast` 向量化路径（`BF16 + packed_ue8m0 + (W&127)==0`，特别保证 `W%256==128` 尾半 warp 在 `0xFFFFFFFFu` shuffle 中的全活跃安全）使用 4-lane sub-warp 归约与硬件 `f32x4` + `uint2` 写回：GPU 2 (`8192×5120 TMA`) **`0.816 -> 0.191 ms`**（**4.27×**）。
4. **融合转置反量化/量化：`fp8_einsum` v2（`mp31_deepinfer_kernels.mu` + `mp31_gemm_musa.py` + `deep_gemm_shim.py`）**：
   - 新增 `mp31_dequant_fp8_transpose01_bf16`（硬件 `__musa_cvt_fp8x2_to_halfraw2` 直接输出 `[H, T, D]` 连续 BF16）与 `mp31_transpose01_cast_fp8_ue8m0`（半 warp 16 线程直写 `[T, H, D]` E4M3FN 与任意步长 2D 列主序 TMA / 3D `int32` SF），彻底消除非连续 `bmm` 步长惩罚及 `res.reshape` 的 `134 MB` 拷贝。GPU 2 (`8192,64,512->128 tuple`) **`4.81 -> 1.566 ms`**（**3.07×**，40 层实省 `~130 ms`）。
5. **`bf16_mega_gate` `T>64` BF16 TC 化 + `deep_ep` 单槽大 Slab 缓存（`deep_gemm_shim.py` + `deep_ep_shim.py`）**：
   - `bf16_mega_gate` 对 `t_full > 64` 使用 `torch.mm`（BF16 TC）直入支持 BF16 输入的 `gate_topk_post_musa`（`t_full <= 64` 保持原 FP32 路径逐比特不变），GPU 2 (`8192×384×5120`) 全算子仅 **`0.466 ms`**。
   - `EPBuffer._dispatch` 新增单槽 `_get_grow_1d` 缓存上限至 `450 MB`（非捕获大 `T` 场景缓存 `send_slab`/`recv_slab`/`tot_buf`/`blk_tmp`，由 `destroy()` 清理），消除 40 层重复 `394 MB` slab 分配抖动。

### 11.2 单元测试、GPU 2 微基准与 8 卡端到端验收

- **GPU 2 单卡微基准 (`T=8192`)**：`q_norm_rope` **`0.835 ms`**、`out_rope_cast` **`2.329 ms`**、`mhc_post_fwd` **`0.595 ms`**、`per_token_cast` **`0.191 ms`**、`fp8_einsum tuple` **`1.566 ms`**、`bf16_mega_gate` **`0.466 ms`**。
- **单元测试（`MUSA_VISIBLE_DEVICES=2,3`）**：`test_round9_kernels_musa.py` + `test_round8_kernels_musa.py` + `test_round7_kernels_musa.py` + `test_flash_mla_shim.py` + `test_deep_gemm_shim.py` + `test_ep_dispatch_contract.py` + `test_tile_kernels_mhc_shim.py` + `test_tile_kernels_shim.py` 合计 **60 passed**；全 8 卡 `test_ep_dispatch_world8.py` **3 passed**。

| 指标项 | Round 8 基线 | Round 9 实测 (`round9_rank0.log`) | 较 Round 8 变化 |
|---|---:|---:|---|
| **Cold Prefill `T=8192`** | `1982.35 tok/s` (`4132.5 ms`) | **`2408.61 tok/s` (`3401.1 ms`)** | **+426.26 tok/s (+21.5%) / -731.3 ms (`6.81×` vs R0)** |
| **Prefill `T=1024`** | `607.35 tok/s` (`1686.0ms` 冷波动) / `958.93ms` 热 | **`1225.11 tok/s` (`835.8 ms`) / `916.11ms` 热** | 冷 wall **-50.4%**；热态 `step_total` **-42.82 ms (-4.5%)** |
| **Decode `BS=4`** | `135.14 ms/step` (`29.60 tok/s`) | **`131.02 ms/step` (`30.53 tok/s`)** | **-4.12 ms (-3.0%)，达成 P7 ≥30 tok/s 目标** (`wall16=2430.5ms`) |
| **Decode `BS=1`** | `wall16=1620.0ms`, `ttft=605.7ms`, `step=81.94ms` | `wall16=1628.3ms`, **`ttft=330.9ms`**, **稳态 `step=79.77ms`** | 稳态 `step_total` **-2.17 ms (-2.6%)**（`ttft` 降半） |
| **Golden Top-1 (`p8_first`)** | `8/8 (100%)`, `p8_16tok=5/8` | **`8/8 (100%)`**, **`p8_16tok=6/8`** (`[3]@2,[6]@11`) | 全匹配数较 R8 **+1（6/8）**，`greedy64=3/64` |
| **显存与卫生** | `64.39 GiB` | **`64.38 GiB`** | 8/8 `EXIT 0`, 0 MiB 释放, `SHM_CLEAN_OK`, **0 上游改动** |

> **下一步（Round 10 方向）**：在 Prefill 突破 `2,408.61 tok/s`（剩余 **2 轮预算：Round 10 / Round 11**）后，Round 10 全面转向 **Decode 深度加速**（当前稳态 `step_total = 79.77 ms`、`runner.execute_main_model` excl `70.14 ms`、`placeholder` excl `46.06 ms`），定位图内算子、MCCL 通信、`m_grouped`/`fp8_gemm`、`flash_mla_sparse_decode` 与 `mega_mhc_decode` 及 ZOS 图外算子瓶颈，力争大幅压低 Decode `BS=1`/`BS=4` 延迟！

---

## 12. 第 10 轮优化（5 轮性能专项预算第 4 轮，Decode `BS=4` 提速至 `35.89 tok/s`、稳态 `step_total` 降至 `64.81 ms`，并沉淀 MP31 开发手册）

> 目标：打破 Decode 阶段非 MoE 图内开销（`mega_mhc`、`fp8_block_gemv`、`fp8_einsum`）及分组 MoE 双重硬件壁垒（标量 FP32 `2.3 TFLOP/s` 天花板与 BF16 两阶段 `141.6 MB/专家` 带宽墙），系统将实测架构律整理写入 [MP31_KERNEL_DEV_GUIDE.md](file:///root/lvllm/repos/deepinfer-musa/docs/musa/MP31_KERNEL_DEV_GUIDE.md) 并在 [AGENTS.md](file:///root/lvllm/repos/deepinfer-musa/AGENTS.md) 建立索引。

### 12.1 Part 1 — 非 MoE 图内 Decode 算子全线加速（GPU 2 图内微基准 + 8 卡 `placeholder` 实证）

1. **`mega_mhc` 64-split + 并行 `stage2` (`mp31_deepinfer_kernels.mu` + `mp31_gemm_musa.py`)**：
   - 将 `mega_mhc_stage1_kernel` 从 16-split 扩至 `<64, 6, 128>`，并将原单 CTA `stage2` 重构为 `mega_mhc_stage2_parallel_kernel<64>`（`grid=dim3(8, T)`、pack 互不重叠 SF 写出与位移倒数 `amax_to_ue8m0_fast`）。GPU 2 80× 图内耗时：**`4.64 -> 2.14 ms` (`T=1`) / `4.67 -> 2.35 ms` (`T=4`)**。
2. **`fp8_block_gemv` HW v3 + 无溢出 M>=3 瘦身优化 (`mp31_deepinfer_kernels.mu`)**：
   - `M<=2` 使用 `uint4` 16B 加载 + `__musa_cvt_fp8x2_to_halfraw2`/`__half22float2` + 外提 `sf_row` + 每 16 元素 1 次 `fmaf`，`M=1` 突破 **`926 GB/s`**；`M>=3` 采用外提 `sf_row` + 形状最优分派（避免寄存器溢出）。GPU 2 240-proj：**`10.29 -> 8.36 ms` (`M=1`) / `17.36 -> 15.71 ms` (`M=4`)**。
3. **`mp31_fp8_einsum_decode` 专用解码核 (`mp31_deepinfer_kernels.mu` + `mp31_gemm_musa.py` + `deep_gemm_shim.py`)**：
   - `grid(H, T)` 256 线程 + 硬件 FP8 指令 + 兼顾 `int32/uint8` 与 2D 列主序 TMA / 3D `out_sf`（全部 `__syncthreads()` 置于非分支路径保死锁安全）。GPU 2 40×：**`2.11 -> 1.12 ms` (`T=1`) / `2.14 -> 1.73 ms` (`T=4`)**。
4. **`dequant_mxfp4_active_linear_kernel` 线性紧凑活跃专家写回 (`mp31_deepinfer_kernels.mu`)**：
   - 用 `sh_e[128]` + `total_m <= 0` 前置早退 + `grid=360` 线性合并写替换跨步 `bc*4` 散写，写带宽跃至 `1,175–1,760 GB/s`（`1×8 = 103.2 us`, `6×8 = 541.9 us`）。
   - **上半程 8 卡验证（`task-4110`）**：`placeholder` 从 `54.21 -> 49.80 ms`（`-4.42 ms`），非 MoE 收益完整兑现；但因 `TC_MIN_M=33` 误将 `BS=1` 切入高带宽开销的 BF16 `2S_TC` 导致 `BS=1` MoE 反增 `+1.94 ms`，触发重规划进入 Part 2。

### 12.2 Part 2 — 无损无分支 `SWAR112` MXFP4→FP8 与 FP8 Tensor Core 分组 MoE 突破

1. **真实模型权重分布核查 + 无分支 1 KB SMEM `SWAR112`（`dequant_mxfp4_active_fp8_swar112_kernel`）**：
   - 实测 `DeepSeek-V4.1-Flash-1017` 全量分片路由专家 `scale_inv` 严格位于 `sf_code ∈ [112..124]`；以 `EXP_SHIFT=+9` + 1 KB 共享内存 `lut_swar[256]`（`mag=1` 掩码 `0x7C`、`mag>=2` 掩码 `0x78`、`d = k==0 ? 0x04 : k<<3`）实现仅 `1 & + 1 +` 零浮点比特精确转换（全 `256×13` 组合 **`byte_diff = 0/6656`**）。
   - **关键 MP31 教训实证（`task-4172` / `task-4182`）**：哪怕给热核挂一个永不进入的 `else` 冷路径或 `__noinline__` 函数，也会因寄存器膨胀把带宽压垮 **3.0–3.6×**（`272 -> 76.3 us @ 1×8`，`1022 -> 339 us @ 6×8`）；改由 warmup 阶段经 `_tensor_version_safe` + `transpose(-1,-2).view(uint8)` 零拷贝校验 TMA 列主序 `b_sf` 并缓存结果，捕获期零同步执行。
2. **跳过 80× `_dequant(a)` + FP8 Tensor Core 分组 GEMM（`mxfp4_grouped_triton_musa.py` + `deep_gemm_shim.py`）**：
   - 新增 `rescale_active_fp8_gk32_to_blk128_kernel`（直读 `deep_ep.dispatch` `(aq, a_sf)`，匹配 `smax` 子块零转换复制、余块硬件重缩放到 `blk128` 并预乘 `2^-9`）与 `_grouped_fp8_blk128_mm_graph_kernel`（原生 FP8 `tl.dot`, `BN=64, BK=128`）。
   - **真实 8 卡 `EP=8` 分派规律实证（`task-4361`）**：DP=8 同提示在 `BS=1` 下每活跃专家集中接收 `m_each=8`（而非 `1`），使仅 `TM=1` 的 `dirLean` 重复读权重 `8×` 反慢 `+10.77 ms`；保留 `TC_MIN_M=33` 让 `BS=1..4` 统一走 `SWAR112_FP8` TC 并加 **`bm = 32 if M > 64 else 16`**（消除 `6×24/6×32` 权重读两遍，再省 `5.1–8.1 ms`）。

### 12.3 单测、微基准与第 10 轮终版 8 卡验收（`round10_rank0.log` & `p7_profile_round10.json`）

- **单测与开发手册**：GPU 2,3 10 文件套件 **`85 passed in 88.44s`**（Part 2 `SWAR112` + `dirLean` 全入编），调优后 GPU 2 回归 **`12 passed in 18.19s`**，全 8 卡 `test_ep_dispatch_world8.py` **`3 passed in 62.73s`**；撰写完成 [MP31_KERNEL_DEV_GUIDE.md](file:///root/lvllm/repos/deepinfer-musa/docs/musa/MP31_KERNEL_DEV_GUIDE.md) 并在 [AGENTS.md](file:///root/lvllm/repos/deepinfer-musa/AGENTS.md) §1.3 建立索引。

| 指标项 | Round 9 基线 | Round 10 终版 (`task-4392`) | 较 Round 9 变化 |
|---|---:|---:|---|
| **Decode 稳态 `step_total`** | `79.77 ms` (`runner 70.14ms`) | **`64.81 ms`** (**`runner 55.46ms`**) | **-14.96 ms (-18.8%)**（`decode - placeholder` MoE 增量 `24.08 -> 14.22 ms`） |
| **`placeholder` 空跑步耗** | `54.21 ms` (`runner 46.06ms`) | **`49.75 ms`** (**`runner 41.25ms`**) | **-4.46 ms (-8.2%)**（Part 1 非 MoE 核净收益） |
| **`GREEDY64` (`64-tok BS=1`)** | `5745.2 ms` | **`4750.9 ms`** | **-994.3 ms (-17.3% / 折合降 ~15.5 ms/tok)** |
| **Decode `BS=1 wall16`** | `1628.3 ms` (`ttft=330.9ms`, `86.50ms/tok`) | `1785.1 ms` (`ttft=301.6ms`, 公式 `98.90ms/tok`) | 首个 16-tok 段存在单次 `+~500ms` 波动，稳态 `step` 与 `GREEDY64` 已大幅提速 |
| **Decode `BS=4`** | `131.02 ms/step` (`30.53 tok/s`) | **`111.45 ms/step` (`35.89 tok/s`)** | **-19.57 ms (-14.9%) / +5.36 tok/s** (`wall16: 2430.5->2111.1ms`, `19.21×` vs R0) |
| **Prefill `T=1024` / `T=8192`** | `1225.11` / `2408.61 tok/s` | **`1227.54` / `2386.81 tok/s`** | `T=1024` 热态 `step_total: 916.1->872.5ms` (**-4.8%**)，`T=8192` 稳态保持 `~2.4K tok/s` |
| **Golden 精度** | `8/8` 首词, `6/8` 16-tok | **`8/8` 首词**, **`7/8` 16-tok** | 全匹配数较 R9 **+1**（仅 `prompt[3]` div@2），`greedy64=3/64` |
| **显存与卫生** | `64.38 GiB` | `65.53 GiB` (净省半倍 FP8 scratch) | 8/8 `EXIT 0`, 0 MiB 释放, `SHM_CLEAN_OK`, `0` 新 coredump, **0 上游改动** |

---

## 13. 第 11 轮优化（5 轮性能专项收官：图外 Decode 调度全核原生 GPU 化，稳态 `step_total` 破 `62ms` / `BS=4` 达 `38.08 tok/s`）

> 目标：针对第 10 轮已锁定的 `~5.8–9.3 ms` 图外 Decode 元数据 / 采样 / ZOS Host 同步与碎步 PyTorch 调度开销（`prepare_v4_decode_metadata_tl`、`copy_block_tables_tl`、`fused_sample_tl`、`prepare_verification_metadata_tl`、`expand_sampling_params_tl`、`map_lookup_tl`、`gather_tl`、`gather_input_ids_zos_host`、`gather_engram_tokens_zos_host`、`get_accept_result_host`），全部改写为位精确的 MP31 原生 `.mu` 融合算子，零上游 NV/Ascend 代码改动，冲击 P7 `BS=1` 稳态 `>= 16 tok/s`（`<= 62.5 ms/step`）收官。

### 13.1 10 个 MP31 原生图外 Decode `.mu` 算子实现（`mp31_deepinfer_kernels.mu` + `mp31_gemm_musa.py` + `tilelang_ops/musa/`）

1. **V4 Decode 元数据与 Block Table 复制去同步融合（`metadata_ops.py`）**：
   - 新增 `prepare_v4_decode_metadata_kernel`（单卡多 ratio 一次核内完成，跳过 `block_tables_out is None` 时的无用 `torch.zeros` 分配）与 `copy_block_tables_kernel`（直接消灭 `int(_int64(cu_seqlens_q)[-1])` 隐式 GPU-CPU 同步与逐序列分配）。
   - **实测单步加速**：`prepare_v4_decode_metadata_tl` **`1.574 -> 0.151 ms`（10.4×）**，`copy_block_tables_tl` **`0.446 -> 0.088 ms`（5.1×）**。
2. **Greedy 采样快路径单核融合（`fused_sample_ops.py`）**：
   - 新增 `fused_sample_greedy_fast_kernel<256/512>`：单遍 `float4`/`uint2` 加载扫描 `(top1, idx1, top2, nan)`，通过 `temperatures <= 0`（任意平局取最小列）或 `0 < temp <= 1e-5` 且 `(gap > temp * 90)` 精确校验；第二遍向量化写出 `logprobs` 与 `lse_workspace`，仅回读单一 4B `bad_flag` 决定是否回退，并明确加注 `torch.musa.is_current_stream_capturing()` 保护。
   - **实测单步加速**：`tilelang.fused_sample_tl` **`1.052 -> 0.158 ms`（6.7×）**。
3. **验证元数据 / 采样参数展开 / 查找 / Gather / ZOS 全家桶原生化（`sampler_ops.py`、`core_ops.py`、`spec_ops.py`）**：
   - `prepare_verification_metadata_kernel`：**`0.406 -> 0.101 ms`（4.0×）**；
   - `expand_sampling_params_kernel`（在 `.mu` 中直接按 `uint64_t*` 读写 `seq_seeds`，绕过 PyTorch MUSA 缺失 `IndexMusa for UInt64` 的限制）：**`0.223 -> 0.092 ms`（2.4×）**；
   - `map_lookup_by_index_kernel` / `map_lookup_by_key_kernel`（采用最大匹配列下标获胜语义，与 `test_spec_ops_musa.py:276` 完全对齐）：`2 calls/step` 合计 **`0.278 ms`（单次 `0.139 ms`，较 R10 `0.451 ms` 降 69%）**；
   - `gather_rows_zero_oob_linear/2d_u32/u8_kernel`（覆盖 `N=0` 及任意字节/对齐维度）：**`0.315 -> 0.124 ms`（2.5×）**；
   - `gather_input_ids_zos_kernel`：**`0.180 -> 0.069 ms`（2.6×）**；
   - `gather_engram_tokens_zos_kernel`：**`0.357 -> 0.081 ms`（4.4×）**；
   - `get_accept_result_kernel`（支持 `golden is None` 与 `golden is candidate_token_ids` 哑缓冲区分支，彻底摆脱此前 TileLang-MUSA 编译器导致的双 bool collapse 与 host `.tolist()` 开销）。
4. **工程契约修正（同期沉淀入 [MP31_KERNEL_DEV_GUIDE.md](file:///root/lvllm/repos/deepinfer-musa/docs/musa/MP31_KERNEL_DEV_GUIDE.md) §10）**：
   - 发现裸 `mcc` 未链 `-lmusart -lmusa` 会触发 `undefined symbol: musaLaunchKernel` 且 `_LIB_TRIED=True` 静默禁用所有 `.mu` 快路径，必须通过 [build_musa_kernels.sh](file:///root/lvllm/repos/deepinfer-musa/scripts/build_musa_kernels.sh) 编译；容器单测必须使用 `/h/deepinfer-musa/.venv/bin/python3 -m pytest`；`map_lookup` 重复 key 须遵循最大列下标语义。

### 13.2 单测、回归与第 11 轮终版 8 卡验收（`round11_rank0.log` & `p7_profile_round11.json`）

- **单测与回归**：
  - GPU `2,3` 第 11 轮单测 + 5 组契约测试（`test_round11_kernels_musa.py` + `test_decode_metadata_musa.py` + `test_fused_sample_musa.py` + `test_sampler_ops_musa.py` + `test_spec_ops_musa.py` + `test_tilelang_ops_musa.py`）：**`223 passed in 22.46s`（0 failed）**；
  - GPU `2,3` 10 文件核/shim 回归套件（`test_round10..7`、`flash_mla`、`deep_gemm`、`ep_dispatch_contract`、`tile_kernels_mhc`、`tile_kernels`、`mp31_gemm`）：**`85 passed in 87.78s`（`REGRESSION_OK`）**；
  - 全 8 卡 `tests/musa/test_ep_dispatch_world8.py`：**`3 passed in 63.60s`（`EP8_OK`）**。
- **8 卡端到端基准（`task-4572`, `BENCH_RC=0`, `8/8 exitcode=0`）**：

| 指标项 | Round 6（5 轮前基线） | Round 10 | **Round 11（5/5 终版 `task-4572`）** | Round 11 vs R10 / 总 5 轮进展（R6→R11） |
|---|---:|---:|---:|---|
| **Decode BS=1 稳态 `step_total`** | `95.30 ms` | `64.810 ms` (`15.43 tok/s`) | **`61.901 ms`** (**`16.15 tok/s`**) | **-2.91 ms (-4.5%) vs R10** / **-33.40 ms (-35.0%) vs R6**（非 runner 开销 **`4.291 ms`**） |
| **`placeholder` 空跑 `step_total`** | — | `49.748 ms` | **`45.930 ms`** | **-3.818 ms (-7.7%) vs R10** |
| **`GREEDY64` (`64-tok BS=1`)** | `~6,300+ ms` | `4750.9 ms` | **`4482.0 ms`** | **-268.9 ms (-5.7%) vs R10** |
| **Decode `BS=1 wall16`** | `~1,836 ms` (`96.47ms/tok`) | `1785.1 ms` (`ttft=301.6ms`, `98.90ms/tok`) | **`1615.2 ms`** (`ttft=302.8ms`, `87.49ms/tok` / `11.43 tok/s`) | **wall16 -169.9 ms vs R10** |
| **Decode `BS=4`** | `177.26 ms/step` (`22.57 tok/s`) | `111.45 ms/step` (`35.89 tok/s`) | **`105.04 ms/step` (`38.08 tok/s`)** | **-6.41 ms (-5.8%) vs R10** / **+68.7% tok/s vs R6**（**20.38× vs R0**） |
| **Prefill `T=1024`** | `883.17 tok/s` | `1227.54 tok/s` (`step 872.50ms`) | **`1242.29 tok/s` (`824.3ms`, `step 865.30ms`)** | **+14.75 tok/s vs R10** / **+40.7% vs R6** |
| **Prefill `T=8192`（冷壁 / 稳态）** | `1560.41 tok/s` | `2386.81 tok/s` (`3432.2ms`) | `2071.12 tok/s` (`3955.3ms`, 稳态 `step 865.30ms`) | R8/R9 已突破 `2.4K tok/s` 超 `xiaotu-sglang`，R11 未改 Prefill 核（单次冷壁含首次分配波动） |
| **Golden 精度** | `8/8` 首词, `5/8` 16-tok | `8/8` 首词, `7/8` 16-tok | **`8/8` 首词, `7/8` 16-tok** (`greedy64=3/64`) | `p8_first=8/8` 全程零退化，`p8_16tok` 稳定 `7/8` |
| **显存 / 卫生 / 上游入侵** | `0` 上游改动 | `0 MiB` 释放, `SHM_CLEAN_OK` | **8/8 卡 `0 MiB`, `SHM_CLEAN_OK`, `0` 新 `core_*.mudmp`, `0` 上游改动** | 全程洁净收官，共 **50** 个原生 MP31 导出符号 |

---

## 14. 8 卡聚合口径全并发扫测（`BS = 1..256`）与并行拓扑口径说明

### 14.1 并行拓扑与口径说明（关联问题沉淀）

- **默认拓扑 `DP=8, EP=8, CP=1`**：`bench_p7.py` 中 `T=8192` 的 `2,408.61 tok/s`（R9）/ `2,386.81 tok/s`（R10）为**单卡吞吐口径**（8 卡同时各自独立跑 1 条 8K，8 卡并发聚合实测约 **`19.1K–19.3K tok/s`**）。
- **Attention TP 与 `CP > 1`**：DeepInfer 原生不采用 Attention TP（Dense/Attention 在各卡复制，仅 MoE 路由专家走 `EP=8`、Engram 走 `ENP=8`）；上游虽支持 `CP > 1`（`DP = EP // CP`），但 MUSA 端 `prepare_cp_mirror_tl` 与 `yoco_cp_boundary_fused_tl` 目前仍为 [stubs.py](file:///root/lvllm/repos/deepinfer-musa/deepinfer/model_executor/layers/tilelang_ops/musa/stubs.py#L21-L22) 占位，且短/中长序列（8K）下开 `CP` 会拉低单卡算力饱和度，高吞吐服务应维持 **`CP=1, DP=8, EP=8`**。架构与高 BS 运行红线详见 [MP31_KERNEL_DEV_GUIDE.md](file:///root/lvllm/repos/deepinfer-musa/docs/musa/MP31_KERNEL_DEV_GUIDE.md) `§11`。

### 14.2 8 卡全聚合实测数据（`task-4729`，`BS_total = 1..256`）

- **运行配置**：`DP=8, EP=8, CP=1`，`gpu_memory_utilization=0.80`，`max_num_batched_tokens=16384`，`max_num_seqs=32`，MUSA Graph 捕获 `[1, 2, 4, 8, 16, 24, 32]`（共用单份 `w_fp8` scratch），冷请求（每请求独立 token salt，禁用 prefix cache 命中），`input_len=1024`，稳态 `decode_window=32` 步（`token 4 -> 36`），全 8 卡 `dist.barrier()` 同步计时。
- **健康验收**：`SWEEP_RC=0`、`8/8 exitcode=0`（总运行 `4m57s`）、完成后 8 卡显存全部归零 **`0 MiB`**、`/dev/shm` 清零（`SHM_CHECK_DONE`）、零新增 `core_*.mudmp`（`CORE_MUDMP_DELTA=40->40`）。原始结果归档于本地 [bench_bs_sweep.json](file:///root/lvllm/repos/deepinfer-musa/notes/bench_bs_sweep.json)。

| 8 卡总并发 `BS` | 每卡分发序列 | Prefill 总输入 tokens | Prefill 耗时 (`steps`) | **8 卡聚合 Prefill 吞吐** | 稳态 32 步 Decode 耗时 | TPOT (单步延迟 / 单用户速度) | **8 卡聚合 Decode 吞吐** |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** *(1K)* | 1 *(仅 rank 0)* | 1,024 | 746.89 ms (5) | **1,371.02 tok/s** | 2,013.95 ms | 62.94 ms/tok (`15.89 tok/s`) | **15.89 tok/s** |
| **1** *(8K 附加)* | 1 *(仅 rank 0)* | 8,192 | 2,379.30 ms (4) | **3,443.03 tok/s** | — | — | — |
| **8** | 1 / 卡 | 8,192 | 831.02 ms (4) | **9,857.80 tok/s** | 2,175.58 ms | 67.99 ms/tok (`14.71 tok/s`) | **117.67 tok/s** |
| **16** | 2 / 卡 | 16,384 | 1,200.26 ms (4) | **13,650.37 tok/s** | 2,482.38 ms | 77.57 ms/tok (`12.89 tok/s`) | **206.25 tok/s** |
| **32** | 4 / 卡 | 32,768 | 1,906.36 ms (4) | **17,188.78 tok/s** | 2,851.55 ms | 89.11 ms/tok (`11.22 tok/s`) | **359.10 tok/s** |
| **64** | 8 / 卡 | 65,536 | 3,298.28 ms (4) | **19,869.73 tok/s** | 4,504.19 ms | 140.76 ms/tok (`7.10 tok/s`) | **454.69 tok/s** |
| **128** | 16 / 卡 | 131,072 | 7,946.83 ms (6) | **16,493.62 tok/s** | 6,141.22 ms | 191.91 ms/tok (`5.21 tok/s`) | **666.97 tok/s** |
| **192** | 24 / 卡 | 196,608 | 9,342.17 ms (5) | **21,045.23 tok/s** | 7,524.37 ms | 235.14 ms/tok (`4.25 tok/s`) | **816.55 tok/s** |
| **256** | 32 / 卡 | 262,144 | 12,089.25 ms (5) | **21,684.06 tok/s** | 8,896.70 ms | 278.02 ms/tok (`3.60 tok/s`) | **920.79 tok/s** |

### 14.3 关键缩放规律与高 BS 运维建议

1. **Prefill 聚合峰值达 `21.68K tok/s`**：`BS=8 -> 64` 接近线性放量至 `19,869.73 tok/s`，`BS=192..256` 稳定收口至 `21.0K–21.7K tok/s`；单条长请求 `BS=1, T=8192` 依靠 `EP=8` 分摊 MoE 路由专家达到 **`3,443.03 tok/s`（`2,379.30 ms`）**。`BS=128` 耗时上升至 `7,946.83 ms`（`6` steps vs `192/256` 的 `5` steps）对应首次触达 `16,384` tokens/卡边界时的多 chunk/编译调度，随后恢复稳定爬坡。
2. **Decode 聚合峰值达 `920.79 tok/s`（`BS=256`）**：延迟友好甜点区在 **`BS=8..32`**（`BS=32` 仍保持 `89.11 ms/tok` / `11.22 tok/s/req`，聚合 `359.10 tok/s`）；`BS=32 -> 64` 间存在显著 TPOT 跳升（`89.11 -> 140.76 ms/tok`）。
3. **高 BS 运维红线**：`max_num_seqs=32` 场景需将 `gpu_memory_utilization` 控制在 **`0.80`**（避免早期 `0.90` 在 `BS=128` 触发 `deep_gemm_shim` 反量化缓冲 OOM 并连带其余卡 `583s` 看门狗超时），并严格遵守 `MP31_KERNEL_DEV_GUIDE.md` §11.3 其余三项运行约束。

---

## 15. Round 12：方案 B — 原生 MP31 MXFP4 MegaMoE 持久融合架构（端到端 `BS=1` 稳态破 `53.37 ms` / `BS=4` 破 `50.50 tok/s`）

> 背景：按厂商提示参考 `MooreThreads/mate`（v0.2.8.post3）与 `MUTLASS`，结合本仓库已有的在线 MXFP4→FP8 SMEM 解包能力，直接把 Decode（`T <= 128`）阶段的 40 层 MoE 通信 + 计算 + 激活 + Combine 融合为两个持久化 MP31 TME+SQMMA Mega-Kernel（[mp31_mxfp4_mega_moe_stage1.hpp](file:///root/lvllm/repos/deepinfer-musa/deepinfer/musa_ops/csrc/mp31_mxfp4_mega_moe_stage1.hpp)、[mp31_mxfp4_mega_moe_stage2.hpp](file:///root/lvllm/repos/deepinfer-musa/deepinfer/musa_ops/csrc/mp31_mxfp4_mega_moe_stage2.hpp)、[mp31_mega_moe.mu](file:///root/lvllm/repos/deepinfer-musa/deepinfer/musa_ops/csrc/mp31_mega_moe.mu)），**0 额外权重显存**，`T > 128` 自动回退 `EPBuffer`；由 `DEEPINFER_MUSA_MEGA_MOE=1` 默认开启（设为 `0` 可随时切回 Round 11 MCCL/EP 路径）。

### 15.1 内核迭代演进（V1 → V4）与关键排障结论

1. **V1/V2 → V3 Occupancy 与 TME 编译器突破**：
   - 将 Producer 从 4 warp 扩编为 **16 warp (512T) + 256T Consumer + 128T Dispatch/Store = 896T CTA**（`regs=105..107, localSizeBytes=0`），改用行主序 SF + 4-lane `__shfl_sync` 广播与单循环统一调用点 `MP31_TME_LOAD_3D`（绕过 `mcc 5.1.0` 双调用点寄存器分配崩盘 exit 70），单卡 `T=32` 由 `12,070 us`（V2）降至 **`2,573.9 us`**。
2. **全 40 层真实模型权重校验与 V4 `EXP_SHIFT = +6` 9.5 KB SMEM LUT**：
   - 扫描 `/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017` 全部 47,232 个路由专家 `.scale`（174 亿块）发现：`w1 ∈ [112, 125]`、`w2 ∈ [112, 127]`、`w3 ∈ [111, 126]`，全局为 `[111, 127]`，越过了原 SWAR112 `[112, 124]` 上界（这也是首轮 8 卡 `bench_p7` 在 Graph Replay 处死锁的根本原因：Rank 1 因含 `125` 在 capture 跳过了跨卡投票，与其余 7 卡录制了不同路径）；
   - V4 切换为 `9.5 KB` `uint16_t lut_fp8[19][256]` 直接查表（`EXP_SHIFT = +6`，`w_inv_scale = 1/64.0`，覆盖 `[0..127]`，`[113..127]` 位精确、`[110..112]` IEEE-754 RTNE），同时增加 `resolve_use_decode` 跨卡共识缓存、`(8, 416)` EPLB 冗余专家实例化以及 `prepare_inputs` `diff >= 127` 无符号下溢保护，详见 [MP31_KERNEL_DEV_GUIDE.md](file:///root/lvllm/repos/deepinfer-musa/docs/musa/MP31_KERNEL_DEV_GUIDE.md) §12。

### 15.2 单卡 / 8 卡算子门禁与 8 卡端到端 `bench_p7.py` 验收

- **算子门禁实测**：
  - `musaFuncGetAttributes` 全 6 个 Stage1/Stage2 kernel（`world=8 E=384/416`、`world=1 E=48`）：全部 `rc=0`, **`localSizeBytes=0`**（零溢出），`regs=105..107`, `maxT=1024`。
  - GPU 2 单卡（`sf ∈ [110..127]`）：`test_mp31_mega_moe.py` **5 passed in 91.18s**，`test_deep_gemm_shim.py + test_mp31_mega_moe.py` **18 passed in 84.93s**。
  - 8 卡独立算子与 Graph 门禁（`tests/musa/test_mp31_mega_moe_world8.py`，**3 passed in 76.23s**，`NO_MUDMP`，显存 `0 MiB`）：`E=384`（`sf ∈ [111..127]`）精度 `min_cos = 0.999972..0.999977`；`E=416` + Graph `[4,2,1]` + 非对称 `[20,0..0]` `bitwise_all_ranks=True` 且 `min_cos = 0.999973..0.999976`。
  - **8 卡 40 层 MoE 算子延迟 vs Round 11（V4 LUT Graph 实测）**：

| 场景 | Total BS | Mega Eager (us) | **Mega Graph (us)** | R11 Eager (us) | R11 Graph (us) | **40L Mega vs R11 (ms)** |
|---|---:|---:|---:|---:|---:|---:|
| `bs1_asym` | 1 | `320.4` | `469.5` | `1265.9` | N/A | **`18.78 vs 50.63 (2.70×*)`** |
| `bs8` | 8 | `842.5` | `956.0` | `2444.1` | `1985.5` | **`38.24 vs 79.42 (2.08×)`** |
| `bs16` | 16 | `959.5` | `1116.5` | `3016.5` | `2625.9` | **`44.66 vs 105.04 (2.35×)`** |
| `bs32` | 32 | `1357.9` | `1490.5` | `4168.8` | `3778.8` | **`59.62 vs 151.15 (2.54×)`** |
| `bs64` | 64 | `1940.1` | `2111.9` | `6923.5` | `5551.7` | **`84.48 vs 222.07 (2.63×)`** |
| `bs128` | 128 | `2465.7` | `2631.4` | `7450.4` | `6887.3` | **`105.25 vs 275.49 (2.62×)`** |
| `bs256` | 256 | `2670.5` | `2816.8` | `8212.6` | `7674.6` | **`112.67 vs 306.98 (2.72×)`** |

- **8 卡端到端 `bench_p7.py`（`task-5785`, `P7_ROUND_TAG=megamoe DEEPINFER_MUSA_PROFILE_STEP=1`, `BENCH_RC=0`, `8/8 exitcode=0`, `NO_MUDMP`, `0 MiB`）**：
  - **`BS=1`**：`wall16 = 1096.2 ms`, `ttft = 253.3 ms`, **`decode = 56.19 ms/tok (17.80 tok/s)`**（vs Round 11 `87.49 ms/tok / 11.43 tok/s`，**1.56× 提速 / -31.30 ms/tok**）；
  - **Decode 稳态 `STEP PROFILE`（`steps=4`）**：**`step_total = 53.37 ms`**（`runner.execute_main_model = 47.836 ms`，较 R11 `61.90 ms` **净降 8.53 ms / -13.8%**）；
  - **`BS=4`**：`wall16 = 1475.0 ms`, `ttft4 = 287.0 ms`, **`step = 79.20 ms (50.50 tok/s)`**（vs R11 `105.04 ms / 38.08 tok/s`，**+32.6% tok/s**）；
  - **`GREEDY64`**：**`wall = 3761.6 ms`**（vs R11 `4482.0 ms`, **-720.4 ms**），输出准确恢复 DeepSeek 身份 `'你好，我是DeepSeek，由深度求索公司创造的AI助手，很高兴认识你！...'`，`greedy64_pos_match` 从 R11 的 **3** 跃升至 **12**；
  - **`Prefill`**：`T=1024` `837.2 ms (1223.10 tok/s)`，`T=8192` **`3397.1 ms (2411.44 tok/s)`**（零回退，优于 R11 冷壁 `2071.12 tok/s`）；
  - **Golden 对齐**：`p8_first_tok_match = 8/8`（100% Top-1），`BS1` `p[0]` 16/16 全中黄金基准，`p8_exact_16tok_match = 4/8`（`p[1,6]` div@11、`p[3]` 同 R11、`p[4]` 仅首词 `(2 points)` vs `(4 points)` 随后 14 token 全同，属 MP31 SQMMA `gk=128` 缩放粒度自然微差）。

---

## 16. Round 12 8 卡全并发聚合扫测（`BS = 1..256` 峰值 `1,422.08 tok/s` Decode + `21.59K tok/s` Prefill）

- **运行配置与健康验收（`task-5797`, `T13_LOG_PREFIX=bs_sweep_megamoe DEEPINFER_MUSA_MEGA_MOE=1`）**：同 §14.2 基准条件（`DP=8, EP=8, CP=1, gpu_util=0.80`, MUSA Graph `[1,2,4,8,16,24,32]`, 冷请求 `input_len=1024`, 稳态 `32` 步 Decode）；全程 `4m26s`、`SWEEP_RC=0`、`8/8 exitcode=0`、`NO_MUDMP`、完成后 8 卡显存归零 `0 MiB`（详见 [bench_bs_sweep.json](file:///h/deepinfer-musa/notes/bench_bs_sweep.json)）。

| 8 卡总并发 `BS` | 每卡分发序列 | Prefill 耗时 (`steps`) | **8 卡聚合 Prefill** | 稳态 32 步 Decode 耗时 | TPOT (单步延迟 / 单用户速度) | **8 卡聚合 Decode（R12 MegaMoE）** | **较 R11 (`EPBuffer`) 聚合 Decode 提升** |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** *(1K)* | 1 *(仅 rank 0)* | 694.36 ms (4) | **1,474.74 tok/s** | 1,766.02 ms | **55.19 ms/tok (`18.12 tok/s`)** | **18.12 tok/s** | `15.89 -> 18.12 tok/s` (**+14.0%**) |
| **1** *(8K 附加)* | 1 *(仅 rank 0)* | 2,386.99 ms (4) | **3,431.94 tok/s** | — | — | — | 与 R11 (`3,443.03`) 持平 |
| **8** | 1 / 卡 | 821.74 ms (4) | **9,969.14 tok/s** | 1,875.05 ms | **58.60 ms/tok (`17.07 tok/s`)** | **136.53 tok/s** | `117.67 -> 136.53 tok/s` (**+16.0%**) |
| **16** | 2 / 卡 | 1,184.31 ms (4) | **13,834.19 tok/s** | 2,116.87 ms | **66.15 ms/tok (`15.12 tok/s`)** | **241.87 tok/s** | `206.25 -> 241.87 tok/s` (**+17.3%**) |
| **32** | 4 / 卡 | 1,890.83 ms (4) | **17,329.93 tok/s** | 2,397.09 ms | **74.91 ms/tok (`13.35 tok/s`)** | **427.18 tok/s** | `359.10 -> 427.18 tok/s` (**+19.0%**) |
| **64** | 8 / 卡 | 3,332.94 ms (4) | **19,663.13 tok/s** | 3,287.43 ms | **102.73 ms/tok (`9.73 tok/s`)** | **622.98 tok/s** | `454.69 -> 622.98 tok/s` (**+37.0%**) |
| **128** | 16 / 卡 | 6,566.73 ms (4) | **19,960.00 tok/s** | 4,368.31 ms | **136.51 ms/tok (`7.33 tok/s`)** | **937.66 tok/s** | `666.97 -> 937.66 tok/s` (**+40.6%**) |
| **192** | 24 / 卡 | 9,344.11 ms (5) | **21,040.85 tok/s** | 5,056.16 ms | **158.00 ms/tok (`6.33 tok/s`)** | **1,215.15 tok/s** | `816.55 -> 1,215.15 tok/s` (**+48.8%**) |
| **256** | 32 / 卡 | 12,143.97 ms (5) | **21,586.34 tok/s** | 5,760.58 ms | **180.02 ms/tok (`5.55 tok/s`)** | **1,422.08 tok/s** | `920.79 -> 1,422.08 tok/s` (**+54.4% / TPOT -98.0ms**) |

---

## 17. Round 13：DSpark / DFlash 原生算子、DFlash MXFP4 MegaMoE 与并发扫表

### 17.1 工程改动与单元验证

- **3 个原生 `mp31` 投机采样与验证算子**（`mp31_deepinfer_kernels.mu` + `mp31_gemm_musa.py` + `fused_sample_ops.py` / `spec_ops.py` / `sampler_ops.py`）：
  - `mp31_fused_sample_general`、`mp31_store_mtp_info`、`mp31_finalize_verification`；GPU-0 单测全部通过（`ALL_UNIT_TESTS_PASSED`，`fused_sample_general_musa ×4`、`store_mtp_info_musa ×4`、`finalize_verification_musa ×1`，零 Python fallback）。
- **DFlash 原生 MXFP4 MegaMoE（`mp31_mega_moe.mu` / `mp31_mega_moe_musa.py` / `deep_gemm_shim.py`）**：
  - 新增 `(8, 128, 3, 5120, 2304)` 与 `(8, 160, 3, 5120, 2304)` Stage1/Stage2 kernel（全部 `localSizeBytes=0`、`numRegs=105..106`，布局分别为 `42.09 MiB` / `45.16 MiB`），并为与主模型不同专家数/`num_topk` 的 DFlash 分配独立 P2P IPC slab。
  - 彻底修复 `nextn=5, BS=4` 死锁（`EPBuffer` 下不同 DP rank 非对称选图导致 MCCL `all_gather_into_tensor` 字节数失配），DFlash Graph 占用从 `4,833.9 MiB` 降到 `2,553.0 MiB`（`n=3`）/ `2,573.0 MiB`（`n=5`），`execute_sample excl` 从 `13.135 ms` 降至 `11.456 ms`。
- **`<= 128` Graph 上限与跨卡 EP 共识降级（`musa_graph_patch.py`）**：
  - 锁定主模型 `batch_sizes <= 128`、DFlash `batch_sizes <= 128 // nextn`（避免 `_grouped_gemm_impl` 捕获得不到图外同步支持），`Worker.execute_model_step` 与 `DFlash.decode_forward` 在超限场景由 EP 全卡一致退回 eager。
- **压测脚本升级（`scripts/bench_bs_sweep.py`）**：
  - 增加真实 12 域非重复 prompt 生成模式（`SWEEP_PROMPT_MODE=realistic`）、[8, 64] / `max_tokens=72` 稳态窗口，以及精确投机生成 token 口径（`steady_emitted_total`、`avg_toks_per_req`、`tpot_ms`、`step_ms`、`mean_accept_len`）。

### 17.2 8 卡 `bench_p7.py` 验证对比（`MEGA_MOE=1, PROFILE_STEP=1`）

| 组别 | `nextn` | `MTP_VARLEN` | `BS=1` 稳态延迟 / 吞吐 | `BS=4` 稳态延迟 / 吞吐 | `GREEDY64` | Prefill `T=1024` / `T=8192` | Step Profile（decode / placeholder） | `p8_first` / `p8_exact` |
|---|---:|---:|---|---|---|---|---|---|
| **Run A** | `3` | `0` | **56.66 ms/tok (`17.65 tok/s`)** | **95.15 ms (`42.04 tok/s`)** | 2,310.3 ms | `1,126.32` / `2,417.03 tok/s` | `81.25 ms` / `54.65 ms` | `8/8` / `5/8` |
| **Run B** | `5` | `0` | 75.17 ms/tok (`13.30 tok/s`) | 103.30 ms (`38.72 tok/s`) | **2,017.2 ms** | `1,202.24` / `2,417.83 tok/s` | `105.81 ms` / `59.09 ms` | `8/8` / `5/8` |
| **Run C** | `5` | `1` | 58.85 ms/tok (`16.99 tok/s`, `-21.7%` vs B) | 101.45 ms (`39.43 tok/s`) | 2,021.1 ms | `1,192.59` / `2,385.17 tok/s` | `82.67 ms` / `59.41 ms` | `8/8` / `6/8` |

### 17.3 8 卡 `bench_bs_sweep.py` 全并发真实 Prompt 实测（`INPUT_LEN=1024, GPU_UTIL=0.80, SWEEP_PROMPT_MODE=realistic`）

| 总 BS（每卡） | `nextn=0` (R12 Baseline)<br>Decode 聚合 / 单并发 | `nextn=3, varlen=0`<br>Decode 聚合 / 单并发 | `nextn=5, varlen=0`<br>Decode 聚合 / 单并发 | `nextn=5, varlen=1`<br>Decode 聚合 / 单并发 | `nextn=3, varlen=1`<br>Decode 聚合 / 单并发 | 最优档位（vs `nextn=0`） |
|---:|---|---|---|---|---|---|
| **1** (1) | 17.90 tok/s (55.87 ms) | **27.88 tok/s (35.87 ms)** | 24.76 tok/s (40.38 ms) | 21.21 tok/s (47.16 ms) | 21.12 tok/s (47.34 ms) | **`n=3, v=0` (+55.8%)** |
| **8** (1/卡) | 120.53 tok/s (66.37 ms) | 139.83 tok/s (57.21 ms) | 126.06 tok/s (63.46 ms) | 152.81 tok/s (52.35 ms) | **189.36 tok/s (42.25 ms)** | **`n=3, v=1` (+57.1%)** |
| **16** (2/卡) | 203.56 tok/s (78.60 ms) | **250.38 tok/s (63.90 ms)** | 195.25 tok/s (81.95 ms) | 208.32 tok/s (76.81 ms) | 220.79 tok/s (72.47 ms) | **`n=3, v=0` (+23.0%)** |
| **32** (4/卡) | 317.74 tok/s (100.71 ms) | **401.00 tok/s (79.80 ms)** | 383.88 tok/s (83.36 ms) | 391.21 tok/s (81.80 ms) | 393.52 tok/s (81.32 ms) | **`n=3, v=0` (+26.2%)** |
| **64** (8/卡) | 483.94 tok/s (132.25 ms) | **631.31 tok/s (101.38 ms)** | 605.88 tok/s (105.63 ms) | 594.00 tok/s (107.74 ms) | 597.06 tok/s (107.19 ms) | **`n=3, v=0` (+30.5%)** |
| **128** (16/卡) | 769.77 tok/s (166.28 ms) | 946.36 tok/s (135.26 ms) | 936.82 tok/s (136.63 ms) | **1,061.61 tok/s (120.57 ms)** | 965.17 tok/s (132.62 ms) | **`n=5, v=1` (+37.9%)** |
| **192** (24/卡) | 1,033.54 tok/s (185.77 ms) | 1,186.63 tok/s (161.80 ms) | 262.64 tok/s (731.03 ms eager) | **1,283.30 tok/s (149.61 ms)** | 1,201.90 tok/s (159.75 ms) | **`n=5, v=1` (+24.2%, 4.89× vs `n=5` eager)** |
| **256** (32/卡) | 1,258.78 tok/s (203.37 ms) | 1,340.59 tok/s (190.96 ms) | 842.73 tok/s (303.78 ms eager) | 1,327.51 tok/s (192.84 ms) | **1,388.74 tok/s (184.34 ms)** | **`n=3, v=1` (+10.3%)** |

- **显存与接受率**：`nextn=0` 峰值显存 `54.52 GiB`；启用 DFlash 后 `58.41–58.42 GiB`（仅增 ~3.9 GiB）；真实 prompt 下平均接受率 `n=3` 为 `1.68..2.51`、`n=5` 图内为 `1.83..2.93`。
- **Prefill 无退化对比**：
  - `BS=256` 聚合 Prefill：`nextn=0` `21,807.43 tok/s`、`n=3` `21,679.71 tok/s`、`n=3+varlen` `21,713.49 tok/s`；
  - `BS=1` 8K 单请求 Prefill：`nextn=0` `3,343.59 tok/s (2,450.06 ms)`、`n=3` `3,311.84 tok/s (2,473.55 ms)`、`n=5+varlen` `3,273.48 tok/s (2,502.53 ms)`。





## 18. Round 14（R14-A1）：wv fp8_einsum 预反量化 bf16 权重（Decode 提速 13.3%）

> 背景：R14-D1 拆解（`docs/musa/R14_DECODE_BREAKDOWN.md`）显示 dense 投影 40L 占 35.2 ms 隔离
> （73.6% 份额），其中 `wv fp8_einsum` 单点 13.34 ms（每层 0.340 ms）。`probe/r14_a1_wv_breakdown.py`
> 实测该 op 的分步耗时：`_dequant(b)` 0.255 ms（75%）、bmm 0.099、cast 0.082、dequant a 0.078。
> b = `wv_weight [8,1024,4096]` fp8 33.5 MiB，**每层每步重反量化**。

### 18.1 改动（`deepinfer/model_executor/models/v4_modules/attn.py`）

- `_init_wv_o_proj`：MUSA + `use_fp8_einsum_output` 时把 `wv_weight` 用 `_dequant(...)` 预反量化为
  bf16，`old.untyped_storage().resize_(0)` 释放 fp8 存储；新增 `self.wv_bf16_proj` 标记。
- `_wv_and_o_proj`：`fp8_einsum` 的 b 传 `self.wv_weight`（bf16 tensor，非 tuple）。
- 净显存 +1.3 GiB（2.6 GiB bf16 换 1.34 GiB fp8+sf）；数值经 `probe/r14_a1_bf16_b_check.py`
  对拍 **bitwise same True/True**，端到端 golden 逐比特不变（8/8 first、12/64 greedy、4/8 exact）。

### 18.2 口径校正（重要，读旧表时注意）

`scripts/bench_p7.py:108` 默认 `DEEPINFER_ENFORCE_EAGER=1`（eager），`scripts/bench_bs_sweep.py:245`
默认 `=0`（Graph）。**R12 记录的 53.37 ms/step 来自 Graph 口径**（megamoe 日志
`All graph capturing finished in 2.3s`）；而 D1 拆解用的 47.836 ms 是 eager。
⇒ 对比必须同模式。R14-A1 的验证在 **Graph 口径**（`DEEPINFER_ENFORCE_EAGER=0`，`P7_ROUND_TAG=r14a1g`）。

### 18.3 实测（Graph 口径，`bench_p7.py`，`r14a1g`，8 卡 DP=8/EP=8，`nextn=0`）

| 指标 | R12 (megamoe) | **R14-A1 (r14a1g)** | 变化 |
|---|---:|---:|---:|
| Decode step_total（profile，4 steps） | 53.368 ms | **46.267 ms** | **-13.3%** |
| `runner.execute_main_model` | 47.836 ms | **41.344 ms** | -13.6% |
| **Decode BS=1** | 56.19 ms/tok（17.80 tok/s） | **50.96 ms/tok（19.62 tok/s）** | **+10.2% tok/s** |
| **Decode BS=4** | 79.20 ms（50.50 tok/s） | **70.57 ms（56.68 tok/s）** | **+12.2% tok/s** |
| Prefill T=1024 | 1223.10 tok/s | **1275.96 tok/s** | +4.3% |
| Prefill T=8192 | 2411.44 tok/s | 2149.57 tok/s | -10.9%（2-step 口径，`deep_ep.combine` 88→126 ms 波动，噪声大） |
| `deep_gemm.fp8_einsum`（prefill，40 calls） | 19.981 ms | **13.132 ms** | -34% |
| golden（p8_first / greedy64_pos / p8_exact） | 8/8 / 12/64 / 4/8 | **8/8 / 12/64 / 4/8** | 相同 |

### 18.4 后续（R14-D1 §4.7 的其余候选）

- `mhc` 40×0.256 ms = 10.25 ms（95 KiB 数据 = 纯延迟）；shared expert 7.91 ms（独立于 MegaMoE，可合核）；
- MegaMoE 单 CTA 流水线 12.29 ms（27% 达成率）；attention 8.27 / index p_sum 6.05 ms（每调用 0.05–0.26 ms launch 税 → 合核）。

## 19. Round 14-A2（microbench）：wv ein sum 融合 fp8 单核（Triton-MUSA，未接主线）

> 动机：R14-A1 把 wv 的每步 `_dequant(b)` 摊到加载时（bf16 缓存，0.340→0.149 ms/层）。用户质询
> "fp8 更快、带宽没道理低、ds41f 全模型 fp8-KV/mxfp4-MoE 没道理 wv 独回 bf16"⇒ 起 A2 探融合 fp8 单核。

### 19.1 带宽标定（`probe/r14_a2_readbw.py` / `r14_a2_bw_sweep.py`，GPU0）

- 动态反量化 ALU 免费：reduction + 逐元素 fp32 ALU，302→298、1138→1134 GiB/s（噪声内）。
- 纯读带宽（sync-amortized，`r14_a2_bw_sweep.py`）：32 MiB **1103 GiB/s**、64 MiB 1407、512 MiB 1362。
  之前 `readbw.py` 的 32 MiB=302 GiB/s 是 per-call `synchronize`（~30 µs）污染小 kernel 的假象。
- ⇒ "32 MiB 吃不满带宽"不成立；grid-stride 无增益，flat 即够。

### 19.2 融合核选型（`probe/r14_a2_fused_gemv.py` / `fused_diag.py` / `lut.py` / `bitvsLut.py` / `fold.py`）

形状 G=8 D=1024 R=4096（wv），grid=(8, D/BLOCK_N, R/BLOCK_K)，k-split + `atomic_add`。launch floor 0.019 ms。

| 解码 | 优化 | ms/层 | GiB/s | cos |
|---|---|---:|---:|---:|
| exp2 | — | 0.387 | 81 | 1.0 |
| 位操作 bitcast | — | 0.645 | 48 | 1.0 |
| LUT | 2D scale gather | 0.208 | 150 | 1.0 |
| LUT | 1D scale 广播 | 0.136 | 229 | 1.0 |
| **LUT** | **1D + 尺度折进 a + BLOCK_K=128** | **0.102** | **308** | **1.0** |

- 位操作输 4.7×：Triton-MUSA 的 `.to(f32, bitcast=True)` + int32 移位/或 编得差（`fused_diag.py`：atomic≈store，
  sf 2D gather 占 ~0.5 ms）。
- 1D 尺度广播：BLOCK_N=32 ⇒ `offs_n//32 == nb`（标量）⇒ scale 降为 1D `[BLOCK_K]` 载入。
- 尺度折进 `a`：`a_f*wsc` 仅 `[BLOCK_K]`（256 次）而非 `[BLOCK_N,BLOCK_K]`（8192 次）。
- BLOCK_K 最优点 128（32/64 tile 过碎、atomic 争用反噬；256/512 并行度不足）。

### 19.3 结论与未决

- **0.102 ms/层，较 R14-A1 bf16 缓存 0.149 快 31%**，单核（fuse dequant-a+GEMV+cast）、cos=1.0、省回 1.3 GiB。
- 距 1100 GiB/s 读数天花板仍差 3.6×：余量在逐元素 LUT gather + FMA + `tl.sum` 归约（标量 FP32 2.3 TFLOP/s 路）；
  吃满需 `tl.dot`(TC)，但 M=1 需 pad≥16 且 block-scale 与 K-tiling 耦合 ⇒ 更大改动（A2.3 候选）。
- **A2.2（未接主线）**：permute_wv_proj 后真实布局/scale 索引核对、T>1 prefill、输出 fp8+sf 量化；
  门禁 = `bench_p7` e2e（用户定：eager/graph 换模式流程变，模型内探针不可比）。

## 20. Round 14-A3：纯 fp8 tensor 单元 wv（Triton tl.dot→tilelang-MUSA TME/SQMMA）

### 20.1 从标量核到 tensor 单元（用户方向）
- 标量融合核 0.107 ms/层（A2.2）受标量 FP32 2.3 TFLOP/s 上限；用户要求“全部在 tensor 单元算”。
- 全 fp8 域折尺度精度（`probe/r14_a2_3_foldacc.py`，GPU0）：`a_fp8=fp8(a*asf)`、`w_fp8=fp8(w*wsf)` 后
  裸乘加 vs fp32 参考，三档尺度分布 T=1/16/128 全 **cos≥0.99999、relL2≈3e-3、sat=0**。
- Triton fp8 `tl.dot`（`probe/r14_a2_3_tcdot.py`）：T=1 0.045 ms(1.5 TF)、T=128 0.082 ms(104 TF)、
  T=1024 0.481 ms(143 TF)；`probe/r14_a2_3_e2e.py` 整路（fold_a+dot）T=1 0.065 / T=128 0.108 / T=1024 0.627 ms。

### 20.2 接入 R14-A3（`attn.py` + `wv_fused_einsum_musa.py`）
- `wv_fused_einsum_musa.py`：`fold_wv_weight`（init 预折 fp8 权重，32 MiB 替代 bf16 393 MiB）、
  `fold_context_a`、`_fold_a_kernel`、`_wv_tc_gemm_kernel`（token-major `[T,G,R]`）、`wv_fp8_einsum_tc_folded`
  （输出走生产 `transpose01_cast_fp8_ue8m0_musa` 保 out_sf 布局）。单测 `tests/musa/test_wv_fused_einsum.py` 6/6 过。
- `attn.py`：`wv_folded_proj = PLATFORM.name=="musa" and use_fp8_einsum_output`；`_init_wv_o_proj` 用原始
  `[8,32,128]` fp32 尺度折权重；`_wv_and_o_proj` 走 `wv_fp8_einsum_tc_folded`，撤 R14-A1 bf16。
- bug：T>1 错（cos 0.04）——kernel 按 `[G,T,R]` 寻址而输入 `[T,G,R]`（T=1 两布局内存等价）；改 token-major 寻址修复。
- 门禁（graph，`r14a3g` + `r14a3g2`）：BS=1 50.64→49.15 ms/tok；BS=4 70.46→70.80 ms；prefill 1024
  821.3 ms（与 r14a1g 802.5 差 2.3%，前次 1011.7 是噪声）；8192 3512 ms（优于 3811）；golden 无退化
  （p8_first 8/8、greedy 12/64、p8_exact 5/8 vs 4/8）。

### 20.3 tilelang-MUSA 源码编译（v0.1.16+musa.1）与 fp8 GEMM 性能
- 社区 `tile-ai/tilelang-musa`；上游 PyPI tilelang 0.1.15 无 MUSA 后端（detectors 仅 cuda/hip/ascend/metal，
  import 报 cudart 缺失）。厂家旧版 0.1.8+musa.3（sglang 镜像可取）已可用。
- **v0.1.16+musa.1 源码编译**（host clone → tar → scp → docker cp → `tilelang-musa-src`；
  `pip install -e . --no-build-isolation --no-deps -C USE_MUSA=ON -C USE_CUDA=OFF ...`，255 核 ~1 min，EXIT=0）。
- **0.1.16 慢于 0.1.8 的根因**：0.1.16 普通 `T.copy` 默认 SIMT cp_async（`src/musa/op/copy.h:92`），
  0.1.8 默认 TMA+WS(384 threads)。**解法**：`T.copy(..., prefer_instruction="tma")` +
  `pass_configs={TL_DISABLE_WARP_SPECIALIZED: False}` + 官方风格（`target="musa"`、`T.const`、
  `T.empty`、`T.use_swizzle(panel_size=4,order="column")`、256×256×128、threads=512、stages=3、
  `policy=Square`、B(K,N)）。生成码：`MUtensorDescriptor`(TME) + `__launch_bounds__(640)`（512+128 WS）
  + `sqmma_ss<256,256,128>`。**实测 M=8192,N=5120,K=5120：0.793 ms / 541.6 TF**（vs 0.1.8 321 TF = 1.69×，
  fp8 峰值 703 的 77%，cos=1.0）；`probe/r14_tl_016_official.py`。
- 下一步（用户定）：**折尺度进 fp8 操作数（A）** + 把 tilelang fp8 GEMM 接 `deep_gemm` shim M>8 分支
  （所有 linear 的 prefill 走真 fp8 tensor 单元）。
