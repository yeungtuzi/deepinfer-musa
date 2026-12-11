# NV 契约规格 — flash_mla / deep_gemm / tile_kernels / deep_select / deep_ep

供 T9/T10/T11 MUSA 替身实现作唯一接口依据。**只从调用点静态抽取**（上游树 `/root/lvllm/data/refs/deepinfer`，git `8b16149`；调用点位于 `deepinfer/model_executor/`、`deepinfer/worker/`）。容器内五包均不可导入 ⇒ 无运行时签名佐证，一律按调用点反推；无证据处标「未核实」，不按 CUDA 版 API 记忆补全。每条契约带 文件:行。

> 抽取口径：符号 = 被调用的函数/类/方法全名；同一符号多调用点合并为一行，调用点列全部 文件:行。`deep_select.topk`、`deep_ep` 各类、`flash_mla_with_kvcache` 因契约复杂单列子表。

## 1. flash_mla（4 符号；`fused_norm_rope_attn_rope_cast` 含 4 方法）

| 符号 | 实参契约（调用点反推） | 返回契约 | 调用点 |
|---|---|---|---|
| `flash_mla.flash_mla_sparse_fwd` | 位置参 `(query, kv_a_with_mqa, index_topk)`；query `[total_q, num_heads_q, head_dim]` bf16、kv `[total_k, 1, head_dim]` bf16、index_topk `[total_q, topk]` int32（调用前 `.unsqueeze(1)`）；kw `sm_scale: float`、`attn_sink: [num_heads_q] fp32\|None`、`topk_length: [total_q] int32\|None` | 3 元组 `(output, max_logits, lse)`；output `[total_q, H, head_dim_v]` bf16、lse `[total_q, H]` fp32；消费：`attention_backend.py:73` 按 padded_heads 切片后返回 | `layers/attention_backend.py:64` |
| `flash_mla.flash_mla_with_kvcache` | 全 kw（见 §1.1） | 2 元组 `(output, lse)`；调用方 `output.squeeze(1)`、`lse.squeeze(-1)`（`attention_backend.py:143`）⇒ 返回含 batch/seq 维需 squeeze | `layers/attention_backend.py:125` |
| `flash_mla.fused_norm_rope_attn_rope_cast`（模块/命名空间） | 4 方法见 §1.2 | 见 §1.2 | `layers/attention_backend.py:51,108`；`models/v4_modules/attn.py:114,143` |
| `flash_mla.flash_mla_interface.FlashMLASchedMeta` | 零参可构造（作 `defaultdict` 工厂）；类型注解用于 `sched_meta` | 不透明调度元数据对象；传 `tile_scheduler_metadata=` | `layers/attention_backend.py:3,82,131`；`input_metadata/input_metadata.py:9,322,389`；`input_metadata/dflash.py:18,83` |

### 1.1 `flash_mla_with_kvcache` 实参（`attention_backend.py:125-142`）
`q`（先 `_pad_attention_heads(query.unsqueeze(1), 2, …)` 补头到 64/128，`:124`）、`k_cache` `[num_blocks, block_size, 1, bytes_per_token]` uint8、`block_table=None`、`cache_seqlens=None`（`:128-129` 注「保留形参但当前忽略」）、`head_dim_v: int`、`tile_scheduler_metadata=FlashMLASchedMeta`、`softmax_scale: float`、`causal=False`（`:133` 注 sparse 只支持非 causal）、`is_fp8_kvcache=True`（`:134` V4.1 paged FP8）、`indices`（`.unsqueeze(1)`）、`attn_sink`、`extra_k_cache/extra_indices_in_kvcache/topk_length/extra_topk_length`（均可 None）、`enable_batch_invariant: bool`。

### 1.2 `fused_norm_rope_attn_rope_cast` 方法
| 方法 | 实参 | 返回 | 调用点 |
|---|---|---|---|
| `.prefill` | kw `q, kv, indices(.unsqueeze(1)), sm_scale, attn_sink, topk_length, **fused_norm_rope_cast_kwargs` | 4 元组 `(output_fp8, output_sf, max_logits, lse)`；消费 `(output_fp8, output_sf), lse` | `attention_backend.py:51` |
| `.decode` | kw `q, k_cache, indices_in_kvcache, sm_scale, d_v, attn_sink, topk_length, extra_k_cache, extra_indices_in_kvcache, extra_topk_length, **kwargs` | 3 元组 `(output_fp8, output_sf, lse)` | `attention_backend.py:108` |
| `.permute_q_b_proj` | `((weight[:q_b_rows], sf[:q_b_rows]), num_heads, qk_head_dim)` | `(weight_permuted, sf_permuted)`；调用方 `copy_` 回原参数 | `attn.py:114` |
| `.permute_wv_proj` | `((wv_weight, wv_sf), wv_group_size, d_o)` | `(wv_weight, wv_sf)` | `attn.py:143` |

`fused_norm_rope_cast_kwargs` 字段（`attn.py:177-189`）：`enable_q_norm, rms_norm_eps, token_positions, is_rope_neox_style, rope_dim, cos_sin_cache, n_wv_group, num_per_channels=32, use_tma_aligned_col_major_sf=True, round_sf=True, use_packed_ue8m0=True`。

## 2. deep_gemm（30 符号）

| 符号 | 实参契约 | 返回契约 | 调用点 |
|---|---|---|---|
| `bf16_gemm_nt` | 位置 `(a, b, d, c)`；a=`x.view(m,k)`、b=weight `(n,k)`、d=输出 flatten、c=out_acc\|None；**就地写 d** | None | `layers/linear.py:33` |
| `fp8_fp4_gemm_nt` | 位置 `(x, weight, out, out_acc)`；x=`(fp8_tensor, sf)`、weight=`(w, w.sf)`、out=bf16 对齐输出、out_acc\|None；kw `recipe=(1,1,32)`；就地写 | None | `layers/linear.py:165` |
| `transform_sf_into_required_layout` | `(sf, size0, size1, recipe=(1,g,g), num_groups?, is_sfa=False, disable_ue8m0_cast?)`；g=32 | 重排后 sf | `linear.py:70`；`mlp.py:73`；`attn.py:134` |
| `tf32_hc_prenorm_gemm` | `(x_flat, fn, out_mul, sqr_sum, n_splits?)`；out_mul `[n_splits, T, 1, mhc_mult3]` fp32、sqr_sum `[n_splits, T, 1]` fp32；n_splits=1 时省略末参 | 就地写 | `mhc_ops.py:111,113` |
| `m_grouped_fp8_fp4_gemm_nt_contiguous` | `(a, b, d, psum_num_recv_tokens_per_expert, recipe_a=(1,g), recipe_b=(1,32\|g), use_psum_layout=True, expected_m_for_psum_layout)` | 就地写 d | `mlp.py:119` |
| `m_grouped_bf16_gemm_nt_contiguous` | `(a, b, d, psum, use_psum_layout=True, expected_m_for_psum_layout)` | 就地写 d | `mlp.py:130` |
| `transform_weights_for_mega_moe` | `(src_l1, src_l2)` 或 `((w,sf),(w,sf))` | `(l1,l2)` 或 `((l1,l1_sf),(l2,l2_sf))` | `mlp.py:96,98` |
| `SymmBuffer`（类） | 构造 kw = `_SymBufferSpec` 全字段 + `base=`（`userbuffer.py:21-32,221`） | 属性 `x, x_sf, topk_idx, topk_weights, shared_l1_acts_sf, num_max_tokens_per_rank, buffer.nbytes`；`.destroy()` | `mlp.py:191`；`userbuffer.py:61,221` |
| `get_theoretical_mk_alignment_for_contiguous_layout` | `()` | int（对齐值） | `mlp.py:250` |
| `set_mk_alignment_for_contiguous_layout` | `(int)` | None | `mlp.py:251` |
| `get_mk_alignment_for_contiguous_layout` | `()` | int | `mlp.py:477` |
| `fp8_fp4_mega_moe` / `bf16_mega_moe` | `(out, gate_up_w(+sf), down_w(+sf), sym_buffer, **shared_weights_kwargs, cumulative_local_expert_recv_stats, activation, activation_clamp, fast_math=True)` | 就地写 out | `mlp.py:255,549` |
| `get_block_m_for_mega_moe` | `(ep_size, num_physical_experts, num_max_tokens_per_rank, num_tokens, num_physical_topk, mma_type)` | int | `mlp.py:293` |
| `bf16_mega_gate` | `(hidden_states, gate.weight, **gate_kwargs)`；gate_kwargs=`num_topk, use_shared_as_routed, num_shared_experts, routed_scaling_factor, ep_rank, mask, bias, image_bias, image_token_mask, force_random, to_physical_map, logical_count, scoring_func, out` | `(topk_idx, topk_weights)` | `mlp.py:398` |
| `mega_mhc` | 位置 `(x, residual, prev_pre_mix, post_mix, comb_res_mix)` + kw `fn, mix_scales, mix_bases, hc_mult, hc_norm_eps, hc_pre_eps, hc_post_scale, sinkhorn_eps, num_sinkhorn_iters, rmsnorm_weight, rmsnorm_eps, rmsnorm_scale, new_residual, new_prev_mix, new_post_mix, new_comb_res_mix, y_bf16, y_fp8, y_gemm_sf, y_routed_sf, y_shared_sf, shared_sf_block_m` | 就地写各 new_*/y_* | `hc.py:270` |
| `get_sparse_mqa_logits_metadata` | `(ks, ke, num_kv_tokens, absolute_candidate_blocks, q_dtype, candidate_block_size, use_unaligned_ks?)` | 调度元数据张量 | `index_attn.py:273` |
| `fp8_fp4_mqa_logits` | `(q_chunk(fp8\|4,sf), kv, weights[chunk], ks[chunk], ke[chunk], max_seqlen_k)` | p_sum 张量 | `index_attn.py:299` |
| `fp8_fp4_sparse_mqa_logits` | `(q_chunk, kv, weights, schedule_metadata, num_candidate_blocks, candidate_block_size, use_unaligned_ks?)` | p_sum | `index_attn.py:317` |
| `get_paged_mqa_logits_metadata` | `(klen.unsqueeze(1), compressed_block_size, num_sms, indices=query_indices)` | 调度元数据 | `index_attn.py:392` |
| `get_paged_sparse_mqa_logits_metadata` | `(klen, block_tables, query_indices, compressed_block_size, candidate_blocks, q_dtype, candidate_block_size)` | 调度元数据 | `index_attn.py:410` |
| `fp8_fp4_paged_mqa_logits` | `(q_paged, kv_cache, weights, klen.unsqueeze(1), block_tables, schedule_metadata, max_kv_len, indices=query_indices, use_ascend_kv_layout?)` | p_sum | `index_attn.py:434` |
| `fp8_fp4_paged_sparse_mqa_logits` | `(q_paged, kv_cache, weights, schedule_metadata, num_candidate_blocks, candidate_block_size)` | p_sum | `index_attn.py:447` |
| `fp8_einsum` | `(einsum_str "bhr,hdr->bhd", (ctx_fp8,ctx_sf), (wv_weight,wv_sf), wv_out, recipe=(1,1,gran))` | 就地写 wv | `attn.py:215` |
| `get_tma_aligned_size` | `(n, itemsize)` | int（TMA 对齐 stride） | `attn.py:208` |
| `get_num_sms` / `set_num_sms` | `()` / `(int)` | int / None | `index_attn.py:394`；`userbuffer.py:44,46,51` |
| `locality_domain.get_balanced_sm_locality_domains` | `()`（`getattr` 探测，可能不存在） | 无（初始化 SM locality，同步） | `userbuffer.py:218-220` |
| `set_pdl` / `use_deterministic_algorithms` | `(True)` | 未核实 | `worker/runtime_config.py:65,68` |

## 3. tile_kernels（22 符号）

| 符号 | 实参契约 | 返回契约 | 调用点 |
|---|---|---|---|
| `quant.batched_transpose_weight_sf` | `(sfs: list[Tensor], granularity: int=32, transpose_sf1s: list[bool], outs=[T\|None])` | list（packed `ue8m0_sf`），与 fp8_params 一一对应 | `hugging_face/parameters.py:63` |
| `quant.per_token_cast` | `(x 或 (x, sf), fmt, num_per_channels, x_block_size?, round_sf, use_tma_aligned_col_major_sf, use_packed_ue8m0)`；fmt∈{e4m3,e2m1} | `(fp8_tensor, sf)`；消费 `linear.py:150`→fp8 gemm、`attn.py:200`→einsum | `linear.py:150`；`mlp.py:61`；`attn.py:200`；`hc.py:13`(import) |
| `quant.swiglu_forward_and_per_token_cast` | `(gate_up_out, **swiglu_kwargs, psum_num_tokens_per_expert?, topk_weights?, clamp_value)` | fp8 或 bf16（随 `_get_swiglu_kwargs`） | `mlp.py:436,521` |
| `moe.moe_topk_gate` | `(gate_out, **gate_kwargs)`（同 `bf16_mega_gate`） | `(topk_idx, topk_weights)` | `mlp.py:400` |
| `config.is_ascend` | `()` | bool | `mhc_ops.py:22` |
| `mhc.expand_kernel.expand_to_mhc_fwd` | `(hidden.flatten(0,-2), out.flatten(0,-3))` | 就地写 out | `mhc_ops.py:27` |
| `mhc.head_compute_mix_kernel.mhc_head_compute_mix_fwd` | `(input_mix.view(-1,mhc_mult), mhc_scale, mhc_base, out.view(-1,mhc_mult), mhc_pre_eps)` | 就地写 | `mhc_ops.py:56` |
| `mhc.norm_fn_kernel.mhc_fn_normw_merge_fwd` | `(mhc_fn, mhc_norm_weight, merged_fn)` | 就地写 merged_fn | `mhc_ops.py:129` |
| `mhc.norm_fn_kernel.mhc_reduce_partials_and_rmsnorm_fwd` | `(out_mul_splits, sqrsum_splits, out_mul, sqrsum, out, rms_group_size, rms_eps, n_splits)` | 就地写 out | `mhc_ops.py:138` |
| `mhc.post_kernel.mhc_post_fwd` | `(x, residual, post_layer_mix, comb_res_mix)` | 返回 Tensor | `mhc_ops.py:37` |
| `mhc.pre_apply_mix_kernel.mhc_pre_apply_mix_fwd` | `(x.view(-1,mhc,h), mix.view(-1,mhc), out.view(-1,h))` | 就地写 out（bf16） | `mhc_ops.py:44` |
| `mhc.pre_split_mixes_kernel.mhc_pre_split_mixes_fwd` | `(input_mixes, mhc_scale, mhc_base, pre_layer_mix, post_layer_mix, comb_res_mix, mhc_post_mult_value, mhc_pre_eps)` | 就地写 3 输出 | `mhc_ops.py:78` |
| `mhc.sinkhorn_kernel.mhc_sinkhorn_fwd` | `(x_flat, out, repeat, eps)` | 就地写 out | `mhc_ops.py:98` |
| `engram.fused_weight` | `(weight_hidden.data, weight_embed.data)` | 融合权重 Tensor | `engram.py:134` |
| `engram.engram_gate_fwd` | `(hidden_states[T,hc_mult,n_embed], kv, weight_fused, eps, clamp_value, save_for_backward=False, image_token_mask, inplace=True)` | `gated, *_`（首项为 gated） | `engram.py:151` |
| `engram.engram_hash` | `(ngram_token_ids, ngram_multipliers, ngram_vocab_sizes, ngram_offsets, images_seq_mask\|None)` | hashes（供 `EngramBuffer.fetch`） | `models/deepseek.py:180` |
| `torch.engram.make_offsets` | `(ngram_vocab_sizes)` | offsets Tensor | `v4_modules/engram_metadata.py:116` |
| `transform.apply_rotary` | `(query, cos_sin_cache, key, positions=, interleaved=, conjugate=)`；**就地改 query/key** | 无（in-place，`rotary_embedding.py:94` 注） | `layers/rotary_embedding.py:99` |
| `set_token_alignment` | `(int)` | None | `mlp.py:252` |
| `set_num_sms` / `set_pdl` / `use_deterministic_algorithms` | `(int)` / `(True)` / `(True)` | 未核实 | `userbuffer.py:45,50`；`worker/runtime_config.py:66,69` |

**与 PRB-09 十必经入口的交集**：PRB-09 §9.2 #8 `tile_kernels.quant.per_token_cast`、#9 `tile_kernels.engram.{engram_hash,fused_weight,engram_gate_fwd}`、#10 `tile_kernels.transform.apply_rotary` 三者全部命中本节；另 §9.1 的 `tile_kernels.set_token_alignment`（`mlp.py:252`，MoE 必经）亦命中。PRB-09 #1–#7 为 `tilelang`（`tilelang_ops.*`，第六包，不在本五包范围）。

## 4. deep_select（1 符号 `interface.topk`，4 调用点）

| 项 | 契约（调用点反推） |
|---|---|
| 签名 | `topk(input, k, sorted, *, end=None, indices_type=torch.int32, sorted_index=?, output_idx=None, output_idx_offset=None, idx_oob_fill_value=?, return_value=True)` |
| 第 3 位置参 = `sorted` | `True`→`sampler.py:643`（logprobs 排序）；`False`→`sampler_utils.py:68,167`、`index_attn.py:361`（kw `sorted=False`） |
| 返回 | `return_value=True` ⇒ `(values, indices)` tuple；`output_idx` 给出且 `return_value=False` ⇒ 就地写 `output_idx`、返回值不用 |
| indices dtype | `indices_type=torch.int32`（全部 4 调用点） |
| `end` | 每行有效长度张量（`index_attn.py:365` `topk_lens[chunk]`） |
| `output_idx_offset` | index 偏移张量或 None（`index_attn.py:369` `ks[chunk]`） |
| `idx_oob_fill_value` | 越界填充值（`index_attn.py:370` `-1`） |
| `sorted_index` | True 时对 index 排序（`index_attn.py:367`） |
| 调用点 | `layers/sampler.py:643`；`layers/sampler_utils.py:68,167`；`models/v4_modules/index_attn.py:361` |
| tie-break / 排序方向 | **未核实**（无参数证据；仅知 `sorted` 布尔） |

## 5. deep_ep（10 类/函数；最小方法集）

| 类/函数 | 构造/签名 | 被调方法（最小集） | 调用点 |
|---|---|---|---|
| `EPBuffer` | `EPBuffer(group, num_max_tokens_per_rank, hidden, num_topk, use_fp8_dispatch, allow_hybrid_mode, allow_multiple_reduction, explicitly_destroy=True)`（`userbuffer.py:72-85`） | `.num_bytes`(属性)；`EPBuffer.get_buffer_size_hint(**kw)`；`.get_theoretical_num_sms(num_experts=, num_topk=)`；`.dispatch(...)`；`.combine(...)`；`.capture()`→EventHandle；`.destroy()` | `mlp.py:17,190,469,501,601`；`userbuffer.py:12,58,82,85,87,92,230` |
| `EventOverlap` | `EPBuffer.dispatch/combine` 的返回 | `.current_stream_wait()`：dispatch⇒4 元组 `(hidden, topk_idx, topk_weights, handle)`；combine⇒2 元组 `(hidden, topk_weights)` | `mlp.py:17,468,499,585,610` |
| `EPHandle` | `current_stream_wait()` 第 4 项 | 属性 `.psum_num_recv_tokens_per_expert` | `mlp.py:17,497,596` |
| `EventHandle` | `EPBuffer.capture()` 返回；作 `previous_event` | 未调方法（仅传递） | `mlp.py:17,467,498,601` |
| `EngramBuffer` | `EngramBuffer(group, num_gpu_bytes, num_rdma_storage_size, use_cpu_rdma_storage, num_allocated_qps, allow_hybrid_mode, explicitly_destroy, qp_depth, restrict_rd_atomic)`（`userbuffer.py:156-167`） | `EngramBuffer.get_storage_size_hint(...)→(gpu_bytes, rdma_size)`；`.get_theoretical_config(...)→(num_qps, qp_depth, restrict_rd_atomic)`；`.set_config(...)`；`.write(weights, sfs=)`；`.fetch(hashes, use_tma_aligned_col_major_sf=True)→list[hook]`；`.destroy()` | `engram.py:14,168,210,215`；`userbuffer.py:12,60,138,149,167,168,230` |
| `BucketBuffer` | `BucketBuffer(group, num_bytes, explicitly_destroy=True)`（`cp.py:17`） | `.num_bytes`(属性)；`.session()`→contextmanager[BucketSession]；`.all_gather(x)→handle`；`.destroy()` | `cp.py:6,17,24,29,49,54` |
| `BucketSession` | `BucketBuffer.session()` 产出 | `.allocate((size,*shape), dtype)→Tensor`（本 rank 连续分片） | `cp.py:6,20,27,39` |
| all_gather handle | `BucketBuffer.all_gather` 返回 | `.wait()→Tensor`（再 `.view(shape).flatten(0,1)`） | `cp.py:49,51` |
| `get_physical_domain_size` | `(group)` | 返回 tuple，`[1]` 为物理域 size | `parallel_utils/parallel_state.py:134` |
| `get_num_rdma_alignment` / `get_num_allocation_alignment` | `()` | int | `userbuffer.py:108,109` |

`EPBuffer.dispatch` kw（`mlp.py:469-489`）：`x, num_sms, topk_idx, topk_weights, cumulative_local_expert_recv_stats, num_experts, num_max_tokens_per_rank, expert_alignment, previous_event, async_with_compute_stream, allocate_on_comm_stream, do_handle_copy, do_cpu_sync, do_expand, use_tma_aligned_col_major_sf, defer_epilogue`。
`EPBuffer.combine` kw（`mlp.py:501-510`）：`x, handle, num_sms, bias, previous_event, async_with_compute_stream, allocate_on_comm_stream, defer_epilogue`。

## 6. 替身实现顺序建议（按调用频次/阻塞程度；引 PRB-09 §9.2 十必经入口）

1. **flash_mla 三符号 + FlashMLASchedMeta** — `attention_backend.py` 每层 attn 必经（prefill `:617`/decode `:660`/DFlash `:994`）；`flash_mla_with_kvcache` 是 decode 核心。阻塞全部 attention 层。
2. **deep_gemm 线性/grouped GEMM 族** — `bf16_gemm_nt`/`fp8_fp4_gemm_nt`（`linear.py:33,165`，每 dense 层）+ `m_grouped_*_contiguous`/`fp8_fp4_mega_moe`/`bf16_mega_moe`/`bf16_mega_gate`/`SymmBuffer`（`mlp.py`，每 MoE 层）；PRB-09 §9.1 `set_token_alignment`（`mlp.py:252`）MoE 必经。频次最高。
3. **deep_ep EPBuffer/EventOverlap/EPHandle/EventHandle** — `mlp.py:469,501,585,601,610` 每 MoE 层 EP dispatch/combine 必经；与 #2 同层耦合，需同期。
4. **tile_kernels.quant（per_token_cast / swiglu_forward_and_per_token_cast / moe_topk_gate）** — PRB-09 #8 必经（fp8 量化路径，`linear.py:150`、`mlp.py:61,400,436`、`attn.py:200`）；#2 的 fp8 分支依赖它。
5. **tile_kernels.mhc 8 内核 + deep_gemm.tf32_hc_prenorm_gemm / mega_mhc** — PRB-09 compress/mhc 路径（`mhc_ops.py`、`hc.py:270`），每 MHC 层必经。

其后：`deep_select.topk`（采样 `sampler.py:643` + index_attn `:361`，每步必经）；`tile_kernels.engram.{fused_weight,engram_gate_fwd,engram_hash}` + `deep_ep.EngramBuffer`（PRB-09 #9，engram 层 `[1,14]`）；`tile_kernels.transform.apply_rotary`（PRB-09 #10，模块级 import）。

## 7. 契约未定 / 需上游确认

- `deep_select.topk`：tie-break 规则、`sorted` 的升/降方向、`sorted_index` 默认值均无证据 ⇒ 未核实。
- `flash_mla_with_kvcache.block_table` / `cache_seqlens`：调用点恒传 `None` 且注「当前忽略」（`attention_backend.py:128-129`）⇒ 替身可忽略，但真实语义未核实。任务提及的 `is_causal`、`page_block_size` 未在任何调用点出现 ⇒ 未核实（疑为 CUDA 版 API 记忆）；`softmax_scale`（`sm_scale`）有证据。
- `FlashMLASchedMeta` 生产者：仅见 `defaultdict(FlashMLASchedMeta)`（`input_metadata.py:389`、`dflash.py:83`）与读取（`attn.py:663,999`），未见 flash_mla 侧填充函数 ⇒ 是否由库内部填充未核实。
- `deep_gemm.SymmBuffer`：构造 kw 从 `_SymBufferSpec`（`userbuffer.py:21-32`）反推、字段从消费点反推（`mlp.py:281,292,540,543-546`），完整构造签名与 `buffer.nbytes` 语义未核实。
- `deep_ep.EventOverlap.current_stream_wait()`：dispatch/combine 返回 tuple 形状不同（`mlp.py:585` 4 元 vs `:610` 2 元），确切类型未核实。
- `tile_kernels.mhc.*` 各 kernel 的精确 shape/dtype 由 `mhc_ops.py` 的 `view`/`empty` 反推，kernel 内部约定未核实。
- `deep_gemm.fp8_einsum` 的 einsum 字符串约定（`"bhr,hdr->bhd"`）与 `recipe` 语义未核实。
- `worker/runtime_config.py` 的 `set_pdl` / `use_deterministic_algorithms`：仅见调用，语义未核实。
- `deep_gemm.locality_domain.get_balanced_sm_locality_domains`：`getattr` 探测（`userbuffer.py:218`），存在性与签名未核实。
