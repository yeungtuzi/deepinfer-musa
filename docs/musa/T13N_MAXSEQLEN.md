# T13N：`*_mqa_logits` `max_seqlen_k` 契约、`flash_mla_shim` 内存有界与 EP8 门禁推进报告

## 1. `max_seqlen_k` / `max_context_len` 契约与内存有界实现

1. **真因与宽度契约**：
   - `index_attn.py:129,340` 传 `max_seqlen_k=self.max_kv_len`（`runtime_max_model_len // kv_compress_ratio`），`compress_ratios[20]=1` 且模型 `candidate_topk_blocks * candidate_block_size = 2048 * 8 = 16384`，故 `max_model_len >= 16384` 时恒满足 `candidate_block_max` 断言。
   - `deepinfer/musa_ops/kernels/mqa_logits_musa.py` 与 `deepinfer/musa_ops/shims/deep_gemm_shim.py` 已实现：
     - 当 `max_seqlen_k > 0`（及 paged 变体 `max_context_len > 0`）时返回 `[T, max_seqlen_k]` / `[T, max_context_len]` `bf16`；若 `< klen_max` 则明确抛出 `ValueError`。
     - 有效列 `[0, ke[t]-ks[t])` 写真实 logits，无效尾列与掩码列统一用 `float("-inf")` 填充（已实测 `bf16 -inf` 通过 `candidate_block_max_tl` 与 `deep_select_shim.topk` 均无 NaN 且绝不入选）。
     - 按 `_Q_TILE=512`、`_K_TILE=4096` 分块原位写入唯一 `bf16` 输出张量（单块索引显存 `<= 8 MiB`）。
2. **真实模型 packed `int32` scale 兼容（`t13n1` 根因修复）**：
   - `FP4_INDEX_KV_FORMAT`（`cache_common.py:244-248`）将 `D=128` 的 4 个 `ue8m0` scale 打包成 1 个 `int32` 并去掉尾维（`q_sf: int32[T, H]`，`k_sf: int32[K]`）。
   - 修复 `_infer_dim` 与 `_dequant_2d` 按总字节数 `(numel * element_size) // rows` 计算每行字节跨度，避免 `D` 被误推为 `32` 导致 MTGPU `llc` 崩溃与越界 IMA。

## 2. `flash_mla_shim.py` 内存有界分块

- 基于 worker 原版向量化 `torch.bmm` 路径重构：`_KV_CHUNK = 128`，`_MAX_TILE_WORKSET_BYTES = 128 MiB`，通过 `_pick_q_tile` 动态计算 query tile 大小（模型 `H_q=64, H_kv=1, D=512, d_v=512` 下约 117 行/tile），并在 `v_blk` 与 `k_blk` 同源且 `d_v == D` 时复用 `k_g`，消除整批 `fp32 acc` 与 `kv` 展开导致的 8.00 GiB OOM。

## 3. 单元测试与显存实测

- `pytest -sv tests/musa/test_mqa_logits_maxseqlen.py tests/musa/test_mqa_logits_musa.py tests/musa/test_flash_mla_shim.py`：**14 passed in 21.14s**（0 failed）：
  - `test_width_and_invalid_raises`：覆盖 `max_seqlen_k` / `max_context_len` 宽度、逐元素一致、`-inf` 填充与 `< klen` `ValueError`。
  - `test_padding_excluded_from_topk`：反证构造全负有效 logits，证实填充列不参与 `topk` 与 `candidate_block_max_tl`。
  - `test_packed_int32_sf_h32`：`T=512, H=32, D=128, int32[T, H]` 与 `uint8[T, H, 4]` 输出 `torch.equal` 全等。
  - `test_large_peak_memory`：`T=8192, H=8, D=128, max_seqlen_k=16384` ragged 分块实测 `peak_delta = 284.0 MiB`（`<= 1.5 GiB`）。
- `flash_mla_sparse_fwd`（`H_q=64, H_kv=1, D=512, d_v=512, topk=512`）实测：
  - `total_q=4096`：`extra_workset = 148.0 MiB`（`dt=7.53s` 含首次编译）。
  - `total_q=16384`：`extra_workset = 148.0 MiB`（`dt=0.31s`，`<= 256 MiB`）。

## 4. 入口配置与门禁运行记录

- `scripts/t13_ep8_entry.py`：`T13_SEQ_LEN` 默认 `16384`，`DEEPINFER_INDEX_ATTN_MEMORY_LIMIT` 默认 `16 MiB`（`compute_chunk_size=512`、`p_sum=16 MiB`）。
- **门禁 1（`t13n1`）**：加载完成（`106.21s`）进入 profiling 前向，因 `int32` packed scale 被误推 `D=32` 在 `_mqa_score_dense_shared_k` 触发 MTGPU `llc` 崩溃（`wall=128.4s`）。
- **门禁 2（`t13n2`）**：
  - 权重加载完成 `+121s`（`GPU Occupied 78.379/79.912 GiB`、`GPU Allocated 48.268/59.007 GiB`）。
  - profiling 前向平稳走完第 0–36 层（含全部 20 层 prefill、`index_attn`、`mqa_logits`、`flash_mla_sparse_fwd`、MoE、engram），无 OOM、无 IMA、无 index 断言失败。
  - 在 layer 37（`dflash_target_layer_ids=[37, 38, 39]` 首个捕获层，早于 `self_attn`）命中未在 `tilelang_ops/musa` 实现的算子而停止：
    - 阶段：`profile_run`（layer 37 `dflash_input_store`）
    - 存活时长：`wall=165.5s`（8/8 rank 一致退出）
    - 峰值：`GPU Occupied 78.379/79.912 GiB`、`VmPeak=91418272464 kB`（`87.18 GiB`）、`VmHWM=101568336 kB`（`96.86 GiB`）
    - 异常：`deepinfer.model_executor.layers.tilelang_ops.ops.KernelUnavailableError: tilelang_ops backend 'musa' has not implemented 'dflash_input_store_tl'`
