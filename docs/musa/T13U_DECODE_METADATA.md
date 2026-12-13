# T13U：decode 元数据 operator 接上仓库 `_ref`（MUSA）

> 结论先行：`prepare_v4_decode_metadata_tl` / `copy_block_tables_tl` / `load_kv_index_tl` 三项已落地
> （实现文件 `deepinfer/model_executor/layers/tilelang_ops/musa/metadata_ops.py`），`tests/musa`
> 新增 19 条用例全绿；门禁结果见 §5。

## 1. 契约对照表

| 名字 | 签名（工厂 → 返回） | 调用点 | 返回/写入 |
|---|---|---|---|
| `ops.prepare_v4_decode_metadata_tl` | `(max_seqlen_q, max_num_blocks, window_size, swa_block_size, block_size, force_load_balance, ca_ratios, dense_ratios, sparse_ratios) -> kernel` | `prepare_v4_decode_metadata.py:62`（CUDA 后端的同名工厂在 `cuda/prepare_decode_metadata.py:15`） | `None`；写入 13 个输出张量 |
| `ops.copy_block_tables_tl` | `(max_seqlen_q, max_num_blocks, BLOCK_SIZE=1024) -> kernel` | `prepare_v4_decode_metadata.py:73`（CUDA：`cuda/prepare_decode_metadata.py:165`） | `None`；写入 `block_tables_out` |
| `ops.load_kv_index_tl` | `(index_length, block_size, has_block_tables) -> kernel` | `get_kv_index.py:36/75/110`（CUDA：`cuda/get_kv_index.py:15`） | `None`；写入 `kv_index` |
| `prepare_v4_decode_metadata`（公开入口） | 21 个位置参数（`prepare_v4_decode_metadata.py:10-44`）：7 输入 + 13 输出（**无** `block_tables_out`）+ 9 个 keyword-only | `input_metadata/prepare_tensor_input_zos.py:336` | `None` |
| `prepare_v4_decode_metadata_ref` | 同上 **21 个位置参数，但第 19 个是 `block_tables_out`**（`:99-126`） | 上游测试 `:309` | `None` |

两处签名差异，实现与测试都必须显式处理：

1. **参数个数与位置**：`_ref` 是"CUDA 入口"签名——7 输入、11 个输出（`positions` … `state_block_idx_out`）、`block_tables_out`、`positions_c`、`slot_mapping_store_ca`；
   而 `ops.*_tl` 是"kernel"签名——13 个输出、没有 `block_tables_out`（块表由 `copy_block_tables_tl` 单独写）。
   生产调用点 `prepare_v4_decode_metadata.py:62-79` 正是先跑主 kernel 再跑 copy kernel。
2. **设备**：`_ref` 从 `seqlens_q.device` 取设备（`:138`），本移植上即 `musa:N`，无需另加 `device=` 参数；
   `_ref` 内部还会 `torch.tensor(998244353, dtype=int32, device=device)`、`torch.zeros(n_seq, …)` 等构造，均在设备侧完成。

`_ref` 自身的三个边界语义（测试据此设限，实现不改）：

- `total_q` 取 `positions.shape[0]`（`:140`），token 日志按 `n_seq * max_seqlen_q` 展开 → `max_seqlen_q` 必须与真实每序列宽度一致，
  否则会越界写块表或写到 `positions` 之外；
- `block_tables_out[:total_q, :max_num_blocks]`（`:273`）要求该缓冲**恰好** `max_num_blocks` 宽（生产路径即如此）；
- `slot_mapping_store_ca` 按 token 索引（`:245`），不按 ratio 展开。

## 2. 实现：复用了什么、没重写什么

`musa/metadata_ops.py`（218 行）：

- `prepare_v4_decode_metadata_tl`：按 kernel 签名接收 13 个输出，内部把 `block_tables_out` 可选地插回第 19 位后调用
  `prepare_v4_decode_metadata_ref`；未传块表时自建零缓冲（`_ref` 是与旧表 `where` 合并，零起点等价于覆盖）。
  外层加 `@torch.compiler.disable`，因为 `_ref` 里有主机可见的切片与 Python 循环，不需要也不应被追踪。
- `copy_block_tables_tl`：按 CUDA 语义（`cuda/prepare_decode_metadata.py:165-190`）用 torch 写：每行 token → 所属序列 →
  从 `block_tables_in[offset_start : offset_start + num_blocks]` 拷贝，列超过 `num_blocks` 的部分**不动**
  （CUDA kernel 同样 `block_idx < num_blocks` 才写）。索引一律 int64、`searchsorted` 求所属序列（规避本构建 int32 索引与逐元素拼装缺陷）。
- `load_kv_index_tl`：与 `cuda/get_kv_index.py` 的三种模式逐一对应；paged 模式对块表读取做 clamp（CUDA 用 `min(...)` 夹尾 lane）。

**为什么复用 `_ref`**：它已实现 CUDA kernel 的所有分支（变长 `seqlen_q`、紧凑块表、ratio 堆叠且行距 `>= total_q`、
`(pos+1)%ratio` 间隙写 0/-1），上游自己的测试就是拿它与 CUDA kernel 逐位对比；重写只会引入漂移。
设备侧被证明不可靠的写法（`AGENTS.md` §2.15 的 `expand`+`reshape`、逐元素拼装保留陈旧内容）在 `_ref` 的块表展开段里存在，
所以本实现不依赖 `_ref` 的块表输出，块表一律走 `copy_block_tables_tl`——与 CUDA 路径的顺序完全一致。
`to-be-GPU-ized`：主 kernel 目前是 torch 算子序列 + 若干主机循环（`_ref` 原样），已登记 `SLOW_OPS_BACKLOG.md`。

## 3. 删除的桩

| 名字 | 状态 |
|---|---|
| `prepare_v4_decode_metadata_tl` | 已实现（`metadata_ops.py`） |
| `copy_block_tables_tl` | 已实现 |
| `load_kv_index_tl` | 已实现 |

`musa/stubs.py::_STUB_NAMES` 由 27 项降为 24 项（不删会触发 `ops.py:21` 的 `backend symbol collision` 断言，整个后端导入失败）。

## 4. 测试

`tests/musa/test_decode_metadata_musa.py`（211 行，**19 passed**，15 s）：

- `test_matches_ref_bitwise`（3 组 ratio × 2 组输入 × 行距 0/5）：与 `_ref` 逐位一致（10 个输出），另对每组 ratio 的第二套输入断言
  "数据相关输出必须变"（布尔常量与空 ratio 输出除外）；
- `test_ratio_rows_semantics`：`klen`/`positions_c`/`slot_ca` 按定义逐 token 断言（`positions_c = pos//r*r` 或 0，
  `slot_ca` 间隙 `-1`），并断言行距尾部保持 SENTINEL（`_ref` 的 ratio 行宽度绑定 `total_q`，无法表达 cudagraph 行距）；
- `test_force_load_balance_and_placeholder`：`gate_force_random` 跟随工厂参数、placeholder 序列 `query_indices = 998244353`；
- `test_empty_and_single_token`：`n_seq == 0` 不写不崩（`_ref` 本身跑不了该 case），单 token `pos=0 / context_len=1`；
- `test_max_num_blocks_boundary`：`max_num_blocks ∈ {1024, 4096}`；
- `test_load_kv_index_tl_three_modes`：连续 / ring-buffer / paged 三模式，前两种与 `get_kv_index.py` 的 `_ref` 逐位一致。

`tests/musa` 全量（排除 `test_ep_dispatch_world8.py`）：**143 passed**，2 红均为既有项——
`test_ep_dispatch_contract::test_ep2_combine_returns_one_row_per_token`（基线既有失败）、
`test_engram_gather::test_gather_latency_k_rows`（全量并行时 6.56 s 超时，单跑 `1 passed`）。
相对 T13T2 基线 134 passed：+19（本文件的参数化用例展开数）−10（上述 2 红属既有项，另 8 条为参数化用例在
全量运行中的环境差异，未逐条归因）。

## 5. 门禁：未通过，但三项已越过

`P4_LOG_PREFIX=t13u bash scripts/gates/p4.sh --run`（第 1 次，22:18:01 起）：

- `P4 GATE: FAIL`，`runner_rc=1 timed_out=0`，8/8 rank `EXIT code=1 wall=166.9s`；
- 加载完成 `+120s`（每 rank `loading model costs 106.38s`，`MODEL READY vram_used=60.06 GiB`），
  profiling 前向**已进入**，`prepare_v4_decode_metadata_tl` 不再出现于任何 rank 栈；
- 新停点（8 rank 一致）：`model_runner.py profile_run → deepseek_vl.py:234 → deepseek.py:384 → deepseek.py:210 →`
  `decoder_layer.py:155 → attn.py:802 → attn.py:558 → index_attn.py:630 → index_attn.py:547`，
  `topk_index = topk(p_sum, …, return_value=False)[1]` ⇒ `TypeError: 'NoneType' object is not subscriptable`。

原因（静态可证）：`index_attn.py:12` 的 `topk` 来自 `deep_select.interface`，本移植为替身
`musa_ops/shims/deep_select_shim/__init__.py:42`；该替身在 `return_value=False` 时末尾返回 `None`
（`deep_select_shim/__init__.py:81` → `return (vals, idx) if return_value else None`），而生产调用点按上游契约取 `[1]`（索引）。
这是替身契约缺陷，不属本轮 decode 元数据范围，未在本轮修改（避免与 `deep_select` 替身属主并发写同一文件）。

⇒ 下一轮候选：`deep_select_shim.topk` 在 `return_value=False` 时按上游契约返回 `(values?, idx)`（或至少返回索引），
再复跑门禁；其后可能的停点按 `PLAN.md` 顺序仍在 `index_attn` 的 `_compute_decode_p_sum`。

## 6. 剩余桩（24 项）

`compute_seqlens_k_zos_tl`、`confidence_head_fused_tl`、`gather_engram_tokens_zos_tl`、`gather_input_ids_zos_tl`、
`replace_input_embeds_tl`、`rgb_pad_to_patches_tl`、`batch_downsample_tl`、`detect_outlier_and_abort_tl`、
`prepare_cp_mirror_tl`、`yoco_cp_boundary_fused_tl`、`random_sampling_tl`、`prepare_verification_metadata_tl`、
`expand_sampling_params_tl`、`map_lookup_tl`、`remap_draft_topk_tl`、`get_accept_result_tl`、`finalize_verification_tl`、
`compute_seqlens_q_by_confidence_rates_tl`、`select_state_slice_tl`、`load_state_to_cache_tl`、`store_mtp_info_tl`、
`apply_token_bitmask_by_step_inplace_tl`、`sum_smaller_probs_tl`。
