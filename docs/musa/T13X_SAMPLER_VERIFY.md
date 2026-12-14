# T13X：sampler verification 族接上 `_ref`（MUSA）与门禁推进

> **门禁未通过（阶段：生成阶段 `llm.generate()` → `sampler._verification` → `sampler_utils.process_sampling`）**。
> 两次 run 各推进一个断点：run 1 越过 `prepare_verification_metadata_tl`，停在 `expand_sampling_params_tl`；
> 补上后 run 2 越过它，停在重映射族（见 §5）。P4 首段文本尚未产出。

---

## 1. 契约表（名字 → 签名 → 返回）

| 名字 | 签名（编译期实参） | kernel 调用形 | 返回 | 出处 |
|---|---|---|---|---|
| `prepare_verification_metadata_ref` | `(ftp, seqlen_q, total_q: int)` | — | `(row_to_req int32[total_q], local_step int32[total_q], is_verify bool[total_q])`，**分配新张量** | `tilelang_ops/sampler.py:13-26` |
| `prepare_verification_metadata` | `(ftp int32[req], seqlen_q int32[req], total_q: int, num_steps: int)` | `ops.prepare_verification_metadata_tl(num_steps)(ftp, seqlen_q, row_to_req, local_step, is_verify)` | 三元组，三者由调用方 `torch.empty` 预分配 | `sampler.py:28-53` |
| `prepare_verification_metadata_tl`（CUDA） | `(num_steps: int)`（`del num_steps`） | 5 个位置实参 = 2 入 3 出，**原地写**，返回 `None` | 闭包 | `cuda/sampler.py:16,23-43` |
| `finalize_verification_ref` | 11 个必需实参 + `accept_probs/confidence_pool/mtp_info_read_rows/stop_token_ids` 四联（须同现或同缺） | — | `FinalizedVerification`（15 字段，`data class`，全部为新分配张量；`batch_confidence_error` 为 **0 维**） | `sampler.py:321-400`、dataclass `sampler.py:300-317` |
| `finalize_verification` | 上述 15 个 + `num_steps` 由 `speculative_inputs.nextn_tokens` 提供（`layers/sampler.py:522-538`） | `ops.finalize_verification_tl(has_ssp, has_conf, num_steps, num_stop)(30 个位置缓冲)`，**原地写**，返回 `None` | 重新包装的 `FinalizedVerification`；`batch_confidence_error[0]` 降成 0 维 | `sampler.py:403-581` |
| `finalize_verification_tl`（CUDA） | `(has_sum_smaller_probs, has_confidence, num_steps, num_stop_tokens)` | 15 入（`:308-322`，`ftp/seqlen_q/sevlen` 之后是 `accept_probs/confidence_pool/mtp_info_read_rows/stop_token_ids`）→ 15 出（`:323-338`） | 闭包；`emitted_stop_token` 仅在 `has_confidence` 时写 | `cuda/sampler.py:288-349` |
| `expand_sampling_params_ref` | `(params: SamplingKernelInputs, row_to_req, local_step)` | — | 新 `SamplingKernelInputs` | `sampler.py:63-66` |
| `expand_sampling_params` | 同上 | `ops.expand_sampling_params_tl()(5 入 + 7 入 + 5 出)` | 新 `SamplingKernelInputs` | `sampler.py:69-105` |
| `expand_sampling_params_tl`（CUDA） | `()` | `temperatures, top_ps, top_ks, sample_positions, seq_seeds, row_to_req, local_step` → `*_q ×5`；`sample_positions_q = sample_positions[req] + local_step * DRAFT_POS_HASH_MUL` | 闭包 | `cuda/sampler.py:49-84`、`common.py:52` |

调用点实参：

- `layers/sampler.py:433`：`prepare_verification_metadata(ftp=decode_inputs.mtp_first_token_positions, seqlen_q=decode_inputs.mtp_seqlens_q, total_q=logits.shape[0], num_steps=self.max_MTP_value)`。
- `layers/sampler.py:522-538` → `sampler.py:502-513`：缺省载荷用**活缓冲**占位（`ssp_in = dummy_q = token_logprobs`、`topk_n = 0` 时用 `new_empty((q, 0))`、`confidence_in = dummy_q`），所以 MUSA 实现必须按 `has_*` 标志和**宽度**区分"载荷缺席"，不能只看是否传了张量。
- `sampler_utils.py:163`：`expand_sampling_params(sampling_inputs, row_to_req, local_step)`。

`_ref` 与 CUDA kernel 的差异（均经公共入口不可达，公共入口是唯一的调用路径）：

1. `emitted_stop_token`：ref 用 `(effective_accept | is_final) & stop_hits` 求和（`sampler.py:373-377`），kernel 只看 final 行的 `ftp[req] + 0..num_steps`（`cuda/sampler.py:379-387`）。活跃请求恰有一个 `is_final` 行（`sampler.py:247`），两式等价。
2. `num_generated_tokens`：kernel 丢弃 `step >= num_steps` 的被接受行（`cuda/sampler.py:366-367`），ref 把 step 夹到 `num_steps-1`（`sampler.py:352-357`）。`seqlen_q <= num_steps + 1`（`layers/sampler.py:433` 传 `max_MTP_value`），故 `step <= num_steps`，两式等价。
3. 张量身份与形状：kernel 原地写调用方缓冲、`batch_confidence_error` 是 `[1]`；ref 全部分配新张量、标量是 0 维 → 实现里逐字段 `copy_` 并写 `[0]`。

## 2. 实现（`tilelang_ops/musa/sampler_ops.py`，新增 `to_be-GPU-ized` 无；纯 torch 图内执行）

- `prepare_verification_metadata_tl(num_steps)` → 闭包 `(ftp, seqlen_q, row_to_req, local_step, is_verify)`：调 `_ref` 后三缓冲 `copy_`。
- `finalize_verification_tl(has_ssp, has_conf, num_steps, num_stop)` → 闭包 `(*30 缓冲)`：按 `has_ssp`/`has_conf`/`topk_n > 0` 把占位缓冲还原成 `None`，调 `_ref`，逐输出 `copy_`。
- `expand_sampling_params_tl()` → 闭包 `(5 入 + 7 入 + 5 出)`：`index_select` + `DRAFT_POS_HASH_MUL`，`seq_seeds` 走 `int64` 视图（设备无 uint64 gather）。
- 闭包对象挂 `input_names` / `output_names`（与 `cuda/sampler.py` 形参名一致），测试据此按名组包，避免位置错配。
- 从 `musa/stubs.py::_STUB_NAMES` 删除：`prepare_verification_metadata_tl`、`finalize_verification_tl`、`expand_sampling_params_tl`（24 → 21）。

## 3. 本构建新发现的张量缺陷（`AGENTS.md` §2.15 追加项）

| 症状 | 最小复现 | 处置 |
|---|---|---|
| `copy_` 在"行尾冗余不是行宽整数倍"的**跨步视图**上误判广播 | `flat.view(q,3)[:, :2].copy_(zeros(q,2))` ⇒ `expanded size (2) must match (3)`；`view(q,8)[:, :4]` 正常 | 输出一律经 `reshape(-1)` 转扁平后再 `copy_`（`_write`） |
| `numel()` 对宽视图返回**首维** | `t.view(q, k).numel()` 返回 `q` | 尺寸校验改用扁平视图长度 |
| 无 uint64 算子 | `seeds[idx]` ⇒ `IndexMusa not implemented for 'UInt64'`；`g == r`（uint64）⇒ `BinaryCall MUDNN failed in: Run EqualTensor` | 一律 `view(torch.int64)` 后再 gather / 比较 |
| 零宽视图宽度不可信 | `empty(q, 0)` 与 `empty(q,4)[:, :0]` 的 `shape[-1]` 均为 0，但 `numel()`/视图元数据不可靠 | top-k 开关用 `numel()` 判空（`topk_on`） |

## 4. 测试（`tests/musa/test_sampler_ops_musa.py`，已有 23 例全过）

| 组 | 覆盖 |
|---|---|
| `test_prepare_verification_metadata`（6 例） | 请求长度 `[1,2)`（全 fresh，`num_steps=1`）、`[1,7)`（`num_steps=5`，跨过 `num_steps`）、`[3,6)`；两个种子；整型/布尔**逐位**相等，dtype 相等；非退化输入必须改变输出 |
| `test_finalize_verification`（12 例） | `mode ∈ {accept, reject, alternate}`（is_verify 全 True / 混合）× `flags ∈ {(0,0,0), (1,1,4)}`（无/有 sum_smaller_probs+confidence+top-k）× 两种子；整型逐位、浮点 `atol=1e-6`、缺席载荷必须保持哨兵值 |
| `test_confidence_error_matches_ref`（1 例） | `batch_confidence_error` 对 `compute_confidence_error_ref`，`atol=1e-5` |
| `test_expand_sampling_params`（4 例） | `req_cnt ∈ {64, 256}` × 两种子，五个字段逐位；`sample_positions` 含 `local_step * DRAFT_POS_HASH_MUL` |

全量 `tests/musa`（排除 `test_ep_dispatch_world8.py`）：**176 passed, 2 failed**（`test_ep_dispatch_contract::test_ep1_do_expand_row_count[True-24]`、`::test_ep2_combine_returns_one_row_per_token`，均为 T13V/T13W 既有失败）。

## 5. 门禁（`P4_LOG_PREFIX=t13x bash scripts/gates/p4.sh --run`）

| run | 触发 | 8/8 rank 结果 | 新断点（栈顶 5 帧） |
|---|---|---|---|
| 1（提交 `e148ee1`） | `p4.sh --run` | 全 `MODEL READY stage=1`（`llm_init=161.21–161.48 s`、`vram_used=60.06 GiB`），`EXIT code=1 wall=171.1 s` | `sampler.py:449 _verification` → `sampler_utils.py:163 process_sampling` → `tilelang_ops/sampler.py:95 expand_sampling_params` → `stubs.py:11 _raise` ⇒ `KernelUnavailableError: ... 'expand_sampling_params_tl'` |
| 2（提交 `cc9184c`） | `p4.sh --run` | 全 `MODEL READY stage=1`（`llm_init=162.88 s`、`vram_used=60.06 GiB`），`EXIT code=1 wall=173.1 s`，`P4 GATE: FAIL` | `sampler.py:225 forward` → `sampler.py:449 _verification` → `sampler_utils.py:173 process_sampling` → `tilelang_ops/sampler.py:193 remap_draft_topk` → `stubs.py:11 _raise` ⇒ `KernelUnavailableError: ... 'remap_draft_topk_tl'` |

清理：宿主 `~/core_*.mudmp` = 0；容器内无 `spawn_main`/`resource_tracker`/`t13_ep8_entry` 残留；
`scripts/t13d_memcheck.py` ⇒ `cards=8 max_used_gib=0.59 over_1gib=0`。

## 6. 提交

- `e148ee1`：prepare/finalize 两个 kernel + stubs 删名 + 19 例测试。
- `cc9184c`：`expand_sampling_params_tl` + stubs 删名 + 4 例测试。
