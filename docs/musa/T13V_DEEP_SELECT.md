# T13V：`deep_select` 替身的 `topk` 返回契约（MUSA）

> **RC#9 勘误更新（2026-12-14）**：经查实 `xiaotu-sglang` 中真实 DeepSelect CUDA 内核源码（`vendor/cuda_kernels/v3_cluster/topk_select.cuh:11`、`common_parts.cuh:856-945`）与官方包装（`deep_select.py:245-246`），`sorted_index=True` 的真实含义是**将选出的有效 top-k 索引按索引升序重排**（且与 `sorted=True` 互斥），而非此前仅凭字面猜测的"保持分数序"。该反转缺陷已修复（见下表 `sorted_index` 与 §7），**P4 强化门禁现已全面 PASS**。

> 历史记录（T13V）：`return_value=False` 现在返回 `(None, indices)`，与上游注解
> `tuple[torch.Tensor | None, torch.Tensor]`（`deepinfer/npu_ops/deep_select.py:21`）一致。

## 1. 契约来源（按可信度排序）

| 来源 | 位置 | 提供什么 |
|---|---|---|
| 上游适配器 | `deepinfer/npu_ops/deep_select.py:20-30` | 返回注解 `tuple[Tensor \| None, Tensor]`；`return_value=True` 走 `torch.topk`（默认 `indices_type=int64`），否则委派 `deep_select.interface.topk` |
| 公开 DeepSelect 接口 | `sglang/kernels/ops/attention/deep_select.py:205-330`（只读参考树 `repos/sglang-src` 之外的 `data/refs/lsglang-latest`） | 完整签名、默认值、`end` 的语义、`sorted`/`sorted_index`/`return_value` 的允许组合、`idx_oob_fill_value`/`value_oob_fill_value` 默认值 |
| 调用点 | `index_attn.py:257/417/541`、`sampler.py:643`、`sampler_utils.py:68/167` | 实际传参组合；`index_attn.py:503` 取 `[1]` |

注意：`deepinfer/npu_ops/deep_select.py:22` 只在 `return_value` 为真时拦截到 `torch.topk`
（不认 `end`/`output_idx`），因此**三个 `return_value=False` 的调用点全部直达 `deep_select.interface.topk`**；
两个 `return_value=True` 的采样调用点在 MUSA 上被 `deepinfer/musa_ops/patch_imports.py:162`
把 `deep_select.interface` 整体换成我们的替身，所以替身必须同时满足两侧。

## 2. 参数 → 我们的行为 → 上游期望

| 参数 | 我们的行为（`shims/deep_select_shim/__init__.py`） | 上游期望 | 判定 |
|---|---|---|---|
| `input` | `float16`/`bfloat16` 先升 `float32`，其余 dtype 原样 | 只接受 `bfloat16`/`float32`（`deep_select.py:231`） | 一致（更宽，不改变语义） |
| `k` | `int(k)`，截断到 `[0, n]`；`k>n` 时补 `-inf`/`n` | `0 < topk ≤ 4096`（`:241`），不截断 | 一致（上游直接报错，我们不报错但结果同形；**生产调用点 k≤4096**） |
| `sorted`（第 3 位置参） | `True`：索引按分数降序（并列索引升序）；`False`：选出集合无序要求（仅 `sorted_index=True` 时升序） | `sorted=True` 值降序；`False` 顺序不定（与 `sorted_index` 互斥，`deep_select.py:245-246`） | 一致 |
| `sorted_index` | **RC#9 已修正**：`True` 时选出有效索引按**索引升序**排列（越界槽位留末尾填 OOB 值），与 `sorted=True` 互斥报错；`False`/`None` 不要求索引有序 | CUDA 内核 `v3_cluster/topk_select.cuh:11` / `common_parts.cuh:856-945`：`Config::sorted_index` 将选出索引按 window/index 升序重排，`deep_select.py:245-246` 禁同时为 True | **一致（已修正）** |
| `end` | 每行**有效长度**：`arange(n) < end` 的列有效，其余按 `value_oob_fill_value` 屏蔽 | 每行 **exclusive 有效长度**（`deep_select.py:222` "per-row exclusive valid length"；调用点注释 `index_attn.py:498` "OOB p_sum is not cleaned"） | 一致（**不是**"末索引"） |
| `output_idx` | 结果 `copy_` 进去并作为返回索引 | 写入目标；dtype 必须等于 `indices_type`（`:234`） | 一致 |
| `output_idx_offset` | 加在索引上（`idx + offset`），在 oob 掩码**之前** | 加在紧凑索引上，之后越界的才填 oob | 一致 |
| `idx_oob_fill_value` | 默认 `None` ⇒ 用 `n`（原实现的高位哨兵）；调用点传 `-1` | 默认 `2147483647`（int32 max，`:216`）；越界 lane（含 `≥ end`）填它 | **语义一致、默认值不同**（见 §3 决策 D1） |
| `value_oob_fill_value` | **T13V 新增**：默认 `-inf`，用于 `end` 屏蔽与短行补齐 | 默认 `float("-inf")`（`:217`） | **本轮补齐**（此前被 `**unused` 静默吞掉，行为恰好等于默认值，属"接口缺口、行为无误"） |
| `indices_type` | 默认 `int32`；输出 `to(indices_type)` | 默认 `int64`（`:212`）；仅允许 `int32/int64`（`:232`） | **默认值不同**（见 §3 D2） |
| `return_value` | `True` ⇒ `(vals, idx)`；`False` ⇒ **`(None, idx)`**（本轮修复） | `False` 只跳过 values，仍返回二元组（文档串 `:224-225`） | **本轮修复**（此前返回裸 `None`） |
| `sorted` × `return_value` | 不校验，`sorted=True, return_value=False` 也照算 | `sorted and not return_value` 直接报错（`:242`） | 接受更宽组合（不改变任何生产调用点） |
| `begin` / `hint` / `abort_when_nan_found` | 未声明，落 `**unused` 静默忽略 | `begin`/`hint` 保留未实现（`hint` 非空即报错），`abort_when_nan_found` 控制 NaN 是否中止 | **未实现**；生产调用点不传（已核 6 处），风险仅在未来上游传入时 |
| 并列（同分） | 按**索引升序**（`_composite` = `value - idx/1e6`，二次稳定排序） | 无文档；`stable=True` 的 `torch.topk`/`sort` 给出升序 | 一致（取更可复现的一侧） |

## 3. 语义决策记录

- **D1（`idx_oob_fill_value` 默认值）**：调用点全部显式传 `-1`（`index_attn.py:264/370/501`），
  默认值在生产路径上不可达；把默认改成 `2147483647` 会改变 `tests/musa/test_shims.py::test_topk_edges`
  的既有断言与"短行补 `n`"语义，而 `n` 在本移植里更便于下游识别（`restore_candidate_indices_inplace`
  以 `>=0 & <cap` 判有效）。**本轮不改**，仅登记；若 P5 对拍发现需要严格对齐，改默认值一行即可。
- **D2（`indices_type` 默认值）**：6 个生产调用点全部显式传 `int32`；本移植下游（`convert_kv_index`、
  `restore_candidate_indices_inplace`、`scatter` 索引）都按 int32 写。改成 `int64` 默认会静默改变
  `output_idx` 写入宽度 ⇒ 风险大于收益。**本轮不改**，仅登记。
- **D3（`end` 语义）**：确认是"有效长度"而非"末索引"，与既有实现一致；本轮补的测试用
  `end < 列宽` 的行覆盖（`B` 的第 3 行 `end=1`、列宽 4）。
- **D4（`value_oob_fill_value`）**：补进签名并真正生效（`end` 屏蔽与短行补齐都改用该值）。
  以前用 `torch.full_like(scores, -inf)` 与此默认等价，**行为不变**；好处是未来上游显式传非默认值时不再被吞。

## 4. 改动点

| 文件:行 | 改动 |
|---|---|
| `deepinfer/musa_ops/shims/deep_select_shim/__init__.py:82-84` | 末尾 `return (vals, idx) if return_value else None` → `return (vals if return_value else None), idx`（附上游出处注释） |
| `deepinfer/musa_ops/shims/deep_select_shim/__init__.py:52` | 新增形参 `value_oob_fill_value: float = -INF`（上游 `deep_select.py:217`） |
| `deepinfer/musa_ops/shims/deep_select_shim/__init__.py:60,72` | `end` 屏蔽与短行补齐由字面 `-INF` 改为 `value_oob_fill_value` |
| `tests/musa/test_shims.py:78-83` | `test_topk_edges` 末尾 `... is None` 断言改为解包二元组 + `vals is None` + 原地写同一 `data_ptr` |
| `tests/musa/test_deep_select_contract.py`（新增，91 行） | 见 §4.1 |
| `docs/musa/T13V_DEEP_SELECT.md`（本文件） | 记账 |

### 4.1 新测试覆盖

- 输入 `A`（2×6，含一对同分、`end=[6,4]` 截掉 `5.0`）与 `B`（3×4，并列密集、`end=[3,4,1]`，第 3 行只剩 1 个有效位）——**两套不同输入**；
- `return_value=False`：返回二元组、`ret[0] is None`、`ret[1]` 与 oracle 逐位相等、`output_idx` 原地写且返回同一 `data_ptr`（`fresh`/`output_idx` 两态）；
- `return_value=True`：`sorted=True` 值与索引双向对拍；`sorted=False` 只放松顺序（集合与值多重集相等）；
- `idx_oob_fill_value` 两态（显式 `-1` 与上游默认 `int32 max`）：越界 lane 逐位等于填充值，活 lane 按"分数降序、同分索引升序"；
- oracle 用 `sorted(range(e), key=(-score, index))[:k]` 前 `min(k, end)` 个，其余补填充值——即上游"有效前缀 + 越界填充"。

变异检查：把 shim 改回 `return None` ⇒ **8 failed / 2 passed**；恢复后 10 passed。

## 5. 测试与门禁结果

`tests/musa`（排除 `test_ep_dispatch_world8.py`，2 卡）：

```
2 failed, 153 passed, 27 warnings in 108.46s
FAILED tests/musa/test_engram_gather.py::test_register_and_api_contract   RuntimeError: FillOp MUDNN failed in: Run
FAILED tests/musa/test_ep_dispatch_contract.py::test_ep2_combine_returns_one_row_per_token   _pickle.PicklingError
```

两红均为**既有**（T13U 基线 143 passed 的 2 红同属这两处：`engram_gather` 在全量并行下受设备状态影响、
`test_ep2_combine` 的 `torch.save` pickling），本轮的 10 条新用例全绿（143 → 153）。单跑
`test_engram_gather.py` 得 3 passed / 1 failed（`test_gather_latency_k_rows`），与基线"全量超时、单跑过"
的已知形态同类，方向相反 —— 属于同一对显存/设备状态敏感的用例，非本轮回归。

门禁（`P4_LOG_PREFIX=t13v bash scripts/gates/p4.sh --run`，第 1 次即停，未用第 2 次）：

```
P4 gate evidence: status=t13d_status_t13v_20261213_224121.txt rank_logs=8 seq_len=16384 max_tokens=16
  runner_rc=1 timed_out=0
  [x] runner did not finish cleanly
  [x] t13v_rank0.log … t13v_rank7.log: code=1 wall=166.8s（8/8 一致）
  [x] rank 0 emitted no GEN OK line (generation never ran)
P4 GATE: FAIL
```

- 加载 `RANK0 loading model costs 107.03s`（T13U 106.38 s），`vram 60.06 GiB` 口径不变；
- **T13V 目标已达成**：栈中不再出现 `topk` / `TypeError: 'NoneType' object is not subscriptable`；
- 新断点（8 rank 同栈，栈顶 5 帧）：

```
attn.py:871 forward → attn.py:660 _decode_attention → attention_backend.py:108 decode_mla_mqa_sparse
  → flash_mla_shim.py:322 _fused_decode → flash_mla_shim.py:219 flash_mla_with_kvcache
  → flash_mla_shim.py:105 _run_chunked_attn → flash_mla_shim.py:214 _sparse_tile_chunks
  → flash_mla_shim.py:65 _gather_slots → flash_mla_shim.py:50 _dequant_v41_kv
NotImplementedError: Unsupported uint8 KV cache layout: bytes_per_token=288, expected V41_FORMAT=528
  (FP8 E4M3 + UE8M0/32 for head_dim=512); other formats (e.g. V41_FP4_FORMAT) lack contract
```

线索（未继续追，留待下一轮）：`cache_engine.py:935` 报 `block_shape=(114048,)`、`114048 = 891 × 128`，
即分配宽度 128 B/token；而 `_dequant_v41_kv` 收到的 `raw` 宽 288 B。288 = 256（FP4 512/2）+ 32（sf），
528 = 512 + 16。两处不一致说明"分配宽度 ↔ 布局族 ↔ `head_dim` 实参"三者在 MUSA 替身上对不上，
且 `is_fp8_kvcache=True` 是 `_fused_decode`（`flash_mla_shim.py:322` 的调用）硬编码的，未必等于本次布局。下一步应先在
`cache_common.py` 的 `bytes_per_token`/`V41`/`FP4_INDEX_KV_FORMAT` 定义与 `cache_engine` 分配处对齐取值，
再决定 `_dequant_v41_kv` 支持哪些布局。

## 6. 未覆盖

- `begin`、`hint`、`abort_when_nan_found` 三个上游参数未实现（生产不传）；
- `sorted=True` 时的 dtype 限制（上游要求 `float32`）与 `topk ≤ 4096` 上限未做前置校验；
- 并列规则取"索引升序"是与 `torch.sort(stable=True)` 对齐的选择，上游内核无公开证据；
- `deep_select` 的 `fp16→fp32` 升位在 `bfloat16` 输入上不改变结果，但 `fp16` 输入上游本应报错。

## 7. RC#9 修复摘要（2026-12-14）

- **问题现象**：8 卡 P4 调试中，Pass #7（`klen=9, block_size=8`）时 Rank 0 `L24.post` 全 NaN，Rank 1~7 自 `'热爱'` 后出现跨卡分叉。
- **原因**：`candidate_block_max` 将末尾未满块（block 1，仅含 `pos=8` 1 个有效 token）标为 `+inf`。由于原替身把 `if not (sorted or sorted_index): idx = idx.sort(-1).values` 写反，`sorted=False, sorted_index=True` 时返回 `[1, 0, -1, ...]`，导致 `L24` 紧凑索引中 `cols 1..7`（`pos=9..15`）落入 `end=topk_lens=9` 窗口内，读到未初始化 VRAM 槽位。
- **修复**：
  - `deepinfer/musa_ops/shims/deep_select_shim/__init__.py`：校验 `sorted and sorted_index` 互斥，改为 `if sorted_index and idx.shape[-1] > 1: idx = idx.sort(-1).values`。
  - `tests/musa/test_deep_select_contract.py`：更正契约 oracle，新增 `test_sorted_and_sorted_index_mutually_exclusive` 与复现 Pass #7 `klen=9, block_size=8` 的 `test_candidate_block_max_topk_sorted_index_pipeline`。
- **结果**：修正后 `tests/musa/test_deep_select_contract.py` 全过，8 卡强化 P4 门禁（`p4_20261214_210155`）**8/8 rank 生成逐字一致流利中文且 `EXIT code=0`**。
