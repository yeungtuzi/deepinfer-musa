# T13Q：`tilelang_ops/musa` 的 DFlash 输入算子族，与 layer 37 之后的门禁

## 1. 契约（逐项对源码核对，未凭记忆）

三个工厂的名字由 `musa/stubs.py`（T11c 的未实现清单）给出，语义以 CUDA 后端与上层接口文件为准。

| 名字 | CUDA 定义 | 接口 / 调用点 | 实参（形状 / dtype / 语义） | 返回值 |
|---|---|---|---|---|
| `dflash_input_store_tl(n_embed, hc_mult)` | `tilelang_ops/cuda/dflash.py:82-119` | `dflash.py:152`；触发点 `models/decoder_layer.py:95`（`_store_dflash_input`，由 `:145` 调用） | `x`：bf16 `[n, hc_mult, n_embed]`；`out`：bf16 `[n, n_embed]`，行 stride % 4 == 0 的**跨步视图**（`dflash_input[:, idx*D:(idx+1)*D]`） | 写 `out`：`hc_mult == 1` 时逐位拷贝 `x[:,0,:]`，否则 `sum(x, 1).float() / hc_mult` 后一次舍入到 bf16 |
| `copy_dflash_decode_input_tl(has_driver_inputs)` | `cuda/dflash_copy.py:13-82` | `dflash_copy.py:60`（实参顺序见 `:27-31`） | 27 个 1-D 张量，`[src, padding, dst] × 9`：`first_token_positions` i32、`last_valid_offset` i32、`golden_tokens` i32、`sample_positions` i32、`temperatures` f32、`top_ps` f32、`top_ks` i32、`seq_seeds` u64、`mtp_info_write_slots` i32 | 写 `dst`：`[:src_cnt] = src`，`[src_cnt:] = padding[:dst_cnt-src_cnt]`；`has_driver_inputs=False`（follower rank）只拷 `first_token_positions`，其余实参为 `None` |
| `get_fused_dflash_get_input_tl(swa_block_size, padded_kv_len, has_valid_token_mask, has_gate_force_random)` | `cuda/get_kv_index.py:69-138` | `get_kv_index.py:250`；运行期调用点 `input_metadata/dflash.py:71`（`build_dflash_input`，MTP/DFlash decode） | 入：`slot_mapping_swa[total_q]`、`positions[total_q]`、`ftp[real_cnt]`、`last_valid_offset[real_cnt]`（i32）；`kv_len`、`window_size`（int）。出：`newx_slot_mapping`/`positions`/`input_ids` i32 `[real_cnt, bs]`，`kv_index` i32 `[real_cnt*bs, padded_kv_len]`，可选 `valid_token_mask`/`gate_force_random` bool | 见下 |

`get_fused_dflash_get_input_tl` 的逐请求语义（`req`、草稿槽 `bx ∈ [0, bs)`）：

```
is_valid = ftp[req] >= 0 ;  idx = max(ftp[req], 0)
so = slot_mapping_swa[idx] - positions[idx] % swa_block_size ;  ap = positions[idx] + last_valid_offset[req]
newx[req, bx]     = -1 if not is_valid else (ap + 1 + bx) % swa_block_size + so
positions[req, bx] = 0 if not is_valid else ap + 1 + bx
input_ids         = 0（全部）
valid_token_mask[req, :] = is_valid ;  gate_force_random = False
kv_index[req*bs + bx, c] = -1  若 not is_valid 或 c >= kv_len 或 (ap - window_size + 1 + c) < 0
                         = (ap - window_size + 1 + c) % swa_block_size + so   否则
```

同一请求的 `bs` 行 `kv_index` 内容相同。模型配置实测（`config.json` → `text_config`）：
`num_hidden_layers=40`、`num_nextn_predict_layers=3`、`dspark_target_layer_ids=[37, 38, 39]`、
**`dspark_block_size=5`**、`sliding_window=128`、`hc_mult=4`，与 T13N 记录的"layer 37 首次触发"一致。

## 2. 实现

新增 `deepinfer/model_executor/layers/tilelang_ops/musa/dflash_ops.py`（111 行，纯 torch，向量化）：
三个工厂返回闭包，只做整体张量运算（`remainder`/`where`/`index_select`/`repeat_interleave`/`copy_`），
无逐请求 Python 循环；`rc==0`、`total_q==0`、`bs==0`、空 src 均直接返回。

同时从 `musa/stubs.py::_STUB_NAMES` 删除这三个名字（`stubs.py` 的机制保留：`fused_sample_tl`、
`gather_input_ids_zos_tl` 等仍抛 `KernelUnavailableError`）。`ops.py:21` 对同名符号做
`assert ... is not _obj` 冲突检查，同名同时存在于 `stubs.py` 与新模块会使整个后端导入失败。

平台约束的落地（AGENTS.md §2.15）：
- 全部整数运算在 i32/i64 上做，不用 `view(uint8)`、不依赖设备 `to(int32)` 的按值重解释；
- 广播只用 `[:, None] + [None, :]` 这类运算再 `copy_` 进目标，`bs>1` 的行复制用 `repeat_interleave`
  （`expand`+`reshape` 不可用）；
- `hc_mult == 1` 不走 float；`hc_mult > 1` 走 fp32 累加后一次舍入；
- 2-D 输入不再被静默按 hc 折叠：`assert x.dim() == 3 and x.shape[1] == hc_mult`。生产路径
  `residual.residual` 是 `[1, n, hc_mult, hidden]`（`v4_modules/hc_lazy.py:21`），wraper `.view(-1, hc_mult, D)`
  后为 3-D，所以该断言不影响生产（`hc_shifted` 默认 True，`config.py:295`）。

## 3. 测试

`tests/musa/test_dflash_musa.py`（149 行，13 例）每个算子对"纯 torch 显式参考"比较：
`input_store` 比 `sum(-2)/hc`（hc=1 逐位）；`copy` 逐张量逐元素相等（含 follower 只拷 ftp、
src=0、src=dst 三种边界）；`fused` 六个输出逐元素相等（含 padding 请求、`ap-window+1<0` 的 -1 列、
`col >= kv_len` 尾列 -1、两套几何 `swa=2048/win=128` 与 `swa=16/win=4`、`rc=0`），两套随机种子。
跨步写入用"只改窗口、邻域位不变"断言。**变异检查**：故意改坏 `input_store`（漏除 hc）与 `fused`
（kv 尾填 -1）后对应用例均失败，证明测试非空转。

结果：`pytest -q tests/musa/test_dflash_musa.py` → **13 passed**；与 `test_tilelang_ops_musa.py`
合跑 **27 passed**；`test_tilelang_ops_musa.py + test_mqa_logits_cpu.py + test_shims.py` → **35 passed**。

过期测试：`tests/musa/test_mqa_logits_cpu.py::test_paged_sparse_with_invalid_blocks` 原先把 `cand=-1`
当 slot 0。T13N 的实现（`musa_ops/kernels/mqa_logits_musa.py:157-168`）在查表前就按 `bid >= 0` 过滤，
故改写为断言"负块 id 被排除"：被排除的列是 `-inf` 填充（`< -1e29`），且排除列绝不出现有限值；
有效列 `cos=0.999999, max_err/ulp=0.424`，`8 passed`（连跑 3 次一致）。docstring 写明契约来源。

调试中确认的两条本构建行为（供后续参考）：numpy 1.23 上对 2-D 数组做布尔索引再交给本机 torch
不可靠；`_cmp` 的 `ulp` 在展平后才套 mask，任何非行主序的配对都会变 NaN。

## 4. 门禁结果

`bash scripts/t13d_gate.sh`（`T13_LOG_PREFIX=t13q`，1 次调用）：
加载完成 `+120 s`，`profile_run` **不再在 layer 37 抛 `KernelUnavailableError`**——8 个 rank 日志中该异常
计数为 0，T13N 的 dflash 阻断点已消除。存活 `wall=164.8 s`（8/8 rank 一致）。

新阻断点在 **sampler 阶段**（`profile_run` 之后，非本轮范围）：

| 帧 | 位置 |
|---|---|
| 1 | `worker/base.py:225 profile_num_available_blocks` |
| 2 | `worker/model_runner.py:511 profile_run` |
| 3 | `worker/model_runner.py:294 execute_model_profile_run` |
| 4 | `worker/model_runner.py:348 execute_sample` |
| 5 | `worker/model_runner.py:244 prepare_sampler_inputs` |

`RuntimeError: PyTorch is not linked with support for cuda devices`。该函数是编译扩展
`deepinfer._C.engine.prepare_sampler_inputs`（`csrc/engine/pybind_output.cpp:133`，
`csrc/engine/prepare_sample.cpp:40`），内部 `pinned(torch::kInt32)` 等即
`TensorOptions(dtype).pinned_memory(true)`（`csrc/engine/input_metadata/prepare_tensor_input_base.cpp:8`），
本构建里 pin 分配器走 CUDA 路径并直接报错。

**阶段 2（`max_tokens=16`、`temperature=0`、prompt「请用一句话介绍我自己」）未执行**：门禁未走完全程，
无 `OUTPUT=`、`first_token_latency`、`decode_ms_per_token` 可记。门禁第 2 次额度未使用（下一轮任务已明确，
无需重跑同一失败）。

## 5. 本轮范围外但已确认

`load_kv_index_tl`（`get_kv_index.py:36/75/110` 调用）仍是 stub。本轮复现的 `profile_run` 未走到它；
process 采样前会先撞 `prepare_sampler_inputs`，故未列入本轮实现。
