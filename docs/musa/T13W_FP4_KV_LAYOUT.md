# T13W：`flash_mla` 支持 FP4 288 B/token KV Cache 布局与门禁推进（MUSA）

> **门禁未通过（阶段：生成阶段 `llm.generate()` → `sampler._verification`）**：
> 已解决 `flash_mla_shim` 仅支持 528 B/token 的限制，并顺带修复真实解码池（80494 blocks）下
> `mqa_logits_musa._dequant_paged_kv_k` 的 `int32` 偏移溢出（异步 IMA）；8/8 rank 已通过
> `MODEL READY stage=1`（profiling 前向）及 `llm.generate()` 主模型前向，推进至新的未实现算子断点
> `prepare_verification_metadata_tl`（`tilelang_ops/musa/stubs.py:11`）。

---

## 1. 288 B/token FP4 KV Cache 布局（源码核实）

模型 `DeepSeek-V4.1-Flash-1017` 配置 `head_dim=512`、`qk_rope_head_dim=64`、`num_key_value_heads=1`（`kv_lora_rank + qk_rope_head_dim = 512`），主压缩 KV（`ca_cache`）采用 `V41_FP4_FORMAT`（288 B/token），SWA（`swa_cache`）保持 `V41_FORMAT`（528 B/token）：

| 字段段 | 字节偏移 | 长度 (B) | 编码 / 语义 | 源码出处 (`file:line`) |
|---|---|---|---|---|
| **FP4 E2M1 载荷** | `0 .. 255` | `256` (`head_dim // 2`) | 512 通道按每字节 2 个 4-bit 值打包（`uint8`/`int8`），**低半字节** `b & 0xF` 为偶通道 `2*i`，**高半字节** `(b >> 4) & 0xF` 为奇通道 `2*i+1`；E2M1 查找表 `(0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)` | `cache_common.py:61-65,119-128,314-318`; `tile_kernels_shim.py:58-63,123-124`; `deep_gemm_shim.py:29,94` |
| **Scale Factor (FP8 E4M3FN)** | `256 .. 287` | `32` (`head_dim // 16`) | 32 个 `float8_e4m3fn` 标尺（每 16 通道 1 个 1B scale，组 `g` 乘以通道 `[16*g, 16*g+16)`）；MUSA 上走 256 项 CPU 位模式构建的 LUT（避开设备端 `view(float8_e4m3fn)` 与 `ldexp` 缺陷） | `cache_common.py:68-90,122-125,314-328,339-345`; `model_metadata_utils.py:37-39`; `asc/fused_transform.py:106-115,138-145` |
| **token 内填充** | — | `0` | 生产路径 `token_interleaved=True`，单 token 紧凑存储 `[data \| scale]` = 288 B（仅单元测试 `_guarded_store_cache` 在特定 flag 下加 +16 B canary gap） | `cache_common.py:100-106,255-272,315`; `store_kv_cache.py:232-238`; `fused_transform.py:1076-1088` |
| **块对齐 & 压缩比** | 块步长按 `lcm(128, 288)=1152` B 对齐 | 层内 `delta` 32 B 对齐；总块 `114048 B`（`113920 + 128 B` pad） | `ca_cache` 视图形状 `[num_blocks, block_size // kv_compress_ratio, 1, 288]`，`stride=(block_stride, 288, 288, 1)`；`kv_compress_ratio ∈ {1, 2}` 仅缩放每块 slot 数（`128` vs `64`），**单 slot 字节数恒为 288**（折合每原 token `288 B` / `144 B`） | `cache_engine.py:46-56,211-218,327-332,420-422,451-461,483-484`; `model_metadata_utils.py:138-140` |

### 1.1 运行时字节对账（`t13v_rank0.log` / `t13w_rank0.log`）

- 模型 43 层：layer 0–1, 40–42 为纯 SWA（`ratio=0`）；layer 2–19 为 `sparse, ratio=2`（每 6 层复用共享 KV）；layer 20–39 为 `sparse, ratio=1`（复用 layer 20）。
- `cache_engine.py:922` 输出 `layout=[(2, 0, 22784), (8, 22784, 22784), (14, 45568, 22784), (20, 68352, 45568)]`：
  - `ratio=2` 组（layer 2/8/14）：`(128 // 2) * (68 index + 288 main) = 64 * 356 = 22784 B`
  - `ratio=1` 组（layer 20）：`(128 // 1) * (68 index + 288 main) = 128 * 356 = 45568 B`
  - 合计 `113920 B` → 按 `lcm(128, 288) = 1152` 向上对齐得 `block_shape = (114048,)`（`padding_bytes = 128`）。
- **混合缓存调用**（`attn.py:640-669`）：layer 2–39 decode 时同一次 `decode_mla_mqa_sparse` 调用同时传入 `key_cache=swa_cache`（**528 B/tok**）与 `key_cache_extra=ca_cache`（**288 B/tok**）。

---

## 2. 实现要点

1. **`deepinfer/musa_ops/shims/flash_mla_shim.py`**：
   - 新增按 device 缓存的 CPU 位模式查找表 `_fp4_pair_lut(device)`（`[256, 2]` float32，低/高半字节展开）与 `_e4m3_lut(device)`（`[256]` float32，按 IEEE E4M3FN 规则含次正规 `2**-6 * (m/8)` 与 `0x7F/0xFF=NaN`），完全规避 MUSA 上设备端 `view(float8_e4m3fn)`、`ldexp` 与逐元素拼接缺陷。
   - `_dequant_v41_kv(raw, head_dim, out_dtype)` 按 `bytes_per_token = raw.shape[-1]` 分派：
     - `head_dim + head_dim // 32`（528）：现有 FP8 E4M3 + UE8M0 路径保持不变；
     - `head_dim // 2 + head_dim // 16`（288）：先 `.contiguous().long()` 再查表反量化并乘以 per-16 scale；
     - 其他宽度：抛出 `NotImplementedError`，同时报告 `bytes_per_token`、`shape`、`dtype`、`head_dim` 及期望的 528/288 格式说明。
   - 移除 `_fused_decode` 中的硬编码 `is_fp8_kvcache=True`；`flash_mla_with_kvcache` 改为分别依据 `raw.dtype == torch.uint8` 和每张 cache 各自 `bytes_per_token` 解包，天然支持 `swa_cache`(528) + `extra_k_cache`(288) 混用与 `block_size // ratio` 槽位步长；`flash_mla_sparse_fwd`（含 `_fused_prefill`）同样补齐 `kv_blk.dtype == torch.uint8` 的自动解包。
2. **`deepinfer/musa_ops/kernels/mqa_logits_musa.py`（T13W #1 门禁暴露的下游内核缺陷修复）**：
   - 门禁 #1 (`t13w`) 越过 `flash_mla_shim` 并通过 `MODEL READY stage=1` 后，在 `llm.generate()` 中发生异步 `MUSA_ERROR_ILLEGAL_ADDRESS`。`core_*.mudmp` 精确定位到 `_dequant_paged_kv_k<<<{10304256, 1, 1}, {128, 1, 1}>>>(..., n_blk=80494, stride=114048)`：`slot` 为 `int32`，`80494 * 114048 ≈ 9.18 GB` 发生有符号 32 位整数溢出回绕。
   - 修复：`slot` 与索引全部转为 `tl.int64`；同时为 `fp8_fp4_paged_mqa_logits` / `fp8_fp4_paged_sparse_mqa_logits` 新增按当前 tile 所需槽位按需反量化的 `_dequant_paged_slots_k` / `_dequant_paged_slots`，既避免整池 80494 block（2.64 GiB）分配，又消除 >2 GiB 偏移溢出。

---

## 3. 测试结果

- 新增 `tests/musa/test_flash_mla_fp4_layout.py`（141 行，≤160）：构造 `as_strided`（含 `0xA5` canary 间隙）288 B/token 合成 cache，与独立 CPU 解包 + fp32 注意力参考对拍（`cos >= 0.9995`），覆盖 `kv_compress_ratio ∈ {1, 2}`、多 block 非对齐尾块（`0 / bs+7 / 2*bs+13`）、paged + sparse 物理槽位、双随机输入差异、`_fused_decode` 混用 528+288、528 回归、prefill 288 B 以及未知宽度 `304`/`68` 报错。
- 更新 `tests/musa/test_flash_mla_shim.py:149` 负用例宽度 `288 -> 304`。
- 实测结果（容器 `deepinfer-musa`, `MUSA_VISIBLE_DEVICES=0,1`）：
  - `pytest tests/musa/test_flash_mla_fp4_layout.py tests/musa/test_flash_mla_shim.py -v`：**9 passed in 16.36s**。
  - 全量 `pytest tests/musa --ignore=tests/musa/test_ep_dispatch_world8.py -q`（更新 `flash_mla_shim.py` 后）：**157 passed, 2 failed in 109.62s**（基线 153 + 4 新增全过；2 项失败均为 T13V 既有失败 `test_gather_latency_k_rows` 与 `test_ep2_combine_returns_one_row_per_token`）。
  - 修复 `mqa_logits_musa.py` 后回归 `pytest tests/musa/test_mqa_logits_musa.py tests/musa/test_mqa_logits_cpu.py tests/musa/test_flash_mla_fp4_layout.py tests/musa/test_flash_mla_shim.py -v`：**22 passed in 27.36s**；并附加 25000 blocks × 114048 B（>2.65 GiB 偏移）冒烟测试输出 `BIG_STRIDE_OK (1, 128) 512.0 (1, 16) 512.0`。

---

## 4. 门禁结果（`bash scripts/gates/p4.sh --run`）

| 轮次 | 前缀 | 状态 & 阶段 | 结果摘要 / 栈顶 5 帧 |
|---|---|---|---|
| **#1** | `t13w` | 未通过；已过 `MODEL READY stage=1` (`llm_init=161.44s`, `vram_used=60.06 GiB`)，进入 `llm.generate()` | 8/8 rank `EXIT code=1 wall=171.5-171.6s`。异步报 `flash_mla_shim.py:88` `MUSA error: an illegal memory access was encountered`；`core_*.mudmp` 定位真凶为 `mqa_logits_musa.py:251 _dequant_paged_kv_k` 在 `n_blk=80494, stride=114048` 时 `int32` 溢出。 |
| **#2** | `t13w2` | **未通过（`P4 GATE: FAIL`）**；已过 `MODEL READY stage=1` (`llm_init=162.71-162.87s`, `vram_used=60.06 GiB`) 与 `llm.generate()` 主模型前向，推进至 **`sampler._verification`** | `runner_rc=1 timed_out=0`，8/8 rank `EXIT code=1 wall=173.9s`。栈顶 5 帧：<br>1. `deepinfer/worker/model_runner.py:361` (`execute_sample`)<br>2. `deepinfer/model_executor/models/deepseek.py:395` (`sample`)<br>3. `deepinfer/model_executor/layers/sampler.py:225` (`forward`)<br>4. `deepinfer/model_executor/layers/sampler.py:433` (`_verification`)<br>5. `deepinfer/model_executor/layers/tilelang_ops/sampler.py:51` → `musa/stubs.py:11`<br>`KernelUnavailableError: tilelang_ops backend 'musa' has not implemented 'prepare_verification_metadata_tl'` |

---

## 5. 清理与显存基线

- 清理 `t13w` 产生的 8 个 `core_*.mudmp`；`t13w2` 无任何 core 文件。
- 容器内外无任何 `t13_ep8_entry` / `spawn_main` / `resource_tracker` 残留进程。
- `python3 scripts/t13d_memcheck.py`：`T13D_SUMMARY cards=8 max_used_gib=0.59 over_1gib=0`。
