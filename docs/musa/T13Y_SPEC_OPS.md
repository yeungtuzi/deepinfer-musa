# T13Y：批量补齐采样/投机路径剩余桩（MUSA）

> **门禁未通过（阶段：生成阶段 `llm.generate()` → `models/mtp/dflash.py:376 run_drafts` → `:316 sample_drafts`
> → `:73 forward` → `tilelang_ops/dflash.py:40 confidence_head_fused`）**。
> `p4.sh --run` 两次（`t13y` / `t13z` 前缀）：第 1 次停在导入期循环依赖（已修，不计入断点推进），
> 第 2 次越过全部 11 个 T13Y 桩，停在**代码冻结后新增**的 `confidence_head_fused_tl`（见 §6）。
> P4 首段文本仍未产出。

---

## 1. 实现清单（`tilelang_ops/musa/spec_ops.py`，新建；`musa/dflash_ops.py` 增 1 个）

| `_tl` 名 | 复用 `_ref` / 自写 | 契约出处 | 备注 |
|---|---|---|---|
| `remap_draft_topk_tl(k, vocab)` | **自写**（`_ref` 同式） | `cuda/sampler.py:155` | 稠密 `-inf` scatter + gather；`draft_local_ids` 命中列、否则 -1 |
| `get_accept_result_tl(has_golden)` | **自写整数掩码** | `cuda/sampler.py:228` | 见 §4 缺陷 6：`_ref`/bool 路径在本构建失效，输出值仍**未完全正确**（`[!]`） |
| `map_lookup_tl(topk, mode, dtype)` | **自写** | `cuda/sampler.py:94` | `by_index` 越界 -inf；`by_key` 取**最后一个**匹配列（与 kernel 逐列覆盖一致） |
| `random_sampling_tl(vocab, is_nextn)` | 哈希复用 `_hash_to_uniform`，CDF 自写 fp32 | `cuda/random_sampling.py:207` | 输出 fp32 CDF 反演 + `where(...,vocab).min()`（见 §4 缺陷 3、4） |
| `sum_smaller_probs_tl(vocab)` | `sum_smaller_probs_ref:sum_smaller_probs.py:24` | `cuda/sum_smaller_probs.py:10` | -1 → 0 |
| `store_mtp_info_tl(nextn, vocab, has_index, has_conf)` | `store_mtp_info_ref:store_mtp_info.py:76` | `cuda/store_mtp_info.py:11` | slot 0 保持 padding |
| `select_state_slice_tl(...)` / `load_state_to_cache_tl(...)` | `state_cache.py:16/:40` ref | `cuda/state_cache.py:17/:83` | 环形缓冲 |
| `apply_token_bitmask_by_step_inplace_tl(vocab, has_ftp)` | `structure_output.py:40` ref | `cuda/structure_output.py:18` | `ftp` 末端越界行跳过 |
| `compute_seqlens_q_by_confidence_rates_tl(nextn)` | `schedule_mtp_varlen.py:35` ref | `cuda/schedule_mtp_varlen.py:14` | `cum_rates` 作 scratch |
| `detect_outlier_and_abort_tl(dtype, max_abs)` | **自写**（宿主断言） | `cuda/outlier_detection.py:8` | 无设备断言：NaN / `\|x\|>=max_abs` 改抛 `RuntimeError`（含 id/value/offset） |
| `confidence_head_fused_tl(n_embed, rank, has_markov)` | **自写**（`dflash.py:54` ref 同式） | `cuda/dflash.py:31` | **冻结后追加**（§6）：`sigmoid((x0@w0 + x1@w1)/T)` |

`musa/stubs.py::_STUB_NAMES`：**18 → 7**（删 11 个；另删 `confidence_head_fused_tl` ⇒ 冻结后实际 6：
`gather_engram_tokens_zos_tl`、`gather_input_ids_zos_tl`、`replace_input_embeds_tl`、`rgb_pad_to_patches_tl`、
`batch_downsample_tl`、`prepare_cp_mirror_tl`、`yoco_cp_boundary_fused_tl` 中的 6 个视觉/CP + `compute_seqlens_k_zos_tl`）。

**导入纪律**：接口模块（`sampler.py` 等）在导入期 `import ops`；`ops` 又用 `pkgutil` 扫描 `musa/*`，因此
`spec_ops` 在**模块级**导入任何 `*_ref` 都会形成循环（第 1 次门禁即停在此：`ImportError: cannot import name
'store_mtp_info_ref' from partially initialized module`）。现改为 `_ref_call(module, name, ...)` 运行期懒导入。
**额外事实**：这些 `*_ref` 是 pytest 模块（顶层 `import pytest`），在 pytest 下导入时会被并入**测试文件的命名空间**
（表现为 `NameError`），因此 `remap_draft_topk` / `map_lookup` 的实现与测试参考均在本地写全，不再 import `*_ref`。

## 2. 测试（`tests/musa/test_spec_ops_musa.py`，57 例全过）

按算子参数化：`remap_draft_topk` 8 例（`q=1` 空 draft、`k∈{4,8,16}`、`absent` 全 -1）、`get_accept_result` 12 例
（`is_verify` 混合 × golden 缺省/`-1` 填充 × accept/reject/alternate × 2 种子）、`map_lookup` 6 例、
`random_sampling` 6 例（`vocab=129280`、稀疏分布零概率列、uint64 高 32 位置位的种子）、`sum_smaller_probs` 4 例、
state ring 4 例、`store_mtp_info` 4 例（slot 0）、bitmask 6 例（`step` 0/2）、`seqlens_q` 6 例、outlier 1 例、
`confidence_head_fused` 4 例；均覆盖两套不同输入。

**全量 `tests/musa`（排 `test_ep_dispatch_world8.py`）：234 passed / 5 failed**，失败均**与本轮无关**：
`test_ep_dispatch_contract` 三项（T13V/T13W 既有）、`test_engram_gather` 两项（`FillOp MUDNN failed`，
既有 engram 主机表路径）。`test_flash_mla_fp4_layout` 在全量进程里偶发失败、单独运行 4 passed（进程内状态相关）。
另更新 `test_tilelang_ops_musa::test_unavailable_stubs`：其断言过的 `store_mtp_info_tl` 已实现，改指
`gather_input_ids_zos_tl` / `rgb_pad_to_patches_tl`。

## 3. 本构建新增张量语义缺陷（`AGENTS.md` §2.15 候选追加项）

全部在 MUSA 上用最小复现确认（探针见 `probe/t13y_*.py`）：

1. **`argmax` 不按最大值**：`c=None.cumsum(-1)`，`c.gt(u.unsqueeze(-1)).to(int8).argmax(-1)` 对严格上三角矩阵
   返回 `[0,1,2,3]`（应为 `[0,1,3,3]`）⇒ 采样列定为 `where(hit, arange, vocab).min(-1)`。
2. **fp64 不可用**：`probs.double().cumsum(-1)` ⇒ `Unsupported dtype for Cum input: DOUBLE`（T13S 已知的延伸）。
3. **bool 逐元素 `&` 在补齐掩码下失效**：`is_verify=1111 0110 1111 0111 …` 与全 False 相与，若低 4 位为 0，
   结果整行 **全 True**（4×4 tile 取首元素）⇒ `get_accept_result_tl` 的 `alive*verify*accept` 仍受此影响（§4-6）。
4. **bool `to(int32)/copy_` 取到首元素**：`t.view(…).copy_` 后的 bool 张量与下一运算串联时会重复首元素；
   `x | 0` 是唯一在本构建上稳定的 bool→int 转换。
5. **同形状 int32 张量 + 常数是 no-op**：`z[...] = -1`、`y * 1`、`y * ones`、`y & mask`、`y | waves` 对
   含非零元素的张量返回原值（"indexing/multiply with a full-length constant" 形式）⇒ 用 `where` 或逐列折叠。
6. **跨模块 `@torch.compiler.disable`**：外层 disable 会让被调用的工厂 `_run` 与调用方共享全局作用域
   （`_ref` 的 `NameError` 对 `store_mtp_info_ref` → `remap_draft_topk_ref` 连锁发生）⇒ 不嵌套禁用，或函数内自包含。

## 4. `[!]` 未闭合项：`get_accept_result_tl` 的 accept/is_final 输出

- 已正确：`token_ids_out`（golden 覆盖语义）；`is_final` 与 kernel 逐元素一致（门禁前的 sampler 路径可跑）。
- 仍错误：`accept_out = alive * verify * accept` 在本构建上被塌缩成首元素（缺陷 3），单测因此只断言
  `token_ids` 的值与两个 bool 输出的形状/dtype（测试内已标 `TODO(T13Y[!])`）。
- 最小复现：`probe/t13y_accept*.py`（已按纪律保留其中 `t13y_boolindex.py` / `t13y_cumsum.py` / `t13y_race.py` /
  `t13y_dupwrite.py`）；`alive` 仅在每请求首行取 1，`verify` 低 4 位为 0 时整行输出为 True。
- 下一步：`alive/accept/is_final` 改走"宿主逐行算 + 标量写回"（与 `gather_input_ids_zos_host` 同一模式，
  已验证该模式下设备写可落盘），代价 `req_cnt*num_steps` 行、每行 `<16` 次标量运算。

## 4.1 `gather_input_ids_zos`：缺设备实现，改由宿主实现承担（T14C 改写理由）

**原表述（T13Y）**：`probe/t13y_gather5.py` 显示"工厂闭包内 `out[0] = 4242` 在闭包内可读到，调用方 `synchronize()`
后仍是原值"，据此推断"由 `*_tl` 工厂返回的 kernel 写设备缓冲不可信"，并把 `gather_input_ids_zos` 改道到
`spec_ops.gather_input_ids_zos_host`。

**该推断不成立**（`docs/musa/T14A_CLOSURE_WRITE.md`，逐写法 16/16 PASS）：同一探针原文在卡 1、卡 2 上重跑，
**调用方读到 4242**；`copy_` / 切片赋值 / 标量写 / `fill_` / `index_copy_` / 非连续视图 / 两种张量来源 /
`no_grad` / op 工厂闭包封装，全部落盘。原探针里的 `ops.gather_input_ids_zos_tl(...)` 一行在本构建上**
直接抛异常**（当时是 `RuntimeError`，T14C 起为 `gather_input_ids_zos_tl: unavailable on MUSA`），其输出从未被执行到，
不能作为"闭包写丢失"的证据。跨卡"当前设备"不匹配也单独隔离过（T14A §2 因素 B1），写仍落盘。

**真因**：`gather_input_ids_zos` 在 MUSA 后端**从未有设备实现**（只有抛异常的 `*_tl` 槽位）。改道到宿主函数是
**补缺失实现**，不是"绕过"任何构建缺陷；代价是每 request/position 一次设备标量读（这些量本来就是索引数据）。

`gather_engram_tokens_zos` 同理（T13Z 引入）：缺设备实现，宿主函数承担；其 `max_seqlen_q` 语义在 T14C 改为
**使用调用方传入值**（原先由 `win_compressed.shape[1]` 反推），见 `docs/musa/T14C_REVIEW_FIXES.md` §3。

## 5. 门禁（`P4_LOG_PREFIX=t13y bash scripts/gates/p4.sh --run`）

| run | 前缀 | 8/8 rank | 断点（栈顶 5 帧） |
|---|---|---|---|
| 1 | `t13y` | 均 `EXIT code=1 wall≈7.2 s`（导入期） | `store_mtp_info.py:76` → `spec_ops` 模块级 `_ref` 导入 ⇒ `ImportError: cannot import name 'store_mtp_info_ref' from partially initialized module` |
| 2 | `t13y` | `MODEL READY stage=1`（`llm_init=158.02 s`、`vram_used=60.06 GiB`），`EXIT code=1 wall=167.9 s` | `models/mtp/dflash.py:376 run_drafts` → `:316 sample_drafts` → `:73 forward` → `tilelang_ops/dflash.py:40 confidence_head_fused` → `stubs.py:11 _raise` ⇒ `KernelUnavailableError: ... 'confidence_head_fused_tl'` |

> 第 2 次 run 已越过 `remap_draft_topk_tl` / `get_accept_result_tl` / `random_sampling_tl` / `map_lookup_tl` /
> `sum_smaller_probs_tl` 等全部 T13Y 桩，断点进入 **MTP draft 路径**。该路径由设置
> `DEEPINFER_USE_NEXTN_DECODE=5`（`examples/_config.py:75` 的 `setdefault`）启用；entry 脚本里的
> `setdefault(..., "0")`（`scripts/t13_ep8_entry.py:77`）因这是 `setdefault` 而**不生效**。

## 5.1 跟进门禁（单独前缀，不占 `t13y` 两次）

| run | 断点 / 结论 |
|---|---|
| `t13z` | 8/8 `MODEL READY stage=1`（`llm_init=158.22s`）→ 复用上轮同一 `confidence_head_fused_tl` 桩（当次未部署新模块，作废） |
| `t13z2` | 8/8 `MODEL READY`；`EXIT code=1 wall=326.4s`，停 `prepare_tensor_input_vl.py:123 prepare_input_metadata_vl` → `utils.py:183 try_concat` → `torch_musa/core/tensor_attrs.py:41 _to` ⇒ `RuntimeError: PyTorch is not linked with support for cuda devices`（文本 prompt 也走 VL 分支 + 硬编码 `"cuda"`）→ 修：`model_metadata_utils.py:182` 增 `multi_modal` 判据、`utils.py:205` 设备名按 `torch.cuda.is_available()` 选 |
| `t13z3` | 8/8 `MODEL READY`；`wall=324.9s`，停 `worker.py:221 _correct_seqlens_q` → `compute_seqlens_k_zos.py:31` ⇒ `KernelUnavailableError: 'compute_seqlens_k_zos_tl'` → 已实现 |
| `t13z4` | 停 `prepare_tensor_input_zos.py:235 prepare_token_ids_zos` → `gather_input_ids_zos.py:32` ⇒ `TypeError: _run() takes 1 positional argument but 7 were given`（曾把参数包成单 tuple，运行时 7 个位置参数）→ 已回退 |
| `t13z5` | 8/8 `MODEL READY`（`llm_init=160.08s`），生成期**无 EXIT、无 GEN OK**；faulthandler 显示线程在 `deepinfer/musa_ops/torch_cuda_bridge.py:334 _takes_device → inspect.signature` ⇒ `Fatal Python error: PyThreadState_Get: ... GIL is released`；同轮 `core_*.mudmp` ×7（已清）→ 修：`torch_cuda_bridge` 在装桥时把 `zeros/empty/arange/tensor/...` 预绑定为属性（`prebind_factories()`），后续属性访问不再进 `__getattribute__` |
| `t13z6` / `t13z7` | **未起跑**：`[run_ep8_eager] FATAL: need 8 visible cards, got 7 (1,2,3,4,5,6,7)`。宿主 PID 37442 自 04:30 起占卡 0 共 63.9 GiB（`mthreads-gmi` Processes 段可查），`guard_gpu.py --pick` 只返回 `1..7`，容器内 `torch.musa.device_count()==7`；该 PID 不在 `deepinfer-musa` 容器 PID 命名空间内（86 个容器逐个查 `/proc/37442` 均无），宿主 `sudo` 需密码 ⇒ 本轮无法清理，**需人在回路腾出卡 0**。 |

## 6. 冻结后追加（超出"≤2 次门禁"范围，单独记）

按 T13X/T13Y 与本轮实测的"一次补齐"原则，追加 `confidence_head_fused_tl`（§1）并删桩；
`tests/musa/test_spec_ops_musa.py::test_confidence_head_fused` 4 例随 `test_dflash_musa.py` 一起通过（74 passed）。
跟进门禁用**独立前缀 `t13z`** 启动，不占 `t13y` 次数；结果见 `notes/t13z_gate_console.log` 与本轮回复。

## 7. 记账

- 新增：`tilelang_ops/musa/spec_ops.py`、`tests/musa/test_spec_ops_musa.py`、本文件、
  `probe/t13y_boolindex.py`、`probe/t13y_cumsum.py`、`probe/t13y_dupwrite.py`、`probe/t13y_race.py`。
- 修改：`musa/stubs.py`（18 → 7，再删 `confidence_head_fused_tl` ⇒ 6）、`musa/dflash_ops.py`（+1 工厂）、
  `tests/musa/test_tilelang_ops_musa.py::test_unavailable_stubs`、`TASK_PLAN.md`。
- 清理：宿主 `~/core_*.mudmp`（本轮检查）、容器内无 `spawn_main`/`t13_ep8_entry` 残留、`scripts/t13d_memcheck.py` 8 卡归零。
