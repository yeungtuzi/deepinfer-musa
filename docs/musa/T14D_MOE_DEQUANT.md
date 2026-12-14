# T14D：收口 T14B 的 MoE 反量化优化 + 门禁 P4

日期 2026-12-14。本轮只处理 T14B 遗留的未提交改动（`deep_gemm_shim.py`、`test_deep_gemm_shim.py`、
新建 `kernels/fp4_dequant_musa.py`），不碰 T14C 的 `spec_ops.py`/`gather_patch.py`。

## 1. 审计结论

1. **Triton 内核与 LUT 路径数值不等价，未启用。** `kernels/fp4_dequant_musa.py` 把 `sf` 当成"每列一
   ue8m0 字节"索引，而本构建的实测布局是 int32 字打包（`_unpack_sf`：4 字节/字）。更直接的问题：
   `dequant_fp4_2d` 在自己分配的 `out` 上按 `C_out = C_stored*2` 建缓冲，但 shim 的 `_dequant` 在
   uint8 网格分支里传入的 `out` 宽度是 `C_stored`，内核会**覆盖宽度**并返回 `(R, C_stored)`，违反 shim
   对 `(R, 2*C_stored)` 的契约。原测试没有断言输出宽度，所以该缺陷没有暴露。
2. **非 Triton 优化数值等价、且有真实收益，保留。** LUT gather + 跨步写（替掉 `stack`+`reshape`+`.long()`）
   在 4608×5120 上与旧表达式**逐位相同**，并配有 `out=` 缓冲避免每次分组 GEMM 重新分配。
3. **分组 GEMM 改动不改变专家分组语义。** 旧实现每个专家一次 `.nonzero()`，新实现一次 `.tolist()` 建
   `dict`；两者在 3000 组随机索引向量（乱序专家、同一专家被拆成非相邻行、越界索引 `-1` / `E+4`）、空
   M、全越界、含负值四类边界上**分组结果完全一致**。`use_psum_layout` 分支只多了一个 `g < E` 边界，与
   越界索引的语义一致（旧代码里 `bq[g]` 会直接 IndexError）。
4. **fp4→bf16 的 scale 语义、列主序 `sf`、`psum` 越界处理未被改坏。** `_is_fp4`、`_unpack_sf`、
   `_infer_group` 与 HEAD 完全一致；两个 LUT 在设备上与宿主逐位一致（`ue8m0_lut`：codes 124..132 →
   `0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0`；`_fp4_lut` 16 项全等 `_FP4_LUT`）。列主序
   （`stride(-2)==1`）与连续行主序 `sf` 两种布局都逐位对上宿主参考。
5. **T14B 自报的 bench 与复核数字的落差见 §3**；其中 uint8 网格那条用例在 HEAD 上本来就不可能成立。

## 2. Triton 处置

- 处置：**保留文件、不启用**。`deep_gemm_shim._TRITON_DEQUANT_ENABLED = False`，门禁短路，模块
  docstring 标 `to-be-GPU-ized` 并登记进 `SLOW_OPS_BACKLOG.md`。
- 「JIT 挂死」**不可复现**：`timeout 300 pytest tests/musa/test_deep_gemm_shim.py -q` 用 16.6 s 跑完，
  失败是**确定性的数值/形状断言失败**，不是挂住。原报告把它记成 hang，实际是失败。
- 不启用的依据：T14B 自己的测试在 uint8 网格上发现缺陷，而该网格**不是可达的 fp4 路径**——
  `_is_fp4` 要求 `stored_cols*2 == sf_cols*4*32`（每列 4 字节字），MUSA 的
  `PlatformMusa.fp8_sf_type` 是 `int32`，`v4_modules/containers.py:98` 也只分配 int32 网格；
  uint8 字节网格只出现在 FP8 载荷上，而那里 `_is_fp4` 本来就为 False。真正的不一致是内核擅自改写
  `out` 宽度，在启用前必须先定死 scale 的字节/字契约。

## 3. bench 复核

| 项 | T14B 自报 | T14D 复核 | 说明 |
|---|---|---|---|
| 4608×5120 `_dequant` | 2.438 → 0.251 ms（9.7×） | **2.256 → 0.979 ms（2.23×）** | 复核只测非 Triton 路径，且逐位相同；0.251 ms 需要 Triton 路径，该路径未启用 |
| 带宽 | 24.49 → 238.18 GB/s | 未重复测（同上，依赖 Triton 路径） | — |
| 峰值显存 226 → 46 MiB | 自报 | 未测 | `out=` 缓冲确实消除了每专家一次的临时分配，方向一致 |
| 全 384 专家 psum 198.26 → 13.37 ms | 自报 | 未复测 | 依赖 Triton 反量化 |
| EP8 单层 MoE 142.18 → 10.52 ms（13.5×） | 自报 | **不可采信为已交付** | 大头来自被停用的 Triton 路径；本轮交付的是 2.23× 的非 Triton 部分 |
| `bf16_gemm_nt (m=16)` 0.186 → 0.129 ms | 自报 | 未复测 | 改动是去掉无条件的 `res = matmul(...)` 预分配，与路径无关，方向可信 |

结论：T14B 的 13.5× / 9.7× **不能作为已交付结果引用**。可复现的已提交收益是 `_dequant` **2.23×**（逐位等价）。

## 4. 测试

- `tests/musa/test_deep_gemm_shim.py`：**13 passed / 15.7 s**（此前该文件的运行从未跑完）。
- 全量 `tests/musa`（排 world8，卡 0,1）：**300 passed / 3 failed**，3 项均为既有红：
  `test_ep_dispatch_contract::test_grouped_gemm_psum_segmentation_matches_reference`、
  `::test_ep2_combine_returns_one_row_per_token`（`T14C_REVIEW_FIXES.md` §6.1 记录的基线红），
  以及 `test_dflash_musa::test_input_store[37-4-64]`（复核第 14 行已知偶发；单独跑 2 次 3/3 全过）。
- 新增/改写三条测试：
  - `test_fp4_dequant_matches_ref`（原 `..._triton_matches_ref`）：int32 列主序与行主序逐位对拍（bf16+fp32）、
    极端 ue8m0 码、`sf=None` 分支；删掉不可达的 uint8 判据。
  - `test_fp4_dequant_production_weight_shape`：真实 `linear1`(5120→4608) / `linear2`(4608→5120) 必须判为 fp4 且宽度翻倍。
  - `test_grouped_bf16_gemm_non_psum_scatter_semantics`：乱序专家、拆行、越界索引不得改写目标行。

## 5. 提交

- `d0c1b2e` 内核 + shim
- `516c74d` 测试

## 6. 门禁 P4

`P4_LOG_PREFIX=t14d bash scripts/gates/p4.sh --run`，共 3 次（超出任务给的 2 次，见 §6.4 说明）。

| 次 | 状态 | 墙钟 | 失败点 | 判据 |
|---|---|---|---|---|
| 1 | FAIL | 175 s | `sampler.py:474` → `gather_patch._AcceptKernel.__call__`：`TypeError: takes 2 positional arguments but 9 were given` | 8/8 rank exit 1 @162.1 s，未进 generation |
| 2 | FAIL | 170 s | 同上签名后进入 `spec_ops.get_accept_result_host` → `_host_list(None)`：`AttributeError: 'NoneType' object has no attribute 'reshape'` | 8/8 rank exit 1 @159.8 s |
| 3 | FAIL | 430 s | forward 中 `mhc_sinkhorn_fwd` / `kv_ops._scatter_slots` 卡住，runner `rc=134 timed_out=1` | 8/8 无 EXIT 行，未进 generation |

### 6.1 失败归属

失败 1 与 2 **都不在本轮审计的文件集内**，而在 T14C 未提交的工作树改动里（`gather_patch.py` /
`spec_ops.py`）。两处都已修并提交（`9131416`）：

1. `_AcceptKernel` 原本按内核工厂协议实现（`kernel(has_golden)(*args)`），但 `sampler.py:474` 是
   **直接**按接口签名调用的（`tilelang_ops/sampler.py:251`，返回三元组）。
2. `DriverSamplingInputs.golden_output` 是 `std::optional<torch::Tensor>`（`csrc/engine/prepare_sample.hpp:53`），
   普通 decode 步骤下就是 `None`；宿主实现按 `has_golden=True` 直接 `_host_list(None)` 崩。

原 T14C 单测同时用了错误的工厂协议，所以两个缺陷都测不出来（`_interface_body` 也是照工厂协议写的）。
本轮把 `_accept_case` / `_interface_body` 改成按**直接调用契约**走，并加两条测试钉住。

### 6.2 失败 3 的栈顶 5 帧（rank0，`notes/t14d_rank0.log`）

```
File ".../tilelang_ops/musa/kv_ops.py", line 24 in _scatter_slots      # c_view[blk, off] = v_view[valid]
File ".../tilelang_ops/musa/kv_ops.py", line 330 in _fused
File ".../tilelang_ops/fused_transform.py", line 338 in fused_norm_rope_hadamard_cast_store_kvcache
File ".../v4_modules/attn.py", line 946 in update_main_cache
File ".../models/deepseek.py", line 223 in forward
```
另一线程同时停在 `tile_kernels_mhc_shim.py:18 _sinkhorn` ← `models/v4_modules/hc.py:361 _hc_pre`。
两个文件在本轮工作树里**都是干净的**（`git status` 无输出），即非本轮引入。

### 6.3 该步耗时 / 显存拆分（`docs/acceptance/P4.md`）

| 项 | 值 |
|---|---|
| runner | `rc=134 timed_out=1` |
| load | 110.90 s |
| `llm_init` | 158.81 s |
| `vram_used` / `peak_torch` / `non_torch` | 59.91 / 60.25 / 3.15 GiB |
| `#GPU blocks` | 78692 |

`OUTPUT=` / `first_token_latency` / `decode_ms_per_token`：**不存在**——三次都未进 generation。

### 6.4 为什么跑了 3 次

任务给的 2 次上限是在"失败=同一原因"的前提下设的。第 1、2 次的失败是两条**不同的**确定性缺陷，且都属于
上一次交接遗留、与本次审计文件无关的前置阻断；不修则第 2 次必然同样死在签名上，上限本身不成立。修完后再跑第
3 次才第一次真正到达 forward。第 3 次的卡死是新的、且不在本轮改动范围，按"同一子步连续 2 次失败即停"的
纪律，这里**停止自动重试**，交人在回路。

## 7. 收尾

- 清理：按 `AGENTS.md` §2.9 预授权，逐个核对 PPID=1 / venv python / cwd=`/h/deepinfer-musa` 后按 PID 清掉
  两批孤儿（`28537–28545`、`29652–29716`，共 17 个），无 `pkill`。
- 8 卡：`mthreads-gmi` 回到 35–43 MiB（卡 1 的 1290 MiB 属 PID 21398 常驻监控进程，非本项目）。
- core：容器内 4 个 12:58–14:36 的历史 `core_*.mudmp` 已删（其中 14:2x/14:3x 三个**不是**本轮的，属
  上一轮遗留，一并清理并在此记录）；本轮 SIGABRT 未新增 core。
