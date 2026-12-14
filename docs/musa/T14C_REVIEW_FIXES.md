# T14C：复核 3 项必修（`REVIEW_20261214.md` 第 1 / 8 / 5+2+13 行）

> 范围：只做复核要求的 3 项必修，**未跑 8 卡门禁**（另一代理在卡 2–7 做 MoE 反量化重构）；
> 全部设备侧验证在 `MUSA_VISIBLE_DEVICES=0,1` + `MUSA_LAUNCH_BLOCKING=1`。
> 产出者不自报验收：设备侧数值与全量 pytest 的复核命令写在 §5，可原样复跑。

## 1. 第 1 行（高）：`get_accept_result` 的两个 bool 输出

### 1.1 实测（`probe/t14c_accept_op.py`，卡 0）

| 布局 | `token_ids` | `accept` | `is_final` |
|---|---|---|---|
| 1 行/请求 × 8 | PASS | PASS | PASS |
| 2 行/请求 × 4 | PASS | **FAIL** | **FAIL** |
| 3 行/请求 × 4 | PASS | **FAIL** | **FAIL** |

`golden` 关闭/开启各一遍，共 6 次调用 **4 次错**。错法固定：两个 bool 输出只剩"首个请求的首行"，
`token_ids` 全对。宿主参照按 `cuda/sampler.py:248-276` 逐行转写（`prev < row`，**不是**
`get_accept_result_ref` 的整批包含前缀）。

### 1.2 逐算子隔离（`probe/t14c_accept_mask.py`、`t14c_scan.py`、`t14c_cat.py`、`t14c_cumsum3.py`）

| 候选原因 | 结果 |
|---|---|
| int32 → bool `view().copy_()` / `copy_()`（`_write` 的写回形式） | 16/16 位置精确 |
| long `&`、`==`、`-` 两种操作数 | 8/8 用例精确 |
| 宿主标量写 bool 缓冲（顶层函数 / 工厂闭包内） | 精确（与 T14A §1 一致） |
| `blocked.cumsum(0)`（int32/int64/in-place） | 精确，两组不同输入 & 重复 3 次 |
| `F.embedding(ftp, row_to_req)` 取 partner | 精确 |
| 由 `cat([0], cumsum)` 切片再比较 | 精确 |

结论：**不是单一算子**，也不是复核表述的"bool 掩码尾折叠"（该写法单独 16/16 正确）。偏差只在
`get_accept_result` 这条**组合流水线**上出现，且只在请求行数 ≥2 时可观测 ⇒ 无法按子句绕开，
按 docstring 的方案走宿主实现。

### 1.3 改法

- `spec_ops.py::get_accept_result_host`（新增，`:107-166`）：把 kernel 的逐行循环转写到宿主
  （`prev < row`、`ftp[row_to_req[row]]` 起点、`golden == -1` 保持原判定、非 `-1` 时同时覆盖判定与输出 token），
  三个输出按元素标量写回（T14A §1 已验证落地的写法）。
- `spec_ops.py::get_accept_result_tl`（`:169-190`）：改为抛 `RuntimeError` 的槽位，文案指向 `*_host`。
- `gather_patch.py`：`_AcceptKernel`/`_accept_entry` 把 **`sampler.get_accept_result` 入口**改指向宿主体
  （`ops.get_accept_result_tl` 符号**不重绑**——重绑会撞 `ops.py:36` 的 "backend symbol collision" 导入断言）。
  `musa/__init__.py::_register_ops_hook` 改用 `ops.register_patch`（`ops.py:25-28` 已存在），
  使路由在接口模块导入后执行；否则 `ops.apply_patches` 末尾的注册表回填会覆盖入口。
- 顺带修掉 `gather_patch.install()` 此前"改的是接口入口、接口却调用同模块全局名"的错配：
  三个 gather 入口本来就是普通函数调用形状，保持不变；accept 入口按接口的"取工厂再调用"形状提供。

### 1.4 测试（`tests/musa/test_spec_ops_musa.py`）

- `_accept_ref`：纯 Python 参照（不经任何 `_ref`/设备算子）。
- `test_get_accept_result`：3 种 mask 模式 × `golden` 开/关 × `rows_per_req ∈ {1,2,5}` × 2 种子 = 36 例，
  **逐元素**断言 `token_ids`/`accept`/`is_final` 三个输出；另断言 fresh 行绝不报 accept、≥2 行布局必须出现 ≥2 种判定。
- `test_get_accept_result_routes_to_host`：入口必须是 `_AcceptKernel`。
- `test_get_accept_result_interface`：`golden=None` 时不得泄漏 candidate 当强制 token。

## 2. 第 8 行（中）：T13X/Y/Z 主机/fp32 捷径登记

`docs/musa/SLOW_OPS_BACKLOG.md` 在册由 **2 项 → 7 项**，新增 5 条（3–7 号），每条含位置、引入轮次、当前实现、
实测触发证据、`to-be-GPU-ized` 与 P7 前计划（§「GPU 化计划（3–7 号项）」6 步 + 退出条件）：

| # | 算子 | 触发证据 |
|---|---|---|
| 3 | `get_accept_result` | `probe/t14c_accept_op.py` 4/6 FAIL；各算子隔离 16/16 PASS |
| 4 | `random_sampling`（fp32 CDF） | μDNN 拒 fp64（T13Y §3-2）；容差 `rows//256` 行 |
| 5 | `sum_smaller_probs`（宿主） | 缺设备实现时的临时兜底，fp32 同精度 |
| 6 | `detect_outlier_and_abort`（宿主判定） | 无设备异步断言 + 设备布尔归约不可信 |
| 7 | `gather_input_ids_zos` / `gather_engram_tokens_zos`（宿主） | **缺设备实现**；T13Y §4.1 的"闭包写丢失"已由 T14A 证伪 |

## 3. 第 5+2+13 行（中）：gather 簇

- `spec_ops.py::gather_engram_tokens_zos_host`（`:444`）：`max_seqlen_q` 改为**必填关键字参数**，
  `window_size = max_seqlen_q - 1 + max_ngram_size - 1`；与 `win_compressed.shape[1]` 不一致时**显式 `ValueError`**
  （cuda 版由 `max_seqlen_q` 推 `nextn`，ref 对该宽度不做检查）。`gather_patch.py::_engram_entry` 透传调用方值（原先丢弃）。
- `n_seq == 0`：宿主路径在 `win_compressed.numel() == 0` 时直接返回、不写输出（原逻辑在空张量上会取
  `shape[1]` 与 ref 索引都不可达）；`tests/musa/test_engram_gather_musa.py::test_gather_engram_tokens_zos_empty`
  同时验证"填充输出保持原值"与"零行输出"两种形态。
- 过时表述清除：`T13Y_SPEC_OPS.md` §4.1 整节改写为"缺设备实现 + T14A 依据"；`gather_patch.py` 模块 docstring、
  `spec_ops.py` 两处 `*_tl` 的 raise 文案与两处 `*_host` docstring、`test_engram_gather_musa.py` 模块 docstring 同步。
  `raise` 文案现为 `... unavailable on MUSA — no device implementation for this kernel on the MUSA backend; ...`
- 新用例：`test_gather_engram_tokens_zos_max_seqlen_q_is_the_callers`（改 `num_reject` 必须改变输出；
  `max_seqlen_q` 不一致必须报错且不写输出）、`test_gather_engram_tokens_zos_rejects_window_mismatch`。
  实测发现：随机 `num_reject` 大多数已是天花板值（`base` 退化为 0），首版用例因此不判别，已改为定点构造。

## 4. 附带修正（复核第 6 行的同类问题，仅限本轮触及的符号）

`gather_*_zos_tl` 的 `raise` 仍是 `RuntimeError`（复核建议改 `KernelUnavailableError`）；本轮**未改**，
因为 `conftest.py:104-111` 按类型名判定跳过、`ops.py:77` 的 `KernelUnavailableError` 继承 `AttributeError`，
改动会改变桩测试的跳过语义，留待复核"可延后"清单。

## 5. 验证（可复跑）

```bash
# 设备侧（卡 0–1）
docker exec deepinfer-musa bash -lc 'cd /h/deepinfer-musa && source scripts/env_musa.sh && \
  export PYTHONPATH=/h/deepinfer-musa:$PYTHONPATH && \
  MUSA_VISIBLE_DEVICES=0,1 MUSA_LAUNCH_BLOCKING=1 .venv/bin/python -m pytest tests/musa -q \
  --ignore=tests/musa/test_ep_dispatch_world8.py'
```

结果见 §6（结果与失败组见下表）。

## 6. 结果

### 6.1 全量运行对比

| 运行 | 卡 | 结果 | 失败项 |
|---|---|---|---|
| 基线（`git stash` 掉本轮全部改动，同一工作树） | 2,3 | 3 failed / 255 passed | `test_engram_gather::test_gather_latency_k_rows`、`test_ep_dispatch_contract::test_grouped_gemm_psum_segmentation_matches_reference`、`::test_ep2_combine_returns_one_row_per_token` |
| T14C 第 1 次 | 2,3 | 4 failed / 286 passed | 上述 3 项（`test_gather_latency_k_rows` 换成同文件的 `test_register_and_api_contract`，`FillOp MUDNN failed`）+ `test_engram_gather_musa::test_gather_engram_tokens_zos_interface[0.0-0-3]`（`MUSA error: part or all of the requested memory range is already mapped`，`torch_cuda_bridge.py:372`） |
| T14C 第 2 次（`_i32` 改宿主生成后） | 2,3 | 4 failed / 286 passed | 上述 3 项 + `test_flash_mla_fp4_layout::test_fp4_288b_multiblock_tail_and_compress_ratios[2]`（复核第 14 行已知偶发） |
| T14C 第 3 次 | 2,3 | **3 failed / 287 passed** | 与基线**同一组 3 项** |

- 通过数 255 → 287（基线→第 3 次）：`test_spec_ops_musa.py::test_get_accept_result` 12 例改为 36 例值断言，
  新增 `test_get_accept_result_routes_to_host` / `test_get_accept_result_interface`（1+4 例）与
  `test_engram_gather_musa.py` 的 3 例（`max_seqlen_q` 归属、窗口不一致、空输入），其余计数不变。
- 失败项：`test_engram_gather.py`（既有 engram 主机表，`FillOp MUDNN failed`）与 `test_ep_dispatch_contract.py`
  两项在**基线**上就红，属复核记录的既有红；`test_flash_mla_fp4_layout` 的进程内偶发同复核第 14 行。
- 独立文件级复核（失败项不在本轮文件内）：
  `pytest tests/musa/test_spec_ops_musa.py tests/musa/test_engram_gather_musa.py -q` → **117 passed**；
  `pytest tests/musa/test_engram_gather_musa.py -q` → **16 passed**。

### 6.2 排除在外的文件（另一代理在用）

`tests/musa/test_deep_gemm_shim.py` 由另一代理改到一半（本轮 14:2x 时观测）：单独跑 11 例时 `test_fp4_dequant_triton_matches_ref`
在 Triton JIT 编译处挂住（>140 s 无进展）、`test_grouped_contiguous` FAILED；`tests/musa -q` 的整套运行因此卡死
（进程 26865，已按 PID 单独清理）。该文件与本轮改动无关，本轮所有对比均 `--ignore` 它。

### 6.3 附带修掉的测试问题

`test_engram_gather_musa::_i32` 原用 MUSA 侧 `torch.manual_seed` + 设备 `randint`，在全量进程里偶发
`MUSA error: part or all of the requested memory range is already mapped`（跨模块共享设备 RNG 状态）；
改为**宿主生成器**取样再拷到设备，模块级 `set_device(0)` 仍保留（设备上下文由它建立）。

### 6.4 卡位说明

定向与单文件验收按要求只用卡 0–1（`MUSA_VISIBLE_DEVICES=0,1`）；全量对比**另加**卡 2–3，原因是复核把卡位不一致
列为设备侧值错误的候选因素（第 10 行），需要同一套代码在两组卡上各跑一遍才能分离出"卡位相关"（见 §1.2 的塌缩只在
卡 0 上出现）。卡 2–3 每次运行峰值 <100 MiB，且未影响卡 4–7 上的门禁代理。
卡 0–1 上的定向运行（`-k accept` 41 passed、engram gather 16 passed）见 §1.4/§3。



## 7. 记账

- 修改：`deepinfer/model_executor/layers/tilelang_ops/musa/spec_ops.py`、`.../musa/gather_patch.py`、
  `.../musa/__init__.py`、`tests/musa/test_spec_ops_musa.py`、`tests/musa/test_engram_gather_musa.py`、
  `docs/musa/SLOW_OPS_BACKLOG.md`、`docs/musa/T13Y_SPEC_OPS.md`、`TASK_PLAN.md`。
- 新增探针：`probe/t14c_accept_op.py`、`probe/t14c_accept_mask.py`、`probe/t14c_scan.py`、`probe/t14c_cat.py`、
  `probe/t14c_cumsum3.py`。
- 未触碰：`models/`、`hugging_face/`、`musa_ops/shims/deep_gemm_shim.py`、`kernels/fp4_dequant_musa.py`（另一代理在用）。
