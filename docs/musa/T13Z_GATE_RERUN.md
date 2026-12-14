# T13Z：EP8 门禁复跑（两次）与 `gather_engram_tokens_zos` 的补实现

> 目标：复跑 P4 门禁拿首段文本；只修"当前挡住门禁的那一个"缺口。
> 环境：worker32093 / 容器 `deepinfer-musa`，8 卡全部空闲（起始 `mthreads-gmi` 每卡 0 MiB）。
> 基线：T13Y（`d6f7c04`），`tests/musa`（排 world8）251 passed / 3 failed。

## 1. 两次门禁

| | run 1 | run 2 |
|---|---|---|
| 前缀 | `t13z8` | `t13z9` |
| 起始 commit | `d6f7c04`（容器内首次同步为 `df7649e`，文件内容 md5 全等） | `6967709` |
| 加载完成 | +120 s | +125 s |
| 结束 | 8 rank 全部 `EXIT code=1 wall=325.8s`，`runner_rc=1 timed_out=0` | 硬上限 420 s 触发，`runner_rc=134 timed_out=1` |
| 断点 | `gather_engram_tokens_zos_tl` 未实现（`KernelUnavailableError`） | 前向第 1 步 `deep_gemm_shim._dequant` 不返回 |
| 结论 | P4 GATE: FAIL | P4 GATE: FAIL |

run 1 栈顶（rank 0，自底向上）：

```
entrypoints/llm.py:142 generate → engine/llm_engine.py:952 step → worker/base.py:302 run_workers
→ worker/model_runner.py:160 _prepare_input → :131 _prepare_input_tensors
→ model_executor/model_metadata_utils.py:181 prepare_inputmetadata_dict
→ input_metadata/prepare_tensor_input_zos.py:369 prepare_decode_v4_zos
→ :258 prepare_token_ids_zos → tilelang_ops/gather_engram_tokens_zos.py:43
→ musa/stubs.py:11 _raise
KernelUnavailableError: tilelang_ops backend 'musa' has not implemented 'gather_engram_tokens_zos_tl'
```

run 2 栈顶（硬上限时 faulthandler，rank 0）：

```
entrypoints/llm.py:142 → llm_engine.py:1025 _run_workers → worker/base.py:302
→ model_runner.py:329 execute_main_model
→ models/deepseek_vl.py:234 → deepseek.py:384 → deepseek.py:210
→ decoder_layer.py:169 → v4_modules/mlp.py:594 forward → :423 routed_experts_forward
→ :119 _grouped_gemm → musa_ops/shims/deep_gemm_shim.py:198 m_grouped_fp8_fp4_gemm_nt_contiguous
→ :178 _grouped_gemm_impl → :173 <lambda> → :93 _dequant
```

run 2 的时间线（rank 0）：`12:30:03` 模型就绪（`llm_init=158.67s`），之后 rank 日志再无新行；
`12:33:17` 硬上限 dump。即**加载与 KV 缓存分配全部完成，卡在首个专家前向的 FP4 反量化里**。

两次 run 均无 `GEN OK` 行 ⇒ 无 `OUTPUT=`、无 `first_token_latency`、无 `decode_ms_per_token`。
可记录的容量数字（来自 rank 日志 `cache_engine.py`）：

- `num_gpu_blocks=80482`（run 1 rank 3）/ `80480`（run 2 rank 0）
- kvcache `8.548 GiB`，`bytes_per_block=114048`，`tokens_per_block=128`
- 每卡 `vram_used=60.06 GiB`，`cuda_alloc=48.39 GiB`，host engram `23.604 GiB`（pinned，层 1/14）

## 2. 修复的缺口：`gather_engram_tokens_zos`

### 2.1 改道理由的更正（T14A 之后）

T13Y 把 `gather_input_ids_zos` 改到宿主实现的理由是"工厂闭包内的设备写会被丢弃"。
`c5d30fe`（T14A，`docs/musa/T14A_CLOSURE_WRITE.md`）用 16 组写法复现并**证伪**了该结论：闭包写成立，
真正的差异是 `gather_input_ids_zos_tl` 在本构建上从未有过实现（`spec_ops.py:391` 直接 `raise`）。

本轮的 `gather_engram_tokens_zos` 因此按 T14A §3 的安全写法落地，而不是照抄旧理由：

- 调用方分配 `out_ngram_token_ids`；宿主函数算出结果后 `_write(out, ref_)`（扁平化 + 连续源），返回 `None`；
- 不依赖返回值分配，不在闭包内累积设备状态。

`spec_ops.gather_engram_tokens_zos_host` 复用仓库自带的 `gather_engram_tokens_zos_ref`
（逐项对齐 `cuda/gather_engram_tokens_zos.py:41-74`：fresh/prev 分支、`lookup_table` 查表、
`base = window_size - num_reject` 的回看，以及 VL 哨兵沿 r 维的截断）。
`nextn` 由 `win_compressed.shape[1] - max_ngram_size + 1` 反推，与接口文档的窗口不变式一致。

### 2.2 改道机制本身原先没有生效（本轮最重要的一项）

对于 T13Y 已改道的 `gather_input_ids_zos`，改的是*接口模块的入口函数*；而 `gather_engram_tokens_zos`
的接口体直接引用模块级名字 `ops.gather_engram_tokens_zos_tl`，并不读接口模块的入口。
沿用到新入口时，改道是否可见取决于 `ops` 与接口模块的导入顺序：

1. 接口模块在 `ops` 完成符号注册**之前**就已被导入（`ops.py` 自己会导入全部接口模块），
   其入口闭包捕获的是 `ops._tl` 工厂 ⇒ 之后对"接口入口"的改写对该调用点无效；
2. 若 `ops` 的符号晚于此赋值，闭包取回的是被替换的实现 ⇒ 改道可见。

T13Y 把 `apply_patches()` 放在 `musa/__init__.py` 模块末尾，而 `ops` 是**先导入后端包、再注册后端符号**，
所以 `apply_patches()` 在 `ops` 符号注册之前就跑完了；随后导入的接口模块看到的是已注册的 `_tl` 工厂，
入口改写被绕过。run 1 的栈顶（`gather_engram_tokens_zos.py:43` 直接进 `musa/stubs.py:11`）正是这一条。

本轮把这层顺序固定下来：

- `ops.py`：`_PATCH_HOOKS` 注册表在导入后端**之前**创建；新增 `register_patch()`；新增并在模块末尾调用
  `apply_patches()`——先导入（必要时 reload）全部接口模块，再跑钩子，最后把仍是"接口自身定义"的 `_tl`
  名字重新绑到后端符号上；
- `musa/__init__.py`：`apply_patches()` 改名为 `install_backend_patches()`，在导入时把自己注册进
  `ops._PATCH_HOOKS`（此时 `ops` 尚未定义 `register_patch`，所以直接写注册表）；
- `musa/gather_patch.py`：一个 `_route()` 同时覆盖两个 ZOS gather 入口；守卫从"接口入口的 `__module__` 以
  接口名结尾"改为"后端在 `ops` 里确有该工厂符号"，避免在"接口早于 `ops` 导入"时误跳过。

验收（容器内，`source scripts/env_musa.sh`）：

```
python -c 'import ops 后 importlib.import_module(...gather_engram_tokens_zos)'
→ gather_engram_tokens_zos.__module__ == ...musa.gather_patch   # 改道已落地
```

### 2.3 改动清单

| 文件 | 改动 |
|---|---|
| `tilelang_ops/musa/spec_ops.py` | +75：`gather_engram_tokens_zos_host()`；`gather_engram_tokens_zos_tl()` 变为报错槽位（带改道提示） |
| `tilelang_ops/musa/gather_patch.py` | +80/−16：两个 ZOS gather 入口共用 `_route()`，守卫改为查后端工厂符号 |
| `tilelang_ops/musa/__init__.py` | 26：`apply_patches()` → `install_backend_patches()`，向 `ops` 注册 |
| `tilelang_ops/musa/stubs.py` | −1：`gather_engram_tokens_zos_tl` 移出 `_STUB_NAMES`（18→6→5） |
| `tilelang_ops/ops.py` | +52：`_PATCH_HOOKS`/`register_patch()`/`apply_patches()`，顺序固定 |
| `tests/musa/test_engram_gather_musa.py` | +75：接口级用例 13 个（4×(nextn,max_ngram) × 3 old_ratio + 1 负例） |

### 2.4 验证

- 新增用例：`13 passed`（单独跑）与 `13 passed`（全套内）。
- 回归：`tests/musa`（排 world8）**266 passed / 1 failed**，唯一红为既有的
  `test_ep_dispatch_contract::test_ep2_combine_returns_one_row_per_token`（与 T13Y 基线同一项）。
- 独立验收：由 `qwen4-35b-a3b` 路由的子代理复核 8 项（改动范围、stub 计数、`apply_patches` 调用方、
  宿主实现语义、新用例、回归子集、残留、运行时改道），A–H 全 PASS，另给 3 条 minor 观察：
  1. 调用方传入的 `max_seqlen_q` 被忽略，`nextn` 只由 `win_compressed.shape[1]` 反推（不变式成立时一致）；
  2. `win_compressed.numel()==0` 时宿主直接返回、不写 `out`，而 `_ref` 返回全零（只在 `n_seq==0 && total_q>0` 可见）；
  3. `_route` 的守卫按接口名后缀匹配，理论上可被同名模块误命中。
  以上三条均未在本轮门禁路径上触发，未修改，留作后续统一。

## 3. 当前断点：`deep_gemm_shim._dequant`（未修，按要求停手）

- 位置：`deepinfer/musa_ops/shims/deep_gemm_shim.py:93`，由 `_grouped_gemm_impl`（`:178`）经 `:173` 的 lambda 调起。
- 现象：rank 日志在模型就绪后不再前进；GPU 利用率 100%、每卡 64 GiB；直到 420 s 硬上限被 dump 终止。
  未触发平台看门狗（`AGENTS.md` §2.12 的 ~520 s `LAUNCH_TIMEOUT`），因此不是单次 launch 卡死，
  更像宿主侧长循环（`_dequant` 里有 `torch.stack([q & 0xF, (q >> 4) & 0xF], dim=-1).reshape(...).long()`
  这类整权重级整形/查表）。
- 未做：按本轮授权只修一个缺口，未对 `_dequant` 做任何改动；下一轮应先回答"哪一层、多少数据量、
  是每层都做还是只做一次"，再决定是缓存反量化结果还是改查表形式。

## 4. 清理

- 8 卡：收尾 `mthreads-gmi` 每卡 `0MiB`（两次 run 后均核对）。
- 孤儿：run 2 硬上限后残留 16 个 `spawn_main`（8 个父 + 8 个子，容器内 PPID=1、cwd `/h/deepinfer-musa`、
  启动时间与 run 2 一致），按 PID 先 TERM 父、再 TERM 子，逐个复核后清理；收尾 `ps` 无 `spawn_main`/`t13_ep8_entry`。
- core：容器内 `ulimit -c 0` 全程生效，run 1/run 2 状态文件 `core files` 段均为 `(none)`；worker 宿主
  `/home/mccuseradmin/deepinfer-musa/core*` 与 `/home/mccuseradmin/core*` 均不存在。
- 临时文件：容器内 `.t13z_diag*.py`、`.t13z_debug*.py`、`.t13z_pytest.sh`、`.t13z_full.sh`、`notes/t13z_tb*.txt`
  已删除；worker 侧 `/home/mccuseradmin/deepinfer-musa.git.bak_t13z`（本轮为同步容器 git 历史所做的 `.git` 备份）
  保留至下一轮结束。

## 5. 覆盖与未覆盖

- 覆盖：两次门禁的完整栈顶与时间线；`gather_engram_tokens_zos` 的接口级正确性（含 VL 哨兵与 fresh/prev 分支）；
  `ops`/后端补丁顺序；`tests/musa` 全量回归。
- 未覆盖：`deep_gemm_shim._dequant` 的性能与正确性（本轮未改）；`test_ep_dispatch_world8.py`（按惯例排除）；
  CUDA graph 捕获路径（门禁为 eager）。
