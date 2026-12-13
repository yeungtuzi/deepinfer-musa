# T13T2：`torch.cuda.empty_cache()` 静默 no-op + engram pin 请求落到设备

日期 2026-12-13。承接 T13S（commit `3d54010`）。T13S 门禁停在 `worker/base.py:245
No available memory for the cache blocks`，`base.py:250` 给出 `non_torch_memory=28.97GiB`、
`kv_cache_size=-17.31GiB`、`# GPU blocks: 0`。本轮修掉两条根因，`kv_cache_size` 转正。

## 0. 结论

| 项 | 修复前（T13S，`notes/t13s_rank0.log:227`） | 修复后（T13T2，`notes/t13t2_rank0.log:224`） |
|---|---|---|
| `non_torch_memory` | **28.97 GiB** | **3.11 GiB** |
| `kv_cache_size` | **-17.31 GiB** | **+8.55 GiB** |
| `# GPU blocks` | **0** | **80480** |
| `initial_memory_usage` | 77.24 GiB | 62.09 GiB |
| `peak_torch_memory` | 60.25 GiB | 60.25 GiB（未变：采样器没有抬高峰值） |
| 门禁阶段 | 显存预算（`base.py:245`） | **profile 前向**：`prepare_v4_decode_metadata_tl` 在 MUSA 未实现 |

数值在 8 个 rank 上完全一致（`notes/t13t2_rank{0..7}.log`，均 20:16:30）。

**P4 门禁本轮仍未通过**，但阻断点从"显存不够"换成了"某个 kernel 未移植"：
file:rank0.log:279-283 的栈是
`model_runner.py:511 profile_run -> :194 -> :131 prepare_input_tensors ->
model_metadata_utils.py:181 -> prepare_tensor_input_zos.py:336 prepare_decode_v4_zos ->
prepare_v4_decode_metadata.py:62 -> tilelang_ops/musa/stubs.py:11 _raise`，
抛 `KernelUnavailableError: tilelang_ops backend 'musa' has not implemented 'prepare_v4_decode_metadata_tl'`。
8 个 rank 同进退，`EXIT code=1 wall=165.0s`。

## 1. 根因 1：`torch.cuda.empty_cache()` 在本构建是静默 no-op

本 torch 为 2.9.1（`torch_musa` 构建，无 CUDA）。实测源码（worker `_t13t2_probe.py`）：

```python
def empty_cache() -> None:
    ...
    if is_initialized():
        torch._C._cuda_emptyCache()
```

`torch.cuda.is_initialized()` 在该进程里恒为 `False`——即使已做过 `musa` 分配之后也是
`False`（`_t13t2_import.py` 实测；进程内已有 `torch.musa.memory_allocated()==1024 MiB`）。
因此上游所有清理调用都成了空操作：

| 位置 | 调用 |
|---|---|
| `deepinfer/worker/base.py:217` | 加载前后清理 |
| `deepinfer/worker/base.py:229` | profile 前后清理 |
| `deepinfer/worker/cache_engine.py:928` | KV cache 分配前 |
| `deepinfer/model_executor/models/deepseek.py:320` | |
| `deepinfer/model_executor/eplb/__init__.py:198` | |

后果：缓存分配器里 `del` 掉的块永不归还。`base.py:250` 的 `non_torch_memory` 口径正是
"占用 − torch 已分配"，于是把**已释放但未归还**的块算成了非 torch 常驻。

### 1.1 修复

`deepinfer/musa_ops/torch_cuda_bridge.py:441` 新增 `_patch_cache_ops()`，在 `install()`（`:526`）
里调用，把三个同受 `is_initialized()` 门控的入口指到 `torch.musa`：

| 目标 | 指向 | 幂等标记 |
|---|---|---|
| `torch.cuda.empty_cache` | `torch.musa.empty_cache` | `__deepinfer_bridge__ == "empty_cache"` |
| `torch.cuda.memory.empty_cache` | 同一函数对象 | 同上 |
| `torch.cuda.ipc_collect` | `torch.musa.ipc_collect` | `"ipc_collect"` |
| `torch.cuda.memory_summary` | `torch.musa.memory_summary` | `"memory_summary"` |

`memory_summary` 一并桥接：它的 `cudart()` 依赖与 `mem_get_info` 同源，不桥接同样会 no-op 或抛错。

### 1.2 安装时机

`deepinfer/__init__.py:71-96`：`DEEPINFER_ACCELERATOR == "musa"` 时，在原有
`install_shims(force=True)` **之后**紧接着 `torch_cuda_bridge.install()`。原来的安装点只有
`PlatformMusa.on_activate()`（`platforms/musa.py:79`），而上述五个调用者都在 `PLATFORM` 首次取用
之前就可能执行（`worker/base.py` 导入即用 `torch.cuda.empty_cache`）。

`install()` 本身幂等（`_INSTALLED` 缓存 + `_patch_cache_ops` 的标记检查），`on_activate()` 再调一次
是空转，返回缓存的名单。

## 2. 根因 2：`pin_memory=True` 的请求落到设备再被丢弃

`torch.empty(..., pin_memory=True)` 在本构建可能返回 `musa:N`（AGENTS §2.11，T13f 实测
11.45 GiB 请求得到 `raw=musa:0`）。原 `_alloc_pinned` 的结构是"先试 pin，落设备就 `del raw` 走主机路径"：
`del` 只把块还给**缓存分配器**，两张 11.45 GiB 的表因此常留在设备上——叠加根因 1，永不清出。

### 2.1 修复（逐个 pin 点）

| 位置 | 原写法 | 现写法 | 理由 |
|---|---|---|---|
| `musa_ops/shims/engram_buffer.py:56 _alloc_pinned` | `pin_memory=True` 试探 + `del` | 直接 `device="cpu"` + `PlatformMusa.pin_host_memory` | 本条根因；11.45 GiB × 2 张表 |
| `musa_ops/shims/engram_buffer.py:263 _get_stage` | `pin_memory=True` | 新增 `_host_pinned_uint8()`（`device="cpu"` + 显式 pin） | `fetch()` 的 H2D 暂存，每步使用 |
| `utils.py:193 try_concat` | `pin_memory=True` | `device="cpu"` + `get_platform().pin_host_memory`（失败仅告警） | 拼批暂存；pin 只是优化，页内存仍可用 |
| `structure_output/matcher.py:42 allocate_vocab_mask` | `pin_memory=pin_memory` | `device="cpu"` + 按需 `pin_memory` | 调用方每步 `m.cuda(non_blocking=True)`，掩码若落设备会破坏拷流 |
| `model_executor/layers/sampler.py:403` | `device="cpu", pin_memory=True` | `device="cpu"` + `.pin_memory()` | `device="cpu"` 已定落位，`pin_memory` 对正确性冗余，改为显式 pin |

保留的 `_alloc_pinned` 断言（`t.device.type == "cpu"`）与原逻辑一致；`is_pinned()` 复查改成了
pin 失败时的 warning（`musaHostRegister` 非零 rc 时回落页内存，`fetch` 仍正确但同步拷贝）。

## 3. 单进程归因（`_t13t2_verify.py`，`MUSA_VISIBLE_DEVICES=0`）

### 3.1 桥接生效

```
marker: empty_cache / memory.empty_cache is same fn: True
is_initialized: False          # 桥接后 torch.cuda.is_initialized 仍 False，但调用已改道
torch.cuda.empty_cache() -> None        # 不抛错
torch.cuda.ipc_collect() -> True
```

`torch.cuda.empty_cache is torch.musa.empty_cache` 为 `False`：`_MusaTorchModule.__getattribute__`
（torch_cuda_bridge.py:309）对 `empty_cache` 额外套了一层设备默认参数包装（与已桥接的 `mem_get_info` 同一行为）。
等价判据 = `__deepinfer_bridge__ == "empty_cache"` + 调用后 `reserved` 归零（下表 B）。

### 3.2 修复前 / 后（同一脚本，修复前后各跑一次）

| 步骤 | 修复前 free | 修复后 free | 修复前 reserved | 修复后 reserved |
|---|---|---|---|---|
| baseline | 81122.3 MiB | 81118.3 MiB | 2.0 MiB | 2.0 MiB |
| 分配 1 GiB | 80092.3 | 80092.3 | 1026.0 | 1026.0 |
| `del`（不清理） | 80092.3 | 80092.3 | 1026.0 | 1026.0 |
| `torch.cuda.empty_cache()` | 80092.3（**无效果**） | **81118.3** | 1026.0（**不归还**） | **0.0** |
| 相对 baseline | **−1030.0 MiB** | **+0.0 MiB** | | |

修复前脚本判据 `RESULT FAIL`，修复后 `free delta vs baseline: +0.0 MiB -> PASS`（容差 ±32 MiB）。

### 3.3 engram 表（T13f 形状 `npart × 4096`，fp8，11.18 GiB）

| 量 | 值 |
|---|---|
| 表落位 | `cpu`，`pin_host_memory` 成功（`pinned_ptr=yes`） |
| 设备 `reserved` 增量 | **+0.0 MiB** |
| 设备 `allocated` 增量 | **+0.0 MiB** |
| `_get_stage` 64 MiB 暂存 | `cpu` |

修复前这条路径会先在设备上分配 11.18 GiB 再 `del`（残留于分配器，且无 `empty_cache` 可清）。

## 4. 回归

`tests/musa`（排除 `test_ep_dispatch_world8.py`）：**134 passed**（T13S 基线 126）。
定向子集 `test_torch_cuda_compat / test_shims / test_engram_gather / test_engram_cross_rank` 32 passed。

## 5. 未覆盖 / 后续

1. **`prepare_v4_decode_metadata_tl` 未移植**（本轮阻断点）。参考实现已在上游同文件
   `prepare_v4_decode_metadata_ref`（`tilelang_ops/prepare_v4_decode_metadata.py:99`），
   可先按 AGENTS §2.1 的 CPU/NumPy 兜底接上，再排队 GPU 化；同类未实现桩另有 24 个
   （`tilelang_ops/musa/stubs.py:20-45`），decode 路径可能还要命中 `copy_block_tables_tl`。
2. **`initial_memory_usage` 仍含 3.11 GiB 非 torch 占用**（CUDA context/MCCL 等）。未进一步分解。
3. `kv_cache_size=8.55 GiB` 受 `gpu_memory_utilization=0.90` 与 `peak_torch=60.25 GiB` 约束；
   若要更大 KV 池，属 T13T 的预算口径议题，不在本轮。
4. `try_concat` 的上游 `.to("cuda")` 在纯「cpu 源张量」小样本下会抛
   `PyTorch is not linked with support for cuda devices`——这是设备默认参数的既有边界，
   与 pin 无关；门禁路径未触发（`try_concat` 的输入来自设备张量）。
