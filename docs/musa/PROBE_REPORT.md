# PROBE_REPORT.md — T3：MUSA 底层运行时 / mcc / IPC / Graph / MCCL / 拓扑探针

- 执行代理：t3-musa-runtime-probe；日期 2026-12-11；容器 `deepinfer-musa`（worker32093）。
- 环境事实（T1 基线）：8× MTT S5000 全可见；torch 2.9.1 + torch_musa 2.9.1；
  MUSA SDK `/usr/local/musa`；venv python `/h/deepinfer-musa/.venv/bin/python3`（3.10.12）。
- 探针脚本：`scripts/probes/probe_runtime_{a,b,c}.py`；原始日志 `notes/probe_raw_*.log`。
- 口径：每条标【通过 / 需绕行 / 未决】；来源标（实测 / 源码 / 推断）。
- 参照基线（xiaotu-sglang README，出处已核）：TP=2 AR 8.96–24.07 µs；
  TP=4 MCCL 2.30.4 于 5–240 KB 为 40.48–53.53 µs/AR；LSA AR 内核 TP=4 12.18–37.18 µs/AR；
  TP=8 无数据 ⇒ 本探针补。

---
## PRB-03 mcc C++20 + ABI —— 【需绕行】

- 来源：实测，`notes/probe_raw_a.log`（`scripts/probes/probe_runtime_a.py` 的 `prb03()`）。
- mcc 版本：`clang version 14.0.0 (mtcc.git 61c54cd8e5c7)`，`mcc version 5.1.0`，target `x86_64-unknown-linux-gnu`。
- 最小 pybind11 扩展（`std::span` + `concepts` 约束的 `span_sum`，`-std=c++20 -D_GLIBCXX_USE_CXX11_ABI=1`）：
  **编译 rc=0，import 成功，`span_sum([1..5])=15`**；链接库 `libstdc++.so.6`（/usr/lib/x86_64-linux-gnu）。
- **ABI 事实**：扩展内 `_GLIBCXX_USE_CXX11_ABI == 1`（宏确认为 1），Python 侧导入无符号冲突。
  `#ifdef __GLIBCXX_USE_CXX11_ABI` 探测为 0 是宏定义形态问题（该宏定义在 `<bits/c++config.h>`，本 TU 未包含），
  以 `abi_macro` 实测值 **1** 为准。
- **需绕行点**：
  1. `torch.utils.cpp_extension` 直接编译会注入 nvcc/CUDA 路径；必须固定用 `mcc`（设备代码亦为 `mcc`，clang 系）。
  2. pybind11 3.0.4 位于系统 dist-packages（`/usr/local/lib/python3.10/dist-packages/pybind11/include`），
     venv 内未安装 ⇒ 扩展编译需显式 `-I<系统 pybind11 include>` + `-I<sysconfig include>`。
  3. `pybind11/stl.h` 必含（首次失败即缺它：`TypeError: span_sum(): incompatible function arguments`）。
- 结论：C++20 + ABI=1 可用；构建脚本应绕开 `torch.utils.cpp_extension`，直接用 `mcc -std=c++20 -shared -fPIC`。

## PRB-04 torch.cuda 符号覆盖 —— 【需绕行】

- 来源：实测，`probe_runtime_a.log` 的 `prb04()`；符号表由上游全树 `grep -rhoE 'torch\.cuda\.[A-Za-z_]+'` 生成。
- 上游实际去重符号 **26 个**（非"约 35"）：CUDAGraph, cudart, current_device, current_stream, device_count,
  empty_cache, Event, get_device_properties, get_sync_debug_mode, graph, graphs, is_available, is_initialized,
  manual_seed_all, max_memory_allocated, max_memory_reserved, mem_get_info, memory, memory_allocated,
  memory_reserved, reset_peak_memory_stats, set_device, set_sync_debug_mode, stream, Stream, synchronize。
- 判定口径：`import torch_musa` 之后 `torch.cuda.X` 已被 patch；缺口看 `torch.musa` 侧同名物。
  **`hasattr` 双侧均缺失 = 0 个**（26/26 在 `torch.cuda` 可见）。
- **4 个缺口**（`torch.musa` 侧无同名物，需桥接）：
  | 符号 | 上游用处（源码） | 建议收口 |
  |---|---|---|
  | `torch.cuda.cudart` | `deepinfer/platform.py:71` `torch.cuda.cudart().cudaHostRegister(...)`；`:75` `cudaHostUnregister` | `musa_ops/torch_cuda_bridge.py` 映射到 `ctypes` 调 `libmusart.musaHostRegister`（PRB-05 实测 rc=0） |
  | `torch.cuda.CUDAGraph` | 多处（`worker/model_runner.py:591` graph replay 等） | 映射到 `torch.musa.MUSAGraph`（二者**不是同一对象**，实测 `is` 为 False） |
  | `torch.musa.is_current_stream_capturing` ✔ / `torch.cuda.is_current_stream_capturing` ✘ | 捕获期判定 | 走 `torch.musa` 版；`torch.cuda` 版实测抛 `RuntimeError: Tried to instantiate dummy base class _cuda_isCurrentStreamCapturing` |
  | `torch.cuda.get_sync_debug_mode` / `set_sync_debug_mode` | 调试模式开关 | `torch.musa` 无 → 桥接为 no-op / 记录告警 |
  > 说明：`set_sync_debug_mode` 单列一行，故表中"缺口"合计 4 项（cudart, CUDAGraph, is_current_stream_capturing, sync_debug_mode）。
- 结论：26 个符号中 22 个直接可用；4 个必须在 `deepinfer/musa_ops/torch_cuda_bridge.py` 收口。

## PRB-05 IPC / HostRegister —— 【需绕行】

- 来源：实测，`probe_runtime_a.log` 的 `prb05()` + `notes/ipc_{dual,var,xproc,memcpy,rawptr}.py` 系列诊断。
- **符号存在性（通过）**：`libmusart.so` 导出 `musaHostRegister` / `musaIpcGetMemHandle` / `musaIpcOpenMemHandle`
  / `musaMemcpy` / `musaMalloc`；头文件声明 `/usr/local/musa/include/musa_runtime_api.h:758, :825, :5824`。
- **HostRegister（通过）**：对 pageable host buffer `musaHostRegister(ptr, nbytes, 0)` 返回 **rc=0**。
- **IPC 双向传递（失败）**：
  - `musaIpcGetMemHandle` rc=0（torch 张量与 `musaMalloc` 裸指针都一样）。
  - `musaIpcOpenMemHandle` 对**本进程自己**的句柄、对**子进程**（同容器、同卡 musa:0、多组 taskset 绑核）
    的句柄，flags ∈ {0,1,2} **一律 rc=1 = `MUSA_ERROR_INVALID_VALUE`**（枚举见 `/usr/local/musa/include/musa.h:2416-2426`）。
  - torch 原生路径同结论：`UntypedStorage._share_musa_()` 产出 8 元组（`(0, handle64, 16384, 0, name, …, True)`），
    ctor `_new_shared_musa(*info)` 在同进程与子进程均抛 `RuntimeError: MUSA error: invalid device context`。
  - 已排除：flags 取值、`argtypes` 按值结构体传递、跨 NUMA/绑核、句柄字节来源（亲手 `musaMalloc`）、
    设备上下文未初始化（`musaMalloc` 成功后立即取句柄）。**未排除**：驱动未开启 IPC/PEER 映射
    （BAR1 实测 `card0` 无 resizable BAR，Region 1 = 256K，host 侧 `lspci` 数据；容器内不可见完整 BAR 表）。
  - **副作用**：失败调用后同进程内后续 kernel 报 `muDNN … err 1 = invalid argument`（`Unary`/`Fill`/`Concat`
    muh 均命中），而 `musaMemcpy(D2D)` 仍 rc=0 ⇒ **失败的 `musaIpcOpenMemHandle` 会污染进程的设备上下文**，
    移植代码严禁"试一下能不能打开"的探测式调用。
- **替代方案（需绕行）**：POSIX shm + H2D。理由：HostRegister 已通（rc=0），按上表 pinned 路径 H2D 可走快通道；
  `musaMemcpy` D2D/H2D 均可用。DMA-BUF 路径（`/dev/dri/renderD128`）未测 ⇒ 未核实。
- 结论：sync 路径（权重/元数据跨进程）走 POSIX shm + pinned H2D；**不能**用 MUSART IPC 句柄
  （`deepinfer/platform.py:71` 与 `deep_mem` 风格的 `IpcOpen` 需替换）。

## PRB-06 MUSAGraph —— 【通过】

- 来源：实测，`probe_runtime_b.log` 的 `prb06()`。
- 类名：`torch_musa.musa_graph.graphs.MUSAGraph`；**`torch.cuda.CUDAGraph is torch.musa.MUSAGraph` = False**
  （两套实现并存，上游 `torch.cuda.CUDAGraph` 不能直接当成 MUSA graph 用）。
- 签名：`capture_begin(self, pool=None, capture_error_mode='global')`；`capture_end(self)`。
  **不接受 `keep_graph`**（PyTorch 早期 CUDA 参数），故上游若传 `keep_graph` 会 `TypeError`。
- 公开属性：`capture_begin / capture_end / debug_dump / enable_debug_mode / get_latest_instance / pool /
  reinstantiate_graph / replay / reset`。**无 raw graph 属性**（实例上 `dir()` 中 `raw` 关键字命中 0）。
- `musaGraphGetNodes` 在 `libmusart.so` **存在**（另有 `musaGraphCreate/Instantiate/Launch`），
  但 torch_musa 未暴露 raw 句柄 ⇒ 节点级 JSON 需要自己走 C 层，或改用 `debug_dump`。
- 零分配捕获：`with torch.musa.graph(g): torch.add(x, 1.0, out=y)`；`memory_allocated` 增量
  **1024 B**（=1 个 stream 相关分配，非数据缓冲）；replay 后 `y` 全 2.0 ✔。
  ⇒ 与 xiaotu-sglang "捕获期不支持分配" 经验一致：出/入参缓冲必须预分配。
- 结论：可用，绕开点仅"无 keep_graph / 无 raw graph"。

## PRB-07 Event 计时 / 捕获期状态 —— 【需绕行】

- 来源：实测，`probe_runtime_b.log` 的 `prb07()`。
- 正常流：`Event(enable_timing=True)` 的 `record()/elapsed_time()` 正常，50 次 1 MiB `add` = **0.83 ms**。
- 捕获期：`torch.musa.is_current_stream_capturing()` → **True** ✔；`torch.cuda.is_current_stream_capturing()`
  → `RuntimeError: Tried to instantiate dummy base class _cuda_isCurrentStreamCapturing`（**不可用**）。
- 捕获期内 `record()` 的事件，在捕获结束后 `elapsed_time()` 抛
  `RuntimeError: MUSA error: invalid resource handle` ⇒ **捕获期不能直接计时**。
- 绕行：计时一律放在 replay **之外**（event 在 graph 外 record，包住 `replay()`），
  与上游 `worker/model_runner.py:596-608` 的做法一致（其 event 在 `graph.replay()` 前后 record）。
- 结论：正常流计时通过；捕获期计时需绕行到 replay 外层。

## PRB-08 MCCL 后端名与 pg options —— 【需绕行】

- 来源：实测，`probe_runtime_b.log` 的 `prb08()`（两进程，musa:0/musa:1，stdout 全量落盘）。
- `backend='mccl'`：**通过**。两 rank `all_reduce(ones(64), sum) = 128.0`，`ok=True` 双侧一致。
- `backend='nccl'`：**不被 torch_musa 别名接受** —— `RuntimeError: Distributed package doesn't have NCCL built in`
  （`torch/distributed/distributed_c10d.py:2013`）。torch_musa 的 `mccl↔nccl` 只是
  `torch_musa/utils/musa_converter.py:59` 的**源码改写器**映射，不是运行时别名。
- `dist.ProcessGroupNCCL` 不存在（`AttributeError: module 'torch.distributed' has no attribute 'ProcessGroupNCCL'`）。
  ⇒ 上游 `deepinfer/platform.py:83-90` `PlatformGPU.get_distributed_options()` 在 MUSA 上**必炸**，
  必须绕行：传 `options=None`，或自建 `mccl` 的 options（`torch.distributed.distributed_c10d` 未暴露 MCCL Options 类 ⇒ 未核实有无 config.max_ctas）。
- `parallel_state.py:186` 的 `dist.get_backend(value) not in ("nccl","hccl")` 过滤，在 MUSA 上 group 后端是
  `"mccl"` ⇒ 该分支会把 MUSA group 全部跳过（预热 all_reduce 不生效）。**需改为 `("nccl","hccl","mccl")`** 或按 `PLATFORM.distributed_backend` 比对。
- 结论：`backend='mccl'` 可用；`nccl` 名、`ProcessGroupNCCL.Options`、`get_backend` 过滤三处需绕行。

## PRB-09 tilelang / tile_kernels 必经子集 —— 【未决】

- 来源：源码静态追踪（`deepinfer/model_executor/**`），**未做运行时验证**（容器内 `tilelang` `find_spec`=False，
  `tile_kernels` `ModuleNotFoundError` ⇒ 推断：MUSA 上这两个包当前**不可导入**）。

### 9.1 硬性事实
- `deepinfer/model_executor/layers/tilelang_ops/ops.py:14-26`：backend 名取自
  `PLATFORM.tilelang_ops_backend`；`platform.py:57` `PlatformGPU.tilelang_ops_backend = "cuda"`，
  `platform.py:88` `PlatformNPU = "asc"`。**没有 musa backend** ⇒ 在 MUSA 上会 import `tilelang_ops.cuda.*`，
  而这 30 个文件全部 `import tilelang`（如 `cuda/gather.py:3`）。
- `rotary_embedding.py:32` `from tile_kernels.transform import apply_rotary` 是**模块级无条件导入**。
- `mlp.py:14`(deep_gemm 等) 与 `mlp.py:252` `tile_kernels.set_token_alignment`、`mlp.py:61` `tile_kernels.quant.per_token_cast`：
  **MoE 构造/前向必经**。
- `deepseek.py:17` `from ...tilelang_ops.gather import gather`：**模块级导入**（`deepseek.py:170, :244` 使用，前者仅 CP>1 prompt 才走）。

### 9.2 必经算子入口（`tilelang` 或 `tile_kernels` 直接调用，去重后 8 个）
| # | 入口 | 调用点（文件:行） | 是否 1017 默认推理必经 |
|---|---|---|---|
| 1 | `tilelang_ops.ops.gather_tl` | `models/deepseek.py:170, :244`；`v4_modules/{attn,compress,yoco,index_attn}.py` | **是**（模块级 import 即链路） |
| 2 | `load_paged_kv_cache_tl` | `v4_modules/attn.py:38`、`index_attn.py:32` | **是**（每条 attn 路径） |
| 3 | `store_kv_cache_tl` | `v4_modules/attn.py:39` | **是** |
| 4 | `kv_index_cat_tl` | `v4_modules/attn.py:37` | **是** |
| 5 | `fused_transform_tl` | `v4_modules/attn.py:29`、`compress.py:20`、`index_attn.py:25` | **是** |
| 6 | `compress_*_tl` / `cache_common` | `v4_modules/compress.py:15-16` | **是**（1017 的 compress_ratios 生效） |
| 7 | `candidate_blocks_tl` / `convert_kv_index_tl` | `v4_modules/index_attn.py:19-24` | **是**（`index_source_layer_ids` 8 层） |
| 8 | `tile_kernels.quant.per_token_cast` | `v4_modules/mlp.py:61`、`attn.py:200`；`hugging_face/parameters.py:59` | **是**（fp8 量化路径） |
| 9 | `tile_kernels.engram.{engram_hash,fused_weight,engram_gate_fwd}` | `deepseek.py:180`、`engram.py:134, :151` | **是**（`engram_layer_ids=[1,14]`） |
| 10 | `tile_kernels.transform.apply_rotary` | `layers/rotary_embedding.py:32` | **是**（模块级 import） |

- **非必经 / 特殊模式**：`schedule_mtp_varlen`、`compute_seqlens_k_zos`、`yoco_cp_boundary_fused`（`yoco_enabled(cfg)`
  才开，`v4_modules/yoco.py:14`）、`image_embed_ops/rgb_pad_to_patches`（多模态）、`prepare_cp_mirror`（CP>1）、
  `structure_output`、`detect_outlier_and_abort`（调试）、`random_sampling/fused_sample`（采样，可 Triton 化）。
- 结论：**需绕行**口径为"这 10 个入口要在 MUSA 上有等价实现或 Triton-MUSA 复刻"；因 `tilelang`/`tile_kernels`
  不可导入，"能否在 MUSA 上直接跑" **未核实**（缺包，非缺能力）。
