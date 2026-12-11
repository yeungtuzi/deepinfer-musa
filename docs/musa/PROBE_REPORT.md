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
  探测块里 `#ifdef __GLIBCXX_USE_CXX11_ABI` 给出的是 0，但同 TU 的 `#ifdef _GLIBCXX_USE_CXX11_ABI`
  回显 `abi_macro = "1"` —— 以带下划线的实测宏值为准：**用 `-D_GLIBCXX_USE_CXX11_ABI=1` 编译时该宏确为 1**。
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

## PRB-09 tilelang / tile_kernels 必经子集 —— 【需绕行】

- 来源：源码静态追踪（`deepinfer/model_executor/**`），**未做运行时验证**（容器内 `tilelang` `find_spec`=False，
  `tile_kernels` `ModuleNotFoundError` ⇒ 推断：MUSA 上这两个包当前**不可导入**）。

### 9.1 硬性事实
- 按任务约定脚本名为 `scripts/probes/probe_musa_runtime.py`（≤200 行）。实际落地拆成三份以控制单文件规模：
`probe_runtime_a.py`（PRB-03/04/05）、`probe_runtime_b.py`（PRB-06/07/08）、`probe_runtime_c.py`（PRB-12 延迟矩阵）；
PRB-09 为纯静态追踪，结论直接写在本报告（可复现命令见 9.1 的 `grep` 口径）。三份脚本均为 `docker exec -d` 后台启动、
输出落 `notes/probe_raw_{a,b,prb12}.log`。`probe_musa_runtime.py` 未创建。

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
- 结论：**需绕行**。判据有两层：① 清单本身已由源码钉死（10 个入口，其中 8 个是 1017 默认 decode 必经）；
  ② 运行时可行性**未核实**——`tilelang`/`tile_kernels`/`deep_gemm` 在容器内 `find_spec` 全 False，
  且 `ops.py` 无 musa backend（`platform.py:57` 只有 `"cuda"`），所以这 10 个入口在 MUSA 上必须
  用 Triton-MUSA 复刻或提供等价实现。这是 T4/T5 的输入清单。

## PRB-12 拓扑与 MCCL 延迟（重点）—— 【需绕行】

### 12.1 实测延迟矩阵（`all_reduce`，world ∈ {2,4,8} × 载荷 ∈ {5K,64K,256K,1M}）

- 来源：实测，`notes/probe_raw_prb12.log`，脚本 `scripts/probes/probe_runtime_c.py`。
- 口径：每 cell = 100 次 AR；设备张量在计时循环**外**创建；每次 AR 夹一对 `Event(enable_timing=True)`，
  循环后 `synchronize()` 一次再取 `elapsed_time`；报中位数与 p10/p90。全矩阵单轮 wall < 1 s（EXIT=0）。
  后端 `mccl`，rank↔musa:N 一一对应，host=`worker32093` 容器 `deepinfer-musa`。
- 初版脚本（每次 AR 后 sync）被**丢弃**：中位 81–85 µs 但 min 45 µs、max 150 ms，且 world=2 跑 3 分钟未出完
  ⇒ 单次 sync 的主机往返把 per-AR 结构抹平，改批量计时后重测（下表）。

| world | 5 KiB | 64 KiB | 256 KiB | 1 MiB | p10/p90（5 KiB）|
|---|---|---|---|---|---|
| 2 | **65.8** | 63.9 | 83.4 | 82.9 | 59.8 / 87.7 |
| 4 | **76.0** | 70.8 | 72.7 | **130.5** | 59.6 / 81.8 |
| 8 | **131.0** | 108.5 | 127.9 | **224.0** | 102.7 / 149.0 |

（单位 µs/AR，中位数；完整 p10/p90/min/max 见原始日志。）

- **拓扑实测（host `worker32093`，容器外）**：`mthreads-gmi topo -m` 显示 8 卡**两两之间全部为 `MT2` 链路**
  （GPU0–3 在 NUMA0，GPU4–7 在 NUMA1；`mthreads-gmi -q` 全部 `MPC Capable: YES`、PCIe Gen5 ×16、
  PCI bus `03:00.0`→`e3:00.0` 依次递增）。⇒ **8 卡是单机全互联 P2P 卡组，不是纯 PCIe 环**。
  ⇒ 正确的观测是：**world 8 的 all_reduce 只比 world 4 慢 1.72×**（131.0/76.0），而 world 4/world 2 = 1.15×——
  规模翻倍带来的延迟增长是亚线性的，这与"有 P2P fabric 组成 ng=8 的 ring/tree 组"一致。
  旧稿里"PCIe 环 7 跳"的推算是错的（已废止）。
- **与 xiaotu-sglang 参照的差异（需注意口径不同）**：其 TP=4 报 40.5–53.5 µs/AR（MCCL 2.30.4），
  本机 TP=4 报 70.8–76.0 µs/AR（MCCL **2.3.0**，`/usr/local/musa/bin/mccl_version`：
  `release_musa_5.1.0_s5000`，commit `d47b09e`；SONAME `libmccl.so.2.28.9`）。
  差异 1.3–1.9×，**原因未核实**（版本、是否走 userbuffer/LSA 内核、SM 数、是否 pinned 都可能是变量）；
  本表口径是 `torch.distributed.all_reduce`（无 DeepEP userbuffer），因此**不能**直接与 LSA AR 内核数字比。

### 12.2 静态清点：每步集合通信次数

**结论先行（源码）**：DeepInfer 的 "TP" 不是 tensor parallel ——
`deepinfer/config.py:150-180` `ParallelConfig` 的字段只有 `data_parallel_size / context_parallel_size /
expert_parallel_size / engram_parallel_size`，`model_parallel_size = context_parallel_size`（`:170`），
`entrypoints/llm.py:59` 暴露的也只有 `expert_parallel_size`。**world size = max(CP×DP, engram_parallel_size)**（`config.py:172`），
且 `_verify_args`（`:176-180`）断言 `(CP×DP) % EP == 0`。⇒ 所谓 "TP=8" 在本框架里对应
**CP=8/DP=1 或 DP=8/CP=1 的合法组合**，其每步通信形态完全不同（见 12.3 判据）。

| # | 通信 | 位置（文件:行） | 频次（decode 步） | 1017 生效条件 |
|---|---|---|---|---|
| 1 | `EPBuffer.dispatch`（DeepEP all-to-all，含 `deep_ep` buffer） | `v4_modules/mlp.py:578` → `:469` | **每 MoE 层 1 次** | 必经（默认推理），EP>1 |
| 2 | `EPBuffer.combine`（DeepEP all-to-all） | `v4_modules/mlp.py:604` → `:501` | **每 MoE 层 1 次** | 同上 |
| 3 | `dist.all_reduce(MAX)` 调度收尾 | `engine/llm_engine.py:677` | 每步 1 次（**仅在 `dp_group.size()>1`**） | DP>1 |
| 4 | `dist.all_reduce` EPLB 专家计数 | `model_executor/eplb/__init__.py:254` | 每 `DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL` 步 1 次（`:102-110` 窗口约束） | EPLB 开 |
| 5 | `userbuffer.cp.all_gather`（CP 镜像） | `v4_modules/attn.py:61, :450, :943`；`yoco.py:73`；`deepseek.py:243` | CP>1 时每 attn 层 1–3 次 | **CP>1**（prefill 为主，`:170` 是 `is_prompt` 条件） |
| 6 | `dist.all_gather_into_tensor` engram | `v4_modules/engram.py:100` | engram 层 2 层 ×1 | `engram_layer_ids=[1,14]` |
| 7 | `dist.all_reduce(SUM)` 显存块协商 | `worker/base.py:265` | 启动期 1 次 | 非每步 |
| 8 | `dist.all_reduce` 图批 profile 预热 | `worker/model_runner.py:621` | 启动期 | 非每步 |
| 9 | `dist.all_reduce` group 预热 | `parallel_state.py:187` | 启动期 | **MUSA 上会被过滤掉**（见 PRB-08） |

**MoE 层数**（1017 配置，`/data/models/.../config.json` text_config）：`num_hidden_layers=40`，
`num_nextn_predict_layers=3` ⇒ 主干 40 + MTP 3 = **43 个 MoE 层**
（`deepseek.py:310` `num_moe_layers = num_layers + num_mtp_moe_layers`；1017 无 `moe_layer_freq`/`first_k_dense` 键，
即每层皆 MoE；`deepseek.py:312-316` 取 `self.model.layers` 全体 + `MTP_module.moe_layer_list()`）。
⇒ **每个 decode 步的 all-to-all 次数 = 2 × 43 = 86 次**（dispatch + combine），外加 1 次 DP 收尾 AR（DP>1 时）。
> 与 xiaotu-sglang "每步 98 次 AR" 的口径不同（它统计的是 TP 组 all-reduce，本框架 decode 主路径是
> DeepEP all-to-all 而非 AR）—— 两者不可横向比较。

### 12.3 步时模型表

`decode_step ≈ N_comm × L_comm + T_compute`，`L_comm` 取 12.1 中位数（5 KiB 量级的 decode 元数据包）。

| world | N_comm/步（源码） | L_comm（实测 5 KiB） | 通信项/步 | 单步计算量（推断） | 结论 |
|---|---|---|---|---|---|
| 2 | 86×all-to-all（EP2）+ 0 AR（DP=1 无 `:677`） | 65.8 µs | **≈ 5.66 ms** | 475 GiB fp8/fp4 权重 / 2 卡 ≈ 每步读 ~237 GB≈ 数十 ms 量级 | 通信不主导 |
| 4 | 86（EP4）+ 0–1 AR | 76.0 µs | **≈ 6.54 ms** | 每卡 ~119 GB 权重 ⇒ 计算项随带宽下降 | 通信占比上升，仍未主导 |
| 8 | 86（EP8）+ 0–1 AR | 131.0 µs | **≈ 11.27 ms** | 每卡 ~59 GB 权重 | **余量最小的线**；all-to-all 有效载荷远超 5 KiB ⇒ 131 µs 是**下界**；但卡间是 MT2 全互联，增长亚线性 |

- **计算项一律标"推断"**：本探针不测 GEMM（属 T4/T5 范围），单步计算量以权重读取量级给出，仅用于判断
  "通信是否主导"，不作为性能预测。
- 若把 `N_comm` 换成"CP=8 每 attn 层 1–3 次 all_gather"（`:61,:450,:943`），则 40 层 × 2 次 ≈ 80 次
  **更大载荷**的 all_gather（KV/隐藏层），按 256 KiB 行（127.9 µs）估 ⇒ **≈ 10.2 ms**，与 EP8 同量级。
  两种 "TP=8" 解释下通信都在 10 ms 量级。

### 12.4 决策建议

1. **TP=8 是否被 AR 延迟主导：否（按源码语义）。** 本框架 decode 主路径是 DeepEP all-to-all
   （`mlp.py:469/501`），`all_reduce` 只在 DP>1 的调度收尾出现（`llm_engine.py:677`，每步 1 次）。
   因此"AR 延迟"不是 TP 线的决定性变量；决定性的变量是 **DeepEP all-to-all 在 MUSA/PCIe 上的实现**（PRB 未覆盖，`deep_ep` 容器内 `find_spec=False`）。
2. **8 卡可行性的真实门禁 = DeepEP 等价物**，不是 MCCL AR。首轮应先把 EP8 换成
   "MCCL all-to-all / 两次 all_reduce 的 dispatch-combine 近似"并测出 DDR 型 all-to-all 延迟，
   再定 8 卡；在此之前 8 卡唯一可靠结论是 **5 KiB all_reduce 131 µs（1.7× 于 4 卡）**。
3. **回退线判据（可判定的数字）**：
   - **TP=4 保留（判据已越线 ⇒ 需在本轮预算里重点验证）**：若 EP8 的每步通信时间 > 1.5 × EP4，
     则回退 4 卡（DP=2×EP2 或 DP=1×EP4）。**12.1 实测 AR 比 = 131.0 / 76.0 = 1.72 > 1.5**，
     ⇒ 在 AR 口径下"8 卡不如 4 卡"的判据已经触发；但 decode 主路径是 all-to-all 而非 AR，
     该结论**只在 all-to-all 与 AR 同比例时成立**，而这一点**未核实**（`deep_ep` 不可用）。
     先用 `scripts/probes` 里同一矩阵测 MCCL all-to-all（补 `probe_runtime_c.py --op alltoall`，本轮未实现）。
   - **TP=2 + 混合驻留**：当 4 卡也超时，用 DP=2 组（`world=2` 实测 65.8 µs）承载主干 + CPU/分块加载 MTP，
     判据 = 单卡显存放不下 43 层 MoE 权重但 2 卡放得下。
   - **嫁接 LSA AR 内核**：只在"每步确有大批量 AR"（即改为 CP=8 形态）时才有意义；本框架那一路是
     `userbuffer.cp.all_gather`（`attn.py:61`），不是 AR ⇒ 嫁接点应是对 **userbuffer Cp 类**换实现，
     不是 LSA AR 内核。判据 = CP>1 分支实测的 all_gather 延迟 > 127.9 µs（256 KiB @world=8）。
4. **门禁（建议写入 `scripts/gates/`）**：`preflight_tp.sh` 在启动前跑 `probe_runtime_c.py` 的单 world 子集，
   若目标 world 的 5 KiB 中位 > 150 µs（现状 131 µs × 1.15 余量）则拒绝 8 卡并打印回退建议。

### 12.5 未核实
- `deep_ep` 在 MUSA 上的可用性与 all-to-all 延迟（容器内不可导入）。
- MCCL 2.3.0（本机，5.1.0 线）与 xiaotu-sglang 2.30.4（5.2 线）的 1.3–1.9× 差距来源。
- `MT2` 链路的具体带宽（该卡组的实测 P2P 带宽，`mthreads-gmi` 只给拓扑等级不给速率）。
