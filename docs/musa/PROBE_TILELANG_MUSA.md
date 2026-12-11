# PROBE_TILELANG_MUSA —— tilelang 0.1.15 MUSA 目标探针（PRB-16）

- 2026-12-12，容器 `deepinfer-musa` @ worker32093；venv `/h/deepinfer-musa/.venv`：tilelang **0.1.15**、torch 2.9.1 + torch_musa 2.9.1。
- 探针 `scripts/probes/probe_tilelang_musa.py`（246 行；只读；每个 target 变体置子进程以捕 SIGABRT）；原始日志 worker `notes/probe_tilelang_musa.log`（EXIT=0）。
- 环境：`source scripts/env_musa.sh` ⇒ `MUSA_HOME=/usr/local/musa`、`CUDA_HOME`/`CUDA_PATH` 清空（tilelang 实测 `CUDA_HOME=''`：无 /usr/local/cuda、PATH 无 nvcc）、`MUSA_VISIBLE_DEVICES=0..7`；`torch.cuda.is_available()=False`、`torch.musa.is_available()=True`（8 × MTT S5000，79.9 GiB/卡）。

## 结论：**B —— tilelang 0.1.15 不支持 MUSA 目标**

7 个 target 变体（§2）全部败于目标解析/编译阶段，**零产物**，数值对拍 N/A。缺失项（各带出处）：

1. **无 target 字符串**：`determine_target("musa")` ⇒ `AssertionError: Target musa is not supported...`（`tilelang/backend/target.py:98-108`）；`determine_target({"kind":"musa"})` ⇒ 同类（:92-97）—— vendored TVM 无 musa kind。
2. **无 detector / normalizer**：注册表仅 detectors={cuda, hip, ascend, metal}、normalizers={cuda, cutedsl, hip, metal, ascend, asc}；注册点 `cuda/target.py:168-170`、`rocm/target.py:149-150`、`metal/target.py:92-93`、`ascend/target.py:57-59`。无 musa 注册；det:hip/ascend/metal/llvm 四值均通过（hip 返回 str `'hip'`，附 stderr "ROCm not detected, using default gfx900"）⇒ 注册机制完好，唯独缺 musa。
3. **无后端**：包顶层只有 `cuda/ ascend/ rocm/ metal/ webgpu/ cpu/` 目录；全包 `grep -i "musa|mtgpu|mp_31"` = **0 命中 / 1137 个 .py**；`lib/` 仅 libstub_{ascendcl,cuda,cudart,hip,hiprtc,nvrtc}.so + libtilelang/libtvm_*，无 musa stub，strings 亦无 musa。
4. **TVM target kinds**（实测 `Target.list_kinds()`）：ascend, llvm, cuda, nvptx, opencl, metal, hip, webgpu, test, rocm, vulkan, c, hexagon, ext_dev, composite —— 无 musa。
5. **cuda 路径在本机亦不通**：`target="cuda"` / `TILELANG_DEFAULT_TARGET=cuda` ⇒ **SIGABRT rc=-6**，首行 `TileLang Error: cudart symbols not found. Make sure PyTorch with CUDA is installed before using TileLang.`（串在 `lib/libstub_cudart.so`；.py 无 libstub 引用 ⇒ C++ 侧加载）。**`CUDA_HOME=/usr/local/musa` 后仍 rc=134 同报错** ⇒ 卡在 cudart 符号解析（torch 侧无 libtorch_cuda 符号），非 toolkit 路径；tilelang 亦不读 MUSA_HOME（第 3 条 0 命中）。
6. **`target="auto"`** ⇒ `ValueError: No registered target detector found an available target.`（四 detector 全返回 None：无 torch.cuda / 无 nvcc / 无 CANN / 无 metal）。
7. **llvm 兜底亦断**：elementwise ⇒ `ValueError: Cannot find global function target.build.llvm`；matmul（T.gemm）⇒ `InternalError: ... The layout for fragment Cl can not be inferred correctly` ⇒ gemm 布局推断亦 cuda-only；CPU 兜底不可用（移植纪律 §2.1 本就禁 CPU 收尾）。

## §2 构造尝试（elementwise 4096 fp16；matmul 64×64×64 fp16→fp32，T.gemm）

| 变体 | 结果（首行报错 / rc） |
|---|---|
| `target="cuda"` | rc=-6：`TileLang Error: cudart symbols not found...` |
| `CUDA_HOME=/usr/local/musa` + `target="cuda"` | rc=134：同上（改指向不救） |
| `target="musa"` | `AssertionError: Target musa is not supported...` |
| `target={"kind":"musa"}` | `AssertionError: Target {'kind': 'musa'} is not supported...` |
| `TILELANG_DEFAULT_TARGET=musa`（jit target=None） | 同 `"musa"` —— env 通道本身有效（`env.py:410,510-519`；`jit/__init__.py:116-118`） |
| `TILELANG_DEFAULT_TARGET=cuda` | rc=-6（同 `target="cuda"`） |
| `target="llvm"` | mm：fragment Cl 布局推断失败；ew：缺 `target.build.llvm` |
| `target="auto"` | `ValueError: No registered target detector...` |

⇒ 无任何变体产出可运行 kernel；**与 torch 对拍 N/A**（上游 30 文件在 NV 上以 `target="cuda"` 编译属既有事实，非本探针测量）。
附带坑（第 1 轮）：探针脚本带 `from __future__ import annotations` 时全变体报 `TypeError: Forward references must evaluate to types. Got buffer.` —— tilelang 0.1.15 的 prim_func 签名要求 eager 求值；仓库 ops 文件均不带该 import，本机新写 tilelang 代码同此。

## §3 与 torch_musa 的衔接

未达（无编译产物可喂）。静态证据：`JITKernel.__call__(*args, **kwds)` 直通（`jit/kernel.py:206`），`jit/kernel.py` 全文件无 `stream` 串 ⇒ 调用面无 stream 参数；`ma_offload` 在 torch_musa / tilelang / tile_kernels 的 .py 中均未找到（torch_musa 仅 FSDP `cpu_offload` kwarg，如 `torch_musa/distributed/_state_dict_utils.py:80`）。musa 张量指针可否直吃 = 未核实（依赖产物存在）。

## §4 tilelang_ops 影响 —— PRB-09 §9.2 十必经入口

- 现状：`PlatformMusa.tilelang_ops_backend="musa"`（`deepinfer/platforms/musa.py:43`）⇒ `tilelang_ops/ops.py:15` import `tilelang_ops.musa`，**该目录不存在**（仅 `cuda/`、`asc/`）⇒ ModuleNotFoundError。
- 反事实（若 A 成立）：cuda/ 30 文件中 28 个带 `@tilelang.jit`，其中 **18 个显式 `target="cuda"`**（可 sed），**10 个无 target**（跟随 `TILELANG_DEFAULT_TARGET`，零改动）；但前提是上游 tilelang 补 musa detector + backend + codegen，非本仓库单方可成。`asc/` 为先例：`target="ascend"`（`asc/candidate_blocks.py:8`）对应 tilelang 内置 ascend 后端。
- 结论：#1–#7（`tilelang_ops.*`：gather_tl / load_paged_kv_cache_tl / store_kv_cache_tl / kv_index_cat_tl / fused_transform_tl / compress_*_tl / candidate_blocks_tl+convert_kv_index_tl；PROBE_REPORT.md:133-145）在 MUSA 上无 tilelang 路径 ⇒ **手写替身（Triton-MUSA 或 torch 组合）为唯一选项**；#8（`per_token_cast`）/ #10（`apply_rotary`）已由 T11a `tile_kernels_shim.py`、#9（engram×3）已由 T11b `tile_kernels_mhc_shim.py` force 覆写覆盖（均 worker 已 commit）。真 tile_kernels 包同病：musa 0 命中，`config.get_device_num_sms()` 走 `torch.cuda.get_device_properties`（`tile_kernels/config.py:40-46`；`get_device()` 仅 'npu'/'cuda'，:30-31）。
- 余险：上游 tilelang 若日后加 musa 后端，18+10 文件可近零成本收回；替身清单以 PRB-09 §9.2 + CONTRACT_SPEC.md §6 为锚，不重复展开。
