# DeepInfer CUDA/GPU 内核依赖扫描（MUSA 移植前置）

- 扫描对象：`/root/lvllm/data/refs/deepinfer`（git clone，提交 `8b16149`，只读，未 checkout/pull/修改）
- 目标平台：MUSA（MTT S5000，torch_musa + Triton-MUSA；无 CUDA runtime API / cutlass / CuTe / NVCC / flashinfer / deep_gemm 直用）
- 证据口径：每条结论附 `文件:行`；无证据者标「未核实」。路径均相对仓库根。
- 扫描时间：2026-12-11。仓库内无预编译 `.so`（`find -name '*.so'` 为空），无 CMakeLists（`find -name CMakeLists.txt` 计 0）。

## 0. 结论摘要

- 构建体系双平台：`DEEPINFER_ACCELERATOR=nvidia|ascend` 二值分派（`build.sh:5-11`），无第三平台入口；扩展名 `deepinfer._C` 由 `CUDAExtension` 或 `NpuExtension` 产出（`setup.py:38-72`）。
- `csrc/` 共 33 个文件、0 个 `.cu`：全部 `.cpp/.hpp`；CUDA 专有部分集中在 `csrc/cuda_utils.cpp`（driver/runtime API）与 `csrc/graph_timer/graph_timer_cuda.cpp`（cudaEvent/cudaGraph API）。
- Python 侧 `torch.cuda.*` 引用 492 处（`deepinfer/` + `deep_cluster/`）；平台分派只有 GPU/NPU 两态（`deepinfer/platform.py:14-16,222-227`），MUSA 默认落入 `PlatformGPU`。
- 第三方内核全部走 vendor 子模块源码编译（`scripts/build_vendor.sh:7-22`：DeepSelect/FlashMLA/DeepEP/DeepGEMM），6 个子模块目录在本树中均为空（未 init）。
- 无 flashinfer；有 flash-attn-4（仅 ViT 路径，`flash_attn.cute.interface`）；tilelang 0.1.15 为内核 DSL，已有 cuda/asc 双后端先例。

## 1. 构建系统

| 位置 | 内容 | MUSA 影响 |
|---|---|---|
| `build.sh:5-11` | `DEEPINFER_ACCELERATOR` 仅接受 `nvidia\|ascend`，其余 exit 1 | 需加 `musa` 分支或复用 nvidia 分支 |
| `build.sh:14` | `pip install -r requirements-${DEEPINFER_ACCELERATOR}.txt` | 需 `requirements-musa.txt` |
| `build.sh:18` | nvidia 分支强制 `nvidia-nccl-cu13==2.32.3` | MUSA 换 MCCL/torch_musa 通信 |
| `build.sh:22,25` | 依次跑 `scripts/build_vendor.sh`、`scripts/build.sh build` | 两条链都要 musa 变体 |
| `Makefile:3-19` | `build-nvidia/build-ascend`、`vendor-nvidia/vendor-ascend` 目标 | 同上 |
| `scripts/build.sh:11-14` | `PLATFORM_TAG="${DEEPINFER_ACCELERATOR:-nvidia}-$(uname -m)"`；build 目录 `build/<tag>` | tag 机制可容纳 `musa-x86_64` |
| `scripts/build.sh:18,24-28` | `python setup.py build`；`.so` 符号链接进 `deepinfer/_so/<tag>/` | 产物布局平台无关，可复用 |
| `scripts/build_vendor.sh:7-22` | `BUILD_TARGET=CUDA\|ASCEND`；`PACKAGES=(DeepSelect FlashMLA DeepEP DeepGEMM)`；安装名 `deep_select flash_mla deep_ep deep_gemm` | 4 个 vendor 包均需 MUSA 构建目标或替代 |
| `scripts/build_vendor.sh:30,49-50` | `git submodule update --init`（含递归）后逐包 `python setup.py bdist_wheel` | 依赖子模块可拉取 |
| `scripts/build_vendor.sh:46` | `DeepGEMM` 强制 `DG_FORCE_BUILD=1` | JIT 型 GEMM，源码编译 |
| `setup.py:8` | `from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CUDAExtension` | torch_musa 若无对应 cpp_extension 则需自写 BuildExtension |
| `setup.py:12,38-53` | `IS_NPU = accelerator_kind()=="ascend"`；NPU 走 `torch_npu.utils.cpp_extension.NpuExtension`，flags `-fopenmp -DWITH_NPU` | MUSA 可仿此模式新增第三分支 |
| `setup.py:17-19` | `-O2 -std=c++20`；`-D_GLIBCXX_USE_CXX11_ABI=1` 且 `assert torch._C._GLIBCXX_USE_CXX11_ABI` | mcc 必须匹配 CXX11 ABI |
| `setup.py:22-34` | `COMMON_SOURCES` 11 个 `.cpp`（pybind/engine/graph_timer），无 `.cu` | 平台无关，双后端共用 |
| `setup.py:55-57` | 非 NPU 路径要求 `CONDA_PREFIX` 或 `VIRTUAL_ENV`，否则 raise | 构建环境约束 |
| `setup.py:59-72` | `CUDAExtension`：追加 `csrc/cuda_utils.cpp`、`csrc/graph_timer/graph_timer_cuda.cpp`；`libraries=[pthread, cuda]`；`library_dirs=CUDA_HOME/lib64/stubs`（libcuda.so） | MUSA 分支需换 musa runtime 库与头文件路径 |
| `setup.py:79-88` | `install_requires` 读 `requirements.txt`；包 `deepinfer`、`deep_cluster` | — |
| `pyproject.toml:2-6` | build-requires：`ninja`、`setuptools>=77.0.3`、`torch>=2.7` | torch_musa 需 ≥ 对应版本 |
| `pyproject.toml:16` | `requires-python = ">=3.12"` | Python 约束 |
| `pyproject.toml:33` | pytest `--import-mode=importlib`（避免 collect 触发 `deep_gemm` 重 import） | 测试侧已缓解 |
| `README.md:47-51` | 先决条件：Linux、GCC>=13.0、Python 3.12、CUDA 13（NVIDIA）、CANN 9.2（Ascend） | GCC13/C++20 口径迁移到 mcc |
| `README.md:35-36` | 支持硬件：NVIDIA SM100、Ascend 950 | 上游口径无 SM90 以下承诺 |
| 全树 | 无显式 `-gencode arch=compute_*`/`TORCH_CUDA_ARCH_LIST`（grep 计 0） | arch 由 torch `CUDAExtension` 默认决定（torch 侧行为未核实） |

## 2. C++/CUDA 内核源码（`csrc/` 与 `tilelang_ops/`）

`csrc/` 33 文件、总 4835 行、0 个 `.cu`。CUDA 专有设施分布：

| 文件 | 作用 | CUDA 专有设施（文件:行） |
|---|---|---|
| `csrc/cuda_utils.cpp` | 设备内存分配/IPC/拷贝/stream 句柄，pybind 子模块 `cuda_utils` | `<cuda.h>`:9、`<c10/cuda/CUDAStream.h>`:8；`cudaIpcGetMemHandle`:56、`cudaIpcOpenMemHandle`:43、`cudaIpcCloseMemHandle`:16；driver API `cuMemAlloc`/`cuMemFree`:68-86；`cudaMemcpyAsync`:92；`at::cuda::getCurrentCUDAStream`:96；`torch::kCUDA`:47,82 |
| `csrc/cuda_utils.hpp` | 声明 + 设备分派 | `get_default_device()`：`torch::kCUDA` / `WITH_NPU` 时 `torch::kPrivateUse1`:27-33；`make_from_blob` 分派 `at_npu::native::from_blob`:38-45；`<torch_npu/...from_blob.h>`:10-12 |
| `csrc/asc_utils.cpp` | NPU 侧同接口实现 | `c10::DeviceType::PrivateUse1`:49,94；`cuda_copy_async` NPU 版:101 |
| `csrc/graph_timer/graph_timer_cuda.cpp` | CUDA Graph 内 event 计时探针 | `<cuda_runtime.h>`:5、`<c10/cuda/CUDAException.h>`:7；`cudaEventCreate/Record/Sync/Query/ElapsedTime`:12-40；`cudaGraphEventRecordNodeGetEvent`:53、`cudaGraphExecEventRecordNodeSetEvent`:58；`cudaGraphGetNodes` 遍历:68-77；读 python 对象属性 `raw_cuda_graph`/`raw_cuda_graph_exec`:63-64 |
| `csrc/graph_timer/graph_timer_asc.cpp` | NPU 侧计时实现 | 无 CUDA API（Ascend 路径） |
| `csrc/pybind.cpp` | 注册子模块 `cuda_utils`、`graph_timer` | :9-15 |
| `csrc/graph_timer/pybind.cpp` | 注册 `graph_timer` | — |
| `csrc/engine/*.cpp|hpp`（scheduler、sequence、zos、prepare_sample、input_metadata、block_manager、flops_estimator、outputs、process_output、mtp_varlen、pybind*） | 主机侧调度/采样/输入元数据；仅 torch tensor + pinned memory | `csrc/engine/utils.hpp:14` include `cuda_utils.hpp`（取 `get_default_device()`）；`prepare_tensor_input_base.cpp:8` `pinned_memory(true)`；`prepare_sample.cpp:83-88` pinned tensor。**无直接 CUDA API 调用**（grep 计 0） |
| `csrc/utils/{lockable,log,object_pool}.hpp` | 通用工具 | 无 GPU 依赖 |

`deepinfer/model_executor/layers/tilelang_ops/`（TileLang JIT 内核，Python 形态）：

| 位置 | 内容 | 证据 |
|---|---|---|
| `tilelang_ops/__init__.py` | 0 字节（空） | `wc -c` = 0 |
| `tilelang_ops/ops.py:13-15` | 后端分派：`PLATFORM.tilelang_ops_backend`（`"cuda"` 或 `"asc"`）importlib 动态加载后端包并 re-export `*_tl` 工厂 | `ops.py:15` |
| `tilelang_ops/ops.py:26-32` | `KernelUnavailableError`：后端缺内核时抛错，conftest 转测试 skip | — |
| `tilelang_ops/cuda/` | 30 个 `.py`，4968 行；`@tilelang.jit(target="cuda", ...)` 硬编码 | 显式 `target=` 的文件 14 个；例：`norm.py:12`、`candidate_blocks.py:10,128,175`、`dflash.py:9`、`fused_sample.py:12`、`get_kv_index.py:9,71`、`kv_index_cat.py:9` 均 `target="cuda"` |
| `tilelang_ops/cuda/flash_mla_utils.py:9-10` | `PassConfigKey.TL_DISABLE_WARP_SPECIALIZED`、`TL_DISABLE_SAFE_MEMORY_ACCESS`（SM90 系特性开关） | — |
| `tilelang_ops/cuda/norm.py:13-15` | `TL_DISABLE_DATA_RACE_CHECK` 等 pass config | — |
| `tilelang_ops/asc/` | 30 个 `.py`，7418 行；Ascend 后端先例（target 由 `TILELANG_DEFAULT_TARGET=ascend` 钉住，`platform.py:128`） | — |
| `tilelang_ops/{common,cache_common,random_sampling,...}.py`（顶层） | 后端无关的接口/共享模块，经 `ops` 分派消费后端内核 | 例 `fused_sample.py:10-12` import `ops` |

## 3. Python 侧 GPU 厂商耦合点

### 3.1 平台分派核心

| 位置 | 判定条件 / 内容 |
|---|---|
| `deepinfer/platform.py:14-16` | `PlatformEnum` 仅 `GPU`/`NPU` 两值 |
| `deepinfer/platform.py:55-58` | `PlatformGPU.tilelang_ops_backend = "cuda"`；`distributed_backend = "nccl"` |
| `deepinfer/platform.py:68,73` | `torch.cuda.cudart().cudaHostRegister / cudaHostUnregister`（host pin） |
| `deepinfer/platform.py:80-82` | `dist.ProcessGroupNCCL.Options()`；`config.max_ctas/min_ctas = envs.DEEPINFER_NCCL_NUM_SMS` |
| `deepinfer/platform.py:222-227` | `get_platform()`：`accelerator_kind()=="ascend"` → NPU，**否则一律 GPU**（MUSA 将落入此分支） |
| `deepinfer/platform.py:92-102` | NPU 路径：`ASCEND_RT_VISIBLE_DEVICES` → `CUDA_VISIBLE_DEVICES` 同步 |
| `deepinfer/platform.py:118,128` | NPU hack：`TORCH_NPU_DEVICE_CAPABILITY="9.0"`；`TILELANG_DEFAULT_TARGET="ascend"` |
| `deepinfer/platform.py:136` | `torch.npu.Stream.cuda_stream = property(...)`（cuda 命名兼容 hack 先例） |
| `deepinfer/__init__.py:10-25` | `_so_platform_tag()`：tag ∉ {nvidia, ascend} 时**缺省按 nvidia**（:22-23）；`.so` 目录 `deepinfer/_so/<tag>` 加入 `__path__`（:30-32） |
| `deepinfer/__init__.py:37-39` | `PYTORCH_NVML_BASED_CUDA_CHECK="1"`（提前初始化 CUDA 再失效 CUDA_VISIBLE_DEVICES 的注释口径） |
| `deepinfer/__init__.py:41-44` | `TORCH_SYMM_MEM_ALLOW_OVERLAPPING_DEVICES="1"`（EPLB symmem）；`CUDA_SCALE_LAUNCH_QUEUES="4x"` |
| `deepinfer/__init__.py:52-68` | `PLATFORM` 惰性 `__getattr__` 初始化 |
| `deepinfer/environ.py:101` | `DEEPINFER_ACCELERATOR` 默认 `"nvidia"` |
| `deepinfer/environ.py:108-109` | `DEEPINFER_NCCL_NUM_SMS`（默认 32）、`DEEPINFER_USERBUFFER_COMM_SMS` |
| `deepinfer/environ.py:154-157` | `DEEPINFER_ENFORCE_EAGER`、`DEEPINFER_CUDAGRAPH_BATCH_SIZE_INTERVAL`、DFLASH 对应项 |
| `deepinfer/environ.py:197-200` | `DEEPINFER_BATCH_INVARIANT`、`DEEPINFER_DISABLE_SYNC_GUARD`、`DEEPINFER_PROFILE_TORCH_CUDA_MEMORY` |
| `deep_cluster/hardware/device.py:18-25` | `accelerator_kind()`：ascend → nvidia → **cpu**（无 MUSA 探测） |
| `deep_cluster/hardware/device.py:151-157` | `get_bf16_tflops_limit()`：ascend=432；`is_sm_major_10()`→2500/2250；否则 `RuntimeError("unknown GPU type")` |
| `deep_cluster/hardware/device.py:160-165` | `is_sm_major_10()`：仅 nvidia 且 NVML compute capability major==10 |
| `deep_cluster/hardware/nvidia.py:19,47` | 探测 `/proc/driver/nvidia/gpus`（procfs/sysfs/device node） |
| `deep_cluster/hardware/nvidia.py:112-127` | `compute_capability()` 经 NVML `nvmlDeviceGetCudaComputeCapability`（ctypes） |
| `deep_cluster/hardware/ascend.py:61-62` | ascend 探测 `/dev/davinci_manager` 或 device node |

### 3.2 `_C` / `npu_ops` / `ve` / `distributed`

| 位置 | 判定条件 / 内容 |
|---|---|
| `deepinfer/_C/__init__.pyi:2-5` | 扩展子模块 `cuda_utils`、`engine`、`graph_timer`（名字即 CUDA 口径；实现见 §2） |
| `deepinfer/utils.py:54-67` | `from deepinfer._C import cuda_utils`：`export_ipc_tensor`/`import_ipc_tensor`（IPC 句柄，底层 cudaIpc*） |
| `deepinfer/utils.py:87,108,119-123` | `torch.cuda.get_sync_debug_mode()/set_sync_debug_mode()`；`forbid_cuda_sync()` 守卫 |
| `deepinfer/npu_ops/__init__.py:3-11` | `patch_imports`：`deep_select.interface→topk`、`flash_attn.cute.interface→_flash_attn_fwd`（NPU 替身先例） |
| `deepinfer/npu_ops/patch_imports.py:13` | hook `builtins.__import__` 实现模块名替身 |
| `deepinfer/npu_ops/vit_attn.py:5,9` | `import torch_npu`；`_flash_attn_fwd` NPU 实现 |
| `deepinfer/npu_ops/deep_select.py:4` | `from deep_select.interface import topk` |
| `deepinfer/ve/schema.py:50` | 模块级 `_mm_h2d_done_evt = torch.cuda.Event()` |
| `deepinfer/shared_memory.py:115-119,349` | `PLATFORM.pin_host_memory/unpin_host_memory`（GPU=cudaHostRegister，NPU=aclrt） |
| `deepinfer/distributed/shm_broadcast.py` | 无直接 `torch.cuda`（grep 计 0）；后端经 `PLATFORM.distributed_backend` |
| `deepinfer/timer.py:13,16,96-98` | `from deepinfer._C.graph_timer import ...`；`cuda_graph_timer.supported()` 返回 `PLATFORM.is_gpu` |
| `deepinfer/timer.py:122-123` | `torch.cuda.current_stream().cuda_stream`；`torch.cuda.graphs.is_current_stream_capturing()` |

### 3.3 worker / model_executor 热点（`torch.cuda.*` 全树 492 处，按文件归类）

| 位置 | 内容 |
|---|---|
| `deepinfer/worker/base.py:186-187` | `torch.device(f"cuda:{local_rank}")`；`torch.cuda.set_device` |
| `deepinfer/worker/base.py:111,217-231` | `torch.cuda.memory._record_memory_history`、`mem_get_info`、`memory_allocated`、`empty_cache` |
| `deepinfer/worker/cuda_graph_runner.py:34,79,95,100,113-114,124-125,137` | `torch.cuda.CUDAGraph/Stream/graph/stream`；`:124` `CUDAGraph(keep_graph=True) if PLATFORM.is_gpu else ...`（raw graph 供 C++ timer） |
| `deepinfer/worker/dflash_cuda_graph_runner.py:26,48,63-68,73` | 同上（DFLASH 投机路径） |
| `deepinfer/worker/model_runner.py:31-36,72-88` | cuda graph runner 装配；`use_cuda_graph = not DEEPINFER_ENFORCE_EAGER and ...` |
| `deepinfer/worker/runtime_config.py:49-51` | `TILELANG_CACHE_DIR`、`DG_JIT_CACHE_DIR`、`EP_JIT_CACHE_DIR` |
| `deepinfer/worker/runtime_config.py:56-57,63-66` | `import deep_gemm, tile_kernels`；`PLATFORM.is_gpu` → `deep_gemm.set_pdl(True)`、`tile_kernels.set_pdl(True)` |
| `deepinfer/model_executor/layers/attention_backend.py:2-3` | `from flash_mla import flash_mla_sparse_fwd, flash_mla_with_kvcache, fused_norm_rope_attn_rope_cast`；`flash_mla.flash_mla_interface.FlashMLASchedMeta` |
| `deepinfer/model_executor/layers/linear.py:3-4` | `import deep_gemm, tile_kernels` |
| `deepinfer/model_executor/layers/sampler.py:12`、`sampler_utils.py:4` | `from deep_select.interface import topk` |
| `deepinfer/model_executor/models/vision_encoder/vit.py:10,13-16` | `deep_gemm`；`flash_attn.cute.interface._flash_attn_fwd`（CuTe）；`tile_kernels` 三处 |
| `deepinfer/model_executor/models/v4_modules/mlp.py:14-19` | `deep_gemm`、`tile_kernels`、`deep_ep.EPBuffer/EPHandle/EventHandle/EventOverlap` |
| `deepinfer/model_executor/models/v4_modules/attn.py:11-12`、`hc.py:11-13`、`index_attn.py:10-12`、`engram.py:14`、`engram_metadata.py:8` | `deep_gemm`/`tile_kernels`/`deep_select.topk`/`deep_ep.EngramBuffer` |
| `deepinfer/model_executor/models/v4_modules/mhc_ops.py:6-14` | `deep_gemm.tf32_hc_prenorm_gemm`；`tile_kernels.config.is_ascend`；`tile_kernels.mhc.*` 8 个内核 |
| `deepinfer/model_executor/parallel_utils/parallel_state.py:4,82,94,99` | `import deep_ep`；`backend = PLATFORM.distributed_backend`；cpu_dp/cpu_cp 组 `backend="gloo"` |
| `deepinfer/model_executor/parallel_utils/userbuffer.py:7-8,12`、`cp.py:6` | `deep_ep.EngramBuffer/EPBuffer`；`deep_ep.BucketBuffer/BucketSession` |
| `deepinfer/model_executor/parallel_utils/nccl_memory.py:48` | `dist.get_backend(group) != "nccl"` 判定 |
| `deepinfer/hugging_face/parameters.py:59` | `tile_kernels.quant.batched_transpose_weight_sf`（FP8 权重） |
| `tests/`（4 文件含 `torch.cuda`；`pytest.mark.gpu` 2 处） | `tests/test_cuda_sync_guards.py`、`tests/models/test_eplb_policy.py`、`tests/models/test_ve_batch_invariant.py`、`tests/distributed/test_expert_shuffle.py` |

## 4. 第三方二进制 / 预编译依赖

`requirements.txt`（21 项，`setup.py:79-88` 读取为 install_requires）：

| 包 | 版本 | CUDA-only？ | 证据 |
|---|---|---|---|
| torch | 2.13.0+cu132（nvidia）/ 2.13.0+cpu（ascend） | nvidia wheel 是（`+cu132` 后缀） | `requirements-nvidia.txt:3`、`requirements-ascend.txt:3` |
| flash-attn-4 | 4.0.0b34 | 是（仅 nvidia requirements；且走 CuTe 接口） | `requirements-nvidia.txt:5`；`vit.py:13` `flash_attn.cute.interface` |
| nvidia-nccl-cu13 | 2.32.3 | 是 | `build.sh:18` |
| torch-npu | 2.13.0rc1 | Ascend-only | `requirements-ascend.txt:4` |
| tilelang | 0.1.15 | 否（有 target 机制与 asc 后端） | `requirements.txt:16`；`platform.py:128`；`tilelang_ops/asc/` |
| tile-kernels | 2.1.0 | 未核实（pip 包无源码；含 `tile_kernels.config.is_ascend` 判定） | `requirements.txt:17`；`mhc_ops.py:7` |
| xgrammar | 0.2.2 | 未核实（结构化输出 C++ 扩展） | `requirements.txt:20`；`structure_output/compiler.py:6-7` |
| transformers | 4.50.0 | 否 | `requirements.txt:19` |
| tokenizers 0.21.4 / safetensors 0.8.0 / einops 0.8.2 / huggingface_hub 0.36.2 / numpy 2.3.5 / orjson 3.11.7 / pillow 11.3.0 / posix_ipc 1.3.2 / psutil 7.2.2 / pybind11 3.0.1 / pyzmq 27.1.0 / requests 2.32.5 / scipy 1.17.0 / sympy 1.14.0 / tabulate 0.9.0 / tqdm 4.67.3 / ninja 1.13.0 | — | 否（CPU/通用） | `requirements.txt:1-21` |

`requirements-dev.txt`：clang-format、execnet、pybind11-stubgen、pytest、pytest-xdist、ruff、tree-sitter、tree-sitter-cpp、matplotlib、fastapi、uvicorn —— 均 CPU（`requirements-dev.txt:3-24`）。

vendor 源码编译包（`scripts/build_vendor.sh:10-11`，wheel 名 `deep_select flash_mla deep_ep deep_gemm`）：

| 包 | 上游 | CUDA-only？ | 证据 |
|---|---|---|---|
| FlashMLA | deepseek-ai/FlashMLA | 是（CUDA 目标构建；内部细节未核实——子模块空） | `.gitmodules:4-6`；`build_vendor.sh:9`；消费点 `attention_backend.py:2` |
| DeepGEMM | deepseek-ai/DeepGEMM | 是（同上；`DG_FORCE_BUILD=1` JIT） | `.gitmodules:10-12`；`build_vendor.sh:46`；消费点 `linear.py:3` 等 |
| DeepEP / DeepEP-Ascend | deepseek-ai/DeepEP(-Ascend) | CUDA 版是；Ascend 版为 NPU 路径 | `.gitmodules:7-9,13-15`；消费点 `parallel_state.py:4` 等 |
| DeepSelect / DeepSelect | deepseek-ai/DeepSelect | CUDA 版是；构建目标变量 `DEEP_SELECT_BUILD_TARGET_PLATFORM` | `build_vendor.sh:34`；消费点 `sampler.py:12` |

flashinfer：未出现（全树无 import，grep 计 0）。cutlass/CuTe：仅经 flash-attn-4 的 `flash_attn.cute.interface` 间接引入（`vit.py:13`）。

## 5. 第三方子模块（`.gitmodules`）

| 路径 | URL | 目录状态 |
|---|---|---|
| `vendor/DeepSelect` | github.com/deepseek-ai/DeepSelect.git | 空（0 文件） |
| `vendor/FlashMLA` | github.com/deepseek-ai/FlashMLA.git | 空 |
| `vendor/DeepEP` | github.com/deepseek-ai/DeepEP.git | 空 |
| `vendor/DeepGEMM` | github.com/deepseek-ai/DeepGEMM.git | 空 |
| `vendor/DeepEP-Ascend` | github.com/deepseek-ai/DeepEP-Ascend.git | 空 |
| `vendor/DeepGEMM-Ascend` | github.com/deepseek-ai/DeepGEMM-Ascend.git | 空 |

证据：`.gitmodules:1-18`；`ls -A vendor/*/ | wc -l` 全部为 0（本克隆未 `submodule update --init`）。

## 6. Top-N 移植风险（改造成本 × 是否阻塞首次启动）

| # | 风险 | 证据 | 成本 | 阻塞启动？ |
|---|---|---|---|---|
| 1 | `torch.cuda.*` 硬编码 492 处：`torch.device(f"cuda:{rank}")`、`set_device`、`CUDAGraph/Stream/Event`、`cudart()`、`mem_get_info`、sync debug mode | §3.3；`worker/base.py:186-187`；`timer.py:122-123` | 高（全树替换或 torch_musa cuda 别名层 + 逐 API 核对） | 是（worker 初始化即触发） |
| 2 | 四个 vendor CUDA 内核包：flash_mla（注意力主路径）、deep_gemm（linear/MoE/HC/MHC）、deep_ep（EP/通信缓冲）、deep_select（采样/index topk），均无 MUSA 变体，需 Triton-MUSA 重写或替身 | §4；`attention_backend.py:2`；`mlp.py:14-19`；`parallel_state.py:4`；`sampler.py:12` | 最高（4 套内核 + JIT 缓存链 `runtime_config.py:49-51`） | 是（模型构建期 import） |
| 3 | `deepinfer._C` 扩展：`CUDAExtension` + 链 `cuda` 库 + `CUDA_HOME/lib64/stubs` libcuda；`cuda_utils.cpp` 用 driver API（cuMemAlloc/cudaIpc*）与 `c10/cuda/CUDAStream.h`；`graph_timer_cuda.cpp` 用 cudaEvent/cudaGraph 节点 API | `setup.py:59-72`；`cuda_utils.cpp:8-9,43,56,92,96`；`graph_timer_cuda.cpp:5,20,53,58` | 高（MUSA driver API 对应物 + BuildExtension 第三分支） | 是（`import deepinfer` 即加载 `_C`，`_C/__init__.pyi:2-5`） |
| 4 | 平台探测只有 ascend/nvidia/cpu：`accelerator_kind()` 对 MTT S5000 返回 "cpu"，`_so_platform_tag` 缺省回落 "nvidia"（`__init__.py:22-23`）；`get_bf16_tflops_limit` 对未知 GPU raise（`device.py:157`）；NVML compute capability（`nvidia.py:112-127`） | §3.1 | 中（新增 musa 探测分支 + MUSA 工具链信号） | 是（决定 `.so` tag 与 Platform 类） |
| 5 | tilelang 内核后端：`tilelang_ops/cuda/` 30 文件硬编码 `target="cuda"`（14 处显式），pass_configs 含 SM90 系开关；tilelang 0.1.15 对 MUSA target 支持未核实；asc 后端是先例 | §2；`norm.py:12`；`flash_mla_utils.py:9-10`；`platform.py:128` | 中高（30 内核重定向 + tilelang-MUSA 验证） | 是（`ops.py:15` 启动期 import 后端包） |
| 6 | `PlatformGPU` 宿主内存与通信选项：`torch.cuda.cudart().cudaHostRegister/Unregister`（`platform.py:68,73`，`shared_memory.py:119` 启动期调用）；`ProcessGroupNCCL.Options().config.max_ctas/min_ctas`（`platform.py:80-82`） | §3.1 | 中（musaHostRegister 对应物 + MCCL pg options） | 是（shm 初始化） |
| 7 | NCCL 后端字符串耦合：`distributed_backend="nccl"`（`platform.py:58`）、`nccl_memory.py:48` 精确匹配、`DEEPINFER_NCCL_NUM_SMS`（`environ.py:108`）、`parallel_state.py:82,94` | §3.1/3.3 | 中（torch_musa 分布式后端名核对；单卡可绕） | 多卡阻塞，单卡否 |
| 8 | CUDA Graph 栈：`cuda_graph_runner.py`、`dflash_cuda_graph_runner.py`、`timer.py` + C++ `graph_timer_cuda.cpp`（`cudaGraphExecEventRecordNodeSetEvent` 等 MUSA 未必有）；`keep_graph=True` 仅 GPU 分支（`cuda_graph_runner.py:124`） | §3.3；§2 | 高 | 可降级：`DEEPINFER_ENFORCE_EAGER`（`environ.py:154`，`model_runner.py:73`）⇒ 非硬阻塞 |
| 9 | flash-attn-4 的 `flash_attn.cute.interface._flash_attn_fwd`（CuTe/CUTLASS），仅 ViT 路径；NPU 已有 patch_imports 替身先例 | `vit.py:13`；`npu_ops/__init__.py:9`；`patch_imports.py:13` | 中 | 仅多模态阻塞，纯文本否 |
| 10 | 构建工具链：C++20 + `_GLIBCXX_USE_CXX11_ABI=1` assert（`setup.py:17-19`）、`CONDA_PREFIX/VIRTUAL_ENV` 必需（`setup.py:55-57`）、GCC>=13（`README.md:48`）、`CUDA_HOME` stubs（`setup.py:70`）、ninja（`pyproject.toml:3`） | §1 | 中（mcc 工具链对齐，一次性的） | 是（构建期） |
| 11 | NVML/procfs 探测与 `PYTORCH_NVML_BASED_CUDA_CHECK=1`（`__init__.py:39`）、`is_sm_major_10`（`device.py:160-165`）、`get_bf16_tflops_limit`（`device.py:151-157`） | §3.1 | 低中 | 随风险 4 一并处理 |

## 7. 判定「阻塞首次启动」的前 5 条

1. 风险 2（vendor 四内核包 import 链：flash_mla / deep_gemm / deep_ep / deep_select）。
2. 风险 3（`deepinfer._C`：CUDAExtension、libcuda stubs、driver API、cudaGraph timer）。
3. 风险 1（`torch.cuda.*` 492 处与 `device("cuda:N")`，worker init 即触发）。
4. 风险 4（`accelerator_kind()`/`_so_platform_tag` 平台探测无 MUSA 分支）。
5. 风险 5（`tilelang_ops` cuda 后端 `target="cuda"` 与 tilelang-MUSA 可用性）。

紧随其后：风险 6（`cudaHostRegister` + NCCL pg options，shm 初始化路径）。

## 8. 未核实清单

| 项 | 原因 |
|---|---|
| FlashMLA/DeepGEMM/DeepEP/DeepSelect 内部 CUDA 依赖明细 | 6 个子模块目录为空，未 init（§5） |
| tilelang 0.1.15 是否支持 MUSA target | pip 包，树内无源码；asc 先例仅证明 target 机制存在 |
| tile-kernels 2.1.0 / xgrammar 0.2.2 / flash-attn-4 内部实现 | pip 包，树内无源码 |
| torch `CUDAExtension` 缺省 arch 行为（树内无显式 gencode） | 属 torch 侧行为 |
| torch_musa / Triton-MUSA / mcc 对 cudaGraph、cudaIpc、cuMemAlloc、cudaHostRegister 的对应支持 | 超出本树扫描范围 |
| `deep_cluster/topology/bind.py` | grep `nvml\|cuda\|torch` 计 0，纯 libnuma（`bind.py:27-30`），未逐行读 |