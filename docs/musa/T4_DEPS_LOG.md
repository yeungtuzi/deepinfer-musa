# T4_DEPS_LOG —— Python 3.10 / torch 2.9.1 垫片与依赖固化

- 容器 `deepinfer-musa` @ worker32093，CPython 3.10.12，torch 2.9.1 + torch_musa 2.9.1+e4d7093，venv `/h/deepinfer-musa/.venv`（system-site、无 pip，pip 26.3 回退系统）。
- 依据：`PROBE_PY_TORCH.md`（T2）、`DEP_ACQUISITION.md`（T4a）。索引 tuna（容器可达）。
- 标注：**实测**=本轮容器内；**源码**=包元数据/上游仓库；**推断**=未直接验证。

## 1. 依赖逐项（最终态，实测）

| 包 | 版本 | 来源 | 判据 |
|---|---|---|---|
| einops | 0.8.2 | tuna wheel | `import einops` ok |
| posix_ipc | 1.3.2 | tuna cp310 wheel | `import posix_ipc` ok |
| pyzmq | 27.1.0 | tuna cp310 wheel（自带 libzmq） | `import zmq` ok |
| orjson | 3.11.7 | tuna cp310 wheel | `import orjson` ok |
| xgrammar | 0.2.2 | tuna cp310 wheel | `import xgrammar` ok（需 apache-tvm-ffi≤0.1.12，见 §3） |
| tilelang | 0.1.15 | tuna cp39-abi3 wheel | `import tilelang` ok（需 apache-tvm-ffi≤0.1.12，见 §3） |
| tile-kernels | 2.1.0 | `--ignore-requires-python --no-deps` | `import tile_kernels` ok |
| numpy | **1.23.5** | 系统 site（保持） | 见 §2 |
| torch / torch_musa | 2.9.1 / 2.9.1+e4d7093 | 镜像自带，未动 | `import torch, torch_musa` ok |

`DONE` 标记见容器内 `notes/t4_install.log`（首轮 7/7 装完）。

## 2. numpy 处置（单次尝试 → 回退，实测）

1. 尝试：numpy **2.2.6**（cp310 上限；2.3.5 无 cp310 wheel，源码确认 tuna 仅 cp311+）。
2. 判据 1 `import torch, torch_musa`：**通过**（torch 2.9.1 本身可运行）。
3. 判据 2 `torch.randn(4, device='musa').sum()`：**通过**（MUSA 内核出数）。
4. 但同一组检查暴露**反向 C-ABI 不匹配**：torch 2.9.1 是针对 numpy 2.0 头编译的（告警 `Failed to initialize NumPy: _ARRAY_API not found`），回到 numpy 1.23.5 后 `torch.from_numpy(...)` 抛 `RuntimeError: Numpy is not available`；同时 `ml-dtypes`/`apache-tvm-ffi` 的 wheel 是按 numpy 2.x 头编译的，在 1.23.5 下 import 抛
   `module was compiled against NumPy C-API version 0x12 (NumPy 2.0) but the running NumPy has C-API version 0x10`。
   ⇒ 任务判据（"import + MUSA 求和正常才算可升"）按字面满足，但 torch 的 numpy 桥接（`from_numpy`/`to_numpy`，上游大量使用）在 2.2.6 下亦不可用，两侧都不完整。
5. 处置：**保持 1.23.5**（`pip uninstall numpy` 回到系统 site），并把 numpy>1 的包改为**就地按 1.23.5 编译**：
   - `ml-dtypes==0.5.4`：其声明的 numpy 下限 `<2` 的最后一版（源码确认 0.6.0 起 `numpy>=2.0.0`）；sdist 就地编译，`--no-build-isolation`。
   - `apache-tvm-ffi==0.1.12`：就地编译，见 §3。
6. 复核（实测）：`numpy 1.23.5` 下 `import torch, torch_musa`、`torch.randn(4, device='musa').sum()`、`torch.from_numpy(np.arange(3.0))`、`np.asarray(t.cpu())` 全部正常；scipy 1.15.3 / pandas 2.3.3 / matplotlib 3.10.9 / sklearn / transformers 4.50.2 / safetensors / tokenizers 全部 import ok。
7. 未覆盖：numpy 2.2.6 与 torch_musa 的完整运行时（只做了 import + 单内核）；`cv2` 容器内本来就未安装（与本任务无关）。

## 3. apache-tvm-ffi 版本区间冲突（实测 + 源码）

- `xgrammar 0.2.2` METADATA：`apache-tvm-ffi>=0.1.9`（**无上限**）。
- `tilelang 0.1.15` METADATA：`apache-tvm-ffi<0.1.13,>=0.1.11`。
- 区间 `[0.1.11, 0.1.13)` 内实测：
  - `0.1.16`：`import tilelang` 抛 `ValueError: Type 'ffi.Tensor' already has a registered class ... re-registering it with the larger wrapper class <class 'tvm.runtime._tensor.Tensor'>`（tilelang 自带的 `3rdparty/tvm` 在 import 时把 `tvm_ffi.core.Tensor` 再注册一次）。
  - `0.1.12.post0`：同样失败（注册逻辑未放行）。
  - **`0.1.12`**：放行预注册类，`xgrammar` / `tilelang` / `tile_kernels` 三者可共存（实测 ok）。
- 复核过的候选 0.1.12.post0 之后无更低可行版本；0.1.11 未测（0.1.12 已满足）。
- 约束：0.1.12 的 wheel 按 numpy 2.x 头编译 ⇒ 就地按 1.23.5 编译；编译需 `scikit-build-core`、`cython`、`cmake==3.31.6`（镜像里 4.5.1 无 cp310 wheel，pip 会从源码编 cmake，实测卡死）。
- `[!]` 未覆盖：tilelang 的 `3rdparty/tvm` 与 0.1.12 的 `_add_class_attrs` 语义差异（注册被跳过时 tilelang 的 Tensor 类可能少挂属性）；tilelang 在 MUSA 上的 JIT 运行（属 T5）。

## 4. Python 3.10 语法降级（实测）

| 文件:行 | 原 | 改 |
|---|---|---|
| `deepinfer/environ.py:31` | `class EnvVar[T]:` | `T = TypeVar("T")` + `class EnvVar(Generic[T]):` |
| `deepinfer/model_executor/utils.py:66` | `class Movable[T]:` | `class Movable(Generic[T]):`（文件已有同模块 `T`） |

T2 表 1 同时登记 `typing.Self`×4（3.11+）：`attrdict.py:7`、`sequence.py:10`、`model_executor/model_output.py:4`、`model_executor/layers/tilelang_ops/fused_transform.py:4` ⇒ 全部改为 `from typing_extensions import Self`（部署在求值阶段，`deepinfer/__init__.py` 会立即 import `attrdict`，不修则包根本 import 不了）。`override` 0 命中。

判据：`python3 -m compileall -q deepinfer/ examples/` 零报错；`grep "from typing import.*Self"` 归零。

## 5. torch 2.9.1 垫片（实测）

`deepinfer/musa_ops/py_torch_compat.py`（118 行）+ `__init__.py`。**不在 import 时打补丁**，由 `install()` 显式激活（平台层 T5/T8 调用）。

| 能力 | 实测 |
|---|---|
| `typing_compat.Self/override` | 来自 typing_extensions |
| `pytree()` | 返回 `torch.utils._pytree`，并补 `torch.utils.pytree` |
| `scaled_mm()` | 转发 `torch._scaled_mm`；MUSA 上 fp8_e4m3fn (4,4) 出数 ok |
| `npu_stub()` | `is_available()=False`；`set_device`/`current_device` 调用即 RuntimeError（NPU 分支不得在 MUSA 上跑） |
| `xgrammar_stub()` | 未安装时 import 不炸、首次属性使用抛 ImportError（当前已装 0.2.2，`XGRAMMAR_INSTALLED=True`） |

## 6. 验收输出（`scripts/probes/t4_dep_check.py`，容器内实测）

```
python 3.10.12
einops             ok    einops             0.8.2
posix_ipc          ok    posix_ipc          1.3.2
pyzmq              ok    zmq                27.1.0
orjson             ok    orjson             3.11.7
xgrammar           ok    xgrammar           -
tilelang           ok    tilelang           0.1.15
tile-kernels       ok    tile_kernels       2.1.0
numpy              ok    numpy              1.23.5
torch              ok    torch              2.9.1
torch_musa         ok    torch_musa         2.9.1+e4d7093
typing_extensions  ok    typing_extensions  -
deps: 11/11 ok

--- shim: deepinfer.musa_ops.py_torch_compat ---
typing_compat: True True
pytree: torch.utils._pytree | torch.utils.pytree set: True
scaled_mm: (4, 4) torch.float8_e4m3fn sum= 1.75
npu stub: False None
npu stub set_device -> RuntimeError (expected): torch.npu.set_device reached on torch 2.9.1 / platform musa
xgrammar_installed: True
install(): {'torch': '2.9.1', 'pytree': 'obj', 'xgrammar': 'xgrammar'}

--- torch.musa smoke ---
torch.randn(4, device='musa').sum() = 0.11581182479858398
```

## 7. 未核实清单

1. tilelang 在 MUSA 的 JIT 编译（`target="cuda"` 经 mcc）—— 属 T5。
2. apache-tvm-ffi 0.1.12 注册容忍补丁对 tilelang Tensor 属性完整性的影响（§3）。
3. numpy 2.2.6 下 torch 的 numpy 桥接（`from_numpy` 不可用）是否另有绕法（如 numpy 1.26.4）—— 未测。
