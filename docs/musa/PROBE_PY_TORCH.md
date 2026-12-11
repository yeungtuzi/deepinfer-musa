# PROBE_PY_TORCH —— T2 探针报告（PRB-01/02/10）

- 生成：`scripts/probes/probe_py_torch_env.py`，容器 deepinfer-musa 实测（2026-12-11）。环境：Python 3.10.12，torch 2.9.1，torch_musa 2.9.1+e4d7093。
- 上游基线：requires-python>=3.12（pyproject.toml:16）；torch==2.13.0+cu132（requirements-nvidia.txt:3）（源码）。
- 扫描面：239 个 .py（deepinfer/ deep_cluster/ examples/ setup.py，只读）。

## 表 1 · PRB-01 Python 3.10 语法（ast.parse 实测）

| 文件:行 | 失败行源码（3.10 ast） |
|---|---|
| deepinfer/environ.py:31 | class EnvVar[T]: |
| deepinfer/model_executor/utils.py:66 | class Movable[T]: |

模式扫描（逐条出处）：

| 模式 | 3.10 判定 | 命中 | 出处（前5） |
|---|---|---|---|
| typing.Self | 3.11+ ⇒ 降级点 | 4 | deepinfer/attrdict.py:7、deepinfer/model_executor/layers/tilelang_ops/fused_transform.py:4、deepinfer/model_executor/model_output.py:4、deepinfer/sequence.py:10 |
| override | 3.12+ ⇒ 降级点 | 0 | — |
| PEP695 type X = | 3.12+ ⇒ 降级点 | 0 | — |
| PEP695 def f[T]/class C[T] | 3.12+ ⇒ 降级点 | 2 | deepinfer/environ.py:31、deepinfer/model_executor/utils.py:66 |
| match 语句 | 3.10 起兼容 | 2 | deepinfer/model_executor/layers/tilelang_ops/get_kv_index.py:142、deepinfer/model_executor/layers/tilelang_ops/get_kv_index.py:399 |
| X \| Y 注解联合 | 3.10 起兼容 | 636 | deepinfer/config.py:51、deepinfer/config.py:52、deepinfer/config.py:53、deepinfer/config.py:54、deepinfer/config.py:188 …共636 |

## 表 2 · PRB-02 torch 符号（getattr 反射，torch 2.9.1 实测）

去重 `torch.*` 符号 150 个，缺失 4 个。关键 API：

| 符号 | 状态 | 签名/成员（2.9.1） |
|---|---|---|
| torch.library | 有 | 模块；成员(前8): Any,Callable,CustomOpDef,Library,Literal,NAMELESS_SCHEMA,OpOverload,Optional |
| torch.compile | 有 | (model: Optional[Callable[~_InputT, ~_RetT]] = None, *, fullgrap |
| torch.amp | 有 | 模块；成员(前8): GradScaler,autocast,autocast_mode,custom_bwd,custom_fwd,grad_scaler,is_autocast_available |
| torch.library.custom_op | 有 | (name: str, fn: Optional[Callable] = None, /, *, mutates_args: U |
| torch.pytree | 缺 | 2.13 新增候选（推断） |
| torch.utils.pytree | 缺 | 2.13 新增候选（推断） |
| torch.utils._pytree | 有 | 模块；成员(前8): Any,BUILTIN_TYPES,CONSTANT_NODES,Callable,ClassVar,ConstantNode,Context,DEFAULT_TREESPEC_SERIALIZATION_PROTOCOL |
| torch._scaled_mm | 有 | builtin_function_or_method |
| torch.scaled_mm | 缺 | 2.13 新增候选（推断） |
| torch.cuda.graphs | 有 | 模块；成员(前8): CUDAGraph,Callable,Optional,ParamSpec,Self,TYPE_CHECKING,Tensor,TypeAlias |
| torch.cuda.CUDAGraph | 有 | (keep_graph: 'bool' = False) -> 'Self' |
| torch.musa | 有 | 模块；成员(前8): BFloat16Storage,BFloat16Tensor,BoolStorage,BoolTensor,BuildExtension,ByteStorage,ByteTensor,CharStorage |

缺失符号（2.13 新增候选=推断）：

| 符号 | 上游用频 | 建议垫片 |
|---|---|---|
| torch.npu.Stream.cuda_stream | 1 | musa_ops/torch_compat.py |
| torch.npu.set_device | 1 | musa_ops/torch_compat.py |
| torch.npu.current_device | 1 | musa_ops/torch_compat.py |
| torch._C._accelerator_setAllocatorSettings | 1 | musa_ops/torch_compat.py |

## 表 3 · PRB-10 requirements.txt 21 包（find_spec 实测）

| 包 | 钉版 | 实装 | 状态 | 首次启动 | import 命中 |
|---|---|---|---|---|---|
| einops | 0.8.2 | — | 缺 | 阻塞 | 1 |
| huggingface_hub | 0.36.2 | 0.36.2 | 装 | 疑似(命中1) | 1 |
| ninja | 1.13.0 | 1.13.0 | 装 | 仅构建 | 0 |
| numpy | 2.3.5 | 1.23.5 | 版本差异 1.23.5≠2.3.5 | 阻塞 | 15 |
| orjson | 3.11.7 | — | 缺 | 非阻塞 | 0 |
| pillow | 11.3.0 | 9.2.0 | 版本差异 9.2.0≠11.3.0 | 疑似(命中2) | 2 |
| posix_ipc | 1.3.2 | — | 缺 | 阻塞 | 1 |
| psutil | 7.2.2 | 7.2.2 | 装 | 疑似(命中3) | 3 |
| pybind11 | 3.0.1 | 3.0.4 | 版本差异 3.0.4≠3.0.1 | 仅构建 | 0 |
| pyzmq | 27.1.0 | — | 缺 | 阻塞 | 1 |
| requests | 2.32.5 | 2.33.1 | 版本差异 2.33.1≠2.32.5 | 非阻塞 | 0 |
| safetensors | 0.8.0 | 0.7.0 | 版本差异 0.7.0≠0.8.0 | 阻塞 | 2 |
| scipy | 1.17.0 | 1.15.3 | 版本差异 1.15.3≠1.17.0 | 疑似(命中2) | 2 |
| sympy | 1.14.0 | 1.14.0 | 装 | 疑似(命中1) | 1 |
| tabulate | 0.9.0 | 0.10.0 | 版本差异 0.10.0≠0.9.0 | 疑似(命中1) | 1 |
| tilelang | 0.1.15 | — | 缺 | 阻塞 | 122 |
| tile-kernels | 2.1.0 | — | 缺 | 阻塞 | 63 |
| tokenizers | 0.21.4 | 0.21.4 | 装 | 阻塞 | 1 |
| tqdm | 4.67.3 | 4.67.3 | 装 | 疑似(命中2) | 2 |
| transformers | 4.50.0 | 4.50.2 | 版本差异 4.50.2≠4.50.0 | 阻塞 | 5 |
| xgrammar | 0.2.2 | — | 缺 | 条件 | 6 |

口径：阻塞=ARCH_MAP §7 最小集合（lead 侧 docs/scan/ARCH_MAP.md，源码）；条件=懒构造；仅构建；其余按 import 命中启发（推断）。

## 结论

### 3.10 语法降级点清单（PRB-01）
- ast.parse 失败 2 文件（表 1）；模式降级点：typing.Self×4、PEP695 def f[T]/class C[T]×2；3.10 已兼容：match 语句×2、X | Y 注解联合×636。
- 降级手段：Self/override → typing_extensions；PEP695 → 普通赋值+TypeVar（改写属移植代码，本探针只登记）。

### torch 垫片点清单（PRB-02）
- deepinfer/musa_ops/torch_compat.py：兜底缺失符号 4 个（表 2）；关键 API 缺：torch.pytree、torch.utils.pytree、torch.scaled_mm。
- typing_extensions：Self、override。torch.musa 语义由 torch_musa 承接，torch_compat 只补符号。

### 依赖缺口清单（PRB-10）
- 阻塞首次启动的缺口：einops、posix_ipc、pyzmq、tilelang、tile-kernels；条件依赖缺口：xgrammar；仅构建缺口：无。
- 版本差异：numpy 1.23.5≠2.3.5、pillow 9.2.0≠11.3.0、pybind11 3.0.4≠3.0.1、requests 2.33.1≠2.32.5、safetensors 0.7.0≠0.8.0、scipy 1.15.3≠1.17.0、tabulate 0.10.0≠0.9.0、transformers 4.50.2≠4.50.0；其余缺失（疑似/非阻塞）：orjson。
