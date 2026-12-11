# T12a — 截断配置上的模型构造与单步前向冒烟

探针：`scripts/probes/smoke_model_truncated.py`（只读 `config.json`，只在内存里改写配置对象，不写盘、不加载 safetensors）。
运行：`docker exec deepinfer-musa bash -lc "cd /h/deepinfer-musa && bash .t12a_run.sh --tiny"`。

## 结论（一句话）

**未跑通 prefill / decode。** 模型走到 `get_model(skip_load=True)` 的「构造 + 权重随机初始化 + runtime_adapt」段，
在 T13 的闭合环之前暴露了 **11 个断点**；其中 9 个已修（替身/桥接层），2 个未修（上游模型代码 / 需要上游侧设计），
已按最小复现留档。

## 构造链要点（只读核对）

| 环节 | 位置 | 关键事实 |
|---|---|---|
| HF 解析 | `hugging_face/config.py:237-328` | `text_config` → `model_cfg.gpt`；`attn_module_list` 由 `compress_ratios` 生成；`layer_info_shared_cfg` 由 `_shared_layer_cfg`（按原层号）生成 |
| 模型选择 | `model_executor/model_loader.py:65-80` | `get_model` 在 `with _set_default_dtype(...), torch.device("cuda")` 内调用 `ModelClass.load_model` |
| 构造 | `models/deepseek.py:446-521` | `finalize_model_config` → `build_model_on_meta`（meta 设备）→ 逐参数 `materialize`（`skip_load=True` 时 `torch.zeros` + `init_dummy_weight`）→ `EngramRuntime.preallocate` → `from_model_cfg`（runtime 适配 + EPLB + userbuffer） |
| runtime 层 | `models/decoder_layer.py:48-90`、`v4_modules/{attn,mla_attn,mlp,engram,hc}.py` | 每层 `V4Attention` + `DeepseekMoE` +（可选）`Engram`；`n_packed_heads` 决定 packed-KV 投影宽度 |
| 权重命名 | `hugging_face/parameters.py:14-27` + `names.py` | `model_params()` 按容器路径产出 HF 目标名；`skip_load` 时不建立 coverage |
| KV 布局 | `worker/cache_engine.py:46-56` | `kv_lora_rank + qk_rope_head_dim` 必须等于固定记录宽度 **512**；`per_n_cast == 32` |
| 共享拓扑 | `v4_modules/cross_layer.py:58-118,160-262` | 三张共享图按**层号**校验：分段制（consumer 指向最近前驱 source）、且 consumer 与 source 的 `kv_compress_ratio`/`index_topk` 必须一致 |

## 冒烟结果

`--tiny`（1 层、hidden 256、无 engram）与默认 12 层（保留全部层种类、engram 开启）两种规模：

| 阶段 | 状态 | 证据 |
|---|---|---|
| config 解析 + 就地截断 | 通过 | `[truncate] keep=[...] nextn=0 engram=True` |
| PG 初始化（mccl，world=1） | 通过 | `init_parallel_groups done: RANK 0, WORLD 0/1, GPU 0` |
| `build_model_on_meta` | 通过 | `V41Builder: built 3 modules (n_layer=1, nextn_predict=0)` |
| 参数 materialize（随机初始化） | 通过（1 层） | `HF load phase materialize: 1.03s` |
| runtime 适配 `from_model_cfg` | 未通过 | `--tiny`：`ReplicatedLinear` 形状断言；12 层：`cross_layer.py:259` 共享拓扑断言 |
| prefill / decode | 未执行 | 构造阶段未返回模型，`[stages] {}` |
| logits / isfinite / 两次输入不同 | 未执行 | 同上 |

阶段耗时（`--tiny`，单卡 MUSA，`stage()` 前后各同步一次）：`construct+init` 未完成即抛错，`stage()` 未落表，
仅有上游 `log_weights` 提供的分量：`plan_build 0.009-0.010s`、`materialize 1.03-1.11s`、`engram_preallocate 0.000s`、
`checkpoint 0.000s`（`skip_load`，无权重读取）。KV cache / prefill / decode 无计时。

## 断点清单（按严重度）

修复均在替身/桥接层（`musa_ops/*`、`platforms/musa.py`）或 `deepseek.py`/`containers.py` 的最小改动，
未改 `hugging_face/`、`models/v4_modules/` 的算法代码。

| # | 严重度 | 断点 | 位置 | 处置 |
|---|---|---|---|---|
| 1 | 阻断（未修） | 截断后共享拓扑无解：`SharedLayerTopology` 按**层号**校验三张共享图，且每段必须单 ratio；截断把 ratio 类压缩到相邻层号后，段边界必然落在异 ratio 层 | `cross_layer.py:113,246-262`；复现 `.t12a_repro_topology.py` | **未修**：属上游模型代码设计问题（需要「按保留层序重编号 + 单 ratio 同质层组」的上游支持，或改用不截断的方案）；最小复现：`REPRO: shared index-topk layer 6 and source 2 have different kv_compress_ratio: 1 != 2` |
| 2 | 阻断（未修） | packed-KV 投影宽度与 attention 宽度不自洽：`HCChannelLinear` 按 `head_dim + n_packed_heads*(head_dim-qk_rope_head_dim)` 定宽，而 `V4Attention` 用 `q_lora_rank + head_dim`，截断后两者无法同时满足（`weight=(768,256) expected=(384,256)`） | `mla_attn.py:196-214` vs `attn.py:280-285`；`linear.py:65` | **未修**：同上，需上游给出截断/缩宽规则；当前只能保持完整 `head_dim` 与真实 `n_packed_heads` 才自洽 |
| 3 | 高（已修） | `torch.cuda.is_available()` 在 MUSA 恒 False，`torch._C._cuda_*`（getDevice/setDevice/synchronize/resetPeakMemoryStats）与 `torch.cuda.device()` 上下文缺失 | `musa_ops/torch_cuda_bridge.py` | 桥接 `is_available/device_count/current_device/set_device/synchronize/reset_peak_memory_stats/memory_allocated/max_memory_allocated/_MusaDeviceGuard/DeviceContext.__torch_function__` |
| 4 | 高（已修） | `device="cuda"` 字符串在 ~450 处分配点进入 C10 CUDA 派发键（无 kernel） | `musa_ops/torch_cuda_bridge.py`（`_MusaTorchModule`） | 模块边界一次性改写：把 `device="cuda"` 映射到 MUSA（`torch.arange`/`set_default_device` 除外），`DeviceContext` 注入同规则 |
| 5 | 高（已修） | `parallel_state.init_device_groups` 用 `torch.zeros(1).cuda()` 预热 mccl 组 | `parallel_state.py:187` | `platforms/musa.py` 重绑 `ParallelProcessGroup`（MUSA 版预热），并补 `PlatformMusa.get_distributed_options()`（`ProcessGroupMCCL.Options`） |
| 6 | 高（已修） | `from deepinfer import PLATFORM` 在 `patch_imports` 钩子下取到半初始化包；`deepinfer.platforms.musa` 被导入两次导致 `parallel_state.PLATFORM` 是旧实例 | `deepinfer/__init__.py:56`、`platforms/musa.py:__init__` | 平台对象构造时先发布 `deepinfer.PLATFORM` 与 `deepinfer.platform.PLATFORM`；`PLATFORM` 首次显式访问须早于 `parallel_state` 导入 |
| 7 | 中（已修） | 注册表从未注册 T10 包：`flash_mla`（`input_metadata.py:9` 必需）、`deep_gemm`、`flash_attn.cute.interface`（`vision_encoder/vit.py:13`，ViT） | `musa_ops/patch_imports.py:install_shims` | 加 `register("deep_gemm"/"flash_mla"/"flash_attn"/"flash_attn.cute"/"flash_attn.cute.interface")`；嵌套名用 `key = name if name in _SHIMS else root` 解析，`find_spec` 只探测顶层名 |
| 8 | 中（已修） | ViT 的 `_flash_attn_fwd` 无 MUSA 实现（对齐 `npu_ops/vit_attn.py` 先例） | 新增 `musa_ops/shims/vit_attn.py`、`flash_attn_pkg.py` | 纯 torch 参考实现（分段非因果、返回 `(out, None)`），8 token / 2 段实测 `finite=True` |
| 9 | 中（已修） | HF 参数容器在 `with torch.device("cuda")` 内构造 ViT（`containers.py:52`），CUDA 键无 kernel | `v4_modules/containers.py:45-57` | 增加 `cfg.dummy_visual_encoder` 开关（默认关，GPU/CPU 行为不变）；语言侧冒烟显式打开 |
| 10 | 中（已修） | `torch.set_default_device` 在 CUDA 桥接打开后走 CUDA 分支并抛错 | `torch/__init__.py:1235` | 统一用 `torch.utils._device.DeviceContext`（`_MusaDeviceGuard` 内），不调用公版 API |
| 11 | 低（已修） | 截断配置的派生量未同步：`kv_lora_rank` 必须由 512 反推、`n_packed_heads` 必须写进逐层 cfg、`attn_index` 嵌套值必须**经映射**写入（`spec.cfg.attn_index.x = v` 会被 `AttrDict.__getattr__` 包一层新对象并丢弃写入） | 探针 `truncate()` | 属探针侧；已固化进 `smoke_model_truncated.py` 并在注释里写明规则 |

`AttrDict` 的「属性读回退会重包装嵌套 dict、丢弃写入」是通用坑：凡是逐层/嵌套配置，一律 `cfg["k"]["j"] = v`。

## 验证

- `docker exec deepinfer-musa bash -lc "python3 -m pytest tests/musa -q"` ⇒ **67 passed**（含 T12a 新增的注册表断言与
  `worker.base` 导入断言）。
- `bash scripts/gates/p0.sh` ⇒ `P0 GATE: PASS`。
- 冒烟最小复现：`.t12a_repro_topology.py`（断点 1）、`--tiny` 跑法见上（断点 2 的断言行 `linear.py:65`）。

## 未覆盖

- 真实权重加载、KV cache 分配（`CacheEngine`）、prefill/decode 的前向数值、logits 形状与 `isfinite`、阶段计时。
- EPLB / userbuffer 分配之后的路径（`allocate_userbuffer`、engram `initialize`）只在 `--tiny` 下走过一部分即被断点 2 挡住。
- `TorchDispatchMode` 层面未做对拍：断点 4 的映射只保证「设备落到 MUSA」，未验证数值等价。
