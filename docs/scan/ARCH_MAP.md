# DeepInfer 架构与模块地图（MUSA 移植扫描）

- 扫描对象：`/root/lvllm/data/refs/deepinfer`（git 仓库根，HEAD `8b16149`；任务文本所称 `.../deepinfer/deepinfer` 是仓库根内的 Python 包目录）。只读扫描，未改任何文件。
- 路径约定：下文 `文件:行` 均相对仓库根 `/root/lvllm/data/refs/deepinfer`。
- 目标：移植到 MUSA（MTT S5000，torch_musa + Triton-MUSA），模型 `DeepSeek-V4.1-Flash-1017`。MUSA 侧无 CUDA runtime、无 sm90+ kernel、无 cutlass/deep_gemm/flashinfer（AGENTS.md §1.2）。
- 证据纪律：结论带 `文件:行`；代码里读不出的写「未核实」。

---

## 1. 顶层目录职责表

| 路径 | 是什么 | 必须移植？ |
|---|---|---|
| `csrc/`（33 文件） | C++/pybind11 扩展，编译为 `deepinfer._C`：`cuda_utils`、`engine`（Scheduler/BlockManager/prepare_sample/zos/input_metadata/flops_estimator/output）、`graph_timer`（csrc/pybind.cpp:7-17）。CUDA 与 Ascend 共用 `COMMON_SOURCES`，仅平台文件不同（csrc/cuda_utils.cpp + graph_timer_cuda.cpp ↔ csrc/asc_utils.cpp + graph_timer_asc.cpp，setup.py:22-34,38-72） | **是**。setup.py 只有 CUDAExtension / NpuExtension 两个分支（setup.py:41,64），需加 MUSA 分支；scheduler 等主体是平台无关 C++ |
| `deep_cluster/`（8 文件） | 硬件探测与 NUMA 绑定：`hardware/device.py` 的 `accelerator_kind()` 只返回 cpu/nvidia/ascend（deep_cluster/hardware/device.py:18-24），`hardware/{nvidia,ascend,cpu}.py` 各平台实现，`topology/bind.py` NUMA 绑定 | **是**。移植入口之一：需识别 musa（当前探测不到即回落 "cpu"） |
| `deepinfer/`（包，157+ 文件主体） | 框架本体：引擎/worker/模型/内核分发/HF 加载/结构化输出。见 §2 | **是**（主体） |
| `doc/` | 1 个 PDF《DeepSeek V4.1 Flash 推理部署 Q&A》+ 2 张 pareto 图（`doc/images/*.png`，被 README.md:81 引用） | 否（文档） |
| `eval/` | 离线批量评测：AIME/HLE/GPQA-Diamond，生成与打分两阶段，指标 Pass@1（eval/README.md:1-11） | 否（可作验收） |
| `examples/` | 运行入口脚本：`offline_inference.py`（主入口）、`_config.py`（共享 env 设置 + `create_llm`，examples/_config.py:86）、`_launch.py`（DP 启动）、`benchmark.py`、`yoco/`、`sweep/`、`_structured_output.py` | 小改。验收要跑 `offline_inference.py` |
| `build.sh` | 顶层构建：只接受 `DEEPINFER_ACCELERATOR=nvidia|ascend`（build.sh:5-11）→ 装 `requirements-<acc>.txt` → nvidia 额外 patch NCCL 2.32.3（build.sh:15-18）→ `scripts/build_vendor.sh` → `scripts/build.sh build` | **是**。加 musa 分支 |
| `Makefile` | 目标：`build-nvidia/build-ascend/vendor-nvidia/vendor-ascend/clean/stubgen/format`（Makefile:1-28） | **是**。加 musa 目标 |
| `pyproject.toml` | 构建系统 ninja+setuptools≥77+torch≥2.7（pyproject.toml:2-6）；`requires-python>=3.12`（:16）；pytest `--import-mode=importlib` 避免包 `__init__` 拉重依赖（:33）；markers `ci/ci_npu/benchmark/long_context/gpu`（:35-41）；ruff 配置 | 部分。测试 marker 可能需加 musa |
| `setup.py` | 扩展构建：CXX11 ABI 断言（setup.py:19）；NPU 用 `torch_npu.utils.cpp_extension.NpuExtension`（:38-53）；CUDA 用 CUDAExtension + `CUDA_HOME/lib64` stubs（:55-72）；打包 `deepinfer` + `deep_cluster` 两包（:87） | **是**。MUSA 需 torch_musa 的 cpp_extension 对应物（未核实 torch_musa 是否提供） |
| `vendor/`（6 子模块） | DeepSelect / FlashMLA / DeepEP / DeepGEMM（+Ascend 版 DeepEP、DeepGEMM）。**本树全部未初始化**（`git submodule status` 前缀 `-`，各目录 0 文件）；由 scripts/build_vendor.sh 构建 wheel 后 pip 装为 `deep_select/flash_mla/deep_ep/deep_gemm`（scripts/build_vendor.sh:10-11,15-16,55） | 否（MUSA 无对应物，见 §4 替换策略） |
| `scripts/` | `build.sh`（编译 + so 软链进 `deepinfer/_so/<acc>-<arch>/`，scripts/build.sh:12-14,23-28）、`build_vendor.sh`、`format_csrc.sh`、`gen_stub.sh` | **是**（build.sh 的 so 目录约定被 `deepinfer/__init__.py:30-32` 消费） |
| `tests/` | 单测/e2e：`tests/models/*`（offline_inference、sampler、batch_invariant、eplb_policy、kl）、`tests/worker/*`、`tests/engine/*`、`tests/distributed/*` | 否（验收参考） |
| `requirements*.txt` | 公共：tilelang==0.1.15、tile-kernels==2.1.0、transformers==4.50.0、xgrammar==0.2.2、pyzmq、posix_ipc 等（requirements.txt:1-21）；nvidia：torch==2.13.0+cu132 + flash-attn-4==4.0.0b34（requirements-nvidia.txt:2-5）；ascend：torch+cpu + torch-npu（requirements-ascend.txt:2-4） | **是**（加 requirements-musa.txt） |

---

## 2. `deepinfer/` 包内模块地图

### 2.1 目录

| 目录 | 一句话职责 | 关键文件（≤6） |
|---|---|---|
| `engine/`（6 文件） | 引擎主循环：C++ scheduler 的 Python 编排、worker 进程派生、step 调度、统计与 profiling HTTP | `llm_engine.py`（1029 行，LLMEngine :130）、`arg_utils.py`（EngineArgs :18）、`engine_type.py`、`profile_server.py`、`stats_logger.py` |
| `entrypoints/`（2 文件） | 离线入口 `LLM` 门面：tokenizer + engine + 批量 generate | `llm.py`（class LLM :23，`__init__` :54，`generate` :90，`_run_engine` :168） |
| `worker/`（10 文件） | GPU worker：进程生命周期、分布式初始化、模型加载、逐步 forward/sample、KV cache、cudagraph | `base.py`（WorkerBase :49，生命周期）、`worker.py`（Worker :51，execute_model_step :89）、`model_runner.py`（ModelRunner :53，644 行）、`cache_engine.py`、`cuda_graph_runner.py` + `dflash_cuda_graph_runner.py`、`runtime_config.py`（env/JIT 缓存/内核库配置 :13,:30,:56） |
| `model_executor/`（157 文件） | 模型执行器总集：模型定义、内核、并行、EPLB、输入元数据 | `model_loader.py`（get_model :65）、`models/`（见 §4）、`layers/`（attention_backend/linear/sampler/tilelang_ops 93 文件）、`parallel_utils/`（parallel_state/communication_op/userbuffer/cp/nccl_memory）、`input_metadata/`、`eplb/`（policy.py/shuffle.py） |
| `distributed/`（2 文件） | scheduler→worker 的共享内存 + zmq 消息广播 | `shm_broadcast.py`（MessageQueue，被 parallel_utils/parallel_state.py:11 消费） |
| `hugging_face/`（8 文件） | HF 集成：config.json 解析、safetensors 覆盖校验与权重装载、tokenizer/processor | `loading.py`（prepare_hf_coverage :28）、`weights.py`（HFCoverage/load_covered_params）、`parameters.py`（:59 用 tile_kernels.quant 生成 ue8m0 sf）、`config.py`、`tokenizer.py`、`names.py` |
| `npu_ops/`（4 文件） | Ascend 专用 import 垫片：`deep_select.interface.topk`、`flash_attn.cute→vit_attn`（npu_ops/__init__.py:3-10）；仅 `platform.py:141`（PlatformNPU 初始化）导入 | `patch_imports.py`、`deep_select.py`、`vit_attn.py` |
| `_C/`（4 文件） | 仅 `.pyi` 桩（cuda_utils/engine/graph_timer）；真身是 `csrc/` 编出的 so，运行时按平台目录 `deepinfer/_so/<acc>-<arch>/` 注入 `__path__`（__init__.py:9-32） | `engine.pyi`、`cuda_utils.pyi`、`graph_timer.pyi` |
| `ve/`（9 文件） | 视觉/多模态流水线：图像预处理、多模态资源池、token 元数据 schema | `multimodal_processor.py`、`processor/{mm_processor,image_processor,text_processor}.py`、`schema.py`、`prepare_tensor_input_vl.py` |
| `structure_output/`（5 文件） | xgrammar 约束解码（regex/JSON schema/EBNF） | `so_matcher_builder.py`（懒构造，llm_engine.py:330-342）、`compiler.py`、`matcher.py`、`mask.py` |

### 2.2 包根文件

| 文件 | 职责 |
|---|---|
| `__init__.py`（64 行） | 禁止 torch 导入的轻入口；`PLATFORM` 懒加载（:53-63）；预设 `TF_CPP_MIN_LOG_LEVEL/PYTORCH_NVML_BASED_CUDA_CHECK/TORCH_SYMM_MEM_ALLOW_OVERLAPPING_DEVICES/CUDA_SCALE_LAUNCH_QUEUES`（:36-44）；`_so/<tag>` 路径注入（:30-32） |
| `config.py`（228 行） | ModelConfig :19 / CacheConfig :125 / ParallelConfig :150 / SchedulerConfig :185；`_get_runtime_max_model_len` :11 |
| `platform.py`（227 行） | Platform 抽象 :19；**PlatformGPU** :55（`tilelang_ops_backend="cuda"` :57，nccl :58，`cudaHostRegister` pin :65-68）；**PlatformNPU** :86（`tilelang_ops_backend="asc"` :88，hccl :89，ACL host-register :164+）；`get_platform()` :223-227 按 `accelerator_kind()` 二选一 |
| `environ.py`（221 行） | `envs` 集中定义全部 `DEEPINFER_*`（:97-210，见 §5）；描述符懒解析 + `rearm`（:213-221） |
| 其余 | `attrdict.py`（AttrDict）、`logger.py`（init_logger/SpawnProcessWithCrashHeader）、`timer.py`（cpu_timer/cuda_timer/cpu_timer.record）、`sequence.py`（Sequence/SequenceData/MTPPredictInfo）、`sampling_params.py`（SamplingParams）、`utils.py`（get_distributed_init_method :222-226、bind_cpu）、`shared_memory.py`（多模态池 :361）、`multimodal_tokens.py`、`load_class.py`、`model_config_loader.py`、`testing.py` |

---

## 3. 启动路径（离线推理）

调用链（`文件:行`）：

1. `examples/offline_inference.py:34-50` → `setup_common_env`（examples/_config.py:66）+ `create_llm`（examples/_config.py:86）→ `deepinfer.entrypoints.llm.LLM`。
2. `entrypoints/llm.py:70` `EngineArgs(...)` → `entrypoints/llm.py:84` `LLMEngine.from_engine_args(engine_args)`（实现 llm_engine.py:461）。
3. `engine/llm_engine.py:155` `LLMEngine.__init__`：tokenizer（:200）→ `model_class = _get_model_architecture(model_config)`（:209，读 HF config.json 的 architecture）→ **`self._init_workers()`（:233）**。
4. `engine/llm_engine.py:368` `_init_workers`：`CUDA_VISIBLE_DEVICES` 数卡（:371）；cp_rank≥1 各派生进程 `SpawnProcessWithCrashHeader(target=_spawn_worker)`（:389-395）；`_spawn_worker`（:122-127）→ `expose_all_gpus_to_cuda_driver`（worker/runtime_config.py:13，cuInit 探测）→ `Worker(*args)`；driver 直接构造 `Worker(...)`（:402-413）。
5. `worker/worker.py:57` `Worker.__init__` → `super().__init__`（:77）→ `worker/base.py:58` `WorkerBase.__init__`：构造 `ModelRunner(...)`（base.py:90-95）→ `_init_torch()`（:108，实现 :174-180）→ `init_model()`（:118）→ `init_dist()`（:121）。
6. `worker/base.py:182` `init_model`：`configure_worker_environment`（:183，runtime_config.py:30）→ **`self.device = torch.device(f"cuda:{local_rank}")` + `torch.cuda.set_device`（base.py:186-187）← GPU 上下文在此建立** → `configure_worker_kernels`（:188，runtime_config.py:56：`deep_gemm.set_pdl`/`tile_kernels.set_pdl` :65-66，batch-invariant 时 `use_deterministic_algorithms` :67-69）→ `init_dist`（base.py:196，gloo/nccl 进程组）。
7. 回到 `engine/llm_engine.py:241` `_run_workers("load_model")` → `worker/base.py:203` `load_model` → `init_engram`（:206）+ `model_runner.load_model`（:207）→ `worker/model_runner.py:96-97` → `model_executor/model_loader.py:65` `get_model`：**`with _set_default_torch_dtype(...), torch.device("cuda")`（model_loader.py:70）+ `model_class.load_model(...)`（:71-75）+ `assert p.is_cuda`（:77）← 第一批真正落 GPU 的张量/内核**。
8. `model_executor/models/deepseek.py:446` `DeepseekForCausalLM.load_model`：`finalize_model_config`（model_loader.py:109）→ `build_model_on_meta`（model_loader.py:128-132，`V41Builder` builder.py:34 在 meta 设备搭参数容器）→ 逐参数 materialize 到 cuda/cpu（deepseek.py:473-495）→ `load_hf_checkpoint`（model_loader.py:136-153，safetensors 覆盖装载）→ `from_model_cfg`（deepseek.py:514，定义 :524）。
9. 架构注册：`model_executor/models/__init__.py:15-17` 唯一架构 `"DeepseekV41ForCausalLM" → models.deepseek_vl.DeepseekVLForCausalLM`（deepseek_vl.py:26，继承 deepseek.py:251 `DeepseekForCausalLM`）。
10. 之后：`llm_engine.py:437` `profile_num_available_blocks`（base.py:212，`model_runner.profile_run` model_runner.py:444）→ `:453` `init_cache_engine`（base.py:270）→ `:457` `warm_up_model`（base.py:274，cudagraph 捕获）；step 循环 `llm_engine.py:964-965` → `worker/worker.py:89` `execute_model_step` → `model_runner.execute_main_model`（:122 → model_runner.py:308）与 `execute_sample`（:154 → model_runner.py:337）。

**GPU 内核分界**：步骤 1–3（EngineArgs/LLMEngine 前半）纯 CPU + C++ `_C.engine`（Scheduler/BlockManager，llm_engine.py:21-33 导入）；步骤 6 `base.py:186-187` 建立设备上下文；步骤 7 `get_model` 起权重上卡；首个计算内核在 `profile_run`（model_runner.py:444）/warm_up。C++ `_C.engine` 本身平台无关（MUSA 只需重编 so，不改逻辑）。

---

## 4. 模型实现与加速库依赖

加速库来源：`flash_mla`/`deep_gemm`/`deep_ep`/`deep_select` 由 `vendor/` 子模块构建安装（scripts/build_vendor.sh:10-16）；`tilelang`、`tile_kernels` 是 pip 依赖（requirements.txt:16-17）。内核按 `PLATFORM.tilelang_ops_backend` 在 `tilelang_ops/ops.py:13-22` 二选一分发（cuda/ 30 个 ↔ asc/ 30 个，另 33 个公共封装）。

| 文件 | 内容 | 依赖的加速库（证据） |
|---|---|---|
| `models/__init__.py` | 架构注册表，唯一入口 | 无（importlib 懒加载 :22-28） |
| `models/deepseek_vl.py:26` | `DeepseekVLForCausalLM`（VL 包装，注册表唯一目标） | 传递依赖 deepseek.py 全部 |
| `models/deepseek.py` | `DeepseekModel` :59 / `DeepseekForCausalLM` :251 / `load_model` :446；MTP 模块挂接 `MTP_module = DFlash(...)` :302 | tile_kernels（:7 import）、tilelang_ops.gather（:17）、v4_modules 全家 |
| `models/decoder_layer.py` | `DeepseekDecoderLayer`/`DFlashDecoderLayer` 层组装 | tilelang_ops.dflash.`dflash_input_store`（:10）、v4_modules.attn/mlp/hc/engram/yoco（:12-33） |
| `models/v4_modules/builder.py:34` | `V41Builder`：meta 设备搭 HF 参数容器 | 仅 torch + 内部 containers（无加速库） |
| `models/v4_modules/attn.py` | V4Attention/DFlashAttention 主注意力 | **deep_gemm**（:11）、**tile_kernels**（:12）、**flash_mla**.fused_norm_rope_attn_rope_cast（:14）、tilelang_ops fused_transform/gather/kv_index_cat/load_paged_kv_cache/store_kv_cache（:29-39） |
| `models/v4_modules/mla_attn.py` | `LoraRopeCompressFlashMHAAutoRecomp`（MLA 注意力组合） | 经 layers/attention_backend 用 **flash_mla**（attention_backend.py:2-3：flash_mla_sparse_fwd / flash_mla_with_kvcache / FlashMLASchedMeta） |
| `models/v4_modules/index_attn.py` | MQA index attention（V4.1 indexer） | **flash_mla**、**deep_gemm**（grep 命中；chunk 上限 `DEEPINFER_INDEX_ATTN_MEMORY_LIMIT` :117） |
| `models/v4_modules/mlp.py` | `DeepseekMoE` 专家层 | **deep_gemm**（:14）、**tile_kernels**（:15）、**deep_ep** EPBuffer/EPHandle（:17）；userbuffer 通信 SM 数 :471,:504 |
| `models/v4_modules/engram.py` | Engram/EngramRuntime（压缩词表嵌入） | **tile_kernels**（:11）、**deep_ep**.EngramBuffer（:14）、`_C.engine.encode_compressed`（:18） |
| `models/v4_modules/hc.py` | HCHead/HCLayerMixin（HC 超连接） | **deep_gemm**（:11）、**tile_kernels**.quant.per_token_cast（:13） |
| `models/v4_modules/mhc_ops.py` | MHC 内核族封装 | **deep_gemm**.tf32_hc_prenorm_gemm（:6）、**tile_kernels**.mhc.* 7+ 内核（:8-14） |
| `models/v4_modules/mhc_modeling.py` | mhc_head/mhc_pre_big_fuse 组合 | **tile_kernels**.mhc.pre_big_fuse_kernel（:11） |
| `models/v4_modules/yoco.py` | YoCo 判定与 prefill 截断运行期操作 | 纯 torch + tilelang_ops.gather（:8）+ userbuffer（:11）；判定逻辑 :14-22 |
| `models/mtp/dflash.py:82` | `DFlash`（MTP/DFlash 投机解码模块 + ConfidenceHead :46） | tilelang_ops.dflash.`confidence_head_fused`（:15）、v4_modules.hc/heads/mhc_ops/mlp（:18-21） |
| `layers/tilelang_ops/cuda/schedule_mtp_varlen.py:7-14` | MTP varlen 的 seqlens_q 分配（置信度调度），CUDA 变体 | **tilelang**（`@tilelang.jit`，TMA/warp-spec/race-check 关闭 :9-11） |
| `layers/tilelang_ops/asc/schedule_mtp_varlen.py` | 同核 Ascend 变体 | **tilelang.ascend**（:5-6）+ **tile_kernels**.get_num_vec_cores（:3-6,:20） |
| `layers/tilelang_ops/schedule_mtp_varlen.py:11-32` | 上述两变体的公共封装，经 ops 分发（:32）；NPU 32KB UB 断言 :30-31 | tilelang_ops 分发机制 |
| `layers/linear.py` | FP8/MXFP4 线性层 | **deep_gemm**（:3）、**tile_kernels**（:4） |
| `layers/sampler.py` | 采样器 | tilelang_ops fused_sample/sampler（force_topk :99、blacklist :108、sum_smaller_probs :104） |
| `hugging_face/parameters.py:59` | 权重 sf（ue8m0）生成 | **tile_kernels**.quant.batched_transpose_weight_sf |
| `models/vision_encoder/vit.py` | ViT 视觉编码器 | **deep_gemm**、**tile_kernels**（grep 命中） |

MUSA 替换含义：`flash_mla`（attn/index_attn/attention_backend）、`deep_gemm`（linear/mlp/hc/mhc_ops/vit）、`deep_ep`（mlp/engram/parallel_utils）、`tile_kernels`（49 文件）、`tilelang`（113 文件）五大库都要有 MUSA 替身或 Triton-MUSA 重写；`csrc/`、`_C.engine`、scheduler、hf 装载路径与 GPU 内核无关，可原样复用。

---

## 5. 环境变量总表

### 5.1 `envs` 集中定义（environ.py，懒解析；bool 默认 0，int 默认 0，str 默认 ""，`*_or_none` 默认 None）

| 变量 | 默认 | 作用 | 出处 |
|---|---|---|---|
| DEEPINFER_ACCELERATOR | "nvidia" | 平台选择；build.sh/setup.py 同源 | environ.py:101；build.sh:5 |
| DEEPINFER_COMPUTE_SUM_SMALLER_PROBS | 0 | sampler 计算小概率和 | environ.py:104；sampler.py:104 |
| DEEPINFER_JIT_CACHE_DIR | None | tilelang/deep_gemm/deep_ep JIT 缓存根 | environ.py:105；runtime_config.py:47-51 |
| DEEPINFER_NCCL_NUM_SMS | 32 | NCCL 通信 SM 数（min/max ctas） | environ.py:108；platform.py:81-82 |
| DEEPINFER_USERBUFFER_COMM_SMS | 0 | DeepEP dispatch/combine 用 SM 数 | environ.py:109；mlp.py:471 |
| DEEPINFER_GLOO_TIMEOUT | 14400s | gloo 超时 | environ.py:110；base.py:339 |
| DEEPINFER_REARRANGE_P2P_GROUPS | 1 | EPLB 重排 P2P 桶数 | environ.py:111；eplb/shuffle.py:114 |
| DEEPINFER_OVERRIDE_NUM_EXTRA_EXPERTS | 0 | 冗余专家下限（按 ep_size 向上取整） | environ.py:114；model_loader.py:122-123 |
| DEEPINFER_EXPERT_COUNT_WINDOW_SIZE | 100 | EPLB 专家计数窗口 | environ.py:115 |
| DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL | None | EPLB 重排步间隔 | environ.py:116；eplb/__init__.py:103 |
| DEEPINFER_REARRANGE_AFTER_PREFILL_IN_NORMAL_ENGINE | 0 | NORMAL 引擎 prefill 后重排 | environ.py:117；eplb/__init__.py:83 |
| DEEPINFER_MOE_LB_STAT_INTERVAL | 128 | MoE 负载均衡统计间隔 | environ.py:118 |
| DEEPINFER_FORCE_IMBALANCE_RATIO | 0.0 | 强制不均衡比（profiling 用 1.8/0.0，model_runner.py:510-512） | environ.py:119 |
| DEEPINFER_FORCE_LOAD_BALANCE | 0 | 强制负载均衡 | environ.py:120；model_metadata_utils.py:166 |
| DEEPINFER_SHOW_EPLB_DETAIL | 0 | 打印 EPLB 明细 | environ.py:121；eplb/__init__.py:327 |
| DEEPINFER_PREFILL_MAX_SUM_SEQLEN_K | None | prefill sum-K 上限；None=2^30 封顶 | environ.py:124；environ.py:9；model_runner.py:417 |
| DEEPINFER_INDEX_ATTN_MEMORY_LIMIT | 10GiB | indexer 计算 chunk 上限 | environ.py:126；index_attn.py:117 |
| DEEPINFER_USE_NEXTN_DECODE | 5 | MTP 投机深度（0=关） | environ.py:129 |
| DEEPINFER_ENABLE_MTP_VARLEN | 0 | MTP varlen 置信度调度开关 | environ.py:131；worker.py:218 |
| DEEPINFER_MAX_BACKTRACKING_TOKENS | max(v, NEXTN+1)→6 | 回退最大 token 数（KV 环尺寸相关） | environ.py:132；cache_engine.py:93 |
| DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE | 1.0（或逗号分隔 per-position） | ConfidenceHead 温度 | environ.py:135-143；dflash.py:62 |
| DEEPINFER_ENGRAM_PAD_TOKEN | 2 | Engram pad token | environ.py:146 |
| DEEPINFER_ENGRAM_FORCE_GPU_STORAGE | ascend 时真 | Engram 强制 GPU 存储 | environ.py:147；deepseek.py:473 |
| DEEPINFER_SAMPLER_FORCE_TOPK | 0 | 采样强制 top-k | environ.py:150；sampler.py:99 |
| DEEPINFER_DECODE_TOKEN_BLACKLIST | "" | decode token 黑名单 | environ.py:151；sampler.py:108 |
| DEEPINFER_ENFORCE_EAGER | 0 | 禁 cudagraph | environ.py:154；model_runner.py:73 |
| DEEPINFER_CUDAGRAPH_BATCH_SIZE_INTERVAL | 8 | cudagraph batch 档距 | environ.py:155；cuda_graph_runner.py:74 |
| DEEPINFER_DFLASH_ENFORCE_EAGER | 0 | DFlash 禁 cudagraph | environ.py:156；model_runner.py:82 |
| DEEPINFER_DFLASH_CUDAGRAPH_BATCH_SIZE_INTERVAL | 8 | DFlash graph 档距 | environ.py:157；dflash_cuda_graph_runner.py:36 |
| DEEPINFER_DECODE_PERF_CACHE_DIR | None | decode 性能缓存目录 | environ.py:158；decode_perf_cache.py:34 |
| DEEPINFER_DECODE_PERF_CACHE_TTL_SEC | 3600 | 同上 TTL | environ.py:159 |
| DEEPINFER_NUM_STATE_SLOTS_RATIO | 1.2 | state slot 数 = max_num_seqs×ratio+1 | environ.py:162；cache_engine.py:202 |
| DEEPINFER_PREFILL_STORE_EXTRA_STATE | 0 | prefill 额外存 state | environ.py:163；cache_engine.py:672 |
| DEEPINFER_PREFILL_STORE_EXTRA_SIZE | 128 | 额外存尺寸 | environ.py:164；cache_engine.py:109 |
| DEEPINFER_XGRAMMAR_DEBUG | 0 | xgrammar 调试打印 | environ.py:167；matcher.py:18 |
| DEEPINFER_XGRAMMAR_TIMEOUT | 20 | xgrammar 编译超时 | environ.py:168；matcher.py:19 |
| DEEPINFER_XGRAMMAR_DISABLE_CACHE | False | 禁 xgrammar 缓存 | environ.py:169；compiler.py:18 |
| DEEPINFER_XGRAMMAR_CACHE_LIMIT_BYTES | 10GiB | xgrammar 缓存上限 | environ.py:170；compiler.py:19 |
| DEEPINFER_SO_BUILDER_CPUS | 4 | SO 匹配器 CPU 数 | environ.py:171 |
| DEEPINFER_PREFILL_ATTEMPT_INTERVAL | 70 | ALL 策略 prefill 尝试间隔 | environ.py:174-176 |
| DEEPINFER_PREFILL_ANY_ATTEMPT_INTERVAL | 100 | ANY 保底 prefill 间隔 | environ.py:177-178 |
| DEEPINFER_ZERO_OVERHEAD_SCHEDULING | 0 | 零开销（异步）调度开关 | environ.py:179；model_runner.py:78 |
| DEEPINFER_LOGGING_INTERVAL_STEP | 100 | 统计日志间隔 | environ.py:182 |
| DEEPINFER_NCCL_MEMORY_SAMPLE_INTERVAL_STEPS | 1000 | NCCL 内存采样间隔 | environ.py:183 |
| DEEPINFER_RINGBUFFER_WARNING_INTERVAL | 60 | ringbuffer 告警间隔 | environ.py:184 |
| DEEPINFER_GC_INTERVAL_STEP | 1000 | gc 间隔（COMPLETION ×10） | environ.py:185；base.py:104-106 |
| DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE | "off"（off/mask/compact） | YoCo prefill 截断模式 | environ.py:188-189；model_runner.py:106 |
| DEEPINFER_YOCO_PREFILL_KEEP_TOKENS | 0 | 截断保留 token 数（≥window+backtrack） | environ.py:191-194；model_runner.py:110-112 |
| DEEPINFER_BATCH_INVARIANT | 0 | batch 不变推理（NVIDIA only，NPU 断言关） | environ.py:197；runtime_config.py:61-69 |
| DEEPINFER_DISABLE_SYNC_GUARD | 0 | 关 forbid_cuda_sync 守卫 | environ.py:198-199 |
| DEEPINFER_PROFILE_TORCH_CUDA_MEMORY | None | torch 内存 history 录制 | environ.py:200；base.py:110 |
| DEEPINFER_ENABLE_MEMORY_TRACING | 0 | 内存 tracing（rank0） | environ.py:201；base.py:223 |
| DEEPINFER_PROFILE_HTTP_ENABLE | 0 | profiling HTTP 服务 | environ.py:202；llm_engine.py:238-240 |
| DEEPINFER_PROFILE_HTTP_PORT_BASE | 6070 | 同上端口基 | environ.py:203；profile_server.py:4-5 |
| DEEPINFER_TORCH_PROFILER_DIR | "/tmp" | torch profiler 落盘目录 | environ.py:204 |
| DEEPINFER_USE_MULTIMODAL_POOL | 0 | 多模态共享内存池 | environ.py:207；shared_memory.py:361 |
| DEEPINFER_MULTIMODAL_POOL_SIZE_GB | 8 | 池大小 | environ.py:208 |
| DEEPINFER_MULTI_MODAL_BUFFER_SIZE | 512 | 多模态队列深度 | environ.py:209；multimodal_processor.py:96 |
| DEEPINFER_MULTI_MODAL_WORKER_TIMEOUT | 1800.0 | 多模态 worker 超时 | environ.py:210 |

### 5.2 非 `envs` 的 os.environ（脚本/平台/三方库）

| 变量 | 默认 | 作用 | 出处 |
|---|---|---|---|
| TF_CPP_MIN_LOG_LEVEL | "3"（写死） | TF 日志级别 | deepinfer/__init__.py:36 |
| PYTORCH_NVML_BASED_CUDA_CHECK | "1"（写死） | NVML 检测 cuda 可用 | __init__.py:39 |
| TORCH_SYMM_MEM_ALLOW_OVERLAPPING_DEVICES | "1"（写死） | symmem（EPLB shuffle） | __init__.py:42 |
| CUDA_SCALE_LAUNCH_QUEUES | "4x"（写死） | launch queue 深度 | __init__.py:44 |
| CUDA_VISIBLE_DEVICES | 读 | 卡集合（llm_engine.py:188,371；base.py:127,330,352；runtime_config.py:17-26） | 多处 |
| ASCEND_RT_VISIBLE_DEVICES | 读 | Ascend 卡映射（platform.py:93-95；examples/_config.py:62-63） | platform.py:93 |
| PYTORCH_NPU_ALLOC_CONF / TASK_QUEUE_ENABLE / HCCL_BUFFSIZE / HCCL_CONNECT_TIMEOUT / HCCL_EXEC_TIMEOUT / HCCL_HOST_SOCKET_PORT_RANGE / HCCL_NPU_SOCKET_PORT_RANGE / TORCH_NPU_DEVICE_CAPABILITY | expandable_segments / "0" / "16" / 240 / 200 / auto / auto / "9.0"（后四 setdefault） | NPU 平台初始化写死 | platform.py:105-119 |
| MASTER_ADDR / MASTER_PORT | "localhost" / 23333−50 | 分布式 init | utils.py:225-226 |
| EP_AVOID_RECORD_STREAM | "1"（写死） | DeepEP 流记录规避 | runtime_config.py:33 |
| NCCL_NO_CACHE / NCCL_PXN_DISABLE / NCCL_CUMEM_ENABLE / NCCL_GIN_ERROR_QUERY_SEC | 写死（仅 GPU） | NCCL 调优 | runtime_config.py:36-40 |
| TILELANG_CACHE_DIR / DG_JIT_CACHE_DIR / EP_JIT_CACHE_DIR | `<DEEPINFER_JIT_CACHE_DIR>/{tilelang,deep_gemm,deep_ep}` | JIT 缓存分库 | runtime_config.py:49-51 |
| DEEPINFER_HF_MODEL_DIR | 读 | 默认模型本地副本目录 | examples/_config.py:42（README.md:70-71） |
| DEVICE_OFFSET | "0" | 起始卡号偏移 | examples/_config.py:57 |
| DEEPINFER_FUSED_SAMPLE_STRESS_TEST / DEEPINFER_FUSED_SAMPLE_DETAIL_LOG | "1" / 读 | fused_sample 压测/日志 | tilelang_ops/fused_sample.py:530,:601 |
| PROFILE / WORLD_SIZE | "1" / 读 | benchmark 开关与 world size | examples/benchmark.py:68,:74 |
| CONDA_PREFIX / VIRTUAL_ENV | 读 | setup.py 构建环境断言 | setup.py:55-58 |
| MAX_JOBS | 16 | 编译并发 | scripts/build.sh:7 |
| WHEEL_DIR | build/<tag>/vendor-wheels | vendor wheel 输出 | scripts/build_vendor.sh:25 |
| DEEP_SELECT_BUILD_TARGET_PLATFORM / FLASH_MLA_BUILD_TARGET_PLATFORM / DG_FORCE_BUILD | CUDA/ASCEND | vendor 构建目标变量 | scripts/build_vendor.sh:32-46 |

---

## 6. 文档 / 构建 / 运行硬性要求（摘录）

- 支持模型：仅 `DeepSeek-V4.1-Flash`（README.md:5-7）；默认 checkpoint `deepseek-ai/DeepSeek-V4.1-Flash-1017`（README.md:67-68）。
- 支持硬件：**NVIDIA SM100 GPU / Huawei Ascend 950 NPU**（README.md:33-36）。
- 前置：Linux、GCC ≥ 13.0、Python 3.12、CUDA 13（NVIDIA）、CANN 9.2（Ascend）（README.md:46-52）。
- 构建：空 Python 3.12 环境 + `export DEEPINFER_ACCELERATOR=nvidia|ascend` + `./build.sh`（README.md:54-66；build.sh:5-11 硬校验该变量）。
- 运行：`python examples/offline_inference.py`；本地权重用 `DEEPINFER_HF_MODEL_DIR`（README.md:65-73）。
- 依赖钉死：torch ≥ 2.7（pyproject.toml:5）、tilelang==0.1.15、tile-kernels==2.1.0、transformers==4.50.0、xgrammar==0.2.2（requirements.txt:16-21）；nvidia 线 torch==2.13.0+cu132 + flash-attn-4==4.0.0b34（requirements-nvidia.txt:3-5）。
- C++ 构建约束：必须 CXX11 ABI（setup.py:19 断言）；CUDA 线链接 `CUDA_HOME/lib64` 的 libcuda stubs（setup.py:70）；`-std=c++20 -O2`（setup.py:17）。
- 平台二分写死处：`build.sh:5-11`、`Makefile:1-12`、`setup.py:10-12`（accelerator_kind）、`platform.py:226`（ascend→NPU 否则 GPU）、`deepinfer/__init__.py:22-23`（非 nvidia/ascend 缺省按 nvidia）。
- 功能平台限定：batch-invariant 与确定性采样标注 NVIDIA only（README.md:27-28）；NPU 断言 `not DEEPINFER_BATCH_INVARIANT`（runtime_config.py:63）。
- benchmark 口径：prefill 4×SM100、decode 64×SM100，单 scale-up 域内（README.md:83）。
- 本次发布不含：KV cache 系统、VE/Prefill/Decode 分离、DP 副本间负载均衡（README.md:38-42）。
- `doc/` 无构建文档，仅 Q&A PDF 与 2 张 pareto 图（doc/ 目录实测）；PDF 内容未解析（二进制）。

---

## 7. 首次启动所需最小模块集合

按第 3 节调用链，`examples/offline_inference.py` → 首次生成完成所需：

**必选（import 链硬依赖）**

1. `deepinfer/__init__.py`、`environ.py`、`attrdict.py`、`logger.py`、`platform.py`、`config.py`、`timer.py`、`utils.py`、`sequence.py`、`sampling_params.py`、`shared_memory.py`、`multimodal_tokens.py`、`load_class.py`、`model_config_loader.py`
2. `deep_cluster/`（hardware 探测 + topology；accelerator_kind 需加 musa）
3. `deepinfer/_C` ← `csrc/`（pybind.cpp、engine/*、graph_timer、平台 utils；重编为 MUSA so）
4. `entrypoints/llm.py` + `engine/{arg_utils,engine_type,llm_engine,profile_server,stats_logger}.py`
5. `hugging_face/`（8 文件全需；tokenizer/config/weights/loading/parameters）
6. `worker/`（10 文件全需：base/worker/model_runner/cache_engine/cuda_graph_runner/dflash_cuda_graph_runner/runtime_config/decode_perf_cache/zos_status）
7. `model_executor/`：`model_loader.py`、`model_metadata_utils.py`、`model_output.py`、`sampling_inputs.py`、`utils.py`、`layer_utils.py`；`models/{__init__,deepseek,deepseek_vl,decoder_layer}.py` + `models/mtp/dflash.py` + `models/v4_modules/`（24 文件全量，builder 依赖链）+ `models/vision_encoder/`（deepseek_vl 硬 import）；`layers/`（9 文件 + `tilelang_ops/` cuda 后端 30 内核 + 公共 33）；`input_metadata/`；`parallel_utils/`（5 文件）；`eplb/`（2 文件）
8. `distributed/shm_broadcast.py`（parallel_state.py:11 硬 import）
9. `ve/`（llm_engine.py:54-55 顶层 import MultimodalProcessor/schema；纯文本请求不构造实例，但 import 不可省）
10. 三方：torch(+torch_musa)、flash_mla、deep_gemm、deep_ep、deep_select、tile_kernels、tilelang、transformers、safetensors、tokenizers、xgrammar（见下）、einops、pyzmq、posix_ipc、numpy 等（requirements.txt:1-21）

**条件依赖**

- `structure_output/`（xgrammar）：懒构造（llm_engine.py:330-342），仅 `so_args` 结构化输出时加载 → 首次纯生成可缺，但 requirements 里有 xgrammar==0.2.2。
- `npu_ops/`：仅 PlatformNPU（platform.py:141）；MUSA 需自建对应 ops 垫片（参考其 patch_imports 机制）。
- `models/v4_modules/engram*`：随 gpt_cfg.engram 存在而激活（builder.py:39-40）；V4.1-Flash-1017 是否启用 engram 未核实（需读 checkpoint config.json）。
- `worker/dflash_cuda_graph_runner.py`、MTP varlen 路径：`DEEPINFER_USE_NEXTN_DECODE=0` 且 `DEEPINFER_ENABLE_MTP_VARLEN=0` 时不激活（model_runner.py:73,82；worker.py:218），但模块 import 仍在链上。

**非必选**：`eval/`、`examples/`（除 offline_inference 外）、`doc/`、`tests/`、`vendor/`（MUSA 无对应子模块构建）、`engine/profile_server.py` 的 HTTP 功能（`DEEPINFER_PROFILE_HTTP_ENABLE=0` 默认关，但模块顶层被 llm_engine.py:35 import，含 FastAPI 懒加载）。

**MUSA 移植触点汇总**（按修改面排序）：① `deep_cluster/hardware/device.py:18-24` 加 musa 探测；② `platform.py` 加 PlatformMusa（tilelang_ops_backend 新值 + 分布式后端）；③ `setup.py:38-72` 加 MUSAExtension 分支；④ `build.sh`/`Makefile`/`scripts/build.sh` 加 musa case 与 `_so/musa-<arch>` 约定；⑤ `tilelang_ops/ops.py:13-22` 的分发机制容纳 Triton-MUSA 后端；⑥ 五大加速库（flash_mla/deep_gemm/deep_ep/tile_kernels/tilelang）的 MUSA 替身；⑦ `runtime_config.py:36-40,65-69` 的 NCCL/PDL/deterministic 分支按平台条件化。
