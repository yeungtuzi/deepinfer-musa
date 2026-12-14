# PLAN.md —— deepinfer-musa 主计划（唯一真相）

> 生成：2026-12-11。来源：Gemini Carbon 规划（`/root/lvllm/ag-repos/gemini-browser/runs/plan-20261211-130739-6d86a7/plan.json`）
> + 本地扫描（`docs/scan/CUDA_DEPS_SCAN.md`、`docs/scan/ARCH_MAP.md`，均带 文件:行 证据）
> + worker32093 实测探针（2026-12-11，见 §2.3）。
> 纪律：跨轮以本文件为准；原子任务清单见 `TASK_PLAN.md`；执行时产出者不自报验收（qwen4 路由复核）。

## 1. 目标与成功定义

把 DeepSeek 官方 **DeepInfer**（HEAD `8b16149`，官方仅支持 SM100 / Ascend 950）移植到
**MUSA / MTT S5000**（`worker32093`，torch_musa + Triton-MUSA），服务
`/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017`（475.1 GiB，单卡 80 GiB ⇒ 必须混合驻留）。

**移植成功的定义（P7 门禁，出处 Carbon plan §phases.P7）**：

1. 功能：1017 离线推理连续 100 条请求零崩溃、零显存泄漏；数值门禁保持 P5 标准
   （单层 cos ≥ 0.9995；首步 logits Top-1 一致率 100%、Top-5 重合率 ≥ 95%；64 tokens greedy 不发散）。
2. 性能（在 PRB-12/13 钉死的**并行轴组合**上评测；上游无 TP，轴为 DP/CP/EP/engram）：
   单卡混合驻留线（world=1）：冷 prefill T=8192 ≥ **1300 tok/s**（xiaotu-sglang 实测 1839.7 的 70%+）；
   decode BS=1 ≥ **16 tok/s**、BS=4 ≥ **30 tok/s**（xiaotu-sglang 实测 21.76 / 40.43）。
   多卡全驻留线（world≥2）：decode BS=1 步时须 ≤ 单卡线实测步时（扩卡必须增益，否则钉回单卡/混合）。
3. 隔离性：上游 NV/Ascend 核心文件侵入 ≤ 15 行（仅平台注册钩子）；GPU0 零触碰。
4. 产物：`docs/musa/BENCHMARK_ACCEPTANCE.md` + 动态维护的 `docs/musa/SLOW_OPS_BACKLOG.md`。

## 2. 环境基线（2026-12-11 实测，勿重新发现）

### 2.1 上游（本地只读树 `/root/lvllm/data/refs/deepinfer`，git `8b16149`）

- 构建：`build.sh` 以 `DEEPINFER_ACCELERATOR=nvidia|ascend` 二值分派（`build.sh:5-11`）；
  `deepinfer._C` 走 `CUDAExtension`（链 `cuda` + `CUDA_HOME/lib64/stubs`）或 NPU `NpuExtension`
  （`setup.py:38-72`）；C++20 + `_GLIBCXX_USE_CXX11_ABI=1`；Python ≥3.12（`pyproject.toml:16`）。
- `csrc/` 33 文件、**0 个 .cu**；CUDA 专有仅 `csrc/cuda_utils.cpp`（cuMemAlloc/cudaIpc*/CUDAStream）
  与 `csrc/graph_timer/graph_timer_cuda.cpp`（cudaEvent/cudaGraph 节点 API）。其余 31 个 .cpp 为纯 CPU scheduler。
- 内核依赖（模型构建期 import，全部无 MUSA 变体）：`flash_mla`、`deep_gemm`、`deep_select`、
  `deep_ep`、`tile_kernels`、`tilelang`（cuda/asc 双后端，`tilelang_ops/ops.py:13-22` 分发）。
- 平台抽象只有 GPU/NPU 两态（`platform.py:14-16,222-227`）；`accelerator_kind()` 只认
  ascend/nvidia/cpu（`deep_cluster/hardware/device.py:18-25`）；`torch.cuda.*` 引用 492 处。
- NPU 先例（移植参照）：`npu_ops/patch_imports.py` 用 `builtins.__import__` 钩子做模块替身；
  `platform.py:136` 给 `torch.npu.Stream` 注入 `.cuda_stream` property。
- 降级开关：`DEEPINFER_ENFORCE_EAGER`（`environ.py:154`）可关 CUDA Graph。59 个 `DEEPINFER_*` 环境变量
  （`environ.py:97-210`）。

### 2.2 目标平台（同工作区 xiaotu-sglang 的既有实测，出处见其 README §4 与 AGENTS.md §2/§3）

- torch_musa；容器镜像 `xiaotu/sglang-musa52:*`；MUSA SDK `/usr/local/musa`（`mcc` 为 clang 系）。
- 硬件实测：fp8 GEMM 4096³ = 703 TFLOPS；bf16 GEMM 374–397 TFLOPS；bf16 GEMV 带宽 1278–1297 GB/s；
  Triton `tl.dot` bf16 90–95 / fp8 74 TFLOPS；**Triton fp8 + num_stages≥3 非法访存**；
  **捕获期内存分配不支持**，零分配图捕获可用（48 层算子链 2.90×，arena 分配器）。
- 可复用资产（`repos/xiaotu-sglang`，已在 S5000 跑通同款 1017）：MP31 FP8 Prefill GEMM
  （603.3 TFLOPS）、MXFP4 MoE（537 GB/s，cos=1.000000）、两遍稀疏 MLA（812→366 ms）、
  `musa_graph_arena.py` + `arena_alloc.c`、`MUSA_PERF_PITFALLS.md`（506 行坑清单）。

### 2.3 worker32093 探针（2026-12-11，本计划新增）

| 项 | 实测 | 含义 |
|---|---|---|
| 家目录 / 工作区路径 | `HOME=/home/mccuseradmin`；**无 `/root/lvllm`**；`/home/mccuseradmin/s5000` 存在 | Carbon 原稿的 `/root/lvllm/repos/deepinfer-musa` 在 worker 侧不成立 ⇒ **用户定（2026-12-11）：工作区 = `/home/mccuseradmin/deepinfer-musa`**（lead 侧保留 `repos/deepinfer-musa` 作文档/计划hub） |
| 容器 | `sgl52run`（image `xiaotu/sglang-musa52:v1`）**Exited 7 天前**；`qfn-looped-mtp` / `qfn-looped-mtp-50k`（image `sgl52run-persist`）在跑，`torch.musa.device_count()==2`（2× MTT S5000） | **用户定（2026-12-11）：新建独立容器 `deepinfer-musa`**（镜像 `xiaotu/sglang-musa52:v1`），不复用 `sgl52run`（ds41f 线，端口 31010）也不挤占 `qfn-looped-mtp` |
| Python | worker 宿主仅 `python3.10`；容器内亦 3.10 | 上游要求 ≥3.12 ⇒ PRB-01 探针 + 垫片/降级脚本（P0） |
| 磁盘 | `/home` 余 295 G | 工作区 + venv + 权重子集足够 |
| GPU | host 共 **8× MTT S5000**（`/dev/dri/renderD128–135`，单卡 79.9 GiB）；`qfn-looped-mtp` 占 2 卡（实测 used 0.6 GiB，空闲）；**用户 2026-12-11 授权全部 8 卡** | 护栏改为"水位排除 + 选定集合落盘"；拓扑（TP）由 P0 探针决定，见 §4.1 |

### 2.4 隔离方案（用户 2026-12-11 要求）

- **目录**：worker 侧 `/home/mccuseradmin/deepinfer-musa/`（源码 + venv + 构建产物，用户 2026-12-11 定）；
  lead 侧 `repos/deepinfer-musa/` 只放计划/扫描/报告。
- **容器**：新建 `deepinfer-musa` 容器（镜像 `xiaotu/sglang-musa52:v1`），挂载上述目录；
  端口段 **29610–29699**（避开 31000/31010/31011 与 blender 渲染任务）。
- **显存**：8 卡全授权（2026-12-11）；`guard_gpu.py` 排除占用 >8 GiB 的卡（他任务残留），
  选定卡集合写进 `scripts/env_musa.sh`；拓扑 TP∈{1,2,4,8} 由 P0 探针（PRB-12）决定，不预先钉死。
- **环境变量**：`scripts/env_musa.sh` 统一入口——`MUSA_VISIBLE_DEVICES=<选定卡>`、
  `MUSA_HOME=/usr/local/musa`、`DEEPINFER_ACCELERATOR=musa`、**清空 `CUDA_HOME`/`CUDA_PATH`**
  （防 NV 头文件污染）、`MASTER_PORT=29610`、`ulimit -c 0`（禁 coredump）、
  `PYTHONPATH` 不含 sglang 路径；venv 用 `--system-site-packages` 复用容器 torch_musa，
  安装一律 `--no-build-isolation --no-deps`（厂商 pip 源 403）。
- **git**：worker 侧从本地参考树 clone，独立分支 `musa-port`；`main` 保持干净用于对比上游。

## 3. 策略总决策（B-then-A，含用户三原则）

**路线对比**（出处 Carbon plan §plan_summary）：

| 路线 | 内容 | 取舍 |
|---|---|---|
| A 直接重写 | 先重写全部 vendor 包 + tilelang/tile_kernels 再启动引擎 | 前置阻塞重、联调周期不可控 |
| C 只借算法 | 不搬框架，把 DSpark/SWA/async 借给 xiaotu-sglang | 放弃 C++ scheduler、变长验证、SWA 的生产级架构，违背迁移目标 |
| **B-then-A（推荐）** | 最小可启动骨架（shim + 标准算子 + EAGER + 分层权重）→ 数值对齐 → 逐个嫁接原生内核与图捕获 | 判据：NPU 分支已证明 `__import__` 劫持可不动主干（`npu_ops/patch_imports.py`）；同机 xiaotu-sglang 已沉淀全部高性能内核可按契约嫁接 |

**用户三原则（2026-12-11，贯穿全阶段）**：

1. **NV 线对齐接口与行为契约**：以 NV 路径的张量形状/dtype/layout/调度状态机为唯一契约；
   SM100 特化指令/融合路径先回退标准算子组合求等价结果，不死磕 1:1 复刻。
2. **Ascend 线兜底/绕行思维**：显式管理 Host 内存锁定、控制通信缓冲/超时、未对齐特性做开关隔离；
   分层策略 **先能跑 → 再算对 → 最后算快**；首期强制 `DEEPINFER_ENFORCE_EAGER=1`，
   慢算子记入 `SLOW_OPS_BACKLOG.md`。
3. **MUSA 独立分支不硬揉**：适配层落点独立目录——`deepinfer/musa_ops/`、`csrc/musa/`、
   `deepinfer/tilelang_ops/musa/`、`deepinfer/platforms/musa.py`、`deepinfer/worker/musa_graph_runner.py`；
   上游 NV/Ascend 文件零修改（仅注册钩子），便于 rebase 上游更新与后续混合推理扩展。

## 4. 阶段（P0–P7）

| 阶段 | 目标 | 入口条件 | 退出判据（可观测） | 工作量 | 回退 |
|---|---|---|---|---|---|
| **P0** 环境隔离 + 探针基线 | worker 工作区/容器/venv/护栏脚本；11 项事实探针（§5） | 参考树可读；worker 可达 | `source scripts/env_musa.sh && python3 scripts/probes/run_all_probes.py` exit 0 且产出 `docs/musa/PROBE_REPORT.md`；`compileall` 在 3.10 下零 SyntaxError | 1.0 人日 | 3.10 语法不兼容 >50 处 ⇒ AST 降级脚本或容器内装 3.12 venv |
| **P1** MUSA 独立平台层 | `PlatformMusa` + `accelerator_kind()='musa'` + `_so_platform_tag='musa'` + S5000 bf16 上限 + host pin + `mccl` 后端名 | P0 退出；探针确认设备管理与 MCCL 契约 | `DEEPINFER_ACCELERATOR=musa python3 -c "...get_platform().name=='musa'"` 返回 0，无顶层 CUDA 初始化异常 | 1.0 人日 | `musaHostRegister` 失败 ⇒ `pin_memory()` 兜底 + 告警 |
| **P2** 构建链 + `_C` 扩展 | `requirements-musa.txt`、`build.sh` musa 分支、`MusaExtension`、`csrc/musa/{musa_utils,graph_timer_musa}.cpp`；31 个纯 CPU scheduler 文件零改动 | P1；探针确认 mcc C++20/ABI 与 musa_runtime_api 符号 | `bash build.sh` exit 0；`import deepinfer._C` 成功；scheduler 单测通过 | 1.5 人日 | 无 graph 节点内省 API ⇒ timer 降级整图 Event 计时/空桩 |
| **P3** `torch.cuda.*` 492 处适配 | `torch_cuda_bridge.py`（优先 `torch_musa.core.cuda_compatible`）；修模块级副作用（`ve/schema.py:50`）；**禁止全树硬替换** | P2；探针给出覆盖率缺口清单 | `pytest tests/musa/test_torch_cuda_compat.py` 全过；worker/timer/ve/shared_memory import 无异常 | 1.0 人日 | 顽固属性（`cudart()` 等）收口到 PlatformMusa 显式虚方法，调用点 ≤10 处分发 |
| **P4** shim 兜底 + 分层权重加载（**先能跑**） | `patch_imports` 劫持 6 包；`tilelang_ops/musa/` 第三后端；`hybrid_weight_loader`（4 层调试模式 + 全量混合模式）；`ENFORCE_EAGER=1` 跑通 offline_inference | P3；权重只读挂载就绪 | `MUSA_VISIBLE_DEVICES=<卡> DEEPINFER_ENFORCE_EAGER=1 python3 examples/offline_inference.py --max-tokens 16` 无崩溃、输出非乱码；产出首版 `SLOW_OPS_BACKLOG.md` | 3.0 人日 | 全量加载太慢 ⇒ `DEEPINFER_MUSA_DEBUG_LAYERS=4` 截断先跑管道 |
| **P5** 数值对齐 + 原生内核替换（**再算对**） | 双 Golden（xiaotu-sglang MUSA 路径 + CPU FP32 单层参考）逐层对拍；按慢算子清单替换 flash_mla→两遍稀疏 MLA、deep_gemm→MP31 FP8 GEMM/MXFP4 MoE | P4 闭环；xiaotu-sglang `.so`/`.mu` 容器内可访问 | 8 条固定 prompt、temperature=0：单层 cos ≥ 0.9995；首步 Top-1 100%、Top-5 ≥ 95%；64 tokens greedy 不发散 | 3.0 人日 | 任一内核接入后 cos<0.999 或 IMA ⇒ `DEEPINFER_MUSA_DISABLE_FAST_<OP>=1` 秒级回退 |
| **P6** 零分配图捕获 | 复用 `musa_graph_arena.py`/`arena_alloc.c`；独立 `musa_graph_runner.py`（不污染 CUDA runner）；捕获前 ≥2 步 warmup 锁 buffer | P5 门禁全绿 | 关 EAGER 后 GPU1 捕获 BS=1,2,4 decode 图、回放 128 步零报错；图 vs Eager greedy 序列 100% 一致；decode 延迟降 ≥ 30% | 2.0 人日 | DSpark varlen 动态 shape 破坏零分配 ⇒ padding 分桶固化或变长分支单独回退 Eager |
| **P7** 端到端验收（**最后算快**） | 标准基准 + 100 条请求稳定性 + SWA/deterministic/DSpark 契约回归 + 侵入度统计 | P6 稳定 | §1 成功定义四项全达成 | 1.5 人日 | 吞吐 <70% ⇒ MUSA Event 逐算子剖析更新 backlog Top-5，追加 overlap 任务 |

合计约 **14 人日**（不含等待与返工）。

### 4.1 拓扑决策（PRB-12 实测后改写：**上游没有 tensor parallel**）

**源码事实（T3，`config.py:150-180`）**：`ParallelConfig` 只有 **DP / CP / EP / engram** 四轴，
`world = max(CP×DP, engram_parallel_size)`；不存在 TP。⇒ 本计划的"TP=8"一律改写为
**并行轴组合**（如 EP8、DP2×EP4、CP2×EP4）。

**每步通信结构（T3 静态清点）**：
- decode 主路径是 **DeepEP all-to-all**：每 MoE 层 1 对 × 43 层 = **86 次/步**（`v4_modules/mlp.py:578/604`）；
- all-reduce 仅在 **DP>1** 时每步 **1 次**（`llm_engine.py:677`）⇒ 用户提示的"TP=8 的 MCCL 延迟"
  在真实主路径上**不是**主项，AR 口径只对 DP 轴有意义。

**PRB-12 实测 all-reduce 延迟（µs/次，100 次取中位，设备张量在计时外）**：

| world | 5 KiB | 64 KiB | 256 KiB | 1 MiB |
|---|---:|---:|---:|---:|
| 2 | 65.8 | 63.9 | 83.4 | 82.9 |
| 4 | 76.0 | 70.8 | 72.7 | 130.5 |
| 8 | 131.0 | 108.5 | 127.9 | 224.0 |

拓扑（`mthreads-gmi topo -m`）：8 卡两两 **MT2 全互联**（非 PCIe 环），NUMA0 = GPU0–3、NUMA1 = GPU4–7；
world8/world4 = 1.72×、world4/world2 = 1.15×（亚线性）。⚠ 该数字与 xiaotu-sglang 记录的
MCCL 2.4.0/2.30.4 口径（TP=2 8.96–24.07、TP=4 40.5–53.5 µs/AR）不同源，不可混用。

**显存账本（T3c 静态核算，commit 3a9545b，`docs/musa/MEMORY_LEDGER.md`）**：
- 权重分类（合计 475.24 GiB，与 index `total_size` 零偏差）：routed experts 268.95（56.6%）/ engram 大表
  189.13（39.8%）/ draft 7.39 / attention 4.72 / shared expert 1.32 / embedding 1.23 / lm_head 1.23 / vision 0.90。
  单层 experts 6.724 GiB vs 单层稠密 ≈0.158 GiB ≈ **42:1** ⇒ EP 是唯一有效切分轴；KV = **8760 B/token**。

| 配置 | 每卡权重 GiB | 余量 GiB | KV 容量 | 判定 |
|---|---:|---:|---:|---|
| **EP8 + engram 驻主机（用户 2026-12-11 定，主路线）** | **44.91** | 30.99 | **~3.8M tok** | ✓ 与 xiaotu-sglang 3.15M–4.66M 同量级 |
| EP8 全 GPU（engram 在卡） | 68.55 | 7.35 | ~0.90M tok | ✓ 可行但 KV 不足 `4×256K` |
| EP4 / DP2×EP4 / CP2×EP4 | 126.65 | — | — | ✗ engram/稠密每卡各 1 份；CP 不减权重（`weights.py` 无 cp 分支）|
| EP4 + 专家驻 CPU | 57.73 | 18.17 | ~2.2M tok | ✓ 备选 |
| world=1 混合（专家/engram 驻 CPU） | 10.45 | 65.45 | ~8.0M tok | ✓ 单卡兜底 |

**engram 驻主机（决策依据，2026-12-11）**：
- 上游**已支持**：`engram.py:196-203` `cuda_view_for_write` 对 `p.device.type == "cpu"` 分支
  "CPU weights keep their original storage"（构建设备侧可写的视图、权重留在原 CPU 存储）；
  `NgramEmbedding` docstring（`engram.py:70`）"weights live in the userbuffer, fetched across ranks by hash"。
- 同工作区先例：xiaotu-sglang 的 1017 线即"双 host Engram 大表"（README 案例三配置段）。
- 主机内存实测：**2267 GiB 总 / 2197 GiB 可用**（2026-12-11 `free -g`）⇒ engram 189.13 GiB（按 engram 轴
  每 rank 约 23.64 GiB）放主机无压力。
- ⇒ 生效的 MUSA 侧要求：① **取行走"CPU gather + pinned staging + H2D"，不用零拷贝**（PRB-14 实测，
  见下）；② `deep_ep.EngramBuffer` 的 `fetch` 替身要按 hash 取行（fp8 + sf，无 TMA；
  上游用 `use_tma_aligned_col_major_sf=True`）；③ `tile_kernels.engram.{fused_weight,engram_gate_fwd}`
  属 PRB-09 必经入口，需实现。
- **PRB-14 实测（Neon，commit 60b75cd，2026-12-11，`docs/musa/PROBE_HOST_ZC.md` 70 行）**：
  - 未注册 CPU 张量走上游 `cuda_view_for_write` 零拷贝在 S5000 上**必报 rc=700（illegal memory access）**；
  - 264 B×K 随机取行：显式 `CPU gather + pinned staging + H2D` **27.03–32.52 µs**，比零拷贝 kernel gather
    （60.30–64.90 µs）快 **~2×**；
  - 对 189.13 GiB 全表 `musaHostRegister` 会锁死物理页并触 OS/驱动上限 ⇒ 不采用全表注册；
  - 两层（L1+L14）每 token 串行取行合计 **54.06–65.04 µs**（K=8…64），占 BS=1 目标步时 62.5 ms 的 <0.11%。

**all-to-all 实测（T3b/PRB-13，commit 5829b89，2026-12-11）**：单次 ≈ **70 µs 固定底板**（载荷放大 16× 仅变 ≤13%），
EP8/EP4 = **0.89–1.23×**（10 个逐轮比值全部 < 1.5×，噪声地板 ±12%）；每步 86 次串行 EP8 = **4.27–4.97 ms**
（中位 4.4 ms，队列因子 0.50–0.83，无排队退化）。载荷口径已按源码更正：
`bytes = tokens × topk × hidden × 2`，hidden=5120（`config.json:25`）、topk=6（`config.json:54` → `mlp.py:167`）；
EP8 每卡字节随 EP 规模下降，探针未缩放 ⇒ **EP8 数字偏保守**。

**决策规则（改写）**：
1. **门禁不触发**：EP8 all-to-all = 0.89–1.23× EP4（< 1.5×）⇒ 通信延迟**不构成**"钉 4 卡"的理由；
   每步 4.4 ms 占 BS=1 目标步时 62.5 ms 的 **~7%**，低于 ADR-001 的 30% 触发线 ⇒ **T13b 不立项**（保留重评估条件）。
2. PRB-12 用 AR 估出的 11.27 ms/步作废，一律以 a2a 的 4.4 ms/步为准。
3. 单卡混合驻留（T12 线）判据 = "单卡放不下 43 层 MoE 权重而 2 卡放得下"；**主路线 = EP8 + engram 驻主机**
   （44.91 GiB/卡、KV ~3.8M tokens），备选 = EP4+专家 CPU（2.2M）/ 单卡混合（8M）。
   ⇒ T12 的 `hybrid_weight_loader` 扩展为"专家在卡 + engram 在主机"的统一驻留层（新增 T9b/T9c/T12b）。
4. **新增 PRB-14（go/no-go）**：MUSA 上"主机注册内存能否被设备侧直接读写"（对应上游
   `cuda_view_for_write` 的零拷贝假设）。通 ⇒ 走零拷贝视图；不通 ⇒ 显式 pinned + H2D gather（多一次拷贝，
   行数很小，可接受）。
5. **低延迟集合通信（用户 2026-12-11 提出，ADR-001）**：xiaotu-sglang 已用 LSA AR（三档 grid、
   256 B cacheline 切片、`__threadfence_system`）把 TP=4 的 AR 压到 12.18–37.18 µs（MCCL 的 1.21–3.63×）。
   本框架的对应面是 **MoE dispatch/combine 的小包 all-to-all**（每层每 peer ≈14 KiB@bs=1）；
   判定与设计见 `docs/design/ADR-001-low-latency-collectives.md`，触发条件达成后立 T13b。
4. **LSA AR 嫁接在本框架无落点**（CP 路径走 `userbuffer.cp.all_gather`，`attn.py:61`）；要嫁接的对象是
   **Cp userbuffer / DeepEP 等价物**，不是 xiaotu-sglang 的 LSA AR 内核。

**IPC 结论（PRB-05 + 静态核实）**：`musaIpcOpenMemHandle` 恒 rc=1 且失败后污染设备上下文（后续 kernel 报
muDNN err 1）⇒ **禁止探测式调用**；而 `CudaIPCWrapper`（`deepinfer/utils.py:47-70`）只被
`tests/distributed/test_expert_shuffle.py`（EPLB 专家重排）使用，**主推理路径不用 GPU IPC**
⇒ 单机推理不受阻，EPLB/shuffle 测试线改 POSIX shm + pinned H2D 或直接跳过。

**门禁**：本节的轴组合在 PRB-13 后钉死，写入 §4 各阶段与 P7 对比基线。

## 5. go/no-go 探针清单（PRB-01…12，P0 执行）

| id | 主题 | 方法 | 期望 | 失败替代 |
|---|---|---|---|---|
| PRB-01 | Python 3.10 vs ≥3.12 语法 | 容器 3.10 下 `compileall` 全树 + AST 扫 `typing.Self/override`、PEP695 | 零 SyntaxError；少量 typing 符号走 `typing_extensions` | 一次性 AST 降级脚本；或容器内装 3.12 venv |
| PRB-02 | torch 2.9/2.11 vs 上游 2.13 API | 扫 `torch.library/compile/amp/custom_op` 等并反射实测 | 核心 API 在 2.11 存在；选定基线容器 | `musa_ops/torch_compat.py` 补 wrapper |
| PRB-03 | mcc C++20 + CXX11 ABI | `MusaExtension` 编最小 pybind11 扩展（concepts/std::span） | 符号与 `libtorch_python.so` ABI 一致 | scheduler 31 个 cpp 交 g++≥13，`csrc/musa/*.cpp` 用 C++17 头接口交 mcc 联合链接 |
| PRB-04 | `torch.cuda.*` 492 处去重符号覆盖度 | 提 ~35 个符号逐个 `getattr(torch.cuda, sym)` 测 `torch_musa` 映射 | ≥85% 可直接映射 | 缺口收口 `torch_cuda_bridge.py` monkey-patch |
| PRB-05 | MUSA IPC / `cudaHostRegister` 对应物 | C++/ctypes 测 `musaIpcGetMemHandle/Open`、`musaHostRegister`（双进程） | 锁页成功；IPC 可用 | 退回 POSIX shm + H2D 异步拷贝；或 `pin_memory()` |
| PRB-06 | MUSAGraph `keep_graph` / raw graph 句柄 | 实测 `capture_begin` 签名与 raw 属性名、`musaGraphGetNodes` | 零分配捕获回放正常（已有 2.90× 实测支撑） | 包装吞掉 `keep_graph`；timer 降级整图计时 |
| PRB-07 | `musaEvent` 计时精度 / 捕获期 `is_current_stream_capturing` | 正常流与捕获流分别测 `record()` | 捕获期返回 True 可安全跳过计时 | 软件级 TLS 标志双重兜底 |
| PRB-08 | MCCL pg 后端名与 `ProcessGroupNCCL.Options` | GPU1+2 双进程 `init_process_group(backend='mccl')` + pg_options | `mccl` 连通；`pg_options` 置 None | TP=1 阶段跳过 MCCL；多卡复用 LSA All-Reduce 经验 |
| PRB-09 | tilelang/tile_kernels 必经子集 | 静态追踪 1017 默认路径实际调用的算子名 | 定位 ~6–10 个核心入口，可等价实现 | 非核心特性设门禁报错引导关开关 |
| PRB-10 | xgrammar 等纯 CPU 依赖可用性 | 容器离线 `find_spec`（pip 403） | 90% 复用容器已有包 | `xgrammar` 置可选 lazy import，仅禁 structured outputs |
| PRB-11 | 475 GiB 权重分层驻留账本 | 分析 `model_loader.py:70`/`deepseek.py:446` 加载流 + xiaotu-sglang 内存账本 | 显存预算表（常驻 ~48 GiB + KV ~20 GiB + 激活 ~8 GiB，余驻 Host） | 首期 4 层裁剪（~38 GiB）验证管道，再全量 |
| PRB-12 | **拓扑与 MCCL 延迟**（8 卡授权后新增） | {2,4,8} world size × {5 KB,64 KB,256 KB,1 MB} 测 AR 延迟；清点 DeepInfer 并行配置下每步 AR 次数；对照 xiaotu-sglang TP=2/4 实测 | 已完成：AR 表见 §4.1；**上游无 TP**，轴为 DP/CP/EP | 见 §4.1 决策规则 |
| PRB-13 | **all-to-all（EP）延迟**（T3 结论新增，真实主路径） | `probe_runtime_c.py --op alltoall`，world {2,4,8} × 典型 token/专家载荷；对照 86 次/步 | 定 EP8/EP4；EP8 ≤1.5× EP4 则全驻留 | EP8 >1.5× EP4 ⇒ 钉 4 卡（DP2×EP4） |

### 5.1 探针结果（滚动记录；完整报告见 `docs/musa/PROBE_*.md`）

- **PRB-01/02/10（T2，commit ddeb0fc，2026-12-11）**：`docs/musa/PROBE_PY_TORCH.md`（93 行）。
  - 语法：3.10 下 SyntaxError **2 处**；PEP695/typing 模式扫描 6 处（`typing.Self`×4 ⇒ `typing_extensions` 垫片）。
  - torch 2.9.1 缺口 **4 符号**（全在 NPU 路径：`torch.npu.Stream.cuda_stream`/`set_device`/`current_device`、
    `torch._C._accelerator_setAllocatorSettings`）+ 命名差异 3 个（`torch.pytree`/`torch.utils.pytree`/`torch.scaled_mm`
    ⇒ 实测 `torch.utils._pytree`/`torch._scaled_mm`/`torch.musa` 在）⇒ 垫片落点 `deepinfer/musa_ops/torch_compat.py`。
  - 依赖缺口（阻塞首次启动 5 项）：`einops`、`posix_ipc`、`pyzmq`、`tilelang`、`tile-kernels`；
    `xgrammar` 条件/懒构造；`orjson` 非阻塞。版本差异 8 项，最关键 **numpy 1.23.5 ≠ 上游 2.3.5**。
  - ⇒ T4 需额外处置：5 项阻塞依赖的**离线获取**（pip 源 403 ⇒ 本地 wheel / 源码编译 / 可选化降级三选一逐项判）。
- **PRB-03…09/12（T3，commit f121d5b + 0af6973，2026-12-11）**：`docs/musa/PROBE_REPORT.md`（256 行）。
  - PRB-03 mcc（clang 14）编 C++20 pybind11 扩展 rc=0、`std::span`/`concepts` 可用、CXX11 ABI 确认；
    需绕开 `torch.utils.cpp_extension`（直调 mcc）。
  - PRB-04 上游实际用 26 个 `torch.cuda.*` 符号（非 35），`hasattr` 双侧不缺；**4 个需桥接**：
    `cudart`、`CUDAGraph`、`is_current_stream_capturing`、`sync_debug_mode`。
  - PRB-05 IPC：符号齐全、`musaHostRegister` rc=0，但 `musaIpcOpenMemHandle` **恒 rc=1 且污染设备上下文**
    ⇒ 禁止探测式调用；主推理路径不用 GPU IPC（只 EPLB 测试用）⇒ 不阻塞。
  - PRB-06 MUSAGraph：`capture_begin(pool, capture_error_mode)`，**无 `keep_graph`、无 raw graph 属性**；
    `musaGraphGetNodes` 存在；零分配捕获 1 KiB replay 数值正确。
  - PRB-07：正常流计时正常；捕获期 `is_current_stream_capturing()`=True ✔；**捕获期 `elapsed_time` 抛错**
    ⇒ 计时只能放 replay 外层。
  - PRB-08：`backend='mccl'` 两进程通（128.0）；`'nccl'` 无 NCCL；`ProcessGroupNCCL` 不存在 ⇒
    `platform.py:83-90` 必炸；`parallel_state.py:186` 白名单缺 `"mccl"` 会跳过预热。
  - PRB-09：tilelang/tile_kernels 必经入口 **10 个（8 个 1017 默认必经）**；`ops.py` 无 musa 后端，
    `platform.py:57` 只有 `"cuda"`。
  - PRB-12：AR 延迟表与 MT2 拓扑见 §4.1；**上游无 TP**（DP/CP/EP/engram）。
- **PRB-11 细化 / 显存账本（T3c，commit 3a9545b，2026-12-11）**：`docs/musa/MEMORY_LEDGER.md`（109 行）。
  权重分类对账零偏差；EP8 = 68.55 GiB/卡（KV ~0.90M tok）、EP4 不可行（126.65）、EP4+专家 CPU = 57.73
  （KV ~2.2M）、单卡混合 = 10.45（KV ~8.0M）；KV 8760 B/token（主 fp4 288/ratio + indexer 408 B）。
  未覆盖：SWA 层数（attn_module_list 运行时构建）、激活峰值、EPLB 冗余专家占用。
- **PRB-13 all-to-all（T3b，commit 5829b89，2026-12-11）**：单次 ≈70 µs 固定底板；EP2/EP4/EP8 三档
  64 KiB–1 MiB 全矩阵（两轮各 4000 iter/cell）；每步 86 次 EP8 = 4.27–4.97 ms；EP8/EP4 ≤1.23×
  ⇒ 门禁不触发，**定 world=8 / EP8**。局限：DeepEP 真实非均匀 dispatch 与 async 重叠未测
  （`deep_ep` 不可导入）；建议前置门禁 `preflight_ep.sh`：128 KiB EP8 步时 ≤6.5 ms、单次 ≤150 µs。
- **T13/T13b 首次闭环进展（2026-12-12，commit e85c431/91fabaf/ce131c8/eddcd29/12762b2）**：
  - 加载口径全通：8/8 rank `params=1219 / experts=4280 / engram_rows=9.6M`；每卡 45.197 GiB（experts 34.459 + dense 10.739），
    主机 pinned 23.604 GiB；`checkpoint` 91.97 s、`load_model` 105.0 s（8 rank 87.3–107.7 s）。
  - 累计修掉 **20 个**桥接/平台/读取/kernel/替身断点（含 `Tensor.cuda`、`setAllocatorSettings`、`get_actual_num_gpus()==0` 除零、
    e8m0 `torch.cat`、`batched_transpose_weight_sf`、`norm_tl`、`expand_swa_index_tl`、FP8 tuple dispatch、fp4 int8 识别、psum 累计语义等）。
  - **MoE 已跑通**：profiling 前向 `routed_experts | 268.945 ms | 92160 | gpu_ep`。
  - **dispatch 契约已定**（`mlp.py:487/596/506`）：`do_expand=True` 每 `(token,topk)` 槽位一行、按本地专家分块；
    `psum` = 逐专家原始计数再累计，末项=本 rank 行数（此前双重 cumsum 导致 6× 膨胀）；`combine` 的 `bias` 每 token 一行、必须撤销展开。
    契约测试 `test_ep_dispatch_contract.py` 在 EP1/EP2 双跑 7 passed（cos 0.999999）。
  - **剩余门禁阻塞**：engram 跨 rank 取行（`engram_buffer.py:137` IndexError）——上游传全局 hash、替身只存本地分片 ⇒ T13c 处理。
  - 环境事实：**torchrun 在本机 c10d rendezvous 挂死**（改用上游 spawn 启动器）；8 卡全可见时 `pytest tests/musa` 挂死（用 2 卡跑）。
- **T11c `tilelang_ops/musa` 第三后端（Neon，commit d88acc5，2026-12-12）**：`core_ops.py` 252 行 + `kv_ops.py` 293 行 +
  `stubs.py` 53 行 + 测试 138 行；#1–#7 必经入口纯 torch 参考实现，其余导出名抛 `KernelUnavailableError`（符合
  `ops.py:26-32` 约定），不 import tilelang（避免 SIGABRT）。
- **T12b EP8 权重驻留（Neon，commit 0b96cfa，2026-12-12）**：`hybrid_weight_loader.py` 256 行 + `model_loader.py` 9 行钩子 + 测试。
  **dry-run 账本与 T3c 一致（44.91 GiB/卡）**；2 层真加载 12/12 抽样 md5 校验通过；
  **全量 EP8 真加载 8 卡并行 52.5 s**（单 rank 31.2–43.6 s）：每卡 13,425 张量 / 45.197 GiB 权重 / `gpu_alloc` 45.361 GiB /
  余 **27.26–27.57 GiB**，engram 主机分片 23.604 GiB/rank（pinned），peak RSS 48.5 GB，**48/48 抽样 md5 校验通过**。
  未实现：把逐张量流式循环替换成 `V41Builder` 参数就地填充（待 T13 模型实例构图后衔接）。
- **PRB-16 tilelang MUSA 目标（commit 6389f15，2026-12-12）**：`docs/musa/PROBE_TILELANG_MUSA.md`（44 行）。
  **结论：tilelang 0.1.15 无 MUSA 目标**——detector 只有 cuda/hip/ascend/metal（`cuda/target.py:168-170` 等）、
  TVM kind 无 musa、全包 1137 个 .py 里 `musa|mtgpu|mp_31` **0 命中**、`lib/*.so` 无 musa 串；
  `target="musa"`/`{"kind":"musa"}` 均 AssertionError（`backend/target.py:96,105-107`），`target="cuda"` **SIGABRT**
  （cudart stub 缺失，`CUDA_HOME=/usr/local/musa` 不救）；7 个变体最小 kernel 全部零产物。
  ⇒ 路线 **B**：`tilelang_ops/musa/` 必须自建（`platforms/musa.py:43` 已声明 backend="musa"，
  `ops.py:15` 会 import 该包），cuda/ 30 文件中 18 个显式 `target="cuda"`；PRB-09 十必经入口 #1–#7 走手写替身，
  #8/#10（T11a）与 #9（T11b）已覆盖。
- **NV 契约规格（commit 4c71171，2026-12-11）**：`docs/musa/CONTRACT_SPEC.md`（141 行 / 87 表格行），
  从调用点静态抽取 5 包契约：`flash_mla` 4 符号、`deep_gemm` 30、`tile_kernels` 22、`deep_select` 1、`deep_ep` 10
  （含各类最小方法集）；替身实现顺序前 5 = flash_mla 三符号 → deep_gemm GEMM 族 → deep_ep 四类 →
  `tile_kernels.quant`（per_token_cast/swiglu/moe_topk_gate）→ `tile_kernels.mhc` 8 内核。未定点（topk tie-break、
  `FlashMLASchedMeta` 生产者、`SymmBuffer` 构造等）已单列。
- **T9b engram 主机表（Neon，commit f9e2e58，2026-12-11）**：`shims/engram_buffer.py` + `engram_loader.py` + 测试。
  数值：fp8 与 sf **逐位一致**、反量化 cos `1.00000000`；取行延迟 hook 中位 **57–60 µs**（K=8–64，含 Python 调度与
  两次 `index_select`），`fetch+hook` 119–129 µs；真表 1/8 分片 11.80 GiB 流式加载 **2.725 s（4.65 GB/s）**、
  peak RSS 31.3 GiB、`pinned=True`；全表 188.83 GiB（L1+L14 各 94.42）。未实现：TMA 列主序 sf 重排、
  多 rank 远程取行、图捕获期异步双缓冲。
- **T5 平台层（commit ddfbbb5，2026-12-11）**：新增 `deepinfer/platforms/musa.py`（63 行）+ `platform.py` +21 行
  （`PlatformEnum.MUSA`、`_is_musa_platform()`），`PlatformGPU`/`PlatformNPU` **0 行改动**；
  `device.py` +20（`accelerator_kind()="musa"`、bf16 上限 397.0、`is_sm_major_10()` False）；
  `parallel_state.py:181` 白名单加 `"mccl"`；验收 `musa mccl True` / `musa 397.0 False`，p0 门禁 PASS。
  **两处偏差（需下游知晓）**：① host pin 实现为 no-op——本环境 `torch.Tensor.pin_memory()` 缺省
  `device="musa"`（会把 CPU 张量搬到 GPU，破坏 `shared_memory.py:119` 的大块 shm 映射），
  `torch.musa.pinned_memory` 不存在，`pin_memory(device="cpu")` 未验证 ⇒ 由 PRB-15 定案；
  ② 未设 `DEEPINFER_ACCELERATOR` 时自动判为 `PlatformMusa`（`DEEPINFER_ACCELERATOR=nvidia` 时行为与改动前一致）；
  且 `accelerator_kind()` 在 nvidia 环境下也返回 `musa`，会让 `runtime_config.py:18`（Engram）、`vit.py:42`
  等旁路走非 NV 分支——预期内，但需在 T8/T9 复核。
- **T6 `_C` 运行时适配层（Neon，commit 2b2fd23，2026-12-11）**：新建 `csrc/musa/{musa_utils.cpp,musa_utils.hpp,graph_timer_musa.cpp}`
  共 298 行；mcc 直编（`-std=c++20 -D_GLIBCXX_USE_CXX11_ABI=1 -shared -fPIC` 链 `libmusart/libmusa/libtorch`）RC=0；
  导出 `alloc_tensor/export_ipc_tensor/import_ipc_tensor/host_register/host_unregister` 与三个 timer 句柄类，
  签名与上游 `.pyi` 一致；IPC 两函数抛清晰 RuntimeError（不触 `musaIpc*`）；`graph_timer.supported()=False`；
  冒烟：`alloc_tensor(4096)` 填充校验通过、外层 Event 计时可用、错误路径后上下文正常；**原 CUDA 源文件 diff=0**。
- **PRB-15 pinned 语义（commit 08f64e3，2026-12-11，`docs/musa/PROBE_PINNED.md`）**：
  `torch.empty(..., pin_memory=True)` ⇒ device=cpu 且真 pinned（未搬 musa）；`t.pin_memory()` 缺省 `device='musa'`
  但落位仍是 cpu；`torch.musa.pinned_memory/is_pinned` 不存在；ctypes `musaHostRegister` 就地注册 numpy/bytearray 可用；
  带宽（16 MiB H2D）：torch-pinned 50.0–50.3 GB/s、`musaHostRegister` 50.4、pageable 16.3；
  ⇒ `PlatformMusa.pin_host_memory()` 用 ctypes `musaHostRegister` 实现（T5b），engram 取行维持 `index_select`+`.to()`。
- **T5b pin 落地（commit 2b62f03，2026-12-11）**：`platforms/musa.py` 净增 30 行（惰性 `libmusart` 单例 + 注册集合 +
  容错 warn）；实测 16 MiB H2D **48.5 GB/s vs pageable 16.0 GB/s（3.04×）**，与 PRB-15 一致；p0 门禁仍 PASS。
- **PRB-14 主机零拷贝（Neon，commit 60b75cd，2026-12-11）**：`docs/musa/PROBE_HOST_ZC.md`（70 行）+ 
  `scripts/probes/probe_host_zc/{zc_host.c,py_engram_gather.py,run_all.sh}`。结论：零拷贝路径在 S5000 上
  rc=700 不可用；显式 pinned + H2D gather 快 ~2×，每 token 两层取行 54–65 µs（<0.11% 步时）⇒ **engram 方案钉死**。

## 5.1b 已知限制（滚动，来自实测）

- **EP 交换协议不携带 token 身份（2026-12-13 实测）**：`deep_ep_shim` 的 dispatch 只交换激活、不携带全局 token id，
  因此 `_all_to_all_back` 的 `sum(dim=0)` 仅在**所有 rank 持同一批 token**（即本次 `--data-parallel-size 0
  --expert-parallel-size 8`，专家分片、注意力复制）时正确——实测 `out0 = 4*x0`、16 个 token ratio 全 1.00。
  若将来开 `DP>0` 且各 rank 持不同 batch（cos 实测掉到 0.735/0.14–0.64），必须给槽位加全局 token id
  （改 wire format + 全量重验，记作 T13k 待办）。测试以 `xfail` 保留该边界。

## 5.1c 当前阻塞（2026-12-13）

- **入口序列宽度不足触发上游断言（2026-12-13 T13k6）**：门禁已进 profiling 前向，8 rank 在 154.4 s 自退于
  `index_attn.py:247` `assert 0 < topk_blocks <= (p_sum.shape[1]+block_size-1)//block_size`——与上游 refs `:213` 逐字相同。
  `candidate_topk_blocks=2048 × block_size=8 = 16384` ⇒ 要求 `p_sum.shape[1] ≥ 16384`；入口 `max_num_batched_tokens=4096`
  + CP 切分后 query 宽仅 512 ⇒ `2048 > 64`。**需按上游语义调大入口序列长度**（T13k7），不是放宽断言。
- **CPU logits 仅约 1 GFLOPS**（5492 ms / 4.3 GFLOP，单线程 numpy）⇒ T13k7 改 torch-CPU 多线程 BLAS，预期 1–2 个数量级。

- **`deep_gemm` 的 4 个 `*_mqa_logits` 数值未收敛**（T10a 桩 → T13k 连线完成、5 个测试红）。
  契约已读准（`index_attn.py:299/317/434/447`；打分式 = `relu(q@k)` 逐头按 `weights[T,H]` 加权求和；
  dense/sparse/paged 差异只在 K 的取值方式），**卡在本构建张量语义**：
  `view(uint8)` 对 int8 按 4 字节槽上溢、2-D→3-D reshape 被拒、非连续广播变零维、sf 与 payload 按行/按字节错配；
  另有 `dim` 从 `rec=68` 反推错误（应从调用点参数取）。
  ⇒ T13k2 改为"LUT + `index_select` 反量化 + 最小切片（先 dense fp8 → sparse → fp4 → paged）"。


## 5.1d 决断：index 断言的真因（2026-12-13，lead 直读上游）

- `_compute_prefill_p_sum`（`index_attn.py:299-307`）在 source 层（`candidate_blocks is None`）调用
  `deep_gemm.fp8_fp4_mqa_logits(q_chunk, kv, weights[chunk], ks, ke, max_seqlen_k=self.max_kv_len)`。
  ⇒ **`p_sum` 宽度应恒为 `max_kv_len`，与真实 klen 无关**；`klen` 只用于过滤脏数据（`candidate_block_max(p_sum, k_len, bs)`）。
- `max_kv_len = runtime_max_model_len // kv_compress_ratio`（`index_attn.py:95`）；模型 `compress_ratios[20] = 1`
  ⇒ 层 20 的 `max_kv_len = runtime_max_model_len`。
- 断言 `topk_blocks(2048) <= ceil(p_sum.shape[1]/block_size(8))` ⇒ 需 `p_sum.shape[1] ≥ 16384`
  ⇒ **只需 `max_model_len ≥ 16384`**（配 `max_seqlen_k` 语义正确时恒成立，且与 prompt 实际长度无关）。
- 因此 T13k7 的"任何配置都过不了"结论**不成立**：其原因是替身忽略了 `max_seqlen_k`、按 `klen` 返回 512 宽。
- 由此确定后续两步：① 替身按 `max_seqlen_k` 返回 `[T, max_seqlen_k]`（脏尾由 klen 过滤）；
  ② 入口 `max_model_len ≥ 16384`（建议 16384，`p_sum` = 8192×16384×4 B = 512 MiB/块）；
  ③ `flash_mla` 改内存有界（profile 期单卡余量仅 2.69 GiB）。


- **T13N/T13P（2026-12-13，commit `3c1639e`/`c8b91e5`）**：
  - `*_mqa_logits` 已按 `max_seqlen_k`/`max_context_len` 定宽（`[T, max_seqlen_k]`，有效区 `[0,klen)` 填真值、其余 `-inf`），Triton GPU 路径接线（`DEEPINFER_MQA_LOGITS=musa|cpu`）；
  - `flash_mla` 改为纯 GPU 分块 online softmax（零 `[N,K,D]` 聚集缓冲），峰值工作集 **148 MiB**；`mqa_logits` 峰值 **284 MiB**（`T=8192, max_seqlen_k=16384`）；
  - 入口 `T13_SEQ_LEN=16384` + `DEEPINFER_INDEX_ATTN_MEMORY_LIMIT=16 MiB`（chunk 512）；
  - **profile 前向跑完 layer 0–36**（index/MLA/MoE/engram 全通过），峰值 `Occupied 78.379/79.912 GiB`、`Allocated 48.268/59.007 GiB`，`wall=165.5 s`，
    停在 layer 37 `_store_dflash_input` → `tilelang_ops/musa` 未实现 `dflash_input_store`；
  - 顺带修掉我们注入 `index_attn.py` 的钩子 `UnboundLocalError`（`c8b91e5`，生产/命中两路都记录候选块 id，按 schedule 存档）。


- **KV cache 预算为负（2026-12-13 T13S，当前阻塞 P4）**：`worker/base.py:218-260` 口径
  `non_torch = (total - free_after_empty_cache) - torch_allocated_after`；
  `peak = peak_torch + non_torch`；`available = total*util(0.90) - peak - state_size`。
  实测 `total=79.91, initial=77.24, peak_torch=60.25, non_torch=28.97 ⇒ kv_cache=-17.31 GiB, #blocks=0`。
  ⇒ 约 **29 GiB 设备内存不在 torch 分配器账上**（与 profile 期 `Occupied 78.4 vs Allocated 48.3` 吻合）。
  两个正交杠杆：① 降低 `non_torch`（MCCL/gather 缓冲、Triton workspace、engram sf 设备副本等，T13T 归因中）；
  ② 把 profile 的 `max_num_batched_tokens` 与 `max_model_len` 解耦（断言只看 `max_kv_len=max_model_len`，
  实际 token 数可降到 512，`peak_torch` 随激活下降）。


- **29 GiB 非 torch 设备内存的根因（2026-12-13，lead 读码+源码确认，T13T2 实施）**：
  ① `torch.cuda.empty_cache()` 在 torch_musa 构建上是**静默 no-op**（torch 2.9 实现为 `if is_initialized(): _cuda_emptyCache()`，
  无 CUDA 时 `is_initialized()` 恒 False）⇒ 上游 `worker/base.py:217/229` 等清理全部失效，缓存分配器里的设备块永不归还；
  ② `shims/engram_buffer.py:33-56 _alloc_pinned()` 先试 `torch.empty(nbytes, pin_memory=True)`，本构建会把 11.45 GiB 落到设备，
  落设备后 `del` 但块留在分配器里（叠加 ①）⇒ 两张 engram 表约 23 GiB 卡在设备上。
  两者合计与实测 `non_torch=28.97 GiB / kv_cache=-17.31 GiB` 吻合。


- **FP4 KV 布局的兜底路线（2026-12-13，预备，未实施）**：`use_fp4_sparse_kv` 来自模型配置
  （`hugging_face/config.py:303`，默认 True）⇒ 主 KV 走 `V41_FP4_FORMAT`（288 B/token）。
  若 FP4 解包短期收不了，可用**配置副本**把它置 False，主 KV 走 `V41_FORMAT`（528 B/token，fp8）——
  我们既有解包路径已支持；代价 KV 内存约 1.83×（8.55 GiB → ~4.7 GiB 可用，仍 >40 万 token）。
  约束：P5 数值对齐必须与最终采用的 KV 精度一致，切换需在文档登记。


- **MoE 反量化热点的静态分析（2026-12-14，lead 读码，待 T14B 用实测确认）**：
  `deep_gemm_shim._dequant`（`:88-110`）对 fp4 载荷做
  `lut[torch.stack([q & 0xF, (q >> 4) & 0xF], -1).reshape(..., 2W).long()]`：
  ① `torch.stack` 先产生 2× 大小的 int8 临时；② **`.long()` 把索引放大到 8 B/元素**（对单专家 `4608×2560` 即约 94 MB，翻倍后 ~188 MB）；
  ③ LUT 花式索引再产生一份 bf16。若 `m_grouped_*_contiguous` 的 psum 分支对**空专家**也调用 `get_bg(g)`，单层就是 384 × 该开销，
  40 层累计可达 TB 级访存 ⇒ 与"GPU 100%、420 s 不返回"的量级吻合。
  故 T14B 的三个观察点：空专家是否被跳过、`.long()` 是否必要（可用 uint8 直查或位运算构造 bf16）、每层是否需要整体反量化。


- **forward 双线程卡死的静态定位（2026-12-14，lead 读码，待 T14E 证实）**：
  `kv_ops._fused`（`musa/kv_ops.py:300-334`）在 store-kv 路径里调用**真包 `tile_kernels.quant.per_token_cast`**（Triton-MUSA），
  之后的 `_scatter_slots` 只是写入；主线程栈停在 `_scatter_slots` 可能只是"等待前面某个 kernel"。
  另一线程 `_sinkhorn`（`tile_kernels_mhc_shim.py:18`）同为轻量 torch 算子，两处同时卡住更像**设备队列被一个未完成的 kernel 堵住**。
  候选替换：同文件已有 `ref_cast_from_bf16`（纯 torch 参考）可从 `quant.per_token_cast` 切过去，用于验证/兜底。


- **隔离性判据实测（2026-12-14，`scripts/gates/upstream_intrusion.py`）**：净新增 **170 行**（+197/−27，20 个文件）⇒ **超出 §1 的 ≤50 行预算**。
  主要贡献：`index_attn.py` **+55**（我们的 MUSA 旁路钩子）、`tilelang_ops/ops.py` **+52**（`_PATCH_HOOKS` 机制）、
  `containers.py` +14、`rotary_embedding.py` +11、`csrc/utils/log.hpp` +10、`model_loader.py` +12。
  收敛方案（P7 前做，P4 期间不动）：① 把 `index_attn.py` 的两个钩子迁到后端 monkey-patch（同 `gather_patch` 模式）⇒ −55；
  ② 把 `ops.py` 的钩子机制抽到独立模块、`ops.py` 只留 1–2 行 import ⇒ −50。两项即可到 ~65，其余再逐个小步收。
  证据文件：`docs/acceptance/UPSTREAM_INTRUSION.md`（脚本可复跑，退出码即判据）。


- **双线程卡死：两次探针把范围收窄（2026-12-14，lead 实测）**
  1. 直接调真包 `tile_kernels.quant.per_token_cast`（不含 deepinfer 导入）⇒ `TileLang Error: cudart symbols not found` + **SIGABRT rc=134**
     （PRB-16 的必然结果）；但在 **deepinfer 进程内**该符号已被 `musa_ops.shims.tile_kernels_shim` 接管
     （实测 `quant.per_token_cast.__module__ == 'deepinfer.musa_ops.shims.tile_kernels_shim'`）⇒ **卡死不是它**。
  2. `kv_ops._fused` 的实际张量很小（`flat = work.view(n*num_heads, head_dim)`，MLA 主 KV 为 `(n, 512)`），norm/rope/hadamard/cast 都是轻量 torch 算子
     ⇒ 嫌疑集中在 `_scatter_slots`（`musa/kv_ops.py:24`）的**两维高级索引写** `c_view[blk, off] = v_view[valid]`：
     当 `c_view` 是 8.5 GiB 缓存上的 uint8 视图（`num_blocks × block_size*bytes_per_token`）时，该写法可能退化为
     "物化整张缓存"的慢路径，导致每层每 token 都做一次巨量拷贝。
     候选改法：改成一维 `flat_index = blk * row_stride + off` 后用 `cache_flat.index_copy_(0, flat_index, values)`，避免物化。

## 5.2 已解决阻塞（滚动）

- **agy-neon 通道暂时不可用（2026-12-12 05:11）**：Antigravity 返回 `Your AI credits balance is too low`（额度耗尽）。
  ⇒ 后续 hard 任务改由 `deepseek-v4.1-flash` 承接（并行 1），验收仍走 qwen4 独立复核；
  额度恢复后可把 T15/T16/T17 这类内核嫁接任务交回 Neon。**该限制只影响执行通道，不影响已完成产物。**

- **T7 构建链：[已解决] stdlib ABI 分歧（2026-12-11）**。**修复配方（T7a 实测）**：`mcc -stdlib=libstdc++`
  （选 GCC 11 头，undef 符号 `St8optional` 与 `libtorch_cpu` 逐字相同）+ `<format>` 改 `_difmt::format`
  （torch 自带 fmt 11.2.0，仅 `csrc/utils/log.hpp` 12 行与 `csrc/engine/scheduler.hpp` 6 行）。
  **结果（commit 81cf1a9）**：`bash build.sh` exit 0、`import deepinfer._C` 三子模块（`cuda_utils/engine/graph_timer`）
  全部导入、**零 undefined symbol**；`cuda_utils.alloc_tensor(4096)` ⇒ `musa:0 4096`（需先 `import torch_musa`，
  否则 `PrivateUse1HooksInterface` 未注册——属上游 `__init__.py` 的既有约束）；`engine` 导出 40 符号；p0 门禁 PASS。
  备注：`graph_timer.supported()` 是上游 pybind 未导出的函数（只导出 3 个类），非缺陷。
  <details><summary>原始失败记录</summary>

- ~~**T7 构建链：[!] ABI 分歧（2026-12-11）**。~~`build.sh` 能产出 `deepinfer/_so/musa-x86_64/_C*.so`（196 s，exit 0），
  但 `import deepinfer._C` 失败：`undefined symbol: _ZN2at4_ops13scalar_tensor4call…NSt3__18optional…`，
  而 `libtorch_cpu` 定义 `…St8optional…` ⇒ **mcc（clang 14）走 libc++ 14（`std::__1::`）与 libtorch_cpu（gcc+libstdc++）不兼容**。
  已试并排除：C++20/17/19、`_LIBCPP_STD_VER`、`__config` 钉版、`_LIBCPP_ABI_*`、给 libc++ 补 `<format>` 等 15+ 变体。
  T7 改动（`setup.py` +359 行含 `MusaBuildExt`/`_prepare_libcpp()`、`build.sh` musa 分支）**未提交**，留在工作树等一次性修好再提交。
  决定性探针 **T7a** 在跑：判 `-stdlib=libstdc++` 是否可用、`<format>` 依赖是否可去、gcc/mcc 混链是否可行。
  容器副作用（可重建容器，不阻塞）：装了 `libc++-14-dev`、`setuptools` 75.8→84.2.1、numpy 已复原 1.23.5、多装
  `ml-dtypes 0.7.0`/`torch-c-dlpack-ext`/`z3-solver`/`apache-tvm-ffi 0.1.12`。

## 6. 风险登记表（RSK-01…06）

| id | 风险 | 概率 | 影响 | 缓解 | 熔断 |
|---|---|---|---|---|---|
| RSK-01 | 475.1 GiB 权重全量上卡必 OOM（80 GiB） | 高（必然） | 阻塞端到端与数值对齐 | 双轨：层数截断开关（4 层 ~38 GiB）先跑通；再嫁接 xiaotu-sglang 混合驻留加载器 | 单卡显存 >74 GiB 硬上限报错，防驱动级挂死 |
| RSK-02 | Triton-MUSA fp8 `num_stages≥3` 非法访存（实测） | 高 | context 损坏、进程崩溃 | 所有 Triton 兜底内核强制 `num_stages≤2`；核心 FP8 GEMM 跳过 Triton 用 MP31 `.mu` | 静态扫描门禁：新增 fp8 kernel `num_stages>2` 拒绝合入 |
| RSK-03 | 捕获期任何隐式分配硬失败（实测） | 高 | P6 图模式起不来，停在 Eager | P4/P5 默认 `ENFORCE_EAGER=1`；P6 用 arena 静态池 + 2 步 warmup | 捕获失败 1 次 ⇒ 自动降级 Eager 继续完成任务 |
| RSK-04 | 同机多任务干扰（GPU0 / 端口 / 环境变量污染） | 中 | 破坏并行生产任务 | `env_musa.sh` 统一入口；端口段 29610–29699；`ulimit -c 0`；禁 `pkill -f` | 启动前校验 `MUSA_VISIBLE_DEVICES` 不含 0，否则 exit 1 |
| RSK-05 | pip 源 403 + Python 版本错位 ⇒ 装不上依赖 | 高（已实测 403） | 构建期卡死 | venv `--system-site-packages` 复用容器包；`--no-build-isolation --no-deps` | 外网请求 >10 s 超时 ⇒ 切本地 wheel 缓存离线装 |
| RSK-06 | SM100 特化融合拆标准算子后精度漂移 | 中 | 长上下文乱码 / DSpark 接受率暴跌 | shim 中归一化/累加升 FP32 再 cast；逐层 cos 门禁 | 单层 cos<0.999 ⇒ 二分定位该层，未修复不进性能替换 |
| RSK-07 | **8 卡时 DeepEP all-to-all 固定延迟主导 decode**（每步 86 次 × 43 层 MoE；世界 8 的 all-to-all 延迟未测，AR 已实测 1.72× 于 world4） | 中–高 | 单流/低并发 decode 吞吐被通信吃掉，扩卡不增益 | PRB-13 先测 all-to-all {2,4,8}×{小/中/大}；EP8 若 >1.5× EP4 ⇒ 钉 4 卡（DP2×EP4）；否则全驻留 | EP8 all-to-all >1.5× EP4 ⇒ 回退 4 卡；4 卡仍不如单卡混合 ⇒ 回退单卡线 |

## 7. 任务分解与路由（T1–T18）

路由规则（skill 三级）：`fast`→ qwen4-35b-a3b（扫描/样板/验收，并行 ≤8）；`normal`→ deepseek-v4.1-flash（限域实现，并行 ≤1）；`hard`→ 升级终点。**用户指示：规划阶段不用 Neon；执行阶段 `agy-neon` 任务待用户批准后再起。**

| id | 任务 | 阶段 | difficulty | target | depends | 验收（独立复核） |
|---|---|---|---|---|---|---|
| T1 | 隔离工作区/容器/venv/分支 `musa-port`/护栏脚本 `env_musa.sh`+`guard_gpu.py` | P0 | fast | dsh-qwen4 | — | 容器内 source+guard+`git branch` 全过；python 指向 venv |
| T2 | Python 3.10 语法 + torch API + 依赖可用性探针（PRB-01/02/10） | P0 | fast | dsh-qwen4 | T1 | `PROBE_PY_TORCH.md` 含三张表 |
| T3 | MUSA 运行时/mcc/IPC/Graph/MCCL 探针（PRB-03…09） | P0 | normal | dsh-deepseek | T1 | `PROBE_REPORT.md` 11 条全有实测结论 |
| T4 | 3.10 垫片 + `requirements-musa.txt` 固化 | P0 | normal | dsh-deepseek | T2 | `compileall deepinfer/ examples/` 零报错 |
| T5 | `PlatformMusa` + 硬件识别钩子（独立落点，platform.py 改动 ≤25 行） | P1 | normal | dsh-deepseek | T3,T4 | `accelerator_kind()=='musa'` 且 `get_bf16_tflops_limit()>300` |
| T6 | `csrc/musa/{musa_utils,graph_timer_musa}.cpp`（签名对齐上游，原文件零改动） | P2 | hard | agy-neon* | T3,T5 | 签名一致 + 语法检查过 + `cuda_utils.cpp` diff 为空 |
| T7 | `setup.py` MusaExtension + `build.sh` musa 分支（离线 `--no-deps`） | P2 | normal | dsh-deepseek | T6 | `build.sh` exit 0；`import deepinfer._C` 无 undefined symbol |
| T8 | `torch_cuda_bridge.py` + 模块级副作用修复 + compat 测试 | P3 | normal | dsh-deepseek | T5,T7 | pytest 全过；worker/timer/ve import 无异常 |
| T9 | `patch_imports` 框架 + deep_select/deep_ep shim | P4 | normal | dsh-deepseek | T8 | topk 与 CPU 参考 100% 一致 |
| **T9b** | `deep_ep.EngramBuffer` 替身：**主机驻留 engram 表** + hash 取行（fp8+sf，无 TMA）+ `tile_kernels.engram.{fused_weight,engram_gate_fwd}` | P4 | hard | agy-neon | T9 | 取行与 CPU FP32 参考 cos ≥0.9995；单 token 取行延迟实测 |
| **T9c** | engram 主机表加载（O_DIRECT/mmap，每 rank 分片 ~23.64 GiB） | P4 | normal | dsh-deepseek | T3c,T9b | 加载时长实测且 RSS 稳定、无 OOM |
| **PRB-14** | 主机注册内存的设备侧直接读写探针（对应上游 `cuda_view_for_write` 零拷贝假设） | P0 | hard | agy-neon | T3 | 通/不通结论 + 不通时 pinned+H2D gather 实测延迟 |
| T10 | flash_mla / deep_gemm 标准算子参考 shim（NV 契约，FP32 中间累加） | P4 | hard | agy-neon* | T9 | cos ≥ 0.9995 vs CPU FP32 |
| T11 | `tilelang_ops/musa/` 第三后端 + tile_kernels 替身 | P4 | hard | agy-neon* | T3,T9 | 模型类 import 链零 ModuleNotFoundError |
| T12 | `hybrid_weight_loader`（截断模式 + 全量混合模式，74 GiB 熔断） | P4 | hard | agy-neon* | T10,T11 | 4 层模式 ≤30 s；全量不 OOM、GPU1 ≤72 GiB、GPU0=0 |
| T13 | `ENFORCE_EAGER=1` 离线闭环 + 首版慢算子清单 | P4 | normal | dsh-deepseek | T12 | smoke exit 0、文本连贯、backlog 带毫秒数 |
| T14 | 逐层/逐 token 数值对齐门禁套件（双 Golden） | P5 | normal | dsh-deepseek | T13 | cos ≥0.9995、Top-1 100%、Top-5 ≥95% |
| T15 | 嫁接 MP31 FP8 GEMM + MXFP4/FP8 MoE 原生内核 | P5 | hard | agy-neon* | T14 | 4096³ fp8 ≥500 TFLOPS 且数值门禁全绿 |
| T16 | 嫁接两遍稀疏 MLA + HC 融合原生内核 | P5 | hard | agy-neon* | T14 | T=8192 attention 降 ≥50% 且门禁全绿 |
| **T13b（条件）** | 低延迟小包集合通信：先 AR，必要时 all-to-all（push-write + 256 B 切片 + 三档 grid + threadfence，开关 `DEEPINFER_MUSA_LOWLAT_A2A`） | P5/P6 | hard | agy-neon* | T3b, T13 | `docs/design/ADR-001-low-latency-collectives.md` §6（逐比特一致 + ≥1.5× 延迟 + 集成收益 ≥10%） |
| T17 | 零分配 arena 图捕获 + 自动回退（独立 `musa_graph_runner.py`） | P6 | hard | agy-neon* | T15,T16 | BS=1,2,4 捕获回放 128 步零错；图=Eager 序列；decode 降 ≥30% |
| T18 | 端到端基准 + 特性回归 + 验收报告（独立验收） | P7 | fast | dsh-qwen4 | T17 | §1 成功定义四项；上游侵入 ≤50 行净增 |

\* 带 `agy-neon*` 的 7 个任务（T6/T10/T11/T12/T15/T16/T17）**执行阶段允许启动**（用户 2026-12-11 确认）；
按 skill 熔断规则：qwen4/deepseek 路由连续 2 次失败才升级，升级路径为 `subagent_fork`；不提前 fan-out。

**T12 条件化（拓扑决策后）**：若 PRB-12 钉 TP≥2 全驻留 ⇒ T12（`hybrid_weight_loader`）降为
TP=1 兜底路径，仅保留代码与单测、不占关键路径；若钉 TP=1 混合驻留 ⇒ T12 回到关键路径（P4 门禁不变）。

## 8. 执行顺序与门禁脚本

```
T1 → {T2, T3} → T4 → T5 → T6 → T7 → T8 → T9 → {T10, T11} → T12 → T13 → T14 → {T15, T16} → T17 → T18
```

- 每阶段结束跑 `scripts/gates/<phase>.sh`（preflight 式门禁，启动前就失败优于日志报错——IRON_RULES §5.7）。
- 验收一律交 qwen4 路由独立执行（产出者不自报）。
- 熔断：同一任务连续 2 次失败 ⇒ 升级；升级后仍打转 ⇒ 停下报告用户。

## 9. 用户决策（2026-12-11 已确认）

1. **容器**：新建独立容器 `deepinfer-musa`（镜像 `xiaotu/sglang-musa52:v1`）。✅
   **T1 实测修正（2026-12-11）**：`v1` 镜像内 torch = **2.9.1 + torch_musa 2.9.1**（非 2.11+musa5.2）；
   容器参数 `runtime=mthreads`、`--network host --ipc=host --seccomp=unconfined`（docker 20.10.8 默认
   seccomp 拦 clone3 导致 torch import 崩溃，见 `notes/T1_EXEC_LOG.md` A3）；venv 为
   `--system-site-packages --without-pip`（镜像缺 ensurepip）。PRB-02 的 API 差异基线按 2.9.1 测。
2. **GPU**：P0 探针测两卡空闲显存水位后自动择一，写进 `scripts/env_musa.sh`。✅
3. **worker 工作区路径**：`/home/mccuseradmin/deepinfer-musa`。✅
4. **Neon**：执行阶段即允许 `agy-neon`（T6/T10/T11/T12/T15/T16/T17），按 skill 熔断规则升级，不提前 fan-out。✅

## 10. 状态

- 2026-12-11：计划落盘（Carbon 规划 + 扫描 + worker 探针）；§9 四项决策已确认。未写任何移植代码。
  **下一步 = T1**（worker 工作区 + 独立容器 + venv + 分支 + 护栏脚本），随后 T2/T3 探针。
