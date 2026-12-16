# AGENTS.md —— deepinfer-musa

> 项目定位：**把 DeepSeek 官方 DeepInfer 推理框架移植到 MUSA / MTT S5000**（摩尔线程），
> 目标模型 `DeepSeek-V4.1-Flash-1017`。
> 通用纪律不在此重复：QA 错题本 `/root/lvllm/USER_QA_LEDGER.md`（append-only）、
> 铁律 `/root/lvllm/IRON_RULES.md`（W1 CED 20 层口径 / W2 重启纪律 / W3 禁 coredump /
> W4 MUSA 平台 / W5 记录纪律）。⛔ 不许在本仓库另建 QA 账本或铁律副本。

## 1. 事实基线（2026-12-11 核对，勿"重新发现"）

### 1.1 上游

| 项 | 值 |
|---|---|
| 上游仓库 | `https://github.com/deepseek-ai/DeepInfer` |
| 本地只读参考树 | `/root/lvllm/data/refs/deepinfer/deepinfer`（git，HEAD `8b16149`，2.6 MB）|
| 官方支持硬件 | NVIDIA **SM100**（Blackwell）/ Huawei **Ascend 950** |
| 官方构建栈 | CUDA 13、torch 2.13+cu132、flash-attn-4、GCC ≥13、Python 3.12 |
| 默认 checkpoint | `deepseek-ai/DeepSeek-V4.1-Flash-1017` |

### 1.2 目标平台（MUSA / S5000，开发机 `worker32093`）

| 项 | 值 |
|---|---|
| 开发机 | `worker32093` = `10.121.32.93`，用户 `mccuseradmin`；`ssh musa '<cmd>'` 或 `python3 tools/rc.py`（脚本在 `repos/xiaotu-sglang/tools/`）|
| GPU | MTT S5000（摩尔线程），host 共 8 卡（`/dev/dri/renderD128–135`，79.9 GiB/卡）；**2026-12-11 用户授权全部 8 卡**（此前"只碰 GPU1/2"作废）；**拓扑已定 EP8 + engram 驻主机**（上游无 TP；PRB-13 实测 EP8 all-to-all 4.4 ms/步，见 `PLAN.md` §4.1）|
| 软件栈（现有容器） | `xiaotu/sglang-musa52:*`，torch **2.9.1 + torch_musa 2.9.1**、Triton **3.2.0**（MUSA 后端）；另有一条 torch 2.11 + musa5.2 的线（容器 `sgl52run`）|
| MUSA SDK | 容器内 `/usr/local/musa`（`mcc` 为 clang 系；含 `include/clang`、`include/CL`、`mtgpu/bitcode/libdevice.31.bc`）|
| 不可用（容器已实测 `find_spec` 全 False） | `flash_attn`、`flashinfer`、`deep_gemm`、`tilelang`、`triton_kernels`、`deepep` |
| 模型权重 | `/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017`（475.1 GiB，在开发机上）|
| 单条远端命令 | **≤90 s**；长任务 `docker exec -d` 后台 + ≤60 s 短轮询（IRON_RULES W6）|

### 1.3 同工作区可复用的先例（不是本项目的强制章程，但要读）

- `repos/xiaotu-sglang/AGENTS.md`：MUSA 上的 SGLang fork（S5000 prefill/decode 实测数据、访问方式）。
- `repos/xiaotu-sglang/dev-docs/MUSA_PERF_PITFALLS.md`（506 行，⭐）：MUSA/torch_musa/Triton-MUSA 的坑清单，
  含 `tl.dot` fp8 慢 100–500×、逐 token Python 循环、`.item()` 排空流水线、捕获期不支持分配、
  零分配图捕获 PoC（2.90×）、`num_stages≥3` 条件性 IMA 等。**遇到"厂家算子不对劲"先查它**，新发现补进去。
- `docs/musa/MP31_KERNEL_DEV_GUIDE.md`（⭐，本项目实测手册）：MTT S5000（`mp_31`）算子架构与性能调优开发手册，
  汇总 Rounds 7–12 及 8 卡全并发压测实测结论：标量 FP32 `2.3 TFLOP/s` 天花板、冷分支/`__noinline__` 膨胀 3.6× 陷阱、
  `SWAR112` 无损 MXFP4→FP8（`EXP_SHIFT=+9` 解锁 365 TFLOPS FP8 TC）、MoE BS1(`dirLean`) vs BS4(`SWAR112`) 分派阈值、
  硬件转换 vs SMEM LUT、内存合并与 grid 形状、寄存器溢出悬崖、Triton-MUSA 坑、`__syncthreads()` 死锁红线、
  **§10**（Round 11 图外原生算子与 `-lmusart -lmusa` 编译/`.venv pytest`/契约避坑）、**§11**（`DP=8/EP=8/CP=1` 拓扑与单卡/聚合口径、`CP>1` stub 现状、高 BS 红线），
  以及 **§12**（Round 12 方案 B 原生 MP31 MXFP4 MegaMoE：16 warp Producer / 单调用点 TME / `EXP_SHIFT=+6` 9.5 KB SMEM LUT 覆盖真实权重 `[111,127]` / `resolve_use_decode` Graph 捕获跨卡共识防死锁 / `musaMalloc` 4096B IPC）。
- `repos/vllm-xiaotu-moe`：vLLM 的 MUSA 开发线。

## 2. 移植纪律（在 workspace 纪律之上的项目特有条款）

1. **绝不退化到 CPU 路径**：MUSA 是 GPU 加速平台。任何 CUDA-only 组件改走 Triton-MUSA / `torch.musa`
   等价实现，不许以"没有 CUDA 就用 CPU"收尾（会慢 1–2 个数量级）。
   **唯一例外（2026-12-13 定）**：P4 门禁阶段，若某算子在设备端反复撞上**已验证的本构建语义缺陷**
   （见 §2.15），允许用 **CPU/NumPy 参考实现 + H2D 回传**作为**临时兜底**把闭环先跑通；
   条件：① 文档标注 `to-be-GPU-ized`；② 登记进 `docs/musa/SLOW_OPS_BACKLOG.md`；
   ③ P7 之前必须有 GPU 化计划或明确降级说明。首个案例：`*_mqa_logits` 四个入口（T13k3）。
2. **平台判定走 `get_platform()` 一类抽象**，禁止散落的 `is_cuda()` / `torch.version.cuda`。
3. **"上游已支持"必须给出处**（PR / release / commit），并核对本地基线是否包含（IRON_RULES W5）。
4. **一次只改一个可失败因素**，每次改动留回滚路径（git commit / `.bak_*`）与可观测判据。
5. **内核类改动先过 micro bench / 对拍**：数值（逐元素、两组不同输入都要变）与耗时（对比基线、
   理论下限、达成率）都要有数字，达标才进主线；未达标只留 `probe/`。
6. **禁止"改一点→重启→看日志"**：单次启停 ≥15 分钟的实例只当里程碑验证用
   （见 `repos/xiaotu-sglang/AGENTS.md` §0.-1 的五段式：现象 → 代码依据 → 根因 → 修法 → 预期判据）。
7. **本次移植的验收产出者不自报**：编译/单测/lint/diff 核查由独立子代理（qwen4 路由）执行。
8. **git 一律以 `mccuseradmin` 执行**：容器内默认 root，`git commit` 会写出 root 属主对象
   （2026-12-11 曾产生 25 个 444 权限对象 ⇒ 后续代理 `insufficient permission`）。
   ⇒ 宿主执行 `ssh musa 'cd /home/mccuseradmin/deepinfer-musa && git ...'`，或 `docker exec -u mccuseradmin`。
   并行代理各自 `git add <自己的文件>`，禁止 `git add -A`。
9. **残留 rank 进程清理已预授权（2026-12-12 用户定）**：本项目 run 派生的 `spawn_main`/`resource_tracker`
   子进程，若父进程已死、reparent 到 PID 1、且命令行已核对，可按 PID 逐个清理（先 `ps -o pid,args -p` 复核，
   每步记录进报告）。⛔ 仍**严禁** `pkill -f` 与按名字批量杀；非本项目 run 派生的进程一律先问用户。
10. **PID namespace 陷阱（2026-12-12 实遇）**：容器内看到的 PID 与宿主 PID **不通用**——同一数值在宿主可能是
   内核线程（实测宿主 `55747` 已是 `[mtgpu_dma_workq]`，按宿主 PID 杀会误伤内核线程）。
   ⇒ 清理一律**在容器内**按 `PPID=1` + 状态（如 `pipe_read`）+ `PWD=/h/deepinfer-musa` 三条核对后再 `kill`。
11. **`torch.empty(..., pin_memory=True)` 在本 MUSA 构建上会返回 `musa:N` 设备张量**（2026-12-12 T13f 实测：
    卡有空间时 `raw=musa:0`，卡满才抛 OOM 并回落 CPU）⇒ 需要"主机 pinned"时**必须显式 `device="cpu"`**
    并复核 `t.device.type == "cpu"`，或直接走 `PlatformMusa.pin_host_memory()`（ctypes `musaHostRegister`）。
    该行为不可在启动时探一次就判定（同形状在新进程里返回 `cpu`）。
12. **平台有单次 launch 看门狗**（2026-12-12 T13h 实测）：`musaDeviceGetAttribute(0,17)=1` ⇒
    `MU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT` 开启；某 kernel 卡住时约 **520–526 s** 后报
    `MUSA error: the launch timed out`（702 = LAUNCH_TIMEOUT），随后 `musaFree rc=702`、
    进程 `Fatal Python error: Aborted` 并生成宿主 `core_*.mudmp`。
    ⇒ **诊断一律先开 `MUSA_LAUNCH_BLOCKING=1`**，并在 gate/测试里加 ≤120 s 的 fail-fast，
    避免每次白等 8–9 分钟；判断"是否同一问题"看存活时长与 core 里首个未完成命令（stream/内核名）。
13. **文件写入 worker 必须 md5 对账（2026-12-12 实遇）**：`scp -q` 曾多次返回 0 但 worker 侧文件未更新
    （重跑同一命令才生效），造成"改了没生效/改了半截"的假象。⇒ 任何文件写入后立刻两侧 `md5sum` 对比；
    不一致改用 `docker exec -i deepinfer-musa bash -c 'cat > <path>'`；改动报告里记录每次对账结果。
    **2026-12-13 追加实测**：`docker cp /dev/stdin`、`ssh … < file`、`bash -c 'cat > f'`、worker 侧 `base64 -d` 落容器
    均会得到 0 字节文件（md5 `d41d8cd9…`）；**唯一稳定路径** = 宿主 `scp` 到 worker → `docker cp` 到容器
    （或 worker 侧 `cat > f <<'EOF'` 再 `docker cp`），每步两侧 `md5sum` 对账。
14. **并发写同一文件必须先确认无活跃代理（2026-12-12 编排事故）**：T13i 与 T13j 同时在
    `musa_ops/shims/deep_ep_shim.py` 上迭代，造成 md5 在 23:27/23:33 连续漂移、验收基准失效。
    ⇒ 派单前用 `list_agents` 确认目标文件无活跃代理；同一文件同一时刻只允许一个写入者；
    要求代理开工前记录"基线 md5"，若中途漂移立即停并上报，不与漂移赛跑。
15. **本构建的算子/张量语义缺陷（2026-12-13 T13k2 实测，写代码前先避开）**：
    - `torch.tensor([b], uint8).view(float8_e4m3fn)` 逐项转换时 **0xBB–0xF7 读成错误值**（批量/宿主 numpy 路正确）；
    - 设备上对 float8/int8 做 `to(int32)/to(int64)` 是**按值重解释**（0xBB → -1.375）；
    - 逐元素 `reshape`/`index_select` 拼出的设备张量会**保留陈旧内容**（2-of-8 掩码、列 2..n 全等于列 1），且静态可见；
    - `idx.reshape(*shape, D)` 会把 shape 列表展平成错误维度；`expand`+`reshape` 广播不可用。
    ⇒ 反量化/打包一律走 **LUT + `index_select`**，或直接 **CPU/NumPy 计算 + H2D 回传**（engram 已证该路径可用）。
    - 2026-12-13（T13S）：μDNN 拒绝 fp64：`Softmax … got: DOUBLE`、`Cum::Run Unsupported dtype … DOUBLE`、
      `UnaryCall MUDNN failed in: Run Floor`；且设备上**整条浮点流水线**会出错误值
      （`4.2786488-4.2786488` 得 `1e30`/`+4.16`，单算子隔离各 3 次均正确）⇒ 需要 fp64 精度或长链浮点的
      算子按 §2.1 走宿主机 numpy + H2D（2 号案例：`musa/fused_sample_ops.py`）。
      另：deepinfer 的 MUSA 导入钩子会吞 `torch.*` 的关键字参数（`torch.logsumexp(..., dim=-1)` 丢 `dim`），
      实现内改用 `torch.nn.functional.*` 并显式传位置参数。
16. **MUSA 侧 coredump 不受 `ulimit -c 0` 约束**：每轮 SIGABRT 会在**宿主**生成 `core_*.mudmp`
   （Python 侧已禁）。⇒ 每轮结束检查并清理，避免占满磁盘（IRON_RULES W3 的同类风险）。

17. **GPU 显存"泄漏"先查我们自己的孤儿 rank（2026-12-14 实遇）**：`mthreads-gmi` 显示某卡被 PID 占用但宿主 `ps` 看不到该 PID
    （容器 PID namespace 数值不通用）⇒ 用 `sudo bash -c 'for p in /proc/[0-9]*; do tr "\0" " " < $p/cmdline ...'` 找 `deepinfer-musa/.venv` + `spawn_main` 的孤儿，
    按 PID 清理后再 `sudo mthreads-gmi -r 0 -i <gpu>` 复位。
    复位会被"仍有进程持有 `/dev/dri/renderD128`"挡住；该节点常被 `linglong-agent.service`（监控）持有 ⇒
    `systemctl stop linglong-agent` → `mthreads-gmi -r 0 -i <gpu>` → `systemctl start linglong-agent`（短暂停监控，需记录）。
18. **收尾必须确认 8 卡归零**：`mthreads-gmi` 每卡 `0MiB` 且无 `spawn_main` 孤儿；否则下一轮门禁会被 `guard_gpu.py --pick` 判为卡不足。
19. **所有工作文件与脚本必须放在项目内部（2026-12-15 用户定）**：临时目录、工作目录、探针、日志、脚本
   一律建在项目目录内（如 `probe/`、`notes/`、`scripts/`，或自建 `.tmp/` 等工作目录并经 `.gitignore` 排除），
   禁止放到项目外的任意位置（`/tmp`、`$HOME`、`/root/lvllm` 根目录、`build/` 之外的宿主路径等）。
   派单给子代理时必须显式给出项目内的工作目录；产出路径必须落在项目内。收尾时清理自建临时目录或注明保留原因。
   判据：`git status --porcelain` 中不得出现项目外路径；脚本/日志引用中不得出现项目外绝对路径。
20. **性能敏感环节的实现优先序（2026-12-16 用户定）**：先用 Python 等初步实现做**功能验证**（数值对拍、契约），
    验证通过后按 **tilelang → MUSA C++（.mu）→ C++** 的优先顺序做性能实现；
    **不得把 Python 用于循环内或高频执行（每 token/每层/每步调用）的场景**。

## 3. 目录约定

```
AGENTS.md          本文件
PLAN.md            主计划（阶段/门禁/验收判据）—— 唯一真相，跨轮以它为准
TASK_PLAN.md       当前轮次的原子任务清单（§0 先拆后干）
docs/scan/         上游扫描产出（CUDA 依赖清单、架构地图）
docs/design/       设计决策（ADR 风格：背景/选项/取舍/判据）
probe/             独立探针（数值对拍、带宽标定、内核 micro bench）
patches/           对上游的 unified diff / 新文件全文
scripts/           环境、启动、基准、门禁脚本
src/               实际移植工作树（上游副本或 submodule，见 PLAN.md 决策）
notes/             零散记录
```

## 4. 状态

- 2026-12-15：**Round 12（方案 B 原生 MP31 MXFP4 MegaMoE）完成并默认启用**（`DEEPINFER_MUSA_MEGA_MOE=1`，设 `0` 可切回 `EPBuffer`）：
  - 构建：`bash scripts/build_musa_kernels.sh mega_moe` 编译 `deepinfer/musa_ops/csrc/_mp31_mega_moe.so`（含 `world=8 E=384/416` 与 `world=1 E=48` 共 6 组 Stage1/Stage2 kernel，全部 `localSizeBytes=0`、`regs=105..107`，内嵌 `third_party/{mutlass,mate,mate_compat}`）；
  - 关键路径：`deepinfer/platforms/musa.py`（`fused_mega_moe` 默认开）→ `deep_gemm_shim.py`（`SymmBuffer.__new__` / `fp8_fp4_mega_moe` / `resolve_use_decode` 跨卡共识缓存）→ `mp31_mega_moe_musa.py`（`MusaMegaMoESymmBuffer` MTLink P2P IPC + `prepare_inputs` `2^-6` 重缩放）→ Prefill（`T>128`）自动回退 `EPBuffer`；
  - 门禁与实测：单卡 `tests/musa/test_mp31_mega_moe.py`（`5 passed`）、8 卡 `tests/musa/test_mp31_mega_moe_world8.py`（`3 passed`, `min_cos=0.999972..0.999977`, `E=416` Graph 逐比特一致，40 层算子 2.08×–2.72× 提速）；8 卡端到端 `bench_p7.py` `BS=1` 稳态 `53.37 ms/step` / `wall16 56.19 ms/tok`、`BS=4` `79.20 ms (50.50 tok/s)`、`T=8192` Prefill `2,411.44 tok/s`；8 卡 `bench_bs_sweep.py` `BS=256` 聚合 Decode 达 **`1,422.08 tok/s`**（+54.4% vs R11）、Prefill **`21,586.34 tok/s`**。
- 2026-12-15：**Round 13（DSpark / DFlash 原生 `mp31` 算子 + DFlash MXFP4 MegaMoE + 按需 `MTP_VARLEN` 调度）完成并验证**：
  - 算子与内核：`mp31_deepinfer_kernels.mu` 新增 `mp31_fused_sample_general` / `mp31_store_mtp_info` / `mp31_finalize_verification`；`mp31_mega_moe.mu` 与 `mp31_mega_moe_musa.py` / `deep_gemm_shim.py` 扩展 DFlash `(8, 128|160, 3, 5120, 2304)` Stage1/Stage2 与独立 P2P IPC slab；`musa_graph_patch.py` 锁定主图 `<=128`、DFlash `<=128//nextn` 与跨卡 EP 一致 eager 降级（解决 `nextn=5` 非对称选图死锁并把 DFlash 图显存压到 `2.55–2.57 GiB`）；
  - 8 卡真实 prompt 并发扫表（`SWEEP_PROMPT_MODE=realistic`，`BS=1..256`）：低中并发 `nextn=3, varlen=0` 最优（`BS=1` **`27.88 tok/s`, +55.8%**；`BS=64` **`631.31 tok/s`, +30.5%**），中高并发 `nextn=5, varlen=1` 最优（`BS=128` **`1,061.61 tok/s`, +37.9%**；`BS=192` **`1,283.30 tok/s`, +24.2%**，相比定长 `n=5` eager 提升 **4.89×**），`BS=256` 以 `nextn=3, varlen=1` 取得全并发峰值 **`1,388.74 tok/s`**（+10.3% vs No-DSpark），Prefill 保持 `21.68K–21.71K tok/s` 无退化。
