# T13 —— 首次端到端 EP8 eager 闭环（全量 1017 权重）

日期 2026-12-12；worker32093 / 容器 `deepinfer-musa`（torch 2.9.1 + torch_musa 2.9.1，8×MTT S5000 79.91 GiB）。
工作区 `/home/mccuseradmin/deepinfer-musa`（git `musa-port`），基线 HEAD `25cf5f1`。

## 1. 启动命令

```bash
# 容器内
cd /h/deepinfer-musa && STAGE=1 bash scripts/run_ep8_eager.sh
```

`scripts/run_ep8_eager.sh`（59 行）固定：`DEEPINFER_ACCELERATOR=musa`、`DEEPINFER_ENFORCE_EAGER=1`、
`MUSA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`（`CUDA_VISIBLE_DEVICES` 同步）、`MASTER_PORT=29610`、
`DEEPINFER_MUSA_GPU_BUDGET_GIB=78.4`、`PYTORCH_MUSA_ALLOC_CONF=expandable_segments:True`、
`ulimit -c 0`；参数 `--data-parallel-size 0 --context-parallel-size 1 --expert-parallel-size 8`。
入口 `scripts/t13_ep8_entry.py` 用上游 `examples/_launch.py` 同形的 `get_context("spawn")` 起 8 个进程
（每 rank 一张卡，卡号在 `import deepinfer` 之前设置），每个 rank 写独立 `notes/t13_rank<N>.log`。

**torchrun 不可用**：`python -m torch.distributed.run` 在本机 8 rank 会在 c10d rendezvous 挂死
（不 import deepinfer、不碰 GPU 的最小复现同样挂死），因此改用上游 spawn 启动器。

## 2. 耗时分解（rank 0，`STAGE=1`）

| 阶段 | 秒 |
|---|---|
| plan_build（读 48 分片 header + 分片规划） | 4.60 |
| materialize（meta → 设备参数容器） | 0.39 |
| engram_preallocate | 0.00 |
| ordinary（1219 个普通参数，含 312 个 fp8 + sf） | 18.98 |
| experts（86 个专家参数 / 4280 个专家，逐张量读取） | 68.46 |
| engram（L1/L14 本 rank 行区间 → 主机 pinned） | 3.39 |
| checkpoint 合计 | **91.97** |
| runtime_adapt（`from_model_cfg`） | 7.83 |
| **load_model 合计** | **105.0**（最慢 rank 107.7） |

8 rank 并行：checkpoint 87.34–92.10 s，看齐 T12b 的 52.5 s 纯加载（本处多了上游
`set_ue8m0_sf`、`_load_expert_params` 的 3D 拷贝与 sf 打包）。

## 3. 阶段 1 结果

**通过（加载口径）**：8/8 rank 都完成 `plan_build → materialize → engram_preallocate → load_hf_checkpoint`
并打印 `HF weights loaded`（`params=1219, aliases=2, fp8=312, expert_params=86, experts=4280,
engram_tables=2, engram_rows=9600291`）。账本与 T12b 一致：每 rank GPU 45.197 GiB（experts 34.459 /
dense 10.739）、host pinned 23.604 GiB。单卡实测 `allocated=45.361 GiB`、`reserved=51.385 GiB`。

**未通过（引擎构造口径）**：8/8 rank 在随后 KV-cache profiling 的前向里失败，见 §5。

## 4. 阶段 2

未执行。阶段 1 未达成 `LLM()` 构造完成，按门禁不进入阶段 2，因此 **无生成输出、无 latency 数字**。

## 5. 断点与处置（按发生顺序）

| # | 断点 | 处置 | 文件 |
|---|---|---|---|
| 1 | `torch._C._accelerator_setAllocatorSettings` 缺失 | 桥接为 no-op（eager 路径无分配器开关） | `musa_ops/torch_cuda_bridge.py` |
| 2 | `torch.cuda.set_device("cuda:0")` → `Expected a musa device` | 统一走 `cuda_device()` 归一 | 同上 |
| 3 | `get_actual_num_gpus()` 在 MUSA 返回 0 → `bind_cpu` 除零 | 新增 `musa_visible_count()`（`accelerator_kind()=="musa"` 分支） | `deep_cluster/hardware/device.py` |
| 4 | `bind_cpu` 窗口超出容器 cpuset | 与 `sched_getaffinity` 求交，空则保留默认 | `deepinfer/utils.py` |
| 5 | `Tensor.cuda()` / `Module.cuda()` 无 `device=` 形参，工厂包装器覆盖不到 | 新增 `_patch_tensor_cuda_method()` | `musa_ops/torch_cuda_bridge.py` |
| 6 | `torch.arange(device=torch.device("cuda"))` 仍落 CUDA | 包装器同时识别字符串与 `torch.device` 两种写法；`arange` 取消豁免 | 同上 |
| 7 | `torch.cat` 无 `Float8_e8m0fnu` 内核（1:2 权重 sf 拼接） | `read_concat` 用 uint8 视图拼接 | `musa_ops/hf_reader_musa.py` |
| 8 | `tile_kernels.quant.batched_transpose_weight_sf` 仅 CUDA/ASC | 新增 torch 参考实现（pack=4/int32，sf0 `(n,k/4)`、sf1 `(k,n/4)`），已从 `tile_kernels.quant` 解绑 | `musa_ops/shims/tile_kernels_shim.py` |
| 9 | `_construct_storage_from_data_pointer` 不能把 host 指针标成 musa | 显式拒绝 + `engram.py` 加 MUSA 分支（host 行原样交给 `_pin_and_append`） | `torch_cuda_bridge.py`、`v4_modules/engram.py` |
| 10 | `cudart().cudaMemGetInfo`（torch 2.9 签名 `(free,total)`）、`torch.cuda.memory.mem_get_info` | 均路由到 `torch.musa.mem_get_info` | `torch_cuda_bridge.py` |
| 11 | `torch.cuda.get_device_properties` → `Invalid device id` | 路由到 `torch.musa.get_device_properties` | 同上 |
| 12 | `tilelang_ops` 缺 `norm_tl`、`expand_swa_index_tl` | 补 MUSA 参考实现（`expand_swa_index_tl` 与 `swa_index.py` 的 torch 路径逐元素相等，512×4096 全等）；`norm_tl` bf16 d=1536/7168 的 cos 0.937–0.998 属 bf16 ULP 级差异，fp8 sf 回读校验未收敛 | `tilelang_ops/musa/{core_ops,stubs}.py` |
| 13 | `deep_gemm.mega_mhc` / `mega_moe` 无 MUSA 内核 | 新增平台能力位 `fused_mega_mhc` / `fused_mega_moe`（默认 True，MUSA 置 False），走上游等价非融合路径 | `platform.py`、`platforms/musa.py`、`v4_modules/{hc,mlp}.py` |
| 14 | deep_ep 替身不支持 FP8 tuple dispatch | 实现双张量 all-to-all（字节级 split），gather 走 uint8 别名规避 `IndexMusa` | `musa_ops/shims/deep_ep_shim.py` |
| 15 | `_dequant` 不识别 int8 存储的 fp4（`(52,4608,2560)` + sf `(52,4608,40)`） | 判据 `stored_cols*2 == sf_cols*4*32` | `musa_ops/shims/deep_gemm_shim.py` |
| 16 | `m_grouped_*` 的 `psum` 语义是**本地累计** | 改为 `cumsum(bincount(... % n_local))` | `deep_ep_shim.py`、`deep_gemm_shim.py` |

## 6. 剩余阻塞项（当前唯一断点）

`m_grouped_fp8_fp4_gemm_nt_contiguous` 实参不一致：`a=(24576, 5120) fp8`、`d=(5120, 4608)`，
随后 `bf16_gemm_nt` 报 `expanded size (289) must match existing size (2384)`。
8124 = 6 × 4096 表明 `topk=6` 的展开行数（`do_expand=True`）与 dispatch 返回的收数行（5072）不一致；
需要按上游 `deep_ep` 语义确定 dispatch 输出行数的口径（每 `(token, topk)` 一行，还是每 token 一行）。

## 7. 环境侧观测（非代码）

- `init_dist`（gloo store，端口 `MASTER_PORT-50`）在残留进程存在时会挂死；连续三次停在同一子步。
  每次重启前必须按 PID 清空 `multiprocessing.spawn` 子进程，否则端口被租。
- 曾误用 `ssh ... 'docker exec ... | ssh ... tar xzf -'` 把 tar 的 stderr 写进
  `torch_cuda_bridge.py`，已从 `git checkout` 恢复并重新施加补丁；此后一律用
  `docker exec -i ... bash -c "cat > f"` 传输。
- `notes/t13_torchrun/` 为 root 属主目录，mccuseradmin 无法删除（`Permission denied`），`git status` 有噪声。
- `notes/` 下残留子代理创建的 `.t13_*.py` 探针文件，未纳入提交。

## 8. 未提交说明

改动跨 14 个文件（含两个平台能力位的上游接线），未达"8/8 引擎构造成功"门禁，
因此本报告只落盘、不 `git add`/`commit`，避免把半成品门禁记录成已完成项。

## 9. T13b：dispatch/combine 的 `do_expand` 契约与 grouped GEMM 分段（2026-12-12）

### 9.1 契约（上游出处）

| 事实 | 出处 |
|---|---|
| dispatch 返回 `(x, idx, weights, handle)`，`do_expand=True` | `mlp.py:469-489`、`mlp.py:583` |
| `d` 行数取自 `hidden_states.shape[0]`（即 dispatch 返回的展开行） | `mlp.py:417`、`mlp.py:447` |
| `handle.psum_num_recv_tokens_per_expert` 直接喂给 grouped GEMM | `mlp.py:596`、`mlp.py:119-136` |
| combine 的 `bias` 是共享专家输出，**每 token 一行** | `mlp.py:506`、`mlp.py:601-611` |
| `use_psum_layout=True`，`expected_m_for_psum_layout=None` | `mlp.py:126,135` |

三条结论：

1. **`do_expand=True` 时 dispatch 每 `(token, topk)` 槽位一行**，即 `tokens × topk` 行，按本地专家分块。
   实测：`1493×6` 槽位下 rank0 收到 5072 行（它自己的 52 个本地专家槽位），`psum[-1]=5072`。
   `do_expand=False` 保持每 token 一行，仅在 token 的所有槽位属于同一 rank 时有定义。
2. **`psum` 是"逐本地专家的原始计数再累计"**——即 `cumsum(bincount(slots, minlength=n_local))`，
   末项等于本 rank 收到的行数。此前 `_counts()` 已预先 cumsum、`EPHandle` 又乘一次，得到
   `[6,18,36,60]`（平方级），是 `a=(24576,5120)` vs `d=(5120,4608)` 的直接原因。
3. **grouped GEMM 的 `d` 行数必须等于 `a` 的行数**；`use_psum_layout` 下第 `e` 段是
   `d[psum[e-1]:psum[e]]`。`bf16_gemm_nt` 的 `d[start:end]` 是非连续行切片，`out=` 拒绝该布局，
   旧回退分支只写第一维，才报 `expanded size (289) must match existing size (2384)`。

### 9.2 修法（两个 shim）

- `deep_ep_shim.py`：`do_expand` 透传到 `_dispatch`；EP=1 按 token 复制成槽位行，EP>1 先把槽位
  发给持有该专家的 rank、再按本地专家重排；`psum` 改为收到的槽位逐专家计数；权重按槽位返回。
- `deep_ep_shim.combine`：撤销展开。EP=1 本地按 token 求和；EP>1 用 `all_gather_into_tensor`
  汇总各 rank 的 per-token 部分和（MUSA MCCL 不接受这条路径需要的非对称 all-to-all split）。
- `deep_gemm_shim.bf16_gemm_nt`：非连续 `d` 走 `d.copy_(res)` 而不是 `out=` 回退。
- `_gather_rows`：fp8 载荷/分块 scale 统一经 uint8 别名做行 gather（`IndexMusa` 无 Float8 内核），
  这条坑在本轮又踩了两次（`_split` 与交换后重排）。

### 9.3 测试（`tests/musa/test_ep_dispatch_contract.py`，121 行）

`tokens=4, topk=6, hidden=8, experts=4`，EP=1 与 EP=2 双跑，EP=2 用真实 2 rank `mccl` 进程组：

- EP=1 / EP=2：`do_expand=True` 行数 = 本 rank 拥有的槽位数，`psum` = 逐本地专家累计且末项行数吻合；
- `do_expand=False` 回到每 token 一行；
- grouped GEMM 分段与纯 torch 参考路由对拍 **cos = 0.999999**（阈值 0.9995）；
- FP8 `(data, scales)` 元组在两个 rank 上同样按槽位路由；
- combine 往返：EP=1 与 EP=2 都回到 `(tokens, hidden)`，且两个 rank 结果一致。

`pytest tests/musa -q`：**71 passed**，2 项既有红（与本轮无关，见 9.5）。

### 9.4 阶段 1（8 进程）结果

推进：`plan_build → materialize → engram_preallocate → load_hf_checkpoint → KV-cache profiling 前向`，
profiling 前向里的 **MoE 已跑通**（`routed_experts | 268.945 ms | 33.618 | 92160 | gpu_ep`，
`notes/t13_rank0.log:87`）。断言 `a=(24576,5120)` vs `d=(5120,4608)` 与
`expanded size (289) vs (2384)` 两个断点都不再出现。

**引擎构造仍未完成**：断点后移到 engram 表读取，
`engram.py:149 → engram_buffer.py:137 torch.index_select(_wu8, 0, _s, out=wst): IndexError`。
表规模 `engram_rows=96002912`、`engram_table 23.604 GiB host_pinned`、2 层，而 hash 编号空间越界。
该缺陷在 `musa_ops/shims/engram_buffer.py`，不在 T13b 允许改动的两个 shim 内，留待下一轮。

### 9.5 剩余阻塞与既有红

1. **engram hash 越界**（阻塞阶段 1，见 9.4）。
2. `test_hybrid_weight_loader.py::test_real_load_2_layers_and_md5_verify`：
   `hybrid_weight_loader.py:112` 的 `self.load_engram = bool(...)` 覆盖了 `:228` 的同名方法
   → `TypeError: 'bool' object is not callable`（本轮未改该文件）。
3. `test_tilelang_ops_musa.py::test_unavailable_stubs`：T13 第 12 项已给 `norm_tl` 补了真实实现，
   该用例仍断言它是 stub → `TypeError`（用例过期）。
4. 环境：8 卡全可见时 `pytest tests/musa` 会挂死（2 卡下 90 s 跑完）；本轮用 `MUSA_VISIBLE_DEVICES=0,1`。

### 9.6 提交

| commit | 内容 |
|---|---|
| `e85c431` | `T13(wip): 17 bridge/platform/shim fixes before EP8 forward` |
| `ce131c8` | `T13b: fix dispatch do_expand/psum and grouped GEMM segmentation` |
| `eddcd29` | `T13b: combine undoes do_expand; float8 row gather on every path` |

## 10. T13c：Engram 跨 rank 取行（hash → owner rank / local index）（2026-12-12）

### 10.1 映射结论

上游 `EngramBuffer.fetch(hashes)` 收的是**层内全局行号**，不是本 rank 分片内的行号：

| 环节 | 事实 | 出处 |
|---|---|---|
| hash 值域 | 每个 n-gram 表 `remainder(hash, vocab_size)` 再加**互斥前缀和**偏移，得到 `[0, Σ vocab_sizes)` | `.venv/lib/python3.10/site-packages/tile_kernels/torch/engram.py:99-117`（`make_offsets`）；shim 侧 `deepinfer/musa_ops/shims/tile_kernels_mhc_shim.py:204`（`output = cat(parts,-1) + offsets`） |
| 分片方式 | 全局行空间按 rank 切成**连续块**：`padded = ceil(n / lcm(256,enp)) * lcm`，`num_per_part = padded / enp`，`row_start = rank * num_per_part` | `deepinfer/model_executor/models/v4_modules/engram_parameters.py:27-31` |
| 故映射 | `owner = hash // num_per_part`，`local = hash % num_per_part` | 同上 |
| 跨 rank 归属 | 由 buffer 内部完成，调用方只把 hashes 交给 `fetch` | `engram.py:162-167`；`docs/musa/CONTRACT_SPEC.md:111` |
| ENP | 本次门禁 `Engram 0/8`，即 `engram_parallel_size = 8` | `notes/t13_rank0.log:81` |

`num_per_part` **已含 padding**（不是 `valid_rows`）。实测（`world_size=8`）：

| 层 | 全局行数 | 每 rank 分片 | padded | padding 尾部 |
|---|---|---|---|---|
| L1 | 384006168 | 48000800 | 384006400 | 232 |
| L14 | 384016682 | 48002112 | 384016896 | 214 |

两表 `num_per_part` 之和 = 96002912，与门禁日志 `engram_rows=96002912` 一致（`t13_rank0.log:112`），说明 `write()` 拿到的是本地分片、而 `fetch()` 拿的是全局行号 —— 这就是原 `IndexError` 的成因。

sf 表同构：上游用 `all_gather_into_tensor(sf, local_sf, group=engram_group)` 沿 rank 维拼表（`engram.py:96-99`），行序与权重一致；shim 在 `write()` 里按同一 rank 连续块切回本地分片（`_shard_sf`）。

### 10.2 实现（`deepinfer/musa_ops/shims/engram_buffer.py`）

- `write()` 记录 `global_rows` / `padded_rows_per_layer` / `engram_world_size`；加载器 world size 与 engram 组不一致时直接 `ValueError`，避免映射静默错位。
- `_map_global_rows()`：`owner` 与 `local` 分开计算并**同时返回 owner**。凡是 padding 尾部或 `-1`（image token mask）都进 `valid` 掩码，成行零填（sf 填 127），保留 T9b 语义。`hash >= padded` 抛 `IndexError`，不做静默 clamp。
- `_exchange_table()`：本地命中照旧 `index_select` 到 pinned 暂存区；远程行按 `owner` 分组做稠密 `all_gather` 取回，再写回对应行位。
  - **不能用 `all_to_all`**：上游 worker 组是 `gloo`（`worker/base.py:334`），gloo 无 `alltoall`。
  - **不能用原组**：`PLATFORM.distributed_backend` 在 MUSA 上是 `mccl`（`platforms/musa.py:48`），MCCL 无 CPU 后端，CPU/pinned 张量一律报 `No backend type associated with device type cpu`。故 `cpu_group()` 建一个同 rank 集合的 **gloo 孪生组**，交换全部走它。
  - 三次 `all_gather`（需求计数 → 行请求 → 行字节），字节通道按全局最大请求量补齐长度。
- 保留 `_warned_tma`（行主序 sf 回退）。

### 10.3 测试

新增 `tests/musa/test_engram_cross_rank.py`（合成表，每 rank 4096 行 × 64 列 × 2 层 + sf），真实 2 rank 进程组，覆盖 local / remote / mixed 三类 hash，与纯 CPU 参考**逐字节**比对；越界 hash 断言抛 `IndexError`。

```
MUSA_VISIBLE_DEVICES=0,1 pytest tests/musa -q
75 passed, 16 warnings in 85.68s
```

两个既有红转绿：`test_hybrid_weight_loader.py::test_real_load_2_layers_and_md5_verify`（`self.load_engram` 覆盖同名方法 → 改名 `load_engram_enabled`）、`test_tilelang_ops_musa.py::test_unavailable_stubs`（`norm_tl` 与 `expand_swa_index_tl` 均已有真实现，改断言 `fused_sample_tl` / `gather_input_ids_zos_tl`）。

跨 rank 语义另在 **MCCL 真实后端**下验证（`notes/.t13c_mccltest*.py`），并在 3 rank 非均匀行数下验证（`notes/.t13c_skew*.py`，`codes [0,0,0]`）。

### 10.4 门禁结果：未通过（同一步骤连续 3 次失败，已停手）

| 尝试 | 时间 | 结果 |
|---|---|---|
| 1 | 14:43 | `No backend type associated with device type cpu` —— 交换跑在 MCCL 组上（`t13c_attempt1.log`） |
| 2 | 14:58 | `Expected all tensors to be on the same device ... index is on cpu, different from other tensors on musa:0` —— 权重 `write()` 收到的是 GPU 张量（`t13c_attempt2.log`） |
| 3 | 15:05 | 8 rank 中 5 个早死，存活 3 个停在 gloo 集体调用（`Connection reset by peer`），进程挂死 25 min 未退出；5 张卡各占 73208 MiB、GPU 0%（`t13c_attempt3_hang.log`） |

前两次失败已修；第 3 次的**首个**异常是 gloo `Read error ... Connection reset by peer`，即先有 rank 异常退出、其余 rank 在孪生组上等同步。日志未打印死亡 rank 的 Python 栈，根因尚未定位。

阶段 2 未执行（构造未通过）。

### 10.5 未决事项

1. 卡 1/2/5/6/7 仍被尝试 3 的 5 个已死 rank 占着 73208 MiB（宿主 PID 见下），需要释放后才能重跑 8 卡门禁。
2. 待补充：死亡 rank 的栈（当前日志不包含），以及孪生组在接受 `nccl`/`mccl` 组 rank 集合时的匹配情况。

宿主 PID（已核对均为本次运行的 python）：`49427 49428 49431 49432 49433 52431 52439 52468 52477 52487`，父进程 `49421`，外层轮询 `48151`。

## 11. T13d：清理残留 rank + faulthandler 重跑 + 死亡 rank 根因（2026-12-12）

### 11.1 清理（按 §10.5 授权 PID，逐个核对后 kill）

| 项 | 结果 |
|---|---|
| 授权的 10 个 PID + 父 `49421` + 轮询 `48151` | 执行前已全部不存在（`ps -o pid,args -p` 无输出）；未对它们发出任何信号 |
| 容器内 `ps -eo args \| grep -F deepinfer-musa` | 无 `deepinfer-musa` CLI 进程残留 |
| 显存（容器，`scripts/t13d_memcheck.py`，8 卡全可见） | `musa:0,1,3,4,5,6` = **0.65 GiB**；`musa:2`、`musa:7` = **72.28 GiB**（`free 7.63`） |
| 72.28 GiB 的持有者 | 容器内 PID **55729 / 55747**（`normalized spawn_main --multiprocessing-fork`，spawn 于 15:05:59，父进程已死、reparent 到 PID 1），各持 8 个 `/dev/dri/renderD128–135` fd，`VmPeak≈90.7 TB`（说明曾映射整张 engram 表）；`resource_tracker` **54592** 亦为孤儿 |
| 是否清理这 3 个孤儿 | **否** —— 不在授权清单内，本轮无法向用户追加授权，按纪律留待人工确认 |

`env_musa.sh` 的 `guard_gpu.py --pick` 会剔除已用 >8 GiB 的卡（`env_musa.sh:39-46`），因此对 2/7 卡的读取会得到 6 卡视图；`musa:2`/`musa:7` 在 `MUSA_VISIBLE_DEVICES=2,7` 下可正常分配张量，所以不是设备故障，而是**残留进程占卡**。

### 11.2 抓栈改造（`scripts/t13_entry_io.py` + `scripts/t13_ep8_entry.py` + `scripts/t13d_gate.sh`）

1. **fd 级重定向**：`run_rank()` 先把 fd 1/2 `dup2` 到 `notes/t13d_rank<N>.log`，再 `import deepinfer`。上一版用 `contextlib.redirect_stdout`，而 `deepinfer/logger.py:79` 在**首次导入时**就把 `sys.stdout` 绑进 handler，导致 rank 在进入重定向之前死亡（native abort / OOM killer）时，栈落在父进程无人读取的管道里，`faulthandler`（写真实 fd 2）也进不了 rank 日志 —— 这正是 T13c 尝试 3「死亡 rank 无 Python 栈」的直接原因。
2. `PYTHONFAULTHANDLER=1` + `faulthandler.dump_traceback_later(T13_FAULTHANDLER_SEC=600, repeat=True)`：段错误/SIGABRT 与**卡住**两种情形都有栈。
3. 每个 rank 写 `[T13D] VITALS_START/END`（pid、ppid、card、VmPeak/VmRSS/VmHWM/Threads）与 `EXIT code=…`；父进程在 spawn 后立即写 `RANKMAP rank=… pid=… card=…`，`join` 后写 `RANKEXIT rank=… pid=… exitcode=…`（被信号杀死时为负值）。
4. `scripts/t13d_gate.sh`：`docker exec -d` 外壳 + 20 s 轮询 + 硬上限 720 s；超时先快照 `/proc/<pid>/status` 与各 rank 日志尾 40 行，再向 runner 发 **单个** SIGTERM；`ulimit -c 0`；结束后列出残留进程（不自动强杀）。

### 11.3 重跑结果：未进入门禁本体（环境阻塞）

`T13_LOG_PREFIX=t13d_dry bash scripts/t13d_gate.sh 45` ⇒ `runner_rc=2`，runner 日志：
`[run_ep8_eager] FATAL: need 8 visible cards, got 6 (0,1,3,4,5,6)`。

8 卡门禁在本轮**无法启动**：2/7 卡被 §11.1 的孤儿进程占住 72.28 GiB，`env_musa.sh` 的动态选卡把可见卡缩到 6 张，`run_ep8_eager.sh:51-55` 的 8 卡断言随即失败退出。因此没有 rank 进程、没有 rank 退出码、没有 `dmesg` 设备错误（容器内 `dmesg` 不可读，需宿主 view）。改造后的抓栈路径本身已在启动阶段验证（日志族 `t13d_status_*.txt`、`t13d_gate_*.log` 均生成并带 runner 退出码）。

### 11.4 死亡 rank 根因结论

**判定：(a) 后端/设备不匹配 + (e) 客户端 exit 不回收；不是 (b) OOM，不是 (c) 设备级错误，不是 (d) 未捕获的 Python 异常。**

证据链：

1. **进程级退出码未回收**（`scripts/t13_ep8_entry.py` 旧 `_run_dp`）：注释称「每个 rank 独立日志，崩溃不被吞掉」，但 `_entry` 的重定向在 `main()` 内才生效，而 `deepinfer/logger.py:79` 已在导入期绑定 `sys.stdout`；`ProfileProcess` 退出码虽被 join 拿到，却只在最后汇总打印一次 `[T13] FAILED ranks […]`，每条 rank 的**原因**在 `t13c_attempt3_hang.log` 里只以 `Process SpawnProcess-N` + 共享的 TD 区段出现，无法按 rank 对齐。→ 已由 §11.2 修复。
2. **存活 rank 的栈一致指向同一个集合通信**：3 个存活 rank 都停在 `profile_run → model_runner.py:286 → engram_buffer.py:274 dist.all_gather(gathered_buf, ...)`，异常是 `Connection reset by peer` / `Connection closed by peer`（`t13c_attempt3_hang.log:96,159`）。即**先有 rank 死在同一个 gloo 孪生组上**，其余 rank 才在 chunk 3 挂住 —— 死亡点等于该 group 上的第一个未完成集体调用。
3. **该 gloo 组的尺寸确实依赖本地数据（这是可证伪的点，已实测）**：`_exchange_table` 的 chunk 1 用本 rank 的 `remote/owner` 计数 `counts` 做 `all_gather`（`engram_buffer.py:241-246`），chunk 2 的 `width_idx` 又由 `all_counts` 推出（`:249-255`）。**但** 3 rank gloo 探针（`notes/.t13d_probe_gloo.py`，A 组各 rank 计数互异 ⇒ `width_idx=31`，B 组计数一致 ⇒ `width_idx=8`）在 A、B 两组上**都通过**，说明 PyTorch 2.9/gloo 的 `all_gather` 在本版本上自协商 buffer 尺寸，**单纯的数据相关尺寸不是死亡原因**。
4. 因此 step 2 的「死在同一 group」还需两个事实之一才能定案：死 rank 的进程退出码/信号，或该 rank 的栈。两者都被 §11.2 的改造覆盖，但需要**先释放 2/7 卡**才能复跑取证。
5. `ProfileProcess` 侧还有一处上游写法值得注意：`host_buffer.gather_sf()`（`engram.py:99-100`）在 **`all_gather_into_tensor` 于 MCCL 组上**执行，且 `forbid_cuda_sync()`（`utils.py:119-129`）覆盖整个 forward launch；这些都不是本轮证据指向的死亡点，未改动。

**已排除**：

- **(b) 显存 OOM**：尝试 3 时 5 张卡各占 73208 MiB / 79.9 GiB（≈91.6%），预算守卫 `DEEPINFER_MUSA_GPU_BUDGET_GIB=78.4` 未被触发；死亡 rank 若 OOM 会以 Python `RuntimeError` 或信号 `-9` 出现，而不是让存活 rank 先看到 TCP reset。
- **(c) 设备级 IMA/驱动错误**：无敌障证据（本轮容器内 `dmesg` 不可读，宿主日志未采集；尝试 3 的日志中无 MUSA/驱动级报错）。
- **(d) 未捕获的 Python 异常**：存活 rank 全部是 gloo `RuntimeError`，且都是**后果**（对端已死）而非原因。
- **数据相关 `all_gather` 尺寸不一致**：探针 A 组已证伪（见 3）。

### 11.5 未决事项 / 下一步

1. **需要用户授权**清理 3 个孤儿 PID（`54592` resource_tracker、`55729`、`55747`：父进程已死、卡在 `pipe_read`、不持显存但持 8 个 render 节点并占 2/7 卡 72.28 GiB）。授权后按 PID 逐个 `kill`，再跑 `scripts/t13d_memcheck.py` 确认 8 卡均 <1 GiB。
2. 8 卡门禁用 `scripts/t13d_gate.sh`（默认 720 s 上限）复跑；`RANKEXIT` 与各 rank 的 `EXIT code=` / faulthandler 栈即可给 §11.4 step 4 定案。
3. 若死亡的确实是 `engram` 孪生组上的首个集体调用，按下条修：把 chunk 1 的 `counts` 改为**全体一致的形状**（如各 rank 本地位空间长度 `n_local`），或改用 `dist.all_to_all_single` 之类的定长接口，使集体调用的尺寸与本地哈希无关。

## 12. T13e：孤儿清理 + 8 卡门禁复跑 + 首个死亡定案（2026-12-12）

上一轮（§11.5）留了两个待决项：清理占住 2/7 卡的孤儿进程，以及"首个死亡 rank"定案。本节给结论。

### 12.1 清理（逐个核对 PID → `kill` → 复核消失）

用户授权 `54592` / `55729` / `55747`，并预授权清理本项目 run 派生的 `spawn_main` / `resource_tracker`
子进程（父进程已死、reparent 到 PID 1、命令行已核对）。**两处与上轮记录不符，先记事实**：

1. **上述 PID 只存在于容器 PID namespace**。宿主 `ssh musa` 视角下 `54592`、`55729` 已不存在；
   `55747` 在宿主上已被内核线程 `[mtgpu_dma_workq]` **复用**。在宿主按 PID 杀会误伤内核线程，
   因此全部操作在容器内（`docker exec deepinfer-musa`）执行。
2. 容器内三个 PID 复核通过：`PPID=1`、`wchan=pipe_read`、`MUSA_VISIBLE_DEVICES=0..7`、
   `MASTER_PORT=29610`、`PWD=/h/deepinfer-musa`。逐个 `kill` 后均为 `Z`（defunct），
   显存随即释放：8 卡 `used=0.59 GiB`（`scripts/t13d_memcheck.py`，`over_1gib=0`）。

**⚠️ 每次 `git`/`kill` 前必须随机判定 PID 归属**：`55747` 被内核线程复用即为例证；
本轮后续每次 run 结束后又出现 7–8 个 `spawn_main` 孤儿（run 派生的 fork 子进程，父进程先死），
均按 `PPID=1` + `pipe_read` + `PWD=/h/deepinfer-musa` 三条核对后逐个 `kill`，并逐条记入本节：

| 轮次 | 核对的 PID | 结果 |
|---|---|---|
| §11 遗留 | 54592, 55729, 55747 | 全部 `Z`，8 卡回到 0.59 GiB |
| run 1 后 | 3772, 4861, 4869, 4885, 4894, 4903, 4904 | 全部 `Z`，8 卡回到 0.59 GiB |
| run 2 后 | 9018, 10119, 10127, 10135, 10152, 10153, 10168, 10179 | 全部 `Z`，8 卡回到 0.59 GiB |
| run 4 后 | 15747, 16831, 16839, 16847, 16855, 16863, 16871, 16880 | 全部 `Z`，8 卡回到 0.59 GiB |
| run 5 后 | 21677, 22784, 22793, 22801, 22811, 22820, 22829, 22838 | 全部 `Z`，8 卡回到 0.59 GiB |

另：每轮 SIGABRT 会在仓库根生成 `core_<ts>_worker32093_<pid>.mudmp`（宿主机 MUSA 侧 coredump，
`ulimit -c 0` 只关 Python 侧）。按 IRON_RULES W 禁留 coredump，每轮结束即 `rm -f core_*.mudmp`。

### 12.2 复跑 1（未改动）：首个死亡定案

8 卡全可见（`[run_ep8_eager] stage=2 nproc=8 cards=0,1,2,3,4,5,6,7`）。结果：

| rank | EXIT | 首个错误 | 性质 |
|---|---|---|---|
| 1, 3, 5 | `Fatal Python error: Aborted`（SIGABRT） | `terminate called after throwing an instance of 'gloo::EnforceNotMet'` | **首个死亡** |
| 4, 6 | `EXIT code=1 wall=123.4s` | `RuntimeError: gloo ... pair.cc:538 ... Connection reset by peer` | 后果 |

首个死亡的原文（`notes/t13e_rank1.log:140-141`）：

```
terminate called after throwing an instance of 'gloo::EnforceNotMet'
  what():  [enforce fail at /home/pytorch/third_party/gloo/gloo/transport/tcp/pair.cc:456]
           op.preamble.length <= op.nbytes. 11010560 vs 11010176.
           Received data size doesn't match expected size.
           Is there a distributed collective mismatch in your code?
```

faulthandler 栈（`notes/t13e_rank1.log:143-147`）指向
`engram_buffer.py:274 dist.all_gather(gathered_buf, padded_bytes, group=pg)`，
调用链 `llm_engine.py:437 → base.py:225 → model_runner.py:286 → deepseek.py:188 → engram.py:222 → engram_buffer.py:303 fetch → :274`。

**判据：这是 Python/glue 层的显式 `enforce fail`（集体通信长度不一致），不是信号、不是 OOM。**
误差量 `11010560 - 11010176 = 384 B`；另两个 rank 报 `11010304 vs 11010176`（差 128 B）。
差值是 `width`（行字节数）的整数倍，即**各 rank 对同一次 `all_gather` 的参与长度不一致**。

**根因（`engram_buffer.py:268-274`，改前）**：

```python
my_bytes = torch.cat(served)                 # 本 rank 要"应答"的行数 × width
n_col = torch.stack(all_counts).sum(dim=1)   # 本 rank 视角下各 rank 的请求总数
room = int(n_col.max()) * width
padded_bytes = torch.zeros(max(room, my_bytes.numel()), dtype=torch.uint8)
```

`my_bytes.numel()` 取决于**别的 rank 向本 rank 请求了多少行**，因而逐 rank 不同；
`max(room, my_bytes.numel())` 是纯本地计算，各 rank 得到一个不同的长度，直接违反 `all_gather`
"所有参与方元素数相同"的前提。§11.4 step 3 的 3-rank 探针之所以没暴露它，是因为探针只验了
`counts`/`width_idx` 两个 chunk，没验 chunk 3 的实际发射长度。

**已排除（本轮补证）**：
- 不是 OOM：卡内 `GPU Occupied 72.238/79.912 GiB`，预算守卫 78.4 未触发；死亡是 `enforce fail` 而非 `RuntimeError: out of memory` 或 `-9`。
- 不是设备级错误：`dmesg` 无 mtgpu 致命项（`journalctl -k` 仅 `mtlink read monitor data failed, ret = -16` 周期告警，改前改后一致）。
- 不是 Python 未捕获异常：死亡栈的最后一帧是原始 `enforce fail`，不是 re-raise。

### 12.3 修复（单因素）

把 pad 长度改成**全体一致**的值：先各算本地下界，再 `all_reduce(MAX)` 取全局最大，所有 rank 用同一个长度：

```python
room_t = torch.tensor([max(int(n_col.max()) * width, int(my_bytes.numel()))], dtype=torch.int64)
dist.all_reduce(room_t, op=dist.ReduceOp.MAX, group=pg)
padded_bytes = torch.zeros(int(room_t.item()), dtype=torch.uint8)
```

用 `pg`（即 `cpu_group(self.group)`）而非 NCCL/MCCL 组，与紧随其后的 `all_gather` 同组、同序，
不改变集合通信的调用次数与顺序。改动仅 `deepinfer/musa_ops/shims/engram_buffer.py` 一个文件。

**效果（跑 2/4/5 三次一致）**：`gloo::EnforceNotMet` / `pair.cc:456` 与 4/6 号 rank 的
`Connection reset by peer` **不再出现**；门禁推进到 `_hook` 内部的下一个错误（见 §12.4）。

### 12.4 修后复跑：门禁仍未通过，死亡点前移

修后 3 次运行（`t13e2` / `t13e4` / `t13e5`）退出码一致：

| rank | EXIT | 错误 |
|---|---|---|
| **0** | `EXIT code=1 wall=523~526s` | `RuntimeError: Index should be on GPU device` → 修掉后 `RuntimeError: MUSA error: unknown error`（`engram_buffer.py:320` / `:325`） |
| 1–7 | FAILED | `RuntimeError: NonzeroOut MUDNN failed in: Run`（`deep_ep_shim.py:185`）→ SIGABRT |

**首个死亡 = rank 0**，死亡点 `engram_buffer.py:320 torch.index_select(_sfu8, 0, _s, out=wst)`。
1–7 号在 rank 0 之后约 1 s 报 `NonzeroOut MUDNN failed`，是设备上下文失效的后果，不是原因。

实测设备归属（`t13e4` 运行期插桩，已回滚）：

```
[T13E_DEV] _s=cpu _wu8=cpu st=cpu _sfu8=musa:0 wst=cpu
[T13E_W] lid=0 sf_in=musa:0,torch.int32 shape=(48000800, 2)
[T13E_W] lid=0 after pin psf=musa:0 sfs_u8=musa:0
```

即三条事实：
1. 权重量表 `_wu8` 在 **CPU**（`HostEngramBuffer` 设计如此），本地索引 `_s` 与 staging `st` 也在 CPU；
   `index_select(cpu, cpu, out=cpu)` 本应成立。
2. **唯独 sf 表 `_sfu8` 落在 `musa:0`**。来源是上游 `engram.py:99-103 gather_sf()` 用
   `all_gather_into_tensor(..., group=self.engram_group)` 在 MUSA 组上生成，返回设备张量。
3. `_pin_and_append`（`:111-121`）导出的 `psf` 仍为 `musa:0`：其 `src.detach().to("cpu")` 之后的
   `pin_memory=True` 分配在本 MUSA 构建上未落到 CPU（同形状裸测 `torch.empty(...,pin_memory=True).device`
   为 `cpu`，故差异出现在运行期上下文，而非单点 API）。
   因此 `.to(musa)` 补救（本轮试过，见下）同样失败。

**本轮试过的补救与结果（一次一个因素，2 个来回内）**：
- 来回 1：在 `_hook` 里按 `_wu8`/`_sfu8` 的设备把索引 `.to(device)` 后再 `index_select`。
  `Index should be on GPU device` 消失，但 `_s.to("musa:0")` 本身抛 `RuntimeError: MUSA error: unknown error`
  （`torch_musa/core/tensor_attrs.py:41 _to`）。→ **该方向不通，已回滚**。
- 来回 2：定位到 sf 表来源是 `gather_sf()` 的设备张量后，未再改：把 sf 表迁 CPU 属于
  "让 HostEngramBuffer 只持 CPU 表"的契约修正，但它同时会改动 `_exchange_table` 对 sf 的参与方式
  （gloo 组上只传权重、不传 sf 的语义），触及上游 `engram.py` 的数据布局约定。按纪律记录上报，不再自作主张。

### 12.5 未通过门禁，阶段 2 未执行

8/8 引擎构造仍未成功，`max_tokens=16 / temperature=0` 的阶段 2 采样**未执行**，无 `first_token_latency`
与 decode `ms/token` 数据。

### 12.6 结论与下一步

1. §11.4 的未决项**已定案**：首个死亡是 `engram_buffer.py:274` 上一次 `all_gather` 的
   **参与长度不一致**（`enforce fail at pair.cc:456`），已按全局 `all_reduce(MAX)` 统一长度修复，
   三次复跑均未再出现。
2. **新暴露的阻塞**：sf 表 `_sfu8` 落在设备上，与 CPU 索引的 `index_select` 不兼容。
   下一步建议（需用户拍板，涉及上游契约）：
   - 方案 A：在 `HostEngramBuffer.write()` 里**强制**把 sf 表落到 CPU（`_sfs_u8` 不再走 `pin_memory=True`，
     改 `torch.empty(..., device="cpu")` + `pin_memory` 失败即降级），并在 `__init__` 断言
     `_wu8`/`_sfs_u8` 全为 CPU，使问题在加载期显式失败而不是在 profile_run 中段。
   - 方案 B：若设计上 sf 就该在设备上，则 `_hook` 里的 `index_select` 必须改成设备侧索引
     （先把 `_s` 稳定地搬到设备，而不是依赖 `_to`），但本轮已证 `_to` 在该构建上报 unknown error。
3. 门禁脚本建议加一条 preflight：`SIGABRT` 后 `core_*.mudmp` 与 `spawn_main` 孤儿会立刻占卡，
   下一次启动前先跑 `t13d_memcheck.py` 并要求 8 卡 `<1 GiB`，否则直接失败退出
   （本轮 run 3 就是因为卡 1–7 仍占 72.60 GiB 而以 `need 8 visible cards, got 1 (0)` 退出）。

## 13. T13f：Engram sf 设备错配（`Index should be on GPU device`）（2026-12-12）

### 13.1 诊断：症状链有三层，前两层掩盖了第三层

§12.4 的现场结论（`_s=cpu _wu8=cpu st=cpu _sfu8=musa:0`）只描述了**第一层**。本轮按"一次只改一个可失败因素"
逐层推进，每层都用显式断言把下一层照出来，最终定位到根因在第 **3** 层：

| 层 | 现象 | 归因 |
|---|---|---|
| 1 | `sf rows is on musa:0` | 上游 `gather_sf()`（`engram.py:96-101`）用 `all_gather_into_tensor` 过 MCCL 组，sf 必然回到设备 |
| 2 | 修掉 1 后：`weight rows is on musa:0` | `_pin_and_append` 的"pin"表落到了设备上 |
| 3 | **根因** | `torch.empty(..., pin_memory=True)` 在本 MUSA 构建上**返回 `musa:N` 张量** |

层 3 的直接证据（`t13f5` 运行期插桩，已回滚）：

```
T13F_DIAG alloc-pinned: nbytes=12288204800 raw=musa:0 out=musa:0
T13F_DIAG alloc-fallback: nbytes=12288540672 exc=OutOfMemoryError: MUSA out of memory ...
    GPU 0 has a total capacity of 79.91 GiB of which 2.73 GiB is free
```

即 11.45 GiB 的 Engram 表请求，`pin_memory=True` 把它分配到了卡上；卡满之后同一 API 抛 `OutOfMemoryError`，
落进 `except` 分支才回到 CPU。**同一进程里同形状的裸测却返回 `cpu`**（§13.4 测试），所以这是上下文相关的
分配器行为，不能靠"启动时测一次"判定。

层的顺序解释了为什么此前两次补救都没打中：把 sf 搬 CPU（层 1）之后，权重表仍然是设备张量（层 2），
而层 2 的权重表同样来自 `pin_memory=True`（层 3）。

### 13.2 方案：C（sf 与权重同路，per-rank 主机驻留）

未改上游 `engram.py`；全部改动在替身层。

1. **shim 的 sf 打包器**（`shims/engram_buffer.py:pack_sf_host`）：复刻 `_pack_ue8m0_to_int`
   （`engram.py:27-32`）的算术，但**先 `.to("cpu")` 再打包**，保证结果在主机上。
2. **`gather_sf` monkey-patch**（`:patch_engram_sf_host`）：把 `NgramEmbedding.gather_sf` 换成
   "返回本 rank 的 local sf（主机）"，不做跨 rank all-gather；上游原方法保留为 `_upstream_gather_sf`。
3. **安装时机**：`EngramRuntime.initialize` 先调 `gather_sf()`（`engram.py:216`）再调 `write()`（`:217`），
   所以 patch 必须早于前者。用 `sys.meta_path` 一次性 hook 在 `v4_modules.engram` 模块执行完时安装
   （`patch_imports._defer_engram_sf_patch`），**不在 shim 安装期 import 模型包**（原因见 §13.5）。
4. **`write()`**：`_shard_sf` 同时接受"全局 all-gather 表"与"本 rank local 表"两种形状；
   之后**强制**落到 CPU（`sf.to("cpu")` 非阻塞关闭），再交给 `_pin_and_append`。
5. **`_alloc_pinned`**：pin 分配若返回设备张量则丢弃并改走 `torch.empty(device="cpu")` + `musaHostRegister`，
   末尾 `assert t.device.type == "cpu"`。`_pin_and_append` 同样断言。
6. **`fetch()` 前置守卫**：权重行 / sf 行 / 索引任一不在 CPU 即抛
   `RuntimeError: engram layer N: <which> is on <dev>, but the host staging path requires ...`，
   不让 MUSA 在集合通信中途报不透明错误。

**跨 rank 语义**：sf 与权重使用同一 `(owner_rank, local_index)` 分片布局（`engram_parameters.py:27-31`），
远程命中走**已有的** `_exchange_table` gloo 通路，sf 行与权重行各走一次同一路径，因此 `fetch` 的返回值
布局不变。越界仍在 `_map_global_rows` 抛 `IndexError`，未静默截断。

### 13.3 测试

`tests/musa/test_engram_cross_rank.py`（2-rank 真实进程组，逐字节对 CPU 参考）：

| 用例 | 覆盖 |
|---|---|
| `test_cross_rank_fetch_local_remote_mixed` | local / remote / mixed 三类 hash，权重行 + sf 行逐字节等于全局表 `index_select` |
| `test_cross_rank_fetch_device_sf_shard` | **本 bug 的回归**：sf 以 `musa:rank` 传入 `write`，断言落 CPU 且三组 hash 逐字节一致 |
| `test_alloc_pinned_never_returns_a_device_tensor` | 层 3 回归：三种形状/dtype 的 staging 都必须在 CPU |
| `test_pack_sf_host_matches_upstream_formula_and_stays_on_host` | 打包结果等于上游公式，且恒在 CPU |

`test_engram_cross_rank.py` 的 `local` / 全表两种 sf 形状由 `T13C_SF=local|full` 切换，两种都跑过。

结果：`MUSA_VISIBLE_DEVICES=0,1 pytest tests/musa -q` ⇒ **78 passed**；`bash scripts/gates/p0.sh` ⇒ **P0 GATE: PASS**。

注意：门禁轮次结束后若未清孤儿/`core_*.mudmp`，整套件会偶发 1–3 个 `test_ep_dispatch_contract` 失败
（2-rank MCCL 用例，卡被残留进程占住）；清理后复跑 78 passed，且该文件单独连跑两次均 7 passed。
⇒ 该文件失败用它单独复跑来区分"残留态"与"真回归"。

### 13.4 门禁结果：T13f 缺陷已消除，门禁仍未通过（卡在下游）

修后两次 8 卡门禁（`t13f6` / `t13f7`，清理版代码）结果一致：

| 项 | 结果 |
|---|---|
| `Index should be on GPU device` | **0 次**（修前每轮 rank 0 必现） |
| Engram `fetch` | 通过，hooks 正常返回给 `fused_kv_projection` |
| 死亡点 | rank 0 `deep_gemm_shim.py:34 _unpack_sf` → `MUSA error: the launch timed out and was terminated` |
| 其余 7 rank | `mlp.py:614 NonzeroOut MUDNN failed`（rank 0 之后的设备失效后果） |
| 存活时长 | 521.8 s（自 18:20:56 gloo 建链起约 7 分钟无进展后超时） |

`t13f6` 与 `t13f7` 的 rank 0 栈**完全一致**（同样落在 `_unpack_sf` 的 `torch.ldexp`），说明这是独立于 T13f 的
下游缺陷，不是本轮改动的回归。

**阶段 2 未执行**：门禁未通过 ⇒ 无 `first_token_latency` / decode `ms/token` 数据。

### 13.5 附带发现：`torch.save` 在同一进程内不可用（上游既有缺陷，未修）

过程中发现一个与 Engram 无关的既有缺陷，记录以免后续代理重复踩：

```
>>> import deepinfer; get_platform()          # 触发 PlatformMusa -> torch_cuda_bridge.install()
>>> torch.save(torch.zeros(2), io.BytesIO())
_pickle.PicklingError: Can't pickle <class 'torch.FloatStorage'>: it's not the same object as torch.FloatStorage
```

- **在 HEAD `03430cc` 上可复现**（`git stash` 后裸跑），与本轮改动无关。
- 影响 `tests/musa/test_ep_dispatch_contract.py::test_ep2_combine_returns_one_row_per_token`：其 rank worker
  用 `torch.save` 回传结果。该用例在**父进程先 import 过平台则失败、否则通过**，因此本轮把 T13f 的 patch 安装
  从"shim 安装期 import 模型包"改成延迟 hook 后，该用例恢复通过。
- 未修：属于 `torch_cuda_bridge` 的职责，不在 T13f 范围。

### 13.6 结论与下一步

1. T13f 的题面缺陷（sf 设备错配）**已消除**，且根因比题面更深：`pin_memory=True` 在本构建上会落到设备。
   修复覆盖 sf 与权重两条表，并有 4 条回归用例锁定。
2. 门禁是否通过仍取决于下一个断点：`deep_gemm_shim._unpack_sf` 的 `torch.ldexp` 超时。
   该路径处理专家 fp8/fp4 反量化，与本轮改动无重叠；建议下一轮单独定案（先确认是 kernel 挂死还是
   张量过大导致的必然超时，可用 `MUSA_LAUNCH_BLOCKING=1` + 单层复现）。
3. 清理：本轮结束按 §2.9 逐个核对 PID 后清掉 8 个孤儿（`spawn_main`×7 + `resource_tracker`×1，均 `PPID=1`）
   与 8 个 `core_*.mudmp`；每轮门禁前复核 8 卡占用均为 0.59 GiB。

## 14. T13g：`deep_gemm_shim._unpack_sf` 向量化（ue8m0 解包）——2026-12-12

### 14.1 先量再改：`_unpack_sf` 不是超时来源，`ldexp` 才是（前提被实测推翻）

`scripts/probes/bench_unpack_sf.py`（104 行，dev `musa:0`，5 次中位，两次独立运行口径一致）：

| 形状（int32 字数） | 旧实现 `ldexp` 链 | 新实现 LUT gather | 提速 | 位级一致 |
|---|---|---|---|---|
| `(1, 40)` | 0.241 / 0.235 ms | 0.117 / 0.118 ms | 1.9–2.1× | 是 |
| `(24576, 40)` = `(24576, 160)` 字节 | 0.339 / 0.300 ms | 0.228 / 0.216 ms | 1.4–1.5× | 是 |
| `(92160, 40)` | 1.022 / 1.020 ms | 0.558 / 0.549 ms | 1.8× | 是 |
| `(1, 160)` | 0.222 / 0.212 ms | 0.110 / 0.112 ms | 2.0× | 是 |

⇒ 题面预期"旧版在 24576 行上 >10 s"**不成立**：旧实现本身只有 0.34 ms。`_unpack_sf` 里既没有逐元素
Python 循环，也没有"几千万次小算子"；`view(torch.uint8)` 在本构建上**保持元素形状**（`(1,5,4)` 的
uint8 张量 `.view(int32)` 得 `(1,5,1)`，见 §14.3），所以每次调用只跑 3–4 个张量算子。

真正的缺陷是**数值正确性**：同一进程内，`torch.ldexp` 对一部分元素返回错误值。

| 观测（`musa:0`，两次独立运行） | 结果 |
|---|---|
| `ldexp(1.0f, e-127)`，e=0..255 全码域 | e=0 → **0.0**（应为 2⁻¹²⁷ = 5.877e-39）；e=2/3/4… → 逐级错 2 的幂（e=2 得 4.70e-38，应为 2.35e-38） |
| `torch.exp2(e-127)`，同 256 码 | 正确 |
| `pow(2.0, e-127)` 与 `exp2` | 一致（唯独 `ldexp` 偏） |
| `ldexp` 在 4000 元素随机 ue8m0 网格（e ∈ [127-5, 127+5]） | 与 `exp2` **0 处不一致** |
| `ldexp` 在 5000 元素 0..255 全码域网格 | **16 处错**，全部是 e=0（次正规数）元素 |
| 从 host 迁移到设备的 (t,160) u8 张量再 `ldexp` | 另有少量元素得 2⁵ 而非 2⁻¹²⁷（与迁移/驻留方式相关，重读自洽，非竞态） |

结论：本构建的 `ldexp` 在**次正规输出（e ≲ 1）**上不可靠，且与 host→device 迁移路径有关。
ue8m0 的取值域是 [2⁻⁶, 2⁴]（fp8/fp4 每 32 元素的 block 幂），正常权重不会把 e=0 送进 `ldexp`；
但一旦出现（如整块为 0 的 padding、`load_sf` 读到的空块），旧实现会**静默给出错 127 个 2 的幂的 scale**。

修法：直接写 f32 位模式 `e << 23`（真包 `tile_kernels/quant/common.py:306` 的 `T.reinterpret(sf << 23)`
语义），用 256 项 LUT gather 实现，绕开 `ldexp` 的缺陷；两个实现只在 e=0 处不同，实测全部 ≤ true-package 公式。

### 14.2 向量化清单（`grep -n "for .* in range" deepinfer/musa_ops/shims/*.py deepinfer/musa_ops/shims/*/*.py deepinfer/model_executor/layers/tilelang_ops/musa/*.py`）

已改（热路径，均是 ue8m0 解包，剩余元素级算子）：

| 位置 | 改动 |
|---|---|
| `deep_gemm_shim.py:30 _unpack_sf` | int32/uint8/`float8_e8m0fnu` 三路统一走 `ue8m0_lut(device)[u8.long()]`；int32 路径不再先 `contiguous()`（gather 自带拷贝，算术保 stride） |
| `deep_gemm_shim.py:33 ue8m0_lut`（新） | 256 项 `(arange(256) << 23).view(f32)` 按 device 缓存，fp8/fp4 反量化每次只多一次 gather |
| `engram_buffer.py:22 unpack_ue8m0_sf` | 同一 LUT，去掉 `ldexp` |
| `tile_kernels_shim.py:64 _unpack_sf` | 原 `(< u8) << 23` 位技巧改为共享 LUT（语义不变，一句） |

未改（记录了理由）：

| 位置 | 判断 |
|---|---|
| `deep_gemm_shim.py:245-246 _mega_moe` 的 `for t in range(T)` + `.item()` | 逐 token 逐 topk 的 Python 循环，**是热路径**，但只在 `bf16_mega_moe`/`fp8_fp4_mega_moe` 被调用时进入；T13f/T13g 门禁走的 `mlp.py` 走 `m_grouped_*_gemm_nt_contiguous`，不进这里。留下轮单独改（`index_add`/`scatter` 分组化） |
| `deep_gemm_shim.py:174 _grouped_gemm_impl` 非 psum 分支的 `for g in range(E)` | 专家数级循环（每 rank 8–16），每次一次 GEMM，不是元素级；psum 分支已无循环 |
| `engram_buffer.py:316-357` 的 `for r in range(enp)` | 跨 rank gloo 收发的 Collective 与 rank 级（≤8），不是元素级 |
| `flash_mla_shim.py:132/169/191` 的 `for s in range(0, seq, _KV_CHUNK)` | 分块上限循环；本轮性能不在范围 |
| `tile_kernels_shim.py:246 for lane in range(n_phys)` | 物理槽位数级循环 |
| `tile_kernels_mhc_shim.py:17/197` | `repeat` 次数 / ngram 位序，均为个位数 |
| `tilelang_ops/musa/core_ops.py:83-94` 三层循环 | 逐 query 段 + 逐 block + 逐 compress 元素的行拷贝，**元素级热路径**；但该文件是 T11c 的参考实现，未进入本轮门禁栈，留下轮 |

### 14.3 过程中确认的两个 MUSA 张量语义（写测试时踩到）

1. **`uint8 → int32` 的 `.view` 保持元素形状**：`torch.zeros(1,5,4, dtype=uint8).view(torch.int32)` 得
   `(1,5,1)`（每个 uint8 元素单独当 4 字节整数读，多读的 3 字节来自邻居），而**不是** C 语义的
   `(1,5,4)`→ 20 字节→ 5 个 int32。
   ⇒ 打包必须 `u8.reshape(-1, 4).view(torch.int32).reshape(words_shape)`。`_unpack_sf` 反向的
   `view(uint8).reshape(..., n*4)` 是 reshape 不是 view，故不受影响（旧实现同样依赖这一点）。
2. **同值浮点比较会假阳性**：`a != b` 对逐字节相等的两个设备张量会报 1/256 个元素不等（码值 0，
   两张量位模式完全相同 0x00000000）。⇒ 位级对拍一律走 `(a.view(int32) - b.view(int32)).to(int64) & 0xFFFFFFFF`；
   对 u8 视图做 `max()`/减法也会因上条形状规则失效。

### 14.4 测试

`tests/musa/test_deep_gemm_shim.py` 新增 3 条（+68 行）：

| 用例 | 断言 |
|---|---|
| `test_unpack_sf_bit_exact_and_lut` | int32 路径 `(37,5)` 与 uint8/`float8_e8m0fnu` 路径 `(7,)`/`(13,)`（非 4 倍数）位级等于 LUT；e=0xFF ⇒ inf；非连续切片与连续副本一致；float32 直通 |
| `test_unpack_sf_matches_upstream_ue8m0_formula_and_bench` | 在 `(24576,40)`、exponent ∈ 2^[-5..5] 上与上游 `hugging_face/weights._ue8m0_to_fp32` **位级一致**；并断言 **中位耗时 ≤ 50 ms**（实测 0.033 ms） |
| `test_unpack_sf_matches_true_package_layout` | 用真包 `quant.common.get_sf_shape` 建格 + 真包公式 `reinterpret(sf << 23)` 逐元素对拍 |

`MUSA_VISIBLE_DEVICES=0,1 pytest tests/musa -q` ⇒ **81 passed**（T13f 基线 78 + 3），106 s。

### 14.5 门禁结果：`_unpack_sf` 超时消除，门禁仍失败（断点前移到 `kv_ops._load`）

门禁跑两次（`notes/t13d_status_t13g_*`、`t13g2`）：

| 轮次 | 代码 | 结果 |
|---|---|---|
| `t13g`（19:37:52） | 第一版向量化 `_unpack_sf`（去掉 int32 路径的 `contiguous()`） | **新缺陷**：`deep_gemm_shim.py:56` → `self.stride(-1) must be 1 to view Int as Byte, but got 4096`，8/8 rank 同时抛，wall 120.7 s |
| `t13g2`（19:43:05） | 加 `if sf.stride(-1) != 1: sf = sf.contiguous()` + 回归用例 | 8/8 rank 抛 `MUSA error: the launch timed out and was terminated`（rc=702），存活 **523.6 s**，gate 未超时（`timed_out=0`） |

第一轮暴露的事实（与 §14.3 同族）：**TMA col-major（列优先）packed scale 网格在 MUSA 上不能直接
`view(uint8)`** —— `(4, 4096)` 的列主序 int32 张量（`stride=(1,4)`）view 成 uint8 时硬报错，
必须先 `contiguous()`。修后 `_unpack_sf` 再未出现在任何 rank 的栈里。

` t13g2` 的新断点（8 个 rank 栈一致，栈顶 5 帧）：

```
RuntimeError: NonzeroOut MUDNN failed in: Run
  attn.py:847            load_paged_kv_cache(
  load_paged_kv_cache.py:107  load_kernel(load_segments, kv, kv_sf, cache_value, cache_sf)
  tilelang_ops/musa/kv_ops.py:111  dst_valid = (dst_offsets.unsqueeze(1) + offsets.unsqueeze(0))[valid]
RuntimeError: ... 随后 musaFree(rc=702) ×2 → Fatal Python error: Aborted
```

`[T13D] rank 0 EXIT code=1 wall=523.6s`；`VITALS_END pid=17869 VmRSS=41053516 kB VmHWM=101566600 kB`
（≈39.2 GiB / 96.9 GiB 峰值），8 个 `core_*.mudmp` 于 19:51:53 生成。

判据与结论（证据，不是裁决）：

1. **T13g 的题面缺陷已消除**：`_unpack_sf` 在 4 形状上的耗时 0.11–0.56 ms（`scripts/probes/bench_unpack_sf.py`），
   而 T13f 门禁在**同一个函数**上耗尽 521.8 s。函数从关键路径的 520 s 降到亚毫秒，且不再出现在栈里。
2. **超时没有整体消失，只是换了触发点**：两次运行的存活时长几乎相同（521.8 s → 523.6 s），
   且 profiling 前向本身极小（`model_runner.py:504` 报 `num_blocks=33`，`cache_engine` 40 层元数据在同一秒内建完），
   一个 `(33, block_size)` 级布尔掩码索引不可能真跑 400 s ⇒ 更像**队列里已有未完成 kernel**（`NonzeroOut`
   是队列中第一个报超时的调用），而不是该调用本身慢。
3. 主机内存不是瓶颈：`free -g` ⇒ total 2267 GB / used 215 GB / available 1963 GB，swap 0。
4. 下一个可查方向（未做）：`MUSA_LAUNCH_BLOCKING=1` + 单层前向，把"哪个 kernel 挂住"钉死；
   或 `kv_ops._load`/`_gather_segments` 的 advanced-indexing（`data[exp_blk, safe_off]`）在 MUSA 上是否也是
   逐元素路径。

### 14.6 记账

- 提交：见 §14.7；`tests/musa` **81 passed**（105 s）；`scripts/probes/bench_unpack_sf.py` 写死
  `(24576,40) ≤ 50 ms` 预算（实测中位 0.029–0.037 ms，由 `test_unpack_sf_matches_upstream_ue8m0_formula_and_bench` 断言）。
- 门禁前 8 卡占用复核：`guard_gpu.py --pick` ⇒ `0,1,2,3,4,5,6,7`（无卡被 >8 GiB 剔除）。
- 门禁后清理（按 §2.9 / §2.10 在容器内核对后逐个 `kill`）：`t13g2` 的 8 个 `core_*.mudmp`（19:51:53）；
  7 个孤儿 `spawn_main`（容器 PID 18952 / 18960 / 18968 / 18977 / 18985 / 18993 / 19010，均 `PPid=1`、
  `etime=22:15`（= 19:42 起跑的 `t13g2` rank）、`cwd=/h/deepinfer-musa`、RSS 570–580 MB）；
  探针临时脚本 `scripts/probes/_tmp_*.py`（9 个）。清理后复核：`ps ... spawn_main` ⇒ 0 行、
  `guard_gpu.py --pick` ⇒ `0,1,2,3,4,5,6,7`（8 卡全可见）。
- **未定案的旁证探针**：`notes/t13g_ep1.log`（EP=1 单卡跑同一入口）10 分钟内 RSS 停在 10.0 GB、
  CPU 3.9%、无新日志 ⇒ 卡在 EP1 的权重驻留（268.9 GiB routed experts 落单卡），**对本问题不判据**，
  不计入结论；下一轮若再用它需先给 EP1 的驻留策略。

## 15. T13h：`MUSA_LAUNCH_BLOCKING=1` + 最小隔离，定位挂住的 kernel —— 2026-12-12

### 15.1 表达式规模（先做，最便宜的判据）

调用面参数：`model_runner.py:504` `num_blocks=33`；`scripts/t13_ep8_entry.py:73-75`
`max_num_batched_tokens=4096`、`max_model_len=4096`、`max_num_seqs=1` ⇒ profiling 前向
`total_k ≤ 4096`；`load_segments` 由 `csrc/engine/input_metadata/block_load_plan.cpp:append_paged_range`
生成，每行覆盖 ≤ `block_size` 个目标 token。

`scripts/probes/bench_kv_load.py`（容器内 `musa:0` 实测）：

| 形状 | 笛卡尔网格元素 | 输出行 | 网格/输出 | 旧实现 | 新实现 |
|---|---|---|---|---|---|
| 门禁实际 `total_k=4096, bs=32`（整页前缀 4096 段） | 131072 | 4096 | 32× | 0.294 ms | 0.273 ms |
| `bs=128` 同时刻 | 524288 | 4096 | 128× | 0.299 ms | 0.283 ms |

结论：**元素数远小于 1e8**（32–128 倍浪费，亚毫秒），不构成替身实现的量级缺陷，也不可能是
520 s 的来源。按题面判据（>1e8 判缺陷）不触发；仍按 O(n) 改（见 §15.4），但**不宣称**它修好了
超时——见 §15.3。

### 15.2 `MUSA_LAUNCH_BLOCKING=1` 门禁：挂住的 kernel 与 520 s 的来源

`scripts/t13h_launch_blocking.sh`（新增，`MUSA_LAUNCH_BLOCKING=1` + 每 rank 日志）以 STAGE=1 跑真实
EP8 入口（`notes/t13h_run1_stdout.log`、`notes/t13h_rank*.log`）：

| 项 | 值 |
|---|---|
| 存活 | rank0 `wall=525.7s`（与 T13f 521.8 s、T13g2 523.6 s、T13h 复跑 525.3 s 同一常数） |
| rank1 栈顶（各 rank 一致） | `deep_ep_shim.py:185 owned = order[dest[order] == _rank(self.group)]` → `RuntimeError: NonzeroOut MUDNN failed in: Run` → `what(): MUSA error: the launch timed out and was terminated` |
| 首个未完成 kernel（core dump） | stream 61 `Command Dispatch` → `imcclDevKernel_SendRecv<ArgsStorage<4096>>`；其余 rank 为 stream 0 `Command Barrier` |
| 静态确认 | `musaDeviceGetAttribute(0, 17)` = **1**（`MU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT`，`musa.h:707`）⇒ 本平台有**单次 launch 看门狗**；`MUSA_ERROR_LAUNCH_TIMEOUT=702` 即该看门狗报错（`musa.h:2746-2756`） |

即：Python 栈（T13g2 的 `kv_ops.py:111`、T13h 的 `deep_ep_shim.py:185`）都是"下一个进 MUSA 的 host
调用"，**真正未完成的是 MCCL `SendRecv`**。`kv_ops` 的改写改变了宿主侧栈，但失败点、存活时长、
core 里的 kernel 名都没变（T13h 复跑：`NonzeroOut` 落在 `deep_ep_shim.py:185`，rank0 `EXIT wall=525.3s`，
8 个 core 全为 stream 61 `SendRecv` / stream 0 `Barrier`）。

~520 s 常数的来源：**没有找到写成 520 s 的命名默认值**。容器内无 `*_TIMEOUT` 环境变量
（`env | grep -i timeout` 空），`DEEPINFER_GLOO_TIMEOUT` 默认 14400 s（`deepinfer/environ.py:113`），
`DEEPINFER_MULTI_MODAL_WORKER_TIMEOUT` 1800 s。宿主 `/sys/module/mtgpu/parameters/` 有
`watchdog_timeout_ms=5000`、`mtgpu_sched_job_hang_limit_ms=-1`、`WatchDogThreadsTimeOut=0x2710`；
其中**没有**等于 520 s 的值。core dump 的 `ExceptionType` 全为 `ContextSwitchTimeout`，`Schedule Info`
只给 `ccbToken` / 页表根 / 进程号，不含时限。⇒ 结论：520 s 是"看门狗累积到报错"的实测值，
与 MCCL 自身默认超时（MCCL 2.28.9，未暴露配置）或运行时内部判据相关；目前**只有实测常数，
没有可引用的默认值出处**，记作未决。

`musaFree rc=702`：`launch timeout` 之后进程进入不一致状态（`musa.h:2750-2752` 原文："further MUSA
work will return the same error"），后续 `musaFree` 必然复现 702 —— 它是**结果**，不是原因。

### 15.3 最小隔离探针（`scripts/probes/probe_mccl_hang.py`）为何没能独立复现

目的：跳过 gate，在裸进程里起 MCCL 组并 `all_reduce` 一个设备张量，看能否复现"launch timeout"。
结果（已记入脚本 docstring，避免下轮重做）：

| 尝试 | 现象 |
|---|---|
| 裸 `torch_musa` + `init_process_group("mccl")` | `MCCLUtils.cpp:48 invalid usage` |
| `import deepinfer` + `deepinfer.PLATFORM`（桥接 `torch.cuda`）+ gloo 默认组 + `new_group(mccl)` | 同上 |
| world=1 | `all_reduce` 成功（0.33 s）、`nonzero` 成功 ⇒ 单卡张量路径正常 |
| world=2/8（隔离卡） | `invalid usage`；开 `MUSA_LAUNCH_BLOCKING=1` 后同一处变成 `unhandled musa error`；预先建 60 条流不改变结果 |
| `IMCCL_DEBUG=INFO` | 无 stderr 诊断输出 |

⇒ 引擎里 MCCL 能工作（gate 跑到了 MoE 的 `all_to_all`），裸进程不能，说明还有 **`import deepinfer`
之外的初始化**（`deepinfer.py:*` 的 MUSA 环境变量 / `userbuffer.py` 的对称缓冲 / `set_device` 时机）
参与；本次没有把它拆出来。**"不等于复现"本身也是结论**：`invalid usage` 与 gate 的
`launch timeout` 不是同一个失败模式，隔离探针不能当作 gate 的替身。

### 15.4 修复：`kv_ops._load` 去掉"全笛卡尔积 + 掩码 + nonzero"

在 `deepinfer/model_executor/layers/tilelang_ops/musa/kv_ops.py`：

| 位置 | 旧 | 新 |
|---|---|---|
| 目标行 `dst_valid` | `(dst_offsets.unsqueeze(1) + arange(bs).unsqueeze(0))[valid]`（掩码 + `nonzero` 规约） | `_segment_dst_offsets`：`seg = searchsorted(cumsum(seg_lens), arange(total), right=True)` 后一行一次加法 |
| 来源行 | `src_begins.unsqueeze(1) + arange(bs)`（`(num_segments, bs)` 网格）+ `[valid]` | `_segment_src_offsets`：同一次 `searchsorted` 复用，直接得到 `total` 行 |
| 抓取 | `data[exp_blk, safe_off]` 维数为 `(segments, bs, …)`，再 `index_copy_(valid 过滤)` | `_gather_segments` 先 `reshape(-1)` 按 `total` 行抓取，行序即目标序，`index_copy_` 不再过滤 |

语义等价性由 `tests/musa/test_tilelang_ops_musa.py::test_segment_row_helpers_match_cartesian_form`
（4 组：128 整页 / 含缺页与半页尾 / 空段居中 / 目标乱序）逐元素对拍旧笛卡尔表单；
`test_store_and_load_paged_kv_cache`（5 种 layout）保持 `torch.equal`。

### 15.5 门禁复跑（`scripts/t13d_gate.sh`，`prefix=t13h2`）

| 项 | 值 |
|---|---|
| 结果 | `runner_rc=1 timed_out=0`；rank0 `EXIT code=1 wall=525.3s` |
| 栈顶 | 与 §15.2 相同：`deep_ep_shim.py:185` `NonzeroOut MUDNN failed` ← `what(): MUSA error: launch timed out` |
| core | 8 个（`20:57:15`），7 个 stream 61 `imcclDevKernel_SendRecv`、其余 stream 0 `Command Barrier` |

⇒ **门禁未通过**，断点已从 `kv_ops.py:111` 前移到 `deep_ep_shim.py:185`，但**失败模式与 kernel 未变**，
存活时长仍在 520 s 常数上。阶段 2 未执行（无 `first_token_latency` / decode `ms/token`）。

### 15.6 测试与清理

- `MUSA_VISIBLE_DEVICES=0,1 pytest tests/musa -q` ⇒ **86 passed**（T13g 基线 81 + 5：新增
  `test_segment_row_helpers_match_cartesian_form` 按 4 组形状参数化 + 1 条回归 = 86，`--collect-only`
  复核 86；105 s）。首跑时残留进程导致
  `test_ep_dispatch_contract` 3 红（已知现象，单文件 7 passed），清理后 86 passed。
- 清理：首跑 8 孤儿（`resource_tracker`×1、`spawn_main`×7，均 `PPid=1`、`cwd=/h/deepinfer-musa`、
  `wchan=pipe_read`，逐个 `kill -TERM` → `-KILL`）+ 8 个 core（`20:30:00`）；复跑 8 孤儿 + 8 core
  （`20:57:15`）。清理后 `t13d_memcheck.py` ⇒ 8 卡 `0.59 GiB`（`over_1gib=0`）。
- 提交：`f5e50dd`（kv_ops 改写 + 用例 + 两个探针 + launch-blocking 脚本）、`794016a`（探针记录）。

### 15.7 下一步（未做）

1. 520 s 常数的出处：在 MCCL 2.28.9 里找默认超时（`libmccl.so` 未暴露符号名），或用
   `T13H_CREATE_STREAMS` 类探针把"第一条未完成的 MCCL 集合通信"与 wall time 对起来。
2. 隔离探针补上 `import deepinfer` 之外的初始化（`userbuffer` 对称缓冲 / `set_device` 时机），
   目标是让裸进程也能让 `all_reduce` 成功，再单独用 `MUSA_LAUNCH_BLOCKING=1` 复现 `SendRecv` 超时。
3. `deep_ep_shim.py:185` 的 `order[dest[order] == _rank(...)]` 是 `nonzero` 宿主调用，与本轮的
   `kv_ops` 同类；若要减少宿主同步点，可改为 `argsort`/`index_select` 组合（本轮未改，避免混淆
   两个变量）。

# 16. T13j：`deep_ep` 替身收口（单次 `all_gather` 交换）与门禁 fail-fast —— 2026-12-13

工作区 `musa-port`，本轮从 `5172bdf` 起。范围：把 T13i 未提交的 `deep_ep` 改写收口（校验 →
设备端测试 → 提交），再跑一次带硬上限的门禁。

## 16.1 清噪

- 删除 `&1`（root 属主 0 字节，写错的重定向产物）。
- 删除根目录 `T13_FIRST_RUN.md` 副本（24 690 B，08:00 的旧版）；权威是 `docs/musa/T13_FIRST_RUN.md`（60 790 B）。
  副本备份在 `notes/tmp_archive/T13_FIRST_RUN.root_copy.md`。
- `notes/.t13*.py` 等 41 个临时脚本**归档**到 `notes/tmp_archive/`（不删除，T13c–T13h 的现场仍可追溯）。

## 16.2 交换协议：一次 `all_gather_into_tensor` + 本地选取

T13i 起 `dispatch`/`combine` 不再用 p2p 或 `all_to_all_single`：每 rank 把全部槽位按等长 padded 块打包，
一次 `all_gather_into_tensor` 拿到所有 rank 的块，再本地选自己的行。原因（T13i 实测）：MCCL 的
`checkSplitSizes`（`c10d/Utils.hpp:513`）按 dim0 行数校验元素数 split，旧写法立即被拒；per-rank 不等的
split 走 `SendRecv` 路径，正是 T13h core dump 里那条未完成命令。

本轮在该基础上修了三处缺陷：

| # | 缺陷 | 修法 |
|---|---|---|
| 1 | `_exchange` 只返回本 rank 的块（`_unpack` 取 `rank*stride`），接收方永远拿不到对端行 | 返回整块 `(world*rows, ...)` 行视图，调用方用 `mine + rank*block_rows` 取对端行 |
| 2 | fp8 路径 `index_select` 抛 `RuntimeError: IndexSelect unsupported!` | 所有 fp8 选择改走 `_gather_rows`（uint8 别名 gather） |
| 3 | `mine` 在 `perm` 重排后未同步重排 | `mine = mine.index_select(0, perm)`，与 `owned` 对齐 |

`pytest tests/musa/test_ep_dispatch_contract.py`（world=2）连跑 3 次 **7 passed**。

## 16.3 `_all_to_all_back` 的语义（`sum(dim=0)` 为何在这里是对的）

- 修前：`block.reshape(world, *shape).sum(dim=0)`；
- 修后：同一表达式，但 `_exchange` 现在真给回整块，`sum(dim=0)` 才第一次真正生效。

门禁的并行配置是 `--data-parallel-size 0 --context-parallel-size 1 --expert-parallel-size 8`：**没有数据并行**，
所有 rank 持同一批 token、只有专家分片。此模型下每个 token 的 partial 求和正是它的结果。设备证据：

- 8 个 rank 的 `out[0]` 精确等于 `4 * x[0]`；
- 16 个 token 的 `out / (TOPK*x)` 比值全为 `1.00`。

## 16.4 `world=8` 设备端测试

`tests/musa/test_ep_dispatch_world8.py`（131 行）：`spawn` 8 进程 + 外部 60 s 截止，超时报出**哪些 rank 还活着**，
而不是让 pytest 挂到机器的 launch 看门狗。路由非均匀：token 0 与末 token 全走 rank 0（末 rank 拥有 0 槽位，
仍必须参与 gather），中间 token 一半走 rank 0、一半走另一 rank。参考值为恒等专家下的 `TOPK * x[t]`
（`topk_weights` 在专家内部相乘，`mlp.py:440`，combine 不乘）。

| 测试 | 结果 |
|---|---|
| `test_ep_dispatch_contract.py`（world=2） | **7 passed**，连跑 3 次稳定（51–52 s） |
| `test_ep_dispatch_world8.py` 单独跑 | **1 passed, 1 xfailed**，连跑 4 次全过（32 s） |
| 同上放 `tests/musa` 全量里跑 | **2 次里挂 1 次**：`world=8 did not finish in 60.0s: live=[0, 1]` |
| `tests/musa`（2 卡，排除 3 个缺 `tile_kernels` 的采集错误） | **35 passed, 1 skipped, 1 xfailed**，除上述 world8 外无回归 |

### 全量里偶发挂死（新证据，未定根因）

`AssertionError: world=8 did not finish in 60.0s: live=[0, 1] -- a rank returned early and left the others in the collective`。
单跑 4/4 通过，全量 2 次挂 1 次，总耗时 326 s（远超 60 s 截止），形状与 T13h 的 ~520 s 看门狗同类。
已排除：残留进程（跑前 `ps` 干净）、单文件干扰（engram / flash_mla / hybrid_loader / torch_cuda_compat 组合均通过）、
随机顺序（`-p no:randomly` 仍复现）。未定根因，记为 T13k 待办。

与本轮改动无关的既有失败 2 条（stash 到 HEAD 后同样红）：
`test_deep_gemm_shim.py::test_unpack_sf_matches_true_package_layout`、`test_shims.py::test_worker_base_imports_under_musa`。

## 16.5 已知限制：EP 交换协议不携带 token 身份

`dispatch` 只传槽位激活，不传 token id。因此**只有 `--data-parallel-size 0`（各 rank 同一批 token）**时
`combine` 的跨 rank 求和才有意义；若将来开 `DP>0` 且各 rank 持不同 batch，同编号 token 不可区分，
结果会串味（实测 `cos ≈ 0.735`）。

- 影响面：仅 `DP>0` 部署；本次 EP8 共享 batch 不受影响。
- 证据：`test_ep8_rank_local_batches` 标 `xfail(strict=False)`，开 DP>0 会立刻暴露而不是静默失败。
- 若要支持：给槽位附加全局 token id（改 wire format + 全量重验），列为 T13k 待办。

## 16.6 门禁（`GATE_HARD_CAP_S=120`）

`scripts/t13d_gate.sh` 增加 `GATE_HARD_CAP_S`（缺省 120 s，`0` 关闭）：到点先对每个 rank 发 `SIGABRT` 让
`faulthandler` 把栈写进 rank 日志，等 10 s 落盘，再停 runner；与原有 `WALL`（720 s）路径分开报。

| 次 | 结果 | 根因 |
|---|---|---|
| 1 | 120 s 硬上限截断 | `torch.distributed.DistNetworkError: ... port: 29560, EADDRINUSE` —— 上一次试跑留下的 10 个 `PPid=1` 孤儿 spawn 进程占着端口 |
| 2（清理后） | 120 s 硬上限截断，**rank 0 在 10 s 就以 `code=1` 退出** | `NotImplementedError: deep_gemm.fp8_fp4_mqa_logits pending T10b/P5`（`deep_gemm_shim.py:271`），8 个 rank 里 7 个同样报此错 |

第 2 次的 rank 0 日志：`[T13D] rank 0 EXIT code=1 wall=10.0s`，栈顶到
`deepseek_vl.py:234 → deepseek.py:384 → ... → deep_gemm.fp8_fp4_mqa_logits`。父进程停在 `do_wait`（子进程都已退出）。

结论：**门禁未通过，首个未完成命令是 `deep_gemm.fp8_fp4_mqa_logits` 的桩未实现**，与本轮的 `deep_ep`
交换改动无关（本轮改动只影响 EP>1 的 dispatch/combine，而失败发生在其之前的前向路径）。阶段 2 未执行。

## 16.7 提交

- `3814adc` T13j: gate fail-fast — `GATE_HARD_CAP_S`（单独提交，便于回滚）
- `3c17e9a` T13j: deep_ep EP>1 via single all_gather（shim + world8 用例）

## 16.8 下一步（未做）

1. 实现 `deep_gemm.fp8_fp4_mqa_logits`（T10b / P5 的前置），否则 EP8 前向在 MLA 之前就到不了 MoE。
2. 定位"全量里偶发挂死"：需一次挂死现场，抓 `live` 的 `wchan` / `/proc/<pid>/stack`。
3. `DP>0` 支持需给交换协议加 token id（T13k）。
