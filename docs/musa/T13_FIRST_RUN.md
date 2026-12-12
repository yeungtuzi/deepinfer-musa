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
