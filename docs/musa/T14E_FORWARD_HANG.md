# T14E：Forward 卡死定性、修复与 P4 门禁闭环

日期：2026-12-14。

## 1. 阶段 1：卡死定性（证据链）

1. **并非双线程死锁——同一主线程相隔 2 分钟的两次 `faulthandler` 采样**
   - 核查 T14D 第 3 次门禁日志 `notes/t14d_rank0.log`（`T13_FAULTHANDLER_SEC=120`）：
     - Dump #3（16:15:18）：主线程 `0x00007fdbfae92000` 在 `tile_kernels_mhc_shim.py:18 _sinkhorn` ← `hc.py:361 _hc_pre`（调用链起点 `scripts/t13_ep8_entry.py:109`）。
     - Dump #4（16:17:18）：**同一线程 `0x00007fdbfae92000`** 推进至 `kv_ops.py:24 _scatter_slots` ← `dflash.py:222 update_main_cache`。
   - 进程内另两条线程全程处于空闲等待态：`multiprocessing.queues._feed`（`threading.py:320 wait`）与 `stats_logger._log_worker`（`stats_logger.py:118`）。
   - 本轮 P4 门禁运行期（+155s）对 Rank 0（`PID 42538`）实抓线程快照：主线程 `TID 42538` 处于 `Rl`（`wchan=0`），其余线程为 `futex_wait_queue_me`（`jemalloc_bg_thd`、`pt_mccl_watchdg` 等）、`ep_poll`（`pt_tcpstore_uv`）或 `do_poll.constprop.0`，无设备或宿主互斥阻塞。

2. **420s 硬超时真因：`DEEPINFER_PREFILL_ATTEMPT_INTERVAL=70` 导致二次 `llm.generate` 空跑约 53 步 placeholder**
   - T14D 第 3 次门禁中，8 个 rank 在 Dump #2（16:13:18）正执行第 102 行（`max_tokens=16`），到 Dump #3（16:15:18）**已全部完成第 102 行**并进入第 109 行（`llm.generate(max_tokens=1)` 测 TTFT）。
   - 但 `deepinfer/environ.py:177` 中 `DEEPINFER_PREFILL_ATTEMPT_INTERVAL` 默认为 `70`。第 102 行结束后 `decode_step` 留在 1–69 之间，`csrc/engine/scheduler.hpp:308-311` 跳过 `_schedule_prefill`，连续返回空批（`worker.py:127 is_placeholder=True`）。全 8 个 rank 在 Dump #3 与 Dump #4 均卡在 `worker.py:127` / `154` 空跑 43 层 + DFlash 占位前向，耗尽 420s 硬上限。

3. **为什么 Dump #4 集中命中 `kv_ops.py:24` 且暴露非默认流隐患**
   - `_scatter_slots` 原实现执行 3 次隐含同步的布尔掩码操作（`bool(valid.any())`、`slots[valid]`、`v_view[valid]`），导致排队异步 GPU kernel 在第 24 行集中排空等待。
   - 最小复现探针 `probe/t14e_threads.py`（133 行）在 GPU 0 实测：
     - 修订前：`serialized` 302.88 ms、`concurrent_unlocked` 232.99 ms（`cache_eq=True`, `sink_max_diff=0.00e+00`）、`concurrent_locked` 278.89 ms（`0.00e+00`），**默认流并发不卡死、不复现挂起**；但 `concurrent_streams`（双独立流）下 `_sinkhorn` 出现 `sink_max_diff=3.75e+00`（单线程自定义流孤立复测 `s.synchronize()` 下亦达 `11.89`，而 `torch.softmax` 误差 `0.0`，系本 MUSA 构建非默认流约简/除法缺陷）。
     - 修订后：`serialized` **300.16 ms**、`concurrent_unlocked` **214.87 ms**、`concurrent_locked` **279.28 ms**、`concurrent_streams` **363.76 ms**，全部 `cache_eq=True`、`sink_max_diff=0.00e+00`、零卡死。

## 2. 修复方案（仅改自有 shim 与 T13 入口脚本）

1. **`deepinfer/musa_ops/shims/tile_kernels_mhc_shim.py`（`_sinkhorn`）**：在 `x.device.type == "musa"` 且 `current_stream != default_stream` 时通过 `wait_stream` 切回 `default_stream` 执行，默认流路径零额外同步开销。
2. **`deepinfer/model_executor/layers/tilelang_ops/musa/kv_ops.py`（`_scatter_slots`）**：改用单次 `torch.nonzero(slots >= 0)` + `index_select` 替代三次布尔掩码同步；GPU 0 稳态耗时从 `0.350 ms/call`（非连续 `valid6`）降至 **`0.134 ms/call`**（**2.61×**），`slot0` 从 `0.359 ms` 降至 **`0.139 ms`**（**2.58×**），`fp8`/`bf16`/`uint8` 与连续/非连续视图全部逐位一致。
3. **`scripts/t13_ep8_entry.py`**：在 `setup_common_env(...)` 后设置 `os.environ.setdefault("DEEPINFER_PREFILL_ATTEMPT_INTERVAL", "1")`，消除二次调用间 ~53 步无意义 placeholder 空转。

## 3. 测试与门禁结果

- 定向回归测试（GPU 0）：`tests/musa/test_t14e_kv_mhc_threads.py` + `test_tilelang_ops_musa.py` + `test_tile_kernels_mhc_shim.py` → **`40 passed in 17.10s`**。
- 全量 `tests/musa`（卡 0,1，排除 `test_ep_dispatch_world8.py`）：**`324 passed, 2 failed in 111.69s`**（仅 `test_ep_dispatch_contract.py` 2 项既有基线红，零新增回归）。
- P4 门禁（`P4_LOG_PREFIX=t14e bash scripts/gates/p4.sh --run`，1 次即过）：
  - `runner_rc=0 timed_out=0`，8/8 rank 全部 `EXIT code=0`（wall `239.3s–239.9s`）。
  - `load=105.60s`、`llm_init=152.77s`、`vram_used=59.91 GiB`、`peak_torch=60.25 GiB`、`non_torch=3.15 GiB`、`#GPU blocks=78692`。
  - Rank 0：`tokens=16`、`wall=67403.2 ms`、`first_token_latency=8068.8 ms`、`decode_ms_per_token=3955.63`。
  - `OUTPUT`：`'<｜begin▁of▁sentence｜>' * 16`（`p4_text_check.py` 判 `PASS`，数值语义校准留待 P5）。
  - 证据文件已生成至 `docs/acceptance/P4.md`。
