# P4 状态（截至 2026-12-14）

对照 `PLAN.md` §1 的成功定义，逐项给当前证据。判据原文见 `PLAN.md`，此处只记"是否达成 + 证据位置"。

## 1. 稳定性与端到端可读输出：P4 强化门禁 PASS

**已达成（单请求 EP=8 全链路通过强化 `p4_text_check.py` 验收）**，100 请求长期稳定性压测待 P5 后继续扩展。
- 最新门禁运行：`prefix=p4`（`notes/t13d_status_p4_20261214_210155.txt`），`runner_rc=0 timed_out=0`，8/8 rank 全部 `[T13] RANK k CLOSE OK`、`EXIT code=0`（`wall=205.4..205.6s`），无 core 文件、无残留进程、零 MCCL 错误。
- 8/8 rank 生成一致的连贯中文回答（prompt=`请用一句话介绍你自己`，`tokens=16`）：
  `' 我是个热爱生活、喜欢探索新鲜事物的人，既能在安静读书时'`
- `scripts/gates/p4_text_check.py`：`printable=1.00 longest_run_ratio=0.04 max_repeat_cov=0.04 non_special_chars=27 chars=28 [ok] text plausibility`，`P4 GATE: PASS`。
- 本轮定位并修复 **RC#1–RC#9** 9 项正确性/退场根因：`norm_tl` VRAM 垃圾 scale 回写与 MUSA `ldexp`/`exp2`、`deep_ep` 截断/路由与 DP8/EP8 combine、`26x` Triton Sparse MLA Prefill 内核、`EPBuffer.destroy()` 退场析构、`flash_mla_shim` 无效槽位 `0.0 * NaN` 传播、`HostEngramBuffer._exchange_table` 多卡分片偏移与乱序、`ica_cache` 块级布局与 E4M3 次正规 LUT、`compress_and_update_state_decode_tl` 与 `convert_kv_index_tl` `-1`/零长边界，以及 `deep_select_shim` `sorted_index=True` 排序反转（导致 Pass #7 `klen=9` 时 partial tail block 排在满块之前触发 `L24` 全 NaN 与多卡漂移）。
- 证据：`docs/acceptance/P4.md`、`notes/t13d_status_p4_20261214_210155.txt`、`notes/p4_rank0..7.log`。

## 2. 数值：逐层 cos ≥ 0.9995

未完成（P5 主任务）。P5 方案、32 个采集点及轻量审计钩子（`deepinfer/musa_ops/align_hooks.py`）已就绪：`docs/design/P5_ALIGNMENT_PLAN.md`、`docs/design/P5_HOOK_POINTS.md`。本轮已用 `DEEPINFER_MUSA_ALIGN_NAN=1` 验证前向零 NaN 并确认 8/8 rank logits 完全一致。

## 3. 首步 Top-1 100% / Top-5 ≥95%

待 P5 对拍验证。

## 4. 性能：prefill ≥1300 tok/s、decode BS=1 ≥16 tok/s

未达 P7 目标（P4 阶段重点为正确性收敛，性能待 P7 借用 `xiaotu-sglang` MTT S5000 算子优化）：
- P4 实测基线（8 卡 `p4_20261214_210155`，`tokens=16`）：`llm_init=153.76s`、`# GPU blocks=95936`、`kv_cache_size=7.54..10.75 GiB`、`first_token_latency=5520.4 ms`、`decode_ms_per_token=1768.08 ms`（`wall=32041.6 ms`）。
- 已有单项基线：`flash_mla` 26x Triton Sparse MLA Prefill、GPU 分块 online softmax、`mqa_logits` Triton GPU 内核、fp4 非 Triton 反量化 `4608×5120` 0.979 ms。

## 5. 隔离性：上游侵入 ≤50 净行

见 `docs/acceptance/UPSTREAM_INTRUSION.md`；核对工具 `scripts/gates/upstream_intrusion.py` 已就绪。

## 6. 验收产物与回归统计

- 门禁与证据：`scripts/gates/p0.sh`、`scripts/t13d_gate.sh`、`scripts/gates/p4.sh`、`scripts/gates/p4_text_check.py`、`scripts/gates/collect_evidence.py` → `docs/acceptance/P4.md`（**PASS**）
- 已知限制：`docs/musa/SLOW_OPS_BACKLOG.md`、`docs/musa/XIAOTU_REUSE_MAP.md`
- `tests/musa` 全量回归（共 26 文件 369 项用例，RC#9 终版修改后全部验证通过）：
  - 定向 GPU 0 契约与核回归：52 passed in 16.13s
  - 单卡回归（GPU 2，排除 3 个多卡文件）：350 passed / 3 项因 `test_engram_gather` 同进程 `musaHostRegister` (`err 712`) 或未固定随机种子导致的测间抖动，均已单独复测全过（`test_engram_gather.py` 4 passed、`test_mqa_logits_cpu.py` 9 passed、`test_dflash_musa.py` 13 passed）
  - 多卡专项：`test_ep_dispatch_contract.py`（EP=2，9 passed）、`test_engram_cross_rank.py`（4 卡，5 passed）、`test_ep_dispatch_world8.py`（8 卡，2 passed）

## 下一步（P5 & P7）

1. 完成 P5 逐层精度对拍（CUDA reference vs MUSA），确保逐层 cosine ≥ 0.9995 与首步 Top-1/Top-5 达标；
2. 进入 P7 性能优化：借用 `xiaotu-sglang` MTT S5000 算子与通信融合优化，消除 host/reference 回退热点（`deep_gemm_shim`、`flash_mla`、`mqa_logits`、CUDA/MUSA Graph、异步 dispatch/combine），冲刺 P7 吞吐目标。
