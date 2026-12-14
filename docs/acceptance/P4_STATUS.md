# P4 状态（截至 2026-12-14）

对照 `PLAN.md` §1 的成功定义，逐项给当前证据。判据原文见 `PLAN.md`，此处只记"是否达成 + 证据位置"。

## 1. 稳定性：100 请求零崩溃

未达成。当前单次 8 卡运行（`t13_ep8_entry.py`，prompt "请用一句话介绍你自己"、`max_tokens=16`）尚未跑到生成阶段，
最近一次推进到 forward（`t14d` 第 3 次），卡在 `kv_ops._scatter_slots` 与 `tile_kernels_mhc_shim._sinkhorn` 两线程同时无返回（430 s 硬上限截断）。
证据：`docs/musa/T14D_MOE_DEQUANT.md`、`notes/t14d_rank0.log`、`docs/acceptance/P4.md`（FAIL）。

## 2. 数值：逐层 cos ≥ 0.9995

未开始（属 P5）。P5 方案与采集点已就绪：`docs/design/P5_ALIGNMENT_PLAN.md`、`docs/design/P5_HOOK_POINTS.md`
（32 个采集点：L1=25 / L2=2 / L3=4 / 共用 1）。golden 来源：`tests/models/offline_decode_ppl.json` + `test_kl.py` 自洽不变量。

## 3. 首步 Top-1 100% / Top-5 ≥95%

未开始（依赖首次生成成功）。

## 4. 性能：prefill ≥1300 tok/s、decode BS=1 ≥16 tok/s

未测。已有单项基线：`flash_mla` GPU 分块 online softmax 峰值工作集 148 MiB（`total_q=16384` 0.31 s）、
`mqa_logits` 峰值 284 MiB、fp4 反量化（非 Triton）`4608×5120` 0.979 ms（2.23×，逐位等价）。
缺陷：`flash_mla` 的 Triton 版 fp4 反量化内核因**不等价**被停用（`SLOW_OPS_BACKLOG` 1 号与新增项）。

## 5. 隔离性：上游侵入 ≤50 净行

待统计。已知侵入点：`index_attn.py` 的两个旁路钩子（`_remember_candidate_blocks`/`_remember_index_head_dim`，T13P 已修 `UnboundLocalError`）、
`model_loader.py` 的 9 行钩子、`dflash` 调用点的 1 行旁路。统计脚本尚未写。

## 6. 验收产物

- 门禁脚本：`scripts/gates/p0.sh`、`scripts/t13d_gate.sh`（分阶段上限：load 240 s / forward 180 s / 兜底 420 s）、`scripts/gates/p4.sh`
- 证据收集：`scripts/gates/collect_evidence.py` → `docs/acceptance/<phase>.md`（已在 `t13z8` 实跑）
- 独立复核：`docs/acceptance/REVIEW_20261214.md`（qwen4，44 行）
- 已知限制：`docs/musa/SLOW_OPS_BACKLOG.md`（7 项，含 P7 前的 6 步 GPU 化计划）

## 当前唯一阻塞

forward 期双线程卡死（`_scatter_slots` / `_sinkhorn`）。静态线索：`kv_ops._fused` 调用真包
`tile_kernels.quant.per_token_cast`（Triton-MUSA），同文件已有 `ref_cast_from_bf16` 可做 A/B 替换。
T14E 正在用运行时证据定性（是否设备队列被未完成 kernel 堵住 / 是否并发冲突）。
