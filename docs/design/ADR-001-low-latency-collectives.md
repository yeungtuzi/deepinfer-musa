# ADR-001：低延迟小包集合通信（先 AR，必要时 all-to-all）

- 状态：**提议（contingent，未实施）**
- 日期：2026-12-11
- 触发人：用户（"xiaotu-sglang 实现了一个小数据包的低延迟 AR，如果有必要我们也可以实现一个类似的低延迟 all2all，看情况"）
- 相关：`PLAN.md` §4.1（拓扑决策）、§5 PRB-12/13、`docs/musa/PROBE_REPORT.md`

## 1. 背景与证据

### 1.1 本机 MCCL all-reduce 实测（T3/PRB-12，2026-12-11）

| world | 5 KiB | 64 KiB | 256 KiB | 1 MiB |
|---|---:|---:|---:|---:|
| 2 | 65.8 | 63.9 | 83.4 | 82.9 |
| 4 | 76.0 | 70.8 | 72.7 | 130.5 |
| 8 | 131.0 | 108.5 | 127.9 | 224.0 |

（µs/次，100 次取中位，设备张量在计时循环外；出处 `docs/musa/PROBE_REPORT.md`）
小包（5–64 KiB）已经 ~66–131 µs/次 ⇒ 固定延迟主导，与载荷几乎无关。

### 1.2 同工作区 xiaotu-sglang 的 LSA All-Reduce（已上线、已实测）

源码 `repos/xiaotu-sglang/probe/qfnmx_lsa_ar.mu`（388 行）：

| 设计点 | 取值 | 出处 |
|---|---|---|
| 三档 grid（按载荷） | `GRID_A=2` / `GRID_B=8` / `GRID_C=64`（默认 64、上限 64） | `:17-20` |
| 第三档切片步长 | `STRIDE_C=245760`（= 4096 对齐 = 48 tok × 2560 × 2 B） | `:23` |
| 对齐粒度 | `ALIGN_VEC=16` ⇒ 16×16 B = **256 B cacheline 不交叠** CTA 切片 | `:80` |
| 内存栅栏 | 提供 fenced 变体，`__threadfence_system()` | `:115,185-195` |
| CTA 规模 / 流 | 256 线程/CTA，`<<<grid, 256, 0, musaStream_t>>>` | `:354,365,376` |
| 同步 | 每槽位 step 计数器（`d_step`），barrier 槽数 = `NUM_SLOTS × (grid_a+grid_b+grid_c)` | `:26-27,300` |

实测收益（xiaotu-sglang README §1.2 观察 4）：TP=4 时 LSA AR `12.18–37.18 µs/AR`，对比 MCCL 2.30.4
的 `40.48–53.53 µs/AR`，**快 1.21×–3.63×**；TP=2 时 `8.96–24.07 µs/AR`。

## 2. 本框架的适用面

- 上游无 TP（`config.py:150-180`，轴 = DP/CP/EP/engram）；decode 主路径通信是 **DeepEP all-to-all ×86/步**
  （每 MoE 层 1 对 × 43 层，`v4_modules/mlp.py:578/604`），**AR 只出现在 DP>1（1 次/步）**。
- ⇒ 若走 DP 轴，AR 低延迟化直接对应 LSA AR 的现成做法（push-write + barrier）；
  若走 EP 轴，真正需要低延迟化的是 **MoE dispatch/combine 的 all-to-all**。
- 载荷量级（`bs=1`、`topk=8`、`hidden=7168`、bf16）：每层 dispatch ≈ 114 KiB/rank 总量，
  对 8 个 peer 各 ≈14 KiB ⇒ **正是"小包、延迟主导"的形态**，与 LSA AR 的收益条件同构。

## 3. 决策

> **触发判定（2026-12-11，T3b/PRB-13 实测后）**：条件 1 未达（EP8 每步 4.4 ms ÷ 目标步时 62.5 ms = **7%** < 30%）；
> 条件 2 未达（EP8/EP4 all-to-all = **0.89–1.23×** < 1.5×；PRB-12 的 AR 比 1.72× 在 a2a 口径下不成立）；
> 条件 3 待 decode 剖面。⇒ **本 ADR 不立项**，转为"重评估"：当 decode 剖面显示通信 >步时 30%，
> 或 EP 规模/载荷形态变化使 a2a 固定底板占比上升时再启。

**现在不实现；满足下列任一触发条件时才立项**（挂在 T13b，环境变量开关 `DEEPINFER_MUSA_LOWLAT_A2A=1`）：

1. T3b（PRB-13）实测 EP8 每步 all-to-all 累计 > **步时预算的 30%**；或
2. EP8 的 all-to-all 延迟 > **1.5× EP4**（与 AR 的 1.72× 同向）；或
3. 低并发（bs=1–4）decode 步时被通信固定延迟主导（剖析显示通信 > 计算）。

## 4. 设计草案（沿用 LSA AR 的四条经验，改造成 all-to-all）

1. **按 peer 预分片 + push-write**：每个 rank 对每个 peer 预留固定偏移的接收槽（256 B 对齐），
   发送端 CTA 直接写对端槽位，避免 rendezvous 协商成本。
2. **三档 grid 按载荷**：小包 `GRID=2`（少 CTA、少 barrier 开销），中包 8，大包 64；
   与 LSA AR 的档位阈值一起标定（`STRIDE_C` 同量级）。
3. **cacheline 不交叠**：CTA 切片 256 B 对齐，避免相邻 CTA 写同一 cacheline 的竞态
   （xiaotu-sglang 曾因此修过非 4 倍数 token 长度的 C1 竞态，README §1.2 观察 4）。
4. **显式栅栏 + step 计数器**：`__threadfence_system()` 后置 fenced 变体；barrier 用 step 计数，
   兼容图捕获（计数写在同一块设备内存，避免捕获期分配）。

## 5. 风险与未核实

| 项 | 状态 |
|---|---|
| MUSA 上 `__threadfence_system()` 的语义与代价 | 未实测（xiaotu-sglang 已在 .mu 中用，说明可编译可运行）|
| 8 卡 MT2 拓扑下 push-write 的带宽/争用（NUMA0=GPU0–3、NUMA1=GPU4–7） | 未测；跨 NUMA 组的对写可能比组内慢 |
| 与 MUSA 图捕获的兼容（捕获期无分配、流解析） | 未测；LSA AR 的 barrier 计数器设计已按图捕获友好取向 |
| 与 DeepEP 契约的对齐（dispatch 的 token→expert 路由、combine 的归约顺序） | 未做；先做"等价 all-to-all"（`all_to_all_single` 语义）再谈 DeepEP 语义 |
| 正确性验收门槛 | 必须先与 MCCL `all_to_all_single` 逐比特一致（≥200 轮随机载荷），再进集成 |

## 6. 验收（若立项）

1. 正确性：与 MCCL 参考逐比特一致（200 轮随机载荷、非对齐长度覆盖）；
2. 延迟：{2,4,8} × {14 KiB, 64 KiB, 256 KiB} 每 cell ≥50 次取中位，对比 T3b 基线；目标 ≥1.5× 提升；
3. 集成：`DEEPINFER_MUSA_LOWLAT_A2A=1` 下 decode 步时改善 ≥10%，且关闭开关可回退；
4. 回归：图捕获模式下 128 步回放零错误。
