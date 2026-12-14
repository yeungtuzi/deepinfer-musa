# T14A：`*_tl` 工厂闭包内写设备张量——哪些写法成立（MUSA / worker32093）

> 卡 0 被驱动泄漏占用，本轮全部在**卡 1–2**执行（`MUSA_VISIBLE_DEVICES=1` / `=1,2`，`MUSA_LAUNCH_BLOCKING=1`），
> 未跑 8 卡门禁。探针：`probe/t14a_closure_write.py`（逐写法 10 组 + 2 组 gather 对照）、
> `probe/t14a_t13y_factors.py`（T13Y 场景逐因素隔离）。两侧 md5 对账：`b32e…`→`7834d2f9…`（首版修正后）、
> `f3586c62…`，宿主 / worker / 容器三方一致。

## 1. 逐写法结果（16/16 PASS）

写入方均为"`*_tl` 工厂 → 闭包"，输出张量由调用方传入；读回两次：闭包内立即读（不 `synchronize`）、
`torch.musa.synchronize()` 后再读。写前值均为 `[-7,-7,-7,-7]`。

| # | 写法 | 闭包内读 | sync 后 / 调用方读 | 判定 |
|---|---|---|---|---|
| 1 | `out.copy_(x)` | `[11,12,13,14]` | `[11,12,13,14]` | PASS |
| 2 | `out[0:2] = x[0:2]` | `[11,12,-7,-7]` | `[11,12,-7,-7]` | PASS |
| 3 | `out[0] = 4242`（Python int） | `[4242,-7,-7,-7]` | `[4242,-7,-7,-7]` | PASS |
| 4 | `torch.Tensor.fill_(out, 7)` | `[7,7,7,7]` | `[7,7,7,7]` | PASS |
| 5 | `out.index_copy_(0, idx, vals)` | `[21,-7,23,-7]` | `[21,-7,23,-7]` | PASS |
| 6 | 非连续视图 `base[:, ::2].copy_` | 列 0/2 写入 | `[[1,-7,3,-7],[5,-7,7,-7]]` | PASS |
| 7a | 输出由调用方新建 | `[11,12,13,14]` | `[11,12,13,14]` | PASS |
| 7b | 输出由闭包内新建并返回 | `[11,12,13,14]` | `[11,12,13,14]` | PASS |
| 8 | 工厂建好后再 `del` 并重建输出（`id` 复用 `True`） | `[11,12,13,14]` | `[11,12,13,14]` | PASS |
| 9 | 闭包内 `torch.device("musa")`（默认卡） | `same_card=True` | `[11,12,13,14]` | PASS |
| 10a | `@torch.no_grad` + 写法 1 | `[11,12,13,14]` | `[11,12,13,14]` | PASS |
| 10b | `@torch.no_grad` + 写法 2 | `[11,12,-7,-7]` | `[11,12,-7,-7]` | PASS |
| 10c | `@torch.no_grad` + 写法 3 | `[4242,-7,-7,-7]` | `[4242,-7,-7,-7]` | PASS |
| 11 | 仿 `musa/spec_ops.py` 的 op 工厂闭包 `copy_` | `[11,12,13,14]` | `[11,12,13,14]` | PASS |
| 12a | `spec_ops.gather_input_ids_zos_host`（4 段、remap 混用） | `[900,901,902,103,104,105,900,901,902,109,110,111]` | 同左，与手算一致 | PASS |
| 12b | `ops.gather_input_ids_zos_tl`（op 槽位） | 抛 `RuntimeError: … unavailable on MUSA …` | — | PASS（按设计不可用） |

结论：**不存在"闭包内写被丢弃"的写法**。10 组里宿主/H2D 型写法（`copy_`、切片、标量、`fill_`、`index_copy_`）、
非连续视图、两种张量来源、生命周期重建、`no_grad`、op 工厂封装，全部落盘。

## 2. T13Y 场景：真正的差异（逐因素隔离）

`probe/t13y_gather5.py` 原文逐因素重跑（`probe/t14a_t13y_factors.py`）：

| 因素 | 观测 |
|---|---|
| A 原探针逐字复制，`VISIBLE=1`（`set_device(0)` 指向唯一可见卡） | 闭包内 `4242`，**调用方也读到 4242** |
| A 原探针逐字复制，`VISIBLE=2` | 同上：**4242 落盘** |
| B1 缓冲在卡 A、闭包在 `set_device(卡B)` 下执行 | **4242 落盘**（跨卡"当前设备"不影响张量所属卡的写） |
| B2 同卡对照 | 4242 落盘 |
| C 原探针里的 `ops.gather_input_ids_zos_tl(...)` 一行（冷进程） | **抛 `KernelUnavailableError`**（`musa/spec_ops.py:391` 即如此定义），张量不会被写 |

真正的差异（3 行）：

1. **闭包写本身成立**：T13Y §4.1 引用的 `t13y_gather5.py` 原文在卡 1 与卡 2 上都读到 `4242`，
   "闭包内写设备张量丢失"的结论无法复现；同一写法（op 工厂闭包 + `copy_`）见 §1 第 11 行，同样 PASS。
2. **运行环境不同**：该探针硬编码 `torch.musa.set_device(0)`；T13Y 记录时的卡 0 状态（占用/泄漏）不可回溯，
   但本轮把"卡不匹配"作为独立因素（B1）单独隔离后写仍落盘 ⇒ 该因素不是原因。原探针的两条 `ops.` 分支
   在本构建上一律抛异常（C），其输出从未被执行到，不能作为"闭包写丢失"的证据。
3. **改道的真正原因不是闭包写**：`gather_input_ids_zos_tl` 在 MUSA 上**从未有设备实现**（`spec_ops.py:391`
   直接 `raise`），改到 `gather_input_ids_zos_host` 是"补实现"，不是"绕过闭包写丢失"。

## 3. 建议的统一写法

安全（全部验证）：调用方分配输出 → `*_tl` 工厂返回闭包 → 闭包内对传进来的张量做
`copy_` / 切片赋值 / `index_copy_` / `fill_`，函数返回 `None`；不读回、不依赖返回值的分配。

- 优先 `out.copy_(src.reshape(-1).contiguous())` 或 `out.index_copy_`；非连续目标先用 `spec_ops._write`
  的"扁平化 + 连续源"形式（本构建对非连续 `copy_` 有既定限制，见 `AGENTS.md` §2.15）。
- 需要在闭包内新建张量的，返回新张量而非写调用方缓冲——两种来源都成立（7a/7b），但混用会让调用方的
  `del`/复用行为不可预期。
- 文档层面：`docs/musa/T13Y_SPEC_OPS.md` §4.1 的"工厂闭包写不可信"应改为"该探针的两条 `ops.` 分支抛异常、
  未被观测"，`gather_input_ids_zos` 的改道理由改为"缺实现"，并把 §4 的"下一步"（accept/is_final 改宿主逐行）
  从"因为闭包写不可信"降级为"因为 bool 张量塌缩（缺陷 4）"。

## 4. 需要按该写法统一的位置（grep 清单）

MUSA 后端 `*_tl` 工厂（工厂 → 闭包形态）共 **37 个**，接口调用点 **46 个**；其中 `gather_input_ids_zos_tl`
是唯一"工厂存在但闭包 `raise`"的槽位（1 处），本构建本就不需要改。

```
# 列出全部工厂定义与接口 call site（37 + 46 = 83 行）
grep -rnE "^def [a-z0-9_]+_tl\(|ops\.[a-z0-9_]+_tl\(" \
  deepinfer/model_executor/layers/tilelang_ops/musa/*.py \
  deepinfer/model_executor/layers/tilelang_ops/*.py
```

按模块：`core_ops.py` 10、`spec_ops.py` 13、`dflash_ops.py` 4、`kv_ops.py` 3、`metadata_ops.py` 3、
`sampler_ops.py` 3、`fused_sample_ops.py` 1。另：`musa/gather_patch.py` 的符号替换（`iface.gather_input_ids_zos = _entry`）
是仓库里**唯一**的接口替换点，按上述结论应保留（它补的是缺失实现）。

## 5. 覆盖与未覆盖

- 已覆盖：§1 的 16 行、§2 的 A/B/C 五组。
- 未覆盖：8 卡门禁（本轮按要求不跑）；卡 0（被占）；T13Y 当时进程的真实设备状态（不可回溯）；
  捕获期（CUDA graph 捕获内的闭包写）。
