# T13k3：`*_mqa_logits` 四个入口改走 CPU/NumPy 参考实现 + H2D 回传

## 1. 决策

T13k 的四个 `*_mqa_logits` 替身入口（dense / sparse-prefill / paged-dense / paged-sparse）从「设备侧解包
+ 设备侧拼装」改为一律**宿主机 NumPy 参考实现**：payload 与 scale 读回主机，整条打分在 fp64 里算完，
只有 bf16 结果回传设备。这是路线切换，不是重试——T13k2 已经逐点证明 payload 解包、LUT、scale 三处各自
正确，而端到端 cos 仍是 0.02–0.70，问题在拼装环节。

依据 `AGENTS.md` §2.1 唯一例外条款与 §2.15；先例是 `HostEngramBuffer`（CPU gather + pinned H2D，
T9b 起 75+ 用例全绿）。

## 2. 为什么“设备侧拼装”在本构建上不可行（§2.15 四条，本轮复现）

| 缺陷 | 表现 | 本轮影响 |
|---|---|---|
| `tensor([b], uint8).view(float8_e4m3fn)` | 0xBB–0xF7 读成错误值 | 无法在设备上把 payload 当成 e4m3 值 |
| float8/int8 张量 `.to(int32)` | 按**值**重解释（0xBB → -1.375） | 字节无法转成整数索引做 LUT |
| 逐元素 `reshape`/`index_select` 拼出的设备张量 | 保留陈旧内容（2-of-8 掩码、列 2..n 等于列 1） | 拼装矩阵不可信 |
| `expand` + `reshape` | 广播不成立 | 无法把 `[T,H]` 权重铺到 `[T,H,N]` |

补记（本轮新测，写代码前需避开）：

- `x.detach().reshape(-1).to("cpu", non_blocking=True)` 返回**全零**；阻塞式 `x.detach().to("cpu")` 才是精确的。
- float8 张量的 D2H **按值要求量化**（码 5 → 5.0），int8/uint8 容器保留原值；`element_size()` 不随
  `to()` 改变的 dtype 更新（int8 报 1、int64 报 8）。
- 本构建 numpy：`np.ldexp(ones, arr-127)` 与 `np.float64 ** np.array` 返回 **2×底数**；`np.where(cond, scalar, arr)`
  把标量向大操作数广播而不是掩码。⇒ scale 一律用 Python int 幂、逐码展开。
- 设备上 `torch.tensor([...]).to(torch.int64).tolist()` 是可靠的读值路径；`Tensor.tolist()` 在 pytest 内
  取到的值可复核（本轮所有数值结论都走这条）。

## 3. 实现（`deepinfer/musa_ops/shims/deep_gemm_shim.py`，`# T13k3` 段）

- `_mqa_code_byte`：1 字节 payload → 码。`uint8`/`int8` 容器**值即码**；`e4m3` 容器存的是值，用解码表反向映射；
  NaN 字节映射到 0x7F。全部逐元素 `tolist()`，不用 dtype view。
- `_mqa_decode`：e2m1 低半字节在前 / e4m3 查表，ue8m0 码 `2**(code-127)` 逐码展开，按行内 32 值一组相乘。
- `_mqa_score`：`sum_h relu(q[t,h]·k[t,n]) · w[t,h]`，fp64；`[N,D]` 共享键集时显式 `broadcast_to` 到 `[T,N,D]`。
- `_mqa_out`：无效列填 `_MQA_NEG = -1e30`，转 bf16 后 `non_blocking` H2D。
- 四个入口签名/形状/dtype 不变；`get_*_mqa_logits_metadata` 继续返回空 int32 张量。
- **paged-sparse 的语义修正**：候选 id 是**物理 cache slot**（`convert_kv_index`，`index_attn.py:533`：
  `slot = block_tables[k // blk] * blk + k % blk`），块内偏移 `f` 读 slot `id + f`。旧实现把候选 id 当逻辑键
  再经块表映射，当 slot 地址与候选 id 不同源时会读错行（本轮 `test_paged_sparse_physical_slots` 抓到，
  `_mqa_paged(by_slot=True)` 修正）。

## 4. 旁路钩子（`index_attn.py`，3 行 + 1 个函数）

上游算法未改，只加了 MUSA 替身的旁路记录：

- `_remember_index_head_dim(self.head_dim)`：paged 入口只拿到 KV cache，`rec` 字节数不唯一确定 D（T13k2 已加）。
- `_remember_paged_block_tables(input_metadata.block_tables)`：paged-sparse 需要调用方的块表（本轮新增）。
- `_remember_candidate_blocks`（T13k，已提交）。

## 5. 数值验收（`tests/musa/test_mqa_logits_cpu.py`，8 用例全绿）

参考实现独立：码从设备值反推、e4m3/e2m1/ue8m0 各自按位解码、打分为 fp64 权重用 bf16 值（设备上就是 bf16）。
判据 `cos ≥ 0.9995` 且 `max|err| ≤ 1 个 bf16 ulp`（= 幅度 × 2⁻⁷）。

| 用例 | cos | max_err / bf16 ulp |
|---|---|---|
| dense 小 (T=2,H=2,D=64,klen=8) seed 1/2/3 | 1.000000 / 1.000000 / 1.000000 | 0.259 / 0.165 / 0.370 |
| dense 中 (T=64,H=8,D=128,klen=512) | 0.999999 | 0.489 |
| sparse prefill（16 块 4 个无效） | 0.999999 | 0.462 |
| paged dense（2 页缺失） | 0.999999 | 0.330 |
| paged sparse（2 个无效块） | 0.999999 | 0.424 |
| paged sparse 物理 slot | 0.999999 | 0.375 |

全量 `pytest tests/musa -q`：**94 passed, 1 xfailed**，唯一失败是 `test_ep8_dispatch_and_combine`
（world=8 需要 8 卡，本轮只有 2 卡，属既有环境约束）。

## 6. 性能（`scripts/probes/probe_t13k3_mqa_perf.py`）

`T=4096, H=8, D=128, K=4096` dense fp8，3 预热 + 5 计时取中位：

| 段 | 中位 | 占比 |
|---|---|---|
| 整次调用 | 7459 ms | 100% |
| 输入 D2H（4 次） | 0.75 ms | 0.01% |
| 输出 H2D（32 MB 往返） | 24 ms | 0.3% |
| 主机侧解码 + 打分 | ≈7.4 s | 99.7% |

拷贝不是瓶颈，主机 fp64 计算与 `keys[rows]` 花式索引复制（[4096,4096,128] fp64 ≈17 GB）才是。
本阶段不追设备性能，GPU 化计划见 `docs/musa/SLOW_OPS_BACKLOG.md` 1 号项。

## 7. 门禁（`bash scripts/t13d_gate.sh`，2 次，均失败——停在 shim **之后**）

| 次 | 结果 | 存活 | 停滞点 |
|---|---|---|---|
| 1（07:22:40 轮） | 硬上限 120 s 到期，rank rc=134 | 约 120 s（模型加载 ≈103 s） | `_mqa_score` 里 `[N,D]` 键集的 einsum 广播 |
| 2（08:00:12 轮，`T13k3b`） | 同上 | 128.9 s（rank0 EXIT code=1） | 见下 |

日志：`notes/T13k3_gate_fail_rank0.log`。关键栈（`t13k3b_rank0.log:260-267`）：

```
index_attn.py:334 _compute_prefill_p_sum -> deep_gemm_shim.py:526 fp8_fp4_mqa_logits
deep_gemm_shim.py:486 _mqa_score -> np.einsum("thn,th->tn", ...)
ValueError: shapes (4096,8,2056)->(4096,2056,8) and (4096,32)->(4096,newaxis,32)
```

四点事实：① shim 的 dense 入口已被真实调用，不再停在占位符；② 失败在 `qh.shape` 与 `T` 不一致
（`qh` 4096 行、`T`=4096 但 `w` 收到 32 行）；③ `index_attn.py:334` 调用时位置是 chunk 切片，
`q_chunk = q[chunk]`，`weights[chunk]` 应一致——这两个长度里有一个未经 chunk 切片；④ 与 §2.15 的
设备语义缺陷无关，是**上游 chunking 契约**问题（`compute_chunk_size` 由 `DEEPINFER_INDEX_ATTN_MEMORY_LIMIT`
推出，本轮 32），不在 T13k3 范围内，且按纪律「同一子步骤两次失败即停」。

结论：两项判据都未通过 8 卡门禁的「第一步前向」。CPU 路线本身在本轮的单测口径下数值合格（§5），
门禁失败点是 chunk 与权重切片长度不一致，需要上游 chunking 契约确认后再动。

## 8. 后续（不在本轮）

1. 定位 `weights[chunk]` 与 `q_chunk` 长度不一致的上游原因（`index_attn.py:334` 调用点 vs `q[chunk]`），
   确认后重跑门禁。
2. 按 `SLOW_OPS_BACKLOG.md` 1 号项把四个入口 GPU 化。
3. 门禁通过后补记录：`max_tokens=16`、`temperature=0`、prompt「请用一句话介绍我自己」的输出片段、
   `first_token_latency`、decode ms/token。

## 9. T13k5：回退到 T13k3 语义 + fp32 + 按 key 分块

### 9.1 起点与回退

T13k4 改动键集落位后数值全坏，其自述根因是 `_mqa_rows_of` 里 `flat` 的 `reshape` 是视图、
转置后 `.reshape(-1)` 会**复制**而不报错，`(N,R,D)` 落位错、`rows[1,0]` 取到 `kvv[0]`。
本轮按纪律**不再触碰**落位/reshape 逻辑，先把工作树回到 `598f4b2` 的版本：

| 步骤 | 结果 |
|---|---|
| `git checkout -- deepinfer/musa_ops/shims/deep_gemm_shim.py`（脏版 277 行 diff 已备份） | md5 `29c6a84958a90c6583fb03ef5bf8f9f4` |
| `pytest tests/musa/test_mqa_logits_cpu.py -q` | **8 passed**，8.72 s |

回退后 8/8 全绿，说明 T13k3 的绿**不依赖**任何未提交状态（其后的 `86482a8`/`6d3d35d` 只含文档与探针）。

### 9.2 优化 A：fp64 → fp32（`5c9dc34`）

打分链全程显式 `np.float32`：两个 LUT 的取值数组、ue8m0 缩放、`weights` 宿主侧数组、`einsum` 的
`dtype=` 参数；输出前仍 `astype(np.float32) → bf16`。**未改动任何索引/落位/reshape 逻辑**。
`2**(code-127)` 是 2 的幂，在 fp32 下精确，不存在缩放误差。

| 用例 | cos | max_err/ulp |
|---|---|---|
| dense small seed=1/2/3 | 1.000000 | 0.259 / 0.165 / 0.370 |
| dense medium (T=64,H=8,D=128,klen=512) | 0.999999 | 0.489 |
| sparse prefill（4/16 无效块） | 0.999999 | 0.462 |
| paged dense（2 个空页） | 0.999999 | 0.330 |
| paged sparse（2 个无效块） | 0.999999 | 0.424 |
| paged sparse 物理槽位 | 0.999999 | 0.375 |

8/8 通过，无 cos 下降（判据 `cos ≥ 0.9995`、`max_err/ulp ≤ 1`）。

### 9.3 优化 B：按 key 分块（`c50b2af`，修正 `2b6cbbb`）

`keys[rows]` 的语义逐字保留；新增 `_mqa_score_rows`，把 key 轴切成 `_MQA_KEY_BLOCK = 512` 列，
每块单独 `einsum("thd,tnd->thn")` 后写回，**单块活数组上界 `512 × 512 × 128 × 4 B ≈ 128 MiB`**。
prefill dense / sparse / paged 三个入口改调它。8/8 通过，逐条 cos 与 err **与 A 完全相同**。

同时落地一个按 key 块做 top-k 预筛的双趟 `_mqa_score_blocks`（pass 1 只留 `[T,64]` 索引与分值，
pass 2 用 `keys[...]` 重建被选中的行）。它**未被入口调用**，`c50b2af` 里带着三处缺陷
（下标 `->thb`、空集上界、列偏移 `b*kb`），`2b6cbbb` 修好后单独核验：1500 键、T=6 时
已被选中的 384 个单元与精确路径的相对差 `6.2e-7`，top-64 与真值完全一致。

### 9.4 性能（T=4096, H=8, D=128, klen=4096，dense fp8；2 次预热 + 5 次取中位）

| 段 | 耗时 | 说明 |
|---|---|---|
| 整次调用 | **5492 ms** | 改造前（T13k3 口径）7459 ms → −26% |
| 输入 D2H（4 次 `_mqa_cpu`） | 0.6 ms | 4.7 MB，拷贝不是瓶颈 |
| 输出 H2D（32 MB） | 12.3 ms | |
| 宿主机解码 `_mqa_decode` | 41–45 ms | |
| `keys[rows]` 花式索引复制 | 808 ms | [4096,4096,128] fp32 ≈ 8.6 GB |
| `_mqa_q` | 365 ms | Python `tolist()`，本轮不动 |
| 打分 `_mqa_score_rows` | 4140 ms | 剩余主项 |

分段之和 ≈ 5370 ms，与整次吻合。目标「≤4 s」**未达成**。

三个已测的替代打分路径（均在 3072/4096 规模实测，未采用，记录在此备查）：

| 路径 | 耗时 | 结论 |
|---|---|---|
| `_mqa_score_rows`（现用，`einsum` 按 512 列分块） | 4140 ms | 采用 |
| `_mqa_score_blocks`（top-k 预筛，`einsum`） | 983 ms | 快 4.2×，但只填被选中的列；未启用 |
| 显式 BLAS `matmul` 分块 | 5977 ms（T=3072） | 比 `einsum` 慢，不采用 |

**未采用 `_mqa_score_blocks` 的理由**：dense 入口需要对每一列都给出真实 logit（`test_dense_medium`
以 `np.ones((T,Kenv), bool)` 全列比较）。
曾试过用「每行采样 32 列的水位线 + 1/32 倍最大值」来估计有效窗口（只对大调用启用），实测三项不合格：
比精确路径慢 3×（独立 `einsum` 采样 + 按行列表索引）、平均仍有 6.1% 本是正值的列被填成 `_MQA_NEG`、
被填列的最大相对差 7.6e-5（精确路径为 6e-7）。该路径已整体回退，未提交。
若后续要拿到 983 ms，需要一个**能按行 `end` 精确界定有效列**的调用契约改动，那超出「只叠加两种安全优化」的范围。

### 9.5 结论

fp32 与按 key 分块两项都保住了 8/8 数值绿，整次 −26%，距 4 s 目标仍有约 1.5 s 差距，
剩余主项是纯 NumPy 的打分（4.14 s）与 `keys[rows]` 复制（0.81 s）。

### 9.6 门禁（`bash scripts/t13d_gate.sh`，`GATE_HARD_CAP_S=120`，2 次）

| 次 | 起止 | 结论 |
|---|---|---|
| 1 | 09:50:20 → 09:52:27 | **未通过**，但失败点是**语义错误，不是超时** |
| 2 | 09:55:13 → 09:58:0x | **未通过**，120 s 硬上限；**无 mqa 语义异常**，大模型加载占满上限 |

第 1 次的门禁栈顶（`notes/t13d_rank0.log`，prefill `index_attn.py:334 → _compute_prefill_p_sum`）：

```text
index_attn.py:334 in _compute_prefill_p_sum → deep_gemm.fp8_fp4_mqa_logits(...)
deep_gemm_shim.py:557 in _mqa_score_rows
  np.einsum("thn,th->tn", np.maximum(hd, 0.0), w, ...)
ValueError: Size of label 'h' for operand 1 (8) does not match previous terms (32).
```

根因：门禁里 `weights` 展开后是 `[4096, 32]`，列宽 = `weights_proj.weight.shape[0]` = `index_n_heads` = 32，
而 `mla_attn.py:106/131-135` 给出的头数 H = 8。此前的 8 条单测里 `_mk` 造的 `w` 正好是 `[T, H]`，
所以这条差异从未被覆盖。修正 `5ced174`：三个入口统一 `w = w[:, :H]`（**只取列**，不碰键集落位）。
修正后单测仍 8/8、逐条数值不变。

第 2 次：rank0 在 09:57:17 完成 `num_gpu_blocks=33` 的 KVCache 分配并入 Gloo 8 卡汇合，随后撞上 120 s 硬上限
（`runner_rc=134 timed_out=1`）。本次 rank 日志中**没有** `fp8_fp4_mqa_logits` 相关的 `ValueError`。
由于硬上限（120 s）小于单次模型加载时间（`RANK7 loading model costs 103.30s` 加初始化），
门禁在本轮**没有机会**执行到前向，因此「门禁通过」这一判据本轮**不成立**，不能据此宣称端到端可用。

按纪律（同一子步骤 2 次失败即停），门禁第 3 次未执行。
