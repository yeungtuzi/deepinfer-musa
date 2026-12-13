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
