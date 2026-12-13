# T13S：`tilelang_ops/musa/fused_sample_ops.py`（MUSA `fused_sample_tl`）

**结论：门禁未通过。** 新断点已越过 T13R 的 `fused_sample_tl` 未实现，但停在
`base.py:250` 的显存预算（`kv_cache_size=-17.31 GiB` → `No available memory for the cache blocks`），
距出文本还差一层。按派单口径：报告断点名字与栈顶，不顺手扩展。

## 1. 交付物

| 文件 | 说明 |
|---|---|
| `deepinfer/model_executor/layers/tilelang_ops/musa/fused_sample_ops.py`（165 行） | 工厂 `fused_sample_tl(vocab_size, do_sample, do_reject_sampling)`，返回与 CUDA 同签名的闭包，17 个实参顺序一致，全部输出原地写回、返回 `None` |
| `deepinfer/model_executor/layers/tilelang_ops/musa/stubs.py` | `_STUB_NAMES` 删除 `fused_sample_tl`（否则 `ops.py` 符号冲突断言挡住导入） |
| `tests/musa/test_fused_sample_musa.py`（271 行） | 7 个用例：与纯 numpy 参考对拍（`plain / top_k / top_p / both / ties`）+ 种子复现与分布 + 贪心与 reject |
| `tests/musa/test_tilelang_ops_musa.py:135-139` | `test_unavailable_stubs` 原先把 `fused_sample_tl` 当 stub 断言，改为仍 stubbed 的 `gather_input_ids_zos_tl` / `store_mtp_info_tl`（与 T13 的 `norm_tl` 同样的先例） |

## 2. 语义依据（逐条对源码，不凭记忆）

| 项 | 出处 | 实现 |
|---|---|---|
| RNG | `tilelang/cuda/language/random.py` → `curand_init(seed, seq, 0, &state)`；`src/cuda/codegen/codegen_cuda.cc:5010-5035` 输出 `curand(&state)` | cuRAND **Philox4_32_10**：`ctr=(0,0,seq_lo,seq_hi)`、`key=(0,0)`、`STATE=offset&3`；`seq = pos*3 + {0 采样, 1 residual, 2 verify}` |
| 温度 | `cuda/fused_sample.py:180` `1.0/temperatures[row]` | fp32 取倒数；调用方已 `clamp` 到 `SAMPLING_EPS`（`sampling_params.py:76`）；`T<=0` 走 `argmax` |
| 过滤 | `cuda/fused_sample.py:223-260`（`ps = floor(p*2**31)+1`，`ks = vocab+1` 当 `top_k<0` 或 `>=vocab`）；`:347-365`（严格 `lf[j] <= threshold` 置 `-inf`，`==threshold and j > cut` 置 `-inf`） | 阈值 = 降序第 `cut-1` 名概率；严格 `>` 保留，等于阈值者按 token 升序补足 `ks` |
| `logprobs` | `:441-449` | 保留集内重归一化，保留集外 `-inf` |
| 采样 | `random_sampling.py:…_ref` | 均匀数 `u32 → (u32+1)·2⁻³²`；按行 CDF 反演 |
| reject | `cuda/fused_sample.py:369-400`、`:497-525` | verify 且 draft id 被保留：`u < exp(min(lp_t-lp_d,0))` 才接受；`-1` 或被过滤的 draft id 一律拒绝，再从 `max(q-αp,0)` 残差重采；`accept_probs = max(1-Σresidual, 0)`，fresh 行 1 |

**偏差说明（已实测确认不影响 P4 可见 token）**：CUDA 的 verify 与 fresh 采样共用同一 stream 位置
（`rng_init` 插在两者之间，共用 `state`），本实现让 verify 行先取 verify 随机数再取采样随机数。
verify 行的采样结果随后被 draft id 或残差重采覆盖（`candidate_token_ids[row]` 先写 accepted、
再在 reject 分支重写），所以只有 fresh 行（`is_verify=False`，不调用 verify 随机数）的 token 受影响；
P4 profile 前向是 fresh 采样。

## 3. 本构建（torch_musa 2.9.1 / musa 5.2）实测缺陷 → 走 §2.15 主机兜底

| 现象 | 最小复现 | 处置 |
|---|---|---|
| fp64 运算在 μDNN 上被拒 | `Softmax::Run … got: DOUBLE`；`Cum::Run Unsupported dtype for Cum input: DOUBLE`；`UnaryCall MUDNN failed in: Run Floor` | `_filter` / `_logprobs` / 采样 CDF 改为宿主机 numpy fp64 |
| 设备上整条 logprob 流水线出错误值 | 同一行 `4.2786488 - 4.2786488` 得到 `0.0`（单 token），整条链路得到 `1e30` / `+4.16`；单独各算子×3 次均正确 | 同上 |
| deepinfer 导入钩子吞 `torch.*` 的关键字参数 | 样本：`torch.logsumexp(..., dim=-1)` 丢失 `dim`（已改用 `F.log_softmax`） | 实现内避免 `torch.logsumexp` |

这些都在 `docs/musa/SLOW_OPS_BACKLOG.md` 登记为 `to-be-GPU-ized`（本文件 §6 给出条目正文）。

## 4. 测试

容器内 `tests/musa`：

- 基线 119 passed / 1 xfailed / 1 failed（`test_ep_dispatch_world8` 既有 8-rank 偶发挂死）。
- 本轮 `pytest tests/musa --ignore tests/musa/test_ep_dispatch_world8.py`：**126 passed**（原 119 + 新 7），
  `test_tilelang_ops_musa.py` 14 passed。
- A/B 有效性：把 `_filter` 换成"全保留"的突变版本，同一用例集 **4 failed**；恢复后 7 passed。

耗时口径（容器 `deepinfer-musa`，T13S 实测）：

| 用例 | 规模 | 耗时 |
|---|---|---|
| 7 个用例全套 | 48×64 | 8.6 s |
| 设备冒烟 `build/t13s_smoke_dev.py` | 4 行 × 129280，4 组 (`top_p`,`top_k`,`T`) × (`force_topk` 0/128)，含 D2H/H2D | 每组 <1 s（整脚本 <20 s，含 12 s 导入） |

## 5. 门禁（`P4_LOG_PREFIX=t13s bash scripts/gates/p4.sh --run`）

驱动在容器内后台执行，日志 `notes/t13s_p4_driver.log`；每次 8 rank 同进退，约 162–168 s。

| 次 | 新断点 | 证据 |
|---|---|---|
| 1 | 本实现自带的"非法 logits"守卫（`bad` 行 → `RuntimeError`），非真实断点 | `fused_sample_ops.py:163 raise RuntimeError(f"fused_sample: invalid logits …rows [0]")`；模型 logits 首行在 `greedy` 判定下 `max_v` 为 `-inf` 时被误判。守卫已删除（CUDA 只 `device_assert`，`-inf` 行本就非法输入） |
| 2 | `torch.floor` 在 fp64 上触发 `UnaryCall MUDNN failed in: Run Floor`（`_filter:71`） | 改为主机 numpy |
| 3 | **`ValueError: No available memory for the cache blocks`**（`base.py:245`） | 栈：`llm_engine.py:244 __init__ → :437 _init_cache → :1025 _run_workers → base.py:302 run_workers → :225 profile_num_available_blocks`；`base.py:250` 行：`total=79.91 GiB, initial_memory_usage=77.24, peak_torch=60.25, non_torch=28.97, kv_cache_size=-17.31 GiB, gpu_memory_utilization=0.90`；`llm_engine.py:439 # GPU blocks: 0` |

第 3 次的关键事实：`peak_torch_memory=60.25 GiB` 与 T13R 基线（`cache_engine.py:929` 记录
`GPU Allocated 48.268/59.007 GiB`、`Occupied 77.244/79.912 GiB`）一致，即**本实现没有把 torch 峰值推高**
（主机侧 numpy 计算不占显存）。负值来自 `non_torch_memory=28.97 GiB` 的口径，属预算核算问题；
profile 期间 `engram_buffer._exchange_table` 的 `all_gather` 在 120 s faulthandler 前未返回，
说明当轮 8 rank 同步也偏慢（并发写主机内存、`CPU Memory 360 GiB`），这是既有 EP8 侧问题。
按纪律此处**不扩展**（不改 `gpu_memory_utilization`、不动 engram 同步）。

`OUTPUT=`：无（`rank 0 emitted no GEN OK line`），`first_token_latency` / `decode_ms_per_token` 不可得。

## 6. 待办

1. **P4 续（T13T）**：显存预算。两个候选口径需先用 `scripts/probes/` 量：
   (a) `gpu_memory_utilization` 调低是否只缩小临时 kvcache 的探测规模；
   (b) `non_torch_memory` 28.97 GiB 是否含主机表/engram 的重复计入。
   判据：`kv_cache_size > 0` 且 `# GPU blocks ≥ 1`，8 rank 同进退，再跑第 4 次门禁。
2. **GPU 化**（P7 前）：`_filter`、`_logprobs`、`_sample_host` 三段的主机 numpy 计算。
   前置条件是修掉 §3 三个构建缺陷（μDNN fp64、设备 `where` 结果上的错误值），否则退回 LUT/整型路径。
   当前规模下主机三段合计 <1 s/次调用（4×129280），P4 可接受，P7 必须重写。
3. 性能：本轮"正确性优先，性能不管"，未做任何带宽/耗时优化。
