# HANDOFF — MUSA Prefill CUDA Graph (R15)，2026-12-18

分支 `musa-port`，仓库 `/root/lvllm/repos/deepinfer-musa`（host，单一真相；worker `ssh musa` 容器
`deepinfer-musa`，路径 `/h/deepinfer-musa`）。已推送提交：`6adc620`（prefill 图本体）、`72bc380`
（chunk 切分 + `P7_PREFILL_LENS`）。本文件随最后一笔文档提交一起提交。

---

## 1. 现在是什么状态（TL;DR）

- prefill CUDA graph **能用**，开关 `DEEPINFER_PREFILL_CUDA_GRAPH=1`（默认关），桶由
  `DEEPINFER_PREFILL_CUDA_GRAPH_BUCKETS` 指定（默认 `1024,4096,8192`）。
- **本轮结论：选固定 8K —— `DEEPINFER_PREFILL_CUDA_GRAPH_BUCKETS=1024,8192`。** 数据见 §3。
- 唯一已知缺陷：`mp31` 的 `gate_topk_post` kernel 在图回放时 IMA；已在 prefill capture 期间限定回退到
  torch gate（`DEEPINFER_MUSA_PPF_FALLBACK_GATE`，见 §4），
  decode 图/普通 eager 步不受影响。根因未查明。
- 长 prompt 切分已实现但默认关（`DEEPINFER_PREFILL_GRAPH_CHUNK=1` 才开），实测不划算，见 §3/§5。
- 运行配置必须带 `DEEPINFER_MUSA_TL_GROUPED=1 DEEPINFER_MUSA_TL_GROUPED_MAX=262144`，否则 4096/8192 桶
  的 grouped gemm 落到 general 路径，capture 期出现 `tolist()` host sync 报错。

## 2. 怎么跑（4 卡 0–3，单次约 4–5 分钟）

```bash
# 1) 同步文件（host → worker → 容器，务必两侧 md5）
scp -q <file> musa:/home/mccuseradmin/ \
  && ssh musa 'docker cp /home/mccuseradmin/<f> deepinfer-musa:/h/deepinfer-musa/<path>/' \
  && ssh musa 'docker exec deepinfer-musa md5sum /h/deepinfer-musa/<path>/<f>'
# 2) 后台跑（bench 约 160 s；init 约 110–125 s）
ssh musa 'docker exec -d deepinfer-musa bash -c "cd /h/deepinfer-musa && \
  source scripts/env_musa.sh >/dev/null 2>&1 && PYTHONFAULTHANDLER=1 \
  DEEPINFER_MUSA_TL_GROUPED=1 DEEPINFER_MUSA_TL_GROUPED_MAX=262144 \
  DEEPINFER_PREFILL_CUDA_GRAPH=1 DEEPINFER_PREFILL_CUDA_GRAPH_BUCKETS=1024,8192 \
  DEEPINFER_HF_MODEL_DIR=/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017-e192 \
  P7_ROUND_TAG=<tag> DEEPINFER_ENFORCE_EAGER=0 T13_LOG_PREFIX=<tag> \
  MUSA_VISIBLE_DEVICES=0,1,2,3 .venv/bin/python scripts/bench_p7.py \
  > notes/<tag>_stdout.log 2>&1; echo <TAG>DONE > notes/<tag>_done.flag"'
# 3) 看结果
ssh musa 'docker exec deepinfer-musa bash -c "grep -aE \"\[P7\] (PREFILL|BS1|BS4|GREEDY64|GOLDEN)|EXIT code\" \
  /h/deepinfer-musa/notes/<tag>_rank0.log | cut -c1-130"'
```

模型 `/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017-e192`（裁剪版 n_routed 192，EP=4），只用 GPU 0–3。

**每次跑之前务必确认上一次进程已退干净**（残留 rank 会让下次 init 卡死或 `invalid device ordinal`）：
```bash
ssh musa 'docker exec deepinfer-musa bash -c "ps -eo pid,cmd | grep -E \"bench_p7|spawn_main\" | grep -v grep"'
```
按 PID 精确 `kill`（容器内 PID，**不要** `pkill -f`，不要用宿主 PID），之后
`ssh musa 'mthreads-gmi | grep -E "^[0-3] "'` 必须显示 `0MiB`。

常用 bench 旋钮：`P7_PREFILL_LENS=1024,4096,4500,8192`（覆写预填长度，可重复写两次取第二次当 warm 值）、
`P7_PREFILL_OPS=1`（step profiler 前 24 算子）、`P7_STEP_COUNT=1`（每步 `seqlen_q` 列表）、
`DEEPINFER_MUSA_PFG_DEBUG=1`（打印 `[PFG] miss …` 原因）。

> 新长度第一次测会带 TileLang/Triton JIT 编译（T=4500 首次实测 40.6 s，稳态 2.06 s）——同一长度写两遍，
> 只信第二遍。13000 单步会 OOM（申请 814 MiB、剩 361 MiB），目前只有 1024/4096/4500/8192 的稳定数据。

## 3. 测量（同一会话、同一 checkpoint、4× S5000）

### 3.1 图开 vs 图关（`scripts/bench_p7.py`，每格两次测量取后一次）

| 长度 | 图关（eager） | 图开（三桶 1024/4096/8192） |
|---|---:|---:|
| 1024 | 805 ms | **480 ms**（1.68×） |
| 4096 | 1900 ms | **1563 ms**（1.21×） |
| 4500 | 2055 ms | 2065 ms（miss，eager） |
| 8192 | 3247 ms | **2999 ms**（1.08×） |

decode 侧不变：BS1 60–61 ms/tok、BS1 wall16 ≈ 1092–1113 ms、GREEDY64 ≈ 3960–4005 ms；
GOLDEN CHECK 与基线一致（`greedy64_prefix_match=0`、`p8_first_tok_match=2`，裁剪模型本来就不对齐）。

### 3.2 固定 4K vs 固定 8K vs 三桶（本轮 pfg115–121）

| buckets | 1024 | 4096 | 4500 | 8192 | 显存 | capture 耗时 |
|---|---:|---:|---:|---:|---:|---:|
| eager（图关） | 805 | 1900 | 2055 | 3247 | — | — |
| `1024,4096` +chunk | 477–481 | **1558** | 2132–2181 | 3845–3878 | 73.69 GiB | 9.2 s |
| `1024,8192` +chunk | 474–477 | 1906–1948 | 2074–2128 | **3000** | 78.13 GiB | 13.6 s |
| `1024,4096,8192` | 479–484 | 1563–1566 | 2065–2140 | 2999–3005 | 78.71 GiB | 19.2 s |

**选择：`1024,8192`（固定 8K）。** 理由：8K 是耗时大头，8K 配置比 4K 配置快 22%（3000 vs 3845 ms），
4500 打平（2074 vs 2132）；代价是 4K 提示慢 ~350 ms（1906 vs 1558）。4K 配置的 8K 反而*慢于 eager*
（3845 > 3247，因为第二个 4096 chunk 带 context 只能走 eager）。三桶整体最快但只省/多花 0.6 GiB，
按“固定单形状”的诉求取 8K 即可。

**必须保留 1024 桶**：单独 capture 4096（pfg115）或 8192（pfg116）会在 capture 期 EP `reduce_scatter`
卡死（MCCL “unhandled musa error” + “capturing stream has unjoined work”，~330 s）；桶表里先有 1024
就正常。而 1024 本身也是最赚的一档（805→477 ms）。

### 3.3 切分（默认关）

- `DEEPINFER_PREFILL_GRAPH_CHUNK=1` 时，`LLMEngine._prefill_graph_chunk_checkpoints` 按**最大桶**切
  prompt（4500→4096+404 / 8192→8192 / 13000→8192+4808），首段 hit 图、尾段 eager。
- 实测：4500 切分 2132–2181 ms vs eager 2055–2110 ms（**慢 ~5%**）；4096 配置下 8192 切分 3845 ms vs
  eager 3247 ms（慢 ~18%）。原因：带 context 的尾段（404 token / seqlen_k=4500）实测要 ~600 ms，抵消了
  首段省下的 ~330 ms。⇒ 没有“带 context 的 tail 图”之前，切分不划算，默认关。
- 踩过的坑：早先按“所有桶贪心”切，`1024,8192` 会把 4096 提示切成 4×1024（pfg119 假象：
  4096→2905 ms、4500→3419 ms）。已改为只按最大桶切（当前工作树里那笔改动）。

## 4. 实现要点（改过哪些文件）

- `deepinfer/worker/cuda_graph_runner.py`：`PrefillCudaGraphRunner`（每桶一图、placeholder seq、graph pool、
  graph stream、`replay()` 先 copy metadata 再 replay）；只给 prefill 图，不注册 graph_timer；capture 期
  设 `DEEPINFER_MUSA_PPF_FALLBACK_GATE=1` 让 gate 走 torch 回退；`DEEPINFER_MUSA_PFG_PROBE=1` 可在 capture
  后立即 replay 一次自检，`DEEPINFER_MUSA_PFG_DUMP=1` 导 `.dot`。
- `deepinfer/musa_ops/capture_cache.py`（新）：`HostValueReplay` 记录 warmup 期的 host 读取值
  （compress 的 `cu_seqlens_*`、mqa-logits 的 `ks_min/ks_max/klen_max`、kv-load 的 `sum(seg_lens)`），
  capture 期回放；`begin()` 只回卷索引不清帧，`end()` 清。
- `deepinfer/worker/model_runner.py`：prefill 图命中条件（`num_reqs==1`、CP=1、`total_q ∈ buckets`、
  `seqlen_q==seqlen_k==total_q`、multimodal 为空——注意文本请求的 `multi_modal_data` 是 `dict(image_bytes=[], …)`
  不是 None）；`execute_main_model` 里转 `prefill_graph_runner.replay()`；`_prefill_placeholder_seq_metadata`；
  capture 期 timer 事件快照/恢复 + `_PREFILL_TIMER_EVENT_KEEPER`。
- `deepinfer/environ.py`：`DEEPINFER_PREFILL_CUDA_GRAPH`（默认 False）、`_BUCKETS`（默认 `1024,4096,8192`）。
- `deepinfer/engine/llm_engine.py`：`_prefill_graph_chunk_checkpoints` + `DEEPINFER_PREFILL_GRAPH_CHUNK`（默认 0）。
- `deepinfer/musa_ops/shims/deep_gemm_shim.py`：`bf16_mega_gate` 的 `DEEPINFER_MUSA_PPF_FALLBACK_GATE` 开关。
- capture 安全的其它修：`mxfp4_grouped_triton_musa.py`（SWAR112 `b_sf` 平移，code ≤124；`m_indices.tolist()`
  落 general 路径的根因）、`musa_graph_patch.py`（fp4 unpack LUT 补丁）、`deep_ep_shim.py`（capturing 时
  zero_sync `n_slots <= 524288`；f32 combine 的 `valid_m.all()` capturing 短路）、
  `input_metadata.py`（`recursive_copy_` 跳过源为 None 的字段）、`timer.py`（timer 调试打印）、
  `core_ops.py` / `kv_ops.py` / `mqa_logits_musa.py`（三处 replay cache）、
  `deepinfer/musa_ops/kernels/fp8_grouped_tilelang_musa.py`（新，TL grouped fp8）。
- `scripts/bench_p7.py`：`P7_PREFILL_LENS`、`P7_PROF_ONLY`。
- `scripts/pfg_gate_repro.py`（新）：单卡复现 gate kernel 图回放（能通过，说明故障依赖多卡整图上下文）。

## 5. 未解决 / 下一步

1. **gate kernel IMA 根因**：`mp31` `gate_topk_post_kernel` 在多卡整图 replay 时 IMA，单卡同参数 repro
   通过（pfg97 打印的模型内参数与 repro 完全一致：T=1024/E=192/K=6、idx (1024,6) int32 stride(6,1)、
   pm (192,33)、lc (192,) 均在 musa:0）。现在的回退让 prefill 图用 torch gate（float matmul + topk/sort），
   代价未单独测（估计每层 ~1 ms 量级）。
2. **带 context 的 tail 图**（让切分真正赚）：需要一份“chunk placeholder”带 seqlen_k>seqlen_q 的 capture，
   并把 capture_cache 的冻结值改成按最大形状取上界。
3. **13000 单步 OOM**：当前 KV 预算下 13K 单步 prefill 放不下（814 MiB 申请 vs 361 MiB 空闲）。
4. **默认开不开**：现在默认关；若默认开，建议默认桶就写 `1024,8192`。
5. **清理**：`notes/pfg_*.sh`、`notes/pfg_split*.log`、`scripts/pfg_gate_repro.py` 目前都只在本机
   （未跟踪或待定取舍）；`TASK_PLAN.md` 里 pfg53–121 的过程记录可以压缩。

## 6. 关键文件 / 日志位置

- 计划与过程记录：`TASK_PLAN.md`（末两节 pfg53–88、pfg89–99、pfg104–113、pfg115–121）。
- 结果日志：worker `/h/deepinfer-musa/notes/pfg<N>_rank{0..3}.log`；汇总表在 README Round 15 小节。
- 图 dump：`notes/pfg_graph_1024.dot`（约 1000 节点）、`notes/dcg_graph_1.dot`（decode 图）。
- 重要数字：eager 1024≈805 / 4096≈1900 / 4500≈2055 / 8192≈3247 ms；图 1024≈477 / 4096≈1563 /
  8192≈3000 ms（bucket 1024,8192）。
