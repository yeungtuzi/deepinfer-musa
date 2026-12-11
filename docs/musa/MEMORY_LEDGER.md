# T3c · 显存账本 —— DeepSeek-V4.1-Flash-1017 权重 × 并行轴静态核算

> 2026-12-11 · 子代理 t3c-memory-ledger · 模型 `/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017`（48 分片，只读挂载）。
> 方法：纯静态 —— `model.safetensors.index.json` + 逐分片 safetensors header（dtype/shape/data_offsets），不加载权重；GiB = 2^30。
> 源码：容器内 `/h/deepinfer-musa/deepinfer/`（head 0af6973 = musa-port，含上游 8b16149 基线）。
> 卡预算：79.9 GiB/卡 × 8（MT2 全互联）；运行开销 + 激活预留 4 GiB/卡。
> 标注：【实测】= header/stat 算术；【推断】= 源码语义推断。

## 1. 总量对账【实测】

| 口径 | 值 | 来源 |
|---|---|---|
| index `metadata.total_size` | 510,286,023,000 B = **475.24 GiB** | index.json |
| Σ 文件大小（48 分片） | 475.25 GiB | stat |
| Σ 张量 data_offsets 跨距 | 475.24 GiB（逐张量与 dtype×shape 零偏差） | headers |

96,085 个张量。dtype 分布：I8（fp4 打包专家）259.45 GiB / F8_E4M3 190.00 / BF16 3.68 / F32 0.16 / F8_E8M0（scale）21.95。

## 2. 权重分类【实测】（合计 = 475.24 GiB）

| # | 类别 | GiB | 占比 | 张量数 | 其中 scale | 关键形状 |
|---|---|---|---|---|---|---|
| 1 | routed experts（40L×384E×{w1,w2,w3}） | 268.95 | 56.6% | 92,160 | 15.82 | w1/w3 [2304,2560]、w2 [5120,1152]，I8=fp4 两值/字节 |
| 2 | engram 大表（L1/L14） | 189.13 | 39.8% | 12 | 5.72 | [384006168,256] + [384016682,256] fp8，逐行 scale 8 B |
| 3 | draft DSPARK（mtp×3） | 7.39 | 1.6% | 2,401 | 0.40 | attn 同构 + 128E/层 + markov/confidence head |
| 4 | attention 主体（wq_a/wq_b/wkv/wo_a/wo_b） | 4.72 | 1.0% | 520 | 0 | wq_b [32768,1280]、wkv [512,5120] fp8 |
| 5 | shared expert（40L×1） | 1.32 | 0.3% | 240 | 0 | [2304,5120] fp8 |
| 6 | embedding | 1.23 | 0.3% | 1 | 0 | [129280,5120] bf16 |
| 7 | lm_head | 1.23 | 0.3% | 1 | 0 | 同上（tie_word_embeddings=false） |
| 8 | vision + aligner | 0.90 | 0.2% | 266 | 0 | 32 层 ViT（hidden 1024） |
| 9 | router gate | 0.15 | <0.1% | 120 | 0 | |
| 10 | hyper-connections（hc_*） | 0.15 | <0.1% | 240 | 0 | |
| 11 | indexer / compressor | 0.08 | <0.1% | 43 | 0 | 8L index + 4L compressor |
| 12 | norms / 其它 | 0.01 | — | 388 | 0 | |

## 3. 单层关键对比【实测】

- 单层 routed experts = **6.724 GiB**（384 × 17.93 MiB/专家：3×5.90 MB 权重 + 3×0.37 MB scale）；
  单层稠密部分 ≈ **0.158 GiB**（attn 0.118，带 indexer/compressor 层 0.128–0.133，+ shared 0.033 + gate/hc/norm 0.007）。
  **experts : dense ≈ 42 : 1** ⇒ EP 是唯一有效的切分轴。
- engram 单表 94.56 GiB/层（L1 + L14 合计 189.13）。
- MLA：kv_lora_rank = head_dim − qk_rope_head_dim = 512 − 64 = **448**；wkv 输出 512 = 448+64
  （hugging_face/config.py:289；mla_attn.py:138；wkv 实测 [512,5120]）。

## 4. 并行轴语义（源码判定）

| 轴 | 语义 | 证据 |
|---|---|---|
| EP | 专家连续块切分：n_local = 384/EP，local_start = n_local×ep_rank；EPLB 冗余专家复用同一份 HF 权重 | moe.py:91-95；weights.py:259-267 |
| 稠密 / shared expert | 每 rank 一份全量（ReplicatedSharedExpert；loader 三通道中稠密无 ep/cp 切分分支） | moe.py:80-82；weights.py:389-397 |
| engram | 按 engram_parallel 行切：num_per_part = padded_rows/enp，row_start = rank×num_per_part，本 rank 只读自己的行 | engram_parameters.py:19-31；weights.py:331-380 |
| CP | **权重复制**：weights.py 无 cp 切分支；cp_size 只用于 dispatch；prefill token 按 cp 均分【推断】 | moe.py:93；model_loader.py:120 |
| 默认值 | enp 缺省 = CP×DP；world = max(CP×DP, enp)；dp=0 ⇒ dp = EP/CP | config.py:161-162、172-173 |
| mtp 专家 | 与主 stack 同建（num_hidden_layers+nextn = 43 层）⇒ FusedExperts ⇒ 同按 EP 切【推断】 | builder.py:95-129；hc_blocks.py:107；weights.py:260-261 |

## 5. 各配置账本（GiB/卡；剩余 = 79.9 − 权重 − 4）

稠密（每 rank 一份）= attn 4.72 + shared 1.32 + emb/head 2.46 + vision/aligner 0.90 + gate/hc/indexer 0.38
+ norms/其它 0.01 + mtp 非专家 0.66 ≈ **10.45**（§2 类别合计扣除专家/engram 后归并）。

| 配置 | world | experts/卡 | engram/卡 | 稠密/卡 | 合计 | 剩余 | 判定 |
|---|---|---|---|---|---|---|---|
| **EP8** | 8 | 34.46 | 23.64 | 10.45 | **68.55** | **7.35** | ✓ 唯一全 GPU 可行 |
| EP4 | 4 | 68.92 | 47.28 | 10.45 | 126.65 | — | ✗ >76 |
| DP2×EP4 | 4 | 68.92 | 47.28 | 10.45 | 126.65 | — | ✗ >76 |
| CP2×EP4 | 4 | 68.92 | 47.28 | 10.45 | 126.65 | — | ✗（CP 不减权重） |
| world=1 纯 GPU | 1 | 275.68 | 189.13 | 10.45 | 475.24 | — | ✗ |
| EP4×2 组 + 专家 CPU | 4 | 0（CPU） | 47.28 | 10.45 | 57.73 | 18.17 | ✓ 长上下文备选 |
| world=1 混合 | 1 | 0（CPU） | 0（CPU） | 10.45 | 10.45 | 65.45 | ✓ 单卡兜底 |

- experts/卡 = (268.95 主 + 6.73 mtp) / EP；engram/卡 = 189.13 / enp（EP8 缺省 enp=8，EP4 缺省 enp=4）。
- 8 卡跑 EP4 = 两个独立 4 卡引擎组 ⇒ 每卡数字不变，仍 ✗。
- CP2×EP4：cp=2、ep=4 ⇒ dp 缺省 = 2、world = 4；权重与 EP4 相同（§4 CP 复制），仅 KV 每卡减半。

## 6. KV cache 账本

- 主 KV：fp4 sparse（use_fp4_sparse_kv 缺省 True：hugging_face/config.py:303；main_kv_dtype 判定 deepseek.py:459）
  ⇒ **288 B/token/层**（V41_FP4_FORMAT，cache_common.py:119-127；MXFP8 对照 528 B，:109-117）。
- 每 token 主 KV = 288/ratio（token_per_block = block/ratio，cache_engine.py:447-460）。compress_ratios（config.json）：
  L0-1 = 0（无主 KV）、L2-19 = 2、L20-39 = 1。
- Indexer KV = 68 B/token（index_head_dim/2 + /32 = 64+4，cache_engine.py:72-79），8 层（index_source_layer_ids）；
  ratio=2 的 4 层同样减半。
- SWA / 压缩 state 在 per-seq state 区（528 B/token × 窗口 128+backtrack，cache_engine.py:88-96），不入 token 池。

| 项 | B/token |
|---|---|
| main = 18L×(288/2) + 20L×288 | 8352 |
| index = 4L×(68/2) + 4L×68 | 408 |
| **合计（每卡、无 CP）** | **8760 ≈ 8.55 KiB** |

容量 = 剩余显存 ÷ 8760：**EP8 ≈ 0.90M**（7.35 GiB）；**EP4+专家CPU ≈ 2.2M**（18.17 GiB）；
**world=1 混合 ≈ 8.0M**（65.45 GiB；单序列上限 1M，max_position_embeddings=1048576）。
CP2 ⇒ 每卡 KV ≈ 减半【推断，model_loader.py:120】。

对照口径：xiaotu-sglang 记录 3.15M–4.66M tokens（**TP=1 单卡**，任务给定）× 8.55 KiB ≈ 26.3–38.9 GiB，
与 DS41F vLLM TP=2 实测 "Available KV cache memory: 43.65 GiB"（HANDOFF_DS41F_MUSA_2026-11-13.md:3159）同量级；
EP8 的 0.90M 低于该口径，原因是 68.55 GiB 权重占卡后可余 KV 少。

## 7. 结论

| 排序 | 拓扑 | 每卡水位（权重+4 开销） | KV 容量 | 依据 |
|---|---|---|---|---|
| 1 | **EP8（world 8，enp=8 缺省）** | 68.55 + 4 = 72.55 / 79.9 | ≈ 0.90M tokens | §5：唯一全 GPU 可行；KV 池略低于 1M 单序列上限 |
| 2 | EP4×2 组 + 专家 CPU | 57.73 + 4 = 61.73 | ≈ 2.2M tokens | 长上下文备选；代价 = 每 token 专家跨卡/CPU 流量 |
| 3 | world=1 混合（稠密在 GPU） | 10.45 + 4 = 14.45 | ≈ 8.0M tokens | 单卡兜底；专家 GEMM 在 CPU |

- EP4 / DP2×EP4 / CP2×EP4 全 GPU 均不可行（126.65 > 76）：仅 experts 68.92 + engram 47.28 已越线 ⇒ EP4 必须配专家 CPU。
- 未覆盖：SWA 层数与 attn_module_list（运行时构建，静态不可得）；激活峰值（4 GiB 预算覆盖）；
  EPLB 冗余专家占用（weights.py:262-267）；MTP 接受率对 KV 的实际占用。
