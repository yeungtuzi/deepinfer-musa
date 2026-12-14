# P5 Hook 点清单（A1 定稿）

> 起草：2026-12-13，子代理 p5-a1-hook-points。上游只读树 `refs/…` = `/root/lvllm/data/refs/deepinfer/deepinfer`（git `8b16149`）。
> 承接 `docs/design/P5_ALIGNMENT_PLAN.md`（下称 PLAN）§3 与 §6-A1；只新建本文件。
> 符号：T=total_q 行数；H=cfg.hidden_size；R=kv_lora_rank=448；Dq=qk_head_dim（rope 段 64，`refs/hugging_face/config.py:289`）；nh=num_attention_heads；V=vocab_size；E=384；k=6；K=index_topk=512（`config.py:40,120`）；hc_mult（HC 路数，值待核实）；M=物理专家/EP（`refs/…/v4_modules/mlp.py:200-204`）。H、V、hc_mult 数值待核实（读模型 config）。

## 1. Hook 点清单（32 点：L1 25、L2 2、L3 4、L1/L2 共用 1）

形态：(a)=`register_forward_hook` 挂 nn.Module；(b)=shim/调用点内部记录；(c)=Sampler 调用点包裹。

### 1a. 层骨架（每 target 层 ×40；draft 层 ×3 待 lead 决策，PLAN §7-5）

| # | 张量 | 采集位置 | 形状/dtype | 级 | 形态 |
|---|---|---|---|---|---|
| 1 | embedding 输出 | `model.embed_tokens` 模块输出；模块 `refs/…/layers/vocab_parallel_embedding.py:10`，调用 `refs/…/models/deepseek.py:162` | [T,H] bf16 | L1/L2 | (a) |
| 2 | 层输入 hidden+residual | `DeepseekDecoderLayer` forward 入参；`refs/…/models/decoder_layer.py:97-106`；residual 即 HCLazyPostData.residual [1,T,hc_mult,H]（`refs/…/v4_modules/hc.py:300-305`） | [T,H] bf16 + trunk | L1 | (a) |
| 3 | attn-norm 后 bf16 hidden | `layer.self_attn` **pre-hook 入参** `hidden_states_bf16`；`refs/…/v4_modules/attn.py:757`；产生点 `attn_norm_forward`（`decoder_layer.py:143`，`hc.py:119-139`） | [T,H] bf16 | L1 | (a) |
| 4 | attention 输出（o_proj 后） | `layer.self_attn` forward 返回；`attn.py:752-880`，o_proj=`_wv_and_o_proj`（`attn.py:191`；out_proj 定义 `refs/…/v4_modules/mla_attn.py:282`） | [T,H] bf16 | L1 | (a) |
| 5 | ffn-norm 后 bf16 hidden | `layer.mlp` **pre-hook 入参** `hidden_states_bf16`；`decoder_layer.py:162,169-171`；产生点 `ffn_norm_forward`（`hc.py:141-161`） | [T,H] bf16 | L1 | (a) |
| 6 | MoE 输出（routed×权重 + shared，加权和） | `layer.mlp` forward 返回；`refs/…/v4_modules/mlp.py:565-616`（combine bias=shared `mlp.py:505`，return `:616`） | [T,H] bf16 | L1 | (a) |
| 7 | 层输出 hidden+residual | 层 forward 返回；`decoder_layer.py:175` | 同 #2 | L1 | (a) |
| 8 | 末端 trunk→head hidden | `hc_head`/`output_norm` 模块输出；`deepseek.py:236-239`（HCHead `hc.py:367-397`） | [T,H] bf16 | L2 | (a) |

### 1b. attention 内部（每层）

| # | 张量 | 采集位置 | 形状/dtype | 级 | 形态 |
|---|---|---|---|---|---|
| 9 | q_a（q_a_proj 输出） | `q_a_kv_swa_proj` 模块；`attn.py:284-288`，调用 `:394`（q_a=前 R 列，split `:399`） | [T,R]；dtype 待核实（ReplicatedLinear 默认，读 `layers/linear.py`） | L1 | (a) |
| 10 | kv_swa | 同调用 split；`attn.py:399` | [T,Dq] | L1 | (a) |
| 11 | rope 后 q | `_project_q_b` 返回；`attn.py:453-463`（`_q_b_norm_rope :158-172`；调用 `:799`） | [T,nh,Dq] bf16 | L1 | (b) |
| 12 | index_q_b（indexer q，rope/量化前） | split；`attn.py:459-461`；契约见 `refs/…/v4_modules/index_attn.py:532` | [T,nh_idx×hd_idx] | L1 | (b) |
| 13 | 主 KV/index 权重投影输出（kv_a_proj 等价：PackedWkv A+Gate 与 index_weights 融合） | `current_hidden_proj` 调用与 split；`attn.py:493-507`（构造 `:366-373`，非 c1 层 fp32 输出 `:370`） | [T, kv_w+idx_w] fp32/bf16 | L1 | (a) |
| 14 | pre_rope_kv（压缩/rope 前主 KV） | `_store_main_kv`→`PackedWkv.forward_store_kv_cache`；`attn.py:509-523`（调用 `:546`；index-K source 复用 `:549-551`） | [total_kv,1,Dq] | L1 | (b) |
| 15 | attention context（o_proj 前） | `prefill_attn_varlen_sparse` / `decode_mla_mqa_sparse` 返回；`attn.py:617-625` / `:660-669`；backend 入口 `refs/…/layers/attention_backend.py:26,64` / `:77,125` | [T,1,Dq] bf16 | L1 | (b) |

### 1c. index attention（layer 20 = candidate source，`config.py:70,76-79`；其余层 sparse consumer，`attn.py:292,553-570`）

| # | 张量 | 采集位置 | 形状/dtype | 级 | 形态 |
|---|---|---|---|---|---|
| 16 | p_sum（prefill，逐 chunk） | `_compute_prefill_p_sum`；`index_attn.py:284-325`（dense `:299`、sparse `:317`；调用 `:349`） | [chunk_q, klen]；sparse 路 bf16（`:106` 注释） | L1 | (b) |
| 17 | p_sum（decode） | `_compute_decode_p_sum`；`index_attn.py:421-454`（`:434`/`:447`；调用 `:483`） | [T, klen] | L1 | (b) |
| 18 | topk_index | `_topk_prefill` `index_attn.py:327-376`（deep_select topk `:361-372`，int32 缓冲 `:346`）/ `_topk_decode :456-514`（topk `:494-503`，convert_kv_index `:508-513`）；出口 = MQA.forward 返回 `:516-575` → `attn.py:558` | [T,K] int32（无效位 -1） | L1 整数 | (b) |
| 19 | candidate block 分数与块索引 | `_topk_candidate_block`；`index_attn.py:204-226`（candidate_block_max `:215`；deep_select topk `:216-218` → block_candidate_idxs `:214,565-567`） | scores [chunk_q, n_blocks]；idx [T, candidate_topk_blocks] int32 | L1 | (b) |

### 1d. engram（两层各一张表；挂载 `decoder_layer.py:80-83,111-118`）

| # | 张量 | 采集位置 | 形状/dtype | 级 | 形态 |
|---|---|---|---|---|---|
| 20 | engram 取行结果 | `EngramRuntime.fetch`；`refs/…/v4_modules/engram.py:214-219`；消费点 `engram.py:149`（`embed_hook()`） | 每表 [T, head_dim] fp8+sf 或 bf16（`:187`） | L1 | (b) |
| 21 | engram gate 后 trunk | `Engram.forward` 返回；`engram.py:139-161`（**inplace=True `:159` ⇒ 必须 clone**）；应用点 `hc.py:225-226` | [T, hc_mult+1, H] | L1 | (a) 挂 `layer.engram` |

### 1e. MoE 内部（每 MoE 层）

| # | 张量 | 采集位置 | 形状/dtype | 级 | 形态 |
|---|---|---|---|---|---|
| 22 | router logits | `self.gate(hidden_states)`；`mlp.py:400`（gate=fp32 输出 ReplicatedLinear `:222-227`）；mega 路融合进 `bf16_mega_gate` `:397-398`，logits 不落设备 | [T,E] fp32 | L1 | (b) |
| 23 | topk_idx / topk_weights | `gate_forward` 返回；`mlp.py:359-401`（torch.topk 参照 `:338-345`；correction bias `:388`；归一化 `:165`） | [T,k] int + [T,k] fp32 | L1 整数 | (b) |
| 24 | dispatch 后 token 身份 | `event_overlap.current_stream_wait()`；`mlp.py:585` | moe_in_hidden [Σrows,H]、dispatched_topk_idx/weights [Σrows] | L1 | (b) |
| 25 | 每专家输入行数 | `handle.psum_num_recv_tokens_per_expert`；`mlp.py:596`（dispatch 统计 `:469-489`，eplb 累计 `:474`） | [M] int32 | L1 | (b) |
| 26 | combine 输出（bias 前） | `ep_buffer.combine`；`mlp.py:493-511`；wait 点 `:610` | [T,H] bf16 | L1 | (b) |
| 27 | shared expert 输出 | `shared_forward`；`mlp.py:513-526`（gate_up `:520`、swiglu `:521`、down `:526`） | [T,H] bf16 | L1 | (b) |

### 1f. 采样（`refs/…/layers/sampler.py`，Sampler nn.Module `:59`）

| # | 张量 | 采集位置 | 形状/dtype | 级 | 形态 |
|---|---|---|---|---|---|
| 28 | logits（首步） | `get_logits` 调用点 `sampler.py:142`（实现 `refs/…/layers/sampler_utils.py:20-28`：fp32 缓冲 `:25` + bf16_gemm_nt `:26`） | [T',V] fp32 | L2 | (c) |
| 29 | prompt logprobs | `compute_prompt_logprobs`；`sampler.py:175-181` | 按请求 list | L3 | (c) |
| 30 | decode logprobs / accepted | `_verification`；`sampler.py:225-233`；accepted_token_last_logprobs `:270-271` | [T'] fp32 | L3 | (c) |
| 31 | 采样 token | prefill `_prefill_golden_gen` `sampler.py:190`；decode `sampled_tokens.token_ids` `:235,258` | [T'] int | L3 | (c) |
| 32 | mask 后 logits（blacklist/eos/SO） | `sampler.py:169,184-185,187-188` | [T',V] fp32 | L3 | (c) |

## 2. 采集机制（上游零改动）

- **统一入口** `deepinfer/musa_ops/align_hooks.py`：模型构建后 `install(model, cfg)`。env `DEEPINFER_MUSA_ALIGN=0|1`（默认 0；惯例 `refs/environ.py` DEEPINFER_* 59 个、PLAN §3 先例）。 finer 粒度用逗号表 `DEEPINFER_MUSA_ALIGN_POINTS=l1,attn,moe,index,engram,logits,sample` 选点集。
- **(a) 类**：`register_forward_hook` 挂 6 类模块——`DeepseekDecoderLayer`（#2,#7）、`layer.self_attn`（#3 用 pre-hook 抓入参、#4 抓返回）、`layer.mlp`（#5,#6）、`layer.engram`（#21）、`embed_tokens`/`output_norm`+`hc_head`（#1,#8）、`q_a_kv_swa_proj`（#9,#10）。norm 模块（`attn_layernorm`/`ffn_layernorm`，RMSNorm，`decoder_layer.py:43-44`）**不单独挂**：mega_mhc 融合路内核直吃权重、模块调用被绕过（`hc.py:270-298`；条件 `hc.py:99-101`，MUSA 是否命中待核实）⇒ #3/#5 改抓 self_attn/mlp 入参，恒有效。
- **(b) 类**：shim 内记录点 = PLAN §3b 清单（flash_mla 入口 `attention_backend.py:26,77`；mqa_logits 4 入口 `index_attn.py:299,317,434,447`；deep_select topk `:216,361,494`；ep dispatch/combine `mlp.py:469,501`；tile_kernels 量化/swiglu/engram_gate）。模块级常量 `if _ALIGN:` 门控；先例 T13k3 旁路钩子（`docs/musa/T13K3_CPU_LOGITS.md` §1④）。
- **(c) 类**：get_logits 是函数非模块（`sampler_utils.py:20`）⇒ 在 `sampler.py:142` 调用点包记录器。
- **落盘**：`${DEEPINFER_ALIGN_OUT:-build/align}/rank{R}/{phase}_l{I:02d}.npz`（phase=prefill|decode，I=层号；无层号的小张量进 `misc_rank{R}_{phase}.npz`）；键=张量名；fp8/sf 存 uint8 原始字节+sf int32；EP 各 rank 分文件。
- **大小估算**（T=4096、H=7168 示例，H 待核实）：单 [T,H] bf16 = 56 MiB；#3-#6 四点/层 ⇒ 224 MiB/层 ×40 ≈ 8.8 GiB ⇒ 必须逐层分片+按需开。logits [T',V] fp32 ≈ T'×V×4 B（V~1.3e5 ⇒ ~2 GiB/步）⇒ 只采首步+选定 decode 窗。topk_index [T,512] int32 = 8 MiB/层。p_sum 长 prefill 为主项 ⇒ 按 chunk 跨步采。
- **零开销理由**：env=0 ⇒ `install()` 直接 return（不注册任何 hook）；(b) 类门控是模块级 bool 常数，无张量分配/clone/D2H。hook-on 开销 = 逐张量 clone+阻塞 D2H（`non_blocking` 在本构建返全零，T13K3 §2 补记），≤30% 步时为估算、A2 实测钉死（PLAN §7-6）。

## 3. 风险与限制（MUSA 语义缺陷，AGENTS §2.15）

| 缺陷 | 受影响点 | 规避写法 |
|---|---|---|
| `view(uint8)`/float8 逐项转换 0xBB–0xF7 错值 | #20（fp8 engram 行）、#13/#15（fp8 中间量） | D2H 后 numpy 重建；设备侧只存 uint8 原始字节+sf |
| `to(int32)` 按值重解释 | #18/#19（已 int32，安全）；任何 fp8→int | 不转换；索引类张量原生 int32 采集 |
| 逐元素 reshape/index_select 保留陈旧内容 | #24（dispatch 展开）、#20（gather 拼行） | 记录前 `.contiguous().clone()`；golden 侧重组 |
| μDNN 拒 fp64 | golden 对照计算 | fp64 一律宿主 numpy（G1 已有先例 `tests/musa/test_mqa_logits_cpu.py`） |
| `logsumexp` 丢 `dim`（导入钩子吞关键字） | lse 参考实现 | `torch.nn.functional.*` 显式位置参数（`musa_ops/patch_imports.py` 先例） |
| inplace 写回 | #21（engram_gate inplace `engram.py:159`）、HCLazyPostData 惰性合并 | hook 内立即 clone；residual trunk 在 post 前快照 |
| 量大 | logits（#28/#32）、40 层全量 L1 | `DEEPINFER_MUSA_ALIGN_POINTS` 按需开点集；默认只开层骨架+logits |

另一限制：1017 实走路由路静态判定为 mega-gate（`use_mega_gate = PLATFORM.is_gpu`，`mlp.py:228` ⇒ `bf16_mega_gate :398`；MUSA 桥 is_gpu 待核实 `musa_ops/torch_cuda_bridge.py:30`）⇒ #22 router logits 需 shim 内解包，两侧都挂（PLAN §3b）。`use_mega_moe`（`mlp.py:184-188`）要求 NVLink 域 ⇒ EP8 是否走 dispatch/combine（#24-#27）还是 mega_moe_forward（`mlp.py:528-563`）**待核实**（运行日志）。

## 4. 与 golden 的衔接（PLAN §2/§4/§5）

- **L1**：#2 层输入 npz 即 G1「前缀喂入法」的喂入物（G1 层级合成参考，PLAN §2/§5 层二分）；#3-#7 与 G1 逐层输出对拍（cos ≥0.9995，PLAN §4）；#18/#19/#23 走整数逐位/集合判据；#21 行索引逐位+值 cos。
- **L2**：#28 首步 logits vs G1 全模型链，Top-1 100%/Top-5 ≥95%/cos ≥0.999（`PLAN.md:108`）。
- **L3**：#31 序列 vs golden 贪心轨迹（分歧步数=0）；`tests/models/test_kl.py`（增量 decode vs 全 prefill logprobs，KL 上界 `:30`）与 `test_batch_invariant.py` 为无外部 golden 的自洽不变量，直接复用；#29/#30/#32 供归因。
- **L4**：`tests/models/offline_decode_ppl.json` golden 键=platform/workload，现仅 nvidia/ascend（**musa 键待首跑登记**，`tests/models/test_offline_inference.py:19,35-45`）；hook 产物不进 L4 判据，仅供失败归因（PLAN §5 决策树）。
- 失败归因映射：L2 翻转 ⇒ #22/#23/#19（路由/选择类）；cos 低 ⇒ #2-#7 层二分；嫌疑层内 ⇒ #9-#15（attn）/ #22-#27（MoE）/ #20-#21（engram）互比（PLAN §5）。

## 5. 待核实（PLAN §7 关闭情况 + 新增）

1. ~~1017 路由路径~~：静态判定 mega-gate（`mlp.py:228`）；余 `torch_cuda_bridge.py:30` is_gpu 一行确认。
2. ~~norm 是否 nn.Module~~：是（RMSNorm，`decoder_layer.py:43-44`），但 mega_mhc 路绕过模块调用（`hc.py:270-298`）⇒ 已改用 #3/#5 入参捕获方案。
3. ~~offline_decode_ppl.json musa 键~~：无，需登记（§4）。
4. 新增：#9 q_a 输出 dtype（读 `layers/linear.py`）；#16 p_sum dense 路 dtype；H/V/hc_mult 数值（读模型 config）；`use_mega_moe` EP8 实走路（运行日志）。