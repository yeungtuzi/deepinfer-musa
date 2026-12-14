# P5 数值对齐方案（L0–L4）

> 起草：2026-12-13，子代理 p5-alignment-draft。范围：DeepSeek-V4.1-Flash-1017 在 MUSA/MTT S5000（EP8 + engram 驻主机）的数值对齐方法定义。
> 来源：上游只读树 `/root/lvllm/data/refs/deepinfer/deepinfer`（git `8b16149`，下文 `refs/…`）；本仓 `deepinfer/musa_ops/`、`tests/musa/`、`docs/musa/`、`PLAN.md`。
> 只新建本文件，不改任何已有文件。门禁执行在 worker32093 容器 `deepinfer-musa`；文档落 lead 镜像工作区。

## 1. 对齐层级（L0–L4）

| 级 | 对象 | 对照 | 判据（§4） | 采集/入口 |
|------|---|---|---|
| L0 单算子 | 每个替身函数 vs 纯 torch/fp32 参考 | G1 CPU 参考 | cos、bf16 ulp、整数类逐位 | `tests/musa/test_*.py`（T13k3 时 94 passed） |
| L1 单层 | `DeepseekDecoderLayer` 输入/输出 + 层内中间量 | G1 层级合成参考 | cos ≥0.9995；路由/engram 精确类 | §3 hook |
| L2 全模型 logits | 固定输入的首步 logits | G1 全模型链（或 G2） | Top-1 100%、Top-5 ≥95%、cos | §3 logits 采集 |
| L3 贪心轨迹 | 8 条固定 prompt × 64 token argmax 序列 | 同 L2 | 分歧步数 = 0 | L2 链 + sampler |
| L4 端到端文本 | 100 条请求文本 / PPL | G3 PPL golden 机制 | golden 容差；零崩溃 | `examples/offline_inference.py` |

- 层级语义：L0 不合格算子不进 L1 对拍；L1 二分定位层；L2/L3 验「决策不翻转」；L4 验用户可见输出。判据承接 `PLAN.md:108`（单层 cos ≥0.9995；首步 Top-1 100%、Top-5 ≥95%；64 tokens greedy 不发散），不另立数字。
- 模型范围：40 target 层 + 3 DSpark draft 层（`DFlashDecoderLayer`，`refs/model_executor/models/decoder_layer.py:178`；`forward_drafts :224`；`DFlashAttention.forward_drafts`，`refs/…/v4_modules/attn.py:963`）。draft 层是否纳入 L1–L3 **待核实**（PLAN 未明说；建议 target 层全绿后再纳）。
- 结构锚点：`kv_lora_rank = head_dim − qk_rope_head_dim`（`refs/hugging_face/config.py:289`）；`candidate_source_layer_id` → 逐层 map（`config.py:70,76-79`）；`compress_ratios` 长度 = n_layer+nextn（`config.py:148-151`）；`index_topk` 透传（`config.py:40,120`）。

## 2. Golden 从哪来（无 SM100，三源按优先级）

**G1（主 golden）纯 PyTorch/NumPy CPU 参考——大半已在本仓**：

- deep_gemm 替身 Tier A 即「完整参考实现」（8+1 符号，`deepinfer/musa_ops/shims/deep_gemm_shim.py:4-15` docstring），含 e4m3/e2m1 LUT 反量化（`:29`）与 `ue8m0_lut` 位模式表（`:32-46`；规避本构建 `torch.ldexp` 缺陷，`docs/musa/T13_FIRST_RUN.md` §14.1）。
- tilelang_ops 第三后端 = 11 个 `*_tl` 工厂纯 torch 参考（`deepinfer/model_executor/layers/tilelang_ops/musa/`，T11c）。
- engram 主机 gather + pinned H2D（`shims/engram_buffer.py` HostEngramBuffer；跨 rank owner = hash // num_per_part，`refs/…/v4_modules/engram_parameters.py:27-31`，T13c/f）。
- 独立 NumPy fp64 参考已在 tests：`tests/musa/test_mqa_logits_cpu.py`（8 用例，cos ≥0.9995 且 ≤1 bf16 ulp）、`test_ep_dispatch_contract.py`（cos 0.999999）、`test_shims.py:15` CPU topk oracle。
- **缺口 = 层级/模型级组合**：用上述参考串起 40 层纯 torch forward，即「双实现互证」（同权重同输入，CPU 路 vs MUSA 路）。

**G2（内核级次 golden）xiaotu-sglang S5000 实测路径**：`PLAN.md:108` 点名「双 Golden（xiaotu-sglang MUSA 路径 + CPU FP32 单层参考）」；其 MXFP4 MoE（cos=1.000000）、MP31 FP8 GEMM、两遍稀疏 MLA 资产（`PLAN.md` §2.2）在 P5 用原生内核替换替身（T15/T16）时当对照，防替换本身引入新误差。

**G3（终点 golden）上游 PPL golden 机制（已读代码确认）**：上游 `examples/` **无逐层参考输出脚本**（仅 `offline_inference.py`、`benchmark.py`、`_trace.py`、`refresh_offline_decode_ppl.py`、`sweep/`、`yoco/`）；真正的 golden 在 `tests/models/`：`offline_decode_ppl.json` + `test_offline_inference.py:19,35-45`（按 platform/workload 的 PPL golden；MUSA 键须先实测登记，`:21` 注释「golden 绑定并行配置」）；`examples/refresh_offline_decode_ppl.py` 写候选文件供 review。另 `tests/models/test_kl.py`（增量 decode logprobs vs 全 prefill 逐步对拍）与 `test_batch_invariant.py` 是**无需外部 golden 的自洽不变量**，直接复用于 L3/L4。

> 结论：G1 承载 L0–L2，G3 承载 L4，G2 只在原生内核替换期使用。MUSA 的 PPL golden 由 G1 对齐后的首跑产出（golden 与基线同平台同配置）。

## 3. 采集方式（hook 形态，上游零改动）

隔离约束：上游侵入 ≤15 行仅平台注册（`PLAN.md` §1.3）⇒ 三种形态都不改上游文件。

**(a) `torch.nn.Module.register_forward_hook`**——由我们新建的 `musa_ops/align_hooks.py` 在模型构建后安装：

| hook 对象 | 抓取量 | 依据（refs/…） |
|---|---|---|
| `DeepseekDecoderLayer` | forward 入参 (hidden_states, residual) 与返回 (hidden_states, residual) | `models/decoder_layer.py:48,97,175` |
| `layer.self_attn`（V4Attention） | 入参 hidden_states(fp8+sf) 与 hidden_states_bf16；返回 attention 输出（o_proj 后） | `v4_modules/attn.py:228,752-759,880` |
| `layer.mlp` | 入/出（MoE 块整体） | `decoder_layer.py:162,170-174` |
| `layer.engram`（Engram） | 入参 trunk；返回 gated `[total_q, hc_mult+1, n_embed]` | `v4_modules/engram.py:107,139-163`；挂载点 `decoder_layer.py:111-118` |
| `hc_attn_norm` / `hc_ffn_norm` | norm 后 bf16 hidden（attention/MoE 输入侧） | `v4_modules/hc.py:91-92,119,141`；是否 nn.Module **待核实** |

**(b) shim 内部记录**（非模块调用点，环境变量门控）：flash_mla 4 入口（`layers/attention_backend.py:51,64,108,125`）；mqa_logits 4 入口 + metadata（`v4_modules/index_attn.py:273,299,317`）；deep_ep dispatch/combine（`v4_modules/mlp.py:469,501`；调用点 `:578,604`）；deep_select topk（`index_attn.py:216,361,494`；import `:12`）；tile_kernels 量化/swiglu/engram_gate（`hc.py:13`、`mlp.py:19`、`engram.py:151`）。先例：T13k3 旁路钩子 `_remember_index_head_dim` / `_remember_paged_block_tables`（`docs/musa/T13K3_CPU_LOGITS.md` §1④）。路由门双路径（`use_mega_gate` → `bf16_mega_gate` vs `moe_topk_gate`，`mlp.py:397-401`；`torch.topk` 参照 `:338`）——1017 实走哪条**待核实**，hook 两侧都挂。

**(c) logits / 采样**：`get_logits` 是函数非模块（fp32 输出缓冲 + `bf16_gemm_nt`，`layers/sampler_utils.py:20-28`）⇒ 在 `Sampler` 调用点 `layers/sampler.py:142` 包一层记录；L3 另采每步 argmax 与 top-5（`sampler.py:169-226` 的 mask/sample 段之后）。

**开关与开销控制**：

- 新 env `DEEPINFER_MUSA_ALIGN=0|1`（默认 0 ⇒ hook 全 no-op）；先例 `DEEPINFER_MUSA_DEBUG_LAYERS`（`hybrid_weight_loader.py`）与 `environ.py:97-210` 的 59 个 DEEPINFER_* 惯例。
- D2H 一律**阻塞式** `.to("cpu")`：本构建 `detach().reshape(-1).to("cpu", non_blocking=True)` 返回全零（`T13K3_CPU_LOGITS.md` §2 补记）。
- fp8/sf 张量按 uint8 视图存原始字节（避「按值重解释」陷阱，同 §2）；bf16 主张量原样存。
- 采集窗口：1 条固定 prompt prefill + 选定 decode 步；单 rank 落 npz；EP 各 rank 分文件（dispatch/combine 是 rank 内视图）；L1 对拍用 rank0 全层 + 各 rank MoE 切片。
- 开销：hook-off 零成本；hook-on 为逐张量 clone+D2H，估算 ≤30% 步时（T=4096）——**A2 实测钉死**。

## 4. 阈值与判据

| 级 | 指标 | 阈值 | 依据（数据类型/累加宽度） |
|---|---|---|---|
| L0 浮点 | cos；max err | cos ≥0.9995 且 ≤2 bf16 ulp（幅度×2⁻⁷） | 反量化无损：e4m3 3-bit / e2m1 1-bit 尾数 × 2 幂 scale 在 bf16 无精度损失（`T13L_MQA_GPU.md` §1）⇒ 误差只剩舍入；实测噪声带 0.35–0.59 ulp（同源 §3 表），bf16 截断累加则 20.077 ulp ⇒ fp32 累加（Triton `out_dtype=tl.float32`，同源 §1）是判据成立前提；2 ulp 容两次舍入 |
| L0 整数 | topk_idx / engram 行号 / slot 索引 | 逐位精确；并列时集合精确 | 选择类无舍入；并列判据按 deep_select topk 契约（oracle `test_shims.py:15-19`） |
| L1 层输出 | cos | ≥0.9995 | `PLAN.md:108`；分离度证据：单点对拼装错 cos 0.02–0.70（T13k2，`T13K3_CPU_LOGITS.md` §1①）、各正确点 ≥0.999999（T13L 表）⇒ 0.9995 落在两个断崖之间 |
| L1 层内 | attn context / MoE 输出 cos ≥0.999；路由 topk_idx 集合一致 100%、权重和差 ≤1 ulp；engram gated：行索引逐位 + 值 cos ≥0.9995 | 见左 | gate 投影恒 bf16（`refs/…/moe.py:66-67`）、correction bias fp32（`:62`）⇒ 路由分数 fp32、选择无舍入；dispatch/combine 实测 cos 0.999999（`test_ep_dispatch_contract.py`） |
| L2 | 首步 Top-1 一致 / Top-5 重合 / logits cos | 100% / ≥95% / ≥0.999 | logits fp32 输出（`sampler_utils.py:25`）但源自 bf16 GEMM ⇒ 相邻名次在扰动下可翻转，用集合判据而非逐元素；Top-5 95% 覆盖并列翻转 |
| L3 | 64 步 argmax 分歧计数（8 prompt） | 0 | `PLAN.md:108`；报告首个分歧步供 §5 归因 |
| L4 | PPL vs golden 容差；100 请求零崩溃 | 容差经 review 登记 | G3 机制 `test_offline_inference.py:35-45`；`PLAN.md` §1.1 |

bf16 ulp 口径：显式 7-bit 尾数 ⇒ 1 ulp ≈ 幅度×2⁻⁷（沿用 `T13K3_CPU_LOGITS.md` §1⑤）；fp32 累加 + 单次 bf16 写回路径上界 1 ulp，2 ulp 为双段舍入留量。

## 5. 失败归因（L4 → L0 二分决策树）

```
L4 不合格
 ├─ 跑 L3：64 步有分歧？
 │   ├─ 无 ⇒ 差异在终点口径 ⇒ 查 G3 golden 登记 / prompt 集 / PPL 计算，不回退 L0
 │   └─ 有 ⇒ 记首个分歧步 k，进 L2
 ├─ L2：首步 Top-1 不一致？
 │   ├─ cos ≥0.999 但 Top-k 翻转 ⇒ 路由/scale 类：topk 并列判据、ue8m0 解包、gate bias（→A7）
 │   └─ cos <0.999 ⇒ 结构误差 ⇒ 层二分
 ├─ 层二分：i=0..39，用 G1 的层 i 输入喂两条路径比输出
 │   ⇒ 首个 cos<0.9995 的层 = 嫌疑层（前缀喂入法，log2(40)≈6 轮，不需 40 次全跑）
 ├─ 嫌疑层内三子块（§3a 各 hook 输出互比）：
 │   ├─ attn ⇒ flash_mla 分块 online softmax（lse 合并；fp8 KV 读写走 tilelang_ops/musa/kv_ops.py）或 MQAIndexer/index topk
 │   ├─ MoE ⇒ gate→topk→dispatch/combine→grouped GEMM 四段（逐段 L0 套件定位）
 │   └─ engram ⇒ HostEngramBuffer.fetch / gather_sf / 跨 rank owner 映射
 └─ 子块定位 ⇒ 落到对应 L0 算子对（shim vs G1 参考）；
    L0 绿而 L1 红 ⇒ 误差在段间接线（契约/形状/dtype），不在算子本身
```

固定嫌疑清单（按已命中概率排序）：① flash_mla `_run_chunked_attn` 内存墙与 lse 合并（T13k7 OOM 8 GiB，`TASK_PLAN.md` T13k7 条）；② mqa_logits 的 chunk 权重契约（`index_attn.py:334` 形状错，`T13K3_CPU_LOGITS.md` §1⑦）与 CPU 兜底 5492 ms（`SLOW_OPS_BACKLOG.md` 1 号项）；③ topk 并列判据（deep_select 替身 `shims/deep_select_shim/__init__.py:42` vs `torch.topk`）；④ ue8m0 LUT 与列主序 packed sf（`deep_gemm_shim.py:32-46`，T13g）；⑤ EP 交换协议 token 身份（DP>0 cos≈0.735，T13j §1⑤）。

## 6. 工作量拆解（8 个原子任务）

| # | 任务 | 判据 | 路由 |
|---|---|---|---|
| A1 | hook 点清单定稿：核实 §3a 属性名/hookability、§3b 调用点行号，产出 `docs/design/P5_HOOK_POINTS.md` | 每点有 文件:行 + 形状/dtype + 采集形态；§7 待核实项关闭或标注 | dsh-qwen4 |
| A2 | `musa_ops/align_hooks.py` + `DEEPINFER_MUSA_ALIGN` 开关 + npz dump（单层/单 rank） | `tests/musa` 全绿；hook-on 步时开销实测 ≤30% | dsh-deepseek |
| A3 | G1 层级组合：纯 torch 40 层 forward（替身即参考）+ L1 门禁脚本 | 真权重 L1 cos ≥0.9995，输出首个不合格层号 | dsh-deepseek |
| A4 | golden 源调研：`offline_decode_ppl.json` 键结构、refresh 流程、test_kl/test_batch_invariant 复用口径 | G3 的 MUSA 键登记流程成文；待核实项关闭 | dsh-qwen4 |
| A5 | L2/L3 门禁：8 条固定 prompt、temperature=0，首步 Top-1/Top-5 + 64 步 greedy 分歧记录 | 截断模型可跑通并输出分歧步表 | dsh-deepseek |
| A6 | flash_mla 分块 online softmax 内存有界改写（fp32 lse） | L1 attn cos ≥0.9995 且峰值显存 ≤ 预算（替代 T13k7 的 8 GiB 墙） | agy-neon |
| A7 | MoE 数值攻坚：topk 并列判据、dispatch/combine 往返、token 身份（DP>0） | topk_idx 集合 100%；combine 往返 cos ≥0.999999；world8 用例去 xfail | agy-neon |
| A8 | `scripts/gates/p5.sh` + `SLOW_OPS_BACKLOG.md` 接线 + 独立验收复核 | L0–L3 一条命令全绿；产出者不自报验收（qwen4 复核） | dsh-qwen4 |

依赖：A1→A2→A3→A5；A4 并行；A6/A7 由 A3 的首个不合格层挂接；A8 收尾。路由口径与 `PLAN.md` §C（T6 hook/golden = deepseek、T7 逐层攻坚 = neon、T8 token 身份 = neon）一致。

## 7. 待核实清单

1. 1017 实走路由路径（`use_mega_gate`，`refs/…/mlp.py:397`）——需读 cfg 与运行日志。
2. `hc_attn_norm`/`hc_ffn_norm` 是否 nn.Module（可 hook）——需读 `refs/…/v4_modules/hc.py:91-141`。
3. `offline_decode_ppl.json` 是否已有 musa 键——需读 `tests/models/offline_decode_ppl.json`（上游树与本仓同路径）。
4. `flash_mla_shim._run_chunked_attn` 的分块与 lse 合并数值定义——需读 `deepinfer/musa_ops/shims/flash_mla_shim.py`。
5. DSpark draft 层（3 层）是否纳入 L1–L3 范围——待 lead/用户决策。
6. hook-on 开销 ≤30% 为估算——A2 实测钉死。