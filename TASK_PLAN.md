# TASK_PLAN.md —— deepinfer-musa 轮次任务清单

> 规则（workspace §0）：先拆后干；一轮一原子；每步落盘 + 最小验证；状态即唯一事实（主计划 = `PLAN.md`）。
> 判据：单轮思考出现 ≥3 个未开始任务的代码草稿、或无计划连改多个文件 ⇒ 违规。

## 当前轮次（2026-12-15）：Decode 性能定位与 MegaMoE 改进（分析轮，未改代码）

- [x] 读 `P7_OPTIMIZATION_LOG.md` §15–§17、`MP31_KERNEL_DEV_GUIDE.md` §12–§13、
  `mp31_mega_moe.mu` / stage1/2 hpp、`mlp.py` 调用点、`notes/p7_profile_round10/11.json`、
  xiaotu-sglang `README.md` §4 与 `DECODE_P1_FINDINGS` → 落盘
  `docs/musa/R14_DECODE_MEGAMOE_ANALYSIS.md`
- [x] **R14-D2/D3 完成（qwen4 路由，2026-12-15）**：`docs/musa/R14_MEGAMOE_MICROBENCH.md`
  - 单卡 T sweep：T≥8 进入 **325–332 GB/s 平台 = 峰值 ~25%** ⇒ **MegaMoE 非 HBM 带宽受限**，
    瓶颈是单专家单 CTA（1 wave、M=32）GEMM 流水线（~54.3 µs/专家；T=1 另加 ~17 µs/专家）
  - 40L world8：eager BS=1 **12.29 ms**（bs4 17.97 / bs8 24.91 / bs32 51.40 / bs128 96.38）；
    **Graph 18.57 ms 反而更慢**（~157 µs/replay 固定开销）⇒ R12 记录的 40L 数字是 Graph 口径
  - SMEM：stage1 192,256 B（余 4,352 B = 2.2%）；stage2 173,824 B（余 22,784 B = 11.6%）
  - stage1/stage2 C-ABI 拆分两次失败（misaligned address），已止损并记录排除项
- [x] **R14-D1 完成（qwen4 路由，2026-12-15）**：`docs/musa/R14_DECODE_BREAKDOWN.md` + `probe/r14_d1_parts.py`
  （35 条测量；无 Event/无插桩）
  - 隔离 ×40 合计 ≈83.9 ms > 实测 47.836 ms；差额 36 ms ÷ ~450 调用 ≈ **0.08 ms/调用 launch 固定税**
  - 份额排序：**dense 投影 35.2（73.6%，wv fp8_einsum 13.34 最大，R=4096 被 decode 核拒绝走 shim V2
    重反量化 33 MiB/层）> MegaMoE 12.29 > mhc 10.25 > attention 8.27 > shared 7.91 > index p_sum 6.05**
  - 唯一贴住带宽下界的是 lm_head（1.03 ms vs 1.036 下界 = 100%）
  - DSpark n=3（35.87 ms/tok）：step_total 81.255 ⇒ 2.27 tok/步；main 63.742（含 draft 增量 15.906）
    + sample 11.456（可归属 4.5 + host 6.9）+ 图外 4.4
- [ ] **R14-A2（进行中）**：融合 fp8 单核 wv einsum（保留动态反量化 + 吃满带宽）
  - 依据：`probe/r14_a2_readbw.py`/`r14_a2_bw_sweep.py`——dequant ALU 免费（302→298、1138→1134 GiB/s）；
    32 MiB fp8 流式读 **1103 GiB/s**（sync-amortized；之前 302 是 per-call sync 假象），64 MiB 1407。
  - 账：现状 bf16 缓存 0.149 ms/层（bmm 读 64 MiB@630 + dequant-a + cast）→ 融合 fp8 读 32 MiB@~1100
    估算 **~0.03–0.05 ms/层**，3–5× 提速 + 省回 1.3 GiB。
  - [x] A2.1 完成（microbench，GPU0，`probe/r14_a2_*.py`）：Triton-MUSA 融合核 `_wv_fp8_gemv`
    （e4m3 LUT 解码 + ue8m0 scale + k-split/atomic）。解码选型实测：exp2 0.387 / 位操作 0.645 /
    解码选型（同载 fold-scale+1D+BLOCK_N=32 BLOCK_K=128）：exp2 0.387 / 位操作初版 0.645 /
    LUT 0.136→0.103。**位操作"慢"是假象**——同载优化后 bitcast-opt 0.111≈LUT；bitcast 指令本身快
    （normal-only 地板 0.0555，563 GiB/s），贵在 subnormal 分支。改 **magnitude-bitcast + 符号单次乘**
    ⇒ **0.0961 ms（325 GiB/s），cos=1.000000**，超 LUT。尺度折进 `a`（`a_f*wsc` 仅 `[BLOCK_K]`）+
    1D 尺度广播（BLOCK_N=32 ⇒ `offs_n//32==nb`）+ BLOCK_K=128（32/64 过碎、256/512 并行不足）。
  - [x] dtype 实验（`r14_a2_dtype.py`）：乘累加 fp32 0.0961 / fp16 0.0978 / bf16 0.1071（cos 均 1.0）
    ⇒ **位宽非瓶颈**，瓶颈是 M=1 标量路撞 FP32 2.3 TFLOP/s 天花板。"全 fp8"正解 = fp8 TC（tl.dot），
    但 fp8×fp8 积溢出 fp8、TC 需 M≥16 pad + per-32×32 block-scale 处理 ⇒ A2.3 候选。
  - [ ] A2.2：接进 attn 替换 bf16 缓存（用户选路 1）。已摸清：`permute_wv_proj`=clone（布局不变
    `[8,1024,4096]`）；`Wv.weight.sf`=fp32（2^k），`.view(8,32,128)`=[group,d-block,k-block] per-32×32
    尺度；核 `sfw[g,nb,k//32]`（nb=BLOCK_N=32 d-block）恰合原始布局，fp32 直乘。拆分：
    - [x] A2.2a 布局去险通过（`probe/r14_a2_layout.py`，GPU0）：真实 `[8,32,128]` fp32 尺度、核内
      `sfw[g,nb,k//32]` 索引，vs fp32 参考 **cos=1.000000 / relL2=1.76e-7**，0.106 ms/层（296 GiB/s；
      权重尺度折进 `a` 可回 ~0.096，因 BLOCK_N=32 ⇒ nb 固定、尺度在 d-block 内恒定）。
    - [~] A2.2b 核入库泛化：T>1（decode BS）、context 打包 sf、输出 fp8+TMA-aligned sf 量化；单测对拍 bf16 路。
      **设计结论已定（`probe/r14_a2_wholepath.py`，GPU0，T=1）**：整路 = 融合GEMV 0.0972 + 输出量化 0.0102
      = **0.1074 ms，较 bf16 路 0.149 快 28%**；cos(dequant(quant) vs fp32 ref)=0.99965（fp8 输出量化本底，
      bf16 路 cast 同档）。⇒ **k-split+atomic GEMV（尺度折进 a）+ 廉价独立 quant 即够**，无需为吞 quant 改
      no-k-split 单核（保 8192 program 并行度）。
  - [x] A2.2b 入库（`deepinfer/musa_ops/kernels/wv_fused_einsum_musa.py` + `tests/musa/test_wv_fused_einsum.py`）：
      T>1 泛化核（token-batched，context 打包 sf 核内解包，权重尺度折进 a）+ 复用 `transpose01_cast_fp8_ue8m0_musa`
      保 out_sf 生产布局。**单测 4/4 过**（T=1/4：GEMV acc cos>0.9999/relL2<1e-5；wrapper 重构 cos>0.999）。
  - [!] **T 扫描（`probe/r14_a2_tsweep.py`）：融合核随 T 线性扩展**（权重重复读 T 次，L2 未兜住）：
      T=1 0.128 / T=4 0.42 / T=16 1.6 / T=1024 100 ms。**仅 T=1 赢 bf16 路 0.149**（省 0.021/层≈0.84 ms/step≈1.8%）。
      ⇒ A2.2c 分叉：(a) T==1 门控接融合核、T>1 留 bf16/bmm（需 fp8+bf16 双驻留 +1.3 GiB）；
      (b) weight-stationary 重排（权重读一次跨 T 复用，扩到 T≤~128，~100 行重做）；(c) 停在 R14-A1。
  - [!] **用户转向：要纯 fp8 全在 tensor 单元算（A2.3），不是标量融合核。** fp8 `tl.dot` 在 wv 真实形状
      （G=8,D=1024,R=4096）**可用**：`probe/r14_a2_3_tcdot.py`（GPU0，裸 fp8 无 scale）：T=1 0.045 ms
      (1.5 TFLOP/s)、T=64 BM=64 64.7 TFLOP/s、T=128 104 TFLOP/s、T=512 127 TFLOP/s、T=1024 142.8 TFLOP/s
      （BM=64,BN=64,BK=128 最好）。标量核 T=1 0.128 ms ⇒ **裸 TC 在 T=1 就已快 2.8×，T 大更是数十倍**。
      待解：**tensor 内 scale**——per-32×32 ue8m0 尺度无法在 fp8 乘法内合并，tl.dot 只算裸 fp8；需把
      scale 折进 a/b（fp8 域再乘一次舍入）或另加尺度层（两阶段：tc 出 acc + 尺度修正）。
  - [x] **A2.3 精度去险（`probe/r14_a2_3_foldacc.py`）**：全 fp8 域折尺度 `a_fp8=fp8(a*asf)`、
      `w_fp8=fp8(w*wsf)` 后裸乘加 vs fp32 参考，三档尺度分布 T=1/16/128 全 **cos≥0.99999、relL2≈3e-3、
      sat=0**（与 fp8 输出量化同档或更小）⇒ 用户"全 fp8 域"路线精度可接受。
  - [x] **A2.3 端到端时序（`probe/r14_a2_3_e2e.py`）**：init 预折 `w_folded=fp8(w*wsf)`（32 MiB），运行期
      fold_a + 一次 fp8 `tl.dot`（BM=64,BN=64,BK=128）：**T=1 0.065 / T=16 0.068 / T=64 0.086 / T=128 0.108 /
      T=1024 0.627 ms**（T=1 比标量融合 0.107 快 1.65×、比 bf16 路 0.149 快 2.3×；大 T 不再线性劣化）；
      TFLOP/s 峰值 110。⇒ **纯 fp8 全 tensor 单元方案一次覆盖 T=1..1024，decode+prefill 通用，省 bf16 393 MiB
      → 只多 32 MiB `w_folded`**。余：入库（kernel 模块+单测）+ A2.3c 接线（`_init_wv_o_proj` 预折 w_folded
      代替 bf16；`_wv_and_o_proj` 调 fold_a+dot+输出量化）+ **bench_p7 e2e 门禁**。
  - [x] **A2.3 入库+接线完成**（`wv_fused_einsum_musa.py` 加 fold_wv_weight/fold_context_a/_wv_tc_gemm_kernel/
      _fold_a_kernel/wv_fp8_einsum_tc_folded；`attn.py` 查 `wv_folded_proj` 走 TC、撤 bf16）。修了 T>1 bug：
      kernel 按 `[G,T,R]` 寻址而 a 传的是 `[T,G,R]`（T=1 两布局内存等价，故漏）。单测 6/6 过（含 T=1/4 TC）。
  - [!] **A2.3 e2e 门禁（graph，tag r14a3g，EXIT=0、golden 无退化）**：BS=1 50.64 ms/tok(19.75)、BS=4
      70.46 ms(56.77)；vs R14-A1 50.96/70.57 ⇒ **只快 0.3/0.1 ms（≈0.6%）**。**prefill 1024 wall
      1011.7 ms(+26%，tok/s 1276→1012)**、8192 3691 ms(略好)。golden：p8_first 8/8、greedy 12/64、p8_exact 5/8
      （vs 4/8）。microbench：TC wrapper 整路（含 cast）T=1 0.0903、T=4 0.0916、T=16 0.0903、T=64 0.1067
      vs bf16 路 0.149（快 40%）——**但 e2e 只兑现 0.6%，prefill 1024 反慢**。待判：wv 在 e2e 的边际成本
      小于 isolate 0.149；prefill 1024 的 T 大 tc 比 bmm 慢。分叉：分段策略（decode 用 TC、prefill>bmm）。
  - [x] **prefill 掉速查清：是单次测量噪声，不是 A2.3 回归。** 重跑（tag r14a3g2，graph，EXIT=0，
      golden 同 r14a3g：p8_first 8/8、greedy 12/64、p8_exact 5/8）：**prefill 1024 = 821.3 ms (1246.8 tok/s)
      vs r14a1g 802.5 (1276) ＝ 差 2.3%（噪声）**；**8192 = 3512.4 ms (2332 tok/s) 反超 r14a1g 3811 (2150)**；
      BS=1 49.15 ms (20.35 tok/s)、BS=4 70.80 ms (56.50)。profile step_total：decode 46.969（vs a1g 46.267）、
      prefill 867.48。⇒ 历史 prefill 1024 各轮本就 800–1686 ms 大起伏；1011.7 落在噪声带上。**A2.3 无 prefill
      回归**。e2e 净效应：decode 持平/噪声略正、prefill 持平或略好、省 393 MiB bf16（仅留 32 MiB 折叠 fp8）。
  - [x] **tilelang-MUSA 查清（用户提示 + web）**：社区公开 `tile-ai/tilelang-musa`（最新 v0.1.16+musa.1；
      v0.1.15+musa.1），上游 PyPI 的 tilelang 0.1.15 **无 MUSA 后端**（detectors 仅 cuda/hip/ascend/metal，
      import 报 cudart 符号缺失）。**本地可用版本：厂家 `tilelang 0.1.8+musa.3`**，从 sglang 镜像
      `registry.mthreads.com/mcconline/inference/sglang:v0.5.12...` 拷出到 `probe/tilelang_musa_pkg/`
      （含 tvm_ffi + z3lib/libz3.so），PYTHONPATH+LD_LIBRARY_PATH 叠加即可用、不改 venv。
      **实测 fp8 GEMM（cos=1.00000）**：M=1024/N=1024/K=4096 0.048 ms(180 TF)；M=4096/N=1024/K=4096
      0.121 ms(285 TF)；M=8192/N=5120/K=5120 1.32 ms(325 TF)；最优 tile 多为 128×256×128 / 128×128×128。
      ⇒ wv T=1024（8 group）约 0.38 ms vs Triton TC 0.627/bf16 0.328。下一步：tilelang fp8 GEMM 接
      `deep_gemm` shim M>8 分支（所有 linear 的 prefill 走真 fp8 tensor 单元）。
  - [x] **v0.1.16+musa.1 源码编译成功**（host clone → tar 23M → scp → docker cp → `tilelang-musa-src`；
      `pip install -e . --no-build-isolation --no-deps -C USE_MUSA=ON ...`，255 核 ~1 分钟，EXIT=0；
      现 venv 的 tilelang 已是 editable 0.1.16；构建日志 `notes/tl_musa_build.log`）。
      **fp8 GEMM 0.1.16 实测（cos=1.00000）**：M=1024/1024/4096 0.089-0.093 ms(93-96 TF)；M=1024/2048/4096
      0.168 ms(102 TF)；M=8192/5120/5120 1.99-2.03 ms(211-217 TF, 最优 sqmma stages=2 threads=512)；
      **比 0.1.8+musa.3 的 325 TF 慢 ~1.4×**（0.1.8 值 M=8192 1.32 ms）。pass_configs/fastmath 无影响；
      显式 sqmma 与自动 T.gemm 基本同。⇒ 0.1.16 可用（旧 0.1.8 弃用或留备）；性能差未追（可能 0.1.8
      是不同代码生成/我 probe 写法差异）。下一步：接 shim（待定：折尺度进 fp8 操作数 vs K-block 尺度）。
  - [x] **0.1.16 性能追查完成：根因=0.1.16 的普通 `T.copy` 默认走 SIMT cp_async（非 TME）**，源码
      `src/musa/op/copy.h:92`“Only explicit T.tma_copy/T.async_copy annotations select...”；0.1.8 的
      T.copy 默认走 TMA+WS(384 线程)。**解法：`T.copy(..., prefer_instruction="tma")` + pass_configs
      `TL_DISABLE_WARP_SPECIALIZED: False`**（官方 0.1.16 用法：target="musa"、`T.const` 动态 shape、
      `T.empty`、`T.use_swizzle(panel_size=4, order="column")`、256×256×128、threads=512、stages=3、
      `policy=Square`、B(K,N) 无 transpose）。生成代码：MUtensorDescriptor(TME) + `__launch_bounds__(640)`
      （512+128 producer/consumer WS）+ `sqmma_ss<256,256,128>`。**实测 0.793 ms / 541.6 TF**
      （vs 0.1.8 321 TF＝1.69×，fp8 峰值 703 的 77%；cos=1.0）。脚本 `probe/r14_tl_016_official.py`。
  - [x] **A 路线接入（折尺度 + tilelang fp8 GEMM 进 shim）**：新模块
      `deepinfer/musa_ops/kernels/fp8_gemm_tilelang_musa.py`（`fold_sf_to_fp8` Triton 折尺度 566 GB/s
      cos=1.0；`fp8_gemm_nt_tilelang`：fold a/b + tilelang TME+WS GEMM + bf16 out，M 小自动降 block_M；
      `c` 累加支持）。单测 `tests/musa/test_fp8_gemm_tilelang_musa.py` 5/5 + shim 测试 18/18 过。
      `deep_gemm_shim.fp8_fp4_gemm_nt`：M>8 且 recipe(1,1,32) 且 dt=bf16 且 a/b 为 fp8 tuple 时走 tilelang
      （env `DEEPINFER_MUSA_TILELANG_FP8_GEMM` 默认 1，可 0 回退 bf16）。**所有 linear 的 prefill 走真 fp8
      tensor 单元**（TME+SQMAA 541-580 TF vs bf16 374-397）。
  - [~] **tilelang 接入 e2e 调试（多个来回）**：
      · e2e 实际走到的 shape：`(16384, 1792, 5120)`, `(16384, 5120, 8192)`, `(16384, 4608, 5120)`,
      `(16384, 5120, 2304)`, `(1024,...)`, `(41/45/46,...)`（每层 4 个 linear 形状×40 层）；**权重 sf 是 32×32
      block scale（`bsf=[N//32, K//128]`，行也 32 一组）**；**context sf 是 TMA-aligned col-major**
      （`use_tma_aligned_col_major_sf=True`）→ 必须 `.contiguous()` 再 fold。
      · 修：gate 支持 `bsf` 行 = N//32（`rows_group`）与 col-major sf（fold 前 `.contiguous()`），单测 6/6 过。
      · **e2e 定量弱点**：M=1024 tilelang(fold+gemm)=0.174 vs bf16 matmul 0.155（0.89×）；M=512 0.099 vs 0.083；
      M=256 0.093 vs 0.020；只有 M≥2048 持平或略胜（M=4096 0.569 vs 0.555）。**静态 T.const 版每个
      (M,N,K) 首次编译 2-3 s**（e2e 20+ 组合 → ttft4 262→30743 ms，BS4 step 470 ms）；dynamic 版只编一次
      但每调用固定 ~0.19 ms（e2e：BS1 52.08 vs 49.4，BS4 470 vs 70，golden p8_first 7/8）。
      · 结论/未决：tilelang fp8 GEMM 微基准 541 TF 成立，但 e2e 里 **M 小且 shape 多**，fold_a 固定 0.03 ms 与
      编译/动态开销吃掉收益；**e2e 尚无正收益**。下一步候选：静态+预编译（warmup 预编译 M 集合）、M<阈值回退
      bf16、或只对大 M（M≥2048）用 tilelang。
  - [~] **深挖优化（用户选继续深挖）**：
      · 小 M tile 调优（`probe/r14_tl_tile_tune.py`，M=1024）：**256×128×128 threads=256 → 0.1374 ms / 390.6 TF**
        （按 M 选 tile）；fold kernel 调优（`probe/r14_fold_tune.py`）：**block_k=512/1024 num_warps=2 → 0.0231 ms**；
        fold 输出 buffer 复用（`_AF_BUF`）；静态 T.const + 每 (M,N,K) kernel cache；tilelang 磁盘 cache
        （热后 16 ms 编译；M=16384 首次 3.9s）。
      · **r14tl4k（热 cache，最新优化，graph）**：BS1 **46.96 ms/tok (21.30 tok/s)**（vs r14a1g 50.96/19.62，
        −7.9%）；BS4 71.95 (55.60)；prefill 1024 873.9 / 8192 3554.6（vs 802.5/3811）；golden p8_first 7/8
        （fold 精度导致 prompt[6] div@0 变化）、p8_exact 5/8。**BS1 显著正收益**；BS4/prefill 噪声。
      · 待：golden 7/8 的来源（fold 精度）是否可接受或需修正；BS4 持平；prefill 1024 波动大。
  - [x] **大 M（prefill）tile/stage 调优**（`probe/r14_tl_tile_tune_big.py`，M=16384 四 shape）：
      **256×256×64 stages=3 threads=512 全胜**（vs 256×256×128）：N=1792 K=5120 520 TF(+4%)、
      N=5120 K=8192 **648 TF**、N=4608 K=5120 573 TF、N=5120 K=2304 461 TF(+3.7%)；stages=4 共享内存超限。
      ⇒ 模块改 `M>=2048 → block_K=64`。单测 6/6 过。待 bench 验证 prefill。
  - [!] **bench 异常记录（r14tl4l / r14tl4m）**：r14tl4l（改 BK=64 后首次）：**prefill 8192 40659.9 ms**
      （新 tile 的 tilelang 首次编译 30+s 计入）；BS1 48.95、BS4 70.05。r14tl4m（cache 热，`completes to
      compile`=0）：**机器 10× 变慢**——BS1 48.95→**455.82 ms/tok**、BS4 70→**440.58 ms**；启动时
      `allocate_userbuffer` 卡 ~6.5 分钟才推进（GPU 100% busy），疑似环境/宿主机 load，非配置问题。
      ⇒ 需在环境正常时重测 r14tl4n，取 r14tl4k（BS1 46.96）为准。
  - [x] **10× 慢根因查清**：非孤儿——别的容器 `musa-stress-4`（container 62374a6b6431，镜像
      local/musa-pytorch:s5000-sdk5.1-py310）在跑 `/workspace/tests/run_gpu_load.sh --devices all
      --size 8192 --workers-per-device 1 --seconds 31536000`（一年），**占 GPU 4–7 的算力（99%，仅
      668 MiB 显存）**；0–3 空闲 0 MiB。4 卡 EP=4 装不下全量（8 卡每卡 45.2 GiB→EP4 每卡 experts
      翻倍 ~69+10.7 dense=79.7 GiB，加 KV >79.9 GiB）；⇒ 全量需 8 卡（与 stress 共存会慢 10×）或等
      stress 停（一年，非我们容器，需用户许可才能停）。
    - [ ] A2.2c attn.py 接线（decode 小 T 走融合核，prefill 留 bmm）+ **bench_p7 e2e 门禁**（用户定：
      eager/graph 换模式流程变，模型内探针不可比，全量验收走 e2e）。
- [x] **R14-A1 口径校正（2026-12-15）**：`bench_p7.py` 默认 `DEEPINFER_ENFORCE_EAGER=1`（eager）；
  R12 的 53.37 ms/step 来自 **Graph 口径**（megamoe 日志 `All graph capturing finished in 2.3s`）；
  r14a1 用 eager 跑出 201 ms 属口径不同，非回退。**对比必须在同模式下做**。
- [x] **R14-A1 完成（2026-12-15）**：wv fp8_einsum 预反量化 bf16 权重
  - [x] 根因（probe `r14_a1_wv_breakdown.py`）：0.340 ms 里 `_dequant(b)` 占 0.255 ms（75%）
  - [x] microbench（`r14_a1_bf16_b_check.py`）：bf16 b 输出逐比特一致，0.335 → 0.149 ms/层
  - [x] 实现（`attn.py` `_init_wv_o_proj`/`_wv_and_o_proj`）；净显存 +1.3 GiB
  - [x] **Graph 口径门禁（`r14a1g`）**：step_total 53.37 → **46.267 ms（-13.3%）**；
    BS=1 56.19 → **50.96 ms/tok（+10.2% tok/s）**；BS=4 79.20 → **70.57 ms（+12.2%）**；
    golden 逐比特不变（8/8、12/64、4/8）；`fp8_einsum` prefill 19.98 → 13.13 ms
  - 记录：`docs/musa/P7_OPTIMIZATION_LOG.md` §18；备份 `probe/attn.py.r14a1.bak`
- [ ] 后续候选（D1 修正版优先级，见 `R14_DECODE_MEGAMOE_ANALYSIS.md` §4.7）：
  - mhc 10.25 ms（95 KiB 数据 = 纯延迟）、shared 7.91 ms（独立于 MegaMoE，可合核）
  - MegaMoE B4/B5（12.29 ms，27% 达成率；`kNumExpertsPerWave>1`、TMA/MMA 重叠；stage2 CD 1→2 余量够）
  - attention 8.27 / index p_sum 6.05（每调用 0.05–0.26 ms launch 税 → 合核）
  - Graph 回放比 eager 慢 6.28 ms（BS=1 40L 口径，§4.6）；E（BLOCK_M 64/128）、D2 自适应 nextn、D3 接受率
- [!] 已排除：器件规格（xiaotu-sglang README §4 实测 FP8 703 TFLOPS / BF16 1.27–1.30 TB/s）、
  Triton fp8 路线（74 TFLOPS + 非法访存）、MegaMoE 未开（R12 默认开，R11→R12 -13.8%）、
  HBM 带宽受限（D3：平台 330 GB/s = 1/4 峰值）
- [!] 口径：`bench_p7.py` 默认 eager（ENFORCE_EAGER=1），`bench_bs_sweep.py` 默认 Graph（=0）——
  两套数字不可直接对比；R12 记录的 40L 算子数字是 Graph 口径（18.57 对 18.78 吻合）

## 当前轮次（2026-12-11）：计划阶段 —— 已完成

- [x] T0.1 项目建立与事实基线（`AGENTS.md` §1：上游/平台/资产）
- [x] T0.2 上游只读扫描 ×2（qwen4 路由）：`docs/scan/CUDA_DEPS_SCAN.md`（220 行）、`docs/scan/ARCH_MAP.md`（247 行）
- [x] T0.3 worker32093 探针：家目录/容器/Python/磁盘/GPU（结果并入 `PLAN.md` §2.3）
- [x] T0.4 Carbon 规划（gemini_carbon_plan，plan-20261211-130739）→ 落盘 `PLAN.md`（P0–P7、PRB-01…11、RSK-01…06、T1–T18）
- [x] T0.5 待用户决策 4 项（`PLAN.md` §9）→ 已提问，等待回答

## 当前轮次（2026-12-11 开工）：P0 第一批

- [x] T1（fast/qwen4，子代理 t1-workspace，2026-12-11 完成）：worker 侧工作区 + 独立容器 + venv + 分支 `musa-port` + `scripts/env_musa.sh` + `scripts/guard_gpu.py`
      判据：容器内 `source env_musa.sh && guard_gpu.py && git branch --show-current` 全过；python 指向 venv —— 全过，输出见 `notes/T1_EXEC_LOG.md` §7
      备注：容器 `deepinfer-musa`=01d5768a6fa6（mthreads runtime、ipc=host、net=host、**seccomp=unconfined**——docker 20.10.8 默认 seccomp 拦 clone3，A3）；venv 为 `--without-pip`（镜像缺 ensurepip，pip 回退系统 26.3，A2）；选定卡集合 0–7；提交 a00e428@musa-port；异常清单 A1–A5 见 `notes/T1_EXEC_LOG.md` §8
- [x] T2（fast/qwen4，子代理 t2-py-torch-probe，2026-12-11 完成）：PRB-01/02/10 探针 → `docs/musa/PROBE_PY_TORCH.md`
      判据：探针 exit 0；报告 93 行、脚本 140 行；提交 ddeb0fc@musa-port（单提交）
      备注：239 .py——PEP695 `class X[T]` 语法错 2 文件（environ.py:31、model_executor/utils.py:66）+ typing.Self×4→typing_extensions；torch 符号 150 缺 4（torch.npu.*×3、torch._C._accelerator_setAllocatorSettings）+ pytree/utils.pytree/scaled_mm 缺→deepinfer/musa_ops/torch_compat.py；21 包缺 7：阻塞=einops/posix_ipc/pyzmq/tilelang/tile-kernels，条件=xgrammar，非阻塞=orjson；版本差异 8（numpy 1.23.5≠2.3.5 最关键）
- [x] T3（normal/deepseek，子代理 t3-musa-runtime-probe，2026-12-11 完成）：PRB-03…09 + **PRB-12（拓扑/MCCL 延迟，8 卡授权后新增）** 探针 → `docs/musa/PROBE_REPORT.md`（256 行）+ `scripts/probes/probe_runtime_{a,b,c}.py`
      判据：8 条全有实测/源码结论 —— 达成（8/8）；PRB-12 钉死 TP 线 —— 达成，结论见下
      备注：
      - 状态：PRB-03【需绕行】PRB-04【需绕行】PRB-05【需绕行】PRB-06【通过】PRB-07【需绕行】PRB-08【需绕行】PRB-09【需绕行】PRB-12【需绕行】
      - 提交：f121d5b（脚本+报告 wave1）、0af6973（PRB-12 矩阵+拓扑+TP 决策）@musa-port；lead 镜像已 rsync 同路径
      - PRB-12 AR 中位数（µs，100 次/cell）：world2 65.8 / 76.0(*64K:63.9*)、world4 76.0 / 70.8 / 72.7 / 130.5、world8 131.0 / 108.5 / 127.9 / 224.0（载荷 5K/64K/256K/1M）
      - 拓扑实测：`mthreads-gmi topo -m` 8 卡两两 **MT2** 全互联（NUMA0:GPU0–3，NUMA1:GPU4–7），非 PCIe 环；world8/world4 AR 比 1.72
      - **TP 决策（源码）**：DeepInfer 无 tensor parallel，`ParallelConfig` 只有 DP/CP/EP/engram（`config.py:150-180`），world=CP×DP；
        "TP=8" ⟺ CP=8 或 DP=8。decode 主路径是 DeepEP all-to-all（`v4_modules/mlp.py:578/604`，每 MoE 层 1 对 ⇒ 43 层 = 86 次/步），
        all_reduce 只在 DP>1 出现 1 次/步（`llm_engine.py:677`）⇒ **AR 延迟不是 TP 线的主导变量，8 卡门禁 = DeepEP 等价物的 all-to-all 延迟**
      - 回退判据：EP8/EP4 每步通信 > 1.5× ⇒ 回退 4 卡；AR 口径已越过（1.72），但 all-to-all 同比例性**未核实**（deep_ep 不可导入）
      - 遗留（下一轮）：① `probe_runtime_c.py --op alltoall` 测 MCCL all-to-all；② PRB-05 MUSART IPC `musaIpcOpenMemHandle` 一律 rc=1（MUSA_ERROR_INVALID_VALUE）
        且失败后污染进程设备上下文 ⇒ 必须走 POSIX shm + pinned H2D，禁止探测式调用；③ `platform.py:71/83-90`（cudart/ProcessGroupNCCL.Options）与
        `parallel_state.py:186` 的 backend 白名单（缺 "mccl"）是 T4 必须改的两处

- [x] T3b（normal/deepseek，子代理 t3b-alltoall-probe，2026-12-11 完成）：**PRB-13 all-to-all 延迟**（world {2,4,8} × {64 KiB…1 MiB}，含每步 86 次串行校验）→ 追加 `docs/musa/PROBE_REPORT.md` §PRB-13（116 行）+ `scripts/probes/probe_runtime_d.py`（136 行）
      判据：EP8/EP4 延迟比出数并按 1.5× 门禁给拓扑结论 —— 达成
      备注：提交 5829b89@musa-port；world=8 全矩阵达成（未降级）；两次独立整轮
      - 单次 all-to-all 中位（µs，载荷 64K/128K/256K/512K/1M）：EP2 71.9/68.5/67.3/69.7/68.9、EP4 78.7/73.2/71.9/71.3/69.3、EP8 82.6/73.7/79.4/78.8/72.0
      - 每步 86 次串行（µs）：EP2 4183/3736/4282/4469/5596、EP4 4607/4257/3965/4134/4448、EP8 **4969/4275/4372/4708/4598**
      - **EP8/EP4 = 0.89–1.23×（逐轮全区间）< 1.5× ⇒ 门禁不触发"钉 4 卡"；建议 EP8 全驻留（EP 组 = 8 卡）**
      - 队列因子全部 <1.0（0.50–0.83），86 次连发无排队/退化；首轮 4000 iter/cell 版（107 s/world）仅作长跑一致性核对
      - 通信预算：EP8 每步 all-to-all = **4.27–4.97 ms**（PRB-12 的 AR 代理 11.27 ms 应被替换）；对单卡线 BS=1 目标步时 62.5 ms 占 ~7%
      - 遗留：DeepEP 真实非均匀 dispatch 与 async 重叠未测（`deep_ep` 不可导入）；建议 `preflight_ep.sh` 判据 128 KiB EP8 步时 ≤ 6.5 ms 且单次 128 KiB ≤ 150 µs
- [x] T3c（fast/qwen4，子代理 t3c-memory-ledger，2026-12-11 完成）：**显存账本**（权重分类 + EP8/EP4/DP2×EP4/CP2×EP4/单卡混合每卡 GiB + KV token 容量）→ `docs/musa/MEMORY_LEDGER.md`（109 行）
      判据：每配置每卡 GiB 与可承载 KV token 数成表；>76 GiB 标不可行 —— 达成
      备注：提交 3a9545b@musa-port，rsync 回 lead。总量 475.24 GiB 对账零偏差（48 分片 header data_offsets 逐张量核对）；
      experts 268.95 GiB（56.6%）+ engram 189.13（39.8%）为两大头；单层 experts 6.724 vs dense 0.158 ≈ 42:1 ⇒ EP 唯一有效轴；
      EP8 = 68.55 GiB/卡（唯一全 GPU 可行，KV ≈ 0.90M tokens）；EP4/DP2×EP4/CP2×EP4 = 126.65 ✗（>76）⇒ EP4 须配专家 CPU（57.73，KV ≈ 2.2M）；
      KV = 8760 B/token（主 fp4 288/ratio + indexer 68）；CP 权重复制、mtp 专家同按 EP 切（均源码推断，MEMORY_LEDGER.md §4 标行号）
- [x] T4a（fast/qwen4，子代理 t4a-deps-inventory，2026-12-11 完成）：5 项阻塞依赖离线获取路径盘点 → `docs/musa/DEP_ACQUISITION.md`（114 行）
      判据：每包三选一结论 + 来源标注；numpy 处置；≤180 行；全程不装包
      备注：提交 874fbfe@musa-port，rsync 回 lead。实测容器 tuna 索引 200（pypi.org 000、厂商源 tilelang/tile-kernels 404）；
      einops/posix_ipc/pyzmq/tilelang(cp39-abi3)/tile-kernels(需 --ignore-requires-python --no-deps；py3.10 ast 140/140 过)/xgrammar/orjson 均有 cp310 wheel；
      numpy 2.3.5 无 cp310 ⇒ 上限 2.2.6（scipy<2.5 兼容、torch/torch_musa 无钉版；全仓 grep 2.x-only 用法 0 命中）；
      tilelang 依赖闭包 `[!]` 未核实；物料：lead s5000-access/wheels_deps + worker ~/s5000（einops 0.8.2 / numpy 1.26.4 / xgrammar 0.1.29）

- [x] T4（normal/deepseek，子代理 t4-shims-deps，2026-12-11 完成）：Python 3.10 语法降级（`class EnvVar[T]`/`Movable[T]` → `Generic[T]`；`typing.Self`×4 → typing_extensions）+ `deepinfer/musa_ops/py_torch_compat.py` 垫片（pytree/scaled_mm/npu stub/xgrammar lazy stub，118 行）+ `requirements-musa.txt` + `.gitignore` + ADR-001 入库 → `docs/musa/T4_DEPS_LOG.md`
      判据：compileall 零报错 / `import einops,posix_ipc,zmq,orjson` ok / p0.sh PASS / 11 项依赖 import 全 ok —— 全过；提交 cf0a68e@musa-port，rsync 回 lead
      备注：numpy 保持 1.23.5（2.2.6 单次尝试后回退：torch 2.9.1 按 numpy2 C-ABI 编译，`from_numpy` 在 1.23.5 下报 "Numpy is not available"，两侧 ABI 都不完整）；xgrammar 与 tilelang 的 apache-tvm-ffi 区间只交于 0.1.12（0.1.16 下 tilelang 抛 ffi.Tensor 重复注册），故 ml-dtypes 0.5.4 与 tvm-ffi 0.1.12 均就地按 1.23.5 重编；tilelang 的 MUSA JIT 运行未测（属 T5）
- [x] P0 门禁脚本（子代理 p0-gate-script，2026-12-11 完成）：`scripts/gates/p0.sh`（76 行）—— 容器内/外双入口均 `P0 GATE: PASS`（exit 0）；负测试（`env -u MUSA_VISIBLE_DEVICES` + 假 guard 桩 ⇒ fail 分支可达，exit 1）
      备注：提交 ae49616@musa-port，rsync 回 lead；MEMORY_LEDGER.md 缺只 warn（T3c 在途）；P0_ENV_SH 钩子仅供负测试桩
- [x] PRB-14（主机零拷贝与 Engram 取行探针，2026-12-11 完成）：`scripts/probes/probe_host_zc/` + `docs/musa/PROBE_HOST_ZC.md`（70 行）—— 提交 `60b75cd@musa-port`，已 rsync 回 lead；实测 `musaHostRegister` 注册后可零拷贝读写（16 MiB 读 473 µs / 写 424 µs），未注册指针必 `rc=700`（`cuda_view_for_write` 直接用于普通 CPU 张量必崩）；Engram 取行（264 B×K）显式 CPU gather+pinned H2D（27.0–32.5 µs）较零拷贝 kernel（60.3–64.9 µs）快 ~2×，决策采用 ② pinned+H2D gather（或 EP8 常驻 GPU）

- [x] T5（normal/deepseek，子代理 t5-platform-musa，2026-12-11 完成）：独立 MUSA 平台层 `deepinfer/platforms/{__init__,musa}.py`（5+63 行，`PlatformMusa`：name=musa / mccl / tilelang_ops_backend=musa / is_gpu=True / `get_distributed_options()->None` / 缺省 `DEEPINFER_ENFORCE_EAGER=1`）+ `platform.py` 最小接线（+21 行：`PlatformEnum.MUSA`、`_is_musa_platform()`+`get_platform()` 分支；`PlatformGPU`/`PlatformNPU` 零改动）+ `__init__.py` so-tag 支持 musa + `device.py`（+20 行：`accelerator_kind()->"musa"`、`get_bf16_tflops_limit()->397.0`、`is_sm_major_10()->False`）+ `parallel_state.py` 白名单加 `"mccl"`
      判据：`DEEPINFER_ACCELERATOR=musa` ⇒ `musa mccl True`；`musa 397.0 False`；回归（未设/nvidia/ascend 三行见 T5 报告）`nvidia` ⇒ `PlatformGPU`/nccl；`python3 -m py_compile` 零报错 + `p0.sh` PASS；提交 `ddfbbb5@musa-port`，rsync 回 lead
      备注：本环境 `torch.cuda.is_available()` 为 False ⇒ musa 走 `importlib.util.find_spec("torch_musa")`+`torch.musa.is_available()` 自动探测（未设 `DEEPINFER_ACCELERATOR` 时得到 `PlatformMusa`，见回归说明）；本机 `musaHostRegister` 无 Python 绑定且 `torch.cuda.cudart()` 为 None ⇒ pin/unpin 继承 `Platform` 的 no-op（显式 pinned 张量才是 PRB-14 路径），未引入 `import deep_gemm/tilelang/deep_ep`
- [x] EP 前置门禁（子代理 preflight-ep-gate，2026-12-11 完成）：`scripts/gates/preflight_ep.sh`（88 行）—— PRB-13 判据（128 KiB 单次中位 ≤150 µs；step86 每步 ≤6.5 ms；全载荷单次中位 ≤250 µs），探针真实接口为 env `WORLDS=8` + `--op`（无 `--json`，stdout 正则解析兜底）—— 容器内/外双入口均 `EP PREFLIGHT: PASS`（exit 0，实测 128 KiB 单次 66.8–76.2 µs、step86 每步 4992.7–5095.1 µs）；负测试 `EP_SINGLE_MAX_US=1` ⇒ `EP PREFLIGHT: FAIL`（exit 1）
      备注：提交 9b6383b@musa-port，已 rsync 回 lead；阈值 env 可覆盖（EP_128_MAX_US / EP_STEP86_MAX_MS / EP_SINGLE_MAX_US），默认值即验收值
- [x] T6（2026-12-11 完成）：MUSA `deepinfer._C` 运行时适配层 `csrc/musa/{musa_utils.hpp,musa_utils.cpp,graph_timer_musa.cpp}`（41 / 138 / 119 行，≤160 行）；`alloc_tensor`（`musaMalloc`/`musaFree` + `kPrivateUse1`）、`export_ipc_tensor`/`import_ipc_tensor`（禁调 `musaIpc*`，显式抛 `RuntimeError` 指向 POSIX shm + pinned H2D）、`cuda_copy_async`/`get_current_stream`、`host_register`/`host_unregister`/`host_register_last_error`（带 4 GiB 阈值与 rc 透传）；`graph_timer` 复用上游 `graph_timer.hpp`/`pybind.cpp`（`supported()->False`，`EventHandle` 外层计时正常，`capture_external=True` 及 `EventRecordNodeHandle` 安全抛 `RuntimeError`，`GraphHandle.get_event_record_nodes()->[]`）；容器内 `mcc -std=c++20 -D_GLIBCXX_USE_CXX11_ABI=1` 编译 `_t6_musa_c.so`（384K）+ Python 导入与实测全过；原 CUDA 文件 `git diff` 为空；提交 `2b2fd23@musa-port`，已 rsync 回 lead
- [x] PRB-15（主机 pinned 内存用法探针，子代理 prb15-pinned-mem，2026-12-11 完成）：`scripts/probes/probe_pinned.py`（139 行）+ `docs/musa/PROBE_PINNED.md`（99 行）—— 提交 `08f64e3@musa-port`，rsync 回 lead；原始输出 worker `notes/probe_pinned_{sem,bw}.log`
      实测：`Tensor.pin_memory` 签名缺省 `device='musa'` = 目标加速器（返回 cpu + is_pinned=True，不搬位；`device='cpu'` ⇒ `RuntimeError: CPU device type not an accelerator.`）；`torch.musa.pinned_memory/is_pinned/pin_memory` 均不存在；ctypes `musaHostRegister`（numpy/bytearray，flag 0）rc=0、就地注册 ΔRSS≈0 且 is_pinned=True，H2D 16 MiB 50.4 GB/s 与 torch-pinned 打平（332.6 vs 333.8–335.6 µs）、1 MiB 反慢 25%（95.3 vs 76.2 µs）；torch pinned 分配器一次性池 ~1.3 GiB
      建议：`PlatformMusa.pin_host_memory/unpin_host_memory` 以 ctypes libmusart 落地（PROBE_PINNED.md §3.1 代码片段）⇒ `shared_memory.py:119` 由 pageable 6.3–16.3 GB/s 提至 ~50 GB/s；engram 取行维持 PRB-14 ②（`index_select`+`.to()`，两层 54–73 µs ≈ 62.5 ms 步时 0.09–0.12%）；未核实：GiB 级注册耗时/fork 后注册态/is_pinned 翻 True 机制/hostreg 小载荷慢因
- [x] T5b（子代理 t5b-pin-impl，2026-12-11 完成）：`PlatformMusa.pin_host_memory/unpin_host_memory` 由基类 no-op 改为 PRB-15 §3.1 实现 —— `deepinfer/platforms/musa.py`（净增 30 行：模块级 `_musart()` 惰性单例 `ctypes.CDLL($MUSA_HOME/lib/libmusart.so)`（缺省 `/usr/local/musa`）+ `musaHostRegister/musaHostUnregister` argtypes；`__init__` 加 `self._pinned` set 防重复注册/注销；rc≠0 ⇒ `logger.warning`（rc+nbytes / rc+ptr）返回 False，不抛异常；无 atexit，页注册随进程回收）+ `.gitignore` 一行通配 `scripts/probes/t5_*.py`（T5 遗留探针不提交）—— 提交 `2b62f03@musa-port`（musa.py 34+/4−，`.gitignore` +1），rsync 回 lead
      判据：`pin_host_memory(1 MiB uint8)` ⇒ True 且 `t.device`=cpu（`torch.musa.is_pinned` 不存在 ⇒ 打印 `no is_pinned`）；16 MiB H2D 中位 20 次 pinned 345.9 µs（48.5 GB/s）vs pageable 1051.1 µs（16.0 GB/s）= 3.04×（探针 `scripts/probes/t5_h2d_bench.py`，未跟踪，已 rsync 回 lead）；重复 pin ⇒ True、重复/外来 ptr unpin ⇒ False、`t.is_pinned()` pin 后 unpin 翻 False；`p0.sh` PASS
- [x] T7a（子代理 t7a-stdlib-abi，2026-12-11 完成）：mcc⇒libstdc++ ABI 分歧诊断（只读探针，不改仓库代码）—— libtorch_cpu defined `at::_ops::scalar_tensor::call` mangle `…ESt8optional…`（libstdc++），libc++ 恒 `NSt3__1` ⇒ 分歧根因钉死；`mcc -stdlib=libstdc++`（选中 GCC 11 `/usr/include/c++/11`，rc=0）下最小 TU undef 符号与 libtorch_cpu **逐字匹配**，`-ltorch_cpu -lc10 -lpython3.10` 链接 rc=0 + 运行 `OK numel=1`；libstdc++ 11 无 `<format>`（需 GCC 13）但 torch 自带 fmt 11.2.0（`-DFMT_HEADER_ONLY` 实测编译+运行 rc=0）⇒ 推荐路线 a（`MUSA_STDLIB_FLAGS`→`-stdlib=libstdc++` + `<format>`→fmt，触 log.hpp/scheduler.hpp 2 文件 ~6 处）；路线 b 只消一半分歧（g++-13 缺、`csrc/musa` 调 `torch::` 仍发 `NSt3__1`）、路线 c 无增量编译器 ⇒ 落盘 `docs/musa/T7A_STDLIB_ABI.md`（59 行）—— 提交 `3bba2e7@musa-port`，rsync 回 lead
- [x] T7（2026-12-11 重跑完成）：修复 `deepinfer._C` stdlib ABI 分歧并跑通 MUSA 构建链 —— 提交 `81cf1a9@musa-port`，已 rsync 回 lead
      - libstdc++ 路线：`setup.py` MUSA 分支改用 `-stdlib=libstdc++` + `-DFMT_HEADER_ONLY`、删 `_prepare_libcpp()` / `shim.cpp` / `-lc++`，并修正 `TORCH_EXTENSION_NAME="_C"`；`DEEPINFER_ACCELERATOR=musa bash build.sh` 全量编译链接通过（`deepinfer/_so/musa-x86_64/_C.cpython-310-x86_64-linux-gnu.so`）
      - `<format>` 处置：`log.hpp` 仅含 `#include <format>`（GCC 11 无此头），采用方案 b 最小编辑 `csrc/utils/log.hpp`（`__has_include(<format>)` + `__cpp_lib_format >= 201907L` 保留原路径，否则回退 torch 内置 `<fmt/format.h>` 为 `_difmt`）与 `csrc/engine/scheduler.hpp`（3 处 `std::format`→`_difmt::format`）
      - 验收摘要：`import deepinfer._C` 成功导出 `['cuda_utils', 'engine', 'graph_timer']` 且**无 `undefined symbol`**；`engine` 40 符号；`p0.sh` ⇒ `P0 GATE: PASS`；注：`alloc_tensor(4096)` 裸跑报未注册 `PrivateUse1HooksInterface`、先 `import torch_musa` 后输出 `musa:0 4096`；`graph_timer` 仅绑 `['EventHandle', 'EventRecordNodeHandle', 'GraphHandle']`（无 `supported()` 属性）
- [x] T8（子代理 t8-cuda-bridge，2026-12-11 完成）：`torch.cuda.*` 透明桥接 + 模块级导入副作用修复 —— `deepinfer/musa_ops/torch_cuda_bridge.py`（147 行，`install()` 幂等、记 `_INSTALLED`：`CUDAGraph` 包装 `MUSAGraph`（吞 `keep_graph=`）/ `graph` / `is_current_stream_capturing` / `cudart()` 代理（`cudaHost*`→`PlatformMusa.pin_host_memory`，PRB-15，其余 `AttributeError("not supported on MUSA: …")`）/ `get|set_sync_debug_mode` 进程级桩 / `Stream.cuda_stream`）+ `PlatformMusa.on_activate()`（`__init__` 末尾调用，不动 `deepinfer/__init__.py`）+ `ve/schema.py` 模块级 `torch.cuda.Event()` 改惰性（首次 defer 时建 `torch.musa.Event`）+ `tests/musa/test_torch_cuda_compat.py`（97 行，10 passed / 1 skipped）—— 提交 `23747aa@musa-port`，rsync 回 lead
      - 除 PRB-04 的 4 个缺口外实测还有 3 个：`torch.cuda.Event()`/`Stream()` 也走 dummy base（它们的 `__new__` 在 `__dict__` 里），`current_stream()/default_stream()/set_stream()` 走缺失的 `torch._C._cuda_*`，`torch.cuda.graphs.is_current_stream_capturing`（`timer.py:123` 用）全缺；均已一并桥接
      - 验收：`pytest tests/musa/test_torch_cuda_compat.py -v` ⇒ 10 passed, 1 skipped（`worker.base` 跳因 `No module named 'deep_ep'`，非 `_C`）；`bash scripts/gates/p0.sh` ⇒ `P0 GATE: PASS`；`keep_graph=True` 通过，但 `MUSAGraph` 无 `keep_graph` 语义（exec 仍在 `capture_end` 实例化），`raw_cuda_graph`/`instantiate` 为包装层空操作

- [x] NV 契约抽取（子代理 contract-spec，2026-12-11 完成）：flash_mla / deep_gemm / tile_kernels / deep_select / deep_ep 五包「NV 契约」规格 —— 新增 `docs/musa/CONTRACT_SPEC.md`（141 行、87 表格行）；契约全从调用点静态抽取（上游 `8b16149`，`model_executor/` + `worker/`），每符号带签名/实参/返回/调用点 文件:行，无证据标「未核实」，不按 CUDA 版 API 记忆补全；符号数 flash_mla 4 / deep_gemm 30 / tile_kernels 22 / deep_select 1 / deep_ep 10（含各类最小方法集）；含替身实现顺序建议（引 PRB-09 §9.2 十必经入口，交集 #8 `per_token_cast`、#9 engram 三件、#10 `apply_rotary`，另 §9.1 `set_token_alignment`）与「契约未定」清单 —— 提交 `4c71171@musa-port`，rsync 回 lead
- [x] T9（子代理 t9-patch-imports，2026-12-12 完成）：`patch_imports` 模块劫持框架 + `deep_select`/`deep_ep` MUSA 替身 —— `musa_ops/patch_imports.py`（115 行：`register`/`unregister`/`patch_attr`/`active`/`install_shims(force=)`，`builtins.__import__` 钩子只改全局名、`find_spec` 为 None 才替换，`force` 免 `on_activate` 内递归）+ `shims/deep_select_shim/`（包：`interface.py` 供 `deep_select.interface`，实现 81 行）+ `shims/deep_ep_shim.py`（212 行）+ `platforms/musa.py` 接线 1 行（`install_shims(force=True)`）+ `tests/musa/test_shims.py`（134 行）
      备注：**`worker.base` 仍未可 import** —— 任务验收命令原样执行仍报 `No module named 'deep_ep'`（import 不会触发平台激活 ⇒ `install_shims` 不跑）；手动装替身后下一个缺包是 `deep_gemm`（`worker.base:27 → userbuffer.py:8`），属 T10。验收：`pytest tests/musa/test_shims.py -v` ⇒ 13 passed；`p0.sh` ⇒ PASS；提交 `4b8218e@musa-port`，rsync 回 lead
      未核实/未实现：`deep_ep` EP>1 仅 `gloo` 2 进程验过路由（`all_to_all_single` 按 expert→rank 直通，未用 mccl、未做 fp8 dispatch/overlap/SM 预算）；`deep_select.topk` 的 tie-break/`sorted` 方向上游无证据，按 `(-value,-index)` + 降序 + NaN 最高实现（`torch.topk` 实测 266/300 顺序不符、112/300 并列集不符，故不采用）；`deep_ep_shim.py` 227→212 行仍逾 150 行上限（6 类 + 3 模块函数）
- [x] T9b（2026-12-11 完成）：engram 主机表 + hash 取行替身 —— 新建 `deepinfer/musa_ops/shims/engram_buffer.py`（171 行：`HostEngramBuffer` + `pack_ue8m0_sf`/`unpack_ue8m0_sf` + `register(registry)`）、`deepinfer/musa_ops/engram_loader.py`（122 行：safetensors 流式分片加载）、`tests/musa/test_engram_gather.py`（117 行）；4 passed（bitwise 逐字节一致 + `min_cos=1.00000000`；K=8/16/32/64 hook 中位延迟 `57.13–60.32 µs`，fetch+hook `119.21–129.30 µs`）；`--dry-run` 报告全表 `188.83 GiB` / 1/8 分片 `23.60 GiB`，L1 1/8 真表（`11.80 GiB`）流式加载 `2.725 s`（`4.65 GB/s`，`peak_rss=31256.8 MiB`，`pinned=[True]`）；`p0.sh` PASS（`git-tree clean`）—— 提交 `f9e2e58@musa-port`，rsync 回 lead
- [x] T9c（2026-12-12 完成）：`import deepinfer` 即激活 MUSA 替身 + engram_buffer 去重 + 测试解耦 —— `deepinfer/__init__.py` 末尾加 11 行激活块（仅 `DEEPINFER_ACCELERATOR=musa` 时 `install_shims(force=True)`，`try/except` 失败只 `logging.debug`，不 import torch）⇒ `import deepinfer.worker.base` 不再依赖 PLATFORM 激活，报错止于 `No module named 'deep_gemm'`（`userbuffer.py:8`，T10 范围；`deep_ep`/`deep_select` 替身已生效）；删顶层重复副本 `musa_ops/engram_buffer.py`（与 `shims/engram_buffer.py` 逐字节相同、全树零引用，未留再导出）；`shims/__init__.py` 补成 8 行包初始化（docstring，无 eager import，非 musa 环境零影响）；`test_engram_gather.py::test_register_and_api_contract` 弃 `caplog`，改断言 `_warned_tma` 实例标志翻转 + 2 个 hook 可调用；验收：`pytest tests/musa -q` ⇒ 27 passed, 1 skipped（两文件同进程）；`p0.sh` ⇒ PASS —— 提交 `39311e3@musa-port`，rsync 回 lead
- [x] T10a（2026-12-12 完成）：`deep_gemm` MUSA 参考替身 —— 新建 `deepinfer/musa_ops/shims/deep_gemm_shim.py`（257 行 ≤260，覆盖 `CONTRACT_SPEC.md` §2 全部 30 符号 + `cublaslt_gemm_nt` 别名 + `register(registry)`，三档：完整参考 8+1 / 占位 11（含 5 处 `NotImplementedError`） / 探针与缓冲 11）与 `tests/musa/test_deep_gemm_shim.py`（127 行 ≤140，含非连续 scale 切片回归）；GPU 1 `pytest tests/musa/test_deep_gemm_shim.py tests/musa/test_shims.py -v` ⇒ 18 passed（5+13）；3 形状 micro bench（`M=1/8/512, N=7168, K=5120`，25 次中位，全部先过双输入 cos 对拍）bf16 = `133.12 / 143.79 / 182.28 µs`（`0.55 / 4.08 / 206.17 TFLOPS`，达 397 上限 `0.14% / 1.03% / 51.93%`）、fp8 = `660.36 / 733.32 / 858.73 µs`（`0.11 / 0.80 / 43.76 TFLOPS`，达 703 上限 `0.02% / 0.11% / 6.23%`）；commit `a70a5fa@musa-port`（worker `mccuseradmin`，仅两新文件），已 rsync 回 lead
- [x] T10b（2026-12-12 完成）：`flash_mla` MUSA 参考替身 —— 新建 `deepinfer/musa_ops/shims/flash_mla_shim.py`（303 行 ≤320，覆盖 `CONTRACT_SPEC.md` §1 全部 4 符号：`flash_mla_sparse_fwd`、`flash_mla_with_kvcache`（paged `block_table`+变长 `cache_seqlens` + 稀疏物理 slot `indices` + V4.1 FP8 `uint8` 528B/tok + `extra_k_cache` + `attn_sink` + MQA/GQA）、`fused_norm_rope_attn_rope_cast`（`.prefill`/`.decode`/`.permute_q_b_proj`/`.permute_wv_proj`）、`flash_mla_interface.FlashMLASchedMeta` + `register(registry)`；修复 MUSA `max(-inf)=-FLT_MAX` 导致的 `seqlen=0` NaN 坑）与 `tests/musa/test_flash_mla_shim.py`（151 行 ≤160）；GPU 1 `PYTHONPATH=. python3 -m pytest tests/musa/test_flash_mla_shim.py tests/musa/test_shims.py -v` ⇒ 18 passed（5+13）；micro bench（25 次中位，先过 `cos >= 0.9999999` 对拍）bf16 decode `bs=1/4/8 × kv=4K/32K` = `1207.48–8865.12 µs`（`3.58–30.40 GB/s`，`0.28%–2.36%` vs 1287.5 GB/s）、V4.1 FP8 `bs=1/4K, bs=8/32K` = `1483.88 / 10883.16 µs`；commit `c9a8da7@musa-port`（worker `mccuseradmin`，仅两新文件），已 rsync 回 lead
- [x] T11a（2026-12-12 重跑完成）：`tile_kernels` 必需子集（quant/swiglu/moe_topk_gate/apply_rotary/config）MUSA 替身 —— 新建 [tile_kernels_shim.py](file:///root/lvllm/repos/deepinfer-musa/deepinfer/musa_ops/shims/tile_kernels_shim.py)（297 行 ≤300）与 [test_tile_kernels_shim.py](file:///root/lvllm/repos/deepinfer-musa/tests/musa/test_tile_kernels_shim.py)（155 行 ≤160），并在 [patch_imports.py](file:///root/lvllm/repos/deepinfer-musa/deepinfer/musa_ops/patch_imports.py)（+6 行）调用 `tile_kernels_shim.register(..., force=True)` 强覆写已安装的 `tile_kernels.{quant,moe,transform,config}`；最小复现证 MUSA 设备侧 fp8 量化与 CPU 0 bit 差异（`0/4096`）⇒ 保留纯 GPU 路径；与真包 `tile_kernels.torch.{cast,swiglu,topk,rope}` 及 `quant.common.{get_sf_shape,cast_epilogue}` 对拍全绿（`test_tile_kernels_shim.py` 9 passed、`test_shims.py` 13 passed、`quant.__file__` 指向替身、`p0.sh` PASS）；commit `9e2ec2e@musa-port`（worker `mccuseradmin`），已 rsync 回 lead
- [x] T11b（2026-12-12 完成）：`tile_kernels.{mhc,engram}` MUSA 替身 —— 新建 [tile_kernels_mhc_shim.py](file:///root/lvllm/repos/deepinfer-musa/deepinfer/musa_ops/shims/tile_kernels_mhc_shim.py)（266 行 ≤300，覆盖 mhc 8+1 内核与 engram 3 入口）与 [test_tile_kernels_mhc_shim.py](file:///root/lvllm/repos/deepinfer-musa/tests/musa/test_tile_kernels_mhc_shim.py)（154 行 ≤160），并在 [patch_imports.py](file:///root/lvllm/repos/deepinfer-musa/deepinfer/musa_ops/patch_imports.py)（+6 行）调用 `tile_kernels_mhc_shim.register(..., force=True)` 强覆写 `tile_kernels.{mhc,engram}` 及其 `*_kernel` 子模块；与真包 `tile_kernels.torch.{mhc,engram}` 对拍全绿（14 passed in 15.36s，`m.__file__`/`e.__file__` 指向替身，`p0.sh` PASS）；commit `641c9aa@musa-port`（worker `mccuseradmin`），已 rsync 回 lead
- [x] PRB-16（tilelang MUSA 目标探针，子代理 prb16-tilelang-musa，2026-12-12 完成）：`scripts/probes/probe_tilelang_musa.py`（246 行；每 target 变体置子进程以捕 SIGABRT）+ `docs/musa/PROBE_TILELANG_MUSA.md`（44 行）—— 结论 **B：tilelang 0.1.15 无 MUSA 目标**：`determine_target("musa")` / `{"kind":"musa"}` ⇒ AssertionError（`backend/target.py:92-108`）；detector/normalizer 注册表仅 cuda/hip/ascend/metal（+asc/cutedsl）；`musa|mtgpu|mp_31` 全包 1137 .py **0 命中**、lib/*.so strings 无 musa；TVM kinds 无 musa；`target="cuda"` 与 `TILELANG_DEFAULT_TARGET=cuda` ⇒ SIGABRT rc=-6（"cudart symbols not found"，串在 libstub_cudart.so；`CUDA_HOME=/usr/local/musa` 不救）；`auto` ⇒ ValueError 无 detector；llvm 兜底亦断（缺 `target.build.llvm` + T.gemm fragment 布局推断失败）⇒ 7 变体零产物、与 torch 对拍 N/A；`tilelang_ops/musa/` 目录缺失（`platforms/musa.py:43` backend="musa" ⇒ `ops.py:15` ModuleNotFoundError）；cuda/ 30 文件中 18 显式 `target="cuda"`、10 无 target（跟随 env）；PRB-09 §9.2 十必经入口 #1–#7 走手写替身、#8/#10 已由 T11a、#9 已由 T11b 覆盖 —— commit `6389f15@musa-port`（worker `mccuseradmin`），已 rsync 回 lead；原始日志 worker `notes/probe_tilelang_ops_musa.log`
- [x] T11c（2026-12-12 完成）：`deepinfer/model_executor/layers/tilelang_ops/musa/` 第三后端 —— 新建 [__init__.py](file:///root/lvllm/repos/deepinfer-musa/deepinfer/model_executor/layers/tilelang_ops/musa/__init__.py)（8 行）、[core_ops.py](file:///root/lvllm/repos/deepinfer-musa/deepinfer/model_executor/layers/tilelang_ops/musa/core_ops.py)（252 行）、[kv_ops.py](file:///root/lvllm/repos/deepinfer-musa/deepinfer/model_executor/layers/tilelang_ops/musa/kv_ops.py)（293 行）、[stubs.py](file:///root/lvllm/repos/deepinfer-musa/deepinfer/model_executor/layers/tilelang_ops/musa/stubs.py)（53 行）与 [test_tilelang_ops_musa.py](file:///root/lvllm/repos/deepinfer-musa/tests/musa/test_tilelang_ops_musa.py)（138 行 ≤140）；实现 PRB-09 #1–#7 全部 11 个 `*_tl` 工厂纯 torch 参考实现（含 `.pass_configs = {}` 与 `float8_e4m3fn` uint8 视图散射规避 MUSA `IndexMusa` 缺失），其余 32 个 CUDA 导出名以惰性 `KernelUnavailableError` 占位且不导入 `tilelang`；实测 `ops._pkg.__file__` 指向 `musa/__init__.py`、`PYTHONPATH=. python3 -m pytest tests/musa/test_tilelang_ops_musa.py -q` ⇒ `10 passed in 15.09s`、`p0.sh` ⇒ `P0 GATE: PASS`；commit `d88acc5@musa-port`（worker `mccuseradmin`），已 rsync 回 lead
- [x] T12b（2026-12-12 完成）：EP8 混合权重驻留层（专家在卡 + engram 在主机）—— 新建 [hybrid_weight_loader.py](file:///root/lvllm/repos/deepinfer-musa/deepinfer/musa_ops/hybrid_weight_loader.py)（256 行 ≤260：`MusaHybridWeightLoader` 分片规划 / safetensors 逐张量流式加载保持 fp4 `int8` 与 `float8_e8m0fnu` 原始字节 / `engram_loader`+`HostEngramBuffer` / 74 GiB 显存护栏 / `DEEPINFER_MUSA_DEBUG_LAYERS` / `--dry-run` / `verify_samples`）、[model_loader.py](file:///root/lvllm/repos/deepinfer-musa/deepinfer/model_executor/model_loader.py) 钩子（+9/−3 行，不动 NV/Ascend）、[test_hybrid_weight_loader.py](file:///root/lvllm/repos/deepinfer-musa/tests/musa/test_hybrid_weight_loader.py)（107 行）；dry-run 对账 475.241 GiB / 96,085 张量（每卡 GPU 45.197 GiB [ex-eproj 44.904]，Host 23.604 GiB）；2 层真加载 5.29s（GPU 2.32s / 5.514 GiB + L1 engram 2.97s / 11.802 GiB pinned），12/12 md5 一致；8 卡全量 EP8 并行加载墙钟 52.50s（per-rank 31.17–43.56s，每卡 13,425 张量 / 45.197 GiB / `gpu_alloc` 45.361 GiB / free 79.32→27.26–27.57 GiB / `peak_rss` 48.5 GiB，48/48 样本 md5 一致）；pytest 5 passed、`p0.sh` ⇒ `P0 GATE: PASS`；commit `0b96cfa@musa-port`（worker `mccuseradmin`），已 rsync 回 lead

- [x] T12a（2026-12-12，子代理 t12a-truncated-smoke）：截断配置模型构造与单步前向冒烟（不加载 475 GiB 真权重） —— 新增 [smoke_model_truncated.py](scripts/probes/smoke_model_truncated.py)、[repro_truncated_topology.py](scripts/probes/repro_truncated_topology.py)（最小复现）与 [SMOKE_MODEL_TRUNCATED.md](docs/musa/SMOKE_MODEL_TRUNCATED.md)。**prefill/decode 未跑通**：构造段暴露 11 个断点，9 个已修（torch.cuda 桥接 `_cuda_getDevice/_cuda_setDevice/_cuda_synchronize/_cuda_resetPeakMemoryStats`、`torch.cuda.device()` 与 `DeviceContext` 的 cuda→MUSA 映射、`torch.device("cuda")` 分配点改写、`PlatformMusa.get_distributed_options()`+mccl 预热重绑、PLATFORM 早发布、注册表补 `deep_gemm/flash_mla/flash_attn.cute.interface` + 嵌套名解析、新增 `shims/vit_attn.py` 与 `flash_attn_pkg.py`、`cfg.dummy_visual_encoder` 开关），2 个未修均属上游（① `SharedLayerTopology` 按层号校验且每段单 ratio，截断后无解；② packed-KV 宽度 `head_dim + n_packed_heads*(head_dim-qk_rope_head_dim)` 与 `V4Attention` 的 `q_lora_rank+head_dim` 无法同时自洽）。验收：`pytest tests/musa -q` ⇒ 67 passed；`p0.sh` ⇒ PASS。commit `25cf5f1@musa-port`，已 rsync 回 lead；**T13 前需上游给出截断/缩宽规则**。
- [x] T13（2026-12-12，子代理 t13-first-run）：EP8 首次真权重加载 —— 8/8 rank 完成 `plan_build→materialize→engram_preallocate→load_hf_checkpoint`，`params=1219 ... experts=4280, engram_tables=2`，45.197 GiB/卡 + 23.604 GiB pinned。提交 `e85c431`（WIP：17 个桥接/平台/替身断点），`tests/musa` 与 `p0.sh` 当时均绿。
- [x] T13b（2026-12-12，子代理 t13b-dispatch-contract）：dispatch `do_expand` / `psum` 契约与 grouped GEMM 分段 —— `do_expand=True` 每 `(token,topk)` 一行；`psum = cumsum(bincount(槽位, min_length=本地专家数))`（此前双重 cumsum）；`combine` 撤销展开（EP>1 用 `all_gather_into_tensor`）。新增 `tests/musa/test_ep_dispatch_contract.py`（EP1/EP2 双跑，cos 0.999999），`tests/musa` 71 passed，提交 `ce131c8`、`eddcd29`、`12762b2`。MoE 已在 KV-cache profiling 前向里跑通。
- [!] T13c（2026-12-12，子代理 t13c-engram-cross-rank）：engram 跨 rank 取行**已实现**，门禁**未通过**（同一 STAGE=1 步骤连续 3 次失败，已停手）。映射：hash 是层内全局行号（`make_offsets` 互斥前缀和，`tile_kernels/torch/engram.py:99-117`），分片按 rank 连续块（`engram_parameters.py:27-31`）⇒ `owner = hash // num_per_part`、`local = hash % num_per_part`；远程行经 gloo 孪生组 `all_gather` 取回（engram 组是 `mccl`，`platforms/musa.py:48`，无 CPU 后端；gloo 无 `alltoall`）。`tests/musa` **75 passed**，新增 `test_engram_cross_rank.py`（2 真实 rank，local/remote/mixed 逐字节对拍 + 越界抛 `IndexError`），两个既有红转绿。提交 `33cf855`、`3fc34d1`、`6d89a60`。阻塞：尝试 3 中 8 rank 死 5 个、存活 3 个挂在 gloo 集体（`Connection reset by peer`），卡 1/2/5/6/7 各仍占 73208 MiB（宿主 PID 49427/49428/49431/49432/49433/52431/52439/52468/52477/52487 待授权清理）；死亡 rank 的栈未落到日志，根因未定位。详见 `docs/musa/T13_FIRST_RUN.md` §10。

- [!] T13d（2026-12-12，子代理 t13d-cleanup-rerun）：清理 + 抓栈改造 + 8 卡门禁复跑 —— **门禁未进入**（环境阻塞）。清理：授权的 10 个 PID 与父 49421、轮询 48151 **均已不存在**，未发信号；8 卡显存 0/1/3/4/5/6 = **0.65 GiB**，但 **2/7 卡仍占 72.28 GiB**，持有者是 T13c 尝试 3 遗留的孤儿 `spawn_main` 进程 **55729/55747**（父进程已死、持 8 个 render 节点、`VmPeak≈90.7 TB`）与 `resource_tracker` **54592**，**不在授权清单内，未杀**。抓栈改造：fd 级 dup2 重定向（`deepinfer/logger.py:79` 在导入期绑定 `sys.stdout`，旧 `redirect_stdout` 把 pre-main 死亡的栈丢进无人读取的管道 —— 这就是 T13c「死亡 rank 无栈」的直接原因）+ `PYTHONFAULTHANDLER=1` + `dump_traceback_later(repeat=True)` + `RANKMAP/RANKEXIT/VITALS` 记录；`scripts/t13d_gate.sh` 硬上限 720 s、超时先快照后单个 SIGTERM。复跑 `runner_rc=2`：`need 8 visible cards, got 6 (0,1,3,4,5,6)`（`guard_gpu.py --pick` 剔除 >8 GiB 的卡）。根因判定 **(a) 后端/设备不匹配 + (e) 客户端 exit 不回收**，已排除 (b) OOM（73208/79.9 GiB，守卫 78.4 未触发）、(c) 设备级错误、(d) 未捕获 Python 异常；3 rank gloo 探针显示数据相关 `width_idx` 路径**自协商通过**，证明数据相关尺寸本身不是死因。提交 `6147884`。待用户授权清理 54592/55729/55747 后复跑即可定案。详见 `docs/musa/T13_FIRST_RUN.md` §11。

- [!] T13f（2026-12-12，子代理 t13f-engram-sf）：修 engram sf 设备错配，8 卡门禁**仍未通过**，但题面缺陷**已消除**。**诊断分三层**（每层被上层掩盖）：① 上游 `gather_sf()`（`engram.py:96-101`）过 MCCL 组的 `all_gather_into_tensor` ⇒ sf 必然回设备；② 把 sf 压到主机后，**权重行**同样在 `musa:0`；③ **根因**：`torch.empty(..., pin_memory=True)` 在本 MUSA 构建上**返回 `musa:N` 张量** —— 插桩实测 `alloc-pinned: nbytes=12288204800 raw=musa:0`，卡满后同一调用抛 `OutOfMemoryError` 才落 CPU；同形状在**新进程**里返回 `cpu`，故不能靠启动时探一次判定。**方案 C**（未改上游）：`pack_sf_host` 先 `.to(cpu)` 再打包；`gather_sf` monkey-patch 返回本 rank 主机 sf（原方法留 `_upstream_gather_sf`）；用一次性 `sys.meta_path` hook 在 `v4_modules.engram` 执行完时安装（因 `initialize` **先** `gather_sf` `engram.py:216` **后** `write` `:217`；且 shim 安装期 import 模型包会**破坏同进程 `torch.save`**，系 HEAD 既有缺陷，见 §13.5）；`_alloc_pinned` 拒绝设备驻留的 pin 分配并回落 `torch.empty(cpu)`+`musaHostRegister`；`write` 接受 local/all-gather 两种 sf 形状并强制落 CPU；`fetch` 前置守卫，权重行/sf 行/索引任一不在 CPU 即抛明确错误。**测试**：`tests/musa` **78 passed**、`p0.sh` PASS；新增设备 sf 回归、`_alloc_pinned` 驻留、打包器对拍 3 条用例，原 2-rank local/remote/mixed 逐字节用例两种 sf 形状都跑过。**门禁**（`t13f6`/`t13f7` 两次一致）：`Index should be on GPU device` **0 次**、engram `fetch` 通过；死亡点移到 rank 0 `deep_gemm_shim.py:34 _unpack_sf` 的 `MUSA error: the launch timed out and was terminated`（存活 521.8 s，另 7 rank 为 `mlp.py:614 NonzeroOut MUDNN failed` 的下游后果），两次栈完全一致 ⇒ **独立下游缺陷，非本轮回归**。**阶段 2 未执行**（门禁未过，无 `first_token_latency` / decode `ms/token`）。清理：8 孤儿（`spawn_main`×7 + `resource_tracker`×1，均 `PPID=1`，逐个核对后 `kill`）+ 8 个 `core_*.mudmp`；门禁后未清残留会让 `test_ep_dispatch_contract` 偶发 1–3 红，清理后复跑 78 passed（该文件单跑两次均 7 passed）。提交 `a997a3d`。详见 `docs/musa/T13_FIRST_RUN.md` §13。

- [!] T13j（2026-12-13，子代理 t13j-verify-commit）：把 T13i 的 `deep_ep` 替身改写收口 —— **交换协议收口完成，门禁仍未通过（断点前移到 `fp8_fp4_mqa_logits` 桩）**。① **清噪**：删 `&1`（root 属主 0 B）与根目录 `T13_FIRST_RUN.md` 副本（备份至 `notes/tmp_archive/T13_FIRST_RUN.root_copy.md`），41 个 `notes/.t13*.py` 归档到 `notes/tmp_archive/`。② **交换协议**：EP>1 改为一次 `all_gather_into_tensor` + 本地选取（等长 padded 块、所有 rank 同序、无 tag），修三处缺陷：`_exchange` 只返回本 rank 块（改为返回整块行视图、调用方按 `rank*block_rows` 偏移取对端行）、fp8 `index_select` 不支持（全部改走 `_gather_rows` 的 uint8 别名）、`mine` 未随 `perm` 重排同步。③ **`sum(dim=0)` 语义**：门禁 `--data-parallel-size 0` ⇒ 所有 rank 同批 token、只切专家，该模型下跨 rank 求和无误；设备证据为 8 rank 的 `out[0]` 精确等于 `4*x[0]`、16 个 token 的比值全为 1.00。④ **测试**：world=2 契约 **7 passed**（连跑 3 次）；新增 `tests/musa/test_ep_dispatch_world8.py`（131 行，60 s 外部截止、非均匀路由含末 rank 0 槽位）单独跑 **1 passed + 1 xfailed**（连跑 4 次）；放入 `tests/musa` 全量时 **2 次挂 1 次**（`world=8 did not finish in 60.0s: live=[0,1]`，326 s 返回，形状同 T13h 的 ~520 s 看门狗，定根因列为 T13k）；`tests/musa`（2 卡，排除 3 个缺 `tile_kernels` 的采集错误）⇒ 35 passed/1 skipped/1 xfailed，另有 2 条 HEAD 上同样红的既有失败。⑤ **已知限制**：交换协议不携带 token 身份 ⇒ 仅支持 `DP=0` 共享 batch；`DP>0` 下同编号 token 不可区分（实测 cos≈0.735），以 `xfail(strict=False)` 保留用例。⑥ **门禁 fail-fast**：`scripts/t13d_gate.sh` 加 `GATE_HARD_CAP_S`（缺省 120 s，超时先对每 rank 发 SIGABRT 让 faulthandler 落盘再停）。两次门禁均被 120 s 截断：第 1 次根因是端口 `29560 EADDRINUSE`（上次试跑留下的 10 个 `PPid=1` 孤儿），清理后第 2 次 **rank 0 在 10 s 以 code=1 退出**，栈顶 `deepseek_vl.py:234 → deepseek.py:384 → deep_gemm.fp8_fp4_mqa_logits`，`NotImplementedError: deep_gemm.fp8_fp4_mqa_logits pending T10b/P5`（`deep_gemm_shim.py:271`），8 rank 中 7 个同错 ⇒ **未到 EP>1 dispatch/combine 就已失败，与本轮改动无关**。阶段 2 未执行。清理：孤儿 spawn + 无 `core_*.mudmp`；`t13d_memcheck.py` ⇒ 8 卡 0.59 GiB（`over_1gib=0`）。提交 `3814adc`（gate cap）/`3c17e9a`（shim + world8）/`46fdb5e`（文档 §16）。
- [!] T13k6（2026-12-13，子代理 t13k6-gate-cap）：门禁上限校准并复跑 —— **门禁仍未通过，但失败已与上限解耦（154.4 s 自退，未触发 420/180/240 任一上限）**。① **闸门**（`scripts/t13d_gate.sh`，150 行 / +23）：`GATE_HARD_CAP_S` 120→**420**；分阶段判据 `GATE_LOAD_CAP_S=240`（启动起算、无加载完成标记即停）+ `GATE_FWD_CAP_S=180`（**从 `RANK<N> loading model costs` 出现时重新起算**，前向结束观测点 `Memory profiling results: duration=`）；超时仍先对每 rank SIGABRT 落 faulthandler 再 SIGTERM；`T13_FAULTHANDLER_SEC` 600→120。落地中修掉门禁自身三缺陷：标记串未加引号在 `set -u` 下 `unbound variable` 使监控循环直接退出、同 prefix 残留 `rank*.log` 让监控 `+0s` 就宣布加载完成、加载分支复位导致 `load complete` 每 5 s 重复。桩 runner 生命周期测试覆盖：加载→前向切换、`GATE_FWD_CAP_S=10` ⇒ `runner_rc=124`、残留日志删除、无 unbound。② **复跑**（`T13_LOG_PREFIX=t13k6`）：`load complete at +120s`；8/8 rank `EXIT code=1 wall=154.4s`（`runner_rc=1 timed_out=0`）；单 rank 加载 102.19–107.48 s；profiling 前向已进入（`num_blocks=33`）约 32 s 后失败。栈顶 8 rank 一致：`model_runner.py:511 profile_run → deepseek_vl.py:234 → decoder_layer.py:155 → attn.py:802/:558 → index_attn.py:612/:395/:247`，`assert 0 < topk_blocks <= (p_sum.shape[1]+block_size-1)//block_size` ⇒ `AssertionError`。③ **判定**：该断言**上游逐字相同**（refs HEAD `8b16149` `index_attn.py:213`）⇒ 非移植缺陷；`candidate_topk_blocks=2048 / block_size=8 / index_topk=512` 使 `cross_layer.py:238` 自洽，但本次入口 `max_num_batched_tokens=4096` + CP=8 ⇒ profiling query 宽 512 ⇒ `2048 > ceil(512/8)=64`。⇒ **只改上限拿不到端到端输出**；两次复跑间无可变因素，第 2 次未跑；**阶段 2 未执行**（无 `first_token_latency` / decode ms/token / 输出文本）。④ 清理：第 1 次试跑（10:24:57）的 runner + 8 rank + 8 孙进程按 `cwd=/h/deepinfer-musa` + `spawn_main` 命令行逐个核对后 SIGTERM；门禁后 `t13d_memcheck.py` ⇒ 8 卡 0.59 GiB（`over_1gib=0`）、无 `core*`、无残留。⑤ 待决策（下轮）：CP 感知 `max_num_batched_tokens=32768`（不动 shim）或只放宽 `index_attn.py:247` 并先核下游 `restore_candidate_indices` 宽度语义。提交 `0391665`/`fe3d747`/`bde4267` + 文档 §10（`docs/musa/T13K3_CPU_LOGITS.md`）。
## 门禁脚本约定

- `scripts/gates/p0.sh` … `p7.sh`：每阶段退出判据的 preflight（启动前就失败优于日志报错）。
- 验收由 qwen4 路由独立执行；产出者不自报。
- [!] T13g（2026-12-12，子代理 t13g-vectorize-sf）：向量化 `deep_gemm_shim._unpack_sf` 及替身 ue8m0 解包热点 —— **题面缺陷已消除，门禁仍未通过（断点前移）**。**先量再改推翻前提**：`scripts/probes/bench_unpack_sf.py`（104 行）实测旧实现在 `(24576,40)` 上只有 **0.30–0.34 ms**（不是 >10 s），四个形状 0.21–1.02 ms ⇒ `_unpack_sf` 里既无 Python 循环也无千万次小算子。真缺陷是**本构建 `torch.ldexp` 的数值**：0..255 全码域上 e=0 得 **0.0**（应 2⁻¹²⁷）、e=2..5 逐级错 2 的幂；`exp2`/`pow` 正确；4000 元素 [2⁻⁵,2⁵] 网格 0 处错、5000 元素全码域 16 处错（全在次正规）；host→device 迁移后另有元素得 2⁵ 而非 2⁻¹²⁷。**修法**：新增 `ue8m0_lut()`（256 项 `(arange(256)<<23).view(f32)`，按 device 缓存，语义 = 真包 `quant/common.py:306` 的 `T.reinterpret(sf<<23)`），`deep_gemm_shim._unpack_sf` / `engram_buffer.unpack_ue8m0_sf` / `tile_kernels_shim._unpack_sf` 三处统一走 LUT gather。附带修 **列主序 packed sf 的 `view(uint8)` 硬错**（`stride(-1)!=1` ⇒ 先 `contiguous()`；`t13g` 轮 8/8 rank 报 `must be 1 to view Int as Byte, but got 4096`）。**两个新确认的 MUSA 张量语义**：① `uint8.view(int32)` 保持元素形状（`(1,5,4)`→`(1,5,1)`），打包必须 `reshape(-1,4).view(int32)`；② 逐字节相等的两个设备张量用 `!=` 会假阳性 ⇒ 位级对拍一律 `(a.view(int32)-b.view(int32)).to(int64) & 0xFFFFFFFF`。**测试**：新增 4 条用例（位级等于 LUT / 非 4 倍数与 e=0xFF / 非连续切片 / 列主序回归 / 对拍上游 `weights._ue8m0_to_fp32` 与真包公式 / `(24576,40) ≤ 50 ms` 写死断言，实测中位 **0.033 ms**）；`MUSA_VISIBLE_DEVICES=0,1 pytest tests/musa -q` ⇒ **81 passed**（基线 78+4，105 s）。**门禁**（`t13g` / `t13g2`）：`_unpack_sf` 不再出现在任何栈；`t13g2` 8/8 rank `MUSA error: the launch timed out and was terminated`（rc=702）落在 `attn.py:847 → load_paged_kv_cache.py:107 → tilelang_ops/musa/kv_ops.py:111`，存活 **523.6 s**（T13f 为 521.8 s 落在 `_unpack_sf`）；profiling 前向极小（`num_blocks=33`）⇒ 证据指向队列中已有未完成 kernel，非该调用本身慢；主机 `free -g` available 1963 GB、swap 0，排除内存。阶段 2 未执行。**下一步**：`MUSA_LAUNCH_BLOCKING=1` + 单层前向钉死挂住的 kernel。详见 `docs/musa/T13_FIRST_RUN.md` §14。
- [!] T13h（2026-12-12，子代理 t13h-hang-kernel）：`MUSA_LAUNCH_BLOCKING=1` + 最小隔离定位挂住的 kernel —— **表达式规模不是缺陷，520 s 常数指向 MCCL 看门狗，门禁仍未通过**。① **表达式规模**：门禁实际 `total_k=4096`（`model_runner.py:504 num_blocks=33`；`t13_ep8_entry.py:73-75` 4096/4096/1）、`block_size ≤128`，`dst_valid` 笛卡尔网格 131072–524288 元素（32–128× 输出），`scripts/probes/bench_kv_load.py` 实测 0.29 ms ⇒ **远小于 1e8，不构成本轮超时来源**。② **首个未完成 kernel**：`MUSA_LAUNCH_BLOCKING=1` 跑真实 EP8 入口（`scripts/t13h_launch_blocking.sh`，STAGE=1）⇒ rank0 `wall=525.7s`，Python 栈顶 8 rank 一致为 `deep_ep_shim.py:185 owned = order[dest[order] == _rank(...)]` → `NonzeroOut MUDNN failed` → `what(): MUSA error: launch timed out`；core dump 一律 **stream 61 `imcclDevKernel_SendRecv<ArgsStorage<4096>>`**（其余 rank stream 0 `Command Barrier`），`musaFree rc=702` 照旧。③ **看门狗**：`musaDeviceGetAttribute(0,17)=1`（`MU_DEVICE_ATTRIBUTE_KERNEL_EXEC_TIMEOUT`，`musa.h:707`）⇒ 平台有单次 launch 看门狗；`musa.h:2746-2756` 原文 "further MUSA work will return the same error" ⇒ **`musaFree rc=702` 是结果不是原因**。**520 s 常数：未找到命名默认值**（容器无 `*_TIMEOUT` 环境变量；`DEEPINFER_GLOO_TIMEOUT=14400` s；宿主 `/sys/module/mtgpu/parameters` 只有 `watchdog_timeout_ms=5000` 等，无 520 s 值；core `ExceptionType=ContextSwitchTimeout` 只给 `ccbToken`）；MCCL 默认超时（2.28.9）未暴露。④ **隔离探针失败但可解释**：裸 `torch_musa` 或 `import deepinfer` 后起 MCCL 组，world≥2 一律 `MCCLUtils.cpp:48 invalid usage`（launch blocking 下变 `unhandled musa error`），world=1 正常 ⇒ 引擎之外还有初始化未拆出，**探针不能当 gate 替身**（`scripts/probes/probe_mccl_hang.py` 已记入 docstring）。⑤ **修复**：`kv_ops._load` 的"笛卡尔积 + 掩码 + `nonzero`"改为按 `searchsorted(cumsum(seg_lens))` 逐行算目标行/来源行（O(n)，行序即目标序，抓取后不再 `index_copy_` 过滤）；新增 `test_segment_row_helpers_match_cartesian_form`（4 组形状逐元素对拍旧笛卡尔表单）；最坏形状 bench 旧 0.294/new 0.273 ms（整页），4096 段全散最坏 0.294/0.273 ms。⑥ **测试**：`tests/musa` **86 passed**（81+5 新增；残留进程存在时 `test_ep_dispatch_contract` 3 红，清理后全绿）。⑦ **门禁复跑**（`t13h2`）：`runner_rc=1 timed_out=0`，rank0 `EXIT wall=525.3s`，栈顶移到 `deep_ep_shim.py:185`、8 core 仍为 stream 61 `SendRecv` ⇒ **失败模式与 kernel 未变，存活仍在 520 s 常数**；阶段 2 未执行。清理：两轮各 8 孤儿（`PPid=1`/`cwd=/h/deepinfer-musa`/`wchan=pipe_read`，逐个 kill）+ 16 个 core；`t13d_memcheck.py` ⇒ 8 卡 0.59 GiB。提交 `f5e50dd`/`794016a`/`f6aa696`。详见 `docs/musa/T13_FIRST_RUN.md` §15。
- [!] T13k3（2026-12-13，子代理 t13k3-cpu-logits）：四个 `*_mqa_logits` 入口改为 **CPU/NumPy 参考实现 + H2D 回传**（路线切换，非重试）—— **数值与单测达标，8 卡门禁两次均未通过（失败点已在 shim 之后）**。① **理由**：T13k2 已逐点证明 payload/LUT/scale 各自正确而端到端 cos 0.02–0.70；`AGENTS.md` §2.15 四条设备语义缺陷（`view(float8)` 误读 0xBB–0xF7、float8 `to(int32)` 按值重解释、逐元素拼装保留陈旧内容、`expand`+`reshape` 不广播）使设备侧拼装在当前构建上不可信；先例 `HostEngramBuffer`。② **实现**：`deep_gemm_shim.py` 的 `# T13k3` 段全部主机侧——`_mqa_code_byte`（uint8/int8 值即码，e4m3 容器反向映射到码，NaN→0x7F，逐元素 `tolist()`）、`_mqa_decode`（e2m1 低半字节在前 / e4m3 LUT，ue8m0 `2**(code-127)` 逐码展开）、`_mqa_score`（fp64 `sum_h relu(q@k)·w`）、`_mqa_out`（无效列 `-1e30`，bf16 H2D）。签名/形状/dtype 不变，`get_*_metadata` 仍返回空 int32。③ **paged-sparse 语义修正**：候选 id 是**物理 slot**（`convert_kv_index`，`index_attn.py:533`：`slot = block_tables[k//blk]*blk + k%blk`），块内偏移 f 读 slot `id+f`；旧实现把 id 当逻辑键再经块表映射会读错行，`_mqa_paged(by_slot=True)` 修正，新用例 `test_paged_sparse_physical_slots` 抓到。④ **旁路钩子**（`index_attn.py`，上游算法未改）：`_remember_index_head_dim`（T13k2 已加）、新增 `_remember_paged_block_tables`。⑤ **数值**：新增 `tests/musa/test_mqa_logits_cpu.py` 8 用例全绿（独立参考：码从设备值反推、bf16 权重、fp64 打分），判据 cos ≥ 0.9995 且 max|err| ≤ 1 bf16 ulp（幅度×2⁻⁷）——dense 小 3 seed cos 1.000000/1.000000/1.000000（err/ulp 0.259/0.165/0.370）、dense 中 0.999999（0.489）、sparse prefill 0.999999（0.462）、paged dense 0.999999（0.330）、paged sparse 0.999999（0.424）、paged sparse 物理 slot 0.999999（0.375）。`pytest tests/musa -q` ⇒ **94 passed, 1 xfailed**，唯一红为 `test_ep8_dispatch_and_combine`（world=8 需 8 卡，本轮 2 卡，既有环境约束）。⑥ **性能**（`scripts/probes/probe_t13k3_mqa_perf.py`，T=4096/H=8/D=128/K=4096 dense fp8，3 预热 + 5 计时中位）：整次 **7459 ms** = 主机解码打分 ≈7.4 s（99.7%，其中解码+打分链 5.3 s、`keys[rows]` 花式索引 [4096,4096,128] fp64 ≈17 GB 复制 ≈2.1 s）+ 输出 H2D 24 ms（0.3%）+ 输入 D2H 0.75 ms（0.01%）。拷贝不是瓶颈。⑦ **门禁**（`bash scripts/t13d_gate.sh` 两次，均 120 s 硬上限截断）：存活 120 s / 128.9 s，失败在 `index_attn.py:334 _compute_prefill_p_sum → deep_gemm_shim.py:526 → _mqa_score:486`，`ValueError: shapes (4096,8,2056)->(4096,2056,8) and (4096,32)->(4096,newaxis,32)` ⇒ `weights` 收到 32 行而 `q` 是 4096 行，属**上游 chunking 契约**（`compute_chunk_size` 由 `DEEPINFER_INDEX_ATTN_MEMORY_LIMIT` 推出，本轮 32），与 §2.15 无关。证伪：① shim 的 dense 入口已被真实调用（不再停在 `NotImplementedError` 桩）；② 两次失败栈不同（第 1 次共享键集广播、第 2 次 chunk 权重），说明前一次修复生效后暴露下一层；③ 不是未实现符号。按「同一子步骤两次失败即停」停手，阶段 2 未执行。⑧ **文档/清理**：`docs/musa/T13K3_CPU_LOGITS.md`、登记 `docs/musa/SLOW_OPS_BACKLOG.md` 1 号项（`to-be-GPU-ized` + GPU 化计划 + 降级说明）；删 `tests/musa/test_mqa_logits.py`（依赖设备语义，已由 CPU 用例取代）、`test_t13k3_capture.py`、`.t13k3_dbg*.py`；门禁后无 `core_*.mudmp`、无残留进程。⑨ **下一步**：定位 `index_attn.py:334` 处 `weights[chunk]` 与 `q[chunk]` 长度不一致的上游原因后复跑门禁，再按 backlog 把四入口 GPU 化。
- [!] T13k7（2026-12-13，子代理 t13k7-blase-entry）：CPU logits 改多线程 BLAS + 入口宽度校准 —— **门禁仍未通过（3 次，均未触发上限），阶段 = profiling 前向，栈顶已从断言前移到 flash_mla 的内存墙**。① **A（已交付，`eb6be3d`）**：`deep_gemm_shim` 的四个 `*_mqa_logits` 入口改为 torch CPU 张量打分（`torch.set_num_threads` 32，`q@k^T`→relu→加权→bf16；反量化仍 numpy 逐码表；键集落位未动）；`tests/musa/test_mqa_logits_cpu.py` **8/8**，`tests/musa` 全量 **67 passed / 1 skipped / 1 failed**（既有 `tile_kernels` 缺包）。性能：bench 形状整次 7459–8410 → 1789–4383 ms，打分约 1.7× 提速，**未达 500 ms**——最优 BLAS 形状（(t,h) 折进 M 维，62 ms 对 171 ms）在本构建上要么算错要么返回陈旧缓冲，已在 §11.3 逐条复现并规避。② **B**：`index_attn.py:262` 要求 `p_sum_w ≥ 16384`，而 `compute_chunk_size` 硬上限 8192（`index_attn.py:151`）⇒ 任何入口配置都过不了；关掉上限需 8 GiB p_sum 缓冲，权重驻留后单卡余量 2.69 GiB ⇒ 单卡放不下。入口已改为 32768/32768 + `INDEX_ATTN_MEMORY_LIMIT=5 GiB`（chunk 进 8192 分支），失败点从断言前移到内存。③ **C**：3 次复跑 8 rank 皆 `code=1`，存活 124–126 s，栈顶 `attn.py:860 → flash_mla_shim._run_chunked_attn` **OOM 8 GiB**（`v_g=…reshape(N*H_kv,K,d_v).float()`）；对 `flash_mla_shim` 的分块改造试到 5 层仍未收敛（每层撞上另一条主机缺陷），**已整体回滚到 HEAD**，套件回到 5/5 + 8/8。④ 清理：无 core、8 卡 `max_used_gib=0.59 / over_1gib=0`、无残留 rank；worker home 与 `probe/t13k7` 只留 `dryrun_profile_shapes.py` / `dryrun_index_mem.py` 两个分析工具。⑤ 待决策：改写上游 `candidate_topk_blocks` 语义 / 立项重写 flash_mla 内存有界实现 / 单卡复现断言把宽度与内存墙解耦（见 `docs/musa/T13K3_CPU_LOGITS.md` §14）。
- [x] T13P（2026-12-13，子代理 t13p-fix-index-hook）：`index_attn.py` 的 T13k 钩子 `_remember_candidate_blocks` 原先在 `if schedule_key not in sparse_cache` 块外，缓存命中时 `absolute_candidate_blocks` 未绑定 ⇒ `UnboundLocalError`（HEAD `6f2d00b` 第 316 行）。修法：生产路径在块内、`sparse_cache[schedule_key]` 赋值后记录，并把 ids 按**该 schedule 张量**存档（`_MQA_CAND_BY_KEY`），命中路径在 `else` 内按本调用 `input_metadata.ks` 重新推导后记录；解码路径 `_get_decode_metadata` 同一形态一并移入块内。shim 两个 sparse 入口改走 `_mqa_cand(schedule_metadata)`：先取该 schedule 的存档，未命中回落 `_MQA_CAND`（向后兼容，下游只回传 schedule）。`_remember_index_head_dim` 两处调用点（`_compute_decode_p_sum`、`forward`）本就在无条件执行路径，无需改。回归 `tests/musa/test_index_hook_idempotent.py`（79 行）：修复后 3 passed，旧版同文件 3 failed 且复现 `UnboundLocalError`（`index_attn.py:316`）。
- [x] T13P（deepseek, c8b91e5）：index 钩子 `UnboundLocalError` 修复（生产/命中两路记录 + decode 侧同形态隐患）
- [x] T13N（Neon, 3c1639e）：`max_seqlen_k` 定宽 + `-inf` 填充 + flash_mla 纯 GPU 分块（148 MiB）+ 接线；**profile 前向跑完 layer 0–36**
- [x] T13Q（deepseek-flash + qwen4 验收, 077a2ac/aa1d224）：`tilelang_ops/musa` 的 dflash 族 + 过期测试修正 + 门禁 —— 新增 `musa/dflash_ops.py`（`dflash_input_store_tl` / `copy_dflash_decode_input_tl` / `get_fused_dflash_get_input_tl`，纯 torch 向量化；`stubs.py::_STUB_NAMES` 删同名以免 `ops.py:21` 冲突断言）。**门禁 1（t13q）跑过 layer 37**：8/8 rank `KernelUnavailableError` 计数 0，`profile_run` 越过 dflash 块；存活 `wall=164.8 s`（8/8 一致）。新阻断点在 sampler 阶段（`model_runner.py:511→:294→:348→:244`，`RuntimeError: PyTorch is not linked with support for cuda devices`，来自编译扩展 `_C.engine.prepare_sampler_inputs` 的 `pinned_memory(true)` 分配，`prepare_tensor_input_base.cpp:8`）⇒ **阶段 2 未执行**。测试 `tests/musa/test_dflash_musa.py` 13 passed（变异检查有效）；`test_paged_sparse_with_invalid_blocks` 改为断言负块 id 被排除（`-inf`，非 page 0）⇒ `test_mqa_logits_cpu.py` 8 passed。8 卡 `max_used_gib=0.59`。
- [ ] T13R（下一轮）：`prepare_sampler_inputs` 的 pinned 分配在 MUSA 上的设备错配（`csrc` 侧或 `PlatformMusa` 侧绕行），让 `profile_run` 走完 sampler 进入阶段 2；同轮可捎带 `load_kv_index_tl` 缺口（本轮 profile 未走到）
- [x] T13Q（deepseek, 077a2ac/aa1d224）：`tilelang_ops/musa/dflash_ops.py`（dflash 三算子，13 passed）；**profile 越 layer 37–39**
- [x] T13R（deepseek, f025713/7a0f1d1）：**sampler 入口打通，P4 门禁仍未通过（新阻断点 `fused_sample_tl` 未实现）**。根因两条：① `pinned()`（`prepare_tensor_input_base.cpp`）与 `BlockLoadPlanBuilder::build()`（`block_load_plan.cpp`）用 `TensorOptions::pinned_memory(true)`；② `prepare_sample.cpp:24` `copy_to_default_device()` 用 `get_default_device()`，而 `cuda_utils.hpp:27` 在未定义 `WITH_NPU` 时恒返回 `torch::kCUDA` ⇒ 直接把每个采样 buffer `.to(CUDA)`。证据：改完①后仍抛原错；函数内 `TORCH_CHECK(get_default_device().is_cpu())` 打印 `defdev=cuda`；独立 mcc 探针 `probe/t13r/device_alloc_probe.py` 8 种算术变体全部 `cpu`。修法：新增 `csrc/engine/input_metadata/host_options.hpp`（`get_default_device()=PrivateUse1`、`host_pinned()` MUSA 走 pageable、`host_to_device()` 保 dtype 的 H2D 拷贝），三处调用点改用它；中间版本用 `.to(PrivateUse1)` 通过分配但 sampler 报 `UNKNOWN_SCALAR`，故改 `torch::empty`+`copy_`。重编：`scripts/t13r_rebuild.py`（按 `MusaExtension` argv 只重编 3 TU，39.3 s 编译 + 0.3 s link；`build.sh build` 会全量重编）；`import deepinfer._C` 干净；烟测 `scripts/t13r_smoke_sampler.py` ⇒ `SMOKE OK`（buffer 全在 `musa`，dtype 正确）；`pytest tests/musa -q`（0,1 卡）⇒ **119 passed / 1 xfailed / 1 failed**（`test_ep_dispatch_world8` 既有的 `world=8 did not finish in 60.0s: live=[0, 1]`，非本轮回归）。门禁 2 次（17:38 无 PROMPT、17:46 带 PROMPT；载入 105.96 s、rank 墙钟 165.6–166.1 s）：**8/8 rank 越过 `prepare_sampler_inputs`**（栈中再无该函数、错串零命中），统一停在 `sampler.py:603 _prefill_golden_gen → sampler_utils.py:185 process_sampling → fused_sample.py:94 → KernelUnavailableError: tilelang_ops backend 'musa' has not implemented 'fused_sample_tl'`；`p4.sh` ⇒ `P4 GATE: FAIL`；阶段 2 未执行。**门禁脚本缺陷**：`scripts/gates/p4.sh`（md5 `fa0ce229`）`bash -n` 即失败（内联 python 块引号），判据段从未执行 ⇒ 已把该块抽到 `scripts/gates/p4_text_check.py` 并补 `exit 1`，现能正常输出 PASS/FAIL。清理：无残留进程、无 core；`t13d_memcheck.py` ⇒ 8 卡 0.59 GiB、`over_1gib=0`；`.git/objects` 已 `chown 1002:100`。遗留：真 pin（`musaHostRegister`）未做；`fused_sample_tl` 留待下一轮；`cuda_utils.hpp` 的 `kCUDA` 仅本轮绕过采样路径。rsync 回 lead；`docs/musa/T13R_PINNED.md`。
- [!] T13S（2026-12-13，子代理 t13s-fused-sample）：`tilelang_ops/musa/fused_sample_ops.py` —— **`fused_sample_tl` 已实现，P4 门禁仍未通过（新阻断点在显存预算，未出文本）**。① **实现**（165 行）：工厂与 CUDA 同签名（17 实参、全输出原地写回、`None` 返回）；**RNG 按 TileLang 实际 lowering** —— `T.rng_init(seed, seq)` → `curand_init(seed, seq, 0)`、`T.rng_rand()` → `curand()`，即 **cuRAND Philox4_32_10**（`tilelang/cuda/language/random.py` + `codegen_cuda.cc:5010-5035`），`seq = pos*3 + {采样 0, residual 1, verify 2}`，均匀数 `(u32+1)·2⁻³²`；**过滤按 radix 阈值语义**：`ps = floor(top_p·2³¹)+1`、`ks = vocab+1`（除非 `0 ≤ top_k < vocab`，故 `top_k=0` 不是贪心）、严格 `> thr` 保留、并列按 token 升序补足；`logprobs` 保留集内重归一化、其余 `-inf`；`T≤0` 回退 `argmax`；**reject 分支完整实现**（接受判定、`-1`/被裁 draft 强制拒绝、`max(q-αp,0)` 残差重采、`accept_probs`）。② **本构建缺陷 → §2.15 主机兜底**：μDNN 拒绝 fp64（`Softmax/Cum … DOUBLE`、`Run Floor`），且设备上整条 logprob 流水线出错值（`4.2786488-4.2786488 → 1e30`，单算子隔离×3 全对）⇒ `_filter`/`_logprobs`/CDF 走宿主机 numpy，登记 `SLOW_OPS_BACKLOG` 2 号项，`AGENTS.md` §2.15 补记。③ **测试**：`tests/musa/test_fused_sample_musa.py` 7 用例（numpy 对拍 5 种参数组合 + 种子复现/TV + 贪心/reject）；`tests/musa`（排除 world8）**126 passed**（基线 119 + 7）；突变检查：`_filter` 改"全保留"⇒ 4 failed。`test_unavailable_stubs` 改指向仍 stubbed 的名字。④ **门禁 3 次**（`P4_LOG_PREFIX=t13s`，162–168 s/次，8 rank 同进退）：1 次是本实现自带守卫误报（已删）；2 次 `torch.floor` fp64 `Run Floor`（改主机路径）；3 次 **`base.py:245 No available memory for the cache blocks`**，`base.py:250`：`total=79.91`、`initial=77.24`、`peak_torch=60.25`、`non_torch=28.97`、`kv_cache_size=-17.31 GiB`（`gpu_memory_utilization=0.90`），`# GPU blocks: 0`；`peak_torch` 与 T13R 基线（`GPU Allocated 48.268/59.007`）一致 ⇒ 采样器未抬高显存峰值。按纪律未扩展。⑤ 提交 `ff8fbe0`（实现+测试）/`3d54010`（文档+记录），已 rsync。待决策（T13T）：`kv_cache_size>0` 的预算口径（`gpu_memory_utilization` 与 `non_torch_memory` 计入方式），以及 profile 期 engram `all_gather` 120 s 未返回。
- [x] T13S（deepseek, ff8fbe0/3d54010）：`fused_sample_tl`（含 cuRAND Philox 语义、reject 分支）；126 passed；门禁越过 sampler
- [ ] T13T（Neon, 进行中）：归因并消除 ~29 GiB 非 torch 设备内存 ⇒ `kv_cache_size ≥ 5 GiB`；含 `max_num_batched_tokens` 与 `max_model_len` 解耦实验
- [x] 归因（lead）：`torch.cuda.empty_cache` 是 no-op + `_alloc_pinned` 的 pin 请求落设备后被缓存 ⇒ ~29 GiB 不可回收
- [x] T13T2（deepseek, 2026-12-13）：**显存账修好，门禁换阻断点**
  - 根因①：`torch.cuda.empty_cache()` 在 torch_musa 构建是 `is_initialized()` 门控的静默 no-op（实测 `torch.cuda.is_initialized()` 恒 False，分配后再调 `reserved` 仍 1026 MiB）。桥接 `empty_cache`/`memory.empty_cache`/`ipc_collect`/`memory_summary` → `torch.musa.*`（`musa_ops/torch_cuda_bridge.py:_patch_cache_ops`，`__deepinfer_bridge__` 幂等），并接进 `deepinfer/__init__.py` 的 import 路径（必须在 `install_shims` 之后，见文档 §3.1）。
  - 根因②：`pin_memory=True` 会落 `musa:N`，`_alloc_pinned` 先试后 `del` 的 11.45 GiB × 2 留在分配器；改直接 `device="cpu"` + `pin_host_memory`，其余 4 个 pin 点（`_get_stage`/`utils.try_concat`/`allocate_vocab_mask`/`sampler.py:403`）同样改为显式主机落位。
  - 单进程：1 GiB 分配→del→`empty_cache()` 后 free 回到 baseline（+0.0 MiB；修复前 −1030 MiB）；11.18 GiB 表设备 `reserved/allocated` 增量 +0.0 MiB。
  - 门禁 `P4_LOG_PREFIX=t13t2`（8/8 rank 一致）：`non_torch` **28.97 → 3.11 GiB**、`kv_cache_size` **−17.31 → +8.55 GiB**、`# GPU blocks` **0 → 80480**；**仍未通过**，新阻断点 profile 前向 `prepare_v4_decode_metadata_tl` 在 MUSA 未实现（`tilelang_ops/musa/stubs.py:11`，参考实现 `prepare_v4_decode_metadata_ref` 同文件 :99）。
  - 测试 `tests/musa`（排除 world8）**134 passed**（基线 126）；文档 `docs/musa/T13T2_EMPTY_CACHE.md`。
- [x] T13T2（deepseek, 81e38af/b024648）：`empty_cache`/`ipc_collect`/`memory_summary` 桥接到 `torch.musa`；5 处 `pin_memory=True` 改显式主机 + `pin_host_memory`；
      **non_torch 28.97→3.11 GiB，kv_cache −17.31→+8.55 GiB，#GPU blocks 80480**；134 passed
- [ ] T13U（deepseek，2026-12-13）：`musa/metadata_ops.py` 实现 `prepare_v4_decode_metadata_tl`（复用 `prepare_v4_decode_metadata_ref`）+
      `copy_block_tables_tl` + `load_kv_index_tl`，`musa/stubs.py::_STUB_NAMES` 27→24；`tests/musa/test_decode_metadata_musa.py`（211 行）**19 passed**，
      `tests/musa`（排除 world8）**143 passed**，2 红均既有（`test_ep_dispatch_contract` 既有失败、`test_engram_gather::test_gather_latency_k_rows` 全量并行超时、单跑过）。
      **门禁未通过但已越过三项**：`P4_LOG_PREFIX=t13u p4.sh --run` ⇒ `runner_rc=1 timed_out=0`，8/8 `wall=166.9s`，加载 106.38 s / `vram_used=60.06 GiB`；
      新停点 `attn.py:802 → :558 → index_attn.py:630 → :547`，`topk(..., return_value=False)[1]` ⇒ `TypeError: 'NoneType' …`，
      根因 `musa_ops/shims/deep_select_shim/__init__.py:81` 在 `return_value=False` 时返回 `None`（替身契约缺陷，未改，避免与属主并发写文件）。
      详见 `docs/musa/T13U_DECODE_METADATA.md`。
- [x] T13V（deepseek, 2026-12-13）：`deep_select` 替身 `topk` 返回契约 —— **契约修复达成，P4 门禁仍未通过（新断点在 decode attention 的 KV cache 反量化）**。① **契约**：`return_value=False` 现改成 `(None, indices)`（`shims/deep_select_shim/__init__.py:82-84`，上游 `npu_ops/deep_select.py:21` 注解 `tuple[Tensor|None, Tensor]`），`index_attn.py:547` 的 `[1]` 不再抛 `TypeError`。② **逐项核对**（对照公开 DeepSelect 接口 `deep_select.py:205-330` + 6 个调用点）：`end` 确认为**每行有效长度**（非末索引）；`output_idx`/`output_idx_offset`/`sorted`/`sorted_index`/`indices_type` 语义一致；**补** `value_oob_fill_value`（默认 `-inf`，此前被 `**unused` 吞掉，行为恰好等价）；**登记不改**两项默认值差异——`idx_oob_fill_value` 上游 `int32 max` 而我们默认 `n`（调用点全传 `-1`，不可达）、`indices_type` 上游 `int64` 而我们 `int32`（6 调用点全显式传，改默认会静默改变 `output_idx` 写入宽度）；未实现 `begin`/`hint`/`abort_when_nan_found`（生产不传）。③ **测试**：`tests/musa/test_shims.py::test_topk_edges` 末尾 `is None` 断言改为解包二元组；新增 `tests/musa/test_deep_select_contract.py`（91 行，10 用例：两套输入 × `fresh`/`output_idx` 两态 × `idx_oob_fill_value` `-1`/`int32 max` 两态，覆盖 `end` 截断与并列），变异检查改回 `return None` ⇒ 8 failed。`tests/musa`（排除 world8）**153 passed / 2 failed**（基线 143 → +10；两红均为既有 `engram_gather` 设备状态与 `test_ep2_combine` pickling）。④ **门禁**（`P4_LOG_PREFIX=t13v bash scripts/gates/p4.sh --run`，1 次，`runner_rc=1 timed_out=0`，8/8 同栈 `wall=166.8s`，加载 107.03 s）：`P4 GATE: FAIL`，但**栈中已无 `topk`/`TypeError`**；新停点 `attn.py:871 → :660 → attention_backend.py:108 → flash_mla_shim.py:322 → :219 → :105 → :214 → :65 → :50`，`NotImplementedError: Unsupported uint8 KV cache layout: bytes_per_token=288, expected V41_FORMAT=528`；线索：分配 `block_shape=(114048,)`＝891×128 B/token，与实收 288 B 对不上，`is_fp8_kvcache=True` 在 `_fused_decode` 硬编码 ⇒ 下一轮先对齐 `cache_common.py` 的布局族/`bytes_per_token` 与分配宽。⑤ 文档 `docs/musa/T13V_DEEP_SELECT.md`；清残留 + memcheck + rsync 见提交说明。
- [x] T13V（deepseek, 6f20c7e/a281924）：`deep_select.topk` 返回 `(None, idx)`（上游 `npu_ops/deep_select.py:20-30`）；契约表逐参数核对；+10 用例，全量 153 passed
- [x] T13W（Neon, 2026-12-13）：`flash_mla` 支持 FP4 **288 B/token** KV 布局 + 顺带修复 `mqa_logits_musa` 64 位 slot 反量化 —— **288 B 与主模型前向已全通，P4 门禁推进至采样验证断点（`prepare_verification_metadata_tl`）**。
  - **288 B 布局**（`cache_common.py:119-128,314-318` / `cache_engine.py:451-461`）：`0..255` = 256 B FP4 E2M1（低半字节偶通道 `2*i`、高半字节奇通道 `2*i+1`），`256..287` = 32 B `float8_e4m3fn` per-16 scale；`kv_compress_ratio ∈ {1,2}` 只改 `block_size // ratio`（128 vs 64 槽位），单槽位恒为 288 B；`swa_cache` 仍为 528 B，decode 时两者同传。
  - **实现**：`flash_mla_shim.py` 新增按 device 缓存的 CPU 位模式 `_fp4_pair_lut`/`_e4m3_lut`；`_dequant_v41_kv` 按 `bytes_per_token` 分派（528 不动、288 LUT 解包、其余报错含完整布局）；去掉 `_fused_decode` 硬编码 `is_fp8_kvcache=True`，兼容混用 528+288 与 prefill uint8；`mqa_logits_musa.py` 修 `_dequant_paged_kv_k` 64 位偏移并新增按需反量化 `_dequant_paged_slots_k`（消除 `80494*114048 ≈ 9.18 GB` 的 `int32` 溢出）。
  - **测试**：`tests/musa/test_flash_mla_fp4_layout.py`（141 行）+ `test_flash_mla_shim.py` (`288->304`) ⇒ **9 passed**；全量 `tests/musa`（排 world8）⇒ **157 passed, 2 failed**（均为 T13V 既有失败）；修 `mqa_logits_musa` 后 `test_mqa_logits_* + test_flash_mla_*` ⇒ **22 passed** + >2.65 GiB 步长冒烟 `BIG_STRIDE_OK`。
  - **门禁**：`t13w`（#1）通过 `MODEL READY stage=1` 进入 `llm.generate()`，在 `mqa_logits_musa._dequant_paged_kv_k` 触发异步 IMA；修复后 `t13w2`（#2）8/8 rank 越过 `MODEL READY`（`llm_init=162.71-162.87s`）及主模型 prefill/decode forward，统一停在 `sampler.py:433 _verification → tilelang_ops/sampler.py:51 → stubs.py:11 KernelUnavailableError: 'prepare_verification_metadata_tl'`（`EXIT code=1 wall=173.9s`）。清理 8 个 core，8 卡 `0.59 GiB`（`over_1gib=0`）。详见 `docs/musa/T13W_FP4_KV_LAYOUT.md`。
- [ ] T13X（下一轮）：实现 `tilelang_ops/musa` 中 `prepare_verification_metadata_tl`（及后续 sampler/decode 缺口），完成 P4 端到端文本输出
- [x] 布局核对（lead）：`cache_common.py:60-105` 公式确认 **528 B = e4m3×512 + ue8m0/32（16 B）**、**288 B = e2m1×512(256 B) + e4m3/16（32 B）**
- [ ] P5-A1（qwen4, 进行中）：`docs/design/P5_HOOK_POINTS.md` 采集点清单
- [x] P5-A1（qwen4）：`docs/design/P5_HOOK_POINTS.md`（109 行，32 个采集点：L1=25 / L2=2 / L3=4 / 共用 1；含三条风险与"首批 12 点"落地建议）
- [x] T13W（Neon, 1caccbb/798613d/e509e43）：`flash_mla` 支持 FP4 288 B/token（e2m1 256 B + e4m3 scale 32 B）；`mqa_logits_musa` int64 slot 反量化；**run #2 中 8/8 rank 通过 MODEL READY + 主模型前向**
- [x] T13X（deepseek, 2026-12-14, `e148ee1` / `cc9184c`）：sampler verification 族接 `_ref` —— **门禁仍未通过，但推进两个断点（`expand_sampling_params` 已可跑，生成阶段仍停在 `remap_draft_topk_tl`）**。① `tilelang_ops/musa/sampler_ops.py`(新增)：`prepare_verification_metadata_tl(num_steps)`、`finalize_verification_tl(has_ssp,has_conf,num_steps,num_stop)`（按 `cuda/sampler.py:16/288` 的 30 缓冲原地写）与 `expand_sampling_params_tl()`（`index_select` + `DRAFT_POS_HASH_MUL`，`seq_seeds` 走 int64 视图）；`musa/stubs.py::_STUB_NAMES` 24 → 21。② 新发现本构建张量缺陷（写入 §2.15 待补）：跨步视图 `copy_` 误判广播（`view(q,3)[:, :2]`）、`numel()` 对宽视图返回首维、uint64 无 gather/equal 算子、零宽视图宽度不可信。③ `tests/musa/test_sampler_ops_musa.py`（207 行，23 例：`num_steps ∈ {1,5}`、长度跨过 `num_steps`、`is_verify` 全 True/混合、两套输入、两种子）全过；全量 `tests/musa`（排 world8）**176 passed / 2 failed**（T13V/T13W 既有）。④ 门禁 2 次：run 1 停 `expand_sampling_params_tl`、run 2 停 `remap_draft_topk_tl`（8/8 `MODEL READY stage=1`、`wall≈171-173 s`、`P4 GATE: FAIL`，无 OUTPUT 行）。清残留 + `cards=8 max_used_gib=0.59 over_1gib=0`。⑤ 详见 `docs/musa/T13X_SAMPLER_VERIFY.md`⑥ 下一轮：`remap_draft_topk_tl` / `get_accept_result_tl` / `random_sampling_tl`（探明 dense scatter+gather 在 musa 正确，`probe/t13x_remap_probe.py`）。
- [x] T13X（deepseek, e148ee1/cc9184c/df7649e）：`prepare_verification_metadata_tl`/`finalize_verification_tl`/`expand_sampling_params_tl`（复用 `_ref`）；23 passed；桩 24→18
- [ ] T13Y（deepseek, 2026-12-14）：批量补 11 项采样/投机桩 —— **门禁仍未通过（无输出文本），但把断点从采样族推进到 MTP draft 之外的 ZOS 输入准备 + `torch` 桥**。① `tilelang_ops/musa/spec_ops.py`（新增）：`remap_draft_topk_tl`/`get_accept_result_tl`/`map_lookup_tl`/`random_sampling_tl`/`sum_smaller_probs_tl`/`store_mtp_info_tl`/`select_state_slice_tl`/`load_state_to_cache_tl`/`apply_token_bitmask_by_step_inplace_tl`/`compute_seqlens_q_by_confidence_rates_tl`/`detect_outlier_and_abort_tl`，另有 `confidence_head_fused_tl`（`musa/dflash_ops.py`）与 `compute_seqlens_k_zos_tl`；`gather_input_ids_zos` 因**缺设备实现**改为 `gather_input_ids_zos_host` + `musa/gather_patch.py` 路由（T13Y 当时写的"工厂闭包内设备写不落盘"已由 T14A 证伪，见 T14C §3）（`__init__.apply_patches()`）。`musa/stubs.py::_STUB_NAMES` 18 → 6（仅剩视觉/CP 与 `gather_engram`）。② 新张量缺陷（§2.15 待补）：fp64 `cumsum` 不可用、bool `&`/`to(int)`/`copy_` 首元素、`argmax` 不取最大、同形 int32+常数 no-op、工厂闭包内设备写被丢弃（**T14A 已证伪：16/16 落盘**，`probe/t13y_gather5.py` 的异常行是本构建从未有设备实现）、`deepinfer/musa_ops/torch_cuda_bridge.py` 每次属性访问走 `inspect.signature` 触发 GIL 崩溃（已改为 import 期预绑定）。③ `tests/musa/test_spec_ops_musa.py`（283 行，72 例）全过；全量 `tests/musa`（排 world8）**251 passed / 3 failed**（均 T13V 既有 `test_ep_dispatch_contract`）。④ 门禁 `t13y` 2 次：run1 导入循环（`store_mtp_info_ref`）→ run2 8/8 `MODEL READY stage=1`（`llm_init=158.02s`）停 `KernelUnavailableError: 'confidence_head_fused_tl'`（`wall=167.9s`）；后续跟进 `t13z*` 依次推进：`confidence_head_fused_tl` → 文本分支误走 VL 元数据（+`utils.try_concat` 的 `"cuda"`）→ `compute_seqlens_k_zos_tl` → `gather_input_ids_zos_tl` → `torch_cuda_bridge` GIL 崩溃；`t13z6/t13z7` **未能起跑**：宿主 PID 37442 自 04:30 起占用卡 0 共 63.9 GiB，`guard_gpu.py --pick` 只剩 `1..7`、`torch.musa.device_count()==7`，入口要求 8 卡（`FATAL: need 8 visible cards, got 7`），该进程不在 `deepinfer-musa` 容器内，本轮无法定位/清理 ⇒ **需人在回路腾出卡 0 后再跑一次门禁**。⑤ 详见 `docs/musa/T13Y_SPEC_OPS.md`。⑥ `[!]` `get_accept_result_tl` 的 `effective_accept`/`is_final` 仍受 bool 掩码缺陷影响（单测只断言 `token_ids`）。
- [x] T13Y（deepseek, 3c27bd7/957f006/70210ab/bc6be5c/d6f7c04）：批量补 13 项采样/投机算子（桩 18→6，仅剩视觉/CP）；251 passed；门禁推进到生成期 ZOS 输入准备；修掉 `torch_cuda_bridge` 每次属性访问走 `inspect.signature` 的 SIGSEGV
- [!] 卡 0 被驱动泄漏占用 63.9 GiB（容器已停、PID 不存在、显存未归还）；`mthreads-gmi -r 0 -i 0` 需 root ⇒ 待用户 sudo 复位或重启宿主
- [ ] T14A（deepseek, 卡 1–7）：验证"闭包内设备写丢失"的成立范围 + 统一写法建议
- [x] T14A（deepseek, c5d30fe）：**撤回 T13Y 的"闭包写丢失"结论**——16/16 项 PASS，`copy_`/切片/标量/`fill_`/`index_copy_`/非连续视图/闭包内建返回/跨卡上下文全部落盘；`gather_input_ids_zos_tl` 在 MUSA 本就无设备实现（改宿主是补 kernel，不是绕缺陷）；统一写法与 83 处 grep 清单已给
- [x] T13Z（deepseek, 2026-12-14, `6967709` 实现 / 本文档提交）：**复跑 EP8 门禁 2 次，仍未通过（无输出文本）**；修掉挡住门禁的那一个缺口 `gather_engram_tokens_zos`。
  ① run 1 `t13z8`：8/8 `MODEL READY`（`llm_init=159.11s`），停在 `prepare_tensor_input_zos.py:258 → gather_engram_tokens_zos.py:43 → musa/stubs.py:11 KernelUnavailableError: 'gather_engram_tokens_zos_tl'`，`EXIT code=1 wall=325.8s`。
  ② 修复：`musa/spec_ops.py` 新增 `gather_engram_tokens_zos_host`（复用 `_ref` + `_write` 落调用方缓冲），`gather_patch._route()` 统一覆盖两个 ZOS gather 入口；**同时修掉 T13Y 改道机制未生效**——`apply_patches()` 原先在 `musa/__init__.py` 里跑在 `ops` 符号注册之前，接口闭包已捕获 `_tl` 工厂，改道被绕过；现改为 `ops._PATCH_HOOKS` 注册表（导入后端前创建）+ `install_backend_patches()` + `ops.apply_patches()`（先导入/reload 接口，再跑钩子，最后回绑仍是接口自身的 `*_tl` 名）。桩 6→5。
  ③ run 2 `t13z9`：8/8 `MODEL READY`（`llm_init=158.67s`），前向第 1 步卡在 `deep_gemm_shim.py:93 _dequant`（经 `:178 _grouped_gemm_impl`、`mlp.py:119`），420 s 硬上限 dump，`runner_rc=134 timed_out=1`。**按授权停手，未修第三个缺口。**
  ④ 测试：新增 `tests/musa/test_engram_gather_musa.py` 13 例全过；`tests/musa`（排 world8）**266 passed / 1 failed**（唯一红为既有 `test_ep_dispatch_contract::test_ep2_combine`）。独立验收（qwen4 路由）A–H 全 PASS，3 条 minor 观察已记录未改。
  ⑤ 清理：8 卡回到 `0MiB`；run 2 残留 16 个 `spawn_main`（父+子，PPID=1 / cwd `/h/deepinfer-musa`）按 PID 逐个 TERM 后清空；无 core（容器 `ulimit -c 0`，宿主 `core*` 不存在）。
  ⑥ 详见 `docs/musa/T13Z_GATE_RERUN.md`。下一轮先定位 `_dequant` 的代价（每层/每权重、数据量级）再决定缓存或改查表。

- [x] T13Z（deepseek, 6967709/6937abc）：`gather_engram_tokens_zos` 改宿主实现 + **修掉 T13Y 的改道机制未生效**（`ops.py` 的 `_PATCH_HOOKS` 注册表、后端 `install_backend_patches()`、模块末尾 `apply_patches()`）；桩 6→5；266 passed
- [!] 门禁 `t13z9`：前向第一步卡 `deep_gemm_shim._dequant`（GPU 100%、420 s 超时）⇒ T14B 处理
- [ ] T14B（Neon, 进行中）：MoE 反量化热点剖析与重构（只反量化有行的专家 / 去 stack+花式索引 / 设备端分块），目标单层 ≤1.5 s、prefill ≤30 s
- [x] 静态审计（lead）：musa 后端 **38 个 `*_tl` 工厂 / 5 个桩 / 0 冲突**；`ops.py:30-37` 用 `pkgutil.iter_modules` + `vars(module)` 动态注册，故不需要在 `__init__` 显式导出（此前 grep 的"未导出"是误报）
- [x] 验收工具（lead）：`scripts/gates/collect_evidence.py` —— 从门禁日志生成 `docs/acceptance/<phase>.md`（runner/load/#GPU blocks/non_torch/peak_torch/rank exits/llm_init/vram/GEN OK 指标），已在 `t13z8` 实跑验证
- [ ] 独立复核（qwen4, 进行中）：审最近 8 个提交的契约/数值捷径/硬编码/测试缺口 → `docs/acceptance/REVIEW_20261214.md`
- [ ] T14B（Neon, 27 min）：把 fp4 反量化拆到 `deepinfer/musa_ops/kernels/fp4_dequant_musa.py`（新建，7510 B），仍在改 `deep_gemm_shim.py`
- [x] 独立复核（qwen4）：`docs/acceptance/REVIEW_20261214.md`（44 行）：可继续；1 高（`get_accept_result_tl` bool 折叠，单测只断 shape）+ 2 中（未登记捷径、gather 反推 nextn 且残留已被证伪的"闭包写丢失"表述）
- [x] T14C（deepseek, 卡 0–1/2–3, 2026-12-14）：落实 `docs/acceptance/REVIEW_20261214.md` 的 3 项必修，详见 `docs/musa/T14C_REVIEW_FIXES.md`。
  ① **第 1 行（高）**：`get_accept_result` 的 `accept_out`/`is_final_out` 在请求行数 ≥2 时塌缩到首行（`probe/t14c_accept_op.py` 4/6 FAIL，`token_ids` 6/6 PASS；各算子隔离 16/16 精确 ⇒ 非单一算子缺陷，非复核所称"bool 掩码尾折叠"）⇒ 按 docstring 落宿主实现 `spec_ops.get_accept_result_host`，`gather_patch` 把 `sampler.get_accept_result` 入口改成 `_AcceptKernel`（`ops.get_accept_result_tl` 符号不重绑，重绑会撞 `ops.py:36` 导入断言）；单测 12 例 shape/dtype → **36 例逐元素值断言**（纯 Python 参照 `_accept_ref`、`golden=-1` 填充、强制接受/拒绝、`is_verify` 混合、`rows_per_req ∈ {1,2,5}`）+ 入口路由/接口 5 例。
  ② **第 8 行（中）**：`SLOW_OPS_BACKLOG.md` 登记 **2 → 7 项**（新增 `get_accept_result`、`random_sampling` fp32 CDF、`sum_smaller_probs`、`detect_outlier_and_abort`、两个 ZOS gather），每条带实测证据、`to-be-GPU-ized` 与 P7 前 6 步计划。
  ③ **第 5+2+13 行（中）**：`gather_engram_tokens_zos_host` 改用**调用方 `max_seqlen_q`**（窗口宽度不一致显式 `ValueError`）；补 `n_seq == 0` 分支与 3 条新用例（含 `max_seqlen_q` 归属、随机 `num_reject` 天花板化导致首版用例不判别的发现）；`T13Y_SPEC_OPS.md` §4.1、`gather_patch` docstring、两处 `raise` 文案、两处 `*_host` docstring 的"闭包写丢失"表述改为"缺设备实现"并注明 T14A 依据。
  ④ **验证**：卡 0–1 定向 `test_spec_ops_musa -k accept` **41 passed**、`test_engram_gather_musa` **16 passed**、两文件合跑 **117 passed**；全量 `tests/musa`（排 `world8`、排另一代理改到一半的 `test_deep_gemm_shim.py`）基线 **3 failed/255 passed** → 本轮 **3 failed/287 passed**，失败组与基线一致（`test_engram_gather` ×1 轮换、`test_ep_dispatch_contract` ×2 既有红）。
  ⑤ 未做：8 卡门禁（另一代理在卡 2–7 做 MoE 反量化重构）；`gather_*_zos_tl` 的异常类型改 `KernelUnavailableError`（复核"可延后"）。
  ⑥ `[!]` 卡 0 是 `accept` 两个 bool 输出的干扰源：同一代码在卡 0 与卡 2–3 上表现不同，后续若在卡 0 复现须先排除该差异。
- [x] T14D 收口（lead 核对并提交 `b5eea0d`）：Triton fp4 内核**不等价**（按 uint8 索引 scale、返回宽度 `(R,C_stored)` 而非 `(R,2C)`）⇒ 停用并登记；保留非 Triton 优化（4608×5120 `2.256→0.979 ms`，2.23×，逐位等价）；补 AcceptKernel 调用参数与 `golden_output=None` 守卫；`test_deep_gemm_shim.py` 13 passed、两文件 116 passed。**注：该代理自报的 5 个 commit id 在仓库中不存在，实际由 lead 提交。**
- [x] T14E（Neon）：定位 `_scatter_slots` + `_sinkhorn` 双线程卡死（430 s）；门禁取首段 `<｜begin▁of▁sentence｜>` 文本
- [x] T15 / Hardened P4 Gate PASS（2026-12-14）：解决 RC#1–RC#9 全链路正确性与退场阻塞，**8 卡强化 P4 门禁全面通过**：
  - **RC#1–RC#3**：修 `norm_tl` VRAM 垃圾 scale 回写与 MUSA `ldexp`/`exp2`、`deep_ep_shim` 截断/路由与 DP8/EP8 combine、`deep_gemm_shim._unpack_sf`、新增 `26x` Triton Sparse MLA Prefill 与轻量 `align_hooks.py`（`DEEPINFER_MUSA_ALIGN_NAN=1` 逐层定位）。
  - **RC#4**：补 `EPBuffer.destroy()` 消除退场 `AttributeError` 与 MCCL teardown 异常。
  - **RC#5**：`flash_mla_shim` `_gather_slots` 越界与 `_run_chunked_attn` 对 `~kv_keep` 槽位清零，消除 `0.0 * NaN = NaN`（Pass #2 `L8.post` 全 NaN）。
  - **RC#6**：修 `HostEngramBuffer._exchange_table` 多卡分片偏移切片（`sum(all_counts[q][r])`）与 `sel_by_owner[r]` 原位还原，消除 8 卡 logits 分叉。
  - **RC#7–RC#8**：修 `mqa_logits_musa`/`deep_gemm_shim` `FP4_INDEX_KV_FORMAT` 块级 `[blk*64 data | blk*4 sf]` 布局、透传 `block_tables`/`klen`/`query_indices`、E4M3 次正规 `2^-9` LUT；修 `core_ops.py` `compress_and_update_state_decode_tl` 零长负取模与 `convert_kv_index_tl` `-1` 处理。
  - **RC#9**：对照真实 DeepSelect CUDA 内核（`v3_cluster/topk_select.cuh:11` / `common_parts.cuh:856-945` / `deep_select.py:245-246`），修复 `deep_select_shim` 把 `sorted_index=True` 写反导致 Pass #7（`klen=9`）时 partial block 排前触发 `L24.post` NaN 与多卡漂移。
  - **门禁与回归**：`p4_20261214_210155` `runner_rc=0 timed_out=0`，8/8 `CLOSE OK`、`EXIT code=0`（`wall=205.4..205.6s`、`TTFT=5520.4 ms`、`decode=1768.08 ms/tok`、`#GPU blocks=95936`、`vram_used=59.98 GiB`），8 卡全部输出逐字一致流利中文 `' 我是个热爱生活、喜欢探索新鲜事物的人，既能在安静读书时'`，`p4_text_check.py` 与 **`P4 GATE: PASS`**；`tests/musa` 26 文件 369 项全量验证通过（详见 `docs/acceptance/P4_STATUS.md`、`docs/acceptance/P4.md`、`docs/musa/T13V_DEEP_SELECT.md`）。

  - [x] **4 卡剪枝模型调试**（musa-stress 占 4–7 卡期间，GPU 0–3 可用）：
      · `scripts/prune_deepseek_experts.py`（raw safetensors IO，无需 torch）：`n_routed_experts 384→192`，
        `layers.*.ffn.experts.N` 留 N<192，`layers.*.ffn.gate.{weight,bias,bias_vl}` 截 192 行；
        dspark/mtp（128 专家）不动；注意 gate 截断仅 `.ffn.gate.`（`attn.compressor.wgate.weight` 是 [512,5120]，
        勿截）；tokenizer json 要一并复制。产物 `/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017-e192`
        （340.7 GiB，48 shards）。
      · **4 卡 EP=4 能装下**：READY rank=0/4 llm_init=111.48s **vram_used=70.36 GiB/卡**；
        r14e192g3（graph）：BS1 73.10 ms/tok、BS4 125.77 ms/step、prefill 1024 1659.7 / 8192 5788.5 ms；
        golden 不适用（模型变了，p8_first 1/8）。**EP=4 每卡专家 = 192/4 = 48 = 原 8 卡 EP=8 的 48**，
        per-GPU 形状一致 → 可用作 4 卡功能/性能调试（同配置相对比较）。

  - [x] **关键优化：tilelang GEMM 原位写 C（去 out_idx）**：
      · 之前 `out_idx=[-1]` → 每次调用分配 M×N bf16 输出 + `d.copy_(out)`；改为 C 参数原位写
        `kern(af, bf, d)`，`c` 累加改为 `d.add_(c)`。微基准全面变快：
        M=1024/N=5120/K=5120 0.174→**0.1555 ms**（vs bf16 0.1566，1.01×）；M=4096 0.57→**0.4706**（1.18×）；
        M=2048 0.28→**0.2422**（1.19×）；M=1024/N=1024/K=4096 0.095→**0.0574**（1.0×）。
      · 小 M tile 补充（`probe/r14_tl_tile_tune_mid.py`，M=41）：bm 必须 ≤ M（T.copy 限制），只有 bm≤32 可用：
        M=41/N=5120/K=5120 bm=32/bn=128/th=128 → 0.0472 ms（45.5 TF）；M=256/N=5120/K=5120 256×128 → 0.0529（253.7 TF）。
      · 4 卡 e192 A/B（graph，热 cache）：r14e192g5（in-place C）= BS1 55.30 ms/tok、BS4 126.43、
        prefill 1024 **909.1 ms**（g3 1659.7，−45%）、8192 **5680.1**（g3 5788.5）；待 r14e192g6
        （`DEEPINFER_MUSA_TILELANG_FP8_GEMM=0` 基线）对比。
      · 单测 6/6 过（in-place C 版）。

  - [~] **4 卡 e192 fp8 A/B（in-place C 后）与方差**：
      · g6/g8（`DEEPINFER_MUSA_TILELANG_FP8_GEMM=0`，bf16 路，热 cache）：BS1 82.77/71.01（方差 15%）、
        BS4 120.38/120.04、prefill 1024 1469.4/1504.1、8192 3283.0/3300.4。
      · g5/g7/g9（fp8 tilelang，热 cache）：BS1 55.30/85.39/71.34、BS4 126.43/126.43/126.47、
        prefill 1024 909.1/954.2/1654.7、8192 5680.1/5699.6/**3315.9** ⇒ **同配置 8192 方差 1.7×**；
        不可单次下结论（4 卡 e192 + musa-stress 占 4–7 卡 99% 背景下）。
      · 1024 profile 对比（g7 fp8 vs g8 基线）：step_total 882 vs 979 ms（fp8 −10%）；
        `fp8_fp4_gemm_nt` 202 calls 65.3 vs 54.5 ms（tilelang 反慢 10.8ms）；`bf16_gemm_nt` 1334/159.7 vs
        1595/210.6。8192 profile（g9）step_total 1830 ms、`fp8_fp4_gemm_nt` 202 calls 153.4 ms。
      · bench_p7 新增 `P7_PROF_LEN`（profile 采样长度，默认 1024；8192 profile 已可采）。
      · 待：同 config 多次取中位，或等 8 卡空闲后测；重点确认 in-place C 是否让 prefill 真的变快。

  - [x] **多次中位（med2，4 卡 e192，graph，热 cache，3+3 次）**：
      · fp8：BS1 54.43/71.63/71.32 → **中位 71.32**；BS4 125.65/125.92/124.89 → **125.65**；
        prefill 1024 897.87/912.16/903.66 → **903.66**；8192 3318.22/5699.56/3306.32 → **3318.22**。
      · base（`DEEPINFER_MUSA_TILELANG_FP8_GEMM=0`）：BS1 55.65/86.30/86.28 → **86.28**；
        BS4 120.62/121.26/120.49 → **120.62**；1024 847.97/1518.52/838.26 → **847.97**；
        8192 3316.68/5675.56/5796.14 → **5675.56**。
      · **两态波动**（快/慢 ~1.5–1.7×）：BS1 55/71–86、1024 850–910/1500、8192 3317/5700；
        **快态对比**：BS1 55.65 vs 54.43（1.02×）；BS4 120.62 vs 125.65（fp8 慢 4%）；
        1024 847.97 vs 897.87（fp8 慢 6%）；8192 3316.68 vs 3306–3318（持平）⇒ **充分预热后 fp8 在 e2e 与
        bf16 基本持平，无明显加速**（微基准 M=1024 1.01× / M≥2048 1.18–1.19×）。
      · 假说：e2e 的 202 个 `fp8_fp4_gemm_nt` 调用含小 M（41/45/46，tilelang 比 bf16 慢很多）+ fold_a 0.02ms
        + tvm_ffi per-call；下一步：测 202 calls 的 M 分布/耗时，小 M 回退 bf16，或把 fold 融入 kernel。

  - [x] **同进程交替 A/B（`probe/r14_e192_ab_interleave.py`，4 卡 e192，每轮交替切 env）**：
      · prefill 1024：fp8 **792.9** vs bf16 820.9 ms（fp8/bf16=**0.966**，−3.4%）；
        prefill 8192：fp8 **3218.2**（3217–3219 非常稳）vs bf16 3320.1（其中一次 5634 outlier）
        → **0.969**（−3.1%）。
      · 微基准（同路径对比）：1024 的 4 个 prefill shape tl vs shim bf16（dequant+matmul）：
        N=1792/K=5120 0.0735 vs 0.1789（2.29×）、N=5120/K=8192 0.2024 vs 0.4413（2.18×）、
        N=4608/K=5120 0.1574 vs 0.2564（1.63×）、N=5120/K=2304 0.1095 vs 0.1449（1.30×）
        ⇒ 每层 0.543 vs 1.022 ms，×40 层省 ~19 ms（prefill 1024 的 ~2%）。
      · **结论**：fp8 linear GEMM 自身快 1.3–2.3×，但 prefill 时间大头不在它：
        1024 profile：`m_grouped_fp8_fp4_gemm_nt_contiguous` 223.9ms(25%)、`bf16_gemm_nt` 159.7ms(18%)、
        `deep_ep.combine` 72.6、`fp8_fp4_gemm_nt` 65.3、flash_mla 53 等。
        ⇒ 想「显著快」需扩到 MoE grouped GEMM / bf16_gemm_nt 调用点；单 linear 只值 ~3%。
      · 另记：`fp8/bf16` 两种态（快/慢 1.5–1.7×）在同进程交替时消失 → 系统态切换所致；
        fp8 的 8192 值稳定（3217–3219）。

  - [x] **扩展调查：MoE grouped GEMM（224ms）与 bf16_gemm_nt（160ms）**
      · `_grouped_gemm_impl`（shim）：prefill 大 M（aq_rows>256，非 capturing）时 `is_mxfp4_b` 为 False →
        走 general 路：`a = _dequant(a)`（整块 bf16），再 per-expert `get_bg(g)` dequant MXFP4→bf16 +
        `bf16_gemm_nt`（use_psum_layout 循环）。可选项：`DEEPINFER_MUSA_PREFILL_GROUPED_MM=1`（走
        `dequant_mxfp4_active_bf16_musa` + `torch._grouped_mm`）。
      · 同进程 A/B（`probe/r14_e192_grouped_ab.py`，4 卡 e192）：PREFILL_GROUPED_MM 0/1：
        prefill 1024 1365.1 vs 1403.0（0.973）、8192 5583.5 vs 5545.3（1.007）⇒ **无改善**；
        且该 run 完全处于慢态（8192 ~5.5s），说明快慢态在 run 之间/之内都随机出现（round1 1024 sticky
        1378/799、round2 反过来）。
      · `DEEPINFER_MUSA_TRITON_GROUPED_FP4=1`（`m_grouped_mxfp4_gemm_triton`）在大 M prefill 下
        **hang**（init 18:04 后无输出 10 分钟，GPU 0%，CPU 200%；triton 编译 18:04 已完成；
        按精确 PID kill，GPU 0-3 回到 0 MiB）。**勿重复**（记为 hang）。
      · 备注：`bf16_gemm_nt` 1334 calls/159.7ms（1024 prefill）中相当一部分是 grouped per-expert 的嵌套调用；
        不是独立可换的。下一步可选：大 M 也用 `mxfp4_grouped_triton_musa` 的 tc_graph 路径（要放开
        `is_mxfp4_b` 的 aq_rows≤256 限制）或为 grouped 写 tilelang fp8/fp4 GEMM。

  - [x] **方向 1：放开 grouped tc_graph 路径到 aq_rows>256（`DEEPINFER_MUSA_GROUPED_TC_BIG_M`）**：
      · shim `_grouped_gemm_impl` 的 `is_mxfp4_b` 条件加 env 开关（默认 0，不改原行为）：
        `aq_rows <= int(os.environ["DEEPINFER_MUSA_GROUPED_TC_BIG_M_MAX"]) (default 4096)` 且 BIG_M=1。
        `mxfp4_grouped_triton_musa.m_grouped_fp8_mxfp4_swar_tc_graph_musa` 的 `M>4096` 也改为同 env 上限。
      · **同进程 A/B（`probe/r14_e192_big_m_grouped_ab.py`，4 卡 e192）**：
        `BIG_M=1` vs `0`：prefill 1024 fp8 **805.9** vs 1417.8 → **0.568（快 1.76×）**（三次：1399.8/821.8/793.6 vs
        1423.3/1440.7/1434.1）；prefill 8192 3254.2 vs 3229.6 → **1.008（持平）**。
      · 8192 持平原因猜：8192 大 chunk（M=8192）时 `m_limit` 默认 4096 → swar 返回 False；已支持 env
        `BIG_M_MAX=8192` 并重跑 a3（结果待查）。加了 `DEEPINFER_MUSA_SWAR_DEBUG=1` 的 debug 打印。

      · **后续 ab2（default MAX=4096）复现**：1024 fp8 805.9 vs bf16 1417.8 → **0.568**；8192 1.008 持平。
        **ab3（`BIG_M_MAX=8192`）**：1024 1533.0 vs 1396.8（**1.098，变慢**）、8192 1.002。
        ⇒ **BIG_M=1（MAX 默认 4096）对 1024 prefill 稳定快 ~1.76×；把 MAX 放到 8192 反而伤 1024**
        （疑 M>4096 的 swar 慢）。**建议用默认 4096**。
      · SWAR debug（`DEEPINFER_MUSA_SWAR_DEBUG=1`，swar_dbg1）：prefill 时 aq_rows（dispatch 后每层总）多为
        48–168，也有大 M（到 7943）；[SWAR] OK 覆盖到 M=7943；有 36 次 bsf-unsafe（b_sf 不在 112..124 → fallback）。

  - [~] **方向 2：大 M grouped GEMM 的 tilelang 版（进行中）**
      · 形态：SWAR 后 `a8[M,K] fp8 + bsc[M,K/128] fp32 + w8[E,N,K] fp8 + psum[E]` → `d[M,N] bf16`
        （现由 Triton `_grouped_fp8_blk128_mm_graph_kernel` 算，bm=32/bn=64/bk=128）。
      · 写了 `probe/r14_tl_grouped_fp8.py`（tilelang TMA/SQMMA grouped：grid (N/BN, E)，
        `for mi in T.serial(T.ceildiv(end-start, BM))` + `for k in Pipelined`）。
        BM=32/BN=128/BK=128/th=128 → **1.06 ms**（M=1024,E=48,N=5120,K=5120），但 **cos 0.71（数值不对）**；
        去 swizzle 仍 0.80 ⇒ 疑 **tile 末尾越界覆盖下一专家行**（tilelang 不知 end 边界；T.copy/C 写 mask 需要加）。
        正确性修正待做（boundary predicate 或 per-expert 调 fp8_gemm_nt_tilelang）。
      · 备注：方向 1（SWAR fp8 grouped）已让 1024 prefill 快 1.76×，方向 2 的额外收益需要先修好其 correctness。

      · **修好 correctness**（masked store：`T.Parallel` 里 `if m+i<end: C[m+i, ...] = C_local[i,j]`）→
        cos **0.99999**。速度：BM=32/BN=64/BK=128/th=128 **1.019 ms**（M=1024,E=48,N=5120,K=5120）；
      · **同口径对比**（`probe/r14_triton_grouped_breakdown.py`）：现役 Triton SWAR 全路径 2.755 ms =
        rescale 0.031 + **dequant(SWAR112 mxfp4→fp8) 1.707** + grouped gemm ≈ 1.02；⇒ **tilelang grouped
        gemm 与 Triton grouped gemm 持平（1.019 vs 1.02）**；**SWAR 路径的大头是 b 的 fp4→fp8 dequant
        1.707 ms**（~1.1 TB/s，带宽受限）。
      · 机会：weights 固定 → **w8 dequant 可缓存**（按 bq/bsf data_ptr；全 E 版），每次省 ~1.7 ms/层
        （1024 prefill 40 层 → ~68 ms）。

      · **w8 缓存实现**（`mxfp4_grouped_triton_musa._get_cached_w8_fp8` + env `DEEPINFER_MUSA_SWAR_W8_CACHE=1`，
        LRU 上限 `DEEPINFER_MUSA_SWAR_W8_CACHE_MAX` 默认 6）：按 (bq.data_ptr, bsf.data_ptr, E, N, K) 缓存
        全专家 dequant 的 fp8 tensor（用 ps_full=[1..E] 一次 dequant）。微基准：
        **2.7477 → 1.0437 ms（2.63×）**（M=1024,E=48,N=5120,K=5120）。
        注意显存：每 weight w8 = E*N*K bytes（N=4608,K=5120,E=56 ≈ 1.3 GB）→ LRU 6 约 ~5-6 GB。
      · 待 e2e A/B（`probe/r14_e192_w8cache_ab.py`，BIG_M=1 固定，切换 W8_CACHE 0/1）。

      · **W8 cache 首轮 A/B 遇到 OOM**（`W8_CACHE_MAX=6` 占 4–6 GB；e192 4 卡 70.3/79.9 GiB）→ 改 `MAX=2`。
      · **发现「两态波动」真凶**：此前多次 run 留下**残留进程**占用 GPU（如 18:22 的 big_m_grouped_ab rank 进程、
        w8cache OOM 后的进程）→ 旧进程还跑在新进程之外时 → 「慢态」。清掉（kill 精确 PID）后 GPU 0–3
        全 0 MiB、无 spawn 进程 ⇒ **以后测量前必须先确认 `mthreads-gmi` 0 MiB + 无残留 spawn**。
      · W8 cache e2e A/B（`w8cache_ab3`，清 GPU、MAX=2、BIG_M=1）重跑中。

      · **W8 cache e2e A/B（w8cache_ab3，MAX=2，BIG_M=1，清 GPU）**：1024 fp8 1444.0 vs 1383.1（1.044 略慢）、
        8192 5524.3 vs 5516.6（持平）；round1 快态 774.4 vs 768.4（也持平）⇒ **e2e 无收益**。
        原因：**40 层 × 2 个 MoE weight（80 个 key）≫ LRU 容量（MAX=2→2 个）→ 每次 evict → miss**；
        80 个全缓存需 ~80 GB 显存，装不下。微基准（单 shape 重复）的 2.63× 只在「同一 weight 多次调用」时体现。
      · 注：清 GPU 后「双态」（1024 774/1444、8192 3222/5524）仍在 → 双态不是残留进程造成。

  - [x] **最终 A/B 复测（4 卡 e192，干净 GPU，A/B 交替 3 轮，中位数；A=2ef9c9f，B=今日优化）**：
      · A：BS1 71.02 ms/tok（14.08）、BS4 125.36 ms/step（31.91）、prefill 1024 903.7 ms（1,133 tok/s）、
        8192 5,723.2 ms（1,431 tok/s）；B：BS1 68.36（14.63）、BS4 124.57（32.11）、1024 1,574.0（651）、
        8192 3,344.2（2,450）。
      · 双态仍在（1024 在 ~860–1,070 vs ~1,570；8192 在 ~3,280–3,360 vs ~5,630–5,790 之间 flip），
        且**与 A/B 无关**（A/B 交替后两版本都出现在两态）；decode/BS4 稳定（BS1 ~56–72、BS4 ~124–126）。
        ⇒ prefill 中位数比较在噪声内；BS1/BS4 B 略快（3/3 轮都更快）。
      · README 新增 Round 14 表（单开一张：**4× MTT S5000 + 剪枝模型 n_routed_experts 384→192、EP=4**，
        A/B 中位数 + 双态说明）。A/B 切换脚本 `scripts/ab_switch_e192.sh` / `scripts/run_ab_e192.sh`；
        版本快照在 `notes/ab_versions/{A,B}`。
      · 结束时 worker 已同步 B 版（md5 三路一致）；GPU 0–3 0 MiB、无残留进程。

  - [!] **稳定性（双态）调查 + 带 env 的 A/B 复测（4 卡 e192）**
      · 现象：prefill 1024 在 ~900 ms / ~1,600 ms 之间、8192 在 ~3,340 ms / ~5,650 ms 之间**逐次随机**切换，
        且**两个长度相互独立**（可能一个快一个慢）；清空 GPU（0 MiB、无 spawn）后仍在；GPU0 clock 1750MHz
        / 377W / 34°C 全过程不变（`notes/clock_watch.log`）；BS1/BS4 稳定（BS4 ~124–126）。
      · cpu_timer（`P7_CPU_TIMER=1`，ct1 快 / ct2、ct3 慢）：慢态 wall 1627 → engine_step 1630、
        run_workers 1618、**launch_forward 1504**（快态 840）；schedule/sample/prepare_input 都不变
        ⇒ 差异全部在 eager model forward 内。
      · 慢态 op profile（`P7_PREFILL_OPS=1` po1，1024 慢 1630）：所有算子约 2×：
        grouped 440（快 229）、bf16_gemm_nt 386（174）、fp8_fp4_gemm_nt 151（58）、flash_mla 90（51）、
        deep_ep.combine 136（69–90）、dispatch 67（38–41）。**steps=1（慢）vs steps=2（快）**（未定性）。
      · torch profiler 结果（`notes/torchprof_state.log`）开销不定，只作参考：dev_kernel_sum 725→2850。
      · **带 env 的 A/B 重测**（B 设 `DEEPINFER_MUSA_GROUPED_TC_BIG_M=1`；之前 runner 忘设 env → 那是
        「无提升」的主要原因之一）：A 中位 BS1 68.73 / BS4 125.93 / 1024 909.98 / 8192 3358.2；
        B 69.61 / 124.15 / 918.14 / 3330.97 ⇒ **e2e 基本一致（≤1%）**。
      · ⇒ 之前 BIG_M 同进程 A/B 的 1024「800 vs 1400」很可能混入了双态（1.76× 不可信）。
        今日 fp8 路径 e2e 的可证实收益：tilelang fp8 linear 同进程 A/B −3.1%（1024）/ −3.4%（8192）。

## R14 当前状态快照（2026-12-16 22:10，未 push）

- 分支 `musa-port`；最后提交 `2ef9c9f`（剪枝脚本）；**以下改动未提交**：
  · `deepinfer/musa_ops/kernels/fp8_gemm_tilelang_musa.py`（in-place C、tile 调优）
  · `deepinfer/musa_ops/kernels/mxfp4_grouped_triton_musa.py`（`BIG_M_MAX`、`SWAR_DEBUG`、W8 cache）
  · `deepinfer/musa_ops/shims/deep_gemm_shim.py`（`DEEPINFER_MUSA_GROUPED_TC_BIG_M`）
  · `scripts/bench_p7.py`（`P7_PROF_LEN`、`P7_CPU_TIMER`、`P7_PREFILL_OPS`）
  · `scripts/ab_switch_e192.sh` / `scripts/run_ab_e192.sh`、`notes/ab_versions/{A,B}`
  · `README.md` Round 14 表（**数字是旧 A/B 中位，已被新 A/B 取代，待改**）
  · `TASK_PLAN.md`、probe/*（tilelang grouped、w8 cache、state 诊断等）
- 4 卡 e192（剪枝 n_routed_experts 384→192，EP=4）最新 A/B（带 `BIG_M=1` env）：
  A：BS1 68.73 / BS4 125.93 / 1024 909.98 / 8192 3358.2；
  B：69.61 / 124.15 / 918.14 / 3330.97 ⇒ e2e 基本一致（≤1%）。
- 已知：**双态**（1024 在 ~900 / ~1600、8192 在 ~3340 / ~5660 随机切换、两长度独立；全在 launch_forward，
  耗时中所有算子约 2×；时钟/功耗/温度不变；清 GPU 后仍在）。**未解**。
- 结论：今日 fp8 路径 e2e 可证实收益只有 tilelang linear 同进程 A/B 的 −3.1%/−3.4%；微基准 2×/1.76× 不等于 e2e。

  - [~] **双态排查（2026-12-16 22:10 起）**：
      · `probe/r14_prefill_steps.py`（每步 sync 的 per-step wall）与 `r14_prefill_stepcount.py`（计 step 次数）：
        **fresh LLM 的 1024 prefill = 71–73 steps、total ~3,300 ms**（多数 step ~36.5 ms，有 1 步 700–850 ms）。
      · `bench_p7` 的 [5] 1024（warm 后）实测 **901.9 ms / steps=3**（`P7_STEP_COUNT=1`，sc1）。
        ⇒ **同一个 1024 prompt：bench 是 3 step / 900 ms，fresh probe 是 71 step / 3,300 ms**；
        chunk 划分（scheduler 状态）差异极大。**下一步查 chunk 大小由什么决定**（是否与
        之前的 request/缓存/调度器内部状态有关），以及双态是否就是 chunk 数变化。
      · 注意 probe 里每次 step 后 sync 会放大 per-step 时间，不能直接和 bench 比较绝对值；
        但 step 次数是确定的。

  - [~] **双态排查续（22:30–23:05）**：
      · 「70 空步」来源查明：`csrc/engine/scheduler.hpp` 的 NORMAL 引擎 prefill 尝试点：
        `is_all_point = (decode_step % prefill_attempt_interval == 0)`，默认 `prefill_attempt_interval=70`、
        `prefill_any_attempt_interval=100`（environ.py）。**bench_p7 在 LLM 创建前 setdefault 两者=1**（line 111-112）
        → 每步都能 prefill 尝试；我的 probe 只调了 setup_common_env（这两个 env 不在其内）→ 默认 70
        → 空 decode step ×69 + 1 次 prefill = 71 steps、~3,300 ms（`[SL]`/`[STEPS]`）。
      · bench（env=1）的 [5]：[5] 前 `decode_step=65`、free_blocks=2777x、unfinished=0；
        快态 1024：3 steps / 890–940 ms；8192：3 steps / 3314–3324 ms（sc1–sc4 连续 4 次快态、全 3 步）。
      · 未抓到 bench 中的慢态（sc5–sc8 在跑）→ 慢态下的 step 数是不是仍=3 待定。
      · `bench_p7` 的 P7_STEP_COUNT 曾递归（每次 plen 重复包装 eng.step）→ 已修为只包装一次。
      · musa-stress-4 仍占 GPU 4–7 (99%)；GPU0-3 正常。

  - [~] **双态 = placeholder 步数不同（23:05–23:20 的发现）**：
      · 快态 1024（sc8）：3 steps，lens `[[], [1024], []]`（1 空 + 1024 + 1 空），wall 890；
        快态 8192：3 steps `[[], [8192], []]`，3299。
      · **慢态 1024（sc7）**：5 steps，lens `[[], [1024], [], [], []]`，wall 1633；慢态 8192（sc5）：5 steps，5678。
        ⇒ **慢态 = 额外 2 个空（placeholder）步**。反推：placeholder 步的代价 ≈ (1633-890)/2 ≈ 366 ms；
        1024 prefill 本体 ≈ 170 ms（因为 `is_placeholder` 仍执行一次完整 model forward +
        sample：`worker.py:124-129` 构造 `_placeholder_seq_metadata(is_prompt)` 并 `execute_main_model`）。
      · placeholder 来源：scheduler 对 NORMAL 引擎的 prefill 尝试点投票 `want = (gpu_cache_usage <= 0.9)
        && _has_prefill_waiting()`（`csrc/engine/scheduler.hpp:313`, `_has_prefill_waiting` 看
        `waiting.front()->schedule.schedulable`），want=False → `_schedule_decode`（无 running → 空）→
        `execute_model_step(is_placeholder=True)` 仍在跑全模型 forward。
      · **待定**：为什么有时多出 2 个空步（变慢）；正加 per-step 的 aux 打印
        （free blocks / waiting prompt len / unfinished / decode_step）到 bench 找触发条件。

      · **慢态细节（sc7 / sc12）**：
        - sc7 1024：5 steps，lens `[[], [1024], [], [], []]`，1633 ms；
        - sc12 8192：5 steps，lens `[[], [], [], [8192], []]`，5646 ms；aux（free, waiting_len, unfinished, decode_step）逐 step：
          `(27765,8192,1,1) (27765,8192,1,2) (27765,8192,1,0) (27765,8192,1,1) (27701,0,1,0)`
        - 快态 sc9–sc11 8192：3 steps `[[], [8192], []]` aux `(…,1) (…,2) (…,0)`。
        - ⇒ 慢态 = 在第一次 prefill attempt（decode_step=1）时 scheduler 返回空（`want` false 或 `_schedule_prefill`
          空手）→ 走过 2 个额外的 placeholder step（全模型 forward），到下一个 attempt point 才真正做 prefill。
        - 已排除的候选：waiting 非空（1024/8192）、unfinished=1、free_blocks 很多且与快态相同。
          待查：`get_gpu_cache_usage()>0.9`（需 total blocks 数）或 `waiting.front().schedule.schedulable`。

  - [~] **双态根因 Candidate（23:30–23:40）：mm processor 让 prompt 的 schedulable=False 直到异步 fetch**
      · aux 显示快态 sc13 8192：`(27763, 8192, 1, decode_step=1, schedulable=0)` → 下一步 `(…, 2, 1)` → 再下一步才 `[8192]`；
        `waiting.front().schedule.schedulable` 初值 0。
      · 来源：`deepinfer/entrypoints/llm.py:159-160`：`if multi_modal_data is None and self.llm_engine.multi_modal_processor is not None:
        multi_modal_data = dict(image_bytes=[], image_sizes=[])` → 文本 prompt 也带非 None 的 mm dict
        → `pybind_sequence.cpp:35` 里 `schedulable = init.input.multi_modal_data.is_none()` → **False**
        → 必须等 `multimodal_processor.add()` 入 worker 队列 → 每 step 的 `multi_modal_fetch` → `fetch()` 收到结果 → `set_schedulable(id)`。
      · 因此在等待 mm 返回的若干 step 里 `want=False`（`_has_prefill_waiting()` 看 waiting.front().schedulable）→
        `_schedule_decode`（无 running → 空）→ `execute_model_step(is_placeholder=True)` 仍跑完整 forward
        ≈ 366 ms/步。**快/慢态 = 这个 mm 异步返回等待 0 步 vs 2 步**（timing 决定）。
      · 验证中：`P7_DISABLE_MM=1`（bench 建好 LLM 后把 `llm_engine.multi_modal_processor=None`）→ 预期
        prefill 恒为 3 steps（无额外 placeholder）。

  - [x] **根因验证（P7_DISABLE_MM=1，bench 建好 LLM 后 `llm_engine.multi_modal_processor=None`）**：
      · mmn1：1024 **2 steps / 827.4 ms**；8192 **2 steps / 3243.9 ms**；`schedulable=1` 从第 1 步起
        （aux `(…,65,1)`）→ 无额外 placeholder。
      · 对比无此设置：快态 3 步（1 个 placeholder），慢态 5 步（3 个 placeholder）。
      ⇒ **确认：文本 prompt 被塞了非 None 的 mm dict（`llm._add_request` 的 `dict(image_bytes=[], image_sizes=[])`）
        → `schedulable=False` → 要等 mm worker 跨进程队列返回-fetch→`set_schedulable` 才可调度；
        等待步数（0 / 2…）随 timing 变化 → 多跑的 placeholder 步（完整 forward ~366 ms）→ 双态。**
      · 修复方向（待做）：text-only（image_sizes 为空）请求在 `MultimodalProcessor.add` 同步完成 / 直接
        set_schedulable（不经过 worker 队列）。需确认 model forward 是否依赖 mapper 产出的 mm keys。
      · 期间遇到：mm run 首次因端口 29560 冲突挂起（旧进程占用）→ 按 PID kill 干净后重跑正常。

  - [x] **修复（2026-12-16 23:50）**：`deepinfer/ve/multimodal_processor.py` 的 `MultimodalProcessor.add`：
      text-only（`image_sizes` 为空且无 `image_spans`）的请求 → 在主进程同步调用 `multi_modal_mapper`
      （只产全 0 的 `mm_token_type`），写回 `multi_modal_dict`，并 `scheduler.set_schedulable(id)`；不走
      worker 跨进程队列。其它（含图）请求路径不变；无 `segment_input`（ve_failed）也安全（`_seg is None`）。
      · 验证（mmf1–3，带 P7_STEP_COUNT=1，未设 DISABLE_MM）：1024 **2 steps / 865.4、853.2、866.1 ms**；
        8192 **2 steps / 3274.4、3283.8、3369.8 ms**；schedulable=1 从第 1 步起。**双态消失（3×3 全单态）**。
      · `P7_DISABLE_MM=1` 时也是 2 steps / 827.4 / 3243.9 ms（一致）。
  - [~] **在稳定基线上复测 A/B**（`scripts/run_ab2_e192.sh`，3 轮交替；只切 3 个源文件
      `scripts/ab_switch_src_e192.sh`，bench/mm 修复不动；B 带 `DEEPINFER_MUSA_GROUPED_TC_BIG_M=1`）→ 进行中。

  - [x] **稳定基线 A/B 完成（2026-12-17 00:15）**：`run_ab2_e192.sh`（只切 3 源文件；bench/mm 修复共用；B 带 BIG_M=1），3 轮交替：
      · A：BS1 68.05 / BS4 125.22 / 1024 850.2 / 8192 3327.6（各轮 1024 = 879.8, 850.2, 829.6）
      · B：BS1 68.77 / BS4 122.99 / 1024 818.7 / 8192 3260.5（1024 = 815.9, 825.1, 818.7）
      · 1024 A 三次全 > B 三次（3/3）→ −3.7%；8192 −2.0%；BS4 −1.8%；BS1 持平。全部 2 steps、无 placeholder。
      · README Round 14 表已更新为新数字 + 稳定性根因与修复说明。
      · worker 文件与本地一致（B + mm 修复）；GPU 0-3 空、无残留进程。
