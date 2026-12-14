# `xiaotu-sglang` → `deepinfer-musa` MUSA 优化复用映射表

> 整理日期：2026-12-14。参考源：同工作区 `/root/lvllm/repos/xiaotu-sglang`（已在 MTT S5000 上跑通同款 `DeepSeek-V4.1-Flash-1017` / `qfnmx`）。
> 原则：P4/P5 前期先保**正确性**（先算对，再算快）；P5b/P6/P7 性能优化阶段按本表逐个嫁接，每项必须保留 `DEEPINFER_MUSA_DISABLE_FAST_<OP>=1` 回退开关并通过 P5 数值门禁（`cos >= 0.9995`）。

## 1. 可直接嫁接的算子与运行时资产

| 目标阶段 | `xiaotu-sglang` 源文件 | `deepinfer-musa` 嫁接目标 | 对应性能/功能痛点 | 注意事项 |
|---|---|---|---|---|
| **T15 (P5b)** MoE MXFP4 分组计算 | `tools/csrc/mp31_mxfp4_moe.mu`<br>`tools/build_mp31_mxfp4_moe.sh`<br>`patches/mxfp4_fastmoe.py`<br>`patches/mxfp4_decode_gemv.py` | `deepinfer/musa_ops/shims/deep_gemm_shim.py`<br>（`m_grouped_fp8_fp4_gemm_nt_contiguous` 等） | 当前 MoE FP4 走纯 PyTorch LUT 反量化 + `matmul`，是 decode 3.96 s/tok 最大热点之一 | 必须核对 `deepinfer` 中 `int32` 打包 `sf`（4 字节/字）与 `(R, 2*C_stored)` 宽度契约（见 `T14D_MOE_DEQUANT.md`），不可直接重蹈 `fp4_dequant_musa.py` 宽度不匹配问题 |
| **T15 (P5b)** FP8 Prefill / Decode GEMM | `tools/csrc/mp31_fp8_block_gemm.mu`<br>`tools/build_mp31_fp8_gemm.sh`<br>`tools/fp8_prefill_gemm.py`<br>`tools/fp8_gemv_tl.py` | `deepinfer/musa_ops/shims/deep_gemm_shim.py`<br>（`fp8_fp4_gemm_nt`） | 当前 FP8 GEMM 走先反量化再 bf16 `matmul`，仅 ~43.8 TFLOPS（< 703 TFLOPS 的 6.3%） | 严守 `RSK-02` / `MUSA_PERF_PITFALLS.md` §30：任何 Triton-MUSA FP8 kernel 禁止 `num_stages >= 3` |
| **T15 (P5b)** HC 预归一化 GEMM | `patches/hc_pre_bf16_j366.py` | `deepinfer/musa_ops/shims/deep_gemm_shim.py`<br>（`tf32_hc_prenorm_gemm`） | 当前 `tf32_hc_prenorm_gemm` 用 `a.float() @ b.float().t()`（MUSA fp32 算力低） | 按 J366 思路改 bf16 GEMM + fp32 `rsqrt` 归约，需先过 P5 L1 `hc_attn_norm` / `hc_ffn_norm` 数值对拍 |
| **T16 (P5b)** 稀疏 MLA 注意力 | `tools/csrc/mp31_qsa_paged_decode.mu`<br>`patches/sparse_mla_kernels_j363.py` | `deepinfer/musa_ops/shims/flash_mla_shim.py`<br>（`flash_mla_with_kvcache` / `flash_mla_sparse_fwd`） | 当前纯 PyTorch 分块 online softmax 仅 3.6–30 GB/s（不到 S5000 带宽 2.4%） | 对齐本仓实测 KV 布局：主 KV `288 B/tok`（FP4 e2m1 + e4m3/16）、SWA `528 B/tok`（FP8 e4m3 + ue8m0/32） |
| **T16 (P5b)** 融合 K-Norm + RoPE + 量化写 KV | `patches/qfnmx_kstore_fused_j342.py`<br>`patches/qfnmx_store_v4_j338.py`<br>`patches/qfnmx_musa_ops_j391.py` | `deepinfer/model_executor/layers/tilelang_ops/musa/kv_ops.py` | 当前 `_fused` + `_scatter_slots` 多算子拆碎执行、eager kernel 发射开销高 | 对齐 288 B / 528 B 双格式与 `kv_compress_ratio`，保留纯 PyTorch 参考实现作数值对拍基线 |
| **T13b (条件)** 低延迟 EP All-to-All | `tools/csrc/musa_moe_mailbox.mu`<br>`tools/build_musa_moe_mailbox.sh` | `deepinfer/musa_ops/shims/deep_ep_shim.py` | 当前 EP8 all-to-all 约 4.4 ms/步；待计算步时压至 <80 ms 后若通信占比 >30% 再触发 | 同时注意补充 `DP>0` 时槽位携带全局 token id（消除 `test_ep_dispatch_world8` 的 `xfail`） |
| **T17 (P6)** 零分配 MUSA Graph 捕获 | `patches/musa_graph_arena.py`<br>`patches/musa_graph_alloc/arena_alloc.c`<br>`patches/musa_graph_alloc/install_arena_alloc.py` | 新增 `deepinfer/worker/musa_graph_runner.py` | MUSA 捕获期不支持动态内存分配（直接失败） | 捕获前 >= 2 步 warmup 锁静态池；对 DSpark varlen 动态 shape 分桶或安全回退 Eager |

## 2. 坑清单与关键语义经验（`dev-docs/MUSA_PERF_PITFALLS.md`）

在对接或排查 MUSA 内核与 PyTorch 算子时优先查阅 `repos/xiaotu-sglang/dev-docs/MUSA_PERF_PITFALLS.md`：
1. **§30 FP8 Triton `num_stages >= 3` 条件性 IMA**：所有 Triton-MUSA FP8 kernel 强制 `num_stages <= 2`。
2. **非阻塞异步拷贝陷阱（`device.py:618` / `async_h2d`）**：临时未锁页张量做 `non_blocking=True` 拷贝可能在拷贝完成前析构，或与 `MUSA_LAUNCH_BLOCKING=1` 行为不同。
3. **Top-k / Sort 排序坑（`candidate_blocks.py:207,227`）**：0-stride 广播索引 + `topk(..., sorted=False)` 会放大乱序与越界风险；先确保索引 `.contiguous()` 且配对关系不被 `sort` 破坏。
4. **`argsort(stable=True)` 开销与 `.item()` 流水线排空**：避免在每层热循环中调用 `.item()` / `.tolist()`，P5b 优化时优先用设备侧矢量化或独立流批处理。
