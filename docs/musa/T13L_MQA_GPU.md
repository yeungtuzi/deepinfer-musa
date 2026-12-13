# T13L: MUSA GPU `*_mqa_logits` 实现与验证报告

## 1. 实现路径与关键设计选择

- **最终路径**：纯 **Triton-MUSA** 端到端设备实现（`deepinfer/musa_ops/kernels/mqa_logits_musa.py`，298 行），无任何 CPU 回退路径：
  1. **反量化内核**（`_dequant_2d_k`、`_dequant_paged_kv_k`）：通过 256 项 `e4m3_lut` / 16 项 `e2m1_lut` + 256 项 `ue8m0_lut` 将 Q/K 负载与 UE8M0 缩放因子解码为连续 `bfloat16`（E4M3 3-bit 尾数与 E2M1 1-bit 尾数乘 2 的幂在 bf16 下无精度损失）。
  2. **融合打分内核（FP32 累加）**：
     - 共享起点 dense 路径（`ks_min == ks_max`）：`_mqa_score_dense_shared_k` 使用 `tl.dot(q, tl.trans(k), out_dtype=tl.float32)` -> `tl.maximum(acc, 0.0)` -> 乘权重 -> `tl.sum`（fp32 归约）-> 超出 `ke[t]-ks0` 填 `-1.0e30` -> 转 bf16 写回。
     - 通用索引路径（ragged dense / `sparse` / `paged` / `paged_sparse`）：由 GPU Triton 索引内核生成 `idx[T, N]`（`>=0` 为有效键行号、`-1` 填 `-1.0e30`、`-2` 空页读零键），`_mqa_score_indexed_k` 统一完成 gather + `tl.dot` + ReLU + 加权归约。
- **放弃 `torch.mm(bf16)` 方案的实测依据**：在 S5000 实测 `torch.mm(bf16)` 将中间结果先截断为 bf16 后再做 ReLU 与异号权重加权求和时，`max_err/ulp = 20.077`（超过 `<= 2 ulp` 门禁）；改用 Triton 寄存器内 `out_dtype=tl.float32` 累加后 `max_err/ulp` 降至 `0.492`。
- **契约细节处理**：
  - `weights[T, W]` 当 `W != H`（上游 `index_attn.py:88` `index_n_heads=32` 而 `H=8`）时，显式按 `h < H` 截取前 `H` 列（`w_stride_t = weights.stride(0)`）。
  - `dim` 严格来自显式参数 `dim` 或 `q_sf.shape[-1]*32` / `q_q.shape[-1]`，**绝不**从 paged `kv_cache` 的 `rec` 字节宽反推。

## 2. 本构建四条语义陷阱的规避方式

1. **`ptr.view(torch.uint8)` 越界与隐式 reshape 被拒**：Triton 内核内使用 `tl.cast(ptr, tl.pointer_type(tl.uint8))` 直接按原始字节指针读取 `uint8`/`int8`/`float8_e4m3fn`（已实测覆盖 `0xBB–0xF7` 字节），并显式传入各维 `stride`。
2. **`float8/int8.to(int32)` 按值重解释**：全程不在 torch 侧对量化张量做 `.to(int32)`，由 Triton 按无符号字节加载后直接查主机预生成的 `e4m3_lut`/`e2m1_lut`。
3. **逐元素 `reshape`/`index_select` 保留陈旧内容**：完全取消逐元素张量拼接，E2M1 奇偶 nibble 解包与 paged cache 汇聚均在 Triton 内核寄存器内通过掩码写回新缓冲区完成。
4. **`expand`+`reshape` 广播失败与 `torch.ldexp` 缺陷**：广播全部在 Triton tile 内完成；UE8M0 缩放表在主机侧用 `uint32` IEEE-754 位模式 `(c << 23)`（含 `c=0` -> `0x00400000`、`c=255` -> `0x7F800000`）生成 `ue8m0_lut` 常量表，避开 `torch.ldexp`。

## 3. 数值对拍结果（实测，MUSA_VISIBLE_DEVICES=0,1）

独立纯 NumPy fp64 参考（标量 `float(2)**(int(c)-127)`），每用例两组不同随机种子并校验输出差异，`pytest` 原始输出 `5 passed in 14.97s`：

| 用例 | 形状 / 特征 | cos（判据 `>=0.9995`） | max_err/ulp（判据 `<=2.0`） | 来源 |
|---|---|---:|---:|---|
| `test_dense_tiny` | `T=2,H=2,D=64,klen=8` ragged fp4×fp8 | `0.999999` / `1.000000` | `0.414` / `0.350` | 实测 |
| `test_dense_medium_wide_w_and_f8_bytes` | `T=64,H=8,W=32,D=128,klen=512` + `float8_e4m3fn(0xBB–0xF7)` | `0.999999` / `0.999999` / `1.000000` | `0.492` / `0.591` / `0.382` | 实测 |
| `test_dense_fp4` | `T=32,H=8,D=128,klen=256` fp4×fp4 | `0.999999` / `0.999999` | `0.487` / `0.486` | 实测 |
| `test_sparse_prefill` | `T=4,H=4,D=128,K=64,B=8` 含 `-1` 及全 `-1` 行 | `0.999999` / `0.999999` | `0.404` / `0.470` | 实测 |
| `test_paged_dense_and_sparse` | `T=4,H=4,D=128,blk=4` 含空页与无效块 | `0.999998–1.000000` | `0.358–0.454` | 实测 |

## 4. 性能基准（实测，MTT S5000，端到端含反量化 + 打分）

脚本 `scripts/probes/bench_mqa_logits_musa.py`（3 次热身 + 15 次中位数，对照 fp8 峰值 703 TFLOPS 与 CPU 兜底 5492.0 ms）：

| Shape `(T, H, D, klen)` | Median (µs) | Median (ms) | 等效 TFLOPS | 峰值达成率 (703T) | 较 CPU 兜底加速 | 来源 |
|---|---:|---:|---:|---:|---:|---|
| `(4096, 8, 128, 4096)` | `2574.5` | `2.574` | `13.35` | `1.90%` | `2133.2x` | 实测 |
| `(16384, 8, 128, 16384)` | `35281.9` | `35.282` | `15.58` | `2.22%` | `-` | 实测 |

## 5. 未覆盖项与后续事项

1. **尚未接入 `deep_gemm_shim.py`**：本任务按文件边界独立交付内核/测试/bench，接线待 T13k7 完成后在后续任务合入。
2. **算力峰值达成率提升空间**：Triton `tl.dot(bf16)` 当前端到端达成率为 `1.90%–2.22%`（纯打分内核仅 `3.94%–4.67%`，`MUSA_PERF_PITFALLS.md` §1 指出 Triton bf16 `tl.dot` 上限约 90–95 TFLOPS）；后续若需进一步提速，可改用 TileLang fp8/bf16 MMA + fp32 累加替换 `_mqa_score_*` 内核。
3. **边界组合**：`paged_sparse` 在真实模型下经 `convert_kv_index` 传物理槽位；`block_tables` 逻辑块模式与 `paged` 的非空 `indices` 参数已在内核实现但尚未在独立测试中专门构造非顺序 `query_indices` 用例，且 `D > 128` 分块（`BLOCK_D < D` 循环）尚未支持（当前模型 `D=128`）。
