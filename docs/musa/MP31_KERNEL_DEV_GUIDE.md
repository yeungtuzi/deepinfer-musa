# MTT S5000 (`mp_31`) Kernel 开发与性能调优手册

> 本文档整理自 `deepinfer-musa` 在 MTT S5000（`mp_31`，60 SMs，8 卡 `EP=8`）上跑通并深度调优 `DeepSeek-V4.1-Flash-1017`（Rounds 7–11 及 8 卡全并发压测）期间的**一线实测数据、硬件规律与踩坑经验**。所有性能数字与结论均经 GPU 2 微基准或 8 卡全量基准实测验证。

---

## 1. MP31 硬件 Roofline 基线与工具链现状

| 维度 | 实测基线 / 约束 | 工程含义 |
|---|---|---|
| SM 数量 | **60 SMs** | `grid <= 60` 在大工作集时刚好吃满；过小会欠饱和，过大且含空 CTA 会拉高发射税 |
| 标量 FP32 ALU 天花板 | **~2.1–2.3 TFLOP/s** | 任何标量逐元素/GEMV 循环只要落回 FP32 `fmaf` 密集计算，无论怎么调 unroll 都卡死在 ~2.3 TFLOP/s |
| 合并 HBM 带宽（写） | **~956–1,760 GB/s** | 线性连续 `uint4`（16B）读写可稳定跑出 950–1,760 GB/s；跨步/散写一旦超出 L2 立即坍塌 4–5× |
| BF16 Tensor Core（`tl.dot`） | **~173 TFLOPS** | 中等批量（`BS >= 4`）下可突破标量 FP32 天花板 |
| FP8 Tensor Core（`tl.dot` E4M3FN） | **~365 TFLOPS**（实测分组 GEMM 较 BF16 快 **2.1–2.8×**） | 带宽减半 + 双倍算力，是突破 MoE / GEMM Decode & Prefill 墙的核心引擎 |
| `tilelang` 0.1.15 状态 | **无 MUSA 后端**（`docs/musa/PROBE_TILELANG_MUSA.md`） | 不可用于 `mp_31` 编译融合算子；自定义融合算子必须使用 **原生 `.mu` (`mcc`) + Triton-MUSA** |

---

## 2. 硬件铁律 1：标量 FP32 天花板（`2.3 TFLOP/s`）与 HBM 破局

1. **Grouped MXFP4 GEMV (`m_grouped_mxfp4_lean`) 天花板**：
   - 实测在 `1×8 / 2×8 / 3×8 / 6×8 / 6×32` 上，`lean` 全部死死锁在 **`~2.32 TFLOP/s`**，因为每权重元素都要走 FP4 ALU 点积。
2. **Dense FP8 GEMV (`M=1`) 破局（`uint4` + hoist `sf_row` + 1 次 `fmaf/16 elems`）**：
   - 将内循环从逐元素/多 `fmaf` 改为 `uint4` 16B 加载 + `__musa_cvt_fp8x2_to_halfraw2` + `__half22float2` + row 维度 `sf_row` 指针外提（每 16 元素只做一次 `fmaf(d, sc)`），实测 `M=1` 突破至 **`926 GB/s`**（`wo` 从 `69.2 us` 降至 `45.3 us`；240 次投影合计 `10.29 -> 8.36 ms`）。
   - **不要盲目给 `M >= 4` 上大向量寄存器展开**（见 §6 寄存器溢出悬崖）：`M=1..2` 用 `uint4` 双路/k-split，`M >= 3` 保持瘦身 `uint2` + 单 `wf[8]`。

---

## 3. 硬件铁律 2：冷分支与 `__noinline__` 寄存器膨胀悬崖（3.6× 慢！）

**实测事故（`task-4172` / `task-4182`，`dequant_mxfp4_active_fp8` 48 专家 `gu+dn` 微基准）**：

| 核函数写法 | `n_act=1` | `n_act=2` | `n_act=6` | 有效带宽 | 说明 |
|---|---:|---:|---:|---:|---|
| `V0_inl`（`if sf in [113..124] SWAR else inline pack_fp8x4_hw`） | `271.6 us` | `430.8 us` | `1022.5 us` | `199–317 GB/s` | **运行时 `else` 一次都没进**，仍慢 3.6×！ |
| `V2_noinl`（冷路径抽成 `__noinline__` 函数） | `272.9 us` | `430.1 us` | `1015.1 us` | `198–319 GB/s` | ABI 栈帧保存/寄存器保留导致几乎同幅度慢！ |
| `V3_f2hw`（`float2 lut + pack_fp8x4_hw`） | `358.2 us` | `640.7 us` | `1710.4 us` | `151–189 GB/s` | 大量逐字节浮点打包受硬件指令吞吐瓶颈限制 |
| `V5_pureint_else`（纯整数 `else`，无浮点/无 `hw cvt`） | — | — | `+113 us` 额外开销 | — | 比无分支版本在 `6×8` 多花 `113 us` |
| **`V1_noelse`（纯净无分支 1 KB SMEM SWAR）** | **`76.3 us`** | **`132.8 us`** | **`339.0 us`** | **`708–956 GB/s`** | **极速且比写 2× 字节的 BF16 (`545.4 us`) 快 1.6×** |

### 工程准则
- `mcc` 对核函数内**最坏控制流路径**全局分配寄存器并禁用部分指令调度优化。在带宽敏感的热核里，**绝不能保留重型 `else` 回退分支或 `__noinline__` 调用**（哪怕通过 `__builtin_expect` 标记永不命中也不行）。
- **正确范式**：在 **eager / Graph warmup 阶段（`capturing == False`）** 对静态权重张量做一次范围校验并借助 `weakref + data_ptr + _version` 缓存；运行时热点 `.mu` 核函数保持**100% 无分支快速路径**，越界情况在 Python 调度层直接回退到通用 BF16 2S-TC 核。

---

## 4. 无损 MXFP4 → FP8 E4M3FN SWAR 位移与双倍 Tensor Core 突破

### 4.1 数学原理（100% 比特精确，零误差）
- 检查 `DeepSeek-V4.1-Flash-1017` 全量 48 个 safetensors 分片确认：全部路由专家权重 `scale_inv` (`UE8M0`) 严格落在 **`sf_code ∈ [112..124]`**（即 `2^-15 .. 2^-3`）。
- 统一左移 **`EXP_SHIFT = +9`（即权重放大 `2^9` 倍）**，并在激活 `blk128` 块缩放因子中预乘 `w_inv_scale = 2^-9` 抵消：
  - `FP4 (E2M1)` 尾数集为 `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`；
  - 乘以 `2^(sf_code - 127 + 9)` 后，所有非零值指数恰好落在 E4M3FN 合法区间 `[2^-6 .. 2^8]`：
    - 当 `k = sf_code - 112 >= 1`（`sf ∈ [113..124]`）：连同 `mag=1 (0.5)` 在内的全部数值都是 E4M3FN **正规数**，高 4 位指数只差 `k << 3`；
    - 当 `k == 0`（`sf == 112`）：仅 `mag=1`（`0.5 * 2^-6 = 2^-7`）落入 E4M3FN **最大亚正规数 `0x04`**，其余 `mag >= 2` 仍为正规数。
- 因此用 **1 KB 共享内存 `uint32_t lut_swar[256]`**（低 16 位存两个半字节的 `base112` 字节，高 16 位存掩码 `mag==0 -> 0x00`, `mag==1 -> 0x7C`, `mag>=2 -> 0x78`），令 `d = (k == 0) ? 0x04u : (k << 3)`、`d2 = d | (d << 8)`：
  ```cpp
  fp8x2 = (e & 0xFFFFu) + (d2 & (e >> 16));
  ```
  仅 **1 次 `&` + 1 次 `+`** 即同时转换 2 个权重元素，经全字节覆盖实测（`256 × 13` 组合）：**`byte_diff = 0 / 6656`（100% 比特无损）**，且显存写出流量与 Tensor Core 权重带宽相比 BF16 **直接减半（70.8 → 35.4 MB/专家）**。

### 4.2 跳过 80× `_dequant(a)`：直通 FP8 `gk32 → blk128` 重缩放
- `deep_ep.dispatch` 已直接产出 `(aq, asf_i32)`（`gk=32` 的 packed `UE8M0`）。
- 旧路径先调 `_dequant(a)` 还原 BF16 再送计算，每步白白多出 80 次独立核启动与中间 BF16 读写。
- `rescale_active_fp8_gk32_to_blk128_kernel` 每 warp 处理一个 `128` 元素块（1 次 `int32` 读取全部 4 个 `ue8m0` 子块缩放），找 `smax = max(sc4[0..3])`：
  - 与 `smax` 相等的子块**零计算直接原样拷贝**；
  - 其余子块用 `__musa_cvt_fp8x2_to_halfraw2` + `__half22float2` 乘 `2^(sc - smax)` 再通过硬件 `f32x4_to_e4m3fn_u32` 重打包；
  - 单步耗时仅 **~20 us**，且端到端 `SWAR112_FP8` 精度达 **`cos = 0.999998`**。

### 4.3 MoE 双路径硬件分派律（`BS=1` vs `BS=4` vs `Prefill`，含真实 `EP=8` 负载陷阱）
在 GPU 2 与 8 卡真实 `EP=8 / DP=8` Decode 负载下测得以下关键分化（`gu+dn` 合计）：

1. **真实 `BS=1 (DP=8)` 并非 `m_each=1`，而是 `m_each=8`（同一提示跨 8 卡命中同一群专家）！**
   - `dirLean` (`m_grouped_mxfp4_lean_kernel<1, 1>`) 仅支持 `TM=1`；当每个活跃专家 `m_each=1..2` 时只需 `90–145 us`，但遇到真实 `DP=8` 导致 `m_each=8` 时，权重被迫重复读取 **8 遍**，8 卡 `decode - placeholder` 反升 **`+10.77 ms`**（`24.08 -> 34.85 ms`，拖慢 `BS=1` 至 `100.52 ms`）！
   - 相比之下，`SWAR112_FP8` 每专家权重只读 1 遍并在 Tensor Core 上共享复用：`1×8 / 2×8 / 3×8` 仅 **`201 / 278 / 357 us`**（40 层 **`8.0 / 11.1 / 14.3 ms`**），远胜 `2S_BF16`（`324 / 464 / 597 us`）和 `dirLean`！
2. **`BS=4` 热点专家 `m_each=24..32` 时，必须切换 `BM=32` 避免权重读两遍**：
   - `BS=1`（`M <= 64`）保持 **`BM=16`** 最快（`1×8 = 201 vs 215 us`）；
   - `BS=4`（`M > 64`, `M_max=192`）切换 **`BM=32`** 后，`6×24 / 6×32` 从 `735 / 814 us` 降至 **`609 / 613 us`**（40 层再省 **`5.1–8.1 ms`**），同时仅需半倍权重 scratch（`1.05 GiB` vs `2.11 GiB`）。
3. **TMA 列主序 `b_sf` 额外代价极微**：在 `n_act = 1/2/6/12` 上，真实 TMA 列主序 `b_sf`（`stride(1)=1, stride(2)=4608`）相对行主序仅差 `-0.4 / +2.1 / +12.9 / +32.0 us`。

| 场景（真实 8 卡 `EP=8` 负载） | `2S_BF16` | `SWAR112_FP8 (BM=16)` | `SWAR112_FP8 (BM=32)` | 默认决策 (`TC_MIN_M=33`) |
|---|---:|---:|---:|---|
| **`BS=1` (`1×8 ~ 3×8`, `aq_rows=48`)** | `324–597 us` | **`201–357 us`** | `215–367 us` | **`SWAR112_FP8 (BM=16)`**（`dirLean` 默认关，仅按需开） |
| **`BS=4` 均衡 (`6×8 ~ 6×16`, `aq_rows=192`)** | `945–949 us` | `553–558 us` | `592–597 us` | **`SWAR112_FP8 (BM=32)`**（全场景无劣于 `2S_BF16`） |
| **`BS=4` 热点 (`6×24 ~ 6×32`, `aq_rows=192`)** | `973–979 us` | `735–814 us` | **`609–613 us`** | **`SWAR112_FP8 (BM=32)`**（较 `BM=16` 再省 `5.1–8.1 ms`） |
| **大 Prefill (`aq_rows > 256`, eager)** | — | — | — | 走现有 `muBLAS` / `bf16_gemm_nt`（`T=8192` ~`2,400 tok/s`） |

---

## 5. 转换原语选型对照（硬件指令 vs SMEM LUT vs 分支 ALU）

| 操作 | 最优实现 | 反面教材（已实测淘汰） | 原因 |
|---|---|---|---|
| FP8 → FP32 解码 | **硬件 `__musa_cvt_fp8x2_to_halfraw2` + `__half22float2`** | 256 项 SMEM `lut_e4m3[256]` | SMEM 随机查表存在 bank conflict，不如硬件双字直转 |
| 小批量 FP32 → FP8 打包 | **硬件 `__musa_cvt_float4_to_fp8x4(..., __MT_SATFINITE, __MT_E4M3)`** | 软件 `f32_to_e4m3fn_u8` 分支转换 | 与软件 E4M3FN 比特一致，且单指令 4 路打包快 4× |
| 权重级海量 FP4 → FP8 | **1 KB SMEM SWAR `lut_swar[256]`** | ① `float2 lut + pack_fp8x4_hw`（仅 `151–189 GB/s`）；② `8 KB lut16[16][256]`（SMEM 占满降占用率 + `70 us` 初始化税） | 权重级解量化是纯粹整数字节重映射，SWAR 避开浮点/HW 打包管线拥堵 |
| FP4 → FP32 LUT（`lean` GEMV / BF16 解量化） | **2 KB SMEM `float2 lut[256]`** | 标量分支 ALU `fp4_val_init(nib)`（含 `?:`） | SMEM LUT 比分支 ALU **快 5×** |

---

## 6. 内存合并、Grid 几何与零负载早退（60 SMs 准则）

1. **连续线性 block 写 vs Warp 按行跨步散写**：
   - `dequant_mxfp4_active_linear_kernel` 采用活跃专家压缩 `sh_e[128]` + 1D 线性块遍历 `gblk = bid*256 + tid`（`grid=360, block=256`），保证线程间 `uint4` 写相邻地址合并写入，实测 **`1,175–1,760 GB/s`**；
   - 按 warp 分配行的跨步 `bc*4` 写模式在工作集超过 L2 后性能**坍塌 4.6×**（`1×8 = 143 us -> 6×8 = 2,544 us`）。
2. **禁止发射海量空 CTA**：
   - `grid((N+3)/4, E=48)` 发射 ~55k 个 CTA 扫 48 专家，仅空 CTA 调度退场开销就达 **`683 us`**；
   - `grid(60, 48)`（每专家固定 60 CTA）在 1 个活跃专家时仅用上部分 SM；先用 `tid==0` 压缩活跃专家列表进 `sh_e[]`，再用 `grid=360` 线性切分所有活跃块，将 `1×8` 从 `393 us` 降至 **`76–103 us`**。
3. **`total_m <= 0` 早退必须在 SMEM LUT 初始化之前**：
   - `dequant_mxfp4_active` 若先初始化 `256`/`2048` 字节 LUT 再判 `n_act == 0`，每次空专家组调用都会白花 `~70 us`；先读 `__ldg(psum_i32 + E - 1)` 判 `<= 0` 直接 `return`，`0×0` 仅 **`~5 us`**。
4. **小 T（`T=1..4`）并行度不足要加大 `stage1/stage2` split**：
   - `mega_mhc` 原 `16` split + `1`-CTA `stage2` 在 80 层耗时 `4.64 ms`；扩到 **`64`-split + `dim3(8, T)` pack 互不重叠并行 `stage2`** 后降至 **`2.14 ms`**（**-2.50 ms**）。
5. **Triton 持久化固定 CTA Grid 慎用**：
   - `grid=240` 持久循环面对 432 个 tile 会产生 **2 wave 尾波量化**（`561 us`），不如让 Triton 按 `(cdiv(N, 64), E)` 动态发射并靠 `if end <= start: return` 秒退（`439 us` / FP8 下 `76–207 us`）。

---

## 7. 寄存器压力与本地内存溢出悬崖（4×–15× 崩盘）

MP31 每个线程的可用物理寄存器极其宝贵，一旦超限编译器会悄无声息地把数组溢出到 Local Memory（HBM/L2）：
- 已实测踩坑案例：
  - `M=4` FP8 GEMV 同时在寄存器缓存 `x0[4], x1[4]` + `wf0[8], wf1[8]` + `acc[4][2]`；
  - `lean8`（`TM=8` 标量 MXFP4 GEMV，手持 `acc[8]` + 权重）；
  - `fast4`（`RN=2, TM=4`）；
  以上全部触发 **4× 至 15×** 断崖式减速！
- **法则**：`M >= 3` GEMV 内循环坚持“瘦寄存器”设计（单组 `uint2` + 单组 `wf[8]` + 外提 `sf_row`，绝不堆叠 `float d[4]`），把寄存器压力让位于 M>=3 的 Tensor Core 路径。

---

## 8. Triton-MUSA 专属陷阱清单

1. **Triton 内手写软解量化（FP4 / FP8）+ `tl.dot` 慢 2–2.5×**：不要在 Triton `for bk` 循环里对每个元素手写 bit unpack + float rescale 再喂 `tl.dot`；正确架构是 **`.mu` 线性前置解量化（1,000+ GB/s）+ 原生 BF16/FP8 `tl.dot`**。
2. **`BK=128` 配 `tl.reshape(..., 2) -> tl.split` 在 Triton-MUSA 会触发布局损坏（输出精度错乱）**，已实测仅在 `BK=64`（若使用 `tl.split`）稳妥，或优先走原生 `.mu` + `FP8 tl.dot`（`BK=128` 无需 `tl.split`）。
3. **`int32` 右移符号扩展 `NaN` 陷阱**：打包的 `UE8M0` scale 用 `int32` 加载时，一旦某字节 `>= 128`，Triton 默认算术右移 `>> 24` 会产生 `0xFF...`，解释成浮点数变成 `inf/NaN`！**右移前必须先 `.to(tl.uint32)`**。
4. **`num_stages >= 3` 条件性 IMA**：保持 `num_stages` 为 `1` 或 `2`（已验证 `num_stages=2` 在 `_grouped_fp8_blk128_mm_graph_kernel` 下稳定且高精度）。

---

## 9. MUSA 内核安全、图捕获与构建纪律（红线清单）

1. **⛔ 严禁将 `__syncthreads()` 放入分支条件内**（如 `if (tid < 128) { ... __syncthreads(); }`）：
   - MP31 上会造成永久 GPU 死锁/挂起（直到 520s 看门狗超时吐 coredump），且容器内挂起进程必须**先核对容器内真实 PID 再按 PID `kill -9`**（宿主机 PID 命名空间不同！严禁 `pkill -f`）。
2. **明确核对 `.so` 输出与加载路径**：
   - `_load_lib()` 加载 `/h/deepinfer-musa/deepinfer/musa_ops/csrc/_mp31_deepinfer_kernels.so`；编译 `-o` 路径绝对不能写错成 `kernels/_mp31_deepinfer_kernels.so`，编译后立刻用 `nm -D` 复核导出符号，用 `python3` 加载跑单测。
3. **MUSA Graph 捕获期铁律**：
   - 捕获期间（`torch.musa.is_current_stream_capturing()`）**严禁调用 `.item()` / Host 同步 / `new` 动态池分配**：
   - Scratch 池必须按 `(pool_name, dev_idx)` vs `(pool_name, dev_idx, stream_ptr)` 双轨隔离且提前在 `# warmup` 阶段分配好；
   - 元数据校验（如 `b_sf ∈ [112..124]`）必须在 warmup 阶段完成并按 `(weakref, data_ptr, numel, _version)` 缓存，捕获期缓存未命中宁可安全返回 `False` 回退，绝不调用 `.item()`。
   - **⚠️ `@torch.inference_mode()` 张量无 `_version`**：在 `warm_up_model` / 推理热路径下对 inference tensor 访问 `t._version`（或 `getattr(t, "_version", 0)`）会直接抛出 `RuntimeError: Inference tensors do not track version counter.`！必须先检查 `t.is_inference()`（返回哨兵 `-1`）并包 `try/except RuntimeError`。
4. **`int32` vs `uint8` scale 步长单位与 TMA 列主序视图**：
   - `int32` scale 指针下标按 `int32` 元素计数（4 块打包在一起，`bc >> 2`）；`uint8` 按字节计数；
   - 真实模型权重 `b_sf` 与激活 `a_sf` 在 MUSA 上为 **TMA 列主序 `int32`**（如 `(48, 4608, 40)` 配 `stride(1)==1, stride(2)==4608`）：PyTorch 禁止对 `stride(-1) != 1` 的 `int32` 直接调用 `.view(torch.uint8)`！Python 校验必须用 **`b_sf.transpose(-1, -2).view(torch.uint8)`**（零拷贝）或显式判断 `stride(-1) == 1`，C++/Triton 核必须显式传递 `stride(0), stride(1), stride(2)`。
5. **Warp Shuffle 活跃掩码**：所有参加 `__shfl_*_sync(0xFFFFFFFFu, ...)` 的 32 条 lane 必须全部可达，绝不能在提前 `return` 的半 warp 上做全掩码规约。
6. **MoE 编码分派规范**：
   - `M < 33`（极小测试形状）→ `TM=4` `lean` (`m_grouped_mxfp4_gemv_musa`，仅当显式设 `DEEPINFER_MUSA_DIRECT_FP8_GROUPED_GEMV=1` 且 `m_each <= 2` 时启用 `dirLean`)；
   - `BS=1..4` Decode（`aq_rows >= 33`, `b_sf ∈ [112..124]`）→ `rescale_active_fp8_gk32_to_blk128` + `SWAR112` + `_grouped_fp8_blk128_mm_graph_kernel`（`BM=32 if M > 64 else 16`）；
   - `b_sf` 超范围兜底 → `_dequant(a)` + `dequant_mxfp4_active_bf16` + `_grouped_bf16_mm_graph_kernel`。

---

## 10. 图外 Decode 元数据 / 采样 / ZOS 算子 GPU 融合（Round 11 实测经验）

1. **必须用 `scripts/build_musa_kernels.sh` 带 `-lmusart -lmusa` 链接 `.so`**：
   - 原生 `.mu` 中一旦新增 kernel launch、`musaMemsetAsync` 等 runtime API 调用，裸跑 `mcc -shared ...` 会产出缺少 `DT_NEEDED` 的 `.so`，在 Python 首次 `ctypes.CDLL` 时报 `OSError: undefined symbol: musaLaunchKernel`。更隐蔽的是若加载器提前置了 `_LIB_TRIED = True`（[mp31_gemm_musa.py](file:///root/lvllm/repos/deepinfer-musa/deepinfer/musa_ops/kernels/mp31_gemm_musa.py#L21-L28)），后续调用会全部静默退回 Python fallback 而不报错。
   - **规范**：始终运行 `bash /h/deepinfer-musa/scripts/build_musa_kernels.sh`（显式 `-L"${MUSA_HOME}/lib" -Wl,-rpath,"${MUSA_HOME}/lib" -Wl,--no-as-needed -lmusart -lmusa`），并在编译后立刻用 `python3 -c 'import ctypes; ctypes.CDLL(...)'` 实测装载。
2. **容器内 `pytest` 入口必须指向 `.venv`**：
   - `/usr/local/bin/pytest` 挂载在全局 Python 上，不包含 `.venv` 里的 `tile_kernels` 等扩展包；即使已 `source env_musa.sh`，直接敲 `pytest` 仍会在收集阶段报 `ModuleNotFoundError: No module named 'tile_kernels.torch'`。必须始终执行 **`python3 -m pytest`**（对应 `/h/deepinfer-musa/.venv/bin/python3`）。
3. **图外微算子融合的真收益来自消灭隐藏的 GPU-CPU 同步与 Python 调度碎片**：
   - `copy_block_tables_tl` 中看似无害的一句 `total_q = int(_int64(cu_seqlens_q)[-1])`、`get_accept_result_host` 的 `_host_list(...)`、以及 `fused_sample_ops` 的 `temps.max().item()` + 全词表 `.float()` / `scatter_` 会在每个 Decode 步制造数毫秒阻断与大量小 launch。
   - Round 11 将 `prepare_v4_decode_metadata`、`copy_block_tables`、`fused_sample_greedy_fast`、`prepare_verification_metadata`、`expand_sampling_params`、`map_lookup`、`gather_rows_zero_oob`、`gather_input_ids_zos`、`gather_engram_tokens_zos`、`get_accept_result` 共 10 个图外算子下沉到原生 `.mu`，**单卡 Decode `BS=1` 非图核心步骤总计加速 2.4×–10.4×**，将稳态 `step_total` 从 `64.81 ms` 压至 **`61.901 ms` (`16.15 tok/s`)**、`BS=4` 从 `111.45 ms` 压至 **`105.04 ms/step` (`38.08 tok/s`)**、`GREEDY64` 从 `4750.9 ms` 压至 **`4482.0 ms`**。
4. **MUSA 类型与语义细节避坑（实测验证）**：
   - **`torch.uint64` 无 PyTorch `IndexMusa` 分发**：PyTorch MUSA 对 `uint64` 张量调用 `.index_select` 会直接失败；在 `.mu` 核中直接将指针强转为 `const uint64_t*` / `uint64_t*`（如 `mp31_expand_sampling_params` 的 `seq_seeds`）即可零转义拷贝完成原生 GPU gather。
   - **MUSA `.max(dim=-1)` 的 `-inf` 归约 quirk**：在部分 `torch_musa` 规约算子上 `float("-inf")` 会被夹成 `-FLT_MAX` (`-3.4028235e+38`)，导致含 `-inf` 期望值的 `torch.equal(..., ref)` 误判；验证精确 IEEE `-inf` 语义时参考函数应在 CPU 计算后比较 `out.cpu()`。
   - **`map_lookup` 重复 key 语义**：MUSA 契约（[test_spec_ops_musa.py](file:///root/lvllm/repos/deepinfer-musa/tests/musa/test_spec_ops_musa.py#L276)）约定同一行重复 key 时以**最后出现的最大列下标**为准，并行归约须比较 `col > best_col` 而非 `val > best_val`。
   - **CTA 统一早退与 Graph 捕获保护**：含 `__syncthreads()` 的 `.mu` 核仅允许依赖 `blockIdx` 的一致条件在第一个 `__syncthreads()` 之前整体 `return`（如 `fused_sample_greedy_fast_kernel` 检查 `meta_ok` 与 `s_row_ok`）；内部使用 `bad_flag.item()` 主机判定的快路径必须在 Python 包装层检查 `if torch.musa.is_current_stream_capturing(): return False`，保证 Graph 捕获期安全回退。
   - **IEEE-754 位域判别替代 `<cmath>` 宏**：在 `--offload-arch=mp_31 -O3` 下直接用 `__float_as_uint(v)` 位掩码判断 NaN/Inf（`(& 0x7FFFFFFFu) > 0x7F800000u`）及 `__uint_as_float(0xFF800000u)` 构造 `-inf`，规避 fast-math 宏优化隐患。

---

## 11. 8 卡并行拓扑（DP/EP/CP）、聚合口径与高并发（BS=1..256）运行红线

### 11.1 并行架构与基准口径（澄清 `T=8192 ~2,400 tok/s` 是否用满 8 卡）

1. **默认拓扑为 `DP=8, EP=8, CP=1`**：
   - [config.py](file:///root/lvllm/repos/deepinfer-musa/deepinfer/config.py#L161-L162) 在 `data_parallel_size=0, cp=1, ep=8` 时自动按 `DP = EP // CP` 设为 `DP=8`。
   - `bench_p7.py` 与 `examples/benchmark.py`（`prefill_tokens_per_s_per_gpu`）报告的是**单卡吞吐口径**——实测时 8 卡在 `dist.barrier()` 后各自独立输入 1 条 `T=8192` 请求（总计并行处理 `8 × 8192 = 65,536` tokens），因此单卡 `2,408.61 tok/s`（R9）/ `2,386.81 tok/s`（R10）对应的 **8 卡整机并发 Prefill 聚合吞吐约为 `19.1K–19.3K tok/s`**（进一步拉高并发至 `BS=256` 实测可达 **`21,684.06 tok/s`**）。
2. **无传统 Attention TP（Tensor Parallelism）**：
   - DeepInfer 架构原生不设 `tensor_parallel_size`（[config.py](file:///root/lvllm/repos/deepinfer-musa/deepinfer/config.py#L150-L174)）；Dense/Attention 权重在 8 卡各自复制（单卡仅 ~`10.7 GiB`），仅 MoE 路由专家走 `EP=8`、Engram 走 `ENP=8`，避免每层 Dense AllReduce 且不缩减 KV Cache 容量。
3. **Context Parallelism（`CP > 1`）上游能力与 MUSA 现状**：
   - 上游架构支持 `context_parallel_size > 1`（`DP = EP // CP`，如 `EP=8, CP=4/8`，见 `attn.py:572`、`mlp.py:375`、`input_metadata.py:185`），但 **MUSA 侧尚未移植 CP 专用算子**（[stubs.py](file:///root/lvllm/repos/deepinfer-musa/deepinfer/model_executor/layers/tilelang_ops/musa/stubs.py#L21-L22) 中 `prepare_cp_mirror_tl` 与 `yoco_cp_boundary_fused_tl` 仍为 stub 占位）。
   - **工程取舍**：对 `T=8192` 这类中长序列开 `CP=8` 会令每卡仅分得 `1,024` token，单卡算力饱和度下降且引入 CP 通信，单卡均速反而跌回 `~1,000–1,200 tok/s` 以下（参考单卡 `T=1024` 仅 `1,242 tok/s`）；高吞吐服务应保持 **`CP=1, DP=8, EP=8`**，仅在 `32K/64K/128K` 超长上下文需要压低单条 TTFT 时才应投入打通 `CP > 1`。
4. **单请求非对称并发（`BS_total=1`）协同与长序列 `EP=8` 加速**：
   - 仅 rank 0 持有请求时，[llm_engine.py](file:///root/lvllm/repos/deepinfer-musa/deepinfer/engine/llm_engine.py#L665-L679) 的 `has_unfinished_requests()` 通过 CPU DP 组 `dist.all_reduce(MAX)` 通知其余 7 卡执行 `is_placeholder=True` 与 rank 0 锁步退出；
   - 单请求 `T=8192` Prefill 虽仅 rank 0 做 Attention/Dense，但 MoE 路由专家仍经 `EP=8` 分摊到 8 卡计算，实测单条 `8K` 达 **`3,443.03 tok/s`（`2,379.30 ms`）**，快于 8 卡并发各自算 1 条 `8K` 时的单条延迟（`~3.4s`）。

### 11.2 多档 MUSA Graph 捕获对齐与 Scratch 复用（`BS=1..256`）

- `build_graph_batch_sizes(max_size=32, interval=8)`（[cuda_graph_runner.py](file:///root/lvllm/repos/deepinfer-musa/deepinfer/worker/cuda_graph_runner.py#L41-L51)，`DEEPINFER_CUDAGRAPH_BATCH_SIZE_INTERVAL=8`）自动生成 `[1, 2, 4, 8, 16, 24, 32]` 7 档单卡图，精确覆盖 8 卡总并发 `BS_total = 1/8, 16, 32, 64, 128, 192, 256`。
- `_get_capture_safe_1d("w_fp8", ...)`（[mxfp4_grouped_triton_musa.py](file:///root/lvllm/repos/deepinfer-musa/deepinfer/musa_ops/kernels/mxfp4_grouped_triton_musa.py#L171-L198)）按 `(pool_name, dev_idx)` 跨 7 档捕获复用同一份 `w_fp8` 显存缓冲，避免 7× 显存重复占用；在 `BS=256`（单卡 `32` 序列、`n_slots <= 1536 <= 4096`）下全程命中 `SWAR112_FP8` TC 与零同步 EP 快路径。
- **8 卡全聚合基准结论**（`input_len=1024`，冷请求，稳态 `32` 步 Decode，详见 [P7_OPTIMIZATION_LOG.md](file:///root/lvllm/repos/deepinfer-musa/docs/musa/P7_OPTIMIZATION_LOG.md) §14）：
  - Prefill 聚合峰值 **`21,684.06 tok/s`**（`BS=256`），Decode 聚合峰值 **`920.79 tok/s`**（`BS=256`）；
  - 延迟友好甜点区在 **`BS=8..32`**（`BS=32` 保持 `89.11 ms/tok` / `11.22 tok/s/req`，聚合 `359.10 tok/s`），`BS=32 -> 64` 间存在明显 TPOT 跳升（`89.11 -> 140.76 ms/tok`）。

### 11.3 高并发压测实测踩坑红线（`BS=1..256`）

1. **`gpu_memory_utilization=0.90` 在 `BS=128` Prefill 触发单卡 OOM 并引发其余 7 卡看门狗超时**：
   - `max_num_seqs=32` 配 `gpu_memory_utilization=0.90`（KV Cache 预占 `10.84 GiB`）时，`task-4637` 在 `BS_total=128` 走到 [deep_gemm_shim.py](file:///root/lvllm/repos/deepinfer-musa/deepinfer/musa_ops/shims/deep_gemm_shim.py#L418)（`_dequant(a)` 临时 BF16 缓冲需申请 `2.53 GiB`，Rank 4 此时仅余 `2.11 GiB` + `4.58 GiB` 保留碎片）触发 `torch.OutOfMemoryError` 退出；其余 7 卡在 MCCL/EP dispatch 死等直到 MUSA 看门狗报 `launch timed out`（`583.6s`）。
   - **规范**：高并发（`max_num_seqs >= 16..32`）必须将 **`gpu_memory_utilization` 收紧至 `0.80`**（额外腾出约 `8 GiB` 峰值工作显存，仍保留 `~2.85 GiB` / `26,848` KV block，远超 `BS=256 × 1062` 需求）。
2. **禁止在捕获 MUSA Graph 后组合修改 `max_num_batched_tokens=8192` + `torch.musa.empty_cache()` + 循环内单卡非对称 `torch.musa.synchronize()`**：
   - `task-4674` 同时将 `max_num_batched_tokens` 从 `16384` 改为 `8192`、并在流程中加入 `torch.musa.empty_cache()` 与单卡非对称同步，导致 `warmup #2`（`8×1024=8192` tokens/卡）触发全 8 卡 `100% GPU + 99% CPU` 永久挂死。
   - **规范**：保持久经验证的 `max_num_batched_tokens=16384`，不在已捕获 MUSA Graph 的引擎运行期间随意调用 `torch.musa.empty_cache()` 或单卡同步；压测计时统一使用全 8 卡 `dist.barrier()` + CPU `time.perf_counter()`。
3. **强杀挂死 8 卡任务后的单卡驱动延迟复位与 `guard_gpu.py` 少拾卡（`world=7`）陷阱**：
   - `kill -9` 强杀异常挂起的 8 卡进程后，个别卡（实测 GPU 1 / GPU 2）驱动上下文复位会滞后 **15–30 秒**（短暂维持 `~69 GiB / 100%`）；若立刻 `source env_musa.sh`，`guard_gpu.py --pick` 会排除该卡并静默拉起 `world=7`（实测 `task-4723` 仅映射 `0,1,3,4,5,6,7`）。
   - **规范**：重启前必须轮询 `mthreads-gmi` 至 8 张卡全部 `< 512 MiB` 且利用率 `0%`，并在启动脚本显式断言 `[ "$MUSA_VISIBLE_DEVICES" = "0,1,2,3,4,5,6,7" ]`。
4. **直调 `llm_engine.step()` 须用 `RequestOutput.clone(raw_output)` 解包**：
   - `llm_engine.step()` 返回 C++ `np.uint64` 句柄；直接读取 `.request_id` 会抛 `AttributeError: 'numpy.uint64' object has no attribute 'request_id'`（导致 rank 0 崩溃、其余 7 卡阻塞）。须遵循 [llm.py](file:///root/lvllm/repos/deepinfer-musa/deepinfer/entrypoints/llm.py#L181) 调用 `RequestOutput.clone(raw_output)` 后再访问字段。

---

## 12. 方案 B：MP31 原生 MXFP4 MegaMoE（MTLink P2P IPC + SMEM 直查表）实测经验

> 基于 `MooreThreads/mate` v0.2.8.post3 与 `MUTLASS` 改造，将 Decode（`T <= 128` tokens/rank）阶段 40 层 MoE 的 `EP dispatch + 2×Grouped GEMM + SwiGLU + EP combine` 收口为 2 个持久化 TME + SQMMA Mega-Kernel（[mp31_mxfp4_mega_moe_stage1.hpp](file:///root/lvllm/repos/deepinfer-musa/deepinfer/musa_ops/csrc/mp31_mxfp4_mega_moe_stage1.hpp)、[mp31_mxfp4_mega_moe_stage2.hpp](file:///root/lvllm/repos/deepinfer-musa/deepinfer/musa_ops/csrc/mp31_mxfp4_mega_moe_stage2.hpp)），**零额外权重显存**（在线 MXFP4→FP8 SMEM 解包），`T > 128` 自动走 `EPBuffer` 回退保留 Prefill 全速。环境变量 `DEEPINFER_MUSA_MEGA_MOE=1` 默认开启（设为 `0` 可切回 Round 11 MCCL/EP 路径）。

### 12.1 持久核资源配比、TME 编译器约束与 SF 布局消融（MP31 实测）

1. **Producer Warp Occupancy 决定一切（4 warp 慢 10× → 16 warp 快 4.75×）**：
   - MTT S5000 单 MP 拥有 `regsPerBlock = 131,072`、`maxThreadsPerBlock = 1024`、`maxThreadsPerMP = 3072`、`smemPerBlock = 196,608 B`（60 MP）。
   - V2 若只给 Producer 配 4 个 warp（每 sub-core 仅 1 warp），ALU 解码与 SMEM 访存延迟完全暴露，单卡 `T=32` 高达 `8,092–12,070 us`（对照 TME-only 空核仅 `765.4 us`）；充分利用 MP31 大寄存器/大线程块红利扩展为 **16 个 Producer warp（512T）+ 8 个 Consumer warp（256T）+ 4 个 Dispatch/Store warp（128T）= 896T CTA**，实测 `regs = 105..107, localSizeBytes = 0`（零溢出），单卡 `T=32` 骤降至 **`2,573.9 us`**（Stage1 `1,691.2 us` + Stage2 `887.9 us`，加速 `4.75×`）。
2. **`mcc 5.1.0` 单调用点 TME 寄存器约束**：
   - 对同一个 `MUtensorDescriptor` 在源码中展开两个 `MP31_TME_LOAD_3D` 调用点（prologue + mainloop）时，`mcc 5.1.0` 会触发 `no registers from class available to allocate`（退出码 `70`）失败。
   - **规范**：将预取与主循环收拢进单个统一 `step = 0..kNumKBlocks` 循环体 + 标量阶段翻转标志（`w_load_stage / w_empty_phase / w_use_stage / w_full_phase`），配合 `-Od3 -O2 -mllvm -mtgpu-load-cluster-mutation=1 -mllvm --num-dwords-of-load-in-mutation=64` 稳定通过且零局部内存溢出。
3. **行主序 `sf` 读 + 4-lane `__shfl_sync` 广播优于列主序 `sf`**：
   - 每 4 个相邻 `k_grp` 线程共享同一个 `int32` SF 打包字（含 4 组 `gk=32`），仅 `k_grp == 0` 发起 `__ldg` 再经 `__shfl_sync`  warp 内广播可减少 4× SF 访存；实测行主序 SF + 4-lane 广播在 `kb=0..39` 上 L1 命中率显著高于列主序跨步读取（`2,599 us` vs `2,882 us`）。
4. **解包原语终版选型：`EXP_SHIFT = +6` 的 9.5 KB SMEM 直接查表**：
   - MP31 标量 HW FP4 指令 `__musa_cvt_fp4x2_to_halfraw2` 实测最慢（`29,308 us`）；1 KB SWAR112 LUT（`EXP_SHIFT = +9`, `sf ∈ [112..124]`）虽降至 `1,353 us`，但**全模型扫描发现真实权重超出 `[112..124]`**（见 §12.2）。
   - V4 改用 `uint16_t lut_fp8[19][256]`（`9,728 B`, `EXP_SHIFT = +6`, `w_inv_scale = 2^-6 = 1/64.0`）：行 0 全零映射 `<=109`，行 `1..18` 覆盖 `110..127`——其中 **`[113..127]` 100% 位精确**、`[110..112]` 精确 IEEE-754 最近偶数舍入，既消灭原 SWAR 移位/掩码算术指令，又把 8 卡精度提升至 **`cos = 0.999972..0.999977`**、8 卡算子较 R11 再加速至 **`2.08×–2.72×`**。同时须保证 `Stage1`（`192,256 B`）与 `Stage2`（`173,824 B`）动态 SMEM 不超 `196,608 B`，且宿主侧 `_DECODE_SWAR112_INV_SCALE` 与设备侧 `l2_w_inv_scale` **必须成对保持 `1.0/64.0`**。

### 12.2 真实权重分布、Graph 跨卡分叉死锁与 IPC 工程红线

1. **全量 40 层 `DeepSeek-V4.1-Flash-1017` MXFP4 scale 分布（实测 47,232 张量 / 174 亿块）**：
   - `w1: [112, 125]`、`w2: [112, 127]`、`w3: [111, 126]`，全局 **`[111, 127]`**（如 `layers.0.ffn.experts.79.w2.scale` 即含 `125`）。合成单测仅测 `[112, 124]` 会掩盖该问题。
2. **⛔ MUSA Graph Capture 绝不能跳过跨卡一致性决议（`bench_p7` 挂死根因）**：
   - 当 Rank 1 持有 `sf_code = 125` 而其余 7 卡均 `<= 124` 时，Warmup 因走了 `dist.all_reduce(MAX)` 全部统一回退 `EPBuffer` 得以顺利通过；但 Graph Capture 曾以 `if not capturing` 跳过跨卡 `all_reduce`，导致 7 张卡把 `MegaMoE`（`mtlink_barrier`）录进图、1 张卡把 `EPBuffer`（`MCCL`）录进图，进入真实 replay 瞬间 8 卡 `100% GPU` 永久死锁。
   - **规范**：通过 `MusaMegaMoESymmBuffer.resolve_use_decode(...)` 将 Eager Warmup 阶段的跨卡权重安全共识（`all_reduce(MAX)`）缓存在 `_global_weight_ok_cache` 中供 Capture 期直接复用，捕获前若缓存未命中宁可统一返回 `False` 走 `EPBuffer` 也不许局部私自进 `MegaMoE`；同时取消 `is_mxfp4_swar112_weight_safe` 中易误驱逐缓存的 `weakref` 回调。
3. **跨卡 P2P IPC 对称缓冲区分配与对齐铁律**：
   - 对称缓冲区必须使用 **原生 `musaMalloc` + `musaMemset`**（4096 B 对齐，`MUSACachingAllocator` 显存池指针不可安全用于多进程 IPC 导出）；
   - `unified::BufferLayout` 要求 `num_max_tokens_per_rank % 256 == 0`（不可直接传 `128` 构造布局）；
   - EPLB 冗余专家（`examples/_config.py` 默认 `+32`）使实际物理专家数为 **`416`**（每卡 `52`）而非 `384`（`48`），核模板与 `SymmBuffer` 准入必须同时实例化 `(8, 384)`、`(8, 416)` 与 `(1, 48)`。
4. **其余关键坑点（实测捕获并修复）**：
   - **`prepare_inputs` 无符号下溢**：32-elem 子块全零（`c_sub = 0`）且相邻子块 `cmax >= 127` 时，无符号减法 `c_sub - cmax + 127u` 会回绕生成 `2^127` 极值并污染输入；必须先求 `diff = cmax - c_sub`，`diff >= 127u` 时直接置 `ratio = 0.0f`；
   - **`torch_musa` `index_add_` 损坏行数据**：参考验证改用显式逐行 `.add_`；
   - **`shared_l1_acts_sf` M-major + 共享专家 `c=None` 快路径**：Placeholder 与 `MusaMegaMoESymmBuffer` 的 `shared_l1_acts_sf` 均须按 `hidden // 128`（非 `intermediate_hidden // 128`）分配为 `128` 行对齐 M-major 视图以匹配 Layer 0 `norm.py`；`_run_shared_expert_for_mega_moe` 必须保持 `c=None` 传入 `fp8_fp4_gemm_nt(..., recipe=(1, 1, 32))`（`c` 非空会跳过 `fp8_block_gemv_musa`）再 `.add_(shared_out)`。

---

## 13. Round 13：DSpark / DFlash 投机解码、`<= 128` 图上限与按需并发调度

1. **命名对齐（无架构分歧）**
   - 官方 `DeepSeek-V4.1-Flash-1017` checkpoint `config.json` 使用 `dspark_*` 字段（`dspark_block_size=5`、`dspark_target_layer_ids=[37,38,39]`、`dspark_markov_rank=256`、`dspark_n_routed_experts=128`、`dspark_num_experts_per_tok=3`），而 DeepInfer 推理引擎运行时模块与 Graph runner 命名为 `DFlash`（`dflash.py`、`dflash_cuda_graph_runner.py`）；`xiaotu-sglang` 对同一投机解码头命名为 `DSPARK`。二者为同一套底层投机算法。

2. **DFlash 原生 `mp31` 采样/验证算子 + DFlash MXFP4 MegaMoE（防 MCCL 非对称选图死锁）**
   - 采样与验证热路径已补齐 3 个原生 `mp31` kernel（`mp31_deepinfer_kernels.mu`）：`mp31_fused_sample_general`、`mp31_store_mtp_info`、`mp31_finalize_verification`（经 `mp31_gemm_musa.py` 与 `fused_sample_ops.py` / `spec_ops.py` / `sampler_ops.py` 接入，GPU-0 单测全过、零 Python fallback）。
   - `mp31_mega_moe.mu` / `mp31_mega_moe_musa.py` / `deep_gemm_shim.py` 补全 `DFlash` MoE 实例化 `(8, 128, 3, 5120, 2304)` 与 `(8, 160, 3, 5120, 2304)`，并在 `num_topk=3` / 专家数（128 vs 384+32）与主模型不一致时为 `MusaMegaMoESymmBuffer` 分配独立 P2P IPC slab 与 `[M, num_topk]` 缓冲（`E=128` 布局 42.09 MiB，`E=160` 布局 45.16 MiB，全部 `localSizeBytes=0`、`regs=105..106`）。
   - **关键教训（为何 `nextn=5` 曾 hang）**：此前 `DFlash` 未进 MegaMoE 白名单会退回 `EPBuffer`（图内固定 `t_max=local_t`），而 `DFlashCudaGraphRunner.replay()` 按各 DP rank 自身请求数选不同图尺寸（如 20 vs 5 tokens），导致 MCCL `all_gather_into_tensor` 字节数跨卡不一致直接死锁。接入 DFlash MegaMoE 后，不仅彻底消除死锁，DFlash Graph 显存还从 `4,833.9 MiB` 降到 `2,553.0 MiB`（`nextn=3`）/ `2,573.0 MiB`（`nextn=5`）。

3. **`<= 128` MUSA Graph 上限与跨卡 EP 一致性保护**
   - `musa_graph_patch.py` 将捕获图上限统一锁在主模型 `batch_sizes <= 128`、DFlash `batch_sizes <= 128 // nextn`：否则 `max_num_seqs=32, nextn=5` 时验证步长 `32×6=192 > 128` 会触发 `_grouped_gemm_impl` 在 MUSA Graph capture 中执行 `m_indices.tolist()` 同步报错，或运行期滑出 MegaMoE 上限。
   - `Worker.execute_model_step` 与 `DFlash.decode_forward` 在 `T > 128`（或 `MEGA_MOE=0`）时通过 EP 全局通信一致决定退回 eager 执行，避免单卡独立判定导致 MCCL 不匹配（可用 `DEEPINFER_MUSA_DFLASH_MAX_LOCAL_SEQS` 覆盖阈值进行调优实验）。

4. **按并发档位切换 `DEEPINFER_USE_NEXTN_DECODE` 与 `DEEPINFER_ENABLE_MTP_VARLEN`**
   - DFlash 每步固定跑 `max_MTP_value` 步草稿前向（`nextn=3` 耗时 ~13.7–14.3 ms，`nextn=5` 耗时 ~18.4–20.4 ms）。在贴近真实分布的非重复 12 域 prompt 压测下（平均接受长度 `1.68..2.93`）：
     - **低/中并发（总 `BS=1..64`）**：推荐 `DEEPINFER_USE_NEXTN_DECODE=3`（`MTP_VARLEN=0`），`BS=1` 达 `27.88 tok/s`（+55.8% vs No-DSpark），`BS=64` 达 `631.31 tok/s`（+30.5%）。
     - **中高并发（总 `BS=128..192`）**：推荐 `DEEPINFER_USE_NEXTN_DECODE=5` + `DEEPINFER_ENABLE_MTP_VARLEN=1`；置信度变长策略会把验证 token 数压回 `<=128` 的 MegaMoE MUSA Graph 内，避免 `nextn=5, varlen=0` 在 `BS=192`（每卡 24×6=144>128）退回 eager 崩到 `262.64 tok/s`，从而在 `BS=128` 取得 `1,061.61 tok/s`（+37.9%）、`BS=192` 取得 `1,283.30 tok/s`（+24.2%，相比定长 `n=5` eager 提升 **4.89×**）。
     - **极限并发（总 `BS=256`，每卡 32）**：推荐 `DEEPINFER_USE_NEXTN_DECODE=3` + `DEEPINFER_ENABLE_MTP_VARLEN=1`，主模型（`32×4=128`）与 DFlash（`32×3=96`）均稳稳落在 MegaMoE 图内，取得全并发最高 decode 吞吐 **`1,388.74 tok/s`**（+10.3% vs No-DSpark）。
   - **Prefill 无退化**：开启 DSpark/DFlash 后 `BS=256` aggregate prefill 保持 `21,679.71–21,713.49 tok/s`、`BS=1` 8K prefill 保持 `3,273–3,312 tok/s`，与 `nextn=0` 基本持平。



---

## 14. MegaMoE 微基准实测（R14-D2/D3，2026-12-15）

来源：`docs/musa/R14_MEGAMOE_MICROBENCH.md`（`probe/r14_megamoe_40l_world8.py`、`probe/r14_megamoe_stage_split.py`）。

1. **不是 HBM 带宽受限**：单卡 T sweep（world=1，E=48）T≥8 进入 **325–332 GB/s 平台**，
   为平台峰值 1278–1300 GB/s 的 **~25%**；计入 sf（+25% 字节）也仅 ~410 GB/s。world8 bs1 eager
   345.6 GB/s 交叉印证。瓶颈是**单专家单 CTA**（1 wave、M=32）的 TMA load + SWAR112 LUT + MMA
   流水线吞吐：T=128 实测 ~54.3 µs/专家；T=1 另加 ~17 µs/专家启动/排空延迟。
2. **40L world8 口径更正**：eager BS=1 **12.29 ms**（bs4 17.97 / bs8 24.91 / bs32 51.40 /
   bs128 96.38）；**Graph 40L 更慢**（18.57 / 24.24 / 36.70 / 64.63 / 110.84，BS=1 折算 ~157 µs/replay
   固定开销）。R12 日志 §15.2 记录的 40L（18.78/38.24/59.62/105.25）与 Graph 列吻合 ⇒ 旧数字是图回放口径。
3. **SMEM 余量**：stage1 192,256 B（上限 196,608，**余 4,352 B = 2.2%**，任何 +4 KB 增量即破限）；
   stage2 173,824 B（余 22,784 B = 11.6%）。E=48/384/416 占用相同。
4. **prepare_inputs** 恒 ~7–9 µs（<2%）；stage1→stage2 的 C-ABI 单独计时两次失败（misaligned
   address，疑为 kernel 间 workspace/arrival 状态依赖），已记为未闭环，勿重复试同一路径。
5. 改进方向（据证据）：`kNumExpertsPerWave>1`（多专家共享 wave 摊薄 T=1 的 17 µs 延迟）、
   每专家 CTA 内 TMA/MMA 重叠（当前 ~310 GB/s 单流）、stage2 CD 双缓冲（余量可行）。
