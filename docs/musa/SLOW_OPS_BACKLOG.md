# 待 GPU 化算子清单（`to-be-GPU-ized`）

依据 `AGENTS.md` §2.1 的唯一例外条款：P4 门禁阶段，若某算子在设备端反复撞上**已验证的本构建语义缺陷**
（§2.15），允许用 **CPU/NumPy 参考实现 + H2D 回传**作为临时兜底把闭环先跑通。本文件登记这些兜底，
P7 之前每一条都必须有 GPU 化计划或明确的降级说明。

## 登记项

| # | 算子 / 入口 | 位置 | 引入轮次 | 当前实现 | 触发原因（实测依据） | 状态 |
|---|---|---|---|---|---|---|
| 1 | `fp8_fp4_mqa_logits`<br>`fp8_fp4_sparse_mqa_logits`<br>`fp8_fp4_paged_mqa_logits`<br>`fp8_fp4_paged_sparse_mqa_logits`<br>（含 3 个 `get_*_mqa_logits_metadata`）| `deepinfer/musa_ops/shims/deep_gemm_shim.py`（`# T13k3` 段） | T13k3 | 宿主机 NumPy fp64 参考实现：e4m3/e2m1 LUT 解码 + ue8m0 码 `2**(code-127)` 逐元素展开，`sum_h relu(q@k)·w`，结果仅 bf16 回传设备 | `AGENTS.md` §2.15 四条：设备侧 `view(float8)` 误读 0xBB–0xF7；float8 张量 `to(int32)` 按值重解释；逐元素 `reshape`/`index_select` 拼出的张量保留陈旧内容；`expand`+`reshape` 广播不可用。T13k2 已证明单点（payload / LUT / scale）各自正确而端到端 cos 0.02–0.70 | `to-be-GPU-ized`<br>P7 前处理<br>当前单次耗时 **5492 ms**（T=4096,H=8,D=128,klen=4096 dense fp8，T13k5 实测） |
| 2 | `fused_sample_tl`（含 `_filter` / `_logprobs` / `_sample_host` 三段） | `deepinfer/model_executor/layers/tilelang_ops/musa/fused_sample_ops.py` | T13S | 宿主机 NumPy fp64 计算：top-p/top-k 阈值（`floor(p*2**31)+1` 单位），保留集内 `x - lse` 重归一化，按行 CDF 反演 + curand 抽取；回传仅 mask / logprobs / token id | 本构建：μDNN 拒绝 fp64（`Softmax only support float32… got: DOUBLE`、`Cum::Run Unsupported dtype…DOUBLE`、`UnaryCall MUDNN failed in: Run Floor`）；设备上整条 logprob 流水线出错误值（`4.2786488-4.2786488` 得 `1e30`/`+4.16`，单算子隔离×3 次均正确） | `to-be-GPU-ized`<br>P7 前处理<br>当前 <1 s / 次调用（4×129280） |

| 3 | `get_accept_result`（接口入口 `tilelang_ops/sampler.py:251`） | `tilelang_ops/musa/spec_ops.py::get_accept_result_host`；路由 `musa/gather_patch.py::_AcceptKernel/_accept_entry` | T14C（修 T13Y ④） | 宿主逐行循环：每 packed row 读 `raw_accept/is_verify/candidate/read_rows/golden/ftp/row_to_req` 标量、按固定次数写 `token_ids/accept/is_final` | 设备体仅"每 request 一行"时正确；从两行起 `accept_out`/`is_final_out` 塌缩到首个 request 首行（`probe/t14c_accept_op.py`：6 组布局 4 组 FAIL，`token_ids` 6/6 PASS）。各算子单独均精确（`probe/t14c_accept_mask.py`：int→bool `copy_`、long `&`、宿主标量写 16/16 位置全对），故不是单一算子可绕过的组合效应；`probe/t14c_scan.py`/`t14c_cat.py`：等值比较与 cumsum 单独 8/8 精确 | `to-be-GPU-ized`<br>P7 前处理<br>当前 ≈4 次设备标量操作/行（decode 每步 `req_cnt×steps` 行） |
| 4 | `random_sampling`（`cuda/random_sampling.py:207`） | `tilelang_ops/musa/spec_ops.py::random_sampling_tl`（`:224-228` 注释） | T13Y | **非宿主**：哈希 `_hash_to_uniform` 在设备，CDF 反演改 **fp32**（ref/kernel 语义为 fp64 / uint32 定点） | 本构建 μDNN 拒绝 fp64（`Unsupported dtype for Cum input: DOUBLE`，`probe` 见 T13Y §3-2）⇒ 只能 fp32 累加。容差：`tests/musa/test_spec_ops_musa.py::test_random_sampling` 允许 `rows//256` 行与 fp64 ref 不同列（`vocab=129280`、`rows=256` 时 ≤1 行）；零概率列永不抽中另有断言 | `to-be-GPU-ized`<br>P7 前处理<br>当前每次调用一次 CDF 扫描（`[rows, vocab]` fp32） |
| 5 | `sum_smaller_probs`（`cuda/sum_smaller_probs.py:10`） | `tilelang_ops/musa/spec_ops.py::sum_smaller_probs_tl` | T13Y | **宿主**：整张量 D2H 后调 `sum_smaller_probs_ref`（fp32），结果 H2D | 本构建缺对应设备实现时的临时兜底；ref 为 fp32 比较（与 kernel 的 fp32 指数累加同精度，并列处理一致：`logprobs == pivot and col <= sample`）。`logprobs` 形状 `[rows, vocab]`，`vocab=129280` 时 D2H ≈ 0.5 MB/行 | `to-be-GPU-ized`<br>P7 前处理<br>当前行级 D2H+H2D 往返 |
| 6 | `detect_outlier_and_abort`（`cuda/outlier_detection.py:8`） | `tilelang_ops/musa/spec_ops.py::detect_outlier_and_abort_tl`（`:350-363`） | T13Y | **宿主判定**：整张量读回，`NaN ∨ x<=-max_abs ∨ x>=max_abs` 在宿主 `any()`，命中则抛 `RuntimeError`（含 id/value/offset） | kernel 用设备侧异步断言（`tl.device_assert`），本构建无等价物且设备布尔归约不可信（T13Y §3-1/§3-3）⇒ 改为宿主检查。每步一次全张量 D2H | `to-be-GPU-ized`<br>P7 前处理<br>当前每步一次 D2H（`flat_data` 大小即成本） |
| 7 | `gather_input_ids_zos` / `gather_engram_tokens_zos`（`cuda/gather_input_ids_zos.py:14`、`cuda/gather_engram_tokens_zos.py:13`） | `tilelang_ops/musa/spec_ops.py::gather_input_ids_zos_host` / `gather_engram_tokens_zos_host`；路由 `musa/gather_patch.py` | T13Y（ids）/ T13Z（engram） | **宿主**：索引数据按元素读回，宿主循环按 kernel 语义拼出结果，单次 `copy_` 回写 | **缺设备实现**（`*_tl` 槽位只抛异常）。T13Y §4.1 原引"工厂闭包内设备写被丢弃"**已被 T14A 证伪**（16/16 写法落盘，`docs/musa/T14A_CLOSURE_WRITE.md`），改道是补实现而非绕缺陷。engram 的 `max_seqlen_q` 原由 `win_compressed.shape[1]` 反推，T14C 改为使用调用方值并对窗口宽度不一致显式报错 | `to-be-GPU-ized`<br>P7 前处理<br>当前每 request/position 一次设备标量读（索引数据，无算术往返） |

## GPU 化计划（2 号项，T13S）

1. 先修 §2.15 的三个构建缺陷（μDNN fp64、设备 `where` 结果上的错误值、导入钩子吞 `torch.*` 关键字）；
   未修之前任何"设备端整链"实现都不可信（T13S 实测：单算子正确、整链错误）。
2. 修好后把三段迁出：`_filter` → 降序阈值 + 秩/并列预算（可用 `torch.sort` + `cumsum`，全 fp32）；
   `_logprobs` → 行内 `x - max` 与 `sum exp`（fp32，误差 1 ulp 内）；`_sample_host` → 行 CDF 归约 + 均匀数反演。
3. 对拍口径沿用 `tests/musa/test_fused_sample_musa.py`：`cos ≥ 0.9995`、`allclose(atol=1e-5)`、
   token 一致率 ≥0.9、同种子逐位相同、TV 距离 <0.1，不放宽。

## GPU 化计划（3–7 号项，T13X/Y/Z + T14C）

1. **先修 `AGENTS.md` §2.15 的两条设备语义缺陷**（与 1、2 号项同一前置条件）：
   - 设备 `bool` 输出的组合运算（`accept_out`/`is_final_out` 这类"掩码乘索引"结果）在每 request ≥2 行时塌缩到首行；
     单算子隔离（`probe/t14c_accept_mask.py`）看不到，必须在**整条流水线**上对拍才能观察；
   - 设备 `argmax` / 布尔归约不可信（T13Y §3-1/§3-3）。
2. **3 号项（`get_accept_result`）先做"结构等价"来实现**：kernel 的语义是每 request 从 `ftp[req]` 起、到当前行前
   的 `alive` 前缀扫描（`prev < row`，**不是** ref 的整批包含前缀）。设备实现建议：每个请求一条 warp，
   在 warp 内做 `__ballot_sync` 式的逐行扫描（行数 ≤ `nextn`+1 ≈ 6），避免全局 `cumsum`。
   对拍口径：`tests/musa/test_spec_ops_musa.py::_accept_ref`（纯 Python）逐元素一致，含 `golden=-1` 填充、
   强制接受/拒绝、`is_verify` 混合、`rows_per_req ∈ {1,2,5}`。
3. **5/6 号项**：`sum_smaller_probs` 用 `torch.sort`（或在设备上按 pivot 分区）+ 前缀和（全 fp32）；
   `detect_outlier` 改设备侧 `max(|x|)` + 一个标量比较（`nan_to_num` 后再比较，避开设备布尔归约）。
4. **7 号项**：engram/ids 的 gather 用 `index_select` + 一次 `where` 拼装（`j<r` 与 `j>=r` 两段各一次，
   `image_sentinel` 截断用 `cummax` 掩码），先对拍 `gather_engram_tokens_zos_ref` 全量一致，再接回接口入口。
5. **4 号项**：等 μDNN 支持 fp64 后再评估回到 kernel 语义（uint32 定点 CDF）；在此之前 fp32 CDF 的偏差已由
   容差断言（`rows//256`）显式登记，不放宽。
6. **退出条件**：3–7 号项全部回到设备端后，标 `done`，保留与宿主版逐元素一致的对照记录；任何一项在 P7 前
   未完成，须在 `PLAN.md` 明确标注该算子仍为宿主兜底及其每步成本。

## 1 号项的性能事实（T13k3 实测）

口径：`T=4096, H=8, D=128, K=4096`，dense fp8，3 次预热 + 5 次计时取中位数（含输出 D2H 同步）。
探针：`scripts/probes/probe_t13k3_mqa_perf.py`。

| 段 | 中位耗时 |
|---|---|
| 整次调用 | 7459 ms |
| 输入 D2H（4 次 `_mqa_cpu`） | 0.75 ms（≈0.01%，4.7 MB ≈ 6 GB/s） |
| 输出 H2D（32 MB 往返） | 24 ms |
| 宿主机 numpy 计算 | 约 7.4 s（其中解码+打分链 ≈5.3 s，`keys[rows]` 花式索引复制 [4096,4096,128] fp64 ≈17 GB 约 2.1 s） |

**T13k5 更新（`5c9dc34` fp32 + `c50b2af` 按 key 分块，同一口径重测）：整次 5492 ms**（↓26%）。分段：输入 D2H 0.6 ms / 输出 H2D 12.3 ms / 解码 41–45 ms / `keys[rows]` 复制 808 ms（fp32 后 [4096,4096,128] ≈ 8.6 GB）/ `_mqa_q` 365 ms / 打分 4140 ms。拷贝仍不是瓶颈，瓶颈是纯 NumPy 打分。目标 ≤4 s 未达成，剩余 1.5 s 需要按行 `end` 界定有效列的契约改动。

拷贝不是瓶颈，瓶颈是 fp64 主机侧计算与索引复制。GPU 化时的下限参照：上游 CUDA 实现在同形状下是
单 kernel 级别的工作量，本兜底比它慢 4 个数量级以上。

## GPU 化计划（1 号项）

1. **先修语义缺陷再谈 kernel**：`AGENTS.md` §2.15 的四条是「设备侧拼装」类做法的共性障碍。
   按 `repos/xiaotu-sglang/dev-docs/MUSA_PERF_PITFALLS.md` 的结论，本轮实测亦可走 LUT 化设备实现——
   把 `view(float8)` 换成 256 项常量 LUT 的 `index_select`、把 `to(int32)` 换成对 uint8 容器取值。
   若 LUT 路径在 4096 规模仍出现陈旧内容，则该条要作为 torch_musa 缺陷上报，而不是绕。
2. **Triton-MUSA 试写**：解码（e2m1 nibble / e4m3 byte + ue8m0 展开）——打分（`q@k^T` relu）——
   加权求和（`weights[T,H]`）。三段分别对拍本 CPU 参考（`tests/musa/test_mqa_logits_cpu.py` 已固定
   参考口径与容差），过一段换一段。
3. **fp64 精度口径**：本兜底用 fp64 累计；GPU 版会按上游 bf16 输出量化，允许的偏差是 1 个 bf16 ulp
   （= `2**-7` 相对），测试里的 `max_err/ulp ≤ 1.0` 就是这条判据，GPU 版沿用、不放宽。
4. **退出条件**：四个入口全部回到设备端，性能达到上游同形状的同一数量级，且 `test_mqa_logits_cpu.py`
   的数值判据不变通过；届时本表 1 号项标 `done` 并保留 200+ 字的对照记录。

## 降级说明（若 P7 前无法 GPU 化）

`*_mqa_logits` 是 sparse attention 的索引器，prefill 每层每 chunk 调一次。保持 CPU 兜底的代价是
整模 prefill 不可用（7.4 s/次×层数），**只可用于数值验证与单步门禁**，不可作为交付状态。若 P7 前
无法完成，须在 `PLAN.md` 明确标注「sparse attention 索引器未移植」，而不是默认放行。
