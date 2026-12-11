# PRB-14：MUSA 主机内存零拷贝设备访问与 Engram 取行方案探针

> 探针脚本：[zc_host.c](../../scripts/probes/probe_host_zc/zc_host.c)、[run_all.sh](../../scripts/probes/probe_host_zc/run_all.sh)、[py_engram_gather.py](../../scripts/probes/probe_host_zc/py_engram_gather.py)
> 环境：`deepinfer-musa` 容器（MTT S5000, arch 3.1, 60 MP, `mcc 5.1.0`, `torch_musa 2.9.1`, `ulimit -c 0`）
> 设备属性（`musaGetDeviceProperties(0)`）：`canMapHostMemory=1`, `unifiedAddressing=1`, `managedMemory=1`, `concurrentManagedAccess=1`, `pageableMemoryAccess=0`, `canUseHostPointerForRegisteredMem=0`, `hostNativeAtomicSupported=0`

---

## 1. 主机内存访问路径 × 载荷实测矩阵（120 次中位数，µs / GB/s）

所有 PASS 用例均在计时前通过**两轮不同随机模式全量逐字核对**（`bad=0,0`），高风险用例使用独立子进程隔离。

| 路径 | 4 KiB 读/写 (µs) | 64 KiB 读/写 (µs) | 1 MiB 读/写 (µs) | 16 MiB 读/写 (µs, GB/s) | 正确性 / 备注 |
|---|---|---|---|---|---|
| `musaHostRegister(Mapped)` + `GetDevicePointer` | 35.65 / 37.50 | 37.88 / 37.46 | 71.32 / 59.25 | 473.34 (35.4) / 423.79 (39.6) | PASS；`h≠d` (`0x2192000`→`0x8000980000`) |
| `musaHostRegister(Mapped)` + 直接 `host_ptr` | 34.42 / 33.93 | 35.68 / 35.04 | 69.20 / 58.15 | 471.53 (35.6) / 422.18 (39.7) | PASS；虽属性标 0 但实测可读可写 |
| `musaHostRegister(Default)` + `GetDevicePointer` | 34.61 / 35.15 | 36.41 / 36.00 | 69.68 / 58.71 | 472.47 (35.5) / 422.70 (39.7) | PASS；`h≠d`，无需 Mapped 标志也映射 |
| `musaHostAlloc(Mapped)` + `GetDevicePointer` | 35.04 / 35.48 | 37.30 / 36.69 | 70.10 / 59.02 | 452.10 (37.1) / 423.11 (39.7) | PASS；`h==d` (`0x1000d400000`) |
| `mmap(ANON)` + `musaHostRegister(Mapped)` | 34.72 / 34.73 | 36.59 / 36.08 | 70.07 / 58.70 | 472.24 (35.5) / 422.71 (39.7) | PASS；touch 页后注册即用 |
| 未注册 `malloc` / `mmap` 直接传 kernel | FAIL | — | — | — | FAIL `rc=700`（illegal memory access） |
| `pinned` + `musaMemcpyAsync` (H2D / D2H) | **27.75** / 30.34 | 48.10 / 46.80 | 77.46 / 74.69 | **351.00** (47.8) / **346.39** (48.4) | PASS；DMA 吞吐高于 kernel 映射 ~27% |
| `musaMallocManaged`（稳态 读/写） | 34.96 / 33.00 | 36.54 / 35.43 | 67.77 / 52.49 | 451.72 (37.1) / 422.56 (39.7) | PASS；性能曲线与 Mapped 零拷贝几乎重合 |
| `musaMallocManaged`（Host 写脏页后核读） | 33.50 | 35.29 | 69.16 | 491.35 (34.1) | PASS；无长页错迁移尖峰 |

---

## 2. 上游 `cuda_view_for_write` 实测与 Engram 取行基准

### 2.1 `engram.py:196-203`（`torch._C._construct_storage_from_data_pointer`）在 `torch_musa` 上的行为
- **未注册 CPU Tensor（`unreg`）**：视图构造不抛错，但一旦设备侧访问（`out.copy_(view)`）即抛出 `RuntimeError: MUSA error: an illegal memory access was encountered`，并污染当前设备上下文。
- **已 `musaHostRegister(Mapped)` 注册后的 CPU Tensor（`reg_rawptr` / `reg_devptr`）**：两种指针均通过两轮不同输入读写校验（`PASS=True`）。

### 2.2 Engram 行 Gather 基准（125.89 MiB 表 = 500,000 行 × 264 B，含 256 B fp8 + 8 B scale）

| 实现路径 | K=8 (2.1 KiB) | K=16 (4.2 KiB) | K=32 (8.4 KiB) | K=64 (16.9 KiB) | 说明 |
|---|---|---|---|---|---|
| C 零拷贝 kernel (`k_gather_rows` 读 mapped 表) | 64.90 µs | 60.37 µs | 60.54 µs | 60.30 µs | 含 launch+sync；须 `musaHostRegister` 全表 |
| **C CPU gather → pinned staging → `musaMemcpyAsync` H2D** | **27.03 µs** | **27.13 µs** | **28.25 µs** | **32.52 µs** | CPU 拷贝 0.71–3.84 µs + H2D 25.9–28.6 µs |
| Python `index_select` + `.to('musa')` | 29.35 µs | 36.60 µs | 29.23 µs | 32.87 µs | 实测比 `copy_(non_blocking=True)` 更稳 |
| Python `index_select(out=pinned_stage)` + `copy_` | 53.01 µs | 54.38 µs | 28.76 µs | 54.09 µs | `torch_musa` 复用 staging `copy_` 波动 |

---

## 3. 决策与每 Token 延迟预估

### 决策：**选用 ② 显式 `CPU gather + pinned staging + H2D`（或按 EP8 分片常驻 GPU），放弃 ① 全表 `cuda_view_for_write` 零拷贝**
1. **正确性与安全**：上游 `engram.py:196-203` 直接对未注册 CPU Tensor 构造设备指针视图在 MUSA S5000 上必崩（`rc=700`）；若改为全部 `musaHostRegister`，全量 engram 表达 **189.13 GiB**（`MEMORY_LEDGER.md` §2），全表锁页会占用大量固定物理内存并带来驱动锁页上限与 TLB 风险。
2. **延迟更优 ~2×**：对单 token 264 B×K 小载荷随机取行，零拷贝 kernel 启动+跨 PCIe 随机读固定消耗 **~60–65 µs**，而 CPU gather 到 pinned staging 再单次 DMA H2D 仅 **27.0–32.5 µs**（且不锁大表物理页）。
3. **显存权衡**：EP8 全 GPU 方案已有能力容纳 engram（68.55/79.9 GiB，见 `MEMORY_LEDGER.md` §5）；仅当需为长 KV 上下文或 EP4 退路释放每卡 23.64–47.28 GiB 显存时，才将 engram 置 CPU 并采用 **CPU gather → pinned staging → H2D**（若仍复用 `cuda_view_for_write` 初始化写回，仅可对小块 staging buffer 使用 `musaHostRegisterMapped` + `musaHostGetDevicePointer`）。

### 每 Token 取 K 行预估额外延迟（以 C 显式路径 `cpu_pin_h2d` 计，与零拷贝对照）
DeepSeek-V4.1-Flash-1017 含 **2 层 engram**（L1 与 L14），按“单次 fetch 取 K 行”与“两层合计（2×）”给出实测基线估算（未计流水线重叠）：

| K（每 token 行数） | 单次显式 gather+H2D (µs) | 两层串行合计 (µs) | 占 62.5 ms 步时比 | 若用零拷贝 kernel 两层合计 (µs) |
|---|---|---|---|---|
| K = 8 (2.1 KiB) | 27.03 | 54.06 (~0.054 ms) | ~0.09% | 129.80 (~0.130 ms) |
| K = 16 (4.2 KiB) | 27.13 | 54.26 (~0.054 ms) | ~0.09% | 120.74 (~0.121 ms) |
| K = 32 (8.4 KiB) | 28.25 | 56.50 (~0.057 ms) | ~0.09% | 121.08 (~0.121 ms) |
| K = 64 (16.9 KiB) | 32.52 | 65.04 (~0.065 ms) | ~0.10% | 120.60 (~0.121 ms) |

*(注：若在 Python 侧直接调用 `torch.index_select` + `.to('musa')`，两层串行约 58.5–73.2 µs；且可通过提前一层在后台线程/流预取把该 ~0.06 ms 完全隐藏。)*

---

## 4. 未核实项与风险
1. **跨 NUMA 访问未测**：本探针仅在 `GPU 0`（NUMA0）测单卡本地内存；worker 上 GPU 0–3 属 NUMA0、GPU 4–7 属 NUMA1，若 CPU 表跨 NUMA 放置，PCIe + UPI/xGMI 跨片延迟与带宽会劣化。
2. **8 卡并发争抢主机总线未测**：EP8 下 8 张卡同时对主机表或 pinned staging 发起 DMA/零拷贝读时，共享 Root Complex / 内存控制器带宽可能产生排队放大。
3. **MUSA Graph 捕获兼容性未测**：图捕获期通常禁止动态 host pointer 映射与主机侧同步 gather；若 decode 开启 MUSA Graph，pinned staging 的 H2D 节点及 CPU 侧索引更新同步机制（双缓冲/回调）须另行验证。
4. **189 GiB 大表锁页上限未测**：本探针只注册了 125.89 MiB（`reg_rc=0`），189.13 GiB 完整表规模下的 `musaHostRegister` 注册耗时、OS `RLIMIT_MEMLOCK` 与大页 TLB 抖动未实测（采用方案 ② 可彻底规避此风险）。
5. **MT2 链路无关性**：`mthreads-gmi topo -m` 下的 MT2 仅用于卡间 P2P 互联，主机-设备通信仍走 PCIe Root Complex，不走 MT2。
