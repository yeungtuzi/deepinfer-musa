# PRB-15：MUSA 主机 pinned 内存正确用法探针

> 探针脚本：`scripts/probes/probe_pinned.py`（138 行；参数 `sem`/`bw`，默认 `all`）
> 环境：容器 `deepinfer-musa`（MTT S5000；torch 2.9.1 + torch_musa 2.9.1+e4d7093；`ulimit -c 0`；RLIMIT_MEMLOCK = 64 KiB soft/hard）
> 原始输出：worker `notes/probe_pinned_sem.log`、`notes/probe_pinned_bw.log`（2026-12-11）
> 相关：PRB-14（`PROBE_HOST_ZC.md`，C 路径基线）、T5（`platforms/musa.py`，pin/unpin no-op 现状）、`shared_memory.py:119`

---

## 1. 语义矩阵（载荷 1 MiB uint8，除注明外；ΔRSS = `/proc/self/status` VmHWM 增量）

计时/注册前已做一次性 `torch.zeros(1, device="musa")` 上下文预热，避免首行 dRSS 混入驱动上下文开销。

| # | API | 结果 device | is_pinned | Δpeak RSS | 备注 / 完整异常 |
|---|---|---|---|---|---|
| 0 | `torch.empty(1MiB, uint8, device='cpu')`（基线） | cpu | False | +872 KB | pageable |
| 1 | `torch.empty(1MiB, uint8, pin_memory=True)` | **cpu** | True | +1.28 GiB（一次性） | 真 pinned；**未搬 musa**；含 torch_musa pinned 分配器一次性池开销 |
| 2 | `t.pin_memory()`（签名缺省 `device='musa'`） | cpu | True | +98 MB | 同 #1（池增长）；签名实测 `(self, device: Union[torch.device, str, None] = 'musa')` |
| 3 | `t.pin_memory(device='cpu')` | — | — | — | `RuntimeError: CPU device type not an accelerator.` |
| 4 | `t.pin_memory(device='musa:1')` | cpu | True | +0 | device 实参 = **目标加速器**（非张量落位）；pinned 池复用 |
| 5 | `torch.musa.pinned_memory` / `.is_pinned` / `.pin_memory` | — | — | — | 三者均不存在（`dir(torch.musa)` 中 pin* 属性 = []） |
| 6 | ctypes `musaHostRegister`(numpy 1 MiB, flag 0) + `torch.from_numpy` | cpu | **True** | +0 | rc=0；`.to('musa')` 往返逐元素相等；**就地注册，无拷贝** |
| 7 | ctypes `musaHostRegister`(bytearray 1 MiB) + `torch.frombuffer` | cpu | True | +308 KB | rc=0；`.to('musa')` 往返逐元素相等 |
| 8 | `torch.tensor(np_uint8, device='musa')` | musa:0 | False | +460 KB | pageable 转换路径 |

要点：
- T5 所见"缺省 `device='musa'`"确认为**签名缺省值**，语义是"为 musa 加速器锁页"，返回张量仍在 cpu 且 `is_pinned()=True`；显式传 `'cpu'` 才报错（#3）。
- 已 `musaHostRegister` 的普通缓冲（#6/#7）经 `from_numpy`/`frombuffer` 包装后 `is_pinned()` 亦为 True（torch_musa 按指针注册态报告；机制未读源码，见 §3.4-3）。
- torch pinned 路径有一次性大池（#1 +1.28 GiB、#2 +98 MB）；ctypes 注册路径 ΔRSS≈0（缓冲本已存在）。

## 2. 带宽（60 次中位，5 次 warmup；每路径计时前两组不同随机模式全量核对，输入输出均变，全 PASS）

| 路径 | 1 MiB H2D µs (GB/s) | 16 MiB H2D µs (GB/s) | 1 MiB D2H µs (GB/s) | 16 MiB D2H µs (GB/s) |
|---|---|---|---|---|
| pageable（`copy_`） | 165.9 (6.3) | 1026.3 (16.3) | 158.9 (6.6) | 691.7 (24.3) |
| `pin_memory=True` + `copy_(non_blocking)` | 76.2 (13.8) | 335.6 (50.0) | — | — |
| `.pin_memory()` + `copy_(non_blocking)` | 76.5 (13.7) | 333.8 (50.3) | — | — |
| `musaHostRegister` 缓冲 + `copy_(non_blocking)` | 95.3 (11.0) | 332.6 (50.4) | — | — |
| D2H pageable 目的端 | — | — | 158.9 (6.6) | 691.7 (24.3) |
| D2H pinned 目的端 | — | — | 77.4 (13.6) | 345.0 (48.6) |

- 两条 torch pinned 路径数值一致（同一分配器）；`musaHostRegister` 在 16 MiB 与 torch-pinned 打平（50.4 vs 50.0–50.3 GB/s），1 MiB 小载荷反慢 25%（95.3 vs 76.2 µs，原因未核，§3.4-4）。
- 对照 PRB-14 C 路径（pinned `musaMemcpyAsync` 16 MiB H2D 351 µs / 47.8 GB/s）：torch_musa pinned ≈ 持平略优。
- pageable→pinned 收益：H2D 1 MiB 2.2×、16 MiB 3.1×；D2H 两档均 ≈2.1×。

## 3. 结论与建议

### 3.1 `PlatformMusa.pin_host_memory() / unpin_host_memory()` 实现

语义对齐 `PlatformGPU`（`platform.py:67-75`）：就地注册、返回 None、`unpin(ptr)` 逆操作。`torch.cuda.cudart()` 为 None ⇒ ctypes `libmusart.so`；flag 0（Default）即可——PRB-14 实测 DMA/memcpy 路径无需 Mapped（Mapped 仅零拷贝视图需要）。rc≠0 记 warn 并保持 pageable，调用方仍正确。

```python
# deepinfer/platforms/musa.py 追加（模块级懒单例 + 两个方法覆写）
import ctypes, logging, os
_MUSA_RT = None

def _musart():
    global _MUSA_RT
    if _MUSA_RT is None:
        rt = ctypes.CDLL(os.path.join(os.environ.get("MUSA_HOME", "/usr/local/musa"),
                                      "lib", "libmusart.so"))
        rt.musaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
        rt.musaHostUnregister.argtypes = [ctypes.c_void_p]
        _MUSA_RT = rt
    return _MUSA_RT

class PlatformMusa(Platform):
    ...
    def pin_host_memory(self, tensor: torch.Tensor) -> None:
        rc = _musart().musaHostRegister(ctypes.c_void_p(tensor.data_ptr()), tensor.nbytes, 0)
        if rc != 0:
            logging.getLogger(__name__).warning(
                "musaHostRegister rc=%d size=%d; keep pageable", rc, tensor.nbytes)

    def unpin_host_memory(self, ptr: int) -> None:
        _musart().musaHostUnregister(ctypes.c_void_p(ptr))
```

实测支撑：注册后缓冲 H2D 16 MiB 50.4 GB/s（§2）；`is_pinned()` 翻 True ⇒ `shared_memory.py:121` 的日志行语义恢复成立。

### 3.2 `shared_memory.py:119`（host shm）是否受影响

- 现状：MUSA 上 no-op ⇒ 整块 shm 走 pageable H2D（6.3–16.3 GB/s，§2）。
- 落地 §3.1 后：`PLATFORM.pin_host_memory(self.buffer)` 就地 `musaHostRegister`，**无拷贝、无新分配**（ΔRSS≈0，§1-6）；shm 为 mmap 页对齐，满足注册前提；块级 H2D 达 ~50 GB/s（≥16 MiB 档）。
- 未决：GiB 级 `total_bytes` 的注册耗时/上限（§3.4-1）；fork 子进程注册态（§3.4-2）。失败回退 pageable，正确性不受影响。

### 3.3 engram 取行（264 B × K=8–64 行）

- 维持 PRB-14 决策 ②：`torch.index_select` + `.to("musa:0")`（29.2–36.6 µs；比复用 staging + `copy_(non_blocking=True)` 的 53–54 µs 波动路径更稳）。
- 若需常驻 staging：`torch.empty(K, 264, pin_memory=True)`（实测真 pinned 且为最快 H2D 路径，§1-1/§2）。
- 每 token 预估（PRB-14 §3 口径）：单层 27.0–32.5 µs（C 路径）/ 29–37 µs（Python），engram 两层串行 54–73 µs ≈ 62.5 ms 步时的 0.09–0.12%。小载荷区延迟主导，pinned 路径间差异为二阶（§2 的 1 MiB 档差距 ~90 µs 在 2–17 KiB 上更小）。

### 3.4 未核实清单

1. GiB 级 `musaHostRegister`（`shared_memory` 大 `total_bytes`）：注册耗时、RLIMIT_MEMLOCK（64 KiB 在 16 MiB/125.89 MiB 档均未卡住——PRB-14、本探针 rc=0——但驱动是否计数未证）、大页 TLB 抖动。
2. fork 后子进程（`shm_broadcast`）中注册态是否继承/仍生效。
3. `is_pinned()` 对注册缓冲返回 True 的机制（torch_musa 内部实现未读源码）。
4. `musaHostRegister` 缓冲 1 MiB H2D 慢于 torch-pinned 路径（95.3 vs 76.2 µs）的拷贝路径原因。
5. 跨 NUMA、8 卡并发 DMA、MUSA Graph 捕获兼容（继承 PRB-14 §4.1/4.2/4.3）。