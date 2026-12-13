# T13R：`prepare_sampler_inputs` 的 "not linked with support for cuda devices"

日期 2026-12-13。承接 T13Q（commit `aa1d224`）。门禁在 sampler 处中断：

```
model_runner.py:511 -> :294 -> :348 -> :244 prepare_sampler_inputs
RuntimeError: PyTorch is not linked with support for cuda devices
```

## 1. 结论（先给判据）

根因不是单独一处 `pinned_memory(true)`，而是 `csrc` 里**两条把数据当 CUDA 处理**的路径同时存在：

| # | 位置 | 原实现 | 在 MUSA 上的行为 |
|---|---|---|---|
| 1 | `csrc/engine/input_metadata/prepare_tensor_input_base.cpp:8`（`pinned()`，被 `prepare_sample.cpp` 与 `prepare_tensor_input_*` 共用） | `torch::TensorOptions(dtype).pinned_memory(true)` | torch_musa 未链接 CUDA ⇒ 分配即抛 |
| 2 | `csrc/engine/input_metadata/block_load_plan.cpp:52` | `torch::TensorOptions(torch::kInt32).pinned_memory(true)` | 同上 |
| 3 | `csrc/engine/prepare_sample.cpp:24` `copy_to_default_device()` | `tensor.to(get_default_device())`；`get_default_device()` 来自 `csrc/cuda_utils.hpp:27`，`#ifdef WITH_NPU` 之外恒为 `torch::kCUDA` | `.to(CUDA)` 抛同一个错误 |

第 3 条是本次定位出的真正"暗线"：即使把 1、2 全部改成主机内存，`prepare_sampler_inputs`
末尾仍会对 **每一个** 已备好的 buffer 调 `copy_to_default_device()`，仍然命中原错误串。
因此只改 `pinned_memory` 不足以让 sampler 走通。

### 1.1 定位证据链（逐条复现）

1. 先按任务清单只改 1、2 两处，重编后调用 `prepare_sampler_inputs` ⇒ **仍抛原错误串**；
   `torch.empty(..., pin_memory=True)`（Python 路）同进程可用 ⇒ 不是 pinned 本身。
2. 在函数体内按分配点插入 `TORCH_CHECK(false, "T13R-MARK-x")` 逐点二分 ⇒ 停在第一个分配点之前，
   说明失败点不在分配语句本身。
3. 在第一个分配点之前插入 `TORCH_CHECK(get_default_device().is_cpu(), "…", get_default_device().str())`
   ⇒ `RuntimeError: T13R-MARK-X0 defdev=cuda`（证据：`notes/t13r_build.log` 对应的 staging 构建 +
   `scripts/t13r_probe_e.py` 输出）。**这是根因的直接观测**。
4. 隔离验证：新建独立 mcc 扩展 `probe/t13r/device_alloc_probe.py`，在同一进程内对
   `torch::empty({1})` 打印设备名，8 个候选写法（零值/比值/整除/取模/静态常量/尺寸转换…）
   全部得到 `cpu` ⇒ 与扩展内的普通算术无关；差异只在 `get_default_device()` 的静态取值。

### 1.2 修复

`csrc/engine/input_metadata/host_options.hpp`（新增，MUSA 构建专用，CUDA/Ascend 不 include）：

```cpp
namespace deepinfer::hostopts {
inline torch::Device get_default_device() { return torch::kPrivateUse1; }   // 数据默认设备
inline bool musa_accelerator();                                            // DEEPINFER_ACCELERATOR == "musa"
inline torch::TensorOptions host_pinned(torch::ScalarType t);              // MUSA: 普通主机内存；其余: pinned
inline torch::Tensor host_to_device(const torch::Tensor &t);               // dtype 保留的 H2D 拷贝
}
```

改动点（`git show <T13R csrc commit>` 可复验）：

- `prepare_tensor_input_base.cpp:1-2,9`：`#include "host_options.hpp"`；`pinned()` 改为
  `return host_pinned(dtype);`（函数签名与声明不变，`prepare_sample.cpp` 等 17 处调用点无需改动）。
- `block_load_plan.cpp:5,54`：`#include "host_options.hpp"` + `using deepinfer::hostopts::host_pinned;`；
  `build()` 改用 `host_pinned(torch::kInt32)`。
- `prepare_sample.cpp:4,25-33,262-300`：`copy_to_default_device()` 改为
  `tensor = hostopts::host_to_device(tensor)`（初版为 `.to(hostopts::get_default_device())`，
  见 §1.3 为何废弃）。调用点一处未删，语义仍是"搬到默认设备"。
- `scripts/t13r_rebuild.py` / `scripts/t13r_verify.sh` / `scripts/t13r_smoke_sampler.py`（新增）：按 `setup.py`
  里 `MusaExtension` 的同一 argv 只重编受影响的 TU
  再整体 link。原因：`MusaBuildExt.run()` 置 `self.force = True`，`scripts/build.sh build` 会全量重编
  ~13 个 TU（实测单个大 TU 13–50 s，全链 ≈40 min），而本改动只触及 3 个 TU。

### 1.3 往返实验中被排除的假设（留档，避免重复踩）

- **`pinned_memory(true)` 本身在 torch_musa 下可用**：Python 路 `torch.empty(..., pin_memory=True)`
  在 `DEEPINFER_ACCELERATOR=musa` 下返回 `cpu pinned=True`，无异常。
- **"扩展内核算错常数"不成立**：`probe/t13r/ldexp_probe.py` 在 mcc 扩展里验证
  `add(4096.0, 8.0)` 与字面量 `4104.0` 的 bit 完全一致，整数运算/`std::exp`/取负全部正确；
  早前观察到的"位模式对不上"是探测脚本自身把"计算值 bit"与"Python 侧常量 bit"直接比较所致，
  常量与计算结果在扩展内部一致。
- **扩展 ABI 无问题**：`probe/t13r/device_alloc_probe.py` 用 `py::dict` 往返 `double/int` 完全一致。
- **`.to(device)` 会丢 dtype**：修复后 `prepare_sampler_inputs` 改为走 `.to(hostopts::get_default_device())`
  时调用成功，但随后 sampler 报 `expected scalar type Int but found UNKNOWN_SCALAR` —— 本构建上
  `Tensor.to(device)` 的返回值 `scalar_type()` 会被读成 `undefined`（Python 侧 `t.to("musa")` 保留 dtype，
  经 `_C` 调用则不保留）。最终实现改为 `host_to_device()`：
  `torch::empty(t.sizes(), t.options().device(PrivateUse1))` + `copy_(t, non_blocking=true)`，
  设备与 dtype 都显式指定，不再依赖 `.to()`。

## 2. 验收

| 项 | 命令 | 结果 |
|---|---|---|
| 编译 | `python3 scripts/t13r_rebuild.py`（容器内，`source scripts/env_musa.sh`） | 见 §3 |
| 导入 | `python3 -c "import deepinfer._C"` | 见 §3 |
| 编译态烟测 | `MUSA_VISIBLE_DEVICES=0 python3 scripts/t13r_smoke_sampler.py` | 见 §4 |
| 单测 | `MUSA_VISIBLE_DEVICES=0,1 pytest tests/musa -q` | 见 §4 |
| 门禁 | `bash scripts/t13d_gate.sh` + `bash scripts/gates/p4.sh` | 见 §5 |

## 3. 重编与导入

T13R 触碰 3 个 TU；`scripts/t13r_rebuild.py` 按 `MusaExtension` 同一 argv 重编再整体 link：

```
[t13r] recompiled=prepare_sample.cpp,prepare_tensor_input_base.cpp,block_load_plan.cpp
       compile=39.3s link=0.3s total=39.6s so=2005624 B
[t13r-verify] build rc=0 elapsed=43s
[t13r-verify] import deepinfer._C OK /h/deepinfer-musa/deepinfer/_so/musa-x86_64/_C.cpython-310-x86_64-linux-gnu.so
```

（`notes/t13r_verify.log`、`notes/t13r_build.log`。全量 `build.sh build` 未重跑：`MusaBuildExt.run()`
强制全量重编 ~13 TU。）

## 4. 烟测与单测

烟测 `scripts/t13r_smoke_sampler.py`（单 rank、无引擎，直接调编译态 `prepare_sampler_inputs`）：

```
[t13r-smoke] accel=musa selected_token_indices=(1,) dev=musa pinned=False temperatures=(1,) dev=musa
             top_ks_dev=musa sample_positions_dev=musa
SMOKE OK
```

判据为"调用不再抛错、全部 buffer 落在 `musa`、dtype 保持"；`pinned=False` 正是本轮有意接受的
退化（§6 真 pin 待办）。

单测 `MUSA_VISIBLE_DEVICES=0,1 pytest tests/musa -q`（`notes/t13r_pytest.log`）：

```
1 failed, 119 passed, 1 xfailed, 24 warnings in 346.71s
FAILED tests/musa/test_ep_dispatch_world8.py::test_ep8_dispatch_and_combine
  AssertionError: world=8 did not finish in 60.0s: live=[0, 1]
```

唯一失败是**既有的**已知红（T13j 记录的 `world=8 ... live=[0,1]` 同签名；本轮未触碰 EP 交换协议）；
任务清单里预期的另一条"缺 `tile_kernels`"采集错误在本环境已不存在（119 passed 含全部 `tile_kernels` 替身）。

## 5. 门禁与 P4

两次门禁（`T13_LOG_PREFIX=t13r` / `t13r2`，各自 ≤240 s 载入 + 180 s 前向分段上限）：

| 次 | 载入 | rank 墙钟 | 结果 |
|---|---|---|---|
| 1（17:38） | 105.97 s | 166.1 s | 8/8 `EXIT code=1`，同一栈 |
| 2（17:46，带 `PROMPT`） | 105.96 s | 165.6 s | 8/8 `EXIT code=1`，同一栈 |

栈顶（`notes/t13r_rank0.log`）：

```
sampler.py:190 forward -> sampler.py:603 _prefill_golden_gen -> sampler_utils.py:185 process_sampling
 -> tilelang_ops/fused_sample.py:94 fused_sample -> ops.fused_sample_tl
deepinfer.model_executor.layers.tilelang_ops.ops.KernelUnavailableError:
    tilelang_ops backend 'musa' has not implemented 'fused_sample_tl'
```

判据：`prepare_sampler_inputs` 不再出现在任何 rank 的栈里，`not linked with support for cuda devices`
零命中 ⇒ **sampler 入口已打通**；新的阻断点是 MUSA 后端未实现的 `fused_sample_tl`
（`deepinfer/model_executor/layers/tilelang_ops/musa/stubs.py:11`），属下一轮（T13S 级）任务。
阶段 2 生成未执行（profile 未走完）。`p4.sh` 判 `P4 GATE: FAIL`（8 rank 非 0 退出 + 无 `GEN OK`）。

门禁脚本自身缺陷：`scripts/gates/p4.sh` 在 md5 `fa0ce229…` 版本里 `bash -n` 即报
`unexpected EOF while looking for matching '"'`（内联 `python3 -c '…'` 块里的 `raw.strip("'\"")` 吞掉了
外层引号），导致判据段根本无法执行、`PASS/FAIL` 永不打印。本轮把该 Python 块抽到
`scripts/gates/p4_text_check.py`（逻辑逐行保留，判据不变）并补回缺的 `exit 1`。

清理：两次门禁后 `pgrep spawn_main|resource_tracker` 无残留、`notes/` 与仓库根无 `core*`；
`scripts/t13d_memcheck.py` ⇒ 8 卡 `used=0.59 GiB`、`T13D_SUMMARY cards=8 max_used_gib=0.59 over_1gib=0`。

## 6. 遗留

1. **真 pin 未做**：MUSA 侧主机缓冲现在是 pageable（`is_pinned()=False`）。要恢复异步 H2D 的
   pin 语义，应在 `host_pinned()` 分配后用 `musaHostRegister` 显式注册
   （`PlatformMusa.pin_host_memory()` / `deepinfer.cuda_utils.host_register()`；T6/PRB-15 实测
   16 MiB H2D 中位 pinned 345.9 µs vs pageable 1051.1 µs）。归入 EPLB/采样性能项。
2. **`fused_sample_tl` 未实现**（新门禁阻断点）：`tilelang_ops/musa/stubs.py` 只做了 PRB-09 的
   #1–#7，`fused_sample_tl` 走 `KernelUnavailableError`。
3. `csrc/cuda_utils.hpp` 的 `get_default_device()` 在 MUSA 构建下仍返回 `kCUDA`；本轮只把
   `prepare_sample.cpp` 的采样拷贝改到 `hostopts::host_to_device()`。其余路径随实际调用暴露再改
   （`grep -rn "get_default_device" csrc/engine/` 可见当前无其它数据拷贝调用点）。
4. 重编工具 `scripts/t13r_rebuild.py` 只重编指定 TU，**不会**发现"改了头文件、其他 TU 失效"的情况
   （本轮 `host_options.hpp` 只被 3 个 TU include，故安全）；头文件被广泛 include 时须走 `--full`。
