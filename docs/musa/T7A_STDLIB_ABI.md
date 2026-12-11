# T7A：mcc 改用 libstdc++ 消除与 libtorch_cpu 的 ABI 分歧（诊断）

执行代理 t7a-stdlib-abi，2026-12-11。只诊断不改仓库代码；环境 worker32093 / 容器 `deepinfer-musa` / MUSA SDK 5.1.0。

## 结论（TL;DR）

- **可行**：`mcc -stdlib=libstdc++`（GCC 11 libstdc++）使 `_C.so` 的 undef 符号与 libtorch_cpu 的 defined 符号**逐字匹配**，最小 TU 编译+链接+运行全通（`OK numel=1`）。
- **代价**：libstdc++ 11 无 `<format>`；torch 自带 fmt 11.2.0，需 `<format>`→`fmt` 替换（2 文件 ~6 处）+ `-DFMT_HEADER_ONLY`。
- **推荐路线 a**；b 只消除一半分歧且仍缺 `<format>`，c 无增量编译器。

## 证据

### 1. libtorch_cpu 期待的 ABI（探针2，`nm -D --defined-only` + `c++filt`）

- defined：`_ZN2at4_ops13scalar_tensor4callERKN3c106ScalarESt8optionalINS2_10ScalarTypeEES6_INS2_6LayoutEES6_INS2_6DeviceEES6_IbE` ⇒ `std::optional`（**libstdc++**，mangle 段 `St8optional`）。
- 对照 T7 失败串：`_C.so` undef 为 `...NSt3__18optional...`（libc++）。libc++ 恒用 `__1` 内联命名空间 ⇒ 永远配不上 libstdc++ 的 `St8optional`；钉 libc++ 版本 / `_LIBCPP_ABI_*` / `__config` 均不可消除（T7 已试 15+ 变体）。此为分歧根因。

### 2. mcc 工具链（探针1，rc=0）

- `mcc --version`：clang 14.0.0（mtcc `61c54cd`）、mcc 5.1.0、target `x86_64-unknown-linux-gnu`、InstalledDir `/usr/local/musa/bin`。
- `/usr/local/musa/include/c++/v1`：**不存在**（SDK 不自带 libc++ 头）。
- `dpkg -l`：g++/g++-11 = 11.4.0（Ubuntu 22.04）、libc++-14-dev、libc++abi-14-dev。无 g++-12..13、无 conda。

### 3. `-stdlib=libstdc++` 可用（探针3，决定性）

- `mcc -stdlib=libstdc++ /tmp/abi_t.c -o /tmp/abi_t` ⇒ **rc=0**（仅 `-Wdeprecated`）。`-stdlib` 被接受。
- `mcc -stdlib=libstdc++ -v`：`Selected GCC installation: /usr/lib/gcc/x86_64-linux-gnu/11`，internal-isystem 含 `/usr/include/c++/11` ⇒ 用 **GCC 11 的 libstdc++ 头**。
- 最小 TU（`torch/extension.h` + `torch::tensor(0)`）`mcc -stdlib=libstdc++ -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=1 -c` ⇒ rc=0；`nm -u` undef =
  `_ZN2at4_ops13scalar_tensor4callERKN3c106ScalarESt8optional...`（**St8optional**，与 libtorch_cpu defined 逐字相同）。
- 端到端：`mcc -stdlib=libstdc++ ... -ltorch_cpu -lc10 -lpython3.10` 链接 rc=0，运行打印 `OK numel=1` ⇒ 路线 a 编译+链接+运行全通。
- ABI=1：setup.py 已 `-D_GLIBCXX_USE_CXX11_ABI=1` 且 `assert torch._C._GLIBCXX_USE_CXX11_ABI`；libtorch_cpu 符号为 `std::__cxx11::basic_string`（新 ABI）⇒ 一致。

### 4. `<format>` 依赖（探针4，`grep -rn`）

- 仅 2 文件：`csrc/utils/log.hpp`（`#include <format>`、`std::format_string`、`std::format`，L7/L47/L51）；`csrc/engine/scheduler.hpp`（`std::format` ×3，L121/L495/L702）。log.hpp 经 scheduler.hpp 入 musa 编 set（另 asc_utils.cpp / cuda_utils.cpp 引用，非 musa 目标）。
- libstdc++ 11 **无** `<format>`（`/usr/include/c++/11/format` 不存在；`std::format` 需 GCC 13）⇒ 换 libstdc++ 后 `<format>` 仍缺。
- 但 torch 自带 **fmt 11.2.0**（`torch/include/fmt/format.h`，`FMT_VERSION 110200`）；`fmt::vformat` 非 torch 动态符号（libtorch_cpu/libtorch 均无）⇒ 需 `-DFMT_HEADER_ONLY`。实测 `-DFMT_HEADER_ONLY` 下 fmt TU 编译+运行 rc=0（打印 `v=42`）。
- 可行判断：`<format>`→`fmt` **局部可替换**（`std::format`→`fmt::format`、`std::format_string`→`fmt::format_string`；`{}` 语法相同；log.hpp 已有 snprintf 先例）。仅换头与命名空间，不改逻辑。

### 5. 备选路线（每项一句结论 + 依据）

- **a. `-stdlib=libstdc++` 全链**：**成立**（证据3 端到端通过）。需配套 `<format>`→fmt + `-DFMT_HEADER_ONLY`（证据4）。
- **b. gcc 编 COMMON_SOURCES + mcc 编 `csrc/musa/*.cpp` 混链**：**不成立/更差**。g++-13 不存在（仅 g++-11，仍无 `<format>`）；且 `csrc/musa/musa_utils.cpp` 调 `torch::` ⇒ mcc/libc++ 目标文件仍发 `NSt3__1` torch 符号，ABI 分歧只消除一半。
- **c. 其它 clang/gcc**：**无增量**。`/usr/lib/llvm-14` 仅 include+lib（无 `bin/clang`）；无 conda；无 g++-12..13。唯一 clang 即 mcc clang-14（libc++ 14，恒 `NSt3__1`）。

## 推荐（排序）

1. **路线 a**：`setup.py` 的 `MUSA_STDLIB_FLAGS` 改 `-stdlib=libstdc++`（弃 `-isystem T7_LIBCPP_DIR`、`_LIBCPP_ABI_*`、libc++ 暂存树与 format shim TU）+ `<format>`→fmt + `-DFMT_HEADER_ONLY`。一次性消除 ABI 分歧；setup.py 已有 ABI=1。
2. 路线 b/c 仅当 a 在整链受阻时回退。

## 风险

- libstdc++ 11 vs libtorch_cpu 的 gcc 版本差异：C++17/20 的 optional/string ABI 在 GCC≥8/9 + cxx11 ABI 下稳定；scalar_tensor 符号逐字匹配 + 端到端运行通过 ⇒ 低风险。未覆盖：少见内联 / `std::filesystem` 符号，待整链 `import deepinfer._C` 复验。
- `<format>`→fmt 触 2 文件 ~6 处（T7 的 csrc 改动域）；fmt 11 有 `fmt::format_string`、`{}` 语法兼容 ⇒ 低风险。
- 整链（`build.sh`）尚未实跑：本探针为最小 TU + 符号/链接验证；T7 落地后需 `import deepinfer._C` 复验 undefined symbol 消失。

## 兜底（a 仍不可行时）

只编 `csrc/musa/*.cpp` 为独立扩展、engine（COMMON_SOURCES ~10 文件，scheduler.hpp ~700 行调度逻辑）走纯 Python：代价 = 用 Python 重写 scheduler / zos / input_metadata / prepare_sample，工作量大且丢 C++ 调度性能。仅当 a+b+c 全否才取；a 已证 ⇒ 兜底大概率不需要。
