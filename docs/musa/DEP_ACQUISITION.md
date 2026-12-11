# DEP_ACQUISITION —— T4a 阻塞依赖离线获取路径盘点

- 生成 2026-12-11，只读探测（不装包、不改 venv、不改容器配置）。
- 环境（实测）：容器 `deepinfer-musa` @ worker32093；Python 3.10.12；torch 2.9.1 + torch_musa 2.9.1；venv `/h/deepinfer-musa/.venv`（system-site、无 pip，pip 回退系统 26.3）；Ubuntu 22.04.5，glibc 2.35；gcc/g++ 11.4.0，make 4.3。
- 上游钉版（源码 `requirements.txt`）：einops 0.8.2、numpy 2.3.5、posix_ipc 1.3.2、pyzmq 27.1.0、tilelang 0.1.15、tile-kernels 2.1.0、xgrammar 0.2.2、orjson 3.11.7。
- 标注：实测=本轮探测；源码=代码/元数据/文档；推断；`[!]`=连续失败停，未核实。

## 1. 网络可达性（实测 2026-12-11）

| 出口 | 端点 | 结果 |
|---|---|---|
| 容器 | `pypi.tuna.tsinghua.edu.cn/simple`（=容器 env `PIP_INDEX_URL`） | **200**；wheel 完整下载实测 OK |
| 容器 | `mirrors.aliyun.com/pypi/simple` | 200 |
| 容器 | `pypi.org` | **000**（超时） |
| 容器 | 厂商 `dl.mthreads.com/repo/api/pypi/pypi/simple` | einops 200；tilelang/tile-kernels **404**（`xiaotu-sglang/README.md:221` 记 403 为历史口径） |
| lead | pypi.org / tuna / aliyun | 全 **200**；pip 25.1.1（py3.13.5） |

⇒ 容器有可用索引（tuna），lead 可交叉下载 cp310 wheel；"离线"约束 = 容器侧无 pypi.org + 厂商源缺 tilelang/tile-kernels。

## 2. 总表

| 包（钉版） | 容器现状（实测） | 首选路径 | 备选 | 阻塞级别 | 出处 |
|---|---|---|---|---|---|
| einops 0.8.2 | MISSING | ① wheel（tuna/既有物料） | ③ torch rearrange | 阻塞 | 实测+源码 |
| posix_ipc 1.3.2 | MISSING | ① cp310 manylinux wheel | ② 源码编译（条件具备） | 阻塞 | 实测 |
| pyzmq 27.1.0 | MISSING | ① cp310 wheel（wheel 自带 libzmq） | ② 源码编译缺 libzmq-dev | 阻塞 | 实测 |
| tilelang 0.1.15 | MISSING | ① cp39-abi3 wheel | ③ musa_ops 参考实现 | 阻塞 | 实测 |
| tile-kernels 2.1.0 | MISSING | ① py3 wheel + `--ignore-requires-python --no-deps` | ③ musa_ops 参考实现 | 阻塞 | 实测 |
| xgrammar 0.2.2 | MISSING | ① cp310 wheel | 物料 0.1.29（版差）/stub | 条件 | 实测 |
| numpy 2.3.5→ | 1.23.5（system site） | ① 2.2.6 cp310 wheel | ② 保持 1.23.5 / ③ 1.26.4 物料 | 阻塞（版本差） | 实测+源码 |
| orjson 3.11.7 | MISSING | ① cp310 wheel | — | 非阻塞（0 import） | 实测 |

## 3. 获取命令

### 3.1 容器 pip download（首选；index=tuna 已在 env）

```bash
cd /h/deepinfer-musa
.venv/bin/python -m pip download --no-deps -d wheels \
  einops==0.8.2 pyzmq==27.1.0 posix_ipc==1.3.2 tilelang==0.1.15 \
  xgrammar==0.2.2 orjson==3.11.7 numpy==2.2.6
.venv/bin/python -m pip download --no-deps --ignore-requires-python \
  -d wheels tile-kernels==2.1.0
```

tilelang 依赖闭包 `[!]` 未核实 ⇒ 安装时对 tilelang 单独去掉 `--no-deps` 由 pip 从 tuna 解析。`wheels/` 已在 `.gitignore:31`，不脏仓库。

### 3.2 lead 交叉下载（备选；lead→pypi.org 200 实测）

```bash
python3 -m pip download --no-deps -d wheels --only-binary=:all: --ignore-requires-python \
  --python-version 3.10 --implementation cp --abi cp310 --abi abi3 --abi none \
  --platform manylinux2014_x86_64 --platform manylinux_2_17_x86_64 \
  --platform manylinux_2_26_x86_64 --platform manylinux_2_27_x86_64 \
  --platform manylinux_2_28_x86_64 --platform any \
  einops==0.8.2 pyzmq==27.1.0 posix_ipc==1.3.2 tilelang==0.1.15 \
  xgrammar==0.2.2 orjson==3.11.7 numpy==2.2.6 tile-kernels==2.1.0
# rsync wheels/ → worker 后：.venv/bin/python -m pip install --no-index --find-links wheels <pkgs>
```

### 3.3 既有物料（零网络）

| 位置 | 内容（实测 ls） |
|---|---|
| lead `/root/lvllm/tmp/s5000-access/wheels_deps/`（27 个 cp310 wheel） | **einops-0.8.2-py3-none-any**、**numpy-1.26.4-cp310**、**xgrammar-0.1.29-cp310**；无 pyzmq/posix_ipc/tilelang/tile-kernels/orjson |
| lead `/root/lvllm/tmp/s5000-access/wheels/` | torch/torch_musa 2.11+musa5.2、triton cp310（torch 2.11 线，≠本容器 2.9.1） |
| worker `/home/mccuseradmin/s5000/`（992 文件） | 同上前 3 项 + `xgrammar_stub.py`、`patch_xgrammar_032.py`、`patch_xgrammar_more.py`、`xgrammar_optional*.py`（sglang 线先例） |
| pip 缓存 | lead `~/.cache/pip`（http-v2；wheels 子目录仅构建依赖）；worker host `~/.cache/pip/http-v2`（内容未枚举）。conda pkgs：无（3 路径探测） |
| 兄弟容器 `qfn-looped-mtp-50k`/`qfn-looped-mtp`（sgl52run-persist，torch 2.9.1） | find_spec 7 包全 MISSING（实测）⇒ worker 无现成容器带 tilelang |

## 4. 逐包判定与调用点

### 4.1 einops ⇒ ① 离线 wheel 可装
调用点唯一：`deepinfer/model_executor/parallel_utils/parallel_state.py:7`（`from einops import rearrange`），用于 :92/:97/:105/:109 的 rank 重排（`"(replica dp cp) -> (replica cp) dp"` 等）。wheel py3-none-any；lead 与 worker `~/s5000` 均有现成件。备选③：torch reshape+permute 改写 4 个调用点（约 10 行纯 torch）。

### 4.2 posix_ipc ⇒ ① cp310 wheel；② 源码编译亦可行
调用点：`deepinfer/shared_memory.py:15`（SharedMemory 类）；消费方 `worker/base.py`、`ve/multimodal_processor.py`、`ve/schema.py`（grep 实测）。tuna 有 `posix_ipc-1.3.2-cp310-cp310-manylinux_2_5_x86_64…`（实测）。②条件：sdist + gcc 11.4 + `/usr/include/python3.10/Python.h`（均在，实测）。③ ctypes shm_open+mmap 兜底。

### 4.3 pyzmq ⇒ ① cp310 wheel（自带 libzmq）
调用点：`deepinfer/distributed/shm_broadcast.py:17–23`（IPV6/SUB/SUBSCRIBE/XPUB/XPUB_VERBOSE/Context）。wheel 内实测含 `pyzmq.libs/libzmq-*.so.5.2.5` + libsodium，Requires-Python ≥3.8 ⇒ **容器无 libzmq-dev 也能装**。②源码编译需 libzmq-dev（容器缺失，实测）⇒ 条件不具备。③仅集群/广播路径需要，可可选化（首次启动链是否必经未核实）。

### 4.4 tilelang ⇒ ① cp39-abi3 wheel（运行时未核实）
tuna 有 `tilelang-0.1.15-cp39-abi3-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl`（abi3 ⇒ cp310 可装；完整下载 ~16.8 MB 实测过一次）。`[!]` Requires-Dist 闭包未核实（3 次下载 2 次截断）。调用链：`tilelang_ops/ops.py:18` 按 `PLATFORM.tilelang_ops_backend` 分发（`platform.py:57`="cuda" / `:88`="asc"）；cuda 后端 30 文件中 29 个顶层 import tilelang + `@tilelang.jit(target="cuda")`（如 `cuda/get_kv_index.py:4–13`，实测）；`tile_kernels/__init__.py:1` 顶层 import tilelang。MUSA 下 target="cuda" 能否经 mcc/torch_musa 编译 = 未核实（T5）；备选③ musa_ops 参考实现（cuda 后端已是隔离内核层）。

### 4.5 tile-kernels ⇒ ① wheel + 忽略元数据；运行时风险登记
METADATA 实测：Requires-Python **≥3.12**（⇒ py3.10 需 `--ignore-requires-python`）、**torch≥2.13**（⇒ `--no-deps`，容器 2.9.1）、tilelang≥0.1.15。**py3.10 ast 扫描 140/140 文件 0 语法失败**（实测）⇒ 语法可用。运行时风险（未核实）：顶层 `import tilelang`；内部是否用 torch 2.13-only API。调用点：`rotary_embedding.py:32`（transform.apply_rotary）、`hugging_face/parameters.py:59`（quant.batched_transpose_weight_sf）、`tilelang_ops/cache_common.py:9–11`、`tilelang_ops/asc/*`（30 文件）。备选③ musa_ops。`[!]` 2.0.0 的 Requires-Python 未测出。

### 4.6 xgrammar ⇒ ① cp310 wheel（条件依赖）
调用点：`structure_output/matcher.py:12–14`（CompiledGrammar/GrammarMatcher/_FULL_MASK/bitmask_dtype/get_bitmask_shape）、`sampler.py:93`。仅结构化输出路径。tuna 有 0.2.2-cp310-manylinux_2_27_x86_64（实测）。备选：物料 0.1.29-cp310（低于钉版）+ `~/s5000` 的 stub/patch 脚本（sglang 线先例）。

### 4.7 orjson（非阻塞）
全仓 import 命中 0（grep 实测，与 T2 一致）。wheel 可得（cp310-manylinux_2_17_x86_64，tuna 实测），装不装随 T4b。

## 5. numpy 处置（1.23.5 vs 上游 2.3.5）

- 现状：1.23.5 @ `/usr/local/lib/python3.10/dist-packages/numpy`（system site，venv 经 system-site-packages 可见，实测）。
- **2.3.5 无 cp310 wheel**（tuna simple 实测：仅 cp311+）；cp310 上限 = **2.2.6**（`numpy-2.2.6-cp310-cp310-manylinux_2_17_x86_64…`，实测）。
- 约束面（元数据实测）：scipy 1.15.3 要求 `numpy<2.5,>=1.23.5` ⇒ 2.2.6 兼容；torch 2.9.1 / torch_musa 2.9.1 **无 numpy 钉版**；transformers ≥1.17、safetensors ≥1.21.6（extras）。
- 上游 2.x-only 行为：全仓 grep（deepinfer/ deep_cluster/ examples/）`np.exceptions`/`np._core`/`bool8`/`float_`/`unicode_`/`string_`/`msort`/`alltrue`/`sometrue`/`np.array(copy=False)` = **0 命中**（实测）⇒ 已知垫片清单≈空。
- **判定**：首选 = 升 **2.2.6**（tuna wheel，装入 venv shadow system site，命令见 §3.1）；备选 = 保持 1.23.5（零安装，垫片清单≈空）；1.26.4（物料，零网络）仅过渡，仍是 1.x。
- 风险（未核实）：torch_musa 2.9.1 与 tilelang 在 numpy 2.x 下的运行行为；2.3-only 新 API（若有，2.2.6 报缺，grep 覆盖面之外的部分）。

## 6. 构建条件（源码编译可行性，实测）

gcc/g++ 11.4.0、make 4.3；`/usr/include/python3.10/Python.h` 在；venv 无 include 目录；`zmq.h`/`libzmq*` 缺；MUSA SDK `/usr/local/musa`（源码 AGENTS §1.2）。⇒ posix_ipc 源码编译可行；pyzmq 源码编译需先补 libzmq-dev（或直接用 wheel）；tilelang 源码编译闭包未知 `[!]`。

## 7. 未核实清单

1. tilelang 0.1.15 Requires-Dist 闭包（`[!]`）。
2. tile_kernels 2.0.0 的 Requires-Python（探测无输出）。
3. tilelang/tile_kernels 在 MUSA 的运行时（import smoke + jit 编译 = T4b/T5）。
4. numpy 2.2.6 × torch_musa 2.9.1 运行时。
5. 首次启动 import 链是否必经 shm_broadcast / tilelang_ops.ops（T2 按 import 命中判阻塞）。
6. worker host `~/.cache/pip/http-v2` 内容未枚举。
7. xgrammar 0.1.29 物料与 0.2.2 钉版的 API 差（stub 脚本为 sglang 线先例）。