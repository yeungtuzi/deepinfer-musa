# 上游侵入统计

- 参照树：`/root/lvllm/data/refs/deepinfer`
- 统计口径：只算上游拥有的文件（`deepinfer/model_executor|worker|hugging_face|engine|entrypoints|utils`、`csrc`、`examples`）；端口自身代码（`musa_ops`、`platforms/musa.py`、`tilelang_ops/musa`）单列不计入
- **净新增行：170**（+197 / −27），预算 50 ⇒ **FAIL**
- 改动文件数：20；上游文件被删：0；上游路径下新增文件：14
- 端口自身文件数：31

| 文件 | + | − |
|---|---|---|
| `csrc/engine/input_metadata/block_load_plan.cpp` | 5 | 1 |
| `csrc/engine/input_metadata/prepare_tensor_input_base.cpp` | 4 | 1 |
| `csrc/engine/prepare_sample.cpp` | 4 | 1 |
| `csrc/engine/scheduler.hpp` | 3 | 3 |
| `csrc/utils/log.hpp` | 10 | 2 |
| `deepinfer/model_executor/layers/rotary_embedding.py` | 11 | 4 |
| `deepinfer/model_executor/layers/sampler.py` | 4 | 1 |
| `deepinfer/model_executor/layers/tilelang_ops/fused_transform.py` | 3 | 1 |
| `deepinfer/model_executor/layers/tilelang_ops/ops.py` | 52 | 0 |
| `deepinfer/model_executor/model_loader.py` | 9 | 3 |
| `deepinfer/model_executor/model_metadata_utils.py` | 2 | 1 |
| `deepinfer/model_executor/model_output.py` | 2 | 1 |
| `deepinfer/model_executor/models/deepseek.py` | 3 | 0 |
| `deepinfer/model_executor/models/v4_modules/containers.py` | 14 | 3 |
| `deepinfer/model_executor/models/v4_modules/engram.py` | 7 | 0 |
| `deepinfer/model_executor/models/v4_modules/hc.py` | 4 | 1 |
| `deepinfer/model_executor/models/v4_modules/index_attn.py` | 55 | 0 |
| `deepinfer/model_executor/models/v4_modules/mlp.py` | 2 | 1 |
| `deepinfer/model_executor/parallel_utils/parallel_state.py` | 1 | 1 |
| `deepinfer/model_executor/utils.py` | 2 | 2 |

上游路径下新增的文件：
- `csrc/engine/input_metadata/host_options.hpp`
- `csrc/musa/graph_timer_musa.cpp`
- `csrc/musa/musa_utils.cpp`
- `csrc/musa/musa_utils.hpp`
- `deepinfer/model_executor/layers/tilelang_ops/musa/__init__.py`
- `deepinfer/model_executor/layers/tilelang_ops/musa/core_ops.py`
- `deepinfer/model_executor/layers/tilelang_ops/musa/dflash_ops.py`
- `deepinfer/model_executor/layers/tilelang_ops/musa/fused_sample_ops.py`
- `deepinfer/model_executor/layers/tilelang_ops/musa/gather_patch.py`
- `deepinfer/model_executor/layers/tilelang_ops/musa/kv_ops.py`
- `deepinfer/model_executor/layers/tilelang_ops/musa/metadata_ops.py`
- `deepinfer/model_executor/layers/tilelang_ops/musa/sampler_ops.py`
- `deepinfer/model_executor/layers/tilelang_ops/musa/spec_ops.py`
- `deepinfer/model_executor/layers/tilelang_ops/musa/stubs.py`
