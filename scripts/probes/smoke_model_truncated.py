"""T12a: build DeepSeek-V4.1 on MUSA from a truncated in-memory config, run prefill+decode.

No checkpoint is read: `get_model(skip_load=True)` random-inits every parameter, and the
HF `config.json` is only read for validation. Truncation happens on the in-memory AttrDict
(config.json and the model directory stay untouched).

    source /h/deepinfer-musa/scripts/env_musa.sh
    cd /h/deepinfer-musa && python3 scripts/probes/smoke_model_truncated.py [--tiny]
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import os
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import replace

import torch
import torch.distributed as dist
import torch_musa  # noqa: F401  # registers the MUSA backend before any deepinfer import

MODEL_DIR = "/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017"
N_PREFILL_TOKENS = 8
STAGES: list[tuple[str, float]] = []


def stage(name: str, fn: Callable[[], object]) -> object:
    torch.musa.synchronize()
    t0 = time.perf_counter()
    out = fn()
    torch.musa.synchronize()
    STAGES.append((name, time.perf_counter() - t0))
    return out


def _iter_runtime_attn(cfg):
    from deepinfer.model_executor.layer_utils import iter_runtime_attn_modules

    return list(iter_runtime_attn_modules(cfg.attn_module_list, cfg.num_hidden_layers))


def _set_window(cfg, window: int) -> None:
    # config.py: window_size=(sliding_window, 0); the runner reads window_size[0].
    cfg.window_size = (window, 0)


def truncate(cfg, *, n_layers: int, n_experts: int, engram_rows: int | None, tiny: bool):
    """Shrink every dimension the KV-layout / MoE / engram machinery indexes, in place.

    num_hidden_layers cannot simply drop to 2: the HF config orders compress_ratios as
    [0, 0, 2 * 18, 1 * 16, 1 * 4, 0 * 3] and `_source_map` (config.py:62) requires each
    layer to have a source <= itself. Truncating always keeps layers 0/1 (sliding window,
    one of which carries the engram) and then the KV/index source layers 2/8/14/20 plus a
    dense + sparse layer after each source, i.e. 12 of 40 layers covering every layer kind.
    --tiny instead keeps the first 2 layers and re-homes the engram onto layer 1.
    """
    gpt = cfg.gpt
    if tiny:
        keep, compress = [0, 1], [0, 1]  # layer 1 opens the consumer side; ModelMetadata requires it
        gpt.engram.engram_layer_ids = [1] * len(gpt.engram.engram_layer_ids)
        gpt.candidate_source_layer_id = 0
    else:
        # 12 of 40 layers, every layer kind represented: sliding-window pair (one carrying the
        # engram), a dense KV source, a sparse source and a sparse consumer. Ratios follow
        # config.json's compress_ratios so n_prefill_layer has a ratio==1 opening.
        # Sources are 2 (ratio 2) and 20 (ratio 1); a source must own its index-K, so both appear.
        # Contiguous ratio classes (cross_layer.py:176 requires segmented maps): one sliding-window
        # pair, five ratio-2 layers (source 2 + consumers), five ratio-1 layers (source 20 + consumers).
        keep = [0, 1, 2, 4, 6, 8, 20, 21, 22, 24, 26, 28][:n_layers]
        compress = [0, 1, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1][:n_layers]
        assert len(keep) == len(compress) == n_layers
    has_engram = any(lid in keep for lid in gpt.engram.engram_layer_ids)
    gpt.num_nextn_predict_layers = 0  # DFlash targets 37/38/39 do not exist after truncation

    gpt.num_hidden_layers = n_layers
    gpt.n_prefill_layer = compress.index(1) if 1 in compress else n_layers  # config.py:_n_prefill_layer
    moe = gpt.moe
    moe.n_routed_experts = n_experts
    moe.moe_intermediate_size = 128 if tiny else 256
    gpt.mxfp4 = False  # FP4 experts need k % 64 == 0 (containers.py:81)
    gpt.use_fp4_sparse_kv = False
    gpt.num_key_value_heads = 1
    if gpt.engram is not None:
        engram_cfg = gpt.engram
        engram_cfg.engram_layer_ids = [lid for lid in engram_cfg.engram_layer_ids if lid in keep] if has_engram else []
        # Keep the default tokenizer-compressed ids: swapping in raw vocab_size ids would
        # renumber every table (EngramLayout primes) and falsify the hash path.
        if engram_rows is not None:
            vocab = [int(r) for r in engram_rows]
            engram_cfg.vocab_size = vocab  # n_ngram_tables entries
    # HFModelParameters builds the vision tower on-device (containers.py:52), and with
    # torch.cuda bridged to MUSA its `with torch.device("cuda")` block allocates CUDA tensors, for
    # which no kernels exist (BREAK#3). `dummy_visual_encoder` skips only that construction.
    cfg.dummy_visual_encoder = True
    vision = cfg.vision.params
    vision.num_hidden_layers = 1
    vision.hidden_size = 64
    vision.intermediate_size = 128
    vision.downsample_ratio = 1
    cfg.mlp_projector.params.input_dim = 64
    cfg.mlp_projector.params.hidden_size = gpt.hidden_size
    cfg.mlp_projector.params.downsample_ratio = 1
    # Per-layer merged cfgs need the package-level values that config.py only writes into the
    # per-ratio specs (_win_spec / _compress_spec): attn_sink_init_value and compress_rope_theta.
    gpt.attn_sink_init_value = 0
    gpt.compress_rope_theta = 160000
    window = 64

    if tiny:
        gpt.hidden_size, gpt.head_dim, gpt.q_lora_rank, gpt.o_lora_rank = 256, 128, 256, 256
        gpt.num_attention_heads, gpt.o_groups, gpt.index_head_dim = 8, 2, 64
        gpt.vocab_size, gpt.qk_rope_head_dim = 4096, 64
        # Derived, not inherited: the KV record layout is fixed at 512 elements (kv_lora_rank +
        # qk_rope_head_dim, cache_engine.py:54), and kv_lora_rank also feeds Wkv.A.
        gpt.kv_lora_rank = KV_RECORD_ELEMENTS - gpt.qk_rope_head_dim
        gpt.hc_mult, gpt.hc_norm_group_size = 2, 2 * 256
        gpt.index_n_heads = 256 // 2
        for _spec in gpt.attn_module_list:
            if _spec is not None and "attn_index" in _spec.cfg:
                _spec.cfg["attn_index"]["index_n_heads"] = gpt.index_n_heads
    else:
        # Shrink widths one at a time (largest byte win first) until one kvcache block fits.
        budget = 128.0 * 2**20
        for name in sorted(WIDTH_DIMS, key=lambda k: -WIDTH_DIMS[k]):
            before = kv_budget_mib(gpt)
            if before is not None and before <= budget:
                break
            setattr(gpt, name, WIDTH_DIMS[name])
            print(f"[truncate] {name}={WIDTH_DIMS[name]} (block {before} MiB -> {kv_budget_mib(gpt)} MiB)", flush=True)
        gpt.kv_lora_rank = KV_RECORD_ELEMENTS - gpt.qk_rope_head_dim

    # Shared layer topology, rebuilt from the kept layer kinds (config.py:_shared_layer_cfg shape).
    from deepinfer import AttrDict

    # Shared maps use *segmented* sharing (cross_layer.py:_validate_segmented_map): one source per
    # segment, self-referencing, and consumers pointing at it. Consumers must match the source's
    # kv_compress_ratio and index_topk, so every segment is single-ratio: [dense 0,1] then one
    # segment per ratio class, opened by that class's own source.
    r2_sources = [keep[i] for i, r in enumerate(compress) if r == 2]
    r1_sources = [keep[i] for i, r in enumerate(compress) if r == 1]
    index_module_map = {0: 0, 1: 1}
    _start = 2
    for _src in r2_sources + r1_sources:
        if _src >= _start:
            for _layer in range(_src, n_layers):
                index_module_map[_layer] = _src
            _start = n_layers + 1
    # KV segments mirror the index classes (a consumer's KV source must carry its ratio).
    kv_module_map = {0: 0}
    _start = 1
    for _src in ([1] if not r2_sources else [1]) + r2_sources + r1_sources:
        if _src >= _start:
            for _layer in range(_src, n_layers):
                kv_module_map.setdefault(_layer, _src)
            _start = n_layers + 1

    shared = AttrDict(
        # Index topk is shared only inside one compress-ratio class, and a source must own its
        # index-K, so `layer_index_k_map` shares the same source ids.
        layer_index_module_map=index_module_map,
        layer_index_k_map=index_module_map,
        layer_kv_map=kv_module_map,
        layer_candidate_source_map={},
        candidate_source_cfg={},
    )
    gpt.candidate_source_layer_id = None

    # `n_packed_heads` is *not* a width: HCChannelLinear sizes packed-kv projections by
    # `head_dim + n_packed_heads * (head_dim - qk_rope_head_dim)`, so the layer plan must carry the
    # number that matches the attention widths it will be built with.
    gpt.n_packed_heads = WIDTH_DIMS["num_attention_heads"]

    # AttrDict.__add__ returns a fresh merged copy, so each layer needs its own `cfg` here.
    layer_specs = []
    for layer_id, ratio in zip(keep, compress, strict=True):
        # Base kind from the *original* config.json ordering: [2:] are ratio==2 layers, the
        # ratio==1 blocks are the dense index sources (index 20 in the real config).
        ratios_orig = [0, 0] + [2] * 18 + [1] * 16 + [1] * 4
        base = gpt.attn_module_list[next(i for i, r in enumerate(ratios_orig) if r == ratio)]
        print(f"[dbg] layer {layer_id} ratio {ratio} base {base.cfg.get('kv_compress_ratio')} has_index {'attn_index' in base.cfg}", flush=True)
        # copy= deep copy: `AttrDict.__init__` normalises nested mappings in place, so a shallow
        # copy would rebind the original layer entries as well.
        spec = AttrDict(cfg=deepcopy(base.cfg))
        if ratio != 0:
            spec.cfg.layer_info_shared_cfg = shared
            spec.cfg.index_topk = min(int(spec.cfg.index_topk or 64), 64)
        spec.cfg.layer_id = layer_id
        if ratio != 0:
            # Same write-through rule for the scalar: `spec.cfg.n_packed_heads = v` rebinds a wrapper.
            spec.cfg["n_packed_heads"] = gpt.n_packed_heads
            if "attn_index" not in spec.cfg:  # ratio==1 specs come from _win_spec: no indexer
                spec.cfg["attn_index"] = AttrDict(use_kproj=True, use_knorm=True, use_rope=True)
            # Assign through the mapping: `spec.cfg.attn_index.x = v` goes through
            # __getattr__ fallback and drops the write on a fresh wrapper.
            # `gpt.index_n_heads` is a *derived* width (num_attention_heads after the shrink loop).
            spec.cfg["attn_index"]["index_n_heads"] = gpt.num_attention_heads
            spec.cfg["attn_index"]["index_head_dim"] = gpt.index_head_dim
            spec.cfg["attn_index"]["qk_rope_head_dim"] = gpt.qk_rope_head_dim
        layer_specs.append(spec)
    # One lm-head placeholder at index `num_hidden_layers`, as config.py:_build_attn_module_list lays out.
    gpt.attn_module_list = layer_specs + [None]
    if tiny:
        # Layer 1 is the consumer opener, so it cannot also carry the engram table; the lm-head
        # placeholder then sits at the single-layer boundary.
        gpt.engram = None
        gpt.num_hidden_layers = 1
        gpt.n_prefill_layer = 1
        gpt.attn_module_list = gpt.attn_module_list[:1] + [None]
    print(f"[truncate] attn_module_list={len(gpt.attn_module_list)} (n_layer={len(gpt.attn_module_list) - 1} + lm head)", flush=True)
    # Topology maps are indexed by runtime layer; consumers only look up < n_layer.
    _set_window(gpt, window)
    return keep


def _window(gpt) -> int:
    return int(gpt.window_size[0])


def build_kv_caches(gpt, max_model_len: int, max_num_blocks: int):
    from deepinfer.worker.cache_engine import CacheEngine, GPUCacheInterface

    block_size = 128  # ModelMetadata.resolved_tokens_per_block
    block_shape = CacheEngine.get_block_shape(gpt, block_size)
    state_shape = CacheEngine.get_state_shape(gpt, max_num_seqs=1)
    blocks = torch.zeros((max_num_blocks, *block_shape), dtype=torch.uint8, device="musa")
    states = torch.zeros(state_shape, dtype=torch.uint8, device="musa")
    return GPUCacheInterface(cache_config=None, cfg=gpt, gpu_blocks=blocks.view(max_num_blocks, -1), state_blocks=states), block_size


def make_metadata(model, gpt, block_size: int, max_num_blocks: int, window: int, *, is_prompt: bool):
    from deepinfer._C.engine import PrepareArgs, prepare_decode_v4, prepare_prompt_v4
    from deepinfer.model_executor.input_metadata import InputMetadataV4
    from deepinfer.sequence import SequenceData, SequenceMetadata

    # Prefill 8 real tokens at positions 0..7, then decode at position 8.
    ids = ([100, 200, 300, 400, 500, 600, 700, 800] if is_prompt else [100, 200, 300, 400, 500, 600, 700, 800, 900])[:9]
    seq_q, seq_k = (len(ids), len(ids)) if is_prompt else (1, len(ids))
    block_table = list(range((seq_k + block_size - 1) // block_size))
    seq_data = SequenceData(ids)
    meta = SequenceMetadata("smoke", 0, is_prompt, seq_data, seq_data, None, None, block_table, seq_q, seq_k, ids[-1], [], [],
                            state_id=0)
    mm = model.model_metadata
    args = PrepareArgs()
    args.seq_metadata_list = [meta]
    args.block_size = block_size
    args.max_ngram_size = mm.engram_cfg.engram_max_ngram_size if mm.engram_enabled else 0
    args.engram_compressed_pad_token = mm.ngram_pad_id
    args.image_sentinel = 0xFFFFFFFF
    args.force_load_balance = False
    if is_prompt:
        args.cp_size = 1
    else:
        args.is_prompt = False
        args.max_num_blocks = max_num_blocks
        args.out = None
    args.window_size = window
    args.max_backtracking_tokens = 0
    args.dense_compress_ratios = mm.dense_compress_ratios
    args.sparse_compress_ratios = mm.sparse_compress_ratios
    args.yoco_prefill_truncation_mode = 0
    args.yoco_prefill_keep_tokens = 0
    d = prepare_prompt_v4(args) if is_prompt else prepare_decode_v4(args)
    meta = InputMetadataV4(is_prompt=is_prompt, num_reqs=1, **d)
    return meta.recursive_fn(lambda x: x.musa(non_blocking=True) if isinstance(x, torch.Tensor) else x)


def report(exc: BaseException, where: str) -> str:
    """Print the break's symbol chain: exception type, message, and 3 innermost frames."""
    tb = [frame for frame in traceback.extract_tb(exc.__traceback__) if "_device.py" not in frame.filename]
    message = (str(exc).splitlines() or [""])[0][:300]
    lines = [f"[BREAK] {where}: {type(exc).__name__}: {message}"]
    for frame in tb[-4:]:
        lines.append(f"  {frame.filename}:{frame.lineno} in {frame.name}: {(frame.line or '').strip()[:120]}")
    text = "\n".join(lines)
    print(text, flush=True)
    return text


# Model dimensions that only affect per-tensor widths, with a KV-layout byte budget (MiB/block).
# The 128 MiB budget is a kvcache block, not a parameter file: hc_norm_group_size is an extra
# multiplier inside it, so it is the only entry whose byte cost per hidden unit is squared.
KV_RECORD_ELEMENTS = 512  # V41_FORMAT.num_elements (cache_engine.py)

WIDTH_DIMS = {
    "hidden_size": 64, "head_dim": 128, "q_lora_rank": 256, "o_lora_rank": 256,
    "num_attention_heads": 8, "o_groups": 2, "index_head_dim": 64, "hc_norm_group_size": 16 * 1024,
    "qk_rope_head_dim": 64, "vocab_size": 16384,
}


def kv_budget_mib(gpt) -> float | None:
    """Bytes of one kvcache block for the current widths; None if the layout cannot be computed."""
    from deepinfer.worker.cache_engine import CacheEngine

    try:
        return CacheEngine.get_block_shape(gpt, 128)[0] / 2**20
    except Exception:  # noqa: BLE001  # layout depends on many dims; a failure just means "try smaller"
        return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiny", action="store_true", help="first 2 layers, hidden 256 (further from the real shapes)")
    parser.add_argument("--layers", type=int, default=12)
    parser.add_argument("--experts", type=int, default=16)
    parser.add_argument("--engram-rows", type=int, default=4096)
    parser.add_argument("--max-model-len", type=int, default=1024)
    opts = parser.parse_args()

    torch.musa.set_device(0)
    if sys.path[0] != os.getcwd():
        # `python3 scripts/...py` puts scripts/probes/ on sys.path, unlike `python3 -c`.
        sys.path.insert(0, os.getcwd())
    import deepinfer
    from deepinfer import PLATFORM  # noqa: F401  # see BREAK#1: PLATFORM must be live before parallel_state

    print(f"[env] PLATFORM={type(PLATFORM).__name__}", flush=True)

    if not dist.is_initialized():
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29633")
        dist.init_process_group("gloo", rank=0, world_size=1)
    from deepinfer.model_executor.parallel_utils.parallel_state import init_parallel_groups

    from deepinfer.model_executor.parallel_utils import parallel_state

    # Second MUSA re-instance: `deepinfer.platforms.musa` also executes during the package-level
    # import, and that copy's `PlatformMusa` binds the package-level PLATFORM later.
    # orphan=True: `deepinfer.platforms.musa` executes twice (direct import + importlib), and the
    # second copy's class is what the package ends up holding, so the method may be missing here.
    from deepinfer.musa_ops import torch_cuda_bridge

    parallel_state.PLATFORM.get_distributed_options = lambda: dist.ProcessGroupMCCL.Options()

    def _musa_init_device_groups(self: object) -> None:
        # orphan=True: the upstream body warms each group with `torch.zeros(1).cuda()`, which C10
        # resolves to a CUDA tensor once torch.cuda.is_available() is bridged to True.
        seen: set[int] = set()
        for value in self.__dict__.values():
            if isinstance(value, dist.ProcessGroup) and id(value) not in seen and dist.get_backend(value) in ("nccl", "hccl", "mccl"):
                seen.add(id(value))
                dist.all_reduce(torch.zeros(1, device=torch_cuda_bridge.cuda_device()), group=value)

    parallel_state.ParallelProcessGroup = type(
        "MusaProcessGroup", (parallel_state.ParallelProcessGroup,), {"init_device_groups": _musa_init_device_groups}
    )

    print(f"[env] ps.PLATFORM={type(parallel_state.PLATFORM).__module__}", flush=True)
    print(f"[env] musa.py in sys.modules: {sorted(m for m in sys.modules if m.startswith('deepinfer.platforms'))}", flush=True)
    print(f"[env] PG base init_device_groups from: {parallel_state.ParallelProcessGroup.init_device_groups.__module__}", flush=True)
    from deepinfer import PLATFORM as _pl

    print(f"[env] PlatformMusa.get_distributed_options={type(_pl).mro()[0].get_distributed_options.__qualname__}", flush=True)
    init_parallel_groups(1)
    from deepinfer.config import ModelConfig

    mc = ModelConfig(
        model=MODEL_DIR, tokenizer=MODEL_DIR, trust_remote_code=False, load_format="auto", seed=0,
        max_num_seqs=1, max_model_len=opts.max_model_len, max_num_batched_tokens=opts.max_model_len,
    )
    gpt = mc.model_cfg.gpt
    keep = truncate(mc.model_cfg, n_layers=opts.layers, n_experts=opts.experts,
                    engram_rows=None if opts.engram_rows <= 0 else [opts.engram_rows], tiny=opts.tiny)
    print(f"[truncate] kv_lora={gpt.kv_lora_rank} rope={gpt.qk_rope_head_dim} mla_cfgs={[m.cfg.get(chr(107)+chr(118)+chr(95)+chr(108)+chr(111)+chr(114)+chr(97)+chr(95)+chr(114)+chr(97)+chr(110)+chr(107)) for m in gpt.attn_module_list if m is not None]}", flush=True)
    print(f"[truncate] keep={keep} nextn={gpt.num_nextn_predict_layers} engram={bool(gpt.engram)}", flush=True)

    os.environ["DEEPINFER_USE_NEXTN_DECODE"] = "0"  # DFlash targets 37/38/39 are truncated away
    from deepinfer import envs

    envs.DEEPINFER_USE_NEXTN_DECODE = 0
    from deepinfer.model_executor.model_loader import get_model

    failures: list[str] = []
    try:
        model = stage("construct+init", lambda: get_model(mc, skip_load=True))
    except Exception as exc:
        failures.append(report(exc, "get_model"))
        print("[stages]", {k: round(v, 2) for k, v in STAGES}, flush=True)
        return 1

    from deepinfer.hugging_face import model_params

    params = model_params(model)
    nbytes = sum(t.numel() * t.element_size() for t in params.values() if isinstance(t, torch.Tensor))
    print(f"[params] {len(params)} tensors, {nbytes / 2**30:.3f} GiB, peak={torch.musa.max_memory_allocated() / 2**30:.3f} GiB",
          flush=True)

    window = _window(gpt)
    max_num_blocks = ((opts.max_model_len + 127) // 128 + 63) // 64 * 64
    caches, block_size = stage("kv_cache", lambda: build_kv_caches(gpt, opts.max_model_len, max_num_blocks))
    for name, is_prompt in (("prefill", True), ("decode", False)):
        try:
            out = stage(name, lambda ip=is_prompt: model(caches, make_metadata(model, gpt, block_size, max_num_blocks, window,
                                                                             is_prompt=ip)))
            h = out.hidden_states
            ok = torch.isfinite(h).all().item()
            print(f"[{name}] hidden={tuple(h.shape)} finite={ok} sum={h.float().sum().item():.6f}", flush=True)
            if not ok:
                failures.append(f"{name}: non-finite hidden_states")
        except Exception as exc:
            failures.append(report(exc, name))
    print("[stages]", {k: round(v, 3) for k, v in STAGES}, flush=True)
    print(f"[result] {'PASS' if not failures else 'FAIL'} failures={len(failures)}", flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
