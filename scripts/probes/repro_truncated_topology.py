"""Minimal repro: SharedLayerTopology rejects any 12-layer rebuild of the V4.1 truncation.

Truncation necessarily renumbers layers, but the three shared maps (index-topk / index-K / KV) are
validated against the *layer index* (`attn_module_list[layer_id].cfg`), not the kept original ids,
and each segment must be single-ratio (cross_layer.py:246-262). Segment boundaries land on layer
indices that carry a different ratio, so every rebuild tried fails at layer 6 -> 2.
"""

import deepinfer  # noqa: F401  (installs the MUSA shims)
from deepinfer.model_config_loader import load_model_config

cfg = load_model_config("/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017")
gpt = cfg.gpt
keep = [0, 1, 2, 4, 6, 8, 20, 21, 22, 24, 26, 28]
compress = [0, 1, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1]
gpt.num_hidden_layers = len(keep)
specs = []
shared_cfg = type(gpt.attn_module_list[2].cfg["layer_info_shared_cfg"])(gpt.attn_module_list[2].cfg["layer_info_shared_cfg"])
for layer_id, ratio in zip(keep, compress, strict=True):
    base = gpt.attn_module_list[2] if ratio == 2 else gpt.attn_module_list[20] if ratio == 1 else gpt.attn_module_list[0]
    spec = type(base)(cfg=type(base.cfg)(base.cfg))
    spec.cfg.layer_id = layer_id
    if ratio != 0:
        spec.cfg["layer_info_shared_cfg"] = shared_cfg
    specs.append(spec)
gpt.attn_module_list = specs + [None]

# One segment per ratio class, keyed by *layer index* (the only numbering cross_layer.py accepts).
index_map, kv_map = {0: 0, 1: 1}, {0: 0, 1: 1}
start = 2
for src in (2, 20):  # ratio-2 class at layer 2, ratio-1 class at layer 6
    if src >= start:
        for layer in range(src, gpt.num_hidden_layers):
            index_map[layer] = src
            kv_map[layer] = src
        start = gpt.num_hidden_layers + 1
shared = shared_cfg
shared["layer_index_module_map"] = index_map
shared["layer_index_k_map"] = index_map
shared["layer_kv_map"] = kv_map
shared["layer_candidate_source_map"] = {}  # original ids (e.g. 20) are out of range after truncation

from deepinfer.model_executor.models.v4_modules.cross_layer import build_shared_layer_topology

try:
    build_shared_layer_topology(gpt, gpt.num_hidden_layers)
    print("REPRO: topology accepted")
except AssertionError as exc:
    import traceback
    print("REPRO:", exc)
    traceback.print_exc(limit=4)
