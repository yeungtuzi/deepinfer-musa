"""R14-A1: report which sym buffer type MoE layers get, and whether MegaMoE decode fires."""
import os, sys
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(REPO, "examples"), os.path.join(REPO, "scripts"), REPO):
    if p not in sys.path: sys.path.insert(0, p)
from _config import setup_common_env
MODEL = os.environ.get("DEEPINFER_HF_MODEL_DIR", "/data/models/deepseek-ai/DeepSeek-V4.1-Flash-1017")
os.environ.setdefault("DEEPINFER_INDEX_ATTN_MEMORY_LIMIT", str(16 * 2**20))
os.environ.setdefault("DEEPINFER_ENFORCE_EAGER", "1")
os.environ.setdefault("DEEPINFER_USE_NEXTN_DECODE", "0")
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7"
os.environ["MUSA_VISIBLE_DEVICES"] = "0,1,2,3,4,5,6,7"
setup_common_env(model_name=MODEL, sampler_force_topk=4096, set_override_experts=True, enable_eplb=False)

from deepinfer.musa_ops.kernels import mp31_mega_moe_musa as mmm

# patch SymmBuffer.__new__ to record the type chosen per spec
orig_new = mmm.MusaMegaMoESymmBuffer.__new__ if hasattr(mmm.MusaMegaMoESymmBuffer, "__new__") else None
from deepinfer.musa_ops.shims import deep_gemm_shim as dgs
_OrigSymm = dgs.SymmBuffer

seen = {"counts": {}}

def _patched_fp8_fp4_mega_moe(out, gate_up_weights, down_weights, sym_buffer, **kw):
    t = type(sym_buffer).__name__
    seen["counts"][t] = seen["counts"].get(t, 0) + 1
    return dgs._Orig_fp8_fp4_mega_moe(out, gate_up_weights, down_weights, sym_buffer, **kw)

dgs._Orig_fp8_fp4_mega_moe = dgs.fp8_fp4_mega_moe
dgs.fp8_fp4_mega_moe = _patched_fp8_fp4_mega_moe

from deepinfer.entrypoints.llm import LLM
llm = LLM(model=MODEL, expert_parallel_size=8, max_num_batched_tokens=16384, max_num_seqs=32, gpu_memory_utilization=0.80)

from deepinfer.sampling_params import SamplingParams
llm.generate(["请用一句话介绍你自己"], sampling_params=SamplingParams(temperature=0.0, max_tokens=2, ignore_eos=True))
print("[SYM] fp8_fp4_mega_moe sym_buffer types:", seen["counts"], flush=True)
llm.close()
