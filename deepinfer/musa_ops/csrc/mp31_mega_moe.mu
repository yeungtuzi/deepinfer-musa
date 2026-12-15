#include <cstdint>
#include <cstring>
#include <musa.h>
#include <musa_fp16.h>
#include <musa_runtime.h>
#include <mutlass/mutlass.h>
#include <mutlass/numeric_types.h>

#include "mate/mega_moe/mega_moe_layout.hpp"
#include "mate/mega_moe/mega_moe_unified_layout.hpp"
#include "mate/mega_moe/utils.hpp"
#include "mp31_mxfp4_mega_moe_stage1.hpp"
#include "mp31_mxfp4_mega_moe_stage2.hpp"
#include "mp31_mxfp4_swar112_smem.hpp"

namespace {

constexpr uint32_t kStage1BlockM             = 32;
constexpr uint32_t kStage1BlockN             = 256;
constexpr uint32_t kStage1BlockK             = 128;
constexpr uint32_t kStage1NumStages          = 3;
constexpr uint32_t kStage1NumDispatchThreads = 128;
constexpr uint32_t kStage1NumComputeThreads  = 768;
constexpr uint32_t kStage1NumThreads         = kStage1NumDispatchThreads + kStage1NumComputeThreads;
constexpr uint32_t kStage2BlockM             = 32;
constexpr uint32_t kStage2BlockN             = 256;
constexpr uint32_t kStage2BlockK             = 128;
constexpr uint32_t kStage2NumThreads         = 896;
constexpr uint32_t kNumExpertsPerWave        = 1;

__device__ __forceinline__ float ue8m0_to_float(uint32_t code) {
  return __uint_as_float((code & 0xFFu) << 23);
}

__device__ __forceinline__ uint32_t f32x4_to_e4m3fn_u32(float a, float b, float c, float d) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
  float4 v{a, b, c, d};
  return __musa_cvt_float4_to_fp8x4(v, __MT_SATFINITE, __MT_E4M3);
#else
  auto cvt1 = [](float x) -> uint32_t {
    if (x > 448.0f) x = 448.0f;
    if (x < -448.0f) x = -448.0f;
    __half h = __float2half(x);
    return static_cast<uint32_t>(static_cast<mutlass::float_e4m3_t>(static_cast<float>(h)).storage);
  };
  return cvt1(a) | (cvt1(b) << 8) | (cvt1(c) << 16) | (cvt1(d) << 24);
#endif
}

__device__ __forceinline__ void fp8x4_to_f32x4(uint32_t u32, float& o0, float& o1, float& o2, float& o3) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
  uint32_t     lo16  = u32 & 0xFFFFu;
  uint32_t     hi16  = u32 >> 16;
  __half2_raw raw01 = __musa_cvt_fp8x2_to_halfraw2(lo16, __MT_E4M3);
  __half2_raw raw23 = __musa_cvt_fp8x2_to_halfraw2(hi16, __MT_E4M3);
  __half2     hh01  = *reinterpret_cast<const __half2*>(&raw01);
  __half2     hh23  = *reinterpret_cast<const __half2*>(&raw23);
  float2       f01   = __half22float2(hh01);
  float2       f23   = __half22float2(hh23);
  o0                 = f01.x;
  o1                 = f01.y;
  o2                 = f23.x;
  o3                 = f23.y;
#else
  const auto* p = reinterpret_cast<const mutlass::float_e4m3_t*>(&u32);
  o0            = static_cast<float>(p[0]);
  o1            = static_cast<float>(p[1]);
  o2            = static_cast<float>(p[2]);
  o3            = static_cast<float>(p[3]);
#endif
}

// Fused input preparation for MegaMoE decode (1 warp per 128-col block):
// - Reads FP8 activations x_gk32 [T, hidden] + packed UE8M0 x_sf_gk32 (gk=32)
// - Re-scales each 128-element chunk to float32 blk128 scale * w_inv_scale (2^-9), writing into sym_buffer.x & sym_buffer.x_sf
// - Copies topk_idx [T, topk] (i64) & topk_weights [T, topk] (f32) into sym_buffer
__global__ void mega_moe_prepare_inputs_kernel(
    const uint8_t* __restrict__ x_gk32,
    const int32_t* __restrict__ x_sf_gk32,
    int64_t                     sf_s0,
    int64_t                     sf_s1,
    int                         sf_is_i32,
    const int64_t* __restrict__ topk_idx_in,
    const float* __restrict__   topk_w_in,
    uint8_t* __restrict__       ipc_x_out,
    float* __restrict__         ipc_x_sf_out,
    int64_t* __restrict__       ipc_topk_idx_out,
    float* __restrict__         ipc_topk_w_out,
    int                         T,
    int                         hidden,
    int                         topk,
    int                         num_blk128,
    float                       w_inv_scale) {
  const int row = blockIdx.x;
  if (row >= T) return;

  // Copy topk_idx & topk_weights in warp 0
  if (threadIdx.x < topk) {
    const int idx            = row * topk + threadIdx.x;
    ipc_topk_idx_out[idx]    = topk_idx_in[idx];
    ipc_topk_w_out[idx]      = topk_w_in[idx];
  }

  const int warp_id = threadIdx.x >> 5;
  const int lane    = threadIdx.x & 31;
  const int nwarps  = blockDim.x >> 5;
  for (int blk = warp_id; blk < num_blk128; blk += nwarps) {
    uint32_t sf_packed;
    if (sf_is_i32) {
      sf_packed = static_cast<uint32_t>(x_sf_gk32[static_cast<int64_t>(row) * sf_s0 + static_cast<int64_t>(blk) * sf_s1]);
    } else {
      const uint8_t* u8 = reinterpret_cast<const uint8_t*>(x_sf_gk32);
      const int64_t  b0 = static_cast<int64_t>(row) * sf_s0 + static_cast<int64_t>(blk * 4) * sf_s1;
      sf_packed         = static_cast<uint32_t>(u8[b0])
                | (static_cast<uint32_t>(u8[b0 + sf_s1]) << 8)
                | (static_cast<uint32_t>(u8[b0 + 2 * sf_s1]) << 16)
                | (static_cast<uint32_t>(u8[b0 + 3 * sf_s1]) << 24);
    }

    const uint32_t c0   = sf_packed & 0xFFu;
    const uint32_t c1   = (sf_packed >> 8) & 0xFFu;
    const uint32_t c2   = (sf_packed >> 16) & 0xFFu;
    const uint32_t c3   = (sf_packed >> 24) & 0xFFu;
    uint32_t       cmax = c0 > c1 ? c0 : c1;
    if (c2 > cmax) cmax = c2;
    if (c3 > cmax) cmax = c3;

    const float smax = ue8m0_to_float(cmax);
    if (lane == 0) {
      ipc_x_sf_out[static_cast<int64_t>(row) * num_blk128 + blk] = smax * w_inv_scale;
    }

    const uint32_t q          = reinterpret_cast<const uint32_t*>(x_gk32 + static_cast<int64_t>(row) * hidden + blk * 128)[lane];
    const int      sub        = lane >> 3;  // 0..3 -> 32 elems per sub-block
    const uint32_t c_sub      = (sf_packed >> (sub * 8)) & 0xFFu;
    uint32_t       q_out      = q;
    if (c_sub != cmax) {
      const uint32_t diff  = cmax - c_sub;
      const float    ratio = (diff >= 127u) ? 0.0f : __uint_as_float((127u - diff) << 23);
      float       f0, f1, f2, f3;
      fp8x4_to_f32x4(q, f0, f1, f2, f3);
      q_out = f32x4_to_e4m3fn_u32(f0 * ratio, f1 * ratio, f2 * ratio, f3 * ratio);
    }
    reinterpret_cast<uint32_t*>(ipc_x_out + static_cast<int64_t>(row) * hidden + blk * 128)[lane] = q_out;
  }
}

template <uint32_t kNumRanks, uint32_t kNumExperts, uint32_t kNumTopk, uint32_t kHidden, uint32_t kInter, uint32_t kNumMPs>
int launch_mxfp4_mega_moe_decode_t(
    const int64_t*         sym_buffer_ptrs_host,
    int                    rank_idx,
    int                    num_tokens,
    const uint8_t*         l1_w_mxfp4,
    const int32_t*         l1_w_sf_i32,
    int64_t                l1_w_se,
    int64_t                l1_w_sn,
    int64_t                l1_sf_se,
    int64_t                l1_sf_sn,
    int64_t                l1_sf_sk,
    const uint8_t*         l2_w_mxfp4,
    const int32_t*         l2_w_sf_i32,
    int64_t                l2_w_se,
    int64_t                l2_w_sn,
    int64_t                l2_sf_se,
    int64_t                l2_sf_sn,
    int64_t                l2_sf_sk,
    void*                  y_bf16,
    float                  activation_clamp,
    musaStream_t           stream) {
  constexpr uint32_t kLayoutMaxTokensPerRank = ::mega_moe::prefill::kBlockM;           // 256 (required by unified::BufferLayout)
  constexpr uint32_t kDecodeMaxTokens        = ::mega_moe::unified::kDecodeMaxTokensPerRank;  // 128
  constexpr uint32_t kNumExpertsPerRank      = kNumExperts / kNumRanks;
  constexpr uint32_t kNumMaxRecvTokens       = kNumRanks * kDecodeMaxTokens;
  constexpr uint32_t kNumMaxExpertsPerTok    = kNumTopk < kNumExpertsPerRank ? kNumTopk : kNumExpertsPerRank;
  constexpr uint32_t kNumMaxPoolTokens       = ::mega_moe::math::constexpr_align(
      kNumMaxRecvTokens * kNumMaxExpertsPerTok + kNumExpertsPerRank * (kStage1BlockM - 1), kStage1BlockM);
  constexpr uint32_t kNumPaddedSFPoolTokens =
      (kNumMaxPoolTokens / kStage1BlockM) * ::mega_moe::math::constexpr_align(kStage1BlockM, 128u);

  const auto sym_buffer = ::deepinfer_mega_moe::make_sym_buffer_from_ptrs<kNumRanks>(sym_buffer_ptrs_host, rank_idx);
  const auto layout = ::mega_moe::unified::BufferLayout(
      reinterpret_cast<void*>(sym_buffer_ptrs_host[rank_idx]),
      kNumRanks,
      kNumExperts,
      kLayoutMaxTokensPerRank,
      kNumTopk,
      kHidden,
      kInter);

  auto* l1_acts    = layout.get_decode_l1_token_buffer().get_base_ptr<uint8_t>();
  auto* l1_acts_sf = layout.get_decode_l1_sf_buffer().get_base_ptr<float>();
  auto* l2_acts    = layout.get_decode_l2_token_buffer().get_base_ptr<mutlass::float_e4m3_t>();
  auto* l2_acts_sf = layout.get_decode_l2_sf_buffer().get_base_ptr<float>();

  constexpr uint32_t l1_acts_sf_row_stride = kHidden / 128;
  constexpr uint32_t l1_acts_sf_k_stride   = 1;
  constexpr uint32_t l2_acts_sf_row_stride = kInter / 128;
  constexpr uint32_t l2_acts_sf_k_stride   = 1;

  // Encode 3D TME descriptors for activations AND packed MXFP4 weight tiles.
  MUtensorDescriptor tme_l1_acts{};
  {
    const muuint64_t dims[3]    = {kHidden, kNumMaxPoolTokens, 1};
    const muuint64_t strides[2] = {kHidden, static_cast<muuint64_t>(kHidden) * kNumMaxPoolTokens};
    if (muTensorDescriptorEncode(&tme_l1_acts,
                                 MU_TENSOR_DESCRIPTOR_DATA_TYPE_UINT8,
                                 3,
                                 l1_acts,
                                 dims,
                                 strides,
                                 MU_TENSOR_DESCRIPTOR_INTERLEAVE_NONE,
                                 0) != MUSA_SUCCESS) {
      return -10;
    }
  }
  MUtensorDescriptor tme_l2_acts{};
  {
    const muuint64_t dims[3]    = {kInter, kNumMaxPoolTokens, 1};
    const muuint64_t strides[2] = {kInter, static_cast<muuint64_t>(kInter) * kNumMaxPoolTokens};
    if (muTensorDescriptorEncode(&tme_l2_acts,
                                 MU_TENSOR_DESCRIPTOR_DATA_TYPE_UINT8,
                                 3,
                                 l2_acts,
                                 dims,
                                 strides,
                                 MU_TENSOR_DESCRIPTOR_INTERLEAVE_NONE,
                                 0) != MUSA_SUCCESS) {
      return -11;
    }
  }
  MUtensorDescriptor tme_l1_w{};
  {
    const muuint64_t dims[3]    = {kHidden / 2, kInter * 2, kNumExpertsPerRank};
    const muuint64_t strides[2] = {static_cast<muuint64_t>(l1_w_sn), static_cast<muuint64_t>(l1_w_se)};
    if (muTensorDescriptorEncode(&tme_l1_w,
                                 MU_TENSOR_DESCRIPTOR_DATA_TYPE_UINT8,
                                 3,
                                 const_cast<uint8_t*>(l1_w_mxfp4),
                                 dims,
                                 strides,
                                 MU_TENSOR_DESCRIPTOR_INTERLEAVE_NONE,
                                 0) != MUSA_SUCCESS) {
      return -12;
    }
  }
  MUtensorDescriptor tme_l2_w{};
  {
    const muuint64_t dims[3]    = {kInter / 2, kHidden, kNumExpertsPerRank};
    const muuint64_t strides[2] = {static_cast<muuint64_t>(l2_w_sn), static_cast<muuint64_t>(l2_w_se)};
    if (muTensorDescriptorEncode(&tme_l2_w,
                                 MU_TENSOR_DESCRIPTOR_DATA_TYPE_UINT8,
                                 3,
                                 const_cast<uint8_t*>(l2_w_mxfp4),
                                 dims,
                                 strides,
                                 MU_TENSOR_DESCRIPTOR_INTERLEAVE_NONE,
                                 0) != MUSA_SUCCESS) {
      return -13;
    }
  }

  constexpr uint32_t kSmemAlign           = 4096;
  constexpr uint32_t kStage1SmemExpertCnt = ::mega_moe::math::constexpr_align<uint32_t>(kNumExperts * 4u, kSmemAlign);
  constexpr uint32_t kStage1SmemPull =
      ::mega_moe::math::constexpr_align<uint32_t>(kHidden, kSmemAlign) * (kStage1NumDispatchThreads / 32u);
  constexpr uint32_t kStage1SmemCompute =
      kStage1NumStages * kStage1BlockM * kStage1BlockK + kStage1NumStages * kStage1BlockN * kStage1BlockK + 256u +
      2u * 16384u + static_cast<uint32_t>(::deepinfer_mega_moe::kLutNumEntries * sizeof(uint16_t));
  constexpr uint32_t kStage1SmemBytes = kStage1SmemExpertCnt + kStage1SmemPull + kStage1SmemCompute + 2048u;
  static_assert(kStage1SmemBytes <= 196608u, "Stage1 dynamic SMEM exceeds 192 KB");
  constexpr uint32_t kStage2NumStages = 3u;
  constexpr uint32_t kStage2SmemBytes =
      kStage2NumStages * kStage2BlockM * kStage2BlockK + kStage2NumStages * kStage2BlockN * kStage2BlockK +
      kStage2BlockM * kStage2BlockN * 2u + 256u + 2u * 16384u +
      static_cast<uint32_t>(::deepinfer_mega_moe::kLutNumEntries * sizeof(uint16_t)) + 4096u;
  static_assert(kStage2SmemBytes <= 196608u, "Stage2 dynamic SMEM exceeds 192 KB");

  static bool stage1_attr_set = false;
  auto*       k1              = ::deepinfer_mega_moe::mp31_mxfp4_mega_moe_stage1_impl<kLayoutMaxTokensPerRank,
                                                                           kHidden,
                                                                           kInter,
                                                                           kNumExperts,
                                                                           kNumTopk,
                                                                           kNumExpertsPerWave,
                                                                           kStage1BlockM,
                                                                           kStage1BlockN,
                                                                           kStage1BlockK,
                                                                           kNumMaxPoolTokens,
                                                                           kNumPaddedSFPoolTokens,
                                                                           kStage1NumStages,
                                                                           kStage1NumDispatchThreads,
                                                                           kStage1NumComputeThreads,
                                                                           kNumMPs,
                                                                           kNumRanks>;
  if (!stage1_attr_set) {
    musaFuncSetAttribute(reinterpret_cast<const void*>(k1),
                         musaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kStage1SmemBytes));
    stage1_attr_set = true;
  }

  constexpr float l2_w_inv_scale = 1.0f / 64.0f;
  k1<<<kNumMPs, kStage1NumThreads, kStage1SmemBytes, stream>>>(
      static_cast<uint32_t>(num_tokens),
      sym_buffer,
      l1_w_sf_i32,
      l1_acts_sf,
      l2_acts,
      l2_acts_sf,
      static_cast<uint64_t>(l1_sf_se),
      static_cast<uint64_t>(l1_sf_sn),
      static_cast<uint64_t>(l1_sf_sk),
      l1_acts_sf_row_stride,
      l1_acts_sf_k_stride,
      l2_acts_sf_row_stride,
      l2_acts_sf_k_stride,
      tme_l1_acts,
      tme_l1_w,
      activation_clamp,
      l2_w_inv_scale);

  static bool stage2_attr_set = false;
  auto*       k2              = ::deepinfer_mega_moe::mp31_mxfp4_mega_moe_stage2_impl<kLayoutMaxTokensPerRank,
                                                                           kHidden,
                                                                           kInter,
                                                                           kNumExperts,
                                                                           kNumTopk,
                                                                           kNumExpertsPerWave,
                                                                           kStage2BlockM,
                                                                           kStage2BlockN,
                                                                           kStage2BlockK,
                                                                           kNumMaxPoolTokens,
                                                                           kNumPaddedSFPoolTokens,
                                                                           kNumMPs,
                                                                           kNumRanks,
                                                                           kStage2NumThreads>;
  if (!stage2_attr_set) {
    musaFuncSetAttribute(reinterpret_cast<const void*>(k2),
                         musaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(kStage2SmemBytes));
    stage2_attr_set = true;
  }

  k2<<<kNumMPs, kStage2NumThreads, kStage2SmemBytes, stream>>>(
      sym_buffer,
      l2_w_sf_i32,
      reinterpret_cast<mutlass::bfloat16_t*>(y_bf16),
      static_cast<uint32_t>(num_tokens),
      l2_acts_sf,
      static_cast<uint64_t>(l2_sf_se),
      static_cast<uint64_t>(l2_sf_sn),
      static_cast<uint64_t>(l2_sf_sk),
      l2_acts_sf_row_stride,
      l2_acts_sf_k_stride,
      tme_l2_acts,
      tme_l2_w);

  return musaGetLastError() == musaSuccess ? 0 : -20;
}

}  // namespace

extern "C" {

int mp31_mega_moe_alloc_buffer(int64_t num_bytes, int device_id, int64_t* out_ptr) {
  try {
    if (num_bytes <= 0 || out_ptr == nullptr) return -1;
    int prev_dev = 0;
    musaGetDevice(&prev_dev);
    if (device_id >= 0 && device_id != prev_dev) {
      if (musaSetDevice(device_id) != musaSuccess) return -2;
    }
    void*       ptr = nullptr;
    musaError_t err = musaMalloc(&ptr, static_cast<size_t>(num_bytes));
    if (err == musaSuccess) {
      err = musaMemset(ptr, 0, static_cast<size_t>(num_bytes));
    }
    if (device_id >= 0 && device_id != prev_dev) musaSetDevice(prev_dev);
    if (err != musaSuccess || ptr == nullptr) return -3;
    if ((reinterpret_cast<uintptr_t>(ptr) & 4095ull) != 0ull) {
      musaFree(ptr);
      return -4;  // BufferLayout::get_decode_workspace requires 4096B-aligned base
    }
    *out_ptr = reinterpret_cast<int64_t>(ptr);
    return 0;
  } catch (...) {
    return -999;
  }
}

int mp31_mega_moe_free_buffer(int64_t ptr, int device_id) {
  try {
    if (ptr == 0) return 0;
    int prev_dev = 0;
    musaGetDevice(&prev_dev);
    if (device_id >= 0 && device_id != prev_dev) musaSetDevice(device_id);
    musaError_t err = musaFree(reinterpret_cast<void*>(ptr));
    if (device_id >= 0 && device_id != prev_dev) musaSetDevice(prev_dev);
    return err == musaSuccess ? 0 : -1;
  } catch (...) {
    return -999;
  }
}

int mp31_mega_moe_get_layout(int      num_ranks,
                             int      num_experts,
                             int      num_max_tokens_per_rank,
                             int      num_topk,
                             int      hidden,
                             int      intermediate_hidden,
                             int64_t* out_num_bytes,
                             int64_t* out_offsets_10) {
  try {
    if (out_num_bytes == nullptr || out_offsets_10 == nullptr) return -1;
    constexpr uint64_t kSyntheticBase = 1ull << 20;
    auto*              synth_base     = reinterpret_cast<void*>(kSyntheticBase);
    const uint32_t     aligned_tokens =
        ::mega_moe::math::align(static_cast<uint32_t>(num_max_tokens_per_rank), ::mega_moe::prefill::kBlockM);
    const ::mega_moe::unified::BufferLayout layout(
        synth_base,
        static_cast<uint32_t>(num_ranks),
        static_cast<uint32_t>(num_experts),
        aligned_tokens,
        static_cast<uint32_t>(num_topk),
        static_cast<uint32_t>(hidden),
        static_cast<uint32_t>(intermediate_hidden),
        0u,
        0u);
    const auto in_x     = layout.get_input_token_buffer();
    const auto in_sf    = layout.get_input_sf_buffer();
    const auto in_idx   = layout.get_input_topk_idx_buffer();
    const auto in_w     = layout.get_input_topk_weights_buffer();
    const auto l1_x     = layout.get_decode_l1_token_buffer();
    const auto l1_sf    = layout.get_decode_l1_sf_buffer();
    const auto l1_w     = layout.get_decode_l1_topk_weights_buffer();
    const auto l2_x     = layout.get_decode_l2_token_buffer();
    const auto l2_sf    = layout.get_decode_l2_sf_buffer();
    const auto comb     = layout.get_decode_combine_token_buffer();
    const auto total_sz = ::mega_moe::math::align(
        reinterpret_cast<uint64_t>(comb.get_end_ptr()) - kSyntheticBase, static_cast<uint64_t>(4096));

    *out_num_bytes    = static_cast<int64_t>(total_sz);
    out_offsets_10[0] = static_cast<int64_t>(reinterpret_cast<uint64_t>(in_x.get_base_ptr()) - kSyntheticBase);
    out_offsets_10[1] = static_cast<int64_t>(reinterpret_cast<uint64_t>(in_sf.get_base_ptr()) - kSyntheticBase);
    out_offsets_10[2] = static_cast<int64_t>(reinterpret_cast<uint64_t>(in_idx.get_base_ptr()) - kSyntheticBase);
    out_offsets_10[3] = static_cast<int64_t>(reinterpret_cast<uint64_t>(in_w.get_base_ptr()) - kSyntheticBase);
    out_offsets_10[4] = static_cast<int64_t>(reinterpret_cast<uint64_t>(l1_x.get_base_ptr()) - kSyntheticBase);
    out_offsets_10[5] = static_cast<int64_t>(reinterpret_cast<uint64_t>(l1_sf.get_base_ptr()) - kSyntheticBase);
    out_offsets_10[6] = static_cast<int64_t>(reinterpret_cast<uint64_t>(l1_w.get_base_ptr()) - kSyntheticBase);
    out_offsets_10[7] = static_cast<int64_t>(reinterpret_cast<uint64_t>(l2_x.get_base_ptr()) - kSyntheticBase);
    out_offsets_10[8] = static_cast<int64_t>(reinterpret_cast<uint64_t>(l2_sf.get_base_ptr()) - kSyntheticBase);
    out_offsets_10[9] = static_cast<int64_t>(reinterpret_cast<uint64_t>(comb.get_base_ptr()) - kSyntheticBase);
    return 0;
  } catch (...) {
    return -999;
  }
}

int mp31_mega_moe_get_ipc_handle_size() {
  try {
    return static_cast<int>(sizeof(musaIpcMemHandle_t));
  } catch (...) {
    return -999;
  }
}

int mp31_mega_moe_get_ipc_handle(void* dev_ptr, uint8_t* handle_out) {
  try {
    musaIpcMemHandle_t handle{};
    if (musaIpcGetMemHandle(&handle, dev_ptr) != musaSuccess) return -1;
    std::memcpy(handle_out, &handle, sizeof(handle));
    return 0;
  } catch (...) {
    return -999;
  }
}

int mp31_mega_moe_open_ipc_handles(const uint8_t* handles,
                                   int            handle_size,
                                   void*          local_ptr,
                                   int            rank_idx,
                                   int            num_ranks,
                                   int64_t*       ptrs_out) {
  try {
    if (handle_size < static_cast<int>(sizeof(musaIpcMemHandle_t))) return -1;
    for (int i = 0; i < num_ranks; ++i) {
      if (i == rank_idx) {
        ptrs_out[i] = reinterpret_cast<int64_t>(local_ptr);
        continue;
      }
      musaIpcMemHandle_t handle{};
      std::memcpy(&handle, handles + i * handle_size, sizeof(handle));
      void* mapped = nullptr;
      if (musaIpcOpenMemHandle(&mapped, handle, musaIpcMemLazyEnablePeerAccess) != musaSuccess) return -2;
      ptrs_out[i] = reinterpret_cast<int64_t>(mapped);
    }
    return 0;
  } catch (...) {
    return -999;
  }
}

int mp31_mega_moe_close_ipc_handles(const int64_t* ptrs, int rank_idx, int num_ranks) {
  try {
    int rc = 0;
    for (int i = 0; i < num_ranks; ++i) {
      if (i == rank_idx || ptrs[i] == 0) continue;
      if (musaIpcCloseMemHandle(reinterpret_cast<void*>(ptrs[i])) != musaSuccess) rc = -1;
    }
    return rc;
  } catch (...) {
    return -999;
  }
}

int mp31_mega_moe_prepare_inputs(const uint8_t* x_gk32,
                                 const int32_t* x_sf_gk32,
                                 int64_t        sf_s0,
                                 int64_t        sf_s1,
                                 int            sf_is_i32,
                                 const int64_t* topk_idx_in,
                                 const float*   topk_w_in,
                                 uint8_t*       ipc_x_out,
                                 float*         ipc_x_sf_out,
                                 int64_t*       ipc_topk_idx_out,
                                 float*         ipc_topk_w_out,
                                 int            T,
                                 int            hidden,
                                 int            topk,
                                 float          w_inv_scale,
                                 void*          stream_ptr) {
  try {
    if (T <= 0) return 0;
    if ((hidden & 127) != 0) return -1;
    const int num_blk128 = hidden >> 7;
    const int threads    = 256;
    auto      stream     = reinterpret_cast<musaStream_t>(stream_ptr);
    mega_moe_prepare_inputs_kernel<<<T, threads, 0, stream>>>(
        x_gk32,
        x_sf_gk32,
        sf_s0,
        sf_s1,
        sf_is_i32,
        topk_idx_in,
        topk_w_in,
        ipc_x_out,
        ipc_x_sf_out,
        ipc_topk_idx_out,
        ipc_topk_w_out,
        T,
        hidden,
        topk,
        num_blk128,
        w_inv_scale);
    return musaGetLastError() == musaSuccess ? 0 : -2;
  } catch (...) {
    return -999;
  }
}

int mp31_mxfp4_mega_moe_run_decode(int            num_ranks,
                                   int            num_experts,
                                   int            num_topk,
                                   int            hidden,
                                   int            inter,
                                   const int64_t* sym_buffer_ptrs_host,
                                   int            rank_idx,
                                   int            num_tokens,
                                   const uint8_t* l1_w_mxfp4,
                                   const int32_t* l1_w_sf_i32,
                                   int64_t        l1_w_se,
                                   int64_t        l1_w_sn,
                                   int64_t        l1_sf_se,
                                   int64_t        l1_sf_sn,
                                   int64_t        l1_sf_sk,
                                   const uint8_t* l2_w_mxfp4,
                                   const int32_t* l2_w_sf_i32,
                                   int64_t        l2_w_se,
                                   int64_t        l2_w_sn,
                                   int64_t        l2_sf_se,
                                   int64_t        l2_sf_sn,
                                   int64_t        l2_sf_sk,
                                   void*          y_bf16,
                                   float          activation_clamp,
                                   void*          stream_ptr) {
  try {
    auto stream = reinterpret_cast<musaStream_t>(stream_ptr);
    if (num_ranks == 8 && num_experts == 384 && num_topk == 6 && hidden == 5120 && inter == 2304) {
      return launch_mxfp4_mega_moe_decode_t<8u, 384u, 6u, 5120u, 2304u, 60u>(
          sym_buffer_ptrs_host,
          rank_idx,
          num_tokens,
          l1_w_mxfp4,
          l1_w_sf_i32,
          l1_w_se,
          l1_w_sn,
          l1_sf_se,
          l1_sf_sn,
          l1_sf_sk,
          l2_w_mxfp4,
          l2_w_sf_i32,
          l2_w_se,
          l2_w_sn,
          l2_sf_se,
          l2_sf_sn,
          l2_sf_sk,
          y_bf16,
          activation_clamp,
          stream);
    }
    if (num_ranks == 8 && num_experts == 416 && num_topk == 6 && hidden == 5120 && inter == 2304) {
      return launch_mxfp4_mega_moe_decode_t<8u, 416u, 6u, 5120u, 2304u, 60u>(
          sym_buffer_ptrs_host,
          rank_idx,
          num_tokens,
          l1_w_mxfp4,
          l1_w_sf_i32,
          l1_w_se,
          l1_w_sn,
          l1_sf_se,
          l1_sf_sn,
          l1_sf_sk,
          l2_w_mxfp4,
          l2_w_sf_i32,
          l2_w_se,
          l2_w_sn,
          l2_sf_se,
          l2_sf_sn,
          l2_sf_sk,
          y_bf16,
          activation_clamp,
          stream);
    }
    if (num_ranks == 8 && num_experts == 128 && num_topk == 3 && hidden == 5120 && inter == 2304) {
      return launch_mxfp4_mega_moe_decode_t<8u, 128u, 3u, 5120u, 2304u, 60u>(
          sym_buffer_ptrs_host,
          rank_idx,
          num_tokens,
          l1_w_mxfp4,
          l1_w_sf_i32,
          l1_w_se,
          l1_w_sn,
          l1_sf_se,
          l1_sf_sn,
          l1_sf_sk,
          l2_w_mxfp4,
          l2_w_sf_i32,
          l2_w_se,
          l2_w_sn,
          l2_sf_se,
          l2_sf_sn,
          l2_sf_sk,
          y_bf16,
          activation_clamp,
          stream);
    }
    if (num_ranks == 8 && num_experts == 160 && num_topk == 3 && hidden == 5120 && inter == 2304) {
      return launch_mxfp4_mega_moe_decode_t<8u, 160u, 3u, 5120u, 2304u, 60u>(
          sym_buffer_ptrs_host,
          rank_idx,
          num_tokens,
          l1_w_mxfp4,
          l1_w_sf_i32,
          l1_w_se,
          l1_w_sn,
          l1_sf_se,
          l1_sf_sn,
          l1_sf_sk,
          l2_w_mxfp4,
          l2_w_sf_i32,
          l2_w_se,
          l2_w_sn,
          l2_sf_se,
          l2_sf_sn,
          l2_sf_sk,
          y_bf16,
          activation_clamp,
          stream);
    }
    if (num_ranks == 1 && num_experts == 48 && num_topk == 6 && hidden == 5120 && inter == 2304) {
      return launch_mxfp4_mega_moe_decode_t<1u, 48u, 6u, 5120u, 2304u, 60u>(
          sym_buffer_ptrs_host,
          rank_idx,
          num_tokens,
          l1_w_mxfp4,
          l1_w_sf_i32,
          l1_w_se,
          l1_w_sn,
          l1_sf_se,
          l1_sf_sn,
          l1_sf_sk,
          l2_w_mxfp4,
          l2_w_sf_i32,
          l2_w_se,
          l2_w_sn,
          l2_sf_se,
          l2_sf_sn,
          l2_sf_sk,
          y_bf16,
          activation_clamp,
          stream);
    }
    return -99;
  } catch (...) {
    return -999;
  }
}

}  // extern "C"
