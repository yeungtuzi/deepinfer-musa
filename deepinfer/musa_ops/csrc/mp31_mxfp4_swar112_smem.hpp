#pragma once

#include <cstdint>
#include <mute/tensor.hpp>
#include <mutlass/arch/barrier.hpp>

#include "mate/mega_moe/mega_moe_sym_buffer.hpp"
#include "mate/mega_moe/utils.hpp"

namespace deepinfer_mega_moe {

constexpr uint32_t kLutExpShift   = 6u;
constexpr uint32_t kLutMinCode    = 110u;
constexpr uint32_t kLutMaxCode    = 127u;
constexpr uint32_t kLutNumRows    = (kLutMaxCode - kLutMinCode + 1u) + 1u;  // 19 (row 0 = zeros for sf<=109)
constexpr uint32_t kLutNumEntries = kLutNumRows * 256u;                     // 4864 uint16_t = 9728 B

__device__ __forceinline__ uint32_t fp4_nib_to_e4m3_exp6(uint32_t nib, uint32_t sf_code) {
  const uint32_t mag = nib & 7u;
  if (mag == 0u || sf_code <= 109u) {
    return 0u;
  }
  uint32_t code = 0u;
  if (sf_code >= 115u) {
    const uint32_t base = (mag <= 1u) ? 0u : (mag << 2);
    const uint32_t mask = (mag == 1u) ? 0x7Cu : 0x78u;
    const uint32_t sh   = (sf_code == 115u) ? 0x04u : ((sf_code - 115u) << 3);
    code                = base + (mask & sh);
  } else if (sf_code == 114u) {
    static constexpr uint8_t kT114[8] = {0x00, 0x02, 0x04, 0x06, 0x08, 0x0C, 0x10, 0x14};
    code                              = kT114[mag];
  } else if (sf_code == 113u) {
    static constexpr uint8_t kT113[8] = {0x00, 0x01, 0x02, 0x03, 0x04, 0x06, 0x08, 0x0C};
    code                              = kT113[mag];
  } else if (sf_code == 112u) {
    static constexpr uint8_t kT112[8] = {0x00, 0x00, 0x01, 0x02, 0x02, 0x03, 0x04, 0x06};
    code                              = kT112[mag];
  } else if (sf_code == 111u) {
    static constexpr uint8_t kT111[8] = {0x00, 0x00, 0x00, 0x01, 0x01, 0x02, 0x02, 0x03};
    code                              = kT111[mag];
  } else {  // sf_code == 110u
    static constexpr uint8_t kT110[8] = {0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x01, 0x02};
    code                              = kT110[mag];
  }
  return (code == 0u) ? 0u : (code | ((nib & 8u) << 4));
}

// Populate 9.5 KB SMEM direct LUT (EXP_SHIFT = +6, sf_code in [0..127]) for branchless MXFP4->E4M3 unpacking.
__device__ __forceinline__ void init_swar112_lut_smem(uint16_t* lut_fp8, uint32_t tid, uint32_t nthreads) {
  for (uint32_t idx = tid; idx < kLutNumEntries; idx += nthreads) {
    const uint32_t row      = idx >> 8;
    const uint32_t byte_val = idx & 255u;
    if (row == 0u) {
      lut_fp8[idx] = 0u;
    } else {
      const uint32_t sf_code = 109u + row;
      const uint32_t lo      = fp4_nib_to_e4m3_exp6(byte_val & 15u, sf_code);
      const uint32_t hi      = fp4_nib_to_e4m3_exp6((byte_val >> 4) & 15u, sf_code);
      lut_fp8[idx]           = static_cast<uint16_t>(lo | (hi << 8));
    }
  }
}

__device__ __forceinline__ void swar112_unpack_16bytes_lut(const uint4&                 packed16,
                                                           uint32_t                     sf_code,
                                                           const uint16_t* __restrict__ lut_fp8,
                                                           uint4&                       out_lo,
                                                           uint4&                       out_hi) {
  const uint32_t                row_idx = (sf_code <= 109u) ? 0u : (sf_code <= 127u ? (sf_code - 109u) : 18u);
  const uint16_t* __restrict__  row     = lut_fp8 + (row_idx << 8);

  auto unpack_word = [&](uint32_t w, uint32_t& r0, uint32_t& r1) __attribute__((always_inline)) {
    r0 = static_cast<uint32_t>(row[w & 255u]) | (static_cast<uint32_t>(row[(w >> 8) & 255u]) << 16);
    r1 = static_cast<uint32_t>(row[(w >> 16) & 255u]) | (static_cast<uint32_t>(row[(w >> 24) & 255u]) << 16);
  };
  unpack_word(packed16.x, out_lo.x, out_lo.y);
  unpack_word(packed16.y, out_lo.z, out_lo.w);
  unpack_word(packed16.z, out_hi.x, out_hi.y);
  unpack_word(packed16.w, out_hi.z, out_hi.w);
}

// 512 producer threads (16 warps): each thread handles only 2 rows (b = 0, 1).
// Within each warp, 4 consecutive lanes (k_grp = 0..3) share the same int32 sf_pack ->
// lane with k_grp==0 issues one __ldg and broadcasts via __shfl_sync (4x fewer loads).
template <bool kStage1GateUpInterleave, uint32_t kInter>
__device__ __forceinline__ void mxfp4_prefetch_sf_codes_512(
    const int32_t* __restrict__ w_sf_i32,
    uint32_t                    producer_tid,  // 0..511
    uint32_t                    expert_idx,
    uint32_t                    n_block_idx,
    uint32_t                    kb,
    uint64_t                    sf_stride_e,
    uint64_t                    sf_stride_n,
    uint64_t                    sf_stride_k,
    uint32_t                    sf_codes[2]) {
  const uint32_t lane        = producer_tid & 31u;
  const uint32_t k_grp       = producer_tid & 3u;
  const uint32_t n_local_off = producer_tid >> 2;  // 0..127
  const uint64_t base_off    = static_cast<uint64_t>(expert_idx) * sf_stride_e + static_cast<uint64_t>(kb) * sf_stride_k;
  const uint32_t k_shift     = k_grp << 3;
  const uint32_t src_lane    = lane & ~3u;

#pragma unroll 2
  for (uint32_t b = 0; b < 2u; ++b) {
    const uint32_t r = (b << 7) + n_local_off;
    const uint32_t src_row =
        kStage1GateUpInterleave ? ((b * kInter) + n_block_idx * 128u + n_local_off) : (n_block_idx * 256u + r);
    int32_t sf_pack = 0;
    if (k_grp == 0u) {
      sf_pack = __ldg(w_sf_i32 + base_off + static_cast<uint64_t>(src_row) * sf_stride_n);
    }
    sf_pack     = __shfl_sync(0xffffffffu, sf_pack, src_lane);
    sf_codes[b] = (static_cast<uint32_t>(sf_pack) >> k_shift) & 0xFFu;
  }
}

// Read TME-staged 16 KB MXFP4 tile from SMEM, unpack via 9.5 KB SMEM LUT, and write
// directly into sB using Layout_SL256_SS256_SG16_Atom (Swizzle<4,4,4>) byte offsets.
template <bool kStage1GateUpInterleave, class SmemTensorB>
__device__ __forceinline__ void mxfp4_unpack_smem_staging_to_sB_512(
    const uint8_t* __restrict__  smem_w_stage,
    const uint32_t               sf_codes[2],
    const uint16_t* __restrict__ lut_fp8,
    SmemTensorB&                 sB_stage,
    uint32_t                     producer_tid) {
  const uint32_t k_grp       = producer_tid & 3u;   // 0..3
  const uint32_t k_base      = k_grp << 5;          // 0, 32, 64, 96
  const uint32_t n_local_off = producer_tid >> 2;   // 0..127
  uint8_t*       raw_sb      = reinterpret_cast<uint8_t*>(mute::raw_pointer_cast(sB_stage.data()));

#pragma unroll 2
  for (uint32_t b = 0; b < 2u; ++b) {
    const uint32_t r = (b << 7) + n_local_off;  // 0..255
    const uint32_t n_local =
        kStage1GateUpInterleave ? ((b << 6) | ((n_local_off & 64u) << 1) | (n_local_off & 63u)) : r;
    const uint4 packed16 = *reinterpret_cast<const uint4*>(smem_w_stage + r * 64u + k_grp * 16u);
    uint4       out_lo, out_hi;
    swar112_unpack_16bytes_lut(packed16, sf_codes[b], lut_fp8, out_lo, out_hi);
    const uint32_t lin                                      = n_local * 128u + k_base;
    const uint32_t swz                                      = ((lin >> 8) & 15u) << 4;
    *reinterpret_cast<uint4*>(raw_sb + (lin ^ swz))         = out_lo;
    *reinterpret_cast<uint4*>(raw_sb + ((lin + 16u) ^ swz)) = out_hi;
  }
}

template <uint32_t kNumRanks>
inline ::mega_moe::layout::SymBuffer<kNumRanks> make_sym_buffer_from_ptrs(const int64_t* ptrs, int rank_idx) {
  ::mega_moe::layout::SymBuffer<kNumRanks> result;
  result.base     = ptrs[rank_idx];
  result.rank_idx = static_cast<uint32_t>(rank_idx);
  for (uint32_t i = 0; i < ::mega_moe::layout::kNumMaxRanks; ++i) {
    result.offsets[i] = i < kNumRanks ? (ptrs[i] - result.base) : 0;
  }
  return result;
}

template <class PipelineAB, class PipelineABState>
__device__ __forceinline__ uint32_t producer_wait_empty_and_get_full_bar(const uint32_t        pipeline_barrier_base,
                                                                         const PipelineABState& state,
                                                                         const uint32_t        lane_idx) {
  constexpr uint32_t NumFullBarriers = PipelineAB::NumFullBarriers;
  constexpr uint32_t Stages          = PipelineAB::Stages;
  const uint32_t     barrier_pair    = state.barrier_index();
  uint32_t           acquire_pair    = barrier_pair + NumFullBarriers - Stages;
  if (acquire_pair >= NumFullBarriers) {
    acquire_pair -= NumFullBarriers;
  }
  const uint32_t bar_base         = pipeline_barrier_base + mutlass::arch::AsyncTransactionBarrier::ReservedAsyncBarrierCount;
  const uint32_t empty_barrier_id = bar_base + NumFullBarriers + acquire_pair;
  if (lane_idx == 0) {
    mutlass::arch::AsyncBarrier::wait(empty_barrier_id, state.phase());
  }
  __syncwarp();
  return bar_base + barrier_pair;
}

}  // namespace deepinfer_mega_moe
