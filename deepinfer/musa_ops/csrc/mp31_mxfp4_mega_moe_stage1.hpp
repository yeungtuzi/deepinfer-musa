#pragma once

// Native MP31 MXFP4 Decode Stage1 Mega-Kernel:
//   - Derived from Apache-2.0 MooreThreads/mate v0.2.8.post3 mp31_decode_stage1.hpp
//   - MTLink P2P IPC symmetric buffer dispatch (Dispatch squad: 128 threads)
//   - Producer squad (512 threads): TME-loads FP8 activations (sA) overlapped with
//     branchless 9.5 KB SMEM direct LUT (+6 exp shift) MXFP4->FP8 unpacking straight into
//     SMEM sB with on-the-fly 64-col Gate/Up interleaving (zero extra weight VRAM).
//   - Consumer squads (256 threads): MP31 FP8 SQMMA + exact DeepSeek SwiGLU clamp +
//     requantize l2_acts with pre-folded 2^-6 L2 weight scale offset into l2_acts_sf.

#include <mutlass/mutlass.h>
#include <mutlass/numeric_types.h>

#include <cmath>
#include <cstddef>
#include <mute/algorithm/clear.hpp>
#include <mute/arch/copy_mp31_tme.hpp>
#include <mute/arch/mma_mp31.hpp>
#include <mute/atom/copy_atom.hpp>
#include <mute/atom/copy_traits_mp31.hpp>
#include <mute/int_tuple.hpp>
#include <mute/tensor.hpp>
#include <mutlass/arch/barrier.hpp>
#include <mutlass/gemm/collective/collective_builder.hpp>

#include "mate/attention/fmha/pipeline_ws.hpp"
#include "mate/gemm/deep_gemm/scaling_accumulation.hpp"
#include "mate/mega_moe/mega_barrier.hpp"
#include "mate/mega_moe/mega_moe_layout.hpp"
#include "mate/mega_moe/mega_moe_sym_buffer.hpp"
#include "mate/mega_moe/mega_moe_unified_layout.hpp"
#include "mate/mega_moe/mp31_activation.hpp"
#include "mate/mega_moe/stage1_scheduler.hpp"
#include "mate/mega_moe/utils.hpp"
#include "mp31_mxfp4_swar112_smem.hpp"

namespace deepinfer_mega_moe {

template <uint32_t kNumMaxTokensPerRank,
          uint32_t kHidden,
          uint32_t kIntermediateHidden,
          uint32_t kNumExperts,
          uint32_t kNumTopk,
          uint32_t kNumExpertsPerWave,
          uint32_t BLOCK_M,
          uint32_t BLOCK_N,
          uint32_t BLOCK_K,
          uint32_t kNumMaxPoolTokens,
          uint32_t kNumPaddedSFPoolTokens,
          uint32_t kNumStages,
          uint32_t kNumDispatchThreads,
          uint32_t kNumComputeThreads,
          uint32_t kNumMPs,
          uint32_t kNumRanks,
          uint32_t L1_SHAPE_N         = kIntermediateHidden * 2,
          uint32_t L1_SHAPE_K         = kHidden,
          uint32_t kNumDispatchWarps  = kNumDispatchThreads / mutlass::NumThreadsPerWarp,
          uint32_t kNumThreads        = kNumDispatchThreads + kNumComputeThreads,
          uint32_t kNumTokensPerWarp  = mutlass::NumThreadsPerWarp / kNumTopk,
          uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks>
__global__ __launch_bounds__(kNumThreads, 1) void mp31_mxfp4_mega_moe_stage1_impl(
    const uint32_t                                num_tokens,
    const ::mega_moe::layout::SymBuffer<kNumRanks> sym_buffer,
    const int32_t* __restrict__                   l1_w_sf_i32,
    const float* __restrict__                     l1_acts_sf,
    mutlass::float_e4m3_t*                        l2_acts,
    float*                                        l2_acts_sf,
    const uint64_t                                sf_stride_e,
    const uint64_t                                sf_stride_n,
    const uint64_t                                sf_stride_k,
    const uint64_t                                l1_acts_sf_row_stride,
    const uint64_t                                l1_acts_sf_k_stride,
    const uint64_t                                l2_acts_sf_row_stride,
    const uint64_t                                l2_acts_sf_k_stride,
    const MUtensorDescriptor                      tensor_map_l1_acts,
    const MUtensorDescriptor                      tensor_map_l1_w,
    const float                                   activation_clamp,
    const float                                   l2_w_inv_scale) {
  using namespace ::mega_moe;
  using namespace ::mega_moe::stage1_sched;

  const uint32_t mp_idx     = blockIdx.x;
  const uint32_t thread_idx = threadIdx.x;
  const uint32_t warp_idx   = mutlass::canonical_warp_idx_sync();
  const uint32_t lane_idx   = mutlass::canonical_lane_idx();

  const auto buffer_layout = unified::BufferLayout(
      sym_buffer.get_base_ptr(), kNumRanks, kNumExperts, kNumMaxTokensPerRank, kNumTopk, kHidden, kIntermediateHidden);
  const auto workspace                 = buffer_layout.get_decode_workspace();
  const auto input_token_buffer        = buffer_layout.get_input_token_buffer();
  const auto input_sf_buffer           = buffer_layout.get_input_sf_buffer();
  const auto input_topk_idx_buffer     = buffer_layout.get_input_topk_idx_buffer();
  const auto input_topk_weights_buffer = buffer_layout.get_input_topk_weights_buffer();
  const auto l1_token_buffer           = buffer_layout.get_decode_l1_token_buffer();
  const auto l1_sf_buffer              = buffer_layout.get_decode_l1_sf_buffer();
  const auto l1_topk_weights_buffer    = buffer_layout.get_decode_l1_topk_weights_buffer();

  constexpr uint32_t kSharedMemoryAlignment = 4096;
  extern __shared__ __align__(kSharedMemoryAlignment) uint8_t smem_buffer[];

  static_assert(kNumDispatchThreads > 0, "MegaMoE fused kernel requires dispatch threads");
  constexpr uint32_t SMEM_EXPERT_COUNT_SIZE =
      math::constexpr_align<uint32_t>(kNumExperts * sizeof(uint32_t), kSharedMemoryAlignment);
  static_assert(kNumExperts * sizeof(uint32_t) + L1TileDesc::kNumWords * sizeof(uint32_t) <= SMEM_EXPERT_COUNT_SIZE,
                "Fused compute L1 tile descriptor must fit in expert-count shared-memory padding");

  constexpr uint32_t SMEM_TOKEN_PULL_SIZE =
      math::constexpr_align<uint32_t>(kHidden, kSharedMemoryAlignment) * kNumDispatchWarps;

  const auto smem_expert_count = reinterpret_cast<uint32_t*>(smem_buffer);
  auto       smem_l1_tile_desc = smem_expert_count + kNumExperts;
  auto       smem_token_pull_base =
      reinterpret_cast<uint8_t*>(math::advance_ptr(smem_expert_count, SMEM_EXPERT_COUNT_SIZE));
  auto smem_mate_compute_base = math::advance_ptr<uint8_t>(smem_token_pull_base, SMEM_TOKEN_PULL_SIZE);

  for (uint32_t i = thread_idx; i < kNumExperts; i += kNumThreads) {
    smem_expert_count[i] = 0u;
  }

  static_assert(BLOCK_M == 32, "Stage1 expects BLOCK_M=32");
  static_assert(BLOCK_N == 256, "Stage1 expects BLOCK_N=256");
  static_assert(BLOCK_K == 128, "Stage1 expects BLOCK_K=128");
  static_assert(kNumDispatchThreads == 128, "Stage1 expects one dispatch squad (128T)");
  static_assert(kNumComputeThreads == 768, "Stage1 expects six compute squads (768T: 512P + 256C)");
  static_assert(kNumStages == 3 || kNumStages == 4, "Stage1 expects 3 or 4 pipeline stages");
  static_assert(kIntermediateHidden % 128 == 0, "Intermediate hidden must be 128-aligned");

  using namespace mute;
  using ElementA                                = mutlass::float_e4m3_t;
  using ElementB                                = mutlass::float_e4m3_t;
  using ElementD                                = mutlass::bfloat16_t;
  using ElementAccumulator                      = float;
  using TileShape                               = Shape<Int<BLOCK_M>, Int<BLOCK_N>, Int<BLOCK_K>>;
  constexpr uint32_t kSwigluGran                = 64;
  constexpr uint32_t kSwigluPairColumns         = 2 * kSwigluGran;
  constexpr uint32_t kSwigluColumnGroupsPerTile = BLOCK_N / kSwigluPairColumns;
  constexpr uint32_t kOutputColumnsPerTile      = BLOCK_N / 2;
  constexpr int      AlignmentA                 = 32 / sizeof_bits_v<ElementA>;
  constexpr int      AlignmentB                 = 32 / sizeof_bits_v<ElementB>;

  using StrideA =
      decltype(make_stride(Int<L1_SHAPE_K>{}, _1{}, C<static_cast<uint64_t>(kNumMaxPoolTokens) * L1_SHAPE_K>{}));
  using StrideB       = decltype(make_stride(Int<L1_SHAPE_K>{}, _1{}, Int<L1_SHAPE_N * L1_SHAPE_K>{}));
  using CollectiveMma = typename mutlass::gemm::collective::CollectiveBuilder<mutlass::arch::Mp31,
                                                                              mutlass::arch::OpClassTensorOp,
                                                                              ElementA,
                                                                              StrideA,
                                                                              AlignmentA,
                                                                              ElementB,
                                                                              StrideB,
                                                                              AlignmentB,
                                                                              ElementAccumulator,
                                                                              TileShape,
                                                                              Shape<_1, _1, _1>,
                                                                              Int<kNumStages>,
                                                                              mutlass::gemm::KernelTme>::CollectiveOp;

  using TiledMma    = typename CollectiveMma::TiledMma;
  using SmemLayoutA = typename CollectiveMma::SmemLayoutA;
  using SmemLayoutB = typename CollectiveMma::SmemLayoutB;

  constexpr int NumThreadsPerWarp      = mutlass::NumThreadsPerWarp;
  constexpr int NumThreadsPerWarpSquad = mutlass::NumThreadsPerWarpSquad;
  constexpr int NumLoadWarpSquads      = 4;
  constexpr int NumMmaWarpSquads       = 2;
  constexpr int NumMmaThreads          = NumMmaWarpSquads * NumThreadsPerWarpSquad;
  constexpr int NumMmaWarps            = NumMmaThreads / NumThreadsPerWarp;
  constexpr int WarpsPerWarpSquad      = NumThreadsPerWarpSquad / NumThreadsPerWarp;  // 4
  constexpr int NumLoadWarps           = NumLoadWarpSquads * WarpsPerWarpSquad;       // 16
  constexpr int TotalWarpSquads        = NumLoadWarpSquads + NumMmaWarpSquads;

  using PipelineAB          = mutlass::Mp31PipelineTmeAsyncWarpSpecialized<kNumStages, 2>;
  using PipelineABParams    = typename PipelineAB::Params;
  using PipelineABState     = typename PipelineAB::PipelineState;
  using PipelineSeq         = mutlass::OrderedSequenceBarrier<1, NumMmaWarpSquads>;
  using PipelineSeqParams   = typename PipelineSeq::Params;
  using ConsumerSyncBarrier = mutlass::arch::AsyncBarrier;

  constexpr int TmeTransactionBytesA =
      mutlass::bits_to_bytes(size(take<0, 2>(SmemLayoutA{})) * sizeof_bits_v<ElementA>);
  // All 16 producer warps + all 8 consumer warps synchronize on ComputeTileDesc.
  constexpr uint32_t kComputeTileDescBarrierWarps = NumLoadWarps + NumMmaWarps;
  constexpr uint32_t kNumDispatchBarriers         = 2;

  struct MUTE_ALIGNAS(1) BarrierStorage {
    uint8_t PipelineAB[PipelineAB::NumBarriers];
    uint8_t PipelineSeq[PipelineSeq::NumBarriers];
    uint8_t ConsumerSync[1];
    uint8_t ComputeTileDesc[1];
    uint8_t TokenPull[kNumDispatchWarps];
    uint8_t Dispatch[kNumDispatchBarriers];
    uint8_t WPackedFull[2];
    uint8_t WPackedEmpty[2];
  };
  static_assert(sizeof(BarrierStorage) + ConsumerSyncBarrier::ReservedAsyncBarrierCount <=
                    ConsumerSyncBarrier::HardwareMaxNumAsyncTransactionBarriers,
                "Async barrier storage exceeds hardware barrier range");

  struct MateSharedStorage {
    mute::array_aligned<ElementA, cosize_v<SmemLayoutA>, 256>             smem_a;
    mute::array_aligned<ElementB, cosize_v<SmemLayoutB>, 256>             smem_b;
    mute::array_aligned<float, kSwigluColumnGroupsPerTile * BLOCK_M, 256> smem_output_amax;
    mute::array_aligned<uint8_t, 2 * 16384u, 256>                         smem_w_packed;
    mute::array_aligned<uint16_t, kLutNumEntries, 256>                    lut_swar;
  };
  static_assert(SMEM_EXPERT_COUNT_SIZE + SMEM_TOKEN_PULL_SIZE + sizeof(MateSharedStorage) <= 196608u,
                "Stage1 SMEM exceeds MP31 192 KB limit");

  auto& shared          = *reinterpret_cast<MateSharedStorage*>(smem_mate_compute_base);
  auto* barrier_storage = reinterpret_cast<BarrierStorage*>(0);
  mutlass::arch::allocate_async_barriers(sizeof(BarrierStorage) + ConsumerSyncBarrier::ReservedAsyncBarrierCount);

  // Producer: 16 warps arrive on FullBarrier (TME adds expect_tx(TmeTransactionBytesA) via warp 0).
  PipelineABParams pipe_params;
  pipe_params.transaction_bytes = 0;
  pipe_params.num_consumers     = NumMmaWarps;
  pipe_params.num_producers     = NumLoadWarps;
  PipelineAB pipeline(pipe_params, reinterpret_cast<uint64_t>(&barrier_storage->PipelineAB));

  const int  compute_thread_idx = int(threadIdx.x) - int(kNumDispatchThreads);
  const int  compute_warp_idx   = compute_thread_idx >= 0 ? compute_thread_idx / NumThreadsPerWarp : 0;
  const int  squad              = compute_thread_idx >= 0 ? compute_thread_idx / NumThreadsPerWarpSquad : 0;
  const bool is_producer_squad  = (threadIdx.x >= kNumDispatchThreads) && (squad < NumLoadWarpSquads);
  const bool is_consumer_squad =
      (threadIdx.x >= kNumDispatchThreads) && (squad >= NumLoadWarpSquads) && (squad < TotalWarpSquads);
  const bool is_tme_issue_warp = is_producer_squad && (compute_warp_idx == 0);

  Tensor sA = make_tensor(make_smem_ptr(shared.smem_a.data()), SmemLayoutA{});
  Tensor sB = make_tensor(make_smem_ptr(shared.smem_b.data()), SmemLayoutB{});

  PipelineABState pipe_write = mutlass::make_producer_start_state_warpspecialized<PipelineAB>();
  PipelineABState pipe_read;

  PipelineSeqParams seq_params{};
  seq_params.group_size = WarpsPerWarpSquad;
  seq_params.group_id   = is_consumer_squad ? squad - NumLoadWarpSquads : 0;
  PipelineSeq         pipeline_seq(seq_params,
                           static_cast<uint32_t>(reinterpret_cast<uint64_t>(&barrier_storage->PipelineSeq)));
  ConsumerSyncBarrier consumer_sync(static_cast<uint32_t>(reinterpret_cast<uint64_t>(&barrier_storage->ConsumerSync)));
  const uint32_t      compute_tile_desc_barrier_idx =
      static_cast<uint32_t>(reinterpret_cast<uint64_t>(&barrier_storage->ComputeTileDesc)) +
      ConsumerSyncBarrier::ReservedAsyncBarrierCount;
  const uint32_t token_pull_barrier_base_idx =
      static_cast<uint32_t>(reinterpret_cast<uint64_t>(&barrier_storage->TokenPull)) +
      ConsumerSyncBarrier::ReservedAsyncBarrierCount;
  const uint32_t dispatch_barrier_base_idx =
      static_cast<uint32_t>(reinterpret_cast<uint64_t>(&barrier_storage->Dispatch)) +
      ConsumerSyncBarrier::ReservedAsyncBarrierCount;
  const uint32_t w_full_base_idx =
      static_cast<uint32_t>(reinterpret_cast<uint64_t>(&barrier_storage->WPackedFull)) +
      ConsumerSyncBarrier::ReservedAsyncBarrierCount;
  const uint32_t w_empty_base_idx =
      static_cast<uint32_t>(reinterpret_cast<uint64_t>(&barrier_storage->WPackedEmpty)) +
      ConsumerSyncBarrier::ReservedAsyncBarrierCount;
  if (thread_idx == 0) {
    consumer_sync.init(NumMmaWarps, 0);
    ConsumerSyncBarrier::init(compute_tile_desc_barrier_idx, kComputeTileDescBarrierWarps, 0);
#pragma unroll
    for (uint32_t i = 0; i < kNumDispatchWarps; ++i) {
      ConsumerSyncBarrier::init(token_pull_barrier_base_idx + i, 1, 0);
    }
#pragma unroll
    for (uint32_t i = 0; i < kNumDispatchBarriers; ++i) {
      ConsumerSyncBarrier::init(dispatch_barrier_base_idx + i, kNumDispatchWarps, 0);
    }
#pragma unroll
    for (uint32_t s = 0; s < 2; ++s) {
      mutlass::arch::AsyncTransactionBarrier::init(w_full_base_idx + s, 1, 0);
      ConsumerSyncBarrier::init(w_empty_base_idx + s, NumLoadWarps, 0);
    }
  }

  // Publish shared-memory zeroing, LUT initialization, and async barriers.
  init_swar112_lut_smem(shared.lut_swar.data(), thread_idx, kNumThreads);
  __syncthreads();

  uint32_t dispatch_barrier_call_idx = 0;
  auto     dispatch_warp_barrier     = [&]() {
    const uint32_t barrier_idx = dispatch_barrier_base_idx + (dispatch_barrier_call_idx & 1u);
    const unsigned phase_id    = ConsumerSyncBarrier::arrive<true>(barrier_idx);
    ConsumerSyncBarrier::wait(barrier_idx, phase_id);
    ++dispatch_barrier_call_idx;
  };
  auto compute_thread_sync = [&]() {
    const unsigned phase_id = ConsumerSyncBarrier::arrive<true>(compute_tile_desc_barrier_idx);
    ConsumerSyncBarrier::wait(compute_tile_desc_barrier_idx, phase_id);
  };

  constexpr uint32_t kDispatchGridSyncIndex      = 0;
  constexpr uint32_t kBeforeDispatchPullBarrierTag = 1;

  using DispatchScheduler = stage1_sched::MegaMoEL1Scheduler<BLOCK_M,
                                                             BLOCK_N,
                                                             BLOCK_K,
                                                             L1_SHAPE_N,
                                                             L1_SHAPE_K,
                                                             kNumExpertsPerRank,
                                                             kNumExpertsPerWave,
                                                             kNumMPs,
                                                             kNumRanks>;

  if (warp_idx < kNumDispatchWarps) {
    constexpr uint32_t kNumActivateLanes = kNumTokensPerWarp * kNumTopk;
    const auto         read_topk_idx     = [&](const auto& process) {
#pragma unroll
      for (uint32_t i = (mp_idx * kNumDispatchWarps + warp_idx) * kNumTokensPerWarp; i < num_tokens;
           i += kNumMPs * kNumDispatchWarps * kNumTokensPerWarp) {
        int expert_idx = -1;
        if (i + (lane_idx / kNumTopk) < num_tokens and lane_idx < kNumActivateLanes) {
          expert_idx = static_cast<int>(__ldg(input_topk_idx_buffer.get_base_ptr<int64_t>() + i * kNumTopk + lane_idx));
          if (expert_idx >= 0) process(i * kNumTopk + lane_idx, expert_idx);
        }
        __syncwarp();
      }
    };

    read_topk_idx([&](const uint32_t&, const int& expert_idx) {
      atomic_add_shared_u32(smem_expert_count + expert_idx, 1);
    });

    dispatch_warp_barrier();

#pragma unroll
    for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads) {
      const uint64_t send_value = (1ull << 32) | static_cast<uint64_t>(smem_expert_count[i]);
      smem_expert_count[i]      = static_cast<uint32_t>(
          atomic_add_global_u64(reinterpret_cast<unsigned long long*>(workspace.get_expert_send_count_ptr(i)),
                                send_value));
    }

    dispatch_warp_barrier();

    read_topk_idx([&](const uint32_t& token_topk_idx, const int& expert_idx) {
      const auto dst_rank_idx = expert_idx / kNumExpertsPerRank;
      const auto dst_slot_idx = atomic_add_shared_u32(smem_expert_count + expert_idx, 1);
      const auto dst_ptr =
          workspace.get_src_token_topk_idx_ptr(expert_idx % kNumExpertsPerRank, sym_buffer.rank_idx, dst_slot_idx);
      *sym_buffer.map(dst_ptr, dst_rank_idx) = token_topk_idx;
    });

    grid_sync<kNumMPs, kDispatchGridSyncIndex>(workspace, mp_idx, thread_idx, [&]() { dispatch_warp_barrier(); });

    if (mp_idx == 0) {
#pragma unroll
      for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads) {
        const auto dst_rank_idx         = i / kNumExpertsPerRank;
        const auto dst_local_expert_idx = i % kNumExpertsPerRank;
        const auto expert_status        = ld_volatile_global(workspace.get_expert_send_count_ptr(i));
        st_relaxed_sys_global(
            sym_buffer.map(workspace.get_expert_recv_count_ptr(sym_buffer.rank_idx, dst_local_expert_idx),
                           dst_rank_idx),
            expert_status & 0xffffffffull);
        atomic_add_global_u64(reinterpret_cast<unsigned long long*>(sym_buffer.map(
                                  workspace.get_expert_recv_count_sum_ptr(dst_local_expert_idx), dst_rank_idx)),
                              static_cast<unsigned long long>(expert_status));
      }
    }

    dispatch_warp_barrier();

    mtlink_barrier<kNumRanks,
                   kNumMPs,
                   kNumDispatchThreads,
                   kDispatchGridSyncIndex,
                   kBeforeDispatchPullBarrierTag,
                   true>(
        workspace,
        sym_buffer,
        mp_idx,
        thread_idx,
        [&]() { dispatch_warp_barrier(); },
        false,
        true);

    DispatchScheduler scheduler(workspace);
    if (warp_idx == 0) {
      scheduler.fetch_expert_recv_count();
      scheduler.store_expert_recv_count_to_shared(smem_expert_count);
    }
    dispatch_warp_barrier();
    scheduler.load_expert_recv_count_from_shared(smem_expert_count);

    constexpr uint32_t kNumRanksPerLane   = math::constexpr_ceil_div(kNumRanks, uint32_t(mutlass::NumThreadsPerWarp));
    int                current_expert_idx = -1;
    uint32_t           stored_rank_count[kNumRanksPerLane] = {};
    uint32_t           expert_start_idx = 0, expert_end_idx = 0;
    uint32_t           expert_pool_block_offset = 0;
    constexpr uint32_t kNumGlobalWarps          = kNumMPs * kNumDispatchWarps;

    for (uint32_t token_idx = mp_idx * kNumDispatchWarps + warp_idx;; token_idx += kNumGlobalWarps) {
      int old_expert_idx = current_expert_idx;
      while (token_idx >= expert_end_idx) {
        if (++current_expert_idx >= int(kNumExpertsPerRank)) break;
        expert_pool_block_offset += math::ceil_div(expert_end_idx - expert_start_idx, BLOCK_M);
        expert_start_idx = expert_end_idx;
        expert_end_idx += scheduler.get_num_tokens(current_expert_idx);
      }

      if (current_expert_idx >= int(kNumExpertsPerRank)) break;

      if (old_expert_idx != current_expert_idx) {
        old_expert_idx = current_expert_idx;
#pragma unroll
        for (uint32_t i = 0; i < kNumRanksPerLane; ++i) {
          const uint32_t j = i * mutlass::NumThreadsPerWarp + lane_idx;
          stored_rank_count[i] = j < kNumRanks ? static_cast<uint32_t>(ld_volatile_global(
                                                     workspace.get_expert_recv_count_ptr(j, current_expert_idx)))
                                               : 0;
        }
      }

      uint32_t current_rank_in_expert_idx;
      uint32_t remaining[kNumRanksPerLane];
#pragma unroll
      for (uint32_t i = 0; i < kNumRanksPerLane; ++i) remaining[i] = stored_rank_count[i];
      uint32_t offset              = 0;
      uint32_t token_idx_in_expert = token_idx - expert_start_idx;
      uint32_t slot_idx            = token_idx_in_expert;
      uint32_t token_idx_in_rank;
      if constexpr (kNumRanksPerLane == 1) {
        while (true) {
          const uint32_t active_mask      = __ballot_sync(0xffffffffu, remaining[0] > 0);
          const uint32_t num_active_ranks = __popc(active_mask);
          const uint32_t length           = warp_reduce_min_u32(remaining[0] > 0 ? remaining[0] : 0xffffffffu);
          const uint32_t num_round_tokens = length * num_active_ranks;
          if (slot_idx < num_round_tokens) {
            const uint32_t slot_idx_in_round  = slot_idx % num_active_ranks;
            const uint32_t lane_lt_mask       = (1u << lane_idx) - 1u;
            const uint32_t rank_order         = __popc(active_mask & lane_lt_mask);
            const bool     is_selected_rank   = remaining[0] > 0 and rank_order == slot_idx_in_round;
            const uint32_t selected_rank_mask = __ballot_sync(0xffffffffu, is_selected_rank);
            current_rank_in_expert_idx        = static_cast<uint32_t>(__ffs(selected_rank_mask) - 1);
            token_idx_in_rank                 = offset + (slot_idx / num_active_ranks);
            break;
          }
          slot_idx -= num_round_tokens;
          offset += length;
          remaining[0] -= mute::min(remaining[0], length);
        }
      } else {
        while (true) {
          uint32_t num_actives_in_lane = 0;
          uint32_t min_in_lane         = 0xffffffffu;
#pragma unroll
          for (uint32_t i = 0; i < kNumRanksPerLane; ++i) {
            num_actives_in_lane += remaining[i] > 0;
            if (remaining[i] > 0) min_in_lane = mute::min(min_in_lane, remaining[i]);
          }
          const uint32_t num_active_ranks = warp_reduce_add_u32(num_actives_in_lane);
          const uint32_t length           = warp_reduce_min_u32(min_in_lane);
          const uint32_t num_round_tokens = length * num_active_ranks;
          if (slot_idx < num_round_tokens) {
            const uint32_t slot_idx_in_round = slot_idx % num_active_ranks;
            uint32_t       num_seen_ranks    = 0;
            current_rank_in_expert_idx       = 0;
#pragma unroll
            for (uint32_t i = 0; i < kNumRanksPerLane; ++i) {
              const uint32_t mask             = __ballot_sync(0xffffffffu, remaining[i] > 0);
              const uint32_t num_active_lanes = __popc(mask);
              if (slot_idx_in_round >= num_seen_ranks and slot_idx_in_round < num_seen_ranks + num_active_lanes)
                current_rank_in_expert_idx =
                    i * mutlass::NumThreadsPerWarp + __fns(mask, 0, slot_idx_in_round - num_seen_ranks + 1);
              num_seen_ranks += num_active_lanes;
            }
            token_idx_in_rank = offset + (slot_idx / num_active_ranks);
            break;
          }
          slot_idx -= num_round_tokens;
          offset += length;
#pragma unroll
          for (uint32_t i = 0; i < kNumRanksPerLane; ++i) remaining[i] -= mute::min(remaining[i], length);
        }
      }

      uint32_t src_token_topk_idx = 0;
      if (lane_idx == 0) {
        src_token_topk_idx = ld_volatile_global(
            workspace.get_src_token_topk_idx_ptr(current_expert_idx, current_rank_in_expert_idx, token_idx_in_rank));
      }
      src_token_topk_idx           = __shfl_sync(0xffffffffu, src_token_topk_idx, 0);
      const uint32_t src_token_idx = src_token_topk_idx / kNumTopk;
      const uint32_t src_topk_idx  = src_token_topk_idx % kNumTopk;

      const uint32_t     pool_token_idx = expert_pool_block_offset * BLOCK_M + token_idx_in_expert;
      constexpr uint32_t hidden_int4    = kHidden / sizeof(int4);
      const auto         src_data =
          sym_buffer.map(input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr(), current_rank_in_expert_idx);
      auto smem_token_pull =
          smem_token_pull_base + warp_idx * math::constexpr_align<uint32_t>(kHidden, kSharedMemoryAlignment);
      const uint32_t token_pull_barrier_idx = token_pull_barrier_base_idx + warp_idx;
      const auto     dst_token_data         = l1_token_buffer.get_data_buffer(pool_token_idx).get_base_ptr();
      uint32_t       token_pull_phase_id    = 0;
      if (lane_idx == 0) {
        mutlass::arch::AsyncTransactionBarrier::expect_transaction(token_pull_barrier_idx, kHidden);
        mute::MP31_BLK_COPY_G2S::copy(src_data, token_pull_barrier_idx, smem_token_pull, kHidden);
        token_pull_phase_id      = ConsumerSyncBarrier::arrive<true>(token_pull_barrier_idx);
        const float route_weight = *sym_buffer.map(
            input_topk_weights_buffer.get_base_ptr<float>() + src_token_topk_idx, current_rank_in_expert_idx);
        *l1_topk_weights_buffer.get_data_buffer(pool_token_idx).get_base_ptr<float>() = route_weight;
        *workspace.get_token_src_metadata_ptr(pool_token_idx) = {
            current_rank_in_expert_idx, src_token_idx, src_topk_idx};
      }

      constexpr uint32_t kNumSFUint32 = kHidden / 128;
      static_assert(kNumSFUint32 > 0 and kHidden % 128 == 0, "Invalid SF");
      const auto remote_sf_ptr = sym_buffer.map(input_sf_buffer.get_data_buffer(src_token_idx).get_base_ptr<float>(),
                                                current_rank_in_expert_idx);
      const auto local_sf_base = l1_sf_buffer.get_base_ptr<float>();
      for (int i = lane_idx; i < int(kNumSFUint32); i += mutlass::NumThreadsPerWarp)
        local_sf_base[pool_token_idx * kNumSFUint32 + i] = remote_sf_ptr[i];

      if (lane_idx == 0) {
        ConsumerSyncBarrier::wait(token_pull_barrier_idx, token_pull_phase_id);
      }
      __syncwarp();
      const auto src_shared_data = reinterpret_cast<int4*>(smem_token_pull);
      const auto dst_data        = reinterpret_cast<int4*>(dst_token_data);
      UNROLLED_WARP_COPY(8, lane_idx, hidden_int4, dst_data, src_shared_data);
      __syncwarp();

      if (lane_idx == 0) {
        __threadfence_system_noflush();
        atomic_add_global_u32(
            workspace.get_l1_arrival_count_ptr(expert_pool_block_offset + token_idx_in_expert / BLOCK_M), 1);
      }
    }
  }

  if (thread_idx >= kNumDispatchThreads) {
    constexpr uint32_t kNumKBlocks = L1_SHAPE_K / BLOCK_K;
    constexpr int      ScaleGranularityM = 1;
    constexpr int      ScaleGranularityN = kSwigluGran;
    constexpr int      ScaleMsPerTile    = BLOCK_M / ScaleGranularityM;
    constexpr int      ScaleNsPerTile    = BLOCK_N / ScaleGranularityN;
    static_assert(ScaleMsPerTile == 32, "Stage1 scale-A expects 32 rows");
    static_assert(ScaleNsPerTile == 4, "Stage1 scale-B expects 4x 64-col chunks");

    using TmeLoadA = mute::MP31_TME_LOAD_3D<mute::TME::SmemSwizzleGranularity::B16,
                                            mute::TME::SmemSwizzleStride::B256,
                                            mute::TME::SmemSwizzleLine::B256,
                                            mute::TME::CacheHint::CACHE_NORMAL,
                                            mute::TME::CacheHint::CACHE_NONE,
                                            mute::PrefetchSize::B128>;
    using TmeLoadW = mute::MP31_TME_LOAD_3D<mute::TME::SmemSwizzleGranularity::NONE,
                                            mute::TME::SmemSwizzleStride::B128,
                                            mute::TME::SmemSwizzleLine::B128,
                                            mute::TME::CacheHint::CACHE_NORMAL,
                                            mute::TME::CacheHint::CACHE_NONE,
                                            mute::PrefetchSize::B128>;

    if (is_producer_squad) {
      DispatchScheduler scheduler(workspace);
      if (is_tme_issue_warp) {
        scheduler.init_l1_dispatch_count_scheduler();
      }
      uint32_t w_load_stage  = 0u;
      uint32_t w_empty_phase = 1u;
      uint32_t w_use_stage   = 0u;
      uint32_t w_full_phase  = 0u;

      MUTLASS_PRAGMA_NO_UNROLL
      while (true) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
        __musa_loop_transparent_outermost();
#endif
        if (is_tme_issue_warp) {
          scheduler.schedule_next_arrived_l1_tile(static_cast<uint32_t>(compute_thread_idx), smem_l1_tile_desc);
        }
        compute_thread_sync();

        const L1TileDesc desc = L1TileDesc::load_from_smem(smem_l1_tile_desc);
        if (!desc.is_valid()) break;

        const uint32_t expert_idx  = desc.local_expert_idx;
        const uint32_t n_block_idx = desc.n_block_idx;
        const uint32_t m_base      = desc.pool_block_idx * BLOCK_M;
        const uint32_t p_tid       = static_cast<uint32_t>(compute_thread_idx);

        MUTLASS_PRAGMA_NO_UNROLL
        for (uint32_t step = 0; step <= kNumKBlocks; ++step) {
          if (step < kNumKBlocks && is_tme_issue_warp && lane_idx == 0) {
            ConsumerSyncBarrier::wait(w_empty_base_idx + w_load_stage, w_empty_phase);
            const uint32_t w_full_bar = w_full_base_idx + w_load_stage;
            uint8_t*       w_dst      = shared.smem_w_packed.data() + w_load_stage * 16384u;
            mutlass::arch::AsyncTransactionBarrier::expect_transaction(w_full_bar, 16384u);
#pragma unroll 1
            for (uint32_t part = 0; part < 2u; ++part) {
              TmeLoadW::copy(&tensor_map_l1_w,
                             w_full_bar,
                             w_dst + part * 8192u,
                             static_cast<int32_t>(step * 64u),
                             static_cast<int32_t>(part * kIntermediateHidden + n_block_idx * 128u),
                             static_cast<int32_t>(expert_idx),
                             64,
                             128,
                             1);
            }
            mutlass::arch::AsyncTransactionBarrier::arrive(w_full_bar);
            w_empty_phase ^= w_load_stage;
            w_load_stage  ^= 1u;
          }

          if (step > 0u) {
            const uint32_t kb          = step - 1u;
            const int      stage       = int(pipe_write.index());
            const uint32_t full_bar_id = producer_wait_empty_and_get_full_bar<PipelineAB>(
                static_cast<uint32_t>(reinterpret_cast<uint64_t>(&barrier_storage->PipelineAB)),
                pipe_write,
                lane_idx);

            if (is_tme_issue_warp && lane_idx == 0) {
              mutlass::arch::AsyncTransactionBarrier::expect_transaction(full_bar_id, TmeTransactionBytesA);
              auto tAsA = sA(_, _, stage);
              TmeLoadA::copy(&tensor_map_l1_acts,
                             full_bar_id,
                             raw_pointer_cast(tAsA.data()),
                             static_cast<int32_t>(kb * BLOCK_K),
                             static_cast<int32_t>(m_base),
                             0,
                             static_cast<int32_t>(BLOCK_K),
                             static_cast<int32_t>(BLOCK_M),
                             1);
            }

            uint32_t sf_codes[2];
            mxfp4_prefetch_sf_codes_512<true, kIntermediateHidden>(
                l1_w_sf_i32,
                p_tid,
                expert_idx,
                n_block_idx,
                kb,
                sf_stride_e,
                sf_stride_n,
                sf_stride_k,
                sf_codes);

            if (lane_idx == 0) {
              mutlass::arch::AsyncTransactionBarrier::wait(w_full_base_idx + w_use_stage, w_full_phase);
            }
            __syncwarp();

            auto tBsB = sB(_, _, stage);
            mxfp4_unpack_smem_staging_to_sB_512<true>(
                shared.smem_w_packed.data() + w_use_stage * 16384u,
                sf_codes,
                shared.lut_swar.data(),
                tBsB,
                p_tid);

            __syncwarp();
            if (lane_idx == 0) {
              ConsumerSyncBarrier::arrive(w_empty_base_idx + w_use_stage);
              mutlass::arch::AsyncTransactionBarrier::arrive(full_bar_id);
            }
            w_full_phase ^= w_use_stage;
            w_use_stage  ^= 1u;
            ++pipe_write;
          }
        }
      }
    } else if (is_consumer_squad) {
      MUTLASS_PRAGMA_NO_UNROLL
      while (true) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
        __musa_loop_transparent_outermost();
#endif
        compute_thread_sync();

        const L1TileDesc desc = L1TileDesc::load_from_smem(smem_l1_tile_desc);
        if (!desc.is_valid()) break;

        const uint32_t n_block_idx          = desc.n_block_idx;
        const uint32_t pool_block_idx       = desc.pool_block_idx;
        const uint32_t valid_m              = desc.valid_m;
        auto           consumer_thread_sync = [&]() {
          const unsigned phase_id = consumer_sync.arrive<true>();
          consumer_sync.wait(phase_id);
        };

        TiledMma tiled_mma;
        auto     thr_mma =
            tiled_mma.get_thread_slice(compute_thread_idx - int(NumLoadWarpSquads * NumThreadsPerWarpSquad));

        auto rAcc = partition_fragment_C(tiled_mma, take<0, 2>(TileShape{}));
        fill(rAcc, ElementAccumulator(0));

        Tensor tCsA = thr_mma.partition_A(sA);
        Tensor tCsB = thr_mma.partition_B(sB);
        Tensor tCrA = thr_mma.make_fragment_A(tCsA);
        Tensor tCrB = thr_mma.make_fragment_B(tCsB);

        Tensor mScaleA = make_tensor(make_gmem_ptr(l1_acts_sf),
                                     make_shape(Int<kNumPaddedSFPoolTokens>{}, Int<kNumKBlocks>{}),
                                     make_stride(l1_acts_sf_row_stride, l1_acts_sf_k_stride));
        Tensor gScaleA = local_tile(mScaleA, make_tile(Int<ScaleMsPerTile>{}), make_coord(pool_block_idx, _));

        using ScaleAViewAsCLayout =
            Layout<Shape<Shape<Int<ScaleGranularityM>, Int<ScaleMsPerTile>>, Int<BLOCK_N>>, Stride<Stride<_0, _1>, _0>>;
        using ScaleBViewAsCLayout =
            Layout<Shape<Int<BLOCK_M>, Shape<Int<ScaleGranularityN>, Int<ScaleNsPerTile>>>, Stride<_0, Stride<_0, _1>>>;

        Tensor tCgScaleA0 = thr_mma.partition_C(gScaleA(_, 0).compose(ScaleAViewAsCLayout{}));
        Tensor tCrScaleA  = make_tensor_like<float>(tCgScaleA0);

        // Weight scale (2^-9) is pre-folded into l1_acts_sf, so B scale is identically 1.0f.
        auto dummy_sb = make_tensor(make_gmem_ptr(l1_acts_sf),
                                    make_shape(Int<ScaleNsPerTile>{}),
                                    make_stride(_1{}));
        Tensor tCgScaleB0 = thr_mma.partition_C(dummy_sb.compose(ScaleBViewAsCLayout{}));
        Tensor tCrScaleB  = make_tensor_like<float>(tCgScaleB0);
        fill(tCrScaleB, 1.0f);

        using ElementBlockScale = float;
        using ScaleGmemCopyAtom = Copy_Atom<MP31_ROBUST_LOAD<ElementBlockScale>, ElementBlockScale>;
        auto scale_copy_a =
            ScaleGmemCopyAtom{}.with(make_robust_desc(l1_acts_sf, static_cast<size_t>(cosize(mScaleA.layout()))));

        using AccumTensor = decltype(rAcc);
        using DualBufferAccum =
            ::mate::deep_gemm::ScalingAccumulation<typename AccumTensor::engine_type, typename AccumTensor::layout_type>;

        auto cD   = make_identity_tensor(make_shape(Int<BLOCK_M>{}, Int<BLOCK_N>{}));
        auto tCcD = thr_mma.partition_C(cD);

        const uint32_t  mma_per_iter = uint32_t(size<2>(tCrA));
        DualBufferAccum accumulation(rAcc, mma_per_iter, mma_per_iter);
        tiled_mma.accumulate_ = MP31::SQMMA::ScaleOut::Zero;

        MUTLASS_PRAGMA_NO_UNROLL
        for (uint32_t kb = 0; kb < kNumKBlocks; ++kb) {
          if (accumulation.prepare_if_needed()) {
            tiled_mma.accumulate_ = MP31::SQMMA::ScaleOut::Zero;
          }

          Tensor tCgScaleA     = thr_mma.partition_C(gScaleA(_, kb).compose(ScaleAViewAsCLayout{}));
          auto   tCgScaleAFlat = mute::filter_zeros(tCgScaleA);
          auto   tCrScaleAFlat = mute::filter_zeros(tCrScaleA);
          copy(scale_copy_a, tCgScaleAFlat, tCrScaleAFlat);

          pipeline.consumer_wait(pipe_read);
          pipeline_seq.wait();
          const int stage = int(pipe_read.index());

          MUTE_UNROLL
          for (int mma_k = 0; mma_k < size<2>(tCrA); ++mma_k) {
            gemm(tiled_mma, tCrA(_, _, mma_k, stage), tCrB(_, _, mma_k, stage), accumulation());
            tiled_mma.accumulate_ = MP31::SQMMA::ScaleOut::One;
          }
          ::mate::warpsquad_commit_batch();
          pipeline_seq.arrive();

          ::mate::warpsquad_wait();
          pipeline.consumer_release(pipe_read);
          ++pipe_read;

          accumulation.scale_if_needed(tCrScaleA, tCrScaleB);
        }
        accumulation.scale_residue_if_needed(tCrScaleA, tCrScaleB);

        constexpr int kAccumPerThread      = 32;
        constexpr int kAccumColsPerRow     = 16;
        constexpr int kGateAccumColsPerRow = kAccumColsPerRow / 2;
        constexpr int kPairOffset          = kGateAccumColsPerRow;
        static_assert(kAccumPerThread == 32, "Expected 32 C registers per thread");

        const int      consumer_thread_idx = compute_thread_idx - int(NumLoadWarpSquads * NumThreadsPerWarpSquad);
        const uint32_t cons_lane_idx       = uint32_t(consumer_thread_idx) % uint32_t(NumThreadsPerWarp);
        const uint32_t lane_col            = uint32_t(consumer_thread_idx) & 7u;
        if (consumer_thread_idx < int(kSwigluColumnGroupsPerTile * BLOCK_M)) {
          shared.smem_output_amax[consumer_thread_idx] = 0.0f;
        }
        consumer_thread_sync();

        const bool has_clamp = (activation_clamp > 0.0f) && isfinite(activation_clamp);

        MUTE_UNROLL
        for (int row_group = 0; row_group < int(kSwigluColumnGroupsPerTile); ++row_group) {
          float          local_amax       = 0.0f;
          const int      first_gate_i     = row_group * kAccumColsPerRow;
          const auto     first_coord      = tCcD(first_gate_i);
          const uint32_t row_for_group    = uint32_t(get<0>(first_coord));
          const uint32_t swiglu_group_idx = uint32_t(get<1>(first_coord)) / kSwigluPairColumns;
          const bool     group_valid      = row_for_group < valid_m;
          if (group_valid) {
            MUTE_UNROLL
            for (int col_group = 0; col_group < kGateAccumColsPerRow; col_group += 4) {
              const int gate_i = row_group * kAccumColsPerRow + col_group;
              float     gate_values[4];
              float     up_values[4];
              MUTE_UNROLL
              for (int i = 0; i < 4; ++i) {
                gate_values[i] = static_cast<float>(ElementD(rAcc(gate_i + i)));
                up_values[i]   = static_cast<float>(ElementD(rAcc(gate_i + kPairOffset + i)));
              }
              if (has_clamp) {
                MUTE_UNROLL
                for (int i = 0; i < 4; ++i) {
                  gate_values[i] = fminf(gate_values[i], activation_clamp);
                  up_values[i]   = fminf(fmaxf(up_values[i], -activation_clamp), activation_clamp);
                }
              }
              float4 gate = make_float4(gate_values[0], gate_values[1], gate_values[2], gate_values[3]);
              float4 up   = make_float4(up_values[0], up_values[1], up_values[2], up_values[3]);
              gate        = mul(gate, mp31::activation_sigmoid_bst4(gate));
              gate.x      = static_cast<float>(ElementD(gate.x));
              gate.y      = static_cast<float>(ElementD(gate.y));
              gate.z      = static_cast<float>(ElementD(gate.z));
              gate.w      = static_cast<float>(ElementD(gate.w));
              const float4 output     = mul(up, gate);
              const float  outputs[4] = {
                  static_cast<float>(ElementD(output.x)),
                  static_cast<float>(ElementD(output.y)),
                  static_cast<float>(ElementD(output.z)),
                  static_cast<float>(ElementD(output.w)),
              };
              MUTE_UNROLL
              for (int i = 0; i < 4; ++i) {
                rAcc(gate_i + i) = outputs[i];
                local_amax       = fmaxf(local_amax, fabsf(outputs[i]));
              }
            }
          }

          const float reduced_amax = octet_reduce_max(local_amax, cons_lane_idx);
          if (group_valid && lane_col == 0) {
            shared.smem_output_amax[swiglu_group_idx * BLOCK_M + row_for_group] = reduced_amax;
          }
        }
        consumer_thread_sync();

        if (consumer_thread_idx < int(valid_m)) {
          const uint32_t row   = uint32_t(consumer_thread_idx);
          const float    amax  = fmaxf(fmaxf(shared.smem_output_amax[0 * BLOCK_M + row],
                                        shared.smem_output_amax[1 * BLOCK_M + row]),
                                  kSGLangSwiGLUFP8AmaxFloor);
          const float    scale = amax / kFinfoAmaxE4M3;
          shared.smem_output_amax[row] = scale;
          const uint64_t row_global    = uint64_t(pool_block_idx) * uint64_t(BLOCK_M) + row;
          // Fold Stage2's MXFP4 inverse scale (2^-6) into l2_acts_sf.
          l2_acts_sf[row_global * l2_acts_sf_row_stride + uint64_t(n_block_idx) * l2_acts_sf_k_stride] =
              scale * l2_w_inv_scale;
        }
        consumer_thread_sync();

        MUTE_UNROLL
        for (int row_group = 0; row_group < int(kSwigluColumnGroupsPerTile); ++row_group) {
          const int      first_gate_i = row_group * kAccumColsPerRow;
          const auto     first_coord  = tCcD(first_gate_i);
          const uint32_t row          = uint32_t(get<0>(first_coord));
          if (row >= valid_m) continue;

          const float    scale      = shared.smem_output_amax[row];
          const uint64_t row_global = uint64_t(pool_block_idx) * uint64_t(BLOCK_M) + row;
          MUTE_UNROLL
          for (int col_group = 0; col_group < kGateAccumColsPerRow; ++col_group) {
            const int      gate_i     = row_group * kAccumColsPerRow + col_group;
            const auto     coord      = tCcD(gate_i);
            const uint32_t col        = uint32_t(get<1>(coord));
            const float    y          = rAcc(gate_i);
            const uint32_t output_col =
                n_block_idx * kOutputColumnsPerTile + (col / kSwigluPairColumns) * kSwigluGran + (col % kSwigluGran);
            l2_acts[row_global * uint64_t(kIntermediateHidden) + output_col] =
                static_cast<mutlass::float_e4m3_t>(clamp_fp8_e4m3(y / scale));
          }
        }
      }
    }
  }
}

}  // namespace deepinfer_mega_moe
