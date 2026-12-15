// Native MP31 (MTT S5000) kernels for DeepInfer:
//   1. mp31_dequant_fp4_bf16      : fast coalesced FP4 (E2M1 + UE8M0) -> BF16
//   2. mp31_dequant_fp8_bf16      : fast coalesced FP8 (E4M3FN + UE8M0) -> BF16
//   3. mp31_m_grouped_mxfp4_gemv  : GPU-binary-search psum grouped MXFP4 GEMV (zero host sync)
//   4. mp31_fp8_block_gemv        : block-scaled FP8 GEMV without BF16 weight materialization

#include <musa_runtime.h>
#include <musa_bf16.h>
#include <musa_fp16.h>
#include <musa_fp8.h>
#include <stdint.h>
#include <math.h>

namespace {

__device__ __forceinline__ float fp4_val_init(uint32_t nib) {
    uint32_t m = nib & 7u;
    uint32_t mag = (m == 0u) ? 0u : ((m == 1u) ? 0x3f000000u : ((m + 252u) << 22));
    return __uint_as_float(mag | ((nib & 8u) << 28));
}

__device__ __forceinline__ void init_fp4_lut256(float2* lut, int tid, int block_size) {
    for (int i = tid; i < 256; i += block_size) {
        lut[i] = make_float2(fp4_val_init(i & 0xFu), fp4_val_init((i >> 4) & 0xFu));
    }
}

__device__ __forceinline__ float e4m3fn_u8_to_f32(uint8_t u) {
    const uint32_t s = (static_cast<uint32_t>(u) & 0x80u) << 24;
    const uint32_t body = static_cast<uint32_t>(u) & 0x7Fu;
    if (body == 0u) return __uint_as_float(s);
    if (body == 0x7Fu) return __uint_as_float(0x7FC00000u);
    const uint32_t exp = body >> 3;
    const uint32_t mant = body & 0x7u;
    if (exp == 0u) {
        const float mag = static_cast<float>(mant) * __uint_as_float(0x3b000000u);  // 2^-9
        return s ? -mag : mag;
    }
    return __uint_as_float(s | ((exp + 120u) << 23) | (mant << 20));
}

__device__ __forceinline__ void init_e4m3_lut256(float* lut, int tid, int block_size) {
    for (int i = tid; i < 256; i += block_size) {
        lut[i] = e4m3fn_u8_to_f32(static_cast<uint8_t>(i));
    }
}

__device__ __forceinline__ float e8m0_to_f32(uint8_t s) {
    return __uint_as_float(static_cast<uint32_t>(s) << 23);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    __mt_bfloat16 bf = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&bf);
}

__device__ __forceinline__ uint32_t pack_bf16_pair(float a, float b) {
    uint32_t lo = static_cast<uint32_t>(f32_to_bf16_bits(a));
    uint32_t hi = static_cast<uint32_t>(f32_to_bf16_bits(b));
    return lo | (hi << 16);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float dot8_lut_bf16(
    uint32_t word,
    const float2* __restrict__ lut,
    const uint4 x_u4
) {
    float2 w0 = lut[(word      ) & 0xFFu];
    float2 w1 = lut[(word >>  8) & 0xFFu];
    float2 w2 = lut[(word >> 16) & 0xFFu];
    float2 w3 = lut[(word >> 24) & 0xFFu];
    float x0 = __uint_as_float((x_u4.x & 0xFFFFu) << 16);
    float x1 = __uint_as_float( x_u4.x & 0xFFFF0000u);
    float x2 = __uint_as_float((x_u4.y & 0xFFFFu) << 16);
    float x3 = __uint_as_float( x_u4.y & 0xFFFF0000u);
    float x4 = __uint_as_float((x_u4.z & 0xFFFFu) << 16);
    float x5 = __uint_as_float( x_u4.z & 0xFFFF0000u);
    float x6 = __uint_as_float((x_u4.w & 0xFFFFu) << 16);
    float x7 = __uint_as_float( x_u4.w & 0xFFFF0000u);
    float acc = w0.x * x0;
    acc = fmaf(w0.y, x1, acc);
    acc = fmaf(w1.x, x2, acc);
    acc = fmaf(w1.y, x3, acc);
    acc = fmaf(w2.x, x4, acc);
    acc = fmaf(w2.y, x5, acc);
    acc = fmaf(w3.x, x6, acc);
    acc = fmaf(w3.y, x7, acc);
    return acc;
}

__device__ __forceinline__ float dot8_fp8_bf16(
    uint32_t w_lo,
    uint32_t w_hi,
    const float* __restrict__ lut,
    const uint4 x_u4
) {
    float x0 = __uint_as_float((x_u4.x & 0xFFFFu) << 16);
    float x1 = __uint_as_float( x_u4.x & 0xFFFF0000u);
    float x2 = __uint_as_float((x_u4.y & 0xFFFFu) << 16);
    float x3 = __uint_as_float( x_u4.y & 0xFFFF0000u);
    float x4 = __uint_as_float((x_u4.z & 0xFFFFu) << 16);
    float x5 = __uint_as_float( x_u4.z & 0xFFFF0000u);
    float x6 = __uint_as_float((x_u4.w & 0xFFFFu) << 16);
    float x7 = __uint_as_float( x_u4.w & 0xFFFF0000u);
    float acc = lut[(w_lo      ) & 0xFFu] * x0;
    acc = fmaf(lut[(w_lo >>  8) & 0xFFu], x1, acc);
    acc = fmaf(lut[(w_lo >> 16) & 0xFFu], x2, acc);
    acc = fmaf(lut[(w_lo >> 24) & 0xFFu], x3, acc);
    acc = fmaf(lut[(w_hi      ) & 0xFFu], x4, acc);
    acc = fmaf(lut[(w_hi >>  8) & 0xFFu], x5, acc);
    acc = fmaf(lut[(w_hi >> 16) & 0xFFu], x6, acc);
    acc = fmaf(lut[(w_hi >> 24) & 0xFFu], x7, acc);
    return acc;
}

__global__ void dequant_fp4_bf16_kernel(
    const uint8_t* __restrict__ q_u8,
    const uint8_t* __restrict__ sf_u8,
    uint16_t* __restrict__ out_bf16,
    int R,
    int num_blks_c,
    int64_t q_stride_r,
    int64_t sf_stride_r,
    int64_t sf_stride_c,
    int sf_is_i32,
    int64_t out_stride_r,
    int gr
) {
    __shared__ float2 lut[256];
    init_fp4_lut256(lut, threadIdx.x, blockDim.x);
    __syncthreads();

    const int64_t total_blks = static_cast<int64_t>(R) * num_blks_c;
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t blk = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         blk < total_blks;
         blk += step) {
        const int r = static_cast<int>(blk / num_blks_c);
        const int bc = static_cast<int>(blk % num_blks_c);
        const uint8_t sf_code = sf_is_i32
            ? static_cast<uint8_t>((static_cast<uint32_t>(
                reinterpret_cast<const int32_t*>(sf_u8)[static_cast<int64_t>(r / gr) * sf_stride_r + static_cast<int64_t>(bc >> 2) * sf_stride_c]
              ) >> ((bc & 3) * 8)) & 0xFFu)
            : sf_u8[static_cast<int64_t>(r / gr) * sf_stride_r + static_cast<int64_t>(bc) * sf_stride_c];
        const float sc = e8m0_to_f32(sf_code);

        const uint4 qv = *reinterpret_cast<const uint4*>(
            q_u8 + static_cast<int64_t>(r) * q_stride_r + static_cast<int64_t>(bc) * 16);
        uint4* out_ptr = reinterpret_cast<uint4*>(
            out_bf16 + static_cast<int64_t>(r) * out_stride_r + static_cast<int64_t>(bc) * 32);

        const uint32_t words[4] = {qv.x, qv.y, qv.z, qv.w};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t word = words[w];
            float2 p0 = lut[(word      ) & 0xFFu];
            float2 p1 = lut[(word >>  8) & 0xFFu];
            float2 p2 = lut[(word >> 16) & 0xFFu];
            float2 p3 = lut[(word >> 24) & 0xFFu];
            uint4 ov;
            ov.x = pack_bf16_pair(p0.x * sc, p0.y * sc);
            ov.y = pack_bf16_pair(p1.x * sc, p1.y * sc);
            ov.z = pack_bf16_pair(p2.x * sc, p2.y * sc);
            ov.w = pack_bf16_pair(p3.x * sc, p3.y * sc);
            out_ptr[w] = ov;
        }
    }
}

__global__ void dequant_fp8_bf16_kernel(
    const uint8_t* __restrict__ q_u8,
    const uint8_t* __restrict__ sf_u8,
    uint16_t* __restrict__ out_bf16,
    int R,
    int num_chunks_c,
    int64_t q_stride_r,
    int64_t sf_stride_r,
    int64_t sf_stride_c,
    int sf_is_i32,
    int64_t out_stride_r,
    int gr,
    int gc_shift_chunks
) {
    __shared__ float lut[256];
    init_e4m3_lut256(lut, threadIdx.x, blockDim.x);
    __syncthreads();

    const int64_t total_chunks = static_cast<int64_t>(R) * num_chunks_c;
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t chk = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         chk < total_chunks;
         chk += step) {
        const int r = static_cast<int>(chk / num_chunks_c);
        const int ch = static_cast<int>(chk % num_chunks_c);
        const int sf_col = ch >> gc_shift_chunks;
        const uint8_t sf_code = sf_is_i32
            ? static_cast<uint8_t>((static_cast<uint32_t>(
                reinterpret_cast<const int32_t*>(sf_u8)[static_cast<int64_t>(r / gr) * sf_stride_r + static_cast<int64_t>(sf_col >> 2) * sf_stride_c]
              ) >> ((sf_col & 3) * 8)) & 0xFFu)
            : sf_u8[static_cast<int64_t>(r / gr) * sf_stride_r + static_cast<int64_t>(sf_col) * sf_stride_c];
        const float sc = e8m0_to_f32(sf_code);

        const uint4 qv = *reinterpret_cast<const uint4*>(
            q_u8 + static_cast<int64_t>(r) * q_stride_r + static_cast<int64_t>(ch) * 16);
        uint4* out_ptr = reinterpret_cast<uint4*>(
            out_bf16 + static_cast<int64_t>(r) * out_stride_r + static_cast<int64_t>(ch) * 16);

        const uint32_t w0 = qv.x;
        const uint32_t w1 = qv.y;
        uint4 ov0;
        ov0.x = pack_bf16_pair(lut[(w0      ) & 0xFFu] * sc, lut[(w0 >>  8) & 0xFFu] * sc);
        ov0.y = pack_bf16_pair(lut[(w0 >> 16) & 0xFFu] * sc, lut[(w0 >> 24) & 0xFFu] * sc);
        ov0.z = pack_bf16_pair(lut[(w1      ) & 0xFFu] * sc, lut[(w1 >>  8) & 0xFFu] * sc);
        ov0.w = pack_bf16_pair(lut[(w1 >> 16) & 0xFFu] * sc, lut[(w1 >> 24) & 0xFFu] * sc);
        out_ptr[0] = ov0;

        const uint32_t w2 = qv.z;
        const uint32_t w3 = qv.w;
        uint4 ov1;
        ov1.x = pack_bf16_pair(lut[(w2      ) & 0xFFu] * sc, lut[(w2 >>  8) & 0xFFu] * sc);
        ov1.y = pack_bf16_pair(lut[(w2 >> 16) & 0xFFu] * sc, lut[(w2 >> 24) & 0xFFu] * sc);
        ov1.z = pack_bf16_pair(lut[(w3      ) & 0xFFu] * sc, lut[(w3 >>  8) & 0xFFu] * sc);
        ov1.w = pack_bf16_pair(lut[(w3 >> 16) & 0xFFu] * sc, lut[(w3 >> 24) & 0xFFu] * sc);
        out_ptr[1] = ov1;
    }
}

__device__ __forceinline__ void cvt_fp8x8_to_f32(uint32_t w_lo, uint32_t w_hi, float out[8]) {
    uint16_t w16[4];
    w16[0] = static_cast<uint16_t>(w_lo & 0xFFFFu);
    w16[1] = static_cast<uint16_t>(w_lo >> 16);
    w16[2] = static_cast<uint16_t>(w_hi & 0xFFFFu);
    w16[3] = static_cast<uint16_t>(w_hi >> 16);
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        __half2_raw h2 = __musa_cvt_fp8x2_to_halfraw2(w16[c], __MT_E4M3);
        __half_raw hx, hy;
        hx.x = h2.x;
        hy.x = h2.y;
        out[c * 2 + 0] = __half2float(*reinterpret_cast<const half*>(&hx));
        out[c * 2 + 1] = __half2float(*reinterpret_cast<const half*>(&hy));
    }
}

__device__ __forceinline__ float dot8_fp4_word_bf16(
    float2 p0, float2 p1, float2 p2, float2 p3, const uint4 x_u4, float acc
) {
    acc = fmaf(p0.x, __uint_as_float((x_u4.x & 0xFFFFu) << 16), acc);
    acc = fmaf(p0.y, __uint_as_float( x_u4.x & 0xFFFF0000u), acc);
    acc = fmaf(p1.x, __uint_as_float((x_u4.y & 0xFFFFu) << 16), acc);
    acc = fmaf(p1.y, __uint_as_float( x_u4.y & 0xFFFF0000u), acc);
    acc = fmaf(p2.x, __uint_as_float((x_u4.z & 0xFFFFu) << 16), acc);
    acc = fmaf(p2.y, __uint_as_float( x_u4.z & 0xFFFF0000u), acc);
    acc = fmaf(p3.x, __uint_as_float((x_u4.w & 0xFFFFu) << 16), acc);
    acc = fmaf(p3.y, __uint_as_float( x_u4.w & 0xFFFF0000u), acc);
    return acc;
}

__device__ __forceinline__ float dot8_fp4_word_fp8_hw(
    float2 p0, float2 p1, float2 p2, float2 p3, const uint2 a_u2, float acc
) {
    float av[8];
    cvt_fp8x8_to_f32(a_u2.x, a_u2.y, av);
    acc = fmaf(p0.x, av[0], acc);
    acc = fmaf(p0.y, av[1], acc);
    acc = fmaf(p1.x, av[2], acc);
    acc = fmaf(p1.y, av[3], acc);
    acc = fmaf(p2.x, av[4], acc);
    acc = fmaf(p2.y, av[5], acc);
    acc = fmaf(p3.x, av[6], acc);
    acc = fmaf(p3.y, av[7], acc);
    return acc;
}

__device__ __forceinline__ int bsearch_expert(const int32_t* __restrict__ psum, int E, int m) {
    int lo = 0, hi = E;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (__ldg(psum + mid) <= m) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

template <int TM, int A_IS_FP8>
__global__ void m_grouped_mxfp4_lean_kernel(
    const void* __restrict__ a_ptr,
    const uint8_t* __restrict__ asf_u8,
    const uint8_t* __restrict__ bq_u8,
    const uint8_t* __restrict__ bsf_u8,
    const int32_t* __restrict__ psum_i32,
    uint16_t* __restrict__ d_bf16,
    int M,
    int N,
    int K,
    int E,
    int64_t a_stride_m,
    int64_t asf_stride_m,
    int64_t asf_stride_k,
    int asf_is_i32,
    int64_t bq_stride_e,
    int64_t bq_stride_n,
    int64_t bsf_stride_e,
    int64_t bsf_stride_n,
    int64_t bsf_stride_k,
    int bsf_is_i32,
    int64_t d_stride_m
) {
    int total_m = __ldg(psum_i32 + E - 1);
    if (total_m > M) total_m = M;
    const int m_base = static_cast<int>(blockIdx.y) * TM;
    if (m_base >= total_m) return;

    __shared__ float2 lut_fp4[256];
    init_fp4_lut256(lut_fp4, threadIdx.x, 128);
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = static_cast<int>(blockIdx.x) * 4 + warp_id;
    if (n >= N) return;

    const int n_blk = K >> 5;
    const int64_t a_u4_step = a_stride_m >> 3;

    for (int m0 = m_base; m0 < total_m; m0 += static_cast<int>(gridDim.y) * TM) {
        const int rem = total_m - m0;
        if constexpr (!A_IS_FP8 && TM > 1) {
            const int m_last = (rem >= TM) ? (m0 + TM - 1) : (total_m - 1);
            const int e0 = bsearch_expert(psum_i32, E, m0);
            const int e1 = bsearch_expert(psum_i32, E, m_last);
            if (e0 >= E) return;
            if (e0 == e1 && rem >= TM) {
                const uint4* bq_u4_row = reinterpret_cast<const uint4*>(
                    bq_u8 + static_cast<int64_t>(e0) * bq_stride_e + static_cast<int64_t>(n) * bq_stride_n);
                const uint8_t* bsf_u8_row = bsf_u8 + static_cast<int64_t>(e0) * bsf_stride_e + static_cast<int64_t>(n) * bsf_stride_n;
                const int32_t* bsf_i32_row = reinterpret_cast<const int32_t*>(bsf_u8)
                    + static_cast<int64_t>(e0) * bsf_stride_e + static_cast<int64_t>(n) * bsf_stride_n;
                const uint4* a_u4_base = reinterpret_cast<const uint4*>(
                    reinterpret_cast<const uint16_t*>(a_ptr) + static_cast<int64_t>(m0) * a_stride_m);

                float acc[TM];
                #pragma unroll
                for (int tm = 0; tm < TM; ++tm) acc[tm] = 0.0f;

                for (int b = lane; b < n_blk; b += 32) {
                    const uint4 pq = __ldg(bq_u4_row + b);
                    const uint8_t sf_code = bsf_is_i32
                        ? static_cast<uint8_t>((static_cast<uint32_t>(__ldg(bsf_i32_row + static_cast<int64_t>(b >> 2) * bsf_stride_k)) >> ((b & 3) * 8)) & 0xFFu)
                        : __ldg(bsf_u8_row + static_cast<int64_t>(b) * bsf_stride_k);
                    const float sc = e8m0_to_f32(sf_code);

                    const uint32_t words[4] = {pq.x, pq.y, pq.z, pq.w};
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const uint32_t word = words[c];
                        float2 p0 = lut_fp4[(word      ) & 0xFFu]; p0.x *= sc; p0.y *= sc;
                        float2 p1 = lut_fp4[(word >>  8) & 0xFFu]; p1.x *= sc; p1.y *= sc;
                        float2 p2 = lut_fp4[(word >> 16) & 0xFFu]; p2.x *= sc; p2.y *= sc;
                        float2 p3 = lut_fp4[(word >> 24) & 0xFFu]; p3.x *= sc; p3.y *= sc;
                        #pragma unroll
                        for (int tm = 0; tm < TM; ++tm) {
                            acc[tm] = dot8_fp4_word_bf16(
                                p0, p1, p2, p3,
                                __ldg(a_u4_base + static_cast<int64_t>(tm) * a_u4_step + b * 4 + c),
                                acc[tm]);
                        }
                    }
                }
                #pragma unroll
                for (int tm = 0; tm < TM; ++tm) {
                    const float v = warp_reduce_sum(acc[tm]);
                    if (lane == 0) {
                        d_bf16[static_cast<int64_t>(m0 + tm) * d_stride_m + n] = f32_to_bf16_bits(v);
                    }
                }
                continue;
            }
        }

        const int lim = (rem < TM) ? rem : TM;
        for (int tm = 0; tm < lim; ++tm) {
            const int m = m0 + tm;
            const int e = bsearch_expert(psum_i32, E, m);
            if (e >= E) break;
            const uint4* bq_u4_row = reinterpret_cast<const uint4*>(
                bq_u8 + static_cast<int64_t>(e) * bq_stride_e + static_cast<int64_t>(n) * bq_stride_n);
            const uint8_t* bsf_u8_row = bsf_u8 + static_cast<int64_t>(e) * bsf_stride_e + static_cast<int64_t>(n) * bsf_stride_n;
            const int32_t* bsf_i32_row = reinterpret_cast<const int32_t*>(bsf_u8)
                + static_cast<int64_t>(e) * bsf_stride_e + static_cast<int64_t>(n) * bsf_stride_n;

            float acc = 0.0f;
            if constexpr (A_IS_FP8) {
                const uint2* a_u2_row = reinterpret_cast<const uint2*>(
                    reinterpret_cast<const uint8_t*>(a_ptr) + static_cast<int64_t>(m) * a_stride_m);
                const uint8_t* asf_u8_row = asf_u8 + static_cast<int64_t>(m) * asf_stride_m;
                const int32_t* asf_i32_row = reinterpret_cast<const int32_t*>(asf_u8) + static_cast<int64_t>(m) * asf_stride_m;
                for (int b = lane; b < n_blk; b += 32) {
                    const uint4 pq = __ldg(bq_u4_row + b);
                    float d = dot8_fp4_word_fp8_hw(lut_fp4[pq.x&255], lut_fp4[(pq.x>>8)&255], lut_fp4[(pq.x>>16)&255], lut_fp4[(pq.x>>24)&255], __ldg(a_u2_row + b * 4 + 0), 0.0f);
                    d = dot8_fp4_word_fp8_hw(lut_fp4[pq.y&255], lut_fp4[(pq.y>>8)&255], lut_fp4[(pq.y>>16)&255], lut_fp4[(pq.y>>24)&255], __ldg(a_u2_row + b * 4 + 1), d);
                    d = dot8_fp4_word_fp8_hw(lut_fp4[pq.z&255], lut_fp4[(pq.z>>8)&255], lut_fp4[(pq.z>>16)&255], lut_fp4[(pq.z>>24)&255], __ldg(a_u2_row + b * 4 + 2), d);
                    d = dot8_fp4_word_fp8_hw(lut_fp4[pq.w&255], lut_fp4[(pq.w>>8)&255], lut_fp4[(pq.w>>16)&255], lut_fp4[(pq.w>>24)&255], __ldg(a_u2_row + b * 4 + 3), d);
                    const uint8_t a_sf_code = asf_is_i32
                        ? static_cast<uint8_t>((static_cast<uint32_t>(__ldg(asf_i32_row + static_cast<int64_t>(b >> 2) * asf_stride_k)) >> ((b & 3) * 8)) & 0xFFu)
                        : __ldg(asf_u8_row + static_cast<int64_t>(b) * asf_stride_k);
                    const uint8_t b_sf_code = bsf_is_i32
                        ? static_cast<uint8_t>((static_cast<uint32_t>(__ldg(bsf_i32_row + static_cast<int64_t>(b >> 2) * bsf_stride_k)) >> ((b & 3) * 8)) & 0xFFu)
                        : __ldg(bsf_u8_row + static_cast<int64_t>(b) * bsf_stride_k);
                    acc = fmaf(d, e8m0_to_f32(a_sf_code) * e8m0_to_f32(b_sf_code), acc);
                }
            } else {
                const uint4* a_u4_row = reinterpret_cast<const uint4*>(
                    reinterpret_cast<const uint16_t*>(a_ptr) + static_cast<int64_t>(m) * a_stride_m);
                for (int b = lane; b < n_blk; b += 32) {
                    const uint4 pq = __ldg(bq_u4_row + b);
                    const uint8_t sf_code = bsf_is_i32
                        ? static_cast<uint8_t>((static_cast<uint32_t>(__ldg(bsf_i32_row + static_cast<int64_t>(b >> 2) * bsf_stride_k)) >> ((b & 3) * 8)) & 0xFFu)
                        : __ldg(bsf_u8_row + static_cast<int64_t>(b) * bsf_stride_k);
                    float d = dot8_fp4_word_bf16(lut_fp4[pq.x&255], lut_fp4[(pq.x>>8)&255], lut_fp4[(pq.x>>16)&255], lut_fp4[(pq.x>>24)&255], __ldg(a_u4_row + b * 4 + 0), 0.0f);
                    d = dot8_fp4_word_bf16(lut_fp4[pq.y&255], lut_fp4[(pq.y>>8)&255], lut_fp4[(pq.y>>16)&255], lut_fp4[(pq.y>>24)&255], __ldg(a_u4_row + b * 4 + 1), d);
                    d = dot8_fp4_word_bf16(lut_fp4[pq.z&255], lut_fp4[(pq.z>>8)&255], lut_fp4[(pq.z>>16)&255], lut_fp4[(pq.z>>24)&255], __ldg(a_u4_row + b * 4 + 2), d);
                    d = dot8_fp4_word_bf16(lut_fp4[pq.w&255], lut_fp4[(pq.w>>8)&255], lut_fp4[(pq.w>>16)&255], lut_fp4[(pq.w>>24)&255], __ldg(a_u4_row + b * 4 + 3), d);
                    acc = fmaf(d, e8m0_to_f32(sf_code), acc);
                }
            }
            const float v = warp_reduce_sum(acc);
            if (lane == 0) {
                d_bf16[static_cast<int64_t>(m) * d_stride_m + n] = f32_to_bf16_bits(v);
            }
        }
    }
}

__global__ void dequant_mxfp4_active_bf16_fallback_kernel(
    const uint8_t* __restrict__ bq_u8,
    const uint8_t* __restrict__ bsf_u8,
    const int32_t* __restrict__ psum_i32,
    uint16_t* __restrict__ out_bf16,
    int M_max,
    int E,
    int N,
    int num_blks_c,
    int64_t bq_stride_e,
    int64_t bq_stride_n,
    int64_t bsf_stride_e,
    int64_t bsf_stride_n,
    int64_t bsf_stride_k,
    int bsf_is_i32,
    int64_t out_stride_e,
    int64_t out_stride_n
) {
    int total_m = __ldg(psum_i32 + E - 1);
    if (total_m > M_max) total_m = M_max;
    if (total_m <= 0) return;

    const int e = static_cast<int>(blockIdx.y);
    if (e >= E) return;
    int start = (e == 0) ? 0 : __ldg(psum_i32 + e - 1);
    int end = __ldg(psum_i32 + e);
    if (start < 0) start = 0;
    if (start > total_m) start = total_m;
    if (end < start) end = start;
    if (end > total_m) end = total_m;
    if (end <= start) return;

    __shared__ float2 lut[256];
    init_fp4_lut256(lut, threadIdx.x, blockDim.x);
    __syncthreads();

    const int64_t total_blks = static_cast<int64_t>(N) * num_blks_c;
    const int64_t step = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const uint8_t* q_e = bq_u8 + static_cast<int64_t>(e) * bq_stride_e;
    const uint8_t* sf_e_u8 = bsf_u8 + static_cast<int64_t>(e) * bsf_stride_e;
    const int32_t* sf_e_i32 = reinterpret_cast<const int32_t*>(bsf_u8) + static_cast<int64_t>(e) * bsf_stride_e;
    uint16_t* out_e = out_bf16 + static_cast<int64_t>(e) * out_stride_e;

    for (int64_t blk = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         blk < total_blks;
         blk += step) {
        const int r = static_cast<int>(blk / num_blks_c);
        const int bc = static_cast<int>(blk % num_blks_c);
        const uint8_t sf_code = bsf_is_i32
            ? static_cast<uint8_t>((static_cast<uint32_t>(
                __ldg(sf_e_i32 + static_cast<int64_t>(r) * bsf_stride_n + static_cast<int64_t>(bc >> 2) * bsf_stride_k)
              ) >> ((bc & 3) * 8)) & 0xFFu)
            : __ldg(sf_e_u8 + static_cast<int64_t>(r) * bsf_stride_n + static_cast<int64_t>(bc) * bsf_stride_k);
        const float sc = e8m0_to_f32(sf_code);

        const uint4 qv = __ldg(reinterpret_cast<const uint4*>(
            q_e + static_cast<int64_t>(r) * bq_stride_n + static_cast<int64_t>(bc) * 16));
        uint4* out_ptr = reinterpret_cast<uint4*>(
            out_e + static_cast<int64_t>(r) * out_stride_n + static_cast<int64_t>(bc) * 32);

        const uint32_t words[4] = {qv.x, qv.y, qv.z, qv.w};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t word = words[w];
            float2 p0 = lut[(word      ) & 0xFFu];
            float2 p1 = lut[(word >>  8) & 0xFFu];
            float2 p2 = lut[(word >> 16) & 0xFFu];
            float2 p3 = lut[(word >> 24) & 0xFFu];
            uint4 ov;
            ov.x = pack_bf16_pair(p0.x * sc, p0.y * sc);
            ov.y = pack_bf16_pair(p1.x * sc, p1.y * sc);
            ov.z = pack_bf16_pair(p2.x * sc, p2.y * sc);
            ov.w = pack_bf16_pair(p3.x * sc, p3.y * sc);
            out_ptr[w] = ov;
        }
    }
}

__global__ void dequant_mxfp4_active_linear_kernel(
    const uint8_t* __restrict__ bq_u8,
    const uint8_t* __restrict__ bsf_u8,
    const int32_t* __restrict__ psum_i32,
    uint16_t* __restrict__ out_bf16,
    int M_max,
    int E,
    int N,
    int num_blks_c,
    int64_t bq_stride_e,
    int64_t bq_stride_n,
    int64_t bsf_stride_e,
    int64_t bsf_stride_n,
    int64_t bsf_stride_k,
    int bsf_is_i32,
    int64_t out_stride_e,
    int64_t out_stride_n
) {
    __shared__ int sh_e[128];
    __shared__ int sh_n_act;
    __shared__ float2 lut[256];

    init_fp4_lut256(lut, threadIdx.x, blockDim.x);
    if (threadIdx.x == 0) {
        int total_m = __ldg(psum_i32 + E - 1);
        if (total_m > M_max) total_m = M_max;
        int cnt = 0;
        int prev = 0;
        if (total_m > 0) {
            for (int e = 0; e < E; ++e) {
                int cur = __ldg(psum_i32 + e);
                if (cur > total_m) cur = total_m;
                if (cur < prev) cur = prev;
                if (cur > prev) {
                    sh_e[cnt++] = e;
                }
                prev = cur;
            }
        }
        sh_n_act = cnt;
    }
    __syncthreads();

    const int n_act = sh_n_act;
    if (n_act == 0) return;

    const uint32_t blks_per_e = static_cast<uint32_t>(N) * static_cast<uint32_t>(num_blks_c);
    const uint32_t total_blks = static_cast<uint32_t>(n_act) * blks_per_e;
    const uint32_t step = static_cast<uint32_t>(gridDim.x) * blockDim.x;

    for (uint32_t gblk = static_cast<uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         gblk < total_blks;
         gblk += step) {
        const uint32_t ai = gblk / blks_per_e;
        const uint32_t rem = gblk - ai * blks_per_e;
        const uint32_t r = rem / static_cast<uint32_t>(num_blks_c);
        const uint32_t bc = rem - r * static_cast<uint32_t>(num_blks_c);
        const int e = sh_e[ai];

        const uint8_t sf_code = bsf_is_i32
            ? static_cast<uint8_t>((static_cast<uint32_t>(
                __ldg(reinterpret_cast<const int32_t*>(bsf_u8)
                    + static_cast<int64_t>(e) * bsf_stride_e
                    + static_cast<int64_t>(r) * bsf_stride_n
                    + static_cast<int64_t>(bc >> 2) * bsf_stride_k)
              ) >> ((bc & 3u) * 8u)) & 0xFFu)
            : __ldg(bsf_u8
                + static_cast<int64_t>(e) * bsf_stride_e
                + static_cast<int64_t>(r) * bsf_stride_n
                + static_cast<int64_t>(bc) * bsf_stride_k);
        const float sc = e8m0_to_f32(sf_code);

        const uint4 qv = __ldg(reinterpret_cast<const uint4*>(
            bq_u8 + static_cast<int64_t>(e) * bq_stride_e
                  + static_cast<int64_t>(r) * bq_stride_n
                  + static_cast<int64_t>(bc) * 16));
        uint4* out_ptr = reinterpret_cast<uint4*>(
            out_bf16 + static_cast<int64_t>(e) * out_stride_e
                     + static_cast<int64_t>(r) * out_stride_n
                     + static_cast<int64_t>(bc) * 32);

        const uint32_t words[4] = {qv.x, qv.y, qv.z, qv.w};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t word = words[w];
            float2 p0 = lut[(word      ) & 0xFFu];
            float2 p1 = lut[(word >>  8) & 0xFFu];
            float2 p2 = lut[(word >> 16) & 0xFFu];
            float2 p3 = lut[(word >> 24) & 0xFFu];
            uint4 ov;
            ov.x = pack_bf16_pair(p0.x * sc, p0.y * sc);
            ov.y = pack_bf16_pair(p1.x * sc, p1.y * sc);
            ov.z = pack_bf16_pair(p2.x * sc, p2.y * sc);
            ov.w = pack_bf16_pair(p3.x * sc, p3.y * sc);
            out_ptr[w] = ov;
        }
    }
}

__device__ __forceinline__ void cvt_fp8x8_hw_f2(uint32_t lo, uint32_t hi, float out[8]) {
    const uint16_t w[4] = {
        static_cast<uint16_t>(lo & 0xFFFFu), static_cast<uint16_t>(lo >> 16),
        static_cast<uint16_t>(hi & 0xFFFFu), static_cast<uint16_t>(hi >> 16)
    };
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        __half2_raw h2 = __musa_cvt_fp8x2_to_halfraw2(w[c], __MT_E4M3);
        float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
        out[c * 2 + 0] = f2.x;
        out[c * 2 + 1] = f2.y;
    }
}

__device__ __forceinline__ float dot8_f32_bf16(const float wf[8], const uint4 xr) {
    float s = wf[0] * __uint_as_float((xr.x & 0xFFFFu) << 16);
    s = fmaf(wf[1], __uint_as_float( xr.x & 0xFFFF0000u), s);
    s = fmaf(wf[2], __uint_as_float((xr.y & 0xFFFFu) << 16), s);
    s = fmaf(wf[3], __uint_as_float( xr.y & 0xFFFF0000u), s);
    s = fmaf(wf[4], __uint_as_float((xr.z & 0xFFFFu) << 16), s);
    s = fmaf(wf[5], __uint_as_float( xr.z & 0xFFFF0000u), s);
    s = fmaf(wf[6], __uint_as_float((xr.w & 0xFFFFu) << 16), s);
    s = fmaf(wf[7], __uint_as_float( xr.w & 0xFFFF0000u), s);
    return s;
}

template <int M_EXACT, int BN>
__global__ void fp8_hw_v3_1warp_kernel(
    const uint16_t* __restrict__ X,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ WS,
    uint16_t* __restrict__ Y,
    int M, int N, int K,
    int64_t sxm, int64_t swn, int64_t swsn, int64_t swsk, int bsf_is_i32, int64_t sym,
    int gn, int gn_shift, int gk_shift
) {
    const int m0 = static_cast<int>(blockIdx.y) * M_EXACT;
    const int n0 = (static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5)) * BN;
    if (m0 >= M || n0 >= N) return;
    const int lane = threadIdx.x & 31;
    const int n_u4 = K >> 4;

    const uint4* w_ptr[BN];
    const int32_t* ws_i32_ptr[BN];
    const uint8_t* ws_u8_ptr[BN];
    #pragma unroll
    for (int r = 0; r < BN; ++r) {
        const int nr = (n0 + r < N) ? (n0 + r) : (N - 1);
        const int sf_row = (gn_shift >= 0) ? (nr >> gn_shift) : (nr / gn);
        w_ptr[r] = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(nr) * swn);
        ws_i32_ptr[r] = reinterpret_cast<const int32_t*>(WS) + static_cast<int64_t>(sf_row) * swsn;
        ws_u8_ptr[r] = WS + static_cast<int64_t>(sf_row) * swsn;
    }

    float acc[M_EXACT][BN];
    #pragma unroll
    for (int m = 0; m < M_EXACT; ++m)
        #pragma unroll
        for (int r = 0; r < BN; ++r) acc[m][r] = 0.0f;

    for (int u = lane; u < n_u4; u += 32) {
        const int bg = u >> (1 + gk_shift);
        const int bg_word = bg >> 2;
        const int bg_sh = (bg & 3) * 8;
        #pragma unroll
        for (int r = 0; r < BN; ++r) {
            if (n0 + r >= N) continue;
            const uint4 wv = __ldg(w_ptr[r] + u);
            const uint8_t sc_u8 = bsf_is_i32
                ? static_cast<uint8_t>((static_cast<uint32_t>(__ldg(ws_i32_ptr[r] + static_cast<int64_t>(bg_word) * swsk)) >> bg_sh) & 0xFFu)
                : __ldg(ws_u8_ptr[r] + static_cast<int64_t>(bg) * swsk);
            const float sc = e8m0_to_f32(sc_u8);
            float wf[8];
            cvt_fp8x8_hw_f2(wv.x, wv.y, wf);
            float d[M_EXACT];
            #pragma unroll
            for (int m = 0; m < M_EXACT; ++m) {
                d[m] = 0.0f;
                if (m0 + m < M) {
                    const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m0 + m) * sxm) + u * 2 + 0);
                    d[m] = dot8_f32_bf16(wf, x0);
                }
            }
            cvt_fp8x8_hw_f2(wv.z, wv.w, wf);
            #pragma unroll
            for (int m = 0; m < M_EXACT; ++m) {
                if (m0 + m < M) {
                    const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m0 + m) * sxm) + u * 2 + 1);
                    acc[m][r] = fmaf(d[m] + dot8_f32_bf16(wf, x1), sc, acc[m][r]);
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_EXACT; ++m) {
        if (m0 + m < M) {
            #pragma unroll
            for (int r = 0; r < BN; ++r) {
                const float tot = warp_reduce_sum(acc[m][r]);
                if (lane == 0 && (n0 + r) < N) {
                    Y[static_cast<int64_t>(m0 + m) * sym + (n0 + r)] = f32_to_bf16_bits(tot);
                }
            }
        }
    }
}

template <int M_EXACT, int BN, int WARPS>
__global__ void fp8_hw_v3_ksplit_kernel(
    const uint16_t* __restrict__ X,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ WS,
    uint16_t* __restrict__ Y,
    int M, int N, int K,
    int64_t sxm, int64_t swn, int64_t swsn, int64_t swsk, int bsf_is_i32, int64_t sym,
    int gn, int gn_shift, int gk_shift
) {
    const int m0 = static_cast<int>(blockIdx.y) * M_EXACT;
    const int n0 = static_cast<int>(blockIdx.x) * BN;
    if (m0 >= M || n0 >= N) return;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_u4 = K >> 4;

    const uint4* w_ptr[BN];
    const int32_t* ws_i32_ptr[BN];
    const uint8_t* ws_u8_ptr[BN];
    #pragma unroll
    for (int r = 0; r < BN; ++r) {
        const int nr = (n0 + r < N) ? (n0 + r) : (N - 1);
        const int sf_row = (gn_shift >= 0) ? (nr >> gn_shift) : (nr / gn);
        w_ptr[r] = reinterpret_cast<const uint4*>(W + static_cast<int64_t>(nr) * swn);
        ws_i32_ptr[r] = reinterpret_cast<const int32_t*>(WS) + static_cast<int64_t>(sf_row) * swsn;
        ws_u8_ptr[r] = WS + static_cast<int64_t>(sf_row) * swsn;
    }

    float acc[M_EXACT][BN];
    #pragma unroll
    for (int m = 0; m < M_EXACT; ++m)
        #pragma unroll
        for (int r = 0; r < BN; ++r) acc[m][r] = 0.0f;

    for (int u = warp_id * 32 + lane; u < n_u4; u += WARPS * 32) {
        const int bg = u >> (1 + gk_shift);
        const int bg_word = bg >> 2;
        const int bg_sh = (bg & 3) * 8;
        #pragma unroll
        for (int r = 0; r < BN; ++r) {
            if (n0 + r >= N) continue;
            const uint4 wv = __ldg(w_ptr[r] + u);
            const uint8_t sc_u8 = bsf_is_i32
                ? static_cast<uint8_t>((static_cast<uint32_t>(__ldg(ws_i32_ptr[r] + static_cast<int64_t>(bg_word) * swsk)) >> bg_sh) & 0xFFu)
                : __ldg(ws_u8_ptr[r] + static_cast<int64_t>(bg) * swsk);
            const float sc = e8m0_to_f32(sc_u8);
            float wf[8];
            cvt_fp8x8_hw_f2(wv.x, wv.y, wf);
            float d[M_EXACT];
            #pragma unroll
            for (int m = 0; m < M_EXACT; ++m) {
                d[m] = 0.0f;
                if (m0 + m < M) {
                    const uint4 x0 = __ldg(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m0 + m) * sxm) + u * 2 + 0);
                    d[m] = dot8_f32_bf16(wf, x0);
                }
            }
            cvt_fp8x8_hw_f2(wv.z, wv.w, wf);
            #pragma unroll
            for (int m = 0; m < M_EXACT; ++m) {
                if (m0 + m < M) {
                    const uint4 x1 = __ldg(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m0 + m) * sxm) + u * 2 + 1);
                    acc[m][r] = fmaf(d[m] + dot8_f32_bf16(wf, x1), sc, acc[m][r]);
                }
            }
        }
    }

    __shared__ float smem[WARPS][M_EXACT][BN];
    #pragma unroll
    for (int m = 0; m < M_EXACT; ++m)
        #pragma unroll
        for (int r = 0; r < BN; ++r) {
            const float v = warp_reduce_sum(acc[m][r]);
            if (lane == 0) smem[warp_id][m][r] = v;
        }
    __syncthreads();
    const int tid = threadIdx.x;
    if (tid < M_EXACT * BN) {
        const int m = tid / BN, r = tid % BN;
        if (m0 + m < M && n0 + r < N) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) tot += smem[w][m][r];
            Y[static_cast<int64_t>(m0 + m) * sym + (n0 + r)] = f32_to_bf16_bits(tot);
        }
    }
}

template <int M_EXACT, int BN>
__global__ void fp8_lean_1warp_kernel(
    const uint16_t* __restrict__ X,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ WS,
    uint16_t* __restrict__ Y,
    int M, int N, int K,
    int64_t sxm, int64_t swn, int64_t swsn, int64_t swsk, int bsf_is_i32, int64_t sym,
    int gn, int gn_shift, int gk_shift
) {
    const int m0 = static_cast<int>(blockIdx.y) * M_EXACT;
    const int n0 = (static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5)) * BN;
    if (m0 >= M || n0 >= N) return;
    const int lane = threadIdx.x & 31;
    const int k_u2_total = K >> 3;

    const uint2* w_ptr[BN];
    const int32_t* ws_i32_ptr[BN];
    const uint8_t* ws_u8_ptr[BN];
    #pragma unroll
    for (int r = 0; r < BN; ++r) {
        const int nr = (n0 + r < N) ? (n0 + r) : (N - 1);
        const int sf_row = (gn_shift >= 0) ? (nr >> gn_shift) : (nr / gn);
        w_ptr[r] = reinterpret_cast<const uint2*>(W + static_cast<int64_t>(nr) * swn);
        ws_i32_ptr[r] = reinterpret_cast<const int32_t*>(WS) + static_cast<int64_t>(sf_row) * swsn;
        ws_u8_ptr[r] = WS + static_cast<int64_t>(sf_row) * swsn;
    }

    float acc[M_EXACT][BN];
    #pragma unroll
    for (int m = 0; m < M_EXACT; ++m)
        #pragma unroll
        for (int r = 0; r < BN; ++r) acc[m][r] = 0.0f;

    for (int kb_u2 = lane; kb_u2 < k_u2_total; kb_u2 += 32) {
        const int bg_b = kb_u2 >> (2 + gk_shift);
        #pragma unroll
        for (int r = 0; r < BN; ++r) {
            if (n0 + r >= N) continue;
            const uint8_t sc_u8 = bsf_is_i32
                ? static_cast<uint8_t>((static_cast<uint32_t>(__ldg(ws_i32_ptr[r] + static_cast<int64_t>(bg_b >> 2) * swsk)) >> ((bg_b & 3) * 8)) & 0xFFu)
                : __ldg(ws_u8_ptr[r] + static_cast<int64_t>(bg_b) * swsk);
            const float sc = e8m0_to_f32(sc_u8);

            const uint2 wr = __ldg(w_ptr[r] + kb_u2);
            const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&wr);
            float wf[8];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                __half2_raw h2 = __musa_cvt_fp8x2_to_halfraw2(w16[c], __MT_E4M3);
                float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
                wf[c * 2 + 0] = f2.x * sc;
                wf[c * 2 + 1] = f2.y * sc;
            }
            #pragma unroll
            for (int m = 0; m < M_EXACT; ++m) {
                if (m0 + m < M) {
                    const uint4 xr = __ldg(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m0 + m) * sxm) + kb_u2);
                    float s = acc[m][r];
                    s = fmaf(__uint_as_float((xr.x & 0xFFFFu) << 16), wf[0], s);
                    s = fmaf(__uint_as_float( xr.x & 0xFFFF0000u),    wf[1], s);
                    s = fmaf(__uint_as_float((xr.y & 0xFFFFu) << 16), wf[2], s);
                    s = fmaf(__uint_as_float( xr.y & 0xFFFF0000u),    wf[3], s);
                    s = fmaf(__uint_as_float((xr.z & 0xFFFFu) << 16), wf[4], s);
                    s = fmaf(__uint_as_float( xr.z & 0xFFFF0000u),    wf[5], s);
                    s = fmaf(__uint_as_float((xr.w & 0xFFFFu) << 16), wf[6], s);
                    s = fmaf(__uint_as_float( xr.w & 0xFFFF0000u),    wf[7], s);
                    acc[m][r] = s;
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_EXACT; ++m) {
        if (m0 + m < M) {
            #pragma unroll
            for (int r = 0; r < BN; ++r) {
                const float tot = warp_reduce_sum(acc[m][r]);
                if (lane == 0 && (n0 + r) < N) {
                    Y[static_cast<int64_t>(m0 + m) * sym + (n0 + r)] = f32_to_bf16_bits(tot);
                }
            }
        }
    }
}

template <int M_EXACT, int BN, int WARPS>
__global__ void fp8_lean_ksplit_kernel(
    const uint16_t* __restrict__ X,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ WS,
    uint16_t* __restrict__ Y,
    int M, int N, int K,
    int64_t sxm, int64_t swn, int64_t swsn, int64_t swsk, int bsf_is_i32, int64_t sym,
    int gn, int gn_shift, int gk_shift
) {
    const int m0 = static_cast<int>(blockIdx.y) * M_EXACT;
    const int n0 = static_cast<int>(blockIdx.x) * BN;
    if (m0 >= M || n0 >= N) return;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int k_u2_total = K >> 3;

    const uint2* w_ptr[BN];
    const int32_t* ws_i32_ptr[BN];
    const uint8_t* ws_u8_ptr[BN];
    #pragma unroll
    for (int r = 0; r < BN; ++r) {
        const int nr = (n0 + r < N) ? (n0 + r) : (N - 1);
        const int sf_row = (gn_shift >= 0) ? (nr >> gn_shift) : (nr / gn);
        w_ptr[r] = reinterpret_cast<const uint2*>(W + static_cast<int64_t>(nr) * swn);
        ws_i32_ptr[r] = reinterpret_cast<const int32_t*>(WS) + static_cast<int64_t>(sf_row) * swsn;
        ws_u8_ptr[r] = WS + static_cast<int64_t>(sf_row) * swsn;
    }

    float acc[M_EXACT][BN];
    #pragma unroll
    for (int m = 0; m < M_EXACT; ++m)
        #pragma unroll
        for (int r = 0; r < BN; ++r) acc[m][r] = 0.0f;

    for (int kb_u2 = warp_id * 32 + lane; kb_u2 < k_u2_total; kb_u2 += WARPS * 32) {
        const int bg_b = kb_u2 >> (2 + gk_shift);
        #pragma unroll
        for (int r = 0; r < BN; ++r) {
            if (n0 + r >= N) continue;
            const uint8_t sc_u8 = bsf_is_i32
                ? static_cast<uint8_t>((static_cast<uint32_t>(__ldg(ws_i32_ptr[r] + static_cast<int64_t>(bg_b >> 2) * swsk)) >> ((bg_b & 3) * 8)) & 0xFFu)
                : __ldg(ws_u8_ptr[r] + static_cast<int64_t>(bg_b) * swsk);
            const float sc = e8m0_to_f32(sc_u8);

            const uint2 wr = __ldg(w_ptr[r] + kb_u2);
            const uint16_t* w16 = reinterpret_cast<const uint16_t*>(&wr);
            float wf[8];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                __half2_raw h2 = __musa_cvt_fp8x2_to_halfraw2(w16[c], __MT_E4M3);
                float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
                wf[c * 2 + 0] = f2.x * sc;
                wf[c * 2 + 1] = f2.y * sc;
            }
            #pragma unroll
            for (int m = 0; m < M_EXACT; ++m) {
                if (m0 + m < M) {
                    const uint4 xr = __ldg(reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m0 + m) * sxm) + kb_u2);
                    float s = acc[m][r];
                    s = fmaf(__uint_as_float((xr.x & 0xFFFFu) << 16), wf[0], s);
                    s = fmaf(__uint_as_float( xr.x & 0xFFFF0000u),    wf[1], s);
                    s = fmaf(__uint_as_float((xr.y & 0xFFFFu) << 16), wf[2], s);
                    s = fmaf(__uint_as_float( xr.y & 0xFFFF0000u),    wf[3], s);
                    s = fmaf(__uint_as_float((xr.z & 0xFFFFu) << 16), wf[4], s);
                    s = fmaf(__uint_as_float( xr.z & 0xFFFF0000u),    wf[5], s);
                    s = fmaf(__uint_as_float((xr.w & 0xFFFFu) << 16), wf[6], s);
                    s = fmaf(__uint_as_float( xr.w & 0xFFFF0000u),    wf[7], s);
                    acc[m][r] = s;
                }
            }
        }
    }

    __shared__ float smem[WARPS][M_EXACT][BN];
    #pragma unroll
    for (int m = 0; m < M_EXACT; ++m)
        #pragma unroll
        for (int r = 0; r < BN; ++r) {
            const float v = warp_reduce_sum(acc[m][r]);
            if (lane == 0) smem[warp_id][m][r] = v;
        }
    __syncthreads();
    const int tid = threadIdx.x;
    if (tid < M_EXACT * BN) {
        const int m = tid / BN, r = tid % BN;
        if (m0 + m < M && n0 + r < N) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < WARPS; ++w) tot += smem[w][m][r];
            Y[static_cast<int64_t>(m0 + m) * sym + (n0 + r)] = f32_to_bf16_bits(tot);
        }
    }
}

template <int M_EXACT>
__global__ void fp8_fp8_lean_1warp_kernel(
    const uint8_t* __restrict__ A,
    const uint8_t* __restrict__ AS,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ WS,
    uint16_t* __restrict__ Y,
    int M, int N, int K,
    int64_t sam, int64_t sasm, int64_t sask, int asf_is_i32,
    int64_t swn, int64_t swsn, int64_t swsk, int bsf_is_i32, int64_t sym,
    int gn, int gk_shift_a, int gk_shift_b
) {
    const int m0 = static_cast<int>(blockIdx.y) * M_EXACT;
    const int n = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (m0 >= M || n >= N) return;
    const int lane = threadIdx.x & 31;
    const int sf_row = n / gn;
    const uint8_t* ws_row = WS + static_cast<int64_t>(sf_row) * swsn;
    const int32_t* ws_i32_row = reinterpret_cast<const int32_t*>(WS) + static_cast<int64_t>(sf_row) * swsn;
    const int k_u2_total = K >> 3;

    float acc[M_EXACT];
    #pragma unroll
    for (int m = 0; m < M_EXACT; ++m) acc[m] = 0.0f;

    for (int kb_u2 = lane; kb_u2 < k_u2_total; kb_u2 += 32) {
        const int bg_b = kb_u2 >> (2 + gk_shift_b);
        const uint8_t b_sc_u8 = bsf_is_i32
            ? static_cast<uint8_t>((static_cast<uint32_t>(__ldg(ws_i32_row + static_cast<int64_t>(bg_b >> 2) * swsk)) >> ((bg_b & 3) * 8)) & 0xFFu)
            : __ldg(ws_row + static_cast<int64_t>(bg_b) * swsk);
        const float b_sc = e8m0_to_f32(b_sc_u8);

        const uint2 wr = __ldg(reinterpret_cast<const uint2*>(W + static_cast<int64_t>(n) * swn) + kb_u2);
        float wf[8];
        cvt_fp8x8_to_f32(wr.x, wr.y, wf);
        #pragma unroll
        for (int i = 0; i < 8; ++i) wf[i] *= b_sc;

        const int bg_a = kb_u2 >> (2 + gk_shift_a);
        #pragma unroll
        for (int m = 0; m < M_EXACT; ++m) {
            if (m0 + m < M) {
                const uint8_t a_sc_u8 = asf_is_i32
                    ? static_cast<uint8_t>((static_cast<uint32_t>(__ldg(reinterpret_cast<const int32_t*>(AS)
                        + static_cast<int64_t>(m0 + m) * sasm + static_cast<int64_t>(bg_a >> 2) * sask)) >> ((bg_a & 3) * 8)) & 0xFFu)
                    : __ldg(AS + static_cast<int64_t>(m0 + m) * sasm + static_cast<int64_t>(bg_a) * sask);
                const float a_sc = e8m0_to_f32(a_sc_u8);
                const uint2 ar = __ldg(reinterpret_cast<const uint2*>(A + static_cast<int64_t>(m0 + m) * sam) + kb_u2);
                float af[8];
                cvt_fp8x8_to_f32(ar.x, ar.y, af);
                float d = wf[0] * af[0];
                d = fmaf(wf[1], af[1], d);
                d = fmaf(wf[2], af[2], d);
                d = fmaf(wf[3], af[3], d);
                d = fmaf(wf[4], af[4], d);
                d = fmaf(wf[5], af[5], d);
                d = fmaf(wf[6], af[6], d);
                d = fmaf(wf[7], af[7], d);
                acc[m] = fmaf(d, a_sc, acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_EXACT; ++m) {
        if (m0 + m < M) {
            const float tot = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                Y[static_cast<int64_t>(m0 + m) * sym + n] = f32_to_bf16_bits(tot);
            }
        }
    }
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ float warp_reduce_all_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_all_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ bool is_neg_inf_f32(float v) {
    return __float_as_uint(v) == 0xFF800000u;
}

__device__ __forceinline__ bool is_nan_f32(float v) {
    return (__float_as_uint(v) & 0x7FFFFFFFu) > 0x7F800000u;
}

__device__ __forceinline__ uint8_t f32_to_e4m3fn_u8(float x) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
    return static_cast<uint8_t>(__musa_cvt_float_to_fp8(x, __MT_SATFINITE, __MT_E4M3));
#else
    uint32_t sign = (__float_as_uint(x) >> 24) & 0x80u;
    if (is_nan_f32(x)) return static_cast<uint8_t>(sign | 0x7Fu);
    float ax = fabsf(x);
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (ax < 0.015625f) {
        uint32_t m = __float_as_uint(ax + 16384.0f) - 0x46800000u;
        return static_cast<uint8_t>(sign | (m & 0xFu));
    }
    uint32_t bits = __float_as_uint(ax);
    uint32_t lsb = (bits >> 20) & 1u;
    uint32_t raw = (bits - (120u << 23)) + 0x7FFFFu + lsb;
    uint32_t mag = raw >> 20;
    if (mag > 0x7Eu) mag = 0x7Eu;
    return static_cast<uint8_t>(sign | mag);
#endif
}

__device__ __forceinline__ uint32_t f32x4_to_e4m3fn_u32(float a, float b, float c, float d) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
    return static_cast<uint32_t>(__musa_cvt_float4_to_fp8x4(make_float4(a, b, c, d), __MT_SATFINITE, __MT_E4M3));
#else
    return static_cast<uint32_t>(f32_to_e4m3fn_u8(a))
        | (static_cast<uint32_t>(f32_to_e4m3fn_u8(b)) << 8)
        | (static_cast<uint32_t>(f32_to_e4m3fn_u8(c)) << 16)
        | (static_cast<uint32_t>(f32_to_e4m3fn_u8(d)) << 24);
#endif
}

__device__ __forceinline__ uint8_t amax_to_ue8m0_fast(float amax, float amax_min, float& inv_scale) {
    const float deq_sf = fmaxf(amax, amax_min) * (1.0f / 448.0f);
    const uint32_t ds_int = (__float_as_uint(deq_sf) + 0x007FFFFFu) & 0x7F800000u;
    uint32_t exp_u = ds_int >> 23;
    if (exp_u < 1u) exp_u = 1u;
    if (exp_u > 254u) exp_u = 254u;
    inv_scale = __uint_as_float((254u - exp_u) << 23);
    return static_cast<uint8_t>(exp_u);
}

__device__ __forceinline__ uint8_t f32_to_e2m1_nib(float v) {
    uint32_t sign = (__float_as_uint(v) >> 28) & 8u;
    float mag = is_nan_f32(v) ? 6.0f : fabsf(v);
    if (mag > 6.0f) mag = 6.0f;
    uint32_t code;
    if (mag < 2.0f) {
        code = static_cast<uint32_t>(rintf(mag * 2.0f));
    } else if (mag < 4.0f) {
        code = static_cast<uint32_t>(rintf(mag)) + 2u;
    } else {
        code = static_cast<uint32_t>(rintf(mag * 0.5f)) + 4u;
    }
    if (code > 7u) code = 7u;
    return static_cast<uint8_t>(sign | code);
}

// ---------------------------------------------------------------------------
// 5. mp31_flash_mla_sparse_decode + mp31_flash_mla_combine (D == 512, H_kv == 1)
// ---------------------------------------------------------------------------
__global__ void flash_mla_sparse_decode_kernel(
    const uint16_t* __restrict__ q_bf16,
    const void* __restrict__ k1_ptr,
    int64_t k1_stride_blk, int64_t k1_stride_tok, int k1_nb, int k1_bs, int mode1,
    const int32_t* __restrict__ idx1, int tk1, int64_t idx1_stride_n,
    const int32_t* __restrict__ tlen1,
    const void* __restrict__ k2_ptr,
    int64_t k2_stride_blk, int64_t k2_stride_tok, int k2_nb, int k2_bs, int mode2,
    const int32_t* __restrict__ idx2, int tk2, int64_t idx2_stride_n,
    const int32_t* __restrict__ tlen2,
    const float* __restrict__ attn_sink,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_acc,
    uint16_t* __restrict__ out_bf16,
    float* __restrict__ lse_f32,
    int64_t q_stride_n, int64_t q_stride_h,
    int64_t out_stride_n, int64_t out_stride_h,
    int H_q, int num_splits, float sm_scale
) {
    const int split_id = blockIdx.x;
    const int hg = blockIdx.y;
    const int n = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = hg * 8 + warp;

    __shared__ float sh_kv[8][16][32];
    __shared__ float2 lut_fp4[256];
    __shared__ float lut_e4m3[256];
    __shared__ int64_t sh_blk[32];
    __shared__ int sh_off[32];
    __shared__ uint8_t sh_src[32];
    __shared__ int sh_cnt;

    if (mode1 == 2 || mode2 == 2) {
        init_fp4_lut256(lut_fp4, tid, 256);
    }
    if (mode1 >= 1 || mode2 >= 1) {
        init_e4m3_lut256(lut_e4m3, tid, 256);
    }
    if (mode1 >= 1 || mode2 >= 1) {
        __syncthreads();
    }

    const int eff1 = (tlen1 != nullptr) ? min(max(0, __ldg(tlen1 + n)), tk1) : tk1;
    const int eff2 = (mode2 >= 0) ? ((tlen2 != nullptr) ? min(max(0, __ldg(tlen2 + n)), tk2) : tk2) : 0;
    const int tot_eff = eff1 + eff2;
    const int cols_per_split = (tot_eff + num_splits - 1) / num_splits;
    const int c_start = split_id * cols_per_split;
    const int c_end = min(tot_eff, c_start + cols_per_split);

    float q_reg[16];
    float acc[16];
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        q_reg[d] = 0.0f;
        acc[d] = 0.0f;
    }
    float m_val = __uint_as_float(0xFF800000u);  // -inf
    float l_val = 0.0f;

    if (h < H_q && c_start < c_end) {
        const uint4* q_u4 = reinterpret_cast<const uint4*>(
            q_bf16 + static_cast<int64_t>(n) * q_stride_n + static_cast<int64_t>(h) * q_stride_h);
        const uint4 qv0 = q_u4[lane * 2 + 0];
        const uint4 qv1 = q_u4[lane * 2 + 1];
        const uint32_t qr[8] = {qv0.x, qv0.y, qv0.z, qv0.w, qv1.x, qv1.y, qv1.z, qv1.w};
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            q_reg[d * 2 + 0] = __uint_as_float((qr[d] & 0xFFFFu) << 16);
            q_reg[d * 2 + 1] = __uint_as_float(qr[d] & 0xFFFF0000u);
        }
    }

    for (int c_base = c_start; c_base < c_end; c_base += 32) {
        if (warp == 0) {
            const int col = c_base + lane;
            bool valid = false;
            int64_t blk = 0;
            int off = 0;
            uint8_t src = 0;
            if (col < c_end) {
                if (col < eff1) {
                    const int32_t slot = __ldg(idx1 + static_cast<int64_t>(n) * idx1_stride_n + col);
                    const int64_t total1 = static_cast<int64_t>(k1_nb) * k1_bs;
                    if (slot >= 0 && static_cast<int64_t>(slot) < total1) {
                        valid = true;
                        blk = static_cast<int64_t>(slot) / k1_bs;
                        off = static_cast<int>(static_cast<int64_t>(slot) % k1_bs);
                        src = 1;
                    }
                } else {
                    const int32_t slot = __ldg(idx2 + static_cast<int64_t>(n) * idx2_stride_n + (col - eff1));
                    const int64_t total2 = static_cast<int64_t>(k2_nb) * k2_bs;
                    if (slot >= 0 && static_cast<int64_t>(slot) < total2) {
                        valid = true;
                        blk = static_cast<int64_t>(slot) / k2_bs;
                        off = static_cast<int>(static_cast<int64_t>(slot) % k2_bs);
                        src = 2;
                    }
                }
            }
            uint32_t vm = valid ? (1u << lane) : 0u;
            #pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                vm |= __shfl_xor_sync(0xffffffffu, vm, s);
            }
            if (valid) {
                const uint32_t below = (lane == 0) ? 0u : ((1u << lane) - 1u);
                const int dst = __popc(vm & below);
                sh_blk[dst] = blk;
                sh_off[dst] = off;
                sh_src[dst] = src;
            }
            if (lane == 0) {
                sh_cnt = __popc(vm);
            }
        }
        __syncthreads();

        const int cnt = sh_cnt;
        if (cnt == 0) {
            __syncthreads();
            continue;
        }
        for (int b = 0; b < cnt; b += 8) {
            const int bcnt = min(8, cnt - b);
            if (warp < bcnt) {
                const int slot_i = b + warp;
                const uint8_t s_id = sh_src[slot_i];
                const int md = (s_id == 1) ? mode1 : mode2;
                const uint8_t* row_ptr = reinterpret_cast<const uint8_t*>(s_id == 1 ? k1_ptr : k2_ptr)
                    + sh_blk[slot_i] * (s_id == 1 ? k1_stride_blk : k2_stride_blk)
                    + static_cast<int64_t>(sh_off[slot_i]) * (s_id == 1 ? k1_stride_tok : k2_stride_tok);
                if (md == 0) {
                    const uint4* r_u4 = reinterpret_cast<const uint4*>(row_ptr);
                    const uint4 v0 = __ldg(r_u4 + lane * 2 + 0);
                    const uint4 v1 = __ldg(r_u4 + lane * 2 + 1);
                    const uint32_t raw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
                    #pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        sh_kv[warp][p * 2 + 0][lane] = __uint_as_float((raw[p] & 0xFFFFu) << 16);
                        sh_kv[warp][p * 2 + 1][lane] = __uint_as_float(raw[p] & 0xFFFF0000u);
                    }
                } else if (md == 1) {
                    const uint4 qv = __ldg(reinterpret_cast<const uint4*>(row_ptr + lane * 16));
                    const uint8_t sf_u8 = __ldg(row_ptr + 512 + (lane >> 1));
                    const float sc = e8m0_to_f32(sf_u8);
                    const uint32_t words[4] = {qv.x, qv.y, qv.z, qv.w};
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const uint32_t wd = words[w];
                        sh_kv[warp][w * 4 + 0][lane] = lut_e4m3[(wd      ) & 0xFFu] * sc;
                        sh_kv[warp][w * 4 + 1][lane] = lut_e4m3[(wd >>  8) & 0xFFu] * sc;
                        sh_kv[warp][w * 4 + 2][lane] = lut_e4m3[(wd >> 16) & 0xFFu] * sc;
                        sh_kv[warp][w * 4 + 3][lane] = lut_e4m3[(wd >> 24) & 0xFFu] * sc;
                    }
                } else {
                    const uint2 qv = __ldg(reinterpret_cast<const uint2*>(row_ptr + lane * 8));
                    const uint8_t sf_u8 = __ldg(row_ptr + 256 + lane);
                    const float sc = lut_e4m3[sf_u8];
                    const uint32_t words[2] = {qv.x, qv.y};
                    #pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        const uint32_t wd = words[w];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 f2 = lut_fp4[(wd >> (j * 8)) & 0xFFu];
                            sh_kv[warp][w * 8 + j * 2 + 0][lane] = f2.x * sc;
                            sh_kv[warp][w * 8 + j * 2 + 1][lane] = f2.y * sc;
                        }
                    }
                }
            }
            __syncthreads();

            if (h < H_q) {
                for (int u = 0; u < bcnt; ++u) {
                    float kv_loc[16];
                    float psum = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        const float v = sh_kv[u][d][lane];
                        kv_loc[d] = v;
                        psum = fmaf(q_reg[d], v, psum);
                    }
                    const float score = warp_reduce_all_sum(psum) * sm_scale;
                    const float m_new = fmaxf(m_val, score);
                    const float alpha = is_neg_inf_f32(m_val) ? 0.0f : expf(m_val - m_new);
                    const float p_w = expf(score - m_new);
                    l_val = l_val * alpha + p_w;
                    #pragma unroll
                    for (int d = 0; d < 16; ++d) {
                        acc[d] = acc[d] * alpha + p_w * kv_loc[d];
                    }
                    m_val = m_new;
                }
            }
            __syncthreads();
        }
    }

    if (h >= H_q) return;

    if (num_splits == 1) {
        const float neg_inf = __uint_as_float(0xFF800000u);
        uint16_t* out_row = out_bf16 + static_cast<int64_t>(n) * out_stride_n + static_cast<int64_t>(h) * out_stride_h;
        float out_lse = neg_inf;
        if (attn_sink != nullptr) {
            const float sink = __ldg(attn_sink + h);
            const float m_fin = fmaxf(m_val, sink);
            const float alpha = is_neg_inf_f32(m_val) ? 0.0f : expf(m_val - m_fin);
            const float denom = l_val * alpha + expf(sink - m_fin);
            const float scale_out = alpha / denom;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                out_row[lane * 16 + d] = f32_to_bf16_bits(acc[d] * scale_out);
            }
            out_lse = m_fin + logf(denom);
        } else if (l_val <= 0.0f || is_neg_inf_f32(m_val)) {
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                out_row[lane * 16 + d] = 0;
            }
            out_lse = neg_inf;
        } else {
            const float inv_l = 1.0f / l_val;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                out_row[lane * 16 + d] = f32_to_bf16_bits(acc[d] * inv_l);
            }
            out_lse = m_val + logf(l_val);
        }
        if (lane == 0) {
            lse_f32[static_cast<int64_t>(n) * H_q + h] = out_lse;
        }
        return;
    }

    const int64_t st_idx = (static_cast<int64_t>(n) * H_q + h) * num_splits + split_id;
    if (lane == 0) {
        partial_m[st_idx] = m_val;
        partial_l[st_idx] = l_val;
    }
    float* p_acc_row = partial_acc + st_idx * 512 + lane * 16;
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        p_acc_row[d] = acc[d];
    }
}

__global__ void flash_mla_combine_kernel(
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ partial_acc,
    const float* __restrict__ attn_sink,
    uint16_t* __restrict__ out_bf16,
    float* __restrict__ lse_f32,
    int64_t out_stride_n, int64_t out_stride_h,
    int H_q, int num_splits
) {
    const int h = blockIdx.x;
    const int n = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const float neg_inf = __uint_as_float(0xFF800000u);

    const int64_t base_idx = (static_cast<int64_t>(n) * H_q + h) * num_splits;
    float m_max = neg_inf;
    for (int s = 0; s < num_splits; ++s) {
        const float ms = __ldg(partial_m + base_idx + s);
        if (!is_neg_inf_f32(ms)) {
            m_max = fmaxf(m_max, ms);
        }
    }

    float m_ref = m_max;
    float sink = 0.0f;
    if (attn_sink != nullptr) {
        sink = __ldg(attn_sink + h);
        m_ref = fmaxf(m_max, sink);
    }

    float l_sum = 0.0f;
    float acc[16];
    #pragma unroll
    for (int d = 0; d < 16; ++d) acc[d] = 0.0f;

    if (!is_neg_inf_f32(m_ref)) {
        for (int s = 0; s < num_splits; ++s) {
            const float ms = __ldg(partial_m + base_idx + s);
            const float ls = __ldg(partial_l + base_idx + s);
            if (!is_neg_inf_f32(ms) && ls > 0.0f) {
                const float w = expf(ms - m_ref);
                l_sum += ls * w;
                const float* p_row = partial_acc + (base_idx + s) * 512 + lane * 16;
                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    acc[d] = fmaf(p_row[d], w, acc[d]);
                }
            }
        }
    }

    uint16_t* out_row = out_bf16 + static_cast<int64_t>(n) * out_stride_n + static_cast<int64_t>(h) * out_stride_h;
    float out_lse = neg_inf;
    if (attn_sink != nullptr) {
        const float denom = l_sum + expf(sink - m_ref);
        const float inv_d = 1.0f / denom;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            out_row[lane * 16 + d] = f32_to_bf16_bits(acc[d] * inv_d);
        }
        out_lse = m_ref + logf(denom);
    } else if (l_sum <= 0.0f || is_neg_inf_f32(m_max)) {
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            out_row[lane * 16 + d] = 0;
        }
        out_lse = neg_inf;
    } else {
        const float inv_l = 1.0f / l_sum;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            out_row[lane * 16 + d] = f32_to_bf16_bits(acc[d] * inv_l);
        }
        out_lse = m_max + logf(l_sum);
    }

    if (lane == 0) {
        lse_f32[static_cast<int64_t>(n) * H_q + h] = out_lse;
    }
}

// ---------------------------------------------------------------------------
// 6. mp31_scatter_slots_u8 (zero torch.nonzero D2H sync)
// ---------------------------------------------------------------------------
__global__ void scatter_slots_u8_kernel(
    uint8_t* __restrict__ cache_ptr,
    int64_t cache_stride0_b,
    int64_t cache_stride1_b,
    int num_blocks,
    int block_size,
    const void* __restrict__ slots_ptr,
    int slots_is_i64,
    const uint8_t* __restrict__ vals_ptr,
    int64_t vals_stride0_b,
    int N,
    int row_bytes,
    int use_u4
) {
    const int n = blockIdx.x;
    if (n >= N) return;
    const int64_t slot = slots_is_i64
        ? reinterpret_cast<const int64_t*>(slots_ptr)[n]
        : static_cast<int64_t>(reinterpret_cast<const int32_t*>(slots_ptr)[n]);
    if (slot < 0) return;
    const int64_t blk = slot / block_size;
    if (blk >= num_blocks) return;
    const int64_t off = slot % block_size;

    uint8_t* dst = cache_ptr + blk * cache_stride0_b + off * cache_stride1_b;
    const uint8_t* src = vals_ptr + static_cast<int64_t>(n) * vals_stride0_b;

    if (use_u4) {
        const int vec_n = row_bytes >> 4;
        const int idx = static_cast<int>(blockIdx.y) * blockDim.x + threadIdx.x;
        if (idx < vec_n) {
            reinterpret_cast<uint4*>(dst)[idx] = reinterpret_cast<const uint4*>(src)[idx];
        }
    } else {
        const int idx = static_cast<int>(blockIdx.y) * blockDim.x + threadIdx.x;
        if (idx < row_bytes) {
            dst[idx] = src[idx];
        }
    }
}

// ---------------------------------------------------------------------------
// 7. mp31_fused_norm_rope_hadamard_cast_store (head_dim <= 512)
// ---------------------------------------------------------------------------
__global__ void fused_norm_rope_hadamard_cast_store_kernel(
    const uint16_t* __restrict__ x_bf16,
    int64_t x_s0, int64_t x_s1,
    const uint16_t* __restrict__ weight_bf16,
    float norm_eps, int do_norm,
    const void* __restrict__ pos_ptr, int pos_is_i64,
    const float* __restrict__ cos_ptr, int64_t cos_s0,
    const float* __restrict__ sin_ptr, int64_t sin_s0,
    int do_rope, int rotary_dim, int rope_offset, int is_neox, int conjugate,
    int do_hadamard, float hadamard_scale,
    int cast_mode, float clamp_min,
    uint16_t* __restrict__ out_bf16, int64_t out_s0, int64_t out_s1, int bf16_stage,
    uint8_t* __restrict__ out_q_u8, uint8_t* __restrict__ sf_k_u8, int return_quant,
    uint8_t* __restrict__ cache_q_u8, int64_t cq_s0, int64_t cq_s1,
    uint8_t* __restrict__ cache_sf_u8, int64_t csf_s0, int64_t csf_s1,
    const int32_t* __restrict__ slot_mapping, int num_blocks, int block_size,
    int N, int H, int D
) {
    const int n = blockIdx.x;
    const int h = blockIdx.y;
    if (n >= N || h >= H) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sh_buf[512];
    __shared__ float sh_warp[8];
    __shared__ uint8_t sh_q[512];
    __shared__ uint8_t sh_sf[32];

    const uint16_t* x_row = x_bf16 + static_cast<int64_t>(n) * x_s0 + static_cast<int64_t>(h) * x_s1;
    for (int i = tid; i < D; i += 256) {
        sh_buf[i] = bf16_bits_to_f32(__ldg(x_row + i));
    }
    __syncthreads();

    if (do_norm) {
        float lsum = 0.0f;
        for (int i = tid; i < D; i += 256) {
            const float v = sh_buf[i];
            lsum = fmaf(v, v, lsum);
        }
        lsum = warp_reduce_all_sum(lsum);
        if (lane == 0) sh_warp[warp] = lsum;
        __syncthreads();
        float total_sq = 0.0f;
        if (tid < 8) total_sq = sh_warp[tid];
        if (warp == 0) {
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                total_sq += __shfl_xor_sync(0xffffffffu, total_sq, off);
            }
            if (lane == 0) sh_warp[0] = rsqrtf(total_sq / static_cast<float>(D) + norm_eps);
        }
        __syncthreads();
        const float rstd = sh_warp[0];
        for (int i = tid; i < D; i += 256) {
            const float w = bf16_bits_to_f32(__ldg(weight_bf16 + i));
            sh_buf[i] = bf16_bits_to_f32(f32_to_bf16_bits(sh_buf[i] * rstd * w));
        }
        __syncthreads();
        if (out_bf16 != nullptr && bf16_stage == 0) {  // "norm"
            uint16_t* o_row = out_bf16 + static_cast<int64_t>(n) * out_s0 + static_cast<int64_t>(h) * out_s1;
            for (int i = tid; i < D; i += 256) {
                o_row[i] = f32_to_bf16_bits(sh_buf[i]);
            }
        }
    }

    if (do_rope) {
        const int64_t pos = pos_is_i64
            ? __ldg(reinterpret_cast<const int64_t*>(pos_ptr) + n)
            : static_cast<int64_t>(__ldg(reinterpret_cast<const int32_t*>(pos_ptr) + n));
        const int half = rotary_dim >> 1;
        const float* c_row = cos_ptr + pos * cos_s0;
        const float* s_row = sin_ptr + pos * sin_s0;
        for (int k = tid; k < half; k += 256) {
            const float c = __ldg(c_row + k);
            const float s = conjugate ? -__ldg(s_row + k) : __ldg(s_row + k);
            const int i0 = rope_offset + (is_neox ? k : (2 * k));
            const int i1 = rope_offset + (is_neox ? (k + half) : (2 * k + 1));
            const float a = sh_buf[i0];
            const float b = sh_buf[i1];
            sh_buf[i0] = bf16_bits_to_f32(f32_to_bf16_bits(a * c - b * s));
            sh_buf[i1] = bf16_bits_to_f32(f32_to_bf16_bits(a * s + b * c));
        }
        __syncthreads();
    }

    if (do_hadamard) {
        for (int half = 1; half < D; half <<= 1) {
            if (tid < (D >> 1)) {
                const int j = tid & (half - 1);
                const int blk = tid & ~(half - 1);
                const int i0 = (blk << 1) + j;
                const int i1 = i0 + half;
                const float a = sh_buf[i0];
                const float b = sh_buf[i1];
                sh_buf[i0] = a + b;
                sh_buf[i1] = a - b;
            }
            __syncthreads();
        }
        for (int i = tid; i < D; i += 256) {
            sh_buf[i] = bf16_bits_to_f32(f32_to_bf16_bits(sh_buf[i] * hadamard_scale));
        }
        __syncthreads();
    }

    if (out_bf16 != nullptr && bf16_stage == 1) {  // "transform"
        uint16_t* o_row = out_bf16 + static_cast<int64_t>(n) * out_s0 + static_cast<int64_t>(h) * out_s1;
        for (int i = tid; i < D; i += 256) {
            o_row[i] = f32_to_bf16_bits(sh_buf[i]);
        }
    }

    if (cast_mode > 0) {
        int q_bytes = D;
        int sf_bytes = D >> 5;
        if (cast_mode == 1) {
            const int num_groups = D >> 5;
            for (int g = warp; g < num_groups; g += 8) {
                const int idx = g * 32 + lane;
                const float v = sh_buf[idx];
                float amax = warp_reduce_all_max(fabsf(v));
                if (amax < clamp_min) amax = clamp_min;
                const float deq_sf = amax / 448.0f;
                const uint32_t ds_int = (__float_as_uint(deq_sf) + 0x007FFFFFu) & 0x7F800000u;
                const float deq_sf_r = __uint_as_float(ds_int);
                const float q_sf = (deq_sf_r == 0.0f) ? 0.0f : (1.0f / deq_sf_r);
                const float qv = fminf(fmaxf(v * q_sf, -448.0f), 448.0f);
                sh_q[idx] = f32_to_e4m3fn_u8(qv);
                if (lane == 0) sh_sf[g] = static_cast<uint8_t>(ds_int >> 23);
            }
        } else if (cast_mode == 2) {
            q_bytes = D >> 1;
            sf_bytes = D >> 4;
            const int n_chunks = (D + 31) >> 5;
            for (int ch = warp; ch < n_chunks; ch += 8) {
                const int idx = ch * 32 + lane;
                const bool active = (idx < D);
                const float v = active ? sh_buf[idx] : 0.0f;
                float amax = fabsf(v);
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                }
                if (amax < clamp_min) amax = clamp_min;
                const float sf_raw = fminf(amax * (1.0f / 6.0f), 448.0f);
                const uint8_t sf_u8 = f32_to_e4m3fn_u8(sf_raw);
                const float sf_deq = e4m3fn_u8_to_f32(sf_u8);
                const float q_sf = (sf_deq == 0.0f) ? 0.0f : (1.0f / sf_deq);
                const uint8_t nib = f32_to_e2m1_nib(v * q_sf);
                const uint32_t nib_hi = __shfl_down_sync(0xffffffffu, static_cast<uint32_t>(nib), 1);
                if (active && (lane & 1) == 0) {
                    sh_q[idx >> 1] = static_cast<uint8_t>((nib & 0xFu) | ((nib_hi & 0xFu) << 4));
                }
                if (active && (lane & 15) == 0) {
                    sh_sf[idx >> 4] = sf_u8;
                }
            }
        } else {  // cast_mode == 3: e2m1 + ue8m0 (grp=32)
            q_bytes = D >> 1;
            sf_bytes = D >> 5;
            const int num_groups = D >> 5;
            for (int g = warp; g < num_groups; g += 8) {
                const int idx = g * 32 + lane;
                const float v = sh_buf[idx];
                float amax = warp_reduce_all_max(fabsf(v));
                if (amax < clamp_min) amax = clamp_min;
                const float deq_sf = amax / 6.0f;
                const uint32_t ds_int = (__float_as_uint(deq_sf) + 0x007FFFFFu) & 0x7F800000u;
                const float deq_sf_r = __uint_as_float(ds_int);
                const float q_sf = (deq_sf_r == 0.0f) ? 0.0f : (1.0f / deq_sf_r);
                const uint8_t nib = f32_to_e2m1_nib(v * q_sf);
                const uint32_t nib_hi = __shfl_down_sync(0xffffffffu, static_cast<uint32_t>(nib), 1);
                if ((lane & 1) == 0) {
                    sh_q[idx >> 1] = static_cast<uint8_t>((nib & 0xFu) | ((nib_hi & 0xFu) << 4));
                }
                if (lane == 0) sh_sf[g] = static_cast<uint8_t>(ds_int >> 23);
            }
        }
        __syncthreads();

        const int nh_idx = n * H + h;
        if (return_quant && out_q_u8 != nullptr && sf_k_u8 != nullptr) {
            uint8_t* oq = out_q_u8 + static_cast<int64_t>(nh_idx) * q_bytes;
            for (int i = tid; i < q_bytes; i += 256) oq[i] = sh_q[i];
            if (tid < sf_bytes) {
                sf_k_u8[static_cast<int64_t>(nh_idx) * sf_bytes + tid] = sh_sf[tid];
            }
        }

        if (out_bf16 != nullptr && bf16_stage == 2) {  // "cast_back"
            uint16_t* o_row = out_bf16 + static_cast<int64_t>(n) * out_s0 + static_cast<int64_t>(h) * out_s1;
            for (int i = tid; i < D; i += 256) {
                float val;
                if (cast_mode == 1) {
                    val = e4m3fn_u8_to_f32(sh_q[i]) * e8m0_to_f32(sh_sf[i >> 5]);
                } else {
                    const uint8_t b = sh_q[i >> 1];
                    const uint8_t nib = (i & 1) ? ((b >> 4) & 0xFu) : (b & 0xFu);
                    const float sc = (cast_mode == 2) ? e4m3fn_u8_to_f32(sh_sf[i >> 4]) : e8m0_to_f32(sh_sf[i >> 5]);
                    val = fp4_val_init(nib) * sc;
                }
                o_row[i] = f32_to_bf16_bits(val);
            }
        }

        if (cache_q_u8 != nullptr && cache_sf_u8 != nullptr && slot_mapping != nullptr && h == 0) {
            const int32_t slot = __ldg(slot_mapping + n);
            if (slot >= 0) {
                const int64_t blk = static_cast<int64_t>(slot) / block_size;
                if (blk < num_blocks) {
                    const int64_t off = static_cast<int64_t>(slot) % block_size;
                    uint8_t* cq = cache_q_u8 + blk * cq_s0 + off * cq_s1;
                    uint8_t* csf = cache_sf_u8 + blk * csf_s0 + off * csf_s1;
                    for (int i = tid; i < q_bytes; i += 256) cq[i] = sh_q[i];
                    if (tid < sf_bytes) csf[tid] = sh_sf[tid];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 8. mp31_rmsnorm_fp8 + mp31_per_token_cast_fp8_ue8m0
// ---------------------------------------------------------------------------
__global__ void rmsnorm_fp8_kernel(
    const uint16_t* __restrict__ x_bf16,
    int64_t x_s0, int64_t x_s1,
    const uint16_t* __restrict__ w_ptr, int w_is_bf16,
    const uint16_t* __restrict__ res_bf16, int64_t r_s0, int64_t r_s1,
    uint16_t* __restrict__ res_out_bf16, int64_t ro_s0, int64_t ro_s1, int has_residual,
    void* __restrict__ y_ptr, int64_t y_s0, int64_t y_s1, int y_is_fp32,
    uint16_t* __restrict__ y_orig_bf16, int64_t yo_s0, int64_t yo_s1,
    void* __restrict__ sf_ptr, int64_t sf_sb, int64_t sf_sm, int64_t sf_sg, int64_t sf_ssub,
    uint8_t* __restrict__ extra_sf_u8, int64_t ex_sr, int64_t ex_sp, int shared_sf_block_m,
    int B, int M, int D, float eps, float out_scale,
    int do_fp8_cast, int round_sf, int use_packed_ue8m0
) {
    const int row = blockIdx.x;
    const int total_rows = B * M;
    if (row >= total_rows) return;
    const int b = row / M;
    const int m = row % M;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sh_warp[8];
    const uint16_t* xr = x_bf16 + static_cast<int64_t>(b) * x_s0 + static_cast<int64_t>(m) * x_s1;
    const uint16_t* rr = has_residual ? (res_bf16 + static_cast<int64_t>(b) * r_s0 + static_cast<int64_t>(m) * r_s1) : nullptr;
    uint16_t* ror = has_residual ? (res_out_bf16 + static_cast<int64_t>(b) * ro_s0 + static_cast<int64_t>(m) * ro_s1) : nullptr;

    // Warp handles 32-elem groups (warp_id + 8*k) so FP8 quantization needs no extra SMEM barrier.
    float lsum = 0.0f;
    if (do_fp8_cast) {
        const int num_groups = D >> 5;
        for (int g = warp; g < num_groups; g += 8) {
            const int i = g * 32 + lane;
            float xf = bf16_bits_to_f32(__ldg(xr + i));
            if (has_residual) {
                const float rf = bf16_bits_to_f32(__ldg(rr + i));
                const uint16_t sb = f32_to_bf16_bits(xf + rf);
                ror[i] = sb;
                xf = bf16_bits_to_f32(sb);
            }
            lsum = fmaf(xf, xf, lsum);
        }
    } else {
        for (int i = tid; i < D; i += 256) {
            float xf = bf16_bits_to_f32(__ldg(xr + i));
            if (has_residual) {
                const float rf = bf16_bits_to_f32(__ldg(rr + i));
                const uint16_t sb = f32_to_bf16_bits(xf + rf);
                ror[i] = sb;
                xf = bf16_bits_to_f32(sb);
            }
            lsum = fmaf(xf, xf, lsum);
        }
    }

    lsum = warp_reduce_all_sum(lsum);
    if (lane == 0) sh_warp[warp] = lsum;
    __syncthreads();

    float total_sq = 0.0f;
    if (tid < 8) total_sq = sh_warp[tid];
    if (warp == 0) {
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            total_sq += __shfl_xor_sync(0xffffffffu, total_sq, off);
        }
        if (lane == 0) sh_warp[0] = rsqrtf(total_sq / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float rstd = sh_warp[0];

    if (!do_fp8_cast) {
        for (int i = tid; i < D; i += 256) {
            const float xf = bf16_bits_to_f32(has_residual ? ror[i] : __ldg(xr + i));
            const float w = w_is_bf16
                ? bf16_bits_to_f32(__ldg(w_ptr + i))
                : __ldg(reinterpret_cast<const float*>(w_ptr) + i);
            const float val = (xf * rstd) * (w * out_scale);
            if (y_is_fp32) {
                reinterpret_cast<float*>(y_ptr)[static_cast<int64_t>(b) * y_s0 + static_cast<int64_t>(m) * y_s1 + i] = val;
            } else {
                reinterpret_cast<uint16_t*>(y_ptr)[static_cast<int64_t>(b) * y_s0 + static_cast<int64_t>(m) * y_s1 + i] = f32_to_bf16_bits(val);
            }
            if (y_orig_bf16 != nullptr) {
                y_orig_bf16[static_cast<int64_t>(b) * yo_s0 + static_cast<int64_t>(m) * yo_s1 + i] = f32_to_bf16_bits(val);
            }
        }
        return;
    }

    const int num_groups = D >> 5;
    uint8_t* y_u8 = reinterpret_cast<uint8_t*>(y_ptr) + static_cast<int64_t>(b) * y_s0 + static_cast<int64_t>(m) * y_s1;
    uint16_t* yo_r = (y_orig_bf16 != nullptr) ? (y_orig_bf16 + static_cast<int64_t>(b) * yo_s0 + static_cast<int64_t>(m) * yo_s1) : nullptr;

    int dst_ex_row = -1;
    if (extra_sf_u8 != nullptr && shared_sf_block_m > 0) {
        const int per_block = ((shared_sf_block_m + 127) / 128) * 128;
        const int bi = m % shared_sf_block_m;
        dst_ex_row = (m / shared_sf_block_m) * per_block + (bi / 128) * 128 + (bi % 32) * 4 + (bi % 128) / 32;
    }

    for (int g = warp; g < num_groups; g += 8) {
        const int i = g * 32 + lane;
        const float xf = bf16_bits_to_f32(has_residual ? ror[i] : __ldg(xr + i));
        const float w = w_is_bf16
            ? bf16_bits_to_f32(__ldg(w_ptr + i))
            : __ldg(reinterpret_cast<const float*>(w_ptr) + i);
        const float normed = (xf * rstd) * (w * out_scale);
        const uint16_t normed_b = f32_to_bf16_bits(normed);
        if (yo_r != nullptr) yo_r[i] = normed_b;
        const float gv = bf16_bits_to_f32(normed_b);

        float amax = warp_reduce_all_max(fabsf(gv));
        if (amax < 1e-4f) amax = 1e-4f;
        float q_mul = 0.0f;
        float sf_f = amax / 448.0f;
        uint8_t sf_u8 = 0;
        if (round_sf) {
            const uint32_t ds_int = (__float_as_uint(sf_f) + 0x007FFFFFu) & 0x7F800000u;
            sf_f = __uint_as_float(ds_int);
            q_mul = (sf_f == 0.0f) ? 0.0f : (1.0f / sf_f);
            sf_u8 = static_cast<uint8_t>(ds_int >> 23);
        } else {
            q_mul = 448.0f / amax;
        }
        const float qv = fminf(fmaxf(gv * q_mul, -448.0f), 448.0f);
        y_u8[i] = f32_to_e4m3fn_u8(qv);

        if (lane == 0) {
            if (use_packed_ue8m0) {
                const int pack = g >> 2;
                const int sub = g & 3;
                uint8_t* sf_base_p = reinterpret_cast<uint8_t*>(sf_ptr)
                    + static_cast<int64_t>(b) * sf_sb
                    + static_cast<int64_t>(m) * sf_sm
                    + static_cast<int64_t>(pack) * sf_sg;
                sf_base_p[static_cast<int64_t>(sub) * sf_ssub] = sf_u8;
                if ((g + 1) == num_groups) {
                    for (int s = sub + 1; s < 4; ++s) {
                        sf_base_p[static_cast<int64_t>(s) * sf_ssub] = 0;
                    }
                }
                if (dst_ex_row >= 0) {
                    uint8_t* ex_base_p = extra_sf_u8 + static_cast<int64_t>(dst_ex_row) * ex_sr + static_cast<int64_t>(pack) * ex_sp;
                    ex_base_p[sub] = sf_u8;
                    if ((g + 1) == num_groups) {
                        for (int s = sub + 1; s < 4; ++s) ex_base_p[s] = 0;
                    }
                }
            } else {
                float* sf_p = reinterpret_cast<float*>(sf_ptr)
                    + static_cast<int64_t>(b) * sf_sb
                    + static_cast<int64_t>(m) * sf_sm
                    + static_cast<int64_t>(g) * sf_sg;
                *sf_p = sf_f;
            }
        }
    }
}

__global__ void per_token_cast_fp8_ue8m0_kernel(
    const void* __restrict__ x_ptr, int x_is_bf16, int64_t x_stride_r,
    uint8_t* __restrict__ q_u8, int64_t q_stride_r,
    void* __restrict__ sf_ptr, int64_t sf_sr, int64_t sf_sc,
    int R, int W, int packed_ue8m0, int pad_zero, int m_pad, float amax_min
) {
    const int r = blockIdx.y;
    if (r >= R && r >= m_pad) return;
    const int num_groups = W >> 5;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = blockIdx.x * 4 + warp;

    if (r >= R) {
        // Zero TMA row padding cleanly in the same launch
        if (lane == 0 && g < num_groups) {
            if (packed_ue8m0) {
                if ((g & 3) == 0) {
                    reinterpret_cast<uint8_t*>(sf_ptr)[static_cast<int64_t>(r) * sf_sr + static_cast<int64_t>(g >> 2) * sf_sc + 0] = pad_zero ? 0 : 127;
                    reinterpret_cast<uint8_t*>(sf_ptr)[static_cast<int64_t>(r) * sf_sr + static_cast<int64_t>(g >> 2) * sf_sc + 1] = pad_zero ? 0 : 127;
                    reinterpret_cast<uint8_t*>(sf_ptr)[static_cast<int64_t>(r) * sf_sr + static_cast<int64_t>(g >> 2) * sf_sc + 2] = pad_zero ? 0 : 127;
                    reinterpret_cast<uint8_t*>(sf_ptr)[static_cast<int64_t>(r) * sf_sr + static_cast<int64_t>(g >> 2) * sf_sc + 3] = pad_zero ? 0 : 127;
                }
            } else {
                reinterpret_cast<float*>(sf_ptr)[static_cast<int64_t>(r) * sf_sr + static_cast<int64_t>(g) * sf_sc] = 0.0f;
            }
        }
        return;
    }

    if (g >= num_groups) return;
    const int col = g * 32 + lane;
    const float v = x_is_bf16
        ? bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(x_ptr) + static_cast<int64_t>(r) * x_stride_r + col))
        : __ldg(reinterpret_cast<const float*>(x_ptr) + static_cast<int64_t>(r) * x_stride_r + col);
    float amax = warp_reduce_all_max(fabsf(v));
    if (amax < amax_min) amax = amax_min;
    const float deq_sf = amax / 448.0f;
    const uint32_t ds_int = (__float_as_uint(deq_sf) + 0x007FFFFFu) & 0x7F800000u;
    const float deq_sf_r = __uint_as_float(ds_int);
    const float q_sf = (deq_sf_r == 0.0f) ? 0.0f : (1.0f / deq_sf_r);
    q_u8[static_cast<int64_t>(r) * q_stride_r + col] = f32_to_e4m3fn_u8(fminf(fmaxf(v * q_sf, -448.0f), 448.0f));

    if (lane == 0) {
        if (packed_ue8m0) {
            const uint8_t sf_u8 = static_cast<uint8_t>(ds_int >> 23);
            const int pack = g >> 2;
            const int sub = g & 3;
            uint8_t* p = reinterpret_cast<uint8_t*>(sf_ptr)
                + static_cast<int64_t>(r) * sf_sr
                + static_cast<int64_t>(pack) * sf_sc;
            p[sub] = sf_u8;
            if ((g + 1) == num_groups) {
                const uint8_t pad_b = pad_zero ? 0 : 127;
                for (int s = sub + 1; s < 4; ++s) p[s] = pad_b;
            }
        } else {
            reinterpret_cast<float*>(sf_ptr)[static_cast<int64_t>(r) * sf_sr + static_cast<int64_t>(g) * sf_sc] = deq_sf_r;
        }
    }
}

__global__ void per_token_cast_fp8_ue8m0_vec_kernel(
    const uint16_t* __restrict__ x_bf16, int64_t x_stride_r,
    uint8_t* __restrict__ q_u8, int64_t q_stride_r,
    int32_t* __restrict__ sf_i32, int64_t sf_sr_i32, int64_t sf_sc_i32,
    int R, int W, int m_pad, int pad_zero, float amax_min
) {
    const int r = blockIdx.y;
    if (r >= R && r >= m_pad) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col_base = (static_cast<int>(blockIdx.x) * 4 + warp) * 256;
    const int n_packs = W >> 7;
    const int pack_base = col_base >> 7;

    if (r >= R) {
        if (r < m_pad && lane < 2) {
            const int pk = pack_base + lane;
            if (pk < n_packs) {
                sf_i32[static_cast<int64_t>(r) * sf_sr_i32 + static_cast<int64_t>(pk) * sf_sc_i32] =
                    pad_zero ? 0 : 0x7F7F7F7Fu;
            }
        }
        return;
    }

    if (col_base >= W) return;
    const int col = col_base + lane * 8;
    const bool active = (col < W);
    const uint4 v = active
        ? *reinterpret_cast<const uint4*>(x_bf16 + static_cast<int64_t>(r) * x_stride_r + col)
        : make_uint4(0u, 0u, 0u, 0u);
    const float x0 = bf16_bits_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu));
    const float x1 = bf16_bits_to_f32(static_cast<uint16_t>(v.x >> 16));
    const float x2 = bf16_bits_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu));
    const float x3 = bf16_bits_to_f32(static_cast<uint16_t>(v.y >> 16));
    const float x4 = bf16_bits_to_f32(static_cast<uint16_t>(v.z & 0xFFFFu));
    const float x5 = bf16_bits_to_f32(static_cast<uint16_t>(v.z >> 16));
    const float x6 = bf16_bits_to_f32(static_cast<uint16_t>(v.w & 0xFFFFu));
    const float x7 = bf16_bits_to_f32(static_cast<uint16_t>(v.w >> 16));

    float am = fmaxf(
        fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))),
        fmaxf(fmaxf(fabsf(x4), fabsf(x5)), fmaxf(fabsf(x6), fabsf(x7)))
    );
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
    float inv_sc;
    const uint8_t sf_u8 = amax_to_ue8m0_fast(am, amax_min, inv_sc);
    const uint32_t lo = f32x4_to_e4m3fn_u32(x0 * inv_sc, x1 * inv_sc, x2 * inv_sc, x3 * inv_sc);
    const uint32_t hi = f32x4_to_e4m3fn_u32(x4 * inv_sc, x5 * inv_sc, x6 * inv_sc, x7 * inv_sc);
    if (active) {
        *reinterpret_cast<uint2*>(q_u8 + static_cast<int64_t>(r) * q_stride_r + col) = make_uint2(lo, hi);
    }
    const uint32_t s0 = static_cast<uint32_t>(sf_u8);
    const uint32_t s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 4);
    const uint32_t s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 8);
    const uint32_t s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 12);
    if ((lane & 15) == 0) {
        const int pk = pack_base + (lane >> 4);
        if (pk < n_packs) {
            sf_i32[static_cast<int64_t>(r) * sf_sr_i32 + static_cast<int64_t>(pk) * sf_sc_i32] =
                static_cast<int32_t>(s0 | (s1 << 8) | (s2 << 16) | (s3 << 24));
        }
    }
}

// ---------------------------------------------------------------------------
// 9. EP dispatch/combine fused slab pack + deterministic route plan + gather
// ---------------------------------------------------------------------------
__global__ void ep_pack_slab_kernel(
    const uint8_t* __restrict__ payload_u8, int64_t p_s0, int x_bytes,
    const uint8_t* __restrict__ sf_u8, int64_t sf_s0, int sf_bytes,
    const void* __restrict__ idx_ptr, int idx_is_i64, int64_t idx_s0, int topk,
    const uint8_t* __restrict__ w_u8, int64_t w_s0, int w_bytes,
    uint8_t* __restrict__ send_slab, int row_bytes,
    int off_x, int off_sf, int off_idx, int off_w,
    int local_t, int t_max
) {
    const int r = blockIdx.x;
    if (r >= t_max) return;
    uint8_t* dst = send_slab + static_cast<int64_t>(r) * row_bytes;
    const int tid = threadIdx.x;

    if (r >= local_t) {
        const int idx_bytes = topk * 4;
        for (int i = tid; i < row_bytes; i += blockDim.x) {
            const bool in_idx = (i >= off_idx && i < off_idx + idx_bytes);
            dst[i] = in_idx ? 0xFFu : 0x00u;
        }
        return;
    }

    if (x_bytes > 0 && payload_u8 != nullptr) {
        const uint8_t* src = payload_u8 + static_cast<int64_t>(r) * p_s0;
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
                               ((reinterpret_cast<uintptr_t>(dst + off_x) & 15u) == 0u) &&
                               ((x_bytes & 15) == 0);
        if (aligned16) {
            const int n16 = x_bytes >> 4;
            for (int i = tid; i < n16; i += blockDim.x) {
                reinterpret_cast<uint4*>(dst + off_x)[i] = reinterpret_cast<const uint4*>(src)[i];
            }
        } else {
            for (int i = tid; i < x_bytes; i += blockDim.x) dst[off_x + i] = src[i];
        }
    }
    if (sf_bytes > 0 && sf_u8 != nullptr) {
        const uint8_t* src = sf_u8 + static_cast<int64_t>(r) * sf_s0;
        for (int i = tid; i < sf_bytes; i += blockDim.x) dst[off_sf + i] = src[i];
    }
    if (topk > 0 && idx_ptr != nullptr) {
        int32_t* dst_idx = reinterpret_cast<int32_t*>(dst + off_idx);
        for (int i = tid; i < topk; i += blockDim.x) {
            const int64_t off_el = static_cast<int64_t>(r) * idx_s0 + i;
            dst_idx[i] = idx_is_i64
                ? static_cast<int32_t>(reinterpret_cast<const int64_t*>(idx_ptr)[off_el])
                : reinterpret_cast<const int32_t*>(idx_ptr)[off_el];
        }
    }
    if (w_bytes > 0 && w_u8 != nullptr) {
        const uint8_t* src = w_u8 + static_cast<int64_t>(r) * w_s0;
        for (int i = tid; i < w_bytes; i += blockDim.x) dst[off_w + i] = src[i];
    }
}

__global__ void ep_route_plan_small_kernel(
    const uint8_t* __restrict__ recv_slab,
    int off_idx,
    int row_bytes,
    int N_tok,
    int topk,
    int rank,
    int n_local,
    int num_experts,
    int fill_tail,
    int32_t* __restrict__ counts_out,
    int32_t* __restrict__ total_mine_out,
    int64_t* __restrict__ mine_slots_out,
    int64_t* __restrict__ mine_tok_out
) {
    // 1 CTA processes N_slots <= 4096 with SMEM-staged local expert IDs (exact stable order, zero atomics).
    extern __shared__ int32_t smem[];
    int32_t* sh_cnt = smem;                                       // [n_local]
    int32_t* sh_off = smem + n_local;                             // [n_local]
    int16_t* sh_le = reinterpret_cast<int16_t*>(smem + 2 * n_local);  // [n_slots]
    __shared__ int sh_total;

    const int tid = threadIdx.x;
    const int n_slots = N_tok * topk;
    const int32_t my_exp_lo = rank * n_local;

    for (int e = tid; e < n_local; e += blockDim.x) {
        sh_cnt[e] = 0;
    }
    // Cooperative coalesced load once from global recv_slab into SMEM
    for (int s = tid; s < n_slots; s += blockDim.x) {
        const int t = s / topk;
        const int k = s - t * topk;
        const int32_t ex = __ldg(reinterpret_cast<const int32_t*>(
            recv_slab + static_cast<int64_t>(t) * row_bytes + off_idx + k * 4));
        const int32_t diff = ex - my_exp_lo;
        sh_le[s] = (diff >= 0 && diff < n_local) ? static_cast<int16_t>(diff) : static_cast<int16_t>(-1);
    }
    __syncthreads();

    // Pass 1: count per local expert purely in SMEM
    if (tid < n_local) {
        int cnt = 0;
        for (int s = 0; s < n_slots; ++s) {
            if (sh_le[s] == tid) ++cnt;
        }
        sh_cnt[tid] = cnt;
    }
    __syncthreads();

    if (tid == 0) {
        int running = 0;
        for (int e = 0; e < n_local; ++e) {
            sh_off[e] = running;
            running += sh_cnt[e];
            counts_out[e] = sh_cnt[e];
        }
        total_mine_out[0] = running;
        sh_total = running;
    }
    __syncthreads();

    // Pass 2: each expert writes its own consecutive segment in increasing slot order
    if (tid < n_local && sh_cnt[tid] > 0) {
        int pos = sh_off[tid];
        for (int s = 0; s < n_slots; ++s) {
            if (sh_le[s] == tid) {
                mine_slots_out[pos] = static_cast<int64_t>(s);
                mine_tok_out[pos] = static_cast<int64_t>(s / topk);
                ++pos;
            }
        }
    }
    if (fill_tail != 0) {
        for (int i = sh_total + tid; i < n_slots; i += blockDim.x) {
            mine_slots_out[i] = -1;
            mine_tok_out[i] = -1;
        }
    }
}

__global__ void ep_route_fill_tail_kernel(
    const int32_t* __restrict__ total_mine_out,
    int n_slots,
    int64_t* __restrict__ mine_slots_out,
    int64_t* __restrict__ mine_tok_out
) {
    const int tot = total_mine_out[0];
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int stride = static_cast<int>(gridDim.x) * blockDim.x;
    for (int i = tot + idx; i < n_slots; i += stride) {
        mine_slots_out[i] = -1;
        mine_tok_out[i] = -1;
    }
}

__global__ void ep_route_count_large_kernel(
    const uint8_t* __restrict__ recv_slab,
    int off_idx,
    int row_bytes,
    int N_tok,
    int topk,
    int rank,
    int n_local,
    int32_t* __restrict__ block_counts  // [gridDim.x, n_local]
) {
    extern __shared__ int32_t sh_bcnt[];  // [n_local]
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_slots = N_tok * topk;
    const int my_lo = rank * n_local;
    const int my_hi = my_lo + n_local;

    for (int e = tid; e < n_local; e += blockDim.x) sh_bcnt[e] = 0;
    __syncthreads();

    const int chunk = (n_slots + gridDim.x - 1) / gridDim.x;
    const int s0 = bid * chunk;
    const int s1 = min(n_slots, s0 + chunk);
    for (int s = s0 + tid; s < s1; s += blockDim.x) {
        const int t = s / topk;
        const int k = s % topk;
        const int32_t ex = *reinterpret_cast<const int32_t*>(recv_slab + static_cast<int64_t>(t) * row_bytes + off_idx + k * 4);
        if (ex >= my_lo && ex < my_hi) {
            atomicAdd(&sh_bcnt[ex - my_lo], 1);
        }
    }
    __syncthreads();

    for (int e = tid; e < n_local; e += blockDim.x) {
        block_counts[bid * n_local + e] = sh_bcnt[e];
    }
}

__global__ void ep_route_scan_large_kernel(
    int32_t* __restrict__ block_counts,  // in-place becomes block_offsets [n_blocks, n_local]
    int32_t* __restrict__ counts_out,
    int32_t* __restrict__ total_mine_out,
    int n_blocks,
    int n_local
) {
    extern __shared__ int32_t sh_e[];  // [n_local]
    const int tid = threadIdx.x;
    if (tid < n_local) {
        int s = 0;
        for (int b = 0; b < n_blocks; ++b) {
            const int c = block_counts[b * n_local + tid];
            block_counts[b * n_local + tid] = s;
            s += c;
        }
        sh_e[tid] = s;
        counts_out[tid] = s;
    }
    __syncthreads();
    if (tid == 0) {
        int run = 0;
        for (int e = 0; e < n_local; ++e) {
            const int c = sh_e[e];
            sh_e[e] = run;
            run += c;
        }
        total_mine_out[0] = run;
    }
    __syncthreads();
    if (tid < n_local) {
        const int base_e = sh_e[tid];
        for (int b = 0; b < n_blocks; ++b) {
            block_counts[b * n_local + tid] += base_e;
        }
    }
}

__global__ void ep_route_scatter_large_kernel(
    const uint8_t* __restrict__ recv_slab,
    int off_idx,
    int row_bytes,
    int N_tok,
    int topk,
    int rank,
    int n_local,
    const int32_t* __restrict__ block_offsets,  // [n_blocks, n_local]
    int64_t* __restrict__ mine_slots_out,
    int64_t* __restrict__ mine_tok_out
) {
    // Cooperative 256-slot staged load in SMEM: 1 global load per slot + exact stable order per local expert.
    __shared__ int16_t sh_ex[256];
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int n_slots = N_tok * topk;
    const int32_t base_exp = rank * n_local;
    const int chunk = (n_slots + gridDim.x - 1) / gridDim.x;
    const int s0 = bid * chunk;
    const int s1 = min(n_slots, s0 + chunk);

    int pos = (tid < n_local) ? block_offsets[bid * n_local + tid] : 0;
    for (int base = s0; base < s1; base += 256) {
        if (tid < 256) {
            const int s = base + tid;
            int16_t le = -1;
            if (s < s1) {
                const int t = s / topk;
                const int k = s - t * topk;
                const int32_t ex = __ldg(reinterpret_cast<const int32_t*>(
                    recv_slab + static_cast<int64_t>(t) * row_bytes + off_idx + k * 4));
                const int32_t diff = ex - base_exp;
                if (diff >= 0 && diff < n_local) {
                    le = static_cast<int16_t>(diff);
                }
            }
            sh_ex[tid] = le;
        }
        __syncthreads();
        if (tid < n_local) {
            const int rem = s1 - base;
            const int lim = (rem < 256) ? rem : 256;
            for (int j = 0; j < lim; ++j) {
                if (sh_ex[j] == tid) {
                    const int s = base + j;
                    mine_slots_out[pos] = static_cast<int64_t>(s);
                    mine_tok_out[pos] = static_cast<int64_t>(s / topk);
                    ++pos;
                }
            }
        }
        __syncthreads();
    }
}

__global__ void ep_gather_from_slab_kernel(
    const uint8_t* __restrict__ recv_slab,
    int row_bytes,
    int off_x, int x_bytes,
    int off_sf, int sf_bytes,
    int off_w, int w_bytes, int topk,
    const int64_t* __restrict__ mine_slots,
    const int64_t* __restrict__ mine_tok,
    uint8_t* __restrict__ out_x,
    uint8_t* __restrict__ out_sf,
    uint8_t* __restrict__ out_w,
    int total_mine,
    const int32_t* __restrict__ total_mine_dev
) {
    const int i = blockIdx.x;
    const int eff = (total_mine_dev != nullptr) ? __ldg(total_mine_dev) : total_mine;
    const int tid = threadIdx.x;
    if (i >= eff) {
        if (tid == 0 && w_bytes > 0 && out_w != nullptr && i < total_mine) {
            const int elem_w = w_bytes / topk;
            uint8_t* dst = out_w + static_cast<int64_t>(i) * elem_w;
            for (int c = 0; c < elem_w; ++c) dst[c] = 0;
        }
        return;
    }
    const int64_t tok = mine_tok[i];
    const uint8_t* row = recv_slab + tok * row_bytes;

    if (x_bytes > 0 && out_x != nullptr) {
        const uint8_t* src = row + off_x;
        uint8_t* dst = out_x + static_cast<int64_t>(i) * x_bytes;
        if (((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) &&
            ((x_bytes & 15) == 0)) {
            const int n16 = x_bytes >> 4;
            for (int c = tid; c < n16; c += blockDim.x) {
                reinterpret_cast<uint4*>(dst)[c] = reinterpret_cast<const uint4*>(src)[c];
            }
        } else {
            for (int c = tid; c < x_bytes; c += blockDim.x) dst[c] = src[c];
        }
    }
    if (sf_bytes > 0 && out_sf != nullptr) {
        const uint8_t* src = row + off_sf;
        uint8_t* dst = out_sf + static_cast<int64_t>(i) * sf_bytes;
        for (int c = tid; c < sf_bytes; c += blockDim.x) dst[c] = src[c];
    }
    if (w_bytes > 0 && out_w != nullptr) {
        const int64_t slot = mine_slots[i];
        const int k = static_cast<int>(slot % topk);
        const int elem_w = w_bytes / topk;
        const uint8_t* src = row + off_w + k * elem_w;
        uint8_t* dst = out_w + static_cast<int64_t>(i) * elem_w;
        for (int c = tid; c < elem_w; c += blockDim.x) dst[c] = src[c];
    }
}

template <int VEC8>
__global__ void ep_combine_scatter_add_f32_small_v2_kernel(
    const uint16_t* __restrict__ x_bf16,
    int64_t x_s0,
    const int64_t* __restrict__ mine_tok,
    float* __restrict__ partial_all,
    int M, int N_tok, int H
) {
    // One CTA block per (col_tile, tok) -> ZERO acc[64] local-memory spill, zero atomics, barrier-safe for any M/H.
    __shared__ int16_t sh_tok[256];
    __shared__ int32_t sh_rows[256];
    __shared__ int sh_cnt;

    const int tid = threadIdx.x;
    const int tok = static_cast<int>(blockIdx.y);
    const int col_base = static_cast<int>(blockIdx.x) * blockDim.x + tid;
    const int col = VEC8 ? (col_base << 3) : col_base;
    const bool active = (col < H);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    for (int base = 0; base < M; base += 256) {
        const int rem = M - base;
        const int chunk = (rem < 256) ? rem : 256;
        for (int idx = tid; idx < chunk; idx += blockDim.x) {
            const int64_t rt = __ldg(mine_tok + base + idx);
            sh_tok[idx] = (rt >= 0 && rt < N_tok) ? static_cast<int16_t>(rt) : static_cast<int16_t>(-1);
        }
        __syncthreads();
        if (tid == 0) {
            int cnt = 0;
            for (int j = 0; j < chunk; ++j) {
                if (sh_tok[j] == tok) {
                    sh_rows[cnt++] = base + j;
                }
            }
            sh_cnt = cnt;
        }
        __syncthreads();
        const int cnt = sh_cnt;
        if (active) {
            if constexpr (VEC8) {
                const int v_off = col >> 3;
                const int64_t x_u4_s0 = x_s0 >> 3;
                const uint4* x_u4_base = reinterpret_cast<const uint4*>(x_bf16) + v_off;
                for (int k = 0; k < cnt; ++k) {
                    const uint4 u = __ldg(x_u4_base + static_cast<int64_t>(sh_rows[k]) * x_u4_s0);
                    acc0 += bf16_bits_to_f32(static_cast<uint16_t>(u.x & 0xFFFFu));
                    acc1 += bf16_bits_to_f32(static_cast<uint16_t>(u.x >> 16));
                    acc2 += bf16_bits_to_f32(static_cast<uint16_t>(u.y & 0xFFFFu));
                    acc3 += bf16_bits_to_f32(static_cast<uint16_t>(u.y >> 16));
                    acc4 += bf16_bits_to_f32(static_cast<uint16_t>(u.z & 0xFFFFu));
                    acc5 += bf16_bits_to_f32(static_cast<uint16_t>(u.z >> 16));
                    acc6 += bf16_bits_to_f32(static_cast<uint16_t>(u.w & 0xFFFFu));
                    acc7 += bf16_bits_to_f32(static_cast<uint16_t>(u.w >> 16));
                }
            } else {
                for (int k = 0; k < cnt; ++k) {
                    acc0 += bf16_bits_to_f32(__ldg(x_bf16 + static_cast<int64_t>(sh_rows[k]) * x_s0 + col));
                }
            }
        }
        __syncthreads();
    }

    if (active) {
        float* dst = partial_all + static_cast<int64_t>(tok) * H + col;
        if constexpr (VEC8) {
            float4* dst_f4 = reinterpret_cast<float4*>(dst);
            dst_f4[0] = make_float4(acc0, acc1, acc2, acc3);
            dst_f4[1] = make_float4(acc4, acc5, acc6, acc7);
        } else {
            dst[0] = acc0;
        }
    }
}

__global__ void ep_combine_scatter_add_f32_atomic_kernel(
    const uint16_t* __restrict__ x_bf16,
    int64_t x_s0,
    const int64_t* __restrict__ mine_tok,
    float* __restrict__ partial_f32,
    int M, int N_tok, int H
) {
    const int tid = threadIdx.x;
    for (int i = static_cast<int>(blockIdx.x); i < M; i += static_cast<int>(gridDim.x)) {
        const int64_t tok = __ldg(mine_tok + i);
        if (tok < 0 || tok >= N_tok) continue;
        const uint16_t* row_x = x_bf16 + static_cast<int64_t>(i) * x_s0;
        float* dst = partial_f32 + tok * H;
        if (((reinterpret_cast<uintptr_t>(row_x) & 15u) == 0u) && ((H & 7) == 0)) {
            const uint4* xv = reinterpret_cast<const uint4*>(row_x);
            const int n_vec = H >> 3;
            for (int v = tid; v < n_vec; v += blockDim.x) {
                const uint4 u = __ldg(xv + v);
                const int c = v << 3;
                atomicAdd(dst + c + 0, bf16_bits_to_f32(static_cast<uint16_t>(u.x & 0xFFFFu)));
                atomicAdd(dst + c + 1, bf16_bits_to_f32(static_cast<uint16_t>(u.x >> 16)));
                atomicAdd(dst + c + 2, bf16_bits_to_f32(static_cast<uint16_t>(u.y & 0xFFFFu)));
                atomicAdd(dst + c + 3, bf16_bits_to_f32(static_cast<uint16_t>(u.y >> 16)));
                atomicAdd(dst + c + 4, bf16_bits_to_f32(static_cast<uint16_t>(u.z & 0xFFFFu)));
                atomicAdd(dst + c + 5, bf16_bits_to_f32(static_cast<uint16_t>(u.z >> 16)));
                atomicAdd(dst + c + 6, bf16_bits_to_f32(static_cast<uint16_t>(u.w & 0xFFFFu)));
                atomicAdd(dst + c + 7, bf16_bits_to_f32(static_cast<uint16_t>(u.w >> 16)));
            }
        } else {
            for (int c = tid; c < H; c += blockDim.x) {
                atomicAdd(dst + c, bf16_bits_to_f32(__ldg(row_x + c)));
            }
        }
    }
}

__global__ void cast_f32_to_bf16_vec_kernel(
    const float* __restrict__ src_f32,
    uint16_t* __restrict__ dst_bf16,
    int64_t n_elems,
    int use_vec4
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    if (use_vec4) {
        const int64_t n_vec = n_elems >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(src_f32);
        uint2* d2 = reinterpret_cast<uint2*>(dst_bf16);
        for (int64_t i = idx; i < n_vec; i += stride) {
            const float4 v = __ldg(s4 + i);
            d2[i] = make_uint2(pack_bf16_pair(v.x, v.y), pack_bf16_pair(v.z, v.w));
        }
    } else {
        for (int64_t i = idx; i < n_elems; i += stride) {
            dst_bf16[i] = f32_to_bf16_bits(__ldg(src_f32 + i));
        }
    }
}

__global__ void ep_combine_finalize_bf16_kernel(
    const void* __restrict__ my_out,
    int my_is_bf16,
    const uint16_t* __restrict__ bias_bf16,
    uint16_t* __restrict__ out_bf16,
    int64_t o_s0,
    int n, int H
) {
    const int r = blockIdx.y;
    const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (r >= n || col >= H) return;
    const int64_t src_idx = static_cast<int64_t>(r) * H + col;
    float v = my_is_bf16
        ? bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(my_out) + src_idx))
        : __ldg(reinterpret_cast<const float*>(my_out) + src_idx);
    if (bias_bf16 != nullptr) {
        v += bf16_bits_to_f32(__ldg(bias_bf16 + src_idx));
    }
    out_bf16[static_cast<int64_t>(r) * o_s0 + col] = f32_to_bf16_bits(v);
}

// ---------------------------------------------------------------------------
// 11. mp31_q_norm_rope_bf16 (D <= 1024, optional weightless rmsnorm + rope)
// ---------------------------------------------------------------------------
__global__ void q_norm_rope_bf16_kernel(
    const uint16_t* __restrict__ q_in,
    int64_t q_st, int64_t q_sh,
    const void* __restrict__ pos_ptr, int pos_is_i64,
    const void* __restrict__ cs_ptr, int64_t cs_s0, int cs_is_bf16,
    uint16_t* __restrict__ out_bf16,
    int64_t o_st, int64_t o_sh,
    int T, int H, int D, int rope_dim,
    int do_norm, float eps, int is_neox, int conjugate
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    if (t >= T || h >= H) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sh_x[1024];
    __shared__ float sh_warp[8];
    __shared__ float sh_cs[256];

    const uint16_t* row_in = q_in + static_cast<int64_t>(t) * q_st + static_cast<int64_t>(h) * q_sh;
    float sq = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = bf16_bits_to_f32(__ldg(row_in + i));
        sh_x[i] = v;
        sq += v * v;
    }

    if (do_norm) {
        sq = warp_reduce_sum(sq);
        if (lane == 0) sh_warp[warp] = sq;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            for (int w = 0; w < 8; ++w) tot += sh_warp[w];
            sh_warp[0] = rsqrtf(tot / static_cast<float>(D) + eps);
        }
        __syncthreads();
        const float rs = sh_warp[0];
        for (int i = tid; i < D; i += blockDim.x) {
            sh_x[i] = bf16_bits_to_f32(f32_to_bf16_bits(sh_x[i] * rs));
        }
    }

    const int64_t pos = pos_is_i64
        ? reinterpret_cast<const int64_t*>(pos_ptr)[t]
        : static_cast<int64_t>(reinterpret_cast<const int32_t*>(pos_ptr)[t]);
    const int half = rope_dim >> 1;
    if (cs_is_bf16) {
        const uint16_t* cs_row = reinterpret_cast<const uint16_t*>(cs_ptr) + pos * cs_s0;
        for (int i = tid; i < rope_dim; i += blockDim.x) sh_cs[i] = bf16_bits_to_f32(__ldg(cs_row + i));
    } else {
        const float* cs_row = reinterpret_cast<const float*>(cs_ptr) + pos * cs_s0;
        for (int i = tid; i < rope_dim; i += blockDim.x) sh_cs[i] = __ldg(cs_row + i);
    }
    __syncthreads();

    uint16_t* row_out = out_bf16 + static_cast<int64_t>(t) * o_st + static_cast<int64_t>(h) * o_sh;
    const int nope_d = D - rope_dim;
    for (int i = tid; i < nope_d; i += blockDim.x) {
        row_out[i] = f32_to_bf16_bits(sh_x[i]);
    }
    const float sin_sign = conjugate ? -1.0f : 1.0f;
    for (int j = tid; j < half; j += blockDim.x) {
        const float c = sh_cs[j];
        const float s = sh_cs[j + half] * sin_sign;
        const int i0 = is_neox ? (nope_d + j) : (nope_d + 2 * j);
        const int i1 = is_neox ? (nope_d + j + half) : (nope_d + 2 * j + 1);
        const float a = sh_x[i0];
        const float b = sh_x[i1];
        row_out[i0] = f32_to_bf16_bits(a * c - b * s);
        row_out[i1] = f32_to_bf16_bits(a * s + b * c);
    }
}

__global__ void q_norm_rope_d512_vec8_kernel(
    const uint16_t* __restrict__ q_in,
    int64_t q_st, int64_t q_sh,
    const void* __restrict__ pos_ptr, int pos_is_i64,
    const void* __restrict__ cs_ptr, int64_t cs_s0, int cs_is_bf16,
    uint16_t* __restrict__ out_bf16,
    int64_t o_st, int64_t o_sh,
    int T, int H, int rope_dim,
    int do_norm, float eps, int is_neox, int conjugate
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = static_cast<int>(blockIdx.y) * 8 + warp;

    __shared__ float sh_cs[64];
    if (rope_dim > 0 && tid < rope_dim) {
        const int64_t pos = pos_is_i64
            ? reinterpret_cast<const int64_t*>(pos_ptr)[t]
            : static_cast<int64_t>(reinterpret_cast<const int32_t*>(pos_ptr)[t]);
        if (cs_is_bf16) {
            sh_cs[tid] = bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(cs_ptr) + pos * cs_s0 + tid));
        } else {
            sh_cs[tid] = __ldg(reinterpret_cast<const float*>(cs_ptr) + pos * cs_s0 + tid);
        }
    }
    __syncthreads();
    if (h >= H) return;

    // Load both halves before any store for 100% in-place safety.
    const uint4* in_v4 = reinterpret_cast<const uint4*>(
        q_in + static_cast<int64_t>(t) * q_st + static_cast<int64_t>(h) * q_sh
    );
    const uint4 v0 = in_v4[lane];
    const uint4 v1 = in_v4[lane + 32];

    float a0 = bf16_bits_to_f32(static_cast<uint16_t>(v0.x & 0xFFFFu));
    float a1 = bf16_bits_to_f32(static_cast<uint16_t>(v0.x >> 16));
    float a2 = bf16_bits_to_f32(static_cast<uint16_t>(v0.y & 0xFFFFu));
    float a3 = bf16_bits_to_f32(static_cast<uint16_t>(v0.y >> 16));
    float a4 = bf16_bits_to_f32(static_cast<uint16_t>(v0.z & 0xFFFFu));
    float a5 = bf16_bits_to_f32(static_cast<uint16_t>(v0.z >> 16));
    float a6 = bf16_bits_to_f32(static_cast<uint16_t>(v0.w & 0xFFFFu));
    float a7 = bf16_bits_to_f32(static_cast<uint16_t>(v0.w >> 16));

    float b0 = bf16_bits_to_f32(static_cast<uint16_t>(v1.x & 0xFFFFu));
    float b1 = bf16_bits_to_f32(static_cast<uint16_t>(v1.x >> 16));
    float b2 = bf16_bits_to_f32(static_cast<uint16_t>(v1.y & 0xFFFFu));
    float b3 = bf16_bits_to_f32(static_cast<uint16_t>(v1.y >> 16));
    float b4 = bf16_bits_to_f32(static_cast<uint16_t>(v1.z & 0xFFFFu));
    float b5 = bf16_bits_to_f32(static_cast<uint16_t>(v1.z >> 16));
    float b6 = bf16_bits_to_f32(static_cast<uint16_t>(v1.w & 0xFFFFu));
    float b7 = bf16_bits_to_f32(static_cast<uint16_t>(v1.w >> 16));

    if (do_norm) {
        float sq = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3
                 + a4 * a4 + a5 * a5 + a6 * a6 + a7 * a7
                 + b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3
                 + b4 * b4 + b5 * b5 + b6 * b6 + b7 * b7;
        sq = warp_reduce_sum(sq);
        float rs = rsqrtf(sq * (1.0f / 512.0f) + eps);
        rs = __shfl_sync(0xFFFFFFFFu, rs, 0);
        a0 = bf16_bits_to_f32(f32_to_bf16_bits(a0 * rs));
        a1 = bf16_bits_to_f32(f32_to_bf16_bits(a1 * rs));
        a2 = bf16_bits_to_f32(f32_to_bf16_bits(a2 * rs));
        a3 = bf16_bits_to_f32(f32_to_bf16_bits(a3 * rs));
        a4 = bf16_bits_to_f32(f32_to_bf16_bits(a4 * rs));
        a5 = bf16_bits_to_f32(f32_to_bf16_bits(a5 * rs));
        a6 = bf16_bits_to_f32(f32_to_bf16_bits(a6 * rs));
        a7 = bf16_bits_to_f32(f32_to_bf16_bits(a7 * rs));
        b0 = bf16_bits_to_f32(f32_to_bf16_bits(b0 * rs));
        b1 = bf16_bits_to_f32(f32_to_bf16_bits(b1 * rs));
        b2 = bf16_bits_to_f32(f32_to_bf16_bits(b2 * rs));
        b3 = bf16_bits_to_f32(f32_to_bf16_bits(b3 * rs));
        b4 = bf16_bits_to_f32(f32_to_bf16_bits(b4 * rs));
        b5 = bf16_bits_to_f32(f32_to_bf16_bits(b5 * rs));
        b6 = bf16_bits_to_f32(f32_to_bf16_bits(b6 * rs));
        b7 = bf16_bits_to_f32(f32_to_bf16_bits(b7 * rs));
    }

    uint4* out_v4 = reinterpret_cast<uint4*>(
        out_bf16 + static_cast<int64_t>(t) * o_st + static_cast<int64_t>(h) * o_sh
    );
    out_v4[lane] = make_uint4(
        pack_bf16_pair(a0, a1),
        pack_bf16_pair(a2, a3),
        pack_bf16_pair(a4, a5),
        pack_bf16_pair(a6, a7)
    );

    if (rope_dim == 64 && lane >= 24) {
        const float sin_sign = conjugate ? -1.0f : 1.0f;
        if (is_neox) {
            const float p0 = __shfl_xor_sync(0xFF000000u, b0, 4);
            const float p1 = __shfl_xor_sync(0xFF000000u, b1, 4);
            const float p2 = __shfl_xor_sync(0xFF000000u, b2, 4);
            const float p3 = __shfl_xor_sync(0xFF000000u, b3, 4);
            const float p4 = __shfl_xor_sync(0xFF000000u, b4, 4);
            const float p5 = __shfl_xor_sync(0xFF000000u, b5, 4);
            const float p6 = __shfl_xor_sync(0xFF000000u, b6, 4);
            const float p7 = __shfl_xor_sync(0xFF000000u, b7, 4);
            const bool is_hi = (lane >= 28);
            const int j0 = (lane & 3) * 8;
            auto rot = [&](float x, float p, int j) {
                const float c = sh_cs[j];
                const float s = sh_cs[j + 32] * sin_sign;
                return is_hi ? (p * s + x * c) : (x * c - p * s);
            };
            b0 = rot(b0, p0, j0 + 0); b1 = rot(b1, p1, j0 + 1);
            b2 = rot(b2, p2, j0 + 2); b3 = rot(b3, p3, j0 + 3);
            b4 = rot(b4, p4, j0 + 4); b5 = rot(b5, p5, j0 + 5);
            b6 = rot(b6, p6, j0 + 6); b7 = rot(b7, p7, j0 + 7);
        } else {
            const int j0 = (lane - 24) * 4;
            auto rot_pair = [&](float& x, float& y, int j) {
                const float c = sh_cs[j];
                const float s = sh_cs[j + 32] * sin_sign;
                const float nx = x * c - y * s;
                const float ny = x * s + y * c;
                x = nx;
                y = ny;
            };
            rot_pair(b0, b1, j0 + 0);
            rot_pair(b2, b3, j0 + 1);
            rot_pair(b4, b5, j0 + 2);
            rot_pair(b6, b7, j0 + 3);
        }
    }

    out_v4[lane + 32] = make_uint4(
        pack_bf16_pair(b0, b1),
        pack_bf16_pair(b2, b3),
        pack_bf16_pair(b4, b5),
        pack_bf16_pair(b6, b7)
    );
}

// ---------------------------------------------------------------------------
// 12. mp31_out_rope_cast_fp8_ue8m0 (dv <= 1024, (dv & 127) == 0)
// ---------------------------------------------------------------------------
__global__ void out_rope_cast_fp8_ue8m0_kernel(
    const uint16_t* __restrict__ x_in,
    int64_t x_st, int64_t x_sh,
    const void* __restrict__ pos_ptr, int pos_is_i64,
    const void* __restrict__ cs_ptr, int64_t cs_s0, int cs_is_bf16,
    uint8_t* __restrict__ q_out,
    int64_t q_st, int64_t q_sg,
    int32_t* __restrict__ sf_out,
    int64_t sf_st, int64_t sf_sg,
    int T, int H, int n_wv_group, int dv, int rope_dim, int is_neox
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    if (t >= T || h >= H) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sh_x[1024];
    __shared__ float sh_cs[256];
    __shared__ uint8_t sh_sf[32];

    const uint16_t* row_in = x_in + static_cast<int64_t>(t) * x_st + static_cast<int64_t>(h) * x_sh;
    for (int i = tid; i < dv; i += blockDim.x) {
        sh_x[i] = bf16_bits_to_f32(__ldg(row_in + i));
    }

    const int64_t pos = pos_is_i64
        ? reinterpret_cast<const int64_t*>(pos_ptr)[t]
        : static_cast<int64_t>(reinterpret_cast<const int32_t*>(pos_ptr)[t]);
    const int half = rope_dim >> 1;
    if (cs_is_bf16) {
        const uint16_t* cs_row = reinterpret_cast<const uint16_t*>(cs_ptr) + pos * cs_s0;
        for (int i = tid; i < rope_dim; i += blockDim.x) sh_cs[i] = bf16_bits_to_f32(__ldg(cs_row + i));
    } else {
        const float* cs_row = reinterpret_cast<const float*>(cs_ptr) + pos * cs_s0;
        for (int i = tid; i < rope_dim; i += blockDim.x) sh_cs[i] = __ldg(cs_row + i);
    }
    __syncthreads();

    // Conjugate RoPE on tail [dv - rope_dim : dv] with intermediate BF16 rounding matching PyTorch
    const int nope_d = dv - rope_dim;
    for (int j = tid; j < half; j += blockDim.x) {
        const float c = sh_cs[j];
        const float s = -sh_cs[j + half];
        const int i0 = is_neox ? (nope_d + j) : (nope_d + 2 * j);
        const int i1 = is_neox ? (nope_d + j + half) : (nope_d + 2 * j + 1);
        const float a = sh_x[i0];
        const float b = sh_x[i1];
        sh_x[i0] = bf16_bits_to_f32(f32_to_bf16_bits(a * c - b * s));
        sh_x[i1] = bf16_bits_to_f32(f32_to_bf16_bits(a * s + b * c));
    }
    __syncthreads();

    const int h_per_grp = H / n_wv_group;
    const int wv_grp = h / h_per_grp;
    const int h_in_grp = h % h_per_grp;
    uint8_t* dst_q = q_out + static_cast<int64_t>(t) * q_st + static_cast<int64_t>(wv_grp) * q_sg + static_cast<int64_t>(h_in_grp) * dv;
    const int n_groups = dv >> 5;
    for (int g = warp; g < n_groups; g += 8) {
        const int col = (g << 5) + lane;
        const float val = sh_x[col];
        float am = fabsf(val);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
        const float sf_raw = fmaxf(am, 1e-12f) / 448.0f;
        int exp_i = static_cast<int>(ceilf(log2f(fmaxf(sf_raw, exp2f(-126.0f)))));
        if (exp_i < -126) exp_i = -126;
        if (exp_i > 127) exp_i = 127;
        const uint8_t sf_u8 = static_cast<uint8_t>(exp_i + 127);
        const float scale = e8m0_to_f32(sf_u8);
        float qv = val / scale;
        if (qv > 448.0f) qv = 448.0f;
        if (qv < -448.0f) qv = -448.0f;
        dst_q[col] = f32_to_e4m3fn_u8(qv);
        if (lane == 0) sh_sf[g] = sf_u8;
    }
    __syncthreads();

    const int n_words = dv >> 7;
    int32_t* dst_sf = sf_out + static_cast<int64_t>(t) * sf_st + static_cast<int64_t>(wv_grp) * sf_sg + static_cast<int64_t>(h_in_grp) * n_words;
    for (int w = tid; w < n_words; w += blockDim.x) {
        const uint32_t pack = static_cast<uint32_t>(sh_sf[w * 4 + 0])
            | (static_cast<uint32_t>(sh_sf[w * 4 + 1]) << 8)
            | (static_cast<uint32_t>(sh_sf[w * 4 + 2]) << 16)
            | (static_cast<uint32_t>(sh_sf[w * 4 + 3]) << 24);
        dst_sf[w] = static_cast<int32_t>(pack);
    }
}

__global__ void out_rope_cast_d512_vec_kernel(
    const uint16_t* __restrict__ x_in,
    int64_t x_st, int64_t x_sh,
    const void* __restrict__ pos_ptr, int pos_is_i64,
    const void* __restrict__ cs_ptr, int64_t cs_s0, int cs_is_bf16,
    uint8_t* __restrict__ q_out,
    int64_t q_st, int64_t q_sg,
    int32_t* __restrict__ sf_out,
    int64_t sf_st, int64_t sf_sg,
    int T, int H, int n_wv_group, int rope_dim, int is_neox
) {
    const int t = blockIdx.y;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = static_cast<int>(blockIdx.x) * 8 + warp;

    __shared__ float sh_cs[64];
    if (rope_dim > 0 && tid < rope_dim) {
        const int64_t pos = pos_is_i64
            ? reinterpret_cast<const int64_t*>(pos_ptr)[t]
            : static_cast<int64_t>(reinterpret_cast<const int32_t*>(pos_ptr)[t]);
        if (cs_is_bf16) {
            sh_cs[tid] = bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(cs_ptr) + pos * cs_s0 + tid));
        } else {
            sh_cs[tid] = __ldg(reinterpret_cast<const float*>(cs_ptr) + pos * cs_s0 + tid);
        }
    }
    __syncthreads();
    if (h >= H) return;

    const int h_per_grp = H / n_wv_group;
    const int wv_grp = (h_per_grp == 1) ? h : (h / h_per_grp);
    const int h_in_grp = (h_per_grp == 1) ? 0 : (h % h_per_grp);
    const uint4* in_v4 = reinterpret_cast<const uint4*>(
        x_in + static_cast<int64_t>(t) * x_st + static_cast<int64_t>(h) * x_sh
    );
    const uint4 va = in_v4[lane * 2 + 0];
    const uint4 vb = in_v4[lane * 2 + 1];
    float f[16];
    f[0]  = bf16_bits_to_f32(static_cast<uint16_t>(va.x & 0xFFFFu));
    f[1]  = bf16_bits_to_f32(static_cast<uint16_t>(va.x >> 16));
    f[2]  = bf16_bits_to_f32(static_cast<uint16_t>(va.y & 0xFFFFu));
    f[3]  = bf16_bits_to_f32(static_cast<uint16_t>(va.y >> 16));
    f[4]  = bf16_bits_to_f32(static_cast<uint16_t>(va.z & 0xFFFFu));
    f[5]  = bf16_bits_to_f32(static_cast<uint16_t>(va.z >> 16));
    f[6]  = bf16_bits_to_f32(static_cast<uint16_t>(va.w & 0xFFFFu));
    f[7]  = bf16_bits_to_f32(static_cast<uint16_t>(va.w >> 16));
    f[8]  = bf16_bits_to_f32(static_cast<uint16_t>(vb.x & 0xFFFFu));
    f[9]  = bf16_bits_to_f32(static_cast<uint16_t>(vb.x >> 16));
    f[10] = bf16_bits_to_f32(static_cast<uint16_t>(vb.y & 0xFFFFu));
    f[11] = bf16_bits_to_f32(static_cast<uint16_t>(vb.y >> 16));
    f[12] = bf16_bits_to_f32(static_cast<uint16_t>(vb.z & 0xFFFFu));
    f[13] = bf16_bits_to_f32(static_cast<uint16_t>(vb.z >> 16));
    f[14] = bf16_bits_to_f32(static_cast<uint16_t>(vb.w & 0xFFFFu));
    f[15] = bf16_bits_to_f32(static_cast<uint16_t>(vb.w >> 16));

    if (rope_dim == 64 && lane >= 28) {
        if (is_neox) {
            const bool hi = (lane >= 30);
            const int j0 = (lane & 1) * 16;
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const float p = __shfl_xor_sync(0xF0000000u, f[k], 2);
                const float c = sh_cs[j0 + k];
                const float s = -sh_cs[j0 + k + 32];
                f[k] = bf16_bits_to_f32(f32_to_bf16_bits(hi ? (p * s + f[k] * c) : (f[k] * c - p * s)));
            }
        } else {
            const int j0 = (lane - 28) * 8;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float a = f[2 * k];
                const float b = f[2 * k + 1];
                const float c = sh_cs[j0 + k];
                const float s = -sh_cs[j0 + k + 32];
                f[2 * k]     = bf16_bits_to_f32(f32_to_bf16_bits(a * c - b * s));
                f[2 * k + 1] = bf16_bits_to_f32(f32_to_bf16_bits(a * s + b * c));
            }
        }
    }

    float am = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k) am = fmaxf(am, fabsf(f[k]));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
    float inv_sc;
    const uint8_t sf_u8 = amax_to_ue8m0_fast(am, 1e-12f, inv_sc);

    uint4 out_q_val;
    out_q_val.x = f32x4_to_e4m3fn_u32(f[0]  * inv_sc, f[1]  * inv_sc, f[2]  * inv_sc, f[3]  * inv_sc);
    out_q_val.y = f32x4_to_e4m3fn_u32(f[4]  * inv_sc, f[5]  * inv_sc, f[6]  * inv_sc, f[7]  * inv_sc);
    out_q_val.z = f32x4_to_e4m3fn_u32(f[8]  * inv_sc, f[9]  * inv_sc, f[10] * inv_sc, f[11] * inv_sc);
    out_q_val.w = f32x4_to_e4m3fn_u32(f[12] * inv_sc, f[13] * inv_sc, f[14] * inv_sc, f[15] * inv_sc);
    uint4* out_q_v4 = reinterpret_cast<uint4*>(
        q_out + static_cast<int64_t>(t) * q_st + static_cast<int64_t>(wv_grp) * q_sg + static_cast<int64_t>(h_in_grp) * 512
    );
    out_q_v4[lane] = out_q_val;

    const uint32_t s0 = static_cast<uint32_t>(sf_u8);
    const uint32_t s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 2);
    const uint32_t s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 4);
    const uint32_t s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 6);
    if ((lane & 7) == 0) {
        int32_t* dst_sf = sf_out + static_cast<int64_t>(t) * sf_st
                        + static_cast<int64_t>(wv_grp) * sf_sg
                        + static_cast<int64_t>(h_in_grp) * 4;
        dst_sf[lane >> 3] = static_cast<int32_t>(s0 | (s1 << 8) | (s2 << 16) | (s3 << 24));
    }
}

// ---------------------------------------------------------------------------
// 13. mp31_mhc_post_fwd (M <= 8)
// ---------------------------------------------------------------------------
__global__ void mhc_post_fwd_kernel(
    const uint16_t* __restrict__ x_bf16, int64_t x_s0,
    const uint16_t* __restrict__ res_bf16, int64_t r_s0, int64_t r_s1,
    const void* __restrict__ pm_ptr, int64_t pm_s0, int64_t pm_s1, int pm_is_bf16,
    const void* __restrict__ cr_ptr, int64_t cr_s0, int64_t cr_s1, int64_t cr_s2, int cr_is_bf16,
    uint16_t* __restrict__ out_bf16, int64_t o_s0, int64_t o_s1,
    int T, int M, int D
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    __shared__ float sh_pm[8];
    __shared__ float sh_cr[64];

    if (tid < M) {
        if (pm_is_bf16) sh_pm[tid] = bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(pm_ptr) + static_cast<int64_t>(t) * pm_s0 + tid * pm_s1));
        else sh_pm[tid] = __ldg(reinterpret_cast<const float*>(pm_ptr) + static_cast<int64_t>(t) * pm_s0 + tid * pm_s1);
    }
    if (tid < M * M) {
        const int k = tid / M;
        const int m = tid % M;
        if (cr_is_bf16) sh_cr[k * 8 + m] = bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(cr_ptr) + static_cast<int64_t>(t) * cr_s0 + k * cr_s1 + m * cr_s2));
        else sh_cr[k * 8 + m] = __ldg(reinterpret_cast<const float*>(cr_ptr) + static_cast<int64_t>(t) * cr_s0 + k * cr_s1 + m * cr_s2);
    }
    __syncthreads();

    const int d_base = static_cast<int>(blockIdx.y) * blockDim.x + tid;
    if (d_base >= D) return;
    const float xv = bf16_bits_to_f32(__ldg(x_bf16 + static_cast<int64_t>(t) * x_s0 + d_base));
    float rv[8];
    for (int k = 0; k < M; ++k) {
        rv[k] = bf16_bits_to_f32(__ldg(res_bf16 + static_cast<int64_t>(t) * r_s0 + static_cast<int64_t>(k) * r_s1 + d_base));
    }
    for (int m = 0; m < M; ++m) {
        float acc = xv * sh_pm[m];
        for (int k = 0; k < M; ++k) {
            acc = fmaf(sh_cr[k * 8 + m], rv[k], acc);
        }
        out_bf16[static_cast<int64_t>(t) * o_s0 + static_cast<int64_t>(m) * o_s1 + d_base] = f32_to_bf16_bits(acc);
    }
}

__global__ void mhc_post_fwd_m4_vec8_kernel(
    const uint16_t* __restrict__ x_bf16, int64_t x_s0,
    const uint16_t* __restrict__ res_bf16, int64_t r_s0, int64_t r_s1,
    const void* __restrict__ pm_ptr, int64_t pm_s0, int64_t pm_s1, int pm_is_bf16,
    const void* __restrict__ cr_ptr, int64_t cr_s0, int64_t cr_s1, int64_t cr_s2, int cr_is_bf16,
    uint16_t* __restrict__ out_bf16, int64_t o_s0, int64_t o_s1,
    int T, int D
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    __shared__ float sh_pm[4];
    __shared__ float sh_cr[16];

    if (tid < 4) {
        sh_pm[tid] = pm_is_bf16
            ? bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(pm_ptr) + static_cast<int64_t>(t) * pm_s0 + tid * pm_s1))
            : __ldg(reinterpret_cast<const float*>(pm_ptr) + static_cast<int64_t>(t) * pm_s0 + tid * pm_s1);
    }
    if (tid < 16) {
        const int k = tid >> 2;
        const int m = tid & 3;
        sh_cr[tid] = cr_is_bf16
            ? bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(cr_ptr) + static_cast<int64_t>(t) * cr_s0 + k * cr_s1 + m * cr_s2))
            : __ldg(reinterpret_cast<const float*>(cr_ptr) + static_cast<int64_t>(t) * cr_s0 + k * cr_s1 + m * cr_s2);
    }
    __syncthreads();

    const int v_idx = static_cast<int>(blockIdx.y) * blockDim.x + tid;
    if ((v_idx << 3) >= D) return;

    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_bf16 + static_cast<int64_t>(t) * x_s0) + v_idx);
    uint4 rv[4];
    const uint16_t* r_base = res_bf16 + static_cast<int64_t>(t) * r_s0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        rv[k] = __ldg(reinterpret_cast<const uint4*>(r_base + static_cast<int64_t>(k) * r_s1) + v_idx);
    }

    float xf[8];
    xf[0] = bf16_bits_to_f32(static_cast<uint16_t>(xv.x & 0xFFFFu));
    xf[1] = bf16_bits_to_f32(static_cast<uint16_t>(xv.x >> 16));
    xf[2] = bf16_bits_to_f32(static_cast<uint16_t>(xv.y & 0xFFFFu));
    xf[3] = bf16_bits_to_f32(static_cast<uint16_t>(xv.y >> 16));
    xf[4] = bf16_bits_to_f32(static_cast<uint16_t>(xv.z & 0xFFFFu));
    xf[5] = bf16_bits_to_f32(static_cast<uint16_t>(xv.z >> 16));
    xf[6] = bf16_bits_to_f32(static_cast<uint16_t>(xv.w & 0xFFFFu));
    xf[7] = bf16_bits_to_f32(static_cast<uint16_t>(xv.w >> 16));

    float rf[4][8];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        rf[k][0] = bf16_bits_to_f32(static_cast<uint16_t>(rv[k].x & 0xFFFFu));
        rf[k][1] = bf16_bits_to_f32(static_cast<uint16_t>(rv[k].x >> 16));
        rf[k][2] = bf16_bits_to_f32(static_cast<uint16_t>(rv[k].y & 0xFFFFu));
        rf[k][3] = bf16_bits_to_f32(static_cast<uint16_t>(rv[k].y >> 16));
        rf[k][4] = bf16_bits_to_f32(static_cast<uint16_t>(rv[k].z & 0xFFFFu));
        rf[k][5] = bf16_bits_to_f32(static_cast<uint16_t>(rv[k].z >> 16));
        rf[k][6] = bf16_bits_to_f32(static_cast<uint16_t>(rv[k].w & 0xFFFFu));
        rf[k][7] = bf16_bits_to_f32(static_cast<uint16_t>(rv[k].w >> 16));
    }

    uint16_t* o_base = out_bf16 + static_cast<int64_t>(t) * o_s0;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const float pm_v = sh_pm[m];
        const float c0 = sh_cr[0 * 4 + m];
        const float c1 = sh_cr[1 * 4 + m];
        const float c2 = sh_cr[2 * 4 + m];
        const float c3 = sh_cr[3 * 4 + m];
        float acc[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float a = xf[j] * pm_v;
            a = fmaf(c0, rf[0][j], a);
            a = fmaf(c1, rf[1][j], a);
            a = fmaf(c2, rf[2][j], a);
            a = fmaf(c3, rf[3][j], a);
            acc[j] = a;
        }
        uint4 ov;
        ov.x = pack_bf16_pair(acc[0], acc[1]);
        ov.y = pack_bf16_pair(acc[2], acc[3]);
        ov.z = pack_bf16_pair(acc[4], acc[5]);
        ov.w = pack_bf16_pair(acc[6], acc[7]);
        reinterpret_cast<uint4*>(o_base + static_cast<int64_t>(m) * o_s1)[v_idx] = ov;
    }
}

__global__ void dequant_fp8_transpose01_bf16_kernel(
    const uint8_t* __restrict__ q_in, int64_t q_st, int64_t q_sh,
    const uint8_t* __restrict__ sf_in, int64_t sf_st_bytes, int64_t sf_sh_bytes,
    uint16_t* __restrict__ out_bf16,
    int T, int H, int D
) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d_base = (static_cast<int>(blockIdx.z) * blockDim.x + threadIdx.x) * 8;
    if (t >= T || h >= H || d_base >= D) return;

    const uint2 qv = *reinterpret_cast<const uint2*>(
        q_in + static_cast<int64_t>(t) * q_st + static_cast<int64_t>(h) * q_sh + d_base
    );
    const uint8_t sf_u8 = sf_in[
        static_cast<int64_t>(t) * sf_st_bytes
        + static_cast<int64_t>(h) * sf_sh_bytes
        + (d_base >> 5)
    ];
    const float sc = e8m0_to_f32(sf_u8);
    auto dec2 = [&](uint32_t pair) -> uint32_t {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
        const __half2_raw h2r = __musa_cvt_fp8x2_to_halfraw2(static_cast<__mt_fp8x2_storage_t>(pair), __MT_E4M3);
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2r));
        return pack_bf16_pair(f2.x * sc, f2.y * sc);
#else
        const float v0 = e4m3fn_u8_to_f32(static_cast<uint8_t>(pair & 0xFFu));
        const float v1 = e4m3fn_u8_to_f32(static_cast<uint8_t>((pair >> 8) & 0xFFu));
        return pack_bf16_pair(v0 * sc, v1 * sc);
#endif
    };
    uint4 ov;
    ov.x = dec2(qv.x & 0xFFFFu);
    ov.y = dec2(qv.x >> 16);
    ov.z = dec2(qv.y & 0xFFFFu);
    ov.w = dec2(qv.y >> 16);
    *reinterpret_cast<uint4*>(
        out_bf16 + (static_cast<int64_t>(h) * T + t) * D + d_base
    ) = ov;
}

__global__ void transpose01_cast_fp8_ue8m0_kernel(
    const uint16_t* __restrict__ in_bf16,
    uint8_t* __restrict__ out_q, int64_t q_st, int64_t q_sh,
    int32_t* __restrict__ out_sf, int64_t sf_st, int64_t sf_sh, int64_t sf_sb,
    int T, int H, int D, float amax_min
) {
    const int tid = threadIdx.x;
    const int hwarp = tid >> 4;
    const int hlane = tid & 15;
    const int t = static_cast<int>(blockIdx.x) * 16 + hwarp;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    if (h >= H || (b << 7) >= D) return;

    const int d0 = (b << 7) + hlane * 8;
    const bool active = (t < T);
    const uint4 v = active
        ? *reinterpret_cast<const uint4*>(in_bf16 + (static_cast<int64_t>(h) * T + t) * D + d0)
        : make_uint4(0u, 0u, 0u, 0u);
    const float x0 = bf16_bits_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu));
    const float x1 = bf16_bits_to_f32(static_cast<uint16_t>(v.x >> 16));
    const float x2 = bf16_bits_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu));
    const float x3 = bf16_bits_to_f32(static_cast<uint16_t>(v.y >> 16));
    const float x4 = bf16_bits_to_f32(static_cast<uint16_t>(v.z & 0xFFFFu));
    const float x5 = bf16_bits_to_f32(static_cast<uint16_t>(v.z >> 16));
    const float x6 = bf16_bits_to_f32(static_cast<uint16_t>(v.w & 0xFFFFu));
    const float x7 = bf16_bits_to_f32(static_cast<uint16_t>(v.w >> 16));

    float am = fmaxf(
        fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))),
        fmaxf(fmaxf(fabsf(x4), fabsf(x5)), fmaxf(fabsf(x6), fabsf(x7)))
    );
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xFFFFFFFFu, am, 2));
    float inv_sc;
    const uint8_t sf_u8 = amax_to_ue8m0_fast(am, amax_min, inv_sc);
    const uint32_t lo = f32x4_to_e4m3fn_u32(x0 * inv_sc, x1 * inv_sc, x2 * inv_sc, x3 * inv_sc);
    const uint32_t hi = f32x4_to_e4m3fn_u32(x4 * inv_sc, x5 * inv_sc, x6 * inv_sc, x7 * inv_sc);
    if (active) {
        *reinterpret_cast<uint2*>(
            out_q + static_cast<int64_t>(t) * q_st + static_cast<int64_t>(h) * q_sh + d0
        ) = make_uint2(lo, hi);
    }
    const uint32_t s0 = static_cast<uint32_t>(sf_u8);
    const uint32_t s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 4);
    const uint32_t s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 8);
    const uint32_t s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 12);
    if (active && hlane == 0) {
        out_sf[static_cast<int64_t>(t) * sf_st + static_cast<int64_t>(h) * sf_sh + static_cast<int64_t>(b) * sf_sb] =
            static_cast<int32_t>(s0 | (s1 << 8) | (s2 << 16) | (s3 << 24));
    }
}

// ---------------------------------------------------------------------------
// 14. mp31_mhc_pre_apply_mix (M <= 8)
// ---------------------------------------------------------------------------
__global__ void mhc_pre_apply_mix_kernel(
    const uint16_t* __restrict__ x_bf16, int64_t x_s0, int64_t x_s1,
    const void* __restrict__ mix_ptr, int64_t m_s0, int64_t m_s1, int mix_is_bf16,
    uint16_t* __restrict__ out_bf16, int64_t o_s0,
    int T, int M, int D, int use_vec
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    __shared__ float sh_mix[8];
    if (tid < M) {
        if (mix_is_bf16) sh_mix[tid] = bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(mix_ptr) + static_cast<int64_t>(t) * m_s0 + tid * m_s1));
        else sh_mix[tid] = __ldg(reinterpret_cast<const float*>(mix_ptr) + static_cast<int64_t>(t) * m_s0 + tid * m_s1);
    }
    __syncthreads();

    if (use_vec) {
        const int v_idx = static_cast<int>(blockIdx.y) * blockDim.x + tid;
        if ((v_idx << 3) >= D) return;
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int m = 0; m < M; ++m) {
            const float w = sh_mix[m];
            const uint4* xp = reinterpret_cast<const uint4*>(x_bf16 + static_cast<int64_t>(t) * x_s0 + static_cast<int64_t>(m) * x_s1);
            const uint4 u = __ldg(xp + v_idx);
            acc[0] = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(u.x & 0xFFFFu)), w, acc[0]);
            acc[1] = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(u.x >> 16)), w, acc[1]);
            acc[2] = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(u.y & 0xFFFFu)), w, acc[2]);
            acc[3] = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(u.y >> 16)), w, acc[3]);
            acc[4] = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(u.z & 0xFFFFu)), w, acc[4]);
            acc[5] = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(u.z >> 16)), w, acc[5]);
            acc[6] = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(u.w & 0xFFFFu)), w, acc[6]);
            acc[7] = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(u.w >> 16)), w, acc[7]);
        }
        uint4* op = reinterpret_cast<uint4*>(out_bf16 + static_cast<int64_t>(t) * o_s0);
        op[v_idx] = make_uint4(
            pack_bf16_pair(acc[0], acc[1]),
            pack_bf16_pair(acc[2], acc[3]),
            pack_bf16_pair(acc[4], acc[5]),
            pack_bf16_pair(acc[6], acc[7])
        );
    } else {
        const int d = static_cast<int>(blockIdx.y) * blockDim.x + tid;
        if (d >= D) return;
        float acc = 0.0f;
        for (int m = 0; m < M; ++m) {
            const float xv = bf16_bits_to_f32(__ldg(x_bf16 + static_cast<int64_t>(t) * x_s0 + static_cast<int64_t>(m) * x_s1 + d));
            acc = fmaf(xv, sh_mix[m], acc);
        }
        out_bf16[static_cast<int64_t>(t) * o_s0 + d] = f32_to_bf16_bits(acc);
    }
}

// ---------------------------------------------------------------------------
// 15. mp31_hc_prenorm_gemm (exact K-split a @ b.T + sum(a*a), N <= 32)
// ---------------------------------------------------------------------------
__global__ void hc_prenorm_gemm_kernel(
    const void* __restrict__ a_ptr, int a_is_bf16, int64_t a_st,
    const void* __restrict__ b_ptr, int b_is_bf16, int64_t b_sn,
    float* __restrict__ out_mul, int64_t om_ss, int64_t om_st, int64_t om_sn,
    float* __restrict__ sqr_sum, int64_t sq_ss, int64_t sq_st,
    int T, int N, int K, int splits, int use_vec_a, int use_vec_b
) {
    const int t = blockIdx.x;
    const int s = blockIdx.y;
    if (t >= T || s >= splits) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int k_start = static_cast<int>((static_cast<int64_t>(s) * K) / splits);
    const int k_end = static_cast<int>((static_cast<int64_t>(s + 1) * K) / splits);

    float acc[32];
    for (int n = 0; n < N; ++n) acc[n] = 0.0f;
    float sq = 0.0f;

    if (use_vec_a && (k_start & 7) == 0 && ((k_end - k_start) & 7) == 0) {
        const uint4* a_u4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(a_ptr) + static_cast<int64_t>(t) * a_st);
        const int v_start = k_start >> 3;
        const int v_end = k_end >> 3;
        for (int v = v_start + tid; v < v_end; v += blockDim.x) {
            const uint4 av = __ldg(a_u4 + v);
            const float x0 = bf16_bits_to_f32(static_cast<uint16_t>(av.x & 0xFFFFu));
            const float x1 = bf16_bits_to_f32(static_cast<uint16_t>(av.x >> 16));
            const float x2 = bf16_bits_to_f32(static_cast<uint16_t>(av.y & 0xFFFFu));
            const float x3 = bf16_bits_to_f32(static_cast<uint16_t>(av.y >> 16));
            const float x4 = bf16_bits_to_f32(static_cast<uint16_t>(av.z & 0xFFFFu));
            const float x5 = bf16_bits_to_f32(static_cast<uint16_t>(av.z >> 16));
            const float x6 = bf16_bits_to_f32(static_cast<uint16_t>(av.w & 0xFFFFu));
            const float x7 = bf16_bits_to_f32(static_cast<uint16_t>(av.w >> 16));
            sq += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7;
            if (use_vec_b) {
                for (int n = 0; n < N; ++n) {
                    const uint4* b_u4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(b_ptr) + static_cast<int64_t>(n) * b_sn);
                    const uint4 bv = __ldg(b_u4 + v);
                    float d = fmaf(x0, bf16_bits_to_f32(static_cast<uint16_t>(bv.x & 0xFFFFu)), 0.0f);
                    d = fmaf(x1, bf16_bits_to_f32(static_cast<uint16_t>(bv.x >> 16)), d);
                    d = fmaf(x2, bf16_bits_to_f32(static_cast<uint16_t>(bv.y & 0xFFFFu)), d);
                    d = fmaf(x3, bf16_bits_to_f32(static_cast<uint16_t>(bv.y >> 16)), d);
                    d = fmaf(x4, bf16_bits_to_f32(static_cast<uint16_t>(bv.z & 0xFFFFu)), d);
                    d = fmaf(x5, bf16_bits_to_f32(static_cast<uint16_t>(bv.z >> 16)), d);
                    d = fmaf(x6, bf16_bits_to_f32(static_cast<uint16_t>(bv.w & 0xFFFFu)), d);
                    d = fmaf(x7, bf16_bits_to_f32(static_cast<uint16_t>(bv.w >> 16)), d);
                    acc[n] += d;
                }
            } else if (b_is_bf16) {
                const int k0 = v << 3;
                for (int n = 0; n < N; ++n) {
                    const uint16_t* br = reinterpret_cast<const uint16_t*>(b_ptr) + static_cast<int64_t>(n) * b_sn + k0;
                    acc[n] += x0 * bf16_bits_to_f32(__ldg(br + 0)) + x1 * bf16_bits_to_f32(__ldg(br + 1))
                            + x2 * bf16_bits_to_f32(__ldg(br + 2)) + x3 * bf16_bits_to_f32(__ldg(br + 3))
                            + x4 * bf16_bits_to_f32(__ldg(br + 4)) + x5 * bf16_bits_to_f32(__ldg(br + 5))
                            + x6 * bf16_bits_to_f32(__ldg(br + 6)) + x7 * bf16_bits_to_f32(__ldg(br + 7));
                }
            } else if (((reinterpret_cast<uintptr_t>(b_ptr) & 15u) == 0u) && ((b_sn & 3) == 0)) {
                const int v8 = v << 1;
                for (int n = 0; n < N; ++n) {
                    const float4* b_f4 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(b_ptr) + static_cast<int64_t>(n) * b_sn);
                    const float4 bv0 = __ldg(b_f4 + v8);
                    const float4 bv1 = __ldg(b_f4 + v8 + 1);
                    float d = fmaf(x0, bv0.x, 0.0f);
                    d = fmaf(x1, bv0.y, d);
                    d = fmaf(x2, bv0.z, d);
                    d = fmaf(x3, bv0.w, d);
                    d = fmaf(x4, bv1.x, d);
                    d = fmaf(x5, bv1.y, d);
                    d = fmaf(x6, bv1.z, d);
                    d = fmaf(x7, bv1.w, d);
                    acc[n] += d;
                }
            } else {
                const int k0 = v << 3;
                for (int n = 0; n < N; ++n) {
                    const float* br = reinterpret_cast<const float*>(b_ptr) + static_cast<int64_t>(n) * b_sn + k0;
                    acc[n] += x0 * __ldg(br + 0) + x1 * __ldg(br + 1) + x2 * __ldg(br + 2) + x3 * __ldg(br + 3)
                            + x4 * __ldg(br + 4) + x5 * __ldg(br + 5) + x6 * __ldg(br + 6) + x7 * __ldg(br + 7);
                }
            }
        }
    } else {
        for (int k = k_start + tid; k < k_end; k += blockDim.x) {
            const float xv = a_is_bf16
                ? bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(a_ptr) + static_cast<int64_t>(t) * a_st + k))
                : __ldg(reinterpret_cast<const float*>(a_ptr) + static_cast<int64_t>(t) * a_st + k);
            sq += xv * xv;
            for (int n = 0; n < N; ++n) {
                const float bv = b_is_bf16
                    ? bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(b_ptr) + static_cast<int64_t>(n) * b_sn + k))
                    : __ldg(reinterpret_cast<const float*>(b_ptr) + static_cast<int64_t>(n) * b_sn + k);
                acc[n] = fmaf(xv, bv, acc[n]);
            }
        }
    }

    __shared__ float sh_sq[8];
    __shared__ float sh_mul[8][32];
    sq = warp_reduce_sum(sq);
    if (lane == 0) sh_sq[warp] = sq;
    for (int n = 0; n < N; ++n) {
        const float wv = warp_reduce_sum(acc[n]);
        if (lane == 0) sh_mul[warp][n] = wv;
    }
    __syncthreads();

    if (tid == 0) {
        float tot_sq = 0.0f;
        for (int w = 0; w < 8; ++w) tot_sq += sh_sq[w];
        sqr_sum[static_cast<int64_t>(s) * sq_ss + static_cast<int64_t>(t) * sq_st] = tot_sq;
    }
    if (tid < N) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sh_mul[w][tid];
        out_mul[static_cast<int64_t>(s) * om_ss + static_cast<int64_t>(t) * om_st + static_cast<int64_t>(tid) * om_sn] = tot;
    }
}

__global__ void hc_row_sqrsum_kernel(
    const void* __restrict__ a_ptr, int a_is_bf16, int64_t a_st,
    float* __restrict__ sqr_sum, int64_t sq_st,
    int T, int K, int use_vec
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float sq = 0.0f;
    if (use_vec) {
        const uint4* a_u4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(a_ptr) + static_cast<int64_t>(t) * a_st);
        const int n_vec = K >> 3;
        for (int v = tid; v < n_vec; v += blockDim.x) {
            const uint4 av = __ldg(a_u4 + v);
            const float x0 = bf16_bits_to_f32(static_cast<uint16_t>(av.x & 0xFFFFu));
            const float x1 = bf16_bits_to_f32(static_cast<uint16_t>(av.x >> 16));
            const float x2 = bf16_bits_to_f32(static_cast<uint16_t>(av.y & 0xFFFFu));
            const float x3 = bf16_bits_to_f32(static_cast<uint16_t>(av.y >> 16));
            const float x4 = bf16_bits_to_f32(static_cast<uint16_t>(av.z & 0xFFFFu));
            const float x5 = bf16_bits_to_f32(static_cast<uint16_t>(av.z >> 16));
            const float x6 = bf16_bits_to_f32(static_cast<uint16_t>(av.w & 0xFFFFu));
            const float x7 = bf16_bits_to_f32(static_cast<uint16_t>(av.w >> 16));
            sq += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7;
        }
    } else {
        for (int k = tid; k < K; k += blockDim.x) {
            const float xv = a_is_bf16
                ? bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(a_ptr) + static_cast<int64_t>(t) * a_st + k))
                : __ldg(reinterpret_cast<const float*>(a_ptr) + static_cast<int64_t>(t) * a_st + k);
            sq += xv * xv;
        }
    }
    __shared__ float sh_sq[8];
    sq = warp_reduce_sum(sq);
    if (lane == 0) sh_sq[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sh_sq[w];
        sqr_sum[static_cast<int64_t>(t) * sq_st] = tot;
    }
}

// ---------------------------------------------------------------------------
// 16. mp31_mhc_reduce_rmsnorm (supports arbitrary G <= 8, N <= 64)
// ---------------------------------------------------------------------------
__global__ void mhc_reduce_rmsnorm_kernel(
    const void* __restrict__ mul_spl, int ms_is_bf16,
    int64_t ms_ss, int64_t ms_st, int64_t ms_sg, int64_t ms_sn,
    const void* __restrict__ sq_spl, int ss_is_bf16,
    int64_t ss_ss, int64_t ss_st, int64_t ss_sg,
    void* __restrict__ out_mul, int om_is_bf16, int64_t om_st, int64_t om_sg, int64_t om_sn,
    void* __restrict__ out_sq, int osq_is_bf16, int64_t osq_st, int64_t osq_sg,
    void* __restrict__ out_final, int of_is_bf16, int64_t of_st, int64_t of_sn,
    int T, int G, int N, int n_splits, float rms_group_size, float rms_eps
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;

    __shared__ float sh_acc[8][64];
    for (int g = 0; g < G; ++g) {
        if (tid < N) sh_acc[g][tid] = 0.0f;
    }
    __syncthreads();

    for (int idx = tid; idx < G * N; idx += blockDim.x) {
        const int g = idx / N;
        const int n = idx % N;
        float acc = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            const int64_t off = static_cast<int64_t>(s) * ms_ss + static_cast<int64_t>(t) * ms_st + static_cast<int64_t>(g) * ms_sg + static_cast<int64_t>(n) * ms_sn;
            acc += ms_is_bf16 ? bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(mul_spl) + off))
                              : __ldg(reinterpret_cast<const float*>(mul_spl) + off);
        }
        const int64_t o_off = static_cast<int64_t>(t) * om_st + static_cast<int64_t>(g) * om_sg + static_cast<int64_t>(n) * om_sn;
        if (om_is_bf16) reinterpret_cast<uint16_t*>(out_mul)[o_off] = f32_to_bf16_bits(acc);
        else reinterpret_cast<float*>(out_mul)[o_off] = acc;
        sh_acc[g][n] = acc;
    }

    __shared__ float sh_rstd[8];
    if (tid < G) {
        const int g = tid;
        float sq = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            const int64_t off = static_cast<int64_t>(s) * ss_ss + static_cast<int64_t>(t) * ss_st + static_cast<int64_t>(g) * ss_sg;
            sq += ss_is_bf16 ? bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(sq_spl) + off))
                             : __ldg(reinterpret_cast<const float*>(sq_spl) + off);
        }
        const int64_t os_off = static_cast<int64_t>(t) * osq_st + static_cast<int64_t>(g) * osq_sg;
        if (osq_is_bf16) reinterpret_cast<uint16_t*>(out_sq)[os_off] = f32_to_bf16_bits(sq);
        else reinterpret_cast<float*>(out_sq)[os_off] = sq;
        sh_rstd[g] = rsqrtf(sq / rms_group_size + rms_eps);
    }
    __syncthreads();

    if (tid < N) {
        float fin = 0.0f;
        for (int g = 0; g < G; ++g) {
            fin = fmaf(sh_acc[g][tid], sh_rstd[g], fin);
        }
        const int64_t f_off = static_cast<int64_t>(t) * of_st + static_cast<int64_t>(tid) * of_sn;
        if (of_is_bf16) reinterpret_cast<uint16_t*>(out_final)[f_off] = f32_to_bf16_bits(fin);
        else reinterpret_cast<float*>(out_final)[f_off] = fin;
    }
}

// ---------------------------------------------------------------------------
// 17. mp31_mhc_pre_split_mixes (supports M <= 8, fp32/bf16)
// ---------------------------------------------------------------------------
__global__ void mhc_pre_split_mixes_kernel(
    const void* __restrict__ inp, int inp_is_bf16, int64_t inp_st, int64_t inp_sc,
    const void* __restrict__ sc_ptr, int sc_is_bf16,
    const void* __restrict__ bs_ptr, int bs_is_bf16,
    float* __restrict__ pre_out, int64_t pre_st, int64_t pre_sc,
    float* __restrict__ post_out, int64_t post_st, int64_t post_sc,
    float* __restrict__ comb_out, int64_t comb_st, int64_t comb_sc,
    int T, int M, float post_mult, float pre_eps
) {
    const int tid = threadIdx.x;
    const int t = static_cast<int>(blockIdx.x) * blockDim.x + tid;
    if (t >= T) return;
    const float sc0 = sc_is_bf16 ? bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(sc_ptr) + 0)) : __ldg(reinterpret_cast<const float*>(sc_ptr) + 0);
    const float sc1 = sc_is_bf16 ? bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(sc_ptr) + 1)) : __ldg(reinterpret_cast<const float*>(sc_ptr) + 1);
    const float sc2 = sc_is_bf16 ? bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(sc_ptr) + 2)) : __ldg(reinterpret_cast<const float*>(sc_ptr) + 2);
    const float* bs_f = reinterpret_cast<const float*>(bs_ptr);
    const uint16_t* bs_b = reinterpret_cast<const uint16_t*>(bs_ptr);

    for (int m = 0; m < M; ++m) {
        const float vin = inp_is_bf16
            ? bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(inp) + static_cast<int64_t>(t) * inp_st + m * inp_sc))
            : __ldg(reinterpret_cast<const float*>(inp) + static_cast<int64_t>(t) * inp_st + m * inp_sc);
        const float bv = bs_is_bf16 ? bf16_bits_to_f32(__ldg(bs_b + m)) : __ldg(bs_f + m);
        const float val = vin * sc0 + bv;
        pre_out[static_cast<int64_t>(t) * pre_st + m * pre_sc] = (1.0f / (1.0f + expf(-val))) + pre_eps;
    }
    for (int m = 0; m < M; ++m) {
        const int c = M + m;
        const float vin = inp_is_bf16
            ? bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(inp) + static_cast<int64_t>(t) * inp_st + c * inp_sc))
            : __ldg(reinterpret_cast<const float*>(inp) + static_cast<int64_t>(t) * inp_st + c * inp_sc);
        const float bv = bs_is_bf16 ? bf16_bits_to_f32(__ldg(bs_b + c)) : __ldg(bs_f + c);
        const float val = vin * sc1 + bv;
        post_out[static_cast<int64_t>(t) * post_st + m * post_sc] = (1.0f / (1.0f + expf(-val))) * post_mult;
    }
    const int M2 = M * M;
    for (int idx = 0; idx < M2; ++idx) {
        const int c = 2 * M + idx;
        const float vin = inp_is_bf16
            ? bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(inp) + static_cast<int64_t>(t) * inp_st + c * inp_sc))
            : __ldg(reinterpret_cast<const float*>(inp) + static_cast<int64_t>(t) * inp_st + c * inp_sc);
        const float bv = bs_is_bf16 ? bf16_bits_to_f32(__ldg(bs_b + c)) : __ldg(bs_f + c);
        comb_out[static_cast<int64_t>(t) * comb_st + idx * comb_sc] = vin * sc2 + bv;
    }
}

// ---------------------------------------------------------------------------
// 18. mp31_mhc_sinkhorn (register-resident warp shuffle for M==4 + general M<=16)
// ---------------------------------------------------------------------------
__global__ void mhc_sinkhorn_m4_kernel(
    const void* __restrict__ x_in, int x_is_bf16,
    void* __restrict__ out, int o_is_bf16,
    int T, int repeat, float eps
) {
    // Each half-warp (16 lanes) owns one 4x4 matrix => 2 tokens per warp, 8 tokens per CTA (128 threads)
    const int tid = threadIdx.x;
    const int half_id = tid >> 4;
    const int sub = tid & 15;
    const int t = static_cast<int>(blockIdx.x) * 8 + half_id;
    const unsigned mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    if (t >= T) return;

    const int64_t idx = static_cast<int64_t>(t) * 16 + sub;
    float y = x_is_bf16
        ? bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(x_in) + idx))
        : __ldg(reinterpret_cast<const float*>(x_in) + idx);

    float rm = fmaxf(y, __shfl_xor_sync(mask, y, 1));
    rm = fmaxf(rm, __shfl_xor_sync(mask, rm, 2));
    y = expf(y - rm);

    float rs = y + __shfl_xor_sync(mask, y, 1);
    rs += __shfl_xor_sync(mask, rs, 2);
    y = y / rs + eps;

    float cs = y + __shfl_xor_sync(mask, y, 4);
    cs += __shfl_xor_sync(mask, cs, 8);
    y = y / (cs + eps);

    for (int it = 1; it < repeat; ++it) {
        rs = y + __shfl_xor_sync(mask, y, 1);
        rs += __shfl_xor_sync(mask, rs, 2);
        y = y / (rs + eps);

        cs = y + __shfl_xor_sync(mask, y, 4);
        cs += __shfl_xor_sync(mask, cs, 8);
        y = y / (cs + eps);
    }

    if (o_is_bf16) reinterpret_cast<uint16_t*>(out)[idx] = f32_to_bf16_bits(y);
    else reinterpret_cast<float*>(out)[idx] = y;
}

__global__ void mhc_sinkhorn_gen_kernel(
    const void* __restrict__ x_in, int x_is_bf16,
    void* __restrict__ out, int o_is_bf16,
    int T, int M, int repeat, float eps
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int M2 = M * M;
    __shared__ float sh_mat[16][16];
    __shared__ float sh_row[16];
    __shared__ float sh_col[16];

    if (tid < M2) {
        const int r = tid / M;
        const int c = tid % M;
        const int64_t idx = static_cast<int64_t>(t) * M2 + tid;
        sh_mat[r][c] = x_is_bf16
            ? bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(x_in) + idx))
            : __ldg(reinterpret_cast<const float*>(x_in) + idx);
    }
    __syncthreads();

    if (tid < M) {
        float rm = sh_mat[tid][0];
        for (int c = 1; c < M; ++c) rm = fmaxf(rm, sh_mat[tid][c]);
        sh_row[tid] = rm;
    }
    __syncthreads();
    if (tid < M2) {
        const int r = tid / M;
        const int c = tid % M;
        sh_mat[r][c] = expf(sh_mat[r][c] - sh_row[r]);
    }
    __syncthreads();
    if (tid < M) {
        float rs = 0.0f;
        for (int c = 0; c < M; ++c) rs += sh_mat[tid][c];
        sh_row[tid] = rs;
    }
    __syncthreads();
    if (tid < M2) {
        const int r = tid / M;
        const int c = tid % M;
        sh_mat[r][c] = sh_mat[r][c] / sh_row[r] + eps;
    }
    __syncthreads();
    if (tid < M) {
        float cs = 0.0f;
        for (int r = 0; r < M; ++r) cs += sh_mat[r][tid];
        sh_col[tid] = cs + eps;
    }
    __syncthreads();
    if (tid < M2) {
        const int r = tid / M;
        const int c = tid % M;
        sh_mat[r][c] /= sh_col[c];
    }
    __syncthreads();

    for (int it = 1; it < repeat; ++it) {
        if (tid < M) {
            float rs = 0.0f;
            for (int c = 0; c < M; ++c) rs += sh_mat[tid][c];
            sh_row[tid] = rs + eps;
        }
        __syncthreads();
        if (tid < M2) sh_mat[tid / M][tid % M] /= sh_row[tid / M];
        __syncthreads();
        if (tid < M) {
            float cs = 0.0f;
            for (int r = 0; r < M; ++r) cs += sh_mat[r][tid];
            sh_col[tid] = cs + eps;
        }
        __syncthreads();
        if (tid < M2) sh_mat[tid / M][tid % M] /= sh_col[tid % M];
        __syncthreads();
    }

    if (tid < M2) {
        const float v = sh_mat[tid / M][tid % M];
        const int64_t idx = static_cast<int64_t>(t) * M2 + tid;
        if (o_is_bf16) reinterpret_cast<uint16_t*>(out)[idx] = f32_to_bf16_bits(v);
        else reinterpret_cast<float*>(out)[idx] = v;
    }
}

// ---------------------------------------------------------------------------
// 19 & 20. mp31_bf16_gemv_f32 (TM weight-reuse) + mp31_gate_topk_post + mega_mhc
// ---------------------------------------------------------------------------
template <int TM>
__global__ void bf16_gemv_f32_kernel(
    const uint16_t* __restrict__ a_bf16, int64_t a_st,
    const uint16_t* __restrict__ b_bf16, int64_t b_se,
    float* __restrict__ out_f32, int64_t o_st,
    int T, int E, int K
) {
    const int t0 = static_cast<int>(blockIdx.y) * TM;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int e = static_cast<int>(blockIdx.x) * 4 + warp;
    if (t0 >= T || e >= E) return;

    const uint4* b_u4 = reinterpret_cast<const uint4*>(b_bf16 + static_cast<int64_t>(e) * b_se);
    const int n_vec = K >> 3;
    float acc[TM];
    #pragma unroll
    for (int tm = 0; tm < TM; ++tm) acc[tm] = 0.0f;

    for (int v = lane; v < n_vec; v += 32) {
        const uint4 bv = __ldg(b_u4 + v);
        const float b0 = bf16_bits_to_f32(static_cast<uint16_t>(bv.x & 0xFFFFu));
        const float b1 = bf16_bits_to_f32(static_cast<uint16_t>(bv.x >> 16));
        const float b2 = bf16_bits_to_f32(static_cast<uint16_t>(bv.y & 0xFFFFu));
        const float b3 = bf16_bits_to_f32(static_cast<uint16_t>(bv.y >> 16));
        const float b4 = bf16_bits_to_f32(static_cast<uint16_t>(bv.z & 0xFFFFu));
        const float b5 = bf16_bits_to_f32(static_cast<uint16_t>(bv.z >> 16));
        const float b6 = bf16_bits_to_f32(static_cast<uint16_t>(bv.w & 0xFFFFu));
        const float b7 = bf16_bits_to_f32(static_cast<uint16_t>(bv.w >> 16));
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            if (t0 + tm < T) {
                const uint4* a_u4 = reinterpret_cast<const uint4*>(a_bf16 + static_cast<int64_t>(t0 + tm) * a_st);
                const uint4 av = __ldg(a_u4 + v);
                acc[tm] = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(av.x & 0xFFFFu)), b0, acc[tm]);
                acc[tm] = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(av.x >> 16)),      b1, acc[tm]);
                acc[tm] = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(av.y & 0xFFFFu)), b2, acc[tm]);
                acc[tm] = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(av.y >> 16)),      b3, acc[tm]);
                acc[tm] = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(av.z & 0xFFFFu)), b4, acc[tm]);
                acc[tm] = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(av.z >> 16)),      b5, acc[tm]);
                acc[tm] = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(av.w & 0xFFFFu)), b6, acc[tm]);
                acc[tm] = fmaf(bf16_bits_to_f32(static_cast<uint16_t>(av.w >> 16)),      b7, acc[tm]);
            }
        }
    }
    #pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        const float r = warp_reduce_sum(acc[tm]);
        if (lane == 0 && (t0 + tm) < T) {
            out_f32[static_cast<int64_t>(t0 + tm) * o_st + e] = r;
        }
    }
}

template <int N_SPLITS, int D_SPLIT_SHIFT, int SH_NR_STRIDE>
__global__ void mega_mhc_stage1_kernel(
    const uint16_t* __restrict__ x_bf16, int64_t x_s0,
    const uint16_t* __restrict__ res_bf16, int64_t r_s0, int64_t r_s1,
    const float* __restrict__ prev_pre_f32, int64_t pp_s0, int64_t pp_s1,
    const float* __restrict__ pm_f32, int64_t pm_s0, int64_t pm_s1,
    const float* __restrict__ cr_f32, int64_t cr_s0, int64_t cr_s1, int64_t cr_s2,
    const float* __restrict__ fn_f32, int64_t fn_sn,
    uint16_t* __restrict__ new_res_bf16, int64_t nr_s0, int64_t nr_s1,
    uint16_t* __restrict__ li_buf_bf16,
    float* __restrict__ part_buf,
    int T, int D
) {
    // Grid: (N_SPLITS, T), Block: 256 threads (8 warps); hc_mult == 4, D <= 8192
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    if (s >= N_SPLITS || t >= T) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int D_split = D >> D_SPLIT_SHIFT;
    const int d_start = s * D_split;

    __shared__ float sh_pm[4];
    __shared__ float sh_pp[4];
    __shared__ float sh_cr[4][4];
    __shared__ float sh_warp_hc[8];
    __shared__ float sh_warp_li[8];
    __shared__ float sh_nr[4][SH_NR_STRIDE];

    if (tid < 4) {
        sh_pm[tid] = __ldg(pm_f32 + static_cast<int64_t>(t) * pm_s0 + tid * pm_s1);
        sh_pp[tid] = (prev_pre_f32 != nullptr)
            ? __ldg(prev_pre_f32 + static_cast<int64_t>(t) * pp_s0 + tid * pp_s1)
            : 0.0f;
    }
    if (tid < 16) {
        const int k = tid >> 2;
        const int m = tid & 3;
        sh_cr[k][m] = __ldg(cr_f32 + static_cast<int64_t>(t) * cr_s0 + k * cr_s1 + m * cr_s2);
    }
    __syncthreads();

    const uint16_t* x_row = x_bf16 + static_cast<int64_t>(t) * x_s0;
    const uint16_t* r_row = res_bf16 + static_cast<int64_t>(t) * r_s0;
    uint16_t* nr_row = new_res_bf16 + static_cast<int64_t>(t) * nr_s0;
    uint16_t* li_row = li_buf_bf16 + static_cast<int64_t>(t) * D;
    const bool has_pp = (prev_pre_f32 != nullptr);

    float lsum_hc = 0.0f;
    float lsum_li = 0.0f;
    for (int d_loc = tid; d_loc < D_split; d_loc += 256) {
        const int d = d_start + d_loc;
        const float xv = bf16_bits_to_f32(__ldg(x_row + d));
        const float r0 = bf16_bits_to_f32(__ldg(r_row + static_cast<int64_t>(0) * r_s1 + d));
        const float r1 = bf16_bits_to_f32(__ldg(r_row + static_cast<int64_t>(1) * r_s1 + d));
        const float r2 = bf16_bits_to_f32(__ldg(r_row + static_cast<int64_t>(2) * r_s1 + d));
        const float r3 = bf16_bits_to_f32(__ldg(r_row + static_cast<int64_t>(3) * r_s1 + d));
        float nr_v[4];
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            float acc = xv * sh_pm[m];
            acc = fmaf(sh_cr[0][m], r0, acc);
            acc = fmaf(sh_cr[1][m], r1, acc);
            acc = fmaf(sh_cr[2][m], r2, acc);
            acc = fmaf(sh_cr[3][m], r3, acc);
            const uint16_t nr_b = f32_to_bf16_bits(acc);
            nr_row[static_cast<int64_t>(m) * nr_s1 + d] = nr_b;
            const float nr_f = bf16_bits_to_f32(nr_b);
            nr_v[m] = nr_f;
            sh_nr[m][d_loc] = nr_f;
            lsum_hc = fmaf(nr_f, nr_f, lsum_hc);
        }
        if (has_pp) {
            float la = nr_v[0] * sh_pp[0];
            la = fmaf(nr_v[1], sh_pp[1], la);
            la = fmaf(nr_v[2], sh_pp[2], la);
            la = fmaf(nr_v[3], sh_pp[3], la);
            const uint16_t li_b = f32_to_bf16_bits(la);
            li_row[d] = li_b;
            const float li_f = bf16_bits_to_f32(li_b);
            lsum_li = fmaf(li_f, li_f, lsum_li);
        }
    }

    lsum_hc = warp_reduce_sum(lsum_hc);
    if (lane == 0) sh_warp_hc[warp] = lsum_hc;
    if (has_pp) {
        lsum_li = warp_reduce_sum(lsum_li);
        if (lane == 0) sh_warp_li[warp] = lsum_li;
    }
    __syncthreads();

    float* p_out = part_buf + (static_cast<int64_t>(t) * N_SPLITS + s) * 26;
    if (tid == 0) {
        float tot_hc = 0.0f;
        for (int w = 0; w < 8; ++w) tot_hc += sh_warp_hc[w];
        p_out[24] = tot_hc;
        if (has_pp) {
            float tot_li = 0.0f;
            for (int w = 0; w < 8; ++w) tot_li += sh_warp_li[w];
            p_out[25] = tot_li;
        }
    }

    const int n0 = warp * 3 + 0;
    const int n1 = warp * 3 + 1;
    const int n2 = warp * 3 + 2;
    const int n_vec = D_split >> 2;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    for (int m = 0; m < 4; ++m) {
        const int64_t col_off = static_cast<int64_t>(m) * D + d_start;
        const float4* fn0 = reinterpret_cast<const float4*>(fn_f32 + static_cast<int64_t>(n0) * fn_sn + col_off);
        const float4* fn1 = reinterpret_cast<const float4*>(fn_f32 + static_cast<int64_t>(n1) * fn_sn + col_off);
        const float4* fn2 = reinterpret_cast<const float4*>(fn_f32 + static_cast<int64_t>(n2) * fn_sn + col_off);
        const float* sm = &sh_nr[m][0];
        for (int v = lane; v < n_vec; v += 32) {
            const int b = v << 2;
            const float x0 = sm[b + 0];
            const float x1 = sm[b + 1];
            const float x2 = sm[b + 2];
            const float x3 = sm[b + 3];
            const float4 f0 = __ldg(fn0 + v);
            const float4 f1 = __ldg(fn1 + v);
            const float4 f2 = __ldg(fn2 + v);
            a0 = fmaf(x0, f0.x, a0); a0 = fmaf(x1, f0.y, a0); a0 = fmaf(x2, f0.z, a0); a0 = fmaf(x3, f0.w, a0);
            a1 = fmaf(x0, f1.x, a1); a1 = fmaf(x1, f1.y, a1); a1 = fmaf(x2, f1.z, a1); a1 = fmaf(x3, f1.w, a1);
            a2 = fmaf(x0, f2.x, a2); a2 = fmaf(x1, f2.y, a2); a2 = fmaf(x2, f2.z, a2); a2 = fmaf(x3, f2.w, a2);
        }
    }
    a0 = warp_reduce_sum(a0);
    a1 = warp_reduce_sum(a1);
    a2 = warp_reduce_sum(a2);
    if (lane == 0) {
        p_out[n0] = a0;
        p_out[n1] = a1;
        p_out[n2] = a2;
    }
}

template <int N_SPLITS>
__global__ void mega_mhc_stage2_kernel(
    const float* __restrict__ part_buf,
    const uint16_t* __restrict__ new_res_bf16, int64_t nr_s0, int64_t nr_s1,
    uint16_t* __restrict__ li_buf_bf16,
    const float* __restrict__ mix_scales,
    const float* __restrict__ mix_bases,
    const void* __restrict__ ln_w_ptr, int ln_w_is_bf16,
    float* __restrict__ new_prev_f32, int64_t npv_s0, int64_t npv_s1,
    float* __restrict__ new_post_f32, int64_t npo_s0, int64_t npo_s1,
    float* __restrict__ new_comb_f32, int64_t ncr_s0, int64_t ncr_s1, int64_t ncr_s2,
    uint16_t* __restrict__ y_bf16, int64_t y_s0,
    uint8_t* __restrict__ y_fp8_u8, int64_t y8_s0,
    uint8_t* __restrict__ y_sf_u8, int64_t sf_st_b, int64_t sf_sp_b,
    int T, int D, int has_prev_pre,
    float hc_norm_eps, float hc_pre_eps, float hc_post_scale,
    float sinkhorn_eps, int sinkhorn_iters,
    float ln_eps, float ln_scale
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sh_pre[4];
    __shared__ float sh_comb[16];
    __shared__ float sh_rstd_ln;
    __shared__ float sh_warp[8];

    if (warp == 0) {
        float psum = 0.0f;
        if (lane < 26) {
            const float* pb = part_buf + static_cast<int64_t>(t) * N_SPLITS * 26 + lane;
            #pragma unroll
            for (int s = 0; s < N_SPLITS; ++s) {
                psum += __ldg(pb + s * 26);
            }
        }
        const float hc_sq = __shfl_sync(0xffffffffu, psum, 24);
        const float rstd_hc = rsqrtf(hc_sq / static_cast<float>(4 * D) + hc_norm_eps);
        if (lane == 25 && has_prev_pre) {
            sh_rstd_ln = rsqrtf(psum / static_cast<float>(D) + ln_eps);
        }
        const float mix_val = psum * rstd_hc;
        const float sc0 = __ldg(mix_scales + 0);
        const float sc1 = __ldg(mix_scales + 1);
        const float sc2 = __ldg(mix_scales + 2);
        const float bs = (lane < 24) ? __ldg(mix_bases + lane) : 0.0f;
        if (lane < 4) {
            const float v = (1.0f / (1.0f + expf(-(mix_val * sc0 + bs)))) + hc_pre_eps;
            sh_pre[lane] = v;
            if (new_prev_f32 != nullptr) {
                new_prev_f32[static_cast<int64_t>(t) * npv_s0 + lane * npv_s1] = v;
            }
        } else if (lane < 8) {
            new_post_f32[static_cast<int64_t>(t) * npo_s0 + (lane - 4) * npo_s1] =
                (1.0f / (1.0f + expf(-(mix_val * sc1 + bs)))) * hc_post_scale;
        } else if (lane < 24) {
            sh_comb[lane - 8] = mix_val * sc2 + bs;
        }
    }
    __syncthreads();

    uint16_t* li_row = li_buf_bf16 + static_cast<int64_t>(t) * D;
    if (!has_prev_pre) {
        const float p0 = sh_pre[0], p1 = sh_pre[1], p2 = sh_pre[2], p3 = sh_pre[3];
        const uint16_t* nr_row = new_res_bf16 + static_cast<int64_t>(t) * nr_s0;
        float lsum = 0.0f;
        for (int d = tid; d < D; d += 256) {
            float acc = bf16_bits_to_f32(__ldg(nr_row + static_cast<int64_t>(0) * nr_s1 + d)) * p0;
            acc = fmaf(bf16_bits_to_f32(__ldg(nr_row + static_cast<int64_t>(1) * nr_s1 + d)), p1, acc);
            acc = fmaf(bf16_bits_to_f32(__ldg(nr_row + static_cast<int64_t>(2) * nr_s1 + d)), p2, acc);
            acc = fmaf(bf16_bits_to_f32(__ldg(nr_row + static_cast<int64_t>(3) * nr_s1 + d)), p3, acc);
            const uint16_t li_b = f32_to_bf16_bits(acc);
            li_row[d] = li_b;
            const float li_f = bf16_bits_to_f32(li_b);
            lsum = fmaf(li_f, li_f, lsum);
        }
        lsum = warp_reduce_sum(lsum);
        if (lane == 0) sh_warp[warp] = lsum;
        __syncthreads();
    }

    if (warp == 0) {
        if (!has_prev_pre) {
            float wv = (lane < 8) ? sh_warp[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                wv += __shfl_xor_sync(0xffffffffu, wv, off);
            }
            if (lane == 0) sh_rstd_ln = rsqrtf(wv / static_cast<float>(D) + ln_eps);
        }
        float sy = (lane < 16) ? sh_comb[lane] : 0.0f;
        float rm = fmaxf(sy, __shfl_xor_sync(0xffffffffu, sy, 1));
        rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 2));
        sy = expf(sy - rm);
        float rs = sy + __shfl_xor_sync(0xffffffffu, sy, 1);
        rs += __shfl_xor_sync(0xffffffffu, rs, 2);
        sy = sy / rs + sinkhorn_eps;
        float cs = sy + __shfl_xor_sync(0xffffffffu, sy, 4);
        cs += __shfl_xor_sync(0xffffffffu, cs, 8);
        sy = sy / (cs + sinkhorn_eps);
        for (int it = 1; it < sinkhorn_iters; ++it) {
            rs = sy + __shfl_xor_sync(0xffffffffu, sy, 1);
            rs += __shfl_xor_sync(0xffffffffu, rs, 2);
            sy = sy / (rs + sinkhorn_eps);
            cs = sy + __shfl_xor_sync(0xffffffffu, sy, 4);
            cs += __shfl_xor_sync(0xffffffffu, cs, 8);
            sy = sy / (cs + sinkhorn_eps);
        }
        if (lane < 16) {
            const int r = lane >> 2;
            const int c = lane & 3;
            new_comb_f32[static_cast<int64_t>(t) * ncr_s0 + r * ncr_s1 + c * ncr_s2] = sy;
        }
    }
    __syncthreads();

    const float rstd_ln = sh_rstd_ln;
    const int num_groups = D >> 5;
    uint16_t* yb_row = (y_bf16 != nullptr) ? (y_bf16 + static_cast<int64_t>(t) * y_s0) : nullptr;
    const bool do_fp8 = (y_fp8_u8 != nullptr);
    uint8_t* y8_row = do_fp8 ? (y_fp8_u8 + static_cast<int64_t>(t) * y8_s0) : nullptr;

    for (int g = warp; g < num_groups; g += 8) {
        const int i = g * 32 + lane;
        const float xf = bf16_bits_to_f32(__ldg(li_row + i));
        const float w = ln_w_is_bf16
            ? bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(ln_w_ptr) + i))
            : __ldg(reinterpret_cast<const float*>(ln_w_ptr) + i);
        const float val = (xf * rstd_ln) * (w * ln_scale);
        const uint16_t val_b = f32_to_bf16_bits(val);
        if (yb_row != nullptr) yb_row[i] = val_b;
        if (do_fp8) {
            const float gv = bf16_bits_to_f32(val_b);
            const float amax = warp_reduce_all_max(fabsf(gv));
            float inv_sc;
            const uint8_t sf_u8 = amax_to_ue8m0_fast(amax, 1e-4f, inv_sc);
            y8_row[i] = f32_to_e4m3fn_u8(gv * inv_sc);
            if (lane == 0 && y_sf_u8 != nullptr) {
                const int pack = g >> 2;
                const int sub = g & 3;
                uint8_t* sf_p = y_sf_u8 + static_cast<int64_t>(t) * sf_st_b + static_cast<int64_t>(pack) * sf_sp_b;
                sf_p[sub] = sf_u8;
                if ((g + 1) == num_groups) {
                    for (int s = sub + 1; s < 4; ++s) sf_p[s] = 0;
                }
            }
        }
    }
}

template <int N_SPLITS>
__global__ void mega_mhc_stage2_parallel_kernel(
    const float* __restrict__ part_buf,
    const uint16_t* __restrict__ li_buf_bf16,
    const float* __restrict__ mix_scales,
    const float* __restrict__ mix_bases,
    const void* __restrict__ ln_w_ptr, int ln_w_is_bf16,
    float* __restrict__ new_prev_f32, int64_t npv_s0, int64_t npv_s1,
    float* __restrict__ new_post_f32, int64_t npo_s0, int64_t npo_s1,
    float* __restrict__ new_comb_f32, int64_t ncr_s0, int64_t ncr_s1, int64_t ncr_s2,
    uint16_t* __restrict__ y_bf16, int64_t y_s0,
    uint8_t* __restrict__ y_fp8_u8, int64_t y8_s0,
    uint8_t* __restrict__ y_sf_u8, int64_t sf_st_b, int64_t sf_sp_b,
    int T, int D,
    float hc_norm_eps, float hc_pre_eps, float hc_post_scale,
    float sinkhorn_eps, int sinkhorn_iters,
    float ln_eps, float ln_scale
) {
    // Grid: (8, T), Block: 256 threads (8 warps); used when prev_pre_f32 != nullptr && (D>>5) >= 32
    const int bx = blockIdx.x;
    const int t = blockIdx.y;
    if (bx >= 8 || t >= T) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sh_comb[16];
    __shared__ float sh_rstd_ln;

    if (warp == 1) {
        float li_part = 0.0f;
        const float* pb_li = part_buf + static_cast<int64_t>(t) * N_SPLITS * 26 + 25;
        for (int s = lane; s < N_SPLITS; s += 32) {
            li_part += __ldg(pb_li + s * 26);
        }
        li_part = warp_reduce_sum(li_part);
        if (lane == 0) {
            sh_rstd_ln = rsqrtf(li_part / static_cast<float>(D) + ln_eps);
        }
    } else if (bx == 0 && warp == 0) {
        float psum = 0.0f;
        if (lane < 25) {
            const float* pb = part_buf + static_cast<int64_t>(t) * N_SPLITS * 26 + lane;
            #pragma unroll
            for (int s = 0; s < N_SPLITS; ++s) {
                psum += __ldg(pb + s * 26);
            }
        }
        const float hc_sq = __shfl_sync(0xffffffffu, psum, 24);
        const float rstd_hc = rsqrtf(hc_sq / static_cast<float>(4 * D) + hc_norm_eps);
        const float mix_val = psum * rstd_hc;
        const float sc0 = __ldg(mix_scales + 0);
        const float sc1 = __ldg(mix_scales + 1);
        const float sc2 = __ldg(mix_scales + 2);
        const float bs = (lane < 24) ? __ldg(mix_bases + lane) : 0.0f;
        if (lane < 4) {
            const float v = (1.0f / (1.0f + expf(-(mix_val * sc0 + bs)))) + hc_pre_eps;
            if (new_prev_f32 != nullptr) {
                new_prev_f32[static_cast<int64_t>(t) * npv_s0 + lane * npv_s1] = v;
            }
        } else if (lane < 8) {
            new_post_f32[static_cast<int64_t>(t) * npo_s0 + (lane - 4) * npo_s1] =
                (1.0f / (1.0f + expf(-(mix_val * sc1 + bs)))) * hc_post_scale;
        } else if (lane < 24) {
            sh_comb[lane - 8] = mix_val * sc2 + bs;
        }
        __syncwarp();
        float sy = (lane < 16) ? sh_comb[lane] : 0.0f;
        float rm = fmaxf(sy, __shfl_xor_sync(0xffffffffu, sy, 1));
        rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 2));
        sy = expf(sy - rm);
        float rs = sy + __shfl_xor_sync(0xffffffffu, sy, 1);
        rs += __shfl_xor_sync(0xffffffffu, rs, 2);
        sy = sy / rs + sinkhorn_eps;
        float cs = sy + __shfl_xor_sync(0xffffffffu, sy, 4);
        cs += __shfl_xor_sync(0xffffffffu, cs, 8);
        sy = sy / (cs + sinkhorn_eps);
        for (int it = 1; it < sinkhorn_iters; ++it) {
            rs = sy + __shfl_xor_sync(0xffffffffu, sy, 1);
            rs += __shfl_xor_sync(0xffffffffu, rs, 2);
            sy = sy / (rs + sinkhorn_eps);
            cs = sy + __shfl_xor_sync(0xffffffffu, sy, 4);
            cs += __shfl_xor_sync(0xffffffffu, cs, 8);
            sy = sy / (cs + sinkhorn_eps);
        }
        if (lane < 16) {
            const int r = lane >> 2;
            const int c = lane & 3;
            new_comb_f32[static_cast<int64_t>(t) * ncr_s0 + r * ncr_s1 + c * ncr_s2] = sy;
        }
    }
    __syncthreads();

    const float rstd_ln = sh_rstd_ln;
    const int num_groups = D >> 5;
    const int packs = (num_groups + 3) >> 2;
    const int packs_per_cta = (packs + 7) >> 3;
    const int g_start = bx * packs_per_cta * 4;
    const int g_end_raw = (bx + 1) * packs_per_cta * 4;
    const int g_end = (g_end_raw < num_groups) ? g_end_raw : num_groups;

    const uint16_t* li_row = li_buf_bf16 + static_cast<int64_t>(t) * D;
    uint16_t* yb_row = (y_bf16 != nullptr) ? (y_bf16 + static_cast<int64_t>(t) * y_s0) : nullptr;
    const bool do_fp8 = (y_fp8_u8 != nullptr);
    uint8_t* y8_row = do_fp8 ? (y_fp8_u8 + static_cast<int64_t>(t) * y8_s0) : nullptr;

    for (int g = g_start + warp; g < g_end; g += 8) {
        const int i = g * 32 + lane;
        const float xf = bf16_bits_to_f32(__ldg(li_row + i));
        const float w = ln_w_is_bf16
            ? bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(ln_w_ptr) + i))
            : __ldg(reinterpret_cast<const float*>(ln_w_ptr) + i);
        const float val = (xf * rstd_ln) * (w * ln_scale);
        const uint16_t val_b = f32_to_bf16_bits(val);
        if (yb_row != nullptr) yb_row[i] = val_b;
        if (do_fp8) {
            const float gv = bf16_bits_to_f32(val_b);
            const float amax = warp_reduce_all_max(fabsf(gv));
            float inv_sc;
            const uint8_t sf_u8 = amax_to_ue8m0_fast(amax, 1e-4f, inv_sc);
            y8_row[i] = f32_to_e4m3fn_u8(gv * inv_sc);
            if (lane == 0 && y_sf_u8 != nullptr) {
                const int pack = g >> 2;
                const int sub = g & 3;
                uint8_t* sf_p = y_sf_u8 + static_cast<int64_t>(t) * sf_st_b + static_cast<int64_t>(pack) * sf_sp_b;
                sf_p[sub] = sf_u8;
                if ((g + 1) == num_groups) {
                    for (int s = sub + 1; s < 4; ++s) sf_p[s] = 0;
                }
            }
        }
    }
}

__global__ void gate_topk_post_kernel(
    const void* __restrict__ logits_ptr, int64_t l_st, int logits_is_bf16,
    const void* __restrict__ bias_ptr, int bias_is_bf16,
    const void* __restrict__ img_bias_ptr, int img_bias_is_bf16,
    const uint8_t* __restrict__ img_mask_ptr,
    const uint8_t* __restrict__ tok_mask_ptr,
    const uint8_t* __restrict__ force_rand_ptr,
    const void* __restrict__ phys_map_ptr, int64_t phys_s0, int phys_is_i64,
    const void* __restrict__ log_cnt_ptr, int log_is_i64,
    void* __restrict__ idx_out, int64_t i_st, int out_idx_is_i64,
    void* __restrict__ w_out, int64_t w_st, int out_w_is_bf16,
    int T, int E, int num_topk, int scoring_func, float routed_scale, int ep_rank
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;

    __shared__ float sh_scores[512];
    __shared__ float sh_sel[512];
    __shared__ int sh_idx[16];
    __shared__ float sh_w[16];
    __shared__ float sh_best_v[4];
    __shared__ int sh_best_i[4];

    const bool tok_masked_out = (tok_mask_ptr != nullptr) && (__ldg(tok_mask_ptr + t) == 0);
    const bool use_rand = (force_rand_ptr != nullptr) && (__ldg(force_rand_ptr + t) != 0);
    const bool use_img = (img_bias_ptr != nullptr) && (img_mask_ptr != nullptr) && (__ldg(img_mask_ptr + t) != 0);

    for (int e = tid; e < E; e += blockDim.x) {
        const float lv = logits_is_bf16
            ? bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(logits_ptr) + static_cast<int64_t>(t) * l_st + e))
            : __ldg(reinterpret_cast<const float*>(logits_ptr) + static_cast<int64_t>(t) * l_st + e);
        float sc;
        if (scoring_func == 0) {
            const float sp = (lv > 20.0f) ? lv : log1pf(expf(lv));
            sc = sqrtf(sp);
        } else {
            sc = 1.0f / (1.0f + expf(-lv));
        }
        sh_scores[e] = sc;
        float sel = sc;
        if (use_img) {
            const float ib = img_bias_is_bf16 ? bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(img_bias_ptr) + e))
                                              : __ldg(reinterpret_cast<const float*>(img_bias_ptr) + e);
            sel = sc + ib;
        } else if (bias_ptr != nullptr) {
            const float bv = bias_is_bf16 ? bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(bias_ptr) + e))
                                          : __ldg(reinterpret_cast<const float*>(bias_ptr) + e);
            sel = sc + bv;
        }
        sh_sel[e] = sel;
    }
    __syncthreads();

    if (tok_masked_out) {
        if (tid < num_topk) {
            const int64_t oi = static_cast<int64_t>(t) * i_st + tid;
            const int64_t ow = static_cast<int64_t>(t) * w_st + tid;
            if (out_idx_is_i64) reinterpret_cast<int64_t*>(idx_out)[oi] = -1;
            else reinterpret_cast<int32_t*>(idx_out)[oi] = -1;
            if (out_w_is_bf16) reinterpret_cast<uint16_t*>(w_out)[ow] = f32_to_bf16_bits(0.0f);
            else reinterpret_cast<float*>(w_out)[ow] = 0.0f;
        }
        return;
    }

    if (use_rand) {
        if (tid < num_topk) {
            sh_idx[tid] = (t * 7 + tid + ep_rank * 13) % max(E, 1);
            sh_w[tid] = 1.0f;
        }
        __syncthreads();
    } else {
        const int warp = tid >> 5;
        const int lane = tid & 31;
        for (int k = 0; k < num_topk; ++k) {
            float bv = -1e38f;
            int bi = 0x7fffffff;
            for (int e = tid; e < E; e += blockDim.x) {
                const float v = sh_sel[e];
                if ((v > bv) || (v == bv && e < bi)) {
                    bv = v;
                    bi = e;
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if ((ov > bv) || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                sh_best_v[warp] = bv;
                sh_best_i[warp] = bi;
            }
            __syncthreads();
            if (tid == 0) {
                float fv = sh_best_v[0];
                int fi = sh_best_i[0];
                for (int w = 1; w < 4; ++w) {
                    if ((sh_best_v[w] > fv) || (sh_best_v[w] == fv && sh_best_i[w] < fi)) {
                        fv = sh_best_v[w];
                        fi = sh_best_i[w];
                    }
                }
                sh_idx[k] = fi;
                sh_w[k] = sh_scores[fi];
                sh_sel[fi] = -1e38f;
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < num_topk; ++k) wsum += sh_w[k];
        const float denom = wsum + 1e-20f;
        for (int k = 0; k < num_topk; ++k) {
            sh_w[k] = (sh_w[k] / denom) * routed_scale;
        }
    }
    __syncthreads();

    if (tid < num_topk) {
        int32_t out_i = sh_idx[tid];
        if (phys_map_ptr != nullptr && log_cnt_ptr != nullptr && out_i >= 0) {
            int64_t cnt = log_is_i64
                ? reinterpret_cast<const int64_t*>(log_cnt_ptr)[out_i]
                : static_cast<int64_t>(reinterpret_cast<const int32_t*>(log_cnt_ptr)[out_i]);
            if (cnt < 1) cnt = 1;
            const int64_t dup = (static_cast<int64_t>(ep_rank) + static_cast<int64_t>(t) * 23333ll) % cnt;
            const int64_t map_off = static_cast<int64_t>(out_i) * phys_s0 + dup;
            out_i = phys_is_i64
                ? static_cast<int32_t>(reinterpret_cast<const int64_t*>(phys_map_ptr)[map_off])
                : reinterpret_cast<const int32_t*>(phys_map_ptr)[map_off];
        }
        const int64_t oi = static_cast<int64_t>(t) * i_st + tid;
        const int64_t ow = static_cast<int64_t>(t) * w_st + tid;
        if (out_idx_is_i64) reinterpret_cast<int64_t*>(idx_out)[oi] = static_cast<int64_t>(out_i);
        else reinterpret_cast<int32_t*>(idx_out)[oi] = out_i;
        if (out_w_is_bf16) reinterpret_cast<uint16_t*>(w_out)[ow] = f32_to_bf16_bits(sh_w[tid]);
        else reinterpret_cast<float*>(w_out)[ow] = sh_w[tid];
    }
}

// ---------------------------------------------------------------------------
// 21. mp31_swiglu_weighted_cast_fp8
// ---------------------------------------------------------------------------
__global__ void swiglu_weighted_cast_fp8_kernel(
    const uint16_t* __restrict__ x_bf16, int64_t x_s0,
    const void* __restrict__ tw_ptr, int tw_is_bf16, float routed_scale,
    int has_clamp, float clamp_val,
    const int32_t* __restrict__ psum_ptr, int E_psum,
    void* __restrict__ out_ptr, int64_t out_s0, int out_is_fp8,
    void* __restrict__ sf_ptr, int64_t sf_sr, int64_t sf_sc,
    int packed_ue8m0, int N, int H, int m_pad
) {
    const int n = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int num_groups = H >> 5;
    const int packs = (num_groups + 3) >> 2;

    if (n >= N) {
        if (out_is_fp8 && n < m_pad && sf_ptr != nullptr) {
            if (packed_ue8m0) {
                int32_t* sfp = reinterpret_cast<int32_t*>(sf_ptr);
                for (int p = tid; p < packs; p += blockDim.x) {
                    sfp[static_cast<int64_t>(n) * sf_sr + static_cast<int64_t>(p) * sf_sc] = 0;
                }
            } else {
                float* sfp = reinterpret_cast<float*>(sf_ptr);
                for (int g = tid; g < num_groups; g += blockDim.x) {
                    sfp[static_cast<int64_t>(n) * sf_sr + static_cast<int64_t>(g) * sf_sc] = 0.0f;
                }
            }
        }
        return;
    }

    __shared__ int sh_active;
    __shared__ float sh_tw;
    __shared__ uint8_t sh_sf[256];

    if (tid == 0) {
        sh_active = (psum_ptr != nullptr && E_psum > 0 && n >= __ldg(psum_ptr + E_psum - 1)) ? 0 : 1;
        float tw = routed_scale;
        if (tw_ptr != nullptr) {
            tw *= tw_is_bf16
                ? bf16_bits_to_f32(__ldg(reinterpret_cast<const uint16_t*>(tw_ptr) + n))
                : __ldg(reinterpret_cast<const float*>(tw_ptr) + n);
        }
        sh_tw = tw;
    }
    __syncthreads();

    if (sh_active == 0) {
        if (out_is_fp8) {
            uint8_t* dst_q = reinterpret_cast<uint8_t*>(out_ptr) + static_cast<int64_t>(n) * out_s0;
            for (int c = tid; c < H; c += blockDim.x) dst_q[c] = 0;
            if (sf_ptr != nullptr) {
                if (packed_ue8m0) {
                    int32_t* sfp = reinterpret_cast<int32_t*>(sf_ptr);
                    for (int p = tid; p < packs; p += blockDim.x) {
                        sfp[static_cast<int64_t>(n) * sf_sr + static_cast<int64_t>(p) * sf_sc] = 0;
                    }
                } else {
                    float* sfp = reinterpret_cast<float*>(sf_ptr);
                    for (int g = tid; g < num_groups; g += blockDim.x) {
                        sfp[static_cast<int64_t>(n) * sf_sr + static_cast<int64_t>(g) * sf_sc] = 0.0f;
                    }
                }
            }
        } else {
            uint16_t* dst_b = reinterpret_cast<uint16_t*>(out_ptr) + static_cast<int64_t>(n) * out_s0;
            for (int c = tid; c < H; c += blockDim.x) dst_b[c] = 0;
        }
        return;
    }

    const uint16_t* x_row = x_bf16 + static_cast<int64_t>(n) * x_s0;
    const float w = sh_tw;

    if (!out_is_fp8) {
        uint16_t* dst_b = reinterpret_cast<uint16_t*>(out_ptr) + static_cast<int64_t>(n) * out_s0;
        for (int c = tid; c < H; c += blockDim.x) {
            float xl = bf16_bits_to_f32(__ldg(x_row + c));
            float xr = bf16_bits_to_f32(__ldg(x_row + H + c));
            if (has_clamp) {
                if (xl > clamp_val) xl = clamp_val;
                if (xr > clamp_val) xr = clamp_val;
                if (xr < -clamp_val) xr = -clamp_val;
            }
            const float val = ((xl / (1.0f + expf(-xl))) * xr) * w;
            dst_b[c] = f32_to_bf16_bits(val);
        }
        return;
    }

    uint8_t* dst_q = reinterpret_cast<uint8_t*>(out_ptr) + static_cast<int64_t>(n) * out_s0;
    for (int g = warp; g < num_groups; g += 8) {
        const int col = (g << 5) + lane;
        float xl = bf16_bits_to_f32(__ldg(x_row + col));
        float xr = bf16_bits_to_f32(__ldg(x_row + H + col));
        if (has_clamp) {
            if (xl > clamp_val) xl = clamp_val;
            if (xr > clamp_val) xr = clamp_val;
            if (xr < -clamp_val) xr = -clamp_val;
        }
        const float val = ((xl / (1.0f + expf(-xl))) * xr) * w;
        float am = fabsf(val);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
        const float sf_raw = fmaxf(am, 1e-4f) / 448.0f;
        int exp_i = static_cast<int>(ceilf(log2f(sf_raw)));
        if (exp_i < -127) exp_i = -127;
        if (exp_i > 127) exp_i = 127;
        const uint8_t sf_u8 = static_cast<uint8_t>(exp_i + 127);
        const float scale = e8m0_to_f32(sf_u8);
        float qv = (scale == 0.0f) ? 0.0f : (val / scale);
        if (qv > 448.0f) qv = 448.0f;
        if (qv < -448.0f) qv = -448.0f;
        dst_q[col] = f32_to_e4m3fn_u8(qv);
        if (lane == 0) {
            if (packed_ue8m0) sh_sf[g] = sf_u8;
            else reinterpret_cast<float*>(sf_ptr)[static_cast<int64_t>(n) * sf_sr + static_cast<int64_t>(g) * sf_sc] = scale;
        }
    }
    if (packed_ue8m0) {
        __syncthreads();
        int32_t* sfp = reinterpret_cast<int32_t*>(sf_ptr);
        for (int p = tid; p < packs; p += blockDim.x) {
            const int g0 = p * 4;
            const uint32_t b0 = (g0 + 0 < num_groups) ? static_cast<uint32_t>(sh_sf[g0 + 0]) : 0u;
            const uint32_t b1 = (g0 + 1 < num_groups) ? static_cast<uint32_t>(sh_sf[g0 + 1]) : 0u;
            const uint32_t b2 = (g0 + 2 < num_groups) ? static_cast<uint32_t>(sh_sf[g0 + 2]) : 0u;
            const uint32_t b3 = (g0 + 3 < num_groups) ? static_cast<uint32_t>(sh_sf[g0 + 3]) : 0u;
            sfp[static_cast<int64_t>(n) * sf_sr + static_cast<int64_t>(p) * sf_sc] =
                static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        }
    }
}

// ---------------------------------------------------------------------------
// 22. mp31_gather_paged_kv_u8 (zero-sync segment copy / zero-fill)
// ---------------------------------------------------------------------------
__global__ void gather_paged_kv_u8_kernel(
    const uint8_t* __restrict__ cache_ptr, int64_t c_sb, int64_t c_ss, int num_blocks, int block_size,
    const int32_t* __restrict__ segs, int64_t seg_s0, int num_segs,
    uint8_t* __restrict__ dst_ptr, int64_t d_sr, int row_bytes, int use_u4
) {
    const int s = blockIdx.x;
    if (s >= num_segs) return;
    const int tid = threadIdx.x;
    const int32_t blk = __ldg(segs + static_cast<int64_t>(s) * seg_s0 + 0);
    const int32_t beg = __ldg(segs + static_cast<int64_t>(s) * seg_s0 + 1);
    const int32_t end = __ldg(segs + static_cast<int64_t>(s) * seg_s0 + 2);
    const int32_t dst_off = __ldg(segs + static_cast<int64_t>(s) * seg_s0 + 3);
    const int len = end - beg;
    if (len <= 0) return;

    if (blk < 0 || blk >= num_blocks) {
        for (int r = 0; r < len; ++r) {
            uint8_t* d = dst_ptr + static_cast<int64_t>(dst_off + r) * d_sr;
            if (use_u4) {
                const int nv = row_bytes >> 4;
                uint4* dv = reinterpret_cast<uint4*>(d);
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                for (int c = tid; c < nv; c += blockDim.x) dv[c] = z;
            } else {
                for (int c = tid; c < row_bytes; c += blockDim.x) d[c] = 0;
            }
        }
        return;
    }

    const uint8_t* c_blk = cache_ptr + static_cast<int64_t>(blk) * c_sb;
    for (int r = 0; r < len; ++r) {
        int off = beg + r;
        if (off < 0) off = 0;
        if (off >= block_size) off = block_size - 1;
        const uint8_t* src = c_blk + static_cast<int64_t>(off) * c_ss;
        uint8_t* d = dst_ptr + static_cast<int64_t>(dst_off + r) * d_sr;
        if (use_u4) {
            const int nv = row_bytes >> 4;
            const uint4* sv = reinterpret_cast<const uint4*>(src);
            uint4* dv = reinterpret_cast<uint4*>(d);
            for (int c = tid; c < nv; c += blockDim.x) dv[c] = __ldg(sv + c);
        } else {
            for (int c = tid; c < row_bytes; c += blockDim.x) d[c] = src[c];
        }
    }
}

__global__ void gather_bf16_rows_2d_kernel(
    const uint16_t* __restrict__ src_bf16,
    int64_t src_stride_t,
    int total_k,
    const int32_t* __restrict__ idx_i32,
    int64_t idx_stride_t,
    int64_t idx_stride_c,
    const int32_t* __restrict__ lens_i32,
    uint16_t* __restrict__ out_bf16,
    int64_t out_stride_t,
    int64_t out_stride_c,
    int B,
    int C,
    int D
) {
    const int c = static_cast<int>(blockIdx.x);
    if (c >= C) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int vecs = D >> 3;
    const uint4 zero_v = make_uint4(0u, 0u, 0u, 0u);

    for (int t = static_cast<int>(blockIdx.y); t < B; t += static_cast<int>(gridDim.y)) {
        int n_eff = C;
        if (lens_i32 != nullptr) {
            int le = __ldg(lens_i32 + t);
            n_eff = (le < C) ? le : C;
            if (n_eff < 0) n_eff = 0;
        }
        int kidx = -1;
        if (c < n_eff) {
            kidx = __ldg(idx_i32 + static_cast<int64_t>(t) * idx_stride_t + static_cast<int64_t>(c) * idx_stride_c);
        }
        uint4* dst_v4 = reinterpret_cast<uint4*>(
            out_bf16 + static_cast<int64_t>(t) * out_stride_t + static_cast<int64_t>(c) * out_stride_c
        );
        if (kidx >= 0 && kidx < total_k) {
            const uint4* src_v4 = reinterpret_cast<const uint4*>(
                src_bf16 + static_cast<int64_t>(kidx) * src_stride_t
            );
            for (int vc = tid; vc < vecs; vc += 64) {
                dst_v4[vc] = src_v4[vc];
            }
        } else {
            for (int vc = tid; vc < vecs; vc += 64) {
                dst_v4[vc] = zero_v;
            }
        }
    }
}

template <int WARPS_PER_BLK, int LOOP_HEADS>
__global__ void sparse_mla_softmax_vec8_le512_kernel(
    uint16_t* __restrict__ scores_bf16,
    int64_t sc_stride_t,
    int64_t sc_stride_h,
    const int32_t* __restrict__ idx_i32,
    int64_t idx_stride_t,
    int64_t idx_stride_c,
    const int32_t* __restrict__ lens_i32,
    const float* __restrict__ sink_f32,
    float* __restrict__ max_out_f32,
    int64_t st_stride_t,
    int64_t st_stride_h,
    float* __restrict__ lse_out_f32,
    int B,
    int H,
    int C,
    int total_k,
    float scale
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= B) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vecs = C >> 3;

    int n_eff = C;
    if (lens_i32 != nullptr) {
        int le = __ldg(lens_i32 + t);
        n_eff = (le < C) ? le : C;
        if (n_eff < 0) n_eff = 0;
    }

    __shared__ uint32_t sh_vm32[16];
    const int32_t* idx_row = idx_i32 + static_cast<int64_t>(t) * idx_stride_t;
    for (int base = warp * 32; base < C; base += WARPS_PER_BLK * 32) {
        const int c = base + lane;
        bool v = false;
        if (c < n_eff) {
            int kidx = __ldg(idx_row + static_cast<int64_t>(c) * idx_stride_c);
            v = (kidx >= 0 && kidx < total_k);
        }
        uint32_t bm = __ballot_sync(0xFFFFFFFFu, v);
        if (lane == 0) sh_vm32[base >> 5] = bm;
    }
    __syncthreads();

    const uint8_t* sh_vm8 = reinterpret_cast<const uint8_t*>(sh_vm32);
    const uint8_t m0 = (lane < vecs) ? sh_vm8[lane] : 0u;
    const uint8_t m1 = (lane + 32 < vecs) ? sh_vm8[lane + 32] : 0u;

    const float LOG2E = 1.4426950408889634f;
    const float LN2   = 0.6931471805599453f;
    const float sc_eff = scale * LOG2E;

    const int h_start = LOOP_HEADS ? warp : (static_cast<int>(blockIdx.y) * WARPS_PER_BLK + warp);
    const int h_end   = LOOP_HEADS ? H : (h_start + 1);
    const int h_step  = LOOP_HEADS ? WARPS_PER_BLK : 1;

    for (int h = h_start; h < h_end; h += h_step) {
        if (h >= H) break;
        uint4* row_v4 = reinterpret_cast<uint4*>(
            scores_bf16 + static_cast<int64_t>(t) * sc_stride_t + static_cast<int64_t>(h) * sc_stride_h
        );

        uint4 v0 = (lane < vecs) ? row_v4[lane] : make_uint4(0u, 0u, 0u, 0u);
        uint4 v1 = (lane + 32 < vecs) ? row_v4[lane + 32] : make_uint4(0u, 0u, 0u, 0u);

        float a0 = (m0 & 0x01u) ? (__uint_as_float((v0.x & 0xFFFFu) << 16) * sc_eff) : -INFINITY;
        float a1 = (m0 & 0x02u) ? (__uint_as_float( v0.x & 0xFFFF0000u) * sc_eff) : -INFINITY;
        float a2 = (m0 & 0x04u) ? (__uint_as_float((v0.y & 0xFFFFu) << 16) * sc_eff) : -INFINITY;
        float a3 = (m0 & 0x08u) ? (__uint_as_float( v0.y & 0xFFFF0000u) * sc_eff) : -INFINITY;
        float a4 = (m0 & 0x10u) ? (__uint_as_float((v0.z & 0xFFFFu) << 16) * sc_eff) : -INFINITY;
        float a5 = (m0 & 0x20u) ? (__uint_as_float( v0.z & 0xFFFF0000u) * sc_eff) : -INFINITY;
        float a6 = (m0 & 0x40u) ? (__uint_as_float((v0.w & 0xFFFFu) << 16) * sc_eff) : -INFINITY;
        float a7 = (m0 & 0x80u) ? (__uint_as_float( v0.w & 0xFFFF0000u) * sc_eff) : -INFINITY;

        float b0 = (m1 & 0x01u) ? (__uint_as_float((v1.x & 0xFFFFu) << 16) * sc_eff) : -INFINITY;
        float b1 = (m1 & 0x02u) ? (__uint_as_float( v1.x & 0xFFFF0000u) * sc_eff) : -INFINITY;
        float b2 = (m1 & 0x04u) ? (__uint_as_float((v1.y & 0xFFFFu) << 16) * sc_eff) : -INFINITY;
        float b3 = (m1 & 0x08u) ? (__uint_as_float( v1.y & 0xFFFF0000u) * sc_eff) : -INFINITY;
        float b4 = (m1 & 0x10u) ? (__uint_as_float((v1.z & 0xFFFFu) << 16) * sc_eff) : -INFINITY;
        float b5 = (m1 & 0x20u) ? (__uint_as_float( v1.z & 0xFFFF0000u) * sc_eff) : -INFINITY;
        float b6 = (m1 & 0x40u) ? (__uint_as_float((v1.w & 0xFFFFu) << 16) * sc_eff) : -INFINITY;
        float b7 = (m1 & 0x80u) ? (__uint_as_float( v1.w & 0xFFFF0000u) * sc_eff) : -INFINITY;

        float lmax = fmaxf(fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), fmaxf(fmaxf(a4, a5), fmaxf(a6, a7)));
        lmax = fmaxf(lmax, fmaxf(fmaxf(fmaxf(b0, b1), fmaxf(b2, b3)), fmaxf(fmaxf(b4, b5), fmaxf(b6, b7))));

        float m_i = warp_reduce_all_max(lmax);
        float sink_eff = 0.0f;
        float m_fin_eff = m_i;
        if (sink_f32 != nullptr) {
            float sv = __ldg(sink_f32 + h);
            sink_eff = sv * LOG2E;
            m_fin_eff = fmaxf(m_i, sink_eff);
        }
        bool has_fin = (m_fin_eff > -3.4e38f);
        float safe_m = has_fin ? m_fin_eff : 0.0f;

        a0 = (m0 & 0x01u) ? exp2f(a0 - safe_m) : 0.0f;
        a1 = (m0 & 0x02u) ? exp2f(a1 - safe_m) : 0.0f;
        a2 = (m0 & 0x04u) ? exp2f(a2 - safe_m) : 0.0f;
        a3 = (m0 & 0x08u) ? exp2f(a3 - safe_m) : 0.0f;
        a4 = (m0 & 0x10u) ? exp2f(a4 - safe_m) : 0.0f;
        a5 = (m0 & 0x20u) ? exp2f(a5 - safe_m) : 0.0f;
        a6 = (m0 & 0x40u) ? exp2f(a6 - safe_m) : 0.0f;
        a7 = (m0 & 0x80u) ? exp2f(a7 - safe_m) : 0.0f;

        b0 = (m1 & 0x01u) ? exp2f(b0 - safe_m) : 0.0f;
        b1 = (m1 & 0x02u) ? exp2f(b1 - safe_m) : 0.0f;
        b2 = (m1 & 0x04u) ? exp2f(b2 - safe_m) : 0.0f;
        b3 = (m1 & 0x08u) ? exp2f(b3 - safe_m) : 0.0f;
        b4 = (m1 & 0x10u) ? exp2f(b4 - safe_m) : 0.0f;
        b5 = (m1 & 0x20u) ? exp2f(b5 - safe_m) : 0.0f;
        b6 = (m1 & 0x40u) ? exp2f(b6 - safe_m) : 0.0f;
        b7 = (m1 & 0x80u) ? exp2f(b7 - safe_m) : 0.0f;

        float lsum = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7)) +
                     ((b0 + b1) + (b2 + b3)) + ((b4 + b5) + (b6 + b7));
        float l_i = warp_reduce_all_sum(lsum);
        if (sink_f32 != nullptr) l_i += exp2f(sink_eff - safe_m);

        bool empty = (l_i <= 0.0f) || (!has_fin);
        float inv_l = empty ? 0.0f : (1.0f / l_i);

        if (lane < vecs) {
            uint4 o;
            o.x = pack_bf16_pair(a0 * inv_l, a1 * inv_l);
            o.y = pack_bf16_pair(a2 * inv_l, a3 * inv_l);
            o.z = pack_bf16_pair(a4 * inv_l, a5 * inv_l);
            o.w = pack_bf16_pair(a6 * inv_l, a7 * inv_l);
            row_v4[lane] = o;
        }
        if (lane + 32 < vecs) {
            uint4 o;
            o.x = pack_bf16_pair(b0 * inv_l, b1 * inv_l);
            o.y = pack_bf16_pair(b2 * inv_l, b3 * inv_l);
            o.z = pack_bf16_pair(b4 * inv_l, b5 * inv_l);
            o.w = pack_bf16_pair(b6 * inv_l, b7 * inv_l);
            row_v4[lane + 32] = o;
        }
        if (lane == 0) {
            float m_fin = has_fin ? (m_fin_eff * LN2) : -INFINITY;
            int64_t st_off = static_cast<int64_t>(t) * st_stride_t + static_cast<int64_t>(h) * st_stride_h;
            max_out_f32[st_off] = m_fin;
            lse_out_f32[st_off] = empty ? -INFINITY : (m_fin + logf(l_i));
        }
    }
}

template <int WARPS_PER_BLK, int LOOP_HEADS>
__global__ void sparse_mla_softmax_vec8_le768_kernel(
    uint16_t* __restrict__ scores_bf16,
    int64_t sc_stride_t,
    int64_t sc_stride_h,
    const int32_t* __restrict__ idx_i32,
    int64_t idx_stride_t,
    int64_t idx_stride_c,
    const int32_t* __restrict__ lens_i32,
    const float* __restrict__ sink_f32,
    float* __restrict__ max_out_f32,
    int64_t st_stride_t,
    int64_t st_stride_h,
    float* __restrict__ lse_out_f32,
    int B,
    int H,
    int C,
    int total_k,
    float scale
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= B) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vecs = C >> 3;

    int n_eff = C;
    if (lens_i32 != nullptr) {
        int le = __ldg(lens_i32 + t);
        n_eff = (le < C) ? le : C;
        if (n_eff < 0) n_eff = 0;
    }

    __shared__ uint32_t sh_vm32[24];
    const int32_t* idx_row = idx_i32 + static_cast<int64_t>(t) * idx_stride_t;
    for (int base = warp * 32; base < C; base += WARPS_PER_BLK * 32) {
        const int c = base + lane;
        bool v = false;
        if (c < n_eff) {
            int kidx = __ldg(idx_row + static_cast<int64_t>(c) * idx_stride_c);
            v = (kidx >= 0 && kidx < total_k);
        }
        uint32_t bm = __ballot_sync(0xFFFFFFFFu, v);
        if (lane == 0) sh_vm32[base >> 5] = bm;
    }
    __syncthreads();

    const uint8_t* sh_vm8 = reinterpret_cast<const uint8_t*>(sh_vm32);
    const uint8_t m0 = (lane < vecs) ? sh_vm8[lane] : 0u;
    const uint8_t m1 = (lane + 32 < vecs) ? sh_vm8[lane + 32] : 0u;
    const uint8_t m2 = (lane + 64 < vecs) ? sh_vm8[lane + 64] : 0u;

    const float LOG2E = 1.4426950408889634f;
    const float LN2   = 0.6931471805599453f;
    const float sc_eff = scale * LOG2E;

    const int h_start = LOOP_HEADS ? warp : (static_cast<int>(blockIdx.y) * WARPS_PER_BLK + warp);
    const int h_end   = LOOP_HEADS ? H : (h_start + 1);
    const int h_step  = LOOP_HEADS ? WARPS_PER_BLK : 1;

    for (int h = h_start; h < h_end; h += h_step) {
        if (h >= H) break;
        uint4* row_v4 = reinterpret_cast<uint4*>(
            scores_bf16 + static_cast<int64_t>(t) * sc_stride_t + static_cast<int64_t>(h) * sc_stride_h
        );

        uint4 v0 = (lane < vecs) ? row_v4[lane] : make_uint4(0u, 0u, 0u, 0u);
        uint4 v1 = (lane + 32 < vecs) ? row_v4[lane + 32] : make_uint4(0u, 0u, 0u, 0u);
        uint4 v2 = (lane + 64 < vecs) ? row_v4[lane + 64] : make_uint4(0u, 0u, 0u, 0u);

        float a0 = (m0 & 0x01u) ? (__uint_as_float((v0.x & 0xFFFFu) << 16) * sc_eff) : -INFINITY;
        float a1 = (m0 & 0x02u) ? (__uint_as_float( v0.x & 0xFFFF0000u) * sc_eff) : -INFINITY;
        float a2 = (m0 & 0x04u) ? (__uint_as_float((v0.y & 0xFFFFu) << 16) * sc_eff) : -INFINITY;
        float a3 = (m0 & 0x08u) ? (__uint_as_float( v0.y & 0xFFFF0000u) * sc_eff) : -INFINITY;
        float a4 = (m0 & 0x10u) ? (__uint_as_float((v0.z & 0xFFFFu) << 16) * sc_eff) : -INFINITY;
        float a5 = (m0 & 0x20u) ? (__uint_as_float( v0.z & 0xFFFF0000u) * sc_eff) : -INFINITY;
        float a6 = (m0 & 0x40u) ? (__uint_as_float((v0.w & 0xFFFFu) << 16) * sc_eff) : -INFINITY;
        float a7 = (m0 & 0x80u) ? (__uint_as_float( v0.w & 0xFFFF0000u) * sc_eff) : -INFINITY;

        float b0 = (m1 & 0x01u) ? (__uint_as_float((v1.x & 0xFFFFu) << 16) * sc_eff) : -INFINITY;
        float b1 = (m1 & 0x02u) ? (__uint_as_float( v1.x & 0xFFFF0000u) * sc_eff) : -INFINITY;
        float b2 = (m1 & 0x04u) ? (__uint_as_float((v1.y & 0xFFFFu) << 16) * sc_eff) : -INFINITY;
        float b3 = (m1 & 0x08u) ? (__uint_as_float( v1.y & 0xFFFF0000u) * sc_eff) : -INFINITY;
        float b4 = (m1 & 0x10u) ? (__uint_as_float((v1.z & 0xFFFFu) << 16) * sc_eff) : -INFINITY;
        float b5 = (m1 & 0x20u) ? (__uint_as_float( v1.z & 0xFFFF0000u) * sc_eff) : -INFINITY;
        float b6 = (m1 & 0x40u) ? (__uint_as_float((v1.w & 0xFFFFu) << 16) * sc_eff) : -INFINITY;
        float b7 = (m1 & 0x80u) ? (__uint_as_float( v1.w & 0xFFFF0000u) * sc_eff) : -INFINITY;

        float c0 = (m2 & 0x01u) ? (__uint_as_float((v2.x & 0xFFFFu) << 16) * sc_eff) : -INFINITY;
        float c1 = (m2 & 0x02u) ? (__uint_as_float( v2.x & 0xFFFF0000u) * sc_eff) : -INFINITY;
        float c2 = (m2 & 0x04u) ? (__uint_as_float((v2.y & 0xFFFFu) << 16) * sc_eff) : -INFINITY;
        float c3 = (m2 & 0x08u) ? (__uint_as_float( v2.y & 0xFFFF0000u) * sc_eff) : -INFINITY;
        float c4 = (m2 & 0x10u) ? (__uint_as_float((v2.z & 0xFFFFu) << 16) * sc_eff) : -INFINITY;
        float c5 = (m2 & 0x20u) ? (__uint_as_float( v2.z & 0xFFFF0000u) * sc_eff) : -INFINITY;
        float c6 = (m2 & 0x40u) ? (__uint_as_float((v2.w & 0xFFFFu) << 16) * sc_eff) : -INFINITY;
        float c7 = (m2 & 0x80u) ? (__uint_as_float( v2.w & 0xFFFF0000u) * sc_eff) : -INFINITY;

        float lmax = fmaxf(fmaxf(fmaxf(a0, a1), fmaxf(a2, a3)), fmaxf(fmaxf(a4, a5), fmaxf(a6, a7)));
        lmax = fmaxf(lmax, fmaxf(fmaxf(fmaxf(b0, b1), fmaxf(b2, b3)), fmaxf(fmaxf(b4, b5), fmaxf(b6, b7))));
        lmax = fmaxf(lmax, fmaxf(fmaxf(fmaxf(c0, c1), fmaxf(c2, c3)), fmaxf(fmaxf(c4, c5), fmaxf(c6, c7))));

        float m_i = warp_reduce_all_max(lmax);
        float sink_eff = 0.0f;
        float m_fin_eff = m_i;
        if (sink_f32 != nullptr) {
            float sv = __ldg(sink_f32 + h);
            sink_eff = sv * LOG2E;
            m_fin_eff = fmaxf(m_i, sink_eff);
        }
        bool has_fin = (m_fin_eff > -3.4e38f);
        float safe_m = has_fin ? m_fin_eff : 0.0f;

        a0 = (m0 & 0x01u) ? exp2f(a0 - safe_m) : 0.0f;
        a1 = (m0 & 0x02u) ? exp2f(a1 - safe_m) : 0.0f;
        a2 = (m0 & 0x04u) ? exp2f(a2 - safe_m) : 0.0f;
        a3 = (m0 & 0x08u) ? exp2f(a3 - safe_m) : 0.0f;
        a4 = (m0 & 0x10u) ? exp2f(a4 - safe_m) : 0.0f;
        a5 = (m0 & 0x20u) ? exp2f(a5 - safe_m) : 0.0f;
        a6 = (m0 & 0x40u) ? exp2f(a6 - safe_m) : 0.0f;
        a7 = (m0 & 0x80u) ? exp2f(a7 - safe_m) : 0.0f;

        b0 = (m1 & 0x01u) ? exp2f(b0 - safe_m) : 0.0f;
        b1 = (m1 & 0x02u) ? exp2f(b1 - safe_m) : 0.0f;
        b2 = (m1 & 0x04u) ? exp2f(b2 - safe_m) : 0.0f;
        b3 = (m1 & 0x08u) ? exp2f(b3 - safe_m) : 0.0f;
        b4 = (m1 & 0x10u) ? exp2f(b4 - safe_m) : 0.0f;
        b5 = (m1 & 0x20u) ? exp2f(b5 - safe_m) : 0.0f;
        b6 = (m1 & 0x40u) ? exp2f(b6 - safe_m) : 0.0f;
        b7 = (m1 & 0x80u) ? exp2f(b7 - safe_m) : 0.0f;

        c0 = (m2 & 0x01u) ? exp2f(c0 - safe_m) : 0.0f;
        c1 = (m2 & 0x02u) ? exp2f(c1 - safe_m) : 0.0f;
        c2 = (m2 & 0x04u) ? exp2f(c2 - safe_m) : 0.0f;
        c3 = (m2 & 0x08u) ? exp2f(c3 - safe_m) : 0.0f;
        c4 = (m2 & 0x10u) ? exp2f(c4 - safe_m) : 0.0f;
        c5 = (m2 & 0x20u) ? exp2f(c5 - safe_m) : 0.0f;
        c6 = (m2 & 0x40u) ? exp2f(c6 - safe_m) : 0.0f;
        c7 = (m2 & 0x80u) ? exp2f(c7 - safe_m) : 0.0f;

        float lsum = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7)) +
                     ((b0 + b1) + (b2 + b3)) + ((b4 + b5) + (b6 + b7)) +
                     ((c0 + c1) + (c2 + c3)) + ((c4 + c5) + (c6 + c7));
        float l_i = warp_reduce_all_sum(lsum);
        if (sink_f32 != nullptr) l_i += exp2f(sink_eff - safe_m);

        bool empty = (l_i <= 0.0f) || (!has_fin);
        float inv_l = empty ? 0.0f : (1.0f / l_i);

        if (lane < vecs) {
            uint4 o;
            o.x = pack_bf16_pair(a0 * inv_l, a1 * inv_l);
            o.y = pack_bf16_pair(a2 * inv_l, a3 * inv_l);
            o.z = pack_bf16_pair(a4 * inv_l, a5 * inv_l);
            o.w = pack_bf16_pair(a6 * inv_l, a7 * inv_l);
            row_v4[lane] = o;
        }
        if (lane + 32 < vecs) {
            uint4 o;
            o.x = pack_bf16_pair(b0 * inv_l, b1 * inv_l);
            o.y = pack_bf16_pair(b2 * inv_l, b3 * inv_l);
            o.z = pack_bf16_pair(b4 * inv_l, b5 * inv_l);
            o.w = pack_bf16_pair(b6 * inv_l, b7 * inv_l);
            row_v4[lane + 32] = o;
        }
        if (lane + 64 < vecs) {
            uint4 o;
            o.x = pack_bf16_pair(c0 * inv_l, c1 * inv_l);
            o.y = pack_bf16_pair(c2 * inv_l, c3 * inv_l);
            o.z = pack_bf16_pair(c4 * inv_l, c5 * inv_l);
            o.w = pack_bf16_pair(c6 * inv_l, c7 * inv_l);
            row_v4[lane + 64] = o;
        }
        if (lane == 0) {
            float m_fin = has_fin ? (m_fin_eff * LN2) : -INFINITY;
            int64_t st_off = static_cast<int64_t>(t) * st_stride_t + static_cast<int64_t>(h) * st_stride_h;
            max_out_f32[st_off] = m_fin;
            lse_out_f32[st_off] = empty ? -INFINITY : (m_fin + logf(l_i));
        }
    }
}

__global__ void sparse_mla_softmax_vec8_gt512_kernel(
    uint16_t* __restrict__ scores_bf16,
    int64_t sc_stride_t,
    int64_t sc_stride_h,
    const int32_t* __restrict__ idx_i32,
    int64_t idx_stride_t,
    int64_t idx_stride_c,
    const int32_t* __restrict__ lens_i32,
    const float* __restrict__ sink_f32,
    float* __restrict__ max_out_f32,
    int64_t st_stride_t,
    int64_t st_stride_h,
    float* __restrict__ lse_out_f32,
    int B,
    int H,
    int C,
    int total_k,
    float scale
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= B) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = static_cast<int>(blockIdx.y) * 8 + warp;
    const int vecs = C >> 3;

    int n_eff = C;
    if (lens_i32 != nullptr) {
        int le = __ldg(lens_i32 + t);
        n_eff = (le < C) ? le : C;
        if (n_eff < 0) n_eff = 0;
    }

    __shared__ uint32_t sh_vm32[64];
    const int32_t* idx_row = idx_i32 + static_cast<int64_t>(t) * idx_stride_t;
    if (C <= 2048) {
        for (int base = warp * 32; base < C; base += 256) {
            const int c = base + lane;
            bool v = false;
            if (c < n_eff) {
                int kidx = __ldg(idx_row + static_cast<int64_t>(c) * idx_stride_c);
                v = (kidx >= 0 && kidx < total_k);
            }
            uint32_t bm = __ballot_sync(0xFFFFFFFFu, v);
            if (lane == 0) sh_vm32[base >> 5] = bm;
        }
        __syncthreads();
    }

    if (h >= H) return;
    const uint8_t* sh_vm8 = reinterpret_cast<const uint8_t*>(sh_vm32);
    uint4* row_v4 = reinterpret_cast<uint4*>(
        scores_bf16 + static_cast<int64_t>(t) * sc_stride_t + static_cast<int64_t>(h) * sc_stride_h
    );

    const float LOG2E = 1.4426950408889634f;
    const float LN2   = 0.6931471805599453f;
    const float sc_eff = scale * LOG2E;

    float lmax = -INFINITY;
    for (int vc = lane; vc < vecs; vc += 32) {
        uint8_t m = 0u;
        if (C <= 2048) {
            m = sh_vm8[vc];
        } else {
            const int base_c = vc << 3;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int c = base_c + j;
                if (c < n_eff) {
                    int kidx = __ldg(idx_row + static_cast<int64_t>(c) * idx_stride_c);
                    if (kidx >= 0 && kidx < total_k) m |= static_cast<uint8_t>(1u << j);
                }
            }
        }
        if (m) {
            uint4 v = row_v4[vc];
            if (m & 0x01u) lmax = fmaxf(lmax, __uint_as_float((v.x & 0xFFFFu) << 16) * sc_eff);
            if (m & 0x02u) lmax = fmaxf(lmax, __uint_as_float( v.x & 0xFFFF0000u) * sc_eff);
            if (m & 0x04u) lmax = fmaxf(lmax, __uint_as_float((v.y & 0xFFFFu) << 16) * sc_eff);
            if (m & 0x08u) lmax = fmaxf(lmax, __uint_as_float( v.y & 0xFFFF0000u) * sc_eff);
            if (m & 0x10u) lmax = fmaxf(lmax, __uint_as_float((v.z & 0xFFFFu) << 16) * sc_eff);
            if (m & 0x20u) lmax = fmaxf(lmax, __uint_as_float( v.z & 0xFFFF0000u) * sc_eff);
            if (m & 0x40u) lmax = fmaxf(lmax, __uint_as_float((v.w & 0xFFFFu) << 16) * sc_eff);
            if (m & 0x80u) lmax = fmaxf(lmax, __uint_as_float( v.w & 0xFFFF0000u) * sc_eff);
        }
    }

    float m_i = warp_reduce_all_max(lmax);
    float sink_eff = 0.0f;
    float m_fin_eff = m_i;
    if (sink_f32 != nullptr) {
        float sv = __ldg(sink_f32 + h);
        sink_eff = sv * LOG2E;
        m_fin_eff = fmaxf(m_i, sink_eff);
    }
    bool has_fin = (m_fin_eff > -3.4e38f);
    float safe_m = has_fin ? m_fin_eff : 0.0f;

    float lsum = 0.0f;
    for (int vc = lane; vc < vecs; vc += 32) {
        uint8_t m = 0u;
        if (C <= 2048) {
            m = sh_vm8[vc];
        } else {
            const int base_c = vc << 3;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int c = base_c + j;
                if (c < n_eff) {
                    int kidx = __ldg(idx_row + static_cast<int64_t>(c) * idx_stride_c);
                    if (kidx >= 0 && kidx < total_k) m |= static_cast<uint8_t>(1u << j);
                }
            }
        }
        if (m) {
            uint4 v = row_v4[vc];
            if (m & 0x01u) lsum += exp2f(__uint_as_float((v.x & 0xFFFFu) << 16) * sc_eff - safe_m);
            if (m & 0x02u) lsum += exp2f(__uint_as_float( v.x & 0xFFFF0000u) * sc_eff - safe_m);
            if (m & 0x04u) lsum += exp2f(__uint_as_float((v.y & 0xFFFFu) << 16) * sc_eff - safe_m);
            if (m & 0x08u) lsum += exp2f(__uint_as_float( v.y & 0xFFFF0000u) * sc_eff - safe_m);
            if (m & 0x10u) lsum += exp2f(__uint_as_float((v.z & 0xFFFFu) << 16) * sc_eff - safe_m);
            if (m & 0x20u) lsum += exp2f(__uint_as_float( v.z & 0xFFFF0000u) * sc_eff - safe_m);
            if (m & 0x40u) lsum += exp2f(__uint_as_float((v.w & 0xFFFFu) << 16) * sc_eff - safe_m);
            if (m & 0x80u) lsum += exp2f(__uint_as_float( v.w & 0xFFFF0000u) * sc_eff - safe_m);
        }
    }

    float l_i = warp_reduce_all_sum(lsum);
    if (sink_f32 != nullptr) l_i += exp2f(sink_eff - safe_m);
    bool empty = (l_i <= 0.0f) || (!has_fin);
    float inv_l = empty ? 0.0f : (1.0f / l_i);

    for (int vc = lane; vc < vecs; vc += 32) {
        uint8_t m = 0u;
        if (!empty) {
            if (C <= 2048) {
                m = sh_vm8[vc];
            } else {
                const int base_c = vc << 3;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int c = base_c + j;
                    if (c < n_eff) {
                        int kidx = __ldg(idx_row + static_cast<int64_t>(c) * idx_stride_c);
                        if (kidx >= 0 && kidx < total_k) m |= static_cast<uint8_t>(1u << j);
                    }
                }
            }
        }
        if (!m) {
            row_v4[vc] = make_uint4(0u, 0u, 0u, 0u);
        } else {
            uint4 v = row_v4[vc];
            float p0 = (m & 0x01u) ? (exp2f(__uint_as_float((v.x & 0xFFFFu) << 16) * sc_eff - safe_m) * inv_l) : 0.0f;
            float p1 = (m & 0x02u) ? (exp2f(__uint_as_float( v.x & 0xFFFF0000u) * sc_eff - safe_m) * inv_l) : 0.0f;
            float p2 = (m & 0x04u) ? (exp2f(__uint_as_float((v.y & 0xFFFFu) << 16) * sc_eff - safe_m) * inv_l) : 0.0f;
            float p3 = (m & 0x08u) ? (exp2f(__uint_as_float( v.y & 0xFFFF0000u) * sc_eff - safe_m) * inv_l) : 0.0f;
            float p4 = (m & 0x10u) ? (exp2f(__uint_as_float((v.z & 0xFFFFu) << 16) * sc_eff - safe_m) * inv_l) : 0.0f;
            float p5 = (m & 0x20u) ? (exp2f(__uint_as_float( v.z & 0xFFFF0000u) * sc_eff - safe_m) * inv_l) : 0.0f;
            float p6 = (m & 0x40u) ? (exp2f(__uint_as_float((v.w & 0xFFFFu) << 16) * sc_eff - safe_m) * inv_l) : 0.0f;
            float p7 = (m & 0x80u) ? (exp2f(__uint_as_float( v.w & 0xFFFF0000u) * sc_eff - safe_m) * inv_l) : 0.0f;
            uint4 o;
            o.x = pack_bf16_pair(p0, p1);
            o.y = pack_bf16_pair(p2, p3);
            o.z = pack_bf16_pair(p4, p5);
            o.w = pack_bf16_pair(p6, p7);
            row_v4[vc] = o;
        }
    }
    if (lane == 0) {
        float m_fin = has_fin ? (m_fin_eff * LN2) : -INFINITY;
        int64_t st_off = static_cast<int64_t>(t) * st_stride_t + static_cast<int64_t>(h) * st_stride_h;
        max_out_f32[st_off] = m_fin;
        lse_out_f32[st_off] = empty ? -INFINITY : (m_fin + logf(l_i));
    }
}

__global__ void sparse_mla_softmax_scalar_kernel(
    uint16_t* __restrict__ scores_bf16,
    int64_t sc_stride_t,
    int64_t sc_stride_h,
    const int32_t* __restrict__ idx_i32,
    int64_t idx_stride_t,
    int64_t idx_stride_c,
    const int32_t* __restrict__ lens_i32,
    const float* __restrict__ sink_f32,
    float* __restrict__ max_out_f32,
    int64_t st_stride_t,
    int64_t st_stride_h,
    float* __restrict__ lse_out_f32,
    int B,
    int H,
    int C,
    int total_k,
    float scale
) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = static_cast<int>(blockIdx.y) * 4 + warp;
    if (t >= B || h >= H) return;

    int n_eff = C;
    if (lens_i32 != nullptr) {
        int le = __ldg(lens_i32 + t);
        n_eff = (le < C) ? le : C;
        if (n_eff < 0) n_eff = 0;
    }

    uint16_t* row = scores_bf16 + static_cast<int64_t>(t) * sc_stride_t + static_cast<int64_t>(h) * sc_stride_h;
    const int32_t* idx_row = idx_i32 + static_cast<int64_t>(t) * idx_stride_t;

    const float LOG2E = 1.4426950408889634f;
    const float LN2   = 0.6931471805599453f;
    const float sc_eff = scale * LOG2E;

    float lmax = -INFINITY;
    for (int c = lane; c < n_eff; c += 32) {
        int kidx = __ldg(idx_row + static_cast<int64_t>(c) * idx_stride_c);
        if (kidx >= 0 && kidx < total_k) {
            float s = __uint_as_float(static_cast<uint32_t>(row[c]) << 16) * sc_eff;
            lmax = fmaxf(lmax, s);
        }
    }
    float m_i = warp_reduce_all_max(lmax);
    float sink_eff = 0.0f;
    float m_fin_eff = m_i;
    if (sink_f32 != nullptr) {
        float sv = __ldg(sink_f32 + h);
        sink_eff = sv * LOG2E;
        m_fin_eff = fmaxf(m_i, sink_eff);
    }
    bool has_fin = (m_fin_eff > -3.4e38f);
    float safe_m = has_fin ? m_fin_eff : 0.0f;

    float lsum = 0.0f;
    for (int c = lane; c < n_eff; c += 32) {
        int kidx = __ldg(idx_row + static_cast<int64_t>(c) * idx_stride_c);
        if (kidx >= 0 && kidx < total_k) {
            float s = __uint_as_float(static_cast<uint32_t>(row[c]) << 16) * sc_eff;
            lsum += exp2f(s - safe_m);
        }
    }
    float l_i = warp_reduce_all_sum(lsum);
    if (sink_f32 != nullptr) l_i += exp2f(sink_eff - safe_m);
    bool empty = (l_i <= 0.0f) || (!has_fin);
    float inv_l = empty ? 0.0f : (1.0f / l_i);

    for (int c = lane; c < C; c += 32) {
        float pv = 0.0f;
        if (c < n_eff && !empty) {
            int kidx = __ldg(idx_row + static_cast<int64_t>(c) * idx_stride_c);
            if (kidx >= 0 && kidx < total_k) {
                float s = __uint_as_float(static_cast<uint32_t>(row[c]) << 16) * sc_eff;
                pv = exp2f(s - safe_m) * inv_l;
            }
        }
        row[c] = f32_to_bf16_bits(pv);
    }
    if (lane == 0) {
        float m_fin = has_fin ? (m_fin_eff * LN2) : -INFINITY;
        int64_t st_off = static_cast<int64_t>(t) * st_stride_t + static_cast<int64_t>(h) * st_stride_h;
        max_out_f32[st_off] = m_fin;
        lse_out_f32[st_off] = empty ? -INFINITY : (m_fin + logf(l_i));
    }
}

__device__ __forceinline__ uint32_t f32_to_sortable_u32(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0xFFFFFFFFu;  // NaN > +inf
    if ((u & 0x7FFFFFFFu) == 0u) return 0x80000000u;          // -0.0 == +0.0
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__global__ void fast_topk_f32_kernel(
    const float* __restrict__ scores_f32,
    int64_t sc_stride_r,
    const int32_t* __restrict__ end_i32,
    const int32_t* __restrict__ offset_i32,
    int32_t* __restrict__ out_idx_i32,
    int64_t idx_stride_r,
    float* __restrict__ out_val_f32,
    int64_t val_stride_r,
    int R,
    int N,
    int k,
    int32_t idx_oob_fill,
    float val_oob_fill
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= R) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int raw_end = (end_i32 != nullptr) ? __ldg(end_i32 + r) : N;
    int end_r = (raw_end < 0) ? 0 : ((raw_end > N) ? N : raw_end);
    int32_t off_r = (offset_i32 != nullptr) ? __ldg(offset_i32 + r) : 0;

    const float* sc_row = scores_f32 + static_cast<int64_t>(r) * sc_stride_r;
    int32_t* out_idx_row = out_idx_i32 + static_cast<int64_t>(r) * idx_stride_r;
    float* out_val_row = (out_val_f32 != nullptr) ? (out_val_f32 + static_cast<int64_t>(r) * val_stride_r) : nullptr;

    if (end_r <= k) {
        for (int i = tid; i < k; i += blockDim.x) {
            if (i < end_r) {
                out_idx_row[i] = static_cast<int32_t>(i) + off_r;
                if (out_val_row != nullptr) out_val_row[i] = __ldg(sc_row + i);
            } else {
                out_idx_row[i] = idx_oob_fill;
                if (out_val_row != nullptr) out_val_row[i] = val_oob_fill;
            }
        }
        return;
    }

    __shared__ int sh_hist[2048];
    __shared__ int sh_warp[8];
    __shared__ uint32_t sh_target;
    __shared__ int sh_rem_k;
    __shared__ int sh_chosen_cnt;
    __shared__ int sh_weq[8];
    __shared__ int sh_wtk[8];

    const bool aligned_f4 = ((reinterpret_cast<uintptr_t>(sc_row) & 15u) == 0u);
    const int n_f4 = aligned_f4 ? (end_r >> 2) : 0;
    const int tail_start = n_f4 << 2;
    const float4* sc_f4 = reinterpret_cast<const float4*>(sc_row);

    const int shifts[3] = {21, 10, 0};
    const uint32_t masks[3] = {0x7FFu, 0x7FFu, 0x3FFu};
    const int n_bins_arr[3] = {2048, 2048, 1024};

    uint32_t prefix_val = 0u;
    uint32_t prefix_mask = 0u;
    int rem_k = k;
    bool exact_cut = false;

    for (int pass = 0; pass < 3; ++pass) {
        const int shift = shifts[pass];
        const uint32_t mask = masks[pass];
        const int n_bins = n_bins_arr[pass];

        for (int b = tid; b < n_bins; b += 256) sh_hist[b] = 0;
        __syncthreads();

        if (pass == 0) {
            for (int i4 = tid; i4 < n_f4; i4 += 256) {
                float4 v = __ldg(sc_f4 + i4);
                atomicAdd(sh_hist + ((f32_to_sortable_u32(v.x) >> 21) & 0x7FFu), 1);
                atomicAdd(sh_hist + ((f32_to_sortable_u32(v.y) >> 21) & 0x7FFu), 1);
                atomicAdd(sh_hist + ((f32_to_sortable_u32(v.z) >> 21) & 0x7FFu), 1);
                atomicAdd(sh_hist + ((f32_to_sortable_u32(v.w) >> 21) & 0x7FFu), 1);
            }
            for (int i = tail_start + tid; i < end_r; i += 256) {
                atomicAdd(sh_hist + ((f32_to_sortable_u32(__ldg(sc_row + i)) >> 21) & 0x7FFu), 1);
            }
        } else {
            for (int i4 = tid; i4 < n_f4; i4 += 256) {
                float4 v = __ldg(sc_f4 + i4);
                uint32_t k0 = f32_to_sortable_u32(v.x);
                uint32_t k1 = f32_to_sortable_u32(v.y);
                uint32_t k2 = f32_to_sortable_u32(v.z);
                uint32_t k3 = f32_to_sortable_u32(v.w);
                if ((k0 & prefix_mask) == prefix_val) atomicAdd(sh_hist + ((k0 >> shift) & mask), 1);
                if ((k1 & prefix_mask) == prefix_val) atomicAdd(sh_hist + ((k1 >> shift) & mask), 1);
                if ((k2 & prefix_mask) == prefix_val) atomicAdd(sh_hist + ((k2 >> shift) & mask), 1);
                if ((k3 & prefix_mask) == prefix_val) atomicAdd(sh_hist + ((k3 >> shift) & mask), 1);
            }
            for (int i = tail_start + tid; i < end_r; i += 256) {
                uint32_t kv = f32_to_sortable_u32(__ldg(sc_row + i));
                if ((kv & prefix_mask) == prefix_val) atomicAdd(sh_hist + ((kv >> shift) & mask), 1);
            }
        }
        __syncthreads();

        const int per_thr = n_bins >> 8;
        const int b_hi = n_bins - 1 - tid * per_thr;
        int s_loc = 0;
        for (int j = 0; j < per_thr; ++j) s_loc += sh_hist[b_hi - j];

        int w_scan = s_loc;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int up = __shfl_up_sync(0xFFFFFFFFu, w_scan, off);
            if (lane >= off) w_scan += up;
        }
        if (lane == 31) sh_warp[warp] = w_scan;
        __syncthreads();

        if (warp == 0) {
            int wt = (lane < 8) ? sh_warp[lane] : 0;
            int ws = wt;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                int up = __shfl_up_sync(0xFFFFFFFFu, ws, off);
                if (lane >= off) ws += up;
            }
            if (lane < 8) sh_warp[lane] = ws - wt;
        }
        __syncthreads();

        const int my_end = sh_warp[warp] + w_scan;
        const int my_start = my_end - s_loc;
        if (my_start < rem_k && rem_k <= my_end) {
            int cum = my_start;
            for (int j = 0; j < per_thr; ++j) {
                const int b = b_hi - j;
                const int c = sh_hist[b];
                if (cum + c >= rem_k) {
                    sh_target = static_cast<uint32_t>(b);
                    sh_rem_k = rem_k - cum;
                    sh_chosen_cnt = c;
                    break;
                }
                cum += c;
            }
        }
        __syncthreads();

        prefix_val |= (sh_target << shift);
        prefix_mask |= (mask << shift);
        rem_k = sh_rem_k;
        if (rem_k == sh_chosen_cnt) {
            exact_cut = true;
            break;
        }
    }

    const uint32_t thresh = prefix_val;
    const uint32_t pmask = prefix_mask;
    const int eq_budget = rem_k;
    int eq_used = 0;
    int out_pos = 0;
    const uint32_t lane_lt_mask = (1u << lane) - 1u;

    for (int base = 0; base < end_r && out_pos < k; base += 256) {
        const int i = base + tid;
        const bool valid = (i < end_r);
        float raw_v = valid ? __ldg(sc_row + i) : 0.0f;
        const uint32_t km = valid ? (f32_to_sortable_u32(raw_v) & pmask) : 0u;

        bool take = false;
        if (exact_cut) {
            take = valid && (km >= thresh);
        } else {
            const bool is_gt = valid && (km > thresh);
            const bool is_eq = valid && (km == thresh);
            uint32_t meq = __ballot_sync(0xFFFFFFFFu, is_eq);
            if (lane == 0) sh_weq[warp] = __popc(meq);
            __syncthreads();
            int warp_eq_off = 0;
            int chunk_eq = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                int c = sh_weq[w];
                if (w < warp) warp_eq_off += c;
                chunk_eq += c;
            }
            int excl_eq = warp_eq_off + __popc(meq & lane_lt_mask);
            take = is_gt || (is_eq && (eq_used + excl_eq < eq_budget));
            eq_used += chunk_eq;
        }

        uint32_t mtk = __ballot_sync(0xFFFFFFFFu, take);
        if (lane == 0) sh_wtk[warp] = __popc(mtk);
        __syncthreads();
        int warp_tk_off = 0;
        int chunk_tk = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            int c = sh_wtk[w];
            if (w < warp) warp_tk_off += c;
            chunk_tk += c;
        }
        if (take) {
            int dst = out_pos + warp_tk_off + __popc(mtk & lane_lt_mask);
            if (dst < k) {
                out_idx_row[dst] = static_cast<int32_t>(i) + off_r;
                if (out_val_row != nullptr) out_val_row[dst] = raw_v;
            }
        }
        out_pos += chunk_tk;
        __syncthreads();
    }
}

__global__ void ep_combine_bucket_count_kernel(
    const int64_t* __restrict__ mine_tok,
    int32_t* __restrict__ tok_cnt,
    int32_t* __restrict__ overflow_flag,
    int32_t* __restrict__ tok_rows,
    int M,
    int N_tok
) {
    const int step = gridDim.x * blockDim.x;
    for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < M; r += step) {
        const int64_t t64 = __ldg(mine_tok + r);
        if (t64 >= 0 && t64 < N_tok) {
            const int t = static_cast<int>(t64);
            const int pos = atomicAdd(tok_cnt + t, 1);
            if (pos < 8) {
                tok_rows[static_cast<int64_t>(t) * 8 + pos] = r;
            } else {
                atomicAdd(overflow_flag, 1);
            }
        }
    }
}

template <int VEC8>
__global__ void ep_combine_bucket_gather_sum_bf16_kernel(
    const uint16_t* __restrict__ x_bf16,
    int64_t x_s0,
    const int32_t* __restrict__ tok_cnt,
    const int32_t* __restrict__ tok_rows,
    uint16_t* __restrict__ partial_bf16,
    int N_tok,
    int H
) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= N_tok) return;
    const int cnt_raw = __ldg(tok_cnt + t);
    const int cnt = (cnt_raw > 8) ? 8 : cnt_raw;
    const int32_t* rows_t = tok_rows + static_cast<int64_t>(t) * 8;

    if (VEC8) {
        const int v_cols = H >> 3;
        const int vc = static_cast<int>(blockIdx.y) * blockDim.x + threadIdx.x;
        if (vc >= v_cols) return;
        uint4* dst_v4 = reinterpret_cast<uint4*>(partial_bf16 + static_cast<int64_t>(t) * H);
        if (cnt <= 0) {
            dst_v4[vc] = make_uint4(0u, 0u, 0u, 0u);
            return;
        }
        const int64_t x_s0_v4 = x_s0 >> 3;
        const uint4* x_v4 = reinterpret_cast<const uint4*>(x_bf16);
        if (cnt == 1) {
            const int r0 = __ldg(rows_t);
            dst_v4[vc] = __ldg(x_v4 + static_cast<int64_t>(r0) * x_s0_v4 + vc);
            return;
        }
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int j = 0; j < cnt; ++j) {
            const int rj = __ldg(rows_t + j);
            const uint4 v = __ldg(x_v4 + static_cast<int64_t>(rj) * x_s0_v4 + vc);
            acc[0] += __uint_as_float((v.x & 0xFFFFu) << 16);
            acc[1] += __uint_as_float( v.x & 0xFFFF0000u);
            acc[2] += __uint_as_float((v.y & 0xFFFFu) << 16);
            acc[3] += __uint_as_float( v.y & 0xFFFF0000u);
            acc[4] += __uint_as_float((v.z & 0xFFFFu) << 16);
            acc[5] += __uint_as_float( v.z & 0xFFFF0000u);
            acc[6] += __uint_as_float((v.w & 0xFFFFu) << 16);
            acc[7] += __uint_as_float( v.w & 0xFFFF0000u);
        }
        uint4 out;
        out.x = pack_bf16_pair(acc[0], acc[1]);
        out.y = pack_bf16_pair(acc[2], acc[3]);
        out.z = pack_bf16_pair(acc[4], acc[5]);
        out.w = pack_bf16_pair(acc[6], acc[7]);
        dst_v4[vc] = out;
    } else {
        const int h = static_cast<int>(blockIdx.y) * blockDim.x + threadIdx.x;
        if (h >= H) return;
        uint16_t* dst = partial_bf16 + static_cast<int64_t>(t) * H;
        if (cnt <= 0) {
            dst[h] = 0u;
            return;
        }
        if (cnt == 1) {
            const int r0 = __ldg(rows_t);
            dst[h] = __ldg(x_bf16 + static_cast<int64_t>(r0) * x_s0 + h);
            return;
        }
        float acc = 0.0f;
        for (int j = 0; j < cnt; ++j) {
            const int rj = __ldg(rows_t + j);
            acc += __uint_as_float(static_cast<uint32_t>(__ldg(x_bf16 + static_cast<int64_t>(rj) * x_s0 + h)) << 16);
        }
        dst[h] = f32_to_bf16_bits(acc);
    }
}

__global__ void ep_combine_overflow_fixup_bf16_kernel(
    const uint16_t* __restrict__ x_bf16,
    int64_t x_s0,
    const int64_t* __restrict__ mine_tok,
    const int32_t* __restrict__ tok_cnt,
    const int32_t* __restrict__ overflow_flag,
    uint16_t* __restrict__ partial_bf16,
    int M,
    int N_tok,
    int H
) {
    if (__ldg(overflow_flag) == 0) return;
    for (int t = blockIdx.x; t < N_tok; t += gridDim.x) {
        if (__ldg(tok_cnt + t) <= 8) continue;
        uint16_t* dst = partial_bf16 + static_cast<int64_t>(t) * H;
        for (int h = threadIdx.x; h < H; h += blockDim.x) {
            float acc = 0.0f;
            for (int r = 0; r < M; ++r) {
                if (__ldg(mine_tok + r) == t) {
                    acc += __uint_as_float(static_cast<uint32_t>(__ldg(x_bf16 + static_cast<int64_t>(r) * x_s0 + h)) << 16);
                }
            }
            dst[h] = f32_to_bf16_bits(acc);
        }
    }
}

__global__ void fp8_einsum_decode_d128_r512_kernel(
    const uint8_t* __restrict__ aq, int64_t aq_st, int64_t aq_sh,
    const uint8_t* __restrict__ asf, int64_t asf_st, int64_t asf_sh, int64_t asf_sk, int asf_is_i32,
    const uint8_t* __restrict__ bq, int64_t bq_sh, int64_t bq_sd,
    const uint8_t* __restrict__ bsf, int64_t bsf_sh, int64_t bsf_sd, int64_t bsf_sk, int bsf_is_i32,
    uint8_t* __restrict__ oq, int64_t oq_st, int64_t oq_sh,
    int32_t* __restrict__ osf, int64_t osf_st, int64_t osf_sh,
    int T, int H, float amax_min
) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= H || t >= T) return;
    const int tid = threadIdx.x;   // 0..255 (8 warps)
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sh_a[512];
    __shared__ float sh_out[128];
    __shared__ uint8_t sh_sf[4];

    const uint16_t* a16 = reinterpret_cast<const uint16_t*>(aq + static_cast<int64_t>(t) * aq_st + static_cast<int64_t>(h) * aq_sh);
    const int r0 = tid * 2;
    const int bg_a = tid >> 4;  // r0 >> 5 in 0..15
    const uint8_t a_sc_u8 = asf_is_i32
        ? static_cast<uint8_t>((static_cast<uint32_t>(__ldg(
            reinterpret_cast<const int32_t*>(asf)
            + static_cast<int64_t>(t) * asf_st
            + static_cast<int64_t>(h) * asf_sh
            + static_cast<int64_t>(bg_a >> 2) * asf_sk)) >> ((bg_a & 3) * 8)) & 0xFFu)
        : __ldg(asf + static_cast<int64_t>(t) * asf_st + static_cast<int64_t>(h) * asf_sh + static_cast<int64_t>(bg_a) * asf_sk);
    const float sc_a = e8m0_to_f32(a_sc_u8);
    __half2_raw h2 = __musa_cvt_fp8x2_to_halfraw2(__ldg(a16 + tid), __MT_E4M3);
    float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    sh_a[r0 + 0] = f2.x * sc_a;
    sh_a[r0 + 1] = f2.y * sc_a;
    __syncthreads();

    const int r_off = lane * 16;
    const int b_grp = lane >> 1;  // 0..15
    for (int d = warp; d < 128; d += 8) {
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(
            bq + static_cast<int64_t>(h) * bq_sh + static_cast<int64_t>(d) * bq_sd) + lane);
        const uint8_t b_sc_u8 = bsf_is_i32
            ? static_cast<uint8_t>((static_cast<uint32_t>(__ldg(
                reinterpret_cast<const int32_t*>(bsf)
                + static_cast<int64_t>(h) * bsf_sh
                + static_cast<int64_t>(d) * bsf_sd
                + static_cast<int64_t>(b_grp >> 2) * bsf_sk)) >> ((b_grp & 3) * 8)) & 0xFFu)
            : __ldg(bsf + static_cast<int64_t>(h) * bsf_sh + static_cast<int64_t>(d) * bsf_sd + static_cast<int64_t>(b_grp) * bsf_sk);
        const float sc_b = e8m0_to_f32(b_sc_u8);
        float wf[8];
        cvt_fp8x8_hw_f2(wv.x, wv.y, wf);
        float s = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) s = fmaf(wf[i], sh_a[r_off + i], s);
        cvt_fp8x8_hw_f2(wv.z, wv.w, wf);
        #pragma unroll
        for (int i = 0; i < 8; ++i) s = fmaf(wf[i], sh_a[r_off + 8 + i], s);
        const float v = warp_reduce_sum(s * sc_b);
        if (lane == 0) sh_out[d] = v;
    }
    __syncthreads();

    if (tid < 128) {
        const int g = tid >> 5;
        const int gl = tid & 31;
        const float v = sh_out[tid];
        const float am = warp_reduce_all_max(fabsf(v));
        float inv_sc;
        const uint8_t exp_u = amax_to_ue8m0_fast(am, amax_min, inv_sc);
        oq[static_cast<int64_t>(t) * oq_st + static_cast<int64_t>(h) * oq_sh + tid] = f32_to_e4m3fn_u8(v * inv_sc);
        if (gl == 0) sh_sf[g] = exp_u;
    }
    __syncthreads();
    if (tid == 0) {
        const uint32_t pack = static_cast<uint32_t>(sh_sf[0])
            | (static_cast<uint32_t>(sh_sf[1]) << 8)
            | (static_cast<uint32_t>(sh_sf[2]) << 16)
            | (static_cast<uint32_t>(sh_sf[3]) << 24);
        osf[static_cast<int64_t>(t) * osf_st + static_cast<int64_t>(h) * osf_sh] = static_cast<int32_t>(pack);
    }
}

__device__ __forceinline__ uint32_t fp4_nib_to_base112_fp8(uint32_t nib) {
    uint32_t sign = (nib & 8u) << 4;
    uint32_t mag = nib & 7u;
    uint32_t body = 0u;
    switch (mag) {
        case 0u: body = 0x00u; break;
        case 1u: body = 0x00u; break;
        case 2u: body = 0x08u; break;
        case 3u: body = 0x0Cu; break;
        case 4u: body = 0x10u; break;
        case 5u: body = 0x14u; break;
        case 6u: body = 0x18u; break;
        case 7u: body = 0x1Cu; break;
    }
    return sign | body;
}

__device__ __forceinline__ uint32_t fp4_nib_to_mask112(uint32_t nib) {
    uint32_t mag = nib & 7u;
    if (mag == 0u) return 0x00u;
    if (mag == 1u) return 0x7Cu;
    return 0x78u;
}

// Branchless 1 KB SMEM SWAR MXFP4 (sf_code in [112..124]) -> FP8 E4M3FN with EXP_SHIFT=+9.
// Keep this hot kernel strictly branchless in the inner loop (even dead cold branches cause
// severe register pressure / 3.6x slowdown on MP31). Callers validate sf_code range at warmup.
__global__ void dequant_mxfp4_active_fp8_swar112_kernel(
    const uint8_t* __restrict__ bq_u8,
    const uint8_t* __restrict__ bsf_u8,
    const int32_t* __restrict__ psum_i32,
    uint8_t* __restrict__ out_fp8,
    int M_max,
    int E,
    int N,
    int num_blks_c,
    int64_t bq_se,
    int64_t bq_sn,
    int64_t bsf_se,
    int64_t bsf_sn,
    int64_t bsf_sk,
    int bsf_is_i32,
    int64_t out_se,
    int64_t out_sn
) {
    int total_m_fast = __ldg(psum_i32 + E - 1);
    if (total_m_fast > M_max) total_m_fast = M_max;
    if (total_m_fast <= 0) return;

    __shared__ int sh_e[128];
    __shared__ int sh_n_act;
    __shared__ uint32_t lut_swar[256];

    const int tid = threadIdx.x;
    {
        const uint32_t lo = static_cast<uint32_t>(tid) & 15u;
        const uint32_t hi = (static_cast<uint32_t>(tid) >> 4) & 15u;
        const uint32_t b_lo = fp4_nib_to_base112_fp8(lo);
        const uint32_t b_hi = fp4_nib_to_base112_fp8(hi);
        const uint32_t m_lo = fp4_nib_to_mask112(lo);
        const uint32_t m_hi = fp4_nib_to_mask112(hi);
        lut_swar[tid] = (b_lo | (b_hi << 8)) | ((m_lo | (m_hi << 8)) << 16);
    }
    if (tid == 0) {
        int cnt = 0;
        int prev = 0;
        for (int e = 0; e < E; ++e) {
            int cur = __ldg(psum_i32 + e);
            if (cur > total_m_fast) cur = total_m_fast;
            if (cur < prev) cur = prev;
            if (cur > prev) sh_e[cnt++] = e;
            prev = cur;
        }
        sh_n_act = cnt;
    }
    __syncthreads();

    const int n_act = sh_n_act;
    if (n_act == 0) return;

    const uint32_t blks_per_e = static_cast<uint32_t>(N) * static_cast<uint32_t>(num_blks_c);
    const uint32_t total_blks = static_cast<uint32_t>(n_act) * blks_per_e;
    const uint32_t step = static_cast<uint32_t>(gridDim.x) * blockDim.x;
    for (uint32_t gblk = static_cast<uint32_t>(blockIdx.x) * blockDim.x + tid;
         gblk < total_blks;
         gblk += step) {
        const uint32_t ai = gblk / blks_per_e;
        const uint32_t rem = gblk - ai * blks_per_e;
        const uint32_t r = rem / static_cast<uint32_t>(num_blks_c);
        const uint32_t bc = rem - r * static_cast<uint32_t>(num_blks_c);
        const int e = sh_e[ai];

        const uint8_t sf_code = bsf_is_i32
            ? static_cast<uint8_t>((static_cast<uint32_t>(
                __ldg(reinterpret_cast<const int32_t*>(bsf_u8)
                    + static_cast<int64_t>(e) * bsf_se
                    + static_cast<int64_t>(r) * bsf_sn
                    + static_cast<int64_t>(bc >> 2) * bsf_sk)
              ) >> ((bc & 3u) * 8u)) & 0xFFu)
            : __ldg(bsf_u8 + static_cast<int64_t>(e) * bsf_se + static_cast<int64_t>(r) * bsf_sn + static_cast<int64_t>(bc) * bsf_sk);

        const uint4 qv = __ldg(reinterpret_cast<const uint4*>(
            bq_u8 + static_cast<int64_t>(e) * bq_se + static_cast<int64_t>(r) * bq_sn + static_cast<int64_t>(bc) * 16));
        uint4* out_ptr = reinterpret_cast<uint4*>(
            out_fp8 + static_cast<int64_t>(e) * out_se + static_cast<int64_t>(r) * out_sn + static_cast<int64_t>(bc) * 32);

        const uint32_t k = static_cast<uint32_t>(sf_code) - 112u;
        const uint32_t d = (k == 0u) ? 0x04u : (k << 3);
        const uint32_t d2 = d | (d << 8);
        auto cvt2 = [&](uint32_t b0, uint32_t b1) -> uint32_t {
            const uint32_t e0 = lut_swar[b0];
            const uint32_t e1 = lut_swar[b1];
            const uint32_t r0 = (e0 & 0xFFFFu) + (d2 & (e0 >> 16));
            const uint32_t r1 = (e1 & 0xFFFFu) + (d2 & (e1 >> 16));
            return r0 | (r1 << 16);
        };
        uint4 o0;
        o0.x = cvt2(qv.x & 255u, (qv.x >> 8) & 255u);
        o0.y = cvt2((qv.x >> 16) & 255u, (qv.x >> 24) & 255u);
        o0.z = cvt2(qv.y & 255u, (qv.y >> 8) & 255u);
        o0.w = cvt2((qv.y >> 16) & 255u, (qv.y >> 24) & 255u);
        out_ptr[0] = o0;

        uint4 o1;
        o1.x = cvt2(qv.z & 255u, (qv.z >> 8) & 255u);
        o1.y = cvt2((qv.z >> 16) & 255u, (qv.z >> 24) & 255u);
        o1.z = cvt2(qv.w & 255u, (qv.w >> 8) & 255u);
        o1.w = cvt2((qv.w >> 16) & 255u, (qv.w >> 24) & 255u);
        out_ptr[1] = o1;
    }
}

// Direct FP8(gk=32) -> FP8(blk128) rescaler for active dispatched rows (skips BF16 _dequant(a)).
__global__ void rescale_active_fp8_gk32_to_blk128_kernel(
    const uint8_t* __restrict__ aq_u8,
    int64_t aq_s0,
    const uint8_t* __restrict__ asf_u8,
    int64_t asf_s0,
    int64_t asf_s1,
    int asf_is_i32,
    const int32_t* __restrict__ psum_i32,
    int E,
    int M_max,
    int K,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ blk_sc,
    float w_inv_scale
) {
    int total_m = __ldg(psum_i32 + E - 1);
    if (total_m > M_max) total_m = M_max;
    const int m = static_cast<int>(blockIdx.x);
    if (m >= total_m) return;

    const int num_blks = K >> 7;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = static_cast<int>(blockIdx.y) * 8 + warp;
    if (b >= num_blks) return;

    uint8_t sc4[4];
    if (asf_is_i32) {
        const uint32_t sw = static_cast<uint32_t>(__ldg(
            reinterpret_cast<const int32_t*>(asf_u8) + static_cast<int64_t>(m) * asf_s0 + static_cast<int64_t>(b) * asf_s1));
        sc4[0] = sw & 0xFFu;
        sc4[1] = (sw >> 8) & 0xFFu;
        sc4[2] = (sw >> 16) & 0xFFu;
        sc4[3] = (sw >> 24) & 0xFFu;
    } else {
        const uint8_t* p = asf_u8 + static_cast<int64_t>(m) * asf_s0 + static_cast<int64_t>(b * 4) * asf_s1;
        sc4[0] = __ldg(p);
        sc4[1] = __ldg(p + asf_s1);
        sc4[2] = __ldg(p + 2 * asf_s1);
        sc4[3] = __ldg(p + 3 * asf_s1);
    }
    uint8_t smax = sc4[0];
    if (sc4[1] > smax) smax = sc4[1];
    if (sc4[2] > smax) smax = sc4[2];
    if (sc4[3] > smax) smax = sc4[3];
    if (lane == 0) {
        const float sc_f = (smax == 0) ? 0.0f : __uint_as_float(static_cast<uint32_t>(smax) << 23);
        blk_sc[static_cast<int64_t>(m) * num_blks + b] = sc_f * w_inv_scale;
    }

    const int sub = lane >> 3;
    const uint32_t qword = __ldg(reinterpret_cast<const uint32_t*>(aq_u8 + static_cast<int64_t>(m) * aq_s0 + b * 128) + lane);
    uint32_t* out_w = reinterpret_cast<uint32_t*>(out_fp8 + static_cast<int64_t>(m) * K + b * 128);
    if (sc4[sub] == smax) {
        out_w[lane] = qword;
    } else {
        const int diff = static_cast<int>(smax) - static_cast<int>(sc4[sub]);
        if (diff >= 16) {
            out_w[lane] = 0u;
        } else {
            const float mult = __uint_as_float(static_cast<uint32_t>(127 - diff) << 23);
            const __half2_raw h0 = __musa_cvt_fp8x2_to_halfraw2(static_cast<__mt_fp8x2_storage_t>(qword & 0xFFFFu), __MT_E4M3);
            const __half2_raw h1 = __musa_cvt_fp8x2_to_halfraw2(static_cast<__mt_fp8x2_storage_t>(qword >> 16), __MT_E4M3);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
            out_w[lane] = f32x4_to_e4m3fn_u32(f0.x * mult, f0.y * mult, f1.x * mult, f1.y * mult);
        }
    }
}

// =========================================================================
// Round 11: Non-graph Decode metadata / sampler / ZOS MP31 kernels
// =========================================================================

struct Mp31RatioSpec {
    int count;
    int ratios[8];
    int cbs[8];
};

__device__ __forceinline__ int32_t mp31_floordiv_i32(int32_t a, int32_t b) {
    int32_t q = a / b;
    int32_t r = a % b;
    if ((r != 0) && ((r < 0) != (b < 0))) --q;
    return q;
}

__device__ __forceinline__ int32_t mp31_pymod_i32(int32_t a, int32_t b) {
    int32_t r = a % b;
    if ((r != 0) && ((r < 0) != (b < 0))) r += b;
    return r;
}

__device__ __forceinline__ bool mp31_is_nan_f32(float v) {
    return (__float_as_uint(v) & 0x7FFFFFFFu) > 0x7F800000u;
}

__device__ __forceinline__ bool mp31_is_finite_f32(float v) {
    return (__float_as_uint(v) & 0x7F800000u) < 0x7F800000u;
}

__device__ __forceinline__ float mp31_neg_inf_f32() {
    return __uint_as_float(0xFF800000u);
}

__device__ __forceinline__ float mp31_bf16_u16_to_f32(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ float mp31_fp16_u16_to_f32(uint16_t u) {
    __half h;
    *reinterpret_cast<uint16_t*>(&h) = u;
    return __half2float(h);
}

__device__ __forceinline__ uint16_t mp31_f32_to_bf16_u16(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding) >> 16);
}

__global__ void prepare_v4_decode_metadata_kernel(
    const int32_t* __restrict__ seqlens_q,
    const int32_t* __restrict__ seqlens_k,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ block_tables_in,
    const int32_t* __restrict__ block_tables_offsets,
    const int32_t* __restrict__ state_block_idx_in,
    const uint8_t* __restrict__ is_placeholder,
    int32_t* __restrict__ positions,
    uint8_t* __restrict__ valid_token_mask,
    uint8_t* __restrict__ gate_force_random,
    uint8_t* __restrict__ fix_routing_mask,
    int32_t* __restrict__ context_lens,
    int32_t* __restrict__ klen, int64_t klen_s0,
    int32_t* __restrict__ kv_ca_index_offset_len, int64_t kv_ca_s0, int64_t kv_ca_s1,
    int32_t* __restrict__ kv_swa_index_offset_len, int64_t kv_swa_s0,
    int32_t* __restrict__ slot_mapping_store_swa,
    int32_t* __restrict__ query_indices,
    int32_t* __restrict__ state_block_idx_out,
    int32_t* __restrict__ positions_c, int64_t pos_ca_s0,
    int32_t* __restrict__ slot_mapping_store_ca, int64_t slot_ca_s0,
    int32_t n_seq,
    int32_t total_q,
    int32_t max_num_blocks,
    int32_t window_size,
    int32_t swa_block_size,
    int32_t force_load_balance,
    Mp31RatioSpec ca_spec,
    Mp31RatioSpec dense_spec,
    Mp31RatioSpec sparse_spec
) {
    const int32_t seq_idx = static_cast<int32_t>(blockIdx.x);
    if (seq_idx >= n_seq) return;
    const int32_t sq = seqlens_q[seq_idx];
    if (sq <= 0) return;
    const int32_t sk = seqlens_k[seq_idx];
    const int32_t q_base = (seq_idx == 0) ? 0 : cu_seqlens_q[seq_idx - 1];
    const int32_t state_id = state_block_idx_in[seq_idx];
    const uint8_t is_pad = (is_placeholder[seq_idx] != 0) ? 1 : 0;
    const uint8_t valid_u8 = is_pad ? 0 : 1;
    const uint8_t force_u8 = force_load_balance ? 1 : 0;
    const int32_t q_id_val = is_pad ? 998244353 : seq_idx;
    const int32_t start_pos = sk - sq;
    const int32_t bt_offset = (ca_spec.count > 0 && block_tables_offsets != nullptr)
        ? block_tables_offsets[seq_idx] : 0;

    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < sq; j += static_cast<int32_t>(blockDim.x)) {
        const int32_t q_off = q_base + j;
        if (q_off < 0 || q_off >= total_q) continue;
        const int32_t pos = start_pos + j;
        const int32_t ctx_len = pos + 1;

        positions[q_off] = pos;
        valid_token_mask[q_off] = valid_u8;
        gate_force_random[q_off] = force_u8;
        fix_routing_mask[q_off] = 0;
        context_lens[q_off] = ctx_len;

        for (int si = 0; si < sparse_spec.count; ++si) {
            const int32_t ratio = sparse_spec.ratios[si];
            klen[static_cast<int64_t>(si) * klen_s0 + q_off] = mp31_floordiv_i32(ctx_len, ratio);
        }

        for (int di = 0; di < dense_spec.count; ++di) {
            const int32_t ratio = dense_spec.ratios[di];
            const int32_t tpb = dense_spec.cbs[di];
            const int64_t base_idx = static_cast<int64_t>(di) * kv_ca_s0 + static_cast<int64_t>(q_off) * kv_ca_s1;
            kv_ca_index_offset_len[base_idx + 0] = q_off * max_num_blocks * tpb;
            kv_ca_index_offset_len[base_idx + 1] = mp31_floordiv_i32(ctx_len, ratio);
        }

        const int32_t swa_len = (ctx_len < window_size) ? ctx_len : window_size;
        const int32_t window_start_pos = pos - swa_len + 1;
        const int32_t swa_off = state_id * swa_block_size + mp31_pymod_i32(window_start_pos, swa_block_size);
        const int64_t swa_base = static_cast<int64_t>(q_off) * kv_swa_s0;
        kv_swa_index_offset_len[swa_base + 0] = swa_off;
        kv_swa_index_offset_len[swa_base + 1] = swa_len;
        slot_mapping_store_swa[q_off] = state_id * swa_block_size + mp31_pymod_i32(pos, swa_block_size);
        query_indices[q_off] = q_id_val;
        state_block_idx_out[q_off] = state_id;

        for (int ci = 0; ci < ca_spec.count; ++ci) {
            const int32_t ratio = ca_spec.ratios[ci];
            const int32_t cbs = ca_spec.cbs[ci];
            const int32_t cn_idx = mp31_floordiv_i32(pos, ratio);
            if (mp31_pymod_i32(ctx_len, ratio) == 0) {
                positions_c[static_cast<int64_t>(ci) * pos_ca_s0 + q_off] = cn_idx * ratio;
                const int32_t bt_blk = block_tables_in[bt_offset + mp31_floordiv_i32(cn_idx, cbs)];
                slot_mapping_store_ca[static_cast<int64_t>(ci) * slot_ca_s0 + q_off] =
                    bt_blk * cbs + mp31_pymod_i32(cn_idx, cbs);
            } else {
                positions_c[static_cast<int64_t>(ci) * pos_ca_s0 + q_off] = 0;
                slot_mapping_store_ca[static_cast<int64_t>(ci) * slot_ca_s0 + q_off] = -1;
            }
        }
    }
}

__global__ void copy_block_tables_kernel(
    const int32_t* __restrict__ seqlens_q,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ block_tables_in,
    const int32_t* __restrict__ block_tables_offsets,
    int32_t* __restrict__ block_tables_out,
    int64_t bt_out_s0,
    int32_t n_seq,
    int32_t max_num_blocks,
    int32_t total_q,
    int32_t total_blocks
) {
    const int32_t seq_idx = static_cast<int32_t>(blockIdx.x);
    const int32_t q_idx = static_cast<int32_t>(blockIdx.y);
    if (seq_idx >= n_seq) return;
    const int32_t sq = seqlens_q[seq_idx];
    if (q_idx >= sq) return;
    const int32_t q_base = (seq_idx == 0) ? 0 : cu_seqlens_q[seq_idx - 1];
    const int32_t q_off = q_base + q_idx;
    if (q_off < 0 || q_off >= total_q) return;
    const int32_t offset_start = block_tables_offsets[seq_idx];
    int32_t num_blocks = block_tables_offsets[seq_idx + 1] - offset_start;
    if (num_blocks > max_num_blocks) num_blocks = max_num_blocks;
    if (offset_start < 0 || offset_start >= total_blocks) return;
    if (offset_start + num_blocks > total_blocks) num_blocks = total_blocks - offset_start;
    int32_t* out_row = block_tables_out + static_cast<int64_t>(q_off) * bt_out_s0;
    const int32_t* in_ptr = block_tables_in + offset_start;
    for (int32_t b = static_cast<int32_t>(threadIdx.x); b < num_blocks; b += static_cast<int32_t>(blockDim.x)) {
        out_row[b] = in_ptr[b];
    }
}

struct Mp31Top2Idx {
    float m1;
    int32_t i1;
    float m2;
};

__device__ __forceinline__ void mp31_top2_push(Mp31Top2Idx& acc, float v, int32_t idx) {
    if (v > acc.m1 || (v == acc.m1 && idx < acc.i1)) {
        acc.m2 = acc.m1;
        acc.m1 = v;
        acc.i1 = idx;
    } else if (v > acc.m2) {
        acc.m2 = v;
    }
}

__device__ __forceinline__ Mp31Top2Idx mp31_top2_merge(const Mp31Top2Idx& a, const Mp31Top2Idx& b) {
    if (a.m1 > b.m1 || (a.m1 == b.m1 && a.i1 < b.i1)) {
        return {a.m1, a.i1, (a.m2 > b.m1) ? a.m2 : b.m1};
    }
    return {b.m1, b.i1, (b.m2 > a.m1) ? b.m2 : a.m1};
}

template <int THREADS>
__global__ void fused_sample_greedy_fast_kernel(
    const void* __restrict__ logits,
    int64_t logits_s0,
    const float* __restrict__ temperatures,
    const float* __restrict__ top_ps,
    const int32_t* __restrict__ top_ks,
    void* __restrict__ logprobs,
    int64_t logprobs_s0,
    int32_t* __restrict__ candidate_token_ids,
    float* __restrict__ lse_workspace,
    int64_t lse_s0,
    int32_t* __restrict__ bad_flag,
    int32_t B,
    int32_t V,
    int32_t is_bf16_logits,
    int32_t is_bf16_logprobs,
    int32_t do_sample
) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (row >= B || V <= 0) return;

    const float temp = temperatures[row];
    const float top_p = top_ps[row];
    const int32_t top_k = top_ks[row];
    const bool strict_zero = (temp <= 0.0f) && !mp31_is_nan_f32(temp);
    // Allow tiny positive temp when gap/temp > 90 (below checked after scan) and top_k won't retain k>=2 non-zero entries
    const bool tiny_pos = (temp > 0.0f) && (temp <= 1e-5f) && (top_k < 0 || top_k == 1 || top_p < 1.0f);
    const bool meta_ok = (strict_zero || tiny_pos) && (top_k != 0) && !mp31_is_nan_f32(top_p);
    if (!meta_ok) {
        if (tid == 0) atomicOr(bad_flag, 1);
        return;  // Uniform CTA exit before any __syncthreads()
    }

    const float neg_inf = mp31_neg_inf_f32();
    Mp31Top2Idx acc = {neg_inf, 0x7FFFFFFF, neg_inf};
    uint32_t has_nan = 0u;

    if (!is_bf16_logits) {
        const float* row_ptr = reinterpret_cast<const float*>(logits) + static_cast<int64_t>(row) * logits_s0;
        const bool vec4_ok = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);
        const int32_t v4 = vec4_ok ? (V & ~3) : 0;
        for (int32_t col4 = tid * 4; col4 < v4; col4 += THREADS * 4) {
            const float4 f4 = *reinterpret_cast<const float4*>(row_ptr + col4);
            if (mp31_is_nan_f32(f4.x) || mp31_is_nan_f32(f4.y) || mp31_is_nan_f32(f4.z) || mp31_is_nan_f32(f4.w)) {
                has_nan = 1u;
            }
            mp31_top2_push(acc, f4.x, col4 + 0);
            mp31_top2_push(acc, f4.y, col4 + 1);
            mp31_top2_push(acc, f4.z, col4 + 2);
            mp31_top2_push(acc, f4.w, col4 + 3);
        }
        for (int32_t col = v4 + tid; col < V; col += THREADS) {
            const float v = row_ptr[col];
            if (mp31_is_nan_f32(v)) has_nan = 1u;
            mp31_top2_push(acc, v, col);
        }
    } else {
        const uint16_t* row_ptr = reinterpret_cast<const uint16_t*>(logits) + static_cast<int64_t>(row) * logits_s0;
        const bool vec4_ok = ((reinterpret_cast<uintptr_t>(row_ptr) & 7u) == 0u);
        const int32_t v4 = vec4_ok ? (V & ~3) : 0;
        for (int32_t col4 = tid * 4; col4 < v4; col4 += THREADS * 4) {
            const uint2 u2 = *reinterpret_cast<const uint2*>(row_ptr + col4);
            const uint16_t a0 = static_cast<uint16_t>(u2.x & 0xFFFFu);
            const uint16_t a1 = static_cast<uint16_t>(u2.x >> 16);
            const uint16_t a2 = static_cast<uint16_t>(u2.y & 0xFFFFu);
            const uint16_t a3 = static_cast<uint16_t>(u2.y >> 16);
            const float f0 = mp31_bf16_u16_to_f32(a0);
            const float f1 = mp31_bf16_u16_to_f32(a1);
            const float f2 = mp31_bf16_u16_to_f32(a2);
            const float f3 = mp31_bf16_u16_to_f32(a3);
            if (mp31_is_nan_f32(f0) || mp31_is_nan_f32(f1) || mp31_is_nan_f32(f2) || mp31_is_nan_f32(f3)) {
                has_nan = 1u;
            }
            mp31_top2_push(acc, f0, col4 + 0);
            mp31_top2_push(acc, f1, col4 + 1);
            mp31_top2_push(acc, f2, col4 + 2);
            mp31_top2_push(acc, f3, col4 + 3);
        }
        for (int32_t col = v4 + tid; col < V; col += THREADS) {
            const float v = mp31_bf16_u16_to_f32(row_ptr[col]);
            if (mp31_is_nan_f32(v)) has_nan = 1u;
            mp31_top2_push(acc, v, col);
        }
    }

    __shared__ Mp31Top2Idx s_top[THREADS];
    __shared__ uint32_t s_nan[THREADS];
    __shared__ int32_t s_row_ok;
    __shared__ int32_t s_best_idx;
    __shared__ float s_best_val;
    s_top[tid] = acc;
    s_nan[tid] = has_nan;
    __syncthreads();

    for (int stride = THREADS >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_top[tid] = mp31_top2_merge(s_top[tid], s_top[tid + stride]);
            s_nan[tid] |= s_nan[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        const Mp31Top2Idx win = s_top[0];
        const bool finite_max = mp31_is_finite_f32(win.m1);
        const bool no_nan = (s_nan[0] == 0u);
        const float gap = win.m1 - win.m2;
        const bool pos_gap_ok = tiny_pos && finite_max && (win.m2 < win.m1) && (gap > temp * 90.0f);
        const bool ok = no_nan && finite_max && (win.i1 >= 0) && (win.i1 < V) && (strict_zero || pos_gap_ok);
        s_row_ok = ok ? 1 : 0;
        s_best_idx = win.i1;
        s_best_val = win.m1;
        if (!ok) {
            atomicOr(bad_flag, 1);
        }
    }
    __syncthreads();

    if (s_row_ok == 0) return;  // Uniform CTA exit

    const int32_t best_idx = s_best_idx;
    const float best_val = s_best_val;
    const bool write_finite_neg = (!strict_zero) && (top_k < 0) && (top_p >= 1.0f);

    if (tid == 0) {
        lse_workspace[static_cast<int64_t>(row) * lse_s0 + 0] = 0.0f;
        lse_workspace[static_cast<int64_t>(row) * lse_s0 + 1] = -best_val;
        if (do_sample && candidate_token_ids != nullptr) {
            candidate_token_ids[row] = best_idx;
        }
    }

    if (!write_finite_neg) {
        if (!is_bf16_logprobs) {
            float* out_row = reinterpret_cast<float*>(logprobs) + static_cast<int64_t>(row) * logprobs_s0;
            const bool vec4_ok = ((reinterpret_cast<uintptr_t>(out_row) & 15u) == 0u);
            const uint4 neg_inf_u4 = make_uint4(0xFF800000u, 0xFF800000u, 0xFF800000u, 0xFF800000u);
            const int32_t v4 = vec4_ok ? (V & ~3) : 0;
            for (int32_t col4 = tid * 4; col4 < v4; col4 += THREADS * 4) {
                *reinterpret_cast<uint4*>(out_row + col4) = neg_inf_u4;
            }
            for (int32_t col = v4 + tid; col < V; col += THREADS) {
                out_row[col] = neg_inf;
            }
            __syncthreads();
            if (tid == 0) out_row[best_idx] = 0.0f;
        } else {
            uint16_t* out_row = reinterpret_cast<uint16_t*>(logprobs) + static_cast<int64_t>(row) * logprobs_s0;
            const bool vec4_ok = ((reinterpret_cast<uintptr_t>(out_row) & 7u) == 0u);
            const uint2 neg_inf_u2 = make_uint2(0xFF80FF80u, 0xFF80FF80u);
            const int32_t v4 = vec4_ok ? (V & ~3) : 0;
            for (int32_t col4 = tid * 4; col4 < v4; col4 += THREADS * 4) {
                *reinterpret_cast<uint2*>(out_row + col4) = neg_inf_u2;
            }
            for (int32_t col = v4 + tid; col < V; col += THREADS) {
                out_row[col] = 0xFF80u;
            }
            __syncthreads();
            if (tid == 0) out_row[best_idx] = 0x0000u;
        }
    } else {
        const float inv_t = 1.0f / temp;
        for (int32_t col = tid; col < V; col += THREADS) {
            const float x = is_bf16_logits
                ? mp31_bf16_u16_to_f32(reinterpret_cast<const uint16_t*>(logits)[static_cast<int64_t>(row) * logits_s0 + col])
                : reinterpret_cast<const float*>(logits)[static_cast<int64_t>(row) * logits_s0 + col];
            const float out_v = (col == best_idx) ? 0.0f : ((x - best_val) * inv_t);
            if (!is_bf16_logprobs) {
                reinterpret_cast<float*>(logprobs)[static_cast<int64_t>(row) * logprobs_s0 + col] = out_v;
            } else {
                reinterpret_cast<uint16_t*>(logprobs)[static_cast<int64_t>(row) * logprobs_s0 + col] = mp31_f32_to_bf16_u16(out_v);
            }
        }
    }
}

__global__ void prepare_verification_metadata_kernel(
    const int32_t* __restrict__ ftp,
    const int32_t* __restrict__ seqlen_q,
    int32_t* __restrict__ row_to_req,
    int32_t* __restrict__ local_step,
    uint8_t* __restrict__ is_verify,
    int32_t req_cnt,
    int32_t total_q
) {
    const int32_t req = static_cast<int32_t>(blockIdx.x);
    if (req >= req_cnt) return;
    const int32_t start = ftp[req];
    const int32_t length = seqlen_q[req];
    for (int32_t step = static_cast<int32_t>(threadIdx.x); step < length; step += static_cast<int32_t>(blockDim.x)) {
        const int32_t row = start + step;
        if (row >= 0 && row < total_q) {
            row_to_req[row] = req;
            local_step[row] = step;
            is_verify[row] = (step + 1 < length) ? 1 : 0;
        }
    }
}

__global__ void expand_sampling_params_kernel(
    const float* __restrict__ temperatures,
    const float* __restrict__ top_ps,
    const int32_t* __restrict__ top_ks,
    const int32_t* __restrict__ sample_positions,
    const uint64_t* __restrict__ seq_seeds,
    const int32_t* __restrict__ row_to_req,
    const int32_t* __restrict__ local_step,
    float* __restrict__ temperatures_q,
    float* __restrict__ top_ps_q,
    int32_t* __restrict__ top_ks_q,
    int32_t* __restrict__ sample_positions_q,
    uint64_t* __restrict__ seq_seeds_q,
    int32_t total_q,
    int32_t req_cnt,
    int32_t hash_mul
) {
    const int32_t row = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    if (row >= total_q) return;
    const int32_t req = row_to_req[row];
    if (req < 0 || req >= req_cnt) return;
    temperatures_q[row] = temperatures[req];
    top_ps_q[row] = top_ps[req];
    top_ks_q[row] = top_ks[req];
    sample_positions_q[row] = sample_positions[req] + local_step[row] * hash_mul;
    seq_seeds_q[row] = seq_seeds[req];
}

__device__ __forceinline__ int64_t mp31_read_idx(const void* ptr, int64_t off, int idx_is_i64) {
    return idx_is_i64
        ? reinterpret_cast<const int64_t*>(ptr)[off]
        : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[off]);
}

__device__ __forceinline__ float mp31_read_float_kind(const void* ptr, int64_t off, int val_kind) {
    if (val_kind == 0) return reinterpret_cast<const float*>(ptr)[off];
    if (val_kind == 1) return mp31_fp16_u16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[off]);
    return mp31_bf16_u16_to_f32(reinterpret_cast<const uint16_t*>(ptr)[off]);
}

__device__ __forceinline__ void mp31_write_float_kind(void* ptr, int64_t off, float v, int val_kind) {
    if (val_kind == 0) {
        reinterpret_cast<float*>(ptr)[off] = v;
    } else if (val_kind == 1) {
        __half h = __float2half(v);
        reinterpret_cast<uint16_t*>(ptr)[off] = *reinterpret_cast<const uint16_t*>(&h);
    } else {
        reinterpret_cast<uint16_t*>(ptr)[off] = mp31_f32_to_bf16_u16(v);
    }
}

__global__ void map_lookup_by_index_kernel(
    const void* __restrict__ value, int64_t val_s0,
    const void* __restrict__ query, int64_t query_s0,
    void* __restrict__ out, int64_t out_s0,
    int32_t rows, int32_t width,
    int val_kind, int q_is_i64
) {
    const int32_t row = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    if (row >= rows) return;
    const int64_t col = mp31_read_idx(query, static_cast<int64_t>(row) * query_s0, q_is_i64);
    const bool inb = (col >= 0) && (col < width);
    const int64_t out_off = static_cast<int64_t>(row) * out_s0;
    const int64_t val_off = static_cast<int64_t>(row) * val_s0 + (inb ? col : 0);
    if (val_kind <= 2) {
        const float oob = mp31_neg_inf_f32();
        if (val_kind == 0) {
            reinterpret_cast<float*>(out)[out_off] = inb ? reinterpret_cast<const float*>(value)[val_off] : oob;
        } else if (val_kind == 1) {
            reinterpret_cast<uint16_t*>(out)[out_off] = inb ? reinterpret_cast<const uint16_t*>(value)[val_off] : 0xFC00u;
        } else {
            reinterpret_cast<uint16_t*>(out)[out_off] = inb ? reinterpret_cast<const uint16_t*>(value)[val_off] : 0xFF80u;
        }
    } else if (val_kind == 3) {
        reinterpret_cast<int32_t*>(out)[out_off] = inb ? reinterpret_cast<const int32_t*>(value)[val_off] : -1;
    } else {
        reinterpret_cast<int64_t*>(out)[out_off] = inb ? reinterpret_cast<const int64_t*>(value)[val_off] : -1LL;
    }
}

template <int THREADS>
__global__ void map_lookup_by_key_kernel(
    const void* __restrict__ key, int64_t key_s0,
    const void* __restrict__ value, int64_t val_s0,
    const void* __restrict__ query, int64_t query_s0,
    void* __restrict__ out, int64_t out_s0,
    int32_t rows, int32_t width,
    int val_kind, int key_is_i64, int q_is_i64
) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (row >= rows) return;

    const int64_t qval = mp31_read_idx(query, static_cast<int64_t>(row) * query_s0, q_is_i64);
    float best = mp31_neg_inf_f32();
    int32_t best_col = -1;
    const int64_t key_base = static_cast<int64_t>(row) * key_s0;
    const int64_t val_base = static_cast<int64_t>(row) * val_s0;

    for (int32_t j = tid; j < width; j += THREADS) {
        if (mp31_read_idx(key, key_base + j, key_is_i64) == qval) {
            best = mp31_read_float_kind(value, val_base + j, val_kind);
            best_col = j;
        }
    }

    __shared__ float s_val[THREADS];
    __shared__ int32_t s_col[THREADS];
    s_val[tid] = best;
    s_col[tid] = best_col;
    __syncthreads();

    for (int stride = THREADS >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_col[tid + stride] > s_col[tid]) {
                s_val[tid] = s_val[tid + stride];
                s_col[tid] = s_col[tid + stride];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        const float res = (s_col[0] >= 0) ? s_val[0] : mp31_neg_inf_f32();
        mp31_write_float_kind(out, static_cast<int64_t>(row) * out_s0, res, val_kind);
    }
}

__global__ void gather_rows_zero_oob_linear_u32_kernel(
    const uint8_t* __restrict__ x, int64_t x_byte_s0,
    const void* __restrict__ index, int idx_is_i64,
    uint8_t* __restrict__ y, int64_t y_byte_s0,
    int64_t N, int64_t M, int32_t u32_per_row
) {
    const int64_t gid = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + static_cast<int64_t>(threadIdx.x);
    const int64_t total = M * static_cast<int64_t>(u32_per_row);
    if (gid >= total) return;
    const int64_t row = gid / u32_per_row;
    const int32_t col = static_cast<int32_t>(gid % u32_per_row);
    const int64_t src_row = mp31_read_idx(index, row, idx_is_i64);
    uint32_t* y_u32 = reinterpret_cast<uint32_t*>(y + row * y_byte_s0);
    if (src_row >= 0 && src_row < N) {
        const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x + src_row * x_byte_s0);
        y_u32[col] = x_u32[col];
    } else {
        y_u32[col] = 0u;
    }
}

__global__ void gather_rows_zero_oob_2d_u32_kernel(
    const uint8_t* __restrict__ x, int64_t x_byte_s0,
    const void* __restrict__ index, int idx_is_i64,
    uint8_t* __restrict__ y, int64_t y_byte_s0,
    int64_t N, int64_t M, int32_t u32_per_row
) {
    const int64_t row = static_cast<int64_t>(blockIdx.y);
    const int32_t col = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    if (row >= M || col >= u32_per_row) return;
    const int64_t src_row = mp31_read_idx(index, row, idx_is_i64);
    uint32_t* y_u32 = reinterpret_cast<uint32_t*>(y + row * y_byte_s0);
    if (src_row >= 0 && src_row < N) {
        const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x + src_row * x_byte_s0);
        y_u32[col] = x_u32[col];
    } else {
        y_u32[col] = 0u;
    }
}

__global__ void gather_rows_zero_oob_2d_u8_kernel(
    const uint8_t* __restrict__ x, int64_t x_byte_s0,
    const void* __restrict__ index, int idx_is_i64,
    uint8_t* __restrict__ y, int64_t y_byte_s0,
    int64_t N, int64_t M, int32_t bytes_per_row
) {
    const int64_t row = static_cast<int64_t>(blockIdx.y);
    const int32_t col = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    if (row >= M || col >= bytes_per_row) return;
    const int64_t src_row = mp31_read_idx(index, row, idx_is_i64);
    uint8_t* y_ptr = y + row * y_byte_s0;
    if (src_row >= 0 && src_row < N) {
        const uint8_t* x_ptr = x + src_row * x_byte_s0;
        y_ptr[col] = x_ptr[col];
    } else {
        y_ptr[col] = 0u;
    }
}

__global__ void gather_input_ids_zos_kernel(
    const int32_t* __restrict__ fresh_tokens, int64_t fresh_s0,
    const int32_t* __restrict__ prev_sampled_token_ids,
    const int32_t* __restrict__ prev_predict_token_ids, int64_t prev_pred_s0,
    const int32_t* __restrict__ remap,
    const int32_t* __restrict__ seqlens_q,
    const int32_t* __restrict__ cu_seqlens_q,
    int32_t* __restrict__ out_input_ids,
    int32_t n_seq,
    int32_t max_seqlen_q,
    int32_t prev_n_seq,
    int32_t nextn,
    int32_t total_q
) {
    const int32_t seq_idx = static_cast<int32_t>(blockIdx.x);
    if (seq_idx >= n_seq) return;
    int32_t sq = seqlens_q[seq_idx];
    if (sq > max_seqlen_q) sq = max_seqlen_q;
    if (sq <= 0) return;
    const int32_t q_base = (seq_idx == 0) ? 0 : cu_seqlens_q[seq_idx - 1];
    const int32_t pidx = remap[seq_idx];

    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < sq; j += static_cast<int32_t>(blockDim.x)) {
        const int32_t q_off = q_base + j;
        if (q_off < 0 || q_off >= total_q) continue;
        int32_t val;
        if (pidx >= 0) {
            if (j == 0) {
                val = (prev_n_seq > 0 && pidx < prev_n_seq) ? prev_sampled_token_ids[pidx] : 0;
            } else {
                if (prev_n_seq > 0 && pidx < prev_n_seq && nextn > 0) {
                    int32_t c = j - 1;
                    if (c >= nextn) c = nextn - 1;
                    val = prev_predict_token_ids[static_cast<int64_t>(pidx) * prev_pred_s0 + c];
                } else {
                    val = 0;
                }
            }
        } else {
            val = fresh_tokens[static_cast<int64_t>(seq_idx) * fresh_s0 + j];
        }
        out_input_ids[q_off] = val;
    }
}

__global__ void gather_engram_tokens_zos_kernel(
    const int32_t* __restrict__ win_compressed, int64_t win_s0,
    const int32_t* __restrict__ curr_fresh, int64_t fresh_s0,
    const int32_t* __restrict__ prev_sampled_token_ids,
    const int32_t* __restrict__ prev_predict_token_ids, int64_t prev_pred_s0,
    const int32_t* __restrict__ prev_num_accepted_tokens,
    const int32_t* __restrict__ remap,
    const int32_t* __restrict__ lookup_table,
    const int32_t* __restrict__ seqlens_q,
    const int32_t* __restrict__ cu_seqlens_q,
    int32_t* __restrict__ out_ngram_token_ids, int64_t out_s0,
    int32_t n_seq,
    int32_t max_seqlen_q,
    int32_t max_ngram_size,
    int32_t pad_token,
    int32_t image_sentinel,
    int32_t vocab,
    int32_t prev_n_seq,
    int32_t nextn,
    int32_t window_size,
    int32_t total_q
) {
    const int32_t seq_idx = static_cast<int32_t>(blockIdx.x);
    if (seq_idx >= n_seq) return;
    int32_t sq = seqlens_q[seq_idx];
    if (sq > max_seqlen_q) sq = max_seqlen_q;
    if (sq <= 0) return;

    const int32_t q_base = (seq_idx == 0) ? 0 : cu_seqlens_q[seq_idx - 1];
    const int32_t pidx = remap[seq_idx];
    const int32_t nr = (pidx >= 0 && prev_n_seq > 0 && pidx < prev_n_seq)
        ? (nextn - prev_num_accepted_tokens[pidx])
        : nextn;
    const int32_t base = window_size - nr;

    for (int32_t j = static_cast<int32_t>(threadIdx.x); j < sq; j += static_cast<int32_t>(blockDim.x)) {
        const int32_t q_off = q_base + j;
        if (q_off < 0 || q_off >= total_q) continue;
        bool hit_image = false;
        int32_t* out_row = out_ngram_token_ids + static_cast<int64_t>(q_off) * out_s0;
        for (int32_t r = 0; r < max_ngram_size; ++r) {
            if (hit_image) {
                out_row[r] = pad_token;
            } else {
                int32_t token;
                if (j >= r) {
                    const int32_t c = j - r;
                    if (pidx >= 0) {
                        int32_t raw_tok = 0;
                        if (prev_n_seq > 0 && pidx < prev_n_seq) {
                            if (c == 0) {
                                raw_tok = prev_sampled_token_ids[pidx];
                            } else if (nextn > 0) {
                                int32_t cc = c - 1;
                                if (cc >= nextn) cc = nextn - 1;
                                raw_tok = prev_predict_token_ids[static_cast<int64_t>(pidx) * prev_pred_s0 + cc];
                            }
                        }
                        token = (raw_tok >= 0 && raw_tok < vocab) ? lookup_table[raw_tok] : raw_tok;
                    } else {
                        token = curr_fresh[static_cast<int64_t>(seq_idx) * fresh_s0 + c];
                    }
                } else {
                    token = win_compressed[static_cast<int64_t>(seq_idx) * win_s0 + (base + j - r)];
                }
                if (token == image_sentinel) {
                    hit_image = true;
                    out_row[r] = pad_token;
                } else {
                    out_row[r] = token;
                }
            }
        }
    }
}

__global__ void get_accept_result_kernel(
    const uint8_t* __restrict__ raw_accept,
    const int32_t* __restrict__ golden,
    const int32_t* __restrict__ draft_token_ids_pool,
    const int32_t* __restrict__ read_rows,
    const int32_t* __restrict__ candidate_token_ids,
    const uint8_t* __restrict__ is_verify,
    const int32_t* __restrict__ ftp,
    const int32_t* __restrict__ row_to_req,
    int32_t* __restrict__ token_ids_out,
    uint8_t* __restrict__ accept_out,
    uint8_t* __restrict__ is_final_out,
    int32_t total_q,
    int32_t has_golden
) {
    const int32_t row = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    if (row >= total_q) return;

    bool accept = (raw_accept[row] != 0);
    int32_t token = candidate_token_ids[row];
    if (has_golden) {
        const int32_t g = golden[row];
        if (g != -1) {
            const int32_t drow = read_rows[row];
            accept = (g == draft_token_ids_pool[drow]);
            token = g;
        }
    }
    const int32_t req = row_to_req[row];
    int32_t prev = ftp[req];
    bool alive = true;
    while (alive && prev < row) {
        bool p_accept = (raw_accept[prev] != 0);
        if (has_golden) {
            const int32_t pg = golden[prev];
            if (pg != -1) {
                const int32_t pdrow = read_rows[prev];
                p_accept = (pg == draft_token_ids_pool[pdrow]);
            }
        }
        alive = (is_verify[prev] != 0) && p_accept;
        ++prev;
    }
    const bool ver = (is_verify[row] != 0);
    token_ids_out[row] = token;
    accept_out[row] = (alive && ver && accept) ? 1 : 0;
    is_final_out[row] = (alive && (!ver || !accept)) ? 1 : 0;
}

__device__ __forceinline__ uint32_t mp31_philox4x32_first(uint64_t seed, uint64_t seq) {
    uint32_t x = static_cast<uint32_t>(seq & 0xFFFFFFFFull);
    uint32_t z = static_cast<uint32_t>(seq >> 32);
    uint32_t y = 0u;
    uint32_t w = 0u;
    uint32_t kx = static_cast<uint32_t>(seed & 0xFFFFFFFFull);
    uint32_t ky = static_cast<uint32_t>(seed >> 32);
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = static_cast<uint64_t>(0xD2511F53u) * static_cast<uint64_t>(x);
        const uint64_t p1 = static_cast<uint64_t>(0xCD9E8D57u) * static_cast<uint64_t>(z);
        x = static_cast<uint32_t>((p1 >> 32) ^ y ^ kx);
        y = static_cast<uint32_t>(p1);
        z = static_cast<uint32_t>((p0 >> 32) ^ w ^ ky);
        w = static_cast<uint32_t>(p0);
        kx += 0x9E3779B9u;
        ky += 0xBB67AE85u;
    }
    return x;
}

__device__ __forceinline__ double mp31_philox_uniform(uint64_t seed, uint64_t seq) {
    const uint32_t u = mp31_philox4x32_first(seed, seq);
    return (static_cast<double>(u) + 0.5) * (1.0 / 4294967296.0);
}

__device__ __forceinline__ float mp31_read_logit_elem(
    const void* logits,
    int64_t base_off,
    int32_t col,
    int32_t is_bf16
) {
    if (!is_bf16) {
        return reinterpret_cast<const float*>(logits)[base_off + col];
    }
    return mp31_bf16_u16_to_f32(reinterpret_cast<const uint16_t*>(logits)[base_off + col]);
}

__device__ __forceinline__ uint32_t mp31_f32_to_sortable(float x) {
    const uint32_t raw = __float_as_uint(x);
    return (raw > 0x80000000u) ? ~raw : (raw | 0x80000000u);
}

__device__ __forceinline__ float mp31_sortable_to_f32(uint32_t e) {
    const uint32_t mask = static_cast<uint32_t>(static_cast<int32_t>(~e) >> 31) | 0x80000000u;
    return __uint_as_float(e ^ mask);
}

template <int THREADS>
__global__ void fused_sample_general_kernel(
    const void* __restrict__ logits, int64_t logits_s0,
    const float* __restrict__ temperatures,
    const float* __restrict__ top_ps,
    const int32_t* __restrict__ top_ks,
    const int32_t* __restrict__ sample_positions,
    const uint64_t* __restrict__ seq_seeds,
    const uint8_t* __restrict__ is_verify,
    float* __restrict__ logprobs_out, int64_t logprobs_s0,
    int32_t* __restrict__ candidate_token_ids,
    const float* __restrict__ last_nextn_token_logprobs, int64_t draft_lp_s0,
    const int32_t* __restrict__ mtp_info_read_rows,
    const int32_t* __restrict__ last_next_n_token_ids,
    uint8_t* __restrict__ accept_result_verify,
    float* __restrict__ draft_selected_logprobs,
    float* __restrict__ accept_probs,
    float* __restrict__ lse_workspace, int64_t lse_s0,
    int64_t seed_offset,
    float draft_prob_penalty,
    int32_t B,
    int32_t V,
    int32_t pool_rows,
    int32_t is_bf16_logits,
    int32_t do_sample,
    int32_t do_reject_sampling
) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (row >= B || V <= 0) return;

    const int64_t l_base = static_cast<int64_t>(row) * logits_s0;
    const int64_t lp_base = static_cast<int64_t>(row) * logprobs_s0;
    const float temp = temperatures[row];
    const float top_p = top_ps[row];
    const int32_t top_k = top_ks[row];
    const bool strict_zero = (temp <= 0.0f) && !mp31_is_nan_f32(temp);
    const float inv_t = strict_zero ? 1.0f : (1.0f / temp);
    const bool top_p_active = (!strict_zero) && (top_p < 1.0f);
    const bool top_k_active = (!strict_zero) && (top_k > 0) && (top_k < V);
    const float neg_inf = mp31_neg_inf_f32();

    // Pass 1: find max_v & argmax (smallest index breaks ties).
    float max_local = neg_inf;
    int32_t argmax_local = 0x7FFFFFFF;
    uint32_t has_nan = 0u;
    for (int32_t col = tid; col < V; col += THREADS) {
        const float v = mp31_read_logit_elem(logits, l_base, col, is_bf16_logits);
        if (mp31_is_nan_f32(v)) {
            has_nan = 1u;
        } else if (v > max_local || (v == max_local && col < argmax_local)) {
            max_local = v;
            argmax_local = col;
        }
    }

    __shared__ float s_max[THREADS];
    __shared__ int32_t s_idx[THREADS];
    __shared__ uint32_t s_nan[THREADS];
    __shared__ double s_d[THREADS];
    __shared__ int32_t s_cnt[THREADS];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_khist[256];
    __shared__ uint32_t s_desired;
    __shared__ uint32_t s_ps_cur;
    __shared__ uint32_t s_ks_cur;
    __shared__ float s_threshold;
    __shared__ float s_lse0;
    __shared__ float s_lse1;
    __shared__ int32_t s_cut;
    __shared__ int32_t s_argmax;
    __shared__ int32_t s_accepted;
    __shared__ int32_t s_draft_tid;
    __shared__ int32_t s_draft_row;
    __shared__ int32_t s_win_t;
    __shared__ double s_rem;
    __shared__ int32_t s_tie_win_t;
    __shared__ int32_t s_tie_k;

    s_max[tid] = max_local;
    s_idx[tid] = argmax_local;
    s_nan[tid] = has_nan;
    __syncthreads();

    for (int stride = THREADS >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const float mb = s_max[tid + stride];
            const int32_t ib = s_idx[tid + stride];
            if (mb > s_max[tid] || (mb == s_max[tid] && ib < s_idx[tid])) {
                s_max[tid] = mb;
                s_idx[tid] = ib;
            }
            s_nan[tid] |= s_nan[tid + stride];
        }
        __syncthreads();
    }

    const float max_v = s_max[0];
    const bool row_bad = (s_nan[0] != 0u) || !mp31_is_finite_f32(max_v) || (s_idx[0] < 0) || (s_idx[0] >= V);
    if (tid == 0) {
        s_argmax = row_bad ? 0 : s_idx[0];
    }
    __syncthreads();
    const int32_t argmax_idx = s_argmax;

    if (row_bad) {
        if (tid == 0) {
            lse_workspace[static_cast<int64_t>(row) * lse_s0 + 0] = 0.0f;
            lse_workspace[static_cast<int64_t>(row) * lse_s0 + 1] = 0.0f;
            if (do_sample && candidate_token_ids != nullptr) {
                candidate_token_ids[row] = 0;
            }
            if (do_reject_sampling) {
                if (draft_selected_logprobs != nullptr) draft_selected_logprobs[row] = neg_inf;
                if (accept_result_verify != nullptr) {
                    accept_result_verify[row] = (is_verify != nullptr && is_verify[row] != 0) ? 0 : 1;
                }
                if (accept_probs != nullptr) {
                    accept_probs[row] = (is_verify != nullptr && is_verify[row] != 0) ? 0.0f : 1.0f;
                }
            }
        }
        for (int32_t col = tid; col < V; col += THREADS) {
            logprobs_out[lp_base + col] = (col == 0) ? 0.0f : neg_inf;
        }
        return;
    }

    // Pass 1b: full-vocab LSE in double precision.
    double sum_local = 0.0;
    if (!strict_zero) {
        for (int32_t col = tid; col < V; col += THREADS) {
            const float v = mp31_read_logit_elem(logits, l_base, col, is_bf16_logits);
            if (mp31_is_finite_f32(v)) {
                sum_local += exp(static_cast<double>(v - max_v) * static_cast<double>(inv_t));
            }
        }
    }
    s_d[tid] = sum_local;
    __syncthreads();
    for (int stride = THREADS >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_d[tid] += s_d[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        if (strict_zero) {
            s_lse0 = 0.0f;
            s_lse1 = 0.0f;
        } else {
            const double sum_tot = (s_d[0] > 1e-38) ? s_d[0] : 1.0;
            s_lse0 = -static_cast<float>(log(sum_tot));
            s_lse1 = -max_v;
        }
        lse_workspace[static_cast<int64_t>(row) * lse_s0 + 0] = s_lse0;
        lse_workspace[static_cast<int64_t>(row) * lse_s0 + 1] = s_lse1;
        s_threshold = neg_inf;
        s_cut = V - 1;
        s_desired = 0u;
        const double scale_d = static_cast<double>(1u << 31);
        const uint32_t ps_init = top_p_active
            ? static_cast<uint32_t>(floor(static_cast<double>((top_p > 0.0f) ? top_p : 0.0f) * scale_d)) + 1u
            : (1u << 31);
        s_ps_cur = ps_init;
        s_ks_cur = top_k_active ? static_cast<uint32_t>(top_k) : static_cast<uint32_t>(V + 1);
    }
    __syncthreads();

    const float lse0_pre = s_lse0;
    const float lse1 = s_lse1;

    // Pass 2: Radix top-p / top-k filtering (only when temp > 0 and top_p/top_k active).
    if (top_p_active || top_k_active) {
        const float scale_f = static_cast<float>(1u << 31);
        uint32_t dm = 0u;
        bool aborted_all_keep = false;
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = (3 - pass) * 8;
            const uint32_t desired = s_desired;
            const uint32_t ps_cur = s_ps_cur;
            const uint32_t ks_cur = s_ks_cur;
            s_hist[tid] = 0u;
            s_khist[tid] = 0u;
            __syncthreads();

            for (int32_t col = tid; col < V; col += THREADS) {
                const float v = mp31_read_logit_elem(logits, l_base, col, is_bf16_logits);
                const uint32_t sbits = mp31_f32_to_sortable(v);
                if (((sbits ^ desired) & dm) == 0u) {
                    const uint32_t bucket = (sbits >> shift) & 0xFFu;
                    if (top_p_active) {
                        float p_j = 0.0f;
                        if (mp31_is_finite_f32(v)) {
                            p_j = expf((v + lse1) * inv_t + lse0_pre);
                            if (p_j > 1.0f) p_j = 1.0f;
                        }
                        const uint32_t fp_w = static_cast<uint32_t>(p_j * scale_f);
                        if (fp_w > 0u) atomicAdd(&s_hist[bucket], fp_w);
                    }
                    if (top_k_active) {
                        atomicAdd(&s_khist[bucket], 1u);
                    }
                }
            }
            __syncthreads();

            // Inclusive suffix scan on 256 buckets.
            for (int stride = 1; stride < 256; stride <<= 1) {
                const uint32_t vh = (tid + stride < 256) ? s_hist[tid + stride] : 0u;
                const uint32_t vk = (tid + stride < 256) ? s_khist[tid + stride] : 0u;
                __syncthreads();
                s_hist[tid] += vh;
                s_khist[tid] += vk;
                __syncthreads();
            }

            const bool p_pass = top_p_active && (ps_cur > 0u) && (s_hist[0] >= ps_cur);
            const bool k_pass = top_k_active && (ks_cur > 0u) && (s_khist[0] >= ks_cur);
            if (!p_pass && !k_pass) {
                aborted_all_keep = true;
                break;
            }
            const uint32_t prev = (tid < 255) ? s_hist[tid + 1] : 0u;
            const uint32_t kprev = (tid < 255) ? s_khist[tid + 1] : 0u;
            const bool p_hit = p_pass && (s_hist[tid] >= ps_cur);
            const bool k_hit = k_pass && (s_khist[tid] >= ks_cur);
            const bool p_ok = (!p_pass) || (prev < ps_cur);
            const bool k_ok = (!k_pass) || (kprev < ks_cur);
            if ((p_hit || k_hit) && p_ok && k_ok) {
                s_desired = desired | (static_cast<uint32_t>(tid) << shift);
                if (p_pass) s_ps_cur = ps_cur - prev;
                if (k_pass) s_ks_cur = ks_cur - kprev;
            }
            dm |= (0xFFu << shift);
            __syncthreads();
        }

        if (aborted_all_keep) {
            if (tid == 0) {
                s_threshold = neg_inf;
                s_cut = -1;
            }
            __syncthreads();
        } else {
            if (tid == 0) {
                uint32_t enc = s_desired;
                if (enc < 0x007FFFFFu) enc = 0x007FFFFFu;
                if (enc > 0xFF800000u) enc = 0xFF800000u;
                s_threshold = mp31_sortable_to_f32(enc);
            }
            __syncthreads();

            const float threshold = s_threshold;
            const int32_t chunk = (V + THREADS - 1) / THREADS;
            const int32_t c_start = tid * chunk;
            int32_t c_end = c_start + chunk;
            if (c_end > V) c_end = V;

            int32_t above_cnt = 0;
            int32_t eq_cnt = 0;
            double above_mass = 0.0;
            for (int32_t col = c_start; col < c_end; ++col) {
                const float v = mp31_read_logit_elem(logits, l_base, col, is_bf16_logits);
                if (v > threshold) {
                    ++above_cnt;
                    if (mp31_is_finite_f32(v)) {
                        above_mass += exp(static_cast<double>(v - max_v) * static_cast<double>(inv_t) + static_cast<double>(lse0_pre));
                    }
                } else if (v == threshold && mp31_is_finite_f32(v)) {
                    ++eq_cnt;
                }
            }

            s_cnt[tid] = above_cnt;
            s_idx[tid] = eq_cnt;
            s_d[tid] = above_mass;
            __syncthreads();

            for (int stride = THREADS >> 1; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    s_cnt[tid] += s_cnt[tid + stride];
                    s_idx[tid] += s_idx[tid + stride];
                    s_d[tid] += s_d[tid + stride];
                }
                __syncthreads();
            }

            const int32_t total_above = s_cnt[0];
            const int32_t total_eq = s_idx[0];
            const double total_mass_above = s_d[0];
            __syncthreads();
            s_cnt[tid] = eq_cnt;
            __syncthreads();

            if (tid == 0) {
                int32_t need_eq = total_eq;
                if (top_k_active) {
                    const int32_t nk = (top_k > total_above) ? (top_k - total_above) : 0;
                    if (nk < need_eq) need_eq = nk;
                }
                if (top_p_active) {
                    const double p_thr = mp31_is_finite_f32(threshold)
                        ? exp(static_cast<double>(threshold - max_v) * static_cast<double>(inv_t) + static_cast<double>(lse0_pre))
                        : 0.0;
                    const double rem_p = static_cast<double>(top_p) - total_mass_above;
                    int32_t np = total_eq;
                    if (rem_p <= 0.0) {
                        np = 0;
                    } else if (p_thr > 0.0) {
                        const double q_ratio = rem_p / p_thr;
                        np = (q_ratio > 1e-9) ? static_cast<int32_t>(ceil(q_ratio - 1e-9)) : 0;
                    }
                    if (np < need_eq) need_eq = np;
                }
                if (total_above == 0 && need_eq < 1 && total_eq > 0) need_eq = 1;
                if (need_eq <= 0) {
                    s_cut = -1;
                    s_tie_win_t = -1;
                    s_tie_k = 0;
                } else if (need_eq >= total_eq) {
                    s_cut = V - 1;
                    s_tie_win_t = -1;
                    s_tie_k = 0;
                } else {
                    int32_t pref = 0;
                    int32_t target = need_eq - 1;
                    int32_t wt = -1;
                    for (int t = 0; t < THREADS; ++t) {
                        const int32_t tc = s_cnt[t];
                        if (pref + tc > target) {
                            wt = t;
                            s_tie_k = target - pref;
                            break;
                        }
                        pref += tc;
                    }
                    s_tie_win_t = wt;
                }
            }
            __syncthreads();

            if (s_tie_win_t == tid) {
                int32_t seen = 0;
                int32_t found = -1;
                for (int32_t col = c_start; col < c_end; ++col) {
                    const float v = mp31_read_logit_elem(logits, l_base, col, is_bf16_logits);
                    if (v == threshold) {
                        if (seen == s_tie_k) {
                            found = col;
                            break;
                        }
                        ++seen;
                    }
                }
                s_cut = found;
            }
            __syncthreads();

            // Recompute LSE directly over retained logits in double precision.
            const int32_t cut_col = s_cut;
            double sum_kept_local = 0.0;
            for (int32_t col = tid; col < V; col += THREADS) {
                const float v = mp31_read_logit_elem(logits, l_base, col, is_bf16_logits);
                if ((v > threshold || (v == threshold && col <= cut_col)) && mp31_is_finite_f32(v)) {
                    sum_kept_local += exp(static_cast<double>(v - max_v) * static_cast<double>(inv_t));
                }
            }
            s_d[tid] = sum_kept_local;
            __syncthreads();
            for (int stride = THREADS >> 1; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    s_d[tid] += s_d[tid + stride];
                }
                __syncthreads();
            }
            if (tid == 0) {
                const double sk = (s_d[0] > 1e-38) ? s_d[0] : 1.0;
                s_lse0 = -static_cast<float>(log(sk));
            }
            __syncthreads();
        }
    }

    const float threshold = s_threshold;
    const int32_t cut_col = s_cut;
    const float lse0 = s_lse0;
    const bool filter_active = (top_p_active || top_k_active);

    // Reject verification preamble (thread 0).
    if (do_reject_sampling && tid == 0) {
        const int32_t drow = (mtp_info_read_rows != nullptr) ? mtp_info_read_rows[row] : row;
        s_draft_row = drow;
        const bool ver = (is_verify != nullptr && is_verify[row] != 0);
        int32_t d_tid = -1;
        if (drow >= 0 && drow < pool_rows && last_next_n_token_ids != nullptr) {
            d_tid = last_next_n_token_ids[drow];
        }
        s_draft_tid = d_tid;
        const float* d_row_ptr = (last_nextn_token_logprobs != nullptr && drow >= 0 && drow < pool_rows)
            ? (last_nextn_token_logprobs + static_cast<int64_t>(drow) * draft_lp_s0)
            : nullptr;
        float d_sel_lp = neg_inf;
        if (d_row_ptr != nullptr && d_tid >= 0 && d_tid < V) {
            d_sel_lp = d_row_ptr[d_tid];
        }
        if (draft_selected_logprobs != nullptr) {
            draft_selected_logprobs[row] = d_sel_lp;
        }
        if (ver) {
            int32_t acc_flag = 0;
            if (d_row_ptr != nullptr && d_tid >= 0 && d_tid < V) {
                const float v_d = mp31_read_logit_elem(logits, l_base, d_tid, is_bf16_logits);
                float t_lp = neg_inf;
                if (strict_zero) {
                    t_lp = (d_tid == argmax_idx) ? 0.0f : neg_inf;
                } else if (!filter_active || (v_d > threshold || (v_d == threshold && d_tid <= cut_col))) {
                    if (mp31_is_finite_f32(v_d)) {
                        t_lp = (v_d + lse1) * inv_t + lse0;
                    }
                }
                if (mp31_is_finite_f32(t_lp) && mp31_is_finite_f32(d_sel_lp)) {
                    const float acc_lp = fminf(t_lp - d_sel_lp, 0.0f);
                    const uint64_t seed = seq_seeds[row] + static_cast<uint64_t>(seed_offset);
                    const uint64_t v_seq = static_cast<uint64_t>(static_cast<int64_t>(sample_positions[row])) * 3ull + 2ull;
                    const double u = mp31_philox_uniform(seed, v_seq);
                    acc_flag = (u < exp(static_cast<double>(acc_lp))) ? 1 : 0;
                }
            }
            s_accepted = acc_flag;
            if (accept_result_verify != nullptr) {
                accept_result_verify[row] = acc_flag ? 1 : 0;
            }
            if (acc_flag && candidate_token_ids != nullptr) {
                candidate_token_ids[row] = d_tid;
            }
        } else {
            s_accepted = 1;
            if (accept_result_verify != nullptr) {
                accept_result_verify[row] = 1;
            }
        }
    }
    __syncthreads();

    const bool ver_row = (do_reject_sampling && is_verify != nullptr && is_verify[row] != 0);
    const int32_t drow = s_draft_row;
    const float* d_row_ptr = (do_reject_sampling && last_nextn_token_logprobs != nullptr && drow >= 0 && drow < pool_rows)
        ? (last_nextn_token_logprobs + static_cast<int64_t>(drow) * draft_lp_s0)
        : nullptr;

    // Pass 3: Write logprobs_out and accumulate sampling / residual mass per contiguous thread stripe.
    const int32_t chunk = (V + THREADS - 1) / THREADS;
    const int32_t c_start = tid * chunk;
    int32_t c_end = c_start + chunk;
    if (c_end > V) c_end = V;

    double local_mass = 0.0;
    for (int32_t col = c_start; col < c_end; ++col) {
        float lp_j = neg_inf;
        if (strict_zero) {
            lp_j = (col == argmax_idx) ? 0.0f : neg_inf;
        } else {
            const float v = mp31_read_logit_elem(logits, l_base, col, is_bf16_logits);
            if (!filter_active || (v > threshold || (v == threshold && col <= cut_col))) {
                if (mp31_is_finite_f32(v)) {
                    lp_j = (v + lse1) * inv_t + lse0;
                }
            }
        }
        logprobs_out[lp_base + col] = lp_j;

        if (do_sample && (ver_row || (!strict_zero))) {
            const double p_j = mp31_is_finite_f32(lp_j) ? exp(static_cast<double>(lp_j)) : ((lp_j == 0.0f) ? 1.0 : 0.0);
            if (ver_row) {
                double d_p = 0.0;
                if (d_row_ptr != nullptr) {
                    const float d_lp_j = d_row_ptr[col];
                    if (d_lp_j > -1e30f && !mp31_is_nan_f32(d_lp_j)) {
                        d_p = exp(static_cast<double>(d_lp_j) - static_cast<double>(draft_prob_penalty));
                    }
                }
                const double w_j = (p_j > d_p) ? (p_j - d_p) : 0.0;
                local_mass += w_j;
            } else {
                local_mass += p_j;
            }
        }
    }
    s_d[tid] = local_mass;
    __syncthreads();

    if (!do_sample) return;

    if (tid == 0) {
        if (do_reject_sampling && !ver_row && accept_probs != nullptr) {
            accept_probs[row] = 1.0f;
        }
        s_win_t = -1;
        s_rem = 0.0;

        if (ver_row) {
            double total_res = 0.0;
            for (int t = 0; t < THREADS; ++t) total_res += s_d[t];
            if (accept_probs != nullptr) {
                const float ap = 1.0f - static_cast<float>(total_res);
                accept_probs[row] = (ap > 0.0f) ? ap : 0.0f;
            }
            if (!s_accepted) {
                if (total_res <= 0.0) {
                    if (candidate_token_ids != nullptr) candidate_token_ids[row] = argmax_idx;
                } else {
                    const uint64_t seed = seq_seeds[row] + static_cast<uint64_t>(seed_offset);
                    const uint64_t r_seq = static_cast<uint64_t>(static_cast<int64_t>(sample_positions[row])) * 3ull + 1ull;
                    const double u = mp31_philox_uniform(seed, r_seq);
                    const double target = u * total_res;
                    double pref = 0.0;
                    int32_t wt = -1;
                    double rem_out = 0.0;
                    for (int t = 0; t < THREADS; ++t) {
                        const double w = s_d[t];
                        if (w > 0.0) {
                            wt = t;
                            rem_out = target - pref;
                            if (pref + w > target) break;
                        }
                        pref += w;
                    }
                    s_win_t = wt;
                    s_rem = (rem_out > 0.0) ? rem_out : 0.0;
                }
            }
        } else {
            if (strict_zero) {
                if (candidate_token_ids != nullptr) candidate_token_ids[row] = argmax_idx;
            } else {
                double total_p = 0.0;
                for (int t = 0; t < THREADS; ++t) total_p += s_d[t];
                if (total_p <= 0.0) {
                    if (candidate_token_ids != nullptr) candidate_token_ids[row] = argmax_idx;
                } else {
                    const uint64_t seed = seq_seeds[row] + static_cast<uint64_t>(seed_offset);
                    const uint64_t f_seq = static_cast<uint64_t>(static_cast<int64_t>(sample_positions[row])) * 3ull;
                    const double u = mp31_philox_uniform(seed, f_seq);
                    const double target = u * total_p;
                    double pref = 0.0;
                    int32_t wt = -1;
                    double rem_out = 0.0;
                    for (int t = 0; t < THREADS; ++t) {
                        const double w = s_d[t];
                        if (w > 0.0) {
                            wt = t;
                            rem_out = target - pref;
                            if (pref + w > target) break;
                        }
                        pref += w;
                    }
                    s_win_t = wt;
                    s_rem = (rem_out > 0.0) ? rem_out : 0.0;
                }
            }
        }
    }
    __syncthreads();

    if (s_win_t == tid && candidate_token_ids != nullptr) {
        const double rem = s_rem;
        double acc_m = 0.0;
        int32_t chosen = argmax_idx;
        int32_t last_nz = -1;
        for (int32_t col = c_start; col < c_end; ++col) {
            const float lp_j = logprobs_out[lp_base + col];
            const double p_j = mp31_is_finite_f32(lp_j) ? exp(static_cast<double>(lp_j)) : ((lp_j == 0.0f) ? 1.0 : 0.0);
            double w_j = p_j;
            if (ver_row && d_row_ptr != nullptr) {
                const float d_lp_j = d_row_ptr[col];
                double d_p = 0.0;
                if (d_lp_j > -1e30f && !mp31_is_nan_f32(d_lp_j)) {
                    d_p = exp(static_cast<double>(d_lp_j) - static_cast<double>(draft_prob_penalty));
                }
                w_j = (p_j > d_p) ? (p_j - d_p) : 0.0;
            }
            if (w_j > 0.0) {
                last_nz = col;
                acc_m += w_j;
                if (acc_m > rem) {
                    chosen = col;
                    last_nz = -2;
                    break;
                }
            }
        }
        if (last_nz >= 0) chosen = last_nz;
        candidate_token_ids[row] = chosen;
    }
}

__global__ void store_mtp_info_kernel(
    const int32_t* __restrict__ write_slots,
    const int32_t* __restrict__ token_ids,
    const float* __restrict__ logprobs,
    const int32_t* __restrict__ logprobs_index,
    const float* __restrict__ confidence,
    int32_t* __restrict__ token_ids_pool,
    float* __restrict__ logprobs_pool,
    int32_t* __restrict__ logprobs_index_pool,
    float* __restrict__ confidence_pool,
    int32_t req_cnt,
    int32_t nextn,
    int32_t vocab_size,
    int32_t pool_rows,
    int32_t has_index,
    int32_t has_confidence
) {
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    const int32_t s = static_cast<int32_t>(blockIdx.y);
    if (r >= req_cnt || s >= nextn) return;
    const int32_t slot = write_slots[r];
    if (slot <= 0) return;  // Preserve reserved padding slot 0
    const int64_t dst_row = static_cast<int64_t>(slot) * static_cast<int64_t>(nextn) + static_cast<int64_t>(s);
    if (dst_row < 0 || dst_row >= static_cast<int64_t>(pool_rows)) return;
    const int64_t src_row = static_cast<int64_t>(r) * static_cast<int64_t>(nextn) + static_cast<int64_t>(s);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    if (tid == 0) {
        token_ids_pool[dst_row] = token_ids[src_row];
        if (has_confidence && confidence != nullptr && confidence_pool != nullptr) {
            confidence_pool[dst_row] = confidence[src_row];
        }
    }

    const float* src_lp = logprobs + src_row * static_cast<int64_t>(vocab_size);
    float* dst_lp = logprobs_pool + dst_row * static_cast<int64_t>(vocab_size);
    const bool lp_vec4 = ((reinterpret_cast<uintptr_t>(src_lp) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(dst_lp) & 15u) == 0u) &&
                         ((vocab_size & 3) == 0);
    if (lp_vec4) {
        const int32_t v4 = vocab_size >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(src_lp);
        float4* d4 = reinterpret_cast<float4*>(dst_lp);
        for (int32_t col4 = tid; col4 < v4; col4 += static_cast<int32_t>(blockDim.x)) {
            d4[col4] = s4[col4];
        }
    } else {
        for (int32_t col = tid; col < vocab_size; col += static_cast<int32_t>(blockDim.x)) {
            dst_lp[col] = src_lp[col];
        }
    }

    if (has_index && logprobs_index != nullptr && logprobs_index_pool != nullptr) {
        const int32_t* src_idx = logprobs_index + src_row * static_cast<int64_t>(vocab_size);
        int32_t* dst_idx = logprobs_index_pool + dst_row * static_cast<int64_t>(vocab_size);
        const bool idx_vec4 = ((reinterpret_cast<uintptr_t>(src_idx) & 15u) == 0u) &&
                              ((reinterpret_cast<uintptr_t>(dst_idx) & 15u) == 0u) &&
                              ((vocab_size & 3) == 0);
        if (idx_vec4) {
            const int32_t v4 = vocab_size >> 2;
            const int4* s4 = reinterpret_cast<const int4*>(src_idx);
            int4* d4 = reinterpret_cast<int4*>(dst_idx);
            for (int32_t col4 = tid; col4 < v4; col4 += static_cast<int32_t>(blockDim.x)) {
                d4[col4] = s4[col4];
            }
        } else {
            for (int32_t col = tid; col < vocab_size; col += static_cast<int32_t>(blockDim.x)) {
                dst_idx[col] = src_idx[col];
            }
        }
    }
}

__global__ void finalize_verification_req_kernel(
    const uint8_t* __restrict__ effective_accept,
    const uint8_t* __restrict__ is_final,
    const int32_t* __restrict__ effective_token_ids,
    const float* __restrict__ token_logprobs,
    const float* __restrict__ sum_smaller_probs,
    const float* __restrict__ top_logprobs, int64_t top_lp_s0,
    const int32_t* __restrict__ top_token_ids, int64_t top_ids_s0,
    const int32_t* __restrict__ ftp,
    const int32_t* __restrict__ seqlen_q,
    const int32_t* __restrict__ stop_token_ids, int64_t stop_ids_s0,
    int32_t* __restrict__ last_valid_offset,
    uint8_t* __restrict__ emitted_stop_token,
    int32_t* __restrict__ sampled_token_ids,
    float* __restrict__ sampled_token_logprobs,
    float* __restrict__ sampled_ssp,
    float* __restrict__ sampled_top_lp, int64_t s_top_lp_s0,
    int32_t* __restrict__ sampled_top_ids, int64_t s_top_ids_s0,
    int32_t req_cnt,
    int32_t total_q,
    int32_t topk_n,
    int32_t num_stop_tokens,
    int32_t has_ssp,
    int32_t has_confidence
) {
    const int32_t req = static_cast<int32_t>(blockIdx.x);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (req >= req_cnt) return;

    const int32_t start = ftp[req];
    const int32_t sq = seqlen_q[req];
    int32_t end = start + sq;
    if (end > total_q) end = total_q;

    __shared__ int32_t s_final_row;
    if (tid == 0) {
        int32_t frow = (end > start) ? (end - 1) : 0;
        for (int32_t r = start; r < end; ++r) {
            if (is_final[r] != 0) {
                frow = r;
                break;
            }
        }
        if (frow < 0) frow = 0;
        if (frow >= total_q) frow = total_q - 1;
        s_final_row = frow;
        last_valid_offset[req] = frow - start;
        sampled_token_ids[req] = effective_token_ids[frow];
        sampled_token_logprobs[req] = token_logprobs[frow];
        if (has_ssp && sum_smaller_probs != nullptr && sampled_ssp != nullptr) {
            sampled_ssp[req] = sum_smaller_probs[frow];
        }
        if (has_confidence && emitted_stop_token != nullptr) {
            uint8_t hit = 0u;
            if (stop_token_ids != nullptr && num_stop_tokens > 0) {
                const int32_t* stops = stop_token_ids + static_cast<int64_t>(req) * stop_ids_s0;
                for (int32_t r = start; r < end && hit == 0u; ++r) {
                    if (effective_accept[r] != 0 || is_final[r] != 0) {
                        const int32_t tok = effective_token_ids[r];
                        for (int32_t k = 0; k < num_stop_tokens; ++k) {
                            if (tok == stops[k]) {
                                hit = 1u;
                                break;
                            }
                        }
                    }
                }
            }
            emitted_stop_token[req] = hit;
        }
    }
    __syncthreads();

    if (topk_n > 0) {
        const int32_t frow = s_final_row;
        const float* src_lp = top_logprobs + static_cast<int64_t>(frow) * top_lp_s0;
        const int32_t* src_id = top_token_ids + static_cast<int64_t>(frow) * top_ids_s0;
        float* dst_lp = sampled_top_lp + static_cast<int64_t>(req) * s_top_lp_s0;
        int32_t* dst_id = sampled_top_ids + static_cast<int64_t>(req) * s_top_ids_s0;
        for (int32_t k = tid; k < topk_n; k += static_cast<int32_t>(blockDim.x)) {
            dst_lp[k] = src_lp[k];
            dst_id[k] = src_id[k];
        }
    }
}

__global__ void finalize_verification_row_kernel(
    const uint8_t* __restrict__ effective_accept,
    const int32_t* __restrict__ effective_token_ids,
    const float* __restrict__ token_logprobs,
    const float* __restrict__ sum_smaller_probs,
    const int32_t* __restrict__ ftp,
    const int32_t* __restrict__ row_to_req,
    const uint8_t* __restrict__ is_verify,
    const float* __restrict__ accept_probs,
    const float* __restrict__ confidence_pool,
    const int32_t* __restrict__ mtp_info_read_rows,
    int32_t* __restrict__ num_generated_tokens,
    int32_t* __restrict__ num_verified_tokens,
    float* __restrict__ batch_confidence_error,
    int32_t* __restrict__ verified_token_ids,
    float* __restrict__ verified_token_logprobs,
    float* __restrict__ verified_ssp,
    int32_t total_q,
    int32_t req_cnt,
    int32_t num_steps,
    int32_t pool_rows,
    int32_t has_ssp,
    int32_t has_confidence
) {
    const int32_t row = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    if (row >= total_q) return;

    const bool acc = (effective_accept[row] != 0);
    const bool ver = (is_verify[row] != 0);
    verified_token_ids[row] = acc ? effective_token_ids[row] : -1;
    verified_token_logprobs[row] = acc ? token_logprobs[row] : 0.0f;
    if (has_ssp && sum_smaller_probs != nullptr && verified_ssp != nullptr) {
        verified_ssp[row] = acc ? sum_smaller_probs[row] : 0.0f;
    }

    if (num_steps > 0) {
        const int32_t req = row_to_req[row];
        if (req >= 0 && req < req_cnt) {
            int32_t step = row - ftp[req];
            if (step >= num_steps) step = num_steps - 1;
            if (step >= 0) {
                if (acc) atomicAdd(&num_generated_tokens[step], 1);
                if (ver) atomicAdd(&num_verified_tokens[step], 1);
            }
        }
    }

    if (has_confidence && ver && batch_confidence_error != nullptr) {
        const int32_t drow = mtp_info_read_rows[row];
        if (drow >= 0 && drow < pool_rows) {
            const float diff = fabsf(accept_probs[row] - confidence_pool[drow]);
            atomicAdd(batch_confidence_error, diff);
        }
    }
}

__global__ void finalize_verification_top_kernel(
    const uint8_t* __restrict__ effective_accept,
    const float* __restrict__ top_logprobs, int64_t top_lp_s0,
    const int32_t* __restrict__ top_token_ids, int64_t top_ids_s0,
    float* __restrict__ verified_top_lp, int64_t v_top_lp_s0,
    int32_t* __restrict__ verified_top_ids, int64_t v_top_ids_s0,
    int32_t total_q,
    int32_t topk_n
) {
    const int32_t row = static_cast<int32_t>(blockIdx.y);
    const int32_t k = static_cast<int32_t>(blockIdx.x) * static_cast<int32_t>(blockDim.x) + static_cast<int32_t>(threadIdx.x);
    if (row >= total_q || k >= topk_n) return;
    const bool acc = (effective_accept[row] != 0);
    verified_top_lp[static_cast<int64_t>(row) * v_top_lp_s0 + k] = acc
        ? top_logprobs[static_cast<int64_t>(row) * top_lp_s0 + k]
        : 0.0f;
    verified_top_ids[static_cast<int64_t>(row) * v_top_ids_s0 + k] = acc
        ? top_token_ids[static_cast<int64_t>(row) * top_ids_s0 + k]
        : 0;
}

}  // namespace

extern "C" {

int mp31_dequant_fp4_bf16(
    const void* q_u8,
    const void* sf_u8,
    void* out_bf16,
    int R,
    int C,
    int64_t q_stride_r,
    int64_t sf_stride_r,
    int64_t sf_stride_c,
    int sf_is_i32,
    int64_t out_stride_r,
    int gr,
    int gc,
    void* stream_ptr
) {
    if (R <= 0 || C <= 0) return 0;
    if (gc != 32 || gr < 1 || (C & 31) != 0) return -1;
    if ((reinterpret_cast<uintptr_t>(q_u8) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(out_bf16) & 15u) != 0u ||
        (q_stride_r & 15) != 0 ||
        (out_stride_r & 7) != 0) {
        return -2;
    }

    int num_blks_c = C >> 5;
    int64_t total_blks = static_cast<int64_t>(R) * num_blks_c;
    int64_t grid_x = (total_blks + 255) / 256;
    if (grid_x > 4096) grid_x = 4096;

    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    dequant_fp4_bf16_kernel<<<static_cast<int>(grid_x), 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(q_u8),
        reinterpret_cast<const uint8_t*>(sf_u8),
        reinterpret_cast<uint16_t*>(out_bf16),
        R, num_blks_c, q_stride_r, sf_stride_r, sf_stride_c, sf_is_i32, out_stride_r, gr
    );
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_dequant_fp8_bf16(
    const void* q_u8,
    const void* sf_u8,
    void* out_bf16,
    int R,
    int C,
    int64_t q_stride_r,
    int64_t sf_stride_r,
    int64_t sf_stride_c,
    int sf_is_i32,
    int64_t out_stride_r,
    int gr,
    int gc,
    void* stream_ptr
) {
    if (R <= 0 || C <= 0) return 0;
    if ((gc != 32 && gc != 128) || gr < 1 || (C & 15) != 0) return -1;
    if ((reinterpret_cast<uintptr_t>(q_u8) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(out_bf16) & 15u) != 0u ||
        (q_stride_r & 15) != 0 ||
        (out_stride_r & 7) != 0) {
        return -2;
    }

    int gc_shift_chunks = (gc == 128) ? 3 : 1;  // chunk=16: /32 => >>1, /128 => >>3
    int num_chunks_c = C >> 4;
    int64_t total_chunks = static_cast<int64_t>(R) * num_chunks_c;
    int64_t grid_x = (total_chunks + 255) / 256;
    if (grid_x > 4096) grid_x = 4096;

    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    dequant_fp8_bf16_kernel<<<static_cast<int>(grid_x), 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(q_u8),
        reinterpret_cast<const uint8_t*>(sf_u8),
        reinterpret_cast<uint16_t*>(out_bf16),
        R, num_chunks_c, q_stride_r, sf_stride_r, sf_stride_c, sf_is_i32, out_stride_r, gr, gc_shift_chunks
    );
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_m_grouped_mxfp4_gemv(
    const void* a_bf16,
    const void* bq_u8,
    const void* bsf_u8,
    const int32_t* psum_i32,
    void* d_bf16,
    int M,
    int N,
    int K,
    int E,
    int64_t a_stride_m,
    int64_t bq_stride_e,
    int64_t bq_stride_n,
    int64_t bsf_stride_e,
    int64_t bsf_stride_n,
    int64_t bsf_stride_k,
    int bsf_is_i32,
    int64_t d_stride_m,
    void* stream_ptr
) {
    if (M <= 0 || N <= 0 || E <= 0) return 0;
    if ((K & 31) != 0) return -1;
    if ((reinterpret_cast<uintptr_t>(a_bf16) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(bq_u8) & 15u) != 0u ||
        (a_stride_m & 7) != 0 ||
        (bq_stride_e & 15) != 0 ||
        (bq_stride_n & 15) != 0) {
        return -2;
    }

    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    dim3 block(128);
    if (M >= 4) {
        int gy = (M + 3) / 4;
        if (gy > 8) gy = 8;
        dim3 grid((N + 3) / 4, gy);
        m_grouped_mxfp4_lean_kernel<4, 0><<<grid, block, 0, stream>>>(
            a_bf16, nullptr,
            reinterpret_cast<const uint8_t*>(bq_u8),
            reinterpret_cast<const uint8_t*>(bsf_u8),
            psum_i32,
            reinterpret_cast<uint16_t*>(d_bf16),
            M, N, K, E,
            a_stride_m, 0, 0, 0,
            bq_stride_e, bq_stride_n, bsf_stride_e, bsf_stride_n, bsf_stride_k, bsf_is_i32, d_stride_m
        );
    } else {
        dim3 grid((N + 3) / 4, M);
        m_grouped_mxfp4_lean_kernel<1, 0><<<grid, block, 0, stream>>>(
            a_bf16, nullptr,
            reinterpret_cast<const uint8_t*>(bq_u8),
            reinterpret_cast<const uint8_t*>(bsf_u8),
            psum_i32,
            reinterpret_cast<uint16_t*>(d_bf16),
            M, N, K, E,
            a_stride_m, 0, 0, 0,
            bq_stride_e, bq_stride_n, bsf_stride_e, bsf_stride_n, bsf_stride_k, bsf_is_i32, d_stride_m
        );
    }
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_m_grouped_fp8_mxfp4_gemv(
    const void* a_fp8,
    const void* asf_u8,
    const void* bq_u8,
    const void* bsf_u8,
    const int32_t* psum_i32,
    void* d_bf16,
    int M,
    int N,
    int K,
    int E,
    int64_t a_stride_m,
    int64_t asf_stride_m,
    int64_t asf_stride_k,
    int asf_is_i32,
    int64_t bq_stride_e,
    int64_t bq_stride_n,
    int64_t bsf_stride_e,
    int64_t bsf_stride_n,
    int64_t bsf_stride_k,
    int bsf_is_i32,
    int64_t d_stride_m,
    void* stream_ptr
) {
    if (M <= 0 || N <= 0 || E <= 0) return 0;
    if ((K & 31) != 0) return -1;
    if ((reinterpret_cast<uintptr_t>(a_fp8) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(bq_u8) & 15u) != 0u ||
        (a_stride_m & 15) != 0 ||
        (bq_stride_e & 15) != 0 ||
        (bq_stride_n & 15) != 0) {
        return -2;
    }

    const int gy = (M < 8) ? M : 8;
    dim3 grid((N + 3) / 4, gy);
    dim3 block(128);
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    m_grouped_mxfp4_lean_kernel<1, 1><<<grid, block, 0, stream>>>(
        a_fp8, reinterpret_cast<const uint8_t*>(asf_u8),
        reinterpret_cast<const uint8_t*>(bq_u8),
        reinterpret_cast<const uint8_t*>(bsf_u8),
        psum_i32,
        reinterpret_cast<uint16_t*>(d_bf16),
        M, N, K, E,
        a_stride_m, asf_stride_m, asf_stride_k, asf_is_i32,
        bq_stride_e, bq_stride_n, bsf_stride_e, bsf_stride_n, bsf_stride_k, bsf_is_i32, d_stride_m
    );
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_dequant_mxfp4_active_bf16(
    const void* bq_u8,
    const void* bsf_u8,
    const int32_t* psum_i32,
    void* out_bf16,
    int M_max,
    int E,
    int N,
    int K,
    int64_t bq_stride_e,
    int64_t bq_stride_n,
    int64_t bsf_stride_e,
    int64_t bsf_stride_n,
    int64_t bsf_stride_k,
    int bsf_is_i32,
    int64_t out_stride_e,
    int64_t out_stride_n,
    void* stream_ptr
) {
    if (M_max <= 0 || E <= 0 || N <= 0 || K <= 0) return 0;
    if ((K & 31) != 0) return -1;
    if ((reinterpret_cast<uintptr_t>(bq_u8) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(out_bf16) & 15u) != 0u ||
        (bq_stride_e & 15) != 0 ||
        (bq_stride_n & 15) != 0 ||
        (out_stride_e & 7) != 0 ||
        (out_stride_n & 7) != 0) {
        return -2;
    }

    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    const int num_blks_c = K >> 5;
    const uint64_t max_total_blks = static_cast<uint64_t>(E) * static_cast<uint64_t>(N) * static_cast<uint64_t>(num_blks_c);
    if (E <= 128 && max_total_blks <= 0xFFFFFFFFull) {
        dequant_mxfp4_active_linear_kernel<<<360, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(bq_u8),
            reinterpret_cast<const uint8_t*>(bsf_u8),
            psum_i32,
            reinterpret_cast<uint16_t*>(out_bf16),
            M_max, E, N, num_blks_c,
            bq_stride_e, bq_stride_n,
            bsf_stride_e, bsf_stride_n, bsf_stride_k, bsf_is_i32,
            out_stride_e, out_stride_n
        );
    } else {
        dim3 grid(60, E);
        dim3 block(256);
        dequant_mxfp4_active_bf16_fallback_kernel<<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(bq_u8),
            reinterpret_cast<const uint8_t*>(bsf_u8),
            psum_i32,
            reinterpret_cast<uint16_t*>(out_bf16),
            M_max, E, N, num_blks_c,
            bq_stride_e, bq_stride_n,
            bsf_stride_e, bsf_stride_n, bsf_stride_k, bsf_is_i32,
            out_stride_e, out_stride_n
        );
    }
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_fp8_block_gemv(
    const void* a_bf16,
    const void* bq_u8,
    const void* bsf_u8,
    void* d_bf16,
    int M,
    int N,
    int K,
    int64_t a_stride_m,
    int64_t bq_stride_n,
    int64_t bsf_stride_n,
    int64_t bsf_stride_k,
    int bsf_is_i32,
    int64_t d_stride_m,
    int gn,
    int gk,
    void* stream_ptr
) {
    if (M <= 0 || N <= 0) return 0;
    if ((K & 31) != 0 || gn < 1 || (gk != 32 && gk != 128)) return -1;
    if ((reinterpret_cast<uintptr_t>(a_bf16) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(bq_u8) & 15u) != 0u ||
        (a_stride_m & 7) != 0 ||
        (bq_stride_n & 15) != 0) {
        return -2;
    }

    const int gk_shift = (gk == 128) ? 2 : 0;
    int gn_shift = -1;
    if ((gn & (gn - 1)) == 0) {
        gn_shift = 0;
        while ((1 << gn_shift) < gn) ++gn_shift;
    }
    const bool use_ksplit = (K >= 4096);
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    dim3 block(128);
    if (M == 1) {
        if (use_ksplit) {
            dim3 grid((N + 1) / 2, 1);
            fp8_hw_v3_ksplit_kernel<1, 2, 4><<<grid, block, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(a_bf16),
                reinterpret_cast<const uint8_t*>(bq_u8),
                reinterpret_cast<const uint8_t*>(bsf_u8),
                reinterpret_cast<uint16_t*>(d_bf16),
                M, N, K, a_stride_m, bq_stride_n, bsf_stride_n, bsf_stride_k, bsf_is_i32, d_stride_m,
                gn, gn_shift, gk_shift
            );
        } else {
            dim3 grid((N + 7) / 8, 1);
            fp8_hw_v3_1warp_kernel<1, 2><<<grid, block, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(a_bf16),
                reinterpret_cast<const uint8_t*>(bq_u8),
                reinterpret_cast<const uint8_t*>(bsf_u8),
                reinterpret_cast<uint16_t*>(d_bf16),
                M, N, K, a_stride_m, bq_stride_n, bsf_stride_n, bsf_stride_k, bsf_is_i32, d_stride_m,
                gn, gn_shift, gk_shift
            );
        }
    } else if (M == 2) {
        if (use_ksplit) {
            dim3 grid((N + 1) / 2, 1);
            fp8_hw_v3_ksplit_kernel<2, 2, 4><<<grid, block, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(a_bf16),
                reinterpret_cast<const uint8_t*>(bq_u8),
                reinterpret_cast<const uint8_t*>(bsf_u8),
                reinterpret_cast<uint16_t*>(d_bf16),
                M, N, K, a_stride_m, bq_stride_n, bsf_stride_n, bsf_stride_k, bsf_is_i32, d_stride_m,
                gn, gn_shift, gk_shift
            );
        } else {
            dim3 grid((N + 7) / 8, 1);
            fp8_hw_v3_1warp_kernel<2, 2><<<grid, block, 0, stream>>>(
                reinterpret_cast<const uint16_t*>(a_bf16),
                reinterpret_cast<const uint8_t*>(bq_u8),
                reinterpret_cast<const uint8_t*>(bsf_u8),
                reinterpret_cast<uint16_t*>(d_bf16),
                M, N, K, a_stride_m, bq_stride_n, bsf_stride_n, bsf_stride_k, bsf_is_i32, d_stride_m,
                gn, gn_shift, gk_shift
            );
        }
    } else if (use_ksplit && N <= 1024) {
        dim3 grid(N, (M + 3) / 4);
        fp8_lean_ksplit_kernel<4, 1, 4><<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(a_bf16),
            reinterpret_cast<const uint8_t*>(bq_u8),
            reinterpret_cast<const uint8_t*>(bsf_u8),
            reinterpret_cast<uint16_t*>(d_bf16),
            M, N, K, a_stride_m, bq_stride_n, bsf_stride_n, bsf_stride_k, bsf_is_i32, d_stride_m,
            gn, gn_shift, gk_shift
        );
    } else if (use_ksplit) {
        dim3 grid((N + 1) / 2, (M + 3) / 4);
        fp8_lean_ksplit_kernel<4, 2, 4><<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(a_bf16),
            reinterpret_cast<const uint8_t*>(bq_u8),
            reinterpret_cast<const uint8_t*>(bsf_u8),
            reinterpret_cast<uint16_t*>(d_bf16),
            M, N, K, a_stride_m, bq_stride_n, bsf_stride_n, bsf_stride_k, bsf_is_i32, d_stride_m,
            gn, gn_shift, gk_shift
        );
    } else if (N >= 4096) {
        dim3 grid((N + 7) / 8, (M + 3) / 4);
        fp8_lean_1warp_kernel<4, 2><<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(a_bf16),
            reinterpret_cast<const uint8_t*>(bq_u8),
            reinterpret_cast<const uint8_t*>(bsf_u8),
            reinterpret_cast<uint16_t*>(d_bf16),
            M, N, K, a_stride_m, bq_stride_n, bsf_stride_n, bsf_stride_k, bsf_is_i32, d_stride_m,
            gn, gn_shift, gk_shift
        );
    } else {
        dim3 grid((N + 3) / 4, (M + 3) / 4);
        fp8_lean_1warp_kernel<4, 1><<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(a_bf16),
            reinterpret_cast<const uint8_t*>(bq_u8),
            reinterpret_cast<const uint8_t*>(bsf_u8),
            reinterpret_cast<uint16_t*>(d_bf16),
            M, N, K, a_stride_m, bq_stride_n, bsf_stride_n, bsf_stride_k, bsf_is_i32, d_stride_m,
            gn, gn_shift, gk_shift
        );
    }
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_fp8_fp8_block_gemv(
    const void* a_fp8,
    const void* asf_u8,
    const void* bq_u8,
    const void* bsf_u8,
    void* d_bf16,
    int M,
    int N,
    int K,
    int64_t a_stride_m,
    int64_t asf_stride_m,
    int64_t asf_stride_k,
    int asf_is_i32,
    int64_t bq_stride_n,
    int64_t bsf_stride_n,
    int64_t bsf_stride_k,
    int bsf_is_i32,
    int64_t d_stride_m,
    int gn,
    int gk_a,
    int gk_b,
    void* stream_ptr
) {
    if (M <= 0 || N <= 0) return 0;
    if ((K & 31) != 0 || gn < 1 || (gk_a != 32 && gk_a != 128) || (gk_b != 32 && gk_b != 128)) return -1;
    if ((reinterpret_cast<uintptr_t>(a_fp8) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(bq_u8) & 15u) != 0u ||
        (a_stride_m & 15) != 0 ||
        (bq_stride_n & 15) != 0) {
        return -2;
    }

    const int gk_shift_a = (gk_a == 128) ? 2 : 0;
    const int gk_shift_b = (gk_b == 128) ? 2 : 0;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    dim3 block(128);
    if (M == 1) {
        dim3 grid((N + 3) / 4, 1);
        fp8_fp8_lean_1warp_kernel<1><<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(a_fp8), reinterpret_cast<const uint8_t*>(asf_u8),
            reinterpret_cast<const uint8_t*>(bq_u8), reinterpret_cast<const uint8_t*>(bsf_u8),
            reinterpret_cast<uint16_t*>(d_bf16), M, N, K,
            a_stride_m, asf_stride_m, asf_stride_k, asf_is_i32,
            bq_stride_n, bsf_stride_n, bsf_stride_k, bsf_is_i32, d_stride_m, gn, gk_shift_a, gk_shift_b
        );
    } else if (M == 2) {
        dim3 grid((N + 3) / 4, 1);
        fp8_fp8_lean_1warp_kernel<2><<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(a_fp8), reinterpret_cast<const uint8_t*>(asf_u8),
            reinterpret_cast<const uint8_t*>(bq_u8), reinterpret_cast<const uint8_t*>(bsf_u8),
            reinterpret_cast<uint16_t*>(d_bf16), M, N, K,
            a_stride_m, asf_stride_m, asf_stride_k, asf_is_i32,
            bq_stride_n, bsf_stride_n, bsf_stride_k, bsf_is_i32, d_stride_m, gn, gk_shift_a, gk_shift_b
        );
    } else {
        dim3 grid((N + 3) / 4, (M + 3) / 4);
        fp8_fp8_lean_1warp_kernel<4><<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(a_fp8), reinterpret_cast<const uint8_t*>(asf_u8),
            reinterpret_cast<const uint8_t*>(bq_u8), reinterpret_cast<const uint8_t*>(bsf_u8),
            reinterpret_cast<uint16_t*>(d_bf16), M, N, K,
            a_stride_m, asf_stride_m, asf_stride_k, asf_is_i32,
            bq_stride_n, bsf_stride_n, bsf_stride_k, bsf_is_i32, d_stride_m, gn, gk_shift_a, gk_shift_b
        );
    }
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_flash_mla_sparse_decode(
    const void* q_bf16,
    const void* k1_ptr, int64_t k1_stride_blk, int64_t k1_stride_tok, int k1_nb, int k1_bs, int mode1,
    const void* idx1, int tk1, int64_t idx1_stride_n, const void* tlen1,
    const void* k2_ptr, int64_t k2_stride_blk, int64_t k2_stride_tok, int k2_nb, int k2_bs, int mode2,
    const void* idx2, int tk2, int64_t idx2_stride_n, const void* tlen2,
    const void* attn_sink,
    void* partial_m, void* partial_l, void* partial_acc,
    void* out_bf16, void* lse_f32,
    int64_t q_stride_n, int64_t q_stride_h,
    int64_t out_stride_n, int64_t out_stride_h,
    int N, int H_q, int num_splits, float sm_scale, void* stream_ptr
) {
    if (N <= 0 || H_q <= 0 || num_splits < 1) return 0;
    if ((reinterpret_cast<uintptr_t>(q_bf16) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(out_bf16) & 3u) != 0u ||
        (q_stride_n & 7) != 0 || (q_stride_h & 7) != 0) {
        return -2;
    }
    if ((mode1 == 0 && ((k1_stride_blk & 15) != 0 || (k1_stride_tok & 15) != 0)) ||
        (mode1 == 1 && ((k1_stride_blk & 15) != 0 || (k1_stride_tok & 15) != 0)) ||
        (mode1 == 2 && ((k1_stride_blk & 7) != 0 || (k1_stride_tok & 7) != 0))) {
        return -2;
    }
    if (mode2 >= 0 &&
        ((mode2 == 0 && ((k2_stride_blk & 15) != 0 || (k2_stride_tok & 15) != 0)) ||
         (mode2 == 1 && ((k2_stride_blk & 15) != 0 || (k2_stride_tok & 15) != 0)) ||
         (mode2 == 2 && ((k2_stride_blk & 7) != 0 || (k2_stride_tok & 7) != 0)))) {
        return -2;
    }

    dim3 grid(num_splits, (H_q + 7) / 8, N);
    dim3 block(256);
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    flash_mla_sparse_decode_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(q_bf16),
        k1_ptr, k1_stride_blk, k1_stride_tok, k1_nb, k1_bs, mode1,
        reinterpret_cast<const int32_t*>(idx1), tk1, idx1_stride_n, reinterpret_cast<const int32_t*>(tlen1),
        k2_ptr, k2_stride_blk, k2_stride_tok, k2_nb, k2_bs, mode2,
        reinterpret_cast<const int32_t*>(idx2), tk2, idx2_stride_n, reinterpret_cast<const int32_t*>(tlen2),
        reinterpret_cast<const float*>(attn_sink),
        reinterpret_cast<float*>(partial_m),
        reinterpret_cast<float*>(partial_l),
        reinterpret_cast<float*>(partial_acc),
        reinterpret_cast<uint16_t*>(out_bf16),
        reinterpret_cast<float*>(lse_f32),
        q_stride_n, q_stride_h, out_stride_n, out_stride_h,
        H_q, num_splits, sm_scale
    );
    musaError_t err = musaGetLastError();
    if (err != musaSuccess) return static_cast<int>(err);
    if (num_splits > 1) {
        dim3 c_grid(H_q, N);
        dim3 c_block(32);
        flash_mla_combine_kernel<<<c_grid, c_block, 0, stream>>>(
            reinterpret_cast<const float*>(partial_m),
            reinterpret_cast<const float*>(partial_l),
            reinterpret_cast<const float*>(partial_acc),
            reinterpret_cast<const float*>(attn_sink),
            reinterpret_cast<uint16_t*>(out_bf16),
            reinterpret_cast<float*>(lse_f32),
            out_stride_n, out_stride_h, H_q, num_splits
        );
        err = musaGetLastError();
    }
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_scatter_slots_u8(
    void* cache_ptr, int64_t cache_stride0_b, int64_t cache_stride1_b, int num_blocks, int block_size,
    const void* slots_ptr, int slots_is_i64,
    const void* vals_ptr, int64_t vals_stride0_b,
    int N, int row_bytes, void* stream_ptr
) {
    if (N <= 0 || row_bytes <= 0) return 0;
    const bool use_u4 = ((reinterpret_cast<uintptr_t>(cache_ptr) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(vals_ptr) & 15u) == 0u) &&
                        ((cache_stride0_b | cache_stride1_b | vals_stride0_b | row_bytes) & 15) == 0;
    const int n_elems = use_u4 ? (row_bytes >> 4) : row_bytes;
    const int block_t = 128;
    dim3 grid(N, (n_elems + block_t - 1) / block_t);
    dim3 block(block_t);
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    scatter_slots_u8_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<uint8_t*>(cache_ptr), cache_stride0_b, cache_stride1_b, num_blocks, block_size,
        slots_ptr, slots_is_i64,
        reinterpret_cast<const uint8_t*>(vals_ptr), vals_stride0_b,
        N, row_bytes, use_u4 ? 1 : 0
    );
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_fused_norm_rope_hadamard_cast_store(
    const void* x_bf16, int64_t x_s0, int64_t x_s1,
    const void* weight_bf16, float norm_eps, int do_norm,
    const void* pos_ptr, int pos_is_i64,
    const void* cos_ptr, int64_t cos_s0,
    const void* sin_ptr, int64_t sin_s0,
    int do_rope, int rotary_dim, int rope_offset, int is_neox, int conjugate,
    int do_hadamard, float hadamard_scale,
    int cast_mode, float clamp_min,
    void* out_bf16, int64_t out_s0, int64_t out_s1, int bf16_stage,
    void* out_q_u8, void* sf_k_u8, int return_quant,
    void* cache_q_u8, int64_t cq_s0, int64_t cq_s1,
    void* cache_sf_u8, int64_t csf_s0, int64_t csf_s1,
    const void* slot_mapping, int num_blocks, int block_size,
    int N, int H, int D, void* stream_ptr
) {
    if (N <= 0 || H <= 0 || D <= 0) return 0;
    if (D > 512) return -1;
    if (do_hadamard && ((D & (D - 1)) != 0)) return -1;
    if (cast_mode < 0 || cast_mode > 3) return -1;
    if (cast_mode == 2 && (D & 15) != 0) return -1;
    if ((cast_mode == 1 || cast_mode == 3) && (D & 31) != 0) return -1;

    dim3 grid(N, H);
    dim3 block(256);
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    fused_norm_rope_hadamard_cast_store_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(x_bf16), x_s0, x_s1,
        reinterpret_cast<const uint16_t*>(weight_bf16), norm_eps, do_norm,
        pos_ptr, pos_is_i64,
        reinterpret_cast<const float*>(cos_ptr), cos_s0,
        reinterpret_cast<const float*>(sin_ptr), sin_s0,
        do_rope, rotary_dim, rope_offset, is_neox, conjugate,
        do_hadamard, hadamard_scale,
        cast_mode, clamp_min,
        reinterpret_cast<uint16_t*>(out_bf16), out_s0, out_s1, bf16_stage,
        reinterpret_cast<uint8_t*>(out_q_u8), reinterpret_cast<uint8_t*>(sf_k_u8), return_quant,
        reinterpret_cast<uint8_t*>(cache_q_u8), cq_s0, cq_s1,
        reinterpret_cast<uint8_t*>(cache_sf_u8), csf_s0, csf_s1,
        reinterpret_cast<const int32_t*>(slot_mapping), num_blocks, block_size,
        N, H, D
    );
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_rmsnorm_fp8(
    const void* x_bf16, int64_t x_s0, int64_t x_s1,
    const void* w_ptr, int w_is_bf16,
    const void* res_bf16, int64_t r_s0, int64_t r_s1,
    void* res_out_bf16, int64_t ro_s0, int64_t ro_s1, int has_residual,
    void* y_ptr, int64_t y_s0, int64_t y_s1, int y_is_fp32,
    void* y_orig_bf16, int64_t yo_s0, int64_t yo_s1,
    void* sf_ptr, int64_t sf_sb, int64_t sf_sm, int64_t sf_sg, int64_t sf_ssub,
    void* extra_sf_u8, int64_t ex_sr, int64_t ex_sp, int shared_sf_block_m,
    int B, int M, int D, float eps, float out_scale,
    int do_fp8_cast, int round_sf, int use_packed_ue8m0, void* stream_ptr
) {
    const int total = B * M;
    if (total <= 0 || D <= 0) return 0;
    if (do_fp8_cast && (D & 31) != 0) return -1;

    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    rmsnorm_fp8_kernel<<<total, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(x_bf16), x_s0, x_s1,
        reinterpret_cast<const uint16_t*>(w_ptr), w_is_bf16,
        reinterpret_cast<const uint16_t*>(res_bf16), r_s0, r_s1,
        reinterpret_cast<uint16_t*>(res_out_bf16), ro_s0, ro_s1, has_residual,
        y_ptr, y_s0, y_s1, y_is_fp32,
        reinterpret_cast<uint16_t*>(y_orig_bf16), yo_s0, yo_s1,
        sf_ptr, sf_sb, sf_sm, sf_sg, sf_ssub,
        reinterpret_cast<uint8_t*>(extra_sf_u8), ex_sr, ex_sp, shared_sf_block_m,
        B, M, D, eps, out_scale,
        do_fp8_cast, round_sf, use_packed_ue8m0
    );
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_per_token_cast_fp8_ue8m0(
    const void* x_ptr, int x_is_bf16, int64_t x_stride_r,
    void* q_u8, int64_t q_stride_r,
    void* sf_ptr, int64_t sf_sr, int64_t sf_sc,
    int R, int W, int packed_ue8m0, int pad_zero, int m_pad, float amax_min, void* stream_ptr
) {
    const int rows = max(R, m_pad);
    if (rows <= 0 || W <= 0) return 0;
    if ((W & 31) != 0) return -1;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    const bool can_vec = (x_is_bf16 == 1) && (packed_ue8m0 == 1) && ((W & 127) == 0) &&
                         ((reinterpret_cast<uintptr_t>(x_ptr) & 15u) == 0u) &&
                         ((x_stride_r & 7) == 0) &&
                         ((reinterpret_cast<uintptr_t>(q_u8) & 7u) == 0u) &&
                         ((q_stride_r & 7) == 0) &&
                         ((reinterpret_cast<uintptr_t>(sf_ptr) & 3u) == 0u) &&
                         ((sf_sr & 3) == 0) &&
                         ((sf_sc & 3) == 0);
    if (can_vec) {
        dim3 grid((W + 1023) / 1024, rows);
        per_token_cast_fp8_ue8m0_vec_kernel<<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(x_ptr), x_stride_r,
            reinterpret_cast<uint8_t*>(q_u8), q_stride_r,
            reinterpret_cast<int32_t*>(sf_ptr), sf_sr >> 2, sf_sc >> 2,
            R, W, m_pad, pad_zero, amax_min
        );
    } else {
        const int num_groups = W >> 5;
        dim3 grid((num_groups + 3) / 4, rows);
        dim3 block(128);
        per_token_cast_fp8_ue8m0_kernel<<<grid, block, 0, stream>>>(
            x_ptr, x_is_bf16, x_stride_r,
            reinterpret_cast<uint8_t*>(q_u8), q_stride_r,
            sf_ptr, sf_sr, sf_sc,
            R, W, packed_ue8m0, pad_zero, m_pad, amax_min
        );
    }
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_ep_pack_slab(
    const void* payload_u8, int64_t p_s0, int x_bytes,
    const void* sf_u8, int64_t sf_s0, int sf_bytes,
    const void* idx_ptr, int idx_is_i64, int64_t idx_s0, int topk,
    const void* w_u8, int64_t w_s0, int w_bytes,
    void* send_slab, int row_bytes,
    int off_x, int off_sf, int off_idx, int off_w,
    int local_t, int t_max, void* stream_ptr
) {
    if (t_max <= 0) return 0;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    ep_pack_slab_kernel<<<t_max, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(payload_u8), p_s0, x_bytes,
        reinterpret_cast<const uint8_t*>(sf_u8), sf_s0, sf_bytes,
        idx_ptr, idx_is_i64, idx_s0, topk,
        reinterpret_cast<const uint8_t*>(w_u8), w_s0, w_bytes,
        reinterpret_cast<uint8_t*>(send_slab), row_bytes,
        off_x, off_sf, off_idx, off_w, local_t, t_max
    );
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_ep_route_plan(
    const void* recv_slab, int off_idx, int row_bytes,
    int N_tok, int topk, int rank, int n_local, int num_experts,
    void* counts_out, void* total_mine_out, void* block_tmp, int block_tmp_elems,
    void* mine_slots_out, void* mine_tok_out, int fill_tail, void* stream_ptr
) {
    if (n_local <= 0 || N_tok <= 0 || topk <= 0) return -1;
    const int n_slots = N_tok * topk;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);

    if (n_slots <= 4096) {
        int threads = 128;
        while (threads < n_local) threads <<= 1;
        if (threads > 512) return -1;
        size_t smem_bytes = static_cast<size_t>(2 * n_local) * sizeof(int32_t)
                          + static_cast<size_t>(n_slots) * sizeof(int16_t);
        ep_route_plan_small_kernel<<<1, threads, smem_bytes, stream>>>(
            reinterpret_cast<const uint8_t*>(recv_slab), off_idx, row_bytes,
            N_tok, topk, rank, n_local, num_experts, fill_tail,
            reinterpret_cast<int32_t*>(counts_out),
            reinterpret_cast<int32_t*>(total_mine_out),
            reinterpret_cast<int64_t*>(mine_slots_out),
            reinterpret_cast<int64_t*>(mine_tok_out)
        );
        musaError_t err = musaGetLastError();
        return (err == musaSuccess) ? 0 : static_cast<int>(err);
    }

    int n_blocks = (n_slots + 255) / 256;
    if (n_blocks > 256) n_blocks = 256;
    if (block_tmp == nullptr || block_tmp_elems <= 0) return -1;
    const int max_blocks = block_tmp_elems / n_local;
    if (max_blocks < 1) return -1;
    if (n_blocks > max_blocks) n_blocks = max_blocks;
    size_t smem_bytes = static_cast<size_t>(n_local) * sizeof(int32_t);
    int threads = 128;
    while (threads < n_local) threads <<= 1;
    if (threads > 512) return -1;
    const int scatter_threads = (threads > 256) ? threads : 256;

    ep_route_count_large_kernel<<<n_blocks, 256, smem_bytes, stream>>>(
        reinterpret_cast<const uint8_t*>(recv_slab), off_idx, row_bytes,
        N_tok, topk, rank, n_local, reinterpret_cast<int32_t*>(block_tmp)
    );
    ep_route_scan_large_kernel<<<1, threads, smem_bytes, stream>>>(
        reinterpret_cast<int32_t*>(block_tmp),
        reinterpret_cast<int32_t*>(counts_out),
        reinterpret_cast<int32_t*>(total_mine_out),
        n_blocks, n_local
    );
    ep_route_scatter_large_kernel<<<n_blocks, scatter_threads, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(recv_slab), off_idx, row_bytes,
        N_tok, topk, rank, n_local,
        reinterpret_cast<const int32_t*>(block_tmp),
        reinterpret_cast<int64_t*>(mine_slots_out),
        reinterpret_cast<int64_t*>(mine_tok_out)
    );
    if (fill_tail != 0) {
        int f_blocks = (n_slots + 255) / 256;
        if (f_blocks > 256) f_blocks = 256;
        ep_route_fill_tail_kernel<<<f_blocks, 256, 0, stream>>>(
            reinterpret_cast<const int32_t*>(total_mine_out),
            n_slots,
            reinterpret_cast<int64_t*>(mine_slots_out),
            reinterpret_cast<int64_t*>(mine_tok_out)
        );
    }
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_ep_gather_from_slab(
    const void* recv_slab, int row_bytes,
    int off_x, int x_bytes,
    int off_sf, int sf_bytes,
    int off_w, int w_bytes, int topk,
    const void* mine_slots, const void* mine_tok,
    void* out_x, void* out_sf, void* out_w,
    int total_mine, const void* total_mine_dev, void* stream_ptr
) {
    if (total_mine <= 0) return 0;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    ep_gather_from_slab_kernel<<<total_mine, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(recv_slab), row_bytes,
        off_x, x_bytes, off_sf, sf_bytes, off_w, w_bytes, topk,
        reinterpret_cast<const int64_t*>(mine_slots),
        reinterpret_cast<const int64_t*>(mine_tok),
        reinterpret_cast<uint8_t*>(out_x),
        reinterpret_cast<uint8_t*>(out_sf),
        reinterpret_cast<uint8_t*>(out_w),
        total_mine, reinterpret_cast<const int32_t*>(total_mine_dev)
    );
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_ep_combine_scatter_add_f32(
    const void* x_bf16, int64_t x_s0, const void* mine_tok, void* partial_all,
    int M, int N_tok, int H, void* stream_ptr
) {
    if (N_tok <= 0 || H <= 0) return 0;
    if (N_tok > 64) return -1;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    const bool can_vec8 = ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                          ((x_s0 & 7) == 0) &&
                          ((H & 7) == 0) &&
                          ((reinterpret_cast<uintptr_t>(partial_all) & 15u) == 0u);
    if (can_vec8) {
        dim3 grid((H + 511) / 512, N_tok);
        ep_combine_scatter_add_f32_small_v2_kernel<1><<<grid, 64, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(x_bf16), x_s0,
            reinterpret_cast<const int64_t*>(mine_tok),
            reinterpret_cast<float*>(partial_all),
            M, N_tok, H
        );
    } else {
        dim3 grid((H + 63) / 64, N_tok);
        ep_combine_scatter_add_f32_small_v2_kernel<0><<<grid, 64, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(x_bf16), x_s0,
            reinterpret_cast<const int64_t*>(mine_tok),
            reinterpret_cast<float*>(partial_all),
            M, N_tok, H
        );
    }
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_ep_combine_scatter_add_bf16_large(
    const void* x_bf16, int64_t x_s0, const void* mine_tok,
    void* partial_f32, void* partial_bf16,
    int M, int N_tok, int H, void* stream_ptr
) {
    if (N_tok <= 0 || H <= 0) return 0;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    const int64_t tot_elems = static_cast<int64_t>(N_tok) * H;
    musaError_t err = musaMemsetAsync(partial_f32, 0, static_cast<size_t>(tot_elems) * sizeof(float), stream);
    if (err != musaSuccess) return static_cast<int>(err);
    if (M > 0) {
        const int blocks = (M < 32768) ? M : 32768;
        ep_combine_scatter_add_f32_atomic_kernel<<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(x_bf16), x_s0,
            reinterpret_cast<const int64_t*>(mine_tok),
            reinterpret_cast<float*>(partial_f32),
            M, N_tok, H
        );
        err = musaGetLastError();
        if (err != musaSuccess) return static_cast<int>(err);
    }
    const int use_v4 = (((reinterpret_cast<uintptr_t>(partial_f32) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(partial_bf16) & 7u) == 0u) &&
                        ((tot_elems & 3) == 0)) ? 1 : 0;
    const int64_t work = use_v4 ? (tot_elems >> 2) : tot_elems;
    int c_blocks = static_cast<int>((work + 255) / 256);
    if (c_blocks > 4096) c_blocks = 4096;
    if (c_blocks < 1) c_blocks = 1;
    cast_f32_to_bf16_vec_kernel<<<c_blocks, 256, 0, stream>>>(
        reinterpret_cast<const float*>(partial_f32),
        reinterpret_cast<uint16_t*>(partial_bf16),
        tot_elems, use_v4
    );
    err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_ep_combine_finalize_bf16(
    const void* my_out, int my_is_bf16, const void* bias_bf16, void* out_bf16, int64_t o_s0,
    int n, int H, void* stream_ptr
) {
    if (n <= 0 || H <= 0) return 0;
    dim3 grid((H + 255) / 256, n);
    dim3 block(256);
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    ep_combine_finalize_bf16_kernel<<<grid, block, 0, stream>>>(
        my_out, my_is_bf16,
        reinterpret_cast<const uint16_t*>(bias_bf16),
        reinterpret_cast<uint16_t*>(out_bf16),
        o_s0, n, H
    );
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_q_norm_rope_bf16(
    const void* q_in, int64_t q_st, int64_t q_sh,
    const void* pos_ptr, int pos_is_i64,
    const void* cs_ptr, int64_t cs_s0, int cs_is_bf16,
    void* out_bf16, int64_t o_st, int64_t o_sh,
    int T, int H, int D, int rope_dim,
    int do_norm, float eps, int is_neox, int conjugate, void* stream_ptr
) {
    if (T <= 0 || H <= 0 || D <= 0) return 0;
    if (D > 1024 || rope_dim < 0 || rope_dim > 256 || (rope_dim & 1) != 0 || rope_dim > D) return -1;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    const bool can_vec8 = (D == 512) && (rope_dim == 0 || rope_dim == 64) &&
                          ((reinterpret_cast<uintptr_t>(q_in) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u) &&
                          ((q_st & 7) == 0) && ((q_sh & 7) == 0) &&
                          ((o_st & 7) == 0) && ((o_sh & 7) == 0);
    if (can_vec8) {
        dim3 grid(T, (H + 7) / 8);
        q_norm_rope_d512_vec8_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(q_in), q_st, q_sh,
            pos_ptr, pos_is_i64, cs_ptr, cs_s0, cs_is_bf16,
            reinterpret_cast<uint16_t*>(out_bf16), o_st, o_sh,
            T, H, rope_dim, do_norm, eps, is_neox, conjugate
        );
    } else {
        dim3 grid(T, H);
        q_norm_rope_bf16_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(q_in), q_st, q_sh,
            pos_ptr, pos_is_i64, cs_ptr, cs_s0, cs_is_bf16,
            reinterpret_cast<uint16_t*>(out_bf16), o_st, o_sh,
            T, H, D, rope_dim, do_norm, eps, is_neox, conjugate
        );
    }
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_out_rope_cast_fp8_ue8m0(
    const void* x_in, int64_t x_st, int64_t x_sh,
    const void* pos_ptr, int pos_is_i64,
    const void* cs_ptr, int64_t cs_s0, int cs_is_bf16,
    void* q_out, int64_t q_st, int64_t q_sg,
    void* sf_out, int64_t sf_st, int64_t sf_sg,
    int T, int H, int n_wv_group, int dv, int rope_dim, int is_neox, void* stream_ptr
) {
    if (T <= 0 || H <= 0 || dv <= 0) return 0;
    if (dv > 1024 || (dv & 127) != 0 || n_wv_group <= 0 || (H % n_wv_group) != 0 ||
        rope_dim < 0 || rope_dim > 256 || (rope_dim & 1) != 0 || rope_dim > dv) return -1;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    const bool can_vec = (dv == 512) && (rope_dim == 0 || rope_dim == 64) && (T <= 65535) &&
                         ((reinterpret_cast<uintptr_t>(x_in) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(q_out) & 15u) == 0u) &&
                         ((x_st & 7) == 0) && ((x_sh & 7) == 0) &&
                         ((q_st & 15) == 0) && ((q_sg & 15) == 0);
    if (can_vec) {
        dim3 grid((H + 7) / 8, T);
        out_rope_cast_d512_vec_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(x_in), x_st, x_sh,
            pos_ptr, pos_is_i64, cs_ptr, cs_s0, cs_is_bf16,
            reinterpret_cast<uint8_t*>(q_out), q_st, q_sg,
            reinterpret_cast<int32_t*>(sf_out), sf_st, sf_sg,
            T, H, n_wv_group, rope_dim, is_neox
        );
    } else {
        dim3 grid(T, H);
        out_rope_cast_fp8_ue8m0_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(x_in), x_st, x_sh,
            pos_ptr, pos_is_i64, cs_ptr, cs_s0, cs_is_bf16,
            reinterpret_cast<uint8_t*>(q_out), q_st, q_sg,
            reinterpret_cast<int32_t*>(sf_out), sf_st, sf_sg,
            T, H, n_wv_group, dv, rope_dim, is_neox
        );
    }
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_mhc_post_fwd(
    const void* x_bf16, int64_t x_s0,
    const void* res_bf16, int64_t r_s0, int64_t r_s1,
    const void* pm_ptr, int64_t pm_s0, int64_t pm_s1, int pm_is_bf16,
    const void* cr_ptr, int64_t cr_s0, int64_t cr_s1, int64_t cr_s2, int cr_is_bf16,
    void* out_bf16, int64_t o_s0, int64_t o_s1,
    int T, int M, int D, void* stream_ptr
) {
    if (T <= 0 || M <= 0 || D <= 0) return 0;
    if (M > 8) return -1;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    const bool can_vec = (M == 4) && ((D & 7) == 0) &&
                         ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(res_bf16) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u) &&
                         ((x_s0 & 7) == 0) && ((r_s0 & 7) == 0) && ((r_s1 & 7) == 0) &&
                         ((o_s0 & 7) == 0) && ((o_s1 & 7) == 0);
    if (can_vec) {
        dim3 grid(T, ((D >> 3) + 255) / 256);
        mhc_post_fwd_m4_vec8_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(x_bf16), x_s0,
            reinterpret_cast<const uint16_t*>(res_bf16), r_s0, r_s1,
            pm_ptr, pm_s0, pm_s1, pm_is_bf16,
            cr_ptr, cr_s0, cr_s1, cr_s2, cr_is_bf16,
            reinterpret_cast<uint16_t*>(out_bf16), o_s0, o_s1,
            T, D
        );
    } else {
        dim3 grid(T, (D + 255) / 256);
        mhc_post_fwd_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(x_bf16), x_s0,
            reinterpret_cast<const uint16_t*>(res_bf16), r_s0, r_s1,
            pm_ptr, pm_s0, pm_s1, pm_is_bf16,
            cr_ptr, cr_s0, cr_s1, cr_s2, cr_is_bf16,
            reinterpret_cast<uint16_t*>(out_bf16), o_s0, o_s1,
            T, M, D
        );
    }
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_mhc_pre_apply_mix(
    const void* x_bf16, int64_t x_s0, int64_t x_s1,
    const void* mix_ptr, int64_t m_s0, int64_t m_s1, int mix_is_bf16,
    void* out_bf16, int64_t o_s0,
    int T, int M, int D, void* stream_ptr
) {
    if (T <= 0 || M <= 0 || D <= 0) return 0;
    if (M > 8) return -1;
    const int use_vec = (((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) == 0u) &&
                         ((x_s0 & 7) == 0) && ((x_s1 & 7) == 0) && ((o_s0 & 7) == 0) && ((D & 7) == 0)) ? 1 : 0;
    const int n_work = use_vec ? (D >> 3) : D;
    dim3 grid(T, (n_work + 255) / 256);
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    mhc_pre_apply_mix_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(x_bf16), x_s0, x_s1,
        mix_ptr, m_s0, m_s1, mix_is_bf16,
        reinterpret_cast<uint16_t*>(out_bf16), o_s0,
        T, M, D, use_vec
    );
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_hc_prenorm_gemm(
    const void* a_ptr, int a_is_bf16, int64_t a_st,
    const void* b_ptr, int b_is_bf16, int64_t b_sn,
    void* out_mul, int64_t om_ss, int64_t om_st, int64_t om_sn,
    void* sqr_sum, int64_t sq_ss, int64_t sq_st,
    int T, int N, int K, int splits, int compute_mul, void* stream_ptr
) {
    if (T <= 0 || K <= 0) return 0;
    if (N < 0 || N > 32 || splits < 1) return -1;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    if (compute_mul == 0) {
        const int use_vec = (a_is_bf16 && ((reinterpret_cast<uintptr_t>(a_ptr) & 15u) == 0u) &&
                             ((a_st & 7) == 0) && ((K & 7) == 0)) ? 1 : 0;
        hc_row_sqrsum_kernel<<<T, 256, 0, stream>>>(
            a_ptr, a_is_bf16, a_st, reinterpret_cast<float*>(sqr_sum), sq_st, T, K, use_vec
        );
    } else {
        const int use_vec_a = (a_is_bf16 && ((reinterpret_cast<uintptr_t>(a_ptr) & 15u) == 0u) &&
                               ((a_st & 7) == 0) && ((K & 7) == 0)) ? 1 : 0;
        const int use_vec_b = (b_is_bf16 && ((reinterpret_cast<uintptr_t>(b_ptr) & 15u) == 0u) &&
                               ((b_sn & 7) == 0) && ((K & 7) == 0)) ? 1 : 0;
        dim3 grid(T, splits);
        hc_prenorm_gemm_kernel<<<grid, 256, 0, stream>>>(
            a_ptr, a_is_bf16, a_st, b_ptr, b_is_bf16, b_sn,
            reinterpret_cast<float*>(out_mul), om_ss, om_st, om_sn,
            reinterpret_cast<float*>(sqr_sum), sq_ss, sq_st,
            T, N, K, splits, use_vec_a, use_vec_b
        );
    }
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_mhc_reduce_rmsnorm(
    const void* mul_spl, int ms_is_bf16, int64_t ms_ss, int64_t ms_st, int64_t ms_sg, int64_t ms_sn,
    const void* sq_spl, int ss_is_bf16, int64_t ss_ss, int64_t ss_st, int64_t ss_sg,
    void* out_mul, int om_is_bf16, int64_t om_st, int64_t om_sg, int64_t om_sn,
    void* out_sq, int osq_is_bf16, int64_t osq_st, int64_t osq_sg,
    void* out_final, int of_is_bf16, int64_t of_st, int64_t of_sn,
    int T, int G, int N, int n_splits, float rms_group_size, float rms_eps, void* stream_ptr
) {
    if (T <= 0) return 0;
    if (G < 1 || G > 8 || N < 1 || N > 64 || n_splits < 1) return -1;
    int threads = G * N;
    if (threads < N) threads = N;
    if (threads < 32) threads = 32;
    if (threads > 256) threads = 256;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    mhc_reduce_rmsnorm_kernel<<<T, threads, 0, stream>>>(
        mul_spl, ms_is_bf16, ms_ss, ms_st, ms_sg, ms_sn,
        sq_spl, ss_is_bf16, ss_ss, ss_st, ss_sg,
        out_mul, om_is_bf16, om_st, om_sg, om_sn,
        out_sq, osq_is_bf16, osq_st, osq_sg,
        out_final, of_is_bf16, of_st, of_sn,
        T, G, N, n_splits, rms_group_size, rms_eps
    );
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_mhc_pre_split_mixes(
    const void* inp, int inp_is_bf16, int64_t inp_st, int64_t inp_sc,
    const void* sc_ptr, int sc_is_bf16,
    const void* bs_ptr, int bs_is_bf16,
    void* pre_out, int64_t pre_st, int64_t pre_sc,
    void* post_out, int64_t post_st, int64_t post_sc,
    void* comb_out, int64_t comb_st, int64_t comb_sc,
    int T, int M, float post_mult, float pre_eps, void* stream_ptr
) {
    if (T <= 0) return 0;
    if (M < 1 || M > 8) return -1;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    mhc_pre_split_mixes_kernel<<<(T + 127) / 128, 128, 0, stream>>>(
        inp, inp_is_bf16, inp_st, inp_sc,
        sc_ptr, sc_is_bf16, bs_ptr, bs_is_bf16,
        reinterpret_cast<float*>(pre_out), pre_st, pre_sc,
        reinterpret_cast<float*>(post_out), post_st, post_sc,
        reinterpret_cast<float*>(comb_out), comb_st, comb_sc,
        T, M, post_mult, pre_eps
    );
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_mhc_sinkhorn(
    const void* x_in, int x_is_bf16,
    void* out, int o_is_bf16,
    int T, int M, int repeat, float eps, void* stream_ptr
) {
    if (T <= 0) return 0;
    if (M != 2 && M != 4 && M != 8 && M != 16) return -1;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    if (M == 4) {
        mhc_sinkhorn_m4_kernel<<<(T + 7) / 8, 128, 0, stream>>>(
            x_in, x_is_bf16, out, o_is_bf16, T, repeat, eps
        );
    } else {
        const int threads = (M * M < 32) ? 32 : (M * M);
        mhc_sinkhorn_gen_kernel<<<T, threads, 0, stream>>>(
            x_in, x_is_bf16, out, o_is_bf16, T, M, repeat, eps
        );
    }
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_bf16_gemv_f32(
    const void* a_bf16, int64_t a_st,
    const void* b_bf16, int64_t b_se,
    void* out_f32, int64_t o_st,
    int T, int E, int K, void* stream_ptr
) {
    if (T <= 0 || E <= 0) return 0;
    if ((K & 7) != 0) return -1;
    if ((reinterpret_cast<uintptr_t>(a_bf16) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(b_bf16) & 15u) != 0u ||
        (a_st & 7) != 0 || (b_se & 7) != 0) {
        return -2;
    }
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    if (T == 1) {
        dim3 grid((E + 3) / 4, 1);
        bf16_gemv_f32_kernel<1><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(a_bf16), a_st,
            reinterpret_cast<const uint16_t*>(b_bf16), b_se,
            reinterpret_cast<float*>(out_f32), o_st, T, E, K
        );
    } else if (T == 2) {
        dim3 grid((E + 3) / 4, 1);
        bf16_gemv_f32_kernel<2><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(a_bf16), a_st,
            reinterpret_cast<const uint16_t*>(b_bf16), b_se,
            reinterpret_cast<float*>(out_f32), o_st, T, E, K
        );
    } else {
        dim3 grid((E + 3) / 4, (T + 3) / 4);
        bf16_gemv_f32_kernel<4><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(a_bf16), a_st,
            reinterpret_cast<const uint16_t*>(b_bf16), b_se,
            reinterpret_cast<float*>(out_f32), o_st, T, E, K
        );
    }
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_mega_mhc_decode(
    const void* x_bf16, int64_t x_s0,
    const void* res_bf16, int64_t r_s0, int64_t r_s1,
    const void* prev_pre_f32, int64_t pp_s0, int64_t pp_s1,
    const void* pm_f32, int64_t pm_s0, int64_t pm_s1,
    const void* cr_f32, int64_t cr_s0, int64_t cr_s1, int64_t cr_s2,
    const void* fn_f32, int64_t fn_sn,
    const void* mix_scales, const void* mix_bases,
    const void* ln_w_ptr, int ln_w_is_bf16,
    void* new_res_bf16, int64_t nr_s0, int64_t nr_s1,
    void* new_prev_f32, int64_t npv_s0, int64_t npv_s1,
    void* new_post_f32, int64_t npo_s0, int64_t npo_s1,
    void* new_comb_f32, int64_t ncr_s0, int64_t ncr_s1, int64_t ncr_s2,
    void* y_bf16, int64_t y_s0,
    void* y_fp8_u8, int64_t y8_s0,
    void* y_sf_u8, int64_t sf_st_b, int64_t sf_sp_b,
    void* part_buf, void* li_buf_bf16,
    int T, int D,
    float hc_norm_eps, float hc_pre_eps, float hc_post_scale,
    float sinkhorn_eps, int sinkhorn_iters,
    float ln_eps, float ln_scale, void* stream_ptr
) {
    if (T <= 0) return 0;
    if (D <= 0 || D > 8192 || (D & 63) != 0 || sinkhorn_iters < 1) return -1;
    if ((reinterpret_cast<uintptr_t>(fn_f32) & 15u) != 0u || (fn_sn & 3) != 0) return -2;

    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    const bool use_64 = ((D & 255) == 0) && ((D >> 6) <= 128);
    const bool use_par2 = (prev_pre_f32 != nullptr) && ((D >> 5) >= 32);
    if (use_64) {
        dim3 g1(64, T);
        mega_mhc_stage1_kernel<64, 6, 128><<<g1, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(x_bf16), x_s0,
            reinterpret_cast<const uint16_t*>(res_bf16), r_s0, r_s1,
            reinterpret_cast<const float*>(prev_pre_f32), pp_s0, pp_s1,
            reinterpret_cast<const float*>(pm_f32), pm_s0, pm_s1,
            reinterpret_cast<const float*>(cr_f32), cr_s0, cr_s1, cr_s2,
            reinterpret_cast<const float*>(fn_f32), fn_sn,
            reinterpret_cast<uint16_t*>(new_res_bf16), nr_s0, nr_s1,
            reinterpret_cast<uint16_t*>(li_buf_bf16),
            reinterpret_cast<float*>(part_buf),
            T, D
        );
    } else {
        dim3 g1(16, T);
        mega_mhc_stage1_kernel<16, 4, 512><<<g1, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(x_bf16), x_s0,
            reinterpret_cast<const uint16_t*>(res_bf16), r_s0, r_s1,
            reinterpret_cast<const float*>(prev_pre_f32), pp_s0, pp_s1,
            reinterpret_cast<const float*>(pm_f32), pm_s0, pm_s1,
            reinterpret_cast<const float*>(cr_f32), cr_s0, cr_s1, cr_s2,
            reinterpret_cast<const float*>(fn_f32), fn_sn,
            reinterpret_cast<uint16_t*>(new_res_bf16), nr_s0, nr_s1,
            reinterpret_cast<uint16_t*>(li_buf_bf16),
            reinterpret_cast<float*>(part_buf),
            T, D
        );
    }
    musaError_t err = musaGetLastError();
    if (err != musaSuccess) return static_cast<int>(err);

    if (use_par2) {
        dim3 g2(8, T);
        if (use_64) {
            mega_mhc_stage2_parallel_kernel<64><<<g2, 256, 0, stream>>>(
                reinterpret_cast<const float*>(part_buf),
                reinterpret_cast<const uint16_t*>(li_buf_bf16),
                reinterpret_cast<const float*>(mix_scales),
                reinterpret_cast<const float*>(mix_bases),
                ln_w_ptr, ln_w_is_bf16,
                reinterpret_cast<float*>(new_prev_f32), npv_s0, npv_s1,
                reinterpret_cast<float*>(new_post_f32), npo_s0, npo_s1,
                reinterpret_cast<float*>(new_comb_f32), ncr_s0, ncr_s1, ncr_s2,
                reinterpret_cast<uint16_t*>(y_bf16), y_s0,
                reinterpret_cast<uint8_t*>(y_fp8_u8), y8_s0,
                reinterpret_cast<uint8_t*>(y_sf_u8), sf_st_b, sf_sp_b,
                T, D,
                hc_norm_eps, hc_pre_eps, hc_post_scale,
                sinkhorn_eps, sinkhorn_iters, ln_eps, ln_scale
            );
        } else {
            mega_mhc_stage2_parallel_kernel<16><<<g2, 256, 0, stream>>>(
                reinterpret_cast<const float*>(part_buf),
                reinterpret_cast<const uint16_t*>(li_buf_bf16),
                reinterpret_cast<const float*>(mix_scales),
                reinterpret_cast<const float*>(mix_bases),
                ln_w_ptr, ln_w_is_bf16,
                reinterpret_cast<float*>(new_prev_f32), npv_s0, npv_s1,
                reinterpret_cast<float*>(new_post_f32), npo_s0, npo_s1,
                reinterpret_cast<float*>(new_comb_f32), ncr_s0, ncr_s1, ncr_s2,
                reinterpret_cast<uint16_t*>(y_bf16), y_s0,
                reinterpret_cast<uint8_t*>(y_fp8_u8), y8_s0,
                reinterpret_cast<uint8_t*>(y_sf_u8), sf_st_b, sf_sp_b,
                T, D,
                hc_norm_eps, hc_pre_eps, hc_post_scale,
                sinkhorn_eps, sinkhorn_iters, ln_eps, ln_scale
            );
        }
    } else if (use_64) {
        mega_mhc_stage2_kernel<64><<<T, 256, 0, stream>>>(
            reinterpret_cast<const float*>(part_buf),
            reinterpret_cast<const uint16_t*>(new_res_bf16), nr_s0, nr_s1,
            reinterpret_cast<uint16_t*>(li_buf_bf16),
            reinterpret_cast<const float*>(mix_scales),
            reinterpret_cast<const float*>(mix_bases),
            ln_w_ptr, ln_w_is_bf16,
            reinterpret_cast<float*>(new_prev_f32), npv_s0, npv_s1,
            reinterpret_cast<float*>(new_post_f32), npo_s0, npo_s1,
            reinterpret_cast<float*>(new_comb_f32), ncr_s0, ncr_s1, ncr_s2,
            reinterpret_cast<uint16_t*>(y_bf16), y_s0,
            reinterpret_cast<uint8_t*>(y_fp8_u8), y8_s0,
            reinterpret_cast<uint8_t*>(y_sf_u8), sf_st_b, sf_sp_b,
            T, D, (prev_pre_f32 != nullptr) ? 1 : 0,
            hc_norm_eps, hc_pre_eps, hc_post_scale,
            sinkhorn_eps, sinkhorn_iters, ln_eps, ln_scale
        );
    } else {
        mega_mhc_stage2_kernel<16><<<T, 256, 0, stream>>>(
            reinterpret_cast<const float*>(part_buf),
            reinterpret_cast<const uint16_t*>(new_res_bf16), nr_s0, nr_s1,
            reinterpret_cast<uint16_t*>(li_buf_bf16),
            reinterpret_cast<const float*>(mix_scales),
            reinterpret_cast<const float*>(mix_bases),
            ln_w_ptr, ln_w_is_bf16,
            reinterpret_cast<float*>(new_prev_f32), npv_s0, npv_s1,
            reinterpret_cast<float*>(new_post_f32), npo_s0, npo_s1,
            reinterpret_cast<float*>(new_comb_f32), ncr_s0, ncr_s1, ncr_s2,
            reinterpret_cast<uint16_t*>(y_bf16), y_s0,
            reinterpret_cast<uint8_t*>(y_fp8_u8), y8_s0,
            reinterpret_cast<uint8_t*>(y_sf_u8), sf_st_b, sf_sp_b,
            T, D, (prev_pre_f32 != nullptr) ? 1 : 0,
            hc_norm_eps, hc_pre_eps, hc_post_scale,
            sinkhorn_eps, sinkhorn_iters, ln_eps, ln_scale
        );
    }
    err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_gate_topk_post(
    const void* logits_ptr, int64_t l_st, int logits_is_bf16,
    const void* bias_ptr, int bias_is_bf16,
    const void* img_bias_ptr, int img_bias_is_bf16,
    const void* img_mask_ptr,
    const void* tok_mask_ptr,
    const void* force_rand_ptr,
    const void* phys_map_ptr, int64_t phys_s0, int phys_is_i64,
    const void* log_cnt_ptr, int log_is_i64,
    void* idx_out, int64_t i_st, int out_idx_is_i64,
    void* w_out, int64_t w_st, int out_w_is_bf16,
    int T, int E, int num_topk, int scoring_func, float routed_scale, int ep_rank, void* stream_ptr
) {
    if (T <= 0) return 0;
    if (E <= 0 || E > 512 || num_topk <= 0 || num_topk > 16 || num_topk > E) return -1;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    gate_topk_post_kernel<<<T, 128, 0, stream>>>(
        logits_ptr, l_st, logits_is_bf16,
        bias_ptr, bias_is_bf16,
        img_bias_ptr, img_bias_is_bf16,
        reinterpret_cast<const uint8_t*>(img_mask_ptr),
        reinterpret_cast<const uint8_t*>(tok_mask_ptr),
        reinterpret_cast<const uint8_t*>(force_rand_ptr),
        phys_map_ptr, phys_s0, phys_is_i64,
        log_cnt_ptr, log_is_i64,
        idx_out, i_st, out_idx_is_i64,
        w_out, w_st, out_w_is_bf16,
        T, E, num_topk, scoring_func, routed_scale, ep_rank
    );
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_swiglu_weighted_cast_fp8(
    const void* x_bf16, int64_t x_s0,
    const void* tw_ptr, int tw_is_bf16, float routed_scale,
    int has_clamp, float clamp_val,
    const void* psum_ptr, int E_psum,
    void* out_ptr, int64_t out_s0, int out_is_fp8,
    void* sf_ptr, int64_t sf_sr, int64_t sf_sc,
    int packed_ue8m0, int N, int H, int m_pad, void* stream_ptr
) {
    if (N <= 0 && m_pad <= 0) return 0;
    if (H <= 0 || (H & 31) != 0 || (out_is_fp8 && (H >> 5) > 256)) return -1;
    const int blocks = (out_is_fp8 && m_pad > N) ? m_pad : N;
    if (blocks <= 0) return 0;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    swiglu_weighted_cast_fp8_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(x_bf16), x_s0,
        tw_ptr, tw_is_bf16, routed_scale,
        has_clamp, clamp_val,
        reinterpret_cast<const int32_t*>(psum_ptr), E_psum,
        out_ptr, out_s0, out_is_fp8,
        sf_ptr, sf_sr, sf_sc,
        packed_ue8m0, N, H, m_pad
    );
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_gather_paged_kv_u8(
    const void* cache_ptr, int64_t c_sb, int64_t c_ss, int num_blocks, int block_size,
    const void* segs_ptr, int64_t seg_s0, int num_segs,
    void* dst_ptr, int64_t d_sr, int row_bytes, void* stream_ptr
) {
    if (num_segs <= 0 || row_bytes <= 0) return 0;
    const int use_u4 = (((reinterpret_cast<uintptr_t>(cache_ptr) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(dst_ptr) & 15u) == 0u) &&
                        ((c_sb | c_ss | d_sr | row_bytes) & 15) == 0) ? 1 : 0;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    gather_paged_kv_u8_kernel<<<num_segs, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(cache_ptr), c_sb, c_ss, num_blocks, block_size,
        reinterpret_cast<const int32_t*>(segs_ptr), seg_s0, num_segs,
        reinterpret_cast<uint8_t*>(dst_ptr), d_sr, row_bytes, use_u4
    );
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_gather_bf16_rows_2d(
    const void* src_bf16,
    int64_t src_stride_t,
    int total_k,
    const int32_t* idx_i32,
    int64_t idx_stride_t,
    int64_t idx_stride_c,
    const int32_t* lens_i32,
    void* out_bf16,
    int64_t out_stride_t,
    int64_t out_stride_c,
    int B,
    int C,
    int D,
    void* stream_ptr
) {
    if (B <= 0 || C <= 0 || D <= 0) return 0;
    if ((D & 7) != 0) return -1;
    if ((reinterpret_cast<uintptr_t>(src_bf16) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(out_bf16) & 15u) != 0u ||
        (src_stride_t & 7) != 0 ||
        (out_stride_t & 7) != 0 ||
        (out_stride_c & 7) != 0) {
        return -2;
    }
    const int gy = (B > 65535) ? 65535 : B;
    dim3 grid(C, gy);
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    gather_bf16_rows_2d_kernel<<<grid, 64, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(src_bf16), src_stride_t, total_k,
        idx_i32, idx_stride_t, idx_stride_c, lens_i32,
        reinterpret_cast<uint16_t*>(out_bf16), out_stride_t, out_stride_c,
        B, C, D
    );
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_sparse_mla_softmax_bf16(
    void* scores_bf16,
    int64_t sc_stride_t,
    int64_t sc_stride_h,
    const int32_t* idx_i32,
    int64_t idx_stride_t,
    int64_t idx_stride_c,
    const int32_t* lens_i32,
    const float* sink_f32,
    float* max_out_f32,
    int64_t st_stride_t,
    int64_t st_stride_h,
    float* lse_out_f32,
    int B,
    int H,
    int C,
    int total_k,
    float scale,
    void* stream_ptr
) {
    if (B <= 0 || H <= 0 || C <= 0) return 0;
    if (H > 65535) return -1;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    const bool can_vec8 = ((reinterpret_cast<uintptr_t>(scores_bf16) & 15u) == 0u) &&
                          ((sc_stride_t & 7) == 0) &&
                          ((sc_stride_h & 7) == 0) &&
                          ((C & 7) == 0);
    if (can_vec8 && C <= 512) {
        if (B >= 768) {
            sparse_mla_softmax_vec8_le512_kernel<8, 1><<<dim3(B, 1), 256, 0, stream>>>(
                reinterpret_cast<uint16_t*>(scores_bf16), sc_stride_t, sc_stride_h,
                idx_i32, idx_stride_t, idx_stride_c, lens_i32, sink_f32,
                max_out_f32, st_stride_t, st_stride_h, lse_out_f32,
                B, H, C, total_k, scale
            );
        } else if (B >= 256) {
            sparse_mla_softmax_vec8_le512_kernel<4, 1><<<dim3(B, 1), 128, 0, stream>>>(
                reinterpret_cast<uint16_t*>(scores_bf16), sc_stride_t, sc_stride_h,
                idx_i32, idx_stride_t, idx_stride_c, lens_i32, sink_f32,
                max_out_f32, st_stride_t, st_stride_h, lse_out_f32,
                B, H, C, total_k, scale
            );
        } else {
            sparse_mla_softmax_vec8_le512_kernel<4, 0><<<dim3(B, (H + 3) / 4), 128, 0, stream>>>(
                reinterpret_cast<uint16_t*>(scores_bf16), sc_stride_t, sc_stride_h,
                idx_i32, idx_stride_t, idx_stride_c, lens_i32, sink_f32,
                max_out_f32, st_stride_t, st_stride_h, lse_out_f32,
                B, H, C, total_k, scale
            );
        }
    } else if (can_vec8 && C <= 768) {
        if (B >= 256) {
            sparse_mla_softmax_vec8_le768_kernel<4, 1><<<dim3(B, 1), 128, 0, stream>>>(
                reinterpret_cast<uint16_t*>(scores_bf16), sc_stride_t, sc_stride_h,
                idx_i32, idx_stride_t, idx_stride_c, lens_i32, sink_f32,
                max_out_f32, st_stride_t, st_stride_h, lse_out_f32,
                B, H, C, total_k, scale
            );
        } else {
            sparse_mla_softmax_vec8_le768_kernel<4, 0><<<dim3(B, (H + 3) / 4), 128, 0, stream>>>(
                reinterpret_cast<uint16_t*>(scores_bf16), sc_stride_t, sc_stride_h,
                idx_i32, idx_stride_t, idx_stride_c, lens_i32, sink_f32,
                max_out_f32, st_stride_t, st_stride_h, lse_out_f32,
                B, H, C, total_k, scale
            );
        }
    } else if (can_vec8) {
        sparse_mla_softmax_vec8_gt512_kernel<<<dim3(B, (H + 7) / 8), 256, 0, stream>>>(
            reinterpret_cast<uint16_t*>(scores_bf16), sc_stride_t, sc_stride_h,
            idx_i32, idx_stride_t, idx_stride_c, lens_i32, sink_f32,
            max_out_f32, st_stride_t, st_stride_h, lse_out_f32,
            B, H, C, total_k, scale
        );
    } else {
        sparse_mla_softmax_scalar_kernel<<<dim3(B, (H + 3) / 4), 128, 0, stream>>>(
            reinterpret_cast<uint16_t*>(scores_bf16), sc_stride_t, sc_stride_h,
            idx_i32, idx_stride_t, idx_stride_c, lens_i32, sink_f32,
            max_out_f32, st_stride_t, st_stride_h, lse_out_f32,
            B, H, C, total_k, scale
        );
    }
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_fast_topk_f32(
    const float* scores_f32,
    int64_t sc_stride_r,
    const int32_t* end_i32,
    const int32_t* offset_i32,
    int32_t* out_idx_i32,
    int64_t idx_stride_r,
    float* out_val_f32,
    int64_t val_stride_r,
    int R,
    int N,
    int k,
    int32_t idx_oob_fill,
    float val_oob_fill,
    void* stream_ptr
) {
    if (R <= 0 || k <= 0) return 0;
    if (N < 0) return -1;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    fast_topk_f32_kernel<<<R, 256, 0, stream>>>(
        scores_f32, sc_stride_r, end_i32, offset_i32,
        out_idx_i32, idx_stride_r, out_val_f32, val_stride_r,
        R, N, k, idx_oob_fill, val_oob_fill
    );
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_ep_combine_scatter_add_bf16_fast(
    const void* x_bf16,
    int64_t x_s0,
    const int64_t* mine_tok,
    int32_t* work_i32,
    void* partial_bf16,
    int M,
    int N_tok,
    int H,
    void* stream_ptr
) {
    if (N_tok <= 0 || H <= 0) return 0;
    if (work_i32 == nullptr || partial_bf16 == nullptr) return -1;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    musaError_t err = musaMemsetAsync(work_i32, 0, static_cast<size_t>(N_tok + 1) * sizeof(int32_t), stream);
    if (err != musaSuccess) return static_cast<int>(err);

    int32_t* tok_cnt = work_i32;
    int32_t* overflow_flag = work_i32 + N_tok;
    int32_t* tok_rows = work_i32 + N_tok + 1;

    if (M > 0) {
        int c_blocks = (M + 255) / 256;
        if (c_blocks > 4096) c_blocks = 4096;
        ep_combine_bucket_count_kernel<<<c_blocks, 256, 0, stream>>>(
            mine_tok, tok_cnt, overflow_flag, tok_rows, M, N_tok
        );
        err = musaGetLastError();
        if (err != musaSuccess) return static_cast<int>(err);
    }

    const bool can_vec8 = ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(partial_bf16) & 15u) == 0u) &&
                          ((x_s0 & 7) == 0) &&
                          ((H & 7) == 0);
    if (can_vec8) {
        const int v_cols = H >> 3;
        dim3 grid(N_tok, (v_cols + 255) / 256);
        ep_combine_bucket_gather_sum_bf16_kernel<1><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(x_bf16), x_s0,
            tok_cnt, tok_rows, reinterpret_cast<uint16_t*>(partial_bf16), N_tok, H
        );
    } else {
        dim3 grid(N_tok, (H + 255) / 256);
        ep_combine_bucket_gather_sum_bf16_kernel<0><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(x_bf16), x_s0,
            tok_cnt, tok_rows, reinterpret_cast<uint16_t*>(partial_bf16), N_tok, H
        );
    }
    err = musaGetLastError();
    if (err != musaSuccess) return static_cast<int>(err);

    if (M > 0) {
        const int f_blocks = (N_tok < 4096) ? N_tok : 4096;
        ep_combine_overflow_fixup_bf16_kernel<<<f_blocks, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(x_bf16), x_s0,
            mine_tok, tok_cnt, overflow_flag,
            reinterpret_cast<uint16_t*>(partial_bf16), M, N_tok, H
        );
        err = musaGetLastError();
        if (err != musaSuccess) return static_cast<int>(err);
    }
    return 0;
}

int mp31_dequant_fp8_transpose01_bf16(
    const void* q_in, int64_t q_st, int64_t q_sh,
    const void* sf_in, int64_t sf_st_bytes, int64_t sf_sh_bytes,
    void* out_bf16,
    int T, int H, int D, void* stream_ptr
) {
    if (T <= 0 || H <= 0 || D <= 0) return 0;
    if ((D & 31) != 0 || H > 65535) return -1;
    if (((reinterpret_cast<uintptr_t>(q_in) & 7u) != 0u) ||
        ((q_st & 7) != 0) || ((q_sh & 7) != 0) ||
        ((reinterpret_cast<uintptr_t>(out_bf16) & 15u) != 0u)) {
        return -1;
    }
    const int n_vec = D >> 3;
    const int thr = (n_vec < 256) ? n_vec : 256;
    const int d_blocks = (n_vec + thr - 1) / thr;
    if (d_blocks > 65535) return -1;
    dim3 grid(T, H, d_blocks);
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    dequant_fp8_transpose01_bf16_kernel<<<grid, thr, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(q_in), q_st, q_sh,
        reinterpret_cast<const uint8_t*>(sf_in), sf_st_bytes, sf_sh_bytes,
        reinterpret_cast<uint16_t*>(out_bf16),
        T, H, D
    );
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_transpose01_cast_fp8_ue8m0(
    const void* in_bf16,
    void* out_q, int64_t q_st, int64_t q_sh,
    void* out_sf, int64_t sf_st, int64_t sf_sh, int64_t sf_sb,
    int T, int H, int D, float amax_min, void* stream_ptr
) {
    if (T <= 0 || H <= 0 || D <= 0) return 0;
    if ((D & 127) != 0 || H > 65535 || (D >> 7) > 65535) return -1;
    if (((reinterpret_cast<uintptr_t>(in_bf16) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(out_q) & 7u) != 0u) ||
        ((q_st & 7) != 0) || ((q_sh & 7) != 0) ||
        ((reinterpret_cast<uintptr_t>(out_sf) & 3u) != 0u)) {
        return -1;
    }
    dim3 grid((T + 15) / 16, H, D >> 7);
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    transpose01_cast_fp8_ue8m0_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(in_bf16),
        reinterpret_cast<uint8_t*>(out_q), q_st, q_sh,
        reinterpret_cast<int32_t*>(out_sf), sf_st, sf_sh, sf_sb,
        T, H, D, amax_min
    );
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_fp8_einsum_decode(
    const void* aq, int64_t aq_st, int64_t aq_sh,
    const void* asf, int64_t asf_st, int64_t asf_sh, int64_t asf_sk, int asf_is_i32,
    const void* bq, int64_t bq_sh, int64_t bq_sd,
    const void* bsf, int64_t bsf_sh, int64_t bsf_sd, int64_t bsf_sk, int bsf_is_i32,
    void* oq, int64_t oq_st, int64_t oq_sh,
    void* osf, int64_t osf_st, int64_t osf_sh,
    int T, int H, int R, int D, float amax_min, void* stream_ptr
) {
    if (T <= 0 || H <= 0) return 0;
    if (R != 512 || D != 128 || H > 65535 || T > 65535) return -1;
    if (((reinterpret_cast<uintptr_t>(aq) & 1u) != 0u) ||
        ((aq_st & 1) != 0) || ((aq_sh & 1) != 0) ||
        ((reinterpret_cast<uintptr_t>(bq) & 15u) != 0u) ||
        ((bq_sh & 15) != 0) || ((bq_sd & 15) != 0) ||
        ((reinterpret_cast<uintptr_t>(osf) & 3u) != 0u) ||
        (asf_is_i32 && ((reinterpret_cast<uintptr_t>(asf) & 3u) != 0u)) ||
        (bsf_is_i32 && ((reinterpret_cast<uintptr_t>(bsf) & 3u) != 0u))) {
        return -2;
    }
    dim3 grid(H, T);
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    fp8_einsum_decode_d128_r512_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(aq), aq_st, aq_sh,
        reinterpret_cast<const uint8_t*>(asf), asf_st, asf_sh, asf_sk, asf_is_i32,
        reinterpret_cast<const uint8_t*>(bq), bq_sh, bq_sd,
        reinterpret_cast<const uint8_t*>(bsf), bsf_sh, bsf_sd, bsf_sk, bsf_is_i32,
        reinterpret_cast<uint8_t*>(oq), oq_st, oq_sh,
        reinterpret_cast<int32_t*>(osf), osf_st, osf_sh,
        T, H, amax_min
    );
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_dequant_mxfp4_active_fp8_swar112(
    const void* bq_u8,
    const void* bsf_u8,
    const int32_t* psum_i32,
    void* out_fp8,
    int M_max,
    int E,
    int N,
    int K,
    int64_t bq_stride_e,
    int64_t bq_stride_n,
    int64_t bsf_stride_e,
    int64_t bsf_stride_n,
    int64_t bsf_stride_k,
    int bsf_is_i32,
    int64_t out_stride_e,
    int64_t out_stride_n,
    void* stream_ptr
) {
    if (M_max <= 0 || E <= 0 || N <= 0 || K <= 0) return 0;
    if (E > 128 || (K & 31) != 0) return -1;
    if ((reinterpret_cast<uintptr_t>(bq_u8) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(out_fp8) & 15u) != 0u ||
        (bq_stride_e & 15) != 0 ||
        (bq_stride_n & 15) != 0 ||
        (out_stride_e & 15) != 0 ||
        (out_stride_n & 15) != 0 ||
        (bsf_is_i32 && (reinterpret_cast<uintptr_t>(bsf_u8) & 3u) != 0u)) {
        return -2;
    }
    const int num_blks_c = K >> 5;
    const uint64_t max_total_blks = static_cast<uint64_t>(E) * static_cast<uint64_t>(N) * static_cast<uint64_t>(num_blks_c);
    if (max_total_blks > 0xFFFFFFFFull) return -1;

    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    dequant_mxfp4_active_fp8_swar112_kernel<<<360, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(bq_u8),
        reinterpret_cast<const uint8_t*>(bsf_u8),
        psum_i32,
        reinterpret_cast<uint8_t*>(out_fp8),
        M_max, E, N, num_blks_c,
        bq_stride_e, bq_stride_n,
        bsf_stride_e, bsf_stride_n, bsf_stride_k, bsf_is_i32,
        out_stride_e, out_stride_n
    );
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_rescale_active_fp8_gk32_to_blk128(
    const void* aq_fp8,
    int64_t aq_stride_m,
    const void* asf_u8,
    int64_t asf_stride_m,
    int64_t asf_stride_k,
    int asf_is_i32,
    const int32_t* psum_i32,
    int E,
    int M_max,
    int K,
    void* out_fp8,
    void* blk_sc_f32,
    float w_inv_scale,
    void* stream_ptr
) {
    if (M_max <= 0 || E <= 0 || K <= 0) return 0;
    const int k_blk_groups = ((K >> 7) + 7) / 8;
    if ((K & 127) != 0 || M_max > 65535 || k_blk_groups > 65535) return -1;
    if ((reinterpret_cast<uintptr_t>(aq_fp8) & 3u) != 0u ||
        (aq_stride_m & 3) != 0 ||
        (reinterpret_cast<uintptr_t>(out_fp8) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(blk_sc_f32) & 3u) != 0u ||
        (asf_is_i32 && (reinterpret_cast<uintptr_t>(asf_u8) & 3u) != 0u)) {
        return -2;
    }

    dim3 grid(M_max, k_blk_groups);
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    rescale_active_fp8_gk32_to_blk128_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(aq_fp8), aq_stride_m,
        reinterpret_cast<const uint8_t*>(asf_u8), asf_stride_m, asf_stride_k, asf_is_i32,
        psum_i32, E, M_max, K,
        reinterpret_cast<uint8_t*>(out_fp8),
        reinterpret_cast<float*>(blk_sc_f32),
        w_inv_scale
    );
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_prepare_v4_decode_metadata(
    const void* seqlens_q,
    const void* seqlens_k,
    const void* cu_seqlens_q,
    const void* block_tables_in,
    const void* block_tables_offsets,
    const void* state_block_idx_in,
    const void* is_placeholder,
    void* positions,
    void* valid_token_mask,
    void* gate_force_random,
    void* fix_routing_mask,
    void* context_lens,
    void* klen, int64_t klen_s0,
    void* kv_ca_index_offset_len, int64_t kv_ca_s0, int64_t kv_ca_s1,
    void* kv_swa_index_offset_len, int64_t kv_swa_s0,
    void* slot_mapping_store_swa,
    void* query_indices,
    void* state_block_idx_out,
    void* positions_c, int64_t pos_ca_s0,
    void* slot_mapping_store_ca, int64_t slot_ca_s0,
    int n_seq, int total_q, int max_seqlen_q, int max_num_blocks,
    int window_size, int swa_block_size, int block_size, int force_load_balance,
    int num_ca, const int* ca_ratios_ptr,
    int num_dense, const int* dense_ratios_ptr,
    int num_sparse, const int* sparse_ratios_ptr,
    void* stream_ptr
) {
    if (n_seq <= 0 || total_q <= 0 || max_seqlen_q <= 0) return 0;
    if (num_ca < 0 || num_ca > 8 || num_dense < 0 || num_dense > 8 || num_sparse < 0 || num_sparse > 8) return -1;
    if (window_size <= 0 || swa_block_size <= 0 || block_size <= 0) return -1;
    Mp31RatioSpec ca_spec = {};
    Mp31RatioSpec dense_spec = {};
    Mp31RatioSpec sparse_spec = {};
    ca_spec.count = num_ca;
    for (int i = 0; i < num_ca; ++i) {
        const int r = ca_ratios_ptr[i];
        if (r <= 0 || (block_size % r) != 0) return -1;
        ca_spec.ratios[i] = r;
        ca_spec.cbs[i] = block_size / r;
    }
    dense_spec.count = num_dense;
    for (int i = 0; i < num_dense; ++i) {
        const int r = dense_ratios_ptr[i];
        if (r <= 0 || (block_size % r) != 0) return -1;
        dense_spec.ratios[i] = r;
        dense_spec.cbs[i] = block_size / r;
    }
    sparse_spec.count = num_sparse;
    for (int i = 0; i < num_sparse; ++i) {
        const int r = sparse_ratios_ptr[i];
        if (r <= 0) return -1;
        sparse_spec.ratios[i] = r;
        sparse_spec.cbs[i] = 1;
    }
    const int threads = (max_seqlen_q <= 32) ? 32 : ((max_seqlen_q <= 128) ? 128 : 256);
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    prepare_v4_decode_metadata_kernel<<<n_seq, threads, 0, stream>>>(
        reinterpret_cast<const int32_t*>(seqlens_q),
        reinterpret_cast<const int32_t*>(seqlens_k),
        reinterpret_cast<const int32_t*>(cu_seqlens_q),
        reinterpret_cast<const int32_t*>(block_tables_in),
        reinterpret_cast<const int32_t*>(block_tables_offsets),
        reinterpret_cast<const int32_t*>(state_block_idx_in),
        reinterpret_cast<const uint8_t*>(is_placeholder),
        reinterpret_cast<int32_t*>(positions),
        reinterpret_cast<uint8_t*>(valid_token_mask),
        reinterpret_cast<uint8_t*>(gate_force_random),
        reinterpret_cast<uint8_t*>(fix_routing_mask),
        reinterpret_cast<int32_t*>(context_lens),
        reinterpret_cast<int32_t*>(klen), klen_s0,
        reinterpret_cast<int32_t*>(kv_ca_index_offset_len), kv_ca_s0, kv_ca_s1,
        reinterpret_cast<int32_t*>(kv_swa_index_offset_len), kv_swa_s0,
        reinterpret_cast<int32_t*>(slot_mapping_store_swa),
        reinterpret_cast<int32_t*>(query_indices),
        reinterpret_cast<int32_t*>(state_block_idx_out),
        reinterpret_cast<int32_t*>(positions_c), pos_ca_s0,
        reinterpret_cast<int32_t*>(slot_mapping_store_ca), slot_ca_s0,
        n_seq, total_q, max_num_blocks, window_size, swa_block_size, force_load_balance,
        ca_spec, dense_spec, sparse_spec
    );
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_copy_block_tables(
    const void* seqlens_q,
    const void* cu_seqlens_q,
    const void* block_tables_in,
    const void* block_tables_offsets,
    void* block_tables_out,
    int64_t bt_out_s0,
    int n_seq,
    int max_seqlen_q,
    int max_num_blocks,
    int total_q,
    int total_blocks,
    void* stream_ptr
) {
    if (n_seq <= 0 || max_seqlen_q <= 0 || max_num_blocks <= 0 || total_q <= 0 || total_blocks <= 0) return 0;
    const int threads = (max_num_blocks <= 64) ? 64 : ((max_num_blocks <= 128) ? 128 : 256);
    dim3 grid(n_seq, max_seqlen_q);
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    copy_block_tables_kernel<<<grid, threads, 0, stream>>>(
        reinterpret_cast<const int32_t*>(seqlens_q),
        reinterpret_cast<const int32_t*>(cu_seqlens_q),
        reinterpret_cast<const int32_t*>(block_tables_in),
        reinterpret_cast<const int32_t*>(block_tables_offsets),
        reinterpret_cast<int32_t*>(block_tables_out),
        bt_out_s0, n_seq, max_num_blocks, total_q, total_blocks
    );
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_fused_sample_greedy_fast(
    const void* logits, int64_t logits_s0,
    const void* temperatures,
    const void* top_ps,
    const void* top_ks,
    void* logprobs, int64_t logprobs_s0,
    void* candidate_token_ids,
    void* lse_workspace, int64_t lse_s0,
    void* bad_flag,
    int B, int V,
    int is_bf16_logits, int is_bf16_logprobs, int do_sample,
    void* stream_ptr
) {
    if (B <= 0 || V <= 0) return 0;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    musaError_t err = musaMemsetAsync(bad_flag, 0, sizeof(int32_t), stream);
    if (err != musaSuccess) return static_cast<int>(err);
    if (V >= 4096) {
        fused_sample_greedy_fast_kernel<512><<<B, 512, 0, stream>>>(
            logits, logits_s0,
            reinterpret_cast<const float*>(temperatures),
            reinterpret_cast<const float*>(top_ps),
            reinterpret_cast<const int32_t*>(top_ks),
            logprobs, logprobs_s0,
            reinterpret_cast<int32_t*>(candidate_token_ids),
            reinterpret_cast<float*>(lse_workspace), lse_s0,
            reinterpret_cast<int32_t*>(bad_flag),
            B, V, is_bf16_logits, is_bf16_logprobs, do_sample
        );
    } else {
        fused_sample_greedy_fast_kernel<256><<<B, 256, 0, stream>>>(
            logits, logits_s0,
            reinterpret_cast<const float*>(temperatures),
            reinterpret_cast<const float*>(top_ps),
            reinterpret_cast<const int32_t*>(top_ks),
            logprobs, logprobs_s0,
            reinterpret_cast<int32_t*>(candidate_token_ids),
            reinterpret_cast<float*>(lse_workspace), lse_s0,
            reinterpret_cast<int32_t*>(bad_flag),
            B, V, is_bf16_logits, is_bf16_logprobs, do_sample
        );
    }
    err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_prepare_verification_metadata(
    const void* ftp,
    const void* seqlen_q,
    void* row_to_req,
    void* local_step,
    void* is_verify,
    int req_cnt,
    int total_q,
    void* stream_ptr
) {
    if (req_cnt <= 0 || total_q <= 0) return 0;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    prepare_verification_metadata_kernel<<<req_cnt, 64, 0, stream>>>(
        reinterpret_cast<const int32_t*>(ftp),
        reinterpret_cast<const int32_t*>(seqlen_q),
        reinterpret_cast<int32_t*>(row_to_req),
        reinterpret_cast<int32_t*>(local_step),
        reinterpret_cast<uint8_t*>(is_verify),
        req_cnt, total_q
    );
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_expand_sampling_params(
    const void* temperatures,
    const void* top_ps,
    const void* top_ks,
    const void* sample_positions,
    const void* seq_seeds,
    const void* row_to_req,
    const void* local_step,
    void* temperatures_q,
    void* top_ps_q,
    void* top_ks_q,
    void* sample_positions_q,
    void* seq_seeds_q,
    int total_q,
    int req_cnt,
    int hash_mul,
    void* stream_ptr
) {
    if (total_q <= 0 || req_cnt <= 0) return 0;
    const int threads = 128;
    const int blocks = (total_q + threads - 1) / threads;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    expand_sampling_params_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const float*>(temperatures),
        reinterpret_cast<const float*>(top_ps),
        reinterpret_cast<const int32_t*>(top_ks),
        reinterpret_cast<const int32_t*>(sample_positions),
        reinterpret_cast<const uint64_t*>(seq_seeds),
        reinterpret_cast<const int32_t*>(row_to_req),
        reinterpret_cast<const int32_t*>(local_step),
        reinterpret_cast<float*>(temperatures_q),
        reinterpret_cast<float*>(top_ps_q),
        reinterpret_cast<int32_t*>(top_ks_q),
        reinterpret_cast<int32_t*>(sample_positions_q),
        reinterpret_cast<uint64_t*>(seq_seeds_q),
        total_q, req_cnt, hash_mul
    );
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_map_lookup(
    const void* key, int64_t key_s0,
    const void* value, int64_t val_s0,
    const void* query, int64_t query_s0,
    void* out, int64_t out_s0,
    int rows, int width,
    int mode_by_key, int val_kind, int key_is_i64, int q_is_i64,
    void* stream_ptr
) {
    if (rows <= 0) return 0;
    if (val_kind < 0 || val_kind > 4) return -1;
    if (mode_by_key && val_kind > 2) return -1;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    if (!mode_by_key) {
        const int threads = 128;
        const int blocks = (rows + threads - 1) / threads;
        map_lookup_by_index_kernel<<<blocks, threads, 0, stream>>>(
            value, val_s0, query, query_s0, out, out_s0,
            rows, width, val_kind, q_is_i64
        );
    } else {
        if (width <= 64) {
            map_lookup_by_key_kernel<64><<<rows, 64, 0, stream>>>(
                key, key_s0, value, val_s0, query, query_s0, out, out_s0,
                rows, width, val_kind, key_is_i64, q_is_i64
            );
        } else {
            map_lookup_by_key_kernel<256><<<rows, 256, 0, stream>>>(
                key, key_s0, value, val_s0, query, query_s0, out, out_s0,
                rows, width, val_kind, key_is_i64, q_is_i64
            );
        }
    }
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_gather_rows_zero_oob(
    const void* x, int64_t x_s0,
    const void* index, int idx_is_i64,
    void* y, int64_t y_s0,
    int64_t N, int64_t M, int64_t D, int elem_bytes,
    void* stream_ptr
) {
    if (M <= 0 || D <= 0) return 0;
    if (elem_bytes <= 0) return -1;
    const int64_t bytes_per_row = D * static_cast<int64_t>(elem_bytes);
    const int64_t x_byte_s0 = x_s0 * static_cast<int64_t>(elem_bytes);
    const int64_t y_byte_s0 = y_s0 * static_cast<int64_t>(elem_bytes);
    if (bytes_per_row > 0x7FFFFFFFLL) return -1;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    const uint8_t* x_u8 = reinterpret_cast<const uint8_t*>(x);
    uint8_t* y_u8 = reinterpret_cast<uint8_t*>(y);

    const bool u32_ok = ((bytes_per_row & 3LL) == 0LL)
        && ((x_byte_s0 & 3LL) == 0LL || N <= 1)
        && ((y_byte_s0 & 3LL) == 0LL || M <= 1)
        && (N <= 0 || (reinterpret_cast<uintptr_t>(x_u8) & 3u) == 0u)
        && ((reinterpret_cast<uintptr_t>(y_u8) & 3u) == 0u);

    if (u32_ok) {
        const int32_t u32_per_row = static_cast<int32_t>(bytes_per_row >> 2);
        const int64_t total = M * static_cast<int64_t>(u32_per_row);
        if (u32_per_row <= 32 && total <= 0x1000000LL) {
            const int threads = 128;
            const int blocks = static_cast<int>((total + threads - 1) / threads);
            gather_rows_zero_oob_linear_u32_kernel<<<blocks, threads, 0, stream>>>(
                x_u8, x_byte_s0, index, idx_is_i64, y_u8, y_byte_s0, N, M, u32_per_row
            );
        } else {
            const int threads = 256;
            const int bx = (u32_per_row + threads - 1) / threads;
            dim3 grid(bx, static_cast<unsigned int>(M));
            gather_rows_zero_oob_2d_u32_kernel<<<grid, threads, 0, stream>>>(
                x_u8, x_byte_s0, index, idx_is_i64, y_u8, y_byte_s0, N, M, u32_per_row
            );
        }
    } else {
        const int32_t bpr = static_cast<int32_t>(bytes_per_row);
        const int threads = (bpr <= 128) ? 128 : 256;
        const int bx = (bpr + threads - 1) / threads;
        dim3 grid(bx, static_cast<unsigned int>(M));
        gather_rows_zero_oob_2d_u8_kernel<<<grid, threads, 0, stream>>>(
            x_u8, x_byte_s0, index, idx_is_i64, y_u8, y_byte_s0, N, M, bpr
        );
    }
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_gather_input_ids_zos(
    const void* fresh_tokens, int64_t fresh_s0,
    const void* prev_sampled_token_ids,
    const void* prev_predict_token_ids, int64_t prev_pred_s0,
    const void* remap,
    const void* seqlens_q,
    const void* cu_seqlens_q,
    void* out_input_ids,
    int n_seq, int max_seqlen_q, int prev_n_seq, int nextn, int total_q,
    void* stream_ptr
) {
    if (n_seq <= 0 || max_seqlen_q <= 0 || total_q <= 0) return 0;
    const int threads = (max_seqlen_q <= 32) ? 32 : ((max_seqlen_q <= 128) ? 128 : 256);
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    gather_input_ids_zos_kernel<<<n_seq, threads, 0, stream>>>(
        reinterpret_cast<const int32_t*>(fresh_tokens), fresh_s0,
        reinterpret_cast<const int32_t*>(prev_sampled_token_ids),
        reinterpret_cast<const int32_t*>(prev_predict_token_ids), prev_pred_s0,
        reinterpret_cast<const int32_t*>(remap),
        reinterpret_cast<const int32_t*>(seqlens_q),
        reinterpret_cast<const int32_t*>(cu_seqlens_q),
        reinterpret_cast<int32_t*>(out_input_ids),
        n_seq, max_seqlen_q, prev_n_seq, nextn, total_q
    );
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_gather_engram_tokens_zos(
    const void* win_compressed, int64_t win_s0,
    const void* curr_fresh, int64_t fresh_s0,
    const void* prev_sampled_token_ids,
    const void* prev_predict_token_ids, int64_t prev_pred_s0,
    const void* prev_num_accepted_tokens,
    const void* remap,
    const void* lookup_table,
    const void* seqlens_q,
    const void* cu_seqlens_q,
    void* out_ngram_token_ids, int64_t out_s0,
    int n_seq, int max_seqlen_q, int max_ngram_size,
    int pad_token, int image_sentinel, int vocab,
    int prev_n_seq, int nextn, int window_size, int total_q,
    void* stream_ptr
) {
    if (n_seq <= 0 || max_seqlen_q <= 0 || max_ngram_size <= 0 || total_q <= 0) return 0;
    const int threads = (max_seqlen_q <= 32) ? 32 : ((max_seqlen_q <= 128) ? 128 : 256);
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    gather_engram_tokens_zos_kernel<<<n_seq, threads, 0, stream>>>(
        reinterpret_cast<const int32_t*>(win_compressed), win_s0,
        reinterpret_cast<const int32_t*>(curr_fresh), fresh_s0,
        reinterpret_cast<const int32_t*>(prev_sampled_token_ids),
        reinterpret_cast<const int32_t*>(prev_predict_token_ids), prev_pred_s0,
        reinterpret_cast<const int32_t*>(prev_num_accepted_tokens),
        reinterpret_cast<const int32_t*>(remap),
        reinterpret_cast<const int32_t*>(lookup_table),
        reinterpret_cast<const int32_t*>(seqlens_q),
        reinterpret_cast<const int32_t*>(cu_seqlens_q),
        reinterpret_cast<int32_t*>(out_ngram_token_ids), out_s0,
        n_seq, max_seqlen_q, max_ngram_size,
        pad_token, image_sentinel, vocab,
        prev_n_seq, nextn, window_size, total_q
    );
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_get_accept_result(
    const void* raw_accept,
    const void* golden,
    const void* draft_token_ids_pool,
    const void* read_rows,
    const void* candidate_token_ids,
    const void* is_verify,
    const void* ftp,
    const void* row_to_req,
    void* token_ids_out,
    void* accept_out,
    void* is_final_out,
    int total_q,
    int has_golden,
    void* stream_ptr
) {
    if (total_q <= 0) return 0;
    const int threads = 64;
    const int blocks = (total_q + threads - 1) / threads;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    get_accept_result_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(raw_accept),
        reinterpret_cast<const int32_t*>(golden),
        reinterpret_cast<const int32_t*>(draft_token_ids_pool),
        reinterpret_cast<const int32_t*>(read_rows),
        reinterpret_cast<const int32_t*>(candidate_token_ids),
        reinterpret_cast<const uint8_t*>(is_verify),
        reinterpret_cast<const int32_t*>(ftp),
        reinterpret_cast<const int32_t*>(row_to_req),
        reinterpret_cast<int32_t*>(token_ids_out),
        reinterpret_cast<uint8_t*>(accept_out),
        reinterpret_cast<uint8_t*>(is_final_out),
        total_q, has_golden
    );
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_fused_sample_general(
    const void* logits, int64_t logits_s0,
    const void* temperatures,
    const void* top_ps,
    const void* top_ks,
    const void* sample_positions,
    const void* seq_seeds,
    const void* is_verify,
    void* logprobs_out, int64_t logprobs_s0,
    void* candidate_token_ids,
    const void* last_nextn_token_logprobs, int64_t draft_lp_s0,
    const void* mtp_info_read_rows,
    const void* last_next_n_token_ids,
    void* accept_result_verify,
    void* draft_selected_logprobs,
    void* accept_probs,
    void* lse_workspace, int64_t lse_s0,
    int64_t seed_offset,
    float draft_prob_penalty,
    int B,
    int V,
    int pool_rows,
    int is_bf16_logits,
    int do_sample,
    int do_reject_sampling,
    void* stream_ptr
) {
    if (B <= 0 || V <= 0) return 0;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    fused_sample_general_kernel<256><<<B, 256, 0, stream>>>(
        logits, logits_s0,
        reinterpret_cast<const float*>(temperatures),
        reinterpret_cast<const float*>(top_ps),
        reinterpret_cast<const int32_t*>(top_ks),
        reinterpret_cast<const int32_t*>(sample_positions),
        reinterpret_cast<const uint64_t*>(seq_seeds),
        reinterpret_cast<const uint8_t*>(is_verify),
        reinterpret_cast<float*>(logprobs_out), logprobs_s0,
        reinterpret_cast<int32_t*>(candidate_token_ids),
        reinterpret_cast<const float*>(last_nextn_token_logprobs), draft_lp_s0,
        reinterpret_cast<const int32_t*>(mtp_info_read_rows),
        reinterpret_cast<const int32_t*>(last_next_n_token_ids),
        reinterpret_cast<uint8_t*>(accept_result_verify),
        reinterpret_cast<float*>(draft_selected_logprobs),
        reinterpret_cast<float*>(accept_probs),
        reinterpret_cast<float*>(lse_workspace), lse_s0,
        seed_offset, draft_prob_penalty,
        B, V, pool_rows, is_bf16_logits, do_sample, do_reject_sampling
    );
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_store_mtp_info(
    const void* write_slots,
    const void* token_ids,
    const void* logprobs,
    const void* logprobs_index,
    const void* confidence,
    void* token_ids_pool,
    void* logprobs_pool,
    void* logprobs_index_pool,
    void* confidence_pool,
    int req_cnt,
    int nextn,
    int vocab_size,
    int pool_rows,
    int has_index,
    int has_confidence,
    void* stream_ptr
) {
    if (req_cnt <= 0 || nextn <= 0 || vocab_size <= 0) return 0;
    dim3 grid(req_cnt, nextn);
    const int threads = (vocab_size <= 64) ? 64 : 256;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    store_mtp_info_kernel<<<grid, threads, 0, stream>>>(
        reinterpret_cast<const int32_t*>(write_slots),
        reinterpret_cast<const int32_t*>(token_ids),
        reinterpret_cast<const float*>(logprobs),
        reinterpret_cast<const int32_t*>(logprobs_index),
        reinterpret_cast<const float*>(confidence),
        reinterpret_cast<int32_t*>(token_ids_pool),
        reinterpret_cast<float*>(logprobs_pool),
        reinterpret_cast<int32_t*>(logprobs_index_pool),
        reinterpret_cast<float*>(confidence_pool),
        req_cnt, nextn, vocab_size, pool_rows, has_index, has_confidence
    );
    musaError_t err = musaGetLastError();
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

int mp31_finalize_verification(
    const void* effective_accept,
    const void* is_final,
    const void* effective_token_ids,
    const void* token_logprobs,
    const void* sum_smaller_probs,
    const void* top_logprobs, int64_t top_lp_s0,
    const void* top_token_ids, int64_t top_ids_s0,
    const void* ftp,
    const void* seqlen_q,
    const void* row_to_req,
    const void* is_verify,
    const void* accept_probs,
    const void* confidence_pool,
    const void* mtp_info_read_rows,
    const void* stop_token_ids, int64_t stop_ids_s0,
    void* last_valid_offset,
    void* num_generated_tokens,
    void* num_verified_tokens,
    void* batch_confidence_error,
    void* emitted_stop_token,
    void* sampled_token_ids,
    void* sampled_token_logprobs,
    void* sampled_ssp,
    void* sampled_top_lp, int64_t s_top_lp_s0,
    void* sampled_top_ids, int64_t s_top_ids_s0,
    void* verified_token_ids,
    void* verified_token_logprobs,
    void* verified_ssp,
    void* verified_top_lp, int64_t v_top_lp_s0,
    void* verified_top_ids, int64_t v_top_ids_s0,
    int req_cnt,
    int total_q,
    int num_steps,
    int topk_n,
    int num_stop_tokens,
    int pool_rows,
    int has_ssp,
    int has_confidence,
    void* stream_ptr
) {
    if (req_cnt <= 0 || total_q <= 0) return 0;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    musaError_t err = musaSuccess;
    if (num_steps > 0) {
        err = musaMemsetAsync(num_generated_tokens, 0, static_cast<size_t>(num_steps) * sizeof(int32_t), stream);
        if (err != musaSuccess) return static_cast<int>(err);
        err = musaMemsetAsync(num_verified_tokens, 0, static_cast<size_t>(num_steps) * sizeof(int32_t), stream);
        if (err != musaSuccess) return static_cast<int>(err);
    }
    err = musaMemsetAsync(batch_confidence_error, 0, sizeof(float), stream);
    if (err != musaSuccess) return static_cast<int>(err);

    finalize_verification_req_kernel<<<req_cnt, 64, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(effective_accept),
        reinterpret_cast<const uint8_t*>(is_final),
        reinterpret_cast<const int32_t*>(effective_token_ids),
        reinterpret_cast<const float*>(token_logprobs),
        reinterpret_cast<const float*>(sum_smaller_probs),
        reinterpret_cast<const float*>(top_logprobs), top_lp_s0,
        reinterpret_cast<const int32_t*>(top_token_ids), top_ids_s0,
        reinterpret_cast<const int32_t*>(ftp),
        reinterpret_cast<const int32_t*>(seqlen_q),
        reinterpret_cast<const int32_t*>(stop_token_ids), stop_ids_s0,
        reinterpret_cast<int32_t*>(last_valid_offset),
        reinterpret_cast<uint8_t*>(emitted_stop_token),
        reinterpret_cast<int32_t*>(sampled_token_ids),
        reinterpret_cast<float*>(sampled_token_logprobs),
        reinterpret_cast<float*>(sampled_ssp),
        reinterpret_cast<float*>(sampled_top_lp), s_top_lp_s0,
        reinterpret_cast<int32_t*>(sampled_top_ids), s_top_ids_s0,
        req_cnt, total_q, topk_n, num_stop_tokens, has_ssp, has_confidence
    );
    err = musaGetLastError();
    if (err != musaSuccess) return static_cast<int>(err);

    const int row_threads = 256;
    const int row_blocks = (total_q + row_threads - 1) / row_threads;
    finalize_verification_row_kernel<<<row_blocks, row_threads, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(effective_accept),
        reinterpret_cast<const int32_t*>(effective_token_ids),
        reinterpret_cast<const float*>(token_logprobs),
        reinterpret_cast<const float*>(sum_smaller_probs),
        reinterpret_cast<const int32_t*>(ftp),
        reinterpret_cast<const int32_t*>(row_to_req),
        reinterpret_cast<const uint8_t*>(is_verify),
        reinterpret_cast<const float*>(accept_probs),
        reinterpret_cast<const float*>(confidence_pool),
        reinterpret_cast<const int32_t*>(mtp_info_read_rows),
        reinterpret_cast<int32_t*>(num_generated_tokens),
        reinterpret_cast<int32_t*>(num_verified_tokens),
        reinterpret_cast<float*>(batch_confidence_error),
        reinterpret_cast<int32_t*>(verified_token_ids),
        reinterpret_cast<float*>(verified_token_logprobs),
        reinterpret_cast<float*>(verified_ssp),
        total_q, req_cnt, num_steps, pool_rows, has_ssp, has_confidence
    );
    err = musaGetLastError();
    if (err != musaSuccess) return static_cast<int>(err);

    if (topk_n > 0) {
        const int t_threads = (topk_n <= 64) ? 64 : 256;
        dim3 t_grid((topk_n + t_threads - 1) / t_threads, total_q);
        finalize_verification_top_kernel<<<t_grid, t_threads, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(effective_accept),
            reinterpret_cast<const float*>(top_logprobs), top_lp_s0,
            reinterpret_cast<const int32_t*>(top_token_ids), top_ids_s0,
            reinterpret_cast<float*>(verified_top_lp), v_top_lp_s0,
            reinterpret_cast<int32_t*>(verified_top_ids), v_top_ids_s0,
            total_q, topk_n
        );
        err = musaGetLastError();
    }
    return (err == musaSuccess) ? 0 : static_cast<int>(err);
}

}  // extern "C"
