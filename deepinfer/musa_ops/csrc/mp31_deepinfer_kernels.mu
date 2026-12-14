// Native MP31 (MTT S5000) kernels for DeepInfer:
//   1. mp31_dequant_fp4_bf16      : fast coalesced FP4 (E2M1 + UE8M0) -> BF16
//   2. mp31_dequant_fp8_bf16      : fast coalesced FP8 (E4M3FN + UE8M0) -> BF16
//   3. mp31_m_grouped_mxfp4_gemv  : GPU-binary-search psum grouped MXFP4 GEMV (zero host sync)
//   4. mp31_fp8_block_gemv        : block-scaled FP8 GEMV without BF16 weight materialization

#include <musa_runtime.h>
#include <musa_bf16.h>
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

__device__ __forceinline__ float dot8_fp4_fp8_lut(
    uint32_t w_fp4,
    const float2* __restrict__ lut_fp4,
    const float* __restrict__ lut_e4m3,
    uint32_t a0,
    uint32_t a1
) {
    const float2 w0 = lut_fp4[(w_fp4      ) & 0xFFu];
    const float2 w1 = lut_fp4[(w_fp4 >>  8) & 0xFFu];
    const float2 w2 = lut_fp4[(w_fp4 >> 16) & 0xFFu];
    const float2 w3 = lut_fp4[(w_fp4 >> 24) & 0xFFu];
    float acc = w0.x * lut_e4m3[(a0      ) & 0xFFu];
    acc = fmaf(w0.y, lut_e4m3[(a0 >>  8) & 0xFFu], acc);
    acc = fmaf(w1.x, lut_e4m3[(a0 >> 16) & 0xFFu], acc);
    acc = fmaf(w1.y, lut_e4m3[(a0 >> 24) & 0xFFu], acc);
    acc = fmaf(w2.x, lut_e4m3[(a1      ) & 0xFFu], acc);
    acc = fmaf(w2.y, lut_e4m3[(a1 >>  8) & 0xFFu], acc);
    acc = fmaf(w3.x, lut_e4m3[(a1 >> 16) & 0xFFu], acc);
    acc = fmaf(w3.y, lut_e4m3[(a1 >> 24) & 0xFFu], acc);
    return acc;
}

template <int A_IS_FP8>
__global__ void m_grouped_mxfp4_gemv_v2_kernel(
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
    const int total_m = min(__ldg(psum_i32 + E - 1), M);
    if (static_cast<int>(blockIdx.y) >= total_m) return;

    __shared__ float2 lut_fp4[256];
    __shared__ float lut_e4m3[256];
    init_fp4_lut256(lut_fp4, threadIdx.x, 128);
    if constexpr (A_IS_FP8) {
        init_e4m3_lut256(lut_e4m3, threadIdx.x, 128);
    }
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = static_cast<int>(blockIdx.x) * 4 + warp_id;
    if (n >= N) return;

    const int n_blk = K >> 5;
    for (int m = static_cast<int>(blockIdx.y); m < total_m; m += static_cast<int>(gridDim.y)) {
        int lo = 0;
        int hi = E;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (__ldg(psum_i32 + mid) <= m) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (lo >= E) return;
        const int e = lo;

        const uint4* bq_u4_row = reinterpret_cast<const uint4*>(
            bq_u8 + static_cast<int64_t>(e) * bq_stride_e + static_cast<int64_t>(n) * bq_stride_n);
        const uint8_t* bsf_u8_row = bsf_u8 + static_cast<int64_t>(e) * bsf_stride_e + static_cast<int64_t>(n) * bsf_stride_n;
        const int32_t* bsf_i32_row = reinterpret_cast<const int32_t*>(bsf_u8)
            + static_cast<int64_t>(e) * bsf_stride_e + static_cast<int64_t>(n) * bsf_stride_n;

        float acc = 0.0f;
        if constexpr (A_IS_FP8) {
            const uint4* a_u4_row = reinterpret_cast<const uint4*>(
                reinterpret_cast<const uint8_t*>(a_ptr) + static_cast<int64_t>(m) * a_stride_m);
            const uint8_t* asf_u8_row = asf_u8 + static_cast<int64_t>(m) * asf_stride_m;
            const int32_t* asf_i32_row = reinterpret_cast<const int32_t*>(asf_u8) + static_cast<int64_t>(m) * asf_stride_m;
            for (int b = lane; b < n_blk; b += 32) {
                const uint4 a0 = __ldg(a_u4_row + b * 2 + 0);
                const uint4 a1 = __ldg(a_u4_row + b * 2 + 1);
                const uint4 pq = __ldg(bq_u4_row + b);
                const float d = dot8_fp4_fp8_lut(pq.x, lut_fp4, lut_e4m3, a0.x, a0.y)
                              + dot8_fp4_fp8_lut(pq.y, lut_fp4, lut_e4m3, a0.z, a0.w)
                              + dot8_fp4_fp8_lut(pq.z, lut_fp4, lut_e4m3, a1.x, a1.y)
                              + dot8_fp4_fp8_lut(pq.w, lut_fp4, lut_e4m3, a1.z, a1.w);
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
                const uint4 x0 = __ldg(a_u4_row + b * 4 + 0);
                const uint4 x1 = __ldg(a_u4_row + b * 4 + 1);
                const uint4 x2 = __ldg(a_u4_row + b * 4 + 2);
                const uint4 x3 = __ldg(a_u4_row + b * 4 + 3);
                const uint4 pq = __ldg(bq_u4_row + b);
                const float d = dot8_lut_bf16(pq.x, lut_fp4, x0)
                              + dot8_lut_bf16(pq.y, lut_fp4, x1)
                              + dot8_lut_bf16(pq.z, lut_fp4, x2)
                              + dot8_lut_bf16(pq.w, lut_fp4, x3);
                const uint8_t sf_code = bsf_is_i32
                    ? static_cast<uint8_t>((static_cast<uint32_t>(__ldg(bsf_i32_row + static_cast<int64_t>(b >> 2) * bsf_stride_k)) >> ((b & 3) * 8)) & 0xFFu)
                    : __ldg(bsf_u8_row + static_cast<int64_t>(b) * bsf_stride_k);
                acc = fmaf(d, e8m0_to_f32(sf_code), acc);
            }
        }

        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            d_bf16[static_cast<int64_t>(m) * d_stride_m + n] = f32_to_bf16_bits(acc);
        }
    }
}

__device__ __forceinline__ float dot8_fp8_w_bf16(
    const float w0, const float w1, const float w2, const float w3,
    const float w4, const float w5, const float w6, const float w7,
    const uint4 a_u4
) {
    float acc = w0 * __uint_as_float((a_u4.x & 0xFFFFu) << 16);
    acc = fmaf(w1, __uint_as_float( a_u4.x & 0xFFFF0000u), acc);
    acc = fmaf(w2, __uint_as_float((a_u4.y & 0xFFFFu) << 16), acc);
    acc = fmaf(w3, __uint_as_float( a_u4.y & 0xFFFF0000u), acc);
    acc = fmaf(w4, __uint_as_float((a_u4.z & 0xFFFFu) << 16), acc);
    acc = fmaf(w5, __uint_as_float( a_u4.z & 0xFFFF0000u), acc);
    acc = fmaf(w6, __uint_as_float((a_u4.w & 0xFFFFu) << 16), acc);
    acc = fmaf(w7, __uint_as_float( a_u4.w & 0xFFFF0000u), acc);
    return acc;
}

__device__ __forceinline__ float dot8_fp8_w_fp8_lut(
    const float w0, const float w1, const float w2, const float w3,
    const float w4, const float w5, const float w6, const float w7,
    const float* __restrict__ lut_e4m3,
    const uint32_t a_lo, const uint32_t a_hi
) {
    float acc = w0 * lut_e4m3[(a_lo      ) & 0xFFu];
    acc = fmaf(w1, lut_e4m3[(a_lo >>  8) & 0xFFu], acc);
    acc = fmaf(w2, lut_e4m3[(a_lo >> 16) & 0xFFu], acc);
    acc = fmaf(w3, lut_e4m3[(a_lo >> 24) & 0xFFu], acc);
    acc = fmaf(w4, lut_e4m3[(a_hi      ) & 0xFFu], acc);
    acc = fmaf(w5, lut_e4m3[(a_hi >>  8) & 0xFFu], acc);
    acc = fmaf(w6, lut_e4m3[(a_hi >> 16) & 0xFFu], acc);
    acc = fmaf(w7, lut_e4m3[(a_hi >> 24) & 0xFFu], acc);
    return acc;
}

template <int TM, int A_IS_FP8>
__global__ void fp8_block_gemv_v2_kernel(
    const void* __restrict__ a_ptr,
    const uint8_t* __restrict__ asf_u8,
    const uint8_t* __restrict__ bq_u8,
    const uint8_t* __restrict__ bsf_u8,
    uint16_t* __restrict__ d_bf16,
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
    int gk_shift_a,
    int gk_shift_b
) {
    const int m0 = static_cast<int>(blockIdx.y) * TM;
    if (m0 >= M) return;

    __shared__ float lut_e4m3[256];
    init_e4m3_lut256(lut_e4m3, threadIdx.x, 128);
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = static_cast<int>(blockIdx.x) * 4 + warp_id;
    if (n >= N) return;

    const uint4* bq_u4_row = reinterpret_cast<const uint4*>(
        bq_u8 + static_cast<int64_t>(n) * bq_stride_n);
    const uint8_t* bsf_u8_row = bsf_u8 + static_cast<int64_t>(n / gn) * bsf_stride_n;
    const int32_t* bsf_i32_row = reinterpret_cast<const int32_t*>(bsf_u8) + static_cast<int64_t>(n / gn) * bsf_stride_n;

    float acc[TM];
    #pragma unroll
    for (int tm = 0; tm < TM; ++tm) acc[tm] = 0.0f;

    const int n_blk = K >> 5;
    for (int b = lane; b < n_blk; b += 32) {
        const uint4 pq0 = __ldg(bq_u4_row + b * 2 + 0);
        const uint4 pq1 = __ldg(bq_u4_row + b * 2 + 1);
        const int bg_b = b >> gk_shift_b;
        const uint8_t b_sf_code = bsf_is_i32
            ? static_cast<uint8_t>((static_cast<uint32_t>(__ldg(bsf_i32_row + static_cast<int64_t>(bg_b >> 2) * bsf_stride_k)) >> ((bg_b & 3) * 8)) & 0xFFu)
            : __ldg(bsf_u8_row + static_cast<int64_t>(bg_b) * bsf_stride_k);
        const float b_sc = e8m0_to_f32(b_sf_code);

        float d_tm[TM];
        float sc_tm[TM];
        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            d_tm[tm] = 0.0f;
            sc_tm[tm] = b_sc;
        }

        const uint32_t words[8] = {pq0.x, pq0.y, pq0.z, pq0.w, pq1.x, pq1.y, pq1.z, pq1.w};
        if constexpr (A_IS_FP8) {
            const int bg_a = b >> gk_shift_a;
            #pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
                if (m0 + tm < M) {
                    const uint8_t a_sf_code = asf_is_i32
                        ? static_cast<uint8_t>((static_cast<uint32_t>(__ldg(reinterpret_cast<const int32_t*>(asf_u8)
                            + static_cast<int64_t>(m0 + tm) * asf_stride_m + static_cast<int64_t>(bg_a >> 2) * asf_stride_k)) >> ((bg_a & 3) * 8)) & 0xFFu)
                        : __ldg(asf_u8 + static_cast<int64_t>(m0 + tm) * asf_stride_m + static_cast<int64_t>(bg_a) * asf_stride_k);
                    sc_tm[tm] *= e8m0_to_f32(a_sf_code);
                }
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t w_lo = words[c * 2 + 0];
                const uint32_t w_hi = words[c * 2 + 1];
                const float w0 = lut_e4m3[(w_lo      ) & 0xFFu];
                const float w1 = lut_e4m3[(w_lo >>  8) & 0xFFu];
                const float w2 = lut_e4m3[(w_lo >> 16) & 0xFFu];
                const float w3 = lut_e4m3[(w_lo >> 24) & 0xFFu];
                const float w4 = lut_e4m3[(w_hi      ) & 0xFFu];
                const float w5 = lut_e4m3[(w_hi >>  8) & 0xFFu];
                const float w6 = lut_e4m3[(w_hi >> 16) & 0xFFu];
                const float w7 = lut_e4m3[(w_hi >> 24) & 0xFFu];
                #pragma unroll
                for (int tm = 0; tm < TM; ++tm) {
                    if (m0 + tm < M) {
                        const uint2* ar_u2 = reinterpret_cast<const uint2*>(
                            reinterpret_cast<const uint8_t*>(a_ptr) + static_cast<int64_t>(m0 + tm) * a_stride_m);
                        const uint2 a_u2 = __ldg(ar_u2 + b * 4 + c);
                        d_tm[tm] += dot8_fp8_w_fp8_lut(w0, w1, w2, w3, w4, w5, w6, w7, lut_e4m3, a_u2.x, a_u2.y);
                    }
                }
            }
        } else {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t w_lo = words[c * 2 + 0];
                const uint32_t w_hi = words[c * 2 + 1];
                const float w0 = lut_e4m3[(w_lo      ) & 0xFFu];
                const float w1 = lut_e4m3[(w_lo >>  8) & 0xFFu];
                const float w2 = lut_e4m3[(w_lo >> 16) & 0xFFu];
                const float w3 = lut_e4m3[(w_lo >> 24) & 0xFFu];
                const float w4 = lut_e4m3[(w_hi      ) & 0xFFu];
                const float w5 = lut_e4m3[(w_hi >>  8) & 0xFFu];
                const float w6 = lut_e4m3[(w_hi >> 16) & 0xFFu];
                const float w7 = lut_e4m3[(w_hi >> 24) & 0xFFu];
                #pragma unroll
                for (int tm = 0; tm < TM; ++tm) {
                    if (m0 + tm < M) {
                        const uint4* ar = reinterpret_cast<const uint4*>(
                            reinterpret_cast<const uint16_t*>(a_ptr) + static_cast<int64_t>(m0 + tm) * a_stride_m);
                        d_tm[tm] += dot8_fp8_w_bf16(w0, w1, w2, w3, w4, w5, w6, w7, __ldg(ar + b * 4 + c));
                    }
                }
            }
        }

        #pragma unroll
        for (int tm = 0; tm < TM; ++tm) {
            acc[tm] = fmaf(d_tm[tm], sc_tm[tm], acc[tm]);
        }
    }

    #pragma unroll
    for (int tm = 0; tm < TM; ++tm) {
        const float v = warp_reduce_sum(acc[tm]);
        if (lane == 0 && (m0 + tm) < M) {
            d_bf16[static_cast<int64_t>(m0 + tm) * d_stride_m + n] = f32_to_bf16_bits(v);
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
    // 1 CTA processes N_slots <= 4096 in exact deterministic stable order (zero atomics).
    extern __shared__ int32_t smem[];
    int32_t* sh_cnt = smem;                        // [n_local]
    int32_t* sh_off = smem + n_local;              // [n_local]
    __shared__ int sh_total;

    const int tid = threadIdx.x;
    const int n_slots = N_tok * topk;
    const int my_exp_lo = rank * n_local;

    for (int e = tid; e < n_local; e += blockDim.x) {
        sh_cnt[e] = 0;
    }
    __syncthreads();

    // Pass 1: count per local expert (thread e scans all slots cleanly without atomics!)
    if (tid < n_local) {
        const int target = my_exp_lo + tid;
        int cnt = 0;
        for (int s = 0; s < n_slots; ++s) {
            const int t = s / topk;
            const int k = s % topk;
            const int32_t ex = *reinterpret_cast<const int32_t*>(recv_slab + static_cast<int64_t>(t) * row_bytes + off_idx + k * 4);
            if (ex == target) ++cnt;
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
        const int target = my_exp_lo + tid;
        int pos = sh_off[tid];
        for (int s = 0; s < n_slots; ++s) {
            const int t = s / topk;
            const int k = s % topk;
            const int32_t ex = *reinterpret_cast<const int32_t*>(recv_slab + static_cast<int64_t>(t) * row_bytes + off_idx + k * 4);
            if (ex == target) {
                mine_slots_out[pos] = static_cast<int64_t>(s);
                mine_tok_out[pos] = static_cast<int64_t>(t);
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

template <int MAX_TOK>
__global__ void ep_combine_scatter_add_f32_small_kernel(
    const uint16_t* __restrict__ x_bf16,
    int64_t x_s0,
    const int64_t* __restrict__ mine_tok,
    float* __restrict__ partial_all,
    int M, int N_tok, int H
) {
    const int col = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= H) return;
    float acc[MAX_TOK];
    #pragma unroll
    for (int t = 0; t < MAX_TOK; ++t) acc[t] = 0.0f;
    for (int i = 0; i < M; ++i) {
        const int64_t tok = mine_tok[i];
        if (tok >= 0 && tok < N_tok) {
            acc[static_cast<int>(tok)] += bf16_bits_to_f32(__ldg(x_bf16 + static_cast<int64_t>(i) * x_s0 + col));
        }
    }
    for (int t = 0; t < N_tok; ++t) {
        partial_all[static_cast<int64_t>(t) * H + col] = acc[t];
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
    // Grid: (16 splits, T), Block: 256 threads (8 warps); hc_mult == 4, D % 64 == 0, D <= 8192
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    if (s >= 16 || t >= T) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int D_split = D >> 4;
    const int d_start = s * D_split;

    __shared__ float sh_pm[4];
    __shared__ float sh_pp[4];
    __shared__ float sh_cr[4][4];
    __shared__ float sh_warp_hc[8];
    __shared__ float sh_warp_li[8];
    __shared__ float sh_nr[4][512];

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

    float* p_out = part_buf + (static_cast<int64_t>(t) * 16 + s) * 26;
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
            const float* pb = part_buf + static_cast<int64_t>(t) * 16 * 26 + lane;
            #pragma unroll
            for (int s = 0; s < 16; ++s) {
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
            float amax = warp_reduce_all_max(fabsf(gv));
            if (amax < 1e-4f) amax = 1e-4f;
            const uint32_t ds_int = (__float_as_uint(amax / 448.0f) + 0x007FFFFFu) & 0x7F800000u;
            const float sf_r = __uint_as_float(ds_int);
            const float q_mul = (sf_r == 0.0f) ? 0.0f : (1.0f / sf_r);
            y8_row[i] = f32_to_e4m3fn_u8(fminf(fmaxf(gv * q_mul, -448.0f), 448.0f));
            if (lane == 0 && y_sf_u8 != nullptr) {
                const uint8_t sf_u8 = static_cast<uint8_t>(ds_int >> 23);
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

    const int gy = (M < 8) ? M : 8;
    dim3 grid((N + 3) / 4, gy);
    dim3 block(128);
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    m_grouped_mxfp4_gemv_v2_kernel<0><<<grid, block, 0, stream>>>(
        a_bf16, nullptr,
        reinterpret_cast<const uint8_t*>(bq_u8),
        reinterpret_cast<const uint8_t*>(bsf_u8),
        psum_i32,
        reinterpret_cast<uint16_t*>(d_bf16),
        M, N, K, E,
        a_stride_m, 0, 0, 0,
        bq_stride_e, bq_stride_n, bsf_stride_e, bsf_stride_n, bsf_stride_k, bsf_is_i32, d_stride_m
    );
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
    m_grouped_mxfp4_gemv_v2_kernel<1><<<grid, block, 0, stream>>>(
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

    int gk_shift = (gk == 128) ? 2 : 0;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    dim3 block(128);
    if (M == 1) {
        dim3 grid((N + 3) / 4, 1);
        fp8_block_gemv_v2_kernel<1, 0><<<grid, block, 0, stream>>>(
            a_bf16, nullptr, reinterpret_cast<const uint8_t*>(bq_u8), reinterpret_cast<const uint8_t*>(bsf_u8),
            reinterpret_cast<uint16_t*>(d_bf16), M, N, K,
            a_stride_m, 0, 0, 0, bq_stride_n, bsf_stride_n, bsf_stride_k, bsf_is_i32, d_stride_m, gn, 0, gk_shift
        );
    } else if (M == 2) {
        dim3 grid((N + 3) / 4, 1);
        fp8_block_gemv_v2_kernel<2, 0><<<grid, block, 0, stream>>>(
            a_bf16, nullptr, reinterpret_cast<const uint8_t*>(bq_u8), reinterpret_cast<const uint8_t*>(bsf_u8),
            reinterpret_cast<uint16_t*>(d_bf16), M, N, K,
            a_stride_m, 0, 0, 0, bq_stride_n, bsf_stride_n, bsf_stride_k, bsf_is_i32, d_stride_m, gn, 0, gk_shift
        );
    } else {
        dim3 grid((N + 3) / 4, (M + 3) / 4);
        fp8_block_gemv_v2_kernel<4, 0><<<grid, block, 0, stream>>>(
            a_bf16, nullptr, reinterpret_cast<const uint8_t*>(bq_u8), reinterpret_cast<const uint8_t*>(bsf_u8),
            reinterpret_cast<uint16_t*>(d_bf16), M, N, K,
            a_stride_m, 0, 0, 0, bq_stride_n, bsf_stride_n, bsf_stride_k, bsf_is_i32, d_stride_m, gn, 0, gk_shift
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

    int gk_shift_a = (gk_a == 128) ? 2 : 0;
    int gk_shift_b = (gk_b == 128) ? 2 : 0;
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    dim3 block(128);
    if (M == 1) {
        dim3 grid((N + 3) / 4, 1);
        fp8_block_gemv_v2_kernel<1, 1><<<grid, block, 0, stream>>>(
            a_fp8, reinterpret_cast<const uint8_t*>(asf_u8),
            reinterpret_cast<const uint8_t*>(bq_u8), reinterpret_cast<const uint8_t*>(bsf_u8),
            reinterpret_cast<uint16_t*>(d_bf16), M, N, K,
            a_stride_m, asf_stride_m, asf_stride_k, asf_is_i32,
            bq_stride_n, bsf_stride_n, bsf_stride_k, bsf_is_i32, d_stride_m, gn, gk_shift_a, gk_shift_b
        );
    } else if (M == 2) {
        dim3 grid((N + 3) / 4, 1);
        fp8_block_gemv_v2_kernel<2, 1><<<grid, block, 0, stream>>>(
            a_fp8, reinterpret_cast<const uint8_t*>(asf_u8),
            reinterpret_cast<const uint8_t*>(bq_u8), reinterpret_cast<const uint8_t*>(bsf_u8),
            reinterpret_cast<uint16_t*>(d_bf16), M, N, K,
            a_stride_m, asf_stride_m, asf_stride_k, asf_is_i32,
            bq_stride_n, bsf_stride_n, bsf_stride_k, bsf_is_i32, d_stride_m, gn, gk_shift_a, gk_shift_b
        );
    } else {
        dim3 grid((N + 3) / 4, (M + 3) / 4);
        fp8_block_gemv_v2_kernel<4, 1><<<grid, block, 0, stream>>>(
            a_fp8, reinterpret_cast<const uint8_t*>(asf_u8),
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
    const int num_groups = W >> 5;
    dim3 grid((num_groups + 3) / 4, rows);
    dim3 block(128);
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    per_token_cast_fp8_ue8m0_kernel<<<grid, block, 0, stream>>>(
        x_ptr, x_is_bf16, x_stride_r,
        reinterpret_cast<uint8_t*>(q_u8), q_stride_r,
        sf_ptr, sf_sr, sf_sc,
        R, W, packed_ue8m0, pad_zero, m_pad, amax_min
    );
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
        size_t smem_bytes = static_cast<size_t>(2 * n_local) * sizeof(int32_t);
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
    if (N_tok <= 16) {
        ep_combine_scatter_add_f32_small_kernel<16><<<(H + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(x_bf16), x_s0,
            reinterpret_cast<const int64_t*>(mine_tok),
            reinterpret_cast<float*>(partial_all),
            M, N_tok, H
        );
    } else {
        ep_combine_scatter_add_f32_small_kernel<64><<<(H + 255) / 256, 256, 0, stream>>>(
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
    dim3 grid(T, H);
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    q_norm_rope_bf16_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(q_in), q_st, q_sh,
        pos_ptr, pos_is_i64, cs_ptr, cs_s0, cs_is_bf16,
        reinterpret_cast<uint16_t*>(out_bf16), o_st, o_sh,
        T, H, D, rope_dim, do_norm, eps, is_neox, conjugate
    );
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
    dim3 grid(T, H);
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    out_rope_cast_fp8_ue8m0_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(x_in), x_st, x_sh,
        pos_ptr, pos_is_i64, cs_ptr, cs_s0, cs_is_bf16,
        reinterpret_cast<uint8_t*>(q_out), q_st, q_sg,
        reinterpret_cast<int32_t*>(sf_out), sf_st, sf_sg,
        T, H, n_wv_group, dv, rope_dim, is_neox
    );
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
    dim3 grid(T, (D + 255) / 256);
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_ptr);
    mhc_post_fwd_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(x_bf16), x_s0,
        reinterpret_cast<const uint16_t*>(res_bf16), r_s0, r_s1,
        pm_ptr, pm_s0, pm_s1, pm_is_bf16,
        cr_ptr, cr_s0, cr_s1, cr_s2, cr_is_bf16,
        reinterpret_cast<uint16_t*>(out_bf16), o_s0, o_s1,
        T, M, D
    );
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
    dim3 g1(16, T);
    mega_mhc_stage1_kernel<<<g1, 256, 0, stream>>>(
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
    musaError_t err = musaGetLastError();
    if (err != musaSuccess) return static_cast<int>(err);

    mega_mhc_stage2_kernel<<<T, 256, 0, stream>>>(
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

}  // extern "C"
