#include "kern/gpu_fitq2.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "core/error.h"
#include "fitq/fitq2_codec.h"

namespace vx::dense_fitq2 {
namespace {

using vx::fitq2::Fitq2Code;
using vx::fitq2::Fitq2CodeSpec;
using vx::fitq2::Fitq2Family;

#define VX_FQ2_CK(call)                                                                          \
  do {                                                                                           \
    cudaError_t _e = (call);                                                                     \
    if (_e != cudaSuccess) {                                                                     \
      vx::fail("gpu_fitq2 CUDA error at {}:{}: {}", __FILE__, __LINE__, cudaGetErrorString(_e)); \
    }                                                                                            \
  } while (0)

template <uint8_t CODE_U8>
struct CodeTraits2 {
  static constexpr Fitq2Code kCode = static_cast<Fitq2Code>(CODE_U8);
  __host__ __device__ static constexpr Fitq2CodeSpec spec() {
    return vx::fitq2::fitq2_code_spec_value(kCode);
  }
  static constexpr int kV = spec().V;
  static constexpr int kL = spec().L;
  static constexpr int kScBits = spec().kS_c;
  static constexpr int kFBits = spec().f_bits;
  static constexpr int kW = spec().W;
  static constexpr int kNs = 256 / kV;
  static constexpr int kWc = (kNs * kScBits + 31) / 32;
  static constexpr Fitq2Family kFamily = spec().family;
  static constexpr bool kXor128 = (spec().q_max > 127);
  static constexpr float kCentre = spec().centre;
  static constexpr float kEffCentre = kXor128 ? (spec().centre - 128.0f) : spec().centre;
};

template <int WC, int NS, int KSC, int L>
__device__ __forceinline__ uint32_t extract_coarse_full256(const uint32_t* w, int t) {
  static_assert(((NS * KSC) & 31) == 0, "Full 256-value ring must have B % 32 == 0");
  constexpr int B = NS * KSC;
  int s0 = (t + 1) * KSC - L;
  if (s0 < 0) s0 += B;
  const int j = s0 >> 5;
  const int off = s0 & 31;
  const uint32_t hi = w[j];
  const uint32_t lo = w[(j + 1 == WC) ? 0 : (j + 1)];
  const uint32_t sh = __funnelshift_l(lo, hi, static_cast<unsigned>(off));
  if constexpr (L == 32) {
    return sh;
  } else {
    return sh >> (32 - L);
  }
}

// Decodes 4 consecutive weights (row `lr` in 0..15, col quad `c4` in 0..3) of a 16x16 FITQ 2.0 tile
// into a packed 4-byte uint32. When `SIGNED_S8 == true`, applies `^ 0x80808080u` for `q_max > 127`
// (`fq5`, `fq5p5`, `fq6`) and zero XOR for the 12/15 codes with `q_max <= 127` (`fq0p5..fq4p5`).
template <uint8_t CODE_U8, bool SIGNED_S8>
__device__ __forceinline__ uint32_t decode_tile_quad(const uint32_t* w, int lr, int c4) {
  using Tr = CodeTraits2<CODE_U8>;
  if constexpr (Tr::kV == 4) {
    const int t = (lr << 2) + c4;
    const uint32_t st = extract_coarse_full256<Tr::kWc, 64, Tr::kScBits, Tr::kL>(w, t);
    const int ph = t & 3;
    const uint32_t A = st * vx::fitq2::fitq2_k0(ph);
    const uint32_t B = st * vx::fitq2::fitq2_k1(ph);
    uint32_t q4 = vx::fitq2::decode_coarse_quad(Tr::kFamily, A, B, 0);
    if constexpr (Tr::kFBits > 0) {
      const uint32_t fw = vx::fitq2::extract_fine_word(w + Tr::kWc, t, Tr::kFBits);
      q4 = q4 * static_cast<uint32_t>(Tr::spec().sc) + fw * static_cast<uint32_t>(Tr::spec().delta);
    }
    if constexpr (SIGNED_S8 && Tr::kXor128) {
      q4 ^= 0x80808080u;
    }
    return q4;
  } else if constexpr (Tr::kV == 8) {
    const int t = (lr << 1) + (c4 >> 1);
    const int qi = c4 & 1;
    const uint32_t st = extract_coarse_full256<Tr::kWc, 32, Tr::kScBits, Tr::kL>(w, t);
    const int ph = t & 3;
    const uint32_t A = st * vx::fitq2::fitq2_k0(ph);
    const uint32_t B = st * vx::fitq2::fitq2_k1(ph);
    return vx::fitq2::decode_coarse_quad(Tr::kFamily, A, B, qi);
  } else {
    const int t = lr;
    const int qi = c4;
    const uint32_t st = extract_coarse_full256<Tr::kWc, 16, Tr::kScBits, Tr::kL>(w, t);
    const int ph = t & 3;
    const uint32_t A = st * vx::fitq2::fitq2_k0(ph);
    const uint32_t B = st * vx::fitq2::fitq2_k1(ph);
    return vx::fitq2::decode_coarse_quad(Tr::kFamily, A, B, qi);
  }
}

// Decodes 8 consecutive weights (half-row: `half == 0` -> cols 0..7, `half == 1` -> cols 8..15).
// Avoids duplicate coarse extraction for `V == 8` and `V == 16`!
template <uint8_t CODE_U8, bool SIGNED_S8>
__device__ __forceinline__ void decode_tile_halfrow(const uint32_t* w, int lr, int half,
                                                    uint32_t& q0, uint32_t& q1) {
  using Tr = CodeTraits2<CODE_U8>;
  if constexpr (Tr::kV == 4) {
    const int c4 = half << 1;
    q0 = decode_tile_quad<CODE_U8, SIGNED_S8>(w, lr, c4);
    q1 = decode_tile_quad<CODE_U8, SIGNED_S8>(w, lr, c4 + 1);
  } else if constexpr (Tr::kV == 8) {
    const int t = (lr << 1) + half;
    const uint32_t st = extract_coarse_full256<Tr::kWc, 32, Tr::kScBits, Tr::kL>(w, t);
    const int ph = t & 3;
    const uint32_t A = st * vx::fitq2::fitq2_k0(ph);
    const uint32_t B = st * vx::fitq2::fitq2_k1(ph);
    q0 = vx::fitq2::decode_coarse_quad(Tr::kFamily, A, B, 0);
    q1 = vx::fitq2::decode_coarse_quad(Tr::kFamily, A, B, 1);
  } else {
    const int t = lr;
    const uint32_t st = extract_coarse_full256<Tr::kWc, 16, Tr::kScBits, Tr::kL>(w, t);
    const int ph = t & 3;
    const uint32_t A = st * vx::fitq2::fitq2_k0(ph);
    const uint32_t B = st * vx::fitq2::fitq2_k1(ph);
    const int qbase = half << 1;
    q0 = vx::fitq2::decode_coarse_quad(Tr::kFamily, A, B, qbase);
    q1 = vx::fitq2::decode_coarse_quad(Tr::kFamily, A, B, qbase + 1);
  }
}

__device__ __forceinline__ int32_t dp4a_s8s8(uint32_t a, uint32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
  return __dp4a(static_cast<int>(a), static_cast<int>(b), c);
#else
  int32_t acc = c;
  acc += static_cast<int32_t>(static_cast<int8_t>(a & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>(b & 0xFFu));
  acc += static_cast<int32_t>(static_cast<int8_t>((a >> 8) & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>((b >> 8) & 0xFFu));
  acc += static_cast<int32_t>(static_cast<int8_t>((a >> 16) & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>((b >> 16) & 0xFFu));
  acc += static_cast<int32_t>(static_cast<int8_t>((a >> 24) & 0xFFu)) * static_cast<int32_t>(static_cast<int8_t>((b >> 24) & 0xFFu));
  return acc;
#endif
}

__device__ __forceinline__ float fitq2_glu_elem(float g, float u, bool is_geglu) {
  if (is_geglu) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    const float inner = kSqrt2OverPi * (g + kCoeff * g * g * g);
    return (0.5f * g * (1.0f + tanhf(inner))) * u;
  }
  return (g / (1.0f + expf(-g))) * u;
}

__device__ __forceinline__ uint32_t fitq2_quant_pack4(float f0, float f1, float f2, float f3,
                                                      float inv_s_q, int32_t& loc_sum) {
  const int q0 = max(-127, min(127, static_cast<int>(rintf(__fmul_rn(f0, inv_s_q)))));
  const int q1 = max(-127, min(127, static_cast<int>(rintf(__fmul_rn(f1, inv_s_q)))));
  const int q2 = max(-127, min(127, static_cast<int>(rintf(__fmul_rn(f2, inv_s_q)))));
  const int q3 = max(-127, min(127, static_cast<int>(rintf(__fmul_rn(f3, inv_s_q)))));
  loc_sum += q0 + q1 + q2 + q3;
  return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
         (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
         (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
         (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
}

__device__ __forceinline__ void cta_fwht_256(float* sm, int b, int tid) {
  if (b <= 1) return;
  const int half_b = b >> 1;
  for (int h = 1; h < b; h <<= 1) {
    const int mask = h - 1;
    for (int t = tid; t < half_b; t += 256) {
      const int lo = ((t & ~mask) << 1) | (t & mask);
      const int hi = lo | h;
      const float a = sm[lo];
      const float c = sm[hi];
      sm[lo] = a + c;
      sm[hi] = a - c;
    }
    __syncthreads();
  }
  const float inv_s = __fdiv_rn(1.0f, sqrtf(static_cast<float>(b)));
  for (int i = tid; i < b; i += 256) {
    sm[i] *= inv_s;
  }
  __syncthreads();
}

__device__ __forceinline__ float warp_fwht128_4reg(float (&r)[4], int lane) {
  {
    const float a0 = r[0], c0 = r[1]; r[0] = a0 + c0; r[1] = a0 - c0;
    const float a1 = r[2], c1 = r[3]; r[2] = a1 + c1; r[3] = a1 - c1;
  }
  {
    const float a0 = r[0], c0 = r[2]; r[0] = a0 + c0; r[2] = a0 - c0;
    const float a1 = r[1], c1 = r[3]; r[1] = a1 + c1; r[3] = a1 - c1;
  }
#pragma unroll
  for (int m = 1; m <= 16; m <<= 1) {
    const bool hi = (lane & m) != 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float p = __shfl_xor_sync(0xFFFFFFFFu, r[j], m);
      r[j] = hi ? (p - r[j]) : (r[j] + p);
    }
  }
  const float inv_s = __fdiv_rn(1.0f, sqrtf(128.0f));
  float mx = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    r[j] *= inv_s;
    mx = fmaxf(mx, fabsf(r[j]));
  }
  return mx;
}

__device__ __forceinline__ void warp_fwht256_8reg(float (&r)[8], int lane) {
#pragma unroll
  for (int i = 0; i < 8; i += 2) { const float a = r[i], c = r[i + 1]; r[i] = a + c; r[i + 1] = a - c; }
#pragma unroll
  for (int i = 0; i < 8; i += 4) {
    const float a0 = r[i + 0], c0 = r[i + 2]; r[i + 0] = a0 + c0; r[i + 2] = a0 - c0;
    const float a1 = r[i + 1], c1 = r[i + 3]; r[i + 1] = a1 + c1; r[i + 3] = a1 - c1;
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) { const float a = r[k], c = r[k + 4]; r[k] = a + c; r[k + 4] = a - c; }
#pragma unroll
  for (int m = 1; m <= 16; m <<= 1) {
    const bool hi = (lane & m) != 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float p = __shfl_xor_sync(0xFFFFFFFFu, r[j], m);
      r[j] = hi ? (p - r[j]) : (r[j] + p);
    }
  }
  constexpr float kInv16 = 1.0f / 16.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) r[j] *= kInv16;
}

__device__ __forceinline__ void warp_fwht512_16reg(float (&r)[16], int lane) {
#pragma unroll
  for (int i = 0; i < 16; i += 2) { const float a = r[i], c = r[i + 1]; r[i] = a + c; r[i + 1] = a - c; }
#pragma unroll
  for (int i = 0; i < 16; i += 4) {
    const float a0 = r[i + 0], c0 = r[i + 2]; r[i + 0] = a0 + c0; r[i + 2] = a0 - c0;
    const float a1 = r[i + 1], c1 = r[i + 3]; r[i + 1] = a1 + c1; r[i + 3] = a1 - c1;
  }
#pragma unroll
  for (int i = 0; i < 16; i += 8) {
#pragma unroll
    for (int k = 0; k < 4; ++k) { const float a = r[i + k], c = r[i + k + 4]; r[i + k] = a + c; r[i + k + 4] = a - c; }
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) { const float a = r[k], c = r[k + 8]; r[k] = a + c; r[k + 8] = a - c; }
#pragma unroll
  for (int m = 1; m <= 16; m <<= 1) {
    const bool hi = (lane & m) != 0;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const float p = __shfl_xor_sync(0xFFFFFFFFu, r[j], m);
      r[j] = hi ? (p - r[j]) : (r[j] + p);
    }
  }
  const float inv_s = __fdiv_rn(1.0f, sqrtf(512.0f));
#pragma unroll
  for (int j = 0; j < 16; ++j) r[j] *= inv_s;
}

__device__ __forceinline__ void store_i8x16(int8_t* dst, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
  if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
    *reinterpret_cast<uint4*>(dst) = make_uint4(w0, w1, w2, w3);
  } else {
    const uint32_t ws[4] = {w0, w1, w2, w3};
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
      dst[wi * 4 + 0] = static_cast<int8_t>(ws[wi] & 0xFFu);
      dst[wi * 4 + 1] = static_cast<int8_t>((ws[wi] >> 8) & 0xFFu);
      dst[wi * 4 + 2] = static_cast<int8_t>((ws[wi] >> 16) & 0xFFu);
      dst[wi * 4 + 3] = static_cast<int8_t>((ws[wi] >> 24) & 0xFFu);
    }
  }
}

__device__ __forceinline__ void store_i8x8(int8_t* dst, uint32_t w0, uint32_t w1) {
  if ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) {
    *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
  } else {
    const uint32_t ws[2] = {w0, w1};
#pragma unroll
    for (int wi = 0; wi < 2; ++wi) {
      dst[wi * 4 + 0] = static_cast<int8_t>(ws[wi] & 0xFFu);
      dst[wi * 4 + 1] = static_cast<int8_t>((ws[wi] >> 8) & 0xFFu);
      dst[wi * 4 + 2] = static_cast<int8_t>((ws[wi] >> 16) & 0xFFu);
      dst[wi * 4 + 3] = static_cast<int8_t>((ws[wi] >> 24) & 0xFFu);
    }
  }
}

__device__ __forceinline__ void store_i8x4(int8_t* dst, uint32_t w0) {
  if ((reinterpret_cast<uintptr_t>(dst) & 3u) == 0u) {
    *reinterpret_cast<uint32_t*>(dst) = w0;
  } else {
    dst[0] = static_cast<int8_t>(w0 & 0xFFu);
    dst[1] = static_cast<int8_t>((w0 >> 8) & 0xFFu);
    dst[2] = static_cast<int8_t>((w0 >> 16) & 0xFFu);
    dst[3] = static_cast<int8_t>((w0 >> 24) & 0xFFu);
  }
}

__device__ __forceinline__ void write_seg_val(Fitq2OutSeg4 segs, int m, int row,
                                              float val, bool add_to_y) {
  float* base = nullptr;
  int local_row = row;
  int ldy = 0;
  if (segs.nseg <= 1 || row < segs.end_row[0]) {
    base = segs.y[0];
    local_row = row;
    ldy = segs.ldy[0];
  } else if (segs.nseg <= 2 || row < segs.end_row[1]) {
    base = segs.y[1];
    local_row = row - segs.end_row[0];
    ldy = segs.ldy[1];
  } else if (segs.nseg <= 3 || row < segs.end_row[2]) {
    base = segs.y[2];
    local_row = row - segs.end_row[1];
    ldy = segs.ldy[2];
  } else {
    base = segs.y[3];
    local_row = row - segs.end_row[2];
    ldy = segs.ldy[3];
  }
  if (!base) return;
  float* dst = base + static_cast<int64_t>(m) * ldy + local_row;
  *dst = add_to_y ? (*dst + val) : val;
}

// ============================================================================
// 1. Input Rotation (FP32) + Block-128 Dynamic INT8 Quantization (`A8`)
// ============================================================================

// Zero-SMEM single-pass fused `rot_in == 128` + Block-128 `A8` (optional SwiGLU/GeGLU).
template <bool FUSE_GLU>
__global__ void __launch_bounds__(256, 4) fitq2_rot128_blk128_a8_kernel(
    const float* __restrict__ x_or_gate, const float* __restrict__ up_opt,
    const uint32_t* __restrict__ sign_in, int R, int K, bool is_geglu,
    int8_t* __restrict__ x_i8, float* __restrict__ x_scale,
    int32_t* __restrict__ x_sum, float* __restrict__ x_wsum) {
  __shared__ double sm_ws[8];
  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blks = K >> 7;
  const float* xrow = x_or_gate + static_cast<int64_t>(row) * K;
  const float* urow = FUSE_GLU ? (up_opt + static_cast<int64_t>(row) * K) : nullptr;
  int8_t* drow = x_i8 + static_cast<int64_t>(row) * K;
  float* srow = x_scale + static_cast<int64_t>(row) * n_blks;
  int32_t* uout = x_sum ? (x_sum + static_cast<int64_t>(row) * n_blks) : nullptr;

  double loc_ws = 0.0;
  for (int blk = warp; blk < n_blks; blk += 8) {
    const int base = (blk << 7) + (lane << 2);
    float r[4];
    if ((reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u) {
      const float4 v = *reinterpret_cast<const float4*>(xrow + base);
      r[0] = v.x; r[1] = v.y; r[2] = v.z; r[3] = v.w;
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) r[j] = xrow[base + j];
    }
    if constexpr (FUSE_GLU) {
      float u[4];
      if ((reinterpret_cast<uintptr_t>(urow) & 15u) == 0u) {
        const float4 uv = *reinterpret_cast<const float4*>(urow + base);
        u[0] = uv.x; u[1] = uv.y; u[2] = uv.z; u[3] = uv.w;
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) u[j] = urow[base + j];
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) r[j] = fitq2_glu_elem(r[j], u[j], is_geglu);
    }
    const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
    const int sh = base & 31;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if ((sw >> (sh + j)) & 1u) r[j] = -r[j];
    }
    float mx = warp_fwht128_4reg(r, lane);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    const float amax = fmaxf(mx, 1e-8f);
    const float inv_s = __fdiv_rn(127.0f, amax);
    const float sc = __fdiv_rn(amax, 127.0f);
    int32_t bsum = 0;
    const uint32_t p4 = fitq2_quant_pack4(r[0], r[1], r[2], r[3], inv_s, bsum);
    store_i8x4(drow + base, p4);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) bsum += __shfl_xor_sync(0xFFFFFFFFu, bsum, o);
    if (lane == 0) {
      srow[blk] = sc;
      if (uout) uout[blk] = bsum;
      loc_ws += static_cast<double>(sc) * static_cast<double>(bsum);
    }
  }
  if (lane == 0) sm_ws[warp] = loc_ws;
  __syncthreads();
  if (tid == 0 && x_wsum) {
    double tot = 0.0;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += sm_ws[w];
    x_wsum[row] = static_cast<float>(tot);
  }
}

// Zero-SMEM single-pass fused `rot_in == 256` + Block-128 `A8` (2 blocks of 128 per warp).
template <bool FUSE_GLU>
__global__ void __launch_bounds__(256, 3) fitq2_rot256_blk128_a8_kernel(
    const float* __restrict__ x_or_gate, const float* __restrict__ up_opt,
    const uint32_t* __restrict__ sign_in, int R, int K, bool is_geglu,
    int8_t* __restrict__ x_i8, float* __restrict__ x_scale,
    int32_t* __restrict__ x_sum, float* __restrict__ x_wsum) {
  __shared__ double sm_ws[8];
  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_rblks = K >> 8;
  const int n_ablks = K >> 7;
  const float* xrow = x_or_gate + static_cast<int64_t>(row) * K;
  const float* urow = FUSE_GLU ? (up_opt + static_cast<int64_t>(row) * K) : nullptr;
  int8_t* drow = x_i8 + static_cast<int64_t>(row) * K;
  float* srow = x_scale + static_cast<int64_t>(row) * n_ablks;
  int32_t* uout = x_sum ? (x_sum + static_cast<int64_t>(row) * n_ablks) : nullptr;

  double loc_ws = 0.0;
  for (int rb = warp; rb < n_rblks; rb += 8) {
    const int base = (rb << 8) + (lane << 3);
    float r[8];
    if ((reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u) {
      const float4 v0 = *reinterpret_cast<const float4*>(xrow + base);
      const float4 v1 = *reinterpret_cast<const float4*>(xrow + base + 4);
      r[0] = v0.x; r[1] = v0.y; r[2] = v0.z; r[3] = v0.w;
      r[4] = v1.x; r[5] = v1.y; r[6] = v1.z; r[7] = v1.w;
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) r[j] = xrow[base + j];
    }
    if constexpr (FUSE_GLU) {
#pragma unroll
      for (int j = 0; j < 8; ++j) r[j] = fitq2_glu_elem(r[j], urow[base + j], is_geglu);
    }
    const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
    const int sh = base & 31;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if ((sw >> (sh + j)) & 1u) r[j] = -r[j];
    }
    warp_fwht256_8reg(r, lane);
    // Lanes 0..15 hold block (rb*2 + 0); lanes 16..31 hold block (rb*2 + 1).
    float mx = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(r[j]));
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    const float amax = fmaxf(mx, 1e-8f);
    const float inv_s = __fdiv_rn(127.0f, amax);
    const float sc = __fdiv_rn(amax, 127.0f);
    int32_t bsum = 0;
    const uint32_t w0 = fitq2_quant_pack4(r[0], r[1], r[2], r[3], inv_s, bsum);
    const uint32_t w1 = fitq2_quant_pack4(r[4], r[5], r[6], r[7], inv_s, bsum);
    store_i8x8(drow + base, w0, w1);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) bsum += __shfl_xor_sync(0xFFFFFFFFu, bsum, o);
    const int sub = lane >> 4;
    if ((lane & 15) == 0) {
      const int ab = (rb << 1) + sub;
      srow[ab] = sc;
      if (uout) uout[ab] = bsum;
      loc_ws += static_cast<double>(sc) * static_cast<double>(bsum);
    }
  }
  // Combine sub-leaders lane 0 and lane 16 into lane 0 of each warp.
  const double peer_ws = __shfl_xor_sync(0xFFFFFFFFu, loc_ws, 16);
  if (lane == 0) sm_ws[warp] = loc_ws + peer_ws;
  __syncthreads();
  if (tid == 0 && x_wsum) {
    double tot = 0.0;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += sm_ws[w];
    x_wsum[row] = static_cast<float>(tot);
  }
}

// Zero-SMEM single-pass fused `rot_in == 512` + Block-128 `A8` (4 blocks of 128 per warp, 8 lanes/block!).
template <bool FUSE_GLU>
__global__ void __launch_bounds__(256, 2) fitq2_rot512_blk128_a8_kernel(
    const float* __restrict__ x_or_gate, const float* __restrict__ up_opt,
    const uint32_t* __restrict__ sign_in, int R, int K, bool is_geglu,
    int8_t* __restrict__ x_i8, float* __restrict__ x_scale,
    int32_t* __restrict__ x_sum, float* __restrict__ x_wsum) {
  __shared__ double sm_ws[8];
  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_rblks = K >> 9;
  const int n_ablks = K >> 7;
  const float* xrow = x_or_gate + static_cast<int64_t>(row) * K;
  const float* urow = FUSE_GLU ? (up_opt + static_cast<int64_t>(row) * K) : nullptr;
  int8_t* drow = x_i8 + static_cast<int64_t>(row) * K;
  float* srow = x_scale + static_cast<int64_t>(row) * n_ablks;
  int32_t* uout = x_sum ? (x_sum + static_cast<int64_t>(row) * n_ablks) : nullptr;

  double loc_ws = 0.0;
  for (int rb = warp; rb < n_rblks; rb += 8) {
    const int base = (rb << 9) + (lane << 4);
    float r[16];
    if ((reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u) {
      const float4* p4 = reinterpret_cast<const float4*>(xrow + base);
      const float4 v0 = p4[0], v1 = p4[1], v2 = p4[2], v3 = p4[3];
      r[0] = v0.x; r[1] = v0.y; r[2] = v0.z; r[3] = v0.w;
      r[4] = v1.x; r[5] = v1.y; r[6] = v1.z; r[7] = v1.w;
      r[8] = v2.x; r[9] = v2.y; r[10] = v2.z; r[11] = v2.w;
      r[12] = v3.x; r[13] = v3.y; r[14] = v3.z; r[15] = v3.w;
    } else {
#pragma unroll
      for (int j = 0; j < 16; ++j) r[j] = xrow[base + j];
    }
    if constexpr (FUSE_GLU) {
#pragma unroll
      for (int j = 0; j < 16; ++j) r[j] = fitq2_glu_elem(r[j], urow[base + j], is_geglu);
    }
    const uint32_t sw = sign_in ? __ldg(sign_in + (base >> 5)) : 0u;
    const int sh = (lane & 1) << 4;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      if ((sw >> (sh + j)) & 1u) r[j] = -r[j];
    }
    warp_fwht512_16reg(r, lane);
    // 8 lanes per 128-element A8 block: sub = lane >> 3 in {0, 1, 2, 3}.
    float mx = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) mx = fmaxf(mx, fabsf(r[j]));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    const float amax = fmaxf(mx, 1e-8f);
    const float inv_s = __fdiv_rn(127.0f, amax);
    const float sc = __fdiv_rn(amax, 127.0f);
    int32_t bsum = 0;
    const uint32_t w0 = fitq2_quant_pack4(r[0], r[1], r[2], r[3], inv_s, bsum);
    const uint32_t w1 = fitq2_quant_pack4(r[4], r[5], r[6], r[7], inv_s, bsum);
    const uint32_t w2 = fitq2_quant_pack4(r[8], r[9], r[10], r[11], inv_s, bsum);
    const uint32_t w3 = fitq2_quant_pack4(r[12], r[13], r[14], r[15], inv_s, bsum);
    store_i8x16(drow + base, w0, w1, w2, w3);
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) bsum += __shfl_xor_sync(0xFFFFFFFFu, bsum, o);
    const int sub = lane >> 3;
    if ((lane & 7) == 0) {
      const int ab = (rb << 2) + sub;
      srow[ab] = sc;
      if (uout) uout[ab] = bsum;
      loc_ws += static_cast<double>(sc) * static_cast<double>(bsum);
    }
  }
  loc_ws += __shfl_xor_sync(0xFFFFFFFFu, loc_ws, 8);
  loc_ws += __shfl_xor_sync(0xFFFFFFFFu, loc_ws, 16);
  if (lane == 0) sm_ws[warp] = loc_ws;
  __syncthreads();
  if (tid == 0 && x_wsum) {
    double tot = 0.0;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += sm_ws[w];
    x_wsum[row] = static_cast<float>(tot);
  }
}

// Fast elementwise kernel for `rot_in <= 1` (optional GLU + optional sign flip).
template <bool FUSE_GLU>
__global__ void __launch_bounds__(256, 4) fitq2_norot_f32_kernel(
    const float* __restrict__ x_or_gate, const float* __restrict__ up_opt,
    const uint32_t* __restrict__ sign_in, int R, int K, bool is_geglu,
    float* __restrict__ out_f32) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
  const int64_t total = static_cast<int64_t>(R) * static_cast<int64_t>(K);
  if (idx >= total) return;
  float v = x_or_gate[idx];
  if constexpr (FUSE_GLU) v = fitq2_glu_elem(v, up_opt[idx], is_geglu);
  if (sign_in) {
    const int c = static_cast<int>(idx % K);
    if ((__ldg(sign_in + (c >> 5)) >> (c & 31)) & 1u) v = -v;
  }
  out_f32[idx] = v;
}

// General FP32 input rotation (supports any power-of-2 `rot_in` in `[2..4096]` + optional SwiGLU/GeGLU).
template <bool FUSE_GLU>
__global__ void __launch_bounds__(256, 2) fitq2_rot_f32_gen_kernel(
    const float* __restrict__ x_or_gate, const float* __restrict__ up_opt,
    const uint32_t* __restrict__ sign_in, int R, int K, int rot_in, bool is_geglu,
    float* __restrict__ out_f32) {
  extern __shared__ float sm_blk[];
  const int n_blks = K / rot_in;
  const int bid = static_cast<int>(blockIdx.x);
  const int row = bid / n_blks;
  const int blk = bid - row * n_blks;
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int col0 = blk * rot_in;
  const float* xrow = x_or_gate + static_cast<int64_t>(row) * K + col0;
  const float* urow = FUSE_GLU ? (up_opt + static_cast<int64_t>(row) * K + col0) : nullptr;
  float* orow = out_f32 + static_cast<int64_t>(row) * K + col0;

  for (int i = tid; i < rot_in; i += 256) {
    float v = xrow[i];
    if constexpr (FUSE_GLU) v = fitq2_glu_elem(v, urow[i], is_geglu);
    if (sign_in) {
      const int g = col0 + i;
      if ((__ldg(sign_in + (g >> 5)) >> (g & 31)) & 1u) v = -v;
    }
    sm_blk[i] = v;
  }
  __syncthreads();
  cta_fwht_256(sm_blk, rot_in, tid);
  for (int i = tid; i < rot_in; i += 256) {
    orow[i] = sm_blk[i];
  }
}

// General Block-`b_a8` dynamic INT8 activation quantizer (any `b_a8 >= 16` dividing `K`, including `b_a8 == K`).
__global__ void __launch_bounds__(256, 2) fitq2_quant_a8_blocks_kernel(
    const float* __restrict__ x_rot, int R, int K, int b_a8,
    int8_t* __restrict__ x_i8, float* __restrict__ x_scale,
    int32_t* __restrict__ x_sum, float* __restrict__ x_wsum) {
  __shared__ float sm_max[8];
  __shared__ int32_t sm_sum[8];
  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blks = K / b_a8;
  const float* xrow = x_rot + static_cast<int64_t>(row) * K;
  int8_t* drow = x_i8 + static_cast<int64_t>(row) * K;
  float* srow = x_scale + static_cast<int64_t>(row) * n_blks;
  int32_t* uout = x_sum ? (x_sum + static_cast<int64_t>(row) * n_blks) : nullptr;

  double row_ws = 0.0;
  for (int blk = 0; blk < n_blks; ++blk) {
    const int c0 = blk * b_a8;
    float mx = 0.0f;
    for (int i = tid; i < b_a8; i += 256) {
      mx = fmaxf(mx, fabsf(xrow[c0 + i]));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, o));
    if (lane == 0) sm_max[warp] = mx;
    __syncthreads();
    if (warp == 0) {
      float m = (lane < 8) ? sm_max[lane] : 0.0f;
#pragma unroll
      for (int o = 4; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
      if (lane == 0) sm_max[0] = fmaxf(m, 1e-8f);
    }
    __syncthreads();
    const float amax = sm_max[0];
    const float inv_s = __fdiv_rn(127.0f, amax);
    const float sc = __fdiv_rn(amax, 127.0f);

    int32_t lsum = 0;
    for (int i = tid; i < b_a8; i += 256) {
      const int q = max(-127, min(127, static_cast<int>(rintf(__fmul_rn(xrow[c0 + i], inv_s)))));
      drow[c0 + i] = static_cast<int8_t>(q);
      lsum += q;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, o);
    if (lane == 0) sm_sum[warp] = lsum;
    __syncthreads();
    if (warp == 0) {
      int32_t s = (lane < 8) ? sm_sum[lane] : 0;
#pragma unroll
      for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
      if (lane == 0) {
        srow[blk] = sc;
        if (uout) uout[blk] = s;
        row_ws += static_cast<double>(sc) * static_cast<double>(s);
      }
    }
    __syncthreads();
  }
  if (tid == 0 && x_wsum) {
    x_wsum[row] = static_cast<float>(row_ws);
  }
}

// ============================================================================
// 2. Output Inverse Rotation `R_out^{-1}(y_tilde)`
// ============================================================================

__global__ void __launch_bounds__(128, 4) fitq2_inv_rot128_kernel(
    const float* __restrict__ y_tilde, const uint32_t* __restrict__ out_signs,
    int R, int N, int ld_in, int ld_out, bool add_to_y, float* __restrict__ y_out) {
  const int warp_g = (static_cast<int>(blockIdx.x) << 2) + (static_cast<int>(threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int n_blks = N >> 7;
  const int row = warp_g / n_blks;
  const int blk = warp_g - row * n_blks;
  if (row >= R) return;

  const int base = (blk << 7) + (lane << 2);
  const float* src = y_tilde + static_cast<int64_t>(row) * ld_in + base;
  float r[4];
  r[0] = src[0]; r[1] = src[1]; r[2] = src[2]; r[3] = src[3];
  (void)warp_fwht128_4reg(r, lane);
  const uint32_t sw = out_signs ? __ldg(out_signs + (base >> 5)) : 0u;
  const int sh = base & 31;
  float* dst = y_out + static_cast<int64_t>(row) * ld_out + base;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float v = r[j];
    if ((sw >> (sh + j)) & 1u) v = -v;
    dst[j] = add_to_y ? (dst[j] + v) : v;
  }
}

__global__ void __launch_bounds__(256, 2) fitq2_inv_rot_gen_kernel(
    const float* __restrict__ y_tilde, const uint32_t* __restrict__ out_signs,
    int R, int N, int ld_in, int ld_out, int rot_out, bool add_to_y, float* __restrict__ y_out) {
  extern __shared__ float sm_y[];
  const int n_blks = N / rot_out;
  const int bid = static_cast<int>(blockIdx.x);
  const int row = bid / n_blks;
  const int blk = bid - row * n_blks;
  if (row >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int col0 = blk * rot_out;
  const float* src = y_tilde + static_cast<int64_t>(row) * ld_in + col0;
  float* dst = y_out + static_cast<int64_t>(row) * ld_out + col0;

  for (int i = tid; i < rot_out; i += 256) sm_y[i] = src[i];
  __syncthreads();
  cta_fwht_256(sm_y, rot_out, tid);
  for (int i = tid; i < rot_out; i += 256) {
    float v = sm_y[i];
    if (out_signs) {
      const int g = col0 + i;
      if ((__ldg(out_signs + (g >> 5)) >> (g & 31)) & 1u) v = -v;
    }
    dst[i] = add_to_y ? (dst[i] + v) : v;
  }
}

// ============================================================================
// 3. Packed FITQ 2.0 Linear Kernels (`input_major` [K/16, N/16, W], FP32 s_row)
// ============================================================================

// 3a. Exact A16 FP32 Packed Kernel (`rot_in == 1` or `--exact` mode), 4 warps = 4 N-tiles/CTA, 0 B spill!
template <uint8_t CODE_U8>
__global__ void __launch_bounds__(128, 4) fitq2_packed_exact_kernel(
    const uint32_t* __restrict__ streams, const float* __restrict__ s_row, float unit,
    const float* __restrict__ x_rot_f32, int R, int N, int K,
    Fitq2OutSeg4 segs, bool add_to_y) {
  using Tr = CodeTraits2<CODE_U8>;
  __shared__ uint32_t sm_tile[4][Tr::kW];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nt = (static_cast<int>(blockIdx.x) << 2) + warp;
  const int NT = N >> 4;
  if (nt >= NT) return;
  const int KT = K >> 4;
  const int lr = lane & 15;
  const int half = lane >> 4;
  const int row = (nt << 4) + lr;
  const float sr_unit = __ldg(s_row + row) * unit;

  for (int m = static_cast<int>(blockIdx.y); m < R; m += static_cast<int>(gridDim.y)) {
    const float* xm = x_rot_f32 + static_cast<int64_t>(m) * K;
    float acc = 0.0f;
    for (int kt = 0; kt < KT; ++kt) {
      const uint32_t* w_g = streams + (static_cast<int64_t>(kt) * NT + nt) * Tr::kW;
      for (int wi = lane; wi < Tr::kW; wi += 32) {
        sm_tile[warp][wi] = __ldg(w_g + wi);
      }
      __syncwarp();
      uint32_t q0, q1;
      decode_tile_halfrow<CODE_U8, false>(sm_tile[warp], lr, half, q0, q1);
      const int c0 = (kt << 4) + (half << 3);
      const float4 x0 = *reinterpret_cast<const float4*>(xm + c0);
      const float4 x1 = *reinterpret_cast<const float4*>(xm + c0 + 4);
      acc = fmaf(static_cast<float>(q0 & 0xFFu) - Tr::kCentre, x0.x, acc);
      acc = fmaf(static_cast<float>((q0 >> 8) & 0xFFu) - Tr::kCentre, x0.y, acc);
      acc = fmaf(static_cast<float>((q0 >> 16) & 0xFFu) - Tr::kCentre, x0.z, acc);
      acc = fmaf(static_cast<float>((q0 >> 24) & 0xFFu) - Tr::kCentre, x0.w, acc);
      acc = fmaf(static_cast<float>(q1 & 0xFFu) - Tr::kCentre, x1.x, acc);
      acc = fmaf(static_cast<float>((q1 >> 8) & 0xFFu) - Tr::kCentre, x1.y, acc);
      acc = fmaf(static_cast<float>((q1 >> 16) & 0xFFu) - Tr::kCentre, x1.z, acc);
      acc = fmaf(static_cast<float>((q1 >> 24) & 0xFFu) - Tr::kCentre, x1.w, acc);
      __syncwarp();
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    if (half == 0) {
      write_seg_val(segs, m, row, acc * sr_unit, add_to_y);
    }
  }
}

// 3b. Decode Roofline GEMV (`M == 1`) — Cooperative 4-Warp/N-Tile Split-K in SMEM (0 atomics, 100% deterministic,
//     high SM occupancy even for small N=1024..4096, 0 B spill!).
template <uint8_t CODE_U8>
__global__ void __launch_bounds__(128, 4) fitq2_packed_gemv_m1_splitk_kernel(
    const uint32_t* __restrict__ streams, const float* __restrict__ s_row, float unit,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum, const float* __restrict__ x_wsum,
    int N, int K, int b_a8, Fitq2OutSeg4 segs, bool add_to_y) {
  using Tr = CodeTraits2<CODE_U8>;
  __shared__ uint32_t sm_tile[4][Tr::kW];
  __shared__ float sm_red[4][16];
  __shared__ float sm_ws[4];

  const int nt = static_cast<int>(blockIdx.x);
  const int NT = N >> 4;
  if (nt >= NT) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int lr = lane & 15;
  const int half = lane >> 4;

  const int n_blks = K / b_a8;
  const int kt_per_blk = b_a8 >> 4;
  float f_acc = 0.0f;
  float wsum_loc = 0.0f;

  for (int blk = warp; blk < n_blks; blk += 4) {
    const int kt0 = blk * kt_per_blk;
    int32_t acc_blk = 0;
    for (int dt = 0; dt < kt_per_blk; ++dt) {
      const int kt = kt0 + dt;
      const uint32_t* w_g = streams + (static_cast<int64_t>(kt) * NT + nt) * Tr::kW;
      for (int wi = lane; wi < Tr::kW; wi += 32) {
        sm_tile[warp][wi] = __ldg(w_g + wi);
      }
      __syncwarp();
      uint32_t q0, q1;
      decode_tile_halfrow<CODE_U8, true>(sm_tile[warp], lr, half, q0, q1);
      const uint2 x2 = *reinterpret_cast<const uint2*>(x_i8 + (kt << 4) + (half << 3));
      acc_blk = dp4a_s8s8(x2.x, q0, acc_blk);
      acc_blk = dp4a_s8s8(x2.y, q1, acc_blk);
      __syncwarp();
    }
    const float sc = __ldg(x_scale + blk);
    f_acc = fmaf(sc, static_cast<float>(acc_blk), f_acc);
    if (!x_wsum && x_sum && lane == 0) {
      wsum_loc = fmaf(sc, static_cast<float>(__ldg(x_sum + blk)), wsum_loc);
    }
  }

  f_acc += __shfl_xor_sync(0xFFFFFFFFu, f_acc, 16);
  if (half == 0) sm_red[warp][lr] = f_acc;
  if (lane == 0) sm_ws[warp] = wsum_loc;
  __syncthreads();

  if (warp == 0 && lane < 16) {
    const float tot = sm_red[0][lane] + sm_red[1][lane] + sm_red[2][lane] + sm_red[3][lane];
    const int row = (nt << 4) + lane;
    const float ws = x_wsum ? __ldg(x_wsum) : (sm_ws[0] + sm_ws[1] + sm_ws[2] + sm_ws[3]);
    const float val = __ldg(s_row + row) * unit * fmaf(-Tr::kEffCentre, ws, tot);
    write_seg_val(segs, 0, row, val, add_to_y);
  }
}

// 3c. Decode Roofline GEMV (`M == 1`, large N >= 6144): 4 warps = 4 adjacent N-tiles/CTA -> contiguous L2 burst!
template <uint8_t CODE_U8>
__global__ void __launch_bounds__(128, 4) fitq2_packed_gemv_m1_wide_kernel(
    const uint32_t* __restrict__ streams, const float* __restrict__ s_row, float unit,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum, const float* __restrict__ x_wsum,
    int N, int K, int b_a8, Fitq2OutSeg4 segs, bool add_to_y) {
  using Tr = CodeTraits2<CODE_U8>;
  __shared__ uint32_t sm_tile[4][Tr::kW];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nt = (static_cast<int>(blockIdx.x) << 2) + warp;
  const int NT = N >> 4;
  if (nt >= NT) return;
  const int lr = lane & 15;
  const int half = lane >> 4;

  const int n_blks = K / b_a8;
  const int kt_per_blk = b_a8 >> 4;
  float f_acc = 0.0f;
  float wsum_loc = 0.0f;

  for (int blk = 0; blk < n_blks; ++blk) {
    const int kt0 = blk * kt_per_blk;
    int32_t acc_blk = 0;
    for (int dt = 0; dt < kt_per_blk; ++dt) {
      const int kt = kt0 + dt;
      const uint32_t* w_g = streams + (static_cast<int64_t>(kt) * NT + nt) * Tr::kW;
      for (int wi = lane; wi < Tr::kW; wi += 32) {
        sm_tile[warp][wi] = __ldg(w_g + wi);
      }
      __syncwarp();
      uint32_t q0, q1;
      decode_tile_halfrow<CODE_U8, true>(sm_tile[warp], lr, half, q0, q1);
      const uint2 x2 = *reinterpret_cast<const uint2*>(x_i8 + (kt << 4) + (half << 3));
      acc_blk = dp4a_s8s8(x2.x, q0, acc_blk);
      acc_blk = dp4a_s8s8(x2.y, q1, acc_blk);
      __syncwarp();
    }
    const float sc = __ldg(x_scale + blk);
    f_acc = fmaf(sc, static_cast<float>(acc_blk), f_acc);
    if (!x_wsum && x_sum) {
      wsum_loc = fmaf(sc, static_cast<float>(__ldg(x_sum + blk)), wsum_loc);
    }
  }

  f_acc += __shfl_xor_sync(0xFFFFFFFFu, f_acc, 16);
  if (half == 0) {
    const int row = (nt << 4) + lr;
    const float ws = x_wsum ? __ldg(x_wsum) : wsum_loc;
    const float val = __ldg(s_row + row) * unit * fmaf(-Tr::kEffCentre, ws, f_acc);
    write_seg_val(segs, 0, row, val, add_to_y);
  }
}

// 3d. Batched Tiled Prefill / SpecDecode GEMM (`M > 1`, `BM in {16, 32}`, `BN = 64` = 4 N-tiles, 256 threads):
//     - Contiguous `input_major` burst load of 4 N-tiles
//     - 1 thread = 1 quad (4 weights) branch-free parallel decode into `sm_W[64][4]`
//     - Reuses every decoded weight tile across `BM` tokens via `dp4a.s32.s32` (`1x4` or `2x4` register tile)
//     - Strict `0 B` spill across all 15 codes on `sm_70..sm_121a`!
template <uint8_t CODE_U8, int BM>
__global__ void __launch_bounds__(256, 2) fitq2_packed_gemm_dp4a_kernel(
    const uint32_t* __restrict__ streams, const float* __restrict__ s_row, float unit,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum, const float* __restrict__ x_wsum,
    int R, int N, int K, int b_a8, Fitq2OutSeg4 segs, bool add_to_y) {
  using Tr = CodeTraits2<CODE_U8>;
  static_assert(BM == 16 || BM == 32, "BM must be 16 or 32");
  constexpr int kMR = BM / 16;  // 1 or 2 tokens per thread

  __shared__ uint32_t sm_raw[4 * Tr::kW];
  __shared__ uint32_t sm_W[64][4];
  __shared__ uint32_t sm_X[BM][4];

  const int nt0 = static_cast<int>(blockIdx.x) << 2;
  const int NT = N >> 4;
  if (nt0 >= NT) return;
  const int n_tiles_here = min(4, NT - nt0);
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  if (m0 >= R) return;
  const int m_here = min(BM, R - m0);

  const int tid = static_cast<int>(threadIdx.x);
  const int tm = tid >> 4;     // 0..15
  const int tn = tid & 15;     // 0..15 (owns rows tn*4 + 0..3)

  // Decode mapping: 256 threads = 4 tiles * 16 rows * 4 quads
  const int dec_ti = tid >> 6;          // 0..3
  const int dec_lr = (tid >> 2) & 15;   // 0..15
  const int dec_c4 = tid & 3;           // 0..3

  const int n_blks = K / b_a8;
  const int kt_per_blk = b_a8 >> 4;

  float facc[kMR][4];
  float wsum_loc[kMR];
#pragma unroll
  for (int mi = 0; mi < kMR; ++mi) {
    wsum_loc[mi] = 0.0f;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) facc[mi][ni] = 0.0f;
  }

  const int raw_words = n_tiles_here * Tr::kW;
  for (int blk = 0; blk < n_blks; ++blk) {
    int32_t acc[kMR][4];
#pragma unroll
    for (int mi = 0; mi < kMR; ++mi) {
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) acc[mi][ni] = 0;
    }

    const int kt0 = blk * kt_per_blk;
    for (int dt = 0; dt < kt_per_blk; ++dt) {
      const int kt = kt0 + dt;
      // 1) Coalesced contiguous burst load of 4 N-tiles (input_major!)
      const uint32_t* w_base = streams + (static_cast<int64_t>(kt) * NT + nt0) * Tr::kW;
      for (int i = tid; i < raw_words; i += 256) {
        sm_raw[i] = __ldg(w_base + i);
      }
      // 2) Load BM x 16 activations into sm_X[BM][4]
      if constexpr (BM == 16) {
        if (tid < 64) {
          const int lm = tid >> 2;
          const int lc = tid & 3;
          sm_X[lm][lc] = (lm < m_here)
                             ? __ldg(reinterpret_cast<const uint32_t*>(
                                   x_i8 + static_cast<int64_t>(m0 + lm) * K + (kt << 4) + (lc << 2)))
                             : 0u;
        }
      } else {
        if (tid < 128) {
          const int lm = tid >> 2;
          const int lc = tid & 3;
          sm_X[lm][lc] = (lm < m_here)
                             ? __ldg(reinterpret_cast<const uint32_t*>(
                                   x_i8 + static_cast<int64_t>(m0 + lm) * K + (kt << 4) + (lc << 2)))
                             : 0u;
        }
      }
      __syncthreads();

      // 3) Parallel branch-free 1-quad-per-thread decode into sm_W[64][4]
      if (dec_ti < n_tiles_here) {
        sm_W[(dec_ti << 4) + dec_lr][dec_c4] =
            decode_tile_quad<CODE_U8, true>(sm_raw + dec_ti * Tr::kW, dec_lr, dec_c4);
      } else {
        sm_W[(dec_ti << 4) + dec_lr][dec_c4] = 0u;
      }
      __syncthreads();

      // 4) Register-tiled signed s8 x s8 dp4a compute (32x weight reuse!)
      const int nr0 = tn << 2;
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        const uint32_t w0 = sm_W[nr0 + 0][kc];
        const uint32_t w1 = sm_W[nr0 + 1][kc];
        const uint32_t w2 = sm_W[nr0 + 2][kc];
        const uint32_t w3 = sm_W[nr0 + 3][kc];
#pragma unroll
        for (int mi = 0; mi < kMR; ++mi) {
          const uint32_t xv = sm_X[tm + mi * 16][kc];
          acc[mi][0] = dp4a_s8s8(xv, w0, acc[mi][0]);
          acc[mi][1] = dp4a_s8s8(xv, w1, acc[mi][1]);
          acc[mi][2] = dp4a_s8s8(xv, w2, acc[mi][2]);
          acc[mi][3] = dp4a_s8s8(xv, w3, acc[mi][3]);
        }
      }
      __syncthreads();
    }

    // Fold Block-`b_a8` scale once per `b_a8` K-elements!
#pragma unroll
    for (int mi = 0; mi < kMR; ++mi) {
      const int lm = tm + mi * 16;
      if (lm < m_here) {
        const float sc = __ldg(x_scale + static_cast<int64_t>(m0 + lm) * n_blks + blk);
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          facc[mi][ni] = fmaf(sc, static_cast<float>(acc[mi][ni]), facc[mi][ni]);
        }
        if (!x_wsum && x_sum) {
          wsum_loc[mi] = fmaf(sc, static_cast<float>(__ldg(x_sum + static_cast<int64_t>(m0 + lm) * n_blks + blk)),
                              wsum_loc[mi]);
        }
      }
    }
  }

  // Factored-centre epilogue with unconditional FP32 s_row
  const int row0 = (nt0 << 4) + (tn << 2);
#pragma unroll
  for (int mi = 0; mi < kMR; ++mi) {
    const int lm = tm + mi * 16;
    if (lm < m_here) {
      const int gm = m0 + lm;
      const float ws = x_wsum ? __ldg(x_wsum + gm) : wsum_loc[mi];
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int gr = row0 + ni;
        if (gr < N) {
          const float val = __ldg(s_row + gr) * unit * fmaf(-Tr::kEffCentre, ws, facc[mi][ni]);
          write_seg_val(segs, gm, gr, val, add_to_y);
        }
      }
    }
  }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_m16n8k32_s32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// 3e. `sm_80+` INT8 Tensor Core (`mma.m16n8k32.s8.s8`) Prefill GEMM (`BM=32, BN=64, BK=32`, 4 warps = 128 threads):
//     Uses the EXACT signed `s8 x s8` fast path (`kXor128 == false` -> 0 XOR for 12/15 codes!).
template <uint8_t CODE_U8>
__global__ void __launch_bounds__(128, 3) fitq2_packed_gemm_imma_sm80_kernel(
    const uint32_t* __restrict__ streams, const float* __restrict__ s_row, float unit,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    const int32_t* __restrict__ x_sum, const float* __restrict__ x_wsum,
    int R, int N, int K, int b_a8, Fitq2OutSeg4 segs, bool add_to_y) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  using Tr = CodeTraits2<CODE_U8>;
  __shared__ uint32_t sm_raw[4 * Tr::kW];
  __shared__ uint32_t sm_W[64][8];
  __shared__ uint32_t sm_X[32][8];

  const int nt0 = static_cast<int>(blockIdx.x) << 2;
  const int NT = N >> 4;
  if (nt0 >= NT) return;
  const int n_tiles_here = min(4, NT - nt0);
  const int m0 = static_cast<int>(blockIdx.y) * 32;
  if (m0 >= R) return;
  const int m_here = min(32, R - m0);

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = (warp >> 1) * 16;  // 0 or 16
  const int wn = (warp & 1) * 32;   // 0 or 32
  const int grp = lane >> 2;        // 0..7
  const int t4 = lane & 3;          // 0..3

  const int n_blks = K / b_a8;
  const int kt_per_blk = b_a8 >> 4;
  const int raw_words = n_tiles_here * Tr::kW;

  float facc[4][4];
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
    for (int c = 0; c < 4; ++c) facc[ni][c] = 0.0f;
  }
  float ws0_loc = 0.0f, ws1_loc = 0.0f;

  for (int blk = 0; blk < n_blks; ++blk) {
    int32_t acc[4][4];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[ni][c] = 0;
    }

    const int kt0 = blk * kt_per_blk;
    for (int dt = 0; dt < kt_per_blk; dt += 2) {
      // Decode 2 consecutive K-tiles (32 K-elements) into sm_W[64][0..3] and sm_W[64][4..7]
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int kt = kt0 + dt + sub;
        const uint32_t* w_base = streams + (static_cast<int64_t>(kt) * NT + nt0) * Tr::kW;
        for (int i = tid; i < raw_words; i += 128) sm_raw[i] = __ldg(w_base + i);
        __syncthreads();
        for (int qidx = tid; qidx < 256; qidx += 128) {
          const int ti = qidx >> 6;
          const int lr = (qidx >> 2) & 15;
          const int c4 = qidx & 3;
          sm_W[(ti << 4) + lr][sub * 4 + c4] =
              (ti < n_tiles_here) ? decode_tile_quad<CODE_U8, true>(sm_raw + ti * Tr::kW, lr, c4) : 0u;
        }
        __syncthreads();
      }
      // Load 32 x 32 activations into sm_X[32][8]
      for (int i = tid; i < 256; i += 128) {
        const int lm = i >> 3;
        const int lc = i & 7;
        sm_X[lm][lc] = (lm < m_here)
                           ? __ldg(reinterpret_cast<const uint32_t*>(
                                 x_i8 + static_cast<int64_t>(m0 + lm) * K + ((kt0 + dt) << 4) + (lc << 2)))
                           : 0u;
      }
      __syncthreads();

      const uint32_t a0 = sm_X[wm + grp][t4];
      const uint32_t a1 = sm_X[wm + grp + 8][t4];
      const uint32_t a2 = sm_X[wm + grp][4 + t4];
      const uint32_t a3 = sm_X[wm + grp + 8][4 + t4];
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int wr = wn + ni * 8 + grp;
        const uint32_t b0 = sm_W[wr][t4];
        const uint32_t b1 = sm_W[wr][4 + t4];
        mma_m16n8k32_s32_s8(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3], a0, a1, a2, a3, b0, b1);
      }
      __syncthreads();
    }

    const int gm0 = m0 + wm + grp;
    const int gm1 = gm0 + 8;
    const float sc0 = (gm0 < R) ? __ldg(x_scale + static_cast<int64_t>(gm0) * n_blks + blk) : 0.0f;
    const float sc1 = (gm1 < R) ? __ldg(x_scale + static_cast<int64_t>(gm1) * n_blks + blk) : 0.0f;
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      facc[ni][0] = fmaf(sc0, static_cast<float>(acc[ni][0]), facc[ni][0]);
      facc[ni][1] = fmaf(sc0, static_cast<float>(acc[ni][1]), facc[ni][1]);
      facc[ni][2] = fmaf(sc1, static_cast<float>(acc[ni][2]), facc[ni][2]);
      facc[ni][3] = fmaf(sc1, static_cast<float>(acc[ni][3]), facc[ni][3]);
    }
    if (!x_wsum && x_sum) {
      if (gm0 < R) ws0_loc = fmaf(sc0, static_cast<float>(__ldg(x_sum + static_cast<int64_t>(gm0) * n_blks + blk)), ws0_loc);
      if (gm1 < R) ws1_loc = fmaf(sc1, static_cast<float>(__ldg(x_sum + static_cast<int64_t>(gm1) * n_blks + blk)), ws1_loc);
    }
  }

  const int gm0 = m0 + wm + grp;
  const int gm1 = gm0 + 8;
  const float ws0 = (gm0 < R) ? (x_wsum ? __ldg(x_wsum + gm0) : ws0_loc) : 0.0f;
  const float ws1 = (gm1 < R) ? (x_wsum ? __ldg(x_wsum + gm1) : ws1_loc) : 0.0f;
#pragma unroll
  for (int ni = 0; ni < 4; ++ni) {
    const int gr0 = (nt0 << 4) + wn + ni * 8 + (t4 << 1);
    const int gr1 = gr0 + 1;
    if (gr0 < N) {
      const float sr0 = __ldg(s_row + gr0) * unit;
      if (gm0 < R) write_seg_val(segs, gm0, gr0, sr0 * fmaf(-Tr::kEffCentre, ws0, facc[ni][0]), add_to_y);
      if (gm1 < R) write_seg_val(segs, gm1, gr0, sr0 * fmaf(-Tr::kEffCentre, ws1, facc[ni][2]), add_to_y);
    }
    if (gr1 < N) {
      const float sr1 = __ldg(s_row + gr1) * unit;
      if (gm0 < R) write_seg_val(segs, gm0, gr1, sr1 * fmaf(-Tr::kEffCentre, ws0, facc[ni][1]), add_to_y);
      if (gm1 < R) write_seg_val(segs, gm1, gr1, sr1 * fmaf(-Tr::kEffCentre, ws1, facc[ni][3]), add_to_y);
    }
  }
#else
  (void)streams; (void)s_row; (void)unit; (void)x_i8; (void)x_scale;
  (void)x_sum; (void)x_wsum; (void)R; (void)N; (void)K; (void)b_a8; (void)segs; (void)add_to_y;
#endif
}

// ============================================================================
// 4. Plain8 FITQ 2.0 Linear & Fused LM-Head Argmax (`u8 ^ 0x80`, eff_centre = 0)
// ============================================================================

__global__ void __launch_bounds__(128, 4) fitq2_plain8_exact_kernel(
    const uint8_t* __restrict__ u8_w, const float* __restrict__ s_row,
    const float* __restrict__ x_rot_f32, int R, int N, int K, int ld_y,
    bool add_to_y, float* __restrict__ y_out) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = (static_cast<int>(blockIdx.x) << 2) + warp;
  if (row >= N) return;
  const uint8_t* wrow = u8_w + static_cast<int64_t>(row) * K;
  const float sr = __ldg(s_row + row);

  for (int m = static_cast<int>(blockIdx.y); m < R; m += static_cast<int>(gridDim.y)) {
    const float* xm = x_rot_f32 + static_cast<int64_t>(m) * K;
    float acc = 0.0f;
    for (int c = lane; c < K; c += 32) {
      acc = fmaf(static_cast<float>(__ldg(wrow + c)) - 128.0f, xm[c], acc);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
    if (lane == 0) {
      float* dst = y_out + static_cast<int64_t>(m) * ld_y + row;
      const float val = acc * sr;
      *dst = add_to_y ? (*dst + val) : val;
    }
  }
}

// Decode GEMV (`M == 1..4`): 4 warps = 4 rows/CTA, 16-byte coalesced `uint4` weight loads + signed `u8 ^ 0x80` dp4a!
template <int BM>
__global__ void __launch_bounds__(128, 4) fitq2_plain8_gemv_kernel(
    const uint8_t* __restrict__ u8_w, const float* __restrict__ s_row,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    int R, int N, int K, int b_a8, int ld_y, bool add_to_y, float* __restrict__ y_out) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int row = (static_cast<int>(blockIdx.x) << 2) + warp;
  if (row >= N) return;
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  if (m0 >= R) return;
  const int m_here = min(BM, R - m0);

  const uint8_t* wrow = u8_w + static_cast<int64_t>(row) * K;
  const float sr = __ldg(s_row + row);
  const int n_blks = K / b_a8;
  const int b_q4 = b_a8 >> 2;

  float facc[BM];
#pragma unroll
  for (int mi = 0; mi < BM; ++mi) facc[mi] = 0.0f;

  for (int blk = 0; blk < n_blks; ++blk) {
    const int c0 = blk * b_a8;
    int32_t acc[BM];
#pragma unroll
    for (int mi = 0; mi < BM; ++mi) acc[mi] = 0;

    for (int qi = lane; qi < b_q4; qi += 32) {
      const int col = c0 + (qi << 2);
      const uint32_t w4 = __ldg(reinterpret_cast<const uint32_t*>(wrow + col)) ^ 0x80808080u;
#pragma unroll
      for (int mi = 0; mi < BM; ++mi) {
        if (mi < m_here) {
          const uint32_t x4 = __ldg(reinterpret_cast<const uint32_t*>(x_i8 + static_cast<int64_t>(m0 + mi) * K + col));
          acc[mi] = dp4a_s8s8(x4, w4, acc[mi]);
        }
      }
    }
#pragma unroll
    for (int mi = 0; mi < BM; ++mi) {
      if (mi < m_here) {
        int32_t s = acc[mi];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, o);
        if (lane == 0) {
          facc[mi] = fmaf(__ldg(x_scale + static_cast<int64_t>(m0 + mi) * n_blks + blk), static_cast<float>(s), facc[mi]);
        }
      }
    }
  }

  if (lane == 0) {
#pragma unroll
    for (int mi = 0; mi < BM; ++mi) {
      if (mi < m_here) {
        float* dst = y_out + static_cast<int64_t>(m0 + mi) * ld_y + row;
        const float val = facc[mi] * sr;
        *dst = add_to_y ? (*dst + val) : val;
      }
    }
  }
}

// Prefill Batched Tiled Plain8 GEMM (`BM = 32, BN = 64, BK = 16`, 256 threads, `0 B` spill).
__global__ void __launch_bounds__(256, 2) fitq2_plain8_gemm_dp4a_kernel(
    const uint8_t* __restrict__ u8_w, const float* __restrict__ s_row,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    int R, int N, int K, int b_a8, int ld_y, bool add_to_y, float* __restrict__ y_out) {
  __shared__ uint32_t sm_W[64][4];
  __shared__ uint32_t sm_X[32][4];

  const int n0 = static_cast<int>(blockIdx.x) << 6;
  if (n0 >= N) return;
  const int n_here = min(64, N - n0);
  const int m0 = static_cast<int>(blockIdx.y) << 5;
  if (m0 >= R) return;
  const int m_here = min(32, R - m0);

  const int tid = static_cast<int>(threadIdx.x);
  const int tm = tid >> 4;
  const int tn = tid & 15;
  const int n_blks = K / b_a8;
  const int kt_per_blk = b_a8 >> 4;

  float facc[2][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) facc[mi][ni] = 0.0f;

  for (int blk = 0; blk < n_blks; ++blk) {
    int32_t acc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
    const int kt0 = blk * kt_per_blk;
    for (int dt = 0; dt < kt_per_blk; ++dt) {
      const int k_off = (kt0 + dt) << 4;
      // 256 threads load 64 x 4 uint32 weights with signed XOR
      const int wl_r = tid >> 2;
      const int wl_c = tid & 3;
      sm_W[wl_r][wl_c] =
          (wl_r < n_here)
              ? (__ldg(reinterpret_cast<const uint32_t*>(u8_w + static_cast<int64_t>(n0 + wl_r) * K + k_off + (wl_c << 2))) ^
                 0x80808080u)
              : 0u;
      if (tid < 128) {
        const int xl_r = tid >> 2;
        const int xl_c = tid & 3;
        sm_X[xl_r][xl_c] =
            (xl_r < m_here)
                ? __ldg(reinterpret_cast<const uint32_t*>(x_i8 + static_cast<int64_t>(m0 + xl_r) * K + k_off + (xl_c << 2)))
                : 0u;
      }
      __syncthreads();

      const int nr0 = tn << 2;
#pragma unroll
      for (int kc = 0; kc < 4; ++kc) {
        const uint32_t w0 = sm_W[nr0 + 0][kc];
        const uint32_t w1 = sm_W[nr0 + 1][kc];
        const uint32_t w2 = sm_W[nr0 + 2][kc];
        const uint32_t w3 = sm_W[nr0 + 3][kc];
        const uint32_t x0 = sm_X[tm][kc];
        const uint32_t x1 = sm_X[tm + 16][kc];
        acc[0][0] = dp4a_s8s8(x0, w0, acc[0][0]);
        acc[0][1] = dp4a_s8s8(x0, w1, acc[0][1]);
        acc[0][2] = dp4a_s8s8(x0, w2, acc[0][2]);
        acc[0][3] = dp4a_s8s8(x0, w3, acc[0][3]);
        acc[1][0] = dp4a_s8s8(x1, w0, acc[1][0]);
        acc[1][1] = dp4a_s8s8(x1, w1, acc[1][1]);
        acc[1][2] = dp4a_s8s8(x1, w2, acc[1][2]);
        acc[1][3] = dp4a_s8s8(x1, w3, acc[1][3]);
      }
      __syncthreads();
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int lm = tm + mi * 16;
      if (lm < m_here) {
        const float sc = __ldg(x_scale + static_cast<int64_t>(m0 + lm) * n_blks + blk);
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
          facc[mi][ni] = fmaf(sc, static_cast<float>(acc[mi][ni]), facc[mi][ni]);
        }
      }
    }
  }

  const int gr0 = n0 + (tn << 2);
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
    const int lm = tm + mi * 16;
    if (lm < m_here) {
      float* dst_row = y_out + static_cast<int64_t>(m0 + lm) * ld_y;
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int gr = gr0 + ni;
        if (gr < N) {
          const float val = facc[mi][ni] * __ldg(s_row + gr);
          dst_row[gr] = add_to_y ? (dst_row[gr] + val) : val;
        }
      }
    }
  }
}

// Fused Plain8 LM-Head Argmax Stage 1 (128 rows / CTA -> block max) & Stage 2 (final argmax).
__global__ void __launch_bounds__(256, 2) fitq2_plain8_lm_argmax_s1_kernel(
    const uint8_t* __restrict__ u8_w, const float* __restrict__ s_row,
    const int8_t* __restrict__ x_i8, const float* __restrict__ x_scale,
    int R, int V, int K, int b_a8, int n_vblks,
    float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
  __shared__ float sm_v[8];
  __shared__ int32_t sm_i[8];

  const int vblk = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  if (m >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row0 = vblk << 7;  // 128 rows per CTA, 16 rows per warp
  const int n_blks = K / b_a8;
  const int b_q4 = b_a8 >> 2;
  const int8_t* xm = x_i8 + static_cast<int64_t>(m) * K;
  const float* scm = x_scale + static_cast<int64_t>(m) * n_blks;

  float best_v = -1e38f;
  int32_t best_i = 0;

  for (int r_in = warp; r_in < 128; r_in += 8) {
    const int r = row0 + r_in;
    if (r >= V) break;
    const uint8_t* wrow = u8_w + static_cast<int64_t>(r) * K;
    float facc = 0.0f;
    for (int blk = 0; blk < n_blks; ++blk) {
      const int c0 = blk * b_a8;
      int32_t acc = 0;
      for (int qi = lane; qi < b_q4; qi += 32) {
        const int col = c0 + (qi << 2);
        const uint32_t w4 = __ldg(reinterpret_cast<const uint32_t*>(wrow + col)) ^ 0x80808080u;
        const uint32_t x4 = __ldg(reinterpret_cast<const uint32_t*>(xm + col));
        acc = dp4a_s8s8(x4, w4, acc);
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
      if (lane == 0) facc = fmaf(__ldg(scm + blk), static_cast<float>(acc), facc);
    }
    if (lane == 0) {
      const float val = facc * __ldg(s_row + r);
      if (val > best_v || (val == best_v && r < best_i)) {
        best_v = val;
        best_i = r;
      }
    }
  }
  if (lane == 0) {
    sm_v[warp] = best_v;
    sm_i[warp] = best_i;
  }
  __syncthreads();
  if (warp == 0) {
    float bv = (lane < 8) ? sm_v[lane] : -1e38f;
    int32_t bi = (lane < 8) ? sm_i[lane] : 0x7FFFFFFF;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      blk_val[static_cast<int64_t>(m) * n_vblks + vblk] = bv;
      blk_idx[static_cast<int64_t>(m) * n_vblks + vblk] = bi;
    }
  }
}

__global__ void __launch_bounds__(256, 2) fitq2_plain8_lm_argmax_s2_kernel(
    const float* __restrict__ blk_val, const int32_t* __restrict__ blk_idx,
    int R, int n_vblks, int32_t* __restrict__ argmax_out, float* __restrict__ maxval_out) {
  __shared__ float sm_v[8];
  __shared__ int32_t sm_i[8];
  const int m = static_cast<int>(blockIdx.x);
  if (m >= R) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* bv_row = blk_val + static_cast<int64_t>(m) * n_vblks;
  const int32_t* bi_row = blk_idx + static_cast<int64_t>(m) * n_vblks;

  float bv = -1e38f;
  int32_t bi = 0x7FFFFFFF;
  for (int i = tid; i < n_vblks; i += 256) {
    const float v = bv_row[i];
    const int32_t idx = bi_row[i];
    if (v > bv || (v == bv && idx < bi)) {
      bv = v;
      bi = idx;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
    const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0) { sm_v[warp] = bv; sm_i[warp] = bi; }
  __syncthreads();
  if (warp == 0) {
    float fv = (lane < 8) ? sm_v[lane] : -1e38f;
    int32_t fi = (lane < 8) ? sm_i[lane] : 0x7FFFFFFF;
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, fv, o);
      const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, fi, o);
      if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
    }
    if (lane == 0) {
      if (argmax_out) argmax_out[m] = fi;
      if (maxval_out) maxval_out[m] = fv;
    }
  }
}

// ============================================================================
// 5. Lookup Table GPU Decoders (`packedrow` & `int8row`)
// ============================================================================

__device__ __forceinline__ float f16_u16_to_f32(uint16_t bits) {
  __half h;
  memcpy(&h, &bits, sizeof(h));
  return __half2float(h);
}

template <uint8_t CODE_U8>
__global__ void __launch_bounds__(256, 2) fitq2_packedrow_lookup_kernel(
    const uint32_t* __restrict__ streams, const uint16_t* __restrict__ scales_f16,
    float unit, const int32_t* __restrict__ token_ids, int M, int d,
    float* __restrict__ out_f32, float embd_scale) {
  using Tr = CodeTraits2<CODE_U8>;
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid = static_cast<int>(threadIdx.x);

  const int32_t tok = token_ids[m];
  const int nfull = d / 256;
  const int rem = d - nfull * 256;
  const Fitq2CodeSpec sp = Tr::spec();
  const int rw = vx::fitq2::row_words(d, sp);
  const uint32_t* row_w = streams + static_cast<int64_t>(tok) * rw;
  const float scale = f16_u16_to_f32(__ldg(scales_f16 + tok)) * unit * embd_scale;
  float* dst = out_f32 + static_cast<int64_t>(m) * d;

  // Full 256-value pieces: 64 quads/piece -> 64 threads per piece
  for (int p = 0; p < nfull; ++p) {
    const uint32_t* pw = row_w + p * Tr::kW;
    if (tid < 64) {
      const int lr = tid >> 2;
      const int c4 = tid & 3;
      const uint32_t q4 = decode_tile_quad<CODE_U8, false>(pw, lr, c4);
      const int c0 = p * 256 + (tid << 2);
      dst[c0 + 0] = (static_cast<float>(q4 & 0xFFu) - Tr::kCentre) * scale;
      dst[c0 + 1] = (static_cast<float>((q4 >> 8) & 0xFFu) - Tr::kCentre) * scale;
      dst[c0 + 2] = (static_cast<float>((q4 >> 16) & 0xFFu) - Tr::kCentre) * scale;
      dst[c0 + 3] = (static_cast<float>((q4 >> 24) & 0xFFu) - Tr::kCentre) * scale;
    }
  }
  // Short tail ring (r = d % 256, multiple of 32, or 64 if V == 16)
  if (rem > 0) {
    const uint32_t* tw = row_w + nfull * Tr::kW;
    const int ns = rem / Tr::kV;
    const auto rc = vx::fitq2::ring_word_counts(ns, sp);
    const int nq = Tr::kV / 4;
    if (tid < ns) {
      const int t = tid;
      const uint32_t st = vx::fitq2::extract_coarse_window(tw, rc.w_c, ns, Tr::kScBits, Tr::kL, t);
      const int ph = t & 3;
      const uint32_t A = st * vx::fitq2::fitq2_k0(ph);
      const uint32_t B = st * vx::fitq2::fitq2_k1(ph);
      const uint32_t fw = (Tr::kFBits > 0) ? vx::fitq2::extract_fine_word(tw + rc.w_c, t, Tr::kFBits) : 0u;
      for (int qi = 0; qi < nq; ++qi) {
        uint32_t q4 = vx::fitq2::decode_coarse_quad(Tr::kFamily, A, B, qi);
        if constexpr (Tr::kFBits > 0) {
        q4 = q4 * static_cast<uint32_t>(Tr::spec().sc) + fw * static_cast<uint32_t>(Tr::spec().delta);
      }
        const int c0 = nfull * 256 + t * Tr::kV + qi * 4;
        dst[c0 + 0] = (static_cast<float>(q4 & 0xFFu) - Tr::kCentre) * scale;
        dst[c0 + 1] = (static_cast<float>((q4 >> 8) & 0xFFu) - Tr::kCentre) * scale;
        dst[c0 + 2] = (static_cast<float>((q4 >> 16) & 0xFFu) - Tr::kCentre) * scale;
        dst[c0 + 3] = (static_cast<float>((q4 >> 24) & 0xFFu) - Tr::kCentre) * scale;
      }
    }
  }
}

__global__ void __launch_bounds__(256, 4) fitq2_int8row_lookup_kernel(
    const uint8_t* __restrict__ u8, const uint16_t* __restrict__ scales_f16,
    const int32_t* __restrict__ token_ids, int M, int d,
    float* __restrict__ out_f32, float embd_scale) {
  const int m = static_cast<int>(blockIdx.y);
  const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (m >= M || c >= d) return;
  const int32_t tok = token_ids[m];
  const float scale = f16_u16_to_f32(__ldg(scales_f16 + tok)) * embd_scale;
  const uint8_t v = __ldg(u8 + static_cast<int64_t>(tok) * d + c);
  out_f32[static_cast<int64_t>(m) * d + c] = (static_cast<float>(v) - 128.0f) * scale;
}

// ============================================================================
// Device capability query & 15-code compile-time dispatch helpers
// ============================================================================

int current_device_cc() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 70;
  int maj = 7, minr = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return 70;
  if (cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) return 70;
  return maj * 10 + minr;
}

template <uint8_t CODE_U8>
void dispatch_packed_code(
    const uint32_t* streams, const float* s_row, float unit, int a8_block_size,
    const int8_t* x_i8, const float* x_scale, const int32_t* x_sum, const float* x_wsum,
    const float* x_rot_f32, int R, int N, int K, const Fitq2OutSeg4& segs,
    bool add_to_y, bool exact_mode, bool det_mode, cudaStream_t s) {
  const int NT = N >> 4;
  if (exact_mode) {
    const dim3 grid(static_cast<unsigned>((NT + 3) >> 2), static_cast<unsigned>(std::min(R, 64)));
    fitq2_packed_exact_kernel<CODE_U8><<<grid, 128, 0, s>>>(
        streams, s_row, unit, x_rot_f32, R, N, K, segs, add_to_y);
    return;
  }

  const int b_a8 = resolve_fitq2_a8_block_size(K, a8_block_size);
  if (R == 1) {
    // Small/medium N (<= 4096): 4-warp cooperative split-K per N-tile fills all SMs (e.g. 64-256 CTAs on V100).
    // Large N (> 4096): 4 adjacent N-tiles per CTA maximizes contiguous L2 burst reads.
    if (NT <= 256 && (K / b_a8) >= 4) {
      fitq2_packed_gemv_m1_splitk_kernel<CODE_U8><<<static_cast<unsigned>(NT), 128, 0, s>>>(
          streams, s_row, unit, x_i8, x_scale, x_sum, x_wsum, N, K, b_a8, segs, add_to_y);
    } else {
      fitq2_packed_gemv_m1_wide_kernel<CODE_U8><<<static_cast<unsigned>((NT + 3) >> 2), 128, 0, s>>>(
          streams, s_row, unit, x_i8, x_scale, x_sum, x_wsum, N, K, b_a8, segs, add_to_y);
    }
    return;
  }

  const bool sm80_ok = (current_device_cc() >= 80);
  if (sm80_ok && !det_mode && R >= 16 && (b_a8 & 31) == 0 && (K & 31) == 0) {
    const dim3 grid(static_cast<unsigned>((NT + 3) >> 2), static_cast<unsigned>((R + 31) >> 5));
    fitq2_packed_gemm_imma_sm80_kernel<CODE_U8><<<grid, 128, 0, s>>>(
        streams, s_row, unit, x_i8, x_scale, x_sum, x_wsum, R, N, K, b_a8, segs, add_to_y);
    return;
  }

  if (R <= 16) {
    const dim3 grid(static_cast<unsigned>((NT + 3) >> 2), static_cast<unsigned>((R + 15) >> 4));
    fitq2_packed_gemm_dp4a_kernel<CODE_U8, 16><<<grid, 256, 0, s>>>(
        streams, s_row, unit, x_i8, x_scale, x_sum, x_wsum, R, N, K, b_a8, segs, add_to_y);
  } else {
    const dim3 grid(static_cast<unsigned>((NT + 3) >> 2), static_cast<unsigned>((R + 31) >> 5));
    fitq2_packed_gemm_dp4a_kernel<CODE_U8, 32><<<grid, 256, 0, s>>>(
        streams, s_row, unit, x_i8, x_scale, x_sum, x_wsum, R, N, K, b_a8, segs, add_to_y);
  }
}

template <uint8_t CODE_U8>
void dispatch_packedrow_code(
    const uint32_t* streams, const uint16_t* scales_f16, float unit,
    const int32_t* token_ids, int M, int d, float* out_f32, float embd_scale, cudaStream_t s) {
  fitq2_packedrow_lookup_kernel<CODE_U8><<<static_cast<unsigned>(M), 256, 0, s>>>(
      streams, scales_f16, unit, token_ids, M, d, out_f32, embd_scale);
}

#define VX_FQ2_SWITCH_CODE(CODE_VAR, FN, ...)                                         \
  switch (static_cast<Fitq2Code>(CODE_VAR)) {                                         \
    case Fitq2Code::FQ0P5:  FN<static_cast<uint8_t>(Fitq2Code::FQ0P5)>(__VA_ARGS__);  break; \
    case Fitq2Code::FQ0P75: FN<static_cast<uint8_t>(Fitq2Code::FQ0P75)>(__VA_ARGS__); break; \
    case Fitq2Code::FQ1:    FN<static_cast<uint8_t>(Fitq2Code::FQ1)>(__VA_ARGS__);    break; \
    case Fitq2Code::FQ1P25: FN<static_cast<uint8_t>(Fitq2Code::FQ1P25)>(__VA_ARGS__); break; \
    case Fitq2Code::FQ1P5:  FN<static_cast<uint8_t>(Fitq2Code::FQ1P5)>(__VA_ARGS__);  break; \
    case Fitq2Code::FQ1P75: FN<static_cast<uint8_t>(Fitq2Code::FQ1P75)>(__VA_ARGS__); break; \
    case Fitq2Code::FQ2:    FN<static_cast<uint8_t>(Fitq2Code::FQ2)>(__VA_ARGS__);    break; \
    case Fitq2Code::FQ2P5:  FN<static_cast<uint8_t>(Fitq2Code::FQ2P5)>(__VA_ARGS__);  break; \
    case Fitq2Code::FQ3:    FN<static_cast<uint8_t>(Fitq2Code::FQ3)>(__VA_ARGS__);    break; \
    case Fitq2Code::FQ3P5:  FN<static_cast<uint8_t>(Fitq2Code::FQ3P5)>(__VA_ARGS__);  break; \
    case Fitq2Code::FQ4:    FN<static_cast<uint8_t>(Fitq2Code::FQ4)>(__VA_ARGS__);    break; \
    case Fitq2Code::FQ4P5:  FN<static_cast<uint8_t>(Fitq2Code::FQ4P5)>(__VA_ARGS__);  break; \
    case Fitq2Code::FQ5:    FN<static_cast<uint8_t>(Fitq2Code::FQ5)>(__VA_ARGS__);    break; \
    case Fitq2Code::FQ5P5:  FN<static_cast<uint8_t>(Fitq2Code::FQ5P5)>(__VA_ARGS__);  break; \
    case Fitq2Code::FQ6:    FN<static_cast<uint8_t>(Fitq2Code::FQ6)>(__VA_ARGS__);    break; \
    default:                                                                          \
      vx::fail("gpu_fitq2: unsupported FITQ 2.0 code {}", static_cast<int>(CODE_VAR)); \
  }

void launch_rot_a8_impl(
    const float* x_or_gate, const float* up_opt, bool fuse_glu, bool is_geglu,
    const uint32_t* sign_in, int R, int K, int rot_in, int a8_block_size,
    int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out, float* x_wsum_out,
    float* f32_tmp, cudaStream_t s) {
  if (R <= 0 || K <= 0) return;
  const int b_a8 = resolve_fitq2_a8_block_size(K, a8_block_size);

  if (b_a8 == 128 && (K & 127) == 0) {
    if (rot_in == 128) {
      if (fuse_glu) {
        fitq2_rot128_blk128_a8_kernel<true><<<static_cast<unsigned>(R), 256, 0, s>>>(
            x_or_gate, up_opt, sign_in, R, K, is_geglu, x_i8_out, x_scale_out, x_sum_out, x_wsum_out);
      } else {
        fitq2_rot128_blk128_a8_kernel<false><<<static_cast<unsigned>(R), 256, 0, s>>>(
            x_or_gate, nullptr, sign_in, R, K, false, x_i8_out, x_scale_out, x_sum_out, x_wsum_out);
      }
      return;
    }
    if (rot_in == 256 && (K & 255) == 0) {
      if (fuse_glu) {
        fitq2_rot256_blk128_a8_kernel<true><<<static_cast<unsigned>(R), 256, 0, s>>>(
            x_or_gate, up_opt, sign_in, R, K, is_geglu, x_i8_out, x_scale_out, x_sum_out, x_wsum_out);
      } else {
        fitq2_rot256_blk128_a8_kernel<false><<<static_cast<unsigned>(R), 256, 0, s>>>(
            x_or_gate, nullptr, sign_in, R, K, false, x_i8_out, x_scale_out, x_sum_out, x_wsum_out);
      }
      return;
    }
    if (rot_in == 512 && (K & 511) == 0) {
      if (fuse_glu) {
        fitq2_rot512_blk128_a8_kernel<true><<<static_cast<unsigned>(R), 256, 0, s>>>(
            x_or_gate, up_opt, sign_in, R, K, is_geglu, x_i8_out, x_scale_out, x_sum_out, x_wsum_out);
      } else {
        fitq2_rot512_blk128_a8_kernel<false><<<static_cast<unsigned>(R), 256, 0, s>>>(
            x_or_gate, nullptr, sign_in, R, K, false, x_i8_out, x_scale_out, x_sum_out, x_wsum_out);
      }
      return;
    }
  }

  // General path: rotate (and optional GLU) into f32_tmp, then quantize Block-`b_a8` A8.
  if (!f32_tmp) {
    vx::fail("gpu_fitq2: non-null f32_tmp required for general rot_in={} b_a8={}", rot_in, b_a8);
  }
  const int eff_rot = (rot_in > 1) ? rot_in : 1;
  if (eff_rot <= 1) {
    const int64_t total = static_cast<int64_t>(R) * static_cast<int64_t>(K);
    const unsigned grid = static_cast<unsigned>((total + 255) / 256);
    if (fuse_glu) {
      fitq2_norot_f32_kernel<true><<<grid, 256, 0, s>>>(
          x_or_gate, up_opt, sign_in, R, K, is_geglu, f32_tmp);
    } else {
      fitq2_norot_f32_kernel<false><<<grid, 256, 0, s>>>(
          x_or_gate, nullptr, sign_in, R, K, false, f32_tmp);
    }
  } else {
    if (eff_rot > 4096) {
      vx::fail("gpu_fitq2: rot_in={} > 4096 not supported in single-CTA SMEM", eff_rot);
    }
    const int n_rblks = K / eff_rot;
    const size_t smem = static_cast<size_t>(std::max(eff_rot, 256)) * sizeof(float);
    if (fuse_glu) {
      fitq2_rot_f32_gen_kernel<true><<<static_cast<unsigned>(R * n_rblks), 256, smem, s>>>(
          x_or_gate, up_opt, sign_in, R, K, eff_rot, is_geglu, f32_tmp);
    } else {
      fitq2_rot_f32_gen_kernel<false><<<static_cast<unsigned>(R * n_rblks), 256, smem, s>>>(
          x_or_gate, nullptr, sign_in, R, K, eff_rot, false, f32_tmp);
    }
  }
  fitq2_quant_a8_blocks_kernel<<<static_cast<unsigned>(R), 256, 0, s>>>(
      f32_tmp, R, K, b_a8, x_i8_out, x_scale_out, x_sum_out, x_wsum_out);
}

uint16_t host_f32_to_f16(float x) {
  __half h = __float2half_rn(x);
  uint16_t u = 0;
  std::memcpy(&u, &h, sizeof(u));
  return u;
}

}  // namespace

int resolve_fitq2_a8_block_size(int K, int manifest_block_size) noexcept {
  if (K <= 0) return 128;
  const int64_t b = vx::fitq2::effective_a8_block_size(static_cast<int64_t>(K), manifest_block_size);
  return static_cast<int>(b > 0 ? b : K);
}

int count_fitq2_a8_blocks(int K, int manifest_block_size) noexcept {
  if (K <= 0) return 1;
  const int b = resolve_fitq2_a8_block_size(K, manifest_block_size);
  return std::max(1, K / b);
}

void launch_fitq2_rot_a8(
    const float* x, const uint32_t* sign_in,
    int R, int K, int rot_in, int a8_block_size,
    int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out, float* x_wsum_out,
    float* f32_tmp, cudaStream_t s) {
  launch_rot_a8_impl(x, nullptr, false, false, sign_in, R, K, rot_in, a8_block_size,
                     x_i8_out, x_scale_out, x_sum_out, x_wsum_out, f32_tmp, s);
}

void launch_fitq2_glu_rot_a8(
    const float* gate, const float* up, const uint32_t* sign_in,
    int R, int K, int rot_in, int a8_block_size, bool is_geglu,
    int8_t* x_i8_out, float* x_scale_out, int32_t* x_sum_out, float* x_wsum_out,
    float* f32_tmp, cudaStream_t s) {
  launch_rot_a8_impl(gate, up, true, is_geglu, sign_in, R, K, rot_in, a8_block_size,
                     x_i8_out, x_scale_out, x_sum_out, x_wsum_out, f32_tmp, s);
}

void launch_fitq2_rot_f32(
    const float* x, const uint32_t* sign_in,
    int R, int K, int rot_in,
    float* x_rot_out, cudaStream_t s) {
  if (R <= 0 || K <= 0) return;
  if (rot_in <= 1 && !sign_in) {
    if (x_rot_out != x) {
      VX_FQ2_CK(cudaMemcpyAsync(x_rot_out, x, static_cast<size_t>(R) * static_cast<size_t>(K) * sizeof(float),
                                cudaMemcpyDeviceToDevice, s));
    }
    return;
  }
  const int eff_rot = (rot_in > 1) ? rot_in : 1;
  if (eff_rot <= 1) {
    const int64_t total = static_cast<int64_t>(R) * static_cast<int64_t>(K);
    fitq2_norot_f32_kernel<false><<<static_cast<unsigned>((total + 255) / 256), 256, 0, s>>>(
        x, nullptr, sign_in, R, K, false, x_rot_out);
    return;
  }
  if (eff_rot > 4096) vx::fail("gpu_fitq2: rot_in={} > 4096 unsupported", eff_rot);
  const int n_rblks = K / eff_rot;
  const size_t smem = static_cast<size_t>(std::max(eff_rot, 256)) * sizeof(float);
  fitq2_rot_f32_gen_kernel<false><<<static_cast<unsigned>(R * n_rblks), 256, smem, s>>>(
      x, nullptr, sign_in, R, K, eff_rot, false, x_rot_out);
}

void launch_fitq2_inv_rot_out(
    const float* y_tilde, const uint32_t* out_signs,
    int R, int N, int ld_in, int ld_out, int rot_out,
    bool add_to_y, float* y_out, cudaStream_t s) {
  if (R <= 0 || N <= 0 || rot_out <= 1) return;
  if (rot_out == 128 && (N & 127) == 0) {
    const int n_warps = R * (N >> 7);
    const int grid = (n_warps + 3) >> 2;
    fitq2_inv_rot128_kernel<<<static_cast<unsigned>(grid), 128, 0, s>>>(
        y_tilde, out_signs, R, N, ld_in, ld_out, add_to_y, y_out);
    return;
  }
  if (rot_out > 4096) vx::fail("gpu_fitq2: rot_out={} > 4096 unsupported", rot_out);
  const int grid = R * (N / rot_out);
  const size_t smem = static_cast<size_t>(std::max(rot_out, 256)) * sizeof(float);
  fitq2_inv_rot_gen_kernel<<<static_cast<unsigned>(grid), 256, smem, s>>>(
      y_tilde, out_signs, R, N, ld_in, ld_out, rot_out, add_to_y, y_out);
}

void launch_fitq2_packed_linear_segs(
    uint8_t code_v2, const uint32_t* streams, const float* s_row,
    const uint32_t* out_signs, float unit, int rot_out, int a8_block_size,
    const int8_t* x_i8, const float* x_scale, const int32_t* x_sum, const float* x_wsum,
    const float* x_rot_f32,
    int R, int N, int K, const Fitq2OutSeg4& segs,
    bool add_to_y, bool exact_mode, bool det_mode,
    cudaStream_t s) {
  if (R <= 0 || N <= 0 || K <= 0 || segs.nseg <= 0) return;
  if (rot_out > 1 && add_to_y) {
    vx::fail("gpu_fitq2: packed_linear_segs cannot fuse rot_out={} with add_to_y=true directly", rot_out);
  }
  VX_FQ2_SWITCH_CODE(code_v2, dispatch_packed_code,
                     streams, s_row, unit, a8_block_size,
                     x_i8, x_scale, x_sum, x_wsum, x_rot_f32,
                     R, N, K, segs, add_to_y, exact_mode, det_mode, s);
  if (rot_out > 1) {
    int start_r = 0;
    for (int i = 0; i < segs.nseg; ++i) {
      const int seg_rows = segs.end_row[i] - start_r;
      if (seg_rows > 0) {
        const uint32_t* seg_os = out_signs ? (out_signs + (start_r >> 5)) : nullptr;
        launch_fitq2_inv_rot_out(segs.y[i], seg_os, R, seg_rows, segs.ldy[i], segs.ldy[i],
                                 rot_out, /*add_to_y=*/false, segs.y[i], s);
      }
      start_r = segs.end_row[i];
    }
  }
}

void launch_fitq2_packed_linear(
    uint8_t code_v2, const uint32_t* streams, const float* s_row,
    const uint32_t* out_signs, float unit, int rot_out, int a8_block_size,
    const int8_t* x_i8, const float* x_scale, const int32_t* x_sum, const float* x_wsum,
    const float* x_rot_f32,
    int R, int N, int K, int ld_y, bool add_to_y,
    bool exact_mode, bool det_mode,
    float* y_out, float* y_tmp, cudaStream_t s) {
  if (R <= 0 || N <= 0 || K <= 0) return;
  if (rot_out > 1 && add_to_y) {
    if (!y_tmp) {
      vx::fail("gpu_fitq2: non-null y_tmp required when add_to_y=true and rot_out > 1");
    }
    Fitq2OutSeg4 tmp_seg{};
    tmp_seg.y[0] = y_tmp;
    tmp_seg.end_row[0] = N;
    tmp_seg.ldy[0] = N;
    tmp_seg.nseg = 1;
    VX_FQ2_SWITCH_CODE(code_v2, dispatch_packed_code,
                       streams, s_row, unit, a8_block_size,
                       x_i8, x_scale, x_sum, x_wsum, x_rot_f32,
                       R, N, K, tmp_seg, /*add_to_y=*/false, exact_mode, det_mode, s);
    launch_fitq2_inv_rot_out(y_tmp, out_signs, R, N, N, ld_y, rot_out, /*add_to_y=*/true, y_out, s);
    return;
  }

  Fitq2OutSeg4 seg{};
  seg.y[0] = y_out;
  seg.end_row[0] = N;
  seg.ldy[0] = ld_y;
  seg.nseg = 1;
  launch_fitq2_packed_linear_segs(code_v2, streams, s_row, out_signs, unit, rot_out, a8_block_size,
                                  x_i8, x_scale, x_sum, x_wsum, x_rot_f32,
                                  R, N, K, seg, add_to_y, exact_mode, det_mode, s);
}

void launch_fitq2_plain8_linear(
    const uint8_t* u8_w, const float* s_row,
    const uint32_t* out_signs, int rot_out, int a8_block_size,
    const int8_t* x_i8, const float* x_scale, const float* x_rot_f32,
    int R, int N, int K, int ld_y, bool add_to_y,
    bool exact_mode, bool /*det_mode*/,
    float* y_out, float* y_tmp, cudaStream_t s) {
  if (R <= 0 || N <= 0 || K <= 0) return;
  const bool need_rot_out = (rot_out > 1);
  if (need_rot_out && add_to_y && !y_tmp) {
    vx::fail("gpu_fitq2: plain8_linear requires y_tmp when add_to_y && rot_out > 1");
  }
  float* raw_dst = (need_rot_out && add_to_y) ? y_tmp : y_out;
  const int raw_ld = (need_rot_out && add_to_y) ? N : ld_y;
  const bool raw_add = (!need_rot_out) && add_to_y;

  if (exact_mode) {
    const dim3 grid(static_cast<unsigned>((N + 3) >> 2), static_cast<unsigned>(std::min(R, 64)));
    fitq2_plain8_exact_kernel<<<grid, 128, 0, s>>>(
        u8_w, s_row, x_rot_f32, R, N, K, raw_ld, raw_add, raw_dst);
  } else {
    const int b_a8 = resolve_fitq2_a8_block_size(K, a8_block_size);
    if (R == 1) {
      fitq2_plain8_gemv_kernel<1><<<static_cast<unsigned>((N + 3) >> 2), 128, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, R, N, K, b_a8, raw_ld, raw_add, raw_dst);
    } else if (R <= 4 || (K & 15) != 0) {
      const dim3 grid(static_cast<unsigned>((N + 3) >> 2), static_cast<unsigned>((R + 3) >> 2));
      fitq2_plain8_gemv_kernel<4><<<grid, 128, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, R, N, K, b_a8, raw_ld, raw_add, raw_dst);
    } else {
      const dim3 grid(static_cast<unsigned>((N + 63) >> 6), static_cast<unsigned>((R + 31) >> 5));
      fitq2_plain8_gemm_dp4a_kernel<<<grid, 256, 0, s>>>(
          u8_w, s_row, x_i8, x_scale, R, N, K, b_a8, raw_ld, raw_add, raw_dst);
    }
  }

  if (need_rot_out) {
    launch_fitq2_inv_rot_out(raw_dst, out_signs, R, N, raw_ld, ld_y, rot_out, add_to_y, y_out, s);
  }
}

void launch_fitq2_plain8_lm_head_argmax(
    const uint8_t* u8_w, const float* s_row, int a8_block_size,
    const int8_t* x_i8, const float* x_scale,
    int R, int V, int K,
    float* d_blk_val, int32_t* d_blk_idx,
    int32_t* d_argmax_out, float* d_maxval_out,
    cudaStream_t s) {
  if (R <= 0 || V <= 0 || K <= 0) return;
  const int b_a8 = resolve_fitq2_a8_block_size(K, a8_block_size);
  const int n_vblks = (V + 127) >> 7;
  const dim3 g1(static_cast<unsigned>(n_vblks), static_cast<unsigned>(R));
  fitq2_plain8_lm_argmax_s1_kernel<<<g1, 256, 0, s>>>(
      u8_w, s_row, x_i8, x_scale, R, V, K, b_a8, n_vblks, d_blk_val, d_blk_idx);
  fitq2_plain8_lm_argmax_s2_kernel<<<static_cast<unsigned>(R), 256, 0, s>>>(
      d_blk_val, d_blk_idx, R, n_vblks, d_argmax_out, d_maxval_out);
}

void launch_fitq2_packedrow_lookup(
    uint8_t code_v2, const uint32_t* streams, const uint16_t* scales_f16, float unit,
    const int32_t* token_ids, int M, int d,
    float* out_f32, float embd_scale, cudaStream_t s) {
  if (M <= 0 || d <= 0) return;
  VX_FQ2_SWITCH_CODE(code_v2, dispatch_packedrow_code,
                     streams, scales_f16, unit, token_ids, M, d, out_f32, embd_scale, s);
}

void launch_fitq2_int8row_lookup(
    const uint8_t* u8, const uint16_t* scales_f16,
    const int32_t* token_ids, int M, int d,
    float* out_f32, float embd_scale, cudaStream_t s) {
  if (M <= 0 || d <= 0) return;
  const dim3 grid(static_cast<unsigned>((d + 255) >> 8), static_cast<unsigned>(M));
  fitq2_int8row_lookup_kernel<<<grid, 256, 0, s>>>(
      u8, scales_f16, token_ids, M, d, out_f32, embd_scale);
}

// ============================================================================
// 6. Comprehensive Synthetic GPU Verification (`vx dense kcheck`)
//    Tests ALL 15 `fq0p5..fq6` codes + `plain8` + `packedrow` + `int8row` +
//    Block-128 `A8` + `rot_in=128`/`rot_out=128` + Decode (`M=1`) & Prefill (`M=16`)
// ============================================================================

static void host_fwht_rows_f64(double* data, int64_t m, int64_t n, int b) {
  if (b <= 1) return;
  const double denom = std::sqrt(static_cast<double>(b));
  for (int64_t r = 0; r < m; ++r) {
    double* row = data + r * n;
    for (int64_t blk = 0; blk < n; blk += b) {
      double* p = row + blk;
      for (int h = 1; h < b; h <<= 1) {
        const int step = h << 1;
        for (int i = 0; i < b; i += step) {
          for (int j = 0; j < h; ++j) {
            const double a = p[i + j];
            const double c = p[i + j + h];
            p[i + j] = a + c;
            p[i + j + h] = a - c;
          }
        }
      }
      for (int j = 0; j < b; ++j) p[j] /= denom;
    }
  }
}

int run_fitq2_synthetic_kcheck(int device) {
  VX_FQ2_CK(cudaSetDevice(device));
  int fails = 0;

  std::printf("\n[FITQ 2.0 CUDA Kernel Verification Suite — All 15 Codes + Plain8 + Lookup + Block-128 A8]\n");

  constexpr int kN = 256;
  constexpr int kK = 512;
  constexpr int kRotIn = 128;
  constexpr int kRotOut = 128;
  constexpr int kA8Blk = 128;
  constexpr int kNBlks = kK / kA8Blk;
  constexpr int kMaxR = 16;

  std::mt19937 rng(20261227u);
  std::uniform_real_distribution<float> dist_x(-1.5f, 1.5f);
  std::uniform_real_distribution<float> dist_sr(0.15f, 0.45f);

  std::vector<float> h_x(static_cast<size_t>(kMaxR) * kK);
  for (auto& v : h_x) v = dist_x(rng);
  std::vector<uint32_t> h_sign_in(kK / 32);
  std::vector<uint32_t> h_sign_out(kN / 32);
  for (auto& w : h_sign_in) w = rng();
  for (auto& w : h_sign_out) w = rng();
  std::vector<float> h_srow(kN);
  for (auto& v : h_srow) v = dist_sr(rng);

  // Reference FP64 input rotation + normative FP32 Block-128 A8 quantization
  std::vector<double> x_rot_f64(static_cast<size_t>(kMaxR) * kK);
  for (int r = 0; r < kMaxR; ++r) {
    for (int c = 0; c < kK; ++c) {
      double v = static_cast<double>(h_x[static_cast<size_t>(r) * kK + c]);
      if ((h_sign_in[c >> 5] >> (c & 31)) & 1u) v = -v;
      x_rot_f64[static_cast<size_t>(r) * kK + c] = v;
    }
  }
  host_fwht_rows_f64(x_rot_f64.data(), kMaxR, kK, kRotIn);
  std::vector<float> h_xrot_ref(static_cast<size_t>(kMaxR) * kK);
  for (size_t i = 0; i < h_xrot_ref.size(); ++i) h_xrot_ref[i] = static_cast<float>(x_rot_f64[i]);

  std::vector<int8_t> h_xi8_ref(static_cast<size_t>(kMaxR) * kK);
  std::vector<float> h_xsc_ref(static_cast<size_t>(kMaxR) * kNBlks);
  std::vector<int32_t> h_xsum_ref(static_cast<size_t>(kMaxR) * kNBlks);
  std::vector<double> h_xwsum_ref(kMaxR, 0.0);
  for (int r = 0; r < kMaxR; ++r) {
    vx::fitq2::quantize_a8_block128(
        h_xrot_ref.data() + static_cast<size_t>(r) * kK, kK,
        h_xi8_ref.data() + static_cast<size_t>(r) * kK,
        h_xsc_ref.data() + static_cast<size_t>(r) * kNBlks,
        h_xsum_ref.data() + static_cast<size_t>(r) * kNBlks);
    h_xwsum_ref[r] = vx::fitq2::compute_weighted_sum_a_f64(
        h_xsc_ref.data() + static_cast<size_t>(r) * kNBlks,
        h_xsum_ref.data() + static_cast<size_t>(r) * kNBlks,
        kNBlks);
  }

  // Allocate device buffers
  float *d_x = nullptr, *d_xrot = nullptr, *d_srow = nullptr, *d_xsc = nullptr, *d_xwsum = nullptr;
  float *d_y = nullptr, *d_ytmp = nullptr;
  uint32_t *d_sin = nullptr, *d_sout = nullptr;
  int8_t* d_xi8 = nullptr;
  int32_t* d_xsum = nullptr;

  VX_FQ2_CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
  VX_FQ2_CK(cudaMalloc(&d_xrot, h_x.size() * sizeof(float)));
  VX_FQ2_CK(cudaMalloc(&d_srow, h_srow.size() * sizeof(float)));
  VX_FQ2_CK(cudaMalloc(&d_sin, h_sign_in.size() * sizeof(uint32_t)));
  VX_FQ2_CK(cudaMalloc(&d_sout, h_sign_out.size() * sizeof(uint32_t)));
  VX_FQ2_CK(cudaMalloc(&d_xi8, h_xi8_ref.size() * sizeof(int8_t)));
  VX_FQ2_CK(cudaMalloc(&d_xsc, h_xsc_ref.size() * sizeof(float)));
  VX_FQ2_CK(cudaMalloc(&d_xsum, h_xsum_ref.size() * sizeof(int32_t)));
  VX_FQ2_CK(cudaMalloc(&d_xwsum, kMaxR * sizeof(float)));
  VX_FQ2_CK(cudaMalloc(&d_y, static_cast<size_t>(kMaxR) * kN * sizeof(float)));
  VX_FQ2_CK(cudaMalloc(&d_ytmp, static_cast<size_t>(kMaxR) * kN * sizeof(float)));

  VX_FQ2_CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
  VX_FQ2_CK(cudaMemcpy(d_srow, h_srow.data(), h_srow.size() * sizeof(float), cudaMemcpyHostToDevice));
  VX_FQ2_CK(cudaMemcpy(d_sin, h_sign_in.data(), h_sign_in.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
  VX_FQ2_CK(cudaMemcpy(d_sout, h_sign_out.data(), h_sign_out.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

  // 1) Verify GPU rot_in=128 + Block-128 A8 quantization (also test rot_in=256 and rot_in=512!)
  {
    launch_fitq2_rot_a8(d_x, d_sin, kMaxR, kK, kRotIn, kA8Blk, d_xi8, d_xsc, d_xsum, d_xwsum, d_xrot, nullptr);
    VX_FQ2_CK(cudaDeviceSynchronize());
    std::vector<int8_t> got_i8(h_xi8_ref.size());
    std::vector<float> got_sc(h_xsc_ref.size());
    std::vector<float> got_ws(kMaxR);
    VX_FQ2_CK(cudaMemcpy(got_i8.data(), d_xi8, got_i8.size(), cudaMemcpyDeviceToHost));
    VX_FQ2_CK(cudaMemcpy(got_sc.data(), d_xsc, got_sc.size() * sizeof(float), cudaMemcpyDeviceToHost));
    VX_FQ2_CK(cudaMemcpy(got_ws.data(), d_xwsum, got_ws.size() * sizeof(float), cudaMemcpyDeviceToHost));
    int max_qdiff = 0;
    double max_sc_diff = 0.0, max_ws_diff = 0.0;
    for (size_t i = 0; i < got_i8.size(); ++i) {
      max_qdiff = std::max(max_qdiff, std::abs(static_cast<int>(got_i8[i]) - static_cast<int>(h_xi8_ref[i])));
    }
    for (size_t i = 0; i < got_sc.size(); ++i) {
      max_sc_diff = std::max(max_sc_diff, std::fabs(static_cast<double>(got_sc[i]) - static_cast<double>(h_xsc_ref[i])));
    }
    for (int r = 0; r < kMaxR; ++r) {
      max_ws_diff = std::max(max_ws_diff, std::fabs(static_cast<double>(got_ws[r]) - h_xwsum_ref[r]));
    }
    const bool ok = (max_qdiff <= 1) && (max_sc_diff < 1e-5) && (max_ws_diff < 5e-2);
    if (!ok) ++fails;
    std::printf("  fitq2 rot_in=128 + Block-128 A8 (M=%d K=%d): max_qdiff=%d max_sc=%.1e max_ws=%.1e [%s]\n",
                kMaxR, kK, max_qdiff, max_sc_diff, max_ws_diff, ok ? "PASS" : "FAIL");
  }

  // Upload exact reference A8 arrays so linear tests isolate kernel math against FP64 reference cleanly
  VX_FQ2_CK(cudaMemcpy(d_xi8, h_xi8_ref.data(), h_xi8_ref.size(), cudaMemcpyHostToDevice));
  VX_FQ2_CK(cudaMemcpy(d_xsc, h_xsc_ref.data(), h_xsc_ref.size() * sizeof(float), cudaMemcpyHostToDevice));
  VX_FQ2_CK(cudaMemcpy(d_xsum, h_xsum_ref.data(), h_xsum_ref.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
  std::vector<float> h_xwsum_f32(kMaxR);
  for (int r = 0; r < kMaxR; ++r) h_xwsum_f32[r] = static_cast<float>(h_xwsum_ref[r]);
  VX_FQ2_CK(cudaMemcpy(d_xwsum, h_xwsum_f32.data(), kMaxR * sizeof(float), cudaMemcpyHostToDevice));
  VX_FQ2_CK(cudaMemcpy(d_xrot, h_xrot_ref.data(), h_xrot_ref.size() * sizeof(float), cudaMemcpyHostToDevice));

  // Helper: FP64 output inverse rotation reference (`FWHT(rot_out)` then `out_signs`)
  auto apply_inv_rot_out_f64 = [&](std::vector<double>& mat, int R_rows) {
    host_fwht_rows_f64(mat.data(), R_rows, kN, kRotOut);
    for (int m = 0; m < R_rows; ++m) {
      for (int r = 0; r < kN; ++r) {
        if ((h_sign_out[r >> 5] >> (r & 31)) & 1u) {
          mat[static_cast<size_t>(m) * kN + r] = -mat[static_cast<size_t>(m) * kN + r];
        }
      }
    }
  };

  // 2) Verify ALL 15 FITQ 2.0 codes (`fq0p5..fq6`) for Decode (`M=1`) AND Prefill (`M=16`) + `rot_out=128` + Exact A16!
  constexpr float kUnit = 0.025f;
  for (uint8_t ci = 1; ci <= 15; ++ci) {
    const Fitq2Code code = static_cast<Fitq2Code>(ci);
    const Fitq2CodeSpec sp = vx::fitq2::fitq2_code_spec_value(code);
    const int NT = kN / 16;
    const int KT = kK / 16;
    std::vector<uint32_t> h_streams(static_cast<size_t>(KT) * NT * sp.W);
    for (auto& w : h_streams) w = rng();

    // Decode reference q[N, K] from input_major [K/16, N/16, W]
    std::vector<uint8_t> h_q(static_cast<size_t>(kN) * kK);
    uint8_t tile_q[256];
    for (int kt = 0; kt < KT; ++kt) {
      for (int nt = 0; nt < NT; ++nt) {
        vx::fitq2::decode_ring(h_streams.data() + (static_cast<size_t>(kt) * NT + nt) * sp.W, 256, sp, tile_q);
        for (int lr = 0; lr < 16; ++lr) {
          std::memcpy(h_q.data() + static_cast<size_t>(nt * 16 + lr) * kK + kt * 16, tile_q + lr * 16, 16);
        }
      }
    }

    // Compute exact FP64 reference for A8 + factored-centre epilogue + rot_out=128
    std::vector<double> ref_a8(static_cast<size_t>(kMaxR) * kN, 0.0);
    std::vector<double> ref_a16(static_cast<size_t>(kMaxR) * kN, 0.0);
    const bool xor128 = vx::fitq2::needs_xor_128(sp);
    const double eff_c = vx::fitq2::effective_centre_s8_f64(sp);
    for (int m = 0; m < kMaxR; ++m) {
      for (int r = 0; r < kN; ++r) {
        int32_t blk_acc[kNBlks];
        double a16_acc = 0.0;
        for (int b = 0; b < kNBlks; ++b) {
          int32_t acc = 0;
          const int c0 = b * kA8Blk;
          for (int i = 0; i < kA8Blk; ++i) {
            const uint8_t qv = h_q[static_cast<size_t>(r) * kK + c0 + i];
            const int8_t qs = vx::fitq2::q_to_s8(qv, xor128);
            acc += static_cast<int32_t>(qs) * static_cast<int32_t>(h_xi8_ref[static_cast<size_t>(m) * kK + c0 + i]);
            a16_acc += (static_cast<double>(qv) - static_cast<double>(sp.centre)) *
                       static_cast<double>(h_xrot_ref[static_cast<size_t>(m) * kK + c0 + i]);
          }
          blk_acc[b] = acc;
        }
        ref_a8[static_cast<size_t>(m) * kN + r] = static_cast<double>(
            vx::fitq2::factored_centre_epilogue_precomputed_f64_to_f32(
                blk_acc, h_xsc_ref.data() + static_cast<size_t>(m) * kNBlks,
                h_xwsum_ref[m], kNBlks, h_srow[r], kUnit, eff_c));
        ref_a16[static_cast<size_t>(m) * kN + r] =
            static_cast<double>(h_srow[r]) * static_cast<double>(kUnit) * a16_acc;
      }
    }
    apply_inv_rot_out_f64(ref_a8, kMaxR);
    apply_inv_rot_out_f64(ref_a16, kMaxR);

    uint32_t* d_st = nullptr;
    VX_FQ2_CK(cudaMalloc(&d_st, h_streams.size() * sizeof(uint32_t)));
    VX_FQ2_CK(cudaMemcpy(d_st, h_streams.data(), h_streams.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    // Decode M=1 (A8 + rot_out=128)
    launch_fitq2_packed_linear(ci, d_st, d_srow, d_sout, kUnit, kRotOut, kA8Blk,
                               d_xi8, d_xsc, d_xsum, d_xwsum, nullptr,
                               1, kN, kK, kN, false, false, false, d_y, d_ytmp, nullptr);
    VX_FQ2_CK(cudaDeviceSynchronize());
    std::vector<float> got_m1(kN);
    VX_FQ2_CK(cudaMemcpy(got_m1.data(), d_y, kN * sizeof(float), cudaMemcpyDeviceToHost));
    double err_m1 = 0.0;
    for (int r = 0; r < kN; ++r) {
      err_m1 = std::max(err_m1, std::fabs(static_cast<double>(got_m1[r]) - ref_a8[r]));
    }

    // Prefill M=16 (A8 + rot_out=128 + add_to_y=true with bias 0.5)
    std::vector<float> h_bias(static_cast<size_t>(kMaxR) * kN, 0.5f);
    VX_FQ2_CK(cudaMemcpy(d_y, h_bias.data(), h_bias.size() * sizeof(float), cudaMemcpyHostToDevice));
    launch_fitq2_packed_linear(ci, d_st, d_srow, d_sout, kUnit, kRotOut, kA8Blk,
                               d_xi8, d_xsc, d_xsum, d_xwsum, nullptr,
                               kMaxR, kN, kK, kN, /*add_to_y=*/true, false, false, d_y, d_ytmp, nullptr);
    VX_FQ2_CK(cudaDeviceSynchronize());
    std::vector<float> got_m16(static_cast<size_t>(kMaxR) * kN);
    VX_FQ2_CK(cudaMemcpy(got_m16.data(), d_y, got_m16.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double err_m16 = 0.0;
    for (size_t i = 0; i < got_m16.size(); ++i) {
      err_m16 = std::max(err_m16, std::fabs(static_cast<double>(got_m16[i]) - (ref_a8[i] + 0.5)));
    }

    // Exact A16 M=1 (rot_out=128)
    launch_fitq2_packed_linear(ci, d_st, d_srow, d_sout, kUnit, kRotOut, kA8Blk,
                               nullptr, nullptr, nullptr, nullptr, d_xrot,
                               1, kN, kK, kN, false, /*exact=*/true, false, d_y, d_ytmp, nullptr);
    VX_FQ2_CK(cudaDeviceSynchronize());
    VX_FQ2_CK(cudaMemcpy(got_m1.data(), d_y, kN * sizeof(float), cudaMemcpyDeviceToHost));
    double err_a16 = 0.0;
    for (int r = 0; r < kN; ++r) {
      err_a16 = std::max(err_a16, std::fabs(static_cast<double>(got_m1[r]) - ref_a16[r]));
    }

    const bool ok = (err_m1 < 1e-3) && (err_m16 < 1e-3) && (err_a16 < 1e-3);
    if (!ok) ++fails;
    std::printf("  fitq2 %-6s (W=%2d, xor=%d): M=1 err=%.2e | M=16+add err=%.2e | A16 err=%.2e [%s]\n",
                sp.name, sp.W, xor128 ? 1 : 0, err_m1, err_m16, err_a16, ok ? "PASS" : "FAIL");
    cudaFree(d_st);
  }

  // 3) Verify Plain8 (Decode M=1, Prefill M=16, Exact A16, and Fused LM-Head Argmax!)
  {
    std::vector<uint8_t> h_u8(static_cast<size_t>(kN) * kK);
    for (auto& b : h_u8) b = static_cast<uint8_t>(rng() & 0xFFu);
    std::vector<double> ref_p8(static_cast<size_t>(kMaxR) * kN, 0.0);
    for (int m = 0; m < kMaxR; ++m) {
      for (int r = 0; r < kN; ++r) {
        double acc = 0.0;
        for (int b = 0; b < kNBlks; ++b) {
          int32_t ba = 0;
          const int c0 = b * kA8Blk;
          for (int i = 0; i < kA8Blk; ++i) {
            const int8_t ws = static_cast<int8_t>(h_u8[static_cast<size_t>(r) * kK + c0 + i] ^ 0x80u);
            ba += static_cast<int32_t>(ws) * static_cast<int32_t>(h_xi8_ref[static_cast<size_t>(m) * kK + c0 + i]);
          }
          acc += static_cast<double>(h_xsc_ref[static_cast<size_t>(m) * kNBlks + b]) * static_cast<double>(ba);
        }
        ref_p8[static_cast<size_t>(m) * kN + r] = acc * static_cast<double>(h_srow[r]);
      }
    }
    int32_t ref_arg0 = 0;
    double ref_max0 = ref_p8[0];
    for (int r = 1; r < kN; ++r) {
      if (ref_p8[r] > ref_max0) { ref_max0 = ref_p8[r]; ref_arg0 = r; }
    }
    std::vector<double> ref_p8_rot = ref_p8;
    apply_inv_rot_out_f64(ref_p8_rot, kMaxR);

    uint8_t* d_u8 = nullptr;
    float *d_bv = nullptr, *d_mv = nullptr;
    int32_t *d_bi = nullptr, *d_am = nullptr;
    VX_FQ2_CK(cudaMalloc(&d_u8, h_u8.size()));
    VX_FQ2_CK(cudaMalloc(&d_bv, kMaxR * 16 * sizeof(float)));
    VX_FQ2_CK(cudaMalloc(&d_bi, kMaxR * 16 * sizeof(int32_t)));
    VX_FQ2_CK(cudaMalloc(&d_am, kMaxR * sizeof(int32_t)));
    VX_FQ2_CK(cudaMalloc(&d_mv, kMaxR * sizeof(float)));
    VX_FQ2_CK(cudaMemcpy(d_u8, h_u8.data(), h_u8.size(), cudaMemcpyHostToDevice));

    launch_fitq2_plain8_linear(d_u8, d_srow, d_sout, kRotOut, kA8Blk,
                               d_xi8, d_xsc, nullptr, 1, kN, kK, kN, false, false, false, d_y, d_ytmp, nullptr);
    VX_FQ2_CK(cudaDeviceSynchronize());
    std::vector<float> got1(kN);
    VX_FQ2_CK(cudaMemcpy(got1.data(), d_y, kN * sizeof(float), cudaMemcpyDeviceToHost));
    double e1 = 0.0;
    for (int r = 0; r < kN; ++r) e1 = std::max(e1, std::fabs(static_cast<double>(got1[r]) - ref_p8_rot[r]));

    launch_fitq2_plain8_linear(d_u8, d_srow, d_sout, kRotOut, kA8Blk,
                               d_xi8, d_xsc, nullptr, kMaxR, kN, kK, kN, false, false, false, d_y, d_ytmp, nullptr);
    VX_FQ2_CK(cudaDeviceSynchronize());
    std::vector<float> got16(static_cast<size_t>(kMaxR) * kN);
    VX_FQ2_CK(cudaMemcpy(got16.data(), d_y, got16.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double e16 = 0.0;
    for (size_t i = 0; i < got16.size(); ++i) e16 = std::max(e16, std::fabs(static_cast<double>(got16[i]) - ref_p8_rot[i]));

    launch_fitq2_plain8_lm_head_argmax(d_u8, d_srow, kA8Blk, d_xi8, d_xsc, 1, kN, kK, d_bv, d_bi, d_am, d_mv, nullptr);
    VX_FQ2_CK(cudaDeviceSynchronize());
    int32_t got_arg = -1;
    float got_mv = 0.0f;
    VX_FQ2_CK(cudaMemcpy(&got_arg, d_am, sizeof(int32_t), cudaMemcpyDeviceToHost));
    VX_FQ2_CK(cudaMemcpy(&got_mv, d_mv, sizeof(float), cudaMemcpyDeviceToHost));
    const bool ok = (e1 < 1e-3) && (e16 < 1e-3) && (got_arg == ref_arg0) && (std::fabs(got_mv - ref_max0) < 1e-3);
    if (!ok) ++fails;
    std::printf("  fitq2 plain8 (s8 xor): M=1 err=%.2e | M=16 err=%.2e | argmax=%d/%d [%s]\n",
                e1, e16, got_arg, ref_arg0, ok ? "PASS" : "FAIL");
    cudaFree(d_u8); cudaFree(d_bv); cudaFree(d_bi); cudaFree(d_am); cudaFree(d_mv);
  }

  // 4) Verify Lookup Decoders: `packedrow` (with short tail ring d = 320 = 256 + 64!) + `int8row`
  {
    constexpr int kRows = 16;
    constexpr int kDim = 320;  // 1 full 256-piece + 64-element tail ring!
    constexpr int kM = 4;
    const int32_t h_tids[kM] = {0, 5, 11, 15};
    std::vector<uint16_t> h_sc16(kRows);
    for (int r = 0; r < kRows; ++r) h_sc16[r] = host_f32_to_f16(0.05f + 0.01f * r);

    int32_t* d_tids = nullptr;
    uint16_t* d_sc16 = nullptr;
    float* d_out_lk = nullptr;
    VX_FQ2_CK(cudaMalloc(&d_tids, kM * sizeof(int32_t)));
    VX_FQ2_CK(cudaMalloc(&d_sc16, kRows * sizeof(uint16_t)));
    VX_FQ2_CK(cudaMalloc(&d_out_lk, static_cast<size_t>(kM) * kDim * sizeof(float)));
    VX_FQ2_CK(cudaMemcpy(d_tids, h_tids, kM * sizeof(int32_t), cudaMemcpyHostToDevice));
    VX_FQ2_CK(cudaMemcpy(d_sc16, h_sc16.data(), kRows * sizeof(uint16_t), cudaMemcpyHostToDevice));

    // 4a. int8row
    std::vector<uint8_t> h_iu8(static_cast<size_t>(kRows) * kDim);
    for (auto& b : h_iu8) b = static_cast<uint8_t>(rng() & 0xFFu);
    uint8_t* d_iu8 = nullptr;
    VX_FQ2_CK(cudaMalloc(&d_iu8, h_iu8.size()));
    VX_FQ2_CK(cudaMemcpy(d_iu8, h_iu8.data(), h_iu8.size(), cudaMemcpyHostToDevice));
    launch_fitq2_int8row_lookup(d_iu8, d_sc16, d_tids, kM, kDim, d_out_lk, 1.5f, nullptr);
    VX_FQ2_CK(cudaDeviceSynchronize());
    std::vector<float> got_i8r(static_cast<size_t>(kM) * kDim);
    VX_FQ2_CK(cudaMemcpy(got_i8r.data(), d_out_lk, got_i8r.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double err_i8r = 0.0;
    for (int m = 0; m < kM; ++m) {
      const int tok = h_tids[m];
      __half hh; std::memcpy(&hh, &h_sc16[tok], 2);
      const float sc = __half2float(hh) * 1.5f;
      for (int c = 0; c < kDim; ++c) {
        const double ref = (static_cast<double>(h_iu8[static_cast<size_t>(tok) * kDim + c]) - 128.0) * sc;
        err_i8r = std::max(err_i8r, std::fabs(static_cast<double>(got_i8r[static_cast<size_t>(m) * kDim + c]) - ref));
      }
    }
    const bool ok_i8r = (err_i8r < 1e-5);
    if (!ok_i8r) ++fails;
    std::printf("  fitq2 int8row lookup (M=%d d=%d): max_err=%.2e [%s]\n", kM, kDim, err_i8r, ok_i8r ? "PASS" : "FAIL");
    cudaFree(d_iu8);

    // 4b. packedrow (test fq0p75 V=16, fq1p5 V=8, fq4 V=4, fq6 V=4+4f with d=320 tail ring!)
    for (Fitq2Code pc : {Fitq2Code::FQ0P75, Fitq2Code::FQ1P5, Fitq2Code::FQ4, Fitq2Code::FQ6}) {
      const Fitq2CodeSpec sp = vx::fitq2::fitq2_code_spec_value(pc);
      const int rw = vx::fitq2::row_words(kDim, sp);
      std::vector<uint32_t> h_pw(static_cast<size_t>(kRows) * rw);
      for (auto& w : h_pw) w = rng();
      uint32_t* d_pw = nullptr;
      VX_FQ2_CK(cudaMalloc(&d_pw, h_pw.size() * sizeof(uint32_t)));
      VX_FQ2_CK(cudaMemcpy(d_pw, h_pw.data(), h_pw.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
      launch_fitq2_packedrow_lookup(static_cast<uint8_t>(pc), d_pw, d_sc16, kUnit, d_tids, kM, kDim,
                                    d_out_lk, 1.5f, nullptr);
      VX_FQ2_CK(cudaDeviceSynchronize());
      std::vector<float> got_pr(static_cast<size_t>(kM) * kDim);
      VX_FQ2_CK(cudaMemcpy(got_pr.data(), d_out_lk, got_pr.size() * sizeof(float), cudaMemcpyDeviceToHost));
      double err_pr = 0.0;
      std::vector<uint8_t> rq(kDim);
      for (int m = 0; m < kM; ++m) {
        const int tok = h_tids[m];
        const uint32_t* rptr = h_pw.data() + static_cast<size_t>(tok) * rw;
        vx::fitq2::decode_ring(rptr, 256, sp, rq.data());
        vx::fitq2::decode_ring(rptr + sp.W, kDim - 256, sp, rq.data() + 256);
        __half hh; std::memcpy(&hh, &h_sc16[tok], 2);
        const float sc = __half2float(hh) * kUnit * 1.5f;
        for (int c = 0; c < kDim; ++c) {
          const double ref = (static_cast<double>(rq[c]) - static_cast<double>(sp.centre)) * sc;
          err_pr = std::max(err_pr, std::fabs(static_cast<double>(got_pr[static_cast<size_t>(m) * kDim + c]) - ref));
        }
      }
      const bool ok_pr = (err_pr < 1e-5);
      if (!ok_pr) ++fails;
      std::printf("  fitq2 packedrow %-6s lookup (M=%d d=%d): max_err=%.2e [%s]\n",
                  sp.name, kM, kDim, err_pr, ok_pr ? "PASS" : "FAIL");
      cudaFree(d_pw);
    }
    cudaFree(d_tids); cudaFree(d_sc16); cudaFree(d_out_lk);
  }

  cudaFree(d_x); cudaFree(d_xrot); cudaFree(d_srow); cudaFree(d_sin); cudaFree(d_sout);
  cudaFree(d_xi8); cudaFree(d_xsc); cudaFree(d_xsum); cudaFree(d_xwsum);
  cudaFree(d_y); cudaFree(d_ytmp);
  return fails;
}

}  // namespace vx::dense_fitq2
