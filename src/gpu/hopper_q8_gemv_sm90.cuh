#pragma once
// SPDX-License-Identifier: MIT
// src/gpu/hopper_q8_gemv_sm90.cuh
// Native Hopper (sm_90a) Streaming HBM3 (`2,972 GB/s`) + PDL `Q8_0` Dense GEMV Engine:
//   - Direct `ld.global.cs.b32` + `ld.global.cs.u16` streaming weight loads (zero L1 thrashing,
//     no SMEM weight staging overhead).
//   - Cooperative CTA-wide 1-limb Q8_1 activation quantization into SMEM (`T * nb <= 1024` blocks,
//     <= 36 KiB SMEM -> 6 CTAs/SM inside H100's 227 KiB SMEM), amortized across all output rows in CTA.
//   - 132-SM wave-balanced `(RW, KS)` schedule + Hopper Programmatic Dependent Launch (PDL)
//     (`pdl_wait()` / `pdl_launch_dependents()` + `cudaLaunchAttributeProgrammaticStreamSerialization`).
//   - Supports all 4 dense GEMV epilogues (`EpStore`, `EpInject`, `EpInjectSs4`, `EpCombine`)
//     across `T in {1, 2, 4, 8}`.
//   - Strictly Default non-invariant mode (`dp4a != 0`); `Mode::Exact` & `Mode::Reproducible` untouched.
//   - Controlled by `VX_HOPPER_Q8_GEMV=0/1` (default 1 on `cc == 90`).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>

#include "arch/hopper/hopper_pdl.cuh"
#include "gpu/arch_policy.cuh"
#include "kern/dense_gemv_dec.cuh"

#if defined(CX_ARCH_PACK_HOPPER)

namespace vx::kern::dense::hopper_q8 {

struct alignas(4) HopQ8Act32 {
  float d;
  int32_t qs[8];
};
static_assert(sizeof(HopQ8Act32) == 36, "HopQ8Act32 must be 36 bytes");

__device__ __forceinline__ uint32_t hop_ld_cs_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint32_t v;
  asm volatile("ld.global.cs.b32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ uint16_t hop_ld_cs_u16(const uint16_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint16_t v;
  asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ int32_t hop_pack4_i8(float a0, float a1, float a2, float a3, float id) {
  const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(a0 * id))))));
  const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(a1 * id))))));
  const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(a2 * id))))));
  const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(a3 * id))))));
  return static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}

// Direct streaming Q8_0 8-weight + fp16 scale load for 4-lane-per-block mapping
__device__ __forceinline__ void hop_load_q8_0_lane8_cs(
    const uint8_t* blk_ptr, int pp, uint16_t& d_bits, int32_t& q0, int32_t& q1) {
  d_bits = hop_ld_cs_u16(reinterpret_cast<const uint16_t*>(blk_ptr));
  const uintptr_t qa = reinterpret_cast<uintptr_t>(blk_ptr + 2 + (pp << 3));
  const uint32_t* p4 = reinterpret_cast<const uint32_t*>(qa & ~uintptr_t(3));
  if ((qa & 3u) == 0u) {
    q0 = static_cast<int32_t>(hop_ld_cs_u32(p4));
    q1 = static_cast<int32_t>(hop_ld_cs_u32(p4 + 1));
  } else {
    const uint32_t w0 = hop_ld_cs_u32(p4);
    const uint32_t w1 = hop_ld_cs_u32(p4 + 1);
    const uint32_t w2 = hop_ld_cs_u32(p4 + 2);
    q0 = static_cast<int32_t>(__funnelshift_r(w0, w1, 16u));
    q1 = static_cast<int32_t>(__funnelshift_r(w1, w2, 16u));
  }
}

template <int T, int RW, int KS, class EP>
__global__ void __launch_bounds__(256, 2) k_hopper_q8_gemv_dp4a_sm90(
    const GemvArgs a, const EP ep) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  static_assert(T == 1 || T == 2 || T == 4 || T == 8);
  static_assert(RW == 1 || RW == 2);
  static_assert(KS == 1 || KS == 2 || KS == 4 || KS == 8);
  constexpr int RG = 8 / KS;

  extern __shared__ uint8_t smem_raw[];
  HopQ8Act32* sm_xq = reinterpret_cast<HopQ8Act32*>(smem_raw);
  __shared__ float part[KS > 1 ? RG * KS * RW * T : 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int ks = warp % KS;
  const int rg = warp / KS;

  // Wait for preceding producer kernel before reading a.hdr and a.x (PDL overlap!)
  vx::arch::hopper::pdl_wait();

  const int n = active_rows(a.hdr, a.rows, T);
  if (n > 0) {
    const int nb = a.ncols >> 5;  // ncols / 32
    // Cooperatively quantize all active rows x[0..n-1] into SMEM HopQ8Act32[T][nb]
    // 8 consecutive lanes quantize 1 block of 32 floats (4 floats/lane = 1 float4!) -> 32 blocks per pass!
    const int g8 = tid >> 3;      // 0..31
    const int l8 = tid & 7;       // 0..7
    for (int t = 0; t < T; ++t) {
      if (t >= n) break;
      const float4* x4 = reinterpret_cast<const float4*>(a.x + static_cast<int64_t>(t) * a.ldx);
      HopQ8Act32* dst_t = sm_xq + t * nb;
      for (int blk = g8; blk < nb; blk += 32) {
        const float4 v = x4[(blk << 3) + l8];
        float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        const float d = am * (1.0f / 127.0f);
        const float id = (am > 0.0f) ? (127.0f / am) : 0.0f;
        dst_t[blk].qs[l8] = hop_pack4_i8(v.x, v.y, v.z, v.w, id);
        if (l8 == 0) dst_t[blk].d = d;
      }
    }
    __syncthreads();

    const int o0 = (static_cast<int>(blockIdx.x) * RG + rg) * RW;
    const uint8_t* wrow[RW];
#pragma unroll
    for (int i = 0; i < RW; ++i) {
      int s, lo;
      seg_of(a, min(o0 + i, a.total_rows - 1), s, lo);
      wrow[i] = a.seg[s].w + static_cast<int64_t>(lo) * a.seg[s].row_bytes;
    }

    // 4 lanes per 32-elem Q8_0 block -> 8 blocks (256 elems) per warp step
    const int bi = lane >> 2;  // 0..7
    const int pp = lane & 3;   // 0..3 (8 weights = 2 int32s per lane)

    float acc[RW][T];
#pragma unroll
    for (int i = 0; i < RW; ++i)
#pragma unroll
      for (int t = 0; t < T; ++t) acc[i][t] = 0.0f;

    for (int blk0 = ks * 8; blk0 < nb; blk0 += KS * 8) {
      const int blk = blk0 + bi;
      if (blk < nb) {
        int32_t xq0[T], xq1[T];
        float xd[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
          const HopQ8Act32& ax = sm_xq[(t < n ? t : 0) * nb + blk];
          xd[t] = ax.d;
          xq0[t] = ax.qs[pp << 1];
          xq1[t] = ax.qs[(pp << 1) + 1];
        }
        const size_t boff = static_cast<size_t>(blk) * 34ull;
#pragma unroll
        for (int i = 0; i < RW; ++i) {
          uint16_t d_bits;
          int32_t wq0, wq1;
          hop_load_q8_0_lane8_cs(wrow[i] + boff, pp, d_bits, wq0, wq1);
          const float wd = f16f(d_bits);
#pragma unroll
          for (int t = 0; t < T; ++t) {
            int32_t s = __dp4a(wq0, xq0[t], 0);
            s = __dp4a(wq1, xq1[t], s);
            acc[i][t] = fmaf(wd * xd[t], static_cast<float>(s), acc[i][t]);
          }
        }
      }
    }

#pragma unroll
    for (int i = 0; i < RW; ++i)
#pragma unroll
      for (int t = 0; t < T; ++t) acc[i][t] = group_sum<32>(acc[i][t]);

    if constexpr (KS == 1) {
      if (lane < RW * T) {
        const int i = lane / T;
        const int t = lane % T;
        float v = 0.0f;
#pragma unroll
        for (int ii = 0; ii < RW; ++ii)
#pragma unroll
          for (int tt = 0; tt < T; ++tt)
            if (ii * T + tt == lane) v = acc[ii][tt];
        if (o0 + i < a.total_rows && t < n) {
          int s, lo;
          seg_of(a, o0 + i, s, lo);
          ep.store(a, s, lo, t, v);
        }
      }
    } else {
      if (lane == 0) {
#pragma unroll
        for (int i = 0; i < RW; ++i)
#pragma unroll
          for (int t = 0; t < T; ++t) part[((rg * KS + ks) * RW + i) * T + t] = acc[i][t];
      }
      __syncthreads();
      if (ks == 0 && lane < RW * T) {
        const int i = lane / T;
        const int t = lane % T;
        const int o = o0 + i;
        if (o < a.total_rows && t < n) {
          float v = part[((rg * KS + 0) * RW + i) * T + t];
#pragma unroll
          for (int k = 1; k < KS; ++k) v += part[((rg * KS + k) * RW + i) * T + t];
          int s, lo;
          seg_of(a, o, s, lo);
          ep.store(a, s, lo, t, v);
        }
      }
    }
  }

  vx::arch::hopper::pdl_launch_dependents();
#else
  (void)a; (void)ep;
#endif
}

inline bool hopper_q8_gemv_enabled() {
  static const bool env_on = [] {
    const char* s = std::getenv("VX_HOPPER_Q8_GEMV");
    return !(s && *s && std::atoi(s) == 0);
  }();
  if (!env_on) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
  static std::atomic<int> s_ok[64]{};
  const int cached = s_ok[dev].load(std::memory_order_relaxed);
  if (cached != 0) return cached > 0;
  const bool ok = (vx::gpu::device_arch_traits(dev).cc == 90);
  s_ok[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
  return ok;
}

template <int T, class EP>
inline bool launch_hopper_q8_gemv_t(const GemvArgs& a, const EP& ep, cudaStream_t st) {
  const int nb = a.ncols >> 5;
  if (nb <= 0 || (a.ncols & 31) != 0 || a.total_rows <= 0) return false;
  if (T * nb > 1024) return false;  // <= 36 KiB SMEM
  if ((reinterpret_cast<uintptr_t>(a.x) & 15u) != 0u) return false;
  if (a.ldx != 0 && (a.ldx & 3) != 0) return false;

  const size_t smem_b = static_cast<size_t>(T) * static_cast<size_t>(nb) * sizeof(HopQ8Act32);
  const int steps = (nb + 7) >> 3;
  // 132-SM H100 wave-balanced KS schedule (RW=2 amortizes SMEM Xq across 2 rows/warp -> half instantiations!)
  constexpr int rw = 2;
  int ks = 1;
  if (steps >= 8 && a.total_rows <= 528 * rw) ks = 8;
  else if (steps >= 4 && a.total_rows <= 1056 * rw) ks = 4;
  else if (steps >= 2 && a.total_rows <= 2112 * rw) ks = 2;
  const int rows_per_blk = (8 / ks) * rw;
  const unsigned blocks = static_cast<unsigned>((a.total_rows + rows_per_blk - 1) / rows_per_blk);
  const bool pdl = vx::arch::hopper::hopper_pdl_enabled();

#define VX_HOP_Q8(KS_V)                                                                                       \
  if (ks == KS_V) {                                                                                           \
    (void)vx::arch::hopper::launch_kernel_pdl(                                                                \
        k_hopper_q8_gemv_dp4a_sm90<T, rw, KS_V, EP>, dim3(blocks), dim3(256u), smem_b, st, pdl, a, ep);       \
    return true;                                                                                              \
  }
  VX_HOP_Q8(1) VX_HOP_Q8(2) VX_HOP_Q8(4) VX_HOP_Q8(8)
#undef VX_HOP_Q8
  return false;
}

template <class EP>
inline bool try_launch_hopper_q8_gemv(int type, const GemvArgs& a, int T, const EP& ep, cudaStream_t st) {
  if (type != T_Q8_0) return false;
  if (gemv2_sm61_dp4a_flag() == 0) return false;  // Respects Mode::Exact / Reproducible / kcheck ref
  if (!hopper_q8_gemv_enabled()) return false;
  switch (T) {
    case 1: return launch_hopper_q8_gemv_t<1, EP>(a, ep, st);
    case 2: return launch_hopper_q8_gemv_t<2, EP>(a, ep, st);
    case 4: return launch_hopper_q8_gemv_t<4, EP>(a, ep, st);
    case 8: return launch_hopper_q8_gemv_t<8, EP>(a, ep, st);
    default: return false;
  }
}

}  // namespace vx::kern::dense::hopper_q8

#endif  // defined(CX_ARCH_PACK_HOPPER)
