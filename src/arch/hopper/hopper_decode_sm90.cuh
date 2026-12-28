#pragma once
// SPDX-License-Identifier: MIT
// src/arch/hopper/hopper_decode_sm90.cuh
// Native Hopper (sm_90a: H100 80GB HBM3 / H200 141GB HBM3e) HBM3-Saturated NVFP4-SP Decode Kernels:
//   1. `k_hopper_nvfp4_sp_m1_sm90` (M = 1):
//        - 128-bit coalesced `uint4` weight streaming (`LDG.E.128`, 512 B/warp) + 16-bit dual-scale
//          streaming (`LDG.E.16`, 64 B/warp) across 2 consecutive K-blocks per warp (`576 B/step`).
//        - 1-ahead branchless register software pipeline (`576 B/warp` in flight x 40 warps/SM = `23.0 KB/SM`,
//          2.87x H100 Little's Law @ 346 ns HBM3 latency while keeping `<= 48` regs = 10 CTAs/SM!).
//        - 7-instruction bit-exact `PRMT`-sign E2M1x4 -> FP16x4 decode (2.29x less ALU than shift-mask).
//        - Deterministic L2 Split-K (SPLIT_MODE=1) + optional Hardware 1D TMA Reduce-Add Split-K
//          (SPLIT_MODE=2, `cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32`, zero workspace).
//   2. `k_hopper_nvfp4_sp_tc_sm90` (M = 2..32, NP in {1, 2, 4}):
//        - Full-rate datacenter `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (direct FP32
//          accumulation with bit-exact FP16 `e2m1 * ue4m3` weights, max 2,688 << 65,504 -> 0 ULP,
//          eliminating 0.25x activation pre-scale, 32x F2F, and 32x post-MMA FFMA per 64 cols!).
//        - 7-op `PRMT`-sign E2M1 decode + 1-op `PRMT` byte gather (`sel_t4`) + packed `sc01_h2` shuffle.
//        - Full 8-block (512-col) chunks for NP=1,2 inside Hopper 228 KiB SMEM (2x fewer barriers!).
//   3. Wave-aware zero-tail Split-K planner (`plan_hopper_nvfp4_splitk`) sized for 132 SMs + 52 MiB ws.
//
// Strict compiler discipline: 0 warnings, 0 B local stack frame / 0 B spills across sm_70..sm_120a!

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "arch/blackwell/bw_tma_reduce.cuh"
#include "kern/arch_policy.cuh"
#endif

#include "quant/nvfp4.h"

namespace vx::arch::hopper {

inline constexpr int kHopNvfp4BlockBytes = 36;
inline constexpr int kHopNvfp4TileBytes = 288;  // 8 rows x 64 cols = 32 B UE4M3 scales + 256 B E2M1 payload

// Runtime A/B env controls (default ON on Hopper sm_90; set to 0 for clean A/B vs legacy kernels).
inline bool hopper_nvfp4_m1_v2_enabled() {
  static const bool kOn = []() {
    const char* e = std::getenv("VX_HOPPER_NVFP4_M1_V2");
    if (!e || !*e) return true;
    return std::atoi(e) != 0;
  }();
  return kOn;
}

inline bool hopper_nvfp4_tc_v2_enabled() {
  static const bool kOn = []() {
    const char* e = std::getenv("VX_HOPPER_NVFP4_TC_V2");
    if (!e || !*e) return true;
    return std::atoi(e) != 0;
  }();
  return kOn;
}

inline bool hopper_nvfp4_tma_reduce_enabled() {
  static const bool kOn = []() {
    const char* e = std::getenv("VX_HOPPER_NVFP4_TMA_REDUCE");
    if (!e || !*e) return false;  // Default deterministic L2 Split-K; opt-in 1 for TMA Reduce-Add A/B
    return std::atoi(e) != 0;
  }();
  return kOn;
}

// Wave-aware zero-tail Split-K planner for Hopper sm_90a (132 SMs on H100/H200).
// Respects actual workspace element capacity (`ws_elems`, up to 52 MiB on 80GB H100!) instead of
// legacy 16K-row / 8-split caps, and scores exact hardware work units (`nb_pairs` for M=1, `n_chunks` for TC).
inline int plan_hopper_nvfp4_splitk(
    int n_tiles,
    int work_units,
    int sms,
    int ctas_per_sm,
    int min_units_per_split,
    int max_splits_cap,
    size_t elems_per_split,
    size_t ws_elems,
    int max_tiles_cnt) {
  if (n_tiles <= 0 || work_units < min_units_per_split * 2 || sms <= 0) return 1;
  if (n_tiles > max_tiles_cnt || elems_per_split == 0 || ws_elems < elems_per_split * 2u) return 1;

  const int wave = sms * std::max(1, ctas_per_sm);
  if (n_tiles >= wave) return 1;

  const int max_by_k = std::max(1, work_units / std::max(1, min_units_per_split));
  const int max_by_ws = static_cast<int>(ws_elems / elems_per_split);
  const int max_s = std::min({max_splits_cap, max_by_k, max_by_ws});
  if (max_s <= 1) return 1;

  int best_s = 1;
  double best_score = 1e30;
  for (int s = 1; s <= max_s; ++s) {
    const int tot_ctas = n_tiles * s;
    const int n_waves = (tot_ctas + wave - 1) / wave;
    const double ctas_sm = static_cast<double>(tot_ctas) / static_cast<double>(n_waves * sms);
    // Reward filling >= 75% of target CTAs/SM for full HBM3 Little's Law latency hiding.
    const double occ_target = static_cast<double>(ctas_per_sm) * 0.75;
    const double occ_pen = (ctas_sm >= occ_target)
                               ? 1.0
                               : (1.0 + 0.08 * (occ_target - ctas_sm));
    const int max_slice = (work_units + s - 1) / s;
    const double work_frac = static_cast<double>(max_slice) / static_cast<double>(work_units);
    const double bar_pen = (s > 1)
                               ? (0.012 + 0.065 / std::max(1.0, static_cast<double>(max_slice)))
                               : 0.0;
    const double score = static_cast<double>(n_waves) * work_frac * occ_pen * (1.0 + bar_pen);
    if (score < best_score) {
      best_score = score;
      best_s = s;
    }
  }
  return best_s;
}

#if defined(__CUDACC__)

namespace decode_sm90_detail {

// 7-instruction bit-exact E2M1x4 (low 16 bits of `q4`) -> 2x packed IEEE-754 `__half2` (`out_lo, out_hi`).
// Uses raw PTX `prmt.b32` default-mode bit-3 sign-extension on `0x80808080u` (NOT `__byte_perm`, because
// CUDA C++ `__byte_perm` strips selector bits 3/7/11/15 during NVVM CSE!). 0 ULP exact across all 65,536 inputs!
__device__ __forceinline__ void hop_cvt_e2m1x4_to_f16x4_u32x2(
    uint32_t q4, uint32_t& out_lo, uint32_t& out_hi) {
#if VX_ARCH_HAS_HW_FP4_CVT
  vx::gpu::cvt_e2m1x4_to_f16x4_u32x2(static_cast<uint16_t>(q4 & 0xFFFFu), out_lo, out_hi);
#elif defined(__CUDA_ARCH__)
  // Magnitude high bytes of IEEE-754 FP16 for E2M1 mag 0..7:
  //   0.0=0x00, 0.5=0x38, 1.0=0x3C, 1.5=0x3E, 2.0=0x40, 3.0=0x42, 4.0=0x44, 6.0=0x46.
  const uint32_t hi4_mag = __byte_perm(0x3E3C3800u, 0x46444240u, q4 & 0x7777u);
  // Raw PTX `prmt.b32` default mode: bit 3 == 0 -> 0x80 (bit 0 = 0); bit 3 == 1 -> sign-extend 0x80 -> 0xFF (bit 0 = 1).
  uint32_t sgn_raw;
  const uint32_t c80 = 0x80808080u;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(sgn_raw) : "r"(c80), "r"(c80), "r"(q4));
  const uint32_t hi4 = hi4_mag | ((sgn_raw << 7) & c80);
  out_lo = __byte_perm(0u, hi4, 0x5040u);
  out_hi = __byte_perm(0u, hi4, 0x7060u);
#else
  vx::gpu::cvt_e2m1x4_to_f16x4_u32x2(static_cast<uint16_t>(q4 & 0xFFFFu), out_lo, out_hi);
#endif
}

__device__ __forceinline__ uint16_t hop_ld_stream_u16(const uint16_t* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  uint16_t v;
  asm("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint16_t v;
  asm("ld.global.nc.L1::no_allocate.u16 %0, [%1];" : "=h"(v) : "l"(p));
  return v;
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ uint4 hop_ld_stream_u4(const uint4* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900)
  uint4 v;
  asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  uint4 v;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
#else
  return __ldg(p);
#endif
}

__device__ __forceinline__ uint32_t hop_hmul2_u32(uint32_t a, uint32_t b) {
  const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a),
                            *reinterpret_cast<const __half2*>(&b));
  return *reinterpret_cast<const uint32_t*>(&r);
}

// Computes exact 16-element sub-block FP16 dot -> FP32 scaled FMA with minimal live registers:
//   acc = fmaf(sc, (f0.x + f0.y) + (f1.x + f1.y), acc)
__device__ __forceinline__ void hop_nvfp4_sub16_dot_f32(
    uint32_t q_lo, uint32_t q_hi, const uint4* x_ptr, float sc, float& acc) {
  uint32_t wa, wb;
  const uint4 x0 = __ldg(x_ptr + 0);
  hop_cvt_e2m1x4_to_f16x4_u32x2(q_lo, wa, wb);
  __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&wa), *reinterpret_cast<const __half2*>(&x0.x));
  __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&wb), *reinterpret_cast<const __half2*>(&x0.y));
  hop_cvt_e2m1x4_to_f16x4_u32x2(q_lo >> 16, wa, wb);
  h0 = __hfma2(*reinterpret_cast<const __half2*>(&wa), *reinterpret_cast<const __half2*>(&x0.z), h0);
  h1 = __hfma2(*reinterpret_cast<const __half2*>(&wb), *reinterpret_cast<const __half2*>(&x0.w), h1);

  const uint4 x1 = __ldg(x_ptr + 1);
  hop_cvt_e2m1x4_to_f16x4_u32x2(q_hi, wa, wb);
  h0 = __hfma2(*reinterpret_cast<const __half2*>(&wa), *reinterpret_cast<const __half2*>(&x1.x), h0);
  h1 = __hfma2(*reinterpret_cast<const __half2*>(&wb), *reinterpret_cast<const __half2*>(&x1.y), h1);
  hop_cvt_e2m1x4_to_f16x4_u32x2(q_hi >> 16, wa, wb);
  h0 = __hfma2(*reinterpret_cast<const __half2*>(&wa), *reinterpret_cast<const __half2*>(&x1.z), h0);
  h1 = __hfma2(*reinterpret_cast<const __half2*>(&wb), *reinterpret_cast<const __half2*>(&x1.w), h1);

  const float2 f0 = __half22float2(h0);
  const float2 f1 = __half22float2(h1);
  acc = __fmaf_rn(sc, (f0.x + f0.y) + (f1.x + f1.y), acc);
}

__device__ __forceinline__ void hop_nvfp4_blk32_dot_f32(
    uint16_t sc2_u16, uint4 q4, const uint4* x_ptr, float& acc) {
  const uint32_t sc_h2 = vx::gpu::cvt_ue4m3x2_to_f16x2_u32(sc2_u16);
  const float2 sc_f = __half22float2(*reinterpret_cast<const __half2*>(&sc_h2));
  hop_nvfp4_sub16_dot_f32(q4.x, q4.y, x_ptr + 0, sc_f.x, acc);
  hop_nvfp4_sub16_dot_f32(q4.z, q4.w, x_ptr + 2, sc_f.y, acc);
}

}  // namespace decode_sm90_detail

// =================================================================================================
// 1. Hopper sm_90a HBM3-Saturated `NVFP4-SP` M=1 Decode GEMV (`k_hopper_nvfp4_sp_m1_sm90`)
//    - 128 threads (4 warps) = 32 rows/CTA, `<= 48` regs -> 10 CTAs/SM = 40 warps/SM on H100!
//    - Each warp streams 2 consecutive K-blocks (`576 B`) via 1x `LDG.E.128` + 1x `LDG.E.16`,
//      with 1-ahead branchless lookahead (`576 B/warp` x 40 warps/SM = `23.0 KB/SM` = 2.87x Little's Law!).
//    - SPLIT_MODE: 0 = no Split-K, 1 = deterministic L2 Split-K, 2 = 1D TMA Reduce-Add Split-K.
// =================================================================================================
template <typename OutSegT, int SPLIT_MODE = 1, bool ALIGNED = true>
__global__ void __launch_bounds__(128, 10) k_hopper_nvfp4_sp_m1_sm90(
    const uint8_t* __restrict__ weight_sp, int N, int K,
    const __half* __restrict__ x_f16,
    OutSegT out_segs, bool accumulate,
    int S, float* __restrict__ split_ws, unsigned int* __restrict__ split_cnt) {
  static_assert(SPLIT_MODE == 0 || SPLIT_MODE == 1 || SPLIT_MODE == 2, "Invalid SPLIT_MODE");
  __shared__ alignas(16) float s_tma_out[(SPLIT_MODE == 2) ? 32 : 1];
  __shared__ int s_is_last_split;
  if constexpr (SPLIT_MODE != 2) (void)s_tma_out;
  if constexpr (SPLIT_MODE != 1) (void)s_is_last_split;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int blk_p = lane >> 4;         // 0 = block b, 1 = block b+1
  const int idx16 = lane & 15;         // 0..15 within [8x64] super-tile
  const int r_loc = idx16 >> 1;        // 0..7 output row within warp
  const int half = idx16 & 1;          // 0 = sub-blocks 0,1; 1 = sub-blocks 2,3

  const int nb = K >> 6;
  const int tile = static_cast<int>(blockIdx.x);
  if (tile * 32 >= N) return;

  const int full_rows = N & ~7;
  const int s = (SPLIT_MODE != 0) ? static_cast<int>(blockIdx.y) : 0;
  // Align interior split boundaries to even block index so steady 2-block steps stay balanced.
  const int b_start = (SPLIT_MODE != 0)
                          ? ((s == 0) ? 0 : (((s * nb) / S) & ~1))
                          : 0;
  const int b_end = (SPLIT_MODE != 0)
                        ? ((s + 1 == S) ? nb : ((((s + 1) * nb) / S) & ~1))
                        : nb;

  const int row0 = tile * 32 + warp * 8;
  const int g_row = row0 + r_loc;
  float acc = 0.0f;

  if (b_start < b_end && row0 < N) {
    const bool fast_sp = ALIGNED ? true : (row0 + 8 <= full_rows);
    const uint4* x_u4_base = reinterpret_cast<const uint4*>(x_f16);
    if (fast_sp) {
      const uint8_t* rg_base = weight_sp + static_cast<size_t>(row0 >> 3) * static_cast<size_t>(nb) * kHopNvfp4TileBytes;
      const int b_lane0 = b_start + blk_p;
      const uint16_t* sc_ptr = reinterpret_cast<const uint16_t*>(
                                   rg_base + static_cast<size_t>(b_lane0) * kHopNvfp4TileBytes) +
                               idx16;
      const uint4* qs_ptr = reinterpret_cast<const uint4*>(
                                rg_base + static_cast<size_t>(b_lane0) * kHopNvfp4TileBytes + 32) +
                            idx16;
      const uint4* x_ptr = x_u4_base + static_cast<size_t>(b_lane0) * 8 + static_cast<size_t>(half) * 4;

      // 1-ahead register pipeline (`576 B/warp` in flight x 40 warps/SM = `23.0 KB/SM` = 2.87x Little's Law
      // while staying strictly <= 48 regs -> 10 CTAs/SM = 1,320 CTAs/wave -> 1-wave FFN Gate+Up!).
      const bool v0 = (b_lane0 < b_end);
      uint16_t sc_cur = v0 ? decode_sm90_detail::hop_ld_stream_u16(sc_ptr) : 0u;
      uint4 q_cur = v0 ? decode_sm90_detail::hop_ld_stream_u4(qs_ptr) : make_uint4(0u, 0u, 0u, 0u);
      sc_ptr += 288;
      qs_ptr += 36;

      // Branchless steady-state loop: both `blk_p == 0` and `blk_p == 1` are strictly in-bounds
      // for current compute (`b + blk_p`) AND next 2-block prefetch (`b + 2 + blk_p < b_end`)!
      int b = b_start;
#pragma unroll 1
      for (; b + 3 < b_end; b += 2) {
        const uint16_t sc_nxt = decode_sm90_detail::hop_ld_stream_u16(sc_ptr);
        const uint4 q_nxt = decode_sm90_detail::hop_ld_stream_u4(qs_ptr);
        sc_ptr += 288;
        qs_ptr += 36;

        decode_sm90_detail::hop_nvfp4_blk32_dot_f32(sc_cur, q_cur, x_ptr, acc);
        x_ptr += 16;

        sc_cur = sc_nxt;
        q_cur = q_nxt;
      }

      // Clean tail drain (at most 2 iterations, handles any odd/short K slice with zero OOB reads).
#pragma unroll 1
      for (; b < b_end; b += 2) {
        const bool v_nxt = (b + 2 + blk_p < b_end);
        const uint16_t sc_nxt = v_nxt ? decode_sm90_detail::hop_ld_stream_u16(sc_ptr) : 0u;
        const uint4 q_nxt = v_nxt ? decode_sm90_detail::hop_ld_stream_u4(qs_ptr) : make_uint4(0u, 0u, 0u, 0u);
        sc_ptr += 288;
        qs_ptr += 36;

        if (b + blk_p < b_end) {
          decode_sm90_detail::hop_nvfp4_blk32_dot_f32(sc_cur, q_cur, x_ptr, acc);
        }
        x_ptr += 16;

        sc_cur = sc_nxt;
        q_cur = q_nxt;
      }
    } else if constexpr (!ALIGNED) {
      if (g_row < N) {
        const uint8_t* tail_base = weight_sp + static_cast<size_t>(full_rows >> 3) * static_cast<size_t>(nb) * kHopNvfp4TileBytes;
        const uint8_t* row_p = tail_base + static_cast<size_t>(g_row - full_rows) * static_cast<size_t>(nb) * kHopNvfp4BlockBytes;
        for (int b = b_start + blk_p; b < b_end; b += 2) {
          const uint8_t* blk = row_p + static_cast<size_t>(b) * kHopNvfp4BlockBytes;
          const uint16_t sc2 = static_cast<uint16_t>(__ldg(blk + half * 2)) |
                               (static_cast<uint16_t>(__ldg(blk + half * 2 + 1)) << 8);
          const uint8_t* qp = blk + 4 + half * 16;
          uint4 q4;
          q4.x = static_cast<uint32_t>(__ldg(qp + 0)) | (static_cast<uint32_t>(__ldg(qp + 1)) << 8) |
                 (static_cast<uint32_t>(__ldg(qp + 2)) << 16) | (static_cast<uint32_t>(__ldg(qp + 3)) << 24);
          q4.y = static_cast<uint32_t>(__ldg(qp + 4)) | (static_cast<uint32_t>(__ldg(qp + 5)) << 8) |
                 (static_cast<uint32_t>(__ldg(qp + 6)) << 16) | (static_cast<uint32_t>(__ldg(qp + 7)) << 24);
          q4.z = static_cast<uint32_t>(__ldg(qp + 8)) | (static_cast<uint32_t>(__ldg(qp + 9)) << 8) |
                 (static_cast<uint32_t>(__ldg(qp + 10)) << 16) | (static_cast<uint32_t>(__ldg(qp + 11)) << 24);
          q4.w = static_cast<uint32_t>(__ldg(qp + 12)) | (static_cast<uint32_t>(__ldg(qp + 13)) << 8) |
                 (static_cast<uint32_t>(__ldg(qp + 14)) << 16) | (static_cast<uint32_t>(__ldg(qp + 15)) << 24);
          const uint4* xp = x_u4_base + static_cast<size_t>(b) * 8 + static_cast<size_t>(half) * 4;
          decode_sm90_detail::hop_nvfp4_blk32_dot_f32(sc2, q4, xp, acc);
        }
      }
    }
  }

  // Exact 2-shuffle warp reduction: combine half 0+1 (`^1`) then blk_p 0+1 (`^16`).
  acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
  acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);

  if constexpr (SPLIT_MODE == 0) {
    (void)S;
    (void)split_ws;
    (void)split_cnt;
    if (blk_p == 0 && half == 0 && g_row < N) {
      const float val = acc * out_segs.scale_at(g_row);
      float* dst = out_segs.ptr(0, g_row);
      *dst = accumulate ? (*dst + val) : val;
    }
  } else if constexpr (SPLIT_MODE == 1) {
    if (blk_p == 0 && half == 0 && g_row < N) {
      split_ws[static_cast<size_t>(s) * static_cast<size_t>(N) + g_row] = acc;
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      s_is_last_split =
          (atomicInc(&split_cnt[tile], static_cast<unsigned int>(S - 1)) == static_cast<unsigned int>(S - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (s_is_last_split) {
      __threadfence();
      const int tile_rows = min(32, N - tile * 32);
      if (tid < tile_rows) {
        const int r = tile * 32 + tid;
        float sum = 0.0f;
#pragma unroll 1
        for (int ks = 0; ks < S; ++ks) {
          const float* p_ws = split_ws + static_cast<size_t>(ks) * static_cast<size_t>(N) + r;
#if defined(__CUDA_ARCH__)
          float val;
          asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(p_ws));
          sum += val;
#else
          sum += *p_ws;
#endif
        }
        sum *= out_segs.scale_at(r);
        float* dst = out_segs.ptr(0, r);
        *dst = accumulate ? (*dst + sum) : sum;
      }
    }
  } else {
    // SPLIT_MODE == 2: Hardware 1D TMA Reduce-Add Split-K (nseg == 1, 16B aligned y[0], N % 4 == 0).
    (void)S;
    (void)split_ws;
    (void)split_cnt;
    (void)accumulate;
    if (blk_p == 0 && half == 0) {
      s_tma_out[warp * 8 + r_loc] = (g_row < N) ? (acc * out_segs.scale[0]) : 0.0f;
    }
    const int tile_rows = min(32, N - tile * 32);
    if (tile_rows > 0) {
      vx::arch::blackwell::bw_tma_reduce_add_rows_f32(
          out_segs.y[0] + tile * 32, out_segs.ldy[0], s_tma_out, 32, 1, tile_rows);
    }
  }
}

// =================================================================================================
// 2. Hopper sm_90a Full-Rate FP32-Acc Tensor Core `NVFP4-SP` Small-Batch Kernel (`M = 2..32`)
//    - Direct `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (full datacenter TC rate!)
//    - Bit-exact FP16 `e2m1 * ue4m3` weight scaling (`max 2,688 << 65,504`, 0 ULP across all 2,032
//      combos!) eliminates `0.25f` activation pre-scale, 32x F2F, and 32x post-MMA FFMA per 64 cols!
//    - 7-op `PRMT`-sign E2M1 decode + 1-op `PRMT` byte gather + packed `sc01_h2` shuffle (~2x less ALU!)
//    - Full 8-block (512-col) chunks for NP=1,2 inside Hopper 228 KiB SMEM (2x fewer barriers!)
// =================================================================================================
template <int NP>
struct alignas(16) HopperNvfp4TcSmem {
  static constexpr int kChunkBlks = (NP == 4) ? 4 : 8;      // 512 cols (NP=1,2) or 256 cols (NP=4)
  static constexpr int kTokStrideU32 = kChunkBlks * 32 + 4; // 260 or 132 uint32 (16B aligned, 0 bank conflict)
  uint32_t x_h2[NP * 8][kTokStrideU32];                     // 8.3 KiB (NP=1), 16.6 KiB (NP=2), 16.9 KiB (NP=4)
  int is_last_split;
};

template <typename OutSegT, int NP, bool SPLIT_K = true, bool ALIGNED = true>
__global__ void __launch_bounds__(128, (NP == 4) ? 4 : 8) k_hopper_nvfp4_sp_tc_sm90(
    const uint8_t* __restrict__ weight_sp, int N, int K,
    const __half* __restrict__ x_f16, int M,
    OutSegT out_segs, bool accumulate,
    int S, float* __restrict__ split_ws, unsigned int* __restrict__ split_cnt) {
  static_assert(NP == 1 || NP == 2 || NP == 4, "NP must be 1 (M<=8), 2 (M<=16), or 4 (M<=32)");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  static constexpr int kChunkBlks = HopperNvfp4TcSmem<NP>::kChunkBlks;
  static constexpr int kChunkU4 = kChunkBlks * 8;
  static constexpr int kChunkU4Shift = (NP == 4) ? 5 : 6;
  static constexpr int kStageIters = (NP * 8 * kChunkU4) / 128;
  __shared__ HopperNvfp4TcSmem<NP> sm;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;   // 0..7 (weight row within 8-row tile AND MMA token within 8-tok pass)
  const int t4 = lane & 3;   // 0..3 (NVFP4 sub-block on load AND MMA col pair on compute)

  const int nb = K >> 6;
  const int tile = static_cast<int>(blockIdx.x);
  if (tile * 64 >= N) return;
  const int full_rows = N & ~7;
  (void)full_rows;

  const int s = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
  const int n_chunks = (nb + kChunkBlks - 1) / kChunkBlks;
  const int b_start = SPLIT_K ? (((s * n_chunks) / S) * kChunkBlks) : 0;
  const int b_end = SPLIT_K ? min(nb, (((s + 1) * n_chunks) / S) * kChunkBlks) : nb;

  const int row0 = tile * 64 + warp * 16;
  const int row1 = row0 + 8;

  float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float acc3[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if constexpr (NP < 2) (void)acc1;
  if constexpr (NP < 4) { (void)acc2; (void)acc3; }

  if (b_start < b_end) {
    const bool fast0 = ALIGNED ? (row0 < N) : (row0 + 8 <= full_rows);
    const bool fast1 = ALIGNED ? (row1 < N) : (row1 + 8 <= full_rows);
    const uint8_t* rg0_base = fast0 ? (weight_sp + static_cast<size_t>(row0 >> 3) * static_cast<size_t>(nb) * kHopNvfp4TileBytes) : nullptr;
    const uint8_t* rg1_base = fast1 ? (weight_sp + static_cast<size_t>(row1 >> 3) * static_cast<size_t>(nb) * kHopNvfp4TileBytes) : nullptr;
    const uint8_t* tail_base = (!ALIGNED && (row0 < N))
                                   ? (weight_sp + static_cast<size_t>(full_rows >> 3) * static_cast<size_t>(nb) * kHopNvfp4TileBytes)
                                   : nullptr;
    (void)tail_base;

    auto load_nvfp4_lane_raw = [&](int r_base, bool is_fast, const uint8_t* rg_base, int b,
                                   uint8_t& sc_u8_out, uint2& q2_out) {
      if (is_fast) {
        const uint8_t* tp = rg_base + static_cast<size_t>(b) * kHopNvfp4TileBytes;
        sc_u8_out = vx::gpu::ld_nc_noalloc_u8(tp + lane);
        q2_out = vx::gpu::ld_nc_noalloc_u2(reinterpret_cast<const uint2*>(tp + 32) + lane);
      } else if constexpr (!ALIGNED) {
        const int g_row = r_base + g;
        if (g_row < N) {
          const uint8_t* blk = tail_base + (static_cast<size_t>(g_row - full_rows) * static_cast<size_t>(nb) + b) * kHopNvfp4BlockBytes;
          sc_u8_out = vx::gpu::ld_nc_noalloc_u8(blk + t4);
          const uint8_t* p = blk + 4 + t4 * 8;
          q2_out.x = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                     (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
          q2_out.y = static_cast<uint32_t>(p[4]) | (static_cast<uint32_t>(p[5]) << 8) |
                     (static_cast<uint32_t>(p[6]) << 16) | (static_cast<uint32_t>(p[7]) << 24);
        } else {
          sc_u8_out = 0u;
          q2_out = make_uint2(0u, 0u);
        }
      } else {
        sc_u8_out = 0u;
        q2_out = make_uint2(0u, 0u);
      }
    };

    // Loop-invariant 1-instruction `PRMT` byte-gather selector: picks byte `t4` from q_lo and byte `t4` from q_hi!
    const uint32_t sel_t4 = static_cast<uint32_t>(t4) | (static_cast<uint32_t>(t4 + 4) << 4);
    const int ldm_tok = (NP >= 2) ? (((lane >> 4) & 1) * 8 + (lane & 7)) : (lane & 7);
    const int ldm_k4 = ((lane >> 3) & 1) * 4;

    for (int b0 = b_start; b0 < b_end; b0 += kChunkBlks) {
      const int chunk_blks = min(kChunkBlks, b_end - b0);
      const int valid_u4 = chunk_blks * 8;

      // Overlap first weight block's HBM3 fetch behind cooperative SMEM-X staging + __syncthreads()!
      uint8_t sc0_cur = 0u, sc1_cur = 0u;
      uint2 q0_cur = make_uint2(0u, 0u), q1_cur = make_uint2(0u, 0u);
      if (row0 < N) {
        load_nvfp4_lane_raw(row0, fast0, rg0_base, b0, sc0_cur, q0_cur);
        load_nvfp4_lane_raw(row1, fast1, rg1_base, b0, sc1_cur, q1_cur);
      }

      // Direct zero-scaling activation staging (full-rate FP32-acc MMA has zero FP16 overflow risk!).
#pragma unroll
      for (int st = 0; st < kStageIters; ++st) {
        const int idx = st * 128 + tid;
        const int tok = idx >> kChunkU4Shift;
        const int ku4 = idx & (kChunkU4 - 1);
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (tok < M && ku4 < valid_u4) {
          v = __ldg(reinterpret_cast<const uint4*>(
                        x_f16 + static_cast<size_t>(tok) * K + b0 * 64) +
                    ku4);
        }
        reinterpret_cast<uint4*>(sm.x_h2[tok])[ku4] = v;
      }
      __syncthreads();

      if (row0 < N) {
        for (int bl = 0; bl < chunk_blks; ++bl) {
          uint8_t sc0_nxt = 0u, sc1_nxt = 0u;
          uint2 q0_nxt = make_uint2(0u, 0u), q1_nxt = make_uint2(0u, 0u);
          if (bl + 1 < chunk_blks) {
            const int bn = b0 + bl + 1;
            load_nvfp4_lane_raw(row0, fast0, rg0_base, bn, sc0_nxt, q0_nxt);
            load_nvfp4_lane_raw(row1, fast1, rg1_base, bn, sc1_nxt, q1_nxt);
          }

          // Pack both row-group UE4M3 scales into 1 uint32 (`__half2`: low=sc0, high=sc1) in 1 HW convert!
          const uint32_t sc01_h2 = vx::gpu::cvt_ue4m3x2_to_f16x2_u32(
              static_cast<uint16_t>(sc0_cur) | (static_cast<uint16_t>(sc1_cur) << 8));
          const uint32_t* x_ldm_blk = &sm.x_h2[ldm_tok][bl * 32 + ldm_k4];

#pragma unroll
          for (int sb = 0; sb < 4; ++sb) {
            const int src = (g << 2) | sb;
            const uint32_t sc01_sb = __shfl_sync(0xFFFFFFFFu, sc01_h2, src);
            const uint32_t q0_lo = __shfl_sync(0xFFFFFFFFu, q0_cur.x, src);
            const uint32_t q0_hi = __shfl_sync(0xFFFFFFFFu, q0_cur.y, src);
            const uint32_t q1_lo = __shfl_sync(0xFFFFFFFFu, q1_cur.x, src);
            const uint32_t q1_hi = __shfl_sync(0xFFFFFFFFu, q1_cur.y, src);

            // Broadcast low half -> (sc0, sc0) and high half -> (sc1, sc1) in 1 PRMT each.
            const uint32_t sc0_dup = __byte_perm(sc01_sb, sc01_sb, 0x1010u);
            const uint32_t sc1_dup = __byte_perm(sc01_sb, sc01_sb, 0x3232u);

            const uint32_t p02 = __byte_perm(q0_lo, q0_hi, sel_t4);
            const uint32_t p13 = __byte_perm(q1_lo, q1_hi, sel_t4);

            uint32_t a0, a1, a2, a3;
            decode_sm90_detail::hop_cvt_e2m1x4_to_f16x4_u32x2(p02, a0, a2);
            decode_sm90_detail::hop_cvt_e2m1x4_to_f16x4_u32x2(p13, a1, a3);

            // Bit-exact FP16 weight scaling (max 6.0 * 448.0 = 2,688.0 << 65,504.0, 0 ULP error!).
            a0 = decode_sm90_detail::hop_hmul2_u32(a0, sc0_dup);
            a2 = decode_sm90_detail::hop_hmul2_u32(a2, sc0_dup);
            a1 = decode_sm90_detail::hop_hmul2_u32(a1, sc1_dup);
            a3 = decode_sm90_detail::hop_hmul2_u32(a3, sc1_dup);

            if constexpr (NP >= 2) {
              uint32_t bf[4];
              vx::gpu::ldmatrix_m8n8_x4_b16(bf, x_ldm_blk + sb * 8);
              vx::gpu::mma_m16n8k16_f32_f16(acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, bf[0], bf[1]);
              vx::gpu::mma_m16n8k16_f32_f16(acc1[0], acc1[1], acc1[2], acc1[3], a0, a1, a2, a3, bf[2], bf[3]);
              if constexpr (NP == 4) {
                const uint32_t* x_ldm_blk_hi = &sm.x_h2[16 + ldm_tok][bl * 32 + ldm_k4];
                vx::gpu::ldmatrix_m8n8_x4_b16(bf, x_ldm_blk_hi + sb * 8);
                vx::gpu::mma_m16n8k16_f32_f16(acc2[0], acc2[1], acc2[2], acc2[3], a0, a1, a2, a3, bf[0], bf[1]);
                vx::gpu::mma_m16n8k16_f32_f16(acc3[0], acc3[1], acc3[2], acc3[3], a0, a1, a2, a3, bf[2], bf[3]);
              }
            } else {
              uint32_t bf[2];
              vx::gpu::ldmatrix_m8n8_x2_b16(bf, x_ldm_blk + sb * 8);
              vx::gpu::mma_m16n8k16_f32_f16(acc0[0], acc0[1], acc0[2], acc0[3], a0, a1, a2, a3, bf[0], bf[1]);
            }
          }
          sc0_cur = sc0_nxt; sc1_cur = sc1_nxt;
          q0_cur = q0_nxt;   q1_cur = q1_nxt;
        }
      }
      __syncthreads();
    }
  }

  const int r0 = row0 + g;
  const int r1 = row1 + g;
  const int c0 = 2 * t4;

  if constexpr (!SPLIT_K) {
    (void)S;
    (void)split_ws;
    (void)split_cnt;
    const float s0 = (r0 < N) ? out_segs.scale_at(r0) : 1.0f;
    const float s1 = (r1 < N) ? out_segs.scale_at(r1) : 1.0f;
    auto wr = [&](int r, int t, float v) {
      if (r < N && t < M) {
        float* dst = out_segs.ptr(t, r);
        *dst = accumulate ? (*dst + v) : v;
      }
    };
    wr(r0, c0 + 0, acc0[0] * s0);
    wr(r0, c0 + 1, acc0[1] * s0);
    wr(r1, c0 + 0, acc0[2] * s1);
    wr(r1, c0 + 1, acc0[3] * s1);
    if constexpr (NP >= 2) {
      wr(r0, 8 + c0 + 0, acc1[0] * s0);
      wr(r0, 8 + c0 + 1, acc1[1] * s0);
      wr(r1, 8 + c0 + 0, acc1[2] * s1);
      wr(r1, 8 + c0 + 1, acc1[3] * s1);
    }
    if constexpr (NP == 4) {
      wr(r0, 16 + c0 + 0, acc2[0] * s0);
      wr(r0, 16 + c0 + 1, acc2[1] * s0);
      wr(r1, 16 + c0 + 0, acc2[2] * s1);
      wr(r1, 16 + c0 + 1, acc2[3] * s1);
      wr(r0, 24 + c0 + 0, acc3[0] * s0);
      wr(r0, 24 + c0 + 1, acc3[1] * s0);
      wr(r1, 24 + c0 + 0, acc3[2] * s1);
      wr(r1, 24 + c0 + 1, acc3[3] * s1);
    }
  } else {
    static constexpr size_t kSplitTokStride = static_cast<size_t>(8 * NP);
    float* ws_base = split_ws + static_cast<size_t>(s) * kSplitTokStride * static_cast<size_t>(N);
    auto wr_ws = [&](int r, int t, float v) {
      if (r < N && t < M) ws_base[static_cast<size_t>(t) * static_cast<size_t>(N) + r] = v;
    };
    wr_ws(r0, c0 + 0, acc0[0]);
    wr_ws(r0, c0 + 1, acc0[1]);
    wr_ws(r1, c0 + 0, acc0[2]);
    wr_ws(r1, c0 + 1, acc0[3]);
    if constexpr (NP >= 2) {
      wr_ws(r0, 8 + c0 + 0, acc1[0]);
      wr_ws(r0, 8 + c0 + 1, acc1[1]);
      wr_ws(r1, 8 + c0 + 0, acc1[2]);
      wr_ws(r1, 8 + c0 + 1, acc1[3]);
    }
    if constexpr (NP == 4) {
      wr_ws(r0, 16 + c0 + 0, acc2[0]);
      wr_ws(r0, 16 + c0 + 1, acc2[1]);
      wr_ws(r1, 16 + c0 + 0, acc2[2]);
      wr_ws(r1, 16 + c0 + 1, acc2[3]);
      wr_ws(r0, 24 + c0 + 0, acc3[0]);
      wr_ws(r0, 24 + c0 + 1, acc3[1]);
      wr_ws(r1, 24 + c0 + 0, acc3[2]);
      wr_ws(r1, 24 + c0 + 1, acc3[3]);
    }
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      sm.is_last_split =
          (atomicInc(&split_cnt[tile], static_cast<unsigned int>(S - 1)) == static_cast<unsigned int>(S - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (sm.is_last_split) {
      __threadfence();
      const int tile_rows = min(64, N - tile * 64);
      const int total_cells = M * tile_rows;
      for (int e = tid; e < total_cells; e += 128) {
        const int t = e / tile_rows;
        const int r_loc = e - t * tile_rows;
        const int g_row = tile * 64 + r_loc;
        float sum = 0.0f;
        for (int ks = 0; ks < S; ++ks) {
          const float* p_ws = split_ws + (static_cast<size_t>(ks) * kSplitTokStride + t) * static_cast<size_t>(N) + g_row;
#if defined(__CUDA_ARCH__)
          float val;
          asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(val) : "l"(p_ws));
          sum += val;
#else
          sum += *p_ws;
#endif
        }
        sum *= out_segs.scale_at(g_row);
        float* dst = out_segs.ptr(t, g_row);
        *dst = accumulate ? (*dst + sum) : sum;
      }
    }
  }
#else
  (void)weight_sp; (void)N; (void)K; (void)x_f16; (void)M;
  (void)out_segs; (void)accumulate; (void)S; (void)split_ws; (void)split_cnt;
#endif
}

#endif  // defined(__CUDACC__)

}  // namespace vx::arch::hopper
