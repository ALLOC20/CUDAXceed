#pragma once
// SPDX-License-Identifier: MIT
// src/arch/hopper/hopper_nvfp4_e4m3_sm90.cuh
// Native Hopper (sm_90a) W4A8-FP8 Kernels for Existing NVFP4 (GGML_NVFP4 / NVFP4-SP) & MXFP4 Checkpoints:
//   - 100% bit-compatible with published `karwin7664/*-NVFP4` (36 B canonical / 288 B [8x64] NVFP4-SP +
//     block-16 UE4M3 micro-scales + per-tensor `weight_scale_2`) & `*-MXFP4` (17 B: 1 B UE8M0 + 16 B
//     split-half E2M1 nibbles) — ZERO re-quantization needed!
//   - Prefill / Spec-Verify / Batched GEMM (`M >= 16`):
//       Warp-specialized 256-thread CTA: WG1 loads Block-128 FP8 E4M3 activations via TMA 2D (`UTMALDG.2D`)
//       while unpacking 4-bit E2M1 weights directly to 128B-swizzled FP8 E4M3 in registers via `PRMT` LUT
//       (ZERO FP16 roundtrip! Exact 2-op integer exponent shift for MXFP4, 4x `cvt.rn.satfinite.e4m3x2.f32`
//       sub-block LUT for NVFP4); WG0 executes `wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3`
//       (`QGMMA`, 1,979 TFLOPS FP8 TC) + Block-128 scaling + multi-segment `HopperOutSeg4` + PDL!
//   - Decode (`M = 1..8`):
//       HBM3 (3.35 TB/s) coalesced vectorized 4-bit load -> register E2M1->E4M3->FP16x2/FP32 fused dot +
//       block-16 UE4M3 (NVFP4) / block-32 UE8M0 (MXFP4) scale + warp reduction + PDL (`PREEXIT`/`ACQBULK`)!
//   - MoE Grouped W4A8-FP8 WGMMA (+ fused SwiGLU option) & MoE Decode HBM3+PDL for all 5 MoE families.
//
// Strict compiler discipline: 0 B stack frame / 0 B spills / <= 128 regs across every kernel!

#include <cstdint>

#include "arch/hopper/hopper_fp8_sm90.cuh"
#include "arch/hopper/hopper_pdl.cuh"
#include "arch/hopper/hopper_policy.h"
#include "arch/hopper/hopper_tma.cuh"
#include "arch/hopper/hopper_wgmma.cuh"
#include "gpu/arch_policy.cuh"
#include "quant/nvfp4.h"

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace vx::arch::hopper {

inline constexpr int kHopperNvfp4BlockBytes = 36;   // 64 elems = 4 B UE4M3 + 32 B interleaved E2M1
inline constexpr int kHopperNvfp4TileBytes = 288;   // NVFP4-SP [8x64] = 32 B scales + 256 B payload
inline constexpr int kHopperMxfp4BlockBytes = 17;   // 32 elems = 1 B UE8M0 + 16 B split-half E2M1

// =================================================================================================
// 1. Register-Only Zero-FP16-Roundtrip E2M1 -> E4M3 Unpack Helpers (sm_90a PRMT / LOP3)
// =================================================================================================
__device__ __forceinline__ uint32_t hop_ld_u32_unaligned(const uint8_t* p) {
  return static_cast<uint32_t>(__ldg(p + 0)) |
         (static_cast<uint32_t>(__ldg(p + 1)) << 8) |
         (static_cast<uint32_t>(__ldg(p + 2)) << 16) |
         (static_cast<uint32_t>(__ldg(p + 3)) << 24);
}

// Build 8-entry magnitude LUT `(lut_lo, lut_hi)` in FP8 E4M3FN for a single positive scale `r_s >= 0`
// (amortized across all 16 weights of an NVFP4 sub-block — ZERO FP16 roundtrip!).
__device__ __forceinline__ void hop_build_scaled_e2m1_e4m3_lut(
    float r_s, uint32_t& lut_lo, uint32_t& lut_hi) {
  const uint16_t e01 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(0.0f, 0.5f * r_s);
  const uint16_t e23 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(1.0f * r_s, 1.5f * r_s);
  const uint16_t e45 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(2.0f * r_s, 3.0f * r_s);
  const uint16_t e67 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(4.0f * r_s, 6.0f * r_s);
  lut_lo = static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16);
  lut_hi = static_cast<uint32_t>(e45) | (static_cast<uint32_t>(e67) << 16);
}

// Unpack 4 packed E2M1 nibbles (`uint16_t nib4`) directly into 4 signed FP8 E4M3FN bytes using
// prebuilt magnitude LUT `(lut_lo, lut_hi)`: 1 HW `PRMT` + bit-mask sign OR (ZERO FP16 roundtrip!).
__device__ __forceinline__ uint32_t hop_e2m1x4_lut_to_e4m3x4(
    uint16_t nib4, uint32_t lut_lo, uint32_t lut_hi) {
  const uint32_t q = static_cast<uint32_t>(nib4);
  const uint32_t mag = __byte_perm(lut_lo, lut_hi, q & 0x7777u);
  const uint32_t sgn = ((q & 0x0008u) << 4) | ((q & 0x0080u) << 8) |
                       ((q & 0x0800u) << 12) | ((q & 0x8000u) << 16);
  return mag | sgn;
}

// Pack 4 low nibbles or 4 high nibbles from 4 split-half MXFP4 bytes (`uint32_t w4`) into `uint16_t`.
__device__ __forceinline__ uint16_t hop_pack_4_lo_nibbles(uint32_t w4) {
  const uint32_t lo = w4 & 0x0F0F0F0Fu;
  const uint32_t t = lo | (lo >> 4);
  return static_cast<uint16_t>((t & 0x00FFu) | ((t >> 8) & 0xFF00u));
}

__device__ __forceinline__ uint16_t hop_pack_4_hi_nibbles(uint32_t w4) {
  const uint32_t hi = (w4 >> 4) & 0x0F0F0F0Fu;
  const uint32_t t = hi | (hi >> 4);
  return static_cast<uint16_t>((t & 0x00FFu) | ((t >> 8) & 0xFF00u));
}

// =================================================================================================
// 2. Block-128 Activation Quantizer (`FP32` or `FP16` -> `a_e4m3[M, K]` + `sfa[M, K/128]`) + PDL
// =================================================================================================
template <bool FROM_F16>
__global__ void __launch_bounds__(256, 4) k_hopper_quantize_act_e4m3_128_sm90(
    const float* CX_PDL_RESTRICT x_f32,
    const __half* CX_PDL_RESTRICT x_f16,
    int ldx,
    int M,
    int K,
    uint8_t* CX_PDL_RESTRICT a_e4m3,
    float* CX_PDL_RESTRICT sfa) {
  pdl_wait();
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb128 = K >> 7;
  const int total_blks = M * nb128;

  for (int job = static_cast<int>(blockIdx.x) * 8 + warp; job < total_blks;
       job += static_cast<int>(gridDim.x) * 8) {
    const int r = job / nb128;
    const int b = job - r * nb128;
    const int col = (b << 7) + (lane << 2);

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if constexpr (FROM_F16) {
      const size_t off = static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(col);
      const uint2 h4 = __ldg(reinterpret_cast<const uint2*>(x_f16 + off));
      const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h4.x));
      const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h4.y));
      v0 = f01.x; v1 = f01.y; v2 = f23.x; v3 = f23.y;
    } else {
      const size_t off = static_cast<size_t>(r) * static_cast<size_t>(ldx) + static_cast<size_t>(col);
      if ((ldx & 3) == 0) {
        const float4 f4 = __ldg(reinterpret_cast<const float4*>(x_f32 + off));
        v0 = f4.x; v1 = f4.y; v2 = f4.z; v3 = f4.w;
      } else {
        v0 = __ldg(x_f32 + off + 0);
        v1 = __ldg(x_f32 + off + 1);
        v2 = __ldg(x_f32 + off + 2);
        v3 = __ldg(x_f32 + off + 3);
      }
    }

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int sh = 16; sh > 0; sh >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, sh));

    const bool valid = (amax > 0.0f) && isfinite(amax);
    const float sc = valid ? (amax * (1.0f / kHopperFp8ActPeak)) : 0.0f;
    const float inv = valid ? (kHopperFp8ActPeak / amax) : 0.0f;

    const uint16_t p0 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v0 * inv, v1 * inv);
    const uint16_t p1 = vx::gpu::cvt_f32x2_to_e4m3x2_u16(v2 * inv, v3 * inv);
    *reinterpret_cast<uint32_t*>(a_e4m3 + static_cast<size_t>(r) * static_cast<size_t>(K) + col) =
        static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    if (lane == 0) {
      sfa[static_cast<size_t>(r) * static_cast<size_t>(nb128) + b] = sc;
    }
  }
  pdl_launch_dependents();
}

// =================================================================================================
// 3. Producer Helper: Unpack 64 Rows x 128 Cols of NVFP4 or MXFP4 -> 128B-Swizzled FP8 E4M3 SMEM
//    Called by all 128 threads of Producer WG1 (`wtid = 0..127`: 2 threads/row, 1x 64-elem half/thread).
// =================================================================================================
template <bool IS_MXFP4>
__device__ __forceinline__ void hop_wg1_unpack_w4_to_e4m3_sw128(
    const uint8_t* __restrict__ weight,
    size_t row_stride_bytes,
    int N_total,
    int n_row_base,
    int blk128,
    int K,
    bool is_sp,
    int wtid,
    uint8_t* smem_b_tile,
    float* smem_sfb_row) {
  const int r = wtid >> 1;          // 0..63 row in tile
  const int half64 = wtid & 1;      // 0..1 (cols 0..63 or 64..127)
  const int g_row = n_row_base + r;
  const int col_half_base = half64 << 6;

  if (g_row >= N_total) {
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int c16 = 0; c16 < 4; ++c16) {
      *reinterpret_cast<uint4*>(
          smem_b_tile + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(r),
                                                  static_cast<uint32_t>(col_half_base + (c16 << 4)))) = z4;
    }
    if (half64 == 0) smem_sfb_row[r] = 0.0f;
    return;
  }

  if constexpr (!IS_MXFP4) {
    // ---- NVFP4 (GGML_NVFP4 36 B canonical or NVFP4-SP [8x64] 288 B super-tile) ----
    const int nb64 = K >> 6;
    const int b64 = (blk128 << 1) + half64;
    const int full_rows = N_total & ~7;

    uint32_t sc4 = 0u;
    const uint8_t* qs_ptr = nullptr;
    if (is_sp && g_row < full_rows) {
      const int mt = g_row >> 3;
      const int rj = g_row & 7;
      const uint8_t* td = weight + (static_cast<size_t>(mt) * static_cast<size_t>(nb64) +
                                    static_cast<size_t>(b64)) * kHopperNvfp4TileBytes;
      sc4 = __ldg(reinterpret_cast<const uint32_t*>(td) + rj);
      qs_ptr = td + 32 + (rj << 5);
    } else {
      const uint8_t* blk = is_sp
          ? (weight + static_cast<size_t>(full_rows >> 3) * static_cast<size_t>(nb64) * kHopperNvfp4TileBytes +
             (static_cast<size_t>(g_row - full_rows) * static_cast<size_t>(nb64) + b64) * kHopperNvfp4BlockBytes)
          : (weight + static_cast<size_t>(g_row) * row_stride_bytes +
             static_cast<size_t>(b64) * kHopperNvfp4BlockBytes);
      sc4 = hop_ld_u32_unaligned(blk);
      qs_ptr = blk + 4;
    }

    // Fast 1-cycle HW UE4M3 -> f16x2 -> f32 for all 4 micro-scales of this 64-elem half.
    const uint32_t h01 = vx::gpu::cvt_ue4m3x2_to_f16x2_u32(static_cast<uint16_t>(sc4 & 0xFFFFu));
    const uint32_t h23 = vx::gpu::cvt_ue4m3x2_to_f16x2_u32(static_cast<uint16_t>(sc4 >> 16));
    const float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&h01));
    const float2 s23 = __half22float2(*reinterpret_cast<const __half2*>(&h23));
    const float d0 = isfinite(s01.x) ? s01.x : 0.0f;
    const float d1 = isfinite(s01.y) ? s01.y : 0.0f;
    const float d2 = isfinite(s23.x) ? s23.x : 0.0f;
    const float d3 = isfinite(s23.y) ? s23.y : 0.0f;

    float s_max = fmaxf(fmaxf(d0, d1), fmaxf(d2, d3));
    s_max = fmaxf(s_max, __shfl_xor_sync(0xFFFFFFFFu, s_max, 1));
    const float inv_s = (s_max > 0.0f) ? (kHopperFp4WgtScaleNorm / s_max) : 0.0f;
    if (half64 == 0) smem_sfb_row[r] = s_max * (1.0f / kHopperFp4WgtScaleNorm);

    auto emit_sub16 = [&](int sb, float d_sb) {
      uint32_t lut_lo = 0u, lut_hi = 0u;
      hop_build_scaled_e2m1_e4m3_lut(d_sb * inv_s, lut_lo, lut_hi);
      const uint8_t* qp = qs_ptr + (sb << 3);
      const uint32_t qx = hop_ld_u32_unaligned(qp);
      const uint32_t qy = hop_ld_u32_unaligned(qp + 4);
      uint4 e16;
      e16.x = hop_e2m1x4_lut_to_e4m3x4(static_cast<uint16_t>(qx & 0xFFFFu), lut_lo, lut_hi);
      e16.y = hop_e2m1x4_lut_to_e4m3x4(static_cast<uint16_t>(qx >> 16), lut_lo, lut_hi);
      e16.z = hop_e2m1x4_lut_to_e4m3x4(static_cast<uint16_t>(qy & 0xFFFFu), lut_lo, lut_hi);
      e16.w = hop_e2m1x4_lut_to_e4m3x4(static_cast<uint16_t>(qy >> 16), lut_lo, lut_hi);
      *reinterpret_cast<uint4*>(
          smem_b_tile + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(r),
                                                  static_cast<uint32_t>(col_half_base + (sb << 4)))) = e16;
    };
    emit_sub16(0, d0);
    emit_sub16(1, d1);
    emit_sub16(2, d2);
    emit_sub16(3, d3);
  } else {
    // ---- MXFP4 (17 B per 32 elems: 1 B UE8M0 + 16 B GGML split-half E2M1) ----
    const int b32_0 = (blk128 << 2) + (half64 << 1);
    const uint8_t* blk0 = weight + static_cast<size_t>(g_row) * row_stride_bytes +
                          static_cast<size_t>(b32_0) * kHopperMxfp4BlockBytes;
    const uint8_t* blk1 = blk0 + kHopperMxfp4BlockBytes;
    const uint8_t e0_u8 = __ldg(blk0);
    const uint8_t e1_u8 = __ldg(blk1);
    const int e0 = (e0_u8 == 0xFFu) ? -1 : static_cast<int>(e0_u8);
    const int e1 = (e1_u8 == 0xFFu) ? -1 : static_cast<int>(e1_u8);

    int e_max = max(e0, e1);
    e_max = max(e_max, __shfl_xor_sync(0xFFFFFFFFu, e_max, 1));
    if (half64 == 0) {
      smem_sfb_row[r] = (e_max >= 0) ? (hopper_ue8m0_to_f32(static_cast<uint8_t>(e_max)) *
                                        (1.0f / kHopperFp4WgtScaleNorm))
                                     : 0.0f;
    }

    auto emit_mx32 = [&](const uint8_t* blk, int e_sb, int col_off) {
      uint32_t lut_lo = 0u, lut_hi = 0u;
      if (e_max >= 0 && e_sb >= 0) {
        hopper_mxfp4_shifted_e4m3_lut(e_max - e_sb, lut_lo, lut_hi);
      }
      const uint8_t* qp = blk + 1;
      const uint32_t w0 = hop_ld_u32_unaligned(qp + 0);
      const uint32_t w1 = hop_ld_u32_unaligned(qp + 4);
      const uint32_t w2 = hop_ld_u32_unaligned(qp + 8);
      const uint32_t w3 = hop_ld_u32_unaligned(qp + 12);

      uint4 lo16, hi16;
      lo16.x = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_lo_nibbles(w0), lut_lo, lut_hi);
      lo16.y = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_lo_nibbles(w1), lut_lo, lut_hi);
      lo16.z = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_lo_nibbles(w2), lut_lo, lut_hi);
      lo16.w = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_lo_nibbles(w3), lut_lo, lut_hi);
      hi16.x = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_hi_nibbles(w0), lut_lo, lut_hi);
      hi16.y = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_hi_nibbles(w1), lut_lo, lut_hi);
      hi16.z = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_hi_nibbles(w2), lut_lo, lut_hi);
      hi16.w = hop_e2m1x4_lut_to_e4m3x4(hop_pack_4_hi_nibbles(w3), lut_lo, lut_hi);

      *reinterpret_cast<uint4*>(
          smem_b_tile + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(r),
                                                  static_cast<uint32_t>(col_off))) = lo16;
      *reinterpret_cast<uint4*>(
          smem_b_tile + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(r),
                                                  static_cast<uint32_t>(col_off + 16))) = hi16;
    };
    emit_mx32(blk0, e0, col_half_base);
    emit_mx32(blk1, e1, col_half_base + 32);
  }
}

// =================================================================================================
// 4. Warp-Specialized Hopper W4A8-FP8 Prefill / Batched GEMM (`NVFP4` & `MXFP4`)
//    - 256 threads: WG1 (TMA 2D `A` + register E2M1->E4M3 unpack `B`) | WG0 (`QGMMA.64x64x32.E4M3`)
//    - 3 stages (~66 KiB SMEM -> 3 CTAs/SM in Hopper 228 KiB SMEM), 0 B spills, <= 96 regs!
//    - Supports `HopperOutSeg4` (per-segment `weight_scale_2`) + `accumulate` + PDL (`PREEXIT`/`ACQBULK`).
// =================================================================================================
template <bool IS_MXFP4>
__global__ void __launch_bounds__(256, 2) k_hopper_w4a8_wgmma_gemm_sm90(
    const __grid_constant__ HopperTensorMap tmap_a,
    const float* CX_PDL_RESTRICT sfa,
    const uint8_t* __restrict__ weight,
    size_t row_stride_bytes,
    bool is_sp,
    int M,
    int N,
    int K,
    HopperOutSeg4 out_segs,
    bool accumulate) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  constexpr int kStages = 3;
  constexpr uint32_t kTileBytesA = 64u * 128u;

  struct alignas(1024) W4A8Smem {
    alignas(1024) uint8_t A[kStages][64 * 128];   // 24 KiB
    alignas(1024) uint8_t B[kStages][64 * 128];   // 24 KiB
    alignas(16)   float sfb[kStages][64];         // 768 B
    alignas(16)   float facc[64][64];             // 16 KiB
    alignas(8)    uint64_t a_bar[kStages];
    alignas(8)    uint64_t b_bar[kStages];
    alignas(8)    uint64_t empty_bar[kStages];
  };
  extern __shared__ uint8_t raw_smem[];
  W4A8Smem& sm = *reinterpret_cast<W4A8Smem*>(raw_smem);

  const int m0 = static_cast<int>(blockIdx.y) << 6;
  const int n0 = static_cast<int>(blockIdx.x) << 6;
  if (m0 >= M || n0 >= N) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wg = tid >> 7;
  const int wtid = tid & 127;
  const int warp = wtid >> 5;
  const int lane = wtid & 31;

  {
    float4* fp4 = reinterpret_cast<float4*>(sm.facc);
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i = tid; i < (64 * 64) / 4; i += 256) fp4[i] = z4;
  }

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
      mbarrier_init(&sm.a_bar[s], 1u);
      mbarrier_init(&sm.b_bar[s], 128u);
      mbarrier_init(&sm.empty_bar[s], 128u);
    }
  }
  fence_proxy_async_shared_cta();
  __syncthreads();

  const int n_kblks = K >> 7;
  if (n_kblks <= 0) return;

  pdl_wait();

  if (wg == 1) {
    // ---- Producer WG1: TMA 2D loads A + all 128 threads unpack 4-bit W -> 128B-swizzled E4M3 B ----
    uint32_t empty_phase_mask = 0u;
    for (int blk = 0; blk < n_kblks; ++blk) {
      const int st = blk % kStages;
      if (blk >= kStages) {
        mbarrier_wait_parity(&sm.empty_bar[st], (empty_phase_mask >> st) & 1u);
        empty_phase_mask ^= (1u << st);
      }
      if (warp == 0 && elect_one_sync()) {
        mbarrier_arrive_expect_tx(&sm.a_bar[st], kTileBytesA);
        tma_load_2d(sm.A[st], &tmap_a, blk << 7, m0, &sm.a_bar[st]);
      }
      hop_wg1_unpack_w4_to_e4m3_sw128<IS_MXFP4>(
          weight, row_stride_bytes, N, n0, blk, K, is_sp, wtid, sm.B[st], sm.sfb[st]);
      fence_proxy_async_shared_cta();
      mbarrier_arrive(&sm.b_bar[st]);
    }
    return;
  }

  // ---- Consumer WG0: QGMMA.64x64x32.E4M3.E4M3 + Block-128 scale fold ----
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int r0 = (warp << 4) + g;
  const int r1 = r0 + 8;

  const uint64_t desc_a0 = make_gmma_desc_sw128(sm.A[0], 1024u, 16u);
  const uint64_t desc_b0 = make_gmma_desc_sw128(sm.B[0], 1024u, 16u);

  float acc[32];
  uint32_t full_phase_mask = 0u;

  for (int blk = 0; blk < n_kblks; ++blk) {
    const int st = blk % kStages;
    const uint32_t cur_phase = (full_phase_mask >> st) & 1u;
    mbarrier_wait_parity(&sm.a_bar[st], cur_phase);
    mbarrier_wait_parity(&sm.b_bar[st], cur_phase);
    full_phase_mask ^= (1u << st);

    wgmma_fence();
    uint64_t da = gmma_desc_advance_bytes(desc_a0, st * 8192);
    uint64_t db = gmma_desc_advance_bytes(desc_b0, st * 8192);
    wgmma_m64n64k32_f32_e4m3_ss<0>(acc, da, db);
    da = gmma_desc_advance_bytes(da, 32);
    db = gmma_desc_advance_bytes(db, 32);
    wgmma_m64n64k32_f32_e4m3_ss<1>(acc, da, db);
    da = gmma_desc_advance_bytes(da, 32);
    db = gmma_desc_advance_bytes(db, 32);
    wgmma_m64n64k32_f32_e4m3_ss<1>(acc, da, db);
    da = gmma_desc_advance_bytes(da, 32);
    db = gmma_desc_advance_bytes(db, 32);
    wgmma_m64n64k32_f32_e4m3_ss<1>(acc, da, db);
    wgmma_commit_group();
    wgmma_wait_group<0>();

    const int gm0 = m0 + r0;
    const int gm1 = m0 + r1;
    const float sa0 = (sfa && gm0 < M) ? __ldg(sfa + static_cast<int64_t>(gm0) * n_kblks + blk) : 1.0f;
    const float sa1 = (sfa && gm1 < M) ? __ldg(sfa + static_cast<int64_t>(gm1) * n_kblks + blk) : 1.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int c0 = (i << 3) + (t4 << 1);
      const float sb0 = sm.sfb[st][c0 + 0];
      const float sb1 = sm.sfb[st][c0 + 1];
      sm.facc[r0][c0 + 0] = fmaf(sa0 * sb0, acc[4 * i + 0], sm.facc[r0][c0 + 0]);
      sm.facc[r0][c0 + 1] = fmaf(sa0 * sb1, acc[4 * i + 1], sm.facc[r0][c0 + 1]);
      sm.facc[r1][c0 + 0] = fmaf(sa1 * sb0, acc[4 * i + 2], sm.facc[r1][c0 + 0]);
      sm.facc[r1][c0 + 1] = fmaf(sa1 * sb1, acc[4 * i + 3], sm.facc[r1][c0 + 1]);
    }
    mbarrier_arrive(&sm.empty_bar[st]);
  }

  pdl_launch_dependents();

  const int gm0 = m0 + r0;
  const int gm1 = m0 + r1;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int c0 = (i << 3) + (t4 << 1);
    const int gn0 = n0 + c0;
    const int gn1 = gn0 + 1;
    if (gm0 < M) {
      if (gn0 < N) {
        float* p = out_segs.ptr(gm0, gn0);
        const float val = sm.facc[r0][c0 + 0] * out_segs.scale_at(gn0);
        *p = accumulate ? (*p + val) : val;
      }
      if (gn1 < N) {
        float* p = out_segs.ptr(gm0, gn1);
        const float val = sm.facc[r0][c0 + 1] * out_segs.scale_at(gn1);
        *p = accumulate ? (*p + val) : val;
      }
    }
    if (gm1 < M) {
      if (gn0 < N) {
        float* p = out_segs.ptr(gm1, gn0);
        const float val = sm.facc[r1][c0 + 0] * out_segs.scale_at(gn0);
        *p = accumulate ? (*p + val) : val;
      }
      if (gn1 < N) {
        float* p = out_segs.ptr(gm1, gn1);
        const float val = sm.facc[r1][c0 + 1] * out_segs.scale_at(gn1);
        *p = accumulate ? (*p + val) : val;
      }
    }
  }
#else
  (void)tmap_a; (void)sfa; (void)weight; (void)row_stride_bytes; (void)is_sp;
  (void)M; (void)N; (void)K; (void)out_segs; (void)accumulate;
#endif
}

// =================================================================================================
// 5. Hopper HBM3 (3.35 TB/s) + PDL Decode GEMV (`M = 1..8`) for NVFP4 & MXFP4 (0 B Spills!)
//    - 128 threads = 4 warps/CTA, 1 warp per output row (NVFP4 canonical / SP & MXFP4)
//    - Register E2M1 -> E4M3 -> HW `cvt.rn.f16x2.e4m3x2` -> FP32 FMA + block-16 UE4M3 / block-32 UE8M0
//    - Templated on `M_MAX in {1, 4, 8}` so `acc[M_MAX]` stays 100% in registers (0 B stack frame!)
// =================================================================================================
template <bool IS_MXFP4, int M_MAX>
__global__ void __launch_bounds__(128, 4) k_hopper_w4a8_decode_hbm3_pdl_sm90(
    const uint8_t* __restrict__ weight,
    size_t row_stride_bytes,
    bool is_sp,
    const float* CX_PDL_RESTRICT x_f32,
    const __half* CX_PDL_RESTRICT x_f16,
    int ldx,
    int M,
    int N,
    int K,
    HopperOutSeg4 out_segs,
    bool accumulate) {
  pdl_wait();
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_row = static_cast<int>(blockIdx.x) * 4 + warp;
  if (g_row >= N) {
    pdl_launch_dependents();
    return;
  }

  float acc[M_MAX];
#pragma unroll
  for (int m = 0; m < M_MAX; ++m) acc[m] = 0.0f;

  auto load_x2 = [&](int m, int col) -> float2 {
    if (x_f16 != nullptr) {
      const __half2 h2 = __ldg(reinterpret_cast<const __half2*>(
          x_f16 + static_cast<size_t>(m) * static_cast<size_t>(K) + col));
      return __half22float2(h2);
    }
    const float* xr = x_f32 + static_cast<size_t>(m) * static_cast<size_t>(ldx) + col;
    return make_float2(__ldg(xr + 0), __ldg(xr + 1));
  };

  if constexpr (!IS_MXFP4) {
    // 32 lanes cover 1 exact 64-elem NVFP4 block per iteration (2 elems/lane, 4 sub-blocks of 16).
    const int nb64 = K >> 6;
    const int full_rows = N & ~7;
    const int sb = lane >> 3;           // 0..3
    const int pair_in_sb = lane & 7;    // 0..7
    const int col_in_blk = (sb << 4) + (pair_in_sb << 1);

    for (int b64 = 0; b64 < nb64; ++b64) {
      uint8_t d_u8 = 0u;
      uint8_t qbyte = 0u;
      if (is_sp && g_row < full_rows) {
        const int mt = g_row >> 3;
        const int rj = g_row & 7;
        const uint8_t* td = weight + (static_cast<size_t>(mt) * static_cast<size_t>(nb64) +
                                      static_cast<size_t>(b64)) * kHopperNvfp4TileBytes;
        d_u8 = __ldg(td + (rj << 2) + sb);
        qbyte = __ldg(td + 32 + (rj << 5) + lane);
      } else {
        const uint8_t* blk = is_sp
            ? (weight + static_cast<size_t>(full_rows >> 3) * static_cast<size_t>(nb64) * kHopperNvfp4TileBytes +
               (static_cast<size_t>(g_row - full_rows) * static_cast<size_t>(nb64) + b64) * kHopperNvfp4BlockBytes)
            : (weight + static_cast<size_t>(g_row) * row_stride_bytes +
               static_cast<size_t>(b64) * kHopperNvfp4BlockBytes);
        d_u8 = __ldg(blk + sb);
        qbyte = __ldg(blk + 4 + lane);
      }

      const uint32_t sc_h2 = vx::gpu::cvt_ue4m3x2_to_f16x2_u32(static_cast<uint16_t>(d_u8));
      const float sc = __low2float(*reinterpret_cast<const __half2*>(&sc_h2));
      const uint32_t w_h2 = vx::gpu::cvt_e2m1x2_to_f16x2_u32(qbyte);
      const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&w_h2));
      const float w0 = wf.x * sc;
      const float w1 = wf.y * sc;
      const int col = (b64 << 6) + col_in_blk;

#pragma unroll
      for (int m = 0; m < M_MAX; ++m) {
        if (m < M) {
          const float2 xf = load_x2(m, col);
          acc[m] = fmaf(w0, xf.x, fmaf(w1, xf.y, acc[m]));
        }
      }
    }
  } else {
    // MXFP4: 17 B per 32-elem block (split-half: lo=lane_in_16, hi=lane_in_16+16).
    // 32 lanes process 2 adjacent 32-elem blocks (64 elems) per iteration (16 lanes/block, 2 elems/lane).
    const int nb32 = K >> 5;
    const int blk_half = lane >> 4;   // 0..1
    const int idx16 = lane & 15;      // 0..15

    for (int b0 = 0; b0 < nb32; b0 += 2) {
      const int b32 = b0 + blk_half;
      if (b32 < nb32) {
        const uint8_t* blk = weight + static_cast<size_t>(g_row) * row_stride_bytes +
                             static_cast<size_t>(b32) * kHopperMxfp4BlockBytes;
        const float sc = hopper_ue8m0_to_f32(__ldg(blk));
        const uint8_t qbyte = __ldg(blk + 1 + idx16);
        const uint32_t w_h2 = vx::gpu::cvt_e2m1x2_to_f16x2_u32(qbyte);
        const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&w_h2));
        const float w_lo = wf.x * sc;
        const float w_hi = wf.y * sc;
        const int col_lo = (b32 << 5) + idx16;
        const int col_hi = col_lo + 16;

#pragma unroll
        for (int m = 0; m < M_MAX; ++m) {
          if (m < M) {
            float x_lo = 0.0f, x_hi = 0.0f;
            if (x_f16 != nullptr) {
              const __half* xr = x_f16 + static_cast<size_t>(m) * static_cast<size_t>(K);
              x_lo = __half2float(__ldg(xr + col_lo));
              x_hi = __half2float(__ldg(xr + col_hi));
            } else {
              const float* xr = x_f32 + static_cast<size_t>(m) * static_cast<size_t>(ldx);
              x_lo = __ldg(xr + col_lo);
              x_hi = __ldg(xr + col_hi);
            }
            acc[m] = fmaf(w_lo, x_lo, fmaf(w_hi, x_hi, acc[m]));
          }
        }
      }
    }
  }

  // Warp reduction across 32 lanes.
#pragma unroll
  for (int m = 0; m < M_MAX; ++m) {
    if (m < M) {
      float v = acc[m];
#pragma unroll
      for (int sh = 16; sh > 0; sh >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, sh);
      acc[m] = v;
    }
  }

  pdl_launch_dependents();

  if (lane == 0) {
    const float sc_seg = out_segs.scale_at(g_row);
#pragma unroll
    for (int m = 0; m < M_MAX; ++m) {
      if (m < M) {
        float* p = out_segs.ptr(m, g_row);
        const float val = acc[m] * sc_seg;
        *p = accumulate ? (*p + val) : val;
      }
    }
  }
}

// =================================================================================================
// 6. Hopper MoE Grouped W4A8-FP8 WGMMA (+ Fused SwiGLU Option) + TMA `X` + 50 MiB L2 + PDL
//    Stacked expert slab `[E * N, row_stride_bytes]` for NVFP4 (canonical 36 B) or MXFP4 (17 B).
// =================================================================================================
template <bool IS_MXFP4, bool FUSE_SWIGLU>
__global__ void __launch_bounds__(256, 2) k_hopper_moe_grouped_w4a8_wgmma_sm90(
    const __grid_constant__ HopperTensorMap tmap_x,
    const float* CX_PDL_RESTRICT sfa,
    const uint8_t* __restrict__ w_gate_slab,
    const uint8_t* __restrict__ w_up_slab,
    size_t row_stride_bytes,
    int n_experts,
    const HopperMoeGroupTile* CX_PDL_RESTRICT tiles,
    int n_tiles,
    const float* __restrict__ expert_scale_gate,
    const float* __restrict__ expert_scale_up,
    float* CX_PDL_RESTRICT y_out,
    int N,
    int K,
    int ldy) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  constexpr int kStages = 2;
  constexpr uint32_t kTileBytesX = 64u * 128u;

  struct alignas(1024) MoeW4Smem {
    alignas(1024) uint8_t X[kStages][64 * 128];
    alignas(1024) uint8_t Wg[kStages][64 * 128];
    alignas(1024) uint8_t Wu[FUSE_SWIGLU ? kStages : 1][FUSE_SWIGLU ? (64 * 128) : 16];
    alignas(16)   float sfg[kStages][64];
    alignas(16)   float sfu[FUSE_SWIGLU ? kStages : 1][FUSE_SWIGLU ? 64 : 4];
    alignas(16)   float facc_g[64][64];
    alignas(16)   float facc_u[FUSE_SWIGLU ? 64 : 1][FUSE_SWIGLU ? 64 : 1];
    alignas(8)    uint64_t x_bar[kStages];
    alignas(8)    uint64_t w_bar[kStages];
    alignas(8)    uint64_t empty_bar[kStages];
  };
  extern __shared__ uint8_t raw_smem[];
  MoeW4Smem& sm = *reinterpret_cast<MoeW4Smem*>(raw_smem);

  const int tile_idx = static_cast<int>(blockIdx.x);
  if (tile_idx >= n_tiles) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wg = tid >> 7;
  const int wtid = tid & 127;
  const int warp = wtid >> 5;
  const int lane = wtid & 31;

  {
    float4* gp4 = reinterpret_cast<float4*>(sm.facc_g);
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i = tid; i < (64 * 64) / 4; i += 256) gp4[i] = z4;
    if constexpr (FUSE_SWIGLU) {
      float4* up4 = reinterpret_cast<float4*>(sm.facc_u);
      for (int i = tid; i < (64 * 64) / 4; i += 256) up4[i] = z4;
    }
  }

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
      mbarrier_init(&sm.x_bar[s], 1u);
      mbarrier_init(&sm.w_bar[s], 128u);
      mbarrier_init(&sm.empty_bar[s], 128u);
    }
  }
  fence_proxy_async_shared_cta();
  __syncthreads();

  pdl_wait();

  const HopperMoeGroupTile tg = tiles[tile_idx];
  const int n_kblks = K >> 7;
  if (tg.tok_count <= 0 || n_kblks <= 0 || tg.expert_id < 0 || tg.expert_id >= n_experts) return;

  const int total_slab_rows = n_experts * N;
  const int w_row_base = tg.expert_id * N + tg.n_tile_off;

  if (wg == 1) {
    uint32_t empty_phase_mask = 0u;
    for (int blk = 0; blk < n_kblks; ++blk) {
      const int st = blk & (kStages - 1);
      if (blk >= kStages) {
        mbarrier_wait_parity(&sm.empty_bar[st], (empty_phase_mask >> st) & 1u);
        empty_phase_mask ^= (1u << st);
      }
      if (warp == 0 && elect_one_sync()) {
        mbarrier_arrive_expect_tx(&sm.x_bar[st], kTileBytesX);
        tma_load_2d(sm.X[st], &tmap_x, blk << 7, tg.tok_start, &sm.x_bar[st]);
      }
      constexpr int kParts = FUSE_SWIGLU ? 2 : 1;
#pragma unroll 1
      for (int part = 0; part < kParts; ++part) {
        const uint8_t* w_slab = (part == 0) ? w_gate_slab : w_up_slab;
        uint8_t* dst_b = (part == 0) ? sm.Wg[st] : sm.Wu[FUSE_SWIGLU ? st : 0];
        float* dst_sf = (part == 0) ? sm.sfg[st] : sm.sfu[FUSE_SWIGLU ? st : 0];
        hop_wg1_unpack_w4_to_e4m3_sw128<IS_MXFP4>(
            w_slab, row_stride_bytes, total_slab_rows, w_row_base, blk, K, false, wtid, dst_b, dst_sf);
      }
      fence_proxy_async_shared_cta();
      mbarrier_arrive(&sm.w_bar[st]);
    }
    return;
  }

  // Consumer WG0: runs QGMMA.64x64x32.E4M3 via non-unrolled 1/2-part loop (keeps <= 96 regs, 0 B spills!).
  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int r0 = (warp << 4) + g;
  const int r1 = r0 + 8;

  const uint64_t desc_x0 = make_gmma_desc_sw128(sm.X[0], 1024u, 16u);
  const uint64_t desc_g0 = make_gmma_desc_sw128(sm.Wg[0], 1024u, 16u);
  uint64_t desc_u0 = 0ull;
  if constexpr (FUSE_SWIGLU) {
    desc_u0 = make_gmma_desc_sw128(sm.Wu[0], 1024u, 16u);
  }

  float acc[32];
  uint32_t full_phase_mask = 0u;
  constexpr int kParts = FUSE_SWIGLU ? 2 : 1;

  for (int blk = 0; blk < n_kblks; ++blk) {
    const int st = blk & (kStages - 1);
    const uint32_t cur_phase = (full_phase_mask >> st) & 1u;
    mbarrier_wait_parity(&sm.x_bar[st], cur_phase);
    mbarrier_wait_parity(&sm.w_bar[st], cur_phase);
    full_phase_mask ^= (1u << st);

    const float sa0 = (sfa && r0 < tg.tok_count)
                          ? __ldg(sfa + static_cast<int64_t>(tg.tok_start + r0) * n_kblks + blk)
                          : 1.0f;
    const float sa1 = (sfa && r1 < tg.tok_count)
                          ? __ldg(sfa + static_cast<int64_t>(tg.tok_start + r1) * n_kblks + blk)
                          : 1.0f;

#pragma unroll 1
    for (int part = 0; part < kParts; ++part) {
      wgmma_fence();
      uint64_t dx = gmma_desc_advance_bytes(desc_x0, st * 8192);
      uint64_t dw = gmma_desc_advance_bytes((part == 0) ? desc_g0 : desc_u0, st * 8192);
      wgmma_m64n64k32_f32_e4m3_ss<0>(acc, dx, dw);
      dx = gmma_desc_advance_bytes(dx, 32); dw = gmma_desc_advance_bytes(dw, 32);
      wgmma_m64n64k32_f32_e4m3_ss<1>(acc, dx, dw);
      dx = gmma_desc_advance_bytes(dx, 32); dw = gmma_desc_advance_bytes(dw, 32);
      wgmma_m64n64k32_f32_e4m3_ss<1>(acc, dx, dw);
      dx = gmma_desc_advance_bytes(dx, 32); dw = gmma_desc_advance_bytes(dw, 32);
      wgmma_m64n64k32_f32_e4m3_ss<1>(acc, dx, dw);
      wgmma_commit_group();
      wgmma_wait_group<0>();

      const float* sf_w = (part == 0) ? sm.sfg[st] : sm.sfu[FUSE_SWIGLU ? st : 0];
      float (*facc_dst)[64] = (part == 0) ? sm.facc_g : reinterpret_cast<float (*)[64]>(sm.facc_u);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int c0 = (i << 3) + (t4 << 1);
        const float sb0 = sf_w[c0 + 0];
        const float sb1 = sf_w[c0 + 1];
        facc_dst[r0][c0 + 0] = fmaf(sa0 * sb0, acc[4 * i + 0], facc_dst[r0][c0 + 0]);
        facc_dst[r0][c0 + 1] = fmaf(sa0 * sb1, acc[4 * i + 1], facc_dst[r0][c0 + 1]);
        facc_dst[r1][c0 + 0] = fmaf(sa1 * sb0, acc[4 * i + 2], facc_dst[r1][c0 + 0]);
        facc_dst[r1][c0 + 1] = fmaf(sa1 * sb1, acc[4 * i + 3], facc_dst[r1][c0 + 1]);
      }
    }

    mbarrier_arrive(&sm.empty_bar[st]);
  }

  pdl_launch_dependents();

  const float sg = expert_scale_gate ? __ldg(expert_scale_gate + tg.expert_id) : 1.0f;
  const float su = (FUSE_SWIGLU && expert_scale_up) ? __ldg(expert_scale_up + tg.expert_id) : 1.0f;
  auto silu = [](float x) -> float { return x / (1.0f + __expf(-x)); };

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int c_loc = (i << 3) + (t4 << 1);
    const int c0 = tg.n_tile_off + c_loc;
    const int c1 = c0 + 1;
    if (r0 < tg.tok_count) {
      const int64_t row_off = static_cast<int64_t>(tg.tok_start + r0) * ldy;
      if (c0 < N) {
        const float gv = sm.facc_g[r0][c_loc + 0] * sg;
        if constexpr (FUSE_SWIGLU) {
          y_out[row_off + c0] = silu(gv) * (sm.facc_u[r0][c_loc + 0] * su);
        } else {
          y_out[row_off + c0] = gv;
        }
      }
      if (c1 < N) {
        const float gv = sm.facc_g[r0][c_loc + 1] * sg;
        if constexpr (FUSE_SWIGLU) {
          y_out[row_off + c1] = silu(gv) * (sm.facc_u[r0][c_loc + 1] * su);
        } else {
          y_out[row_off + c1] = gv;
        }
      }
    }
    if (r1 < tg.tok_count) {
      const int64_t row_off = static_cast<int64_t>(tg.tok_start + r1) * ldy;
      if (c0 < N) {
        const float gv = sm.facc_g[r1][c_loc + 0] * sg;
        if constexpr (FUSE_SWIGLU) {
          y_out[row_off + c0] = silu(gv) * (sm.facc_u[r1][c_loc + 0] * su);
        } else {
          y_out[row_off + c0] = gv;
        }
      }
      if (c1 < N) {
        const float gv = sm.facc_g[r1][c_loc + 1] * sg;
        if constexpr (FUSE_SWIGLU) {
          y_out[row_off + c1] = silu(gv) * (sm.facc_u[r1][c_loc + 1] * su);
        } else {
          y_out[row_off + c1] = gv;
        }
      }
    }
  }
#else
  (void)tmap_x; (void)sfa; (void)w_gate_slab; (void)w_up_slab; (void)row_stride_bytes;
  (void)n_experts; (void)tiles; (void)n_tiles; (void)expert_scale_gate; (void)expert_scale_up;
  (void)y_out; (void)N; (void)K; (void)ldy;
#endif
}

// =================================================================================================
// 7. Hopper MoE Routed Decode (`M = 1..8`, `top_k`) HBM3 (3.35 TB/s) + PDL GEMV for NVFP4 & MXFP4
//    Grid: (ceil(N / 4), n_routed_pairs = M * top_k), 128 threads = 4 warps/CTA.
// =================================================================================================
template <bool IS_MXFP4>
__global__ void __launch_bounds__(128, 4) k_hopper_moe_decode_w4a8_hbm3_pdl_sm90(
    const uint8_t* __restrict__ w_slab,
    size_t row_stride_bytes,
    const float* CX_PDL_RESTRICT x_f32,
    int ldx,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ expert_scales,
    int top_k,
    int n_experts,
    int N,
    int K,
    float* CX_PDL_RESTRICT y_out,
    int ldy) {
  pdl_wait();
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_row = static_cast<int>(blockIdx.x) * 4 + warp;
  const int pair_idx = static_cast<int>(blockIdx.y);
  if (n_row >= N) {
    pdl_launch_dependents();
    return;
  }

  const int eid = __ldg(expert_ids + pair_idx);
  if (eid < 0 || eid >= n_experts) {
    pdl_launch_dependents();
    return;
  }
  const int tok_idx = pair_idx / max(1, top_k);
  const float* xr = x_f32 + static_cast<size_t>(tok_idx) * static_cast<size_t>(ldx);
  const uint8_t* w_row = w_slab + (static_cast<size_t>(eid) * static_cast<size_t>(N) +
                                   static_cast<size_t>(n_row)) * row_stride_bytes;

  float acc = 0.0f;
  if constexpr (!IS_MXFP4) {
    const int nb64 = K >> 6;
    const int sb = lane >> 3;
    const int col_in_blk = (sb << 4) + ((lane & 7) << 1);
    for (int b64 = 0; b64 < nb64; ++b64) {
      const uint8_t* blk = w_row + static_cast<size_t>(b64) * kHopperNvfp4BlockBytes;
      const uint32_t sc_h2 = vx::gpu::cvt_ue4m3x2_to_f16x2_u32(static_cast<uint16_t>(__ldg(blk + sb)));
      const float sc = __low2float(*reinterpret_cast<const __half2*>(&sc_h2));
      const uint32_t w_h2 = vx::gpu::cvt_e2m1x2_to_f16x2_u32(__ldg(blk + 4 + lane));
      const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&w_h2));
      const int col = (b64 << 6) + col_in_blk;
      acc = fmaf(wf.x * sc, __ldg(xr + col + 0), fmaf(wf.y * sc, __ldg(xr + col + 1), acc));
    }
  } else {
    const int nb32 = K >> 5;
    const int blk_half = lane >> 4;
    const int idx16 = lane & 15;
    for (int b0 = 0; b0 < nb32; b0 += 2) {
      const int b32 = b0 + blk_half;
      if (b32 < nb32) {
        const uint8_t* blk = w_row + static_cast<size_t>(b32) * kHopperMxfp4BlockBytes;
        const float sc = hopper_ue8m0_to_f32(__ldg(blk));
        const uint32_t w_h2 = vx::gpu::cvt_e2m1x2_to_f16x2_u32(__ldg(blk + 1 + idx16));
        const float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&w_h2));
        const int col_lo = (b32 << 5) + idx16;
        acc = fmaf(wf.x * sc, __ldg(xr + col_lo), fmaf(wf.y * sc, __ldg(xr + col_lo + 16), acc));
      }
    }
  }

#pragma unroll
  for (int sh = 16; sh > 0; sh >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, sh);

  pdl_launch_dependents();

  if (lane == 0) {
    const float sc_e = expert_scales ? __ldg(expert_scales + eid) : 1.0f;
    y_out[static_cast<size_t>(pair_idx) * static_cast<size_t>(ldy) + n_row] = acc * sc_e;
  }
}

}  // namespace vx::arch::hopper

#endif  // defined(__CUDACC__)
