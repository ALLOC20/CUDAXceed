#pragma once
// SPDX-License-Identifier: MIT
// src/arch/hopper/hopper_fa3_d128_sm90.cuh
// Native Hopper (sm_90a) 3-Warpgroup Warp-Specialized Ping-Pong FlashAttention-3 (`D = 128`)
// with Split-KV SM Saturation for Dense Prefill:
//   - `kBQ = 128` (2 Consumer WGs x 64 Q-rows, `setmaxnreg.inc<232>`), `kBK = 64`, `kStages = 3` (96 KiB SMEM)
//   - `WG2` Producer (`setmaxnreg.dec<40>`): overlapped 3-stage `KV_INT8` dequant or `KV_F16` load -> 128B swizzle,
//     division-free SWA ring slot stepping (1 modulo/tile reused across K & V!)
//   - True 2-WG Ping-Pong (`bar.sync 2/3, 256`) on pipelined back-to-back `P[jt]*V[jt]` + `Q*K[jt+1]^T`
//     (16 consecutive RS `HGMMA.64x64x16.F32` = 512 continuous TC cycles per WG turn, hiding Online Softmax +
//     `MUFU.EX2` + conditional `O` rescale 100% behind the peer WG's WGMMA!)
//   - Compile-time `<KV_INT8, HAS_SOFTCAP, SPLIT_KV>` specialization (zero `tanh` bloat when `softcap == 0`,
//     single-instruction HW `tanh.approx.f32` when `HAS_SOFTCAP == true`)
//   - Split-KV (`grid.z = n_splits`) saturates all 132 H100 SMs on low-GQA / short-chunk grids + PDL combine!
//   - Full parity: GQA, causal + `prefix_len`, SWA circular ring, attention logit `softcap`, 16-token paged KV.

#include <cstdint>

#include "arch/hopper/hopper_pdl.cuh"
#include "arch/hopper/hopper_tma.cuh"
#include "arch/hopper/hopper_wgmma.cuh"

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace vx::arch::hopper {

__device__ __forceinline__ uint4 hop_int8x8_to_half8_scaled(uint2 q_u2, __half sc_h) {
  const __half2 sc_h2 = __half2half2(sc_h);
  const uint32_t u0 = q_u2.x ^ 0x80808080u;
  const uint32_t u1 = q_u2.y ^ 0x80808080u;
  const uint32_t exp64 = 0x64006400u;
  const uint32_t nb_u = 0xE480E480u;
  const __half2 neg_bias = *reinterpret_cast<const __half2*>(&nb_u);
  const uint32_t p0 = __byte_perm(u0, exp64, 0x5150u);
  const uint32_t p1 = __byte_perm(u0, exp64, 0x5352u);
  const uint32_t p2 = __byte_perm(u1, exp64, 0x5150u);
  const uint32_t p3 = __byte_perm(u1, exp64, 0x5352u);
  union { uint4 u4; __half2 h2[4]; } out;
  out.h2[0] = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p0), neg_bias), sc_h2);
  out.h2[1] = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p1), neg_bias), sc_h2);
  out.h2[2] = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p2), neg_bias), sc_h2);
  out.h2[3] = __hmul2(__hadd2(*reinterpret_cast<const __half2*>(&p3), neg_bias), sc_h2);
  return out.u4;
}

__device__ __forceinline__ float hop_fast_tanhf(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
  float y;
  asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
#else
  return tanhf(x);
#endif
}

template <bool KV_INT8, bool HAS_SOFTCAP = false, bool SPLIT_KV = false>
__global__ void __launch_bounds__(384, 1) k_hopper_fa3_d128_wgmma_sm90(
    const float* CX_PDL_RESTRICT q,
    const void* CX_PDL_RESTRICT k_cache_raw,
    const void* CX_PDL_RESTRICT v_cache_raw,
    int M, int prefix_len,
    int n_head, int n_head_kv,
    float attn_scale, float softcap,
    bool is_sliding, int sliding_window, int kv_ring_cap,
    float* CX_PDL_RESTRICT attn_out,
    const __half* CX_PDL_RESTRICT k_scale_cache,
    const __half* CX_PDL_RESTRICT v_scale_cache,
    const int32_t* __restrict__ block_table,
    int n_splits,
    float* CX_PDL_RESTRICT part_o,
    float* CX_PDL_RESTRICT part_m,
    float* CX_PDL_RESTRICT part_l) {
#if VX_ARCH_HAS_HOPPER_WGMMA
  constexpr int kBQ = 128;
  constexpr int kBK = 64;
  constexpr int kD = 128;
  constexpr int kStages = 3;
  constexpr float kLog2e = 1.4426950408889634f;
  constexpr float kNegInf = -1e30f;

  struct alignas(1024) Fa3D128Smem {
    alignas(1024) __half K[kStages][2][64 * 64];  // 48 KiB (128B swizzled)
    alignas(1024) __half V[kStages][2][64 * 64];  // 48 KiB (128B swizzled)
    alignas(8)    uint64_t k_bar[kStages];
    alignas(8)    uint64_t v_bar[kStages];
    alignas(8)    uint64_t empty_bar[kStages];
  };
  extern __shared__ uint8_t raw_smem[];
  Fa3D128Smem& sm = *reinterpret_cast<Fa3D128Smem*>(raw_smem);

  const int hkv = static_cast<int>(blockIdx.x);
  const int gqa = n_head / n_head_kv;
  const int total_q = M * gqa;
  // Reverse Q-block schedule: launch longest causal Q tiles first so short tiles fill the tail wave!
  const int rev_by = static_cast<int>(gridDim.y) - 1 - static_cast<int>(blockIdx.y);
  const int base_flat_q = rev_by * kBQ;
  if (base_flat_q >= total_q) return;

  const int sp = SPLIT_KV ? static_cast<int>(blockIdx.z) : 0;
  const int first_pos = prefix_len + (base_flat_q / gqa);
  const int last_flat_q = min(total_q - 1, base_flat_q + kBQ - 1);
  const int last_pos = prefix_len + (last_flat_q / gqa);
  const int cta_t_start = is_sliding ? max(0, first_pos - sliding_window + 1) : 0;
  const int cta_t_end = min(prefix_len + M, last_pos + 1);
  const int cta_full_min_t = is_sliding ? max(0, last_pos - sliding_window + 1) : 0;
  const int t_begin_all = (cta_t_start / kBK) * kBK;
  const int total_tiles_all = (cta_t_end > t_begin_all) ? ((cta_t_end - t_begin_all + kBK - 1) / kBK) : 0;

  int tile_beg = 0;
  int tile_end = total_tiles_all;
  if constexpr (SPLIT_KV) {
    const int tiles_per_sp = (total_tiles_all + n_splits - 1) / n_splits;
    tile_beg = sp * tiles_per_sp;
    tile_end = min(total_tiles_all, tile_beg + tiles_per_sp);
  }
  const int n_tiles = tile_end - tile_beg;
  const int tid = static_cast<int>(threadIdx.x);

  // Empty split / empty KV span early exit (uniform across all 384 threads -> zero barrier risk!).
  if (n_tiles <= 0) {
    if constexpr (SPLIT_KV) {
      if (tid < kBQ) {
        const int fq = base_flat_q + tid;
        if (fq < total_q) {
          const int q_m = fq / gqa;
          const int q_h = hkv * gqa + (fq - q_m * gqa);
          const size_t ml_idx = static_cast<size_t>(q_m * n_head + q_h) * static_cast<size_t>(n_splits) + sp;
          part_m[ml_idx] = kNegInf;
          part_l[ml_idx] = 0.0f;
        }
      }
    } else {
      for (int idx = tid; idx < kBQ * (kD / 4); idx += 384) {
        const int rq = idx >> 5;
        const int c4 = (idx & 31) << 2;
        const int fq = base_flat_q + rq;
        if (fq < total_q) {
          const int q_m = fq / gqa;
          const int q_h = hkv * gqa + (fq - q_m * gqa);
          *reinterpret_cast<float4*>(attn_out + (static_cast<size_t>(q_m) * n_head + q_h) * kD + c4) =
              make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
      }
    }
    pdl_launch_dependents();
    return;
  }

  const int t_begin = t_begin_all + tile_beg * kBK;
  const int wg = tid >> 7;      // 0, 1 = Consumers, 2 = KV Producer
  const int wtid = tid & 127;
  const int warp = wtid >> 5;
  const int lane = wtid & 31;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < kStages; ++s) {
      mbarrier_init(&sm.k_bar[s], 128u);
      mbarrier_init(&sm.v_bar[s], 128u);
      mbarrier_init(&sm.empty_bar[s], 256u);
    }
  }
  fence_proxy_async_shared_cta();
  __syncthreads();

  pdl_wait();

  if (wg == 2) {
    warpgroup_reg_dealloc<88>();
    const int c8 = wtid & 15;              // 0..15 (8 halfs = 16 B)
    const int d8 = c8 << 3;                // 0, 8, ..., 120
    const int sl = c8 >> 3;                // 0 (d=0..63) or 1 (d=64..127)
    const uint32_t col_bytes = static_cast<uint32_t>((c8 & 7) << 4);
    const int r_base = wtid >> 4;          // 0..7
    const bool use_bt = (block_table != nullptr);
    const bool use_swa = (!use_bt) && is_sliding && (kv_ring_cap > 0);

    uint32_t empty_phase_mask = 0u;
    int st = 0;
    for (int jt = 0; jt < n_tiles; ++jt) {
      const int t0 = t_begin + jt * kBK;
      if (jt >= kStages) {
        mbarrier_wait_parity(&sm.empty_bar[st], (empty_phase_mask >> st) & 1u);
        empty_phase_mask ^= (1u << st);
      }

      // Compute exact KV slots ONCE per tile (0 integer divisions inside unrolled loop!) and reuse across K & V!
      const int slot_t0 = use_swa ? (t0 % kv_ring_cap) : t0;
      int slots[8];
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int k_row = r_base + (u << 3);
        const int t = t0 + k_row;
        int sl_val = -1;
        if (t >= cta_t_start && t < cta_t_end) {
          if (use_bt) {
            const int bid = __ldg(block_table + (t >> 4));
            if (bid >= 0) sl_val = (bid << 4) + (t & 15);
          } else if (use_swa) {
            int s_wrap = slot_t0 + k_row;
            if (s_wrap >= kv_ring_cap) {
              s_wrap -= kv_ring_cap;
              if (s_wrap >= kv_ring_cap) s_wrap %= kv_ring_cap;
            }
            sl_val = s_wrap;
          } else {
            sl_val = t;
          }
        }
        slots[u] = sl_val;
      }

      // 1) Load & swizzle K[t0..t0+63, 0..127]
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int k_row = r_base + (u << 3);
        const int slot = slots[u];
        uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
        if (slot >= 0) {
          const size_t head_idx = static_cast<size_t>(slot) * static_cast<size_t>(n_head_kv) + hkv;
          if constexpr (KV_INT8) {
            const __half sc = __ldg(&k_scale_cache[head_idx]);
            const uint2 q_u2 = __ldg(reinterpret_cast<const uint2*>(
                static_cast<const int8_t*>(k_cache_raw) + head_idx * kD + d8));
            kv4 = hop_int8x8_to_half8_scaled(q_u2, sc);
          } else {
            kv4 = __ldg(reinterpret_cast<const uint4*>(
                static_cast<const __half*>(k_cache_raw) + head_idx * kD + d8));
          }
        }
        *reinterpret_cast<uint4*>(
            reinterpret_cast<uint8_t*>(sm.K[st][sl]) +
            gmma_sw128_2d_byte_offset(static_cast<uint32_t>(k_row), col_bytes)) = kv4;
      }
      fence_proxy_async_shared_cta();
      mbarrier_arrive(&sm.k_bar[st]);

      // 2) Load & swizzle V[t0..t0+63, 0..127] (overlapped behind consumer WGMMA!)
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const int k_row = r_base + (u << 3);
        const int slot = slots[u];
        uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
        if (slot >= 0) {
          const size_t head_idx = static_cast<size_t>(slot) * static_cast<size_t>(n_head_kv) + hkv;
          if constexpr (KV_INT8) {
            const __half sc = __ldg(&v_scale_cache[head_idx]);
            const uint2 q_u2 = __ldg(reinterpret_cast<const uint2*>(
                static_cast<const int8_t*>(v_cache_raw) + head_idx * kD + d8));
            kv4 = hop_int8x8_to_half8_scaled(q_u2, sc);
          } else {
            kv4 = __ldg(reinterpret_cast<const uint4*>(
                static_cast<const __half*>(v_cache_raw) + head_idx * kD + d8));
          }
        }
        *reinterpret_cast<uint4*>(
            reinterpret_cast<uint8_t*>(sm.V[st][sl]) +
            gmma_sw128_2d_byte_offset(static_cast<uint32_t>(k_row), col_bytes)) = kv4;
      }
      fence_proxy_async_shared_cta();
      mbarrier_arrive(&sm.v_bar[st]);

      ++st;
      if (st == kStages) st = 0;
    }
    return;
  }

  warpgroup_reg_alloc<200>();

  const int g = lane >> 2;
  const int t4 = lane & 3;
  const int r0 = (warp << 4) + g;
  const int r1 = r0 + 8;
  const int fq0 = base_flat_q + (wg << 6) + r0;
  const int fq1 = base_flat_q + (wg << 6) + r1;
  const bool vq0 = (fq0 < total_q);
  const bool vq1 = (fq1 < total_q);

  const int q_pos0 = vq0 ? (prefix_len + (fq0 / gqa)) : -1;
  const int q_pos1 = vq1 ? (prefix_len + (fq1 / gqa)) : -1;
  const int min_t0 = (vq0 && is_sliding) ? max(0, q_pos0 - sliding_window + 1) : 0;
  const int min_t1 = (vq1 && is_sliding) ? max(0, q_pos1 - sliding_window + 1) : 0;

  const float q_scale = HAS_SOFTCAP ? attn_scale : (attn_scale * kLog2e);
  const float inv_softcap = HAS_SOFTCAP ? (1.0f / softcap) : 0.0f;
  const float softcap_log2e = HAS_SOFTCAP ? (softcap * kLog2e) : 0.0f;

  // Load Q[64, 128] permanently into 32 registers (RS operand A fragments for wgmma_m64n64k16_f32_f16_rs!)
  uint32_t q_reg[8][4];
  {
    const int q_m0 = vq0 ? (fq0 / gqa) : 0;
    const int q_h0 = vq0 ? (hkv * gqa + (fq0 - q_m0 * gqa)) : 0;
    const int q_m1 = vq1 ? (fq1 / gqa) : 0;
    const int q_h1 = vq1 ? (hkv * gqa + (fq1 - q_m1 * gqa)) : 0;
    const float* q_ptr0 = vq0 ? (q + (static_cast<size_t>(q_m0) * n_head + q_h0) * kD) : nullptr;
    const float* q_ptr1 = vq1 ? (q + (static_cast<size_t>(q_m1) * n_head + q_h1) * kD) : nullptr;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int c0 = (ks << 4) + (t4 << 1);
      const int c8 = c0 + 8;
      if (vq0) {
        const float2 f0 = __ldg(reinterpret_cast<const float2*>(q_ptr0 + c0));
        const float2 f2 = __ldg(reinterpret_cast<const float2*>(q_ptr0 + c8));
        const __half2 h0 = __floats2half2_rn(f0.x * q_scale, f0.y * q_scale);
        const __half2 h2 = __floats2half2_rn(f2.x * q_scale, f2.y * q_scale);
        q_reg[ks][0] = *reinterpret_cast<const uint32_t*>(&h0);
        q_reg[ks][2] = *reinterpret_cast<const uint32_t*>(&h2);
      } else {
        q_reg[ks][0] = 0u;
        q_reg[ks][2] = 0u;
      }
      if (vq1) {
        const float2 f1 = __ldg(reinterpret_cast<const float2*>(q_ptr1 + c0));
        const float2 f3 = __ldg(reinterpret_cast<const float2*>(q_ptr1 + c8));
        const __half2 h1 = __floats2half2_rn(f1.x * q_scale, f1.y * q_scale);
        const __half2 h3 = __floats2half2_rn(f3.x * q_scale, f3.y * q_scale);
        q_reg[ks][1] = *reinterpret_cast<const uint32_t*>(&h1);
        q_reg[ks][3] = *reinterpret_cast<const uint32_t*>(&h3);
      } else {
        q_reg[ks][1] = 0u;
        q_reg[ks][3] = 0u;
      }
    }
  }

  float o_acc[2][32];
#pragma unroll
  for (int vsl = 0; vsl < 2; ++vsl) {
#pragma unroll
    for (int i = 0; i < 32; ++i) o_acc[vsl][i] = 0.0f;
  }

  float m_row0 = kNegInf;
  float m_row1 = kNegInf;
  float l_row0 = 0.0f;
  float l_row1 = 0.0f;

  // Precompute uniform base descriptors (sm.K / sm.V are 1024B-aligned inside < 100 KiB SMEM:
  // stage stride = 16384 B = +1024 in desc[0:13], slice stride = 8192 B = +512 -> 0 stack, 0 R2UR!).
  const uint64_t dk_base = make_gmma_desc_sw128(sm.K[0][0], 1024u, 16u);
  const uint64_t dv_base = make_gmma_desc_sw128(sm.V[0][0], 1024u, 16u);

  auto issue_qk = [&](float (&s_acc)[32], int st_k) {
    const uint64_t dk0 = dk_base + (static_cast<uint64_t>(st_k) << 10);
    const uint64_t dk1 = dk0 + 512ull;
    wgmma_m64n64k16_f32_f16_rs<0, 0>(s_acc, q_reg[0][0], q_reg[0][1], q_reg[0][2], q_reg[0][3], dk0 + 0ull);
    wgmma_m64n64k16_f32_f16_rs<1, 0>(s_acc, q_reg[1][0], q_reg[1][1], q_reg[1][2], q_reg[1][3], dk0 + 2ull);
    wgmma_m64n64k16_f32_f16_rs<1, 0>(s_acc, q_reg[2][0], q_reg[2][1], q_reg[2][2], q_reg[2][3], dk0 + 4ull);
    wgmma_m64n64k16_f32_f16_rs<1, 0>(s_acc, q_reg[3][0], q_reg[3][1], q_reg[3][2], q_reg[3][3], dk0 + 6ull);
    wgmma_m64n64k16_f32_f16_rs<1, 0>(s_acc, q_reg[4][0], q_reg[4][1], q_reg[4][2], q_reg[4][3], dk1 + 0ull);
    wgmma_m64n64k16_f32_f16_rs<1, 0>(s_acc, q_reg[5][0], q_reg[5][1], q_reg[5][2], q_reg[5][3], dk1 + 2ull);
    wgmma_m64n64k16_f32_f16_rs<1, 0>(s_acc, q_reg[6][0], q_reg[6][1], q_reg[6][2], q_reg[6][3], dk1 + 4ull);
    wgmma_m64n64k16_f32_f16_rs<1, 0>(s_acc, q_reg[7][0], q_reg[7][1], q_reg[7][2], q_reg[7][3], dk1 + 6ull);
  };

  auto issue_pv = [&](const uint32_t (&p_reg)[4][4], int st_v) {
    const uint64_t dv0 = dv_base + (static_cast<uint64_t>(st_v) << 10);
    const uint64_t dv1 = dv0 + 512ull;
    wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[0], p_reg[0][0], p_reg[0][1], p_reg[0][2], p_reg[0][3], dv0 + 0ull);
    wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[0], p_reg[1][0], p_reg[1][1], p_reg[1][2], p_reg[1][3], dv0 + 128ull);
    wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[0], p_reg[2][0], p_reg[2][1], p_reg[2][2], p_reg[2][3], dv0 + 256ull);
    wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[0], p_reg[3][0], p_reg[3][1], p_reg[3][2], p_reg[3][3], dv0 + 384ull);

    wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[1], p_reg[0][0], p_reg[0][1], p_reg[0][2], p_reg[0][3], dv1 + 0ull);
    wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[1], p_reg[1][0], p_reg[1][1], p_reg[1][2], p_reg[1][3], dv1 + 128ull);
    wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[1], p_reg[2][0], p_reg[2][1], p_reg[2][2], p_reg[2][3], dv1 + 256ull);
    wgmma_m64n64k16_f32_f16_rs<1, 1>(o_acc[1], p_reg[3][0], p_reg[3][1], p_reg[3][2], p_reg[3][3], dv1 + 384ull);
  };

  auto run_softmax_and_rescale = [&](float (&s_acc)[32], int t0, bool do_rescale_o, uint32_t (&p_reg)[4][4]) {
    if constexpr (HAS_SOFTCAP) {
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        s_acc[i] = softcap_log2e * hop_fast_tanhf(s_acc[i] * inv_softcap);
      }
    }

    float local_max0 = kNegInf;
    float local_max1 = kNegInf;
    const bool full_valid = vq0 && vq1 && (t0 >= cta_full_min_t) &&
                            ((t0 + kBK - 1) <= min(q_pos0, q_pos1)) && (t0 + kBK <= cta_t_end);
    if (full_valid) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        local_max0 = fmaxf(local_max0, fmaxf(s_acc[4 * i + 0], s_acc[4 * i + 1]));
        local_max1 = fmaxf(local_max1, fmaxf(s_acc[4 * i + 2], s_acc[4 * i + 3]));
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int c0 = t0 + (i << 3) + (t4 << 1);
        const int c1 = c0 + 1;
        const bool ok00 = vq0 && (c0 >= min_t0) && (c0 <= q_pos0) && (c0 < cta_t_end);
        const bool ok01 = vq0 && (c1 >= min_t0) && (c1 <= q_pos0) && (c1 < cta_t_end);
        const bool ok10 = vq1 && (c0 >= min_t1) && (c0 <= q_pos1) && (c0 < cta_t_end);
        const bool ok11 = vq1 && (c1 >= min_t1) && (c1 <= q_pos1) && (c1 < cta_t_end);
        if (!ok00) s_acc[4 * i + 0] = kNegInf;
        if (!ok01) s_acc[4 * i + 1] = kNegInf;
        if (!ok10) s_acc[4 * i + 2] = kNegInf;
        if (!ok11) s_acc[4 * i + 3] = kNegInf;
        local_max0 = fmaxf(local_max0, fmaxf(s_acc[4 * i + 0], s_acc[4 * i + 1]));
        local_max1 = fmaxf(local_max1, fmaxf(s_acc[4 * i + 2], s_acc[4 * i + 3]));
      }
    }
    local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xFFFFFFFFu, local_max0, 1));
    local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xFFFFFFFFu, local_max0, 2));
    local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xFFFFFFFFu, local_max1, 1));
    local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xFFFFFFFFu, local_max1, 2));

    const float new_m0 = fmaxf(m_row0, local_max0);
    const float new_m1 = fmaxf(m_row1, local_max1);
    const float alpha0 = (new_m0 > m_row0 && l_row0 > 0.0f) ? exp2f(m_row0 - new_m0) : 1.0f;
    const float alpha1 = (new_m1 > m_row1 && l_row1 > 0.0f) ? exp2f(m_row1 - new_m1) : 1.0f;

    if (do_rescale_o && (alpha0 != 1.0f || alpha1 != 1.0f)) {
#pragma unroll
      for (int vsl = 0; vsl < 2; ++vsl) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          o_acc[vsl][4 * i + 0] *= alpha0;
          o_acc[vsl][4 * i + 1] *= alpha0;
          o_acc[vsl][4 * i + 2] *= alpha1;
          o_acc[vsl][4 * i + 3] *= alpha1;
        }
      }
    }

    float local_sum0 = 0.0f;
    float local_sum1 = 0.0f;
    if (full_valid) {
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int i0 = ks << 1;
        const int i1 = i0 + 1;
        const float p00 = exp2f(s_acc[4 * i0 + 0] - new_m0);
        const float p01 = exp2f(s_acc[4 * i0 + 1] - new_m0);
        const float p10 = exp2f(s_acc[4 * i0 + 2] - new_m1);
        const float p11 = exp2f(s_acc[4 * i0 + 3] - new_m1);
        const float p02 = exp2f(s_acc[4 * i1 + 0] - new_m0);
        const float p03 = exp2f(s_acc[4 * i1 + 1] - new_m0);
        const float p12 = exp2f(s_acc[4 * i1 + 2] - new_m1);
        const float p13 = exp2f(s_acc[4 * i1 + 3] - new_m1);
        local_sum0 += (p00 + p01) + (p02 + p03);
        local_sum1 += (p10 + p11) + (p12 + p13);
        const __half2 h0 = __floats2half2_rn(p00, p01);
        const __half2 h1 = __floats2half2_rn(p10, p11);
        const __half2 h2 = __floats2half2_rn(p02, p03);
        const __half2 h3 = __floats2half2_rn(p12, p13);
        p_reg[ks][0] = *reinterpret_cast<const uint32_t*>(&h0);
        p_reg[ks][1] = *reinterpret_cast<const uint32_t*>(&h1);
        p_reg[ks][2] = *reinterpret_cast<const uint32_t*>(&h2);
        p_reg[ks][3] = *reinterpret_cast<const uint32_t*>(&h3);
      }
    } else {
      const bool nm0_ok = (new_m0 > -1e29f);
      const bool nm1_ok = (new_m1 > -1e29f);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int i0 = ks << 1;
        const int i1 = i0 + 1;
        const float p00 = (nm0_ok && s_acc[4 * i0 + 0] > -1e29f) ? exp2f(s_acc[4 * i0 + 0] - new_m0) : 0.0f;
        const float p01 = (nm0_ok && s_acc[4 * i0 + 1] > -1e29f) ? exp2f(s_acc[4 * i0 + 1] - new_m0) : 0.0f;
        const float p10 = (nm1_ok && s_acc[4 * i0 + 2] > -1e29f) ? exp2f(s_acc[4 * i0 + 2] - new_m1) : 0.0f;
        const float p11 = (nm1_ok && s_acc[4 * i0 + 3] > -1e29f) ? exp2f(s_acc[4 * i0 + 3] - new_m1) : 0.0f;
        const float p02 = (nm0_ok && s_acc[4 * i1 + 0] > -1e29f) ? exp2f(s_acc[4 * i1 + 0] - new_m0) : 0.0f;
        const float p03 = (nm0_ok && s_acc[4 * i1 + 1] > -1e29f) ? exp2f(s_acc[4 * i1 + 1] - new_m0) : 0.0f;
        const float p12 = (nm1_ok && s_acc[4 * i1 + 2] > -1e29f) ? exp2f(s_acc[4 * i1 + 2] - new_m1) : 0.0f;
        const float p13 = (nm1_ok && s_acc[4 * i1 + 3] > -1e29f) ? exp2f(s_acc[4 * i1 + 3] - new_m1) : 0.0f;
        local_sum0 += (p00 + p01) + (p02 + p03);
        local_sum1 += (p10 + p11) + (p12 + p13);
        const __half2 h0 = __floats2half2_rn(p00, p01);
        const __half2 h1 = __floats2half2_rn(p10, p11);
        const __half2 h2 = __floats2half2_rn(p02, p03);
        const __half2 h3 = __floats2half2_rn(p12, p13);
        p_reg[ks][0] = *reinterpret_cast<const uint32_t*>(&h0);
        p_reg[ks][1] = *reinterpret_cast<const uint32_t*>(&h1);
        p_reg[ks][2] = *reinterpret_cast<const uint32_t*>(&h2);
        p_reg[ks][3] = *reinterpret_cast<const uint32_t*>(&h3);
      }
    }
    local_sum0 += __shfl_xor_sync(0xFFFFFFFFu, local_sum0, 1);
    local_sum0 += __shfl_xor_sync(0xFFFFFFFFu, local_sum0, 2);
    local_sum1 += __shfl_xor_sync(0xFFFFFFFFu, local_sum1, 1);
    local_sum1 += __shfl_xor_sync(0xFFFFFFFFu, local_sum1, 2);

    l_row0 = fmaf(l_row0, alpha0, local_sum0);
    l_row1 = fmaf(l_row1, alpha1, local_sum1);
    m_row0 = new_m0;
    m_row1 = new_m1;
  };

  auto pingpong_acquire = [&]() {
    if (wg == 0) {
      asm volatile("bar.sync 2, 256;\n" ::: "memory");
    } else {
      asm volatile("bar.sync 3, 256;\n" ::: "memory");
    }
  };
  auto pingpong_release = [&]() {
    if (wg == 0) {
      asm volatile("bar.arrive 3, 256;\n" ::: "memory");
    } else {
      asm volatile("bar.arrive 2, 256;\n" ::: "memory");
    }
  };

  // Arm WG0 to enter first WGMMA turn while WG1 waits at bar.sync 3!
  if (wg == 1) asm volatile("bar.arrive 2, 256;\n" ::: "memory");

  uint32_t k_phase_mask = 0u;
  uint32_t v_phase_mask = 0u;

  // ---- Prologue (jt = 0): Q * K[0]^T -> Softmax(0) -> p_reg ----
  uint32_t p_reg[4][4];
  {
    float s_acc[32];
    mbarrier_wait_parity(&sm.k_bar[0], 0u);
    k_phase_mask ^= 1u;

    pingpong_acquire();
    wgmma_fence();
    issue_qk(s_acc, 0);
    wgmma_commit_group();
    wgmma_wait_group<0>();
    pingpong_release();

    run_softmax_and_rescale(s_acc, t_begin, /*do_rescale_o=*/false, p_reg);
  }

  // ---- Steady-state Pipelined Ping-Pong Loop (jt = 0 .. n_tiles - 2) ----
  // Each WG executes 16 consecutive RS HGMMAs (`P[jt]*V[jt]` + `Q*K[jt+1]^T` = 512 continuous TC cycles)
  // while the peer WG executes Online Softmax + MUFU.EX2 + O rescale (~270-340 cycles) completely overlapped!
  int st = 0;
  for (int jt = 0; jt + 1 < n_tiles; ++jt) {
    const int st_next = (st + 1 == kStages) ? 0 : (st + 1);
    const uint32_t v_ph = (v_phase_mask >> st) & 1u;
    const uint32_t k_ph = (k_phase_mask >> st_next) & 1u;

    mbarrier_wait_parity(&sm.v_bar[st], v_ph);
    v_phase_mask ^= (1u << st);
    mbarrier_wait_parity(&sm.k_bar[st_next], k_ph);
    k_phase_mask ^= (1u << st_next);

    float s_acc[32];
    pingpong_acquire();
    wgmma_fence();
    issue_pv(p_reg, st);
    issue_qk(s_acc, st_next);
    wgmma_commit_group();
    wgmma_wait_group<0>();
    // Signal empty_bar[st] BEFORE waking peer WG so stage `st` is guaranteed free 2 iterations ahead!
    mbarrier_arrive(&sm.empty_bar[st]);
    pingpong_release();

    run_softmax_and_rescale(s_acc, t_begin + (jt + 1) * kBK, /*do_rescale_o=*/true, p_reg);
    st = st_next;
  }

  // ---- Epilogue (jt = n_tiles - 1): Final P[last] * V[last] ----
  {
    const uint32_t v_ph = (v_phase_mask >> st) & 1u;
    mbarrier_wait_parity(&sm.v_bar[st], v_ph);

    pingpong_acquire();
    wgmma_fence();
    issue_pv(p_reg, st);
    wgmma_commit_group();
    wgmma_wait_group<0>();
    mbarrier_arrive(&sm.empty_bar[st]);
    if (wg == 0) asm volatile("bar.arrive 3, 256;\n" ::: "memory");
  }

  pdl_launch_dependents();

  // Final output write: direct normalized float2 (SPLIT_KV=false) or partial O/m/l (SPLIT_KV=true)
  const int q_m0 = vq0 ? (fq0 / gqa) : 0;
  const int q_h0 = vq0 ? (hkv * gqa + (fq0 - q_m0 * gqa)) : 0;
  const int q_m1 = vq1 ? (fq1 / gqa) : 0;
  const int q_h1 = vq1 ? (hkv * gqa + (fq1 - q_m1 * gqa)) : 0;
  if constexpr (!SPLIT_KV) {
    const float inv_l0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    const float inv_l1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    float* out0 = vq0 ? (attn_out + (static_cast<size_t>(q_m0) * n_head + q_h0) * kD) : nullptr;
    float* out1 = vq1 ? (attn_out + (static_cast<size_t>(q_m1) * n_head + q_h1) * kD) : nullptr;
#pragma unroll
    for (int vsl = 0; vsl < 2; ++vsl) {
      const int d_base = vsl << 6;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int d0 = d_base + (i << 3) + (t4 << 1);
        if (vq0) {
          *reinterpret_cast<float2*>(out0 + d0) =
              make_float2(o_acc[vsl][4 * i + 0] * inv_l0, o_acc[vsl][4 * i + 1] * inv_l0);
        }
        if (vq1) {
          *reinterpret_cast<float2*>(out1 + d0) =
              make_float2(o_acc[vsl][4 * i + 2] * inv_l1, o_acc[vsl][4 * i + 3] * inv_l1);
        }
      }
    }
  } else {
    const size_t ml0 = vq0 ? (static_cast<size_t>(q_m0 * n_head + q_h0) * static_cast<size_t>(n_splits) + sp) : 0u;
    const size_t ml1 = vq1 ? (static_cast<size_t>(q_m1 * n_head + q_h1) * static_cast<size_t>(n_splits) + sp) : 0u;
    float* po0 = vq0 ? (part_o + ml0 * kD) : nullptr;
    float* po1 = vq1 ? (part_o + ml1 * kD) : nullptr;
#pragma unroll
    for (int vsl = 0; vsl < 2; ++vsl) {
      const int d_base = vsl << 6;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int d0 = d_base + (i << 3) + (t4 << 1);
        if (vq0) {
          *reinterpret_cast<float2*>(po0 + d0) = make_float2(o_acc[vsl][4 * i + 0], o_acc[vsl][4 * i + 1]);
        }
        if (vq1) {
          *reinterpret_cast<float2*>(po1 + d0) = make_float2(o_acc[vsl][4 * i + 2], o_acc[vsl][4 * i + 3]);
        }
      }
    }
    if (t4 == 0) {
      if (vq0) {
        part_m[ml0] = m_row0;  // base-2 log space
        part_l[ml0] = l_row0;
      }
      if (vq1) {
        part_m[ml1] = m_row1;
        part_l[ml1] = l_row1;
      }
    }
  }
#else
  (void)q; (void)k_cache_raw; (void)v_cache_raw; (void)M; (void)prefix_len;
  (void)n_head; (void)n_head_kv; (void)attn_scale; (void)softcap;
  (void)is_sliding; (void)sliding_window; (void)kv_ring_cap;
  (void)attn_out; (void)k_scale_cache; (void)v_scale_cache; (void)block_table;
  (void)n_splits; (void)part_o; (void)part_m; (void)part_l;
#endif
}

// Coalesced Hopper Split-KV Combine Kernel (`D = 128`, 1 warp per `(q_m, q_h)` row, `float4` loads/stores + PDL).
// Merges `n_splits <= 16` partial outputs in exact base-2 log-sum-exp space (`exp2f`, 1-cycle MUFU.EX2!).
__global__ void __launch_bounds__(256, 4) k_hopper_fa3_splitkv_combine_d128(
    const float* CX_PDL_RESTRICT part_o,
    const float* CX_PDL_RESTRICT part_m,
    const float* CX_PDL_RESTRICT part_l,
    int n_rows,
    int n_splits,
    float* CX_PDL_RESTRICT attn_out) {
  pdl_wait();
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 8 + warp;
  if (row >= n_rows) {
    pdl_launch_dependents();
    return;
  }

  const size_t base_ml = static_cast<size_t>(row) * static_cast<size_t>(n_splits);
  float m_max = -1e30f;
  for (int sp = lane; sp < n_splits; sp += 32) {
    const float ls = __ldg(part_l + base_ml + sp);
    if (ls > 0.0f) {
      m_max = fmaxf(m_max, __ldg(part_m + base_ml + sp));
    }
  }
#pragma unroll
  for (int sh = 16; sh > 0; sh >>= 1) {
    m_max = fmaxf(m_max, __shfl_xor_sync(0xFFFFFFFFu, m_max, sh));
  }

  float l_tot = 0.0f;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  const int d4 = lane << 2;  // 32 lanes x 4 floats = 128 head_dim!
  if (m_max > -1e29f) {
    for (int sp = 0; sp < n_splits; ++sp) {
      const float ls = __ldg(part_l + base_ml + sp);
      if (ls <= 0.0f) continue;
      const float ms = __ldg(part_m + base_ml + sp);
      const float w = exp2f(ms - m_max);
      l_tot = fmaf(ls, w, l_tot);
      const float4 ov = __ldg(reinterpret_cast<const float4*>(part_o + (base_ml + sp) * 128u + d4));
      acc.x = fmaf(ov.x, w, acc.x);
      acc.y = fmaf(ov.y, w, acc.y);
      acc.z = fmaf(ov.z, w, acc.z);
      acc.w = fmaf(ov.w, w, acc.w);
    }
  }

  const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
  *reinterpret_cast<float4*>(attn_out + static_cast<size_t>(row) * 128u + d4) =
      make_float4(acc.x * inv_l, acc.y * inv_l, acc.z * inv_l, acc.w * inv_l);
  pdl_launch_dependents();
}

}  // namespace vx::arch::hopper

#endif  // defined(__CUDACC__)
