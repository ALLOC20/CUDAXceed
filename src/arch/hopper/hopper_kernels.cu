// SPDX-License-Identifier: MIT
// src/arch/hopper/hopper_kernels.cu
// Dedicated Hopper (sm_90a) translation unit for:
//   - FITQ 2.0 Prefill WGMMA INT8 (`m64n64k32.s32.s8.s8`) & Decode HBM3 (3.35 TB/s) + PDL
//   - Warp-Specialized FP8 E4M3 WGMMA GEMM (`m64n64k32.f32.e4m3.e4m3`) + TMA 2D + 50 MiB L2 + PDL
//   - Warp-Specialized FlashAttention-3 (`D=128`) & MLA (`D_qk=192, D_v=128`) + 228 KiB SMEM + TMA + PDL
//   - MoE Grouped FP8 WGMMA (+ fused SwiGLU) + TMA Expert Slabs + 50 MiB L2 + PDL
//   - Comprehensive `run_hopper_sm90_kcheck(int device)` synthetic parity suite
//
// Compiled ONLY for `CX_HOPPER_CUDA_ARCHS` (`90a-real`) so non-Hopper builds pay zero compile cost.

#include "arch/hopper/hopper_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "arch/hopper/hopper_fitq2_sm90.cuh"
#include "arch/hopper/hopper_fp8_sm90.cuh"
#include "arch/hopper/hopper_pdl.cuh"
#include "arch/hopper/hopper_policy.h"
#include "arch/hopper/hopper_tma.cuh"
#include "arch/hopper/hopper_wgmma.cuh"
#include "fitq/fitq2_codec.h"
#include "gpu/device_ctx.cuh"

namespace vx::arch::hopper {

namespace {

// Per-device dynamic SMEM opt-in helper (CUDA-Graph-safe, heterogeneous multi-GPU safe).
template <typename KernelFn>
bool configure_dynamic_smem_once(vx::gpu::PerDeviceOnce& guard, int dev, cudaStream_t s,
                                 KernelFn kernel, size_t smem_bytes) {
  if (smem_bytes <= 49152u) return true;
  if (!guard.needs_init(dev, s)) return guard.is_done(dev);
  const cudaError_t err = cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
  if (err == cudaSuccess) {
    guard.mark_done(dev);
    return true;
  }
  (void)cudaGetLastError();
  return false;
}

// Synthetic PDL producer/consumer test kernels used by `run_hopper_sm90_kcheck`.
__global__ void __launch_bounds__(128, 4) k_hopper_pdl_producer_kcheck(
    const float* __restrict__ in_buf,
    float* CX_PDL_RESTRICT mid_buf,
    int n) {
  const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx < n) {
    mid_buf[idx] = in_buf[idx] * 2.5f + 1.25f;
  }
  pdl_launch_dependents();
}

__global__ void __launch_bounds__(128, 4) k_hopper_pdl_consumer_kcheck(
    const float* CX_PDL_RESTRICT mid_buf,
    float* CX_PDL_RESTRICT out_buf,
    int n) {
  const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  pdl_wait();
  if (idx < n) {
    out_buf[idx] = mid_buf[idx] * 0.5f - 0.125f;
  }
  pdl_launch_dependents();
}

// Synthetic TMA 2D round-trip kernel verifying dynamic `cuTensorMapEncodeTiled` + `cp.async.bulk.tensor.2d`
// + 128B swizzle bijection on real sm_90a silicon.
__global__ void __launch_bounds__(128, 2) k_hopper_tma_sw128_roundtrip_kcheck(
    const __grid_constant__ HopperTensorMap tmap_src,
    uint8_t* __restrict__ dst_linear,
    int rows,
    int cols) {
#if VX_ARCH_HAS_HOPPER_TMA
  struct alignas(1024) Smem {
    alignas(1024) uint8_t tile[64 * 128];
    alignas(8) uint64_t mbar;
  };
  __shared__ Smem sm;
  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) mbarrier_init(&sm.mbar, 1u);
  fence_proxy_async_shared_cta();
  __syncthreads();

  const int r0 = static_cast<int>(blockIdx.y) * 64;
  const int c0 = static_cast<int>(blockIdx.x) * 128;
  if (tid == 0) {
    mbarrier_arrive_expect_tx(&sm.mbar, 64u * 128u);
    tma_load_2d(sm.tile, &tmap_src, c0, r0, &sm.mbar);
  }
  mbarrier_wait_parity(&sm.mbar, 0u);
  __syncthreads();

  // Un-swizzle via `gmma_sw128_2d_byte_offset` and write linear verification output.
  for (int idx = tid; idx < 64 * 8; idx += 128) {
    const int r = idx >> 3;
    const int c16 = idx & 7;
    if (r0 + r < rows && c0 + (c16 << 4) + 16 <= cols) {
      const uint4 v = *reinterpret_cast<const uint4*>(
          sm.tile + gmma_sw128_2d_byte_offset(static_cast<uint32_t>(r), static_cast<uint32_t>(c16 << 4)));
      *reinterpret_cast<uint4*>(dst_linear + static_cast<int64_t>(r0 + r) * cols + c0 + (c16 << 4)) = v;
    }
  }
#else
  (void)tmap_src; (void)dst_linear; (void)rows; (void)cols;
#endif
}

// Host IEEE FP8 E4M3FN encoder/decoder for synthetic kcheck golden reference verification.
uint8_t host_f32_to_e4m3(float v) {
  if (!std::isfinite(v)) return 0u;
  const uint8_t sign = (v < 0.0f) ? 0x80u : 0u;
  float a = std::fabs(v);
  if (a >= 448.0f) return sign | 0x7Eu;
  if (a < 0.0009765625f) return sign;
  uint32_t bits = 0u;
  std::memcpy(&bits, &a, sizeof(bits));
  const int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
  if (exp < -6) {
    const int mant = std::clamp(static_cast<int>(std::lrintf(a * 512.0f)), 0, 7);
    return sign | static_cast<uint8_t>(mant);
  }
  const int e4 = exp + 7;
  const uint32_t mant23 = bits & 0x7FFFFFu;
  const uint32_t r = mant23 + 0x7FFFFu + ((mant23 >> 20) & 1u);
  int e_out = e4;
  int mant = static_cast<int>((r >> 20) & 7u);
  if (r & 0x800000u) {
    mant = 0;
    ++e_out;
  }
  if (e_out > 15 || (e_out == 15 && mant >= 7)) return sign | 0x7Eu;
  return sign | static_cast<uint8_t>((e_out << 3) | mant);
}

float host_e4m3_to_f32(uint8_t b) {
  const float s = (b & 0x80u) ? -1.0f : 1.0f;
  const int e = (b >> 3) & 0xFu;
  const int m = b & 0x7u;
  if (e == 15 && m == 7) return 0.0f;
  if (e == 0) return s * (static_cast<float>(m) / 512.0f);
  return s * std::ldexp(1.0f + static_cast<float>(m) * 0.125f, e - 7);
}

double eval_rel_l2(const std::vector<double>& ref, const std::vector<float>& got) {
  if (ref.size() != got.size() || ref.empty()) return 1.0;
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    if (!std::isfinite(got[i])) return 1.0;
    const double d = static_cast<double>(got[i]) - ref[i];
    num += d * d;
    den += ref[i] * ref[i];
  }
  return std::sqrt(num / std::max(den, 1e-30));
}

template <uint8_t CODE_U8>
bool dispatch_fitq2_prefill_code(
    const HopperTensorMap& tmap_x,
    const uint32_t* streams,
    const float* s_row,
    float unit,
    const int8_t* x_i8,
    const float* x_scale,
    const int32_t* x_sum,
    const float* x_wsum,
    float* y_out,
    int R,
    int N,
    int K,
    int ld_y,
    bool use_tma,
    bool add_to_y,
    bool use_pdl,
    cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned>((N + 63) >> 6), static_cast<unsigned>((R + 63) >> 6));
  const dim3 block(128u);
  const cudaError_t err = launch_kernel_pdl(
      k_hopper_fitq2_wgmma_s8_sm90<CODE_U8>, grid, block, 0u, stream, use_pdl,
      tmap_x, streams, s_row, unit, x_i8, x_scale, x_sum, x_wsum, y_out,
      R, N, K, ld_y, use_tma, add_to_y);
  return err == cudaSuccess;
}

template <uint8_t CODE_U8>
bool dispatch_fitq2_decode_code(
    const uint32_t* streams,
    const float* s_row,
    float unit,
    const int8_t* x_i8,
    const float* x_scale,
    const int32_t* x_sum,
    const float* x_wsum,
    float* y_out,
    int R,
    int N,
    int K,
    int ld_y,
    bool add_to_y,
    bool use_pdl,
    cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned>((N + 63) >> 6), static_cast<unsigned>(R));
  const dim3 block(128u);
  const cudaError_t err = launch_kernel_pdl(
      k_hopper_fitq2_decode_hbm3_pdl_sm90<CODE_U8>, grid, block, 0u, stream, use_pdl,
      streams, s_row, unit, x_i8, x_scale, x_sum, x_wsum, y_out,
      R, N, K, ld_y, add_to_y);
  return err == cudaSuccess;
}

}  // namespace

bool hopper_launch_fitq2_prefill_wgmma(
    uint8_t code_v2,
    const uint32_t* streams,
    const float* s_row,
    float unit,
    const int8_t* x_i8,
    const float* x_scale,
    const int32_t* x_sum,
    const float* x_wsum,
    float* y_out,
    int R,
    int N,
    int K,
    int ld_y,
    bool add_to_y,
    cudaStream_t stream) {
  if (R <= 0 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 127) != 0) return false;
  const int dev = vx::gpu::current_device_ordinal();
  const auto tel = query_hopper_telemetry(dev);
  const auto& env = cached_hopper_env_config();
  if (!tel.is_hopper_exact()) return false;
  if (!hopper_feature_enabled(env.enable_hopper_pack, env.enable_wgmma, true)) return false;

  const bool use_pdl = hopper_feature_enabled(env.enable_hopper_pack, env.enable_pdl, true);
  HopperTensorMap tmap_x{};
  bool use_tma = false;
  if (hopper_feature_enabled(env.enable_hopper_pack, env.enable_tma, true)) {
    use_tma = tma_encode_tiled_2d(
        tmap_x, x_i8, HopperTmaDataType::Uint8,
        static_cast<uint64_t>(K), static_cast<uint64_t>(R), static_cast<uint64_t>(K),
        128u, 64u, GmmaSwizzleMode::Swizzle128B);
  }

  switch (static_cast<vx::fitq2::Fitq2Code>(code_v2)) {
#define VX_HOP_FQ2_PF(C)                                                                       \
  case vx::fitq2::Fitq2Code::C:                                                                \
    return dispatch_fitq2_prefill_code<static_cast<uint8_t>(vx::fitq2::Fitq2Code::C)>(         \
        tmap_x, streams, s_row, unit, x_i8, x_scale, x_sum, x_wsum, y_out,                     \
        R, N, K, ld_y, use_tma, add_to_y, use_pdl, stream);
    VX_HOP_FQ2_PF(FQ0P5)
    VX_HOP_FQ2_PF(FQ0P75)
    VX_HOP_FQ2_PF(FQ1)
    VX_HOP_FQ2_PF(FQ1P25)
    VX_HOP_FQ2_PF(FQ1P5)
    VX_HOP_FQ2_PF(FQ1P75)
    VX_HOP_FQ2_PF(FQ2)
    VX_HOP_FQ2_PF(FQ2P5)
    VX_HOP_FQ2_PF(FQ3)
    VX_HOP_FQ2_PF(FQ3P5)
    VX_HOP_FQ2_PF(FQ4)
    VX_HOP_FQ2_PF(FQ4P5)
    VX_HOP_FQ2_PF(FQ5)
    VX_HOP_FQ2_PF(FQ5P5)
    VX_HOP_FQ2_PF(FQ6)
#undef VX_HOP_FQ2_PF
    default: return false;
  }
}

bool hopper_launch_fitq2_decode_hbm3(
    uint8_t code_v2,
    const uint32_t* streams,
    const float* s_row,
    float unit,
    const int8_t* x_i8,
    const float* x_scale,
    const int32_t* x_sum,
    const float* x_wsum,
    float* y_out,
    int R,
    int N,
    int K,
    int ld_y,
    bool add_to_y,
    cudaStream_t stream) {
  if (R <= 0 || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 127) != 0) return false;
  const int dev = vx::gpu::current_device_ordinal();
  const auto tel = query_hopper_telemetry(dev);
  const auto& env = cached_hopper_env_config();
  if (!tel.is_hopper_exact()) return false;
  if (env.enable_hopper_pack == HopperTriState::Off) return false;

  const bool use_pdl = hopper_feature_enabled(env.enable_hopper_pack, env.enable_pdl, true);
  switch (static_cast<vx::fitq2::Fitq2Code>(code_v2)) {
#define VX_HOP_FQ2_DEC(C)                                                                      \
  case vx::fitq2::Fitq2Code::C:                                                                \
    return dispatch_fitq2_decode_code<static_cast<uint8_t>(vx::fitq2::Fitq2Code::C)>(          \
        streams, s_row, unit, x_i8, x_scale, x_sum, x_wsum, y_out,                             \
        R, N, K, ld_y, add_to_y, use_pdl, stream);
    VX_HOP_FQ2_DEC(FQ0P5)
    VX_HOP_FQ2_DEC(FQ0P75)
    VX_HOP_FQ2_DEC(FQ1)
    VX_HOP_FQ2_DEC(FQ1P25)
    VX_HOP_FQ2_DEC(FQ1P5)
    VX_HOP_FQ2_DEC(FQ1P75)
    VX_HOP_FQ2_DEC(FQ2)
    VX_HOP_FQ2_DEC(FQ2P5)
    VX_HOP_FQ2_DEC(FQ3)
    VX_HOP_FQ2_DEC(FQ3P5)
    VX_HOP_FQ2_DEC(FQ4)
    VX_HOP_FQ2_DEC(FQ4P5)
    VX_HOP_FQ2_DEC(FQ5)
    VX_HOP_FQ2_DEC(FQ5P5)
    VX_HOP_FQ2_DEC(FQ6)
#undef VX_HOP_FQ2_DEC
    default: return false;
  }
}

bool hopper_launch_fp8_wgmma_gemm(
    const uint8_t* a_e4m3,
    const uint8_t* b_e4m3,
    const float* sfa_blk128,
    const float* sfb_blk128,
    float scale_ab,
    float* c_out,
    int M,
    int N,
    int K,
    int ldc,
    bool use_block_scale_128,
    cudaStream_t stream) {
  if (!a_e4m3 || !b_e4m3 || !c_out || M <= 0 || N <= 0 || K <= 0 || (K & 127) != 0) return false;
  const int dev = vx::gpu::current_device_ordinal();
  const auto tel = query_hopper_telemetry(dev);
  const auto& env = cached_hopper_env_config();
  if (!tel.is_hopper_exact()) return false;
  if (!hopper_feature_enabled(env.enable_hopper_pack, env.enable_wgmma, true)) return false;

  HopperTensorMap tmap_a{};
  HopperTensorMap tmap_b{};
  if (!tma_encode_tiled_2d(tmap_a, a_e4m3, HopperTmaDataType::Uint8,
                           static_cast<uint64_t>(K), static_cast<uint64_t>(M), static_cast<uint64_t>(K),
                           128u, 64u, GmmaSwizzleMode::Swizzle128B)) {
    return false;
  }
  if (!tma_encode_tiled_2d(tmap_b, b_e4m3, HopperTmaDataType::Uint8,
                           static_cast<uint64_t>(K), static_cast<uint64_t>(N), static_cast<uint64_t>(K),
                           128u, 64u, GmmaSwizzleMode::Swizzle128B)) {
    return false;
  }

  const bool use_pdl = hopper_feature_enabled(env.enable_hopper_pack, env.enable_pdl, true);
  HopperL2PersistGuard l2_guard(
      stream, tel, env, HopperWorkloadKind::Prefill,
      const_cast<uint8_t*>(a_e4m3), static_cast<size_t>(M) * static_cast<size_t>(K));

  const dim3 grid(static_cast<unsigned>((N + 63) >> 6), static_cast<unsigned>((M + 63) >> 6));
  const dim3 block(256u);

  if (use_block_scale_128) {
    static vx::gpu::PerDeviceOnce s_fp8_bs_smem;
    constexpr size_t kSmem = 65536u + 16384u + 1024u;  // 81 KiB
    if (!configure_dynamic_smem_once(s_fp8_bs_smem, dev, stream, k_hopper_fp8_wgmma_gemm_sm90<true>, kSmem)) {
      return false;
    }
    return launch_kernel_pdl(
               k_hopper_fp8_wgmma_gemm_sm90<true>, grid, block, kSmem, stream, use_pdl,
               tmap_a, tmap_b, sfa_blk128, sfb_blk128, scale_ab, c_out, M, N, K, ldc) == cudaSuccess;
  } else {
    static vx::gpu::PerDeviceOnce s_fp8_ts_smem;
    constexpr size_t kSmem = 65536u + 1024u;  // 65 KiB
    if (!configure_dynamic_smem_once(s_fp8_ts_smem, dev, stream, k_hopper_fp8_wgmma_gemm_sm90<false>, kSmem)) {
      return false;
    }
    return launch_kernel_pdl(
               k_hopper_fp8_wgmma_gemm_sm90<false>, grid, block, kSmem, stream, use_pdl,
               tmap_a, tmap_b, nullptr, nullptr, scale_ab, c_out, M, N, K, ldc) == cudaSuccess;
  }
}

bool hopper_launch_fa3_mla_wgmma(
    const void* q_f16,
    const void* k_f16,
    const void* v_f16,
    float* o_out_f32,
    int seq_q,
    int seq_kv,
    int n_heads_q,
    int n_heads_kv,
    int d_qk,
    int d_v,
    int q_pos_offset,
    float softmax_scale,
    bool causal,
    cudaStream_t stream) {
  if (!q_f16 || !k_f16 || !v_f16 || !o_out_f32 || seq_q <= 0 || seq_kv <= 0 || n_heads_q <= 0 || n_heads_kv <= 0) {
    return false;
  }
  const bool is_fa3_128 = (d_qk == 128 && d_v == 128);
  const bool is_mla_192 = (d_qk == 192 && d_v == 128);
  if (!is_fa3_128 && !is_mla_192) return false;

  const int dev = vx::gpu::current_device_ordinal();
  const auto tel = query_hopper_telemetry(dev);
  const auto& env = cached_hopper_env_config();
  if (!tel.is_hopper_exact()) return false;
  if (!hopper_feature_enabled(env.enable_hopper_pack, env.enable_fa3_mla, true)) return false;

  HopperTensorMap tmap_q{}, tmap_k{}, tmap_v{};
  const uint64_t q_rows = static_cast<uint64_t>(n_heads_q) * static_cast<uint64_t>(seq_q);
  const uint64_t kv_rows = static_cast<uint64_t>(n_heads_kv) * static_cast<uint64_t>(seq_kv);
  if (!tma_encode_tiled_2d(tmap_q, q_f16, HopperTmaDataType::Float16,
                           static_cast<uint64_t>(d_qk), q_rows, static_cast<uint64_t>(d_qk) * 2u,
                           64u, 64u, GmmaSwizzleMode::Swizzle128B)) {
    return false;
  }
  if (!tma_encode_tiled_2d(tmap_k, k_f16, HopperTmaDataType::Float16,
                           static_cast<uint64_t>(d_qk), kv_rows, static_cast<uint64_t>(d_qk) * 2u,
                           64u, 64u, GmmaSwizzleMode::Swizzle128B)) {
    return false;
  }
  if (!tma_encode_tiled_2d(tmap_v, v_f16, HopperTmaDataType::Float16,
                           static_cast<uint64_t>(d_v), kv_rows, static_cast<uint64_t>(d_v) * 2u,
                           64u, 64u, GmmaSwizzleMode::Swizzle128B)) {
    return false;
  }

  const bool use_pdl = hopper_feature_enabled(env.enable_hopper_pack, env.enable_pdl, true);
  const dim3 grid(static_cast<unsigned>((seq_q + 63) >> 6), static_cast<unsigned>(n_heads_q));
  const dim3 block(256u);

  if (is_fa3_128) {
    static vx::gpu::PerDeviceOnce s_fa3_smem;
    // Q(16 KiB) + 3*K(48 KiB) + 3*V(48 KiB) + O(32 KiB) + mbar(1 KiB) = 145 KiB <= 227 KiB SMEM!
    constexpr size_t kSmem = 16384u + 3u * 16384u + 3u * 16384u + 32768u + 1024u;
    if (!configure_dynamic_smem_once(s_fa3_smem, dev, stream, k_hopper_fa3_mla_wgmma_sm90<128, 128, 3>, kSmem)) {
      return false;
    }
    return launch_kernel_pdl(
               k_hopper_fa3_mla_wgmma_sm90<128, 128, 3>, grid, block, kSmem, stream, use_pdl,
               tmap_q, tmap_k, tmap_v, o_out_f32, seq_q, seq_kv, n_heads_q, n_heads_kv,
               q_pos_offset, softmax_scale, causal) == cudaSuccess;
  } else {
    static vx::gpu::PerDeviceOnce s_mla_smem;
    // Q(24 KiB) + 3*K(72 KiB) + 3*V(48 KiB) + O(32 KiB) + mbar(1 KiB) = 177 KiB <= 227 KiB SMEM!
    constexpr size_t kSmem = 24576u + 3u * 24576u + 3u * 16384u + 32768u + 1024u;
    if (!configure_dynamic_smem_once(s_mla_smem, dev, stream, k_hopper_fa3_mla_wgmma_sm90<192, 128, 3>, kSmem)) {
      return false;
    }
    return launch_kernel_pdl(
               k_hopper_fa3_mla_wgmma_sm90<192, 128, 3>, grid, block, kSmem, stream, use_pdl,
               tmap_q, tmap_k, tmap_v, o_out_f32, seq_q, seq_kv, n_heads_q, n_heads_kv,
               q_pos_offset, softmax_scale, causal) == cudaSuccess;
  }
}

bool hopper_launch_moe_grouped_fp8(
    const uint8_t* x_e4m3,
    int total_tokens,
    const uint8_t* w_gate_slab_e4m3,
    const uint8_t* w_up_slab_e4m3,
    int n_experts,
    const HopperMoeGroupTileDesc* d_tiles,
    int n_tiles,
    const float* expert_scale_gate,
    const float* expert_scale_up,
    float* y_out,
    int N,
    int K,
    int ldy,
    bool fuse_swiglu,
    cudaStream_t stream) {
  if (!x_e4m3 || !w_gate_slab_e4m3 || !d_tiles || !y_out ||
      total_tokens <= 0 || n_experts <= 0 || n_tiles <= 0 || N <= 0 || K <= 0 || (K & 127) != 0) {
    return false;
  }
  if (fuse_swiglu && !w_up_slab_e4m3) return false;

  const int dev = vx::gpu::current_device_ordinal();
  const auto tel = query_hopper_telemetry(dev);
  const auto& env = cached_hopper_env_config();
  if (!tel.is_hopper_exact()) return false;
  if (!hopper_feature_enabled(env.enable_hopper_pack, env.enable_moe_grouped, true)) return false;

  HopperTensorMap tmap_x{}, tmap_wg{}, tmap_wu{};
  if (!tma_encode_tiled_2d(tmap_x, x_e4m3, HopperTmaDataType::Uint8,
                           static_cast<uint64_t>(K), static_cast<uint64_t>(total_tokens),
                           static_cast<uint64_t>(K), 128u, 64u, GmmaSwizzleMode::Swizzle128B)) {
    return false;
  }
  const uint64_t slab_rows = static_cast<uint64_t>(n_experts) * static_cast<uint64_t>(N);
  if (!tma_encode_tiled_2d(tmap_wg, w_gate_slab_e4m3, HopperTmaDataType::Uint8,
                           static_cast<uint64_t>(K), slab_rows,
                           static_cast<uint64_t>(K), 128u, 64u, GmmaSwizzleMode::Swizzle128B)) {
    return false;
  }
  if (fuse_swiglu) {
    if (!tma_encode_tiled_2d(tmap_wu, w_up_slab_e4m3, HopperTmaDataType::Uint8,
                             static_cast<uint64_t>(K), slab_rows,
                             static_cast<uint64_t>(K), 128u, 64u, GmmaSwizzleMode::Swizzle128B)) {
      return false;
    }
  } else {
    tmap_wu = tmap_wg;
  }

  const bool use_pdl = hopper_feature_enabled(env.enable_hopper_pack, env.enable_pdl, true);
  HopperL2PersistGuard l2_guard(
      stream, tel, env, HopperWorkloadKind::MoeGrouped,
      const_cast<uint8_t*>(x_e4m3), static_cast<size_t>(total_tokens) * static_cast<size_t>(K));

  const auto* k_tiles = reinterpret_cast<const HopperMoeGroupTile*>(d_tiles);
  const dim3 grid(static_cast<unsigned>(n_tiles));
  const dim3 block(256u);

  if (fuse_swiglu) {
    static vx::gpu::PerDeviceOnce s_moe_glu_smem;
    constexpr size_t kSmem = 3u * (3u * 8192u) + 1024u;  // 73 KiB
    if (!configure_dynamic_smem_once(s_moe_glu_smem, dev, stream, k_hopper_moe_grouped_fp8_wgmma_sm90<true>, kSmem)) {
      return false;
    }
    return launch_kernel_pdl(
               k_hopper_moe_grouped_fp8_wgmma_sm90<true>, grid, block, kSmem, stream, use_pdl,
               tmap_x, tmap_wg, tmap_wu, k_tiles, n_tiles, expert_scale_gate, expert_scale_up,
               y_out, N, K, ldy) == cudaSuccess;
  } else {
    static vx::gpu::PerDeviceOnce s_moe_lin_smem;
    constexpr size_t kSmem = 3u * (2u * 8192u) + 2048u;  // 50 KiB
    if (!configure_dynamic_smem_once(s_moe_lin_smem, dev, stream, k_hopper_moe_grouped_fp8_wgmma_sm90<false>, kSmem)) {
      return false;
    }
    return launch_kernel_pdl(
               k_hopper_moe_grouped_fp8_wgmma_sm90<false>, grid, block, kSmem, stream, use_pdl,
               tmap_x, tmap_wg, tmap_wu, k_tiles, n_tiles, expert_scale_gate, expert_scale_up,
               y_out, N, K, ldy) == cudaSuccess;
  }
}

// =================================================================================================
// Comprehensive Hopper sm_90a Synthetic Kernel Parity Suite (`vx dense kcheck` & `vx gpu-kcheck`)
// Guarded to execute on Hopper (`cc == 90`); cleanly skips on non-Hopper GPUs (e.g. V100 sm_70).
// =================================================================================================
int run_hopper_sm90_kcheck(int device) {
  if (cudaSetDevice(device) != cudaSuccess) {
    std::fprintf(stderr, "[FAIL] hopper sm_90a kcheck: cudaSetDevice(%d) failed\n", device);
    return 1;
  }
  const auto info = vx::gpu::query_device_exec_info(device);
  if (info.cc != 90) {
    std::printf("skip hopper sm_90a native WGMMA/TMA/PDL kcheck (device %d is sm_%d%d, requires sm_90)\n",
                device, info.cc_major, info.cc_minor);
    return 0;
  }

  int failures = 0;
  std::mt19937 rng(0x90A02026u);
  std::normal_distribution<float> nd(0.0f, 0.5f);

  // ---- 1. Dynamic Zero-libcuda TMA 2D + 128B Swizzle Round-Trip ----
  {
    const int rows = 128, cols = 256;
    std::vector<uint8_t> h_src(static_cast<size_t>(rows) * cols);
    for (size_t i = 0; i < h_src.size(); ++i) h_src[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
    uint8_t *d_src = nullptr, *d_dst = nullptr;
    (void)cudaMalloc(&d_src, h_src.size());
    (void)cudaMalloc(&d_dst, h_src.size());
    (void)cudaMemcpy(d_src, h_src.data(), h_src.size(), cudaMemcpyHostToDevice);
    (void)cudaMemset(d_dst, 0, h_src.size());

    HopperTensorMap tmap{};
    const bool enc_ok = tma_encode_tiled_2d(
        tmap, d_src, HopperTmaDataType::Uint8,
        static_cast<uint64_t>(cols), static_cast<uint64_t>(rows), static_cast<uint64_t>(cols),
        128u, 64u, GmmaSwizzleMode::Swizzle128B);
    bool rt_ok = false;
    if (enc_ok) {
      k_hopper_tma_sw128_roundtrip_kcheck<<<dim3(cols / 128, rows / 64), 128>>>(tmap, d_dst, rows, cols);
      if (cudaDeviceSynchronize() == cudaSuccess) {
        std::vector<uint8_t> h_got(h_src.size(), 0u);
        (void)cudaMemcpy(h_got.data(), d_dst, h_got.size(), cudaMemcpyDeviceToHost);
        rt_ok = (h_got == h_src);
      }
    }
    (void)cudaFree(d_src);
    (void)cudaFree(d_dst);
    if (!rt_ok) ++failures;
    std::printf(" [%s] Hopper sm_90a Dynamic TMA 2D (cuTensorMapEncodeTiled + 128B Swizzle Round-Trip)\n",
                rt_ok ? "PASS" : "FAIL");
  }

  // ---- 2. Programmatic Dependent Launch (PDL) Producer -> Consumer Overlap Parity ----
  {
    const int n = 4096;
    std::vector<float> h_in(n), h_got(n, 0.0f);
    for (int i = 0; i < n; ++i) h_in[i] = nd(rng);
    float *d_in = nullptr, *d_mid = nullptr, *d_out = nullptr;
    (void)cudaMalloc(&d_in, n * sizeof(float));
    (void)cudaMalloc(&d_mid, n * sizeof(float));
    (void)cudaMalloc(&d_out, n * sizeof(float));
    (void)cudaMemcpy(d_in, h_in.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    (void)cudaMemset(d_mid, 0, n * sizeof(float));
    (void)cudaMemset(d_out, 0, n * sizeof(float));

    const dim3 grid((n + 127) / 128);
    const cudaError_t e0 = launch_kernel_pdl(
        k_hopper_pdl_producer_kcheck, grid, dim3(128), 0, nullptr, true, d_in, d_mid, n);
    const cudaError_t e1 = launch_kernel_pdl(
        k_hopper_pdl_consumer_kcheck, grid, dim3(128), 0, nullptr, true, d_mid, d_out, n);
    const cudaError_t es = cudaDeviceSynchronize();
    bool ok_pdl = (e0 == cudaSuccess && e1 == cudaSuccess && es == cudaSuccess);
    if (ok_pdl) {
      (void)cudaMemcpy(h_got.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost);
      for (int i = 0; i < n; ++i) {
        const float exp_v = (h_in[i] * 2.5f + 1.25f) * 0.5f - 0.125f;
        if (std::fabs(h_got[i] - exp_v) > 1e-5f) {
          ok_pdl = false;
          break;
        }
      }
    }
    (void)cudaFree(d_in); (void)cudaFree(d_mid); (void)cudaFree(d_out);
    if (!ok_pdl) ++failures;
    std::printf(" [%s] Hopper sm_90a PDL (griddepcontrol producer -> consumer exact parity)\n",
                ok_pdl ? "PASS" : "FAIL");
  }

  // ---- 3. Warp-Specialized FP8 E4M3 WGMMA GEMM (Tensor-Scaled & Block-128 Scaled) ----
  {
    const int M = 128, N = 128, K = 256, n_blks = K / 128;
    std::vector<uint8_t> h_a(static_cast<size_t>(M) * K), h_b(static_cast<size_t>(N) * K);
    std::vector<float> h_sfa(static_cast<size_t>(M) * n_blks), h_sfb(static_cast<size_t>(N) * n_blks);
    for (auto& v : h_a) v = host_f32_to_e4m3(nd(rng) * 3.0f);
    for (auto& v : h_b) v = host_f32_to_e4m3(nd(rng) * 3.0f);
    for (auto& v : h_sfa) v = 0.25f + std::fabs(nd(rng));
    for (auto& v : h_sfb) v = 0.25f + std::fabs(nd(rng));

    std::vector<double> ref_ts(static_cast<size_t>(M) * N, 0.0);
    std::vector<double> ref_bs(static_cast<size_t>(M) * N, 0.0);
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        double acc_t = 0.0, acc_b = 0.0;
        for (int b = 0; b < n_blks; ++b) {
          double sub = 0.0;
          for (int k = b * 128; k < (b + 1) * 128; ++k) {
            sub += static_cast<double>(host_e4m3_to_f32(h_a[static_cast<size_t>(m) * K + k])) *
                   static_cast<double>(host_e4m3_to_f32(h_b[static_cast<size_t>(n) * K + k]));
          }
          acc_t += sub;
          acc_b += sub * static_cast<double>(h_sfa[static_cast<size_t>(m) * n_blks + b]) *
                         static_cast<double>(h_sfb[static_cast<size_t>(n) * n_blks + b]);
        }
        ref_ts[static_cast<size_t>(m) * N + n] = acc_t * 0.75;
        ref_bs[static_cast<size_t>(m) * N + n] = acc_b;
      }
    }

    uint8_t *d_a = nullptr, *d_b = nullptr;
    float *d_sfa = nullptr, *d_sfb = nullptr, *d_c = nullptr;
    (void)cudaMalloc(&d_a, h_a.size());
    (void)cudaMalloc(&d_b, h_b.size());
    (void)cudaMalloc(&d_sfa, h_sfa.size() * sizeof(float));
    (void)cudaMalloc(&d_sfb, h_sfb.size() * sizeof(float));
    (void)cudaMalloc(&d_c, static_cast<size_t>(M) * N * sizeof(float));
    (void)cudaMemcpy(d_a, h_a.data(), h_a.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_b, h_b.data(), h_b.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_sfa, h_sfa.data(), h_sfa.size() * sizeof(float), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_sfb, h_sfb.data(), h_sfb.size() * sizeof(float), cudaMemcpyHostToDevice);

    std::vector<float> h_got(static_cast<size_t>(M) * N, 0.0f);
    double rel_ts = 1.0, rel_bs = 1.0;
    if (hopper_launch_fp8_wgmma_gemm(d_a, d_b, nullptr, nullptr, 0.75f, d_c, M, N, K, N, false, nullptr) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      (void)cudaMemcpy(h_got.data(), d_c, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      rel_ts = eval_rel_l2(ref_ts, h_got);
    }
    if (hopper_launch_fp8_wgmma_gemm(d_a, d_b, d_sfa, d_sfb, 1.0f, d_c, M, N, K, N, true, nullptr) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      (void)cudaMemcpy(h_got.data(), d_c, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      rel_bs = eval_rel_l2(ref_bs, h_got);
    }
    (void)cudaFree(d_a); (void)cudaFree(d_b); (void)cudaFree(d_sfa); (void)cudaFree(d_sfb); (void)cudaFree(d_c);
    const bool ok_fp8 = (rel_ts < 1e-4) && (rel_bs < 1e-4);
    if (!ok_fp8) ++failures;
    std::printf(" [%s] Hopper sm_90a FP8 E4M3 WGMMA GEMM (128x128x256): tensor relL2=%.2e | blk128 relL2=%.2e\n",
                ok_fp8 ? "PASS" : "FAIL", rel_ts, rel_bs);
  }

  // ---- 4. Warp-Specialized FlashAttention-3 (D=128) & MLA (D_qk=192, D_v=128) ----
  auto run_fa3_case = [&](const char* label, int d_qk, int d_v) {
    const int n_hq = 4, n_hkv = 2, sq = 128, skv = 128;
    const float sc = 1.0f / std::sqrt(static_cast<float>(d_qk));
    std::vector<__half> h_q(static_cast<size_t>(n_hq) * sq * d_qk);
    std::vector<__half> h_k(static_cast<size_t>(n_hkv) * skv * d_qk);
    std::vector<__half> h_v(static_cast<size_t>(n_hkv) * skv * d_v);
    for (auto& x : h_q) x = __float2half_rn(nd(rng) * 0.6f);
    for (auto& x : h_k) x = __float2half_rn(nd(rng) * 0.6f);
    for (auto& x : h_v) x = __float2half_rn(nd(rng) * 0.6f);

    std::vector<double> ref_o(static_cast<size_t>(n_hq) * sq * d_v, 0.0);
    for (int hq = 0; hq < n_hq; ++hq) {
      const int hkv = hq / (n_hq / n_hkv);
      for (int q = 0; q < sq; ++q) {
        std::vector<double> scores(skv, -1e30);
        double mx = -1e30;
        for (int k = 0; k <= q; ++k) {
          double dot = 0.0;
          for (int d = 0; d < d_qk; ++d) {
            dot += static_cast<double>(__half2float(h_q[(static_cast<size_t>(hq) * sq + q) * d_qk + d])) *
                   static_cast<double>(__half2float(h_k[(static_cast<size_t>(hkv) * skv + k) * d_qk + d]));
          }
          scores[k] = dot * sc;
          mx = std::max(mx, scores[k]);
        }
        double lsum = 0.0;
        for (int k = 0; k <= q; ++k) {
          scores[k] = std::exp(scores[k] - mx);
          lsum += scores[k];
        }
        for (int d = 0; d < d_v; ++d) {
          double acc = 0.0;
          for (int k = 0; k <= q; ++k) {
            acc += (scores[k] / lsum) *
                   static_cast<double>(__half2float(h_v[(static_cast<size_t>(hkv) * skv + k) * d_v + d]));
          }
          ref_o[(static_cast<size_t>(hq) * sq + q) * d_v + d] = acc;
        }
      }
    }

    __half *dev_q = nullptr, *dev_k = nullptr, *dev_v = nullptr;
    float* dev_o = nullptr;
    (void)cudaMalloc(&dev_q, h_q.size() * sizeof(__half));
    (void)cudaMalloc(&dev_k, h_k.size() * sizeof(__half));
    (void)cudaMalloc(&dev_v, h_v.size() * sizeof(__half));
    (void)cudaMalloc(&dev_o, ref_o.size() * sizeof(float));
    (void)cudaMemcpy(dev_q, h_q.data(), h_q.size() * sizeof(__half), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dev_k, h_k.data(), h_k.size() * sizeof(__half), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(dev_v, h_v.data(), h_v.size() * sizeof(__half), cudaMemcpyHostToDevice);

    double rel = 1.0;
    if (hopper_launch_fa3_mla_wgmma(dev_q, dev_k, dev_v, dev_o, sq, skv, n_hq, n_hkv, d_qk, d_v, 0, sc, true, nullptr) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      std::vector<float> h_got(ref_o.size(), 0.0f);
      (void)cudaMemcpy(h_got.data(), dev_o, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost);
      rel = eval_rel_l2(ref_o, h_got);
    }
    (void)cudaFree(dev_q); (void)cudaFree(dev_k); (void)cudaFree(dev_v); (void)cudaFree(dev_o);
    const bool ok = (rel < 2e-3);
    if (!ok) ++failures;
    std::printf(" [%s] Hopper sm_90a %s (D_qk=%d D_v=%d causal, 228KiB SMEM TMA+WGMMA): relL2=%.2e\n",
                ok ? "PASS" : "FAIL", label, d_qk, d_v, rel);
  };
  run_fa3_case("FlashAttention-3", 128, 128);
  run_fa3_case("MLA Attention", 192, 128);

  // ---- 5. FITQ 2.0 WGMMA INT8 Prefill (M=64) & HBM3 PDL Decode (M=1) Parity ----
  {
    const int R_pf = 64, N = 64, K = 256, n_blks = K / 128;
    const vx::fitq2::Fitq2Code test_codes[] = {
        vx::fitq2::Fitq2Code::FQ1,
        vx::fitq2::Fitq2Code::FQ2,
        vx::fitq2::Fitq2Code::FQ3,
        vx::fitq2::Fitq2Code::FQ4,
        vx::fitq2::Fitq2Code::FQ5,
        vx::fitq2::Fitq2Code::FQ6,
    };
    std::vector<int8_t> h_xi8(static_cast<size_t>(R_pf) * K);
    std::vector<float> h_xsc(static_cast<size_t>(R_pf) * n_blks);
    std::vector<int32_t> h_xsum(static_cast<size_t>(R_pf) * n_blks, 0);
    std::vector<float> h_xwsum(R_pf, 0.0f);
    for (int r = 0; r < R_pf; ++r) {
      double ws = 0.0;
      for (int b = 0; b < n_blks; ++b) {
        h_xsc[static_cast<size_t>(r) * n_blks + b] = 0.01f + 0.02f * std::fabs(nd(rng));
        int32_t s = 0;
        for (int k = 0; k < 128; ++k) {
          const int8_t q = static_cast<int8_t>(static_cast<int>(rng() % 201u) - 100);
          h_xi8[static_cast<size_t>(r) * K + b * 128 + k] = q;
          s += q;
        }
        h_xsum[static_cast<size_t>(r) * n_blks + b] = s;
        ws += static_cast<double>(h_xsc[static_cast<size_t>(r) * n_blks + b]) * static_cast<double>(s);
      }
      h_xwsum[r] = static_cast<float>(ws);
    }
    std::vector<float> h_srow(N);
    for (float& s : h_srow) s = 0.05f + 0.1f * std::fabs(nd(rng));

    int8_t* d_xi8 = nullptr;
    float *d_xsc = nullptr, *d_xwsum = nullptr, *d_srow = nullptr, *d_ypf = nullptr, *d_ydec = nullptr;
    int32_t* d_xsum = nullptr;
    (void)cudaMalloc(&d_xi8, h_xi8.size());
    (void)cudaMalloc(&d_xsc, h_xsc.size() * sizeof(float));
    (void)cudaMalloc(&d_xsum, h_xsum.size() * sizeof(int32_t));
    (void)cudaMalloc(&d_xwsum, h_xwsum.size() * sizeof(float));
    (void)cudaMalloc(&d_srow, h_srow.size() * sizeof(float));
    (void)cudaMalloc(&d_ypf, static_cast<size_t>(R_pf) * N * sizeof(float));
    (void)cudaMalloc(&d_ydec, static_cast<size_t>(N) * sizeof(float));
    (void)cudaMemcpy(d_xi8, h_xi8.data(), h_xi8.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_xsc, h_xsc.data(), h_xsc.size() * sizeof(float), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_xsum, h_xsum.data(), h_xsum.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_xwsum, h_xwsum.data(), h_xwsum.size() * sizeof(float), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_srow, h_srow.data(), h_srow.size() * sizeof(float), cudaMemcpyHostToDevice);

    bool all_fq2_ok = true;
    double max_rel_pf = 0.0, max_rel_dec = 0.0;
    for (const auto code : test_codes) {
      const auto spec = vx::fitq2::fitq2_code_spec_value(code);
      const float unit = vx::fitq2::default_unit_f32(spec);
      const int KT = K / 16, NT = N / 16;
      std::vector<uint32_t> h_streams(static_cast<size_t>(KT) * NT * spec.W);
      for (uint32_t& w : h_streams) w = rng();

      // Golden FP64 decode via canonical fitq2_codec.h
      std::vector<float> h_w(static_cast<size_t>(N) * K, 0.0f);
      uint8_t tile_q[256];
      for (int kt = 0; kt < KT; ++kt) {
        for (int nt = 0; nt < NT; ++nt) {
          vx::fitq2::decode_ring(
              h_streams.data() + (static_cast<size_t>(kt) * NT + nt) * spec.W,
              256, spec, tile_q);
          for (int lr = 0; lr < 16; ++lr) {
            for (int lc = 0; lc < 16; ++lc) {
              const int gr = nt * 16 + lr;
              const int gc = kt * 16 + lc;
              h_w[static_cast<size_t>(gr) * K + gc] =
                  vx::fitq2::dequant_q_f32(tile_q[lr * 16 + lc], spec, unit, h_srow[gr]);
            }
          }
        }
      }

      std::vector<double> ref_pf(static_cast<size_t>(R_pf) * N, 0.0);
      for (int r = 0; r < R_pf; ++r) {
        for (int n = 0; n < N; ++n) {
          double acc = 0.0;
          for (int b = 0; b < n_blks; ++b) {
            const double sc = h_xsc[static_cast<size_t>(r) * n_blks + b];
            for (int k = b * 128; k < (b + 1) * 128; ++k) {
              acc += (static_cast<double>(h_xi8[static_cast<size_t>(r) * K + k]) * sc) *
                     static_cast<double>(h_w[static_cast<size_t>(n) * K + k]);
            }
          }
          ref_pf[static_cast<size_t>(r) * N + n] = acc;
        }
      }
      std::vector<double> ref_dec(ref_pf.begin(), ref_pf.begin() + N);

      uint32_t* d_st = nullptr;
      (void)cudaMalloc(&d_st, h_streams.size() * sizeof(uint32_t));
      (void)cudaMemcpy(d_st, h_streams.data(), h_streams.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);

      double r_pf = 1.0, r_dec = 1.0;
      if (hopper_launch_fitq2_prefill_wgmma(static_cast<uint8_t>(code), d_st, d_srow, unit,
                                            d_xi8, d_xsc, d_xsum, d_xwsum, d_ypf, R_pf, N, K, N, false, nullptr) &&
          cudaDeviceSynchronize() == cudaSuccess) {
        std::vector<float> got_pf(static_cast<size_t>(R_pf) * N, 0.0f);
        (void)cudaMemcpy(got_pf.data(), d_ypf, got_pf.size() * sizeof(float), cudaMemcpyDeviceToHost);
        r_pf = eval_rel_l2(ref_pf, got_pf);
      }
      if (hopper_launch_fitq2_decode_hbm3(static_cast<uint8_t>(code), d_st, d_srow, unit,
                                          d_xi8, d_xsc, d_xsum, d_xwsum, d_ydec, 1, N, K, N, false, nullptr) &&
          cudaDeviceSynchronize() == cudaSuccess) {
        std::vector<float> got_dec(N, 0.0f);
        (void)cudaMemcpy(got_dec.data(), d_ydec, got_dec.size() * sizeof(float), cudaMemcpyDeviceToHost);
        r_dec = eval_rel_l2(ref_dec, got_dec);
      }
      (void)cudaFree(d_st);
      max_rel_pf = std::max(max_rel_pf, r_pf);
      max_rel_dec = std::max(max_rel_dec, r_dec);
      if (r_pf >= 1e-4 || r_dec >= 1e-4) all_fq2_ok = false;
    }
    (void)cudaFree(d_xi8); (void)cudaFree(d_xsc); (void)cudaFree(d_xsum);
    (void)cudaFree(d_xwsum); (void)cudaFree(d_srow); (void)cudaFree(d_ypf); (void)cudaFree(d_ydec);
    if (!all_fq2_ok) ++failures;
    std::printf(" [%s] Hopper sm_90a FITQ 2.0 (fq1..fq6) WGMMA-s8 Prefill maxRelL2=%.2e | HBM3-PDL Decode maxRelL2=%.2e\n",
                all_fq2_ok ? "PASS" : "FAIL", max_rel_pf, max_rel_dec);
  }

  // ---- 6. MoE Grouped FP8 WGMMA + Fused SwiGLU (TMA Expert Slabs + 50 MiB L2 + PDL) ----
  {
    const int E = 4, N = 128, K = 256, tok_per_e = 64, tot_tok = E * tok_per_e;
    std::vector<uint8_t> h_x(static_cast<size_t>(tot_tok) * K);
    std::vector<uint8_t> h_wg(static_cast<size_t>(E) * N * K);
    std::vector<uint8_t> h_wu(static_cast<size_t>(E) * N * K);
    std::vector<float> h_sg(E), h_su(E);
    for (auto& v : h_x) v = host_f32_to_e4m3(nd(rng) * 2.0f);
    for (auto& v : h_wg) v = host_f32_to_e4m3(nd(rng) * 1.5f);
    for (auto& v : h_wu) v = host_f32_to_e4m3(nd(rng) * 1.5f);
    for (int e = 0; e < E; ++e) {
      h_sg[e] = 0.4f + 0.1f * e;
      h_su[e] = 0.5f + 0.05f * e;
    }

    std::vector<HopperMoeGroupTileDesc> h_tiles;
    for (int e = 0; e < E; ++e) {
      for (int nt = 0; nt < N; nt += 64) {
        h_tiles.push_back({e, e * tok_per_e, tok_per_e, nt});
      }
    }
    std::vector<double> ref_y(static_cast<size_t>(tot_tok) * N, 0.0);
    for (int e = 0; e < E; ++e) {
      for (int t = 0; t < tok_per_e; ++t) {
        const int row = e * tok_per_e + t;
        for (int n = 0; n < N; ++n) {
          double dg = 0.0, du = 0.0;
          for (int k = 0; k < K; ++k) {
            const double xv = host_e4m3_to_f32(h_x[static_cast<size_t>(row) * K + k]);
            dg += xv * host_e4m3_to_f32(h_wg[(static_cast<size_t>(e) * N + n) * K + k]);
            du += xv * host_e4m3_to_f32(h_wu[(static_cast<size_t>(e) * N + n) * K + k]);
          }
          const double gv = dg * h_sg[e];
          const double uv = du * h_su[e];
          ref_y[static_cast<size_t>(row) * N + n] = (gv / (1.0 + std::exp(-gv))) * uv;
        }
      }
    }

    uint8_t *d_x = nullptr, *d_wg = nullptr, *d_wu = nullptr;
    float *d_sg = nullptr, *d_su = nullptr, *d_y = nullptr;
    HopperMoeGroupTileDesc* d_tiles = nullptr;
    (void)cudaMalloc(&d_x, h_x.size());
    (void)cudaMalloc(&d_wg, h_wg.size());
    (void)cudaMalloc(&d_wu, h_wu.size());
    (void)cudaMalloc(&d_sg, h_sg.size() * sizeof(float));
    (void)cudaMalloc(&d_su, h_su.size() * sizeof(float));
    (void)cudaMalloc(&d_y, ref_y.size() * sizeof(float));
    (void)cudaMalloc(&d_tiles, h_tiles.size() * sizeof(HopperMoeGroupTileDesc));
    (void)cudaMemcpy(d_x, h_x.data(), h_x.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_wg, h_wg.data(), h_wg.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_wu, h_wu.data(), h_wu.size(), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_sg, h_sg.data(), h_sg.size() * sizeof(float), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_su, h_su.data(), h_su.size() * sizeof(float), cudaMemcpyHostToDevice);
    (void)cudaMemcpy(d_tiles, h_tiles.data(), h_tiles.size() * sizeof(HopperMoeGroupTileDesc), cudaMemcpyHostToDevice);

    double rel_moe = 1.0;
    if (hopper_launch_moe_grouped_fp8(
            d_x, tot_tok, d_wg, d_wu, E, d_tiles, static_cast<int>(h_tiles.size()),
            d_sg, d_su, d_y, N, K, N, true, nullptr) &&
        cudaDeviceSynchronize() == cudaSuccess) {
      std::vector<float> got_y(ref_y.size(), 0.0f);
      (void)cudaMemcpy(got_y.data(), d_y, got_y.size() * sizeof(float), cudaMemcpyDeviceToHost);
      rel_moe = eval_rel_l2(ref_y, got_y);
    }
    (void)cudaFree(d_x); (void)cudaFree(d_wg); (void)cudaFree(d_wu);
    (void)cudaFree(d_sg); (void)cudaFree(d_su); (void)cudaFree(d_y); (void)cudaFree(d_tiles);
    const bool ok_moe = (rel_moe < 2e-4);
    if (!ok_moe) ++failures;
    std::printf(" [%s] Hopper sm_90a MoE Grouped FP8 WGMMA+SwiGLU (E=%d N=%d K=%d): relL2=%.2e\n",
                ok_moe ? "PASS" : "FAIL", E, N, K, rel_moe);
  }

  return failures;
}

}  // namespace vx::arch::hopper
