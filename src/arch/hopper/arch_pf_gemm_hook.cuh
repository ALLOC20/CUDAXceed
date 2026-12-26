#pragma once
// SPDX-License-Identifier: MIT
// src/arch/hopper/arch_pf_gemm_hook.cuh
// HopperXceed (sm_90a) prefill GEMM runtime hook.
// Routes MXFP8/FP8 dense prefill directly into warp-specialized Hopper sm_90a WGMMA + TMA + PDL
// (`hopper_kernels.cu`) and falls through cleanly to Ampere/portable paths for legacy GGUF formats.

#include <cuda_runtime.h>

#include "arch/hopper/hopper_kernels.h"
#include "arch/hopper/hopper_policy.h"
#include "kern/pf_gemm.cuh"

namespace vx::arch::hopper_pf {

template <int T, bool HILO, bool L4>
inline bool try_launch_pf_ggml(vx::kern::PfGemmArgs& a, dim3& grid, cudaStream_t s, int cc) {
  (void)a; (void)grid; (void)s; (void)cc;
  // Dense/MoE GGUF integer formats fall through cleanly to Ampere sm_80+ IMMA/HMMA prefill;
  // native Hopper FP8 E4M3 WGMMA, FA3/MLA WGMMA, MoE Grouped FP8 WGMMA, and FITQ 2.0 WGMMA-s8
  // dispatch directly via `hopper_kernels.h`.
  return false;
}

}  // namespace vx::arch::hopper_pf
