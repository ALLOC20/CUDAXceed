#pragma once
// SPDX-License-Identifier: MIT
// src/arch/hopper/arch_decode_hooks.cuh
// HopperXceed (sm_90a) decode hooks header.
// Inherits Ampere+ sm_80+ Q8S HC / R5 cooperative kernels while exposing native Hopper
// WGMMA / TMA / PDL dispatch declarations (`hopper_kernels.h`).

#if !defined(CX_ARCH_DECODE_HOOKS_UNIFIED)
#if defined(CX_ARCH_PACK_AMPERE)
#include "ampere/arch_decode_hooks.cuh"
#else
#include "portable/arch_decode_hooks.cuh"
#endif
#endif

#include "arch/hopper/hopper_kernels.h"
#include "arch/hopper/hopper_policy.h"
