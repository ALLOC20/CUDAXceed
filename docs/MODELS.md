# CUDAXceed — Pre-Quantized Hugging Face Model Catalog (`karwin7664`)

<p align="center">
  <strong>English</strong> &nbsp;|&nbsp; <a href="MODELS.ko.md">한국어</a> &nbsp;|&nbsp; <a href="MODELS.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="MODELS.ja.md">日本語</a>
</p>

Complete catalog of all **159** pre-quantized checkpoints hosted under [**`karwin7664`**](https://huggingface.co/karwin7664) (**159** live + **0** uploading), mapped directly to [`src/arch/execution_tier.h`](../src/arch/execution_tier.h) across [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) and all **12** specialized architecture forks.

> [!NOTE]
> **Quantization Scope (`v1.1.0`)**: Dedicated **`FITQ 2.0`** (`Container v2`, 15-code trellis, Block-128 A8, Dense/MoE/AVX2 via [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq)) is now shipped in **`v1.1.0`** alongside verified `VTQ 1.0`, `FITQ 1.0`, `FITQ-128`, `NVFP4`, `MXFP4`, `NL3`/`NL4`, `Q8_0`, and standard GGUF checkpoints.

---

## Catalog Overview by Model Family

| # | Model Family | Scope | Checkpoints | Formats |
| ---: | :--- | :--- | :--- | :--- |
| 1 | [**NemoChonk-Flash-422B**](#1-nemochonk-flash-422b) | `MoE` | **6** (`6` live) | `VTQ 1.0`, `FITQ 1.0`, `MXFP4` |
| 2 | [**Hy4.1-flash (220B)**](#2-hy41-flash-220b) | `MoE` | **8** (`8` live) | `Shared`, `VTQ 1.0` |
| 3 | [**DeepSeek-V4.1-Flash-1214**](#3-deepseek-v41-flash-1214) | `MoE` | **8** (`8` live) | `Shared`, `VTQ 1.0`, `FITQ 1.0`, `Engram` |
| 4 | [**NemoChonk-Nano-95B**](#4-nemochonk-nano-95b) | `MoE` | **18** (`18` live) | `VTQ 1.0`, `FITQ 1.0`, `MXFP4` |
| 5 | [**Qwen3.8-Flash-Next (125.7B / VX-P6)**](#5-qwen38-flash-next-1257b--vx-p6) | `MoE` | **29** (`29` live) | `VTQ`, `FITQ`, `NL3/NL4`, `Q8_0`, `GGML`, `Drafters` |
| 6 | [**Qwen4-35B-A3B**](#6-qwen4-35b-a3b) | `MoE` | **29** (`29` live) | `FITQ 2.0`, `VTQ`, `FITQ`, `Q8_0`, `DFlash2/DMTP` |
| 7 | [**Gemma-4-26B-A4B (MoE)**](#7-gemma-4-26b-a4b-moe) | `MoE` | **5** (`5` live) | `FITQ 1.0` |
| 8 | [**Universal Dense & VLM**](#8-universal-dense--vlm) | `Dense/VLM` | **56** (`56` live) | `FITQ 2.0`, `VTQ 1.0`, `FITQ 1.0`, `NVFP4`, `NVFP4+VTQ` |
| — | **Total** | `MoE + Dense` | **159** (`159` live) | `FITQ 2.0`, `VTQ 1.0`, `FITQ 1.0`, `FITQ-128`, `NVFP4`, `MXFP4`, `GGUF` |

---

## Engine Compatibility Matrix (`src/arch/execution_tier.h`)

| Repository | Target GPU Architecture | Scope | Compatible Checkpoints | Primary Checkpoints |
| :--- | :--- | :--- | :--- | ---: |
| [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) | All NVIDIA GPUs (Volta..Blackwell + Pascal) (`sm_61..sm_121a`) | `MoE + Dense` | **159** (`159` live) | `159` |
| [**VoltaXceed**](https://github.com/wjsghk7664/VoltaXceed) | Volta (V100 / Titan V) (`sm_70`) | `MoE + Dense` | **143** (`143` live) | `95` |
| [**TuringXceed**](https://github.com/wjsghk7664/TuringXceed) | Turing (Quadro RTX 6000/8000 / 2080 Ti / T4) (`sm_75`) | `MoE + Dense` | **143** (`143` live) | `56` |
| [**AmpereXceed**](https://github.com/wjsghk7664/AmpereXceed) | Ampere (A100 / CMP 170HX / RTX 30) (`sm_80/86`) | `MoE + Dense` | **143** (`143` live) | `62` |
| [**AdaXceed**](https://github.com/wjsghk7664/AdaXceed) | Ada Lovelace (RTX 40 / L40S / RTX 6000 Ada) (`sm_89`) | `MoE + Dense` | **159** (`159` live) | `26` |
| [**HopperXceed**](https://github.com/wjsghk7664/HopperXceed) | Hopper (H100 SXM5 / H100 PCIe / H100 NVL / H200 / GH200) (`sm_90a`) | `MoE + Dense` | **159** (`159` live) | `62` |
| [**BlackwellXceed**](https://github.com/wjsghk7664/BlackwellXceed) | Blackwell (B200 / B300 Ultra / RTX PRO 6000 / RTX 50 / DGX Spark) (`sm_100a/103a/120a/121a`) | `MoE + Dense` | **159** (`159` live) | `24` |
| [**VoltaXceed-Dense**](https://github.com/wjsghk7664/VoltaXceed-Dense) | Volta (V100 / Titan V) (`sm_70`) | `Dense/VLM` | **40** (`40` live) | `40` |
| [**TuringXceed-Dense**](https://github.com/wjsghk7664/TuringXceed-Dense) | Turing (Quadro RTX 6000/8000 / 2080 Ti / T4) (`sm_75`) | `Dense/VLM` | **40** (`40` live) | `8` |
| [**AmpereXceed-Dense**](https://github.com/wjsghk7664/AmpereXceed-Dense) | Ampere (A100 / CMP 170HX / RTX 30) (`sm_80/86`) | `Dense/VLM` | **40** (`40` live) | `28` |
| [**AdaXceed-Dense**](https://github.com/wjsghk7664/AdaXceed-Dense) | Ada Lovelace (RTX 40 / L40S / RTX 6000 Ada) (`sm_89`) | `Dense/VLM` | **56** (`56` live) | `10` |
| [**HopperXceed-Dense**](https://github.com/wjsghk7664/HopperXceed-Dense) | Hopper (H100 SXM5 / H100 PCIe / H100 NVL / H200 / GH200) (`sm_90a`) | `Dense/VLM` | **56** (`56` live) | `8` |
| [**BlackwellXceed-Dense**](https://github.com/wjsghk7664/BlackwellXceed-Dense) | Blackwell (B200 / B300 Ultra / RTX PRO 6000 / RTX 50 / DGX Spark) (`sm_100a/103a/120a/121a`) | `Dense/VLM` | **56** (`56` live) | `22` |

- **Companion Quantization Toolchains**: [**Morrowmake/fitq**](https://github.com/Morrowmake/fitq) (FITQ 2.0 (Container v2) 15-code trellis quantizer, verifier & reference evaluator) · [**VTQ**](https://github.com/wjsghk7664/VTQ) (Calibration-free VTQ 1.0 GGUF v3 vector/lattice quantizer) · [**fitq-Volta**](https://github.com/wjsghk7664/fitq-Volta) (FITQ 1.0 / FITQ-128 trellis quantizer & verifier) · [**fitq-engram-assembler**](https://github.com/wjsghk7664/fitq-engram-assembler) (Zero-dependency DeepSeek-V4.1 FITQ Engram table assembler)

---

<a id="1-nemochonk-flash-422b"></a>
## 1. NemoChonk-Flash-422B

Mistral 5 Latent MoE (`mistral5`, 422B pruned / ragged `ffn_exp_ff` — Standard & Uncensored across `VTQ`, `FITQ`, `MXFP4`) — **6** (`6` live).

| Hugging Face Repository (`karwin7664`) | Variant | Format | Size (GiB) | Primary & Compatible Xceed Engines |
| :--- | :--- | :--- | ---: | :--- |
| [AX-NemoChonk-Flash-422B-Pruned-FITQ](https://huggingface.co/karwin7664/AX-NemoChonk-Flash-422B-Pruned-FITQ) | Standard | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [BX-NemoChonk-Flash-422B-Pruned-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Flash-422B-Pruned-MXFP4) | Standard | `MXFP4 MoE + Q8_0 Dense (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed` · ✅ `HopperXceed`, `AdaXceed`, `AmpereXceed`, `TuringXceed`, `VoltaXceed` |
| [VX-NemoChonk-Flash-422B-VTQ-mixed-160g](https://huggingface.co/karwin7664/VX-NemoChonk-Flash-422B-VTQ-mixed-160g) | Standard | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [AX-NemoChonk-Flash-422B-Uncensored-Pruned-FITQ](https://huggingface.co/karwin7664/AX-NemoChonk-Flash-422B-Uncensored-Pruned-FITQ) | Uncensored | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [BX-NemoChonk-Flash-422B-Uncensored-Pruned-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Flash-422B-Uncensored-Pruned-MXFP4) | Uncensored | `MXFP4 MoE + Q8_0 Dense (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed` · ✅ `HopperXceed`, `AdaXceed`, `AmpereXceed`, `TuringXceed`, `VoltaXceed` |
| [VX-NemoChonk-Flash-422B-Uncensored-VTQ-mixed-160g](https://huggingface.co/karwin7664/VX-NemoChonk-Flash-422B-Uncensored-VTQ-mixed-160g) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |

---

<a id="2-hy41-flash-220b"></a>
## 2. Hy4.1-flash (220B)

Hybrid Gated-MLA + LatentMoE + 0-VRAM RAM Engram (`hy4`, 220B — Standard & Abliterated `Shared` + `VTQ`) — **8** (`8` live).

| Hugging Face Repository (`karwin7664`) | Variant | Format | Size (GiB) | Primary & Compatible Xceed Engines |
| :--- | :--- | :--- | ---: | :--- |
| [VX-Hy4.1-flash-Abliterated-Shared](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-Shared) | Shared Sidecar | `Shared Sidecars (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Hy4.1-flash-Shared](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Shared) | Shared Sidecar | `Shared Sidecars (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Hy4.1-flash-VTQ-3.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-3.1bpw) | Standard | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Hy4.1-flash-VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-4.2bpw) | Standard | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Hy4.1-flash-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-5.1bpw) | Standard | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Hy4.1-flash-Abliterated-VTQ-3.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-3.1bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Hy4.1-flash-Abliterated-VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-4.2bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Hy4.1-flash-Abliterated-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-5.1bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |

---

<a id="3-deepseek-v41-flash-1214"></a>
## 3. DeepSeek-V4.1-Flash-1214

CED MoE + Engram + DSpark (`ds41` — `Shared`, `VTQ`, `FITQ 1.0`, and `Engram-FITQ` sidecar) — **8** (`8` live).

| Hugging Face Repository (`karwin7664`) | Variant | Format | Size (GiB) | Primary & Compatible Xceed Engines |
| :--- | :--- | :--- | ---: | :--- |
| [DeepSeek-V4.1-Flash-1214-Engram-FITQ-4.0bpw](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-Engram-FITQ-4.0bpw) | Shared Sidecar | `FITQ 1.0 Engram Sidecar (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed`, `TuringXceed` |
| [VX-DeepSeek-V4.1-Flash-1214-Shared](https://huggingface.co/karwin7664/VX-DeepSeek-V4.1-Flash-1214-Shared) | Shared Sidecar | `Shared Sidecars (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed`, `TuringXceed` |
| [DeepSeek-V4.1-Flash-1214-FITQ-2.0bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.0bpw-tp4) | Standard | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed`, `TuringXceed` |
| [DeepSeek-V4.1-Flash-1214-FITQ-2.5bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.5bpw-tp4) | Standard | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed`, `TuringXceed` |
| [DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw-tp4) | Standard | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed`, `TuringXceed` |
| [DeepSeek-V4.1-Flash-1214-FITQ-3.25bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.25bpw-tp4) | Standard | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed`, `TuringXceed` |
| [DeepSeek-V4.1-Flash-1214-FITQ-3.5bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.5bpw-tp4) | Standard | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed`, `TuringXceed` |
| [VX-DeepSeek-V4.1-Flash-1214-Uncensored-VTQ-T3](https://huggingface.co/karwin7664/VX-DeepSeek-V4.1-Flash-1214-Uncensored-VTQ-T3) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed`, `TuringXceed` |

---

<a id="4-nemochonk-nano-95b"></a>
## 4. NemoChonk-Nano-95B

Mistral 5 Latent MoE (`mistral5`, 95B / 7B active — Preview & Uncensored across `VTQ`, `FITQ`, `MXFP4`) — **18** (`18` live).

| Hugging Face Repository (`karwin7664`) | Variant | Format | Size (GiB) | Primary & Compatible Xceed Engines |
| :--- | :--- | :--- | ---: | :--- |
| [NemoChonk-Nano-95B-A7B-Preview-FITQ-2.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-2.0bpw) | Standard | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [NemoChonk-Nano-95B-A7B-Preview-FITQ-2.25bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-2.25bpw) | Standard | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [NemoChonk-Nano-95B-A7B-Preview-FITQ-3.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-3.0bpw) | Standard | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [NemoChonk-Nano-95B-A7B-Preview-FITQ-3.25bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-3.25bpw) | Standard | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [NemoChonk-Nano-95B-A7B-Preview-FITQ-3.5bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-3.5bpw) | Standard | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [NemoChonk-Nano-95B-A7B-Preview-FITQ-4.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-4.0bpw) | Standard | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-NemoChonk-Nano-95B-VTQ-2.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-2.2bpw) | Standard | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-NemoChonk-Nano-95B-VTQ-3.4bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-3.4bpw) | Standard | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-NemoChonk-Nano-95B-VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-4.2bpw) | Standard | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-NemoChonk-Nano-95B-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-5.1bpw) | Standard | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [NemoChonk-Nano-95B-A7B-Uncensored-FITQ-2.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Uncensored-FITQ-2.0bpw) | Uncensored | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [NemoChonk-Nano-95B-A7B-Uncensored-FITQ-3.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Uncensored-FITQ-3.0bpw) | Uncensored | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [NemoChonk-Nano-95B-A7B-Uncensored-FITQ-4.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Uncensored-FITQ-4.0bpw) | Uncensored | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [BX-NemoChonk-Nano-95B-Uncensored-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Nano-95B-Uncensored-MXFP4) | Uncensored | `MXFP4 MoE + Q8_0 Dense (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed` · ✅ `HopperXceed`, `AdaXceed`, `AmpereXceed`, `TuringXceed`, `VoltaXceed` |
| [VX-NemoChonk-Nano-95B-Uncensored-VTQ-2.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-Uncensored-VTQ-2.2bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-NemoChonk-Nano-95B-Uncensored-VTQ-3.4bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-Uncensored-VTQ-3.4bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-NemoChonk-Nano-95B-Uncensored-VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-Uncensored-VTQ-4.2bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-NemoChonk-Nano-95B-Uncensored-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-Uncensored-VTQ-5.1bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |

---

<a id="5-qwen38-flash-next-1257b--vx-p6"></a>
## 5. Qwen3.8-Flash-Next (125.7B / VX-P6)

Hybrid GDN+QSA MoE (`qwen4exp`, 125.7B — `VTQ`, `FITQ-128`, `FITQ 1.0`, `NL3/NL4`, `Q8_0`, Mixed K/IQ & `DFlash2`/`DMTP` Drafters) — **29** (`29` live).

| Hugging Face Repository (`karwin7664`) | Variant | Format | Size (GiB) | Primary & Compatible Xceed Engines |
| :--- | :--- | :--- | ---: | :--- |
| [Qwen3.8-Flash-Next-FITQ-3.25bpw-tp2](https://huggingface.co/karwin7664/Qwen3.8-Flash-Next-FITQ-3.25bpw-tp2) | Standard | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-NL3-CNY256) | Standard | `NL3 Custom (GGUF)` | — | ⭐ `CUDAXceed` + All 6 MoE forks |
| [VX-P6-NL3-XXS](https://huggingface.co/karwin7664/VX-P6-NL3-XXS) | Standard | `NL3 Custom (GGUF)` | — | ⭐ `CUDAXceed` + All 6 MoE forks |
| [Qwen3.8-Flash-Next-Abliterated-BF16-FITQ-3.25bpw](https://huggingface.co/karwin7664/Qwen3.8-Flash-Next-Abliterated-BF16-FITQ-3.25bpw) | Uncensored | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [Qwen3.8-Flash-Next-Abliterated-BF16-FITQ-80G-256k-bf16kv](https://huggingface.co/karwin7664/Qwen3.8-Flash-Next-Abliterated-BF16-FITQ-80G-256k-bf16kv) | Uncensored | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-FITQ-2.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-2.2bpw) | Uncensored | `FITQ-128 (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-FITQ-2.8bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-2.8bpw) | Uncensored | `FITQ-128 (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-FITQ-3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.4bpw) | Uncensored | `FITQ-128 (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-FITQ-3.7bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.7bpw) | Uncensored | `FITQ-128 (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-FITQ-4.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-4.2bpw) | Uncensored | `FITQ-128 (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-FITQ-4.5bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-4.5bpw) | Uncensored | `FITQ-128 (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-FITQ-5.1bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-5.1bpw) | Uncensored | `FITQ-128 (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-T4-IQ4XS-IQ4NL](https://huggingface.co/karwin7664/VX-P6-Uncensored-T4-IQ4XS-IQ4NL) | Uncensored | `Mixed K/IQ Tier (GGUF)` | — | ⭐ `CUDAXceed` + All 6 MoE forks |
| [VX-P6-Uncensored-T5-Q5K-Q51](https://huggingface.co/karwin7664/VX-P6-Uncensored-T5-Q5K-Q51) | Uncensored | `Mixed K/IQ Tier (GGUF)` | — | ⭐ `CUDAXceed` + All 6 MoE forks |
| [VX-P6-Uncensored-T6-Q6K-Q80](https://huggingface.co/karwin7664/VX-P6-Uncensored-T6-Q6K-Q80) | Uncensored | `Mixed K/IQ Tier (GGUF)` | — | ⭐ `CUDAXceed` + All 6 MoE forks |
| [VX-P6-Uncensored-NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-CNY256) | Uncensored | `NL3 Custom (GGUF)` | — | ⭐ `CUDAXceed` + All 6 MoE forks |
| [VX-P6-Uncensored-NL3-XXS](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-XXS) | Uncensored | `NL3 Custom (GGUF)` | — | ⭐ `CUDAXceed` + All 6 MoE forks |
| [VX-P6-Uncensored-NL4](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL4) | Uncensored | `NL4 Custom (GGUF)` | — | ⭐ `CUDAXceed` + All 6 MoE forks |
| [VX-P6-Uncensored-Q8_0](https://huggingface.co/karwin7664/VX-P6-Uncensored-Q8_0) | Uncensored | `Q8_0 (GGUF)` | — | ⭐ `CUDAXceed` + All 6 MoE forks |
| [VX-P6-Uncensored-VTQ-2.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-2.2bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-VTQ-2.8bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-2.8bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-VTQ-3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-3.4bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-VTQ-3.7bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-3.7bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-4.2bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-VTQ-4.5bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-4.5bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-5.1bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [vx-p6-ko-dflash2-gen3](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3) | Drafter | `Speculative Drafter (DFlash2)` | — | ⭐ `CUDAXceed` + All 6 MoE forks |
| [vx-p6-ko-dmtp](https://huggingface.co/karwin7664/vx-p6-ko-dmtp) | Drafter | `Speculative Drafter (DMTP)` | — | ⭐ `CUDAXceed` + All 6 MoE forks |
| [vx-p6-ko-dmtp-b16](https://huggingface.co/karwin7664/vx-p6-ko-dmtp-b16) | Drafter | `Speculative Drafter (DMTP)` | — | ⭐ `CUDAXceed` + All 6 MoE forks |

---

<a id="6-qwen4-35b-a3b"></a>
## 6. Qwen4-35B-A3B

MoE (`qwen4exp`, 35B / 3B active — KO & Uncensored across `FITQ 2.0`, `VTQ`, `FITQ-128`, `FITQ 1.0`, `Q8_0` & `DFlash2`/`DMTP` Drafters) — **29** (`29` live).

| Hugging Face Repository (`karwin7664`) | Variant | Format | Size (GiB) | Primary & Compatible Xceed Engines |
| :--- | :--- | :--- | ---: | :--- |
| [Qwen4-35B-A3B-FITQ2-4.5bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-FITQ2-4.5bpw) | Standard | `FITQ 2.0 (Container v2)` | — | ⭐ `CUDAXceed` + All 6 MoE forks |
| [VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw) | Standard | `FITQ-128 (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-FITQ-2.8bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.8bpw) | Standard | `FITQ-128 (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw) | Standard | `FITQ-128 (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-FITQ-3.7bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-3.7bpw) | Standard | `FITQ-128 (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw) | Standard | `FITQ-128 (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-FITQ-4.5bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.5bpw) | Standard | `FITQ-128 (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-FITQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-5.1bpw) | Standard | `FITQ-128 (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-Q8_0](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-Q8_0) | Standard | `Q8_0 (GGUF)` | — | ⭐ `CUDAXceed` + All 6 MoE forks |
| [VX-Qwen4-35B-A3B-KO-VTQ-2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-2.2bpw) | Standard | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-VTQ-2.8bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-2.8bpw) | Standard | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-VTQ-3.4bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-3.4bpw) | Standard | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-VTQ-3.7bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-3.7bpw) | Standard | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.2bpw) | Standard | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-VTQ-4.5bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.5bpw) | Standard | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw) | Standard | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [Qwen4-35B-A3B-Uncensored-FITQ-3.0bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ-3.0bpw) | Uncensored | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [Qwen4-35B-A3B-Uncensored-FITQ-4.5bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ-4.5bpw) | Uncensored | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [Qwen4-35B-A3B-Uncensored-FITQ2-2.75bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-2.75bpw) | Uncensored | `FITQ 2.0 (Container v2)` | — | ⭐ `CUDAXceed` + All 6 MoE forks |
| [Qwen4-35B-A3B-Uncensored-FITQ2-3.75bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-3.75bpw) | Uncensored | `FITQ 2.0 (Container v2)` | — | ⭐ `CUDAXceed` + All 6 MoE forks |
| [Qwen4-35B-A3B-Uncensored-FITQ2-4.5bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-4.5bpw) | Uncensored | `FITQ 2.0 (Container v2)` | — | ⭐ `CUDAXceed` + All 6 MoE forks |
| [VX-Qwen4-35B-A3B-Uncensored-VTQ-2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-Uncensored-VTQ-2.2bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-Uncensored-VTQ-3.4bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-Uncensored-VTQ-3.4bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-Uncensored-VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-Uncensored-VTQ-4.2bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-Uncensored-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-Uncensored-VTQ-5.1bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [Qwen4-35B-A3B-KO-DFlash2-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16) | Drafter | `Speculative Drafter (DFlash2)` | — | ⭐ `CUDAXceed` + All 6 MoE forks |
| [Qwen4-35B-A3B-KO-DMTP-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-B16) | Drafter | `Speculative Drafter (DMTP)` | — | ⭐ `CUDAXceed` + All 6 MoE forks |
| [Qwen4-35B-A3B-KO-DMTP-v3](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v3) | Drafter | `Speculative Drafter (DMTP)` | — | ⭐ `CUDAXceed` + All 6 MoE forks |
| [Qwen4-35B-A3B-KO-DMTP-v4](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v4) | Drafter | `Speculative Drafter (DMTP)` | — | ⭐ `CUDAXceed` + All 6 MoE forks |

---

<a id="7-gemma-4-26b-a4b-moe"></a>
## 7. Gemma-4-26B-A4B (MoE)

SWA+Global MoE (`gemma4`, 26B / 4B active — Standard, Uncensored & Heretic `FITQ 1.0`) — **5** (`5` live).

| Hugging Face Repository (`karwin7664`) | Variant | Format | Size (GiB) | Primary & Compatible Xceed Engines |
| :--- | :--- | :--- | ---: | :--- |
| [gemma-4-26B-A4B-FITQ-3.25bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-FITQ-3.25bpw) | Standard | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `TuringXceed`, `AdaXceed`, `HopperXceed` · ✅ `VoltaXceed`, `BlackwellXceed` |
| [gemma-4-26B-A4B-it-FITQ-4.5bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-FITQ-4.5bpw) | Standard | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `TuringXceed`, `AdaXceed`, `HopperXceed` · ✅ `VoltaXceed`, `BlackwellXceed` |
| [gemma-4-26B-A4B-it-uncensored-FITQ-3.25bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-3.25bpw) | Uncensored | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `TuringXceed`, `AdaXceed`, `HopperXceed` · ✅ `VoltaXceed`, `BlackwellXceed` |
| [gemma-4-26b-a4b-it-heretic-FITQ-4.5bpw](https://huggingface.co/karwin7664/gemma-4-26b-a4b-it-heretic-FITQ-4.5bpw) | Uncensored | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `TuringXceed`, `AdaXceed`, `HopperXceed` · ✅ `VoltaXceed`, `BlackwellXceed` |
| [gemma-4-26B-A4B-it-uncensored-FITQ-4.5bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-4.5bpw) | Uncensored | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `TuringXceed`, `AdaXceed`, `HopperXceed` · ✅ `VoltaXceed`, `BlackwellXceed` |

---

<a id="8-universal-dense--vlm"></a>
## 8. Universal Dense & VLM

`Muse-Glimmer-1.5-30B`, `Gemma-4-31B-it` / `G4-MeroMero-31B`, `Gemma-4-12B-it`, `Llama-3.3-70B-Instruct`, `Qwen3-32B` — Standard & Uncensored across `FITQ 2.0`, `VX-* VTQ`, `AX-* FITQ`, `AX-* NVFP4`, `BX-* NVFP4/Win12G/Win16G` — **56** (`56` live).

### 8.1 Muse-Glimmer-1.5-30B (26)

| Hugging Face Repository (`karwin7664`) | Variant | Format | Size (GiB) | Primary & Compatible Xceed Engines |
| :--- | :--- | :--- | ---: | :--- |
| [Muse-Glimmer-1.5-30B-FITQ-3.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-3.5bpw) | Standard | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |
| [Muse-Glimmer-1.5-30B-FITQ-4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw) | Standard | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |
| [Muse-Glimmer-1.5-30B-FITQ-5.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-5.5bpw) | Standard | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |
| [Muse-Glimmer-1.5-30B-FITQ-16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-16G-32k) | Standard | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |
| [Muse-Glimmer-1.5-30B-FITQ2-4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ2-4.5bpw) | Standard | `FITQ 2.0 (Container v2)` | — | ⭐ `CUDAXceed` + All 6 Dense + 6 MoE forks |
| [Muse-Glimmer-1.5-30B-FITQ2-5.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ2-5.5bpw) | Standard | `FITQ 2.0 (Container v2)` | — | ⭐ `CUDAXceed` + All 6 Dense + 6 MoE forks |
| [Muse-Glimmer-1.5-30B-FITQ2-16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ2-16G-32k) | Standard | `FITQ 2.0 (Container v2)` | — | ⭐ `CUDAXceed` + All 6 Dense + 6 MoE forks |
| [AX-Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-NVFP4) | Standard | `NVFP4 (Pure QAT GGUF)` | — | ⭐ `CUDAXceed`, `AdaXceed-Dense` · ✅ `HopperXceed-Dense`, `BlackwellXceed-Dense`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ) | Standard | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `HopperXceed-Dense`, `BlackwellXceed`, `AdaXceed`, `HopperXceed` |
| [BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ) | Standard | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `HopperXceed-Dense`, `BlackwellXceed`, `AdaXceed`, `HopperXceed` |
| [VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw) | Standard | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |
| [VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw) | Standard | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |
| [VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw) | Standard | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |
| [Muse-Glimmer-1.5-30B-Uncensored-FITQ-3.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-3.5bpw) | Uncensored | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |
| [Muse-Glimmer-1.5-30B-Uncensored-FITQ-4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-4.5bpw) | Uncensored | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |
| [Muse-Glimmer-1.5-30B-Uncensored-FITQ-5.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-5.5bpw) | Uncensored | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |
| [Muse-Glimmer-1.5-30B-Uncensored-FITQ-16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-16G-32k) | Uncensored | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |
| [Muse-Glimmer-1.5-30B-Uncensored-FITQ2-2.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-2.5bpw) | Uncensored | `FITQ 2.0 (Container v2)` | — | ⭐ `CUDAXceed` + All 6 Dense + 6 MoE forks |
| [Muse-Glimmer-1.5-30B-Uncensored-FITQ2-4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-4.5bpw) | Uncensored | `FITQ 2.0 (Container v2)` | — | ⭐ `CUDAXceed` + All 6 Dense + 6 MoE forks |
| [Muse-Glimmer-1.5-30B-Uncensored-FITQ2-5.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-5.5bpw) | Uncensored | `FITQ 2.0 (Container v2)` | — | ⭐ `CUDAXceed` + All 6 Dense + 6 MoE forks |
| [Muse-Glimmer-1.5-30B-Uncensored-FITQ2-12G-Full](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-12G-Full) | Uncensored | `FITQ 2.0 (Container v2)` | — | ⭐ `CUDAXceed` + All 6 Dense + 6 MoE forks |
| [Muse-Glimmer-1.5-30B-Uncensored-FITQ2-16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-16G-32k) | Uncensored | `FITQ 2.0 (Container v2)` | — | ⭐ `CUDAXceed` + All 6 Dense + 6 MoE forks |
| [AX-Muse-Glimmer-1.5-30B-Uncensored-NVFP4](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-Uncensored-NVFP4) | Uncensored | `NVFP4 (Pure QAT GGUF)` | — | ⭐ `CUDAXceed`, `AdaXceed-Dense` · ✅ `HopperXceed-Dense`, `BlackwellXceed-Dense`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [BX-Muse-Glimmer-1.5-30B-Uncensored-Win12G-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win12G-NVFP4-VTQ) | Uncensored | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `HopperXceed-Dense`, `BlackwellXceed`, `AdaXceed`, `HopperXceed` |
| [BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ) | Uncensored | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `HopperXceed-Dense`, `BlackwellXceed`, `AdaXceed`, `HopperXceed` |
| [VX-Muse-Glimmer-1.5-30B-Uncensored-VTQ](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-Uncensored-VTQ) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |

### 8.2 Gemma-4-31B-it & G4-MeroMero-31B (11)

| Hugging Face Repository (`karwin7664`) | Variant | Format | Size (GiB) | Primary & Compatible Xceed Engines |
| :--- | :--- | :--- | ---: | :--- |
| [AX-Gemma-4-31B-it-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-FITQ) | Standard | `FITQ (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |
| [BX-Gemma-4-31B-it-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ) | Standard | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `HopperXceed-Dense`, `BlackwellXceed`, `AdaXceed`, `HopperXceed` |
| [VX-Gemma-4-31B-it-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-VTQ) | Standard | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |
| [BX-Gemma-4-31B-Win12G-DFlash-VTQ](https://huggingface.co/karwin7664/BX-Gemma-4-31B-Win12G-DFlash-VTQ) | Standard | `VTQ 1.0 + DFlash (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `HopperXceed-Dense`, `BlackwellXceed`, `AdaXceed`, `HopperXceed` |
| [BX-Gemma-4-31B-Win16G-DFlash-VTQ](https://huggingface.co/karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ) | Standard | `VTQ 1.0 + DFlash (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `HopperXceed-Dense`, `BlackwellXceed`, `AdaXceed`, `HopperXceed` |
| [G4-MeroMero-31B-FITQ-3.25bpw](https://huggingface.co/karwin7664/G4-MeroMero-31B-FITQ-3.25bpw) | Fine-tune | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |
| [G4-MeroMero-v2-31B-FITQ-3.25bpw](https://huggingface.co/karwin7664/G4-MeroMero-v2-31B-FITQ-3.25bpw) | Fine-tune | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |
| [G4-MeroMero-v2-31B-FITQ-4.5bpw-tp2](https://huggingface.co/karwin7664/G4-MeroMero-v2-31B-FITQ-4.5bpw-tp2) | Fine-tune | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |
| [AX-Gemma-4-31B-it-Uncensored-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-Uncensored-FITQ) | Uncensored | `FITQ (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |
| [BX-Gemma-4-31B-it-Uncensored-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-Uncensored-NVFP4-VTQ) | Uncensored | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `HopperXceed-Dense`, `BlackwellXceed`, `AdaXceed`, `HopperXceed` |
| [VX-Gemma-4-31B-it-Uncensored-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-Uncensored-VTQ) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |

### 8.3 Gemma-4-12B-it (7)

| Hugging Face Repository (`karwin7664`) | Variant | Format | Size (GiB) | Primary & Compatible Xceed Engines |
| :--- | :--- | :--- | ---: | :--- |
| [AX-Gemma-4-12B-it-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-FITQ) | Standard | `FITQ (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |
| [gemma-4-12B-it-FITQ-sm70-16G-32k](https://huggingface.co/karwin7664/gemma-4-12B-it-FITQ-sm70-16G-32k) | Standard | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `VoltaXceed-Dense`, `AmpereXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |
| [BX-Gemma-4-12B-it-NVFP4](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-NVFP4) | Standard | `NVFP4 (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `HopperXceed-Dense`, `BlackwellXceed`, `AdaXceed`, `HopperXceed` |
| [VX-Gemma-4-12B-it-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-VTQ) | Standard | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |
| [AX-Gemma-4-12B-it-Uncensored-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-Uncensored-FITQ) | Uncensored | `FITQ (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |
| [BX-Gemma-4-12B-it-Uncensored-NVFP4](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-Uncensored-NVFP4) | Uncensored | `NVFP4 (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `HopperXceed-Dense`, `BlackwellXceed`, `AdaXceed`, `HopperXceed` |
| [VX-Gemma-4-12B-it-Uncensored-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-Uncensored-VTQ) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |

### 8.4 Llama-3.3-70B-Instruct (6)

| Hugging Face Repository (`karwin7664`) | Variant | Format | Size (GiB) | Primary & Compatible Xceed Engines |
| :--- | :--- | :--- | ---: | :--- |
| [AX-Llama-3.3-70B-Instruct-FITQ](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-FITQ) | Standard | `FITQ (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |
| [BX-Llama-3.3-70B-Instruct-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-NVFP4-VTQ) | Standard | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `HopperXceed-Dense`, `BlackwellXceed`, `AdaXceed`, `HopperXceed` |
| [VX-Llama-3.3-70B-Instruct-VTQ](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-VTQ) | Standard | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |
| [AX-Llama-3.3-70B-Instruct-Uncensored-FITQ](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-Uncensored-FITQ) | Uncensored | `FITQ (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |
| [BX-Llama-3.3-70B-Instruct-Uncensored-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-Uncensored-NVFP4-VTQ) | Uncensored | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `HopperXceed-Dense`, `BlackwellXceed`, `AdaXceed`, `HopperXceed` |
| [VX-Llama-3.3-70B-Instruct-Uncensored-VTQ](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-Uncensored-VTQ) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |

### 8.5 Qwen3-32B (6)

| Hugging Face Repository (`karwin7664`) | Variant | Format | Size (GiB) | Primary & Compatible Xceed Engines |
| :--- | :--- | :--- | ---: | :--- |
| [AX-Qwen3-32B-FITQ](https://huggingface.co/karwin7664/AX-Qwen3-32B-FITQ) | Standard | `FITQ (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |
| [BX-Qwen3-32B-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Qwen3-32B-NVFP4-VTQ) | Standard | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `HopperXceed-Dense`, `BlackwellXceed`, `AdaXceed`, `HopperXceed` |
| [VX-Qwen3-32B-VTQ](https://huggingface.co/karwin7664/VX-Qwen3-32B-VTQ) | Standard | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |
| [AX-Qwen3-32B-Uncensored-FITQ](https://huggingface.co/karwin7664/AX-Qwen3-32B-Uncensored-FITQ) | Uncensored | `FITQ (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |
| [BX-Qwen3-32B-Uncensored-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Qwen3-32B-Uncensored-NVFP4-VTQ) | Uncensored | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `HopperXceed-Dense`, `BlackwellXceed`, `AdaXceed`, `HopperXceed` |
| [VX-Qwen3-32B-Uncensored-VTQ](https://huggingface.co/karwin7664/VX-Qwen3-32B-Uncensored-VTQ) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ All 6 Dense + 6 MoE forks |

---

## Refreshing & Verifying This Catalog

This 4-language catalog and all 52 GitHub READMEs (`CUDAXceed` + 12 forks) are deterministically generated and bidirectionally linked with Hugging Face via `scripts/sync_hf_catalog.py`:

```bash
# Refresh directly from Hugging Face API and update CUDAXceed + 12 forks
python scripts/sync_hf_catalog.py --fetch-live --sync-github --cudaxceed-root . --fanout-root ../fanout

# Verify all 52 GitHub READMEs + 4-language docs/MODELS*.md + live Hugging Face model cards
python scripts/sync_hf_catalog.py --fetch-live --verify-github --cudaxceed-root . --fanout-root ../fanout
python scripts/sync_hf_catalog.py --verify-hf
```
