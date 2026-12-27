# CUDAXceed — 사전 양자화 Hugging Face 모델 카탈로그 (`karwin7664`)

<p align="center">
  <a href="MODELS.md">English</a> &nbsp;|&nbsp; <strong>한국어</strong> &nbsp;|&nbsp; <a href="MODELS.zh-CN.md">简体中文</a> &nbsp;|&nbsp; <a href="MODELS.ja.md">日本語</a>
</p>

Hugging Face [**`karwin7664`**](https://huggingface.co/karwin7664)에 호스팅된 전체 **159**종 사전 양자화 체크포인트(**159**종 라이브 + **0**종 업로드 중) 통합 카탈로그입니다. 모든 엔진 호환성은 [`src/arch/execution_tier.h`](../src/arch/execution_tier.h)를 기준으로 [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) 및 **12개** 아키텍처 특화 포크에 직접 매핑됩니다.

> [!NOTE]
> **양자화 포맷 범위 (`v1.1.0`)**: 전용 **`FITQ 2.0`**(`Container v2`, 15-code 트렐리스, Block-128 A8, Dense/MoE/AVX2, [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq)) 지원이 **`v1.1.0`**에 정식 탑재되었으며, 검증된 `VTQ 1.0`, `FITQ 1.0`, `FITQ-128`, `NVFP4`, `MXFP4`, `NL3`/`NL4`, `Q8_0`, 표준 GGUF 체크포인트와 함께 제공됩니다.

---

## 모델 패밀리별 카탈로그 요약

| # | 모델 패밀리 | 범위 | 체크포인트 | 포맷 |
| ---: | :--- | :--- | :--- | :--- |
| 1 | [**NemoChonk-Flash-422B**](#1-nemochonk-flash-422b) | `MoE` | **6** (`6` 라이브) | `VTQ 1.0`, `FITQ 1.0`, `MXFP4` |
| 2 | [**Hy4.1-flash (220B)**](#2-hy41-flash-220b) | `MoE` | **8** (`8` 라이브) | `Shared`, `VTQ 1.0` |
| 3 | [**DeepSeek-V4.1-Flash-1214**](#3-deepseek-v41-flash-1214) | `MoE` | **8** (`8` 라이브) | `Shared`, `VTQ 1.0`, `FITQ 1.0`, `Engram` |
| 4 | [**NemoChonk-Nano-95B**](#4-nemochonk-nano-95b) | `MoE` | **18** (`18` 라이브) | `VTQ 1.0`, `FITQ 1.0`, `MXFP4` |
| 5 | [**Qwen3.8-Flash-Next (125.7B / VX-P6)**](#5-qwen38-flash-next-1257b--vx-p6) | `MoE` | **29** (`29` 라이브) | `VTQ`, `FITQ`, `NL3/NL4`, `Q8_0`, `GGML`, `Drafters` |
| 6 | [**Qwen4-35B-A3B**](#6-qwen4-35b-a3b) | `MoE` | **29** (`29` 라이브) | `FITQ 2.0`, `VTQ`, `FITQ`, `Q8_0`, `DFlash2/DMTP` |
| 7 | [**Gemma-4-26B-A4B (MoE)**](#7-gemma-4-26b-a4b-moe) | `MoE` | **5** (`5` 라이브) | `FITQ 1.0` |
| 8 | [**범용 Dense & VLM**](#8-universal-dense--vlm) | `Dense/VLM` | **56** (`56` 라이브) | `FITQ 2.0`, `VTQ 1.0`, `FITQ 1.0`, `NVFP4`, `NVFP4+VTQ` |
| — | **합계** | `MoE + Dense` | **159** (`159` 라이브) | `FITQ 2.0`, `VTQ 1.0`, `FITQ 1.0`, `FITQ-128`, `NVFP4`, `MXFP4`, `GGUF` |

---

## 엔진 호환성 매트릭스 (`src/arch/execution_tier.h`)

| 저장소 | 대상 GPU 아키텍처 | 범위 | 호환 체크포인트 | 주력 체크포인트 |
| :--- | :--- | :--- | :--- | ---: |
| [**CUDAXceed**](https://github.com/wjsghk7664/CUDAXceed) | All NVIDIA GPUs (Volta..Blackwell + Pascal) (`sm_61..sm_121a`) | `MoE + Dense` | **159** (`159` 라이브) | `159` |
| [**VoltaXceed**](https://github.com/wjsghk7664/VoltaXceed) | Volta (V100 / Titan V) (`sm_70`) | `MoE + Dense` | **143** (`143` 라이브) | `95` |
| [**TuringXceed**](https://github.com/wjsghk7664/TuringXceed) | Turing (Quadro RTX 6000/8000 / 2080 Ti / T4) (`sm_75`) | `MoE + Dense` | **143** (`143` 라이브) | `56` |
| [**AmpereXceed**](https://github.com/wjsghk7664/AmpereXceed) | Ampere (A100 / CMP 170HX / RTX 30) (`sm_80/86`) | `MoE + Dense` | **143** (`143` 라이브) | `62` |
| [**AdaXceed**](https://github.com/wjsghk7664/AdaXceed) | Ada Lovelace (RTX 40 / L40S / RTX 6000 Ada) (`sm_89`) | `MoE + Dense` | **159** (`159` 라이브) | `26` |
| [**HopperXceed**](https://github.com/wjsghk7664/HopperXceed) | Hopper (H100 SXM5 / H100 PCIe / H100 NVL / H200 / GH200) (`sm_90a`) | `MoE + Dense` | **159** (`159` 라이브) | `62` |
| [**BlackwellXceed**](https://github.com/wjsghk7664/BlackwellXceed) | Blackwell (B200 / B300 Ultra / RTX PRO 6000 / RTX 50 / DGX Spark) (`sm_100a/103a/120a/121a`) | `MoE + Dense` | **159** (`159` 라이브) | `24` |
| [**VoltaXceed-Dense**](https://github.com/wjsghk7664/VoltaXceed-Dense) | Volta (V100 / Titan V) (`sm_70`) | `Dense/VLM` | **40** (`40` 라이브) | `40` |
| [**TuringXceed-Dense**](https://github.com/wjsghk7664/TuringXceed-Dense) | Turing (Quadro RTX 6000/8000 / 2080 Ti / T4) (`sm_75`) | `Dense/VLM` | **40** (`40` 라이브) | `8` |
| [**AmpereXceed-Dense**](https://github.com/wjsghk7664/AmpereXceed-Dense) | Ampere (A100 / CMP 170HX / RTX 30) (`sm_80/86`) | `Dense/VLM` | **40** (`40` 라이브) | `28` |
| [**AdaXceed-Dense**](https://github.com/wjsghk7664/AdaXceed-Dense) | Ada Lovelace (RTX 40 / L40S / RTX 6000 Ada) (`sm_89`) | `Dense/VLM` | **56** (`56` 라이브) | `10` |
| [**HopperXceed-Dense**](https://github.com/wjsghk7664/HopperXceed-Dense) | Hopper (H100 SXM5 / H100 PCIe / H100 NVL / H200 / GH200) (`sm_90a`) | `Dense/VLM` | **56** (`56` 라이브) | `8` |
| [**BlackwellXceed-Dense**](https://github.com/wjsghk7664/BlackwellXceed-Dense) | Blackwell (B200 / B300 Ultra / RTX PRO 6000 / RTX 50 / DGX Spark) (`sm_100a/103a/120a/121a`) | `Dense/VLM` | **56** (`56` 라이브) | `22` |

- **동반 양자화 툴체인**: [**Morrowmake/fitq**](https://github.com/Morrowmake/fitq) (FITQ 2.0 (Container v2) 15-code trellis quantizer, verifier & reference evaluator) · [**VTQ**](https://github.com/wjsghk7664/VTQ) (Calibration-free VTQ 1.0 GGUF v3 vector/lattice quantizer) · [**fitq-Volta**](https://github.com/wjsghk7664/fitq-Volta) (FITQ 1.0 / FITQ-128 trellis quantizer & verifier) · [**fitq-engram-assembler**](https://github.com/wjsghk7664/fitq-engram-assembler) (Zero-dependency DeepSeek-V4.1 FITQ Engram table assembler)

---

<a id="1-nemochonk-flash-422b"></a>
## 1. NemoChonk-Flash-422B

Mistral 5 Latent MoE (`mistral5`, 422B 프루닝 / 가변 `ffn_exp_ff` — Standard 및 Uncensored, `VTQ`·`FITQ`·`MXFP4`) — **6** (`6` 라이브).

| Hugging Face 저장소 (`karwin7664`) | 유형 | 포맷 | 크기 (GiB) | 주력 및 호환 Xceed 엔진 |
| :--- | :--- | :--- | ---: | :--- |
| [AX-NemoChonk-Flash-422B-Pruned-FITQ](https://huggingface.co/karwin7664/AX-NemoChonk-Flash-422B-Pruned-FITQ) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [BX-NemoChonk-Flash-422B-Pruned-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Flash-422B-Pruned-MXFP4) | 표준 (Standard) | `MXFP4 MoE + Q8_0 Dense (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed` · ✅ `HopperXceed`, `AdaXceed`, `AmpereXceed`, `TuringXceed`, `VoltaXceed` |
| [VX-NemoChonk-Flash-422B-VTQ-mixed-160g](https://huggingface.co/karwin7664/VX-NemoChonk-Flash-422B-VTQ-mixed-160g) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [AX-NemoChonk-Flash-422B-Uncensored-Pruned-FITQ](https://huggingface.co/karwin7664/AX-NemoChonk-Flash-422B-Uncensored-Pruned-FITQ) | Uncensored | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [BX-NemoChonk-Flash-422B-Uncensored-Pruned-MXFP4](https://huggingface.co/karwin7664/BX-NemoChonk-Flash-422B-Uncensored-Pruned-MXFP4) | Uncensored | `MXFP4 MoE + Q8_0 Dense (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed` · ✅ `HopperXceed`, `AdaXceed`, `AmpereXceed`, `TuringXceed`, `VoltaXceed` |
| [VX-NemoChonk-Flash-422B-Uncensored-VTQ-mixed-160g](https://huggingface.co/karwin7664/VX-NemoChonk-Flash-422B-Uncensored-VTQ-mixed-160g) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |

---

<a id="2-hy41-flash-220b"></a>
## 2. Hy4.1-flash (220B)

하이브리드 Gated-MLA + LatentMoE + 0-VRAM RAM Engram (`hy4`, 220B — Standard 및 Abliterated `Shared` + `VTQ`) — **8** (`8` 라이브).

| Hugging Face 저장소 (`karwin7664`) | 유형 | 포맷 | 크기 (GiB) | 주력 및 호환 Xceed 엔진 |
| :--- | :--- | :--- | ---: | :--- |
| [VX-Hy4.1-flash-Abliterated-Shared](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-Shared) | 공유 사이드카 | `Shared Sidecars (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Hy4.1-flash-Shared](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Shared) | 공유 사이드카 | `Shared Sidecars (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Hy4.1-flash-VTQ-3.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-3.1bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Hy4.1-flash-VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-4.2bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Hy4.1-flash-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-VTQ-5.1bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Hy4.1-flash-Abliterated-VTQ-3.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-3.1bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Hy4.1-flash-Abliterated-VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-4.2bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Hy4.1-flash-Abliterated-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Hy4.1-flash-Abliterated-VTQ-5.1bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |

---

<a id="3-deepseek-v41-flash-1214"></a>
## 3. DeepSeek-V4.1-Flash-1214

CED MoE + Engram + DSpark (`ds41` — `Shared`, `VTQ`, `FITQ 1.0`, `Engram-FITQ` 사이드카) — **8** (`8` 라이브).

| Hugging Face 저장소 (`karwin7664`) | 유형 | 포맷 | 크기 (GiB) | 주력 및 호환 Xceed 엔진 |
| :--- | :--- | :--- | ---: | :--- |
| [DeepSeek-V4.1-Flash-1214-Engram-FITQ-4.0bpw](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-Engram-FITQ-4.0bpw) | 공유 사이드카 | `FITQ 1.0 Engram Sidecar (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed`, `TuringXceed` |
| [VX-DeepSeek-V4.1-Flash-1214-Shared](https://huggingface.co/karwin7664/VX-DeepSeek-V4.1-Flash-1214-Shared) | 공유 사이드카 | `Shared Sidecars (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed`, `TuringXceed` |
| [DeepSeek-V4.1-Flash-1214-FITQ-2.0bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.0bpw-tp4) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed`, `TuringXceed` |
| [DeepSeek-V4.1-Flash-1214-FITQ-2.5bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-2.5bpw-tp4) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed`, `TuringXceed` |
| [DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw-tp4) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed`, `TuringXceed` |
| [DeepSeek-V4.1-Flash-1214-FITQ-3.25bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.25bpw-tp4) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed`, `TuringXceed` |
| [DeepSeek-V4.1-Flash-1214-FITQ-3.5bpw-tp4](https://huggingface.co/karwin7664/DeepSeek-V4.1-Flash-1214-FITQ-3.5bpw-tp4) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed`, `TuringXceed` |
| [VX-DeepSeek-V4.1-Flash-1214-Uncensored-VTQ-T3](https://huggingface.co/karwin7664/VX-DeepSeek-V4.1-Flash-1214-Uncensored-VTQ-T3) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed`, `TuringXceed` |

---

<a id="4-nemochonk-nano-95b"></a>
## 4. NemoChonk-Nano-95B

Mistral 5 Latent MoE (`mistral5`, 95B / 활성 7B — Preview 및 Uncensored, `VTQ`·`FITQ`·`MXFP4`) — **18** (`18` 라이브).

| Hugging Face 저장소 (`karwin7664`) | 유형 | 포맷 | 크기 (GiB) | 주력 및 호환 Xceed 엔진 |
| :--- | :--- | :--- | ---: | :--- |
| [NemoChonk-Nano-95B-A7B-Preview-FITQ-2.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-2.0bpw) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [NemoChonk-Nano-95B-A7B-Preview-FITQ-2.25bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-2.25bpw) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [NemoChonk-Nano-95B-A7B-Preview-FITQ-3.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-3.0bpw) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [NemoChonk-Nano-95B-A7B-Preview-FITQ-3.25bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-3.25bpw) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [NemoChonk-Nano-95B-A7B-Preview-FITQ-3.5bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-3.5bpw) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [NemoChonk-Nano-95B-A7B-Preview-FITQ-4.0bpw](https://huggingface.co/karwin7664/NemoChonk-Nano-95B-A7B-Preview-FITQ-4.0bpw) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-NemoChonk-Nano-95B-VTQ-2.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-2.2bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-NemoChonk-Nano-95B-VTQ-3.4bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-3.4bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-NemoChonk-Nano-95B-VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-4.2bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-NemoChonk-Nano-95B-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-NemoChonk-Nano-95B-VTQ-5.1bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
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

하이브리드 GDN+QSA MoE (`qwen4exp`, 125.7B — `VTQ`, `FITQ-128`, `FITQ 1.0`, `NL3/NL4`, `Q8_0`, 표준 GGML 및 `DFlash2`/`DMTP` 드래프터) — **29** (`29` 라이브).

| Hugging Face 저장소 (`karwin7664`) | 유형 | 포맷 | 크기 (GiB) | 주력 및 호환 Xceed 엔진 |
| :--- | :--- | :--- | ---: | :--- |
| [Qwen3.8-Flash-Next-FITQ-3.25bpw-tp2](https://huggingface.co/karwin7664/Qwen3.8-Flash-Next-FITQ-3.25bpw-tp2) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-NL3-CNY256) | 표준 (Standard) | `NL3 Custom (GGUF)` | — | ⭐ `CUDAXceed` + 전체 6 MoE 포크 |
| [VX-P6-NL3-XXS](https://huggingface.co/karwin7664/VX-P6-NL3-XXS) | 표준 (Standard) | `NL3 Custom (GGUF)` | — | ⭐ `CUDAXceed` + 전체 6 MoE 포크 |
| [Qwen3.8-Flash-Next-Abliterated-BF16-FITQ-3.25bpw](https://huggingface.co/karwin7664/Qwen3.8-Flash-Next-Abliterated-BF16-FITQ-3.25bpw) | Uncensored | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [Qwen3.8-Flash-Next-Abliterated-BF16-FITQ-80G-256k-bf16kv](https://huggingface.co/karwin7664/Qwen3.8-Flash-Next-Abliterated-BF16-FITQ-80G-256k-bf16kv) | Uncensored | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-FITQ-2.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-2.2bpw) | Uncensored | `FITQ-128 (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-FITQ-2.8bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-2.8bpw) | Uncensored | `FITQ-128 (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-FITQ-3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.4bpw) | Uncensored | `FITQ-128 (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-FITQ-3.7bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-3.7bpw) | Uncensored | `FITQ-128 (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-FITQ-4.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-4.2bpw) | Uncensored | `FITQ-128 (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-FITQ-4.5bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-4.5bpw) | Uncensored | `FITQ-128 (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-FITQ-5.1bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-FITQ-5.1bpw) | Uncensored | `FITQ-128 (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-T4-IQ4XS-IQ4NL](https://huggingface.co/karwin7664/VX-P6-Uncensored-T4-IQ4XS-IQ4NL) | Uncensored | `Mixed K/IQ Tier (GGUF)` | — | ⭐ `CUDAXceed` + 전체 6 MoE 포크 |
| [VX-P6-Uncensored-T5-Q5K-Q51](https://huggingface.co/karwin7664/VX-P6-Uncensored-T5-Q5K-Q51) | Uncensored | `Mixed K/IQ Tier (GGUF)` | — | ⭐ `CUDAXceed` + 전체 6 MoE 포크 |
| [VX-P6-Uncensored-T6-Q6K-Q80](https://huggingface.co/karwin7664/VX-P6-Uncensored-T6-Q6K-Q80) | Uncensored | `Mixed K/IQ Tier (GGUF)` | — | ⭐ `CUDAXceed` + 전체 6 MoE 포크 |
| [VX-P6-Uncensored-NL3-CNY256](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-CNY256) | Uncensored | `NL3 Custom (GGUF)` | — | ⭐ `CUDAXceed` + 전체 6 MoE 포크 |
| [VX-P6-Uncensored-NL3-XXS](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL3-XXS) | Uncensored | `NL3 Custom (GGUF)` | — | ⭐ `CUDAXceed` + 전체 6 MoE 포크 |
| [VX-P6-Uncensored-NL4](https://huggingface.co/karwin7664/VX-P6-Uncensored-NL4) | Uncensored | `NL4 Custom (GGUF)` | — | ⭐ `CUDAXceed` + 전체 6 MoE 포크 |
| [VX-P6-Uncensored-Q8_0](https://huggingface.co/karwin7664/VX-P6-Uncensored-Q8_0) | Uncensored | `Q8_0 (GGUF)` | — | ⭐ `CUDAXceed` + 전체 6 MoE 포크 |
| [VX-P6-Uncensored-VTQ-2.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-2.2bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-VTQ-2.8bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-2.8bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-VTQ-3.4bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-3.4bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-VTQ-3.7bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-3.7bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-4.2bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-VTQ-4.5bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-4.5bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-P6-Uncensored-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-P6-Uncensored-VTQ-5.1bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [vx-p6-ko-dflash2-gen3](https://huggingface.co/karwin7664/vx-p6-ko-dflash2-gen3) | 드래프터 | `Speculative Drafter (DFlash2)` | — | ⭐ `CUDAXceed` + 전체 6 MoE 포크 |
| [vx-p6-ko-dmtp](https://huggingface.co/karwin7664/vx-p6-ko-dmtp) | 드래프터 | `Speculative Drafter (DMTP)` | — | ⭐ `CUDAXceed` + 전체 6 MoE 포크 |
| [vx-p6-ko-dmtp-b16](https://huggingface.co/karwin7664/vx-p6-ko-dmtp-b16) | 드래프터 | `Speculative Drafter (DMTP)` | — | ⭐ `CUDAXceed` + 전체 6 MoE 포크 |

---

<a id="6-qwen4-35b-a3b"></a>
## 6. Qwen4-35B-A3B

MoE (`qwen4exp`, 35B / 활성 3B — KO 및 Uncensored, `FITQ 2.0`·`VTQ`·`FITQ-128`·`FITQ 1.0`·`Q8_0` 및 `DFlash2`/`DMTP` 드래프터) — **29** (`29` 라이브).

| Hugging Face 저장소 (`karwin7664`) | 유형 | 포맷 | 크기 (GiB) | 주력 및 호환 Xceed 엔진 |
| :--- | :--- | :--- | ---: | :--- |
| [Qwen4-35B-A3B-FITQ2-4.5bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-FITQ2-4.5bpw) | 표준 (Standard) | `FITQ 2.0 (Container v2)` | — | ⭐ `CUDAXceed` + 전체 6 MoE 포크 |
| [VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.2bpw) | 표준 (Standard) | `FITQ-128 (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-FITQ-2.8bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-2.8bpw) | 표준 (Standard) | `FITQ-128 (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-3.4bpw) | 표준 (Standard) | `FITQ-128 (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-FITQ-3.7bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-3.7bpw) | 표준 (Standard) | `FITQ-128 (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.2bpw) | 표준 (Standard) | `FITQ-128 (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-FITQ-4.5bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-4.5bpw) | 표준 (Standard) | `FITQ-128 (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-FITQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-FITQ-5.1bpw) | 표준 (Standard) | `FITQ-128 (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-Q8_0](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-Q8_0) | 표준 (Standard) | `Q8_0 (GGUF)` | — | ⭐ `CUDAXceed` + 전체 6 MoE 포크 |
| [VX-Qwen4-35B-A3B-KO-VTQ-2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-2.2bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-VTQ-2.8bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-2.8bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-VTQ-3.4bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-3.4bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-VTQ-3.7bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-3.7bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.2bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-VTQ-4.5bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-4.5bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-KO-VTQ-5.1bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [Qwen4-35B-A3B-Uncensored-FITQ-3.0bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ-3.0bpw) | Uncensored | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [Qwen4-35B-A3B-Uncensored-FITQ-4.5bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ-4.5bpw) | Uncensored | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `VoltaXceed`, `TuringXceed`, `HopperXceed` · ✅ `AdaXceed`, `BlackwellXceed` |
| [Qwen4-35B-A3B-Uncensored-FITQ2-2.75bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-2.75bpw) | Uncensored | `FITQ 2.0 (Container v2)` | — | ⭐ `CUDAXceed` + 전체 6 MoE 포크 |
| [Qwen4-35B-A3B-Uncensored-FITQ2-3.75bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-3.75bpw) | Uncensored | `FITQ 2.0 (Container v2)` | — | ⭐ `CUDAXceed` + 전체 6 MoE 포크 |
| [Qwen4-35B-A3B-Uncensored-FITQ2-4.5bpw](https://huggingface.co/karwin7664/Qwen4-35B-A3B-Uncensored-FITQ2-4.5bpw) | Uncensored | `FITQ 2.0 (Container v2)` | — | ⭐ `CUDAXceed` + 전체 6 MoE 포크 |
| [VX-Qwen4-35B-A3B-Uncensored-VTQ-2.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-Uncensored-VTQ-2.2bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-Uncensored-VTQ-3.4bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-Uncensored-VTQ-3.4bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-Uncensored-VTQ-4.2bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-Uncensored-VTQ-4.2bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [VX-Qwen4-35B-A3B-Uncensored-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Qwen4-35B-A3B-Uncensored-VTQ-5.1bpw) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed` · ✅ `TuringXceed`, `AmpereXceed`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [Qwen4-35B-A3B-KO-DFlash2-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DFlash2-B16) | 드래프터 | `Speculative Drafter (DFlash2)` | — | ⭐ `CUDAXceed` + 전체 6 MoE 포크 |
| [Qwen4-35B-A3B-KO-DMTP-B16](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-B16) | 드래프터 | `Speculative Drafter (DMTP)` | — | ⭐ `CUDAXceed` + 전체 6 MoE 포크 |
| [Qwen4-35B-A3B-KO-DMTP-v3](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v3) | 드래프터 | `Speculative Drafter (DMTP)` | — | ⭐ `CUDAXceed` + 전체 6 MoE 포크 |
| [Qwen4-35B-A3B-KO-DMTP-v4](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-v4) | 드래프터 | `Speculative Drafter (DMTP)` | — | ⭐ `CUDAXceed` + 전체 6 MoE 포크 |

---

<a id="7-gemma-4-26b-a4b-moe"></a>
## 7. Gemma-4-26B-A4B (MoE)

SWA+Global MoE (`gemma4`, 26B / 활성 4B — Standard, Uncensored 및 Heretic `FITQ 1.0`) — **5** (`5` 라이브).

| Hugging Face 저장소 (`karwin7664`) | 유형 | 포맷 | 크기 (GiB) | 주력 및 호환 Xceed 엔진 |
| :--- | :--- | :--- | ---: | :--- |
| [gemma-4-26B-A4B-FITQ-3.25bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-FITQ-3.25bpw) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `TuringXceed`, `AdaXceed`, `HopperXceed` · ✅ `VoltaXceed`, `BlackwellXceed` |
| [gemma-4-26B-A4B-it-FITQ-4.5bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-FITQ-4.5bpw) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `TuringXceed`, `AdaXceed`, `HopperXceed` · ✅ `VoltaXceed`, `BlackwellXceed` |
| [gemma-4-26B-A4B-it-uncensored-FITQ-3.25bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-3.25bpw) | Uncensored | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `TuringXceed`, `AdaXceed`, `HopperXceed` · ✅ `VoltaXceed`, `BlackwellXceed` |
| [gemma-4-26b-a4b-it-heretic-FITQ-4.5bpw](https://huggingface.co/karwin7664/gemma-4-26b-a4b-it-heretic-FITQ-4.5bpw) | Uncensored | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `TuringXceed`, `AdaXceed`, `HopperXceed` · ✅ `VoltaXceed`, `BlackwellXceed` |
| [gemma-4-26B-A4B-it-uncensored-FITQ-4.5bpw](https://huggingface.co/karwin7664/gemma-4-26B-A4B-it-uncensored-FITQ-4.5bpw) | Uncensored | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed`, `TuringXceed`, `AdaXceed`, `HopperXceed` · ✅ `VoltaXceed`, `BlackwellXceed` |

---

<a id="8-universal-dense--vlm"></a>
## 8. 범용 Dense & VLM

`Muse-Glimmer-1.5-30B`, `Gemma-4-31B-it` / `G4-MeroMero-31B`, `Gemma-4-12B-it`, `Llama-3.3-70B-Instruct`, `Qwen3-32B` — `FITQ 2.0`, `VX-* VTQ`, `AX-* FITQ`, `AX-* NVFP4`, `BX-* NVFP4/Win12G/Win16G` (Standard 및 Uncensored) — **56** (`56` 라이브).

### 8.1 Muse-Glimmer-1.5-30B (26)

| Hugging Face 저장소 (`karwin7664`) | 유형 | 포맷 | 크기 (GiB) | 주력 및 호환 Xceed 엔진 |
| :--- | :--- | :--- | ---: | :--- |
| [Muse-Glimmer-1.5-30B-FITQ-3.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-3.5bpw) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |
| [Muse-Glimmer-1.5-30B-FITQ-4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-4.5bpw) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |
| [Muse-Glimmer-1.5-30B-FITQ-5.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-5.5bpw) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |
| [Muse-Glimmer-1.5-30B-FITQ-16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ-16G-32k) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |
| [Muse-Glimmer-1.5-30B-FITQ2-4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ2-4.5bpw) | 표준 (Standard) | `FITQ 2.0 (Container v2)` | — | ⭐ `CUDAXceed` + 전체 6 Dense + 6 MoE 포크 |
| [Muse-Glimmer-1.5-30B-FITQ2-5.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ2-5.5bpw) | 표준 (Standard) | `FITQ 2.0 (Container v2)` | — | ⭐ `CUDAXceed` + 전체 6 Dense + 6 MoE 포크 |
| [Muse-Glimmer-1.5-30B-FITQ2-16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-FITQ2-16G-32k) | 표준 (Standard) | `FITQ 2.0 (Container v2)` | — | ⭐ `CUDAXceed` + 전체 6 Dense + 6 MoE 포크 |
| [AX-Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-NVFP4) | 표준 (Standard) | `NVFP4 (Pure QAT GGUF)` | — | ⭐ `CUDAXceed`, `AdaXceed-Dense` · ✅ `HopperXceed-Dense`, `BlackwellXceed-Dense`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win12G-NVFP4-VTQ) | 표준 (Standard) | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `HopperXceed-Dense`, `BlackwellXceed`, `AdaXceed`, `HopperXceed` |
| [BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Win16G-NVFP4-VTQ) | 표준 (Standard) | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `HopperXceed-Dense`, `BlackwellXceed`, `AdaXceed`, `HopperXceed` |
| [VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-3.6bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |
| [VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-4.1bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |
| [VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-VTQ-5.1bpw) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |
| [Muse-Glimmer-1.5-30B-Uncensored-FITQ-3.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-3.5bpw) | Uncensored | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |
| [Muse-Glimmer-1.5-30B-Uncensored-FITQ-4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-4.5bpw) | Uncensored | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |
| [Muse-Glimmer-1.5-30B-Uncensored-FITQ-5.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-5.5bpw) | Uncensored | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |
| [Muse-Glimmer-1.5-30B-Uncensored-FITQ-16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ-16G-32k) | Uncensored | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |
| [Muse-Glimmer-1.5-30B-Uncensored-FITQ2-2.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-2.5bpw) | Uncensored | `FITQ 2.0 (Container v2)` | — | ⭐ `CUDAXceed` + 전체 6 Dense + 6 MoE 포크 |
| [Muse-Glimmer-1.5-30B-Uncensored-FITQ2-4.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-4.5bpw) | Uncensored | `FITQ 2.0 (Container v2)` | — | ⭐ `CUDAXceed` + 전체 6 Dense + 6 MoE 포크 |
| [Muse-Glimmer-1.5-30B-Uncensored-FITQ2-5.5bpw](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-5.5bpw) | Uncensored | `FITQ 2.0 (Container v2)` | — | ⭐ `CUDAXceed` + 전체 6 Dense + 6 MoE 포크 |
| [Muse-Glimmer-1.5-30B-Uncensored-FITQ2-12G-Full](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-12G-Full) | Uncensored | `FITQ 2.0 (Container v2)` | — | ⭐ `CUDAXceed` + 전체 6 Dense + 6 MoE 포크 |
| [Muse-Glimmer-1.5-30B-Uncensored-FITQ2-16G-32k](https://huggingface.co/karwin7664/Muse-Glimmer-1.5-30B-Uncensored-FITQ2-16G-32k) | Uncensored | `FITQ 2.0 (Container v2)` | — | ⭐ `CUDAXceed` + 전체 6 Dense + 6 MoE 포크 |
| [AX-Muse-Glimmer-1.5-30B-Uncensored-NVFP4](https://huggingface.co/karwin7664/AX-Muse-Glimmer-1.5-30B-Uncensored-NVFP4) | Uncensored | `NVFP4 (Pure QAT GGUF)` | — | ⭐ `CUDAXceed`, `AdaXceed-Dense` · ✅ `HopperXceed-Dense`, `BlackwellXceed-Dense`, `AdaXceed`, `HopperXceed`, `BlackwellXceed` |
| [BX-Muse-Glimmer-1.5-30B-Uncensored-Win12G-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win12G-NVFP4-VTQ) | Uncensored | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `HopperXceed-Dense`, `BlackwellXceed`, `AdaXceed`, `HopperXceed` |
| [BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Muse-Glimmer-1.5-30B-Uncensored-Win16G-NVFP4-VTQ) | Uncensored | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `HopperXceed-Dense`, `BlackwellXceed`, `AdaXceed`, `HopperXceed` |
| [VX-Muse-Glimmer-1.5-30B-Uncensored-VTQ](https://huggingface.co/karwin7664/VX-Muse-Glimmer-1.5-30B-Uncensored-VTQ) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |

### 8.2 Gemma-4-31B-it & G4-MeroMero-31B (11)

| Hugging Face 저장소 (`karwin7664`) | 유형 | 포맷 | 크기 (GiB) | 주력 및 호환 Xceed 엔진 |
| :--- | :--- | :--- | ---: | :--- |
| [AX-Gemma-4-31B-it-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-FITQ) | 표준 (Standard) | `FITQ (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |
| [BX-Gemma-4-31B-it-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-NVFP4-VTQ) | 표준 (Standard) | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `HopperXceed-Dense`, `BlackwellXceed`, `AdaXceed`, `HopperXceed` |
| [VX-Gemma-4-31B-it-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-VTQ) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |
| [BX-Gemma-4-31B-Win12G-DFlash-VTQ](https://huggingface.co/karwin7664/BX-Gemma-4-31B-Win12G-DFlash-VTQ) | 표준 (Standard) | `VTQ 1.0 + DFlash (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `HopperXceed-Dense`, `BlackwellXceed`, `AdaXceed`, `HopperXceed` |
| [BX-Gemma-4-31B-Win16G-DFlash-VTQ](https://huggingface.co/karwin7664/BX-Gemma-4-31B-Win16G-DFlash-VTQ) | 표준 (Standard) | `VTQ 1.0 + DFlash (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `HopperXceed-Dense`, `BlackwellXceed`, `AdaXceed`, `HopperXceed` |
| [G4-MeroMero-31B-FITQ-3.25bpw](https://huggingface.co/karwin7664/G4-MeroMero-31B-FITQ-3.25bpw) | 파인튜닝 | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |
| [G4-MeroMero-v2-31B-FITQ-3.25bpw](https://huggingface.co/karwin7664/G4-MeroMero-v2-31B-FITQ-3.25bpw) | 파인튜닝 | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |
| [G4-MeroMero-v2-31B-FITQ-4.5bpw-tp2](https://huggingface.co/karwin7664/G4-MeroMero-v2-31B-FITQ-4.5bpw-tp2) | 파인튜닝 | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |
| [AX-Gemma-4-31B-it-Uncensored-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-31B-it-Uncensored-FITQ) | Uncensored | `FITQ (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |
| [BX-Gemma-4-31B-it-Uncensored-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Gemma-4-31B-it-Uncensored-NVFP4-VTQ) | Uncensored | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `HopperXceed-Dense`, `BlackwellXceed`, `AdaXceed`, `HopperXceed` |
| [VX-Gemma-4-31B-it-Uncensored-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-31B-it-Uncensored-VTQ) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |

### 8.3 Gemma-4-12B-it (7)

| Hugging Face 저장소 (`karwin7664`) | 유형 | 포맷 | 크기 (GiB) | 주력 및 호환 Xceed 엔진 |
| :--- | :--- | :--- | ---: | :--- |
| [AX-Gemma-4-12B-it-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-FITQ) | 표준 (Standard) | `FITQ (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |
| [gemma-4-12B-it-FITQ-sm70-16G-32k](https://huggingface.co/karwin7664/gemma-4-12B-it-FITQ-sm70-16G-32k) | 표준 (Standard) | `FITQ 1.0 (.fitq)` | — | ⭐ `CUDAXceed`, `VoltaXceed-Dense`, `AmpereXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |
| [BX-Gemma-4-12B-it-NVFP4](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-NVFP4) | 표준 (Standard) | `NVFP4 (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `HopperXceed-Dense`, `BlackwellXceed`, `AdaXceed`, `HopperXceed` |
| [VX-Gemma-4-12B-it-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-VTQ) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |
| [AX-Gemma-4-12B-it-Uncensored-FITQ](https://huggingface.co/karwin7664/AX-Gemma-4-12B-it-Uncensored-FITQ) | Uncensored | `FITQ (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |
| [BX-Gemma-4-12B-it-Uncensored-NVFP4](https://huggingface.co/karwin7664/BX-Gemma-4-12B-it-Uncensored-NVFP4) | Uncensored | `NVFP4 (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `HopperXceed-Dense`, `BlackwellXceed`, `AdaXceed`, `HopperXceed` |
| [VX-Gemma-4-12B-it-Uncensored-VTQ](https://huggingface.co/karwin7664/VX-Gemma-4-12B-it-Uncensored-VTQ) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |

### 8.4 Llama-3.3-70B-Instruct (6)

| Hugging Face 저장소 (`karwin7664`) | 유형 | 포맷 | 크기 (GiB) | 주력 및 호환 Xceed 엔진 |
| :--- | :--- | :--- | ---: | :--- |
| [AX-Llama-3.3-70B-Instruct-FITQ](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-FITQ) | 표준 (Standard) | `FITQ (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |
| [BX-Llama-3.3-70B-Instruct-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-NVFP4-VTQ) | 표준 (Standard) | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `HopperXceed-Dense`, `BlackwellXceed`, `AdaXceed`, `HopperXceed` |
| [VX-Llama-3.3-70B-Instruct-VTQ](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-VTQ) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |
| [AX-Llama-3.3-70B-Instruct-Uncensored-FITQ](https://huggingface.co/karwin7664/AX-Llama-3.3-70B-Instruct-Uncensored-FITQ) | Uncensored | `FITQ (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |
| [BX-Llama-3.3-70B-Instruct-Uncensored-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Llama-3.3-70B-Instruct-Uncensored-NVFP4-VTQ) | Uncensored | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `HopperXceed-Dense`, `BlackwellXceed`, `AdaXceed`, `HopperXceed` |
| [VX-Llama-3.3-70B-Instruct-Uncensored-VTQ](https://huggingface.co/karwin7664/VX-Llama-3.3-70B-Instruct-Uncensored-VTQ) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |

### 8.5 Qwen3-32B (6)

| Hugging Face 저장소 (`karwin7664`) | 유형 | 포맷 | 크기 (GiB) | 주력 및 호환 Xceed 엔진 |
| :--- | :--- | :--- | ---: | :--- |
| [AX-Qwen3-32B-FITQ](https://huggingface.co/karwin7664/AX-Qwen3-32B-FITQ) | 표준 (Standard) | `FITQ (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |
| [BX-Qwen3-32B-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Qwen3-32B-NVFP4-VTQ) | 표준 (Standard) | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `HopperXceed-Dense`, `BlackwellXceed`, `AdaXceed`, `HopperXceed` |
| [VX-Qwen3-32B-VTQ](https://huggingface.co/karwin7664/VX-Qwen3-32B-VTQ) | 표준 (Standard) | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |
| [AX-Qwen3-32B-Uncensored-FITQ](https://huggingface.co/karwin7664/AX-Qwen3-32B-Uncensored-FITQ) | Uncensored | `FITQ (GGUF)` | — | ⭐ `CUDAXceed`, `AmpereXceed-Dense`, `VoltaXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |
| [BX-Qwen3-32B-Uncensored-NVFP4-VTQ](https://huggingface.co/karwin7664/BX-Qwen3-32B-Uncensored-NVFP4-VTQ) | Uncensored | `NVFP4 + VTQ 1.0 Hybrid (GGUF)` | — | ⭐ `CUDAXceed`, `BlackwellXceed-Dense` · ✅ `AdaXceed-Dense`, `HopperXceed-Dense`, `BlackwellXceed`, `AdaXceed`, `HopperXceed` |
| [VX-Qwen3-32B-Uncensored-VTQ](https://huggingface.co/karwin7664/VX-Qwen3-32B-Uncensored-VTQ) | Uncensored | `VTQ 1.0 (GGUF)` | — | ⭐ `CUDAXceed`, `VoltaXceed-Dense` · ✅ 전체 6 Dense + 6 MoE 포크 |

---

## 카탈로그 갱신 및 검증

이 4개국어 카탈로그와 52개 GitHub README(`CUDAXceed` + 12개 포크)는 `scripts/sync_hf_catalog.py`로 결정론적 생성되며 Hugging Face 모델 카드와 양방향 동기화됩니다:

```bash
# Refresh directly from Hugging Face API and update CUDAXceed + 12 forks
python scripts/sync_hf_catalog.py --fetch-live --sync-github --cudaxceed-root . --fanout-root ../fanout

# Verify all 52 GitHub READMEs + 4-language docs/MODELS*.md + live Hugging Face model cards
python scripts/sync_hf_catalog.py --fetch-live --verify-github --cudaxceed-root . --fanout-root ../fanout
python scripts/sync_hf_catalog.py --verify-hf
```
