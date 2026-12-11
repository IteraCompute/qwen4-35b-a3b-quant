<div align="center">

<p align="center">
  <a href="https://iteracompute.com">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/IteraCompute/.github/main/assets/brand/iteracompute-wordmark-dark.svg">
      <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/IteraCompute/.github/main/assets/brand/iteracompute-wordmark-light.svg">
      <img alt="IteraCompute" src="https://raw.githubusercontent.com/IteraCompute/.github/main/assets/brand/iteracompute-wordmark-light.svg" width="250">
    </picture>
  </a>
</p>

# Open-Weight Quantization Toolkit — NVFP4 & OCP MXFP4

**Reproducible streaming `compressed-tensors` `NVFP4` & `OCP MXFP4` quantization, structural preflight validation, Hugging Face blue-ocean radar, and 1-click Colab notebooks by [IteraCompute](https://iteracompute.com/).**  
**Powering `37` public verified checkpoints across `15` model families: Qwen4-35B-A3B · SOV-Omni-1-Mini · Cohere Transcribe 2.0 · Unlimited-OCR-2 · MiniCPM5-15B-A2.5B · Lumine2 · CellGemma-E4B · Unlimited-SVG · granite-docling-v2-2b · IteraCoder (0.8B/2B/4B/9B) · PaddleOCR-VL-1.8 · prelude-base · Nanbeige4.3-3B · flung-8b · Molmo3-8B**

[![CI](https://github.com/IteraCompute/qwen4-35b-a3b-quant/actions/workflows/ci.yml/badge.svg)](https://github.com/IteraCompute/qwen4-35b-a3b-quant/actions/workflows/ci.yml)
[![HF Collection](https://img.shields.io/badge/HF_Collection-37_FP4_Checkpoints-F59E0B?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)
[![IteraCoder Family](https://img.shields.io/badge/IteraCoder_Family-0.8B_%2F_2B_%2F_4B_%2F_9B-6366F1?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/collections/IteraCompute/iteracoder-adaptive-release-family-08b-2b-4b-6b18fca94c0b2c3f98c28deb)
[![Formats](https://img.shields.io/badge/Formats-NVFP4_%2B_OCP_MXFP4-087DFF?style=flat-square)](#which-format-should-you-pick)
[![License](https://img.shields.io/badge/Toolkit_License-Apache_2.0-090D16?style=flat-square)](LICENSE)

[Master Catalog](#published-checkpoints--vram-comparison) · [Format Guide](#which-format-should-you-pick) · [Streaming Architecture](#why-streaming-pure-pytorch-quantization) · [Repository Layout](#repository-layout) · [Quick Start](#quick-start-reproduce-from-scratch) · [中文说明](#中文说明)

</div>

---

## Highlights

- **37 Verified Public Checkpoints Across 15 Architectures:** Covers Sparse MoE (`Qwen4-35B-A3B`, `MiniCPM5-15B-A2.5B`, `Unlimited-OCR-2`, `Unlimited-SVG`), Audio-Native Voice & ASR (`SOV-Omni-1-Mini`, `Cohere Transcribe 2.0`), Multimodal VLM, Document OCR & Grounding (`Lumine2`, `Molmo3-8B`, `granite-docling-v2-2b`, `PaddleOCR-VL-1.8`), First-Party Adaptive Coding Agents (`IteraCoder-Adaptive` `0.8B / 2B / 4B / 9B`), Single-Cell Perturbation Bio-LLM (`cellgemma-e4b`), Multilingual Base (`prelude-base`), Compact Reasoning (`Nanbeige4.3-3B`), and Flow-Matching (`flung-8b`).
- **100% Native BF16 Protection on Sensitive Subsystems:** Automatically protects embeddings, `lm_head`, LayerNorms/RMSNorms, attention & Gated-DeltaNet recurrent state gates, MoE routers & shared experts, Whisper `audio_tower` & SwiGLU audio projectors, Vision Encoders / `DeepEncoder` / `mlp_AR` / ViT connectors, `mtp.*` speculative decoding heads, and flow-matching time/velocity heads.
- **vLLM Fused-Scale Alignment & Verifiable Provenance:** Shares exact FP32 `weight_global_scale` across co-fused projections (`gate_proj`/`up_proj`, `q_proj`/`k_proj`/`v_proj`, `in_proj_qkv`/`in_proj_z`), records per-layer reconstruction **SQNR (dB)** in `quantization-run.json`, and verifies every shard with `scripts/validate_artifact.py` + `SHA256SUMS`.
- **CUDA-Accelerated & Low-RAM Streaming CPU Paths:** Quantizes 56.8B-parameter MoE checkpoints in **~3.5 GB host RAM** (no GPU required) or accelerates dense/VLM waves on a single Colab GPU.

---

## Published Checkpoints & VRAM Comparison

> All Hugging Face checkpoints are **Public**, passed full structural preflight + `SHA256SUMS` verification (`scripts/validate_artifact.py`), and ship full provenance in `quantization-run.json`. Browse the complete curated catalog in our [NVFP4 & MXFP4 Open-Weight Quantizations Collection](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775).

### 1. `Qwen/Qwen4-35B-A3B` (56.8B Total / 35B MoE + 20B PLE + 2B MTP + 27-Block Vision, Apache 2.0)

Although named `35B-A3B`, Alibaba's [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (pinned commit `849378c8db0d4537b7c6731738147378729d8920`, Apache 2.0) ships **56.8B total parameters (105.87 GiB / 113.68 GB BF16)** across 33 shards:
- **35B MoE backbone** (40 layers × 256 routed experts = 30,720 expert linear layers, ~3B active per token)
- **20B PLE (Per-Layer N-gram Embedding)** across 128 shards (`38.15 GiB` BF16 compressed to `19.07 GiB` FP8-E4M3 with exact official scale `0.005126953125`, served from host RAM or NVMe SSD offload)
- **2B MTP / NextN** speculative decoding layer + **27-block Vision Encoder** + **30 Gated DeltaNet** linear-attention layers + **10 QSA** sparse-attention layers (all preserved **byte-for-byte in native BF16**)

| Model / Release | Total Disk Size | GPU-Resident Weights | 20B PLE (RAM / SSD) | GPU VRAM vs BF16 | Mean Expert SQNR | Single 32 GB RTX 5090? |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `Qwen/Qwen4-35B-A3B` *(BF16)* | 105.87 GiB (`113.68 GB`) | **67.69 GiB** | 38.15 GiB *(BF16)* | Baseline | Reference | No |
| `Qwen/Qwen4-35B-A3B-FP8` *(Official FP8)* | 56.07 GiB (`60.20 GB`) | **36.96 GiB** | 19.07 GiB *(FP8)* | -45.4% | Reference | No |
| **[`IteraCompute/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-NVFP4)** | **43.69 GiB** (`46.91 GB`) | **24.58 GiB** | **19.07 GiB** *(FP8)* | **-63.7%** | **20.479 dB** | **Yes** *(~7.4 GiB KV headroom)* |
| **[`IteraCompute/Qwen4-35B-A3B-MXFP4`](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-MXFP4)** | **42.75 GiB** (`45.90 GB`) | **23.64 GiB** | **19.07 GiB** *(FP8)* | **-65.1%** | **18.897 dB** | **Yes** *(~8.4 GiB KV headroom)* |

### 2. `LumineResearch/Lumine2` (9.65B Real-Time Multimodal AAA Game / Desktop Agent, Apache 2.0)

Built from pinned commit `64536d015fde3c5b519b05b314ada4c64beb646f` of [`LumineResearch/Lumine2`](https://huggingface.co/LumineResearch/Lumine2) (`Qwen3_5ForConditionalGeneration`), preserving **100% native BF16** across all 27 Vision Encoder blocks, 24 Gated DeltaNet recurrent state-decay gates (for multi-hour SASH memory), `embed_tokens`, `lm_head`, and the MTP speculative decoding head:

| Model / Release | Safetensors Size | Quantized Linear | Protected BF16 | VRAM vs BF16 | Mean Linear SQNR | Practical Single-GPU Tier |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `LumineResearch/Lumine2` *(BF16)* | 17.98 GiB (`19.31 GB`) | — | 17.98 GiB | Baseline | Reference | 24–32 GB *(tight co-gaming)* |
| **[`IteraCompute/Lumine2-NVFP4`](https://huggingface.co/IteraCompute/Lumine2-NVFP4)** | **8.73 GiB** (`9.37 GB`) | **3.62 GiB** | **5.11 GiB** | **-51.5%** | **20.469 dB** | **12–16 GB Dedicated · 24–32 GB Co-Gaming** |
| **[`IteraCompute/Lumine2-MXFP4`](https://huggingface.co/IteraCompute/Lumine2-MXFP4)** | **8.53 GiB** (`9.15 GB`) | **3.42 GiB** | **5.11 GiB** | **-52.6%** | **18.936 dB** | **Blackwell W4A4 · RTX 30/40 Marlin · ROCm** |

### 3. `google/cellgemma-e4b` (Google DeepMind Single-Cell Perturbation Gemma 4 E4B, Apache 2.0)

Built from pinned commit `6212145e0131d3744171739ea5232afc6aaa7c76` of [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) (`Gemma4ForCausalLM`), compressing all 258 active Transformer matrices by **71.3%–72.9%** while preserving **100% native BF16** across the 282K gene-extended embeddings, Per-Layer Embedding lookup table (`embed_tokens_per_layer`), and all 13 pretrained Stage-2 `ExpressionDecoder` (`decoders/*`) submodels:

| Model / Release | Safetensors Size | Active Linear | Protected BF16 (Gene + PLE) | Total vs BF16 | Mean Linear SQNR | Practical Single-GPU Tier |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `google/cellgemma-e4b` *(BF16)* | 14.40 GiB (`15.46 GB`) | 7.11 GiB | 7.29 GiB | Baseline | Reference | 24 GB+ GPU |
| **[`IteraCompute/cellgemma-e4b-NVFP4`](https://huggingface.co/IteraCompute/cellgemma-e4b-NVFP4)** | **9.19 GiB** (`9.87 GB`) | **2.04 GiB** *(-71.3%)* | **7.15 GiB** | **-36.2%** | **20.465 dB** | **12–16 GB+ NVIDIA Blackwell** |
| **[`IteraCompute/cellgemma-e4b-MXFP4`](https://huggingface.co/IteraCompute/cellgemma-e4b-MXFP4)** | **9.08 GiB** (`9.75 GB`) | **1.93 GiB** *(-72.9%)* | **7.15 GiB** | **-37.0%** | **18.931 dB** | **Blackwell W4A4 · RTX 30/40 Marlin · ROCm** |

### 4. `openbmb/MiniCPM5-15B-A2.5B` (IMO/CMO Gold-Medal 15B Sparse MoE Agent, Apache 2.0)

Built from pinned commit `7fb38b9e63b56bf2bf9558a961bccca65fc2d2b6` of [`openbmb/MiniCPM5-15B-A2.5B`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) (`MiniCPM5MoEForCausalLM`), quantizing all 12,963 FFN / routed-expert matrices while preserving **100% native BF16/FP32** across all 28 Gated-Attention 512K layers (`use_gated_attention=true`), 27 Shared Experts, 27 Prefetch-Trained MoE Routers (`e_score_correction_bias`), `embed_tokens`, and `lm_head`:

| Model / Release | Safetensors Size | Quantized Experts | Protected BF16/FP32 | VRAM vs BF16 | Mean Expert SQNR | Practical Single-GPU Tier |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `openbmb/MiniCPM5-15B-A2.5B` *(BF16)* | 27.95 GiB (`30.01 GB`) | — | 27.95 GiB | Baseline | Reference | 1× 48 GB *(won't fit 16/24 GB)* |
| **[`IteraCompute/MiniCPM5-15B-A2.5B-NVFP4`](https://huggingface.co/IteraCompute/MiniCPM5-15B-A2.5B-NVFP4)** | **9.69 GiB** (`10.40 GB`) | **7.15 GiB** | **2.54 GiB** | **-65.3%** | **20.447 dB** | **1× 16 GB / 24 GB NVIDIA Blackwell** |
| **[`IteraCompute/MiniCPM5-15B-A2.5B-MXFP4`](https://huggingface.co/IteraCompute/MiniCPM5-15B-A2.5B-MXFP4)** | **9.29 GiB** (`9.98 GB`) | **6.75 GiB** | **2.54 GiB** | **-66.8%** | **18.985 dB** | **1× 12–16 GB+ (Blackwell / Marlin / ROCm)** |

### 5. `baidu/Unlimited-SVG` (2048×2048 Image-to-SVG Multimodal MoE, ~0.5B Active, MIT)

Built from pinned commit `b639846504cd82058351bd2db65da17c4a848b6c` of [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) (`UnlimitedSVGForCausalLM` / `DeepseekOCRForCausalLM`), quantizing all 2,115 FFN / routed-expert matrices while preserving **100% native BF16** across the entire DeepEncoder (`vision_model` CLIP-L-14 + `sam_model` SAM-ViT-B + `projector`), all 12 `self_attn` blocks, 11 Shared Experts, 11 MoE Routers, `embed_tokens`, and `lm_head`:

| Model / Release | Safetensors Size | Quantized MoE/FFN | Protected BF16 | VRAM vs BF16 | Mean MoE SQNR | Practical Single-GPU Tier |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `baidu/Unlimited-SVG` *(BF16)* | 6.21 GiB (`6.67 GB`) | — | 6.21 GiB | Baseline | Reference | 1× 12–16 GB+ *(with 32K KV cache)* |
| **[`IteraCompute/Unlimited-SVG-NVFP4`](https://huggingface.co/IteraCompute/Unlimited-SVG-NVFP4)** | **2.94 GiB** (`3.15 GB`) | **1.28 GiB** | **1.65 GiB** | **-52.7%** | **20.441 dB** | **1× 6–8 GB+ NVIDIA Blackwell** |
| **[`IteraCompute/Unlimited-SVG-MXFP4`](https://huggingface.co/IteraCompute/Unlimited-SVG-MXFP4)** | **2.87 GiB** (`3.08 GB`) | **1.21 GiB** | **1.65 GiB** | **-53.9%** | **18.981 dB** | **1× 4–8 GB+ (Blackwell / Marlin / ROCm)** |

### 6. `IteraCompute/IteraCoder-Adaptive` Family (`0.8B / 2B / 4B / 9B` Adaptive-Thinking SWE & Tool-Use Qwen3.5, Apache 2.0)

Trained in-house by IteraCompute via two-stage `LoRA SFT + Monolithic ORPO` ([`github.com/IteraCompute/iteracoder-4b-adaptive`](https://github.com/IteraCompute/iteracoder-4b-adaptive), preserving 100% of `model.visual.*` and `mtp.*` speculative decoding tensors bit-for-bit):

| Model / Release | Safetensors Size | Quantized Linear | Protected BF16 (Vision + MTP + Gates) | VRAM vs BF16 | Mean Linear SQNR | Practical Single-GPU Tier |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **[`IteraCompute/IteraCoder-9B-Adaptive-NVFP4`](https://huggingface.co/IteraCompute/IteraCoder-9B-Adaptive-NVFP4)** | **8.73 GiB** (`9.37 GB`) | **3.62 GiB** | **5.11 GiB** | **-51.5%** | **20.470 dB** | **1× 12–16 GB+ NVIDIA Blackwell** |
| **[`IteraCompute/IteraCoder-9B-Adaptive-MXFP4`](https://huggingface.co/IteraCompute/IteraCoder-9B-Adaptive-MXFP4)** | **8.53 GiB** (`9.16 GB`) | **3.42 GiB** | **5.11 GiB** | **-52.6%** | **18.935 dB** | **1× 12–16 GB+ (Blackwell / Marlin / ROCm)** |
| **[`IteraCompute/IteraCoder-4B-Adaptive-NVFP4`](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive-NVFP4)** | **3.91 GiB** (`4.20 GB`) | **1.87 GiB** | **2.04 GiB** | **-55.0%** | **20.456 dB** | **1× 8 GB+ NVIDIA Blackwell** |
| **[`IteraCompute/IteraCoder-4B-Adaptive-MXFP4`](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive-MXFP4)** | **3.80 GiB** (`4.08 GB`) | **1.76 GiB** | **2.04 GiB** | **-56.2%** | **18.974 dB** | **1× 8 GB+ (Blackwell / Marlin / ROCm)** |
| **[`IteraCompute/IteraCoder-2B-Adaptive-NVFP4`](https://huggingface.co/IteraCompute/IteraCoder-2B-Adaptive-NVFP4)** | **2.40 GiB** (`2.58 GB`) | **0.72 GiB** | **1.68 GiB** | **-43.4%** | **20.490 dB** | **1× 4–6 GB+ Laptop / Edge Blackwell** |
| **[`IteraCompute/IteraCoder-2B-Adaptive-MXFP4`](https://huggingface.co/IteraCompute/IteraCoder-2B-Adaptive-MXFP4)** | **2.36 GiB** (`2.53 GB`) | **0.68 GiB** | **1.68 GiB** | **-44.3%** | **18.875 dB** | **1× 4–6 GB+ (Blackwell / Marlin / ROCm)** |
| **[`IteraCompute/IteraCoder-0.8B-Adaptive-NVFP4`](https://huggingface.co/IteraCompute/IteraCoder-0.8B-Adaptive-NVFP4)** | **0.96 GiB** (`1.03 GB`) | **0.26 GiB** | **0.70 GiB** | **-40.9%** | **20.476 dB** | **1× 2–4 GB+ Sub-1 GiB Edge GPU** |
| **[`IteraCompute/IteraCoder-0.8B-Adaptive-MXFP4`](https://huggingface.co/IteraCompute/IteraCoder-0.8B-Adaptive-MXFP4)** | **0.95 GiB** (`1.02 GB`) | **0.25 GiB** | **0.70 GiB** | **-41.8%** | **18.917 dB** | **1× 2–4 GB+ Sub-1 GiB Edge GPU** |

### 7. `PaddlePaddle/PaddleOCR-VL-1.8` & `openeurollm/prelude-base` (Blue-Ocean OCR VLM & Multilingual Qwen3-9B, Apache 2.0)

| Model / Release | Upstream Base | Safetensors Size | Protected BF16 | VRAM vs BF16 | Mean Linear SQNR | Practical Single-GPU Tier |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **[`IteraCompute/PaddleOCR-VL-1.8-NVFP4`](https://huggingface.co/IteraCompute/PaddleOCR-VL-1.8-NVFP4)** | [`PaddlePaddle/PaddleOCR-VL-1.8`](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) (`1.79 GiB`) | **1.44 GiB** | **1.31 GiB** *(Vision + `mlp_AR`)* | **-19.1%** | **20.472 dB** | **1× 4–6 GB+ Edge / OCR Server** |
| **[`IteraCompute/PaddleOCR-VL-1.8-MXFP4`](https://huggingface.co/IteraCompute/PaddleOCR-VL-1.8-MXFP4)** | [`PaddlePaddle/PaddleOCR-VL-1.8`](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) (`1.79 GiB`) | **1.44 GiB** | **1.31 GiB** *(Vision + `mlp_AR`)* | **-19.5%** | **18.927 dB** | **1× 4–6 GB+ (Blackwell / Marlin / ROCm)** |
| **[`IteraCompute/prelude-base-NVFP4`](https://huggingface.co/IteraCompute/prelude-base-NVFP4)** | [`openeurollm/prelude-base`](https://huggingface.co/openeurollm/prelude-base) (`16.94 GiB`) | **7.64 GiB** | **4.00 GiB** *(Embed + Head)* | **-54.9%** | **20.448 dB** | **1× 12 GB+ NVIDIA Blackwell** |
| **[`IteraCompute/prelude-base-MXFP4`](https://huggingface.co/IteraCompute/prelude-base-MXFP4)** | [`openeurollm/prelude-base`](https://huggingface.co/openeurollm/prelude-base) (`16.94 GiB`) | **7.44 GiB** | **4.00 GiB** *(Embed + Head)* | **-56.1%** | **19.007 dB** | **1× 10–12 GB+ (Blackwell / Marlin / ROCm)** |

### 8. `Nanbeige/Nanbeige4.3-3B`, `black-forest-labs/flung-8b`, & `allenai/Molmo3-8B` (CUDA-Accelerated Wave 3)

| Model / Release | Upstream Base | Safetensors Size | Protected Native Precision | VRAM vs Base | Mean Linear SQNR | Practical Single-GPU Tier |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **[`IteraCompute/Nanbeige4.3-3B-NVFP4`](https://huggingface.co/IteraCompute/Nanbeige4.3-3B-NVFP4)** | [`Nanbeige/Nanbeige4.3-3B`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) (`7.77 GiB`) | **3.55 GiB** | **1.90 GiB** *(Embed + Head)* | **-54.3%** | **20.446 dB** | **1× 6–8 GB+ NVIDIA Blackwell** |
| **[`IteraCompute/Nanbeige4.3-3B-MXFP4`](https://huggingface.co/IteraCompute/Nanbeige4.3-3B-MXFP4)** | [`Nanbeige/Nanbeige4.3-3B`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) (`7.77 GiB`) | **3.46 GiB** | **1.90 GiB** *(Embed + Head)* | **-55.5%** | **18.986 dB** | **1× 4–8 GB+ (Blackwell / Marlin / ROCm)** |
| **[`IteraCompute/flung-8b-NVFP4`](https://huggingface.co/IteraCompute/flung-8b-NVFP4)** | [`black-forest-labs/flung-8b`](https://huggingface.co/black-forest-labs/flung-8b) (`16.82 GiB`, `CC-BY-NC-4.0`) | **6.28 GiB** | **2.15 GiB** *(Flow + Time + Head)* | **-62.7%** | **20.502 dB** | **1× 8–12 GB+ NVIDIA Blackwell** |
| **[`IteraCompute/flung-8b-MXFP4`](https://huggingface.co/IteraCompute/flung-8b-MXFP4)** | [`black-forest-labs/flung-8b`](https://huggingface.co/black-forest-labs/flung-8b) (`16.82 GiB`, `CC-BY-NC-4.0`) | **6.05 GiB** | **2.15 GiB** *(Flow + Time + Head)* | **-64.0%** | **18.831 dB** | **1× 8–12 GB+ (Blackwell / Marlin / ROCm)** |
| **[`IteraCompute/Molmo3-8B-NVFP4`](https://huggingface.co/IteraCompute/Molmo3-8B-NVFP4)** | [`allenai/Molmo3-8B`](https://huggingface.co/allenai/Molmo3-8B) (`32.39 GiB`) | **10.16 GiB** | **6.52 GiB** *(ViT + Connector + Grounding)* | **-68.7%** | **20.466 dB** | **1× 16 GB+ NVIDIA Blackwell** |
| **[`IteraCompute/Molmo3-8B-MXFP4`](https://huggingface.co/IteraCompute/Molmo3-8B-MXFP4)** | [`allenai/Molmo3-8B`](https://huggingface.co/allenai/Molmo3-8B) (`32.39 GiB`) | **9.95 GiB** | **6.52 GiB** *(ViT + Connector + Grounding)* | **-69.3%** | **18.920 dB** | **1× 12–16 GB+ (Blackwell / Marlin / ROCm)** |

### 9. `salesforce-sovereign-intelligence/SOV-Omni-1-Mini` (31.4B Audio-Native Voice Agent: Whisper `large-v3-turbo` + Gemma 4 31B, Apache 2.0)

Built from pinned commit `7afe5258479f60e3a1f00d44070fd8ced82f3bb4` of [`salesforce-sovereign-intelligence/SOV-Omni-1-Mini`](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini) (`UltravoxModel`), compressing all 410 Gemma 4 31B backbone linear matrices (with `attention_k_eq_v=true` fused global scale alignment) while preserving **100% native BF16** across all 32 Whisper `large-v3-turbo` encoder layers (`audio_tower.*`), the 8× stacking SwiGLU audio projector (`multi_modal_projector.*`), tied 262K embeddings, companion `router/head.safetensors`, and `cookbook/*`:

| Model / Release | Safetensors Size | Quantized Linear | Protected BF16 (Audio + Projector + Embed) | VRAM vs BF16 | Mean Linear SQNR | Practical Single-GPU Tier |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `salesforce-sovereign-intelligence/SOV-Omni-1-Mini` *(BF16)* | 58.46 GiB (`62.78 GB`) | — | 58.46 GiB | Baseline | Reference | 1× 80 GB H100 / H200 |
| **[`IteraCompute/SOV-Omni-1-Mini-NVFP4`](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-NVFP4)** | **19.26 GiB** (`20.68 GB`) | **15.34 GiB** | **3.91 GiB** | **-67.1%** | **20.472 dB** | **1× 24–32 GB NVIDIA Blackwell (RTX 5090 / PRO 6000)** |
| **[`IteraCompute/SOV-Omni-1-Mini-MXFP4`](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-MXFP4)** | **18.40 GiB** (`19.76 GB`) | **14.49 GiB** | **3.91 GiB** | **-68.5%** | **18.938 dB** | **1× 24–32 GB (Blackwell / Marlin / ROCm)** |

### 10. `ibm-granite/granite-docling-v2-2b` (12-Language Document-to-DocLang VLM with 3-Head MTP, Apache 2.0)

Built from pinned commit `1188de9c73d1944d15bbd03ea8691fffe9d1ac09` of [`ibm-granite/granite-docling-v2-2b`](https://huggingface.co/ibm-granite/granite-docling-v2-2b) (`GraniteDoclingForConditionalGeneration`), quantizing all 72 Granite text-backbone FFN matrices while preserving **100% native BF16** across the 27-layer Vision Encoder + DeepStack Mergers (`model.vision_model.*`), all 24 `self_attn` blocks, all 3 MTP speculative decoding heads (`mtp.layers.0..2.*`), and 133.8K embeddings / `lm_head`:

| Model / Release | Safetensors Size | Quantized FFN | Protected BF16 (Vision + Attn + 3-MTP + Embed) | VRAM vs BF16 | Mean FFN SQNR | Practical Single-GPU Tier |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `ibm-granite/granite-docling-v2-2b` *(BF16)* | 5.00 GiB (`5.37 GB`) | — | 5.00 GiB | Baseline | Reference | 1× 8–16 GB+ *(tight at high batch)* |
| **[`IteraCompute/granite-docling-v2-2b-NVFP4`](https://huggingface.co/IteraCompute/granite-docling-v2-2b-NVFP4)** | **3.38 GiB** (`3.63 GB`) | **0.63 GiB** | **2.75 GiB** | **-32.4%** | **20.466 dB** | **1× 6–8 GB+ NVIDIA Blackwell** |
| **[`IteraCompute/granite-docling-v2-2b-MXFP4`](https://huggingface.co/IteraCompute/granite-docling-v2-2b-MXFP4)** | **3.35 GiB** (`3.59 GB`) | **0.60 GiB** | **2.75 GiB** | **-33.1%** | **19.029 dB** | **1× 4–8 GB+ (Blackwell / Marlin / ROCm)** |

### 11. `CohereLabs/cohere-transcribe-2.0` (2B 14-Language FastConformer ASR, Apache 2.0)

Built from pinned commit `48365bd792a8542f8a833ee468c261106a9dc80d` of [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0), compressing all 568 FastConformer encoder and autoregressive decoder linear matrices while preserving **100% native BF16** on `encoder.pre_encode.*`, `token_embedding`, `aux_ctc.*`, and `encoder_bridge` (excluding upstream `fp8_scales.safetensors` companion metadata):

| Model / Release | Safetensors Size | Quantized Matrices | VRAM vs BF16 | Mean Linear SQNR | Practical Single-GPU Tier |
| --- | ---: | ---: | ---: | ---: | --- |
| `CohereLabs/cohere-transcribe-2.0` *(BF16)* | 4.00 GiB (`4.29 GB`) | — | Baseline | Reference | 1× 8 GB+ GPU |
| **[`IteraCompute/cohere-transcribe-2.0-NVFP4`](https://huggingface.co/IteraCompute/cohere-transcribe-2.0-NVFP4)** | **1.50 GiB** (`1.61 GB`) | **568** | **-62.4%** | **20.446 dB** | **1× 4 GB+ NVIDIA Blackwell** |
| **[`IteraCompute/cohere-transcribe-2.0-MXFP4`](https://huggingface.co/IteraCompute/cohere-transcribe-2.0-MXFP4)** | **1.45 GiB** (`1.56 GB`) | **568** | **-63.8%** | **18.975 dB** | **1× 4 GB+ (Blackwell / Marlin / ROCm)** |

### 12. `baidu/Unlimited-OCR-2` (Document OCR Multimodal MoE with SR-SWA / DASH Attention, MIT)

Built from pinned commit `cb16b920ec2249c4b280f3aa67942e00b5099122` of [`baidu/Unlimited-OCR-2`](https://huggingface.co/baidu/Unlimited-OCR-2), quantizing all 2,115 MoE/FFN matrices while preserving **100% native BF16** across DeepEncoder (`vision_model`, `sam_model`, `projector`), SR-SWA/DASH `self_attn` projections (`--protect-attention`), MoE routers, shared experts, `embed_tokens`, and `lm_head`:

| Model / Release | Safetensors Size | Quantized MoE/FFN | VRAM vs BF16 | Mean MoE SQNR | Practical Single-GPU Tier |
| --- | ---: | ---: | ---: | ---: | --- |
| `baidu/Unlimited-OCR-2` *(BF16)* | 6.23 GiB (`6.69 GB`) | — | Baseline | Reference | 1× 12–16 GB+ |
| **[`IteraCompute/Unlimited-OCR-2-NVFP4`](https://huggingface.co/IteraCompute/Unlimited-OCR-2-NVFP4)** | **2.95 GiB** (`3.17 GB`) | **2,115** | **-52.6%** | **20.399 dB** | **1× 4–8 GB+ NVIDIA Blackwell** |
| **[`IteraCompute/Unlimited-OCR-2-MXFP4`](https://huggingface.co/IteraCompute/Unlimited-OCR-2-MXFP4)** | **2.88 GiB** (`3.09 GB`) | **2,115** | **-53.8%** | **19.373 dB** | **1× 4–8 GB+ (Blackwell / Marlin / ROCm)** |

---

## Which Format Should You Pick?

| Priority | Format | Technical Spec | Best Hardware Targets |
| --- | --- | --- | --- |
| **Maximum 4-bit weight fidelity** | **`NVFP4`** (`group_size=16`) | E2M1 weights + FP8-E4M3 block scales + shared FP32 fused global scales (`~20.45–20.50 dB` SQNR, `+1.5 dB` over MXFP4) | **NVIDIA Blackwell** (RTX 5060 Ti / 5070 / 5080 / 5090, RTX PRO 6000, B200 / GB200) |
| **Broadest cross-vendor compatibility & lowest VRAM** | **`OCP MXFP4`** (`group_size=32`) | E2M1 weights + per-block 3-candidate E8M0 MSE scales (`~18.83–19.01 dB` SQNR) | **NVIDIA Blackwell**, **RTX 30/40 & A100/H100 (vLLM Marlin W4A16)**, DGX Spark, **AMD Instinct ROCm** |

---

## Why Streaming Pure-PyTorch Quantization?

During development on Google Colab High-RAM runtimes (`8 vCPU`, `51 GB RAM`, `226 GB disk`, zero CUDA required) and single-GPU Colab sessions, standard multi-process tools thrashed cores and skipped specialized subsystems like PLE tables or multimodal projectors. Our streaming quantizers (`scripts/quantize_universal_ct.py`, `scripts/quantize_nvfp4_ct.py`, and `scripts/quantize_mxfp4_ct.py`):
- Process **1 shard / MoE layer at a time** (peak host RAM **~3.5 GB** instead of 32+ GB),
- Auto-accelerate on CUDA GPUs when available while preserving bit-equivalent fallback on CPU/TPU,
- Unfold fused BF16 MoE weights (`gate_up_proj`, `down_proj`) into vLLM `compressed-tensors` per-expert layouts,
- Support **`--streaming-hf`** mode (only ~48 GiB peak disk for 56.8B Qwen4 when local SSD is limited),
- Quantize all 128 Qwen4 PLE shards to official bit-exact FP8-E4M3 (`weight_scale = 0.005126953125`), and
- Complete a full 56.8B-parameter model in **~25–40 minutes** on 8 CPU cores (or 3B–9B dense/VLM models in minutes on CUDA).

We also maintain full CUDA GPU calibration recipes (`recipes/nvfp4_experts_local_hessian.yaml`, `scripts/quantize_nvfp4.py`, `scripts/quantize_ple_fp8.py`, `scripts/quantize_mxfp4.py`) for NVIDIA Model Optimizer W4A4 and Intel AutoRound runs.

---

## Repository Layout

```text
scripts/
  common.py                                 # Pinned SHAs, ModelOpt commit, protected layer rules
  quantize_universal_ct.py                  # Universal streaming NVFP4 & MXFP4 quantizer (CUDA + CPU)
  hf_radar_and_maintain.py                  # Daily HF blue-ocean radar, org auditor & Colab scaffolder
  quantize_nvfp4_ct.py                      # Streaming Qwen4 NVFP4 (compressed-tensors W4A16) + FP8 PLE
  quantize_mxfp4_ct.py                      # Streaming Qwen4 MXFP4 (compressed-tensors E8M0 MSE) + FP8 PLE
  quantize_nvfp4.py                         # NVIDIA Model Optimizer W4A4 local_hessian PTQ runner
  quantize_ple_fp8.py                       # Streaming in-place FP8-E4M3 quantizer for ModelOpt exports
  quantize_mxfp4.py                         # Intel AutoRound GPU MXFP4 runner
  validate_artifact.py                      # Multi-profile safetensors/index/fused-scale validator + SHA256SUMS
  eval_smoke.py                             # Bilingual math, coding & tool-call OpenAI API smoke evaluator
recipes/
  nvfp4_experts_local_hessian.yaml          # Self-contained ModelOpt NVFP4 W4A4 local_hessian recipe
  nvfp4_experts_layerwise_export.yaml       # Resumable per-layer export ModelOpt recipe
notebooks/
  01_colab_qwen4_35b_a3b_nvfp4.ipynb        # Colab H100/G4 notebook for ModelOpt W4A4 calibration
  02_colab_qwen4_35b_a3b_mxfp4.ipynb        # Colab GPU notebook for AutoRound MXFP4
  03_colab_qwen4_35b_a3b_tpu_both.ipynb     # Proven Colab High-RAM / TPU notebook for Qwen4 NVFP4 & MXFP4
  04_colab_lumine2_nvfp4_mxfp4.ipynb        # 1-click Colab notebook for LumineResearch/Lumine2
  05_colab_cellgemma_e4b_nvfp4_mxfp4.ipynb  # 1-click Colab notebook for google/cellgemma-e4b
  06_colab_sico_gui_4b_nvfp4_mxfp4.ipynb    # 1-click Colab scaffold for GUI-agent VLM quantization
  07_colab_minicpm5_15b_a2_5b_nvfp4_mxfp4.ipynb # 1-click Colab notebook for openbmb/MiniCPM5-15B-A2.5B
  08_colab_unlimited_svg_nvfp4_mxfp4.ipynb  # 1-click Colab notebook for baidu/Unlimited-SVG
  09_colab_sov_omni_1_mini_nvfp4_mxfp4.ipynb # 1-click Colab notebook for Salesforce SOV-Omni-1-Mini
  10_colab_granite_docling_v2_2b_nvfp4_mxfp4.ipynb # 1-click Colab notebook for IBM granite-docling-v2-2b
  11_colab_cohere_transcribe_2_0_nvfp4_mxfp4.ipynb # 1-click Colab notebook for CohereLabs/cohere-transcribe-2.0
  12_colab_unlimited_ocr_2_nvfp4_mxfp4.ipynb # 1-click Colab notebook for baidu/Unlimited-OCR-2
templates/
  MODEL_CARD_{NVFP4,MXFP4}.md               # Qwen4-35B-A3B HF Model Cards
  MODEL_CARD_<MODEL>_{NVFP4,MXFP4}.md       # Model Card templates for Lumine2, CellGemma, MiniCPM5,
                                            # Unlimited-SVG, Unlimited-OCR-2, SOV-Omni-1-Mini,
                                            # cohere-transcribe-2.0, granite-docling-v2-2b,
                                            # PaddleOCR-VL-1.8, prelude-base, Nanbeige4.3-3B, flung-8b,
                                            # Molmo3-8B, and SICO-GUI-4B
  ORG_PROFILE_README.md                     # IteraCompute Hugging Face Organization Profile Card
docs/
  RELEASE.md                                # End-to-end runbook & release checklist
tests/
  test_toolkit.py                           # Offline unit & integration tests
```

---

## Quick Start: Reproduce from Scratch

### 1. Universal Quantization (Any Dense, Hybrid-Attention, VLM, or MoE Model)

```bash
git clone https://github.com/IteraCompute/qwen4-35b-a3b-quant.git
cd qwen4-35b-a3b-quant
pip install "huggingface_hub>=1.29.0" "transformers>=5.26.0" "compressed-tensors>=0.9.0" "safetensors>=0.5.0" torch tiktoken pyyaml

# Quantize any supported Hugging Face model to NVFP4 or OCP MXFP4 (auto-uses CUDA if present)
python -u scripts/quantize_universal_ct.py \
  --model-id Nanbeige/Nanbeige4.3-3B \
  --revision e46ac262e4e8baad8ac4c34ea96e49ab4d3a81de \
  --format nvfp4 \
  --output-dir ./exports/nanbeige43-nvfp4
python -u scripts/validate_artifact.py ./exports/nanbeige43-nvfp4 --format nvfp4_ct
```

### 2. Streaming Qwen4-35B-A3B Quantization (No GPU Needed)

```bash
# Streaming NVFP4 (~48 GiB peak disk, ~3.5 GiB host RAM)
python -u scripts/quantize_nvfp4_ct.py --streaming-hf --output-dir ./exports/nvfp4
python -u scripts/validate_artifact.py ./exports/nvfp4 --format nvfp4_ct

# Streaming MXFP4 (~48 GiB peak disk, ~3.5 GiB host RAM)
python -u scripts/quantize_mxfp4_ct.py --streaming-hf --output-dir ./exports/mxfp4
python -u scripts/validate_artifact.py ./exports/mxfp4 --format mxfp4
```

### 3. Run Offline Unit Tests

```bash
pip install pytest pyyaml
pytest -q
```

---

## 中文说明

本项目是 [IteraCompute](https://iteracompute.com/) 开源的 **多模型 `NVFP4` & `OCP MXFP4`（`compressed-tensors`）混合精度流式量化与验证工具仓**，已在 Hugging Face 公开发布 **`37` 套**通过全量结构预检与 `SHA256SUMS` 核验的量化权重（官方合集：[NVFP4 & MXFP4 Open-Weight Quantizations](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)）：

- **[`IteraCompute/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-NVFP4)** & **[`MXFP4`](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-MXFP4)**：GPU 常驻权重 **24.58 / 23.64 GiB**（较 BF16 直降 **63.7% / 65.1%**），专家平均 SQNR **`20.479 / 18.897 dB`**，单卡 32 GB RTX 5090 即可部署。
- **[`IteraCompute/MiniCPM5-15B-A2.5B-NVFP4`](https://huggingface.co/IteraCompute/MiniCPM5-15B-A2.5B-NVFP4)** & **[`MXFP4`](https://huggingface.co/IteraCompute/MiniCPM5-15B-A2.5B-MXFP4)**：权重从 `27.95 GiB` 直降至 **9.69 / 9.29 GiB**（直降 **65.3% / 66.8%**），12,963 个专家/FFN 矩阵平均 SQNR **`20.447 / 18.985 dB`**，28 层 512K 门控注意力、27 层共享专家与路由器 100% 保留原生 BF16/FP32。
- **[`IteraCompute/Lumine2-NVFP4`](https://huggingface.co/IteraCompute/Lumine2-NVFP4)** & **[`MXFP4`](https://huggingface.co/IteraCompute/Lumine2-MXFP4)**：权重从 `17.98 GiB` 压缩至 **8.73 / 8.53 GiB**（直降 **51.5% / 52.6%**），平均 SQNR **`20.469 / 18.936 dB`**，27 层视觉编码器、24 层 DeltaNet 状态门控与 MTP 投机解码层 100% 保留原生 BF16。
- **[`IteraCompute/cellgemma-e4b-NVFP4`](https://huggingface.co/IteraCompute/cellgemma-e4b-NVFP4)** & **[`MXFP4`](https://huggingface.co/IteraCompute/cellgemma-e4b-MXFP4)**：总权重降至 **9.19 / 9.08 GiB**（激活计算层直降 **71.3% / 72.9%**），平均 SQNR **`20.465 / 18.931 dB`**，28.2 万基因词表、PLE 查找表与 13 组 `decoders/*` 100% 原样保留。
- **[`IteraCompute/Unlimited-SVG-NVFP4`](https://huggingface.co/IteraCompute/Unlimited-SVG-NVFP4)** & **[`MXFP4`](https://huggingface.co/IteraCompute/Unlimited-SVG-MXFP4)**：权重降至 **2.94 / 2.87 GiB**（直降 **52.7% / 53.9%**），平均 SQNR **`20.441 / 18.981 dB`**，完整 DeepEncoder（CLIP-L-14 + SAM-ViT-B + MlpProjector）与 12 层自注意力 100% 保留 BF16。
- **[`IteraCompute/IteraCoder-Adaptive`](https://huggingface.co/collections/IteraCompute/iteracoder-adaptive-release-family-08b-2b-4b-6b18fca94c0b2c3f98c28deb)**（`9B / 4B / 2B / 0.8B` `NVFP4 & MXFP4`）：自研自适应思考代码/工具调用家族，体积降至 **8.73 / 8.53 GiB（9B）**、**3.91 / 3.80 GiB（4B）**、**2.40 / 2.36 GiB（2B）**、**0.96 / 0.95 GiB（0.8B）**，全部视觉与 MTP 投机解码层 100% 保留原生 BF16。
- **[`IteraCompute/PaddleOCR-VL-1.8-NVFP4`](https://huggingface.co/IteraCompute/PaddleOCR-VL-1.8-NVFP4)** & **[`MXFP4`](https://huggingface.co/IteraCompute/PaddleOCR-VL-1.8-MXFP4)** / **[`prelude-base-NVFP4`](https://huggingface.co/IteraCompute/prelude-base-NVFP4)** & **[`MXFP4`](https://huggingface.co/IteraCompute/prelude-base-MXFP4)**：文档 OCR 多模态模型（**1.44 GiB**，保护视觉与 `mlp_AR`）及 OpenEuroLLM 9B 多语言基座（**7.64 / 7.44 GiB**，节省 **54.9% / 56.1%**）。
- **[`IteraCompute/Nanbeige4.3-3B`](https://huggingface.co/IteraCompute/Nanbeige4.3-3B-NVFP4)** · **[`flung-8b`](https://huggingface.co/IteraCompute/flung-8b-NVFP4)** · **[`Molmo3-8B`](https://huggingface.co/IteraCompute/Molmo3-8B-NVFP4)**（Wave 3）：轻量推理（**3.55 / 3.46 GiB**）、流匹配模型（**6.28 / 6.05 GiB**，沿用 `CC-BY-NC-4.0`）与多模态空间定位模型（**10.16 / 9.95 GiB**，直降 **68.7% / 69.3%**）。
- **[`IteraCompute/SOV-Omni-1-Mini-NVFP4`](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-NVFP4)** & **[`MXFP4`](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-MXFP4)**（全网首发 `NVFP4` & `MXFP4`）：Salesforce `31.4B` 端到端语音 Agent 模型从 `58.46 GiB`（原需 80 GB H100/H200）直降至 **19.26 / 18.40 GiB**（节省 **67.1% / 68.5%**），平均 SQNR **`20.472 / 18.938 dB`**，32 层 Whisper `large-v3-turbo` 音频编码器、SwiGLU 投影层与 262K 共享词表 100% 保留原生 BF16，单张 24–32 GB 显卡即可部署。
- **[`IteraCompute/granite-docling-v2-2b-NVFP4`](https://huggingface.co/IteraCompute/granite-docling-v2-2b-NVFP4)** & **[`MXFP4`](https://huggingface.co/IteraCompute/granite-docling-v2-2b-MXFP4)**（全网首批 vLLM `compressed-tensors`）：IBM 12 语种文档解析转 DocLang 模型从 `5.00 GiB` 压缩至 **3.38 / 3.35 GiB**（节省 **32.4% / 33.1%**），平均 SQNR **`20.466 / 19.029 dB`**，27 层视觉编码器 + DeepStack 融合器、24 层文本自注意力与全部 3 层 MTP 投机解码头 100% 保留原生 BF16。
- **[`IteraCompute/cohere-transcribe-2.0-NVFP4`](https://huggingface.co/IteraCompute/cohere-transcribe-2.0-NVFP4)** & **[`MXFP4`](https://huggingface.co/IteraCompute/cohere-transcribe-2.0-MXFP4)**（14 语种 FastConformer 语音识别）：从 `4.00 GiB` 压缩至 **1.50 / 1.45 GiB**（节省 **62.4% / 63.8%**），568 个编码器/解码器线性层平均 SQNR **`20.446 / 18.975 dB`**，`pre_encode`、`token_embedding`、`aux_ctc` 与 `encoder_bridge` 100% 保留原生 BF16。
- **[`IteraCompute/Unlimited-OCR-2-NVFP4`](https://huggingface.co/IteraCompute/Unlimited-OCR-2-NVFP4)** & **[`MXFP4`](https://huggingface.co/IteraCompute/Unlimited-OCR-2-MXFP4)**（多模态文档 OCR MoE，`MIT`）：从 `6.23 GiB` 压缩至 **2.95 / 2.88 GiB**（节省 **52.6% / 53.8%**），2,115 个专家/FFN 矩阵平均 SQNR **`20.399 / 19.373 dB`**，DeepEncoder、SR-SWA/DASH 注意力与路由器 100% 保留原生 BF16。

---

## License

Toolkit code is released under [Apache 2.0](LICENSE). Upstream model weights, tokenizers, and companion submodels retain their respective original licenses (`Apache-2.0` for Qwen, Salesforce SOV-Omni-1-Mini, CohereLabs Transcribe 2.0, IBM Granite Docling V2, LumineResearch, Google CellGemma, OpenBMB MiniCPM5, PaddlePaddle, OpenEuroLLM, Nanbeige, AllenAI Molmo3, and IteraCoder; `MIT` for Baidu Unlimited-SVG and Unlimited-OCR-2; `CC-BY-NC-4.0` non-commercial for Black Forest Labs `flung-8b`).

---

<div align="center">

Maintained by **[IteraCompute](https://iteracompute.com/)** · [Hugging Face Organization](https://huggingface.co/IteraCompute) · [NVFP4 & MXFP4 Collection](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775) · [IteraCoder Family](https://github.com/IteraCompute/iteracoder-4b-adaptive)  
<sub>Independent open-source quantization project by IteraCompute, unaffiliated with upstream model labs, NVIDIA, or AMD.</sub>

</div>
