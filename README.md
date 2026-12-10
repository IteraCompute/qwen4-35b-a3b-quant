<div align="center">

# IteraCompute Open-Weight Quantization Toolkit — NVFP4 & MXFP4

**Open-source streaming quantization, structural validation, Hub blue-ocean radar, and 1-click Colab notebooks by [IteraCompute](https://iteracompute.com/).**  
**Supports [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B), [`LumineResearch/Lumine2`](https://huggingface.co/LumineResearch/Lumine2), and general dense / hybrid-attention / VLM / MoE models.**

[![HF Collection](https://img.shields.io/badge/HF_Collection-IteraCompute_NVFP4_%26_MXFP4-087DFF?style=flat-square)](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)
[![NVFP4 Weights](https://img.shields.io/badge/Qwen4_NVFP4-24.58_GiB_GPU_|_20.48_dB-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-NVFP4)
[![MXFP4 Weights](https://img.shields.io/badge/Qwen4_MXFP4-23.64_GiB_GPU_|_18.90_dB-0055FF?style=flat-square)](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-MXFP4)
[![Lumine2 NVFP4](https://img.shields.io/badge/Lumine2_NVFP4-8.73_GiB_|_20.47_dB-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/Lumine2-NVFP4)
[![Lumine2 MXFP4](https://img.shields.io/badge/Lumine2_MXFP4-8.53_GiB_|_18.94_dB-0055FF?style=flat-square)](https://huggingface.co/IteraCompute/Lumine2-MXFP4)
[![License](https://img.shields.io/badge/License-Apache_2.0-087DFF?style=flat-square)](LICENSE)

[HF Collection](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775) · [Qwen4 NVFP4](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-NVFP4) · [Qwen4 MXFP4](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-MXFP4) · [Lumine2 NVFP4](https://huggingface.co/IteraCompute/Lumine2-NVFP4) · [Lumine2 MXFP4](https://huggingface.co/IteraCompute/Lumine2-MXFP4) · [中文说明](#中文说明)

</div>

---

## Published Checkpoints & VRAM Comparison

Although named `35B-A3B`, Alibaba's [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (pinned commit `849378c8db0d4537b7c6731738147378729d8920`, Apache 2.0) ships **56.8B total parameters (105.87 GiB / 113.68 GB BF16)** across 33 shards:
- **35B MoE backbone** (40 layers × 256 routed experts = 30,720 expert linear layers, ~3B active per token)
- **20B PLE (Per-Layer N-gram Embedding)** across 128 shards (`38.15 GiB` BF16 — compressed to `19.07 GiB` FP8-E4M3 with exact official scale `0.005126953125`, served from host RAM or NVMe SSD offload)
- **2B MTP / NextN** speculative decoding layer + **27-block Vision Encoder** + **30 Gated DeltaNet** linear-attention layers + **10 QSA** sparse-attention layers (all preserved **byte-for-byte in native BF16**)

| Model / Release | Total Disk Size | GPU-Resident Weights | 20B PLE (RAM / SSD) | GPU VRAM vs BF16 | Mean Expert SQNR | Single 32 GB RTX 5090? |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `Qwen/Qwen4-35B-A3B` *(BF16)* | 105.87 GiB (`113.68 GB`) | **67.69 GiB** | 38.15 GiB *(BF16)* | Baseline | Reference | No |
| `Qwen/Qwen4-35B-A3B-FP8` *(Official FP8)* | 56.07 GiB (`60.20 GB`) | **36.96 GiB** | 19.07 GiB *(FP8)* | -45.4% | Reference | No |
| **[`IteraCompute/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-NVFP4)** | **43.69 GiB** (`46.91 GB`) | **24.58 GiB** | **19.07 GiB** *(FP8)* | **-63.7%** | **20.479 dB** | **Yes** *(~7.4 GiB KV headroom)* |
| **[`IteraCompute/Qwen4-35B-A3B-MXFP4`](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-MXFP4)** | **42.75 GiB** (`45.90 GB`) | **23.64 GiB** | **19.07 GiB** *(FP8)* | **-65.1%** | **18.897 dB** | **Yes** *(~8.4 GiB KV headroom)* |

> All Hugging Face checkpoints are **Public**, passed full structural preflight + `SHA256SUMS` verification (`scripts/validate_artifact.py`), and record full run provenance in `quantization-run.json`. Live GPU throughput and downstream benchmark numbers (GSM8K / LiveCodeBench / tool-calling) are open for community verification and upcoming IteraCompute Blackwell runs.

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

### 6. `IteraCompute/IteraCoder-Adaptive` Family (`0.8B / 2B / 4B` Adaptive-Thinking SWE & Tool-Use Qwen3.5, Apache 2.0)

Trained in-house by IteraCompute via two-stage `LoRA SFT + Monolithic ORPO` ([`github.com/IteraCompute/iteracoder-4b-adaptive`](https://github.com/IteraCompute/iteracoder-4b-adaptive), preserving 100% of `model.visual.*` and `mtp.*` speculative decoding tensors bit-for-bit):

| Model / Release | Safetensors Size | Quantized Linear | Protected BF16 (Vision + MTP + Gates) | VRAM vs BF16 | Mean Linear SQNR | Practical Single-GPU Tier |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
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

---

## Which Format Should You Pick?

- **Pick [`IteraCompute/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-NVFP4)** if you prioritize **maximum weight fidelity (`20.479 dB` SQNR, +1.58 dB over MXFP4)** and run on **NVIDIA Blackwell** GPUs (RTX 5090, RTX PRO 6000, B200/GB200). Uses `group_size=16`, FP8-E4M3 block scales, and shared `gate_proj`/`up_proj` FP32 global scales for vLLM's fused MoE kernels.
- **Pick [`IteraCompute/Qwen4-35B-A3B-MXFP4`](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-MXFP4)** if you want **broadest cross-hardware compatibility** (NVIDIA Blackwell, Hopper/Ampere via vLLM Marlin W4A16, DGX Spark, and AMD MI350X/MI355X ROCm) plus **~1 GiB extra VRAM headroom** (`23.64 GiB` GPU weights). Uses open OCP MXFP4 (`group_size=32`, E8M0 scales via per-block 3-candidate MSE search).

---

## Why Streaming Pure-PyTorch Quantization?

During development on Google Colab High-RAM runtimes (`8 vCPU`, `51 GB RAM`, `226 GB disk`, zero CUDA required), standard multi-process CPU tools thrashed cores and skipped PLE quantization. Our streaming scripts (`scripts/quantize_nvfp4_ct.py` and `scripts/quantize_mxfp4_ct.py`):
- Process **1 MoE layer at a time** (peak host RAM **~3.5 GB** instead of 32+ GB),
- Unfold fused BF16 `gate_up_proj [256, 1024, 2048]` and `down_proj [256, 2048, 512]` into vLLM `compressed-tensors` per-expert layouts,
- Support **`--streaming-hf`** mode (only ~48 GiB peak disk when local SSD is small),
- Quantize all 128 PLE shards to official bit-exact FP8-E4M3 (`weight_scale = 0.005126953125`), and
- Complete a full 56.8B-parameter model in **~25–40 minutes** on 8 CPU cores.

We also keep full CUDA GPU recipes (`recipes/nvfp4_experts_local_hessian.yaml`, `scripts/quantize_nvfp4.py`, `scripts/quantize_ple_fp8.py`, `scripts/quantize_mxfp4.py`) for NVIDIA Model Optimizer W4A4 calibration and AutoRound GPU runs.

---

## Repository Layout

```text
scripts/
  common.py                             # Pinned Qwen4 SHA, ModelOpt commit, protected layer lists
  quantize_universal_ct.py              # Universal streaming NVFP4 & MXFP4 (compressed-tensors) quantizer
  hf_radar_and_maintain.py              # Daily HF blue-ocean model radar, org auditor & Colab scaffolder
  quantize_nvfp4_ct.py                  # Streaming CPU/TPU NVFP4 (compressed-tensors W4A16) + FP8 PLE quantizer
  quantize_mxfp4_ct.py                  # Streaming CPU/TPU MXFP4 (compressed-tensors W4A16, E8M0 MSE) + FP8 PLE quantizer
  quantize_nvfp4.py                     # NVIDIA Model Optimizer W4A4 local_hessian PTQ runner (CUDA GPU)
  quantize_ple_fp8.py                   # Streaming in-place FP8-E4M3 quantizer for ModelOpt exports
  quantize_mxfp4.py                     # Intel AutoRound GPU MXFP4 runner
  validate_artifact.py                  # Multi-profile safetensors/index/fused-scale validator + SHA256SUMS
  eval_smoke.py                         # Bilingual math, coding & tool-call OpenAI API smoke evaluator
recipes/
  nvfp4_experts_local_hessian.yaml      # Self-contained ModelOpt NVFP4 W4A4 local_hessian recipe
  nvfp4_experts_layerwise_export.yaml   # Resumable per-layer export ModelOpt recipe
notebooks/
  05_colab_cellgemma_e4b_nvfp4_mxfp4.ipynb # 1-click Colab notebook for google/cellgemma-e4b NVFP4 & MXFP4
  04_colab_lumine2_nvfp4_mxfp4.ipynb    # Proven Colab notebook for LumineResearch/Lumine2 NVFP4 & MXFP4
  03_colab_qwen4_35b_a3b_tpu_both.ipynb # Proven Colab High-RAM / TPU notebook for Qwen4-35B-A3B NVFP4 & MXFP4
  01_colab_qwen4_35b_a3b_nvfp4.ipynb    # Colab H100/G4 notebook for ModelOpt W4A4 calibration
  02_colab_qwen4_35b_a3b_mxfp4.ipynb    # Colab GPU notebook for AutoRound MXFP4
templates/
  MODEL_CARD_{NVFP4,MXFP4}.md           # Published Qwen4-35B-A3B Hugging Face Model Cards
  MODEL_CARD_LUMINE2_{NVFP4,MXFP4}.md   # Published LumineResearch/Lumine2 Hugging Face Model Cards
  MODEL_CARD_CELLGEMMA_E4B_{NVFP4,MXFP4}.md # Google CellGemma-E4B Hugging Face Model Cards
  ORG_PROFILE_README.md                 # IteraCompute Hugging Face Organization Profile Card
docs/
  RELEASE.md                            # End-to-end runbook & release checklist
tests/
  test_toolkit.py                       # 14 offline unit & integration tests
```

---

## Quick Start: Reproduce from Scratch

### Run Locally or on Any Linux Machine (No GPU Needed)
```bash
git clone https://github.com/IteraCompute/qwen4-35b-a3b-quant.git
cd qwen4-35b-a3b-quant
pip install "huggingface_hub>=1.29.0" "transformers>=5.26.0" "compressed-tensors>=0.9.0" "safetensors>=0.5.0" torch tiktoken pyyaml

# Streaming NVFP4 (~48 GiB peak disk, ~3.5 GiB RAM)
python -u scripts/quantize_nvfp4_ct.py --streaming-hf --output-dir ./exports/nvfp4
python -u scripts/validate_artifact.py ./exports/nvfp4 --format nvfp4_ct

# Streaming MXFP4 (~48 GiB peak disk, ~3.5 GiB RAM)
python -u scripts/quantize_mxfp4_ct.py --streaming-hf --output-dir ./exports/mxfp4
python -u scripts/validate_artifact.py ./exports/mxfp4 --format mxfp4
```

### Run Offline Unit Tests
```bash
pip install pytest pyyaml
pytest -q
```

---

## 中文说明

本项目是 [IteraCompute](https://iteracompute.com/) 开源的 **多模型 `NVFP4` & `OCP MXFP4` (`compressed-tensors`) 混合精度流式量化工具仓**，已在 Hugging Face 公开发布多套通过全量结构校验与 `SHA256SUMS` 核验的量化权重（官方合集：[NVFP4 & MXFP4 Open-Weight Quantizations](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)）：

- **[`IteraCompute/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-NVFP4)** & **[`MXFP4`](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-MXFP4)**：GPU 常驻权重 **24.58 GiB / 23.64 GiB**（较 BF16 直降 **63.7% / 65.1%**），专家平均 SQNR **`20.479 dB / 18.897 dB`**，单卡 32 GB RTX 5090 即可部署。
- **[`IteraCompute/Lumine2-NVFP4`](https://huggingface.co/IteraCompute/Lumine2-NVFP4)** & **[`MXFP4`](https://huggingface.co/IteraCompute/Lumine2-MXFP4)**：权重从 `17.98 GiB` 压缩至 **8.73 GiB / 8.53 GiB**（直降 **51.5% / 52.6%**），主干线性层平均 SQNR **`20.469 dB / 18.936 dB`**，27 层视觉编码器、24 层 Gated DeltaNet 状态衰减门控（SASH 记忆）与 MTP 投机解码层 100% 保留原始 BF16。
- **[`IteraCompute/cellgemma-e4b-NVFP4`](https://huggingface.co/IteraCompute/cellgemma-e4b-NVFP4)** & **[`MXFP4`](https://huggingface.co/IteraCompute/cellgemma-e4b-MXFP4)**：总权重从 `14.40 GiB` 压缩至 **9.19 GiB / 9.08 GiB**（激活计算层从 `7.11 GiB` 压缩至 **2.04 GiB / 1.93 GiB**，直降 **71.3% / 72.9%**），平均 SQNR **`20.465 dB / 18.931 dB`**，28.2 万基因词表、逐层 PLE 查找表与全部 13 组二阶段 `decoders/*` 100% 原样保留。
- **[`IteraCompute/MiniCPM5-15B-A2.5B-NVFP4`](https://huggingface.co/IteraCompute/MiniCPM5-15B-A2.5B-NVFP4)** & **[`MXFP4`](https://huggingface.co/IteraCompute/MiniCPM5-15B-A2.5B-MXFP4)**（全网首发 `MXFP4`）：权重从 `27.95 GiB` 直降至 **9.69 GiB / 9.29 GiB**（直降 **65.3% / 66.8%**），12,963 个专家/FFN 矩阵实测平均 SQNR **`20.447 dB / 18.985 dB`**，28 层 512K 门控注意力、27 层共享专家与预取路由器 100% 保留原始 BF16/FP32。
- **[`IteraCompute/Unlimited-SVG-NVFP4`](https://huggingface.co/IteraCompute/Unlimited-SVG-NVFP4)** & **[`MXFP4`](https://huggingface.co/IteraCompute/Unlimited-SVG-MXFP4)**（全网首发 `NVFP4` & `MXFP4`）：权重从 `6.21 GiB` 压缩至 **2.94 GiB / 2.87 GiB**（直降 **52.7% / 53.9%**），2,115 个专家/FFN 矩阵实测平均 SQNR **`20.441 dB / 18.981 dB`**，完整 DeepEncoder（CLIP-L-14 + SAM-ViT-B + MlpProjector）、12 层自注意力、11 层共享专家与路由门控 100% 保留原始 BF16。

---

## License

Toolkit code is released under [Apache 2.0](LICENSE). Upstream model weights and tokenizer files belong to Alibaba Qwen under Apache 2.0. Independent community project by [IteraCompute](https://iteracompute.com/), unaffiliated with Qwen, NVIDIA, or Intel.
