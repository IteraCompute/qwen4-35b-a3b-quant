---
license: apache-2.0
base_model: {{SOURCE_MODEL_ID}}
base_model_relation: quantized
library_name: compressed-tensors
pipeline_tag: image-text-to-text
tags:
  - mxfp4
  - ocp-mxfp4
  - fp4
  - compressed-tensors
  - vllm
  - marlin
  - rocm
  - ocr
  - document-ai
  - paddleocr-vl
  - iteracompute
---

# PaddleOCR-VL-1.8-MXFP4

**Cross-vendor `compressed-tensors` `OCP MXFP4` (`group_size=32`, E8M0 3-candidate MSE scales) 4-bit quantization of [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}}) by [IteraCompute](https://iteracompute.com/) — reducing total checkpoint footprint to `{{TOTAL_GIB}} GiB` (`-{{VRAM_SAVINGS_PCT}}%` vs BF16) at `{{MEAN_SQNR_DB}} dB` mean SQNR while preserving 100% native BF16 across `visual.vision_model.*`, `mlp_AR.*`, embeddings, and `lm_head`.**

[![NVFP4 Twin](https://img.shields.io/badge/NVFP4_Twin-PaddleOCR--VL--1.8--NVFP4-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/PaddleOCR-VL-1.8-NVFP4)
[![HF Collection](https://img.shields.io/badge/HF_Collection-IteraCompute_NVFP4_%26_MXFP4-087DFF?style=flat-square)](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)
[![GitHub Toolkit](https://img.shields.io/badge/GitHub-Quantization_Toolkit-090D16?style=flat-square)](https://github.com/IteraCompute/qwen4-35b-a3b-quant)

## Quantization Summary (`quantization-run.json`)

| Metric | Value |
| --- | --- |
| Upstream BF16 Base | [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}}) (`{{SOURCE_REVISION_SHORT}}`) |
| Format | `compressed-tensors` `mxfp4-pack-quantized` (OCP MXFP4, `group_size=32`, E8M0 MSE scales) |
| BF16 Source Size | `{{SOURCE_GIB}} GiB` (`{{SOURCE_GB}} GB`) |
| **MXFP4 Export Size** | **`{{TOTAL_GIB}} GiB` (`{{TOTAL_GB}} GB`, `-{{VRAM_SAVINGS_PCT}}%`)** |
| Quantized Language Matrices (`{{QUANTIZED_MATRICES}}`) | `{{QUANT_SHARDS_GIB}} GiB` |
| Protected Native BF16 Subsystems | `{{PROTECTED_BF16_GIB}} GiB` (`visual.vision_model.*`, `mlp_AR.*`, `embed_tokens`, `lm_head`, norms) |
| **Mean Linear Reconstruction SQNR** | **`{{MEAN_SQNR_DB}} dB`** *(min `{{MIN_SQNR_DB}} dB`, ~`{{RMSE_PCT}}%` relative RMSE)* |
| Integrity | `{{OUTPUT_SHARDS}}` shard(s), `{{TOTAL_OUTPUT_TENSORS}}` tensors, verified `SHA256SUMS` |

## vLLM Quickstart (Blackwell / Marlin / ROCm)

```bash
vllm serve IteraCompute/PaddleOCR-VL-1.8-MXFP4 \
  --quantization compressed-tensors \
  --trust-remote-code
```

## 中文说明

**`IteraCompute/PaddleOCR-VL-1.8-MXFP4`** 是 [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}})（Commit `{{SOURCE_REVISION}}`）的开放标准 **`OCP MXFP4`** 量化版，兼顾 NVIDIA Blackwell、RTX 30/40/A100/H100 Marlin 及 AMD ROCm 跨硬件推理，实测平均 SQNR **`{{MEAN_SQNR_DB}} dB`**，总权重仅 **`{{TOTAL_GIB}} GiB`**，视觉编码器与 `mlp_AR` 投影层 100% 保持原始 BF16。
