---
license: apache-2.0
base_model: {{SOURCE_MODEL_ID}}
base_model_relation: quantized
library_name: compressed-tensors
pipeline_tag: image-text-to-text
tags:
  - nvfp4
  - fp4
  - compressed-tensors
  - vllm
  - blackwell
  - ocr
  - document-ai
  - paddleocr-vl
  - iteracompute
---

# PaddleOCR-VL-1.8-NVFP4

**Production `compressed-tensors` `NVFP4` (`group_size=16`, shared fused vLLM global scales) 4-bit quantization of [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}}) by [IteraCompute](https://iteracompute.com/) — reducing total checkpoint footprint to `{{TOTAL_GIB}} GiB` (`-{{VRAM_SAVINGS_PCT}}%` vs BF16) at `{{MEAN_SQNR_DB}} dB` mean SQNR while preserving 100% native BF16 across the entire `visual.vision_model.*` encoder, `mlp_AR.*` multimodal projector, embeddings, and `lm_head`.**

[![MXFP4 Twin](https://img.shields.io/badge/OCP_MXFP4_Twin-PaddleOCR--VL--1.8--MXFP4-0055FF?style=flat-square)](https://huggingface.co/IteraCompute/PaddleOCR-VL-1.8-MXFP4)
[![HF Collection](https://img.shields.io/badge/HF_Collection-IteraCompute_NVFP4_%26_MXFP4-087DFF?style=flat-square)](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)
[![GitHub Toolkit](https://img.shields.io/badge/GitHub-Quantization_Toolkit-090D16?style=flat-square)](https://github.com/IteraCompute/qwen4-35b-a3b-quant)

## Quantization Summary (`quantization-run.json`)

| Metric | Value |
| --- | --- |
| Upstream BF16 Base | [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}}) (`{{SOURCE_REVISION_SHORT}}`) |
| Format | `compressed-tensors` `nvfp4-pack-quantized` (W4A16, `group_size=16`, FP8-E4M3 block scales + shared FP32 global scales) |
| BF16 Source Size | `{{SOURCE_GIB}} GiB` (`{{SOURCE_GB}} GB`) |
| **NVFP4 Export Size** | **`{{TOTAL_GIB}} GiB` (`{{TOTAL_GB}} GB`, `-{{VRAM_SAVINGS_PCT}}%`)** |
| Quantized Language Matrices (`{{QUANTIZED_MATRICES}}`) | `{{QUANT_SHARDS_GIB}} GiB` |
| Protected Native BF16 Subsystems | `{{PROTECTED_BF16_GIB}} GiB` (`visual.vision_model.*`, `mlp_AR.*`, `embed_tokens`, `lm_head`, norms) |
| **Mean Linear Reconstruction SQNR** | **`{{MEAN_SQNR_DB}} dB`** *(min `{{MIN_SQNR_DB}} dB`, ~`{{RMSE_PCT}}%` relative RMSE)* |
| Integrity | `{{OUTPUT_SHARDS}}` shard(s), `{{TOTAL_OUTPUT_TENSORS}}` tensors, verified `SHA256SUMS` |

## vLLM Quickstart

```bash
vllm serve IteraCompute/PaddleOCR-VL-1.8-NVFP4 \
  --quantization compressed-tensors \
  --trust-remote-code
```

## 中文说明

**`IteraCompute/PaddleOCR-VL-1.8-NVFP4`** 是 [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}})（Commit `{{SOURCE_REVISION}}`）的 `compressed-tensors` **`NVFP4`** 量化版本，语言解码器全部 `{{QUANTIZED_MATRICES}}` 个线性层量化平均信噪比达 **`{{MEAN_SQNR_DB}} dB`**，完整视觉编码器（`visual.vision_model.*`）、多模态投影层（`mlp_AR.*`）、词嵌入与输出头 **100% 保持原生 BF16**，总权重体积仅 **`{{TOTAL_GIB}} GiB`**，适合高并发文档 OCR 与边缘显卡部署。
