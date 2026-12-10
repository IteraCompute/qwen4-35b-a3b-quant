---
license: apache-2.0
base_model: {{SOURCE_MODEL_ID}}
base_model_relation: quantized
library_name: compressed-tensors
pipeline_tag: text-generation
language:
  - en
  - zh
tags:
  - mxfp4
  - ocp-mxfp4
  - fp4
  - compressed-tensors
  - vllm
  - marlin
  - rocm
  - nanbeige
  - reasoning
  - iteracompute
---

# Nanbeige4.3-3B-MXFP4

**Cross-vendor `compressed-tensors` `OCP MXFP4` (`group_size=32`, E8M0 3-candidate MSE scales) 4-bit quantization of [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}}) (`Apache-2.0`) by [IteraCompute](https://iteracompute.com/) — reducing total checkpoint size from `{{SOURCE_GIB}} GiB` to `{{TOTAL_GIB}} GiB` (`-{{VRAM_SAVINGS_PCT}}%`) at `{{MEAN_SQNR_DB}} dB` mean SQNR for NVIDIA Blackwell, Hopper/Ampere Marlin, and AMD ROCm.**

[![NVFP4 Twin](https://img.shields.io/badge/NVFP4_Twin-Nanbeige4.3--3B--NVFP4-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/Nanbeige4.3-3B-NVFP4)
[![HF Collection](https://img.shields.io/badge/HF_Collection-IteraCompute_NVFP4_%26_MXFP4-087DFF?style=flat-square)](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)
[![GitHub Toolkit](https://img.shields.io/badge/GitHub-Quantization_Toolkit-090D16?style=flat-square)](https://github.com/IteraCompute/qwen4-35b-a3b-quant)

## Quantization Summary (`quantization-run.json`)

| Metric | Value |
| --- | --- |
| Upstream BF16 Base | [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}}) (`{{SOURCE_REVISION_SHORT}}`) |
| Format | `compressed-tensors` `mxfp4-pack-quantized` (OCP MXFP4, `group_size=32`, E8M0 MSE scales) |
| BF16 Source Size | `{{SOURCE_GIB}} GiB` (`{{SOURCE_GB}} GB`) |
| **MXFP4 Export Size** | **`{{TOTAL_GIB}} GiB` (`{{TOTAL_GB}} GB`, `-{{VRAM_SAVINGS_PCT}}%`)** |
| Quantized Transformer Matrices (`{{QUANTIZED_MATRICES}}`) | `{{QUANT_SHARDS_GIB}} GiB` |
| Protected Native BF16 Subsystems | `{{PROTECTED_BF16_GIB}} GiB` (`embed_tokens`, `lm_head`, norms) |
| **Mean Linear Reconstruction SQNR** | **`{{MEAN_SQNR_DB}} dB`** *(min `{{MIN_SQNR_DB}} dB`, ~`{{RMSE_PCT}}%` relative RMSE)* |
| Integrity | `{{OUTPUT_SHARDS}}` shard(s), `{{TOTAL_OUTPUT_TENSORS}}` tensors, verified `SHA256SUMS` |

## vLLM Quickstart (Blackwell / Marlin / ROCm)

```bash
vllm serve IteraCompute/Nanbeige4.3-3B-MXFP4 \
  --quantization compressed-tensors \
  --trust-remote-code
```

## 中文说明

**`IteraCompute/Nanbeige4.3-3B-MXFP4`** 是 [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}})（`Apache-2.0`，Commit `{{SOURCE_REVISION}}`）的开放标准 **`OCP MXFP4`** 量化版本，兼顾 NVIDIA Blackwell、RTX 30/40/A100/H100 Marlin 及 AMD ROCm 部署，实测平均 SQNR **`{{MEAN_SQNR_DB}} dB`**，权重仅 **`{{TOTAL_GIB}} GiB`（节省 `{{VRAM_SAVINGS_PCT}}%`）**。
