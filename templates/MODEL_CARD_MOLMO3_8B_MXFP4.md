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
  - molmo3
  - allenai
  - multimodal
  - iteracompute
---

# Molmo3-8B-MXFP4

**Cross-vendor `compressed-tensors` `OCP MXFP4` (`group_size=32`, E8M0 3-candidate MSE scales) 4-bit quantization of AllenAI's [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}}) (`Apache-2.0`) by [IteraCompute](https://iteracompute.com/) — reducing total checkpoint footprint from `{{SOURCE_GIB}} GiB` to `{{TOTAL_GIB}} GiB` (`-{{VRAM_SAVINGS_PCT}}%`) at `{{MEAN_SQNR_DB}} dB` mean SQNR for Blackwell, Hopper/Ampere Marlin, and AMD ROCm while preserving 100% native precision on `model.vit.*`, `model.connector.*`, grounding/subpatch heads, `wte`, and `lm_head`.**

[![NVFP4 Twin](https://img.shields.io/badge/NVFP4_Twin-Molmo3--8B--NVFP4-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/Molmo3-8B-NVFP4)
[![HF Collection](https://img.shields.io/badge/HF_Collection-IteraCompute_NVFP4_%26_MXFP4-087DFF?style=flat-square)](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)
[![GitHub Toolkit](https://img.shields.io/badge/GitHub-Quantization_Toolkit-090D16?style=flat-square)](https://github.com/IteraCompute/qwen4-35b-a3b-quant)

## Quantization Summary (`quantization-run.json`)

| Metric | Value |
| --- | --- |
| Upstream Source Base | [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}}) (`{{SOURCE_REVISION_SHORT}}`) |
| Format | `compressed-tensors` `mxfp4-pack-quantized` (OCP MXFP4, `group_size=32`, E8M0 MSE scales) |
| Source Safetensors Size | `{{SOURCE_GIB}} GiB` (`{{SOURCE_GB}} GB`) |
| **MXFP4 Export Size** | **`{{TOTAL_GIB}} GiB` (`{{TOTAL_GB}} GB`, `-{{VRAM_SAVINGS_PCT}}%`)** |
| Quantized LLM Backbone Matrices (`{{QUANTIZED_MATRICES}}`) | `{{QUANT_SHARDS_GIB}} GiB` (`model.transformer.blocks.*`) |
| Protected Native Subsystems | `{{PROTECTED_BF16_GIB}} GiB` (`model.vit.*`, `model.connector.*`, subpatch/mask/location grounding heads, `wte`, `lm_head`, norms) |
| **Mean Linear Reconstruction SQNR** | **`{{MEAN_SQNR_DB}} dB`** *(min `{{MIN_SQNR_DB}} dB`, ~`{{RMSE_PCT}}%` relative RMSE)* |
| Integrity | `{{OUTPUT_SHARDS}}` shard(s), `{{TOTAL_OUTPUT_TENSORS}}` tensors, verified `SHA256SUMS` |

## 中文说明

**`IteraCompute/Molmo3-8B-MXFP4`** 是 AllenAI 开源旗舰多模态模型 [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}})（`Apache-2.0`，Commit `{{SOURCE_REVISION}}`）的开放标准 **`OCP MXFP4`** 量化版本，兼容 NVIDIA Blackwell、RTX 30/40/A100/H100 Marlin 及 AMD ROCm，实测平均 SQNR **`{{MEAN_SQNR_DB}} dB`**，总权重体积降至 **`{{TOTAL_GIB}} GiB`（节省 `{{VRAM_SAVINGS_PCT}}%`）**，视觉与空间定位子模块 100% 保持原生精度。
