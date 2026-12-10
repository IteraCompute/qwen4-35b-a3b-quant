---
license: cc-by-nc-4.0
base_model: {{SOURCE_MODEL_ID}}
base_model_relation: quantized
library_name: compressed-tensors
pipeline_tag: text-generation
tags:
  - mxfp4
  - ocp-mxfp4
  - fp4
  - compressed-tensors
  - marlin
  - rocm
  - flow-matching
  - flung
  - black-forest-labs
  - iteracompute
---

# flung-8b-MXFP4

**Cross-vendor `compressed-tensors` `OCP MXFP4` (`group_size=32`, E8M0 3-candidate MSE scales) 4-bit quantization of Black Forest Labs' [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}}) (`FlungModel`, `CC-BY-NC-4.0`) by [IteraCompute](https://iteracompute.com/) — reducing total checkpoint footprint from `{{SOURCE_GIB}} GiB` to `{{TOTAL_GIB}} GiB` (`-{{VRAM_SAVINGS_PCT}}%`) at `{{MEAN_SQNR_DB}} dB` mean SQNR while preserving 100% native BF16 on all embedding, flow-velocity, time-embedding, and output-head modules.**

[![NVFP4 Twin](https://img.shields.io/badge/NVFP4_Twin-flung--8b--NVFP4-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/flung-8b-NVFP4)
[![HF Collection](https://img.shields.io/badge/HF_Collection-IteraCompute_NVFP4_%26_MXFP4-087DFF?style=flat-square)](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)
[![GitHub Toolkit](https://img.shields.io/badge/GitHub-Quantization_Toolkit-090D16?style=flat-square)](https://github.com/IteraCompute/qwen4-35b-a3b-quant)

> **License Notice**: Inherited strictly from [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}}) under **`CC-BY-NC-4.0`** (Non-Commercial research & evaluation).

## Quantization Summary (`quantization-run.json`)

| Metric | Value |
| --- | --- |
| Upstream BF16 Base | [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}}) (`{{SOURCE_REVISION_SHORT}}`) |
| Format | `compressed-tensors` `mxfp4-pack-quantized` (OCP MXFP4, `group_size=32`, E8M0 MSE scales) |
| BF16 Source Size | `{{SOURCE_GIB}} GiB` (`{{SOURCE_GB}} GB`) |
| **MXFP4 Export Size** | **`{{TOTAL_GIB}} GiB` (`{{TOTAL_GB}} GB`, `-{{VRAM_SAVINGS_PCT}}%`)** |
| Quantized Transformer Block Matrices (`{{QUANTIZED_MATRICES}}`) | `{{QUANT_SHARDS_GIB}} GiB` (`blocks.0..33`) |
| Protected Native BF16 Subsystems | `{{PROTECTED_BF16_GIB}} GiB` (`embed_table`, `output_head`, `flow_velocity_head`, `time_embed`, `ref_time_embed`, `self_cond_proj`, norms) |
| **Mean Linear Reconstruction SQNR** | **`{{MEAN_SQNR_DB}} dB`** *(min `{{MIN_SQNR_DB}} dB`, ~`{{RMSE_PCT}}%` relative RMSE)* |
| Integrity | `{{OUTPUT_SHARDS}}` shard(s), `{{TOTAL_OUTPUT_TENSORS}}` tensors, verified `SHA256SUMS` |

## 中文说明

**`IteraCompute/flung-8b-MXFP4`** 是 Black Forest Labs 开源流匹配语言模型 [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}})（沿用上游 **`CC-BY-NC-4.0`** 非商用协议，Commit `{{SOURCE_REVISION}}`）的开放标准 **`OCP MXFP4`** 量化版本，平均重建 SQNR **`{{MEAN_SQNR_DB}} dB`**，总权重仅 **`{{TOTAL_GIB}} GiB`（节省 `{{VRAM_SAVINGS_PCT}}%`）**，所有嵌入、时间步与流匹配头部 100% 保持原始 BF16。
