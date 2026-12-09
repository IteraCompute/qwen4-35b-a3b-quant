---
license: apache-2.0
base_model: {{SOURCE_MODEL_ID}}
base_model_relation: quantized
library_name: compressed-tensors
pipeline_tag: text-generation
tags:
  - nvfp4
  - fp4
  - compressed-tensors
  - vllm
  - blackwell
  - qwen3
  - multilingual
  - openeurollm
  - iteracompute
---

# prelude-base-NVFP4

**Production `compressed-tensors` `NVFP4` (`group_size=16`, shared fused vLLM global scales) 4-bit quantization of [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}}) (`Qwen3ForCausalLM`, Apache-2.0) by [IteraCompute](https://iteracompute.com/) — reducing total checkpoint footprint from `{{SOURCE_GIB}} GiB` to `{{TOTAL_GIB}} GiB` (`-{{VRAM_SAVINGS_PCT}}%`) at `{{MEAN_SQNR_DB}} dB` mean SQNR while keeping embeddings, `lm_head`, and norms in native BF16.**

[![MXFP4 Twin](https://img.shields.io/badge/OCP_MXFP4_Twin-prelude--base--MXFP4-0055FF?style=flat-square)](https://huggingface.co/IteraCompute/prelude-base-MXFP4)
[![HF Collection](https://img.shields.io/badge/HF_Collection-IteraCompute_NVFP4_%26_MXFP4-087DFF?style=flat-square)](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)
[![GitHub Toolkit](https://img.shields.io/badge/GitHub-Quantization_Toolkit-090D16?style=flat-square)](https://github.com/IteraCompute/qwen4-35b-a3b-quant)

## Quantization Summary (`quantization-run.json`)

| Metric | Value |
| --- | --- |
| Upstream BF16 Base | [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}}) (`{{SOURCE_REVISION_SHORT}}`) |
| Format | `compressed-tensors` `nvfp4-pack-quantized` (W4A16, `group_size=16`, FP8-E4M3 block scales + shared FP32 global scales) |
| BF16 Source Size | `{{SOURCE_GIB}} GiB` (`{{SOURCE_GB}} GB`) |
| **NVFP4 Export Size** | **`{{TOTAL_GIB}} GiB` (`{{TOTAL_GB}} GB`, `-{{VRAM_SAVINGS_PCT}}%`)** |
| Quantized Transformer Matrices (`{{QUANTIZED_MATRICES}}`) | `{{QUANT_SHARDS_GIB}} GiB` |
| Protected Native BF16 Subsystems | `{{PROTECTED_BF16_GIB}} GiB` (`embed_tokens`, `lm_head`, norms) |
| **Mean Linear Reconstruction SQNR** | **`{{MEAN_SQNR_DB}} dB`** *(min `{{MIN_SQNR_DB}} dB`, ~`{{RMSE_PCT}}%` relative RMSE)* |
| Integrity | `{{OUTPUT_SHARDS}}` shard(s), `{{TOTAL_OUTPUT_TENSORS}}` tensors, verified `SHA256SUMS` |

## vLLM Quickstart

```bash
vllm serve IteraCompute/prelude-base-NVFP4 \
  --quantization compressed-tensors \
  --max-model-len 32768
```

## 中文说明

**`IteraCompute/prelude-base-NVFP4`** 是 OpenEuroLLM 开源多语言基座 [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}})（`Qwen3` 架构，`Apache-2.0`，Commit `{{SOURCE_REVISION}}`）的 `compressed-tensors` **`NVFP4`** 4-bit 量化版本。全部 `{{QUANTIZED_MATRICES}}` 个 Transformer 线性层平均重建 SQNR 达 **`{{MEAN_SQNR_DB}} dB`**，总权重由 `{{SOURCE_GIB}} GiB` 压缩至 **`{{TOTAL_GIB}} GiB`（节省 `{{VRAM_SAVINGS_PCT}}%`）**，可在 8–12 GB 显存单卡直接部署。
