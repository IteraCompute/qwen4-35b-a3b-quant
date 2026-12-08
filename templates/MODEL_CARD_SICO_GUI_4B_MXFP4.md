---
license: mit
base_model: microsoft/Sico-GUI-4B
base_model_relation: quantized
library_name: vllm
pipeline_tag: image-text-to-text
language:
  - en
  - zh
tags:
  - qwen3_5
  - mxfp4
  - marlin
  - rtx-5090
  - rocm
  - compressed-tensors
  - quantized
  - w4a16
  - vllm
  - iteracompute
---

<div align="center">

# Sico-GUI-4B — MXFP4 Mixed-Precision

**vLLM-ready `MXFP4` (`compressed-tensors`) build of [`microsoft/Sico-GUI-4B`](https://huggingface.co/microsoft/Sico-GUI-4B) by [IteraCompute](https://iteracompute.com/).**  
**{{VRAM_SAVINGS_PCT}}% lower weight footprint ({{SOURCE_GIB}} GiB → {{TOTAL_GIB}} GiB) · {{MEAN_SQNR_DB_2}} dB mean SQNR · 100% BF16 protected embeddings, norms, vision & MTP**

[![Weights](https://img.shields.io/badge/Weights-{{TOTAL_GIB}}_GiB-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/Sico-GUI-4B-MXFP4)
[![VRAM Savings](https://img.shields.io/badge/VRAM--{{VRAM_SAVINGS_PCT}}%25_vs_BF16-090D16?style=flat-square)](#memory--fidelity-summary)
[![SQNR](https://img.shields.io/badge/Mean_SQNR-{{MEAN_SQNR_DB}}_dB-0055FF?style=flat-square)](#memory--fidelity-summary)
[![License](https://img.shields.io/badge/License-mit-087DFF?style=flat-square)](https://huggingface.co/microsoft/Sico-GUI-4B)

</div>

---

## Memory & Fidelity Summary

| Checkpoint | Safetensors Size | VRAM vs BF16 | Mean Linear SQNR | Format |
| --- | ---: | ---: | ---: | --- |
| [`microsoft/Sico-GUI-4B`](https://huggingface.co/microsoft/Sico-GUI-4B) *(BF16)* | {{SOURCE_GIB}} GiB (`{{SOURCE_GB}} GB`) | Baseline | Reference | BF16 |
| **`IteraCompute/Sico-GUI-4B-MXFP4`** *(this repo)* | **{{TOTAL_GIB}} GiB** (`{{TOTAL_GB}} GB`) | **-{{VRAM_SAVINGS_PCT}}%** | **{{MEAN_SQNR_DB}} dB** *(RMSE ≈ {{RMSE_PCT}}%)* | `MXFP4` (`group_size=32`, E8M0 per-32 power-of-2 scales (3-candidate MSE search)) |
| [`IteraCompute/Sico-GUI-4B-NVFP4`](https://huggingface.co/IteraCompute/Sico-GUI-4B-NVFP4) *(sister build)* | See repo | ~50%+ | Measured in repo | `NVFP4` (`compressed-tensors`) |

- **Pinned Upstream Commit:** `microsoft/Sico-GUI-4B@{{SOURCE_REVISION}}`
- **Quantized Linear Matrices:** `{{QUANTIZED_MATRICES}}` (`{{QUANT_SHARDS_GIB}} GiB` packed + `{{PROTECTED_BF16_GIB}} GiB` native BF16 protected layers across `{{OUTPUT_SHARDS}}` shards)
- **Verification:** Passed `scripts/validate_artifact.py` structural preflight + `SHA256SUMS` integrity verification.

---

## Download & Serve with vLLM

```bash
hf download IteraCompute/Sico-GUI-4B-MXFP4 --local-dir ./Sico-GUI-4B-MXFP4
cd Sico-GUI-4B-MXFP4
sha256sum -c SHA256SUMS

vllm serve ./Sico-GUI-4B-MXFP4 \
  --served-model-name sico-gui-4b-mxfp4 \
  --trust-remote-code \
  --gpu-memory-utilization 0.90
```

---

## 中文说明

本仓库为 [IteraCompute](https://iteracompute.com/) 基于上游 [`microsoft/Sico-GUI-4B`](https://huggingface.co/microsoft/Sico-GUI-4B)（commit `{{SOURCE_REVISION_SHORT}}`）构建的 **`MXFP4` (`compressed-tensors`) 混合精度量化权重**：
- 权重体积从 **{{SOURCE_GIB}} GiB** 降至 **{{TOTAL_GIB}} GiB**（节省 **{{VRAM_SAVINGS_PCT}}%**），实测线性层平均重建信噪比 **`{{MEAN_SQNR_DB}} dB`**；
- 词表嵌入、`lm_head`、视觉/多模态模块、MTP 投机解码头与归一化层 100% 保留原始 BF16 精度，开箱支持 vLLM 部署，并附完整 `SHA256SUMS` 与 `quantization-run.json` 溯源清单。
