---
license: apache-2.0
base_model: google/cellgemma-e4b
base_model_relation: quantized
library_name: vllm
pipeline_tag: text-generation
language:
  - en
tags:
  - gemma4
  - gemma4_text
  - cellgemma
  - biology
  - single-cell
  - transcriptomics
  - perturbation-prediction
  - gene-expression
  - mxfp4
  - compressed-tensors
  - quantized
  - w4a16
  - marlin
  - blackwell
  - rtx-5090
  - rtx-4090
  - rocm
  - vllm
  - iteracompute
---

<div align="center">

# CellGemma-E4B — MXFP4 Mixed-Precision

**Open OCP `MXFP4` (`compressed-tensors`) build of Google DeepMind's [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) by [IteraCompute](https://iteracompute.com/).**  
**{{VRAM_SAVINGS_PCT}}% smaller total checkpoint (`{{SOURCE_GIB}} GiB` → `{{TOTAL_GIB}} GiB`) · ~72% lower active compute weights · {{MEAN_SQNR_DB_2}} dB MSE SQNR · 100% BF16 282K Gene Embeddings, PLE Lookup & All 13 Stage-2 ExpressionDecoders**

[![Weights](https://img.shields.io/badge/Weights-{{TOTAL_GIB}}_GiB-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/cellgemma-e4b-MXFP4)
[![VRAM Savings](https://img.shields.io/badge/Total_Size--{{VRAM_SAVINGS_PCT}}%25_vs_BF16-090D16?style=flat-square)](#memory--fidelity-comparison)
[![SQNR](https://img.shields.io/badge/Mean_SQNR-{{MEAN_SQNR_DB}}_dB-0055FF?style=flat-square)](#memory--fidelity-comparison)
[![License](https://img.shields.io/badge/License-Apache_2.0-087DFF?style=flat-square)](https://huggingface.co/google/cellgemma-e4b)
[![Toolkit](https://img.shields.io/badge/Open_Toolkit-GitHub-090D16?style=flat-square)](https://github.com/IteraCompute/qwen4-35b-a3b-quant)

</div>

---

## Highlights

- **Cross-GPU High-Throughput Perturbation Screening:** Compresses all **{{QUANTIZED_MATRICES}}** active 42-layer Gemma 4 E4B Transformer linear matrices (`7.11 GiB` BF16 → **`{{QUANT_SHARDS_GIB}} GiB` OCP MXFP4**), reducing total checkpoint footprint from **{{SOURCE_GIB}} GiB** to **{{TOTAL_GIB}} GiB** (**-{{VRAM_SAVINGS_PCT}}%**). Runs **native dynamic W4A4 FP4 (FlashInfer)** on **NVIDIA Blackwell** AND **W4A16 Marlin** on **Ampere / Ada / Hopper (RTX 3090 / 4090 / A100 / L40S / H100)** plus **AMD Instinct ROCm**.
- **Per-Block E8M0 MSE Scale Optimization (`{{MEAN_SQNR_DB}} dB` Mean SQNR):** Every 32-element block evaluates a 3-candidate E8M0 exponent search to minimize squared weight reconstruction error.
- **100% Lossless 20K Gene Symbol Vocabulary, PLE Lookup & All 13 Stage-2 ExpressionDecoders:** Preserves `model.embed_tokens` (`282,240 × 2,560`, tied `lm_head`), `model.embed_tokens_per_layer` (`282,240 × 10,752`), `per_layer_*` projections, RMSNorms, and all **13 pretrained Stage-2 `decoders/*` (`tahoe`, `l1000`, `emeraldbay`, `sciplex`, `vcc`, `norman`, `parse`, `dong`, `tisch`, `hepg2`, `jurkat`, `k562`, `rpe1`) + `controls_sample.json` + `kg_sentences.json`** untouched in native precision.

---

## Memory & Fidelity Comparison

| Checkpoint | Safetensors Size | Total Size vs BF16 | Active Linear Weights | Mean Linear SQNR | Supported GPU Ecosystems |
| --- | ---: | ---: | ---: | ---: | --- |
| [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) *(BF16)* | {{SOURCE_GIB}} GiB (`{{SOURCE_GB}} GB`) | Baseline | 7.11 GiB *(BF16)* | Reference | 24 GB+ GPU |
| [`IteraCompute/cellgemma-e4b-NVFP4`](https://huggingface.co/IteraCompute/cellgemma-e4b-NVFP4) | ~9.1 GiB *(see repo)* | ~-37% | ~2.06 GiB *(NVFP4)* | ~20.5 dB *(see repo)* | NVIDIA Blackwell (`group_size=16` highest SQNR) |
| **`IteraCompute/cellgemma-e4b-MXFP4`** *(this repo)* | **{{TOTAL_GIB}} GiB** (`{{TOTAL_GB}} GB`) | **-{{VRAM_SAVINGS_PCT}}%** | **{{QUANT_SHARDS_GIB}} GiB** *(MXFP4)* | **{{MEAN_SQNR_DB}} dB** *(RMSE ≈ {{RMSE_PCT}}%)* | **Blackwell W4A4 · RTX 30/40 & Hopper Marlin · AMD ROCm** |

- **Pinned Upstream Commit:** `google/cellgemma-e4b@{{SOURCE_REVISION}}`
- **Verification:** Passed `scripts/validate_artifact.py` structural preflight + `SHA256SUMS` integrity verification.

---

## Download & Serve with vLLM

```bash
hf download IteraCompute/cellgemma-e4b-MXFP4 --local-dir ./cellgemma-e4b-MXFP4
cd cellgemma-e4b-MXFP4
sha256sum -c SHA256SUMS

vllm serve ./cellgemma-e4b-MXFP4 \
  --served-model-name cellgemma-e4b-mxfp4 \
  --max-model-len 16384 \
  --enable-prefix-caching \
  --gpu-memory-utilization 0.90
```

---

## 中文说明

**`IteraCompute/cellgemma-e4b-MXFP4`** 是 [IteraCompute](https://iteracompute.com/) 基于 Google DeepMind 单细胞生物微扰预测大模型 [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b)（Apache 2.0，commit `{{SOURCE_REVISION_SHORT}}`）构建的首发 **开放标准 `OCP MXFP4` (`compressed-tensors`) 混合精度量化版本**：
- **跨代 GPU 通用 + 激活计算层压缩约 72%**：总权重从 **{{SOURCE_GIB}} GiB** 降至 **{{TOTAL_GIB}} GiB**（节省 **{{VRAM_SAVINGS_PCT}}%**），同时兼容 **Blackwell（原生动态 W4A4 FP4）**、**RTX 3090 / 4090 / A100 / H100（Marlin W4A16）** 与 **AMD ROCm**；
- **生信模块 100% 原始精度保留**：28.2 万基因词表、逐层 PLE 查找表以及全部 **13 组二阶段 `decoders/*` 表达量解码器** 完整无损保留；Blackwell 专属更高信噪比版本见 [`IteraCompute/cellgemma-e4b-NVFP4`](https://huggingface.co/IteraCompute/cellgemma-e4b-NVFP4)。
