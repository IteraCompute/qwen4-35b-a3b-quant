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
  - blackwell
  - nanbeige
  - reasoning
  - compact-llm
  - iteracompute
---

<div align="center">

# Nanbeige4.3-3B — OCP MXFP4 Mixed-Precision

**Compact 4-bit quantization of `Nanbeige/Nanbeige4.3-3B` — bringing bilingual reasoning into 4–8 GB GPUs.**  
**`-{{VRAM_SAVINGS_PCT}}%` footprint (`{{SOURCE_GIB}} GiB` → `{{TOTAL_GIB}} GiB`) · `{{MEAN_SQNR_DB}} dB` mean SQNR · 100% native precision on Embeddings, `lm_head` & Norms**

[![Weights](https://img.shields.io/badge/Weights-{{TOTAL_GIB}}_GiB-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/Nanbeige4.3-3B-MXFP4)
[![Savings](https://img.shields.io/badge/Size--{{VRAM_SAVINGS_PCT}}%25_vs_Base-090D16?style=flat-square)](#memory--deployment-comparison)
[![Mean SQNR](https://img.shields.io/badge/Mean_SQNR-{{MEAN_SQNR_DB}}_dB-0055FF?style=flat-square)](#quantization-fidelity--architecture-map)
[![Format](https://img.shields.io/badge/Format-OCP_MXFP4_compressed--tensors-090D16?style=flat-square)](#quantization-fidelity--architecture-map)
[![License](https://img.shields.io/badge/License-Apache_2.0-087DFF?style=flat-square)](https://huggingface.co/{{SOURCE_MODEL_ID}})
[![Sibling](https://img.shields.io/badge/NVFP4_Twin-Nanbeige4.3--3B--NVFP4-6366F1?style=flat-square)](https://huggingface.co/IteraCompute/Nanbeige4.3-3B-NVFP4)
[![HF Collection](https://img.shields.io/badge/HF_Collection-27_FP4_Models-F59E0B?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)

[Download & Verify](#download--verify) · [Serve with vLLM](#serve-with-vllm) · [VRAM Comparison](#memory--deployment-comparison) · [MXFP4 vs NVFP4](#choosing-between-mxfp4-and-nvfp4) · [Architecture Map](#quantization-fidelity--architecture-map) · [中文说明](#中文说明)

</div>

---

## Highlights

- **54%–55% Lower Weight Memory (`7.77 GiB` → `3.46–3.55 GiB`):** Fits comfortably in a single safetensors shard on **6–8 GB laptops and edge GPUs** with abundant headroom for extended reasoning KV caches.
- **Clean Bilingual Logit Preservation:** Keeps all `1.90 GiB` of `embed_tokens`, `lm_head`, and norm weights byte-for-byte in native BF16 while quantizing all `154` Transformer linear matrices with vLLM-aligned fused scales.
- **Measured Per-Layer Fidelity (`{{MEAN_SQNR_DB}} dB` SQNR):** Quantizes all **`{{QUANTIZED_MATRICES}}`** target backbone linear matrices (`{{QUANT_SHARDS_GIB}} GiB`) with `compressed-tensors` `mxfp4-pack-quantized` (OCP MXFP4, `group_size=32`, E8M0 `uint8` block scales via 3-candidate MSE search) — recording full per-layer SQNR (`min {{MIN_SQNR_DB}} dB`, ~`{{RMSE_PCT}}%` relative RMSE) in `quantization-run.json`.
- **100% Open & Verifiable:** Built from pinned commit `{{SOURCE_REVISION}}` of [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}}) with structural preflight validation (`scripts/validate_artifact.py`) and complete `SHA256SUMS` at [`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant).

---

## Memory & Deployment Comparison

| Checkpoint | Safetensors Size | Size vs Base | Mean Linear SQNR | Practical Single-GPU Target |
| --- | ---: | ---: | ---: | --- |
| [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}}) *(Base)* | `{{SOURCE_GIB}} GiB` (`{{SOURCE_GB}} GB`) | Baseline | Reference | 1× 12–16 GB+ GPU |
| [**`IteraCompute/Nanbeige4.3-3B-NVFP4`**](https://huggingface.co/IteraCompute/Nanbeige4.3-3B-NVFP4) | **`3.55 GiB`** (`3.81 GB`) | **`-54.3%`** | **`20.446 dB`** | 1× 6–8 GB+ NVIDIA Blackwell (RTX 5060 / 5070 / 5080 / 5090) |
| [**`IteraCompute/Nanbeige4.3-3B-MXFP4`**](https://huggingface.co/IteraCompute/Nanbeige4.3-3B-MXFP4) *(this repo)* | **`{{TOTAL_GIB}} GiB`** (`{{TOTAL_GB}} GB`) | **`-{{VRAM_SAVINGS_PCT}}%`** | **`{{MEAN_SQNR_DB}} dB`** | 1× 4–8 GB+ (Blackwell · RTX 30/40 & Hopper Marlin · ROCm) |

*Exact safetensors breakdown of this checkpoint: quantized 4-bit weights + scales = `{{QUANT_SHARDS_GIB}} GiB`, protected native-precision tensors = `{{PROTECTED_BF16_GIB}} GiB` across `{{OUTPUT_SHARDS}}` shard(s) (`{{TOTAL_OUTPUT_TENSORS}}` total tensors).*

---

## Choosing Between MXFP4 and NVFP4

| Priority | Recommended Build | Why |
| --- | --- | --- |
| **Highest 4-bit weight fidelity + NVIDIA Blackwell** | [**`IteraCompute/Nanbeige4.3-3B-NVFP4`**](https://huggingface.co/IteraCompute/Nanbeige4.3-3B-NVFP4) | Finer `group_size=16` + FP8-E4M3 block scales yield **`20.446 dB`** SQNR (**+1.46 dB** over MXFP4) with shared fused global scales. |
| **Broadest cross-GPU support (RTX 30/40 & Hopper Marlin + Blackwell + AMD ROCm)** | [**`IteraCompute/Nanbeige4.3-3B-MXFP4`**](https://huggingface.co/IteraCompute/Nanbeige4.3-3B-MXFP4) *(this repo)* | Open OCP MXFP4 (`group_size=32`, E8M0 MSE scales, **`18.986 dB`** SQNR) with compact `3.46 GiB` footprint. |

---

## Download & Verify

```bash
hf download IteraCompute/Nanbeige4.3-3B-MXFP4 --local-dir ./Nanbeige4.3-3B-MXFP4
cd Nanbeige4.3-3B-MXFP4
sha256sum -c SHA256SUMS
```

---

## Serve with vLLM

```bash
vllm serve IteraCompute/Nanbeige4.3-3B-MXFP4 \
  --quantization compressed-tensors \
  --trust-remote-code \
  --enable-prefix-caching
```

---

## Quantization Fidelity & Architecture Map

| Module Group | Precision | Details |
| --- | --- | --- |
| Transformer Attention & MLP Linear Projections (`154` matrices) | **OCP MXFP4** | E2M1 4-bit weights, `group_size=32`, per-block 3-candidate E8M0 MSE scales (`{{QUANT_SHARDS_GIB}} GiB`, mean SQNR **`{{MEAN_SQNR_DB}} dB`**, min `{{MIN_SQNR_DB}} dB`, RMSE ≈ `{{RMSE_PCT}}%`) |
| Embeddings & `lm_head` | **BF16 (Unchanged)** | Preserves bilingual English/Chinese reasoning token calibration (`1.90 GiB` protected) |
| LayerNorms / RMSNorms | **BF16 (Unchanged)** | Preserves numerical stability across long chain-of-thought generations |

- **Pinned Upstream Commit:** [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}}) @ `{{SOURCE_REVISION_SHORT}}` (`{{SOURCE_REVISION}}`)
- **Integrity:** `{{OUTPUT_SHARDS}}` shard(s), `{{TOTAL_OUTPUT_TENSORS}}` tensors, verified `SHA256SUMS` & `quantization-run.json`

---

## 中文说明

**`IteraCompute/Nanbeige4.3-3B-MXFP4`** 是 [IteraCompute](https://iteracompute.com/) 基于南北阁开源轻量级双语推理模型 [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}})（固定 Commit `{{SOURCE_REVISION}}`）构建的 `compressed-tensors` 开放标准 **`OCP MXFP4`**（`group_size=32`，E8M0 三候选 MSE 块缩放） 混合精度量化版本：

- 全部 `154` 个 Transformer 线性层平均重建信噪比达 **`{{MEAN_SQNR_DB}} dB`**，词嵌入、输出头与归一化层（`1.90 GiB`）**100% 保持原生 BF16**，总权重体积由 `7.77 GiB` 降至 **`{{TOTAL_GIB}} GiB`（节省 `{{VRAM_SAVINGS_PCT}}%`）**，单分片即可在 4–8 GB 显存显卡流畅部署。
- 附带全量 `SHA256SUMS` 校验清单与 `quantization-run.json` 逐层信噪比溯源记录；如在 NVIDIA Blackwell 显卡追求更高重建信噪比（`+1.46 dB`），可选用姊妹版 [`IteraCompute/Nanbeige4.3-3B-NVFP4`](https://huggingface.co/IteraCompute/Nanbeige4.3-3B-NVFP4)。

---

<div align="center">

Maintained by **[IteraCompute](https://iteracompute.com/)** · [Hugging Face Org](https://huggingface.co/IteraCompute) · [NVFP4 & MXFP4 Collection](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775) · [Open-Source Quantization Toolkit](https://github.com/IteraCompute/qwen4-35b-a3b-quant)  
<sub>Independent community quantization under upstream license (`apache-2.0`), unaffiliated with Nanbeige, NVIDIA, or AMD. Full provenance in `quantization-run.json`.</sub>

</div>
