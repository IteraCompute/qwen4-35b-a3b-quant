---
license: apache-2.0
base_model: CohereLabs/cohere-transcribe-2.0
base_model_relation: quantized
library_name: vllm
pipeline_tag: automatic-speech-recognition
language:
  - en
  - zh
  - ja
  - ko
  - vi
  - ar
  - de
  - el
  - es
  - fr
  - it
  - nl
  - pl
  - pt
tags:
  - cohere_asr_v2
  - asr
  - speech-recognition
  - audio
  - fastconformer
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

<p align="center">
  <a href="https://iteracompute.com">
    <img src="https://huggingface.co/spaces/IteraCompute/README/resolve/main/assets/brand/iteracompute-mark-color.svg" alt="IteraCompute" width="48" height="48" />
  </a>
</p>

# cohere-transcribe-2.0 — MXFP4 Mixed-Precision

**First open OCP `MXFP4` (`compressed-tensors`) build of Cohere's 14-language 2B ASR model ([`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)) by [IteraCompute](https://iteracompute.com/).**  
**{{VRAM_SAVINGS_PCT}}% lower weight footprint (`{{SOURCE_GIB}} GiB` down to `{{TOTAL_GIB}} GiB`) · `{{MEAN_SQNR_DB}} dB` MSE-searched SQNR · Blackwell, RTX 30/40 & Hopper Marlin, and AMD ROCm**

[![Weights](https://img.shields.io/badge/Weights-{{TOTAL_GIB}}_GiB-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/cohere-transcribe-2.0-MXFP4)
[![VRAM Savings](https://img.shields.io/badge/VRAM--{{VRAM_SAVINGS_PCT}}%25_vs_BF16-090D16?style=flat-square)](#memory--deployment-comparison)
[![Mean SQNR](https://img.shields.io/badge/Mean_SQNR-{{MEAN_SQNR_DB}}_dB-0055FF?style=flat-square)](#quantization-fidelity--architecture-map)
[![Format](https://img.shields.io/badge/Format-OCP_MXFP4_compressed--tensors-090D16?style=flat-square)](#quantization-fidelity--architecture-map)
[![License](https://img.shields.io/badge/License-Apache_2.0-087DFF?style=flat-square)](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
[![Sibling](https://img.shields.io/badge/NVFP4_Twin-cohere--transcribe--2.0--NVFP4-6366F1?style=flat-square)](https://huggingface.co/IteraCompute/cohere-transcribe-2.0-NVFP4)
[![Toolkit](https://img.shields.io/badge/Open_Toolkit-GitHub-090D16?style=flat-square&logo=github)](https://github.com/IteraCompute/qwen4-35b-a3b-quant)

[Download & Verify](#download--verify) · [Usage](#usage) · [VRAM Comparison](#memory--deployment-comparison) · [MXFP4 vs NVFP4](#choosing-between-mxfp4-and-nvfp4) · [Architecture Map](#quantization-fidelity--architecture-map) · [中文说明](#中文说明)

</div>

---

## Highlights

- **First Open OCP MXFP4 Build of `cohere-transcribe-2.0` (`{{TOTAL_GIB}} GiB` vs `{{SOURCE_GIB}} GiB` BF16):** Compresses Cohere's 14-language 2B FastConformer + GQA ASR model by **{{VRAM_SAVINGS_PCT}}%** — running comfortably on **4 GB / 6 GB / 8 GB+ GPUs (RTX 3060 / 4060 / 4090 / 5070 / 5090)**, **Ampere/Hopper servers (A100 / L40S / H100 via vLLM Marlin W4A16)**, and **AMD Instinct ROCm**.
- **Per-Block E8M0 MSE Scale Search (`{{MEAN_SQNR_DB}} dB` Mean SQNR, Min `{{MIN_SQNR_DB}} dB`):** Every 32-element block across all **{{QUANTIZED_MATRICES}}** quantized FastConformer encoder and Transformer decoder linear matrices evaluates a 3-candidate E8M0 power-of-2 exponent search (`floor(log2(amax/6)) + {-1, 0, +1}`) to minimize squared weight reconstruction error.
- **100% Native BF16 on Word Timestamps, Acoustic Front-End & Vocabulary:** Preserves the dual **CTC word-timestamp & boundary heads (`aux_ctc.*`, `40.5 MiB`)**, **audio subsampling front-end (`encoder.pre_encode.*`, `10.3 MiB`)**, **encoder-decoder bridge (`encoder_bridge`, `2.5 MiB`)**, **tied 16K token embeddings (`token_embedding`, `32.0 MiB`)**, Conformer depthwise convolutions, BatchNorms, and RMSNorms byte-for-byte in native BF16 (`{{PROTECTED_BF16_GIB}} GiB`).
- **100% Open & Verifiable:** Built from pinned commit `{{SOURCE_REVISION}}` of [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (Apache 2.0) with structural preflight validation (`scripts/validate_artifact.py`), full `SHA256SUMS`, `quantization-run.json`, and 1-click Colab notebook at [`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant).

---

## Memory & Deployment Comparison

| Checkpoint | Safetensors Size | VRAM vs BF16 | Mean Linear SQNR | Supported GPU Ecosystems |
| --- | ---: | ---: | ---: | --- |
| [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) *(BF16)* | {{SOURCE_GIB}} GiB (`{{SOURCE_GB}} GB`) | Baseline | Reference | 8 GB+ GPU |
| [`IteraCompute/cohere-transcribe-2.0-NVFP4`](https://huggingface.co/IteraCompute/cohere-transcribe-2.0-NVFP4) *(sister build)* | ~1.6 GiB *(see repo)* | ~-60% | ~20.5 dB *(see repo)* | NVIDIA Blackwell (`group_size=16` highest SQNR) |
| [**`IteraCompute/cohere-transcribe-2.0-MXFP4`**](https://huggingface.co/IteraCompute/cohere-transcribe-2.0-MXFP4) *(this repo)* | **{{TOTAL_GIB}} GiB** (`{{TOTAL_GB}} GB`) | **-{{VRAM_SAVINGS_PCT}}%** | **{{MEAN_SQNR_DB}} dB** | **Blackwell · RTX 30/40 & Hopper Marlin W4A16 · AMD ROCm** |

*Exact safetensors breakdown of this checkpoint: quantized MXFP4 linear + E8M0 scale tensors = `{{QUANT_SHARDS_GIB}} GiB`, native BF16 protected tensors (`aux_ctc`, `encoder.pre_encode`, `encoder_bridge`, `token_embedding`, convs & norms) = `{{PROTECTED_BF16_GIB}} GiB` across `{{OUTPUT_SHARDS}}` shard(s) (`{{TOTAL_OUTPUT_TENSORS}}` tensors).*

---

## Choosing Between MXFP4 and NVFP4

| Priority | Recommended Build | Why |
| --- | --- | --- |
| **Broadest cross-GPU support (RTX 30/40 & Hopper Marlin + Blackwell + AMD ROCm) & lowest VRAM** | [**`IteraCompute/cohere-transcribe-2.0-MXFP4`**](https://huggingface.co/IteraCompute/cohere-transcribe-2.0-MXFP4) *(this repo)* | Hub's first open OCP MXFP4 (`{{TOTAL_GIB}} GiB`, **-{{VRAM_SAVINGS_PCT}}%** vs BF16) runs across Ampere, Ada, Hopper, Blackwell, and ROCm. |
| **Highest microscaling fidelity (+~1.5 dB SQNR) on NVIDIA Blackwell** | [`IteraCompute/cohere-transcribe-2.0-NVFP4`](https://huggingface.co/IteraCompute/cohere-transcribe-2.0-NVFP4) | Finer `group_size=16` + FP8-E4M3 block scales maximize acoustic SNR on RTX 50-series / B200. |

---

## Download & Verify

```bash
hf download IteraCompute/cohere-transcribe-2.0-MXFP4 --local-dir ./cohere-transcribe-2.0-MXFP4
cd cohere-transcribe-2.0-MXFP4
sha256sum -c SHA256SUMS
```

---

## Usage

Load with `compressed-tensors` support enabled in vLLM or Transformers (`alignment_tokenizer/` preserved for 80 ms word-level timestamps):

```bash
vllm serve ./cohere-transcribe-2.0-MXFP4 \
  --served-model-name cohere-transcribe-2.0-mxfp4 \
  --gpu-memory-utilization 0.85
```

---

## Quantization Fidelity & Architecture Map

| Module Group | Precision | Details |
| --- | --- | --- |
| 48-Layer FastConformer Encoder & 8-Layer GQA Decoder Linear Projections (`{{QUANTIZED_MATRICES}}` matrices) | **OCP MXFP4** | E2M1 4-bit weights, `group_size=32`, E8M0 `uint8` MSE-searched block scales (`{{QUANT_SHARDS_GIB}} GiB`, mean SQNR **`{{MEAN_SQNR_DB}} dB`**, min `{{MIN_SQNR_DB}} dB`) |
| Dual CTC Word-Timestamp & Boundary Heads (`aux_ctc.heads.*`, `aux_ctc.boundary_head.*`) | **BF16 (Unchanged)** | Preserves 80 ms word timestamps & forced alignment |
| Audio Subsampling Front-End (`encoder.pre_encode.*`) & Encoder-Decoder Bridge (`encoder_bridge`) | **BF16 (Unchanged)** | Preserves 16 kHz log-Mel acoustic projection |
| Tied 16K Token Embeddings (`token_embedding`), Conformer Depthwise Convs, BatchNorms & RMSNorms | **BF16 (Unchanged)** | Preserves 14-language token calibration (`{{PROTECTED_BF16_GIB}} GiB` protected total) |

- **Pinned Upstream Commit:** [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) @ `{{SOURCE_REVISION_SHORT}}` (`{{SOURCE_REVISION}}`)
- **Integrity:** `{{OUTPUT_SHARDS}}` shard(s), `{{TOTAL_OUTPUT_TENSORS}}` tensors, verified `SHA256SUMS` & `quantization-run.json`

---

## 中文说明

**`IteraCompute/cohere-transcribe-2.0-MXFP4`** 是 [IteraCompute](https://iteracompute.com/) 基于 Cohere 开源 14 语种 2B 语音识别与词级时间戳模型 [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)（Apache 2.0，commit `{{SOURCE_REVISION_SHORT}}`，支持中/英/日/韩/越/阿/欧等 14 种语言语音转写与 80 ms 词级对齐）首发的 **开放标准 `OCP MXFP4`（`compressed-tensors`）混合精度量化版本**：

- **跨代显卡通吃 + 显存直降 {{VRAM_SAVINGS_PCT}}%**：权重从 **{{SOURCE_GIB}} GiB** 压缩至 **{{TOTAL_GIB}} GiB**，**4 GB / 6 GB / 8 GB+ 消费级显卡（RTX 3060 / 4060 / 4090 / 5070 / 5090）**、**A100 / H100（Marlin W4A16）** 以及 **AMD ROCm** 均可直接流畅部署。
- **逐块 E8M0 MSE 搜索 + 词级时间戳头 100% 原始精度保护**：**{{QUANTIZED_MATRICES}}** 个线性矩阵实测平均重建信噪比达 **`{{MEAN_SQNR_DB}} dB`**，同时完整保留 **双路 CTC 词边界/时间戳头（`aux_ctc.*`）**、**音频下采样前端（`encoder.pre_encode.*`）**、**跨模态桥接层** 与 **16K 词表嵌入** 原生 BF16 精度。Blackwell 专属更高信噪比版本见 [`IteraCompute/cohere-transcribe-2.0-NVFP4`](https://huggingface.co/IteraCompute/cohere-transcribe-2.0-NVFP4)。

---

<div align="center">

Maintained by **[IteraCompute](https://iteracompute.com/)** · [Hugging Face Org](https://huggingface.co/IteraCompute) · [NVFP4 & MXFP4 Collection](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775) · [Open-Source Quantization Toolkit](https://github.com/IteraCompute/qwen4-35b-a3b-quant)  
<sub>Independent community quantization under Apache 2.0, unaffiliated with Cohere, NVIDIA, or AMD. Full provenance in `quantization-run.json`.</sub>

</div>
