---
license: apache-2.0
base_model: salesforce-sovereign-intelligence/SOV-Omni-1-Mini
base_model_relation: quantized
library_name: vllm
pipeline_tag: audio-text-to-text
language:
  - en
tags:
  - ultravox
  - gemma4
  - whisper
  - speech
  - audio
  - voice-agents
  - tool-calling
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
  - multimodal
  - iteracompute
---

<div align="center">

# SOV-Omni-1-Mini — MXFP4 Mixed-Precision

**First open OCP `MXFP4` (`compressed-tensors`) build of [`salesforce-sovereign-intelligence/SOV-Omni-1-Mini`](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini) by [IteraCompute](https://iteracompute.com/) — {{VRAM_SAVINGS_PCT}}% lower weight memory (`{{SOURCE_GIB}} GiB` down to `{{TOTAL_GIB}} GiB`) across NVIDIA Blackwell, RTX 30/40 & Hopper Marlin, and AMD ROCm.**  
**{{MEAN_SQNR_DB_2}} dB MSE-searched SQNR · 100% BF16 Whisper `large-v3-turbo` Audio Tower, SwiGLU Audio Projector, Tied Embeddings & Norms**

[![Weights](https://img.shields.io/badge/Weights-{{TOTAL_GIB}}_GiB-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-MXFP4)
[![VRAM Savings](https://img.shields.io/badge/VRAM--{{VRAM_SAVINGS_PCT}}%25_vs_BF16-090D16?style=flat-square)](#memory--deployment-comparison)
[![Mean SQNR](https://img.shields.io/badge/Mean_SQNR-{{MEAN_SQNR_DB}}_dB-0055FF?style=flat-square)](#quantization-fidelity--architecture-map)
[![Format](https://img.shields.io/badge/Format-OCP_MXFP4_compressed--tensors-090D16?style=flat-square)](#quantization-fidelity--architecture-map)
[![License](https://img.shields.io/badge/License-Apache_2.0-087DFF?style=flat-square)](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini)
[![Toolkit](https://img.shields.io/badge/Open_Toolkit-GitHub-090D16?style=flat-square)](https://github.com/IteraCompute/qwen4-35b-a3b-quant)

[Download & Verify](#download--verify) · [Serve with vLLM](#serve-with-vllm) · [VRAM Comparison](#memory--deployment-comparison) · [MXFP4 vs NVFP4](#choosing-between-mxfp4-and-nvfp4) · [中文说明](#中文说明)

</div>

---

## Highlights

- **First Open OCP MXFP4 Build of `SOV-Omni-1-Mini` (`{{TOTAL_GIB}} GiB` vs `{{SOURCE_GIB}} GiB` BF16):** Shrinks Salesforce's `31.4B` audio-native voice agent model (Whisper `large-v3-turbo` + Gemma 4 31B, VoiceBench `90.60`, τ-Voice `72.9%`, Big Bench Audio `97.0%`) by **{{VRAM_SAVINGS_PCT}}%** — turning a `58.46 GiB` BF16 checkpoint requiring an 80 GB H100/H200 into a **`{{TOTAL_GIB}} GiB`** checkpoint deployable on **single 24 GB / 32 GB GPUs (RTX 3090 / 4090 / 5090 / L40S)**, **Hopper/Ampere servers (A100 / H100 via vLLM Marlin W4A16)**, and **AMD Instinct ROCm**.
- **Per-Block E8M0 MSE Scale Search (`{{MEAN_SQNR_DB}} dB` Mean SQNR):** Every 32-element block across all **{{QUANTIZED_MATRICES}}** quantized Gemma 4 31B linear matrices evaluates a 3-candidate E8M0 power-of-2 exponent search (`floor(log2(amax/6)) + {-1, 0, +1}`) to minimize squared weight reconstruction error.
- **100% Native BF16 on Speech Perception & Spoken-ID Calibration:** Preserves the entire 32-layer **Whisper `large-v3-turbo` Audio Tower (`audio_tower.*`, `1.20 GiB`)**, the **8× stacking SwiGLU Audio Projector (`multi_modal_projector.*`, `101 MiB`)**, **tied 262K embeddings (`language_model.model.embed_tokens.weight`, `2.625 GiB`)**, **`q_norm`/`k_norm`/`layer_scalar`**, and all **RMSNorms** byte-for-byte in native BF16 (`{{PROTECTED_BF16_GIB}} GiB`), plus the companion `router/` reasoning router and `cookbook/` voice agent files.
- **100% Open & Verifiable:** Built from pinned commit `{{SOURCE_REVISION}}` of [`salesforce-sovereign-intelligence/SOV-Omni-1-Mini`](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini) (Apache 2.0) with full `SHA256SUMS`, `quantization-run.json`, and open-source scripts at [`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant).

---

## Memory & Deployment Comparison

| Checkpoint | Safetensors Size | VRAM vs BF16 | Mean Linear SQNR | Supported GPU Ecosystems |
| --- | ---: | ---: | ---: | --- |
| [`salesforce-sovereign-intelligence/SOV-Omni-1-Mini`](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini) *(BF16)* | {{SOURCE_GIB}} GiB (`{{SOURCE_GB}} GB`) | Baseline | Reference | 1× 80 GB H100 / H200 |
| [`IteraCompute/SOV-Omni-1-Mini-NVFP4`](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-NVFP4) | ~21.0 GiB *(see repo)* | ~-64% | ~20.5 dB *(see repo)* | NVIDIA Blackwell (`group_size=16` highest SQNR) |
| **`IteraCompute/SOV-Omni-1-Mini-MXFP4`** *(this repo)* | **{{TOTAL_GIB}} GiB** (`{{TOTAL_GB}} GB`) | **-{{VRAM_SAVINGS_PCT}}%** | **{{MEAN_SQNR_DB}} dB** | **Blackwell · RTX 30/40 & Hopper Marlin W4A16 · AMD ROCm** |

*Exact byte breakdown of this checkpoint: quantized MXFP4 linear + E8M0 scale tensors = `{{QUANT_SHARDS_GIB}} GiB`, native BF16 protected tensors (`audio_tower`, `multi_modal_projector`, `embed_tokens`, norms) = `{{PROTECTED_BF16_GIB}} GiB` across `{{OUTPUT_SHARDS}}` safetensors shard(s).*

---

## Choosing Between MXFP4 and NVFP4

| Priority | Recommended Build | Why |
| --- | --- | --- |
| **Broadest cross-GPU support (RTX 3090 / 4090 / A100 / H100 Marlin + Blackwell + AMD ROCm) & lowest VRAM** | **`IteraCompute/SOV-Omni-1-Mini-MXFP4`** *(this repo)* | Open OCP MXFP4 (`{{TOTAL_GIB}} GiB`, **-{{VRAM_SAVINGS_PCT}}%** vs BF16) fits comfortably inside 24 GB / 32 GB single GPUs across GPU generations. |
| **Highest microscaling fidelity (+~1.5 dB SQNR) on NVIDIA Blackwell** | [`IteraCompute/SOV-Omni-1-Mini-NVFP4`](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-NVFP4) | Finer `group_size=16` + FP8-E4M3 block scales maximize backbone SNR on RTX 5090 / B200. |

---

## Download & Verify

```bash
hf download IteraCompute/SOV-Omni-1-Mini-MXFP4 --local-dir ./SOV-Omni-1-Mini-MXFP4
cd SOV-Omni-1-Mini-MXFP4
sha256sum -c SHA256SUMS
```

---

## Serve with vLLM

`vLLM >= 0.32.0` natively supports `UltravoxModel` with Gemma 4 tool-calling and reasoning parsers:

```bash
vllm serve ./SOV-Omni-1-Mini-MXFP4 \
  --served-model-name sov-omni-1-mini-mxfp4 \
  --max-model-len 32768 \
  --trust-remote-code \
  --gpu-memory-utilization 0.90 \
  --enable-auto-tool-choice \
  --tool-call-parser gemma4 \
  --reasoning-parser gemma4
```

---

## Quantization Fidelity & Architecture Map

| Module Group | Precision | Details |
| --- | --- | --- |
| Gemma 4 31B MLP & Self-Attention (`language_model.model.layers.0..59.*`, 410 matrices) | **OCP MXFP4** | E2M1 4-bit weights, `group_size=32`, E8M0 `uint8` MSE-searched block scales |
| Whisper `large-v3-turbo` Audio Tower (`audio_tower.*`, 32 encoder layers) | **BF16 (Unchanged)** | Preserves 16 kHz continuous speech encoding, accents & spelled-out identifiers |
| 8× Frame-Stacking SwiGLU Projector (`multi_modal_projector.*`) | **BF16 (Unchanged)** | Preserves 6.25 Hz audio-to-Gemma4 embedding alignment |
| Tied 262K Embeddings (`language_model.model.embed_tokens`), `q_norm`, `k_norm`, `layer_scalar` & Norms | **BF16 (Unchanged)** | Preserves structured tool-call schemas & reasoning tokens |

---

## 中文说明

**`IteraCompute/SOV-Omni-1-Mini-MXFP4`** 是 [IteraCompute](https://iteracompute.com/) 基于 Salesforce 开源端到端语音 Agent 大模型 [`salesforce-sovereign-intelligence/SOV-Omni-1-Mini`](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini)（Apache 2.0，commit `{{SOURCE_REVISION_SHORT}}`，`31.4B` 参数，Whisper `large-v3-turbo` 音频编码器 + SwiGLU 投影层 + Gemma 4 31B 主干，VoiceBench `90.60` / τ-Voice `72.9%` / Big Bench Audio `97.0%`）首发的 **开放标准 `OCP MXFP4` (`compressed-tensors`) 混合精度量化版本**：

- **跨代显卡通吃 + 显存直降 {{VRAM_SAVINGS_PCT}}%**：权重从 **{{SOURCE_GIB}} GiB**（原版需 80 GB H100/H200）压缩至 **{{TOTAL_GIB}} GiB**，**24 GB / 32 GB 单卡（RTX 3090 / 4090 / 5090 / L40S）**、**A100 / H100（Marlin W4A16）** 以及 **AMD ROCm** 均可直接流畅部署。
- **逐块 E8M0 MSE 搜索 + 语音前端 100% 原始精度保护**：**{{QUANTIZED_MATRICES}}** 个语言主干线性矩阵实测平均重建信噪比达 **`{{MEAN_SQNR_DB}} dB`**，同时完整保留 **32 层 Whisper `large-v3-turbo` 音频编码器（`audio_tower.*`）**、**SwiGLU 投影器（`multi_modal_projector.*`）**、**262K 共享词表嵌入** 与归一化层原生 BF16 精度。Blackwell 专属更高信噪比版本见 [`IteraCompute/SOV-Omni-1-Mini-NVFP4`](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-NVFP4)。
