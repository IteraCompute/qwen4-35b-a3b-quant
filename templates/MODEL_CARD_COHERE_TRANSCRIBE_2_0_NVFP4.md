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
  - nvfp4
  - compressed-tensors
  - quantized
  - w4a16
  - blackwell
  - rtx-5090
  - vllm
  - iteracompute
thumbnail: https://huggingface.co/IteraCompute/cohere-transcribe-2.0-NVFP4/resolve/main/assets/iteracompute-cover.png
---

<div align="center">



<!-- ITERACOMPUTE_HERO_START -->
<p align="center">
  <a href="https://iteracompute.com/models/">
    <img src="assets/iteracompute-cover.png" alt="cohere-transcribe-2.0-NVFP4 — IteraCompute" width="100%" />
  </a>
</p>
<!-- ITERACOMPUTE_HERO_END -->

# cohere-transcribe-2.0 — NVFP4 Mixed-Precision

**Open `compressed-tensors` `NVFP4` (W4A16) build of Cohere's 14-language 2B ASR model ([`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)) by [IteraCompute](https://iteracompute.com/).**  
**{{VRAM_SAVINGS_PCT}}% lower weight footprint (`{{SOURCE_GIB}} GiB` down to `{{TOTAL_GIB}} GiB`) · `{{MEAN_SQNR_DB}} dB` mean SQNR · 100% BF16 Word-Timestamp CTC Heads, Audio Subsampling Front-End, Bridge & Token Embeddings**

[![Weights](https://img.shields.io/badge/Weights-{{TOTAL_GIB}}_GiB-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/cohere-transcribe-2.0-NVFP4)
[![VRAM Savings](https://img.shields.io/badge/VRAM--{{VRAM_SAVINGS_PCT}}%25_vs_BF16-090D16?style=flat-square)](#memory--deployment-comparison)
[![Mean SQNR](https://img.shields.io/badge/Mean_SQNR-{{MEAN_SQNR_DB}}_dB-0055FF?style=flat-square)](#quantization-fidelity--architecture-map)
[![Format](https://img.shields.io/badge/Format-NVFP4_W4A16_compressed--tensors-090D16?style=flat-square)](#quantization-fidelity--architecture-map)
[![License](https://img.shields.io/badge/License-Apache_2.0-087DFF?style=flat-square)](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
[![Sibling](https://img.shields.io/badge/MXFP4_Twin-cohere--transcribe--2.0--MXFP4-6366F1?style=flat-square)](https://huggingface.co/IteraCompute/cohere-transcribe-2.0-MXFP4)
[![Toolkit](https://img.shields.io/badge/Open_Toolkit-GitHub-090D16?style=flat-square&logo=github)](https://github.com/IteraCompute/qwen4-35b-a3b-quant)
[![IteraCompute API](https://img.shields.io/badge/API-iteracompute.com-087DFF?style=flat-square)](https://iteracompute.com/models/)
[![IteraBot Desktop](https://img.shields.io/badge/IteraBot-Desktop_AI_Assistant-10B981?style=flat-square)](https://iteracompute.com/harness/)

[Download & Verify](#download--verify) · [Usage](#usage) · [VRAM Comparison](#memory--deployment-comparison) · [NVFP4 vs MXFP4](#choosing-between-nvfp4-and-mxfp4) · [Architecture Map](#quantization-fidelity--architecture-map) · [中文说明](#中文说明)

</div>

---

## Highlights

- **Ultra-Light 14-Language Speech Recognition (`{{TOTAL_GIB}} GiB` vs `{{SOURCE_GIB}} GiB` BF16):** Upstream [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) pairs a 48-layer FastConformer encoder with an 8-layer GQA Transformer decoder and dual word-timestamp CTC alignment heads across 14 European, APAC, and Arabic languages. **`IteraCompute/cohere-transcribe-2.0-NVFP4`** shrinks weights by **{{VRAM_SAVINGS_PCT}}%** (`{{TOTAL_GIB}} GiB`), enabling high-concurrency streaming transcription and forced alignment on **4 GB / 6 GB / 8 GB+ NVIDIA Blackwell GPUs**.
- **High Microscaling Fidelity (`{{MEAN_SQNR_DB}} dB` Mean SQNR, Min `{{MIN_SQNR_DB}} dB`):** Quantizes all **{{QUANTIZED_MATRICES}}** FastConformer encoder and Transformer decoder linear matrices (`feed_forward1`, `feed_forward2`, `self_attn`, decoder MLP & attention) to **NVFP4 E2M1 (`group_size=16`)** with **FP8-E4M3 per-block scales** and **vLLM-aligned shared `weight_global_scale`** across co-fused `(gate_proj, up_proj)` and `(q_proj, k_proj, v_proj)` groups.
- **100% Native BF16 on Word Timestamps, Acoustic Front-End & Vocabulary:**
  - **Dual Alignment & Boundary CTC Heads (`aux_ctc.heads.*`, `aux_ctc.boundary_head.*`, `40.5 MiB`):** Preserved byte-for-byte in native BF16 so 80 ms word-level timestamps and forced alignment boundaries remain crisp.
  - **Audio Subsampling Front-End (`encoder.pre_encode.*`, `10.3 MiB`) & Encoder-Decoder Bridge (`encoder_bridge`, `2.5 MiB`):** Preserved byte-for-byte in native BF16.
  - **16K Tied Token Embeddings (`transf_decoder._decoder.embedding.token_embedding`, `32.0 MiB`), Conformer Depthwise Convs, BatchNorms & RMSNorms:** Byte-for-byte native BF16 (`{{PROTECTED_BF16_GIB}} GiB` total protected tensors).
- **100% Open & Verifiable:** Built from pinned commit `{{SOURCE_REVISION}}` of [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (Apache 2.0) with structural preflight validation (`scripts/validate_artifact.py`), full `SHA256SUMS`, `quantization-run.json`, and 1-click Colab notebook at [`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant).

---

## Memory & Deployment Comparison

<!-- ITERACOMPUTE_QUANT_CHART_START -->
<p align="center">
  <img src="assets/iteracompute-quant-chart.png" alt="cohere-transcribe-2.0-NVFP4 VRAM Compression & SQNR Telemetry" width="100%" />
</p>
<!-- ITERACOMPUTE_QUANT_CHART_END -->

| Checkpoint | Safetensors Size | VRAM vs BF16 | Mean Linear SQNR | Practical Single-GPU Tier |
| --- | ---: | ---: | ---: | --- |
| [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) *(BF16)* | {{SOURCE_GIB}} GiB (`{{SOURCE_GB}} GB`) | Baseline | Reference | 8 GB+ GPU |
| [**`IteraCompute/cohere-transcribe-2.0-NVFP4`**](https://huggingface.co/IteraCompute/cohere-transcribe-2.0-NVFP4) *(this repo)* | **{{TOTAL_GIB}} GiB** (`{{TOTAL_GB}} GB`) | **-{{VRAM_SAVINGS_PCT}}%** | **{{MEAN_SQNR_DB}} dB** | **4–8 GB+ NVIDIA Blackwell** |
| [`IteraCompute/cohere-transcribe-2.0-MXFP4`](https://huggingface.co/IteraCompute/cohere-transcribe-2.0-MXFP4) *(sister build)* | ~1.5 GiB *(see repo)* | ~-62% | Measured in repo | **4–8 GB+ (Blackwell / RTX 30–40 & Hopper Marlin / ROCm)** |

*Exact safetensors breakdown of this checkpoint: quantized NVFP4 linear + scale tensors = `{{QUANT_SHARDS_GIB}} GiB`, native BF16 protected tensors (`aux_ctc`, `encoder.pre_encode`, `encoder_bridge`, `token_embedding`, convs & norms) = `{{PROTECTED_BF16_GIB}} GiB` across `{{OUTPUT_SHARDS}}` shard(s) (`{{TOTAL_OUTPUT_TENSORS}}` tensors).*

---

## Choosing Between NVFP4 and MXFP4

| Priority | Recommended Build | Why |
| --- | --- | --- |
| **Highest acoustic & decoder weight fidelity + NVIDIA Blackwell** | [**`IteraCompute/cohere-transcribe-2.0-NVFP4`**](https://huggingface.co/IteraCompute/cohere-transcribe-2.0-NVFP4) *(this repo)* | Finer `group_size=16` + FP8-E4M3 block scales yield **`{{MEAN_SQNR_DB}} dB`** SQNR (RMSE ≈ `{{RMSE_PCT}}%`). |
| **Broadest cross-GPU support (RTX 30/40 & Hopper Marlin W4A16 + Blackwell + AMD ROCm)** | [`IteraCompute/cohere-transcribe-2.0-MXFP4`](https://huggingface.co/IteraCompute/cohere-transcribe-2.0-MXFP4) | Hub's first open OCP MXFP4 (`group_size=32`, E8M0 MSE scales) build of `cohere-transcribe-2.0`. |

---

## Download & Verify

```bash
hf download IteraCompute/cohere-transcribe-2.0-NVFP4 --local-dir ./cohere-transcribe-2.0-NVFP4
cd cohere-transcribe-2.0-NVFP4
sha256sum -c SHA256SUMS
```

---

## Usage

Load with `compressed-tensors` support enabled in vLLM or Transformers (`alignment_tokenizer/` preserved for 80 ms word-level timestamps):

```bash
vllm serve ./cohere-transcribe-2.0-NVFP4 \
  --served-model-name cohere-transcribe-2.0-nvfp4 \
  --gpu-memory-utilization 0.85
```

---

## Quantization Fidelity & Architecture Map

| Module Group | Precision | Details |
| --- | --- | --- |
| 48-Layer FastConformer Encoder & 8-Layer GQA Decoder Linear Projections (`{{QUANTIZED_MATRICES}}` matrices) | **NVFP4 (W4A16)** | E2M1 4-bit weights, `group_size=16`, FP8-E4M3 scales, shared `(gate_proj, up_proj)` and `(q_proj, k_proj, v_proj)` FP32 global scales (`{{QUANT_SHARDS_GIB}} GiB`, mean SQNR **`{{MEAN_SQNR_DB}} dB`**, min `{{MIN_SQNR_DB}} dB`) |
| Dual CTC Word-Timestamp & Boundary Heads (`aux_ctc.heads.*`, `aux_ctc.boundary_head.*`) | **BF16 (Unchanged)** | Preserves 80 ms word timestamps & forced alignment |
| Audio Subsampling Front-End (`encoder.pre_encode.*`) & Encoder-Decoder Bridge (`encoder_bridge`) | **BF16 (Unchanged)** | Preserves 16 kHz log-Mel acoustic projection |
| Tied 16K Token Embeddings (`token_embedding`), Conformer Depthwise Convs, BatchNorms & RMSNorms | **BF16 (Unchanged)** | Preserves 14-language token calibration (`{{PROTECTED_BF16_GIB}} GiB` protected total) |

- **Pinned Upstream Commit:** [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) @ `{{SOURCE_REVISION_SHORT}}` (`{{SOURCE_REVISION}}`)
- **Integrity:** `{{OUTPUT_SHARDS}}` shard(s), `{{TOTAL_OUTPUT_TENSORS}}` tensors, verified `SHA256SUMS` & `quantization-run.json`

---

## 中文说明

**`IteraCompute/cohere-transcribe-2.0-NVFP4`** 是 [IteraCompute](https://iteracompute.com/) 基于 Cohere 开源 14 语种 2B 语音识别与词级时间戳模型 [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)（Apache 2.0，commit `{{SOURCE_REVISION_SHORT}}`，支持中/英/日/韩/越/阿/欧等 14 种语言语音转写与 80 ms 词级对齐）构建的 **`NVFP4`（`compressed-tensors` W4A16）混合精度量化版本**：

- **权重体积从 {{SOURCE_GIB}} GiB 压缩至 {{TOTAL_GIB}} GiB（节省 {{VRAM_SAVINGS_PCT}}%）**：全量 **{{QUANTIZED_MATRICES}}** 个 FastConformer 编码器与 GQA 解码器线性矩阵实测平均重建信噪比达 **`{{MEAN_SQNR_DB}} dB`**，单张 4–8 GB 显卡即可高并发承载实时转写与强制对齐。
- **词级时间戳头、声学下采样前端与词表 100% 原生 BF16 保护**：完整保留 **双路 CTC 词边界/时间戳头（`aux_ctc.*`）**、**音频下采样前端（`encoder.pre_encode.*`）**、**跨模态桥接层（`encoder_bridge`）** 与 **16K 共享词表嵌入（`token_embedding`）** 的原生精度。
- **跨代显卡姊妹版**：如使用 RTX 30/40 / A100 / H100（Marlin W4A16）或 AMD ROCm，推荐选用全网首发的 [`IteraCompute/cohere-transcribe-2.0-MXFP4`](https://huggingface.co/IteraCompute/cohere-transcribe-2.0-MXFP4)。

<!-- ITERACOMPUTE_ECOSYSTEM_START -->
---

## IteraCompute Ecosystem & More Open-Weight Releases

Want to skip local GPU setup or run frontier open-weight models inside a local-first desktop agent?

| Platform / Product | What It Offers | Quick Links |
| --- | --- | --- |
| **[IteraCompute API Platform](https://iteracompute.com/)** | Unified OpenAI & Anthropic-compatible API (`https://api.iteracompute.com/v1`) for DeepSeek, GLM, Kimi, Qwen & video models with `Auto` routing, prompt caching, Reserved throughput, and Dedicated GPU clusters. | [Live Model Catalog](https://iteracompute.com/models/) · [Auto Routing](https://iteracompute.com/auto/) · [Pricing](https://iteracompute.com/pricing/) · [API Docs](https://iteracompute.com/docs.html) |
| **[IteraBot](https://iteracompute.com/harness/)** | **Desktop AI Assistant** — local-first multi-agent workspace with parallel workers, inline human approval, local memory, and native MCP & Skill support. | [Overview](https://iteracompute.com/harness/) · [Microsoft Store](https://apps.microsoft.com/detail/9MT45W3LQC6N) · [GitHub Releases](https://github.com/IteraCompute/IteraBot-Releases) |
| **Open-Source Agent & Quantization Toolkits** | Streaming `NVFP4` / `OCP MXFP4` quantizer, `IteraCoder` two-stage SFT + ORPO training pipeline, `707+` audited Agent Skills, and `agent-connect`. | [`qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant) · [`iteracoder-4b-adaptive`](https://github.com/IteraCompute/iteracoder-4b-adaptive) · [`agent-skills-mcp`](https://github.com/IteraCompute/agent-skills-mcp) |

### More Open-Weight Releases by IteraCompute

| Model Release | Category | Verified Highlights |
| --- | --- | --- |
| [**`IteraCoder-4B-Adaptive`**](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive) | First-Party Flagship Fine-Tune | `+11.1 pp` Pass@1 · `-32.6%` fast `<think>` · `100%` tool-use · BF16 / NVFP4 / MXFP4 |
| [**`IteraCoder-0.8B-Adaptive`**](https://huggingface.co/IteraCompute/IteraCoder-0.8B-Adaptive) | Sub-1 GiB Edge Coding Agent | `+2.8 pp` Pass@1 · `Python/SWE +16.7 pp` · `0.96 GiB` NVFP4 · Vision & MTP intact |
| [**`Qwen4-35B-A3B-NVFP4`**](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-NVFP4) | 56.8B Sparse MoE + FP8 PLE | `24.58 GiB` GPU weights (`-63.7%`) · `20.48 dB` SQNR · Single 32 GB RTX 5090 |
| [**`SOV-Omni-1-Mini-NVFP4`**](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-NVFP4) | 31.4B Audio-Native Voice Agent | `19.26 GiB` (`-67.1%`) · `20.47 dB` SQNR · BF16 Whisper + SwiGLU Projector |
| [**`MiniCPM5-15B-A2.5B-NVFP4`**](https://huggingface.co/IteraCompute/MiniCPM5-15B-A2.5B-NVFP4) | 15B 512K Sparse MoE Reasoning | `9.69 GiB` (`-65.3%`) · `20.45 dB` SQNR · Single 12–16 GB GPU |
| [**`Lumine2-NVFP4`**](https://huggingface.co/IteraCompute/Lumine2-NVFP4) | 9.65B Real-Time Multimodal VLM | `8.73 GiB` (`-51.5%`) · `20.47 dB` SQNR · BF16 27-Block Vision & DeltaNet SASH |

Browse the full catalog: [IteraCoder Adaptive Family (0.8B / 2B / 4B / 9B)](https://huggingface.co/collections/IteraCompute/iteracoder-adaptive-release-family-08b-2b-4b-6b18fca94c0b2c3f98c28deb) · [All 37 Verified NVFP4 & MXFP4 Quantizations](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775) · [IteraCompute Organization Hub](https://huggingface.co/IteraCompute)
<!-- ITERACOMPUTE_ECOSYSTEM_END -->

---

<div align="center">

Maintained by **[IteraCompute](https://iteracompute.com/)** · [Hugging Face Org](https://huggingface.co/IteraCompute) · [NVFP4 & MXFP4 Collection](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775) · [Open-Source Quantization Toolkit](https://github.com/IteraCompute/qwen4-35b-a3b-quant)  
<sub>Independent community quantization under Apache 2.0, unaffiliated with Cohere, NVIDIA, or AMD. Full provenance in `quantization-run.json`.</sub>

</div>
