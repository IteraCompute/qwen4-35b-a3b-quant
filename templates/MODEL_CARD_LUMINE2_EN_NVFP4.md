---
license: apache-2.0
base_model: LumineResearch/Lumine2-EN
base_model_relation: quantized
library_name: vllm
pipeline_tag: image-text-to-text
language:
  - en
  - zh
tags:
  - qwen3_5
  - lumine2
  - lumine2-en
  - nvfp4
  - compressed-tensors
  - quantized
  - w4a16
  - blackwell
  - rtx-5090
  - rtx-5080
  - vllm
  - multimodal
  - game-agent
  - generalist-agent
  - keyboard-and-mouse
  - real-time
  - iteracompute
thumbnail: https://huggingface.co/IteraCompute/Lumine2-EN-NVFP4/resolve/main/assets/iteracompute-cover.png
---

<div align="center">

<!-- ITERACOMPUTE_HERO_START -->
<p align="center">
  <a href="https://iteracompute.com/models/">
    <img src="assets/iteracompute-cover.png" alt="Lumine2-EN-NVFP4 — IteraCompute" width="100%" />
  </a>
</p>
<!-- ITERACOMPUTE_HERO_END -->

# Lumine2-EN — NVFP4 Mixed-Precision

**First `compressed-tensors` `NVFP4` (W4A16) build of [`LumineResearch/Lumine2-EN`](https://huggingface.co/LumineResearch/Lumine2-EN) — {{VRAM_SAVINGS_PCT}}% lower GPU weight memory (`{{SOURCE_GIB}} GiB` down to `{{TOTAL_GIB}} GiB`).**  
**{{MEAN_SQNR_DB_2}} dB mean SQNR · 100% BF16 333 Vision Encoder Tensors, 24 SASH Gated DeltaNet State Gates, Embeddings & 15 MTP Speculative Decoding Tensors**

[![GPU Weights](https://img.shields.io/badge/Weights-{{TOTAL_GIB}}_GiB-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/Lumine2-EN-NVFP4)
[![VRAM Savings](https://img.shields.io/badge/VRAM--{{VRAM_SAVINGS_PCT}}%25_vs_BF16-090D16?style=flat-square)](#memory--deployment-comparison)
[![Weight SQNR](https://img.shields.io/badge/Mean_SQNR-{{MEAN_SQNR_DB}}_dB-0055FF?style=flat-square)](#quantization-fidelity--architecture-map)
[![Format](https://img.shields.io/badge/Format-NVFP4_W4A16_compressed--tensors-090D16?style=flat-square)](#quantization-fidelity--architecture-map)
[![License](https://img.shields.io/badge/License-Apache_2.0-087DFF?style=flat-square)](https://huggingface.co/LumineResearch/Lumine2-EN)
[![Sibling](https://img.shields.io/badge/MXFP4_Twin-Lumine2--EN--MXFP4-6366F1?style=flat-square)](https://huggingface.co/IteraCompute/Lumine2-EN-MXFP4)
[![HF Collection](https://img.shields.io/badge/HF_Collection-39_FP4_Models-F59E0B?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)
[![IteraCompute API](https://img.shields.io/badge/API-iteracompute.com-087DFF?style=flat-square)](https://iteracompute.com/models/)
[![IteraBot Desktop](https://img.shields.io/badge/IteraBot-Desktop_AI_Assistant-10B981?style=flat-square)](https://iteracompute.com/harness/)

[Download & Verify](#download--verify) · [Serve with vLLM](#serve-with-vllm) · [VRAM Comparison](#memory--deployment-comparison) · [NVFP4 vs MXFP4](#choosing-between-nvfp4-and-mxfp4) · [中文说明](#中文说明)

</div>

---

## Highlights

- **Co-Resident Gaming & Desktop Agent Ready (`{{TOTAL_GIB}} GiB` vs `{{SOURCE_GIB}} GiB` BF16):** Upstream [`LumineResearch/Lumine2-EN`](https://huggingface.co/LumineResearch/Lumine2-EN) (English-trained 9.65B `Qwen3_5ForConditionalGeneration` real-time multimodal game & GUI agent) requires **{{SOURCE_GIB}} GiB** just for BF16 weights. **`IteraCompute/Lumine2-EN-NVFP4`** compresses weights by **{{VRAM_SAVINGS_PCT}}%** (`{{TOTAL_GIB}} GiB`), freeing **~9+ GiB** on 32 GB RTX 5090 alongside running AAA PC titles and unlocking **12–16 GB GPUs (RTX 5080 / 5070 Ti / 4080)** for dedicated low-latency agent serving.
- **High Microscaling Fidelity (`{{MEAN_SQNR_DB}} dB` Mean SQNR, Min `{{MIN_SQNR_DB}} dB`):** Quantizes all **{{QUANTIZED_MATRICES}}** heavy 2D language-backbone linear matrices (32 MLP blocks, 24 Gated DeltaNet `in_proj_qkv`/`in_proj_z`/`out_proj` layers, and 8 Full-Attention `q/k/v/o_proj` layers) to **NVFP4 E2M1 (`group_size=16`)** with **FP8-E4M3 per-block scales** and **vLLM-aligned shared fused `weight_global_scale`** across `(gate_proj, up_proj)`, `(q_proj, k_proj, v_proj)`, and `(in_proj_qkv, in_proj_z)`.
- **100% Native BF16 on Vision, SASH Memory Gates, Control Tokens & MTP:**
  - **27-Block Vision Encoder + Merger (`model.visual.*`, `333` tensors):** Byte-for-byte native BF16 so real-time 720p HUD text, minimaps, quest markers, and UI elements keep crisp zero-blur fidelity.
  - **24 Gated DeltaNet Recurrent State Gates (`in_proj_a`, `in_proj_b`, `conv1d`, `A_log`, `dt_bias`):** Byte-for-byte native BF16 so multi-hour **SASH** recurrent decay stays numerically exact.
  - **248K Vocabulary Embeddings & `lm_head` + Multi-Token Prediction (`mtp.*`, `15` tensors):** Byte-for-byte native BF16 (`{{PROTECTED_BF16_GIB}} GiB` protected total) to safeguard exact keyboard/mouse control logits and `<|thought_start|>` transitions.
- **100% Open & Verifiable:** Built from pinned commit `{{SOURCE_REVISION}}` of [`LumineResearch/Lumine2-EN`](https://huggingface.co/LumineResearch/Lumine2-EN) (Apache 2.0) with structural preflight validation (`scripts/validate_artifact.py`), full `SHA256SUMS`, `quantization-run.json`, and 1-click Colab notebook at [`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant).

---

## Memory & Deployment Comparison

<!-- ITERACOMPUTE_QUANT_CHART_START -->
<p align="center">
  <img src="assets/iteracompute-quant-chart.png" alt="Lumine2-EN-NVFP4 VRAM Compression & SQNR Telemetry" width="100%" />
</p>
<!-- ITERACOMPUTE_QUANT_CHART_END -->

| Checkpoint | Safetensors Size | VRAM vs BF16 | Mean Linear SQNR | Practical Single-GPU Target |
| --- | ---: | ---: | ---: | --- |
| [`LumineResearch/Lumine2-EN`](https://huggingface.co/LumineResearch/Lumine2-EN) *(BF16)* | {{SOURCE_GIB}} GiB (`{{SOURCE_GB}} GB`) | Baseline | Reference | 24–32 GB *(tight when co-running AAA games)* |
| [**`IteraCompute/Lumine2-EN-NVFP4`**](https://huggingface.co/IteraCompute/Lumine2-EN-NVFP4) *(this repo)* | **{{TOTAL_GIB}} GiB** (`{{TOTAL_GB}} GB`) | **-{{VRAM_SAVINGS_PCT}}%** | **{{MEAN_SQNR_DB}} dB** | **12–16 GB Dedicated · 24–32 GB Co-Resident AAA Gaming** |
| [`IteraCompute/Lumine2-EN-MXFP4`](https://huggingface.co/IteraCompute/Lumine2-EN-MXFP4) *(sister build)* | ~8.5 GiB *(see repo)* | ~-52.6% | Measured in repo | **12–16 GB+ (Blackwell W4A4 / Hopper & Ampere Marlin / ROCm)** |

*Exact byte breakdown: quantized FP4 + scale tensors = `{{QUANT_SHARDS_GIB}} GiB`, native BF16 protected tensors (`embed_tokens`, `lm_head`, 333 `model.visual.*`, 15 `mtp.*`, DeltaNet state gates & norms) = `{{PROTECTED_BF16_GIB}} GiB` across `{{OUTPUT_SHARDS}}` shard(s) (`{{TOTAL_OUTPUT_TENSORS}}` tensors).*

---

## Choosing Between NVFP4 and MXFP4

| Priority | Recommended Build | Why |
| --- | --- | --- |
| **Highest weight fidelity + NVIDIA Blackwell (RTX 5090 / RTX 5080 / RTX PRO 6000 / B200)** | [**`IteraCompute/Lumine2-EN-NVFP4`**](https://huggingface.co/IteraCompute/Lumine2-EN-NVFP4) *(this repo)* | Finer `group_size=16` + FP8-E4M3 per-block scales achieve **`{{MEAN_SQNR_DB}} dB`** SQNR (RMSE ≈ `{{RMSE_PCT}}%`) with vLLM `NVFP4A16`. |
| **Cross-architecture compatibility (RTX 3090 / 4090 / A100 / H100 Marlin W4A16 + Blackwell + AMD ROCm)** | [`IteraCompute/Lumine2-EN-MXFP4`](https://huggingface.co/IteraCompute/Lumine2-EN-MXFP4) | Open OCP MXFP4 (`group_size=32`, E8M0 power-of-2 MSE-searched scales) with slightly smaller footprint. |

---

## Download & Verify

```bash
hf download IteraCompute/Lumine2-EN-NVFP4 --local-dir ./Lumine2-EN-NVFP4
cd Lumine2-EN-NVFP4
sha256sum -c SHA256SUMS
```

---

## Serve with vLLM

```bash
vllm serve ./Lumine2-EN-NVFP4 \
  --served-model-name lumine2-en-nvfp4 \
  --trust-remote-code \
  --tensor-parallel-size 1 \
  --enable-prefix-caching \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.85 \
  --kv-cache-dtype fp8
```

> **Tip for Co-Resident Gaming on a Single GPU:** Lower `--gpu-memory-utilization` (e.g. `0.45`–`0.55` on a 32 GB RTX 5090) so DirectX 12 / Vulkan game engines retain ample framebuffer VRAM alongside real-time SASH agent inference.

---

## Quantization Fidelity & Architecture Map

| Module Group | Precision | Details |
| --- | --- | --- |
| 32 Dense MLP + 24 DeltaNet (`qkv`/`z`/`out`) + 8 Full-Attn (`q`/`k`/`v`/`o`) (`{{QUANTIZED_MATRICES}}` matrices) | **NVFP4 (W4A16)** | E2M1 4-bit weights, `group_size=16`, FP8-E4M3 scales, shared fused FP32 global scales (`{{QUANT_SHARDS_GIB}} GiB`, mean SQNR **`{{MEAN_SQNR_DB}} dB`**, min `{{MIN_SQNR_DB}} dB`) |
| 24 Gated DeltaNet Recurrent Gates (`in_proj_a`, `in_proj_b`, `conv1d`, `A_log`, `dt_bias`, `norm`) | **BF16 (Unchanged)** | Preserves multi-hour SASH recurrent state stability |
| 27-Block Vision Encoder + Merger (`model.visual.*`, `333` tensors) | **BF16 (Unchanged)** | Preserves 720p 5 Hz game HUD & UI perception fidelity |
| `embed_tokens`, `lm_head`, RMSNorms & 1-Layer MTP (`mtp.*`, `15` tensors) | **BF16 (Unchanged)** | Preserves keyboard/mouse action grammar, Adaptive Thinking & speculative decoding (`{{PROTECTED_BF16_GIB}} GiB` protected total) |

---

## 中文说明

**`IteraCompute/Lumine2-EN-NVFP4`** 是 [IteraCompute](https://iteracompute.com/) 基于 [`LumineResearch/Lumine2-EN`](https://huggingface.co/LumineResearch/Lumine2-EN)（Apache 2.0，commit `{{SOURCE_REVISION_SHORT}}`，英文主训版实时多模态通用游戏/桌面 Agent，基于 `Qwen3_5ForConditionalGeneration`）构建的 **`NVFP4`（`compressed-tensors` W4A16）混合精度量化版本**：

- **权重体积直降 {{VRAM_SAVINGS_PCT}}%（`{{SOURCE_GIB}} GiB` 压缩至 `{{TOTAL_GIB}} GiB`）**：在 RTX 5090（32 GB）上与 3A 游戏同卡并行可额外腾出 **9 GiB+** 显存，也让 12–16 GB 显卡（RTX 5080 / 5070 Ti）能独立高并发运行。
- **精细边界保护与高信噪比**：全部 **{{QUANTIZED_MATRICES}}** 个语言主干大线性矩阵实测平均重建信噪比达 **`{{MEAN_SQNR_DB}} dB`**（对 vLLM 融合层对齐共享 `weight_global_scale`）；全部 **333** 个 `model.visual.*` 视觉编码器张量、**24** 层 DeltaNet 状态门控、**248K** 词表与 `lm_head` 以及 **15** 个 `mtp.*` 投机解码张量 **100% 保持原始 BF16 精度**。
- **跨代显卡姊妹版**：如使用 RTX 30/40 / A100 / H100（Marlin W4A16）或 AMD ROCm，推荐选用 [`IteraCompute/Lumine2-EN-MXFP4`](https://huggingface.co/IteraCompute/Lumine2-EN-MXFP4)。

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
| [**`Molmo3-8B-NVFP4`**](https://huggingface.co/IteraCompute/Molmo3-8B-NVFP4) | 8B Spatial Grounding VLM | `10.16 GiB` (`-68.7%`) · `20.47 dB` SQNR · BF16 ViT & Pointing Heads |

Browse the full catalog: [IteraCoder Adaptive Family (0.8B / 2B / 4B / 9B)](https://huggingface.co/collections/IteraCompute/iteracoder-adaptive-release-family-08b-2b-4b-6b18fca94c0b2c3f98c28deb) · [Verified NVFP4 & MXFP4 Quantizations](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775) · [IteraCompute Organization Hub](https://huggingface.co/IteraCompute)
<!-- ITERACOMPUTE_ECOSYSTEM_END -->

---

<div align="center">

Maintained by **[IteraCompute](https://iteracompute.com/)** · [Hugging Face Org](https://huggingface.co/IteraCompute) · [NVFP4 & MXFP4 Collection](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775) · [Open-Source Quantization Toolkit](https://github.com/IteraCompute/qwen4-35b-a3b-quant)  
<sub>Independent community quantization under Apache 2.0, unaffiliated with LumineResearch or Qwen. Full provenance in `quantization-run.json`.</sub>

</div>
