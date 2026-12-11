---
title: README
emoji: ⚡
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
---

<div align="center">

<p align="center">
  <a href="https://iteracompute.com/">
    <img src="https://huggingface.co/spaces/IteraCompute/README/resolve/main/assets/org-hero-banner.png" alt="IteraCompute — Open-Weight AI, Engineered for Precision" width="100%" />
  </a>
</p>

# IteraCompute

**Open-weight AI inference API, first-party adaptive post-training (`IteraCoder`), structurally verified `NVFP4` & `OCP MXFP4` quantizations, and `IteraBot` Desktop AI Assistant.**

[![Model API Catalog](https://img.shields.io/badge/API_Catalog-iteracompute.com-087DFF?style=for-the-badge)](https://iteracompute.com/models/)
[![IteraBot Desktop](https://img.shields.io/badge/IteraBot-Desktop_AI_Assistant-10B981?style=for-the-badge)](https://iteracompute.com/harness/)
[![IteraCoder Family](https://img.shields.io/badge/IteraCoder_Family-0.8B_%E2%80%93_9B_(13_Repos)-6366F1?style=for-the-badge)](https://huggingface.co/collections/IteraCompute/iteracoder-adaptive-release-family-08b-2b-4b-6b18fca94c0b2c3f98c28deb)
[![NVFP4 & MXFP4](https://img.shields.io/badge/FP4_Quantizations-37_Models-F59E0B?style=for-the-badge)](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)
[![GitHub Org](https://img.shields.io/badge/GitHub-IteraCompute-090D16?style=for-the-badge&logo=github)](https://github.com/IteraCompute)

[Platform & Ecosystem](#platform--open-source-ecosystem) · [IteraCoder Family](#flagship-open-source-fine-tune-family--iteracoder-adaptive-08b--2b--4b--9b) · [VRAM Compression Map](#open-source-nvfp4--mxfp4-checkpoints) · [Model Catalog](#frontier-moe--reasoning-models) · [中文简介](#中文简介) · [API Docs](https://iteracompute.com/docs.html)

</div>

---

**IteraCompute** (IteraCompute Artificial Intelligence Technology (Chongqing) Co., Ltd.) delivers reliable, usage-based inference for open-weight models via unified OpenAI- and Anthropic-compatible APIs alongside reproducible open-source post-training (`LoRA SFT + ORPO`), structurally verified `compressed-tensors` **`NVFP4`** & **`OCP MXFP4`** checkpoints for NVIDIA Blackwell, Hopper/Ampere Marlin, and AMD ROCm deployments, and the local-first **`IteraBot`** Desktop AI Assistant.

---

## Platform & Open-Source Ecosystem

| Product / Project | What You Can Do | Quick Links |
| --- | --- | --- |
| <img src="https://huggingface.co/spaces/IteraCompute/README/resolve/main/assets/brand/iteracompute-mark-color.svg" width="20" align="absmiddle" alt="IteraCompute" /> **[IteraCompute API Platform](https://iteracompute.com/)** | Unified OpenAI & Anthropic-compatible API (`https://api.iteracompute.com/v1`) for DeepSeek, GLM, Kimi, Qwen & video models with `Auto` routing, prompt caching, Reserved throughput, and Dedicated GPU clusters. | [Models](https://iteracompute.com/models/) · [Pricing](https://iteracompute.com/pricing/) · [Auto Routing](https://iteracompute.com/auto/) · [Dedicated](https://iteracompute.com/dedicated/) · [API Docs](https://iteracompute.com/docs.html) |
| <img src="https://huggingface.co/spaces/IteraCompute/README/resolve/main/assets/brand/iterabot-app-icon.svg" width="20" align="absmiddle" alt="IteraBot" /> **[IteraBot](https://iteracompute.com/harness/)** | **Desktop AI Assistant** — local-first multi-agent workspace with parallel workers, inline human-in-the-loop approvals, local memory, and native MCP & Skill support. | [Product Page](https://iteracompute.com/harness/) · [Microsoft Store](https://apps.microsoft.com/detail/9MT45W3LQC6N) · [GitHub Releases](https://github.com/IteraCompute/IteraBot-Releases) |
| **Open-Source Training & Quantization Toolkits** | Reproducible streaming `NVFP4` / `OCP MXFP4` quantizers, `IteraCoder` two-stage SFT + ORPO training pipeline, `707+` audited Agent Skills & MCP servers, and `agent-connect`. | [`qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant) · [`iteracoder-4b-adaptive`](https://github.com/IteraCompute/iteracoder-4b-adaptive) · [`agent-skills-mcp`](https://github.com/IteraCompute/agent-skills-mcp) · [`agent-connect`](https://github.com/IteraCompute/agent-connect) |

---

## Flagship Open-Source Fine-Tune Family — `IteraCoder-Adaptive (0.8B / 2B / 4B / 9B)`

Our first-party adaptive-reasoning SWE, coding, and structured tool-use release family built on [`Qwen/Qwen3.5`](https://huggingface.co/Qwen) (`Apache-2.0`). Trained via two-stage `LoRA SFT + Monolithic ORPO` (`96.2%–98.8%` preference accuracy) and merged directly over raw `safetensors` shards to preserve **100% of all `model.visual.*` Vision Encoder tensors and all `15` `mtp.*` speculative decoding tensors bit-for-bit**.

On our frozen 36-task deterministic benchmark (`eval_comparison.json`), flagship **`IteraCoder-4B-Adaptive`** lifts overall Pass@1 from **41.7% to 52.8% (+11.1 pp)** (`fast`-tier **57.1% to 85.7%**, `-32.6%` fast `<think>` tokens, `100.0%` tool-use), and sub-1 GiB edge **`IteraCoder-0.8B-Adaptive`** lifts Pass@1 from **30.6% to 33.3% (+2.8 pp)** (`Python/SWE +16.7 pp`, `-32.8%` fast `<think>` tokens, `1.18×` faster). Experimental `2B` (`v2`) and `9B` (`v1`, single-L4 4-bit QLoRA with `9.91 GiB` peak VRAM) ship full `BF16` + `NVFP4` + `MXFP4` checkpoints and raw evaluation traces (`100.0%` tool-use on `9B`, `91.7%` on `2B`).

| Tier / Artifact | BF16 Base | NVFP4 (`group_size=16`) | OCP MXFP4 (`group_size=32`) | Verified Highlights |
| --- | --- | --- | --- | --- |
| **4B Flagship** | [**`IteraCoder-4B-Adaptive`**](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive) (`8.68 GiB`) | [**`4B-NVFP4`**](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive-NVFP4) (`3.91 GiB`, `20.456 dB`) | [**`4B-MXFP4`**](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive-MXFP4) (`3.80 GiB`, `18.974 dB`) | `+11.1 pp` Pass@1 · `-32.6%` fast `<think>` · `100%` tool-use · `297` visual + `15` MTP intact |
| **0.8B Edge** | [**`IteraCoder-0.8B-Adaptive`**](https://huggingface.co/IteraCompute/IteraCoder-0.8B-Adaptive) (`1.63 GiB`) | [**`0.8B-NVFP4`**](https://huggingface.co/IteraCompute/IteraCoder-0.8B-Adaptive-NVFP4) (`0.96 GiB`, `20.476 dB`) | [**`0.8B-MXFP4`**](https://huggingface.co/IteraCompute/IteraCoder-0.8B-Adaptive-MXFP4) (`0.95 GiB`, `18.917 dB`) | `+2.8 pp` Pass@1 · `Python/SWE +16.7 pp` · `1.18×` faster · Sub-1 GiB edge multimodal agent |
| **9B Exp. v1** | [**`IteraCoder-9B-Adaptive`**](https://huggingface.co/IteraCompute/IteraCoder-9B-Adaptive) (`17.98 GiB`) | [**`9B-NVFP4`**](https://huggingface.co/IteraCompute/IteraCoder-9B-Adaptive-NVFP4) (`8.73 GiB`, `20.470 dB`) | [**`9B-MXFP4`**](https://huggingface.co/IteraCompute/IteraCoder-9B-Adaptive-MXFP4) (`8.53 GiB`, `18.935 dB`) | `100%` tool-use · `98.8%` ORPO pref acc · `333` visual + `15` MTP bit-exact (`9.91 GiB` L4 QLoRA) |
| **2B Exp. v2** | [**`IteraCoder-2B-Adaptive`**](https://huggingface.co/IteraCompute/IteraCoder-2B-Adaptive) (`4.24 GiB`) | [**`2B-NVFP4`**](https://huggingface.co/IteraCompute/IteraCoder-2B-Adaptive-NVFP4) (`2.40 GiB`, `20.490 dB`) | [**`2B-MXFP4`**](https://huggingface.co/IteraCompute/IteraCoder-2B-Adaptive-MXFP4) (`2.36 GiB`, `18.875 dB`) | `91.7%` tool-use · `98.8%` ORPO pref acc · `297` visual + `15` MTP intact |
| **Training Dataset** | [**`IteraCoder-Adaptive-Agent-SFT-ORPO`**](https://huggingface.co/datasets/IteraCompute/IteraCoder-Adaptive-Agent-SFT-ORPO) | `1,199` SFT windows | `505` ORPO pairs (`-96.9%` think words) | `Apache-2.0` adaptive `fast` / `deep` SWE, coding & tool-use trajectories |

- **Official Collection (13 Repos):** [IteraCoder Adaptive Release Family (0.8B / 2B / 4B / 9B)](https://huggingface.co/collections/IteraCompute/iteracoder-adaptive-release-family-08b-2b-4b-6b18fca94c0b2c3f98c28deb) · **Open-Source Code & Colab:** [`github.com/IteraCompute/iteracoder-4b-adaptive`](https://github.com/IteraCompute/iteracoder-4b-adaptive)

---

## Open-Source `NVFP4` & `OCP MXFP4` Checkpoints

All checkpoints preserve **100% native BF16** on sensitive modules (attention / recurrent DeltaNet gates, vision encoders & projectors, Whisper audio towers, embeddings, `lm_head`, MoE routers & shared experts, and MTP speculative decoding heads), publish measured per-layer weight reconstruction **SQNR (dB)** in `quantization-run.json`, and ship verified **`SHA256SUMS`** manifests.

<p align="center">
  <img src="https://huggingface.co/spaces/IteraCompute/README/resolve/main/assets/org-ecosystem-chart.png" alt="IteraCompute Open-Weight Portfolio — Single-GPU VRAM Compression Telemetry" width="100%" />
</p>

### Frontier MoE & Reasoning Models

| Upstream Model | NVFP4 (NVIDIA Blackwell) | OCP MXFP4 (Blackwell / Marlin / ROCm) | Protected Precision & Single-GPU Tier |
| --- | --- | --- | --- |
| [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) *(56.8B total)* | [**`Qwen4-35B-A3B-NVFP4`**](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-NVFP4) (`24.58 GiB` GPU, `-63.7%`, `20.479 dB`) | [**`Qwen4-35B-A3B-MXFP4`**](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-MXFP4) (`23.64 GiB` GPU, `-65.1%`, `18.897 dB`) | Official FP8 PLE (`19.07 GiB` RAM/SSD) + BF16 Attn/Vision/MTP · **1× 32 GB RTX 5090** |
| [`openbmb/MiniCPM5-15B-A2.5B`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) | [**`MiniCPM5-15B-A2.5B-NVFP4`**](https://huggingface.co/IteraCompute/MiniCPM5-15B-A2.5B-NVFP4) (`9.69 GiB`, `-65.3%`, `20.447 dB`) | [**`MiniCPM5-15B-A2.5B-MXFP4`**](https://huggingface.co/IteraCompute/MiniCPM5-15B-A2.5B-MXFP4) (`9.29 GiB`, `-66.8%`, `18.985 dB`) | BF16 512K Gated Attn, Shared Experts & Routers · **1× 12–16 GB+** |
| [`Nanbeige/Nanbeige4.3-3B`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) | [**`Nanbeige4.3-3B-NVFP4`**](https://huggingface.co/IteraCompute/Nanbeige4.3-3B-NVFP4) (`3.55 GiB`, `-54.3%`, `20.446 dB`) | [**`Nanbeige4.3-3B-MXFP4`**](https://huggingface.co/IteraCompute/Nanbeige4.3-3B-MXFP4) (`3.46 GiB`, `-55.5%`, `18.986 dB`) | BF16 Embeddings & `lm_head` · **1× 4–8 GB+** |
| [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) | [**`Qwen3.8-27B-NVFP4`**](https://huggingface.co/IteraCompute/Qwen3.8-27B-NVFP4) (`17.92 GB`, ModelOpt Deployment Ed.) | — | Maintained RTX 5090 vLLM deployment guide & SHA-256 verified weights · **1× 24–32 GB** |

### Multimodal Audio, Vision, OCR, Grounding & Vector Graphics

| Upstream Model | NVFP4 (NVIDIA Blackwell) | OCP MXFP4 (Blackwell / Marlin / ROCm) | Protected Precision & Single-GPU Tier |
| --- | --- | --- | --- |
| [`salesforce-sovereign-intelligence/SOV-Omni-1-Mini`](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini) *(31.4B Audio)* | [**`SOV-Omni-1-Mini-NVFP4`**](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-NVFP4) (`19.26 GiB`, `-67.1%`, `20.472 dB`) | [**`SOV-Omni-1-Mini-MXFP4`**](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-MXFP4) (`18.40 GiB`, `-68.5%`, `18.938 dB`) | BF16 Whisper `large-v3-turbo`, SwiGLU Projector & 262K Embed · **1× 24–32 GB** |
| [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) *(2B 14-Lang ASR)* | [**`cohere-transcribe-2.0-NVFP4`**](https://huggingface.co/IteraCompute/cohere-transcribe-2.0-NVFP4) (`1.50 GiB`, `-62.4%`, `20.446 dB`) | [**`cohere-transcribe-2.0-MXFP4`**](https://huggingface.co/IteraCompute/cohere-transcribe-2.0-MXFP4) (`1.45 GiB`, `-63.8%`, `18.975 dB`) | BF16 `pre_encode`, `token_embedding`, `aux_ctc` & `encoder_bridge` · **1× 4 GB+ Edge ASR** |
| [`allenai/Molmo3-8B`](https://huggingface.co/allenai/Molmo3-8B) | [**`Molmo3-8B-NVFP4`**](https://huggingface.co/IteraCompute/Molmo3-8B-NVFP4) (`10.16 GiB`, `-68.7%`, `20.466 dB`) | [**`Molmo3-8B-MXFP4`**](https://huggingface.co/IteraCompute/Molmo3-8B-MXFP4) (`9.95 GiB`, `-69.3%`, `18.920 dB`) | Native `model.vit.*`, `connector.*` & Grounding Heads · **1× 12–16 GB+** |
| [`LumineResearch/Lumine2`](https://huggingface.co/LumineResearch/Lumine2) | [**`Lumine2-NVFP4`**](https://huggingface.co/IteraCompute/Lumine2-NVFP4) (`8.73 GiB`, `-51.5%`, `20.469 dB`) | [**`Lumine2-MXFP4`**](https://huggingface.co/IteraCompute/Lumine2-MXFP4) (`8.53 GiB`, `-52.6%`, `18.936 dB`) | BF16 27-Block Vision, DeltaNet SASH Gates & MTP · **12–16 GB / 24–32 GB Co-Gaming** |
| [`baidu/Unlimited-OCR-2`](https://huggingface.co/baidu/Unlimited-OCR-2) *(MIT)* | [**`Unlimited-OCR-2-NVFP4`**](https://huggingface.co/IteraCompute/Unlimited-OCR-2-NVFP4) (`2.95 GiB`, `-52.6%`, `20.399 dB`) | [**`Unlimited-OCR-2-MXFP4`**](https://huggingface.co/IteraCompute/Unlimited-OCR-2-MXFP4) (`2.88 GiB`, `-53.8%`, `19.373 dB`) | BF16 DeepEncoder (CLIP-L + SAM-ViT-B), SR-SWA/DASH Attn & Routers · **1× 4–8 GB+** |
| [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) *(MIT)* | [**`Unlimited-SVG-NVFP4`**](https://huggingface.co/IteraCompute/Unlimited-SVG-NVFP4) (`2.94 GiB`, `-52.7%`, `20.441 dB`) | [**`Unlimited-SVG-MXFP4`**](https://huggingface.co/IteraCompute/Unlimited-SVG-MXFP4) (`2.87 GiB`, `-53.9%`, `18.981 dB`) | BF16 DeepEncoder (CLIP-L + SAM-ViT-B), Self-Attn & Routers · **1× 4–8 GB+** |
| [`ibm-granite/granite-docling-v2-2b`](https://huggingface.co/ibm-granite/granite-docling-v2-2b) | [**`granite-docling-v2-2b-NVFP4`**](https://huggingface.co/IteraCompute/granite-docling-v2-2b-NVFP4) (`3.38 GiB`, `-32.4%`, `20.466 dB`) | [**`granite-docling-v2-2b-MXFP4`**](https://huggingface.co/IteraCompute/granite-docling-v2-2b-MXFP4) (`3.35 GiB`, `-33.1%`, `19.029 dB`) | BF16 27L Vision, DeepStack, 24L Attn & 3-Head MTP · **1× 4–8 GB+** |
| [`PaddlePaddle/PaddleOCR-VL-1.8`](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) | [**`PaddleOCR-VL-1.8-NVFP4`**](https://huggingface.co/IteraCompute/PaddleOCR-VL-1.8-NVFP4) (`1.44 GiB`, `-19.1%`, `20.472 dB`) | [**`PaddleOCR-VL-1.8-MXFP4`**](https://huggingface.co/IteraCompute/PaddleOCR-VL-1.8-MXFP4) (`1.44 GiB`, `-19.5%`, `18.927 dB`) | BF16 `visual.vision_model.*` & `mlp_AR` Projector · **1× 4–6 GB+ Edge OCR** |

### Science, Multilingual & Flow-Matching Models

| Upstream Model | NVFP4 (NVIDIA Blackwell) | OCP MXFP4 (Blackwell / Marlin / ROCm) | Protected Precision & Single-GPU Tier |
| --- | --- | --- | --- |
| [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) | [**`cellgemma-e4b-NVFP4`**](https://huggingface.co/IteraCompute/cellgemma-e4b-NVFP4) (`9.19 GiB` / `2.04 GiB` active, `20.465 dB`) | [**`cellgemma-e4b-MXFP4`**](https://huggingface.co/IteraCompute/cellgemma-e4b-MXFP4) (`9.08 GiB` / `1.93 GiB` active, `18.931 dB`) | BF16 282K Gene Embeddings, PLE & All 13 `decoders/*` · **1× 12–16 GB+** |
| [`openeurollm/prelude-base`](https://huggingface.co/openeurollm/prelude-base) | [**`prelude-base-NVFP4`**](https://huggingface.co/IteraCompute/prelude-base-NVFP4) (`7.64 GiB`, `-54.9%`, `20.448 dB`) | [**`prelude-base-MXFP4`**](https://huggingface.co/IteraCompute/prelude-base-MXFP4) (`7.44 GiB`, `-56.1%`, `19.007 dB`) | BF16 Embeddings & `lm_head` (`Qwen3` 9B) · **1× 10–12 GB+** |
| [`black-forest-labs/flung-8b`](https://huggingface.co/black-forest-labs/flung-8b) *(`CC-BY-NC-4.0`)* | [**`flung-8b-NVFP4`**](https://huggingface.co/IteraCompute/flung-8b-NVFP4) (`6.28 GiB`, `-62.7%`, `20.502 dB`) | [**`flung-8b-MXFP4`**](https://huggingface.co/IteraCompute/flung-8b-MXFP4) (`6.05 GiB`, `-64.0%`, `18.831 dB`) | BF16 Flow/Time/Self-Cond Heads (`CC-BY-NC-4.0`) · **1× 8–12 GB+** |

- **Complete 37-Model Collection:** [NVFP4 & MXFP4 Open-Weight Quantizations](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775) · **Reproducible Scripts & Colab Notebooks:** [`github.com/IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant)

---

## 中文简介

**IteraCompute**（重庆弈迭算人工智能科技有限公司）致力于构建开放权重 AI 推理基础设施与开源模型生态，提供统一兼容 OpenAI / Anthropic 的模型推理 API（[官网模型目录](https://iteracompute.com/models/) · [定价方案](https://iteracompute.com/pricing/) · [Auto 路由](https://iteracompute.com/auto/)）、本地优先的多 Agent 桌面 AI 主助手 **[IteraBot](https://iteracompute.com/harness/)**（[Microsoft Store 下载](https://apps.microsoft.com/detail/9MT45W3LQC6N)），以及持续更新的开源后训练与混合精度量化资产：

- **自研自适应思考模型家族 [`IteraCoder-Adaptive (0.8B / 2B / 4B / 9B)`](https://huggingface.co/collections/IteraCompute/iteracoder-adaptive-release-family-08b-2b-4b-6b18fca94c0b2c3f98c28deb)**：基于 `Qwen/Qwen3.5` 两阶段 `LoRA SFT + ORPO` 训练并逐比特保留全部视觉编码器与 `mtp.*` 投机解码层。旗舰 `4B` 在 36 题确定性评测 Pass@1 提升 **`+11.1 pp`**、`fast` 思考 Token 降低 **`32.6%`**；端侧 `0.8B` 量化后不足 `1 GiB` 且提速 **`1.18×`**；实验版 `9B` 与 `2B v2` 同步提供 `BF16` / `NVFP4` / `MXFP4` 全套权重、评测图表与完整原始记录。
- **`37` 套开源 `NVFP4` & `OCP MXFP4` 混合精度量化权重**：覆盖 `Qwen4-35B-A3B`、`SOV-Omni-1-Mini`、`Cohere Transcribe 2.0`、`Unlimited-OCR-2`、`MiniCPM5-15B-A2.5B`、`Molmo3-8B`、`Lumine2`、`cellgemma-e4b`、`Unlimited-SVG`、`granite-docling-v2-2b`、`PaddleOCR-VL-1.8`、`prelude-base`、`Nanbeige4.3-3B`、`flung-8b` 及 `IteraCoder (0.8B–9B)` 等 15 个前沿模型家族，全部公开实测逐层 SQNR、可视化显存对比与 `SHA256SUMS` 校验清单，配套训练、评测与流式量化脚本均已在 [GitHub](https://github.com/IteraCompute) 开源。

---

<details>
<summary><strong>Legacy Notice: Moving from Retired Qwen3.8-27B Hosted API to Auto (旧托管 API 迁移说明)</strong></summary>

<br>

The Free promotion has ended, and IteraCompute has retired the hosted `qwen/qwen3.8-27b` API. If your pre-cutoff top-ups still have a positive net value after refunds, you retain the monthly Auto allowance for your tier. Later top-ups cannot unlock or increase that allowance. [Check the legacy eligibility rules](https://iteracompute.com/free/).

1. Sign in and check your available Auto tokens in **Usage**. Wallet billing is optional and off by default.
2. Use an API key that permits `Auto`. Keep the OpenAI SDK base URL `https://api.iteracompute.com/v1` and set the request's `model` field to `Auto`. If you need a specific model, choose its exact ID from the [live catalog](https://iteracompute.com/models/).
3. Run the [first Auto request](https://iteracompute.com/auto/) and check the returned text before updating the rest of your application.

旧 Free 活动已结束，托管 API 已停用 `qwen/qwen3.8-27b`。活动结束前的充值扣除退款后仍为正的用户，可按保留档位使用每月 Auto 额度。请先在控制台「用量」查看可用额度，再用允许访问 `Auto` 的 Key，把请求的模型 ID 改为 `Auto`。[老用户权益说明](https://iteracompute.com/free/) · [Auto 接入示例](https://iteracompute.com/auto/)

</details>

---

## Resources & Privacy

- [Website](https://iteracompute.com/) · [Live Model Catalog](https://iteracompute.com/models/) · [IteraBot Desktop AI Assistant](https://iteracompute.com/harness/) · [Subscription Plans](https://iteracompute.com/pricing/#subscription-plans) · [API Documentation](https://iteracompute.com/docs.html) · [GitHub Organization](https://github.com/IteraCompute) · [Privacy Policy](https://iteracompute.com/privacy.html)
- Provider partnerships: [partnerships@iteracompute.com](mailto:partnerships@iteracompute.com)

Prompts and generated outputs are not retained by default. Operational metadata is processed only as needed for authentication, metering, reliability, abuse prevention, and billing.
