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
thumbnail: https://huggingface.co/IteraCompute/SICO-GUI-4B-MXFP4/resolve/main/assets/iteracompute-cover.png
---

<div align="center">



<!-- ITERACOMPUTE_HERO_START -->
<p align="center">
  <a href="https://iteracompute.com/models/">
    <img src="assets/iteracompute-cover.png" alt="SICO-GUI-4B-MXFP4 — IteraCompute" width="100%" />
  </a>
</p>
<!-- ITERACOMPUTE_HERO_END -->

# Sico-GUI-4B — MXFP4 Mixed-Precision

**vLLM-ready `MXFP4` (`compressed-tensors`) build of [`microsoft/Sico-GUI-4B`](https://huggingface.co/microsoft/Sico-GUI-4B) by [IteraCompute](https://iteracompute.com/).**  
**{{VRAM_SAVINGS_PCT}}% lower weight footprint ({{SOURCE_GIB}} GiB → {{TOTAL_GIB}} GiB) · {{MEAN_SQNR_DB_2}} dB mean SQNR · 100% BF16 protected embeddings, norms, vision & MTP**

[![Weights](https://img.shields.io/badge/Weights-{{TOTAL_GIB}}_GiB-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/Sico-GUI-4B-MXFP4)
[![VRAM Savings](https://img.shields.io/badge/VRAM--{{VRAM_SAVINGS_PCT}}%25_vs_BF16-090D16?style=flat-square)](#memory--fidelity-summary)
[![SQNR](https://img.shields.io/badge/Mean_SQNR-{{MEAN_SQNR_DB}}_dB-0055FF?style=flat-square)](#memory--fidelity-summary)
[![License](https://img.shields.io/badge/License-mit-087DFF?style=flat-square)](https://huggingface.co/microsoft/Sico-GUI-4B)
[![IteraCompute API](https://img.shields.io/badge/API-iteracompute.com-087DFF?style=flat-square)](https://iteracompute.com/models/)
[![IteraBot Desktop](https://img.shields.io/badge/IteraBot-Desktop_AI_Assistant-10B981?style=flat-square)](https://iteracompute.com/harness/)

</div>

---

## Memory & Fidelity Summary

<!-- ITERACOMPUTE_QUANT_CHART_START -->
<p align="center">
  <img src="assets/iteracompute-quant-chart.png" alt="SICO-GUI-4B-MXFP4 VRAM Compression & SQNR Telemetry" width="100%" />
</p>
<!-- ITERACOMPUTE_QUANT_CHART_END -->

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
