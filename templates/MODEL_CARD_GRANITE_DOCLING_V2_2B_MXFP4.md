---
license: apache-2.0
base_model: ibm-granite/granite-docling-v2-2b
base_model_relation: quantized
library_name: vllm
pipeline_tag: image-text-to-text
language:
  - en
  - zh
  - ja
  - ko
  - ar
  - de
  - es
  - fr
  - it
  - nl
  - pl
  - pt
tags:
  - granite_docling
  - granite
  - docling
  - doclang
  - ocr
  - document-parsing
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
thumbnail: https://huggingface.co/IteraCompute/granite-docling-v2-2b-MXFP4/resolve/main/assets/iteracompute-cover.png
---

<div align="center">



<!-- ITERACOMPUTE_HERO_START -->
<p align="center">
  <a href="https://iteracompute.com/models/">
    <img src="assets/iteracompute-cover.png" alt="granite-docling-v2-2b-MXFP4 — IteraCompute" width="100%" />
  </a>
</p>
<!-- ITERACOMPUTE_HERO_END -->

# granite-docling-v2-2b — MXFP4 Mixed-Precision

**First open vLLM `compressed-tensors` `OCP MXFP4` build of IBM's [`ibm-granite/granite-docling-v2-2b`](https://huggingface.co/ibm-granite/granite-docling-v2-2b) by [IteraCompute](https://iteracompute.com/).**  
**{{VRAM_SAVINGS_PCT}}% lower weight footprint (`{{SOURCE_GIB}} GiB` down to `{{TOTAL_GIB}} GiB`) · `{{MEAN_SQNR_DB}} dB` MSE-searched SQNR · Blackwell, RTX 30/40 & Hopper Marlin, and AMD ROCm**

[![Weights](https://img.shields.io/badge/Weights-{{TOTAL_GIB}}_GiB-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/granite-docling-v2-2b-MXFP4)
[![VRAM Savings](https://img.shields.io/badge/VRAM--{{VRAM_SAVINGS_PCT}}%25_vs_BF16-090D16?style=flat-square)](#memory--deployment-comparison)
[![Mean SQNR](https://img.shields.io/badge/Mean_SQNR-{{MEAN_SQNR_DB}}_dB-0055FF?style=flat-square)](#quantization-fidelity--architecture-map)
[![Format](https://img.shields.io/badge/Format-OCP_MXFP4_compressed--tensors-090D16?style=flat-square)](#quantization-fidelity--architecture-map)
[![License](https://img.shields.io/badge/License-Apache_2.0-087DFF?style=flat-square)](https://huggingface.co/ibm-granite/granite-docling-v2-2b)
[![Sibling](https://img.shields.io/badge/NVFP4_Twin-3.38_GiB_|_20.47_dB-6366F1?style=flat-square)](https://huggingface.co/IteraCompute/granite-docling-v2-2b-NVFP4)
[![HF Collection](https://img.shields.io/badge/HF_Collection-37_FP4_Models-F59E0B?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)
[![Toolkit](https://img.shields.io/badge/Open_Toolkit-GitHub-090D16?style=flat-square&logo=github)](https://github.com/IteraCompute/qwen4-35b-a3b-quant)
[![IteraCompute API](https://img.shields.io/badge/API-iteracompute.com-087DFF?style=flat-square)](https://iteracompute.com/models/)
[![IteraBot Desktop](https://img.shields.io/badge/IteraBot-Desktop_AI_Assistant-10B981?style=flat-square)](https://iteracompute.com/harness/)

[Download & Verify](#download--verify) · [Serve with vLLM & Transformers](#serve-with-vllm--transformers) · [VRAM Comparison](#memory--deployment-comparison) · [MXFP4 vs NVFP4](#choosing-between-mxfp4-and-nvfp4) · [Architecture Map](#quantization-fidelity--architecture-map) · [中文说明](#中文说明)

</div>

---

## Highlights

- **First vLLM `compressed-tensors` `OCP MXFP4` Build Across GPU Generations (`{{TOTAL_GIB}} GiB` vs `{{SOURCE_GIB}} GiB` BF16):** Compresses IBM's 12-language document-to-DocLang model (`95.8%` content 1-NED across 20,502 pages, OTSL tables, LaTeX formulas, 512×512 bounding boxes, and 3-token MTP speculative decoding) by **{{VRAM_SAVINGS_PCT}}%** — fitting comfortably on **4–8 GB+ edge GPUs (RTX 3060 / 4060 / 4090 / 5070 / 5090)**, **Ampere/Hopper servers (A100 / L40S / H100 via vLLM Marlin W4A16)**, and **AMD Instinct ROCm**.
- **Per-Block E8M0 MSE Scale Search (`{{MEAN_SQNR_DB}} dB` Mean SQNR, Min `{{MIN_SQNR_DB}} dB`):** Every 32-element block across all **{{QUANTIZED_MATRICES}}** Granite text-backbone FFN matrices (`model.text_model.layers.0..23.mlp.{gate,up,down}_proj`) evaluates a 3-candidate E8M0 power-of-2 exponent search (`floor(log2(amax/6)) + {-1, 0, +1}`) to minimize squared weight reconstruction error.
- **100% Native BF16 on Vision, DeepStack Connectors, Attention & 3-Head MTP:** Preserves the entire **27-layer Vision Encoder + DeepStack Mergers (`model.vision_model.*`, `892.9 MiB`)**, all **24 Self-Attention blocks (`self_attn.*`, `480.0 MiB`)**, all **3 MTP Speculative Decoding heads (`mtp.layers.0..2.*`, `396.1 MiB`)**, and **133.8K embeddings + `lm_head` (`1,045.3 MiB`)** byte-for-byte in native BF16 (`{{PROTECTED_BF16_GIB}} GiB`).
- **100% Open & Verifiable:** Built from pinned commit `{{SOURCE_REVISION}}` of [`ibm-granite/granite-docling-v2-2b`](https://huggingface.co/ibm-granite/granite-docling-v2-2b) (Apache 2.0) with structural preflight validation (`scripts/validate_artifact.py`), full `SHA256SUMS`, `quantization-run.json`, and 1-click Colab notebook at [`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant).

---

## Memory & Deployment Comparison

<!-- ITERACOMPUTE_QUANT_CHART_START -->
<p align="center">
  <img src="assets/iteracompute-quant-chart.png" alt="granite-docling-v2-2b-MXFP4 VRAM Compression & SQNR Telemetry" width="100%" />
</p>
<!-- ITERACOMPUTE_QUANT_CHART_END -->

| Checkpoint | Safetensors Size | VRAM vs BF16 | Mean FFN SQNR | Supported GPU Ecosystems |
| --- | ---: | ---: | ---: | --- |
| [`ibm-granite/granite-docling-v2-2b`](https://huggingface.co/ibm-granite/granite-docling-v2-2b) *(BF16)* | {{SOURCE_GIB}} GiB (`{{SOURCE_GB}} GB`) | Baseline | Reference | 8–16 GB+ *(tight at high batch concurrency)* |
| [**`IteraCompute/granite-docling-v2-2b-NVFP4`**](https://huggingface.co/IteraCompute/granite-docling-v2-2b-NVFP4) *(sister build)* | **3.38 GiB** (`3.63 GB`) | **-32.4%** | **20.466 dB** | NVIDIA Blackwell (`group_size=16` highest SQNR) |
| [**`IteraCompute/granite-docling-v2-2b-MXFP4`**](https://huggingface.co/IteraCompute/granite-docling-v2-2b-MXFP4) *(this repo)* | **{{TOTAL_GIB}} GiB** (`{{TOTAL_GB}} GB`) | **-{{VRAM_SAVINGS_PCT}}%** | **{{MEAN_SQNR_DB}} dB** | **Blackwell · RTX 30/40 & Hopper Marlin W4A16 · AMD ROCm** |

*Exact safetensors breakdown of this checkpoint: quantized MXFP4 FFN + E8M0 scale tensors = `{{QUANT_SHARDS_GIB}} GiB`, native BF16 protected tensors (`vision_model`, `deepstack_mergers`, `self_attn`, `mtp.layers.*`, `embed_tokens`, `lm_head`, norms) = `{{PROTECTED_BF16_GIB}} GiB` across `{{OUTPUT_SHARDS}}` shard(s) (`{{TOTAL_OUTPUT_TENSORS}}` tensors).*

---

## Choosing Between MXFP4 and NVFP4

| Priority | Recommended Build | Why |
| --- | --- | --- |
| **Broadest cross-GPU support (RTX 3090 / 4090 / A100 / H100 Marlin + Blackwell + AMD ROCm) & lowest VRAM** | [**`IteraCompute/granite-docling-v2-2b-MXFP4`**](https://huggingface.co/IteraCompute/granite-docling-v2-2b-MXFP4) *(this repo)* | Open OCP MXFP4 (`{{TOTAL_GIB}} GiB`, **-{{VRAM_SAVINGS_PCT}}%** vs BF16) runs across Ampere, Ada, Hopper, Blackwell, and ROCm. |
| **Highest FFN weight fidelity (+~1.5 dB SQNR) on NVIDIA Blackwell** | [`IteraCompute/granite-docling-v2-2b-NVFP4`](https://huggingface.co/IteraCompute/granite-docling-v2-2b-NVFP4) | Finer `group_size=16` + FP8-E4M3 block scales maximize FFN SNR on RTX 50-series / B200. |

---

## Download & Verify

```bash
hf download IteraCompute/granite-docling-v2-2b-MXFP4 --local-dir ./granite-docling-v2-2b-MXFP4
cd granite-docling-v2-2b-MXFP4
sha256sum -c SHA256SUMS
```

---

## Serve with vLLM & Transformers

### vLLM (with Preserved 3-Head MTP Speculative Decoding)

```bash
vllm serve ./granite-docling-v2-2b-MXFP4 \
  --served-model-name granite-docling-v2-2b-mxfp4 \
  --model-impl transformers \
  --max-model-len 32768 \
  --max-num-batched-tokens 16384 \
  --limit-mm-per-prompt '{"image": 1}' \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}' \
  --gpu-memory-utilization 0.90
```

> **DocLang Tip:** Always pass `skip_special_tokens=False` in OpenAI API `extra_body={"skip_special_tokens": False}` (or `processor.decode(..., skip_special_tokens=False)` in Transformers) so DocLang tags and 512×512 bounding-box location tokens are preserved for `docling-core`.

---

## Quantization Fidelity & Architecture Map

| Module Group | Precision | Details |
| --- | --- | --- |
| Granite Text FFN (`model.text_model.layers.0..23.mlp.{gate,up,down}_proj`, `{{QUANTIZED_MATRICES}}` matrices) | **OCP MXFP4** | E2M1 4-bit weights, `group_size=32`, E8M0 `uint8` MSE-searched block scales (`{{QUANT_SHARDS_GIB}} GiB`, mean SQNR **`{{MEAN_SQNR_DB}} dB`**, min `{{MIN_SQNR_DB}} dB`) |
| 27-Layer Vision Encoder + DeepStack Mergers (`model.vision_model.*`, `892.9 MiB`) | **BF16 (Unchanged)** | Preserves dense OCR glyphs, formulas, OTSL table gridlines & 512×512 bounding boxes |
| 24 Text Self-Attention Blocks (`model.text_model.layers.0..23.self_attn.*`, `480.0 MiB`) | **BF16 (Unchanged)** | Preserves 131K page-level DocLang XML structure and reading order |
| 3 MTP Speculative Heads (`mtp.layers.0..2.*`, `396.1 MiB`), `embed_tokens`, `lm_head` & Norms | **BF16 (Unchanged)** | Preserves 3-token MTP drafting speed and exact DocLang special token logits (`{{PROTECTED_BF16_GIB}} GiB` protected total) |

- **Pinned Upstream Commit:** [`ibm-granite/granite-docling-v2-2b`](https://huggingface.co/ibm-granite/granite-docling-v2-2b) @ `{{SOURCE_REVISION_SHORT}}` (`{{SOURCE_REVISION}}`)
- **Integrity:** `{{OUTPUT_SHARDS}}` shard(s), `{{TOTAL_OUTPUT_TENSORS}}` tensors, verified `SHA256SUMS` & `quantization-run.json`

---

## 中文说明

**`IteraCompute/granite-docling-v2-2b-MXFP4`** 是 [IteraCompute](https://iteracompute.com/) 基于 IBM 开源文档解析多模态旗舰模型 [`ibm-granite/granite-docling-v2-2b`](https://huggingface.co/ibm-granite/granite-docling-v2-2b)（Apache 2.0，commit `{{SOURCE_REVISION_SHORT}}`，支持 12 种语言文档版面分析、表格 OTSL、LaTeX 公式与 512×512 坐标输出）构建的全网首批 **开放标准 `OCP MXFP4`（`compressed-tensors`）混合精度量化版本**：

- **跨代显卡通吃 + 显存直降 {{VRAM_SAVINGS_PCT}}%**：权重从 **{{SOURCE_GIB}} GiB** 压缩至 **{{TOTAL_GIB}} GiB**，**4–8 GB+ 消费级显卡（RTX 3060 / 4090 / 5070 / 5090）**、**A100 / H100（Marlin W4A16）** 以及 **AMD ROCm** 均可直接流畅部署。
- **逐块 E8M0 MSE 搜索 + 视觉/注意力/MTP 100% 原始精度保护**：**{{QUANTIZED_MATRICES}}** 个文本 FFN 矩阵实测平均重建信噪比达 **`{{MEAN_SQNR_DB}} dB`**，同时完整保留 **27 层视觉编码器与 DeepStack 融合器（`model.vision_model.*`）**、**24 层文本自注意力**、**全部 3 层 MTP 投机解码头** 与 **133.8K 词表 / `lm_head`** 原生 BF16 精度。Blackwell 专属更高信噪比版本见 [`IteraCompute/granite-docling-v2-2b-NVFP4`](https://huggingface.co/IteraCompute/granite-docling-v2-2b-NVFP4)（**3.38 GiB**，`20.466 dB` SQNR）。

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
<sub>Independent community quantization under Apache 2.0, unaffiliated with IBM, NVIDIA, or AMD. Full provenance in `quantization-run.json`.</sub>

</div>
