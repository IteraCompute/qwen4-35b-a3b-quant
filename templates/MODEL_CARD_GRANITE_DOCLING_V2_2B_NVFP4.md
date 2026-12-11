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
  - nvfp4
  - compressed-tensors
  - quantized
  - w4a16
  - blackwell
  - rtx-5090
  - vllm
  - multimodal
  - iteracompute
thumbnail: https://huggingface.co/IteraCompute/granite-docling-v2-2b-NVFP4/resolve/main/assets/iteracompute-cover.png
---

<div align="center">



<!-- ITERACOMPUTE_HERO_START -->
<p align="center">
  <a href="https://iteracompute.com/models/">
    <img src="assets/iteracompute-cover.png" alt="granite-docling-v2-2b-NVFP4 — IteraCompute" width="100%" />
  </a>
</p>
<!-- ITERACOMPUTE_HERO_END -->

# granite-docling-v2-2b — NVFP4 Mixed-Precision

**First open vLLM `compressed-tensors` `NVFP4` build of IBM's [`ibm-granite/granite-docling-v2-2b`](https://huggingface.co/ibm-granite/granite-docling-v2-2b) by [IteraCompute](https://iteracompute.com/).**  
**{{VRAM_SAVINGS_PCT}}% lower weight footprint (`{{SOURCE_GIB}} GiB` down to `{{TOTAL_GIB}} GiB`) · `{{MEAN_SQNR_DB}} dB` mean SQNR · 100% BF16 27-Layer Vision + DeepStack Mergers, 24 Self-Attention Blocks, 3 MTP Speculative Heads & 133.8K Embeddings**

[![Weights](https://img.shields.io/badge/Weights-{{TOTAL_GIB}}_GiB-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/granite-docling-v2-2b-NVFP4)
[![VRAM Savings](https://img.shields.io/badge/VRAM--{{VRAM_SAVINGS_PCT}}%25_vs_BF16-090D16?style=flat-square)](#memory--deployment-comparison)
[![Mean SQNR](https://img.shields.io/badge/Mean_SQNR-{{MEAN_SQNR_DB}}_dB-0055FF?style=flat-square)](#quantization-fidelity--architecture-map)
[![Format](https://img.shields.io/badge/Format-NVFP4_W4A16_compressed--tensors-090D16?style=flat-square)](#quantization-fidelity--architecture-map)
[![License](https://img.shields.io/badge/License-Apache_2.0-087DFF?style=flat-square)](https://huggingface.co/ibm-granite/granite-docling-v2-2b)
[![Sibling](https://img.shields.io/badge/MXFP4_Twin-3.35_GiB_|_19.03_dB-6366F1?style=flat-square)](https://huggingface.co/IteraCompute/granite-docling-v2-2b-MXFP4)
[![HF Collection](https://img.shields.io/badge/HF_Collection-37_FP4_Models-F59E0B?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)
[![Toolkit](https://img.shields.io/badge/Open_Toolkit-GitHub-090D16?style=flat-square&logo=github)](https://github.com/IteraCompute/qwen4-35b-a3b-quant)
[![IteraCompute API](https://img.shields.io/badge/API-iteracompute.com-087DFF?style=flat-square)](https://iteracompute.com/models/)
[![IteraBot Desktop](https://img.shields.io/badge/IteraBot-Desktop_AI_Assistant-10B981?style=flat-square)](https://iteracompute.com/harness/)

[Download & Verify](#download--verify) · [Serve with vLLM & Transformers](#serve-with-vllm--transformers) · [VRAM Comparison](#memory--deployment-comparison) · [NVFP4 vs MXFP4](#choosing-between-nvfp4-and-mxfp4) · [Architecture Map](#quantization-fidelity--architecture-map) · [中文说明](#中文说明)

</div>

---

## Highlights

- **First vLLM `compressed-tensors` `NVFP4` Build for CUDA/Blackwell (`{{TOTAL_GIB}} GiB` vs `{{SOURCE_GIB}} GiB` BF16):** Upstream [`ibm-granite/granite-docling-v2-2b`](https://huggingface.co/ibm-granite/granite-docling-v2-2b) converts dense multilingual document pages into structured **DocLang** XML (95.8% content 1-NED across 20,502 pages, OTSL tables, LaTeX formulas, 512×512 bounding boxes, and 3-token MTP speculative decoding). **`IteraCompute/granite-docling-v2-2b-NVFP4`** shrinks weights by **{{VRAM_SAVINGS_PCT}}%** (`{{TOTAL_GIB}} GiB`), leaving ample KV cache headroom on **6–8 GB+ NVIDIA Blackwell GPUs (RTX 5060 / 5070 / 5080 / 5090)** for high-concurrency `vllm serve` batches.
- **High Microscaling Fidelity (`{{MEAN_SQNR_DB}} dB` Mean SQNR, Min `{{MIN_SQNR_DB}} dB`):** Quantizes all **{{QUANTIZED_MATRICES}}** Granite text-backbone FFN matrices (`model.text_model.layers.0..23.mlp.{gate,up,down}_proj`, `[8192, 2048]` / `[2048, 8192]`) to **NVFP4 E2M1 (`group_size=16`)** with **FP8-E4M3 per-block scales** and **vLLM-aligned bit-identical shared `weight_global_scale`** across each `(gate_proj, up_proj)` pair.
- **100% Native BF16 on Vision, DeepStack Connectors, Attention & 3-Head MTP:**
  - **27-Layer Vision Encoder + DeepStack Mergers (`model.vision_model.*`, `892.9 MiB`):** Byte-for-byte native BF16 so tiny footnotes, dense CJK/Arabic glyphs, and 512×512 layout coordinates experience zero visual blur.
  - **All 24 Self-Attention Blocks (`model.text_model.layers.0..23.self_attn.*`, `480.0 MiB`):** Byte-for-byte native BF16 (`--protect-attention`) to protect 131K long-page DocLang XML nesting and OTSL table alignment.
  - **All 3 MTP Speculative Decoding Heads (`mtp.layers.0..2.*`, `396.1 MiB`) & 133.8K Embeddings / `lm_head` (`1,045.3 MiB`):** Byte-for-byte native BF16 (`{{PROTECTED_BF16_GIB}} GiB` total protected tensors), preserving `--speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'` throughput and `<doclang>` special location tokens.
- **100% Open & Verifiable:** Built from pinned commit `{{SOURCE_REVISION}}` of [`ibm-granite/granite-docling-v2-2b`](https://huggingface.co/ibm-granite/granite-docling-v2-2b) (Apache 2.0) with structural preflight validation (`scripts/validate_artifact.py`), full `SHA256SUMS`, `quantization-run.json`, and 1-click Colab notebook at [`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant).

---

## Memory & Deployment Comparison

<!-- ITERACOMPUTE_QUANT_CHART_START -->
<p align="center">
  <img src="assets/iteracompute-quant-chart.png" alt="granite-docling-v2-2b-NVFP4 VRAM Compression & SQNR Telemetry" width="100%" />
</p>
<!-- ITERACOMPUTE_QUANT_CHART_END -->

| Checkpoint | Safetensors Size | VRAM vs BF16 | Mean FFN SQNR | Practical Single-GPU Tier |
| --- | ---: | ---: | ---: | --- |
| [`ibm-granite/granite-docling-v2-2b`](https://huggingface.co/ibm-granite/granite-docling-v2-2b) *(BF16)* | {{SOURCE_GIB}} GiB (`{{SOURCE_GB}} GB`) | Baseline | Reference | 8–16 GB+ *(tight at high batch concurrency)* |
| [**`IteraCompute/granite-docling-v2-2b-NVFP4`**](https://huggingface.co/IteraCompute/granite-docling-v2-2b-NVFP4) *(this repo)* | **{{TOTAL_GIB}} GiB** (`{{TOTAL_GB}} GB`) | **-{{VRAM_SAVINGS_PCT}}%** | **{{MEAN_SQNR_DB}} dB** | **6–8 GB+ NVIDIA Blackwell (RTX 5070 / 5080 / 5090)** |
| [**`IteraCompute/granite-docling-v2-2b-MXFP4`**](https://huggingface.co/IteraCompute/granite-docling-v2-2b-MXFP4) *(sister build)* | **3.35 GiB** (`3.59 GB`) | **-33.1%** | **19.029 dB** | **4–8 GB+ (Blackwell / RTX 30–40 & Hopper Marlin / ROCm)** |

*Exact safetensors breakdown of this checkpoint: quantized NVFP4 FFN + scale tensors = `{{QUANT_SHARDS_GIB}} GiB`, native BF16 protected tensors (`vision_model`, `deepstack_mergers`, `self_attn`, `mtp.layers.*`, `embed_tokens`, `lm_head`, norms) = `{{PROTECTED_BF16_GIB}} GiB` across `{{OUTPUT_SHARDS}}` shard(s) (`{{TOTAL_OUTPUT_TENSORS}}` tensors).*

---

## Choosing Between NVFP4 and MXFP4

| Priority | Recommended Build | Why |
| --- | --- | --- |
| **Highest FFN weight fidelity + NVIDIA Blackwell (RTX 5070 / 5080 / 5090 / B200)** | [**`IteraCompute/granite-docling-v2-2b-NVFP4`**](https://huggingface.co/IteraCompute/granite-docling-v2-2b-NVFP4) *(this repo)* | Finer `group_size=16` + FP8-E4M3 block scales yield **`{{MEAN_SQNR_DB}} dB`** SQNR (RMSE ≈ `{{RMSE_PCT}}%`) with vLLM `NVFP4A16`. |
| **Broadest cross-GPU support (RTX 3090 / 4090 / A100 / H100 Marlin W4A16 + Blackwell + AMD ROCm)** | [`IteraCompute/granite-docling-v2-2b-MXFP4`](https://huggingface.co/IteraCompute/granite-docling-v2-2b-MXFP4) | Open OCP MXFP4 (`group_size=32`, E8M0 MSE-searched scales) runs across Ampere, Ada, Hopper, Blackwell, and ROCm. |

---

## Download & Verify

```bash
hf download IteraCompute/granite-docling-v2-2b-NVFP4 --local-dir ./granite-docling-v2-2b-NVFP4
cd granite-docling-v2-2b-NVFP4
sha256sum -c SHA256SUMS
```

---

## Serve with vLLM & Transformers

### vLLM (with Preserved 3-Head MTP Speculative Decoding)

```bash
vllm serve ./granite-docling-v2-2b-NVFP4 \
  --served-model-name granite-docling-v2-2b-nvfp4 \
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
| Granite Text FFN (`model.text_model.layers.0..23.mlp.{gate,up,down}_proj`, `{{QUANTIZED_MATRICES}}` matrices) | **NVFP4 (W4A16)** | E2M1 4-bit weights, `group_size=16`, FP8-E4M3 scales, shared `(gate_proj, up_proj)` FP32 global scale (`{{QUANT_SHARDS_GIB}} GiB`, mean SQNR **`{{MEAN_SQNR_DB}} dB`**, min `{{MIN_SQNR_DB}} dB`) |
| 27-Layer Vision Encoder + DeepStack Mergers (`model.vision_model.*`, `892.9 MiB`) | **BF16 (Unchanged)** | Preserves dense OCR glyphs, formulas, OTSL table gridlines & 512×512 bounding boxes |
| 24 Text Self-Attention Blocks (`model.text_model.layers.0..23.self_attn.*`, `480.0 MiB`) | **BF16 (Unchanged)** | Preserves 131K page-level DocLang XML structure and reading order |
| 3 MTP Speculative Heads (`mtp.layers.0..2.*`, `396.1 MiB`), `embed_tokens`, `lm_head` & Norms | **BF16 (Unchanged)** | Preserves 3-token MTP drafting speed and exact DocLang special token logits (`{{PROTECTED_BF16_GIB}} GiB` protected total) |

- **Pinned Upstream Commit:** [`ibm-granite/granite-docling-v2-2b`](https://huggingface.co/ibm-granite/granite-docling-v2-2b) @ `{{SOURCE_REVISION_SHORT}}` (`{{SOURCE_REVISION}}`)
- **Integrity:** `{{OUTPUT_SHARDS}}` shard(s), `{{TOTAL_OUTPUT_TENSORS}}` tensors, verified `SHA256SUMS` & `quantization-run.json`

---

## 中文说明

**`IteraCompute/granite-docling-v2-2b-NVFP4`** 是 [IteraCompute](https://iteracompute.com/) 基于 IBM 开源文档解析多模态旗舰模型 [`ibm-granite/granite-docling-v2-2b`](https://huggingface.co/ibm-granite/granite-docling-v2-2b)（Apache 2.0，commit `{{SOURCE_REVISION_SHORT}}`，支持中/英/日/韩/阿/欧等 12 种语言文档版面分析、表格 OTSL、LaTeX 公式、手写体与 512×512 坐标输出并输出结构化 DocLang）构建的全网首批 vLLM `compressed-tensors` **`NVFP4`**（`group_size=16`）混合精度量化版本：

- **权重体积从 {{SOURCE_GIB}} GiB 压缩至 {{TOTAL_GIB}} GiB（节省 {{VRAM_SAVINGS_PCT}}%）**：全量 **{{QUANTIZED_MATRICES}}** 个文本主干 FFN 矩阵实测平均重建信噪比达 **`{{MEAN_SQNR_DB}} dB`**，可在 6–8 GB+ NVIDIA Blackwell 单卡上高并发部署 `vllm serve`。
- **视觉前端 + 注意力 + 3 层 MTP 投机解码头 100% 原生 BF16 保护**：完整保留 **27 层视觉编码器与 DeepStack 融合器（`model.vision_model.*`）**、**24 层文本自注意力（`self_attn.*`）**、**全部 3 层 MTP 投机解码头（`mtp.layers.*`）** 以及 **133.8K 词表与 `lm_head`** 原生精度，不损失小字 OCR、表格坐标或 MTP 3-Token 加速比。
- **跨代显卡姊妹版**：如使用 RTX 3090 / 4090 / A100 / H100（Marlin W4A16）或 AMD ROCm，推荐选用 [`IteraCompute/granite-docling-v2-2b-MXFP4`](https://huggingface.co/IteraCompute/granite-docling-v2-2b-MXFP4)（**3.35 GiB**，节省 **33.1%**，`19.029 dB` SQNR）。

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
