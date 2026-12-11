---
license: mit
base_model: baidu/Unlimited-OCR-2
base_model_relation: quantized
library_name: vllm
pipeline_tag: image-text-to-text
language:
  - en
  - zh
tags:
  - unlimited-ocr
  - deepseek_ocr
  - ocr
  - document-parsing
  - sr-swa
  - moe
  - nvfp4
  - compressed-tensors
  - quantized
  - w4a16
  - blackwell
  - rtx-5090
  - vllm
  - sglang
  - multimodal
  - iteracompute
thumbnail: https://huggingface.co/IteraCompute/Unlimited-OCR-2-NVFP4/resolve/main/assets/iteracompute-cover.png
---

<div align="center">



<!-- ITERACOMPUTE_HERO_START -->
<p align="center">
  <a href="https://iteracompute.com/models/">
    <img src="assets/iteracompute-cover.png" alt="Unlimited-OCR-2-NVFP4 — IteraCompute" width="100%" />
  </a>
</p>
<!-- ITERACOMPUTE_HERO_END -->

# Unlimited-OCR-2 — NVFP4 Mixed-Precision

**First standard `compressed-tensors` `NVFP4` (W4A16) build of Baidu's unlimited-horizon OCR MoE ([`baidu/Unlimited-OCR-2`](https://huggingface.co/baidu/Unlimited-OCR-2)) by [IteraCompute](https://iteracompute.com/).**  
**{{VRAM_SAVINGS_PCT}}% lower weight footprint (`{{SOURCE_GIB}} GiB` down to `{{TOTAL_GIB}} GiB`) · `{{MEAN_SQNR_DB}} dB` MoE SQNR · 100% BF16 DeepEncoder (CLIP-L + SAM-ViT-B + Projector), SR-SWA/DASH Sparse Attention, Shared Experts & Routers**

[![Weights](https://img.shields.io/badge/Weights-{{TOTAL_GIB}}_GiB-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/Unlimited-OCR-2-NVFP4)
[![VRAM Savings](https://img.shields.io/badge/VRAM--{{VRAM_SAVINGS_PCT}}%25_vs_BF16-090D16?style=flat-square)](#memory--deployment-comparison)
[![Mean SQNR](https://img.shields.io/badge/MoE_SQNR-{{MEAN_SQNR_DB}}_dB-0055FF?style=flat-square)](#quantization-fidelity--architecture-map)
[![Format](https://img.shields.io/badge/Format-NVFP4_W4A16_compressed--tensors-090D16?style=flat-square)](#quantization-fidelity--architecture-map)
[![License](https://img.shields.io/badge/License-MIT-087DFF?style=flat-square)](https://huggingface.co/baidu/Unlimited-OCR-2)
[![Sibling](https://img.shields.io/badge/MXFP4_Twin-Unlimited--OCR--2--MXFP4-6366F1?style=flat-square)](https://huggingface.co/IteraCompute/Unlimited-OCR-2-MXFP4)
[![Toolkit](https://img.shields.io/badge/Open_Toolkit-GitHub-090D16?style=flat-square&logo=github)](https://github.com/IteraCompute/qwen4-35b-a3b-quant)
[![IteraCompute API](https://img.shields.io/badge/API-iteracompute.com-087DFF?style=flat-square)](https://iteracompute.com/models/)
[![IteraBot Desktop](https://img.shields.io/badge/IteraBot-Desktop_AI_Assistant-10B981?style=flat-square)](https://iteracompute.com/harness/)

[Download & Verify](#download--verify) · [Usage](#usage) · [VRAM Comparison](#memory--deployment-comparison) · [NVFP4 vs MXFP4](#choosing-between-nvfp4-and-mxfp4) · [Architecture Map](#quantization-fidelity--architecture-map) · [中文说明](#中文说明)

</div>

---

## Highlights

- **Ultra-Compact Unlimited-Horizon Document Parsing (`{{TOTAL_GIB}} GiB` vs `{{SOURCE_GIB}} GiB` BF16):** Upstream [`baidu/Unlimited-OCR-2`](https://huggingface.co/baidu/Unlimited-OCR-2) (`UnlimitedOCRForCausalLM`, ~0.5B active parameters per token, Sparse Reference Sliding Window Attention `SR-SWA` with 128K YARN context for 100+ page documents) reaches SOTA on MPDocBench and MarathonDocBench. **`IteraCompute/Unlimited-OCR-2-NVFP4`** compresses weights by **{{VRAM_SAVINGS_PCT}}%** (`{{TOTAL_GIB}} GiB`), fitting effortlessly on **6–8 GB+ NVIDIA Blackwell GPUs (RTX 5060 / 5070 / 5080 / 5090)** with generous KV cache room.
- **High Microscaling Fidelity (`{{MEAN_SQNR_DB}} dB` Mean SQNR, Min `{{MIN_SQNR_DB}} dB`):** Quantizes all **{{QUANTIZED_MATRICES}}** routed MoE expert and Layer-0 dense FFN matrices (`2,112` routed expert matrices + `3` dense MLP matrices) to **NVFP4 E2M1 (`group_size=16`)** with **FP8-E4M3 per-block scales** and **vLLM-aligned bit-identical shared `weight_global_scale`** across each `(gate_proj, up_proj)` pair.
- **100% Native BF16 on DeepEncoder, SR-SWA / DASH Attention, Shared Experts & Routers:**
  - **Complete DeepEncoder (`model.vision_model.*`, `model.sam_model.*`, `model.projector.*`, `765.6 MiB`):** Byte-for-byte native BF16 across CLIP-L-14, SAM-ViT-B, and `MlpProjector` so small print, dense tables, and mathematical equations retain crisp legibility.
  - **All 12 Self-Attention + DASH Sparse Attention Blocks (`--protect-attention`):** Byte-for-byte native BF16 so `SR-SWA` working-reference routing remains exact across hundred-page documents.
  - **All 11 Shared Experts (`mlp.shared_experts.*`), 11 MoE Routers (`mlp.gate`), `embed_tokens`, `lm_head`, and Norms:** Byte-for-byte native BF16 (`{{PROTECTED_BF16_GIB}} GiB` total protected tensors).
- **100% Open & Verifiable:** Built from pinned commit `{{SOURCE_REVISION}}` of [`baidu/Unlimited-OCR-2`](https://huggingface.co/baidu/Unlimited-OCR-2) (MIT License) with structural preflight validation (`scripts/validate_artifact.py`), full `SHA256SUMS`, `quantization-run.json`, and 1-click Colab notebook at [`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant).

---

## Memory & Deployment Comparison

<!-- ITERACOMPUTE_QUANT_CHART_START -->
<p align="center">
  <img src="assets/iteracompute-quant-chart.png" alt="Unlimited-OCR-2-NVFP4 VRAM Compression & SQNR Telemetry" width="100%" />
</p>
<!-- ITERACOMPUTE_QUANT_CHART_END -->

| Checkpoint | Safetensors Size | VRAM vs BF16 | Mean MoE SQNR | Practical Single-GPU Tier |
| --- | ---: | ---: | ---: | --- |
| [`baidu/Unlimited-OCR-2`](https://huggingface.co/baidu/Unlimited-OCR-2) *(BF16)* | {{SOURCE_GIB}} GiB (`{{SOURCE_GB}} GB`) | Baseline | Reference | 12–16 GB+ *(with long-horizon KV cache)* |
| [**`IteraCompute/Unlimited-OCR-2-NVFP4`**](https://huggingface.co/IteraCompute/Unlimited-OCR-2-NVFP4) *(this repo)* | **{{TOTAL_GIB}} GiB** (`{{TOTAL_GB}} GB`) | **-{{VRAM_SAVINGS_PCT}}%** | **{{MEAN_SQNR_DB}} dB** | **6–8 GB+ NVIDIA Blackwell (RTX 5070 / 5080 / 5090)** |
| [`IteraCompute/Unlimited-OCR-2-MXFP4`](https://huggingface.co/IteraCompute/Unlimited-OCR-2-MXFP4) *(sister build)* | ~2.9 GiB *(see repo)* | ~-53% | Measured in repo | **4–8 GB+ (Blackwell / RTX 30–40 & Hopper Marlin / ROCm)** |

*Exact safetensors breakdown of this checkpoint: quantized NVFP4 MoE/FFN + scale tensors = `{{QUANT_SHARDS_GIB}} GiB`, native BF16 protected tensors (`vision_model`, `sam_model`, `projector`, `self_attn` + DASH sparse attention, `shared_experts`, `mlp.gate`, `embed_tokens`, `lm_head`, norms) = `{{PROTECTED_BF16_GIB}} GiB` across `{{OUTPUT_SHARDS}}` shard(s) (`{{TOTAL_OUTPUT_TENSORS}}` tensors).*

---

## Choosing Between NVFP4 and MXFP4

| Priority | Recommended Build | Why |
| --- | --- | --- |
| **Highest expert weight fidelity + NVIDIA Blackwell** | [**`IteraCompute/Unlimited-OCR-2-NVFP4`**](https://huggingface.co/IteraCompute/Unlimited-OCR-2-NVFP4) *(this repo)* | Finer `group_size=16` + FP8-E4M3 block scales yield **`{{MEAN_SQNR_DB}} dB`** SQNR (RMSE ≈ `{{RMSE_PCT}}%`). |
| **Broadest cross-GPU support (RTX 30/40 & Hopper Marlin W4A16 + Blackwell + AMD ROCm)** | [`IteraCompute/Unlimited-OCR-2-MXFP4`](https://huggingface.co/IteraCompute/Unlimited-OCR-2-MXFP4) | Open OCP MXFP4 (`group_size=32`, E8M0 MSE scales) runs across Ampere, Ada, Hopper, Blackwell, and ROCm. |

---

## Download & Verify

```bash
hf download IteraCompute/Unlimited-OCR-2-NVFP4 --local-dir ./Unlimited-OCR-2-NVFP4
cd Unlimited-OCR-2-NVFP4
sha256sum -c SHA256SUMS
```

---

## Usage

Supports SGLang / vLLM (`compressed-tensors` `nvfp4-pack-quantized`) and Transformers with `--trust-remote-code`:

```bash
vllm serve ./Unlimited-OCR-2-NVFP4 \
  --served-model-name unlimited-ocr-2-nvfp4 \
  --trust-remote-code \
  --gpu-memory-utilization 0.85
```

---

## Quantization Fidelity & Architecture Map

| Module Group | Precision | Details |
| --- | --- | --- |
| Routed MoE Experts (`layers.1..11.mlp.experts.0..63.{gate,up,down}_proj`, 2,112 matrices) + Layer 0 Dense MLP (3 matrices) | **NVFP4 (W4A16)** | E2M1 4-bit weights, `group_size=16`, FP8-E4M3 scales, shared `(gate_proj, up_proj)` FP32 global scale (`{{QUANT_SHARDS_GIB}} GiB`, mean SQNR **`{{MEAN_SQNR_DB}} dB`**, min `{{MIN_SQNR_DB}} dB`) |
| Complete DeepEncoder (`model.vision_model.*`, `model.sam_model.*`, `model.projector.*`) | **BF16 (Unchanged)** | Preserves CLIP-L-14 + SAM-ViT-B high-resolution OCR legibility |
| All 12 Self-Attention & SR-SWA / DASH Sparse Attention Blocks (`model.layers.0..11.self_attn.*`) | **BF16 (Unchanged)** | Preserves 100+ page unlimited-horizon reference routing |
| 11 Shared Experts (`mlp.shared_experts.*`), 11 Routers (`mlp.gate`), `embed_tokens`, `lm_head` & Norms | **BF16 (Unchanged)** | Preserves top-6-of-64 expert routing & OCR markup calibration (`{{PROTECTED_BF16_GIB}} GiB` protected total) |

- **Pinned Upstream Commit:** [`baidu/Unlimited-OCR-2`](https://huggingface.co/baidu/Unlimited-OCR-2) @ `{{SOURCE_REVISION_SHORT}}` (`{{SOURCE_REVISION}}`)
- **Integrity:** `{{OUTPUT_SHARDS}}` shard(s), `{{TOTAL_OUTPUT_TENSORS}}` tensors, verified `SHA256SUMS` & `quantization-run.json`

---

## 中文说明

**`IteraCompute/Unlimited-OCR-2-NVFP4`** 是 [IteraCompute](https://iteracompute.com/) 基于百度开源无限长文档解析 MoE 模型 [`baidu/Unlimited-OCR-2`](https://huggingface.co/baidu/Unlimited-OCR-2)（MIT 协议，commit `{{SOURCE_REVISION_SHORT}}`，每 Token 仅激活约 0.5B 参数，采用 SR-SWA 稀疏参考滑动窗口注意力与 128K YARN 上下文，百页长文档解析 SOTA）构建的首个标准 `compressed-tensors` **`NVFP4`**（`group_size=16`）混合精度量化版本：

- **权重体积从 {{SOURCE_GIB}} GiB 压缩至 {{TOTAL_GIB}} GiB（节省 {{VRAM_SAVINGS_PCT}}%）**：全量 **{{QUANTIZED_MATRICES}}** 个路由专家与 Layer 0 稠密 FFN 矩阵实测平均重建信噪比达 **`{{MEAN_SQNR_DB}} dB`**，单张 6–8 GB 显存显卡即可流畅处理数十至上百页超长 PDF 文档。
- **DeepEncoder + SR-SWA/DASH 稀疏注意力 + 共享专家 100% 原生 BF16 保护**：完整保留 **CLIP-L-14 + SAM-ViT-B + `MlpProjector`** 视觉前端、全部 **12 层自注意力与 DASH 稀疏路由投影**、**11 层共享专家与路由门控** 以及词表 / `lm_head` 的原生精度。
- **跨代显卡姊妹版**：如使用 RTX 30/40 / A100 / H100（Marlin W4A16）或 AMD ROCm，推荐选用 [`IteraCompute/Unlimited-OCR-2-MXFP4`](https://huggingface.co/IteraCompute/Unlimited-OCR-2-MXFP4)。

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
<sub>Independent community quantization under MIT License, unaffiliated with Baidu, NVIDIA, or AMD. Full provenance in `quantization-run.json`.</sub>

</div>
