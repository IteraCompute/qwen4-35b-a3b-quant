---
license: apache-2.0
base_model: google/cellgemma-e4b
base_model_relation: quantized
library_name: vllm
pipeline_tag: text-generation
language:
  - en
tags:
  - gemma4
  - gemma4_text
  - cellgemma
  - biology
  - single-cell
  - transcriptomics
  - perturbation-prediction
  - gene-expression
  - nvfp4
  - compressed-tensors
  - quantized
  - w4a16
  - blackwell
  - rtx-5090
  - vllm
  - iteracompute
thumbnail: https://huggingface.co/IteraCompute/cellgemma-e4b-NVFP4/resolve/main/assets/iteracompute-cover.png
---

<div align="center">



<!-- ITERACOMPUTE_HERO_START -->
<p align="center">
  <a href="https://iteracompute.com/models/">
    <img src="assets/iteracompute-cover.png" alt="cellgemma-e4b-NVFP4 — IteraCompute" width="100%" />
  </a>
</p>
<!-- ITERACOMPUTE_HERO_END -->

# CellGemma-E4B — NVFP4 Mixed-Precision

**High-throughput vLLM `NVFP4` (`compressed-tensors` W4A16) build of Google DeepMind's [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) by [IteraCompute](https://iteracompute.com/).**  
**{{VRAM_SAVINGS_PCT}}% smaller total checkpoint (`{{SOURCE_GIB}} GiB` → `{{TOTAL_GIB}} GiB`) · ~71% lower active compute weights · {{MEAN_SQNR_DB_2}} dB SQNR · 100% BF16 282K Gene Embeddings, PLE Lookup & All 13 Stage-2 ExpressionDecoders**

[![Weights](https://img.shields.io/badge/Weights-{{TOTAL_GIB}}_GiB-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/cellgemma-e4b-NVFP4)
[![VRAM Savings](https://img.shields.io/badge/Total_Size--{{VRAM_SAVINGS_PCT}}%25_vs_BF16-090D16?style=flat-square)](#memory--fidelity-comparison)
[![SQNR](https://img.shields.io/badge/Mean_SQNR-{{MEAN_SQNR_DB}}_dB-0055FF?style=flat-square)](#memory--fidelity-comparison)
[![License](https://img.shields.io/badge/License-Apache_2.0-087DFF?style=flat-square)](https://huggingface.co/google/cellgemma-e4b)
[![Toolkit](https://img.shields.io/badge/Open_Toolkit-GitHub-090D16?style=flat-square)](https://github.com/IteraCompute/qwen4-35b-a3b-quant)
[![HF Collection](https://img.shields.io/badge/HF_Collection-37_FP4_Models-F59E0B?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)
[![IteraCompute API](https://img.shields.io/badge/API-iteracompute.com-087DFF?style=flat-square)](https://iteracompute.com/models/)
[![IteraBot Desktop](https://img.shields.io/badge/IteraBot-Desktop_AI_Assistant-10B981?style=flat-square)](https://iteracompute.com/harness/)


[Download & Serve](#download--serve-with-vllm) · [Memory Comparison](#memory--fidelity-comparison) · [NVFP4 vs MXFP4](#choosing-between-nvfp4-and-mxfp4) · [Architecture Map](#quantization-fidelity--architecture-map) · [中文说明](#中文说明)

</div>

---

## Highlights

- **Built for High-Throughput Perturbation Screening:** [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) predicts ranked residual differentially expressed genes (`+GENE` / `-GENE`) across CRISPR, small-molecule, cytokine, and clinical perturbations. Quantizing all **{{QUANTIZED_MATRICES}}** active 42-layer Gemma 4 E4B Transformer linear matrices (`3.81B` active matmul parameters) from `7.11 GiB` BF16 down to **`{{QUANT_SHARDS_GIB}} GiB` NVFP4** cuts total checkpoint size from **{{SOURCE_GIB}} GiB** to **{{TOTAL_GIB}} GiB** (**-{{VRAM_SAVINGS_PCT}}%**) and expands KV-cache batch concurrency on **12–16 GB consumer GPUs** and **Blackwell lab servers**.
- **100% Lossless 20K Gene Symbol Vocabulary, PLE Lookup & Stage-2 ExpressionDecoders:**
  - **`model.embed_tokens` (`282,240 × 2,560`, tied with `lm_head`):** Byte-for-byte native BF16 so every single-token human protein-coding gene symbol (`+GENE` / `-GENE`) retains exact logit calibration.
  - **`model.embed_tokens_per_layer` (`282,240 × 10,752` Per-Layer Embedding table) & `per_layer_*` gates:** Byte-for-byte native BF16 (`{{PROTECTED_BF16_GIB}} GiB` total protected BF16 tensors) for full vLLM `Gemma4ForCausalLM` compatibility.
  - **All 13 Pretrained Stage-2 `ExpressionDecoder` Submodels (`decoders/*`) + `controls_sample.json` + `kg_sentences.json`:** Bundled untouched so downstream continuous log-fold change (`LFC`) pipelines work as a drop-in replacement for `google/cellgemma-e4b`.
- **vLLM Fused-Scale Aligned (`{{MEAN_SQNR_DB}} dB` Mean SQNR):** Uses `group_size=16`, FP8-E4M3 per-block scales, and shared `weight_global_scale` across co-fused `(gate_proj, up_proj)` and `(q_proj, k_proj, v_proj)` (supporting Gemma 4's 18 KV-shared layers natively).

---

## Memory & Fidelity Comparison

| Checkpoint | Safetensors Size | Total Size vs BF16 | Active Linear Weights | Mean Linear SQNR | Hardware Target |
| --- | ---: | ---: | ---: | ---: | --- |
| [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) *(BF16)* | {{SOURCE_GIB}} GiB (`{{SOURCE_GB}} GB`) | Baseline | 7.11 GiB *(BF16)* | Reference | 24 GB+ GPU |
| **`IteraCompute/cellgemma-e4b-NVFP4`** *(this repo)* | **{{TOTAL_GIB}} GiB** (`{{TOTAL_GB}} GB`) | **-{{VRAM_SAVINGS_PCT}}%** | **{{QUANT_SHARDS_GIB}} GiB** *(NVFP4)* | **{{MEAN_SQNR_DB}} dB** *(RMSE ≈ {{RMSE_PCT}}%)* | **12–16 GB+ NVIDIA Blackwell (RTX 50-series / B200)** |
| [`IteraCompute/cellgemma-e4b-MXFP4`](https://huggingface.co/IteraCompute/cellgemma-e4b-MXFP4) | ~8.9 GiB *(see repo)* | ~-38% | ~1.95 GiB *(MXFP4)* | Measured in repo | **Blackwell W4A4 · RTX 30/40 & Hopper Marlin · AMD ROCm** |

- **Pinned Upstream Commit:** `google/cellgemma-e4b@{{SOURCE_REVISION}}`
- **Verification:** Passed `scripts/validate_artifact.py` structural preflight + `SHA256SUMS` integrity verification.

---

## Choosing Between NVFP4 and MXFP4

| Priority | Recommended Build | Why |
| --- | --- | --- |
| **Highest active weight fidelity + NVIDIA Blackwell** | **`IteraCompute/cellgemma-e4b-NVFP4`** *(this repo)* | Finer `group_size=16` + FP8-E4M3 block scales yield **20.465 dB** SQNR (**+1.53 dB** over MXFP4) with shared fused vLLM scales. |
| **Cross-GPU support (RTX 30/40 & Hopper Marlin + Blackwell + AMD ROCm)** | [`IteraCompute/cellgemma-e4b-MXFP4`](https://huggingface.co/IteraCompute/cellgemma-e4b-MXFP4) | Open OCP MXFP4 (`group_size=32`, E8M0 MSE scales, **18.931 dB** SQNR) at `9.08 GiB` total (`1.93 GiB` active linears). |

---

## Quantization Fidelity & Architecture Map

<!-- ITERACOMPUTE_QUANT_CHART_START -->
<p align="center">
  <img src="assets/iteracompute-quant-chart.png" alt="cellgemma-e4b-NVFP4 VRAM Compression & SQNR Telemetry" width="100%" />
</p>
<!-- ITERACOMPUTE_QUANT_CHART_END -->

| Module Group | Precision | Details |
| --- | --- | --- |
| Active 42-Layer Gemma 4 E4B Transformer Linear Projections (`258` matrices) | **NVFP4 (W4A16)** | E2M1 4-bit weights, `group_size=16`, FP8-E4M3 scales, shared fused FP32 global scales (`2.04 GiB`, **-71.3%** vs BF16, **20.465 dB** mean SQNR) |
| 282K Gene Embeddings (`model.embed_tokens`, tied `lm_head`) & Per-Layer Embeddings (`embed_tokens_per_layer`, `per_layer_*`) | **BF16 (Unchanged)** | Preserves exact single-token gene symbol logits (`+GENE` / `-GENE`) and Gemma 4 PLE lookup (`7.15 GiB` total protected) |
| All 13 Stage-2 `ExpressionDecoder` Submodels (`decoders/*`) & Reference JSONs | **Original Precision** | Bundled untouched for drop-in continuous log-fold change (`LFC`) inference |

---

## Download & Serve with vLLM

```bash
hf download IteraCompute/cellgemma-e4b-NVFP4 --local-dir ./cellgemma-e4b-NVFP4
cd cellgemma-e4b-NVFP4
sha256sum -c SHA256SUMS

vllm serve ./cellgemma-e4b-NVFP4 \
  --served-model-name cellgemma-e4b-nvfp4 \
  --max-model-len 16384 \
  --enable-prefix-caching \
  --gpu-memory-utilization 0.90
```

---

## 中文说明

**`IteraCompute/cellgemma-e4b-NVFP4`** 是 [IteraCompute](https://iteracompute.com/) 基于 Google DeepMind 单细胞生物微扰预测大模型 [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b)（Apache 2.0，commit `{{SOURCE_REVISION_SHORT}}`）构建的首发 **`NVFP4` (`compressed-tensors` W4A16) 混合精度量化版本**：
- **激活计算层压缩约 71%，总权重从 {{SOURCE_GIB}} GiB 降至 {{TOTAL_GIB}} GiB（节省 {{VRAM_SAVINGS_PCT}}%）**：258 个 Gemma 4 E4B 主干线性矩阵实测平均重建信噪比达 **`{{MEAN_SQNR_DB}} dB`**，单张 12 GB / 16 GB 显卡即可使用 vLLM 进行高并发微扰基因排序推理；
- **生信关键模块 100% 原始精度保留**：完整保留 28.2 万词表（含 2 万人类蛋白编码基因单 Token 嵌入）、逐层 PLE 查找表（`embed_tokens_per_layer`）以及全部 **13 组二阶段 `decoders/*` 连续表达量解码器**，可直接无缝替换原仓路径；跨卡（RTX 30/40 / H100 Marlin / ROCm）用户亦可选用姊妹版 [`IteraCompute/cellgemma-e4b-MXFP4`](https://huggingface.co/IteraCompute/cellgemma-e4b-MXFP4)。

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
<sub>Independent community quantization under Apache 2.0, unaffiliated with Google DeepMind, NVIDIA, or AMD. Full provenance in `quantization-run.json`.</sub>

</div>
