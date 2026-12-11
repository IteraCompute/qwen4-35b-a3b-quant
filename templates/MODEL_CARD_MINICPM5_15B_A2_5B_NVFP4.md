---
license: apache-2.0
base_model: openbmb/MiniCPM5-15B-A2.5B
base_model_relation: quantized
library_name: vllm
pipeline_tag: text-generation
language:
  - en
  - zh
tags:
  - minicpm
  - minicpm5
  - minicpm5_moe
  - moe
  - nvfp4
  - compressed-tensors
  - quantized
  - w4a16
  - blackwell
  - rtx-5090
  - rtx-5080
  - vllm
  - long-context
  - tool-calling
  - coding
  - iteracompute
thumbnail: https://huggingface.co/IteraCompute/MiniCPM5-15B-A2.5B-NVFP4/resolve/main/assets/iteracompute-cover.png
---

<div align="center">



<!-- ITERACOMPUTE_HERO_START -->
<p align="center">
  <a href="https://iteracompute.com/models/">
    <img src="assets/iteracompute-cover.png" alt="MiniCPM5-15B-A2.5B-NVFP4 — IteraCompute" width="100%" />
  </a>
</p>
<!-- ITERACOMPUTE_HERO_END -->

# MiniCPM5-15B-A2.5B — NVFP4 Mixed-Precision

**Run OpenBMB's IMO/CMO Gold-Medal 15B MoE ([`openbmb/MiniCPM5-15B-A2.5B`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B)) on a single 16 GB or 24 GB GPU — {{VRAM_SAVINGS_PCT}}% lower weight memory (`{{SOURCE_GIB}} GiB` → `{{TOTAL_GIB}} GiB`).**  
**{{MEAN_SQNR_DB_2}} dB expert SQNR · 100% BF16 512K Gated Attention, Shared Experts, Prefetch Routers, Embeddings & `lm_head`**

[![Weights](https://img.shields.io/badge/Weights-{{TOTAL_GIB}}_GiB-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/MiniCPM5-15B-A2.5B-NVFP4)
[![VRAM Savings](https://img.shields.io/badge/VRAM--{{VRAM_SAVINGS_PCT}}%25_vs_BF16-090D16?style=flat-square)](#memory--deployment-comparison)
[![Expert SQNR](https://img.shields.io/badge/Expert_SQNR-{{MEAN_SQNR_DB}}_dB-0055FF?style=flat-square)](#quantization-fidelity--architecture-map)
[![Format](https://img.shields.io/badge/Format-NVFP4_W4A16_compressed--tensors-090D16?style=flat-square)](#quantization-fidelity--architecture-map)
[![License](https://img.shields.io/badge/License-Apache_2.0-087DFF?style=flat-square)](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B)
[![Toolkit](https://img.shields.io/badge/Open_Toolkit-GitHub-090D16?style=flat-square)](https://github.com/IteraCompute/qwen4-35b-a3b-quant)
[![HF Collection](https://img.shields.io/badge/HF_Collection-37_FP4_Models-F59E0B?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)
[![IteraCompute API](https://img.shields.io/badge/API-iteracompute.com-087DFF?style=flat-square)](https://iteracompute.com/models/)
[![IteraBot Desktop](https://img.shields.io/badge/IteraBot-Desktop_AI_Assistant-10B981?style=flat-square)](https://iteracompute.com/harness/)

[Download & Verify](#download--verify) · [Serve with vLLM](#serve-with-vllm) · [VRAM Comparison](#memory--deployment-comparison) · [NVFP4 vs MXFP4](#choosing-between-nvfp4-and-mxfp4) · [中文说明](#中文说明)

</div>

---

## Highlights

- **Unlocks 16 GB & 24 GB Single-GPU Serving (`{{TOTAL_GIB}} GiB` vs `{{SOURCE_GIB}} GiB` BF16):** Upstream [`openbmb/MiniCPM5-15B-A2.5B`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) (`15B` total / `2.5B` active parameters, IMO 2026 & CMO 2026 Gold-Medal reasoning, #1 sub-20B model on AA-Index, Codex / Claude Code / DeepSeek Harness compatible) requires **{{SOURCE_GIB}} GiB** in BF16 — exceeding a single 24 GB GPU. **`IteraCompute/MiniCPM5-15B-A2.5B-NVFP4`** compresses weights to **{{TOTAL_GIB}} GiB** (**-{{VRAM_SAVINGS_PCT}}%**), leaving **~6 GiB** KV headroom on **16 GB GPUs (RTX 5080 / 5070 Ti)** and **~14–22 GiB** for ultra-long 512K context on **24–32 GB GPUs (RTX 5090)**.
- **High Microscaling Weight Fidelity (`{{MEAN_SQNR_DB}} dB` Mean SQNR):** All **{{QUANTIZED_MATRICES}}** FFN matrices (Layer 0 dense MLP + 27 MoE layers × 160 routed experts × 3 projections) use **NVFP4 E2M1 (`group_size=16`)** with **FP8-E4M3 per-block scales** and **vLLM-aligned shared `weight_global_scale`** across each expert's `(gate_proj, up_proj)`.
- **100% Native BF16 on 512K Gated Attention, Shared Experts & Routers:**
  - **All 28 Gated-Attention Layers (`use_gated_attention=true`, `self_attn.{q,k,v,o}_proj`):** Byte-for-byte native BF16 to protect 512K long-context retrieval and multi-step Olympiad math reasoning chains.
  - **All 27 Shared Experts (`mlp.shared_experts.*`) & Prefetch-Trained MoE Routers (`mlp.gate` + FP32 `e_score_correction_bias`):** Byte-for-byte untouched so expert routing topology and shared token pathways experience zero quantization shift.
  - **Embeddings & `lm_head` (`130,560 × 2,048`) & RMSNorms:** Byte-for-byte native BF16 (`{{PROTECTED_BF16_GIB}} GiB` total protected BF16 tensors).
- **100% Open & Verifiable:** Built from pinned commit `{{SOURCE_REVISION}}` of [`openbmb/MiniCPM5-15B-A2.5B`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) (Apache 2.0) with full `SHA256SUMS`, `quantization-run.json`, and open-source scripts at [`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant).

---

## Memory & Deployment Comparison

<!-- ITERACOMPUTE_QUANT_CHART_START -->
<p align="center">
  <img src="assets/iteracompute-quant-chart.png" alt="MiniCPM5-15B-A2.5B-NVFP4 VRAM Compression & SQNR Telemetry" width="100%" />
</p>
<!-- ITERACOMPUTE_QUANT_CHART_END -->

| Checkpoint | Safetensors Size | VRAM vs BF16 | Mean Expert SQNR | Practical Single-GPU Tier |
| --- | ---: | ---: | ---: | --- |
| [`openbmb/MiniCPM5-15B-A2.5B`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) *(BF16)* | {{SOURCE_GIB}} GiB (`{{SOURCE_GB}} GB`) | Baseline | Reference | 1× 48 GB *(won't fit 16/24 GB)* |
| **`IteraCompute/MiniCPM5-15B-A2.5B-NVFP4`** *(this repo)* | **{{TOTAL_GIB}} GiB** (`{{TOTAL_GB}} GB`) | **-{{VRAM_SAVINGS_PCT}}%** | **{{MEAN_SQNR_DB}} dB** | **1× 16 GB / 24 GB / 32 GB NVIDIA Blackwell** |
| [`IteraCompute/MiniCPM5-15B-A2.5B-MXFP4`](https://huggingface.co/IteraCompute/MiniCPM5-15B-A2.5B-MXFP4) | ~9.5 GiB *(see repo)* | ~-66.0% | Measured in repo | **1× 12–16 GB+ (Blackwell / RTX 30–40 & Hopper Marlin / ROCm)** |

*Exact byte breakdown of this checkpoint: quantized NVFP4 expert + scale tensors = `{{QUANT_SHARDS_GIB}} GiB`, native BF16/FP32 protected tensors (`self_attn`, `shared_experts`, `mlp.gate` routers, `embed_tokens`, `lm_head`, norms) = `{{PROTECTED_BF16_GIB}} GiB` across `{{OUTPUT_SHARDS}}` safetensors shards.*

---

## Choosing Between NVFP4 and MXFP4

| Priority | Recommended Build | Why |
| --- | --- | --- |
| **Highest expert weight fidelity + NVIDIA Blackwell (RTX 5080 / RTX 5090 / RTX PRO 6000 / B200)** | **`IteraCompute/MiniCPM5-15B-A2.5B-NVFP4`** *(this repo)* | Finer `group_size=16` + FP8-E4M3 block scales yield **`{{MEAN_SQNR_DB}} dB`** SQNR (RMSE ≈ `{{RMSE_PCT}}%`) with vLLM `NVFP4A16`. |
| **Cross-GPU compatibility (RTX 3090 / 4080 / 4090 / A100 / H100 Marlin W4A16 + Blackwell + AMD ROCm) & ~0.4 GiB extra VRAM headroom** | [`IteraCompute/MiniCPM5-15B-A2.5B-MXFP4`](https://huggingface.co/IteraCompute/MiniCPM5-15B-A2.5B-MXFP4) | Hub's first open OCP MXFP4 (`group_size=32`, E8M0 MSE-searched scales) build of `MiniCPM5-15B-A2.5B`. |

---

## Download & Verify

```bash
hf download IteraCompute/MiniCPM5-15B-A2.5B-NVFP4 --local-dir ./MiniCPM5-15B-A2.5B-NVFP4
cd MiniCPM5-15B-A2.5B-NVFP4
sha256sum -c SHA256SUMS
```

---

## Serve with vLLM

```bash
vllm serve ./MiniCPM5-15B-A2.5B-NVFP4 \
  --served-model-name minicpm5-15b-a2.5b-nvfp4 \
  --trust-remote-code \
  --tensor-parallel-size 1 \
  --enable-prefix-caching \
  --max-model-len 65536 \
  --gpu-memory-utilization 0.90 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes
```

---

## Quantization Fidelity & Architecture Map

| Module Group | Precision | Details |
| --- | --- | --- |
| Routed MoE Experts (`layers.1..27.mlp.experts.0..159.{gate,up,down}_proj`, 12,960 matrices) + Layer 0 Dense MLP (3 matrices) | **NVFP4 (W4A16)** | E2M1 4-bit weights, `group_size=16`, FP8-E4M3 scales, shared `(gate_proj, up_proj)` FP32 global scale |
| All 28 Gated-Attention Blocks (`layers.0..27.self_attn.{q,k,v,o}_proj`, `use_gated_attention=true`) | **BF16 (Unchanged)** | Preserves 512K long-context & IMO/CMO math reasoning precision |
| All 27 Shared Experts (`mlp.shared_experts.*`) & Routers (`mlp.gate` + FP32 `e_score_correction_bias`) | **BF16 / FP32 (Unchanged)** | Preserves top-16-of-160 expert routing & shared pathways |
| `embed_tokens`, `lm_head`, RMSNorms | **BF16 (Unchanged)** | Preserves tool-calling & coding token calibration |

---

## 中文说明

**`IteraCompute/MiniCPM5-15B-A2.5B-NVFP4`** 是 [IteraCompute](https://iteracompute.com/) 基于面壁智能 / OpenBMB 旗舰端侧 Agent MoE 模型 [`openbmb/MiniCPM5-15B-A2.5B`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B)（Apache 2.0，commit `{{SOURCE_REVISION_SHORT}}`，IMO 2026 / CMO 2026 数学竞赛金牌水平、原生适配 Codex / Claude Code 等编程 Agent Harness）构建的 **`NVFP4` (`compressed-tensors` W4A16) 混合精度量化版本**：

- **权重从 {{SOURCE_GIB}} GiB 直降至 {{TOTAL_GIB}} GiB（节省 {{VRAM_SAVINGS_PCT}}%）**：原版 BF16 无法装入 24 GB 单卡；本版本让 **16 GB（RTX 5080 / 5070 Ti）与 24–32 GB（RTX 5090）** 单卡即可高并发部署，并留出充裕显存跑长上下文 Agent 任务。
- **门控注意力 + 共享专家 + 路由器 100% 原始精度保护**：全量 28 层门控自注意力（`use_gated_attention=true`）、27 层共享专家、27 层预取路由门控（含 FP32 `e_score_correction_bias`）与词表/`lm_head` 100% 保留原始 BF16/FP32；12,963 个 FFN/专家矩阵实测平均重建信噪比达 **`{{MEAN_SQNR_DB}} dB`**。
- **跨代显卡姊妹版**：如使用 RTX 3090 / 4080 / 4090 / A100 / H100（Marlin W4A16）或 AMD ROCm，推荐选用全网首发的 [`IteraCompute/MiniCPM5-15B-A2.5B-MXFP4`](https://huggingface.co/IteraCompute/MiniCPM5-15B-A2.5B-MXFP4)。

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
| [**`Lumine2-NVFP4`**](https://huggingface.co/IteraCompute/Lumine2-NVFP4) | 9.65B Real-Time Multimodal VLM | `8.73 GiB` (`-51.5%`) · `20.47 dB` SQNR · BF16 27-Block Vision & DeltaNet SASH |
| [**`Molmo3-8B-NVFP4`**](https://huggingface.co/IteraCompute/Molmo3-8B-NVFP4) | 8B Spatial Grounding VLM | `10.16 GiB` (`-68.7%`) · `20.47 dB` SQNR · BF16 ViT & Pointing Heads |

Browse the full catalog: [IteraCoder Adaptive Family (0.8B / 2B / 4B / 9B)](https://huggingface.co/collections/IteraCompute/iteracoder-adaptive-release-family-08b-2b-4b-6b18fca94c0b2c3f98c28deb) · [All 37 Verified NVFP4 & MXFP4 Quantizations](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775) · [IteraCompute Organization Hub](https://huggingface.co/IteraCompute)
<!-- ITERACOMPUTE_ECOSYSTEM_END -->

---

<div align="center">

Maintained by **[IteraCompute](https://iteracompute.com/)** · [Hugging Face Org](https://huggingface.co/IteraCompute) · [NVFP4 & MXFP4 Collection](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775) · [Open-Source Quantization Toolkit](https://github.com/IteraCompute/qwen4-35b-a3b-quant)  
<sub>Independent community quantization under Apache 2.0, unaffiliated with OpenBMB, NVIDIA, or AMD. Full provenance in `quantization-run.json`.</sub>

</div>
