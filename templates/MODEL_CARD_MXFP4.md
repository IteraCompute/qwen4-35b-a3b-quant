---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
library_name: vllm
pipeline_tag: image-text-to-text
language:
  - en
  - zh
  - multilingual
tags:
  - qwen4
  - qwen4_moe
  - mxfp4
  - compressed-tensors
  - quantized
  - w4a16
  - marlin
  - rtx-5090
  - rocm
  - vllm
  - multimodal
  - moe
  - iteracompute
thumbnail: https://huggingface.co/IteraCompute/Qwen4-35B-A3B-MXFP4/resolve/main/assets/iteracompute-cover.png
---

<div align="center">



<!-- ITERACOMPUTE_HERO_START -->
<p align="center">
  <a href="https://iteracompute.com/models/">
    <img src="assets/iteracompute-cover.png" alt="Qwen4-35B-A3B-MXFP4 — IteraCompute" width="100%" />
  </a>
</p>
<!-- ITERACOMPUTE_HERO_END -->

# Qwen4-35B-A3B — MXFP4 Mixed-Precision

**Open OCP MXFP4 build of Alibaba's 113.7 GB Qwen4-35B-A3B — runs on a single 32 GB GPU across NVIDIA & AMD ecosystems.**  
**65.1% lower GPU VRAM · 18.90 dB MSE-searched SQNR · Bit-exact official FP8 PLE · 100% BF16 attention, vision & MTP**

[![GPU Weights](https://img.shields.io/badge/GPU_Weights-23.64_GiB-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-MXFP4)
[![VRAM Savings](https://img.shields.io/badge/GPU_VRAM--65.1%25_vs_BF16-090D16?style=flat-square)](#memory--deployment-comparison)
[![Weight SQNR](https://img.shields.io/badge/Expert_SQNR-18.897_dB-0055FF?style=flat-square)](#quantization-fidelity--expected-quality)
[![Format](https://img.shields.io/badge/Format-OCP_MXFP4_W4A16_+_FP8_PLE-090D16?style=flat-square)](#architecture--layer-precision-map)
[![License](https://img.shields.io/badge/License-Apache_2.0-087DFF?style=flat-square)](LICENSE)
[![Toolkit](https://img.shields.io/badge/Open_Toolkit-GitHub-090D16?style=flat-square)](https://github.com/IteraCompute/qwen4-35b-a3b-quant)
[![HF Collection](https://img.shields.io/badge/HF_Collection-37_FP4_Models-F59E0B?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)
[![IteraCompute API](https://img.shields.io/badge/API-iteracompute.com-087DFF?style=flat-square)](https://iteracompute.com/models/)
[![IteraBot Desktop](https://img.shields.io/badge/IteraBot-Desktop_AI_Assistant-10B981?style=flat-square)](https://iteracompute.com/harness/)

[Quick Download](#download--verify) · [Serve with vLLM](#serve-with-vllm) · [VRAM Comparison](#memory--deployment-comparison) · [NVFP4 vs MXFP4](#choosing-between-mxfp4-and-nvfp4) · [中文简介](#中文说明)

</div>

---

## Highlights

- **Smallest Single-GPU Footprint (23.64 GiB GPU Weights):** Cuts GPU-resident weights by **65.1%** vs full BF16 (`67.69 GiB`) and **36.0%** vs official FP8 (`36.96 GiB`) — leaving **~8.4 GiB** free VRAM on a single **RTX 5090 (32 GB)** for long-context KV cache and concurrency.
- **Broadest Hardware Compatibility:** Uses the open OCP **MXFP4 (`compressed-tensors` `mxfp4-pack-quantized`, W4A16, `group_size=32`, E8M0 scales)** format — compatible with **NVIDIA Blackwell** (RTX 5090 / RTX PRO 6000 / DGX Spark / B200), **NVIDIA Hopper & Ampere** (H100 / A100 / L40S via vLLM Marlin W4A16), and **AMD MI350X / MI355X (ROCm)**.
- **Per-Block MSE Scale Optimization (18.897 dB SQNR):** Every 32-element block across all **30,720 routed expert matrices** searches optimal E8M0 power-of-2 exponents to minimize squared weight reconstruction error, matching published specialized MSE-search MXFP4 builds (`18.90 dB`).
- **100% BF16 Protected Core + Bit-Exact Official FP8 PLE:** All 30 Gated DeltaNet linear-attention layers, 10 QSA sparse-attention layers (plus indexer), 4-stream hyper-connections, shared experts, routers, LayerNorms, embeddings, `lm_head`, the 27-block vision encoder, and all 31 MTP/NextN speculative decoding tensors stay **byte-for-byte native BF16**. The 20B PLE n-gram table (128 shards) is quantized to **FP8-E4M3 (`19.07 GiB`)** with `weight_scale = 0.005126953125` (matching official `Qwen/Qwen4-35B-A3B-FP8`).
- **100% Open & Reproducible:** Built from pinned commit `849378c8db0d4537b7c6731738147378729d8920` of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) with full `SHA256SUMS`, `quantization-run.json`, and open-source scripts at [`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant).

---

## Memory & Deployment Comparison

<!-- ITERACOMPUTE_QUANT_CHART_START -->
<p align="center">
  <img src="assets/iteracompute-quant-chart.png" alt="Qwen4-35B-A3B-MXFP4 VRAM Compression & SQNR Telemetry" width="100%" />
</p>
<!-- ITERACOMPUTE_QUANT_CHART_END -->

Although named `35B-A3B`, `Qwen/Qwen4-35B-A3B` packs **56.8B total parameters** (`35B` MoE + `20B` PLE n-gram lookup table + `2B` MTP + vision encoder). Because vLLM serves the PLE table from host RAM or NVMe SSD, **GPU VRAM is determined by `Experts + BF16 Rest`**:

| Checkpoint | Total Disk Size | GPU-Resident Weights | 20B PLE Table (RAM / SSD) | GPU VRAM vs BF16 | GPU VRAM vs Official FP8 | Minimum Single-GPU Tier |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `Qwen/Qwen4-35B-A3B` *(BF16)* | 105.87 GiB (`113.68 GB`) | **67.69 GiB** | 38.15 GiB *(BF16)* | Baseline | +83.1% | 1× 96 GB *(or 2× 48/80 GB)* |
| `Qwen/Qwen4-35B-A3B-FP8` *(Official FP8)* | 56.07 GiB (`60.20 GB`) | **36.96 GiB** | 19.07 GiB *(FP8)* | -45.4% | Baseline | 1× 48 GB / 80 GB *(won't fit 32 GB)* |
| [`IteraCompute/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-NVFP4) | **43.69 GiB** (`46.91 GB`) | **24.58 GiB** *(16.89 + 7.69)* | **19.07 GiB** *(FP8)* | **-63.7%** | **-33.5%** | **1× 32 GB (RTX 5090)** |
| **`IteraCompute/Qwen4-35B-A3B-MXFP4`** *(this repo)* | **42.75 GiB** (`45.90 GB`) | **23.64 GiB** *(15.95 + 7.69)* | **19.07 GiB** *(FP8)* | **-65.1%** | **-36.0%** | **1× 32 GB (RTX 5090 / Marlin)** |

*Exact safetensors byte breakdown of this checkpoint: `experts-layer00..39` = `15.95 GiB`, `rest-000..001` (BF16 attention/vision/MTP/embed/lm_head) = `7.69 GiB`, `ple-000..004` (FP8-E4M3) = `19.07 GiB`.*

---

## Quantization Fidelity & Expected Quality

### Direct Measurements on This Checkpoint
- **Routed Experts Coverage:** `30,720 / 30,720` matrices across all 40 MoE layers (`compressed-tensors` `mxfp4-pack-quantized`, `group_size=32`, E8M0 `uint8` scales)
- **Measured Mean Weight Reconstruction SQNR:** **`18.897 dB`** (equivalent relative weight RMSE ≈ **11.35%**)
- **PLE FP8 Quantization:** `128 / 128` shards, `global_amax = 2.296875`, `weight_scale = 0.005126953125` (bit-identical to official `Qwen/Qwen4-35B-A3B-FP8`)
- **Integrity Verification:** Passed full safetensors header, tensor offset, index parity, protected-layer BF16 guard, and `SHA256SUMS` verification (`scripts/validate_artifact.py`).

### Expected Performance vs Full BF16
Because every attention layer (Gated DeltaNet + QSA + Indexer), shared expert, router gate, hyper-connection, vision encoder, and MTP layer stays untouched in BF16, quality degradation is minimal. Published community benchmarks on matching experts-only MXFP4 (`18.90 dB` SQNR) + FP8 PLE Qwen4-35B-A3B checkpoints report **~98.5%–99.9%** retention against official FP8 on GSM8K (e.g., within ~0.1–1.0 percentage points).

> **Transparency Note:** Live GPU throughput and downstream benchmark suites (GSM8K, LiveCodeBench, tool-calling) have not yet been executed on this exact uploaded revision. Community benchmark reports and PRs with measured vLLM / Marlin / ROCm numbers are very welcome!

---

## Choosing Between MXFP4 and NVFP4

| Priority | Recommended Build | Why |
| --- | --- | --- |
| **Broadest cross-GPU compatibility (Blackwell / Hopper / Ampere Marlin / AMD ROCm) & lowest VRAM** | **`IteraCompute/Qwen4-35B-A3B-MXFP4`** *(this repo)* | Open OCP MXFP4 (`23.64 GiB` GPU weights, **-65.1% VRAM vs BF16**), runs widely via native MXFP4 or vLLM Marlin W4A16. |
| **Highest weight fidelity (+1.58 dB SQNR) on Blackwell GPUs** | [`IteraCompute/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-NVFP4) | Finer `group_size=16` + FP8-E4M3 scales yield **20.479 dB** SQNR with `24.58 GiB` GPU weights. |

---

## Download & Verify

```bash
hf download IteraCompute/Qwen4-35B-A3B-MXFP4 --local-dir ./Qwen4-35B-A3B-MXFP4
cd Qwen4-35B-A3B-MXFP4
sha256sum -c SHA256SUMS
```

---

## Serve with vLLM

### Option 1: Single 32 GB RTX 5090 / DGX Spark (SSD Offload for 20B PLE)
```bash
docker run --gpus all --ipc=host -p 8000:8000 \
  -v "$PWD/Qwen4-35B-A3B-MXFP4:/model:ro" \
  -e VLLM_USE_RUST_FRONTEND=1 \
  vllm/vllm-openai:qwen4 /model \
  --served-model-name qwen4-35b-a3b-mxfp4 \
  --trust-remote-code \
  --tensor-parallel-size 1 \
  --enable-prefix-caching \
  --max-model-len 65536 \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype fp8 \
  --moe-backend marlin \
  --engram-config '{"disk_offload":true}' \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
```

### Option 2: 48–96 GB NVIDIA GPU (A100 / H100 / L40S / RTX PRO 6000) with Host RAM PLE
Remove `--engram-config '{"disk_offload":true}'` when your host has ≥ 32 GB free system RAM so vLLM keeps the 19.07 GiB FP8 PLE table in RAM for lower lookup latency.

---

## Architecture & Layer Precision Map

| Module Group | Precision | Details |
| --- | --- | --- |
| Routed MoE Experts (`layers.0..39.mlp.experts.0..255.{gate,up,down}_proj`) | **OCP MXFP4 (W4A16)** | E2M1 4-bit weights, `group_size=32`, `uint8` E8M0 power-of-2 scales via per-block MSE search |
| 20B PLE N-gram Table (`layers.1.ple.ple_embedding.ngram_embedding.shard_0..127`) | **FP8-E4M3** | Scalar `BF16` global scale `0.005126953125`, `text_config.ple_embedding_dtype="float8_e4m3fn"` |
| Gated DeltaNet Linear Attention (30 layers) & QSA Sparse Attention + Indexer (10 layers) | **BF16 (Unchanged)** | Preserves 1M-token long-context stability |
| Shared Experts, Routers, Hyper-Connections, LayerNorms, `embed_tokens`, `lm_head` | **BF16 (Unchanged)** | Preserves MoE routing fidelity and output logits |
| 27-Block Vision Encoder & 31 MTP/NextN Tensors | **BF16 (Unchanged)** | Full image/video multimodality and MTP speculative decoding out of the box |

---

## 中文说明

**IteraCompute Qwen4-35B-A3B MXFP4 混合精度量化版**基于阿里官方 [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)（Apache 2.0，commit `849378c8`）制作，采用开放标准的 **OCP MXFP4（`compressed-tensors` W4A16）** 格式，全部量化与校验脚本开源于 [`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant)。

- **显存需求直降 65.1%**：满血 BF16 的 GPU 常驻权重高达 **67.69 GiB**（官方 FP8 仍需 **36.96 GiB**）；本 MXFP4 版将 GPU 常驻权重压低至 **23.64 GiB**，20B PLE 查表层压缩至 **19.07 GiB**（FP8，驻留主机内存或 SSD Offload 不占显存），**单张 RTX 5090（32 GB）部署后仍余 ~8.4 GiB 显存用于长上下文 KV Cache**。
- **跨卡兼容性最强**：支持 NVIDIA Blackwell（RTX 5090 / RTX PRO 6000 / DGX Spark）、NVIDIA Hopper/Ampere（H100 / A100 / L40S 通过 vLLM Marlin W4A16 运行）以及 AMD MI350X/MI355X（ROCm）。
- **逐块 MSE 搜索保精度**：30,720 个路由专家矩阵全量实测平均重建信噪比 **`SQNR = 18.897 dB`**（与社区实测同配方 MxWave 的 18.90 dB 基本一致），且全部注意力、视觉、超连接、路由器与 MTP 均 100% 保留原始 BF16，参考同配方社区基准，相对官方满血版精度掉点通常在 **1%–1.5% 以内**。若你使用 Blackwell 显卡且追求更高权重保真度（`20.479 dB`），推荐同时查看姊妹版本 [`IteraCompute/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-NVFP4)。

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
| [**`SOV-Omni-1-Mini-NVFP4`**](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-NVFP4) | 31.4B Audio-Native Voice Agent | `19.26 GiB` (`-67.1%`) · `20.47 dB` SQNR · BF16 Whisper + SwiGLU Projector |
| [**`MiniCPM5-15B-A2.5B-NVFP4`**](https://huggingface.co/IteraCompute/MiniCPM5-15B-A2.5B-NVFP4) | 15B 512K Sparse MoE Reasoning | `9.69 GiB` (`-65.3%`) · `20.45 dB` SQNR · Single 12–16 GB GPU |
| [**`Lumine2-NVFP4`**](https://huggingface.co/IteraCompute/Lumine2-NVFP4) | 9.65B Real-Time Multimodal VLM | `8.73 GiB` (`-51.5%`) · `20.47 dB` SQNR · BF16 27-Block Vision & DeltaNet SASH |
| [**`Molmo3-8B-NVFP4`**](https://huggingface.co/IteraCompute/Molmo3-8B-NVFP4) | 8B Spatial Grounding VLM | `10.16 GiB` (`-68.7%`) · `20.47 dB` SQNR · BF16 ViT & Pointing Heads |

Browse the full catalog: [IteraCoder Adaptive Family (0.8B / 2B / 4B / 9B)](https://huggingface.co/collections/IteraCompute/iteracoder-adaptive-release-family-08b-2b-4b-6b18fca94c0b2c3f98c28deb) · [All 37 Verified NVFP4 & MXFP4 Quantizations](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775) · [IteraCompute Organization Hub](https://huggingface.co/IteraCompute)
<!-- ITERACOMPUTE_ECOSYSTEM_END -->

---

<div align="center">

Maintained by **[IteraCompute](https://iteracompute.com/)** · [Hugging Face Org](https://huggingface.co/IteraCompute) · [NVFP4 & MXFP4 Collection](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775) · [Open-Source Quantization Toolkit](https://github.com/IteraCompute/qwen4-35b-a3b-quant)  
<sub>Independent community quantization under Apache 2.0, unaffiliated with Qwen. Full provenance in `quantization-run.json`.</sub>

</div>
