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
  - nvfp4
  - compressed-tensors
  - quantized
  - w4a16
  - blackwell
  - rtx-5090
  - vllm
  - multimodal
  - moe
  - iteracompute
thumbnail: https://huggingface.co/IteraCompute/Qwen4-35B-A3B-NVFP4/resolve/main/assets/iteracompute-cover.png
---

<div align="center">



<!-- ITERACOMPUTE_HERO_START -->
<p align="center">
  <a href="https://iteracompute.com/models/">
    <img src="assets/iteracompute-cover.png" alt="Qwen4-35B-A3B-NVFP4 — IteraCompute" width="100%" />
  </a>
</p>
<!-- ITERACOMPUTE_HERO_END -->

# Qwen4-35B-A3B — NVFP4 Mixed-Precision

**Run Alibaba's 113.7 GB multimodal 1M-context Qwen4-35B-A3B on a single 32 GB RTX 5090.**  
**63.7% lower GPU VRAM · 20.48 dB expert SQNR · Bit-exact official FP8 PLE · 100% BF16 attention, vision & MTP**

[![GPU Weights](https://img.shields.io/badge/GPU_Weights-24.58_GiB-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-NVFP4)
[![VRAM Savings](https://img.shields.io/badge/GPU_VRAM--63.7%25_vs_BF16-090D16?style=flat-square)](#memory--deployment-comparison)
[![Weight SQNR](https://img.shields.io/badge/Expert_SQNR-20.479_dB-0055FF?style=flat-square)](#quantization-fidelity--expected-quality)
[![Format](https://img.shields.io/badge/Format-NVFP4_W4A16_+_FP8_PLE-090D16?style=flat-square)](#architecture--layer-precision-map)
[![License](https://img.shields.io/badge/License-Apache_2.0-087DFF?style=flat-square)](LICENSE)
[![Toolkit](https://img.shields.io/badge/Open_Toolkit-GitHub-090D16?style=flat-square)](https://github.com/IteraCompute/qwen4-35b-a3b-quant)
[![HF Collection](https://img.shields.io/badge/HF_Collection-37_FP4_Models-F59E0B?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)
[![IteraCompute API](https://img.shields.io/badge/API-iteracompute.com-087DFF?style=flat-square)](https://iteracompute.com/models/)
[![IteraBot Desktop](https://img.shields.io/badge/IteraBot-Desktop_AI_Assistant-10B981?style=flat-square)](https://iteracompute.com/harness/)

[Quick Download](#download--verify) · [Single RTX 5090 Serve](#serve-with-vllm) · [VRAM Comparison](#memory--deployment-comparison) · [NVFP4 vs MXFP4](#choosing-between-nvfp4-and-mxfp4) · [中文简介](#中文说明)

</div>

---

## Highlights

- **Single 32 GB GPU Ready:** Compresses GPU-resident weights from **67.69 GiB** (BF16) and **36.96 GiB** (official FP8) down to **24.58 GiB** — leaving **~7.4 GiB** of VRAM headroom on a single **RTX 5090 (32 GB)** for Qwen4's ultra-compact hybrid Gated DeltaNet + Sparse Attention KV cache.
- **Highest Microscaling Weight Fidelity (20.479 dB SQNR):** All **30,720 routed expert matrices** (40 MoE layers × 256 experts × 3 projections) use **NVFP4 E2M1 (`group_size=16`)** with **FP8-E4M3 block scales** and per-expert FP32 global scales (shared between `gate_proj` and `up_proj` for vLLM's fused MoE kernels) — **+1.58 dB higher weight fidelity** than MXFP4.
- **Zero Compromise on Sensitive Layers:** All 30 Gated DeltaNet linear-attention layers, 10 QSA sparse-attention layers (including the indexer), 4-stream hyper-connections, shared experts, MoE routers, LayerNorms, embeddings, `lm_head`, the 27-block vision encoder, and all 31 MTP/NextN speculative decoding tensors remain **byte-for-byte native BF16**.
- **Bit-Exact Official FP8 PLE Table:** The 20B Per-Layer N-gram Embedding table (128 shards, `38.15 GiB` in BF16) is quantized to **FP8-E4M3 (`19.07 GiB`)** with scalar `weight_scale = 0.005126953125` — matching official `Qwen/Qwen4-35B-A3B-FP8` — and runs cleanly in host RAM or NVMe SSD offload (`--engram-config '{"disk_offload":true}'`).
- **100% Open & Reproducible:** Built from pinned commit `849378c8db0d4537b7c6731738147378729d8920` of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) with full `SHA256SUMS`, `quantization-run.json`, and open-source scripts at [`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant).

---

## Memory & Deployment Comparison

<!-- ITERACOMPUTE_QUANT_CHART_START -->
<p align="center">
  <img src="assets/iteracompute-quant-chart.png" alt="Qwen4-35B-A3B-NVFP4 VRAM Compression & SQNR Telemetry" width="100%" />
</p>
<!-- ITERACOMPUTE_QUANT_CHART_END -->

Although named `35B-A3B`, `Qwen/Qwen4-35B-A3B` contains **56.8B total parameters** (`35B` MoE backbone + `20B` PLE n-gram lookup table + `2B` MTP + vision encoder). Because vLLM loads the PLE table in host RAM or on NVMe SSD, **GPU VRAM is determined by `Experts + BF16 Rest`**:

| Checkpoint | Total Disk Size | GPU-Resident Weights | 20B PLE Table (RAM / SSD) | GPU VRAM vs BF16 | GPU VRAM vs Official FP8 | Minimum Single-GPU Tier |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `Qwen/Qwen4-35B-A3B` *(BF16)* | 105.87 GiB (`113.68 GB`) | **67.69 GiB** | 38.15 GiB *(BF16)* | Baseline | +83.1% | 1× 96 GB *(or 2× 48/80 GB)* |
| `Qwen/Qwen4-35B-A3B-FP8` *(Official FP8)* | 56.07 GiB (`60.20 GB`) | **36.96 GiB** | 19.07 GiB *(FP8)* | -45.4% | Baseline | 1× 48 GB / 80 GB *(won't fit 32 GB)* |
| **`IteraCompute/Qwen4-35B-A3B-NVFP4`** *(this repo)* | **43.69 GiB** (`46.91 GB`) | **24.58 GiB** *(16.89 + 7.69)* | **19.07 GiB** *(FP8)* | **-63.7%** | **-33.5%** | **1× 32 GB (RTX 5090)** |
| [`IteraCompute/Qwen4-35B-A3B-MXFP4`](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-MXFP4) | **42.75 GiB** (`45.90 GB`) | **23.64 GiB** *(15.95 + 7.69)* | **19.07 GiB** *(FP8)* | **-65.1%** | **-36.0%** | **1× 32 GB (RTX 5090 / Marlin)** |

*Exact safetensors byte breakdown of this checkpoint: `experts-layer00..39` = `16.89 GiB`, `rest-000..001` (BF16 attention/vision/MTP/embed/lm_head) = `7.69 GiB`, `ple-000..004` (FP8-E4M3) = `19.07 GiB`.*

---

## Quantization Fidelity & Expected Quality

### Direct Measurements on This Checkpoint
- **Routed Experts Coverage:** `30,720 / 30,720` matrices across all 40 MoE layers (`compressed-tensors` `nvfp4-pack-quantized`, `group_size=16`)
- **Measured Mean Weight Reconstruction SQNR:** **`20.479 dB`** (equivalent relative weight RMSE ≈ **9.46%**)
- **PLE FP8 Quantization:** `128 / 128` shards, `global_amax = 2.296875`, `weight_scale = 0.005126953125` (bit-identical to official `Qwen/Qwen4-35B-A3B-FP8`)
- **Integrity Verification:** Passed full safetensors header, tensor offset, index parity, protected-layer BF16 guard, and `SHA256SUMS` verification (`scripts/validate_artifact.py`).

### Expected Performance vs Full BF16
Because every attention projection (Gated DeltaNet + QSA + Indexer), shared expert, router gate, hyper-connection, vision block, and MTP head stays in exact BF16, accuracy degradation is kept tightly bounded. In published community evaluations of matching experts-only NVFP4 + FP8 PLE Qwen4-35B-A3B recipes, end-to-end reasoning and coding benchmarks typically retain **~98.5%–99.5%+** of BF16 quality (within ~0.5–1.5 percentage points on GSM8K/math/tool-calling).

> **Transparency Note:** Live GPU throughput and downstream benchmark suites (GSM8K, LiveCodeBench, tool-calling) have not yet been executed on this exact uploaded revision. Community benchmark reports and PRs with measured Blackwell / vLLM numbers are very welcome!

---

## Choosing Between NVFP4 and MXFP4

| Priority | Recommended Build | Why |
| --- | --- | --- |
| **Highest accuracy + Blackwell GPUs (RTX 5090 / RTX PRO 6000 / B200)** | **`IteraCompute/Qwen4-35B-A3B-NVFP4`** *(this repo)* | Smaller group size (`16` vs `32`) + FP8-E4M3 scales yield **20.479 dB** SQNR (**+1.58 dB** higher weight fidelity than MXFP4). |
| **Broadest cross-GPU compatibility (Hopper / Ampere / AMD ROCm) or ~1 GiB extra VRAM headroom** | [`IteraCompute/Qwen4-35B-A3B-MXFP4`](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-MXFP4) | Open OCP MXFP4 (`23.64 GiB` GPU weights, **18.897 dB** SQNR via E8M0 MSE scale search), native on Blackwell/ROCm and Marlin W4A16 on H100/A100. |

---

## Download & Verify

```bash
hf download IteraCompute/Qwen4-35B-A3B-NVFP4 --local-dir ./Qwen4-35B-A3B-NVFP4
cd Qwen4-35B-A3B-NVFP4
sha256sum -c SHA256SUMS
```

---

## Serve with vLLM

### Option 1: Single 32 GB RTX 5090 (with NVMe SSD Offload for 20B PLE)
```bash
docker run --gpus all --ipc=host -p 8000:8000 \
  -v "$PWD/Qwen4-35B-A3B-NVFP4:/model:ro" \
  -e VLLM_USE_RUST_FRONTEND=1 \
  vllm/vllm-openai:qwen4 /model \
  --served-model-name qwen4-35b-a3b-nvfp4 \
  --trust-remote-code \
  --tensor-parallel-size 1 \
  --enable-prefix-caching \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --engram-config '{"disk_offload":true}' \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
```

### Option 2: Single 48–96 GB GPU Server (RTX PRO 6000 / A100 / H100, PLE in Host RAM)
Remove `--engram-config '{"disk_offload":true}'` if your host has ≥ 32 GB free system RAM so vLLM keeps the 19.07 GiB FP8 PLE table in fast host memory. On Hopper/Ampere GPUs without native FP4 Tensor Cores, add `--moe-backend marlin`.

---

## Architecture & Layer Precision Map

| Module Group | Precision | Details |
| --- | --- | --- |
| Routed MoE Experts (`layers.0..39.mlp.experts.0..255.{gate,up,down}_proj`) | **NVFP4 (W4A16)** | E2M1 4-bit weights, `group_size=16`, FP8-E4M3 block scales, FP32 global scale (shared across fused `gate_proj`/`up_proj`) |
| 20B PLE N-gram Table (`layers.1.ple.ple_embedding.ngram_embedding.shard_0..127`) | **FP8-E4M3** | Scalar `BF16` global scale `0.005126953125`, `text_config.ple_embedding_dtype="float8_e4m3fn"` |
| Gated DeltaNet Linear Attention (30 layers) & QSA Sparse Attention + Indexer (10 layers) | **BF16 (Unchanged)** | Preserves 1M-token long-context stability |
| Shared Experts, Routers, Hyper-Connections, LayerNorms, `embed_tokens`, `lm_head` | **BF16 (Unchanged)** | Preserves MoE routing fidelity and output logits |
| 27-Block Vision Encoder & 31 MTP/NextN Tensors | **BF16 (Unchanged)** | Full image/video multimodality and MTP speculative decoding out of the box |

---

## 中文说明

**IteraCompute Qwen4-35B-A3B NVFP4 混合精度量化版**基于阿里官方 [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)（Apache 2.0，commit `849378c8`）制作，所有脚本与校验代码开源于 [`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant)。

- **显存需求直降 63.7%**：满血 BF16 的 GPU 常驻权重高达 **67.69 GiB**（官方 FP8 仍需 **36.96 GiB**，放不进 32 GB 单卡）；本 NVFP4 版将 GPU 常驻权重压缩至 **24.58 GiB**，20B PLE 查表层压缩至 **19.07 GiB**（FP8，放主机内存或 NVMe SSD Offload 不占显存），**单张 RTX 5090（32 GB）即可完整部署**（仍余约 7.4 GiB 显存给混合注意力的 FP8 KV Cache）。
- **权重保真度极高**：30,720 个路由专家矩阵全量实测平均重建信噪比 **`SQNR = 20.479 dB`**（比 MXFP4 高 `+1.58 dB`）；所有注意力层、视觉编码器、超连接、共享专家、路由器与 MTP 投机解码层 100% 保留原始 BF16，参考同配方社区基准，综合推理/代码能力预计相对满血 BF16 保持在 **98.5%–99.5%+**。
- **开箱即用**：保留 Qwen4 专属 `tiktoken.model` 与定制 processor 代码、附带全量 `SHA256SUMS` 与 `quantization-run.json`。如需跨卡兼容（Hopper/Ampere Marlin W4A16 或 AMD ROCm）及更省 ~1 GiB 显存，也可选择姊妹版本 [`IteraCompute/Qwen4-35B-A3B-MXFP4`](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-MXFP4)。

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
<sub>Independent community quantization under Apache 2.0, unaffiliated with Qwen or NVIDIA. Full provenance in `quantization-run.json`.</sub>

</div>
