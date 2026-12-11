---
license: apache-2.0
base_model: LumineResearch/Lumine2
base_model_relation: quantized
library_name: vllm
pipeline_tag: image-text-to-text
language:
  - en
  - zh
tags:
  - qwen3_5
  - lumine2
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
  - game-agent
  - generalist-agent
  - keyboard-and-mouse
  - real-time
  - iteracompute
thumbnail: https://huggingface.co/IteraCompute/Lumine2-MXFP4/resolve/main/assets/iteracompute-cover.png
---

<div align="center">



<!-- ITERACOMPUTE_HERO_START -->
<p align="center">
  <a href="https://iteracompute.com/models/">
    <img src="assets/iteracompute-cover.png" alt="Lumine2-MXFP4 — IteraCompute" width="100%" />
  </a>
</p>
<!-- ITERACOMPUTE_HERO_END -->

# Lumine2 — MXFP4 Mixed-Precision

**Open OCP MXFP4 build of [`LumineResearch/Lumine2`](https://huggingface.co/LumineResearch/Lumine2) — {{VRAM_SAVINGS_PCT}}% lower weight memory (`{{SOURCE_GIB}} GiB` → `{{TOTAL_GIB}} GiB`) across NVIDIA Blackwell, Ampere/Hopper Marlin & AMD ROCm.**  
**{{MEAN_SQNR_DB_2}} dB MSE-searched SQNR · 100% BF16 Vision Encoder, SASH Gated DeltaNet State Gates, Action Head & MTP**

[![GPU Weights](https://img.shields.io/badge/Weights-{{TOTAL_GIB}}_GiB-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/Lumine2-MXFP4)
[![VRAM Savings](https://img.shields.io/badge/VRAM--{{VRAM_SAVINGS_PCT}}%25_vs_BF16-090D16?style=flat-square)](#memory--deployment-comparison)
[![Weight SQNR](https://img.shields.io/badge/Mean_SQNR-{{MEAN_SQNR_DB}}_dB-0055FF?style=flat-square)](#quantization-fidelity--architecture-map)
[![Format](https://img.shields.io/badge/Format-OCP_MXFP4_compressed--tensors-090D16?style=flat-square)](#quantization-fidelity--architecture-map)
[![License](https://img.shields.io/badge/License-Apache_2.0-087DFF?style=flat-square)](https://huggingface.co/LumineResearch/Lumine2)
[![Toolkit](https://img.shields.io/badge/Open_Toolkit-GitHub-090D16?style=flat-square)](https://github.com/IteraCompute/qwen4-35b-a3b-quant)
[![HF Collection](https://img.shields.io/badge/HF_Collection-37_FP4_Models-F59E0B?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)
[![IteraCompute API](https://img.shields.io/badge/API-iteracompute.com-087DFF?style=flat-square)](https://iteracompute.com/models/)
[![IteraBot Desktop](https://img.shields.io/badge/IteraBot-Desktop_AI_Assistant-10B981?style=flat-square)](https://iteracompute.com/harness/)

[Download & Verify](#download--verify) · [Serve with vLLM](#serve-with-vllm) · [VRAM Comparison](#memory--deployment-comparison) · [MXFP4 vs NVFP4](#choosing-between-mxfp4-and-nvfp4) · [中文说明](#中文说明)

</div>

---

## Highlights

- **Smallest Cross-GPU Footprint (`{{TOTAL_GIB}} GiB` vs `{{SOURCE_GIB}} GiB` BF16):** Cuts model weight footprint by **{{VRAM_SAVINGS_PCT}}%** — freeing **~9.5 GiB** of VRAM when co-running [`LumineResearch/Lumine2`](https://huggingface.co/LumineResearch/Lumine2) alongside AAA games on a 24–32 GB GPU, and fitting cleanly on **12–16 GB consumer GPUs (RTX 4070 Ti / 4080 / 5070 Ti / 5080)** for dedicated real-time agent serving.
- **Native Blackwell W4A4 + Hopper/Ampere Marlin W4A16 + AMD ROCm:** Exported in vLLM's standard **`compressed-tensors` `mxfp4-pack-quantized`** schema (`group_size=32`, E8M0 `uint8` block scales). In vLLM, this single checkpoint executes **native dynamic W4A4 FP4 Tensor Core kernels (FlashInfer)** on **SM100+ Blackwell** GPUs AND **W4A16 Marlin kernels** on **SM80+ Ampere / Ada / Hopper** GPUs (RTX 3090 / 4090 / A100 / L40S / H100) as well as **AMD Instinct ROCm**.
- **Per-Block MSE Scale Search (`{{MEAN_SQNR_DB}} dB` Mean SQNR):** Every 32-element block across all **{{QUANTIZED_MATRICES}}** quantized language-backbone matrices evaluates a 3-candidate E8M0 power-of-2 exponent search (`floor(log2(amax/6)) + {-1, 0, +1}`) to minimize squared reconstruction error.
- **100% Native BF16 Protected Core:** Preserves the entire **27-block Vision Encoder + Merger (`model.visual.*`)**, all **24 Gated DeltaNet recurrent state-decay gates (`in_proj_a`, `in_proj_b`, `conv1d`, `A_log`, `dt_bias`)**, **`embed_tokens`**, **`lm_head`** (85 keyboard/mouse control vocabulary & `<|thought_start|>`/`<|action_start|>` mode tokens), **RMSNorms**, and the **MTP speculative decoding head (`mtp.*`)** byte-for-byte in BF16.
- **100% Open & Verifiable:** Built from pinned commit `{{SOURCE_REVISION}}` of [`LumineResearch/Lumine2`](https://huggingface.co/LumineResearch/Lumine2) (Apache 2.0) with full `SHA256SUMS`, `quantization-run.json`, and open-source scripts in [`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant).

---

## Memory & Deployment Comparison

<!-- ITERACOMPUTE_QUANT_CHART_START -->
<p align="center">
  <img src="assets/iteracompute-quant-chart.png" alt="Lumine2-MXFP4 VRAM Compression & SQNR Telemetry" width="100%" />
</p>
<!-- ITERACOMPUTE_QUANT_CHART_END -->

| Checkpoint | Safetensors Size | VRAM vs BF16 | Mean Linear SQNR | Supported GPU Ecosystems |
| --- | ---: | ---: | ---: | --- |
| [`LumineResearch/Lumine2`](https://huggingface.co/LumineResearch/Lumine2) *(BF16)* | {{SOURCE_GIB}} GiB (`{{SOURCE_GB}} GB`) | Baseline | Reference | 24–32 GB *(tight when co-running AAA games)* |
| [`IteraCompute/Lumine2-NVFP4`](https://huggingface.co/IteraCompute/Lumine2-NVFP4) | **8.73 GiB** (`9.37 GB`) | **-51.5%** | **20.469 dB** | NVIDIA Blackwell (`group_size=16` highest SQNR) |
| **`IteraCompute/Lumine2-MXFP4`** *(this repo)* | **{{TOTAL_GIB}} GiB** (`{{TOTAL_GB}} GB`) | **-{{VRAM_SAVINGS_PCT}}%** | **{{MEAN_SQNR_DB}} dB** | **Blackwell W4A4 · RTX 30/40 & Hopper Marlin W4A16 · AMD ROCm** |

*Exact byte breakdown of this checkpoint: quantized MXFP4 + E8M0 scale tensors = `{{QUANT_SHARDS_GIB}} GiB`, native BF16 protected tensors (`embed_tokens`, `lm_head`, `model.visual.*`, `mtp.*`, DeltaNet state gates & norms) = `{{PROTECTED_BF16_GIB}} GiB` across `{{OUTPUT_SHARDS}}` safetensors shards.*

---

## Choosing Between MXFP4 and NVFP4

| Priority | Recommended Build | Why |
| --- | --- | --- |
| **Broadest GPU support (RTX 3090 / 4080 / 4090 / A100 / H100 Marlin + Blackwell W4A4 + AMD ROCm) & lowest VRAM** | **`IteraCompute/Lumine2-MXFP4`** *(this repo)* | Open OCP MXFP4 (`{{TOTAL_GIB}} GiB`, **-{{VRAM_SAVINGS_PCT}}%** vs BF16) runs from SM80 Ampere all the way to SM100 Blackwell and ROCm. |
| **Maximum microscaling weight fidelity (+~1.5 dB SQNR) on Blackwell GPUs** | [`IteraCompute/Lumine2-NVFP4`](https://huggingface.co/IteraCompute/Lumine2-NVFP4) | Finer `group_size=16` + FP8-E4M3 block scales maximize weight SNR on RTX 50-series / RTX PRO 6000 / B200. |

---

## Download & Verify

```bash
hf download IteraCompute/Lumine2-MXFP4 --local-dir ./Lumine2-MXFP4
cd Lumine2-MXFP4
sha256sum -c SHA256SUMS
```

---

## Serve with vLLM

```bash
vllm serve ./Lumine2-MXFP4 \
  --served-model-name lumine2-mxfp4 \
  --trust-remote-code \
  --tensor-parallel-size 1 \
  --enable-prefix-caching \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.85 \
  --kv-cache-dtype fp8
```

> **Tip for Co-Resident Gaming on a Single GPU:** Set `--gpu-memory-utilization 0.45`–`0.55` when sharing a 24–32 GB GPU (such as RTX 4090 or RTX 5090) with a running game, or `0.85` on a dedicated 12–16 GB inference card. Compatible with [`LumineResearch/Lumine2`](https://github.com/LumineResearch/Lumine2)'s SASH 128K two-timescale context server.

---

## Quantization Fidelity & Architecture Map

| Module Group | Precision | Details |
| --- | --- | --- |
| 32 Dense MLP Blocks (`layers.0..31.mlp.{gate,up,down}_proj`) | **OCP MXFP4** | E2M1 4-bit weights, `group_size=32`, E8M0 `uint8` MSE-searched block scales |
| 24 Gated DeltaNet Main Projections (`layers.*.linear_attn.{in_proj_qkv,in_proj_z,out_proj}`) | **OCP MXFP4** | E2M1 4-bit weights, `group_size=32`, E8M0 `uint8` MSE-searched block scales |
| 8 Full-Attention Blocks (`layers.*.self_attn.{q,k,v,o}_proj`) | **OCP MXFP4** | E2M1 4-bit weights, `group_size=32`, E8M0 `uint8` MSE-searched block scales |
| 24 Gated DeltaNet Recurrent Gates (`in_proj_a`, `in_proj_b`, `conv1d`, `A_log`, `dt_bias`, `norm`) | **BF16 (Unchanged)** | Preserves multi-hour SASH recurrent state stability |
| 27-Block Vision Encoder + Merger (`model.visual.*`) | **BF16 (Unchanged)** | Preserves 720p 5 Hz game HUD & UI perception fidelity |
| `embed_tokens`, `lm_head`, RMSNorms & 1-Layer MTP (`mtp.*`) | **BF16 (Unchanged)** | Preserves 85-key action grammar, Adaptive Thinking trigger & speculative decoding |

- **Measured Linear SQNR:** Mean **`{{MEAN_SQNR_DB}} dB`** (Min `{{MIN_SQNR_DB}} dB`, equivalent relative weight RMSE ≈ **`{{RMSE_PCT}}%`** across `{{QUANTIZED_MATRICES}}` matrices).

---

## 中文说明

**`IteraCompute/Lumine2-MXFP4`** 是 [IteraCompute](https://iteracompute.com/) 基于 [`LumineResearch/Lumine2`](https://huggingface.co/LumineResearch/Lumine2)（Apache 2.0，commit `{{SOURCE_REVISION_SHORT}}`，实时多模态通用游戏/桌面 Agent）构建的 **开放标准 `OCP MXFP4` (`compressed-tensors`) 混合精度量化版本**：

- **跨代显卡通吃 + 体积直降 {{VRAM_SAVINGS_PCT}}%**：权重从 **{{SOURCE_GIB}} GiB** 压缩至 **{{TOTAL_GIB}} GiB**；在 vLLM 中不仅支持 **Blackwell（RTX 5080 / 5090 / B200）原生动态 W4A4 FP4 加速**，还能在 **RTX 3090 / 4080 / 4090 / A100 / H100（SM80+ Marlin W4A16）** 以及 **AMD ROCm** 上直接运行，是 RTX 30/40 系玩家与跨平台开发者的首选版本。
- **逐块 E8M0 MSE 搜索 + 核心层 100% BF16 保护**：每个 32 元素分块均经过 3 候选指数均方误差搜索（实测平均重建信噪比 **`{{MEAN_SQNR_DB}} dB`**），同时完整保留 **27 层视觉编码器**、**24 层 Gated DeltaNet 状态衰减门控**、**词表与 `lm_head`** 及 **MTP 投机解码层** 的原始 BF16 精度。
- **姊妹版本**：如使用 NVIDIA Blackwell 显卡并追求极致微缩放信噪比（`group_size=16`），可选用 [`IteraCompute/Lumine2-NVFP4`](https://huggingface.co/IteraCompute/Lumine2-NVFP4)。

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

Browse the full catalog: [IteraCoder Adaptive Family (0.8B / 2B / 4B / 9B)](https://huggingface.co/collections/IteraCompute/iteracoder-adaptive-release-family-08b-2b-4b-6b18fca94c0b2c3f98c28deb) · [All 37 Verified NVFP4 & MXFP4 Quantizations](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775) · [IteraCompute Organization Hub](https://huggingface.co/IteraCompute)
<!-- ITERACOMPUTE_ECOSYSTEM_END -->

---

<div align="center">

Maintained by **[IteraCompute](https://iteracompute.com/)** · [Hugging Face Org](https://huggingface.co/IteraCompute) · [NVFP4 & MXFP4 Collection](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775) · [Open-Source Quantization Toolkit](https://github.com/IteraCompute/qwen4-35b-a3b-quant)  
<sub>Independent community quantization under Apache 2.0, unaffiliated with LumineResearch or Qwen. Full provenance in `quantization-run.json`.</sub>

</div>
