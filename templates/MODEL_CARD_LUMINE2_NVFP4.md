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
  - nvfp4
  - compressed-tensors
  - quantized
  - w4a16
  - blackwell
  - rtx-5090
  - rtx-5080
  - vllm
  - multimodal
  - game-agent
  - generalist-agent
  - keyboard-and-mouse
  - real-time
  - iteracompute
thumbnail: https://huggingface.co/IteraCompute/Lumine2-NVFP4/resolve/main/assets/iteracompute-cover.png
---

<div align="center">



<!-- ITERACOMPUTE_HERO_START -->
<p align="center">
  <a href="https://iteracompute.com/models/">
    <img src="assets/iteracompute-cover.png" alt="Lumine2-NVFP4 — IteraCompute" width="100%" />
  </a>
</p>
<!-- ITERACOMPUTE_HERO_END -->

# Lumine2 — NVFP4 Mixed-Precision

**Run [`LumineResearch/Lumine2`](https://huggingface.co/LumineResearch/Lumine2) alongside AAA PC games with {{VRAM_SAVINGS_PCT}}% lower GPU weight memory (`{{SOURCE_GIB}} GiB` → `{{TOTAL_GIB}} GiB`).**  
**{{MEAN_SQNR_DB_2}} dB linear SQNR · 100% BF16 Vision Encoder, SASH Gated DeltaNet State Gates, Action Head & MTP**

[![GPU Weights](https://img.shields.io/badge/Weights-{{TOTAL_GIB}}_GiB-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/Lumine2-NVFP4)
[![VRAM Savings](https://img.shields.io/badge/VRAM--{{VRAM_SAVINGS_PCT}}%25_vs_BF16-090D16?style=flat-square)](#memory--deployment-comparison)
[![Weight SQNR](https://img.shields.io/badge/Mean_SQNR-{{MEAN_SQNR_DB}}_dB-0055FF?style=flat-square)](#quantization-fidelity--architecture-map)
[![Format](https://img.shields.io/badge/Format-NVFP4_W4A16_compressed--tensors-090D16?style=flat-square)](#quantization-fidelity--architecture-map)
[![License](https://img.shields.io/badge/License-Apache_2.0-087DFF?style=flat-square)](https://huggingface.co/LumineResearch/Lumine2)
[![Toolkit](https://img.shields.io/badge/Open_Toolkit-GitHub-090D16?style=flat-square)](https://github.com/IteraCompute/qwen4-35b-a3b-quant)
[![HF Collection](https://img.shields.io/badge/HF_Collection-37_FP4_Models-F59E0B?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)
[![IteraCompute API](https://img.shields.io/badge/API-iteracompute.com-087DFF?style=flat-square)](https://iteracompute.com/models/)
[![IteraBot Desktop](https://img.shields.io/badge/IteraBot-Desktop_AI_Assistant-10B981?style=flat-square)](https://iteracompute.com/harness/)

[Download & Verify](#download--verify) · [Serve with vLLM](#serve-with-vllm) · [VRAM Comparison](#memory--deployment-comparison) · [NVFP4 vs MXFP4](#choosing-between-nvfp4-and-mxfp4) · [中文说明](#中文说明)

</div>

---

## Highlights

- **Co-Resident Gaming + Agent Ready (`{{TOTAL_GIB}} GiB` vs `{{SOURCE_GIB}} GiB` BF16):** Upstream [`LumineResearch/Lumine2`](https://huggingface.co/LumineResearch/Lumine2) (9.65B `Qwen3_5ForConditionalGeneration`) requires **{{SOURCE_GIB}} GiB** just for BF16 model weights — leaving scarce VRAM when sharing a GPU with *Cyberpunk 2077*, *Marvel's Spider-Man 2*, *Genshin Impact*, or *World of Warcraft* at 5 Hz 720p screenshots and 30 Hz keyboard/mouse control. **`IteraCompute/Lumine2-NVFP4`** shrinks weights to **{{TOTAL_GIB}} GiB** (**-{{VRAM_SAVINGS_PCT}}%**), freeing **~9+ GiB** on RTX 5090 and unlocking **16 GB GPUs (RTX 5080 / 5070 Ti / 4080)** for real-time agent deployment.
- **High Microscaling Fidelity (`{{MEAN_SQNR_DB}} dB` Mean SQNR):** All **{{QUANTIZED_MATRICES}}** heavy 2D language-backbone linear matrices (32 MLP blocks + 24 Gated DeltaNet `in_proj_qkv`/`in_proj_z`/`out_proj` + 8 Full-Attention `q/k/v/o_proj`) are quantized to **NVFP4 E2M1 (`group_size=16`)** with **FP8-E4M3 block scales** and **vLLM-aligned shared fused `weight_global_scale`** across `(gate_proj, up_proj)`, `(q_proj, k_proj, v_proj)`, and `(in_proj_qkv, in_proj_z)`.
- **100% Native BF16 on Vision, SASH Memory Gates, Control Tokens & MTP:**
  - **27-Block Vision Encoder + Merger (`model.visual.*`):** Byte-for-byte BF16 so 720p HUD text, minimap icons, crosshairs, and quest markers suffer zero visual quantization blur.
  - **24 Gated DeltaNet Recurrent State Gates (`in_proj_a`, `in_proj_b`, `conv1d`, `A_log`, `dt_bias`):** Byte-for-byte BF16 to preserve recurrent decay stability across multi-hour **SASH** (120-frame lower sash + 15-episode upper sash) sessions.
  - **Embeddings & `lm_head` (`248,320 × 4,096`):** Byte-for-byte BF16 to protect exact logits across Lumine2's 85 keyboard/mouse keys and `<|thought_start|>` / `<|action_start|>` Adaptive Thinking transitions.
  - **MTP Speculative Decoding Head (`mtp.*`):** Byte-for-byte BF16 for low-latency `<200 ms` step generation.
- **100% Open & Verifiable:** Built from pinned commit `{{SOURCE_REVISION}}` of [`LumineResearch/Lumine2`](https://huggingface.co/LumineResearch/Lumine2) (Apache 2.0) with full `SHA256SUMS`, `quantization-run.json`, and open-source scripts in [`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant).

---

## Memory & Deployment Comparison

<!-- ITERACOMPUTE_QUANT_CHART_START -->
<p align="center">
  <img src="assets/iteracompute-quant-chart.png" alt="Lumine2-NVFP4 VRAM Compression & SQNR Telemetry" width="100%" />
</p>
<!-- ITERACOMPUTE_QUANT_CHART_END -->

| Checkpoint | Safetensors Size | VRAM vs BF16 | Mean Linear SQNR | Practical Single-GPU Target |
| --- | ---: | ---: | ---: | --- |
| [`LumineResearch/Lumine2`](https://huggingface.co/LumineResearch/Lumine2) *(BF16)* | {{SOURCE_GIB}} GiB (`{{SOURCE_GB}} GB`) | Baseline | Reference | 24–32 GB *(tight when co-running AAA games)* |
| **`IteraCompute/Lumine2-NVFP4`** *(this repo)* | **{{TOTAL_GIB}} GiB** (`{{TOTAL_GB}} GB`) | **-{{VRAM_SAVINGS_PCT}}%** | **{{MEAN_SQNR_DB}} dB** | **12–16 GB Dedicated · 24–32 GB Co-Resident AAA Gaming** |
| [`IteraCompute/Lumine2-MXFP4`](https://huggingface.co/IteraCompute/Lumine2-MXFP4) | **8.53 GiB** (`9.15 GB`) | **-52.6%** | **18.936 dB** | **12–16 GB+ (Blackwell W4A4 / Hopper & Ampere Marlin / ROCm)** |

*Exact byte breakdown of this checkpoint: quantized FP4 + scale tensors = `{{QUANT_SHARDS_GIB}} GiB`, native BF16 protected tensors (`embed_tokens`, `lm_head`, `model.visual.*`, `mtp.*`, DeltaNet state gates & norms) = `{{PROTECTED_BF16_GIB}} GiB` across `{{OUTPUT_SHARDS}}` safetensors shards.*

---

## Choosing Between NVFP4 and MXFP4

| Priority | Recommended Build | Why |
| --- | --- | --- |
| **Highest weight fidelity + NVIDIA Blackwell (RTX 5090 / RTX 5080 / RTX PRO 6000 / B200)** | **`IteraCompute/Lumine2-NVFP4`** *(this repo)* | Finer `group_size=16` + FP8-E4M3 per-block scales achieve **`{{MEAN_SQNR_DB}} dB`** SQNR (RMSE ≈ `{{RMSE_PCT}}%`) with vLLM `NVFP4A16` (`CompressedTensorsW4A4Fp4(use_a16=True)`). |
| **Cross-architecture compatibility (Blackwell W4A4 FlashInfer, RTX 3090/4090/A100/H100 Marlin W4A16, AMD ROCm)** | [`IteraCompute/Lumine2-MXFP4`](https://huggingface.co/IteraCompute/Lumine2-MXFP4) | Open OCP MXFP4 (`group_size=32`, E8M0 power-of-2 MSE-searched scales) with slightly smaller disk/VRAM footprint. |

---

## Download & Verify

```bash
hf download IteraCompute/Lumine2-NVFP4 --local-dir ./Lumine2-NVFP4
cd Lumine2-NVFP4
sha256sum -c SHA256SUMS
```

---

## Serve with vLLM

```bash
vllm serve ./Lumine2-NVFP4 \
  --served-model-name lumine2-nvfp4 \
  --trust-remote-code \
  --tensor-parallel-size 1 \
  --enable-prefix-caching \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.85 \
  --kv-cache-dtype fp8
```

> **Tip for Co-Resident Gaming on a Single GPU:** Lower `--gpu-memory-utilization` (e.g. `0.45`–`0.55` on a 32 GB RTX 5090 or `0.65` on a dedicated secondary GPU) so DirectX 12 / Vulkan game engines retain ample framebuffer and texture VRAM. For full **SASH** (Sliding-And-Sawtooth Hybrid) 128K two-timescale context management (`--reasoning-history-rounds 15 --action-window-frames 120 --force-thinking-steps 120`), point the official [`LumineResearch/Lumine2`](https://github.com/LumineResearch/Lumine2) inference server at `./Lumine2-NVFP4`.

---

## Quantization Fidelity & Architecture Map

| Module Group | Precision | Details |
| --- | --- | --- |
| 32 Dense MLP Blocks (`layers.0..31.mlp.{gate,up,down}_proj`) | **NVFP4 (W4A16)** | E2M1 4-bit weights, `group_size=16`, FP8-E4M3 scales; `gate_proj` & `up_proj` share fused `weight_global_scale` |
| 24 Gated DeltaNet Main Projections (`layers.*.linear_attn.{in_proj_qkv,in_proj_z,out_proj}`) | **NVFP4 (W4A16)** | `in_proj_qkv` & `in_proj_z` share fused `weight_global_scale` (`in_proj_qkvz`) |
| 8 Full-Attention Blocks (`layers.*.self_attn.{q,k,v,o}_proj`) | **NVFP4 (W4A16)** | `q_proj`, `k_proj`, `v_proj` share fused `weight_global_scale` (`qkv_proj`) |
| 24 Gated DeltaNet Recurrent Gates (`in_proj_a`, `in_proj_b`, `conv1d`, `A_log`, `dt_bias`, `norm`) | **BF16 (Unchanged)** | Preserves multi-hour SASH recurrent state stability |
| 27-Block Vision Encoder + Merger (`model.visual.*`) | **BF16 (Unchanged)** | Preserves 720p 5 Hz game HUD & UI perception fidelity |
| `embed_tokens`, `lm_head`, RMSNorms & 1-Layer MTP (`mtp.*`) | **BF16 (Unchanged)** | Preserves 85-key action grammar, Adaptive Thinking trigger & speculative decoding |

- **Measured Linear SQNR:** Mean **`{{MEAN_SQNR_DB}} dB`** (Min `{{MIN_SQNR_DB}} dB`, equivalent relative weight RMSE ≈ **`{{RMSE_PCT}}%`** across `{{QUANTIZED_MATRICES}}` matrices).

---

## 中文说明

**`IteraCompute/Lumine2-NVFP4`** 是 [IteraCompute](https://iteracompute.com/) 基于 [`LumineResearch/Lumine2`](https://huggingface.co/LumineResearch/Lumine2)（Apache 2.0，commit `{{SOURCE_REVISION_SHORT}}`，首个可通关《赛博朋克 2077》《漫威蜘蛛侠 2》主线的实时多模态通用游戏 Agent）构建的 **`NVFP4` (`compressed-tensors` W4A16) 混合精度量化版本**：

- **显存与体积直降 {{VRAM_SAVINGS_PCT}}%**：原版 BF16 仅模型权重就占 **{{SOURCE_GIB}} GiB**，与 3A 游戏同卡运行时显存捉襟见肘；本版本将权重压缩至 **{{TOTAL_GIB}} GiB**，在 RTX 5090（32 GB）上额外释放 **9 GiB+** 显存给游戏渲染与 KV Cache，并首次让 **12 GB / 16 GB 主流显卡（RTX 5080 / 5070 Ti / 4080）** 也能轻松部署 Lumine2。
- **针对实时视觉操作与 SASH 记忆精调保护边界**：全量 **27 层视觉编码器**（保障 720p 游戏 HUD 文字、准星与小地图零量化模糊）、**24 层 Gated DeltaNet 递归状态衰减门控**（`in_proj_a`/`in_proj_b`/`conv1d`，保障长时 SASH 双时间尺度记忆不漂移）、**词表与 `lm_head`**（85 键鼠动作与 `<|thought_start|>` 思考切换）以及 **MTP 投机解码层** 100% 保留原始 BF16；200 个主干大线性矩阵实测平均重建信噪比达 **`{{MEAN_SQNR_DB}} dB`**，并对 vLLM 融合层（`gate_up_proj`、`qkv_proj`、`in_proj_qkvz`）做了严格的 `weight_global_scale` 对齐。
- **姊妹版本**：如需在 Hopper / Ampere（RTX 3090 / 4090 / A100 / H100 Marlin W4A16）或 AMD ROCm 上获得最广跨硬件兼容，可选用 [`IteraCompute/Lumine2-MXFP4`](https://huggingface.co/IteraCompute/Lumine2-MXFP4)。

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
