---
license: apache-2.0
base_model: salesforce-sovereign-intelligence/SOV-Omni-1-Mini
base_model_relation: quantized
library_name: vllm
pipeline_tag: audio-text-to-text
language:
  - en
tags:
  - ultravox
  - gemma4
  - whisper
  - speech
  - audio
  - voice-agents
  - tool-calling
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
thumbnail: https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-MXFP4/resolve/main/assets/iteracompute-cover.png
---

<div align="center">



<!-- ITERACOMPUTE_HERO_START -->
<p align="center">
  <a href="https://iteracompute.com/models/">
    <img src="assets/iteracompute-cover.png" alt="SOV-Omni-1-Mini-MXFP4 — IteraCompute" width="100%" />
  </a>
</p>
<!-- ITERACOMPUTE_HERO_END -->

# SOV-Omni-1-Mini — MXFP4 Mixed-Precision

**First open OCP `MXFP4` (`compressed-tensors`) build of Salesforce's 31.4B audio-native voice agent ([`salesforce-sovereign-intelligence/SOV-Omni-1-Mini`](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini)) by [IteraCompute](https://iteracompute.com/).**  
**{{VRAM_SAVINGS_PCT}}% lower weight memory (`{{SOURCE_GIB}} GiB` down to `{{TOTAL_GIB}} GiB`) · `{{MEAN_SQNR_DB}} dB` MSE-searched SQNR · Blackwell, RTX 30/40 & Hopper Marlin, and AMD ROCm**

[![Weights](https://img.shields.io/badge/Weights-{{TOTAL_GIB}}_GiB-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-MXFP4)
[![VRAM Savings](https://img.shields.io/badge/VRAM--{{VRAM_SAVINGS_PCT}}%25_vs_BF16-090D16?style=flat-square)](#memory--deployment-comparison)
[![Mean SQNR](https://img.shields.io/badge/Mean_SQNR-{{MEAN_SQNR_DB}}_dB-0055FF?style=flat-square)](#quantization-fidelity--architecture-map)
[![Format](https://img.shields.io/badge/Format-OCP_MXFP4_compressed--tensors-090D16?style=flat-square)](#quantization-fidelity--architecture-map)
[![License](https://img.shields.io/badge/License-Apache_2.0-087DFF?style=flat-square)](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini)
[![Sibling](https://img.shields.io/badge/NVFP4_Twin-19.26_GiB_|_20.47_dB-6366F1?style=flat-square)](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-NVFP4)
[![HF Collection](https://img.shields.io/badge/HF_Collection-37_FP4_Models-F59E0B?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)
[![Toolkit](https://img.shields.io/badge/Open_Toolkit-GitHub-090D16?style=flat-square&logo=github)](https://github.com/IteraCompute/qwen4-35b-a3b-quant)
[![IteraCompute API](https://img.shields.io/badge/API-iteracompute.com-087DFF?style=flat-square)](https://iteracompute.com/models/)
[![IteraBot Desktop](https://img.shields.io/badge/IteraBot-Desktop_AI_Assistant-10B981?style=flat-square)](https://iteracompute.com/harness/)

[Download & Verify](#download--verify) · [Serve with vLLM](#serve-with-vllm) · [VRAM Comparison](#memory--deployment-comparison) · [MXFP4 vs NVFP4](#choosing-between-mxfp4-and-nvfp4) · [Architecture Map](#quantization-fidelity--architecture-map) · [中文说明](#中文说明)

</div>

---

## Highlights

- **First Open OCP MXFP4 Build of `SOV-Omni-1-Mini` (`{{TOTAL_GIB}} GiB` vs `{{SOURCE_GIB}} GiB` BF16):** Shrinks Salesforce's `31.4B` audio-native voice agent (Whisper `large-v3-turbo` + Gemma 4 31B, **VoiceBench `90.60` (#1)**, **τ-Voice `72.9%` (#1 open-weight)**, **Big Bench Audio `97.0%`**) by **{{VRAM_SAVINGS_PCT}}%** — turning an **80 GB H100/H200** BF16 checkpoint into an **`{{TOTAL_GIB}} GiB`** checkpoint deployable on **single 24 GB / 32 GB GPUs (RTX 3090 / 4090 / 5090 / L40S)**, **Hopper/Ampere servers (A100 / H100 via vLLM Marlin W4A16)**, and **AMD Instinct ROCm**.
- **Per-Block E8M0 MSE Scale Search (`{{MEAN_SQNR_DB}} dB` Mean SQNR, Min `{{MIN_SQNR_DB}} dB`):** Every 32-element block across all **{{QUANTIZED_MATRICES}}** quantized Gemma 4 31B linear matrices evaluates a 3-candidate E8M0 power-of-2 exponent search (`floor(log2(amax/6)) + {-1, 0, +1}`) to minimize squared weight reconstruction error.
- **100% Native BF16 on Speech Perception, Spoken-ID Calibration & Reasoning Router:** Preserves the entire 32-layer **Whisper `large-v3-turbo` Audio Tower (`audio_tower.*`, `1.20 GiB`)**, the **8× stacking SwiGLU Audio Projector (`multi_modal_projector.*`, `101 MiB`)**, **tied 262K embeddings (`language_model.model.embed_tokens.weight`, `2.625 GiB`)**, **`q_norm`/`k_norm`/`layer_scalar`**, and all **RMSNorms** byte-for-byte in native BF16 (`{{PROTECTED_BF16_GIB}} GiB`), plus the companion `router/` reasoning router (`head.safetensors`) and `cookbook/` voice-agent files intact.
- **100% Open & Verifiable:** Built from pinned commit `{{SOURCE_REVISION}}` of [`salesforce-sovereign-intelligence/SOV-Omni-1-Mini`](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini) (Apache 2.0) with structural preflight validation (`scripts/validate_artifact.py`), full `SHA256SUMS`, `quantization-run.json`, and 1-click Colab notebook in [`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant).

---

## Memory & Deployment Comparison

<!-- ITERACOMPUTE_QUANT_CHART_START -->
<p align="center">
  <img src="assets/iteracompute-quant-chart.png" alt="SOV-Omni-1-Mini-MXFP4 VRAM Compression & SQNR Telemetry" width="100%" />
</p>
<!-- ITERACOMPUTE_QUANT_CHART_END -->

| Checkpoint | Safetensors Size | VRAM vs BF16 | Mean Linear SQNR | Supported GPU Ecosystems |
| --- | ---: | ---: | ---: | --- |
| [`salesforce-sovereign-intelligence/SOV-Omni-1-Mini`](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini) *(BF16)* | {{SOURCE_GIB}} GiB (`{{SOURCE_GB}} GB`) | Baseline | Reference | 1× 80 GB H100 / H200 |
| [**`IteraCompute/SOV-Omni-1-Mini-NVFP4`**](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-NVFP4) *(sister build)* | **19.26 GiB** (`20.68 GB`) | **-67.1%** | **20.472 dB** | NVIDIA Blackwell (`group_size=16` highest SQNR) |
| [**`IteraCompute/SOV-Omni-1-Mini-MXFP4`**](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-MXFP4) *(this repo)* | **{{TOTAL_GIB}} GiB** (`{{TOTAL_GB}} GB`) | **-{{VRAM_SAVINGS_PCT}}%** | **{{MEAN_SQNR_DB}} dB** | **Blackwell · RTX 30/40 & Hopper Marlin W4A16 · AMD ROCm** |

*Exact safetensors breakdown of this checkpoint: quantized MXFP4 linear + E8M0 scale tensors = `{{QUANT_SHARDS_GIB}} GiB`, native BF16 protected tensors (`audio_tower`, `multi_modal_projector`, `embed_tokens`, norms) = `{{PROTECTED_BF16_GIB}} GiB` across `{{OUTPUT_SHARDS}}` shard(s) (`{{TOTAL_OUTPUT_TENSORS}}` tensors).*

---

## Choosing Between MXFP4 and NVFP4

| Priority | Recommended Build | Why |
| --- | --- | --- |
| **Broadest cross-GPU support (RTX 3090 / 4090 / A100 / H100 Marlin + Blackwell + AMD ROCm) & lowest VRAM** | [**`IteraCompute/SOV-Omni-1-Mini-MXFP4`**](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-MXFP4) *(this repo)* | Open OCP MXFP4 (`{{TOTAL_GIB}} GiB`, **-{{VRAM_SAVINGS_PCT}}%** vs BF16) fits comfortably inside 24 GB / 32 GB single GPUs across GPU generations. |
| **Highest microscaling fidelity (+1.53 dB SQNR) on NVIDIA Blackwell** | [**`IteraCompute/SOV-Omni-1-Mini-NVFP4`**](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-NVFP4) | Finer `group_size=16` + FP8-E4M3 block scales achieve **`20.472 dB`** SQNR (`19.26 GiB`) on RTX 5090 / B200. |

---

## Download & Verify

```bash
hf download IteraCompute/SOV-Omni-1-Mini-MXFP4 --local-dir ./SOV-Omni-1-Mini-MXFP4
cd SOV-Omni-1-Mini-MXFP4
sha256sum -c SHA256SUMS
```

---

## Serve with vLLM

`vLLM >= 0.32.0` natively supports `UltravoxModel` with Gemma 4 tool-calling and reasoning parsers:

```bash
vllm serve ./SOV-Omni-1-Mini-MXFP4 \
  --served-model-name sov-omni-1-mini-mxfp4 \
  --max-model-len 32768 \
  --trust-remote-code \
  --gpu-memory-utilization 0.90 \
  --enable-auto-tool-choice \
  --tool-call-parser gemma4 \
  --reasoning-parser gemma4
```

### Quick Audio Request (OpenAI SDK + Optional Reasoning Router)

```python
import base64
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")
audio_b64 = base64.b64encode(open("cookbook/examples/three_turns.wav", "rb").read()).decode()

response = client.chat.completions.create(
    model="sov-omni-1-mini-mxfp4",
    messages=[
        {"role": "system", "content": "You are a concise voice support agent."},
        {"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}}]},
    ],
    temperature=0.0,
)
print(response.choices[0].message.content)
```

---

## Quantization Fidelity & Architecture Map

| Module Group | Precision | Details |
| --- | --- | --- |
| Gemma 4 31B MLP & Self-Attention (`language_model.model.layers.0..59.*`, `{{QUANTIZED_MATRICES}}` matrices) | **OCP MXFP4** | E2M1 4-bit weights, `group_size=32`, E8M0 `uint8` MSE-searched block scales (`{{QUANT_SHARDS_GIB}} GiB`, mean SQNR **`{{MEAN_SQNR_DB}} dB`**, min `{{MIN_SQNR_DB}} dB`) |
| Whisper `large-v3-turbo` Audio Tower (`audio_tower.*`, 32 encoder layers, `1.20 GiB`) | **BF16 (Unchanged)** | Preserves 16 kHz continuous speech encoding, accents & spelled-out identifiers |
| 8× Frame-Stacking SwiGLU Projector (`multi_modal_projector.*`, `101 MiB`) | **BF16 (Unchanged)** | Preserves 6.25 Hz audio-to-Gemma4 embedding alignment |
| Tied 262K Embeddings (`language_model.model.embed_tokens`, `2.625 GiB`), `q_norm`, `k_norm`, `layer_scalar` & Norms | **BF16 (Unchanged)** | Preserves structured tool-call schemas & reasoning tokens (`{{PROTECTED_BF16_GIB}} GiB` protected total) |
| Companion Assets (`router/head.safetensors`, `cookbook/*`, `ultravox_*.py`) | **Original (Unchanged)** | Preserves turn-level reasoning router & voice-agent cookbook out of the box |

- **Pinned Upstream Commit:** [`salesforce-sovereign-intelligence/SOV-Omni-1-Mini`](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini) @ `{{SOURCE_REVISION_SHORT}}` (`{{SOURCE_REVISION}}`)
- **Integrity:** `{{OUTPUT_SHARDS}}` shard(s), `{{TOTAL_OUTPUT_TENSORS}}` tensors, verified `SHA256SUMS` & `quantization-run.json`

---

## 中文说明

**`IteraCompute/SOV-Omni-1-Mini-MXFP4`** 是 [IteraCompute](https://iteracompute.com/) 基于 Salesforce 开源端到端语音 Agent 大模型 [`salesforce-sovereign-intelligence/SOV-Omni-1-Mini`](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini)（Apache 2.0，commit `{{SOURCE_REVISION_SHORT}}`，`31.4B` 参数，Whisper `large-v3-turbo` 音频编码器 + SwiGLU 投影层 + Gemma 4 31B 主干，VoiceBench `90.60` / τ-Voice `72.9%` / Big Bench Audio `97.0%`）首发的 **开放标准 `OCP MXFP4`（`compressed-tensors`）混合精度量化版本**：

- **跨代显卡通吃 + 显存直降 {{VRAM_SAVINGS_PCT}}%**：权重从 **{{SOURCE_GIB}} GiB**（原版需 80 GB H100/H200）压缩至 **{{TOTAL_GIB}} GiB**，**24 GB / 32 GB 单卡（RTX 3090 / 4090 / 5090 / L40S）**、**A100 / H100（Marlin W4A16）** 以及 **AMD ROCm** 均可直接流畅部署。
- **逐块 E8M0 MSE 搜索 + 语音前端 100% 原始精度保护**：**{{QUANTIZED_MATRICES}}** 个语言主干线性矩阵实测平均重建信噪比达 **`{{MEAN_SQNR_DB}} dB`**，同时完整保留 **32 层 Whisper `large-v3-turbo` 音频编码器（`audio_tower.*`）**、**SwiGLU 投影器（`multi_modal_projector.*`）**、**262K 共享词表嵌入** 与归一化层原生 BF16 精度，并完整附带 `router/` 与 `cookbook/` 示例。Blackwell 专属更高信噪比版本见 [`IteraCompute/SOV-Omni-1-Mini-NVFP4`](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-NVFP4)（**19.26 GiB**，`20.472 dB` SQNR）。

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
| [**`MiniCPM5-15B-A2.5B-NVFP4`**](https://huggingface.co/IteraCompute/MiniCPM5-15B-A2.5B-NVFP4) | 15B 512K Sparse MoE Reasoning | `9.69 GiB` (`-65.3%`) · `20.45 dB` SQNR · Single 12–16 GB GPU |
| [**`Lumine2-NVFP4`**](https://huggingface.co/IteraCompute/Lumine2-NVFP4) | 9.65B Real-Time Multimodal VLM | `8.73 GiB` (`-51.5%`) · `20.47 dB` SQNR · BF16 27-Block Vision & DeltaNet SASH |
| [**`Molmo3-8B-NVFP4`**](https://huggingface.co/IteraCompute/Molmo3-8B-NVFP4) | 8B Spatial Grounding VLM | `10.16 GiB` (`-68.7%`) · `20.47 dB` SQNR · BF16 ViT & Pointing Heads |

Browse the full catalog: [IteraCoder Adaptive Family (0.8B / 2B / 4B / 9B)](https://huggingface.co/collections/IteraCompute/iteracoder-adaptive-release-family-08b-2b-4b-6b18fca94c0b2c3f98c28deb) · [All 37 Verified NVFP4 & MXFP4 Quantizations](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775) · [IteraCompute Organization Hub](https://huggingface.co/IteraCompute)
<!-- ITERACOMPUTE_ECOSYSTEM_END -->

---

<div align="center">

Maintained by **[IteraCompute](https://iteracompute.com/)** · [Hugging Face Org](https://huggingface.co/IteraCompute) · [NVFP4 & MXFP4 Collection](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775) · [Open-Source Quantization Toolkit](https://github.com/IteraCompute/qwen4-35b-a3b-quant)  
<sub>Independent community quantization under Apache 2.0, unaffiliated with Salesforce, Google, OpenAI, NVIDIA, or AMD. Full provenance in `quantization-run.json`.</sub>

</div>
