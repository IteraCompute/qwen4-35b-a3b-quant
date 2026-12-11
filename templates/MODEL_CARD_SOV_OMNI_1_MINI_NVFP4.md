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
  - nvfp4
  - compressed-tensors
  - quantized
  - w4a16
  - blackwell
  - rtx-5090
  - vllm
  - multimodal
  - iteracompute
thumbnail: https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-NVFP4/resolve/main/assets/iteracompute-cover.png
---

<div align="center">



<!-- ITERACOMPUTE_HERO_START -->
<p align="center">
  <a href="https://iteracompute.com/models/">
    <img src="assets/iteracompute-cover.png" alt="SOV-Omni-1-Mini-NVFP4 — IteraCompute" width="100%" />
  </a>
</p>
<!-- ITERACOMPUTE_HERO_END -->

# SOV-Omni-1-Mini — NVFP4 Mixed-Precision

**First open `NVFP4` (`compressed-tensors` W4A16) build of Salesforce's 31.4B audio-native voice agent ([`salesforce-sovereign-intelligence/SOV-Omni-1-Mini`](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini)) by [IteraCompute](https://iteracompute.com/).**  
**{{VRAM_SAVINGS_PCT}}% lower weight memory (`{{SOURCE_GIB}} GiB` down to `{{TOTAL_GIB}} GiB`) · `{{MEAN_SQNR_DB}} dB` mean SQNR · 100% BF16 Whisper Audio Tower, SwiGLU Projector & 262K Embeddings**

[![Weights](https://img.shields.io/badge/Weights-{{TOTAL_GIB}}_GiB-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-NVFP4)
[![VRAM Savings](https://img.shields.io/badge/VRAM--{{VRAM_SAVINGS_PCT}}%25_vs_BF16-090D16?style=flat-square)](#memory--deployment-comparison)
[![Mean SQNR](https://img.shields.io/badge/Mean_SQNR-{{MEAN_SQNR_DB}}_dB-0055FF?style=flat-square)](#quantization-fidelity--architecture-map)
[![Format](https://img.shields.io/badge/Format-NVFP4_W4A16_compressed--tensors-090D16?style=flat-square)](#quantization-fidelity--architecture-map)
[![License](https://img.shields.io/badge/License-Apache_2.0-087DFF?style=flat-square)](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini)
[![Sibling](https://img.shields.io/badge/MXFP4_Twin-18.40_GiB_|_18.94_dB-6366F1?style=flat-square)](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-MXFP4)
[![HF Collection](https://img.shields.io/badge/HF_Collection-37_FP4_Models-F59E0B?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)
[![Toolkit](https://img.shields.io/badge/Open_Toolkit-GitHub-090D16?style=flat-square&logo=github)](https://github.com/IteraCompute/qwen4-35b-a3b-quant)
[![IteraCompute API](https://img.shields.io/badge/API-iteracompute.com-087DFF?style=flat-square)](https://iteracompute.com/models/)
[![IteraBot Desktop](https://img.shields.io/badge/IteraBot-Desktop_AI_Assistant-10B981?style=flat-square)](https://iteracompute.com/harness/)

[Download & Verify](#download--verify) · [Serve with vLLM](#serve-with-vllm) · [VRAM Comparison](#memory--deployment-comparison) · [NVFP4 vs MXFP4](#choosing-between-nvfp4-and-mxfp4) · [Architecture Map](#quantization-fidelity--architecture-map) · [中文说明](#中文说明)

</div>

---

## Highlights

- **From an 80 GB H100 Down to a Single 24 GB / 32 GB GPU (`{{TOTAL_GIB}} GiB` vs `{{SOURCE_GIB}} GiB` BF16):** Upstream [`salesforce-sovereign-intelligence/SOV-Omni-1-Mini`](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini) (`31.4B` total parameters, `UltravoxModel` combining Whisper `large-v3-turbo` + Gemma 4 31B, **VoiceBench `90.60` (#1)**, **τ-Voice `72.9%` (#1 open-weight)**, **Big Bench Audio `97.0%`**) requires an **80 GB H100 or H200** in BF16. **`IteraCompute/SOV-Omni-1-Mini-NVFP4`** slashes weight memory by **{{VRAM_SAVINGS_PCT}}%** to **`{{TOTAL_GIB}} GiB`**, fitting comfortably on a single **32 GB RTX 5090 / RTX PRO 6000** (~12+ GiB KV headroom for 32K audio-text sessions) or **24 GB GPU**.
- **High Microscaling Fidelity (`{{MEAN_SQNR_DB}} dB` Mean SQNR, Min `{{MIN_SQNR_DB}} dB`):** Quantizes all **{{QUANTIZED_MATRICES}}** Gemma 4 31B backbone linear matrices (60 MLP blocks + 60 attention blocks, including `attention_k_eq_v=true` full-attention layers) to **NVFP4 E2M1 (`group_size=16`)** with **FP8-E4M3 per-block scales** and **vLLM-aligned bit-identical shared `weight_global_scale`** across co-fused `(gate_proj, up_proj)` and `(q_proj, k_proj[, v_proj])` groups.
- **100% Native BF16 on Speech Perception, Spoken-ID Calibration & Reasoning Router:**
  - **Whisper `large-v3-turbo` Audio Tower (`audio_tower.*`, 32 encoder layers, `1.20 GiB`):** Preserved byte-for-byte in native BF16 so accented speech, spelled-out email addresses, and account IDs retain full upstream fidelity.
  - **8× Frame-Stacking SwiGLU Audio Projector (`multi_modal_projector.*`, `101 MiB`):** Preserved byte-for-byte in native BF16 so continuous speech embeddings align identically with the Gemma 4 text space.
  - **Tied 262K Embeddings (`language_model.model.embed_tokens.weight`, `2.625 GiB`), `q_norm`, `k_norm`, `layer_scalar` & RMSNorms:** Byte-for-byte native BF16 (`{{PROTECTED_BF16_GIB}} GiB` total protected tensors), with companion `router/` (`head.safetensors`) and `cookbook/` voice-agent files included intact.
- **100% Open & Verifiable:** Built from pinned commit `{{SOURCE_REVISION}}` of [`salesforce-sovereign-intelligence/SOV-Omni-1-Mini`](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini) (Apache 2.0) with structural preflight validation (`scripts/validate_artifact.py`), full `SHA256SUMS`, `quantization-run.json`, and 1-click Colab notebook in [`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant).

---

## Memory & Deployment Comparison

<!-- ITERACOMPUTE_QUANT_CHART_START -->
<p align="center">
  <img src="assets/iteracompute-quant-chart.png" alt="SOV-Omni-1-Mini-NVFP4 VRAM Compression & SQNR Telemetry" width="100%" />
</p>
<!-- ITERACOMPUTE_QUANT_CHART_END -->

| Checkpoint | Safetensors Size | VRAM vs BF16 | Mean Linear SQNR | Practical Single-GPU Tier |
| --- | ---: | ---: | ---: | --- |
| [`salesforce-sovereign-intelligence/SOV-Omni-1-Mini`](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini) *(BF16)* | {{SOURCE_GIB}} GiB (`{{SOURCE_GB}} GB`) | Baseline | Reference | 1× 80 GB H100 / H200 |
| [**`IteraCompute/SOV-Omni-1-Mini-NVFP4`**](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-NVFP4) *(this repo)* | **{{TOTAL_GIB}} GiB** (`{{TOTAL_GB}} GB`) | **-{{VRAM_SAVINGS_PCT}}%** | **{{MEAN_SQNR_DB}} dB** | **1× 24–32 GB NVIDIA Blackwell (RTX 5090 / PRO 6000)** |
| [**`IteraCompute/SOV-Omni-1-Mini-MXFP4`**](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-MXFP4) *(sister build)* | **18.40 GiB** (`19.76 GB`) | **-68.5%** | **18.938 dB** | **1× 24–32 GB (Blackwell · RTX 30/40 & Hopper Marlin · ROCm)** |

*Exact safetensors breakdown of this checkpoint: quantized NVFP4 linear + scale tensors = `{{QUANT_SHARDS_GIB}} GiB`, native BF16 protected tensors (`audio_tower`, `multi_modal_projector`, `embed_tokens`, norms) = `{{PROTECTED_BF16_GIB}} GiB` across `{{OUTPUT_SHARDS}}` shard(s) (`{{TOTAL_OUTPUT_TENSORS}}` tensors).*

---

## Choosing Between NVFP4 and MXFP4

| Priority | Recommended Build | Why |
| --- | --- | --- |
| **Highest backbone weight fidelity + NVIDIA Blackwell (RTX 5090 / RTX PRO 6000 / B200)** | [**`IteraCompute/SOV-Omni-1-Mini-NVFP4`**](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-NVFP4) *(this repo)* | Finer `group_size=16` + FP8-E4M3 block scales yield **`{{MEAN_SQNR_DB}} dB`** SQNR (**+1.53 dB** over MXFP4, RMSE ≈ `{{RMSE_PCT}}%`) with vLLM `NVFP4A16`. |
| **Broadest cross-GPU support (RTX 3090 / 4090 / A100 / H100 Marlin W4A16 + Blackwell + AMD ROCm) & extra ~0.85 GiB VRAM headroom** | [**`IteraCompute/SOV-Omni-1-Mini-MXFP4`**](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-MXFP4) | Open OCP MXFP4 (`group_size=32`, E8M0 MSE scales, **`18.40 GiB`**, `18.938 dB` SQNR) fits 24 GB GPUs with maximum KV cache room. |

---

## Download & Verify

```bash
hf download IteraCompute/SOV-Omni-1-Mini-NVFP4 --local-dir ./SOV-Omni-1-Mini-NVFP4
cd SOV-Omni-1-Mini-NVFP4
sha256sum -c SHA256SUMS
```

---

## Serve with vLLM

`vLLM >= 0.32.0` natively supports `UltravoxModel` with Gemma 4 tool-calling and reasoning parsers:

```bash
vllm serve ./SOV-Omni-1-Mini-NVFP4 \
  --served-model-name sov-omni-1-mini-nvfp4 \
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
    model="sov-omni-1-mini-nvfp4",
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
| Gemma 4 31B MLP & Self-Attention (`language_model.model.layers.0..59.*`, `{{QUANTIZED_MATRICES}}` matrices) | **NVFP4 (W4A16)** | E2M1 4-bit weights, `group_size=16`, FP8-E4M3 scales, shared `(gate_proj, up_proj)` and `(q_proj, k_proj[, v_proj])` FP32 global scales (`{{QUANT_SHARDS_GIB}} GiB`, mean SQNR **`{{MEAN_SQNR_DB}} dB`**, min `{{MIN_SQNR_DB}} dB`) |
| Whisper `large-v3-turbo` Audio Tower (`audio_tower.*`, 32 encoder layers, `1.20 GiB`) | **BF16 (Unchanged)** | Preserves 16 kHz continuous speech encoding, accents & spelled-out identifiers |
| 8× Frame-Stacking SwiGLU Projector (`multi_modal_projector.*`, `101 MiB`) | **BF16 (Unchanged)** | Preserves 6.25 Hz audio-to-Gemma4 embedding alignment |
| Tied 262K Embeddings (`language_model.model.embed_tokens`, `2.625 GiB`), `q_norm`, `k_norm`, `layer_scalar` & Norms | **BF16 (Unchanged)** | Preserves structured tool-call schemas & reasoning tokens (`{{PROTECTED_BF16_GIB}} GiB` protected total) |
| Companion Assets (`router/head.safetensors`, `cookbook/*`, `ultravox_*.py`) | **Original (Unchanged)** | Preserves turn-level reasoning router & voice-agent cookbook out of the box |

- **Pinned Upstream Commit:** [`salesforce-sovereign-intelligence/SOV-Omni-1-Mini`](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini) @ `{{SOURCE_REVISION_SHORT}}` (`{{SOURCE_REVISION}}`)
- **Integrity:** `{{OUTPUT_SHARDS}}` shard(s), `{{TOTAL_OUTPUT_TENSORS}}` tensors, verified `SHA256SUMS` & `quantization-run.json`

---

## 中文说明

**`IteraCompute/SOV-Omni-1-Mini-NVFP4`** 是 [IteraCompute](https://iteracompute.com/) 基于 Salesforce 开源端到端语音 Agent 大模型 [`salesforce-sovereign-intelligence/SOV-Omni-1-Mini`](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini)（Apache 2.0，commit `{{SOURCE_REVISION_SHORT}}`，`31.4B` 参数，Whisper `large-v3-turbo` 音频编码器 + SwiGLU 投影层 + Gemma 4 31B 主干，VoiceBench `90.60` / τ-Voice `72.9%` / Big Bench Audio `97.0%`）构建的 **`NVFP4`（`compressed-tensors` W4A16）混合精度量化版本**：

- **把原本需要 80 GB H100/H200 的模型放进 24–32 GB 单卡**：权重体积从 **{{SOURCE_GIB}} GiB** 大幅压缩至 **{{TOTAL_GIB}} GiB**（节省 **{{VRAM_SAVINGS_PCT}}%**），`{{QUANTIZED_MATRICES}}` 个语言主干线性矩阵实测平均重建信噪比达 **`{{MEAN_SQNR_DB}} dB`**，单张 32 GB RTX 5090 或 24 GB 显卡即可流畅部署 32K 上下文语音 Agent。
- **语音前端与词表 100% 原始 BF16 精度保护**：完整保留 **32 层 Whisper `large-v3-turbo` 音频编码器（`audio_tower.*`）**、**8× 帧堆叠 SwiGLU 投影器（`multi_modal_projector.*`）**、**262K 共享词表嵌入** 与归一化层原生 BF16 精度，确保口音识别、拼写邮箱/账号与结构化函数调用稳定不漂移，并完整保留 `router/` 思考路由权重与 `cookbook/` 示例。
- **跨代显卡姊妹版**：如使用 RTX 3090 / 4090 / A100 / H100（Marlin W4A16）或 AMD ROCm，推荐选用 [`IteraCompute/SOV-Omni-1-Mini-MXFP4`](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-MXFP4)（**18.40 GiB**，节省 **68.5%**，`18.938 dB` SQNR）。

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
