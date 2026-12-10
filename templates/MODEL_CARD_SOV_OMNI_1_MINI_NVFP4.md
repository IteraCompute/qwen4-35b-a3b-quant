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
---

<div align="center">

# SOV-Omni-1-Mini — NVFP4 Mixed-Precision

**First open `NVFP4` (`compressed-tensors` W4A16) build of [`salesforce-sovereign-intelligence/SOV-Omni-1-Mini`](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini) by [IteraCompute](https://iteracompute.com/) — {{VRAM_SAVINGS_PCT}}% lower weight memory (`{{SOURCE_GIB}} GiB` down to `{{TOTAL_GIB}} GiB`).**  
**{{MEAN_SQNR_DB_2}} dB mean SQNR · 100% BF16 Whisper `large-v3-turbo` Audio Tower, SwiGLU Audio Projector, Tied Embeddings & Norms**

[![Weights](https://img.shields.io/badge/Weights-{{TOTAL_GIB}}_GiB-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-NVFP4)
[![VRAM Savings](https://img.shields.io/badge/VRAM--{{VRAM_SAVINGS_PCT}}%25_vs_BF16-090D16?style=flat-square)](#memory--deployment-comparison)
[![Mean SQNR](https://img.shields.io/badge/Mean_SQNR-{{MEAN_SQNR_DB}}_dB-0055FF?style=flat-square)](#quantization-fidelity--architecture-map)
[![Format](https://img.shields.io/badge/Format-NVFP4_W4A16_compressed--tensors-090D16?style=flat-square)](#quantization-fidelity--architecture-map)
[![License](https://img.shields.io/badge/License-Apache_2.0-087DFF?style=flat-square)](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini)
[![Toolkit](https://img.shields.io/badge/Open_Toolkit-GitHub-090D16?style=flat-square)](https://github.com/IteraCompute/qwen4-35b-a3b-quant)

[Download & Verify](#download--verify) · [Serve with vLLM](#serve-with-vllm) · [VRAM Comparison](#memory--deployment-comparison) · [NVFP4 vs MXFP4](#choosing-between-nvfp4-and-mxfp4) · [中文说明](#中文说明)

</div>

---

## Highlights

- **Brings an 80 GB H100 Voice Agent Model onto a Single 24 GB / 32 GB GPU (`{{TOTAL_GIB}} GiB` vs `{{SOURCE_GIB}} GiB` BF16):** Upstream [`salesforce-sovereign-intelligence/SOV-Omni-1-Mini`](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini) (`31.4B` total parameters, audio-native `UltravoxModel` with Whisper `large-v3-turbo` + Gemma 4 31B, VoiceBench `90.60`, τ-Voice `72.9%`, Big Bench Audio `97.0%`) requires an **80 GB H100 or H200** in BF16. **`IteraCompute/SOV-Omni-1-Mini-NVFP4`** reduces weight memory by **{{VRAM_SAVINGS_PCT}}%** (`{{TOTAL_GIB}} GiB`), enabling single-GPU deployment on **32 GB RTX 5090 / RTX PRO 6000** and **24 GB GPUs** with room for 32K audio-text context.
- **High Microscaling Fidelity (`{{MEAN_SQNR_DB}} dB` Mean SQNR):** All **{{QUANTIZED_MATRICES}}** Gemma 4 31B backbone linear matrices (60 MLP blocks + 60 attention blocks, including `attention_k_eq_v=true` full-attention layers) are quantized to **NVFP4 E2M1 (`group_size=16`)** with **FP8-E4M3 per-block scales** and **vLLM-aligned shared `weight_global_scale`** across co-fused `(gate_proj, up_proj)` and `(q_proj, k_proj[, v_proj])` groups.
- **100% Native BF16 on Speech Perception & Spoken-ID Calibration:**
  - **Complete Whisper `large-v3-turbo` Audio Tower (`audio_tower.*`, 32 encoder layers, `1.20 GiB`):** Byte-for-byte native BF16 so accented speech, spelled-out email addresses, and account IDs suffer zero quantization blur.
  - **Complete 8× Stacking SwiGLU Audio Projector (`multi_modal_projector.*`, `101 MiB`):** Byte-for-byte native BF16 so continuous speech embeddings align identically with the Gemma 4 text space.
  - **Tied 262K Embeddings (`language_model.model.embed_tokens.weight`, `2.625 GiB`), `q_norm`, `k_norm`, `layer_scalar` & RMSNorms:** Byte-for-byte native BF16 (`{{PROTECTED_BF16_GIB}} GiB` total protected tensors), plus companion `router/` reasoning router and `cookbook/` voice agent files preserved intact.
- **100% Open & Verifiable:** Built from pinned commit `{{SOURCE_REVISION}}` of [`salesforce-sovereign-intelligence/SOV-Omni-1-Mini`](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini) (Apache 2.0) with full `SHA256SUMS`, `quantization-run.json`, and open-source scripts at [`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant).

---

## Memory & Deployment Comparison

| Checkpoint | Safetensors Size | VRAM vs BF16 | Mean Linear SQNR | Practical Single-GPU Tier |
| --- | ---: | ---: | ---: | --- |
| [`salesforce-sovereign-intelligence/SOV-Omni-1-Mini`](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini) *(BF16)* | {{SOURCE_GIB}} GiB (`{{SOURCE_GB}} GB`) | Baseline | Reference | 1× 80 GB H100 / H200 |
| **`IteraCompute/SOV-Omni-1-Mini-NVFP4`** *(this repo)* | **{{TOTAL_GIB}} GiB** (`{{TOTAL_GB}} GB`) | **-{{VRAM_SAVINGS_PCT}}%** | **{{MEAN_SQNR_DB}} dB** | **1× 24–32 GB NVIDIA Blackwell (RTX 5090 / PRO 6000)** |
| [`IteraCompute/SOV-Omni-1-Mini-MXFP4`](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-MXFP4) | ~19.3 GiB *(see repo)* | ~-67% | Measured in repo | **1× 24–32 GB (Blackwell / RTX 30–40 & Hopper Marlin / ROCm)** |

*Exact byte breakdown of this checkpoint: quantized NVFP4 linear + scale tensors = `{{QUANT_SHARDS_GIB}} GiB`, native BF16 protected tensors (`audio_tower`, `multi_modal_projector`, `embed_tokens`, norms) = `{{PROTECTED_BF16_GIB}} GiB` across `{{OUTPUT_SHARDS}}` safetensors shard(s).*

---

## Choosing Between NVFP4 and MXFP4

| Priority | Recommended Build | Why |
| --- | --- | --- |
| **Highest backbone weight fidelity + NVIDIA Blackwell (RTX 5090 / RTX PRO 6000 / B200)** | **`IteraCompute/SOV-Omni-1-Mini-NVFP4`** *(this repo)* | Finer `group_size=16` + FP8-E4M3 block scales yield **`{{MEAN_SQNR_DB}} dB`** SQNR (RMSE ≈ `{{RMSE_PCT}}%`) with vLLM `NVFP4A16`. |
| **Broadest cross-GPU support (RTX 3090 / 4090 / A100 / H100 Marlin W4A16 + Blackwell + AMD ROCm) & extra VRAM headroom** | [`IteraCompute/SOV-Omni-1-Mini-MXFP4`](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-MXFP4) | Open OCP MXFP4 (`group_size=32`, E8M0 MSE-searched scales) reduces weights below 20 GiB. |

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

---

## Quantization Fidelity & Architecture Map

| Module Group | Precision | Details |
| --- | --- | --- |
| Gemma 4 31B MLP & Self-Attention (`language_model.model.layers.0..59.*`, 410 matrices) | **NVFP4 (W4A16)** | E2M1 4-bit weights, `group_size=16`, FP8-E4M3 scales, shared `(gate_proj, up_proj)` and `(q_proj, k_proj[, v_proj])` FP32 global scales |
| Whisper `large-v3-turbo` Audio Tower (`audio_tower.*`, 32 encoder layers) | **BF16 (Unchanged)** | Preserves 16 kHz continuous speech encoding, accents & spelled-out identifiers |
| 8× Frame-Stacking SwiGLU Projector (`multi_modal_projector.*`) | **BF16 (Unchanged)** | Preserves 6.25 Hz audio-to-Gemma4 embedding alignment |
| Tied 262K Embeddings (`language_model.model.embed_tokens`), `q_norm`, `k_norm`, `layer_scalar` & Norms | **BF16 (Unchanged)** | Preserves structured tool-call schemas & reasoning tokens |

---

## 中文说明

**`IteraCompute/SOV-Omni-1-Mini-NVFP4`** 是 [IteraCompute](https://iteracompute.com/) 基于 Salesforce 开源端到端语音 Agent 大模型 [`salesforce-sovereign-intelligence/SOV-Omni-1-Mini`](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Omni-1-Mini)（Apache 2.0，commit `{{SOURCE_REVISION_SHORT}}`，`31.4B` 参数，Whisper `large-v3-turbo` 音频编码器 + SwiGLU 投影层 + Gemma 4 31B 主干，VoiceBench `90.60` / τ-Voice `72.9%` / Big Bench Audio `97.0%`）构建的 **`NVFP4` (`compressed-tensors` W4A16) 混合精度量化版本**：

- **把原本需要 80 GB H100/H200 的模型放进 24–32 GB 单卡**：权重体积从 **{{SOURCE_GIB}} GiB** 压缩至 **{{TOTAL_GIB}} GiB**（节省 **{{VRAM_SAVINGS_PCT}}%**），`{{QUANTIZED_MATRICES}}` 个语言主干线性矩阵实测平均重建信噪比达 **`{{MEAN_SQNR_DB}} dB`**，单张 32 GB RTX 5090 或 24 GB 显卡即可流畅部署 32K 上下文语音 Agent。
- **语音前端与词表 100% 原始 BF16 精度保护**：完整保留 **32 层 Whisper `large-v3-turbo` 音频编码器（`audio_tower.*`）**、**8× 帧堆叠 SwiGLU 投影器（`multi_modal_projector.*`）**、**262K 共享词表嵌入** 与归一化层原生 BF16 精度，确保口音识别、拼写邮箱/账号与结构化函数调用稳定不漂移，并完整附带 `router/` 思考路由权重与 `cookbook/` 示例。
- **跨代显卡姊妹版**：如使用 RTX 3090 / 4090 / A100 / H100（Marlin W4A16）或 AMD ROCm，推荐选用 [`IteraCompute/SOV-Omni-1-Mini-MXFP4`](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-MXFP4)。
