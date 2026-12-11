---
license: mit
base_model: baidu/Unlimited-SVG
base_model_relation: quantized
library_name: vllm
pipeline_tag: image-text-to-text
language:
  - en
  - zh
tags:
  - deepseek_vl_v2
  - deepseek_ocr
  - unlimited-svg
  - image-to-svg
  - moe
  - nvfp4
  - compressed-tensors
  - quantized
  - w4a16
  - blackwell
  - rtx-5090
  - rtx-5080
  - vllm
  - multimodal
  - iteracompute
thumbnail: https://huggingface.co/IteraCompute/Unlimited-SVG-NVFP4/resolve/main/assets/iteracompute-cover.png
---

<div align="center">



<!-- ITERACOMPUTE_HERO_START -->
<p align="center">
  <a href="https://iteracompute.com/models/">
    <img src="assets/iteracompute-cover.png" alt="Unlimited-SVG-NVFP4 — IteraCompute" width="100%" />
  </a>
</p>
<!-- ITERACOMPUTE_HERO_END -->

# Unlimited-SVG — NVFP4 Mixed-Precision

**First open `NVFP4` (`compressed-tensors` W4A16) build of [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) by [IteraCompute](https://iteracompute.com/) — {{VRAM_SAVINGS_PCT}}% lower weight memory (`{{SOURCE_GIB}} GiB` down to `{{TOTAL_GIB}} GiB`).**  
**{{MEAN_SQNR_DB_2}} dB MoE SQNR · 100% BF16 DeepEncoder (SAM-ViT-B + CLIP-L + Projector), Self-Attention, Shared Experts & Routers**

[![Weights](https://img.shields.io/badge/Weights-{{TOTAL_GIB}}_GiB-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/Unlimited-SVG-NVFP4)
[![VRAM Savings](https://img.shields.io/badge/VRAM--{{VRAM_SAVINGS_PCT}}%25_vs_BF16-090D16?style=flat-square)](#memory--deployment-comparison)
[![Expert SQNR](https://img.shields.io/badge/MoE_SQNR-{{MEAN_SQNR_DB}}_dB-0055FF?style=flat-square)](#quantization-fidelity--architecture-map)
[![Format](https://img.shields.io/badge/Format-NVFP4_W4A16_compressed--tensors-090D16?style=flat-square)](#quantization-fidelity--architecture-map)
[![License](https://img.shields.io/badge/License-MIT-087DFF?style=flat-square)](https://huggingface.co/baidu/Unlimited-SVG)
[![Toolkit](https://img.shields.io/badge/Open_Toolkit-GitHub-090D16?style=flat-square)](https://github.com/IteraCompute/qwen4-35b-a3b-quant)
[![HF Collection](https://img.shields.io/badge/HF_Collection-37_FP4_Models-F59E0B?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)
[![IteraCompute API](https://img.shields.io/badge/API-iteracompute.com-087DFF?style=flat-square)](https://iteracompute.com/models/)
[![IteraBot Desktop](https://img.shields.io/badge/IteraBot-Desktop_AI_Assistant-10B981?style=flat-square)](https://iteracompute.com/harness/)

[Download & Verify](#download--verify) · [Serve with vLLM](#serve-with-vllm) · [VRAM Comparison](#memory--deployment-comparison) · [NVFP4 vs MXFP4](#choosing-between-nvfp4-and-mxfp4) · [中文说明](#中文说明)

</div>

---

## Highlights

- **Ultra-Compact 4 GB / 6 GB / 8 GB GPU Footprint (`{{TOTAL_GIB}} GiB` vs `{{SOURCE_GIB}} GiB` BF16):** Upstream [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) (`UnlimitedSVGForCausalLM` / `DeepseekOCRForCausalLM`, ~0.5B active parameters per token, 2048×2048 DeepEncoder to 1,024 vision tokens) generates 10,000+ token structured SVGs. **`IteraCompute/Unlimited-SVG-NVFP4`** compresses weights by **{{VRAM_SAVINGS_PCT}}%** (`{{TOTAL_GIB}} GiB`), opening effortless single-GPU deployment with full 32K long-horizon KV cache headroom on **6–12 GB GPUs** and **NVIDIA Blackwell (RTX 5070 / 5080 / 5090)**.
- **High Microscaling Fidelity (`{{MEAN_SQNR_DB}} dB` Mean SQNR):** All **{{QUANTIZED_MATRICES}}** FFN / routed-expert matrices (Layer 0 dense MLP + 11 MoE layers × 64 routed experts × 3 projections) are quantized to **NVFP4 E2M1 (`group_size=16`)** with **FP8-E4M3 per-block scales** and **vLLM-aligned shared `weight_global_scale`** across each `(gate_proj, up_proj)` pair.
- **100% Native BF16 on DeepEncoder, Attention, Shared Experts & Routers:**
  - **Complete DeepEncoder (`model.vision_model.*`, `model.sam_model.*`, `model.projector.*`):** Byte-for-byte native BF16 across CLIP-L-14-224, SAM-ViT-B (1024×1024 spatial stroke/text encoder), and the `MlpProjector` so thin vector strokes, small typography, and exact SVG coordinates experience zero visual quantization blur.
  - **All 12 Self-Attention Blocks (`model.layers.0..11.self_attn.{q,k,v,o}_proj`):** Byte-for-byte native BF16 to preserve long-horizon 10K–30K token `<svg>` path coherence over 1,024 visual tokens.
  - **All 11 Shared Experts (`mlp.shared_experts.*`), MoE Routers (`mlp.gate`), `embed_tokens`, `lm_head`, and Norms:** Byte-for-byte native BF16 (`{{PROTECTED_BF16_GIB}} GiB` total protected tensors).
- **100% Open & Verifiable:** Built from pinned commit `{{SOURCE_REVISION}}` of [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) (MIT License) with full `SHA256SUMS`, `quantization-run.json`, and open-source scripts at [`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant).

---

## Memory & Deployment Comparison

<!-- ITERACOMPUTE_QUANT_CHART_START -->
<p align="center">
  <img src="assets/iteracompute-quant-chart.png" alt="Unlimited-SVG-NVFP4 VRAM Compression & SQNR Telemetry" width="100%" />
</p>
<!-- ITERACOMPUTE_QUANT_CHART_END -->

| Checkpoint | Safetensors Size | VRAM vs BF16 | Mean MoE SQNR | Practical Single-GPU Tier |
| --- | ---: | ---: | ---: | --- |
| [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) *(BF16)* | {{SOURCE_GIB}} GiB (`{{SOURCE_GB}} GB`) | Baseline | Reference | 12–16 GB+ *(with 32K KV cache)* |
| **`IteraCompute/Unlimited-SVG-NVFP4`** *(this repo)* | **{{TOTAL_GIB}} GiB** (`{{TOTAL_GB}} GB`) | **-{{VRAM_SAVINGS_PCT}}%** | **{{MEAN_SQNR_DB}} dB** | **6–8 GB+ NVIDIA Blackwell (RTX 5070 / 5080 / 5090)** |
| [`IteraCompute/Unlimited-SVG-MXFP4`](https://huggingface.co/IteraCompute/Unlimited-SVG-MXFP4) | **2.87 GiB** (`3.08 GB`) | **-53.9%** | **18.981 dB** | **4–8 GB+ (Blackwell / RTX 30–40 & Hopper Marlin / ROCm)** |

*Exact byte breakdown of this checkpoint: quantized NVFP4 FFN/expert + scale tensors = `{{QUANT_SHARDS_GIB}} GiB`, native BF16 protected tensors (`vision_model`, `sam_model`, `projector`, `self_attn`, `shared_experts`, `mlp.gate`, `embed_tokens`, `lm_head`, norms) = `{{PROTECTED_BF16_GIB}} GiB` across `{{OUTPUT_SHARDS}}` safetensors shard(s).*

---

## Choosing Between NVFP4 and MXFP4

| Priority | Recommended Build | Why |
| --- | --- | --- |
| **Highest expert weight fidelity + NVIDIA Blackwell (RTX 5080 / RTX 5090 / RTX PRO 6000 / B200)** | **`IteraCompute/Unlimited-SVG-NVFP4`** *(this repo)* | Finer `group_size=16` + FP8-E4M3 block scales yield **`{{MEAN_SQNR_DB}} dB`** SQNR (RMSE ≈ `{{RMSE_PCT}}%`) with vLLM `NVFP4A16`. |
| **Broadest cross-GPU support (RTX 3090 / 4080 / 4090 / A100 / H100 Marlin W4A16 + Blackwell + AMD ROCm)** | [`IteraCompute/Unlimited-SVG-MXFP4`](https://huggingface.co/IteraCompute/Unlimited-SVG-MXFP4) | Open OCP MXFP4 (`group_size=32`, E8M0 MSE-searched scales) with slightly smaller footprint. |

---

## Download & Verify

```bash
hf download IteraCompute/Unlimited-SVG-NVFP4 --local-dir ./Unlimited-SVG-NVFP4
cd Unlimited-SVG-NVFP4
sha256sum -c SHA256SUMS
```

---

## Serve with vLLM

Follow upstream `baidu/Unlimited-SVG` global 2048×2048 processor settings (`BASE_SIZE = 2048`, `IMAGE_SIZE = 2048`, `CROP_MODE = False` in `vllm/transformers_utils/processors/deepseek_ocr.py`):

```bash
VLLM_USE_V2_MODEL_RUNNER=0 TRITON_ALLOW_NON_CONSTEXPR_GLOBALS=1 \
vllm serve ./Unlimited-SVG-NVFP4 \
  --served-model-name unlimited-svg-nvfp4 \
  --trust-remote-code \
  --no-enable-prefix-caching \
  --mm-processor-cache-gb 0 \
  --limit-mm-per-prompt '{"image":1}' \
  --max-model-len 32768 \
  --max-num-seqs 1 \
  --gpu-memory-utilization 0.85
```

---

## Quantization Fidelity & Architecture Map

| Module Group | Precision | Details |
| --- | --- | --- |
| Routed MoE Experts (`layers.1..11.mlp.experts.0..63.{gate,up,down}_proj`, 2,112 matrices) + Layer 0 Dense MLP (3 matrices) | **NVFP4 (W4A16)** | E2M1 4-bit weights, `group_size=16`, FP8-E4M3 scales, shared `(gate_proj, up_proj)` FP32 global scale |
| Complete DeepEncoder (`model.vision_model.*`, `model.sam_model.*`, `model.projector.*`) | **BF16 (Unchanged)** | Preserves CLIP-L + SAM-ViT-B 2048×2048 stroke, text, and coordinate fidelity |
| All 12 Self-Attention Blocks (`model.layers.0..11.self_attn.{q,k,v,o}_proj`) | **BF16 (Unchanged)** | Preserves 10K–30K token long-horizon SVG geometry consistency |
| 11 Shared Experts (`mlp.shared_experts.*`), Routers (`mlp.gate`), `embed_tokens`, `lm_head`, Norms | **BF16 (Unchanged)** | Preserves top-6-of-64 expert routing and exact XML/SVG path token logits |

---

## 中文说明

**`IteraCompute/Unlimited-SVG-NVFP4`** 是 [IteraCompute](https://iteracompute.com/) 基于百度开源图像转矢量图（Image-to-SVG）多模态 MoE 模型 [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG)（MIT 协议，commit `{{SOURCE_REVISION_SHORT}}`，每 Token 仅激活约 0.5B 参数、支持 2048×2048 原生图像输入并输出上万 Token 高精度可编辑 SVG）构建的 **`NVFP4` (`compressed-tensors` W4A16) 混合精度量化版本**：

- **权重体积从 {{SOURCE_GIB}} GiB 压缩至 {{TOTAL_GIB}} GiB（节省 {{VRAM_SAVINGS_PCT}}%）**：全量 **{{QUANTIZED_MATRICES}}** 个路由专家与 Layer 0 稠密 FFN 矩阵实测平均重建信噪比达 **`{{MEAN_SQNR_DB}} dB`**，单张 6–8 GB 显存显卡即可流畅承载 32K 上下文长序列 SVG 生成。
- **DeepEncoder 视觉编码器 + 注意力 + 共享专家 100% 原始精度保护**：完整保留 **CLIP-L-14 + SAM-ViT-B（`model.sam_model.*`）+ `MlpProjector`** 视觉前端、全部 **12 层自注意力**、**11 层共享专家与路由门控** 以及词表 / `lm_head` 的原生 BF16 精度，确保细小文字、几何线条与路径坐标零量化模糊。
- **跨代显卡姊妹版**：如使用 RTX 3090 / 4080 / 4090 / A100 / H100（Marlin W4A16）或 AMD ROCm，推荐选用 [`IteraCompute/Unlimited-SVG-MXFP4`](https://huggingface.co/IteraCompute/Unlimited-SVG-MXFP4)。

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
