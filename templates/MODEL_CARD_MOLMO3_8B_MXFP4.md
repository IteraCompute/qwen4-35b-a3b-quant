---
license: apache-2.0
base_model: {{SOURCE_MODEL_ID}}
base_model_relation: quantized
library_name: compressed-tensors
pipeline_tag: image-text-to-text
language:
  - en
tags:
  - mxfp4
  - ocp-mxfp4
  - fp4
  - compressed-tensors
  - vllm
  - marlin
  - rocm
  - blackwell
  - molmo3
  - allenai
  - multimodal
  - spatial
  - 3d
  - grounding
  - segmentation
  - iteracompute
---

<div align="center">

# Molmo3-8B — OCP MXFP4 Mixed-Precision

**68.7%–69.3% smaller 4-bit quantization of AllenAI's 2D/3D spatial grounding & segmentation VLM (`allenai/Molmo3-8B`).**  
**`-{{VRAM_SAVINGS_PCT}}%` footprint (`{{SOURCE_GIB}} GiB` → `{{TOTAL_GIB}} GiB`) · `{{MEAN_SQNR_DB}} dB` mean SQNR · 100% native precision on ViT, Connector & 2D/3D Grounding Heads**

[![Weights](https://img.shields.io/badge/Weights-{{TOTAL_GIB}}_GiB-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/Molmo3-8B-MXFP4)
[![Savings](https://img.shields.io/badge/Size--{{VRAM_SAVINGS_PCT}}%25_vs_Base-090D16?style=flat-square)](#memory--deployment-comparison)
[![Mean SQNR](https://img.shields.io/badge/Mean_SQNR-{{MEAN_SQNR_DB}}_dB-0055FF?style=flat-square)](#quantization-fidelity--architecture-map)
[![Format](https://img.shields.io/badge/Format-OCP_MXFP4_compressed--tensors-090D16?style=flat-square)](#quantization-fidelity--architecture-map)
[![License](https://img.shields.io/badge/License-Apache_2.0-087DFF?style=flat-square)](https://huggingface.co/{{SOURCE_MODEL_ID}})
[![Sibling](https://img.shields.io/badge/NVFP4_Twin-Molmo3--8B--NVFP4-6366F1?style=flat-square)](https://huggingface.co/IteraCompute/Molmo3-8B-NVFP4)
[![HF Collection](https://img.shields.io/badge/HF_Collection-27_FP4_Models-F59E0B?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)

[Download & Verify](#download--verify) · [Usage (Transformers & Ai2 `molmo3-vllm`)](#usage-transformers--ai2-molmo3-vllm) · [VRAM Comparison](#memory--deployment-comparison) · [MXFP4 vs NVFP4](#choosing-between-mxfp4-and-nvfp4) · [Architecture Map](#quantization-fidelity--architecture-map) · [中文说明](#中文说明)

</div>

---

## Highlights

- **Massive Footprint Reduction (`32.39 GiB` → `9.95–10.16 GiB`, `-68.7%` / `-69.3%`):** Compresses AllenAI's spatial & 3D grounding VLM into a single **16 GB GPU** while preserving 100% of vision and geometric grounding precision.
- **Zero Grounding Coordinate Drift:** Keeps all **`6.52 GiB`** of `model.vit.*` (403 Vision Transformer tensors), `model.connector.*`, subpatch/mask/location 2D & 3D grounding heads, `wte`, `lm_head`, and norms untouched in native precision.
- **Measured Per-Layer Fidelity (`{{MEAN_SQNR_DB}} dB` SQNR):** Quantizes all **`{{QUANTIZED_MATRICES}}`** target backbone linear matrices (`{{QUANT_SHARDS_GIB}} GiB`) with `compressed-tensors` `mxfp4-pack-quantized` (OCP MXFP4, `group_size=32`, E8M0 `uint8` block scales via 3-candidate MSE search) — recording full per-layer SQNR (`min {{MIN_SQNR_DB}} dB`, ~`{{RMSE_PCT}}%` relative RMSE) in `quantization-run.json`.
- **100% Open & Verifiable:** Built from pinned commit `{{SOURCE_REVISION}}` of [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}}) with structural preflight validation (`scripts/validate_artifact.py`) and complete `SHA256SUMS` at [`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant).

---

## Memory & Deployment Comparison

| Checkpoint | Safetensors Size | Size vs Base | Mean Linear SQNR | Practical Single-GPU Target |
| --- | ---: | ---: | ---: | --- |
| [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}}) *(Base)* | `{{SOURCE_GIB}} GiB` (`{{SOURCE_GB}} GB`) | Baseline | Reference | 1× 48 GB+ GPU *(32.39 GiB source checkpoint)* |
| [**`IteraCompute/Molmo3-8B-NVFP4`**](https://huggingface.co/IteraCompute/Molmo3-8B-NVFP4) | **`10.16 GiB`** (`10.90 GB`) | **`-68.7%`** | **`20.466 dB`** | 1× 16 GB+ NVIDIA Blackwell (RTX 5080 / 5090 / B200) |
| [**`IteraCompute/Molmo3-8B-MXFP4`**](https://huggingface.co/IteraCompute/Molmo3-8B-MXFP4) *(this repo)* | **`{{TOTAL_GIB}} GiB`** (`{{TOTAL_GB}} GB`) | **`-{{VRAM_SAVINGS_PCT}}%`** | **`{{MEAN_SQNR_DB}} dB`** | 1× 12–16 GB+ (Blackwell · RTX 30/40 & Hopper Marlin · ROCm) |

*Exact safetensors breakdown of this checkpoint: quantized 4-bit weights + scales = `{{QUANT_SHARDS_GIB}} GiB`, protected native-precision tensors = `{{PROTECTED_BF16_GIB}} GiB` across `{{OUTPUT_SHARDS}}` shard(s) (`{{TOTAL_OUTPUT_TENSORS}}` total tensors).*

---

## Choosing Between MXFP4 and NVFP4

| Priority | Recommended Build | Why |
| --- | --- | --- |
| **Highest 4-bit weight fidelity + NVIDIA Blackwell** | [**`IteraCompute/Molmo3-8B-NVFP4`**](https://huggingface.co/IteraCompute/Molmo3-8B-NVFP4) | Finer `group_size=16` + FP8-E4M3 block scales yield **`20.466 dB`** SQNR (**+1.55 dB** over MXFP4) with shared fused global scales. |
| **Broadest cross-GPU support (RTX 30/40 & Hopper Marlin + Blackwell + AMD ROCm)** | [**`IteraCompute/Molmo3-8B-MXFP4`**](https://huggingface.co/IteraCompute/Molmo3-8B-MXFP4) *(this repo)* | Open OCP MXFP4 (`group_size=32`, E8M0 MSE scales, **`18.920 dB`** SQNR) with compact `9.95 GiB` footprint. |

---

## Download & Verify

```bash
hf download IteraCompute/Molmo3-8B-MXFP4 --local-dir ./Molmo3-8B-MXFP4
cd Molmo3-8B-MXFP4
sha256sum -c SHA256SUMS
```

---

## Usage (Transformers & Ai2 `molmo3-vllm`)

`Molmo3-8B` ships custom modeling/processor code (`modeling_molmo3.py`, `processing_molmo3.py`) and dedicated upstream vLLM support at [`allenai/molmo3-vllm`](https://github.com/allenai/molmo3-vllm). Load with `compressed-tensors` support enabled:

```python
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

model_id = "IteraCompute/Molmo3-8B-MXFP4"
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForImageTextToText.from_pretrained(
    model_id,
    trust_remote_code=True,
    device_map="auto",
    dtype=torch.bfloat16,
).eval()
```

For production serving, install [`allenai/molmo3-vllm`](https://github.com/allenai/molmo3-vllm) with `compressed-tensors` (`mxfp4-pack-quantized`) and launch with `--trust-remote-code --quantization compressed-tensors`.

---

## Quantization Fidelity & Architecture Map

| Module Group | Precision | Details |
| --- | --- | --- |
| LLM Backbone Transformer Blocks (`model.transformer.blocks.*`, `144` matrices) | **OCP MXFP4** | E2M1 4-bit weights, `group_size=32`, per-block 3-candidate E8M0 MSE scales (`{{QUANT_SHARDS_GIB}} GiB`, mean SQNR **`{{MEAN_SQNR_DB}} dB`**, min `{{MIN_SQNR_DB}} dB`, RMSE ≈ `{{RMSE_PCT}}%`) |
| Vision Transformer (`model.vit.*`, 403 tensors) & Connector (`model.connector.*`) | **Native Precision (Unchanged)** | Preserves SigLIP2 geometric, depth, surface-normal & multi-image perception |
| 2D/3D Grounding, Segmentation & Subpatch Heads | **Native Precision (Unchanged)** | Preserves exact pointing, 3D bounding box & segmentation mask coordinate outputs |
| Embeddings (`wte`), `lm_head` & Norms | **Native Precision (Unchanged)** | Preserves XML grounding marker (`<points>`, `<seg>`, `<box3d>`) token logits (`6.52 GiB` protected total) |

- **Pinned Upstream Commit:** [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}}) @ `{{SOURCE_REVISION_SHORT}}` (`{{SOURCE_REVISION}}`)
- **Integrity:** `{{OUTPUT_SHARDS}}` shard(s), `{{TOTAL_OUTPUT_TENSORS}}` tensors, verified `SHA256SUMS` & `quantization-run.json`

---

## 中文说明

**`IteraCompute/Molmo3-8B-MXFP4`** 是 [IteraCompute](https://iteracompute.com/) 基于AllenAI（Ai2）开源 2D/3D 空间理解、精准定位与分割多模态大模型 [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}})（固定 Commit `{{SOURCE_REVISION}}`）构建的 `compressed-tensors` 开放标准 **`OCP MXFP4`**（`group_size=32`，E8M0 三候选 MSE 块缩放） 混合精度量化版本：

- 语言主干 `144` 个矩阵平均重建信噪比达 **`{{MEAN_SQNR_DB}} dB`**，完整视觉编码器（`model.vit.*`，403 个张量）、连接器（`model.connector.*`）及全部 2D/3D 空间定位/分割 Mask 头部（`6.52 GiB`）**100% 保持原生精度**，总权重体积由 `32.39 GiB` 大幅压缩至 **`{{TOTAL_GIB}} GiB`（节省 `{{VRAM_SAVINGS_PCT}}%`）**，单张 16 GB 显卡即可部署。
- 附带全量 `SHA256SUMS` 校验清单与 `quantization-run.json` 逐层信噪比溯源记录；如在 NVIDIA Blackwell 显卡追求更高重建信噪比（`+1.55 dB`），可选用姊妹版 [`IteraCompute/Molmo3-8B-NVFP4`](https://huggingface.co/IteraCompute/Molmo3-8B-NVFP4)。

---

<div align="center">

Maintained by **[IteraCompute](https://iteracompute.com/)** · [Hugging Face Org](https://huggingface.co/IteraCompute) · [NVFP4 & MXFP4 Collection](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775) · [Open-Source Quantization Toolkit](https://github.com/IteraCompute/qwen4-35b-a3b-quant)  
<sub>Independent community quantization under upstream license (`apache-2.0`), unaffiliated with AllenAI (Ai2), NVIDIA, or AMD. Full provenance in `quantization-run.json`.</sub>

</div>
