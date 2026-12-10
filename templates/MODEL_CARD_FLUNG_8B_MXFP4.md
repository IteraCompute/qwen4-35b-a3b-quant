---
license: cc-by-nc-4.0
base_model: {{SOURCE_MODEL_ID}}
base_model_relation: quantized
library_name: compressed-tensors
pipeline_tag: text-generation
language:
  - en
tags:
  - mxfp4
  - ocp-mxfp4
  - fp4
  - compressed-tensors
  - marlin
  - rocm
  - blackwell
  - flow-matching
  - language-flow
  - flung
  - black-forest-labs
  - iteracompute
---

<div align="center">

# flung-8b — OCP MXFP4 Mixed-Precision

**Non-commercial research 4-bit quantization of Black Forest Labs' parallel-decoding language flow model (`black-forest-labs/flung-8b`).**  
**`-{{VRAM_SAVINGS_PCT}}%` footprint (`{{SOURCE_GIB}} GiB` → `{{TOTAL_GIB}} GiB`) · `{{MEAN_SQNR_DB}} dB` mean SQNR · 100% native precision on Flow Velocity, Time Embeds, Self-Cond & Output Heads**

[![Weights](https://img.shields.io/badge/Weights-{{TOTAL_GIB}}_GiB-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/flung-8b-MXFP4)
[![Savings](https://img.shields.io/badge/Size--{{VRAM_SAVINGS_PCT}}%25_vs_Base-090D16?style=flat-square)](#memory--deployment-comparison)
[![Mean SQNR](https://img.shields.io/badge/Mean_SQNR-{{MEAN_SQNR_DB}}_dB-0055FF?style=flat-square)](#quantization-fidelity--architecture-map)
[![Format](https://img.shields.io/badge/Format-OCP_MXFP4_compressed--tensors-090D16?style=flat-square)](#quantization-fidelity--architecture-map)
[![License](https://img.shields.io/badge/License-CC--BY--NC--4.0_(Non--Commercial)-F59E0B?style=flat-square)](https://huggingface.co/{{SOURCE_MODEL_ID}})
[![Sibling](https://img.shields.io/badge/NVFP4_Twin-flung--8b--NVFP4-6366F1?style=flat-square)](https://huggingface.co/IteraCompute/flung-8b-NVFP4)
[![HF Collection](https://img.shields.io/badge/HF_Collection-27_FP4_Models-F59E0B?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)

[Download & Verify](#download--verify) · [Inspect & Load (`compressed-tensors` + `trust_remote_code`)](#inspect--load-compressed-tensors--trustremotecode) · [VRAM Comparison](#memory--deployment-comparison) · [MXFP4 vs NVFP4](#choosing-between-mxfp4-and-nvfp4) · [Architecture Map](#quantization-fidelity--architecture-map) · [中文说明](#中文说明)

</div>

---

> **License Notice (`CC-BY-NC-4.0`):** Inherited strictly from [`black-forest-labs/flung-8b`](https://huggingface.co/black-forest-labs/flung-8b). Released exclusively for **non-commercial research and evaluation**; not permitted for commercial use.

## Highlights

- **62.7%–64.0% Smaller Language-Flow Checkpoint (`16.82 GiB` → `6.05–6.28 GiB`):** Brings Black Forest Labs' 34-layer parallel-decoding `FlungModel` (drafting 128 tokens at once via variational flow matching) into **8–12 GB research GPUs**.
- **Flow-Trajectory Sensitivity Protection:** Preserves 100% native BF16 on `flow_velocity_head`, `time_embed`, `ref_time_embed`, `self_cond_proj`, `embed_table`, `output_head`, and norms (`2.15 GiB`) so continuous denoising trajectories remain numerically intact.
- **Measured Per-Layer Fidelity (`{{MEAN_SQNR_DB}} dB` SQNR):** Quantizes all **`{{QUANTIZED_MATRICES}}`** target backbone linear matrices (`{{QUANT_SHARDS_GIB}} GiB`) with `compressed-tensors` `mxfp4-pack-quantized` (OCP MXFP4, `group_size=32`, E8M0 `uint8` block scales via 3-candidate MSE search) — recording full per-layer SQNR (`min {{MIN_SQNR_DB}} dB`, ~`{{RMSE_PCT}}%` relative RMSE) in `quantization-run.json`.
- **100% Open & Verifiable:** Built from pinned commit `{{SOURCE_REVISION}}` of [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}}) with structural preflight validation (`scripts/validate_artifact.py`) and complete `SHA256SUMS` at [`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant).

---

## Memory & Deployment Comparison

| Checkpoint | Safetensors Size | Size vs Base | Mean Linear SQNR | Practical Single-GPU Target |
| --- | ---: | ---: | ---: | --- |
| [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}}) *(Base)* | `{{SOURCE_GIB}} GiB` (`{{SOURCE_GB}} GB`) | Baseline | Reference | 1× 24 GB+ GPU |
| [**`IteraCompute/flung-8b-NVFP4`**](https://huggingface.co/IteraCompute/flung-8b-NVFP4) | **`6.28 GiB`** (`6.74 GB`) | **`-62.7%`** | **`20.502 dB`** | 1× 8–12 GB+ NVIDIA Blackwell (Research / Non-Commercial) |
| [**`IteraCompute/flung-8b-MXFP4`**](https://huggingface.co/IteraCompute/flung-8b-MXFP4) *(this repo)* | **`{{TOTAL_GIB}} GiB`** (`{{TOTAL_GB}} GB`) | **`-{{VRAM_SAVINGS_PCT}}%`** | **`{{MEAN_SQNR_DB}} dB`** | 1× 8–12 GB+ (Blackwell · Marlin · ROCm — Non-Commercial) |

*Exact safetensors breakdown of this checkpoint: quantized 4-bit weights + scales = `{{QUANT_SHARDS_GIB}} GiB`, protected native-precision tensors = `{{PROTECTED_BF16_GIB}} GiB` across `{{OUTPUT_SHARDS}}` shard(s) (`{{TOTAL_OUTPUT_TENSORS}}` total tensors).*

---

## Choosing Between MXFP4 and NVFP4

| Priority | Recommended Build | Why |
| --- | --- | --- |
| **Highest 4-bit weight fidelity + NVIDIA Blackwell** | [**`IteraCompute/flung-8b-NVFP4`**](https://huggingface.co/IteraCompute/flung-8b-NVFP4) | Finer `group_size=16` + FP8-E4M3 block scales yield **`20.502 dB`** SQNR (**+1.67 dB** over MXFP4) with shared fused global scales. |
| **Broadest cross-GPU support (RTX 30/40 & Hopper Marlin + Blackwell + AMD ROCm)** | [**`IteraCompute/flung-8b-MXFP4`**](https://huggingface.co/IteraCompute/flung-8b-MXFP4) *(this repo)* | Open OCP MXFP4 (`group_size=32`, E8M0 MSE scales, **`18.831 dB`** SQNR) with compact `6.05 GiB` footprint. |

---

## Download & Verify

```bash
hf download IteraCompute/flung-8b-MXFP4 --local-dir ./flung-8b-MXFP4
cd flung-8b-MXFP4
sha256sum -c SHA256SUMS
```

---

## Inspect & Load (`compressed-tensors` + `trust_remote_code`)

`FlungModel` uses a custom flow-matching architecture (`modeling_flung.py`, see upstream [`black-forest-labs/flung-8b`](https://huggingface.co/black-forest-labs/flung-8b)) rather than standard autoregressive decoding. Load with `compressed-tensors` support enabled in `transformers`:

```python
import torch
from transformers import AutoModel, AutoTokenizer

repo = "IteraCompute/flung-8b-MXFP4"
tokenizer = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
model = AutoModel.from_pretrained(
    repo,
    trust_remote_code=True,
    device_map="auto",
    dtype=torch.bfloat16,
).eval()

messages = [{"role": "user", "content": "A train leaves at 9:40 and arrives at 13:15. How long is the trip in minutes?"}]
out = model.generate_chat(messages, tokenizer)
print(out["text"])
```

> **Runtime Note:** Because `flung-8b` is a custom flow-matching architecture, check that your installed `transformers` + `compressed-tensors` build supports `compressed-tensors` linear decompression (`mxfp4-pack-quantized`) on your target GPU.

---

## Quantization Fidelity & Architecture Map

| Module Group | Precision | Details |
| --- | --- | --- |
| 34-Layer Language-Flow Transformer Blocks (`blocks.0..33`, `204` matrices) | **OCP MXFP4** | E2M1 4-bit weights, `group_size=32`, per-block 3-candidate E8M0 MSE scales (`{{QUANT_SHARDS_GIB}} GiB`, mean SQNR **`{{MEAN_SQNR_DB}} dB`**, min `{{MIN_SQNR_DB}} dB`, RMSE ≈ `{{RMSE_PCT}}%`) |
| Flow & Time Conditioning (`flow_velocity_head`, `time_embed`, `ref_time_embed`, `self_cond_proj`) | **BF16 (Unchanged)** | Preserves continuous variational flow-matching velocity & 32–64 step denoising trajectory stability |
| `embed_table`, `output_head`, Norms | **BF16 (Unchanged)** | Preserves 128-token parallel block readout logits (`2.15 GiB` protected total) |

- **Pinned Upstream Commit:** [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}}) @ `{{SOURCE_REVISION_SHORT}}` (`{{SOURCE_REVISION}}`)
- **Integrity:** `{{OUTPUT_SHARDS}}` shard(s), `{{TOTAL_OUTPUT_TENSORS}}` tensors, verified `SHA256SUMS` & `quantization-run.json`

---

## 中文说明

**`IteraCompute/flung-8b-MXFP4`** 是 [IteraCompute](https://iteracompute.com/) 基于Black Forest Labs 开源并行流匹配语言模型（`FlungModel`，沿用上游 **`CC-BY-NC-4.0`** 非商用研究协议） [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}})（固定 Commit `{{SOURCE_REVISION}}`）构建的 `compressed-tensors` 开放标准 **`OCP MXFP4`**（`group_size=32`，E8M0 三候选 MSE 块缩放） 混合精度量化版本：

- 34 层主体 Transformer 线性层（`204` 个矩阵）平均重建信噪比达 **`{{MEAN_SQNR_DB}} dB`**，流速度头（`flow_velocity_head`）、时间步嵌入（`time_embed`/`ref_time_embed`）、自条件投影层与词表输出头（`2.15 GiB`）**100% 保持原生 BF16**，总权重体积由 `16.82 GiB` 压缩至 **`{{TOTAL_GIB}} GiB`（节省 `{{VRAM_SAVINGS_PCT}}%`）**。请严格遵守上游 `CC-BY-NC-4.0` 非商用许可条款。
- 附带全量 `SHA256SUMS` 校验清单与 `quantization-run.json` 逐层信噪比溯源记录；如在 NVIDIA Blackwell 显卡追求更高重建信噪比（`+1.67 dB`），可选用姊妹版 [`IteraCompute/flung-8b-NVFP4`](https://huggingface.co/IteraCompute/flung-8b-NVFP4)。

---

<div align="center">

Maintained by **[IteraCompute](https://iteracompute.com/)** · [Hugging Face Org](https://huggingface.co/IteraCompute) · [NVFP4 & MXFP4 Collection](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775) · [Open-Source Quantization Toolkit](https://github.com/IteraCompute/qwen4-35b-a3b-quant)  
<sub>Independent community quantization under upstream license (`cc-by-nc-4.0`), unaffiliated with Black Forest Labs, NVIDIA, or AMD. Full provenance in `quantization-run.json`.</sub>

</div>
