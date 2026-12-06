---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
  - qwen4
  - qwen4_moe
  - nvfp4
  - modelopt
  - quantized
  - blackwell
  - preparation
---

# Qwen4-35B-A3B NVFP4 — Preparation Repository

> **No model weights are available in this repository yet. It is not ready for inference.**

[IteraCompute](https://iteracompute.com/) is producing an independently calibrated NVFP4 mixed-precision checkpoint of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (pinned commit `849378c8db0d4537b7c6731738147378729d8920`, Apache 2.0) using NVIDIA Model Optimizer.

中文：本仓库目前处于量化准备阶段，尚未上传模型权重，暂不可用于推理。我们正在基于官方 [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)（Apache 2.0）使用 NVIDIA Model Optimizer 制作 NVFP4 混合精度量化版本，待结构校验、Blackwell GPU 推理验证及质量评测通过后上传权重并公开发布。

## Planned Quantization Recipe

- **Routed Experts (40 MoE layers × 256 experts = 30,720 linear layers)**: NVFP4 W4A4 (`group_size=16`, FP8-E4M3 block scales, `local_hessian` + layerwise calibration)
- **20B PLE N-gram Embedding (`128` shards)**: FP8-E4M3 with scalar `weight_scale` (compatible with host RAM / SSD offload so GPU weights fit on a single 32 GB RTX 5090)
- **Preserved in BF16**: Gated DeltaNet linear attention, Qwen Sparse Attention + indexer, hyper-connections, shared experts, routers, LayerNorms, token embeddings, `lm_head`, 27-block vision encoder, and MTP/NextN layer

## Project Links

- Toolkit & Colab Notebook: [`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant)
- Companion MXFP4 Repository: [`IteraCompute/Qwen4-35B-A3B-MXFP4`](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-MXFP4)
- IteraCompute Organization: [`huggingface.co/IteraCompute`](https://huggingface.co/IteraCompute)

This is an independent community quantization effort by IteraCompute and is not affiliated with Qwen or NVIDIA.
