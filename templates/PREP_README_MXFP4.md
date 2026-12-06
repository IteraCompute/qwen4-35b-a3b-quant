---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
  - qwen4
  - qwen4_moe
  - mxfp4
  - compressed-tensors
  - auto-round
  - quantized
  - preparation
---

# Qwen4-35B-A3B MXFP4 — Preparation Repository

> **No model weights are available in this repository yet. It is not ready for inference.**

[IteraCompute](https://iteracompute.com/) is producing an MXFP4 mixed-precision (`compressed-tensors`) checkpoint of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (pinned commit `849378c8db0d4537b7c6731738147378729d8920`, Apache 2.0) using Intel AutoRound (`--format llm_compressor`) for broad hardware compatibility across NVIDIA Blackwell, NVIDIA Hopper/Ampere (Marlin W4A16), and AMD MI350X/MI355X (ROCm).

中文：本仓库目前处于量化准备阶段，尚未上传模型权重，暂不可用于推理。我们正在基于官方 [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)（Apache 2.0）制作 `compressed-tensors` 格式的 MXFP4 混合精度量化版本，兼顾 Blackwell 原生 FP4、Hopper/Ampere Marlin W4A16 与 AMD ROCm 生态，待校验与推理评测完成后上传并公开。

## Planned Quantization Recipe

- **Routed Experts (40 MoE layers × 256 experts)**: MXFP4 (`group_size=32`, E2M1 + uint8 E8M0 block scales)
- **20B PLE N-gram Embedding (`128` shards)**: MXFP8 (`group_size=32`)
- **Preserved in BF16**: MTP, `self_attn`, `linear_attn`, `shared_expert`, `mlp.gate`, `shared_expert_gate`, `hyper_connection`, `ple.{conv1d,key_proj,value_proj,norm_}`, `visual`, `embed_tokens`, `lm_head`

## Project Links

- Toolkit & Colab Notebook: [`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant)
- Companion NVFP4 Repository: [`IteraCompute/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-NVFP4)
- IteraCompute Organization: [`huggingface.co/IteraCompute`](https://huggingface.co/IteraCompute)

This is an independent community quantization effort by IteraCompute and is not affiliated with Qwen or Intel.
