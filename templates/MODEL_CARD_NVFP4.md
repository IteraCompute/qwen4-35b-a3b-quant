---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
library_name: vllm
pipeline_tag: image-text-to-text
tags:
  - qwen4
  - qwen4_moe
  - nvfp4
  - compressed-tensors
  - quantized
  - w4a16
  - blackwell
  - vllm
---

# IteraCompute Qwen4-35B-A3B NVFP4

Post-training mixed-precision **NVFP4 (`compressed-tensors`, W4A16) + FP8 PLE** checkpoint of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (pinned commit `849378c8db0d4537b7c6731738147378729d8920`, Apache 2.0), produced by [IteraCompute](https://iteracompute.com/) using our open-source toolkit [`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant).

中文：**IteraCompute Qwen4-35B-A3B NVFP4 混合精度量化版**（`compressed-tensors` `nvfp4-pack-quantized` W4A16 格式 + 官方同尺度 FP8-E4M3 20B PLE 表）。40 层共 30,720 个路由专家矩阵均采用 NVFP4 量化（每个专家的 `gate_proj` 与 `up_proj` 共享全局缩放因子以适配 vLLM 融合 MoE 内核），注意力、视觉编码器、超连接、共享专家与 MTP 投机解码层完整保留 BF16。

> **Validation Status:** Structural safetensors/index preflight (`scripts/validate_artifact.py`), `SHA256SUMS` verification, and weight-reconstruction SQNR (`20.479 dB` across all 30,720 routed expert matrices) have **passed**. Live GPU inference throughput and end-to-end benchmark evaluation on Blackwell / vLLM are pending before public release.

## Checkpoint Summary

| Item | Verified Value |
| --- | --- |
| Source model | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`849378c8db0d4537b7c6731738147378729d8920`) |
| Quantization format | `compressed-tensors` — `nvfp4-pack-quantized` (W4A16, `group_size=16`, FP8-E4M3 block scales, FP32 global scale shared across fused `gate_proj`/`up_proj`) |
| Quantized routed experts | 40 MoE layers × 256 experts × 3 projections = **30,720 matrices** |
| Mean expert weight SQNR | **20.479 dB** |
| 20B PLE n-gram table | 128 shards quantized to **FP8-E4M3** (`weight_scale = 0.005126953125`, `text_config.ple_embedding_dtype = "float8_e4m3fn"`) |
| Preserved in BF16 | `linear_attn` (30 Gated DeltaNet layers), `self_attn` (10 QSA layers + indexer), `hyper_connection`, `shared_expert`, routers/gates, norms, `embed_tokens`, `lm_head`, 27-block `visual` encoder, 31 `mtp` tensors |
| Total checkpoint size | **43.69 GiB (46.91 GB)** across 47 safetensors shards (`40` expert shards + `5` FP8 PLE shards + `2` BF16 shards); ~23.6 GiB GPU weights + ~20.0 GiB host/SSD-offloadable PLE |
| License | Apache 2.0 (inherited from `Qwen/Qwen4-35B-A3B`) |

## Download and Verify

```bash
hf download IteraCompute/Qwen4-35B-A3B-NVFP4 --local-dir ./Qwen4-35B-A3B-NVFP4
cd Qwen4-35B-A3B-NVFP4
sha256sum -c SHA256SUMS
```

## Serve with vLLM

```bash
docker run --gpus all --ipc=host -p 8000:8000 \
  -v "$PWD/Qwen4-35B-A3B-NVFP4:/model:ro" \
  -e VLLM_USE_RUST_FRONTEND=1 \
  vllm/vllm-openai:qwen4 /model \
  --served-model-name qwen4-35b-a3b-nvfp4 \
  --trust-remote-code \
  --tensor-parallel-size 1 \
  --enable-prefix-caching \
  --max-model-len 32768 \
  --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
```

For single-GPU 32 GB RTX 5090 deployments with constrained host RAM, add `--engram-config '{"disk_offload":true}'` to keep the ~20 GiB FP8 PLE n-gram table on NVMe SSD. On Hopper/Ampere GPUs without native FP4 Tensor Cores, vLLM can fall back to Marlin W4A16 (`--moe-backend marlin`).

## Provenance & Reproducibility

- Full run metadata and package versions are recorded in [`quantization-run.json`](quantization-run.json).
- Reproducible quantization and validation scripts: [`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant) (`scripts/quantize_nvfp4_ct.py`, `scripts/validate_artifact.py`).
- Companion MXFP4 build: [`IteraCompute/Qwen4-35B-A3B-MXFP4`](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-MXFP4).

Independent community quantization by [IteraCompute](https://iteracompute.com/), unaffiliated with Qwen or NVIDIA. Licensed under [Apache 2.0](LICENSE).
