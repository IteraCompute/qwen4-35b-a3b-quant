---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
library_name: Model Optimizer
pipeline_tag: image-text-to-text
tags:
  - qwen4
  - qwen4_moe
  - nvfp4
  - modelopt
  - quantized
  - blackwell
  - vllm
  - sglang
---

# IteraCompute Qwen4-35B-A3B NVFP4

> Replace every `<PLACEHOLDER>` with verified measured values before switching this repository to public.

Post-training mixed-precision **NVFP4 + FP8 PLE** checkpoint of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (pinned revision `849378c8db0d4537b7c6731738147378729d8920`) produced by [IteraCompute](https://iteracompute.com/) with [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) and reproducible scripts in [`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant).

中文：**IteraCompute Qwen4-35B-A3B NVFP4 混合精度量化版**，基于官方 `Qwen/Qwen4-35B-A3B` 使用 NVIDIA Model Optimizer 校准生成。30,720 个路由专家层采用 NVFP4 W4A4，20B PLE N-gram 表采用 FP8-E4M3（支持主机内存或 SSD Offload），注意力、视觉编码器、超连接与 MTP 投机解码层完整保留 BF16。

## Checkpoint Summary

| Item | Value |
| --- | --- |
| Source model | `Qwen/Qwen4-35B-A3B` (`849378c8db0d4537b7c6731738147378729d8920`) |
| Quantization method | NVIDIA Model Optimizer (`56e8d564db99ef02b7a8caf672c13e026a59ee4b`) — `local_hessian` + layerwise QDQ |
| Routed experts | NVFP4 W4A4 (`group_size=16`, FP8-E4M3 block scales, static input scale) |
| PLE n-gram table | FP8-E4M3 (`128` shards + scalar FP32 `weight_scale`) |
| Preserved BF16 | `linear_attn`, `self_attn` (+ indexer), `hyper_connection`, `shared_expert`, routers, norms, `embed_tokens`, `lm_head`, `visual`, `mtp` |
| Calibration dataset | `<CALIB_DATASET>` (`<CALIB_SIZE>` samples × `<CALIB_SEQ>` tokens) |
| Total checkpoint size | `<TOTAL_GIB>` GiB (`<SHARD_COUNT>` shards) |
| License | Apache 2.0 (inherited from `Qwen/Qwen4-35B-A3B`) |

## Download and Verify

```bash
hf download IteraCompute/Qwen4-35B-A3B-NVFP4 --local-dir ./Qwen4-35B-A3B-NVFP4
cd Qwen4-35B-A3B-NVFP4
sha256sum -c SHA256SUMS
```

## Serve with vLLM (Blackwell GPU)

```bash
docker run --gpus all --ipc=host -p 8000:8000 \
  -v "$PWD/Qwen4-35B-A3B-NVFP4:/model:ro" \
  -e VLLM_USE_RUST_FRONTEND=1 \
  vllm/vllm-openai:qwen4 /model \
  --served-model-name qwen4-35b-a3b-nvfp4 \
  --quantization modelopt_mixed \
  --trust-remote-code \
  --tensor-parallel-size 1 \
  --enable-prefix-caching \
  --max-model-len <VERIFIED_MAX_LEN> \
  --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
```

For single-GPU 32 GB RTX 5090 deployments with constrained host RAM, add `--engram-config '{"disk_offload":true}'` to offload the ~20 GB FP8 PLE n-gram table to NVMe SSD.

## Evaluation (Measured on `<BLACKWELL_GPU>`)

| Benchmark | Protocol | BF16 / Official FP8 Ref | IteraCompute NVFP4 | Recovery |
| --- | --- | ---: | ---: | ---: |
| GSM8K | `<PROTOCOL>` | `<REF>` | `<NVFP4>` | `<PCT>` |
| LiveCodeBench / AIME | `<PROTOCOL>` | `<REF>` | `<NVFP4>` | `<PCT>` |
| Bilingual / Tool-Call Smoke | `scripts/eval_smoke.py` | `<REF>` | `<NVFP4>` | `<PCT>` |

## Measured Performance

- Hardware: `<BLACKWELL_GPU>`
- Engine: `<ENGINE_VERSION>`
- Peak GPU VRAM: `<VRAM_GIB>` GiB | Host RAM: `<RAM_GIB>` GiB
- Single-stream decode: `<SINGLE_TOKS>` tok/s | Concurrent (`<CONC>`): `<CONC_TOKS>` tok/s

## Provenance & License

Derived from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) under the [Apache 2.0 License](LICENSE). See `quantization-run.json` and [`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant) for full reproducibility metadata. Independent community distribution by IteraCompute, unaffiliated with Qwen or NVIDIA.
