---
license: apache-2.0
base_model: Qwen/Qwen4-35B-A3B
base_model_relation: quantized
library_name: transformers
pipeline_tag: image-text-to-text
tags:
  - qwen4
  - qwen4_moe
  - mxfp4
  - compressed-tensors
  - auto-round
  - quantized
  - vllm
---

# IteraCompute Qwen4-35B-A3B MXFP4

> Replace every `<PLACEHOLDER>` with verified measured values before switching this repository to public.

Mixed-precision **MXFP4 + MXFP8 PLE** (`compressed-tensors`) checkpoint of [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (pinned revision `849378c8db0d4537b7c6731738147378729d8920`) produced by [IteraCompute](https://iteracompute.com/) with [Intel AutoRound](https://github.com/intel/auto-round) (`--format llm_compressor`) and reproducible scripts in [`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant).

中文：**IteraCompute Qwen4-35B-A3B MXFP4 混合精度量化版**（`compressed-tensors` 格式），面向更广泛的推理硬件生态：支持 NVIDIA Blackwell 原生 FP4、NVIDIA Hopper/Ampere（通过 vLLM Marlin W4A16 运行）及 AMD MI350X/MI355X（ROCm）。路由专家采用 MXFP4，20B PLE N-gram 表采用 MXFP8，注意力、视觉编码器、超连接与 MTP 投机解码层完整保留 BF16。

## Checkpoint Summary

| Item | Value |
| --- | --- |
| Source model | `Qwen/Qwen4-35B-A3B` (`849378c8db0d4537b7c6731738147378729d8920`) |
| Quantization method | Intel AutoRound (`<AUTOROUND_VERSION>`) — `<MODE>` |
| Routed experts | MXFP4 (`group_size=32`, E2M1 + uint8 E8M0 scales) |
| PLE n-gram table | MXFP8 (`group_size=32`, `128` shards) |
| Preserved BF16 | `mtp`, `self_attn`, `linear_attn`, `shared_expert`, `mlp.gate`, `shared_expert_gate`, `hyper_connection`, `ple.{conv1d,key_proj,value_proj,norm_}`, `visual`, `embed_tokens`, `lm_head` |
| Total checkpoint size | `<TOTAL_GIB>` GiB (`<SHARD_COUNT>` shards) |
| License | Apache 2.0 (inherited from `Qwen/Qwen4-35B-A3B`) |

## Download and Verify

```bash
hf download IteraCompute/Qwen4-35B-A3B-MXFP4 --local-dir ./Qwen4-35B-A3B-MXFP4
cd Qwen4-35B-A3B-MXFP4
sha256sum -c SHA256SUMS
```

## Serve with vLLM

```bash
docker run --gpus all --ipc=host -p 8000:8000 \
  -v "$PWD/Qwen4-35B-A3B-MXFP4:/model:ro" \
  -e VLLM_USE_RUST_FRONTEND=1 \
  vllm/vllm-openai:qwen4 /model \
  --served-model-name qwen4-35b-a3b-mxfp4 \
  --trust-remote-code \
  --tensor-parallel-size 1 \
  --enable-prefix-caching \
  --max-model-len <VERIFIED_MAX_LEN> \
  --kv-cache-dtype fp8 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
```

On non-Blackwell NVIDIA GPUs (Hopper/Ampere), add `--moe-backend marlin` if vLLM does not automatically select Marlin W4A16. To keep the ~20 GB PLE table on NVMe SSD, add `--engram-config '{"disk_offload":true}'`.

## Evaluation (Measured on `<TEST_GPU>`)

| Benchmark | Protocol | BF16 / Official FP8 Ref | IteraCompute MXFP4 | Recovery |
| --- | --- | ---: | ---: | ---: |
| GSM8K | `<PROTOCOL>` | `<REF>` | `<MXFP4>` | `<PCT>` |
| Bilingual / Tool-Call Smoke | `scripts/eval_smoke.py` | `<REF>` | `<MXFP4>` | `<PCT>` |

## Provenance & License

Derived from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) under the [Apache 2.0 License](LICENSE). See `quantization-run.json` and [`IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant) for full reproducibility metadata. Independent community distribution by IteraCompute, unaffiliated with Qwen or Intel.
