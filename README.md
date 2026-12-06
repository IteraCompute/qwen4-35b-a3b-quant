# Qwen4-35B-A3B Quantization Toolkit (NVFP4 & MXFP4)

Reproducible quantization recipes, single-GPU Google Colab H100 notebooks, streaming FP8 PLE post-processing, and structural validation tooling by [IteraCompute](https://iteracompute.com/) for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache 2.0).

中文：本项目是 [IteraCompute](https://iteracompute.com/) 用于量化 [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) 的开源工具链，提供 **NVFP4** 与 **MXFP4** 两个混合精度版本的完整配方、Google Colab H100 一键执行 Notebook、PLE 20B 查表层流式 FP8 量化脚本、产物结构预检与推理冒烟评测脚本。

## Target Hugging Face Repositories

| Format | Target HF Repo | Toolchain & Verified Output | Mean Weight SQNR | Status |
| --- | --- | --- | ---: | --- |
| **NVFP4** | [`IteraCompute/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-NVFP4) | `compressed-tensors` `nvfp4-pack-quantized` (W4A16, shared `gate/up` global scale) + FP8 PLE (`46.91 GB`, 72 files, `SHA256SUMS`) | **20.479 dB** | Uploaded (Private, structural preflight passed; awaiting GPU eval) |
| **MXFP4** | [`IteraCompute/Qwen4-35B-A3B-MXFP4`](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-MXFP4) | `compressed-tensors` `mxfp4-pack-quantized` (W4A16, E8M0 MSE scale search) + FP8 PLE (`45.90 GB`, 72 files, `SHA256SUMS`) | **18.897 dB** | Uploaded (Private, structural preflight passed; awaiting GPU eval) |

> Both Hugging Face repositories currently remain **private** after passing structural preflight (`scripts/validate_artifact.py`) until live GPU inference & benchmark verification completes per [`docs/RELEASE.md`](docs/RELEASE.md).

## Why Qwen4-35B-A3B Needs Custom Recipes

Although named `35B-A3B`, `Qwen/Qwen4-35B-A3B` ships **56.8B total parameters (113.6 GB BF16 across 33 shards)**:
- **35B MoE backbone** (~3B active per token, 40 layers × 256 routed experts = 30,720 expert linear layers)
- **20B PLE (Per-Layer N-gram Embedding)** across 128 shards at layer 1 (`~41 GB` in BF16 → `~20 GB` in FP8/MXFP8; offloaded to host RAM or NVMe SSD during serving)
- **2B MTP / NextN speculative decoding layer** + **27-block Vision Encoder** + **30 Gated DeltaNet linear-attention layers** + **10 QSA sparse-attention layers**

Both recipes strictly protect attention, hyper-connections, shared experts, routers, embeddings, `lm_head`, vision encoder, and MTP in native BF16 while compressing routed experts to 4-bit floating point and PLE shards to 8-bit floating point — reducing GPU-resident weights to **~23–26 GiB** so a single 32 GB RTX 5090 can serve Qwen4-35B-A3B.

## Repository Layout

```text
recipes/
  nvfp4_experts_local_hessian.yaml      # Primary ModelOpt NVFP4 W4A4 local_hessian recipe
  nvfp4_experts_layerwise_export.yaml   # Resumable per-layer export backup recipe for Colab
scripts/
  common.py                             # Pinned source SHA, ModelOpt commit, Qwen4 companion file lists
  quantize_nvfp4.py                     # ModelOpt NVFP4 W4A4 PTQ + FP8 PLE runner (CUDA GPU)
  quantize_nvfp4_ct.py                  # Streaming TPU/CPU NVFP4 (compressed-tensors W4A16) + FP8 PLE runner
  quantize_mxfp4_ct.py                  # Streaming TPU/CPU MXFP4 (compressed-tensors W4A16, E8M0 MSE) + FP8 PLE runner
  quantize_ple_fp8.py                   # Streaming low-RAM FP8-E4M3 quantizer for 128-shard PLE table
  quantize_mxfp4.py                     # AutoRound MXFP4 + MXFP8 PLE compressed-tensors runner (GPU)
  validate_artifact.py                  # Multi-format safetensors/config/Qwen4-tokenizer validator + SHA256SUMS
  eval_smoke.py                         # Bilingual math, coding & tool-call OpenAI API smoke evaluator
notebooks/
  01_colab_qwen4_35b_a3b_nvfp4.ipynb    # Google Colab H100 (High-RAM) notebook for ModelOpt NVFP4 W4A4
  02_colab_qwen4_35b_a3b_mxfp4.ipynb    # Google Colab H100/A100 notebook for AutoRound MXFP4
  03_colab_qwen4_35b_a3b_tpu_both.ipynb # Google Colab v6e-1/v5e-1 TPU notebook for BOTH NVFP4 & MXFP4 (no CUDA)
templates/
  PREP_README_{NVFP4,MXFP4}.md          # Honest preparation-stage HF cards
  MODEL_CARD_{NVFP4,MXFP4}.md           # Post-validation release card templates
docs/
  RELEASE.md                            # End-to-end Colab runbook & release gates
tests/
  test_toolkit.py                       # Offline unit tests (dry-run, PLE FP8 roundtrip, validators, notebooks)
```

## Quick Start (Google Colab H100)

1. Open [`notebooks/02_colab_qwen4_35b_a3b_mxfp4.ipynb`](notebooks/02_colab_qwen4_35b_a3b_mxfp4.ipynb) or [`notebooks/01_colab_qwen4_35b_a3b_nvfp4.ipynb`](notebooks/01_colab_qwen4_35b_a3b_nvfp4.ipynb) in Google Colab using your **H100 (High-RAM)** runtime.
2. Add your Hugging Face write token as a Colab Secret named `HF_TOKEN`.
3. Follow the cells in order: download pinned BF16 source once → run quantization → run `scripts/validate_artifact.py` → upload to private `IteraCompute` HF repo → complete GPU evaluation per [`docs/RELEASE.md`](docs/RELEASE.md).

## Local Verification (No GPU Required)

```bash
pip install pytest pyyaml
pytest -q
```

## License

Toolkit code is released under [Apache 2.0](LICENSE). Upstream model weights and tokenizer files belong to Alibaba Qwen under Apache 2.0. This is an independent community project by IteraCompute, unaffiliated with Qwen, NVIDIA, or Intel.
