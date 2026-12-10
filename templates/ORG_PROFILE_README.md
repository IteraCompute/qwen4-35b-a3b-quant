---
title: README
emoji: ⚡
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
---

# IteraCompute

**OpenAI-compatible inference, open-source adaptive post-training (`IteraCoder`), & microscaling (`NVFP4` / `OCP MXFP4`) model quantizations.**  
Explore our [Model API Catalog](https://iteracompute.com/models/) · [Auto Routing](https://iteracompute.com/auto/) · [IteraCoder-4B-Adaptive Collection](https://huggingface.co/collections/IteraCompute/iteracoder-4b-adaptive-release-family-6b18fca94c0b2c3f98c28deb) · [NVFP4 & MXFP4 Collection](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775) · [GitHub Organization](https://github.com/IteraCompute)

IteraCompute Artificial Intelligence Technology (Chongqing) Co., Ltd. provides reliable, usage-based inference for open-weight models through OpenAI-compatible APIs alongside reproducible open-source post-training (`LoRA SFT + ORPO`) and structurally verified `compressed-tensors` `NVFP4` and `MXFP4` checkpoints for NVIDIA Blackwell, Hopper/Ampere Marlin, and AMD ROCm deployments.

---

## Flagship Open-Source Fine-Tune Family — `IteraCoder-Adaptive (0.8B / 2B / 4B)`

Our first-party adaptive-reasoning SWE, coding, and structured tool-use release family built on [`Qwen/Qwen3.5`](https://huggingface.co/Qwen) (`Apache-2.0`). Trained via two-stage `LoRA SFT + Monolithic ORPO` (`96.2%–98.8%` preference accuracy) and merged directly over raw `safetensors` shards to preserve **100% of all `model.visual.*` Vision Encoder tensors and 15 `mtp.*` speculative decoding tensors bit-for-bit**. On our frozen 36-task deterministic benchmark (`eval_comparison.json`), flagship **`IteraCoder-4B-Adaptive`** lifts overall Pass@1 from **41.7% to 52.8% (+11.1 pp)** (`fast`-tier **57.1% to 85.7%**, `-32.7%` fast `<think>` tokens, `100.0%` tool-use), and sub-1 GiB edge **`IteraCoder-0.8B-Adaptive`** lifts Pass@1 from **30.6% to 33.3% (+2.8 pp)** (`Python/SWE +16.7 pp`, `-32.8%` fast `<think>` tokens, `1.18×` faster).

| Release Artifact | Type | Footprint / Volume | Highlights |
| --- | --- | ---: | --- |
| [**`IteraCompute/IteraCoder-4B-Adaptive`**](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive) | `BF16` *(Flagship)* | **8.68 GiB** (`738` tensors) | `+11.1 pp` Pass@1, `-32.7%` fast `<think>`, `100%` tool-use, Vision + MTP intact |
| [**`IteraCompute/IteraCoder-4B-Adaptive-NVFP4`**](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive-NVFP4) / [**`MXFP4`**](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive-MXFP4) | `NVFP4 / MXFP4` | **3.91 / 3.80 GiB** *(-55–56%)* | **20.456 / 18.974 dB** SQNR · 8 GB+ Blackwell / Marlin / ROCm |
| [**`IteraCompute/IteraCoder-0.8B-Adaptive`**](https://huggingface.co/IteraCompute/IteraCoder-0.8B-Adaptive) | `BF16` *(Edge)* | **1.63 GiB** (`488` tensors) | `+2.8 pp` Pass@1 (`Python/SWE +16.7 pp`), `-32.8%` fast `<think>`, `1.18×` faster |
| [**`IteraCompute/IteraCoder-0.8B-Adaptive-NVFP4`**](https://huggingface.co/IteraCompute/IteraCoder-0.8B-Adaptive-NVFP4) / [**`MXFP4`**](https://huggingface.co/IteraCompute/IteraCoder-0.8B-Adaptive-MXFP4) | `NVFP4 / MXFP4` | **0.96 / 0.95 GiB** *(-41–42%)* | **20.476 / 18.917 dB** SQNR · Sub-1 GiB edge multimodal + MTP agent |
| [**`IteraCompute/IteraCoder-2B-Adaptive`**](https://huggingface.co/IteraCompute/IteraCoder-2B-Adaptive) (+ [**`NVFP4`**](https://huggingface.co/IteraCompute/IteraCoder-2B-Adaptive-NVFP4) / [**`MXFP4`**](https://huggingface.co/IteraCompute/IteraCoder-2B-Adaptive-MXFP4)) | `BF16 / FP4` *(Exp. v1)* | **4.24 / 2.40 / 2.36 GiB** | **20.490 / 18.875 dB** SQNR · `</think>` closure `+5.6 pp`, `91.7%` tool-use |
| [**`IteraCompute/IteraCoder-Adaptive-Agent-SFT-ORPO`**](https://huggingface.co/datasets/IteraCompute/IteraCoder-Adaptive-Agent-SFT-ORPO) | `Dataset` | **1,199 SFT · 505 ORPO** | Apache-2.0 adaptive `fast` / `deep` agent, SWE & tool-use trajectories |

- **Collection:** [IteraCoder Adaptive Release Family (0.8B / 2B / 4B)](https://huggingface.co/collections/IteraCompute/iteracoder-4b-adaptive-release-family-6b18fca94c0b2c3f98c28deb) · **Open-Source Training & Eval Pipeline:** [`github.com/IteraCompute/iteracoder-4b-adaptive`](https://github.com/IteraCompute/iteracoder-4b-adaptive)

---

## Open-Source NVFP4 & MXFP4 Checkpoints

All checkpoints preserve **100% native BF16** on sensitive modules (attention/recurrent state gates, vision encoders, embeddings, `lm_head`, and MTP speculative decoding heads), publish measured per-layer weight reconstruction **SQNR (dB)** in `quantization-run.json`, and ship full **`SHA256SUMS`** manifests.

| Checkpoint | Upstream Base | Format & Precision | GPU Weight Footprint | Mean SQNR | Single-GPU Target |
| --- | --- | --- | ---: | ---: | --- |
| [**`IteraCompute/Nanbeige4.3-3B-NVFP4`**](https://huggingface.co/IteraCompute/Nanbeige4.3-3B-NVFP4) | [`Nanbeige/Nanbeige4.3-3B`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) | `NVFP4` (`group_size=16`, fused scales) + BF16 Embed/Head | **3.55 GiB** *(-54.3% vs BF16)* | **20.446 dB** | 1× 6–8 GB+ NVIDIA Blackwell |
| [**`IteraCompute/Nanbeige4.3-3B-MXFP4`**](https://huggingface.co/IteraCompute/Nanbeige4.3-3B-MXFP4) | [`Nanbeige/Nanbeige4.3-3B`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) | `OCP MXFP4` (`group_size=32`, E8M0 MSE) + BF16 Embed | **3.46 GiB** *(-55.5% vs BF16)* | **18.986 dB** | 1× 4–8 GB+ (Blackwell / Marlin / ROCm) |
| [**`IteraCompute/flung-8b-NVFP4`**](https://huggingface.co/IteraCompute/flung-8b-NVFP4) | [`black-forest-labs/flung-8b`](https://huggingface.co/black-forest-labs/flung-8b) | `NVFP4` (`group_size=16`) + BF16 Flow/Time/Head *(CC-BY-NC)* | **6.28 GiB** *(-62.7% vs BF16)* | **20.502 dB** | 1× 8–12 GB+ NVIDIA Blackwell |
| [**`IteraCompute/flung-8b-MXFP4`**](https://huggingface.co/IteraCompute/flung-8b-MXFP4) | [`black-forest-labs/flung-8b`](https://huggingface.co/black-forest-labs/flung-8b) | `OCP MXFP4` (`group_size=32`, E8M0 MSE) + BF16 Flow/Head | **6.05 GiB** *(-64.0% vs BF16)* | **18.831 dB** | 1× 8–12 GB+ (Blackwell / Marlin / ROCm) |
| [**`IteraCompute/Molmo3-8B-NVFP4`**](https://huggingface.co/IteraCompute/Molmo3-8B-NVFP4) | [`allenai/Molmo3-8B`](https://huggingface.co/allenai/Molmo3-8B) | `NVFP4` (`group_size=16`) + Native ViT, Connector & Grounding | **10.16 GiB** *(-68.7%)* | **20.466 dB** | 1× 16 GB+ NVIDIA Blackwell |
| [**`IteraCompute/Molmo3-8B-MXFP4`**](https://huggingface.co/IteraCompute/Molmo3-8B-MXFP4) | [`allenai/Molmo3-8B`](https://huggingface.co/allenai/Molmo3-8B) | `OCP MXFP4` (`group_size=32`, E8M0 MSE) + Native ViT/Connector | **9.95 GiB** *(-69.3%)* | **18.920 dB** | 1× 12–16 GB+ (Blackwell / Marlin / ROCm) |
| [**`IteraCompute/PaddleOCR-VL-1.8-NVFP4`**](https://huggingface.co/IteraCompute/PaddleOCR-VL-1.8-NVFP4) | [`PaddlePaddle/PaddleOCR-VL-1.8`](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) | `NVFP4` (`group_size=16`) + BF16 Vision & `mlp_AR` | **1.44 GiB** *(-19.1% vs BF16)* | **20.472 dB** | 1× 4–6 GB+ Edge / High-Throughput OCR |
| [**`IteraCompute/PaddleOCR-VL-1.8-MXFP4`**](https://huggingface.co/IteraCompute/PaddleOCR-VL-1.8-MXFP4) | [`PaddlePaddle/PaddleOCR-VL-1.8`](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8) | `OCP MXFP4` (`group_size=32`, E8M0 MSE) + BF16 Vision | **1.44 GiB** *(-19.5% vs BF16)* | **18.927 dB** | 1× 4–6 GB+ (Blackwell / Marlin / ROCm) |
| [**`IteraCompute/prelude-base-NVFP4`**](https://huggingface.co/IteraCompute/prelude-base-NVFP4) | [`openeurollm/prelude-base`](https://huggingface.co/openeurollm/prelude-base) | `NVFP4` (`group_size=16`, Qwen3) + BF16 Embed/Head | **7.64 GiB** *(-54.9% vs BF16)* | **20.448 dB** | 1× 12 GB+ NVIDIA Blackwell |
| [**`IteraCompute/prelude-base-MXFP4`**](https://huggingface.co/IteraCompute/prelude-base-MXFP4) | [`openeurollm/prelude-base`](https://huggingface.co/openeurollm/prelude-base) | `OCP MXFP4` (`group_size=32`, E8M0 MSE) + BF16 Embed | **7.44 GiB** *(-56.1% vs BF16)* | **19.007 dB** | 1× 10–12 GB+ (Blackwell / Marlin / ROCm) |
| [**`IteraCompute/IteraCoder-4B-Adaptive-NVFP4`**](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive-NVFP4) | [`IteraCompute/IteraCoder-4B-Adaptive`](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive) | `NVFP4` (`group_size=16`, fused scales) + BF16 Vision & MTP | **3.91 GiB** *(-55.0% vs BF16)* | **20.456 dB** | 1× 8 GB+ NVIDIA Blackwell |
| [**`IteraCompute/IteraCoder-4B-Adaptive-MXFP4`**](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive-MXFP4) | [`IteraCompute/IteraCoder-4B-Adaptive`](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive) | `OCP MXFP4` (`group_size=32`, E8M0 MSE) + BF16 Vision & MTP | **3.80 GiB** *(-56.2% vs BF16)* | **18.974 dB** | 1× 8 GB+ (Blackwell / Marlin / ROCm) |
| [**`IteraCompute/IteraCoder-2B-Adaptive-NVFP4`**](https://huggingface.co/IteraCompute/IteraCoder-2B-Adaptive-NVFP4) / [**`MXFP4`**](https://huggingface.co/IteraCompute/IteraCoder-2B-Adaptive-MXFP4) | [`IteraCompute/IteraCoder-2B-Adaptive`](https://huggingface.co/IteraCompute/IteraCoder-2B-Adaptive) | `NVFP4` / `OCP MXFP4` + BF16 Vision & MTP | **2.40 / 2.36 GiB** *(-43–44%)* | **20.490 / 18.875 dB** | 1× 4–6 GB+ Laptop / Edge GPU |
| [**`IteraCompute/IteraCoder-0.8B-Adaptive-NVFP4`**](https://huggingface.co/IteraCompute/IteraCoder-0.8B-Adaptive-NVFP4) / [**`MXFP4`**](https://huggingface.co/IteraCompute/IteraCoder-0.8B-Adaptive-MXFP4) | [`IteraCompute/IteraCoder-0.8B-Adaptive`](https://huggingface.co/IteraCompute/IteraCoder-0.8B-Adaptive) | `NVFP4` / `OCP MXFP4` + BF16 Vision & MTP | **0.96 / 0.95 GiB** *(-41–42%)* | **20.476 / 18.917 dB** | 1× 2–4 GB+ Sub-1 GiB Edge GPU |
| [**`IteraCompute/Qwen4-35B-A3B-NVFP4`**](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-NVFP4) | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) | `NVFP4` (`group_size=16`) + FP8 PLE | **24.58 GiB** *(-63.7% vs BF16)* | **20.479 dB** | 1× 32 GB RTX 5090 |
| [**`IteraCompute/Qwen4-35B-A3B-MXFP4`**](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-MXFP4) | [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) | `OCP MXFP4` (`group_size=32`, E8M0 MSE) + FP8 PLE | **23.64 GiB** *(-65.1% vs BF16)* | **18.897 dB** | 1× 32 GB (Blackwell / Marlin / ROCm) |
| [**`IteraCompute/MiniCPM5-15B-A2.5B-NVFP4`**](https://huggingface.co/IteraCompute/MiniCPM5-15B-A2.5B-NVFP4) | [`openbmb/MiniCPM5-15B-A2.5B`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) | `NVFP4` (`group_size=16`) + BF16 512K Gated Attn & Routers | **9.69 GiB** *(-65.3% vs BF16)* | **20.447 dB** | 1× 16 GB / 24 GB Blackwell |
| [**`IteraCompute/MiniCPM5-15B-A2.5B-MXFP4`**](https://huggingface.co/IteraCompute/MiniCPM5-15B-A2.5B-MXFP4) | [`openbmb/MiniCPM5-15B-A2.5B`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) | `OCP MXFP4` (`group_size=32`, E8M0 MSE) + BF16 Gated Attn & Routers | **9.29 GiB** *(-66.8% vs BF16)* | **18.985 dB** | 1× 12–16 GB+ (Blackwell / Marlin / ROCm) |
| [**`IteraCompute/Unlimited-SVG-NVFP4`**](https://huggingface.co/IteraCompute/Unlimited-SVG-NVFP4) | [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) | `NVFP4` (`group_size=16`) + BF16 DeepEncoder & Attn | **2.94 GiB** *(-52.7% vs BF16)* | **20.441 dB** | 1× 6–8 GB+ NVIDIA Blackwell |
| [**`IteraCompute/Unlimited-SVG-MXFP4`**](https://huggingface.co/IteraCompute/Unlimited-SVG-MXFP4) | [`baidu/Unlimited-SVG`](https://huggingface.co/baidu/Unlimited-SVG) | `OCP MXFP4` (`group_size=32`, E8M0 MSE) + BF16 DeepEncoder & Attn | **2.87 GiB** *(-53.9% vs BF16)* | **18.981 dB** | 1× 4–8 GB+ (Blackwell / Marlin / ROCm) |
| [**`IteraCompute/Lumine2-NVFP4`**](https://huggingface.co/IteraCompute/Lumine2-NVFP4) | [`LumineResearch/Lumine2`](https://huggingface.co/LumineResearch/Lumine2) | `NVFP4` (`group_size=16`, fused scales) + BF16 Vision/SASH | **8.73 GiB** *(-51.5% vs BF16)* | **20.469 dB** | 12–16 GB Dedicated / 24–32 GB Co-Gaming |
| [**`IteraCompute/Lumine2-MXFP4`**](https://huggingface.co/IteraCompute/Lumine2-MXFP4) | [`LumineResearch/Lumine2`](https://huggingface.co/LumineResearch/Lumine2) | `OCP MXFP4` (`group_size=32`, E8M0 MSE) + BF16 Vision/SASH | **8.53 GiB** *(-52.6% vs BF16)* | **18.936 dB** | Blackwell W4A4 / RTX 30–40 Marlin / ROCm |
| [**`IteraCompute/cellgemma-e4b-NVFP4`**](https://huggingface.co/IteraCompute/cellgemma-e4b-NVFP4) | [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) | `NVFP4` (`group_size=16`) + BF16 282K Gene PLE & 13 Decoders | **9.19 GiB** *(2.04 GiB active, -36.2%)* | **20.465 dB** | 12–16 GB+ Blackwell High-Throughput |
| [**`IteraCompute/cellgemma-e4b-MXFP4`**](https://huggingface.co/IteraCompute/cellgemma-e4b-MXFP4) | [`google/cellgemma-e4b`](https://huggingface.co/google/cellgemma-e4b) | `OCP MXFP4` (`group_size=32`, E8M0 MSE) + BF16 Gene PLE & Decoders | **9.08 GiB** *(1.93 GiB active, -37.0%)* | **18.931 dB** | Blackwell W4A4 / RTX 30–40 Marlin / ROCm |
| [**`IteraCompute/Qwen3.8-27B-NVFP4`**](https://huggingface.co/IteraCompute/Qwen3.8-27B-NVFP4) | [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) | `NVFP4` ModelOpt Deployment Edition | **17.9 GB** | Verified | 1× 24–32 GB RTX 5090 |

- **Official Collection:** [NVFP4 & MXFP4 Open-Weight Quantizations](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)
- **Reproducible Scripts & 1-Click Colab Notebooks:** [`github.com/IteraCompute/qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant)

**中文简介**：IteraCompute 持续开源自研后训练模型家族（首期推出基于 `Qwen/Qwen3.5-4B` 两阶段 `LoRA SFT + ORPO` 训练的自适应思考代码/工具调用智能体 [**`IteraCoder-4B-Adaptive`**](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive)，36 题评测总准确率 `+11.1 pp`、快速模式 `<think>` 降低 `32.7%` 且 100% 保留视觉与 MTP 投机解码层）以及面向 vLLM / SGLang 生产推理的 **`NVFP4`** 与 **`OCP MXFP4`** 混合精度量化权重。所有发布版本均提供实测重建信噪比（SQNR）与完整 `SHA256SUMS` 校验清单，配套训练、评测与流式量化脚本全部开源。

---

## Moving from Qwen3.8-27B Hosted API to Auto

The Free promotion has ended, and IteraCompute has retired the hosted `qwen/qwen3.8-27b` API. If your pre-cutoff top-ups still have a positive net value after refunds, you retain the monthly Auto allowance for your tier. Later top-ups cannot unlock or increase that allowance. [Check the legacy eligibility rules](https://iteracompute.com/free/).

1. Sign in and check your available Auto tokens in **Usage**. Wallet billing is optional and off by default.
2. Use an API key that permits `Auto`. Keep the OpenAI SDK base URL `https://api.iteracompute.com/v1` and set the request's `model` field to `Auto`. If you need a specific model, choose its exact ID from the [live catalog](https://iteracompute.com/models/).
3. Run the [first Auto request](https://iteracompute.com/auto/) and check the returned text before updating the rest of your application.

旧 Free 活动已结束，托管 API 已停用 `qwen/qwen3.8-27b`。活动结束前的充值扣除退款后仍为正的用户，可按保留档位使用每月 Auto 额度。请先在控制台「用量」查看可用额度，再用允许访问 `Auto` 的 Key，把请求的模型 ID 改为 `Auto`。[老用户权益说明](https://iteracompute.com/free/) · [Auto 接入示例](https://iteracompute.com/auto/)

---

## Current Model API Catalogue

Use the [model catalog](https://iteracompute.com/models/) to find current API model IDs, availability, and token rates. Copy the exact ID from the model detail page when you make a request. The [public models endpoint](https://api.iteracompute.com/v1/models) provides the catalog in JSON.

[Compare monthly token plans and included allowances](https://iteracompute.com/pricing/#subscription-plans).

---

## Resources & Privacy

- [Website](https://iteracompute.com/) · [Current Models](https://iteracompute.com/models/) · [API Documentation](https://iteracompute.com/docs.html) · [GitHub Organization](https://github.com/IteraCompute) · [Privacy Policy](https://iteracompute.com/privacy.html)
- Provider partnerships: [partnerships@iteracompute.com](mailto:partnerships@iteracompute.com)

Prompts and generated outputs are not retained by default. Operational metadata is processed only as needed for authentication, metering, reliability, abuse prevention, and billing.
