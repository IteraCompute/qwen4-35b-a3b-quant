# Release Checklist & Google Colab Runbook

This toolkit produces two quantized checkpoints from the pinned BF16 release [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`849378c8db0d4537b7c6731738147378729d8920`, Apache 2.0):

1. **`IteraCompute/Qwen4-35B-A3B-NVFP4`** — NVIDIA Model Optimizer (`56e8d564db99ef02b7a8caf672c13e026a59ee4b`), routed experts NVFP4 W4A4 + FP8-E4M3 PLE + BF16 attention/vision/MTP.
2. **`IteraCompute/Qwen4-35B-A3B-MXFP4`** — Intel AutoRound (`>=0.17.0`), `compressed-tensors` format, routed experts MXFP4 + MXFP8 PLE + BF16 attention/vision/MTP.

Do **not** switch either Hugging Face repository to `--public` until every gate below passes.

---

## 1. Google Colab Setup (Google One AI Ultra 20x — `liwhattao@gmail.com`)

- Select **Runtime → Change runtime type → H100 (80 GB) + High-RAM**.
- Enable **Background execution** before launching long runs so closing the browser tab does not interrupt calibration.
- Store your Hugging Face write token in Colab Secrets (`HF_TOKEN`) rather than pasting tokens into notebook cells.
- **Disk budget note**: `Qwen/Qwen4-35B-A3B` BF16 is **113.6 GB** (33 shards). Combined with one ~45 GB quantized export, peak local disk usage is ~165 GB on a ~236 GB Colab ephemeral volume.
  - Both notebooks download the BF16 snapshot once to `/content/qwen4_bf16` with `HF_HUB_DISABLE_XET` / clean cache handling.
  - **Best practice for producing both formats in one session**: run MXFP4 first (`~15–25 min`, exports to `/content/exports/mxfp4`, validates, uploads to HF private repo, then deletes `/content/exports/mxfp4`), then run NVFP4 (`~2–3 h`, exports to `/content/exports/nvfp4`, deletes `/content/qwen4_bf16`, validates, and uploads to HF private repo).

---

## 2. Structural Preflight Gate (Run on Colab before Upload)

For each export directory:

```bash
python scripts/validate_artifact.py /content/exports/nvfp4 --format nvfp4
python scripts/validate_artifact.py /content/exports/mxfp4 --format mxfp4
```

Verify that output reports `"status": "structural_preflight_passed"`, packed expert count is `30720` (40 layers × 256 experts × 3 projections), PLE shard count is `128`, protected layers (`lm_head`, `embed_tokens`, `model.visual`, `mtp`) remain unquantized, and `SHA256SUMS` is generated.

Upload **to private repos first**:

```bash
hf auth whoami
hf upload IteraCompute/Qwen4-35B-A3B-NVFP4 /content/exports/nvfp4 . \
  --type model --commit-message "Upload calibrated NVFP4 + FP8 PLE checkpoint (pre-eval)"

hf upload IteraCompute/Qwen4-35B-A3B-MXFP4 /content/exports/mxfp4 . \
  --type model --commit-message "Upload MXFP4 + MXFP8 PLE checkpoint (pre-eval)"
```

---

## 3. GPU Inference & Quality Evaluation Gate

- **NVFP4** requires **NVIDIA Blackwell hardware** (RTX 5090, RTX PRO 6000 Blackwell, B200/GB200/GB300) for native W4A4 execution in `vllm/vllm-openai:qwen4` (`--quantization modelopt_mixed`) or SGLang.
- **MXFP4** can be validated on Blackwell (native FP4) **or** on Colab H100 / A100 via vLLM Marlin W4A16 (`--moe-backend marlin`).
- Pull each uploaded revision into a clean directory using its exact HF commit SHA, verify `sha256sum -c SHA256SUMS`, start vLLM, and run:

```bash
python scripts/eval_smoke.py --base-url http://127.0.0.1:8000 --model qwen4-35b-a3b-nvfp4 --output eval_nvfp4.json
```

- Run a frozen benchmark comparison (e.g. GSM8K + LiveCodeBench/AIME subset) against `Qwen/Qwen4-35B-A3B` (BF16 or official FP8) under identical sampling settings. Target **≥ 98.5% recovery** with zero formatting, tool-call, or multimodal regressions.

---

## 4. Final Public Release

1. Copy `templates/MODEL_CARD_NVFP4.md` / `templates/MODEL_CARD_MXFP4.md` to `README.md`, replace all `<PLACEHOLDER>` fields with measured numbers, and include `eval_*.json` + `quantization-run.json`.
2. Re-run `scripts/validate_artifact.py` so `SHA256SUMS` covers the final `README.md` and evaluation artifacts, upload the final commit, and verify clean re-download.
3. Publish when all gates pass:

```bash
hf repos settings IteraCompute/Qwen4-35B-A3B-NVFP4 --type model --public
hf repos settings IteraCompute/Qwen4-35B-A3B-MXFP4 --type model --public
```

4. Tag a GitHub Release in `IteraCompute/qwen4-35b-a3b-quant` referencing both exact Hugging Face commit SHAs.
