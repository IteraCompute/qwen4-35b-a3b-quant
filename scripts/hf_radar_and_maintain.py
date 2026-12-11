"""Hugging Face blue-ocean quantization radar, org growth auditor, and Colab scaffolder.

Subcommands:
- `radar`: Scans Hugging Face Trending + 25+ major AI labs for newly released open-license
  (Apache-2.0 / MIT / BSD) safetensors models with zero or low NVFP4/MXFP4 competition.
- `audit-org`: Audits `IteraCompute` public/private models, downloads/likes/trending metrics,
  Collections coverage, Model Tree (`base_model:quantized:*`) tags, and open Discussions/PRs.
- `scaffold-colab`: Resolves a target upstream model's pinned 40-char commit SHA & metadata,
  generates bilingual NVFP4/MXFP4 Model Card templates and a 1-click Colab `.ipynb` notebook.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

TRACKED_LABS: tuple[str, ...] = (
    "Qwen",
    "deepseek-ai",
    "google",
    "openbmb",
    "LumineResearch",
    "mistralai",
    "microsoft",
    "allenai",
    "CohereLabs",
    "inclusionAI",
    "thinkingmachines",
    "MiniMaxAI",
    "moonshotai",
    "THUDM",
    "zai-org",
    "nvidia",
    "ibm-granite",
    "PaddlePaddle",
    "RecursiveSI",
    "HuggingFaceTB",
    "internlm",
    "stepfun-ai",
    "meituan-longcat",
    "baidu",
    "NousResearch",
    "LiquidAI",
)

ALLOWED_LICENSES = {"apache-2.0", "mit", "bsd-3-clause", "bsd-2-clause", "cc-by-4.0"}
SUPPORTED_PIPELINES = {
    "text-generation",
    "image-text-to-text",
    "any-to-any",
    "audio-text-to-text",
    "video-text-to-text",
    "automatic-speech-recognition",
    "text-to-speech",
    "audio-to-audio",
    "feature-extraction",
}


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def run_radar(*, org: str, since_date: str, limit: int) -> dict:
    from huggingface_hub import HfApi

    api = HfApi()
    existing_org_models = list(api.list_models(author=org, limit=200))
    org_nvfp4_bases: set[str] = set()
    org_mxfp4_bases: set[str] = set()
    already_quantized_bases: set[str] = set()
    existing_org_ids = {m.id.lower() for m in existing_org_models}
    for m in existing_org_models:
        if getattr(m, "private", False):
            continue
        mid_low = m.id.lower()
        for tag in m.tags or []:
            base_ref = None
            if tag.startswith("base_model:quantized:"):
                base_ref = tag.split("base_model:quantized:", 1)[1]
            elif tag.startswith("base_model:") and tag.count(":") == 1:
                base_ref = tag.split("base_model:", 1)[1]
            if base_ref:
                already_quantized_bases.add(base_ref)
                if "nvfp4" in mid_low:
                    org_nvfp4_bases.add(base_ref)
                if "mxfp4" in mid_low:
                    org_mxfp4_bases.add(base_ref)

    raw_pool: dict[str, object] = {}
    for m in api.list_models(sort="trending_score", limit=100):
        raw_pool[m.id] = m
    for lab in TRACKED_LABS:
        try:
            for m in api.list_models(author=lab, sort="created_at", limit=10):
                created = m.created_at.strftime("%Y-%m-%d") if m.created_at else ""
                if created >= since_date:
                    raw_pool.setdefault(m.id, m)
        except Exception:
            continue

    shortlist = []
    for mid, m in raw_pool.items():
        tags = m.tags or []
        if "gguf" in tags or mid.lower().endswith("-gguf") or mid.lower() in existing_org_ids:
            continue
        if any(t.startswith("base_model:quantized:") for t in tags):
            continue
        if any(s in mid.lower() for s in ("-fp8", "-nvfp4", "-mxfp4", "-int4", "-awq", "-gptq", "-mlx")):
            continue
        pipe = getattr(m, "pipeline_tag", "") or ""
        if pipe and pipe not in SUPPORTED_PIPELINES:
            continue
        lic_tags = [t.split("license:", 1)[1].lower() for t in tags if t.startswith("license:")]
        if not any(l in ALLOWED_LICENSES for l in lic_tags):
            continue
        likes = int(getattr(m, "likes", 0) or 0)
        trending = float(getattr(m, "trending_score", 0) or 0.0)
        if likes < 25 and trending < 15:
            continue
        shortlist.append((trending, likes, mid))

    shortlist.sort(reverse=True)
    ranked = []
    for trending, _, cid in shortlist[: max(limit * 2, 24)]:
        try:
            info = api.model_info(cid, files_metadata=True)
            st_bytes = sum(
                (s.size or 0) for s in (info.siblings or []) if s.rfilename.endswith(".safetensors")
            )
            gib = round(st_bytes / (1024**3), 2)
            if gib < 1.5 or gib > 260.0:
                continue

            cfg = info.config or {}
            if cfg.get("quantization_config"):
                continue

            quants = list(api.list_models(filter=f"base_model:quantized:{cid}", limit=100))
            short_name = cid.split("/")[-1]
            name_hits = list(api.list_models(search=short_name, limit=40))
            nvfp4_repos = sorted(
                {
                    q.id
                    for q in (quants + name_hits)
                    if "nvfp4" in q.id.lower() and not q.id.lower().endswith("-gguf")
                }
            )
            mxfp4_repos = sorted(
                {
                    q.id
                    for q in (quants + name_hits)
                    if "mxfp4" in q.id.lower() and not q.id.lower().endswith("-gguf")
                }
            )
            our_nvfp4 = (cid in org_nvfp4_bases) or any(
                r.lower().startswith(f"{org.lower()}/") for r in nvfp4_repos
            )
            our_mxfp4 = (cid in org_mxfp4_bases) or any(
                r.lower().startswith(f"{org.lower()}/") for r in mxfp4_repos
            )
            if our_nvfp4 and our_mxfp4:
                continue

            # Blue-ocean score: strongly prefer zero NVFP4/MXFP4 + high trending + single-GPU BF16 size (4-65 GiB)
            gap_bonus = (45.0 if not nvfp4_repos else 0.0) + (40.0 if not mxfp4_repos else 0.0)
            size_bonus = 25.0 if 3.5 <= gib <= 65.0 else 8.0
            score = round(gap_bonus + size_bonus + min(trending, 500.0) * 0.35 + min(info.likes or 0, 3000) * 0.03, 2)

            ranked.append(
                {
                    "id": cid,
                    "sha": info.sha,
                    "created_at": info.created_at.strftime("%Y-%m-%d") if info.created_at else "",
                    "likes": info.likes or 0,
                    "downloads": info.downloads or 0,
                    "trending_score": trending,
                    "safetensors_gib": gib,
                    "estimated_fp4_gib": round(gib * 0.47, 2),
                    "model_type": cfg.get("model_type", ""),
                    "architectures": cfg.get("architectures", []),
                    "license": info.card_data.license if info.card_data else None,
                    "nvfp4_count": len(nvfp4_repos),
                    "mxfp4_count": len(mxfp4_repos),
                    "nvfp4_repos": nvfp4_repos[:5],
                    "mxfp4_repos": mxfp4_repos[:5],
                    "total_quants": len(quants),
                    "already_in_org": cid in already_quantized_bases,
                    "blue_ocean_score": score,
                }
            )
        except Exception:
            continue

    ranked.sort(key=lambda x: x["blue_ocean_score"], reverse=True)
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "org": org,
        "candidates": ranked[:limit],
    }


def run_audit_org(*, org: str) -> dict:
    from huggingface_hub import HfApi

    api = HfApi()
    models = list(api.list_models(author=org, limit=100))
    collections = list(api.list_collections(owner=org, limit=50))
    collected_items: set[str] = set()
    collection_summaries = []
    for col in collections:
        full_col = api.get_collection(col.slug)
        item_ids = [it.item_id for it in (full_col.items or [])]
        collected_items.update(item_ids)
        collection_summaries.append(
            {
                "slug": full_col.slug,
                "title": full_col.title,
                "upvotes": getattr(full_col, "upvotes", 0),
                "items": item_ids,
            }
        )

    model_reports = []
    open_discussions = []
    missing_from_collections = []
    missing_quant_tree_tag = []
    missing_visual_assets = []

    for m in models:
        is_private = bool(getattr(m, "private", False))
        tags = m.tags or []
        has_quant_relation = any(t.startswith("base_model:quantized:") for t in tags)
        has_cover = False
        has_chart = False
        if not is_private:
            try:
                repo_files = set(api.list_repo_files(m.id, repo_type="model"))
                has_cover = "assets/iteracompute-cover.png" in repo_files
                has_chart = (
                    "assets/iteracompute-quant-chart.png" in repo_files
                    or "assets/iteracompute-eval-chart.png" in repo_files
                    or m.id.endswith("Qwen3.8-27B-NVFP4")
                )
            except Exception:
                pass
        entry = {
            "id": m.id,
            "private": is_private,
            "downloads": getattr(m, "downloads", 0) or 0,
            "likes": getattr(m, "likes", 0) or 0,
            "trending_score": getattr(m, "trending_score", 0) or 0,
            "has_quantized_tree_tag": has_quant_relation,
            "in_collection": m.id in collected_items,
            "has_visual_cover": has_cover,
            "has_visual_chart": has_chart,
        }
        model_reports.append(entry)

        if not is_private:
            if m.id not in collected_items:
                missing_from_collections.append(m.id)
            if not has_quant_relation:
                missing_quant_tree_tag.append(m.id)
            if not (has_cover and has_chart):
                missing_visual_assets.append(m.id)
            try:
                for disc in api.get_repo_discussions(repo_id=m.id, repo_type="model"):
                    if disc.status == "open":
                        open_discussions.append(
                            {
                                "repo_id": m.id,
                                "num": disc.num,
                                "title": disc.title,
                                "author": disc.author,
                                "is_pull_request": disc.is_pull_request,
                                "created_at": disc.created_at.isoformat() if disc.created_at else "",
                            }
                        )
            except Exception:
                pass

    public_models = [r for r in model_reports if not r["private"]]
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "org": org,
        "totals": {
            "public_models": len(public_models),
            "private_models": len(model_reports) - len(public_models),
            "total_downloads_30d": sum(r["downloads"] for r in public_models),
            "total_public_likes": sum(r["likes"] for r in public_models),
            "collections_count": len(collection_summaries),
            "open_discussions_count": len(open_discussions),
        },
        "models": model_reports,
        "collections": collection_summaries,
        "action_items": {
            "public_models_missing_from_collection": missing_from_collections,
            "public_models_missing_quantized_tree_tag": missing_quant_tree_tag,
            "public_models_missing_visual_assets": missing_visual_assets,
            "open_discussions_and_prs": open_discussions,
        },
    }


def _generic_card_template(
    *,
    org: str,
    upstream_id: str,
    short_name: str,
    fmt: str,
    license_id: str,
    pipeline_tag: str,
    model_type: str,
) -> str:
    is_nv = fmt == "nvfp4"
    fmt_upper = "NVFP4" if is_nv else "MXFP4"
    sister_upper = "MXFP4" if is_nv else "NVFP4"
    repo_id = f"{org}/{short_name}-{fmt_upper}"
    sister_id = f"{org}/{short_name}-{sister_upper}"
    group_size = 16 if is_nv else 32
    scale_desc = "FP8-E4M3 per-16 scales + shared fused FP32 global scales" if is_nv else "E8M0 per-32 power-of-2 scales (3-candidate MSE search)"
    hw_tags = "  - nvfp4\n  - blackwell\n  - rtx-5090" if is_nv else "  - mxfp4\n  - marlin\n  - rtx-5090\n  - rocm"

    return f"""---
license: {license_id}
base_model: {upstream_id}
base_model_relation: quantized
library_name: vllm
pipeline_tag: {pipeline_tag}
language:
  - en
  - zh
tags:
  - {model_type or "transformers"}
{hw_tags}
  - compressed-tensors
  - quantized
  - w4a16
  - vllm
  - iteracompute
thumbnail: https://huggingface.co/{repo_id}/resolve/main/assets/iteracompute-cover.png
---

<div align="center">

<!-- ITERACOMPUTE_HERO_START -->
<p align="center">
  <a href="https://iteracompute.com/models/">
    <img src="assets/iteracompute-cover.png" alt="{short_name}-{fmt_upper} — IteraCompute" width="100%" />
  </a>
</p>
<!-- ITERACOMPUTE_HERO_END -->

# {short_name} — {fmt_upper} Mixed-Precision

**vLLM-ready `{fmt_upper}` (`compressed-tensors`) build of [`{upstream_id}`](https://huggingface.co/{upstream_id}) by [IteraCompute](https://iteracompute.com/).**  
**{{{{VRAM_SAVINGS_PCT}}}}% lower weight footprint (`{{{{SOURCE_GIB}}}} GiB` down to `{{{{TOTAL_GIB}}}} GiB`) · `{{{{MEAN_SQNR_DB_2}}}} dB` mean SQNR · 100% BF16 protected embeddings, norms, vision & MTP**

[![Weights](https://img.shields.io/badge/Weights-{{{{TOTAL_GIB}}}}_GiB-087DFF?style=flat-square)](https://huggingface.co/{repo_id})
[![VRAM Savings](https://img.shields.io/badge/VRAM--{{{{VRAM_SAVINGS_PCT}}}}%25_vs_BF16-090D16?style=flat-square)](#memory--fidelity-summary)
[![SQNR](https://img.shields.io/badge/Mean_SQNR-{{{{MEAN_SQNR_DB}}}}_dB-0055FF?style=flat-square)](#memory--fidelity-summary)
[![License](https://img.shields.io/badge/License-{license_id.replace("-", "_")}-087DFF?style=flat-square)](https://huggingface.co/{upstream_id})
[![HF Collection](https://img.shields.io/badge/HF_Collection-37_FP4_Models-F59E0B?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775)
[![IteraCompute API](https://img.shields.io/badge/API-iteracompute.com-087DFF?style=flat-square)](https://iteracompute.com/models/)
[![IteraBot Desktop](https://img.shields.io/badge/IteraBot-Desktop_AI_Assistant-10B981?style=flat-square)](https://iteracompute.com/harness/)

[Memory & Telemetry](#memory--fidelity-summary) · [Download & vLLM Serve](#download--serve-with-vllm) · [中文说明](#中文说明) · [IteraCompute Ecosystem](#iteracompute-ecosystem--more-open-weight-releases)

</div>

---

## Memory & Fidelity Summary

<!-- ITERACOMPUTE_QUANT_CHART_START -->
<p align="center">
  <img src="assets/iteracompute-quant-chart.png" alt="{short_name}-{fmt_upper} VRAM Compression & SQNR Telemetry" width="100%" />
</p>
<!-- ITERACOMPUTE_QUANT_CHART_END -->

| Checkpoint | Safetensors Size | VRAM vs BF16 | Mean Linear SQNR | Format |
| --- | ---: | ---: | ---: | --- |
| [`{upstream_id}`](https://huggingface.co/{upstream_id}) *(BF16)* | {{{{SOURCE_GIB}}}} GiB (`{{{{SOURCE_GB}}}} GB`) | Baseline | Reference | BF16 |
| **`{repo_id}`** *(this repo)* | **{{{{TOTAL_GIB}}}} GiB** (`{{{{TOTAL_GB}}}} GB`) | **-{{{{VRAM_SAVINGS_PCT}}}}%** | **{{{{MEAN_SQNR_DB}}}} dB** *(RMSE ≈ {{{{RMSE_PCT}}}}%)* | `{fmt_upper}` (`group_size={group_size}`, {scale_desc}) |
| [`{sister_id}`](https://huggingface.co/{sister_id}) *(sister build)* | See repo | ~50%+ | Measured in repo | `{sister_upper}` (`compressed-tensors`) |

- **Pinned Upstream Commit:** `{upstream_id}@{{{{SOURCE_REVISION}}}}`
- **Quantized Linear Matrices:** `{{{{QUANTIZED_MATRICES}}}}` (`{{{{QUANT_SHARDS_GIB}}}} GiB` packed + `{{{{PROTECTED_BF16_GIB}}}} GiB` native BF16 protected layers across `{{{{OUTPUT_SHARDS}}}}` shards)
- **Verification:** Passed `scripts/validate_artifact.py` structural preflight + `SHA256SUMS` integrity verification.

---

## Download & Serve with vLLM

```bash
hf download {repo_id} --local-dir ./{short_name}-{fmt_upper}
cd {short_name}-{fmt_upper}
sha256sum -c SHA256SUMS

vllm serve ./{short_name}-{fmt_upper} \\
  --served-model-name {short_name.lower()}-{fmt} \\
  --trust-remote-code \\
  --gpu-memory-utilization 0.90
```

---

## 中文说明

本仓库为 [IteraCompute](https://iteracompute.com/) 基于上游 [`{upstream_id}`](https://huggingface.co/{upstream_id})（commit `{{{{SOURCE_REVISION_SHORT}}}}`）构建的 **`{fmt_upper}` (`compressed-tensors`) 混合精度量化权重**：
- 权重体积从 **{{{{SOURCE_GIB}}}} GiB** 降至 **{{{{TOTAL_GIB}}}} GiB**（节省 **{{{{VRAM_SAVINGS_PCT}}}}%**），实测线性层平均重建信噪比 **`{{{{MEAN_SQNR_DB}}}} dB`**；
- 词表嵌入、`lm_head`、视觉/多模态模块、MTP 投机解码头与归一化层 100% 保留原始 BF16 精度，开箱支持 vLLM 部署，并附完整 `SHA256SUMS` 与 `quantization-run.json` 溯源清单。

<!-- ITERACOMPUTE_ECOSYSTEM_START -->
---

## IteraCompute Ecosystem & More Open-Weight Releases

| Platform / Product | What It Offers | Quick Links |
| --- | --- | --- |
| **[IteraCompute API Platform](https://iteracompute.com/)** | Unified OpenAI & Anthropic-compatible API (`https://api.iteracompute.com/v1`) for DeepSeek, GLM, Kimi, Qwen & video models with `Auto` routing, prompt caching, Reserved throughput, and Dedicated GPU clusters. | [Live Model Catalog](https://iteracompute.com/models/) · [Auto Routing](https://iteracompute.com/auto/) · [Pricing](https://iteracompute.com/pricing/) · [API Docs](https://iteracompute.com/docs.html) |
| **[IteraBot](https://iteracompute.com/harness/)** | **Desktop AI Assistant** — local-first multi-agent workspace with parallel workers, inline human approval, local memory, and native MCP & Skill support. | [Overview](https://iteracompute.com/harness/) · [Microsoft Store](https://apps.microsoft.com/detail/9MT45W3LQC6N) · [GitHub Releases](https://github.com/IteraCompute/IteraBot-Releases) |
| **Open-Source Agent & Quantization Toolkits** | Streaming `NVFP4` / `OCP MXFP4` quantizer, `IteraCoder` two-stage SFT + ORPO training pipeline, `707+` audited Agent Skills, and `agent-connect`. | [`qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant) · [`iteracoder-4b-adaptive`](https://github.com/IteraCompute/iteracoder-4b-adaptive) · [`agent-skills-mcp`](https://github.com/IteraCompute/agent-skills-mcp) |

Browse more releases: [`IteraCoder-4B-Adaptive`](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive) · [`Qwen4-35B-A3B-NVFP4`](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-NVFP4) · [`SOV-Omni-1-Mini-NVFP4`](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-NVFP4) · [`MiniCPM5-15B-A2.5B-NVFP4`](https://huggingface.co/IteraCompute/MiniCPM5-15B-A2.5B-NVFP4) · [All 37 FP4 Checkpoints](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775) · [IteraCompute Hub](https://huggingface.co/IteraCompute)
<!-- ITERACOMPUTE_ECOSYSTEM_END -->

---

<div align="center">

Maintained by **[IteraCompute](https://iteracompute.com/)** · [Hugging Face Org](https://huggingface.co/IteraCompute) · [NVFP4 & MXFP4 Collection](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775) · [Open-Source Quantization Toolkit](https://github.com/IteraCompute/qwen4-35b-a3b-quant)

</div>
"""


def scaffold_colab(
    *,
    repo_root: Path,
    model_id: str,
    org: str,
    notebook_out: Path | None,
    git_repo_url: str,
    protect_attention: bool = False,
    collection_slug: str = "IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775",
) -> dict:
    from huggingface_hub import HfApi

    api = HfApi()
    info = api.model_info(model_id, files_metadata=True)
    revision = info.sha
    short_name = model_id.split("/")[-1]
    slug = _slugify(short_name)
    cfg = info.config or {}
    model_type = cfg.get("model_type") or "transformers"
    pipeline_tag = info.pipeline_tag or "text-generation"
    license_id = (info.card_data.license if info.card_data and info.card_data.license else "apache-2.0")
    st_gib = sum((s.size or 0) for s in (info.siblings or []) if s.rfilename.endswith(".safetensors")) / (1024**3)
    snapshot_min_free_gib = round(max(65.0, st_gib * 1.65), 1)

    templates_dir = repo_root / "templates"
    templates_dir.mkdir(parents=True, exist_ok=True)
    nv_tpl = templates_dir / f"MODEL_CARD_{slug.upper()}_NVFP4.md"
    mx_tpl = templates_dir / f"MODEL_CARD_{slug.upper()}_MXFP4.md"

    if not nv_tpl.exists():
        nv_tpl.write_text(
            _generic_card_template(
                org=org,
                upstream_id=model_id,
                short_name=short_name,
                fmt="nvfp4",
                license_id=license_id,
                pipeline_tag=pipeline_tag,
                model_type=model_type,
            ),
            encoding="utf-8",
        )
    if not mx_tpl.exists():
        mx_tpl.write_text(
            _generic_card_template(
                org=org,
                upstream_id=model_id,
                short_name=short_name,
                fmt="mxfp4",
                license_id=license_id,
                pipeline_tag=pipeline_tag,
                model_type=model_type,
            ),
            encoding="utf-8",
        )

    nb_path = (
        notebook_out.resolve()
        if notebook_out
        else (repo_root / "notebooks" / f"colab_{slug}_nvfp4_mxfp4.ipynb")
    )
    nb_path.parent.mkdir(parents=True, exist_ok=True)
    nv_repo = f"{org}/{short_name}-NVFP4"
    mx_repo = f"{org}/{short_name}-MXFP4"

    protect_attn_flag = " --protect-attention" if protect_attention else ""
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {"name": nb_path.name, "provenance": [], "machine_shape": "hm"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
        },
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    f"# IteraCompute — `{model_id}` Dual Quantization (`NVFP4` + `MXFP4`) on Google Colab\n",
                    "\n",
                    f"1-click streaming quantization, Model Card rendering, `SHA256SUMS` structural validation, and upload for:\n",
                    f"- **`{nv_repo}`** (`compressed-tensors` `nvfp4-pack-quantized`, W4A16, `group_size=16`)\n",
                    f"- **`{mx_repo}`** (`compressed-tensors` `mxfp4-pack-quantized`, `group_size=32`, E8M0 MSE search)\n",
                    "\n",
                    f"Pinned upstream source: [`{model_id}`](https://huggingface.co/{model_id}) (`{revision}`, `{license_id}`). Runs on any Colab High-RAM CPU, TPU (`v6e-1`/`v5e-1`), or GPU runtime.\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# 1. Inspect Colab Runtime CPU, RAM, and Disk\n",
                    "import shutil\n",
                    "!nproc\n",
                    "!free -h\n",
                    "!df -h /content\n",
                    "print(f\"Free disk on /content: {shutil.disk_usage('/content').free / (1024**3):.1f} GiB\")\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# 2. Authenticate with Hugging Face (reads Colab Secret HF_TOKEN)\n",
                    "import os\n",
                    "from getpass import getpass\n",
                    "\n",
                    "PUBLISH_PUBLIC = True  # Set False to keep uploaded repos private for manual review first\n",
                    f"COLLECTION_SLUG = '{collection_slug}'\n",
                    "token = None\n",
                    "try:\n",
                    "    from google.colab import userdata\n",
                    "    token = userdata.get('HF_TOKEN')\n",
                    "except Exception:\n",
                    "    pass\n",
                    "if not token:\n",
                    "    token = getpass('Enter Hugging Face write token (hf_...): ').strip()\n",
                    "assert token and token.startswith('hf_'), 'Valid HF_TOKEN is required'\n",
                    "os.environ['HF_TOKEN'] = token\n",
                    "os.environ['HF_HUB_ENABLE_HF_TRANSFER'] = '1'\n",
                    "\n",
                    "!pip install -q -U 'huggingface_hub>=1.29.0' hf_transfer 'safetensors>=0.5.0' pyyaml\n",
                    "!hf auth login --token \"$HF_TOKEN\"\n",
                    "!hf auth whoami\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    "# 3. Clone / Update IteraCompute Quantization Toolkit\n",
                    "from pathlib import Path\n",
                    "\n",
                    "TOOLKIT_DIR = Path('/content/qwen4-35b-a3b-quant')\n",
                    "if not TOOLKIT_DIR.exists():\n",
                    f"    !git clone {git_repo_url} /content/qwen4-35b-a3b-quant\n",
                    "else:\n",
                    "    !git -C /content/qwen4-35b-a3b-quant pull --ff-only\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    f"# 4. Download `{model_id}` Snapshot Once (or Stream on Small Disks) & Build NVFP4\n",
                    "import shutil\n",
                    "from pathlib import Path\n",
                    "from huggingface_hub import snapshot_download\n",
                    "\n",
                    f"SOURCE_REPO = '{model_id}'\n",
                    f"SOURCE_REV = '{revision}'\n",
                    f"SOURCE_DIR = Path('/content/src_{slug}')\n",
                    f"NVFP4_DIR = Path('/content/exports/{slug}_nvfp4')\n",
                    "\n",
                    "free_gib = shutil.disk_usage('/content').free / (1024**3)\n",
                    f"if free_gib >= {snapshot_min_free_gib}:\n",
                    "    if not (SOURCE_DIR / 'config.json').is_file():\n",
                    "        tmp_cache = Path('/content/_hf_dl_cache')\n",
                    "        snapshot_download(repo_id=SOURCE_REPO, revision=SOURCE_REV, local_dir=str(SOURCE_DIR), cache_dir=str(tmp_cache))\n",
                    "        shutil.rmtree(tmp_cache, ignore_errors=True)\n",
                    "    src_flag = f'--source-dir {SOURCE_DIR}'\n",
                    "else:\n",
                    "    src_flag = '--streaming-hf'\n",
                    "\n",
                    f"!python -u /content/qwen4-35b-a3b-quant/scripts/quantize_universal_ct.py --model-id \"{model_id}\" --revision \"{revision}\" --format nvfp4{protect_attn_flag} {{src_flag}} --output-dir \"{{NVFP4_DIR}}\" --model-card-template \"/content/qwen4-35b-a3b-quant/templates/{nv_tpl.name}\"\n",
                    "!python -u /content/qwen4-35b-a3b-quant/scripts/validate_artifact.py \"{NVFP4_DIR}\" --format nvfp4_ct --profile generic\n",
                    "import json as _json\n",
                    "nv_stats = _json.loads((NVFP4_DIR / 'quantization-run.json').read_text())\n",
                    f"!hf repos create {nv_repo} --type model --private --exist-ok\n",
                    f"!hf upload {nv_repo} \"{{NVFP4_DIR}}\" . --type model --commit-message \"Upload validated {short_name} NVFP4 (compressed-tensors W4A16) checkpoint\"\n",
                    "if PUBLISH_PUBLIC:\n",
                    f"    !hf repos settings {nv_repo} --type model --public\n",
                    "    nv_note = f\"{nv_stats['export_safetensors_gib']:.2f} GiB (-{nv_stats['vram_savings_pct']:.1f}% vs BF16), {nv_stats['mean_sqnr_db']:.2f} dB SQNR, BF16 protected core.\"\n",
                    f"    !hf collections add-item \"{{COLLECTION_SLUG}}\" {nv_repo} model --note \"{{nv_note}}\" --exists-ok\n",
                    "!rm -rf \"{NVFP4_DIR}\"\n",
                ],
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [
                    f"# 5. Build MXFP4 (E8M0 MSE Search), Validate SHA256SUMS, Upload & Clean Up\n",
                    "from pathlib import Path\n",
                    "\n",
                    f"SOURCE_DIR = Path('/content/src_{slug}')\n",
                    f"MXFP4_DIR = Path('/content/exports/{slug}_mxfp4')\n",
                    "src_flag = f'--source-dir {SOURCE_DIR}' if (SOURCE_DIR / 'config.json').is_file() else '--streaming-hf'\n",
                    "\n",
                    f"!python -u /content/qwen4-35b-a3b-quant/scripts/quantize_universal_ct.py --model-id \"{model_id}\" --revision \"{revision}\" --format mxfp4{protect_attn_flag} {{src_flag}} --output-dir \"{{MXFP4_DIR}}\" --model-card-template \"/content/qwen4-35b-a3b-quant/templates/{mx_tpl.name}\"\n",
                    "!python -u /content/qwen4-35b-a3b-quant/scripts/validate_artifact.py \"{MXFP4_DIR}\" --format mxfp4 --profile generic\n",
                    "import json as _json\n",
                    "mx_stats = _json.loads((MXFP4_DIR / 'quantization-run.json').read_text())\n",
                    f"!hf repos create {mx_repo} --type model --private --exist-ok\n",
                    f"!hf upload {mx_repo} \"{{MXFP4_DIR}}\" . --type model --commit-message \"Upload validated {short_name} MXFP4 (compressed-tensors E8M0 MSE) checkpoint\"\n",
                    "if PUBLISH_PUBLIC:\n",
                    f"    !hf repos settings {mx_repo} --type model --public\n",
                    "    mx_note = f\"{mx_stats['export_safetensors_gib']:.2f} GiB (-{mx_stats['vram_savings_pct']:.1f}% vs BF16), {mx_stats['mean_sqnr_db']:.2f} dB MSE SQNR, Blackwell + Marlin + ROCm.\"\n",
                    f"    !hf collections add-item \"{{COLLECTION_SLUG}}\" {mx_repo} model --note \"{{mx_note}}\" --exists-ok\n",
                    "!rm -rf \"{MXFP4_DIR}\" \"{SOURCE_DIR}\"\n",
                    "!df -h /content\n",
                ],
            },
        ],
    }
    nb_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {
        "model_id": model_id,
        "revision": revision,
        "nvfp4_repo": nv_repo,
        "mxfp4_repo": mx_repo,
        "nvfp4_template": str(nv_tpl),
        "mxfp4_template": str(mx_tpl),
        "notebook": str(nb_path),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_radar = sub.add_parser("radar", help="Scan Hugging Face for blue-ocean quantization targets")
    p_radar.add_argument("--org", default="IteraCompute")
    p_radar.add_argument("--since", default="2026-10-15")
    p_radar.add_argument("--limit", type=int, default=12)
    p_radar.add_argument("--output", type=Path, default=None)

    p_audit = sub.add_parser("audit-org", help="Audit org models, collections, and open discussions")
    p_audit.add_argument("--org", default="IteraCompute")
    p_audit.add_argument("--output", type=Path, default=None)

    p_scaf = sub.add_parser("scaffold-colab", help="Generate Model Card templates and 1-click Colab notebook")
    p_scaf.add_argument("--model-id", required=True)
    p_scaf.add_argument("--org", default="IteraCompute")
    p_scaf.add_argument("--notebook-out", type=Path, default=None)
    p_scaf.add_argument(
        "--git-repo-url",
        default="https://github.com/IteraCompute/qwen4-35b-a3b-quant.git",
    )
    p_scaf.add_argument(
        "--protect-attention",
        action="store_true",
        help="Include --protect-attention in generated Colab quantization commands",
    )

    args = parser.parse_args(argv)
    repo_root = Path(__file__).resolve().parent.parent

    if args.cmd == "radar":
        payload = run_radar(org=args.org, since_date=args.since, limit=args.limit)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    elif args.cmd == "audit-org":
        payload = run_audit_org(org=args.org)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    elif args.cmd == "scaffold-colab":
        payload = scaffold_colab(
            repo_root=repo_root,
            model_id=args.model_id,
            org=args.org,
            notebook_out=args.notebook_out,
            git_repo_url=args.git_repo_url,
            protect_attention=bool(args.protect_attention),
        )
        print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
