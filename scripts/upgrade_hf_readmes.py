"""Idempotent Hugging Face Model & Dataset Card upgrader for IteraCompute.

Upgrades README.md files (both live HF snapshots and local templates) with:
  1. YAML frontmatter `thumbnail:` pointing to `assets/iteracompute-cover.png`
  2. Clickable Nano Banana 3 Hero Cover Banner in the top centered header
  3. Fresh ecosystem badges (`IteraCompute API`, `IteraBot Desktop`, updated `37 FP4 Models`)
  4. Embedded data-driven Performance / Training / Quantization visual diagrams
  5. Standardized flagship `IteraCompute Ecosystem & More Open-Weight Releases` cross-link block

Safe & idempotent: uses explicit HTML markers so re-running updates blocks cleanly
without ever duplicating images, links, or touching technical tables/code snippets.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ITERACODER_COLLECTION = "https://huggingface.co/collections/IteraCompute/iteracoder-adaptive-release-family-08b-2b-4b-6b18fca94c0b2c3f98c28deb"
FP4_COLLECTION = "https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775"

CURATED_CROSS_LINKS: list[tuple[str, str, str]] = [
    ("IteraCompute/IteraCoder-4B-Adaptive", "First-Party Flagship Fine-Tune", "`+11.1 pp` Pass@1 · `-32.6%` fast `<think>` · `100%` tool-use · BF16 / NVFP4 / MXFP4"),
    ("IteraCompute/IteraCoder-0.8B-Adaptive", "Sub-1 GiB Edge Coding Agent", "`+2.8 pp` Pass@1 · `Python/SWE +16.7 pp` · `0.96 GiB` NVFP4 · Vision & MTP intact"),
    ("IteraCompute/Qwen4-35B-A3B-NVFP4", "56.8B Sparse MoE + FP8 PLE", "`24.58 GiB` GPU weights (`-63.7%`) · `20.48 dB` SQNR · Single 32 GB RTX 5090"),
    ("IteraCompute/SOV-Omni-1-Mini-NVFP4", "31.4B Audio-Native Voice Agent", "`19.26 GiB` (`-67.1%`) · `20.47 dB` SQNR · BF16 Whisper + SwiGLU Projector"),
    ("IteraCompute/MiniCPM5-15B-A2.5B-NVFP4", "15B 512K Sparse MoE Reasoning", "`9.69 GiB` (`-65.3%`) · `20.45 dB` SQNR · Single 12–16 GB GPU"),
    ("IteraCompute/Lumine2-NVFP4", "9.65B Real-Time Multimodal VLM", "`8.73 GiB` (`-51.5%`) · `20.47 dB` SQNR · BF16 27-Block Vision & DeltaNet SASH"),
    ("IteraCompute/Molmo3-8B-NVFP4", "8B Spatial Grounding VLM", "`10.16 GiB` (`-68.7%`) · `20.47 dB` SQNR · BF16 ViT & Pointing Heads"),
    ("IteraCompute/Unlimited-OCR-2-NVFP4", "Document OCR Multimodal MoE (MIT)", "`2.95 GiB` (`-52.6%`) · `20.40 dB` SQNR · BF16 DeepEncoder & SR-SWA Attn"),
    ("IteraCompute/cellgemma-e4b-NVFP4", "Single-Cell Perturbation Bio-LLM", "`9.19 GiB` (`-36.2%`) · `20.47 dB` SQNR · BF16 282K Gene Embed & 13 Decoders"),
    ("IteraCompute/cohere-transcribe-2.0-NVFP4", "2B 14-Language FastConformer ASR", "`1.50 GiB` (`-62.4%`) · `20.45 dB` SQNR · 1× 4 GB+ Edge ASR"),
]


def build_ecosystem_block(current_repo_id: str) -> str:
    cur_base = re.sub(r"-(NVFP4|MXFP4)$", "", current_repo_id)
    rows = []
    for rid, role, highlights in CURATED_CROSS_LINKS:
        if rid == current_repo_id or re.sub(r"-(NVFP4|MXFP4)$", "", rid) == cur_base:
            continue
        short = rid.split("/", 1)[1]
        rows.append(f"| [**`{short}`**](https://huggingface.co/{rid}) | {role} | {highlights} |")
        if len(rows) >= 6:
            break
    rows_md = "\n".join(rows)

    return f"""<!-- ITERACOMPUTE_ECOSYSTEM_START -->
---

## IteraCompute Ecosystem & More Open-Weight Releases

Want to skip local GPU setup or run frontier open-weight models inside a local-first desktop agent?

| Platform / Product | What It Offers | Quick Links |
| --- | --- | --- |
| **[IteraCompute API Platform](https://iteracompute.com/)** | Unified OpenAI & Anthropic-compatible API (`https://api.iteracompute.com/v1`) for DeepSeek, GLM, Kimi, Qwen & video models with `Auto` routing, prompt caching, Reserved throughput, and Dedicated GPU clusters. | [Live Model Catalog](https://iteracompute.com/models/) · [Auto Routing](https://iteracompute.com/auto/) · [Pricing](https://iteracompute.com/pricing/) · [API Docs](https://iteracompute.com/docs.html) |
| **[IteraBot](https://iteracompute.com/harness/)** | **Desktop AI Assistant** — local-first multi-agent workspace with parallel workers, inline human approval, local memory, and native MCP & Skill support. | [Overview](https://iteracompute.com/harness/) · [Microsoft Store](https://apps.microsoft.com/detail/9MT45W3LQC6N) · [GitHub Releases](https://github.com/IteraCompute/IteraBot-Releases) |
| **Open-Source Agent & Quantization Toolkits** | Streaming `NVFP4` / `OCP MXFP4` quantizer, `IteraCoder` two-stage SFT + ORPO training pipeline, `707+` audited Agent Skills, and `agent-connect`. | [`qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant) · [`iteracoder-4b-adaptive`](https://github.com/IteraCompute/iteracoder-4b-adaptive) · [`agent-skills-mcp`](https://github.com/IteraCompute/agent-skills-mcp) |

### More Open-Weight Releases by IteraCompute

| Model Release | Category | Verified Highlights |
| --- | --- | --- |
{rows_md}

Browse the full catalog: [IteraCoder Adaptive Family (0.8B / 2B / 4B / 9B)]({ITERACODER_COLLECTION}) · [All 37 Verified NVFP4 & MXFP4 Quantizations]({FP4_COLLECTION}) · [IteraCompute Organization Hub](https://huggingface.co/IteraCompute)
<!-- ITERACOMPUTE_ECOSYSTEM_END -->"""


def _set_yaml_thumbnail(text: str, thumbnail_url: str) -> str:
    m = re.match(r"^---\r?\n(.*?)\r?\n---(\r?\n)", text, flags=re.S)
    if not m:
        return text
    front = m.group(1)
    nl = "\r\n" if "\r\n" in m.group(0) else "\n"
    if re.search(r"^thumbnail:\s*", front, flags=re.M):
        new_front = re.sub(r"^thumbnail:.*$", f"thumbnail: {thumbnail_url}", front, flags=re.M)
    else:
        new_front = front.rstrip() + nl + f"thumbnail: {thumbnail_url}"
    return f"---{nl}{new_front}{nl}---{m.group(2)}{text[m.end():]}"


def _insert_or_replace_marker_block(text: str, start_marker: str, end_marker: str, block: str, anchor_patterns: list[str], *, insert_before: bool = False) -> str:
    pat = re.compile(re.escape(start_marker) + r".*?" + re.escape(end_marker), flags=re.S)
    if pat.search(text):
        return pat.sub(lambda _: block, text, count=1)

    for ap in anchor_patterns:
        am = re.search(ap, text, flags=re.M)
        if am:
            if insert_before:
                idx = am.start()
                return text[:idx].rstrip() + "\n\n" + block + "\n\n" + text[idx:].lstrip()
            else:
                idx = am.end()
                return text[:idx].rstrip() + "\n\n" + block + "\n\n" + text[idx:].lstrip()
    return text.rstrip() + "\n\n" + block + "\n"


def upgrade_readme_text(
    text: str,
    *,
    repo_id: str,
    repo_type: str = "model",
    has_quant_chart: bool = False,
    has_eval_chart: bool = False,
    has_dataset_chart: bool = False,
    display_title: str = "",
) -> str:
    short = display_title or repo_id.split("/", 1)[-1]
    base_url = (
        f"https://huggingface.co/datasets/{repo_id}/resolve/main/assets/iteracompute-cover.png"
        if repo_type == "dataset"
        else f"https://huggingface.co/{repo_id}/resolve/main/assets/iteracompute-cover.png"
    )

    # 1. Set YAML frontmatter thumbnail
    out = _set_yaml_thumbnail(text, base_url)

    # 2. Remove stale small 48px top icon block & upstream SOV banner duplicate inside header
    out = re.sub(
        r'<p align="center">\s*<a href="https://iteracompute\.com/?">\s*<img[^>]+iteracompute-mark-color\.svg[^>]*>\s*</a>\s*</p>\s*',
        "",
        out,
        flags=re.S,
    )
    out = re.sub(
        r'<br>\s*<img src="assets/hf-banner\.png"[^>]*>\s*',
        "",
        out,
        flags=re.S,
    )

    # 3. Update stale collection badge counts (27/29/31 -> 37) and 0.8B/2B/4B -> 0.8B-9B
    out = re.sub(r"HF_Collection-(?:27|29|31|33|35)_FP4_Models", "HF_Collection-37_FP4_Models", out)
    out = out.replace("IteraCoder_0.8B_%2F_2B_%2F_4B", "IteraCoder_0.8B_%E2%80%93_9B")
    out = out.replace("all **`27`** public FP4 checkpoints", "all **`37`** public FP4 checkpoints")

    # 4. Inject Hero Cover Banner inside top <div align="center">
    hero_block = (
        "<!-- ITERACOMPUTE_HERO_START -->\n"
        '<p align="center">\n'
        '  <a href="https://iteracompute.com/models/">\n'
        f'    <img src="assets/iteracompute-cover.png" alt="{short} — IteraCompute" width="100%" />\n'
        "  </a>\n"
        "</p>\n"
        "<!-- ITERACOMPUTE_HERO_END -->"
    )
    out = _insert_or_replace_marker_block(
        out,
        "<!-- ITERACOMPUTE_HERO_START -->",
        "<!-- ITERACOMPUTE_HERO_END -->",
        hero_block,
        [r'<div align="center">\s*'],
        insert_before=False,
    )

    # 5. Add clean API + IteraBot badges inside top badge cluster if not already present
    if "IteraBot-Desktop_AI_Assistant" not in out:
        api_badges = (
            "[![IteraCompute API](https://img.shields.io/badge/API-iteracompute.com-087DFF?style=flat-square)](https://iteracompute.com/models/)\n"
            "[![IteraBot Desktop](https://img.shields.io/badge/IteraBot-Desktop_AI_Assistant-10B981?style=flat-square)](https://iteracompute.com/harness/)"
        )
        # Insert right after the last shields.io badge line in the top div
        div_m = re.search(r'<div align="center">.*?</div>', out, flags=re.S)
        if div_m:
            div_txt = div_m.group(0)
            badge_matches = list(re.finditer(r"^\[!\[[^\]]+\]\(https://img\.shields\.io/badge/[^\n]+$", div_txt, flags=re.M))
            if badge_matches:
                last_b = badge_matches[-1]
                new_div = div_txt[: last_b.end()] + "\n" + api_badges + div_txt[last_b.end() :]
                out = out[: div_m.start()] + new_div + out[div_m.end() :]

    # 6. Embed Quantization Telemetry Chart if present
    if has_quant_chart:
        q_block = (
            "<!-- ITERACOMPUTE_QUANT_CHART_START -->\n"
            '<p align="center">\n'
            f'  <img src="assets/iteracompute-quant-chart.png" alt="{short} VRAM Compression & SQNR Telemetry" width="100%" />\n'
            "</p>\n"
            "<!-- ITERACOMPUTE_QUANT_CHART_END -->"
        )
        out = _insert_or_replace_marker_block(
            out,
            "<!-- ITERACOMPUTE_QUANT_CHART_START -->",
            "<!-- ITERACOMPUTE_QUANT_CHART_END -->",
            q_block,
            [
                r"^## Memory & Deployment Comparison[^\n]*$",
                r"^## Memory & Fidelity Summary[^\n]*$",
                r"^## Quantization Fidelity[^\n]*$",
                r"^## Memory & Quantization[^\n]*$",
                r"^## Key Highlights[^\n]*$",
            ],
            insert_before=False,
        )

    # 7. Embed Training / Eval Benchmark Chart if present
    if has_eval_chart:
        e_block = (
            "<!-- ITERACOMPUTE_EVAL_CHART_START -->\n"
            '<p align="center">\n'
            f'  <img src="assets/iteracompute-eval-chart.png" alt="{short} Training & 36-Task Deterministic Benchmark" width="100%" />\n'
            "</p>\n"
            "<!-- ITERACOMPUTE_EVAL_CHART_END -->"
        )
        out = _insert_or_replace_marker_block(
            out,
            "<!-- ITERACOMPUTE_EVAL_CHART_START -->",
            "<!-- ITERACOMPUTE_EVAL_CHART_END -->",
            e_block,
            [
                r"^## Measured Before-vs-After Benchmark[^\n]*$",
                r"^## Benchmark[^\n]*$",
                r"^## Release Family[^\n]*$",
            ],
            insert_before=False,
        )

    # 8. Embed Dataset Architecture Chart if present
    if has_dataset_chart:
        d_block = (
            "<!-- ITERACOMPUTE_DATASET_CHART_START -->\n"
            '<p align="center">\n'
            f'  <img src="assets/iteracompute-dataset-chart.png" alt="{short} Two-Stage SFT & ORPO Data Architecture" width="100%" />\n'
            "</p>\n"
            "<!-- ITERACOMPUTE_DATASET_CHART_END -->"
        )
        out = _insert_or_replace_marker_block(
            out,
            "<!-- ITERACOMPUTE_DATASET_CHART_START -->",
            "<!-- ITERACOMPUTE_DATASET_CHART_END -->",
            d_block,
            [r"^## Dataset Splits & Measured Statistics[^\n]*$"],
            insert_before=False,
        )

    # 9. Embed Flagship Ecosystem & Cross-Model Jump Block right before closing footer (or at bottom)
    eco_block = build_ecosystem_block(repo_id)
    out = _insert_or_replace_marker_block(
        out,
        "<!-- ITERACOMPUTE_ECOSYSTEM_START -->",
        "<!-- ITERACOMPUTE_ECOSYSTEM_END -->",
        eco_block,
        [r'\n---\s*\n+<div align="center">\s*\n+Maintained by'],
        insert_before=True,
    )

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--repo-type", default="model", choices=["model", "dataset"])
    parser.add_argument("--has-quant-chart", action="store_true")
    parser.add_argument("--has-eval-chart", action="store_true")
    parser.add_argument("--has-dataset-chart", action="store_true")
    args = parser.parse_args()

    raw = args.input.read_text(encoding="utf-8")
    upgraded = upgrade_readme_text(
        raw,
        repo_id=args.repo_id,
        repo_type=args.repo_type,
        has_quant_chart=args.has_quant_chart,
        has_eval_chart=args.has_eval_chart,
        has_dataset_chart=args.has_dataset_chart,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(upgraded, encoding="utf-8")
    print(f"UPGRADED {args.output} ({len(upgraded)} chars)")


if __name__ == "__main__":
    main()
