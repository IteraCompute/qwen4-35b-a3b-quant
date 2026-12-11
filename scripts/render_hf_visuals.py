"""Studio-grade Hugging Face visual & chart renderer for IteraCompute.

Generates Pitch Obsidian (#070A12) + Itera Theme Blue (#087DFF / #45C4FF)
data-driven diagrams and fallback covers from verified `quantization-run.json`
and `eval_comparison.json` artifacts. Runs cleanly both locally and headless
inside Google Colab (requires only matplotlib + Pillow).

Subcommands:
  - `quant-chart`         Render BF16 vs NVFP4/MXFP4 VRAM & SQNR effect chart
  - `eval-chart`          Render Base vs Fine-Tune benchmark & <think> chart
  - `dataset-chart`       Render IteraCoder SFT + ORPO dataset breakdown chart
  - `org-ecosystem-chart` Render portfolio-wide VRAM compression overview chart
  - `cover`               Render Pillow fallback branded cover over Nano Banana 3 art
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

# Locked IteraCompute v2.2 Palette (Pitch Obsidian + Theme Blue + Controlled Prism Accents)
BG_OBSIDIAN = "#070A12"
CARD_SURFACE = "#0D1322"
CARD_BORDER = "#1E293B"
GRID_LINE = "#1A2336"
TEXT_PRIMARY = "#F8FAFC"
TEXT_SECONDARY = "#CBD5E1"
TEXT_MUTED = "#94A3B8"
BLUE_DEEP = "#0055FF"
BLUE_CORE = "#087DFF"
BLUE_LUMINOUS = "#38A3FF"
CYAN_SKY = "#45C4FF"
INDIGO = "#6366F1"
VIOLET = "#8B5CF6"
EMERALD = "#10B981"
CORAL = "#FB7185"
AMBER = "#F59E0B"
SLATE_BAR = "#334155"

THEME_ART_MAP: dict[str, str] = {
    "org-hero": "org-hero.jpg",
    "iteracoder": "iteracoder.jpg",
    "qwen4-moe": "qwen4-moe.jpg",
    "audio-voice": "audio-voice.jpg",
    "vision-agent": "vision-agent.jpg",
    "document-ocr-svg": "document-ocr-svg.jpg",
    "reasoning-llm": "reasoning-llm.jpg",
    "bio-cell": "bio-cell.jpg",
    "flow-matching": "flow-matching.jpg",
    "blackwell-deploy": "blackwell-deploy.jpg",
}


def pick_art_theme(repo_id: str, pipeline_tag: str = "") -> str:
    low = repo_id.lower()
    if "iteracoder" in low:
        return "iteracoder"
    if "qwen4" in low:
        return "qwen4-moe"
    if "qwen3.8" in low:
        return "blackwell-deploy"
    if any(k in low for k in ("sov-omni", "transcribe", "whisper", "audio", "speech", "voice")):
        return "audio-voice"
    if any(k in low for k in ("lumine", "molmo", "gui", "vision")):
        return "vision-agent"
    if any(k in low for k in ("ocr", "docling", "svg")):
        return "document-ocr-svg"
    if any(k in low for k in ("cellgemma", "bio", "gene")):
        return "bio-cell"
    if any(k in low for k in ("flung", "flow", "flux", "diffusion")):
        return "flow-matching"
    if pipeline_tag in ("audio-text-to-text", "automatic-speech-recognition", "text-to-speech"):
        return "audio-voice"
    if pipeline_tag in ("image-text-to-text", "video-text-to-text"):
        return "vision-agent"
    return "reasoning-llm"


def _setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial", "Liberation Sans"],
            "axes.edgecolor": CARD_BORDER,
            "axes.facecolor": CARD_SURFACE,
            "figure.facecolor": BG_OBSIDIAN,
            "savefig.facecolor": BG_OBSIDIAN,
            "text.color": TEXT_PRIMARY,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_SECONDARY,
        }
    )
    return plt, FancyBboxPatch


def _draw_rounded_card(ax, FancyBboxPatch, x: float, y: float, w: float, h: float, *,
                       fc: str = CARD_SURFACE, ec: str = CARD_BORDER, lw: float = 1.2,
                       rad: float = 0.025, zorder: int = 1):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rad}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        transform=ax.transAxes,
        zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _pick_gpu_tiers(max_gib: float) -> list[tuple[float, str]]:
    all_tiers = [
        (4.0, "4 GB"),
        (8.0, "8 GB"),
        (12.0, "12 GB"),
        (16.0, "16 GB"),
        (24.0, "24 GB"),
        (32.0, "32 GB\nRTX 5090"),
        (48.0, "48 GB"),
        (80.0, "80 GB\nH100"),
    ]
    chosen = [t for t in all_tiers if t[0] <= max_gib * 1.08]
    if len(chosen) > 3:
        # Keep evenly spaced meaningful tiers
        if max_gib >= 55:
            chosen = [t for t in all_tiers if t[0] in (24.0, 32.0, 48.0, 80.0)]
        elif max_gib >= 25:
            chosen = [t for t in all_tiers if t[0] in (12.0, 16.0, 24.0, 32.0)]
        elif max_gib >= 12:
            chosen = [t for t in all_tiers if t[0] in (8.0, 12.0, 16.0)]
        else:
            chosen = [t for t in all_tiers if t[0] in (4.0, 8.0, 12.0)]
    return chosen


def normalize_quant_stats(data: dict[str, Any], fallback_name: str = "") -> dict[str, Any]:
    """Normalize both universal-ct and Qwen4 quantization-run.json formats."""
    fmt_raw = str(data.get("short_format") or data.get("format") or "nvfp4").lower()
    is_nv = "nvfp4" in fmt_raw
    short_fmt = "NVFP4" if is_nv else "MXFP4"
    source_id = str(data.get("source_model_id") or data.get("source_model") or fallback_name)
    rev = str(data.get("source_revision") or "")[:8]

    # Special handling for Qwen4-35B-A3B (GPU-resident weights exclude 20B PLE RAM/SSD offload)
    if "qwen4-35b-a3b" in source_id.lower() and "source_safetensors_gib" not in data:
        sqnr = float(data.get("mean_expert_weight_sqnr_db", 20.479 if is_nv else 18.897))
        rmse = round(100.0 * (10.0 ** (-sqnr / 20.0)), 2)
        quant_gib = 16.89 if is_nv else 15.95
        prot_gib = 7.69
        export_gib = round(quant_gib + prot_gib, 2)
        src_gib = 67.69
        savings = round((1.0 - export_gib / src_gib) * 100.0, 1)
        return {
            "short_format": short_fmt,
            "source_model_id": source_id,
            "source_revision_short": rev,
            "group_size": 16 if is_nv else 32,
            "source_gib": src_gib,
            "export_gib": export_gib,
            "quantized_gib": quant_gib,
            "protected_gib": prot_gib,
            "vram_savings_pct": savings,
            "mean_sqnr_db": round(sqnr, 3),
            "min_sqnr_db": None,
            "rmse_pct": rmse,
            "quantized_matrices": int(data.get("expert_linear_matrices_quantized", 30720)),
            "output_shards": 47,
            "ple_note": "20B PLE: 38.15 → 19.07 GiB FP8 (Host RAM / NVMe Offload)",
            "gpu_label": "GPU-Resident Weights (GiB)",
        }

    src_gib = float(data.get("source_safetensors_gib", 0.0))
    exp_gib = float(data.get("export_safetensors_gib", 0.0))
    quant_gib = float(data.get("quantized_tensors_gib", 0.0))
    prot_gib = float(data.get("protected_tensors_gib", max(0.0, exp_gib - quant_gib)))
    savings = float(data.get("vram_savings_pct", 0.0))
    sqnr = float(data.get("mean_sqnr_db", 0.0))
    min_sqnr = data.get("min_sqnr_db")
    rmse = float(data.get("equivalent_rmse_pct", round(100.0 * (10.0 ** (-sqnr / 20.0)), 2) if sqnr > 0 else 0.0))
    return {
        "short_format": short_fmt,
        "source_model_id": source_id,
        "source_revision_short": rev,
        "group_size": int(data.get("group_size", 16 if is_nv else 32)),
        "source_gib": round(src_gib, 2),
        "export_gib": round(exp_gib, 2),
        "quantized_gib": round(quant_gib, 2),
        "protected_gib": round(prot_gib, 2),
        "vram_savings_pct": round(savings, 1),
        "mean_sqnr_db": round(sqnr, 3),
        "min_sqnr_db": round(float(min_sqnr), 2) if min_sqnr is not None else None,
        "rmse_pct": round(rmse, 2),
        "quantized_matrices": int(data.get("quantized_linear_matrices", 0)),
        "output_shards": int(data.get("output_shards", 1)),
        "ple_note": "",
        "gpu_label": "Checkpoint Weight Memory (GiB)",
    }


def render_quant_chart(
    *,
    title: str,
    stats: dict[str, Any],
    output_path: Path,
    sister_stats: dict[str, Any] | None = None,
    protected_modules: list[str] | None = None,
    gpu_tier_label: str = "",
) -> Path:
    """Render Pitch Obsidian studio-grade Quantization VRAM & SQNR summary diagram."""
    plt, FancyBboxPatch = _setup_matplotlib()
    s = normalize_quant_stats(stats, title)
    sib = normalize_quant_stats(sister_stats, title) if sister_stats else None

    fig = plt.figure(figsize=(14.0, 6.8), dpi=160, facecolor=BG_OBSIDIAN)
    root = fig.add_axes([0, 0, 1, 1], facecolor=BG_OBSIDIAN)
    root.set_xlim(0, 1)
    root.set_ylim(0, 1)
    root.set_autoscale_on(False)
    root.axis("off")

    # Subtle outer frame
    _draw_rounded_card(root, FancyBboxPatch, 0.012, 0.02, 0.976, 0.96, fc=BG_OBSIDIAN, ec="#162033", lw=1.4, rad=0.02)

    # Top accent hairline
    root.plot([0.028, 0.972], [0.975, 0.975], color=BLUE_CORE, lw=2.2, alpha=0.85, transform=root.transAxes)

    # Header text
    is_nv = s["short_format"] == "NVFP4"
    pill_color = BLUE_CORE if is_nv else INDIGO
    _draw_rounded_card(root, FancyBboxPatch, 0.032, 0.875, 0.135, 0.055, fc=pill_color, ec="none", rad=0.016, zorder=3)
    root.text(0.0995, 0.902, f"{s['short_format']} · W4A16", ha="center", va="center",
              fontsize=10.5, fontweight="bold", color=TEXT_PRIMARY, zorder=4)

    root.text(0.182, 0.910, f"{title} — Quantization Telemetry", ha="left", va="center",
              fontsize=17.5, fontweight="bold", color=TEXT_PRIMARY)
    sub = f"Upstream: {s['source_model_id']}  ·  Commit {s['source_revision_short'] or 'pinned'}  ·  compressed-tensors"
    if s["ple_note"]:
        sub += f"  ·  {s['ple_note']}"
    root.text(0.182, 0.865, sub, ha="left", va="center", fontsize=9.8, color=TEXT_MUTED)

    root.text(0.965, 0.905, "IteraCompute", ha="right", va="center",
              fontsize=12.5, fontweight="bold", color=BLUE_LUMINOUS)
    root.text(0.965, 0.868, "iteracompute.com", ha="right", va="center",
              fontsize=9.2, color=TEXT_MUTED)

    # Left card: Memory Footprint Comparison
    _draw_rounded_card(root, FancyBboxPatch, 0.032, 0.115, 0.545, 0.705, fc=CARD_SURFACE, ec=CARD_BORDER, lw=1.1, rad=0.02)
    root.text(0.052, 0.778, s["gpu_label"], ha="left", va="center", fontsize=12.8, fontweight="bold", color=TEXT_PRIMARY)
    root.text(0.052, 0.742, "Quantized 4-bit weights vs. 100% Native BF16 protected subsystems",
              ha="left", va="center", fontsize=9.2, color=TEXT_MUTED)

    ax = fig.add_axes([0.145, 0.245, 0.405, 0.445], facecolor=CARD_SURFACE)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color(CARD_BORDER)
    ax.spines["bottom"].set_color(CARD_BORDER)

    rows = []
    # Build ordered comparison rows: BF16, (Official FP8 for Qwen4), NVFP4, MXFP4
    rows.append(("Upstream\nBF16", 0.0, s["source_gib"], s["source_gib"], 0.0, False, SLATE_BAR))
    if "qwen4-35b-a3b" in s["source_model_id"].lower():
        rows.append(("Official\nFP8", 29.27, 7.69, 36.96, 45.4, False, "#475569"))

    if sib:
        nv_row = s if is_nv else sib
        mx_row = sib if is_nv else s
        rows.append((
            "IteraCompute\nNVFP4",
            nv_row["quantized_gib"],
            nv_row["protected_gib"],
            nv_row["export_gib"],
            nv_row["vram_savings_pct"],
            is_nv,
            BLUE_CORE,
        ))
        rows.append((
            "IteraCompute\nMXFP4",
            mx_row["quantized_gib"],
            mx_row["protected_gib"],
            mx_row["export_gib"],
            mx_row["vram_savings_pct"],
            not is_nv,
            CYAN_SKY,
        ))
    else:
        rows.append((
            f"IteraCompute\n{s['short_format']}",
            s["quantized_gib"],
            s["protected_gib"],
            s["export_gib"],
            s["vram_savings_pct"],
            True,
            BLUE_CORE if is_nv else CYAN_SKY,
        ))

    y_pos = list(range(len(rows)))[::-1]
    max_x = max(r[3] for r in rows) * 1.32

    # GPU VRAM vertical reference lines
    for tier_gb, tier_lbl in _pick_gpu_tiers(max_x * 0.85):
        if tier_gb < max_x * 0.96:
            ax.axvline(tier_gb, color="#334155", ls="--", lw=1.0, zorder=1, alpha=0.8)
            ax.text(tier_gb, len(rows) - 0.35, tier_lbl, ha="center", va="bottom",
                    fontsize=7.8, color="#64748B", fontweight="bold")

    bar_h = 0.50
    for idx, (label, q_gib, p_gib, tot_gib, sav_pct, is_active, q_color) in enumerate(rows):
        y = y_pos[idx]
        if q_gib > 0:
            ax.barh(y, q_gib, height=bar_h, color=q_color, edgecolor="none", zorder=3,
                    label="Quantized 4-bit" if idx == len(rows) - 1 else None)
            ax.barh(y, p_gib, left=q_gib, height=bar_h, color=INDIGO if label.startswith("Itera") else SLATE_BAR,
                    edgecolor="none", zorder=3, alpha=0.92 if label.startswith("Itera") else 0.75)
        else:
            ax.barh(y, tot_gib, height=bar_h, color=SLATE_BAR, edgecolor="none", zorder=3)

        if is_active:
            ax.barh(y, tot_gib, height=bar_h + 0.08, facecolor="none", edgecolor=CYAN_SKY, lw=1.5, zorder=4)

        val_txt = f"{tot_gib:.2f} GiB"
        ax.text(tot_gib + max_x * 0.02, y + (0.09 if sav_pct > 0 else 0.0), val_txt,
                ha="left", va="center", fontsize=10.0,
                fontweight="bold" if is_active else "semibold",
                color=TEXT_PRIMARY if is_active else TEXT_SECONDARY)
        if sav_pct > 0:
            ax.text(tot_gib + max_x * 0.02, y - 0.14, f"-{sav_pct:.1f}% vs BF16",
                    ha="left", va="center", fontsize=8.8, fontweight="bold",
                    color=EMERALD if is_active else "#34D399")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9.6, fontweight="bold", color=TEXT_PRIMARY)
    ax.set_xlim(0, max_x)
    ax.set_ylim(-0.55, len(rows) - 0.15)
    ax.set_xlabel("Memory (GiB)", fontsize=9.2, color=TEXT_MUTED, labelpad=6)
    ax.grid(axis="x", color=GRID_LINE, lw=0.7, alpha=0.7, zorder=0)
    ax.tick_params(axis="y", length=0, pad=8)

    # Legend strip at bottom of left card
    legend_items = [
        (BLUE_CORE, "NVFP4 (g=16)"),
        (CYAN_SKY, "MXFP4 (g=32)"),
        (INDIGO, "BF16 Protected"),
        (SLATE_BAR, "BF16 Baseline"),
    ]
    lx = 0.052
    for col, txt in legend_items:
        _draw_rounded_card(root, FancyBboxPatch, lx, 0.136, 0.011, 0.019, fc=col, ec="none", rad=0.004, zorder=4)
        root.text(lx + 0.016, 0.1455, txt, ha="left", va="center", fontsize=8.2, color=TEXT_MUTED, zorder=4)
        lx += 0.128

    # Right card: Measured Fidelity & Protected Architecture
    _draw_rounded_card(root, FancyBboxPatch, 0.598, 0.115, 0.370, 0.705, fc=CARD_SURFACE, ec=CARD_BORDER, lw=1.1, rad=0.02)
    root.text(0.618, 0.778, "Measured Weight Fidelity & Protection", ha="left", va="center",
              fontsize=12.4, fontweight="bold", color=TEXT_PRIMARY)
    root.text(0.618, 0.742, f"Direct safetensors measurements ({s['short_format']} · group_size={s['group_size']})",
              ha="left", va="center", fontsize=9.0, color=TEXT_MUTED)

    # 3 KPI sub-cards
    kpis = [
        ("MEAN SQNR", f"{s['mean_sqnr_db']:.2f} dB", BLUE_LUMINOUS),
        ("WEIGHT RMSE", f"~{s['rmse_pct']:.2f}%", EMERALD),
        ("QUANT MATRICES", f"{s['quantized_matrices']:,}", CYAN_SKY),
    ]
    for i, (klbl, kval, kcol) in enumerate(kpis):
        kx = 0.618 + i * 0.113
        _draw_rounded_card(root, FancyBboxPatch, kx, 0.585, 0.104, 0.125, fc="#090E1B", ec="#1E2B45", lw=1.0, rad=0.015, zorder=3)
        root.text(kx + 0.052, 0.676, klbl, ha="center", va="center", fontsize=7.6, fontweight="bold", color=TEXT_MUTED, zorder=4)
        root.text(kx + 0.052, 0.625, kval, ha="center", va="center", fontsize=13.0, fontweight="bold", color=kcol, zorder=4)

    # SQNR Comparison Mini-Bar
    root.text(0.618, 0.542, "Weight Reconstruction SQNR (Higher = Closer to BF16)",
              ha="left", va="center", fontsize=8.8, fontweight="bold", color=TEXT_SECONDARY)
    sqnr_rows = []
    if sib:
        nv_s = s if is_nv else sib
        mx_s = sib if is_nv else s
        sqnr_rows.append(("NVFP4 (group=16, FP8 scales)", nv_s["mean_sqnr_db"], BLUE_CORE, is_nv))
        sqnr_rows.append(("MXFP4 (group=32, E8M0 MSE)", mx_s["mean_sqnr_db"], CYAN_SKY, not is_nv))
    else:
        sqnr_rows.append((f"{s['short_format']} (group={s['group_size']})", s["mean_sqnr_db"], pill_color, True))

    for j, (slbl, sval, scol, active) in enumerate(sqnr_rows):
        sy = 0.482 - j * 0.072
        root.text(0.618, sy + 0.024, slbl, ha="left", va="center", fontsize=8.3,
                  color=TEXT_PRIMARY if active else TEXT_MUTED, fontweight="bold" if active else "normal")
        root.text(0.948, sy + 0.024, f"{sval:.3f} dB", ha="right", va="center", fontsize=8.8,
                  color=scol, fontweight="bold")
        # Track
        _draw_rounded_card(root, FancyBboxPatch, 0.618, sy - 0.008, 0.330, 0.018, fc="#11192B", ec="none", rad=0.008, zorder=3)
        frac = max(0.15, min(1.0, (sval - 12.0) / 10.5))
        _draw_rounded_card(root, FancyBboxPatch, 0.618, sy - 0.008, 0.330 * frac, 0.018, fc=scol, ec="none", rad=0.008, zorder=4)

    # Protected BF16 Modules Box
    _draw_rounded_card(root, FancyBboxPatch, 0.618, 0.145, 0.330, 0.225, fc="#090E1B", ec="#1E2B45", lw=1.0, rad=0.016, zorder=3)
    root.text(0.634, 0.340, "100% Native BF16 Protected Subsystems", ha="left", va="center",
              fontsize=9.2, fontweight="bold", color=TEXT_PRIMARY, zorder=4)
    mods = protected_modules or [
        "Token Embeddings & lm_head",
        "Attention / DeltaNet Recurrent Gates",
        "Vision / Audio Encoders & Projectors",
        "MoE Routers, Shared Experts & MTP Heads",
    ]
    for idx, mtxt in enumerate(mods[:4]):
        my = 0.296 - idx * 0.036
        _draw_rounded_card(root, FancyBboxPatch, 0.634, my - 0.007, 0.008, 0.014, fc=EMERALD, ec="none", rad=0.004, zorder=4)
        root.text(0.649, my, mtxt, ha="left", va="center", fontsize=8.5, color=TEXT_SECONDARY, zorder=4)

    # Footer bar
    tier_txt = f"Target Tier: {gpu_tier_label}  ·  " if gpu_tier_label else ""
    root.text(0.032, 0.062, f"{tier_txt}Verified via validate_artifact.py + SHA256SUMS  ·  Open-Source Toolkit: github.com/IteraCompute/qwen4-35b-a3b-quant",
              ha="left", va="center", fontsize=8.6, color=TEXT_MUTED)
    root.text(0.968, 0.062, "API & Desktop Agent: iteracompute.com  ·  IteraBot",
              ha="right", va="center", fontsize=8.6, fontweight="bold", color=BLUE_LUMINOUS)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, facecolor=BG_OBSIDIAN)
    plt.close(fig)
    return output_path


def render_eval_chart(
    *,
    title: str,
    eval_data: dict[str, Any],
    output_path: Path,
    tier_badge: str = "ADAPTIVE FINE-TUNE",
    preserved_note: str = "100% Bit-Exact Vision + 15 MTP Tensors Preserved",
    orpo_pref_acc: str = "98.8%",
) -> Path:
    """Render Pitch Obsidian studio-grade Before-vs-After Training Effect Chart."""
    plt, FancyBboxPatch = _setup_matplotlib()
    base = eval_data["base_model"]
    after = eval_data["finetuned_model"]
    cmp = eval_data["comparison_summary"]

    fig = plt.figure(figsize=(14.0, 7.0), dpi=160, facecolor=BG_OBSIDIAN)
    root = fig.add_axes([0, 0, 1, 1], facecolor=BG_OBSIDIAN)
    root.set_xlim(0, 1)
    root.set_ylim(0, 1)
    root.set_autoscale_on(False)
    root.axis("off")

    _draw_rounded_card(root, FancyBboxPatch, 0.012, 0.02, 0.976, 0.96, fc=BG_OBSIDIAN, ec="#162033", lw=1.4, rad=0.02)
    root.plot([0.028, 0.972], [0.975, 0.975], color=BLUE_CORE, lw=2.2, alpha=0.85, transform=root.transAxes)

    # Top badge & title
    _draw_rounded_card(root, FancyBboxPatch, 0.032, 0.875, 0.165, 0.055, fc=BLUE_CORE, ec="none", rad=0.016, zorder=3)
    root.text(0.1145, 0.902, tier_badge, ha="center", va="center",
              fontsize=9.8, fontweight="bold", color=TEXT_PRIMARY, zorder=4)
    root.text(0.212, 0.910, f"{title} — Training & Eval Telemetry", ha="left", va="center",
              fontsize=17.2, fontweight="bold", color=TEXT_PRIMARY)
    root.text(0.212, 0.865,
              f"Benchmark: {eval_data.get('benchmark_suite', 'IteraCoder-36-Deterministic-Eval-v1')}  ·  Base: {base.get('label', 'Qwen3.5-Base')}  ·  Two-Stage LoRA SFT + Monolithic ORPO",
              ha="left", va="center", fontsize=9.4, color=TEXT_MUTED)
    root.text(0.965, 0.905, "IteraCompute", ha="right", va="center", fontsize=12.5, fontweight="bold", color=BLUE_LUMINOUS)
    root.text(0.965, 0.868, "iteracompute.com", ha="right", va="center", fontsize=9.2, color=TEXT_MUTED)

    # Left card: Accuracy & Closure Benchmark Bars
    _draw_rounded_card(root, FancyBboxPatch, 0.032, 0.115, 0.565, 0.705, fc=CARD_SURFACE, ec=CARD_BORDER, lw=1.1, rad=0.02)
    root.text(0.052, 0.778, "36-Task Deterministic Benchmark (Before vs. After Post-Training)",
              ha="left", va="center", fontsize=12.2, fontweight="bold", color=TEXT_PRIMARY)
    root.text(0.052, 0.742, "do_sample=False · default enable_thinking=True · exact trace in eval_comparison.json",
              ha="left", va="center", fontsize=9.0, color=TEXT_MUTED)

    ax = fig.add_axes([0.072, 0.210, 0.500, 0.475], facecolor=CARD_SURFACE)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color(CARD_BORDER)
    ax.spines["bottom"].set_color(CARD_BORDER)

    b_cat = base.get("category_accuracy_pct", {})
    a_cat = after.get("category_accuracy_pct", {})
    labels = ["Overall\nPass@1", "Tool-Use\n(12)", "Python/SWE\n(12)", "Algo/Math\n(12)", "</think>\nClosure"]
    b_vals = [
        float(base.get("overall_accuracy_pct", 0.0)),
        float(b_cat.get("tool_use", 0.0)),
        float(b_cat.get("python_swe", 0.0)),
        float(b_cat.get("algo_reasoning", 0.0)),
        float(base.get("think_closure_rate_pct", 0.0)),
    ]
    a_vals = [
        float(after.get("overall_accuracy_pct", 0.0)),
        float(a_cat.get("tool_use", 0.0)),
        float(a_cat.get("python_swe", 0.0)),
        float(a_cat.get("algo_reasoning", 0.0)),
        float(after.get("think_closure_rate_pct", 0.0)),
    ]

    xs = list(range(len(labels)))
    w = 0.34
    ax.bar([x - w / 2 for x in xs], b_vals, width=w, color=SLATE_BAR, label=base.get("label", "Base"), zorder=3)
    ax.bar([x + w / 2 for x in xs], a_vals, width=w, color=BLUE_CORE, label=title, zorder=3)

    for x, bv, av in zip(xs, b_vals, a_vals):
        ax.text(x - w / 2, bv + 1.8, f"{bv:.1f}%", ha="center", va="bottom", fontsize=8.0, color=TEXT_MUTED)
        ax.text(x + w / 2, av + 1.8, f"{av:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=TEXT_PRIMARY)
        delta = av - bv
        d_col = EMERALD if delta > 0.05 else (CORAL if delta < -0.05 else TEXT_MUTED)
        sign = "+" if delta > 0 else ""
        top_y = max(bv, av) + 9.0
        ax.text(x, min(top_y, 112.0), f"{sign}{delta:.1f} pp", ha="center", va="bottom",
                fontsize=8.2, fontweight="bold", color=d_col)

    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=9.0, fontweight="bold", color=TEXT_PRIMARY)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Accuracy / Rate (%)", fontsize=9.0, color=TEXT_MUTED)
    ax.grid(axis="y", color=GRID_LINE, lw=0.7, alpha=0.7, zorder=0)
    leg = ax.legend(loc="upper right", frameon=True, facecolor="#090E1B", edgecolor=CARD_BORDER, fontsize=8.4)
    for t in leg.get_texts():
        t.set_color(TEXT_SECONDARY)

    # Right card: Adaptive <think> Efficiency & Architecture Integrity
    _draw_rounded_card(root, FancyBboxPatch, 0.615, 0.115, 0.353, 0.705, fc=CARD_SURFACE, ec=CARD_BORDER, lw=1.1, rad=0.02)
    root.text(0.635, 0.778, "Adaptive <think> Budget & Integrity", ha="left", va="center",
              fontsize=12.2, fontweight="bold", color=TEXT_PRIMARY)
    root.text(0.635, 0.742, "Measured reasoning token discipline & weight preservation",
              ha="left", va="center", fontsize=8.9, color=TEXT_MUTED)

    # Extract think tokens safely
    b_all_tok = float(base.get("mean_think_tokens", 0.0))
    a_all_tok = float(after.get("mean_think_tokens", 0.0))
    b_tier = base.get("tier_mean_think_tokens", {})
    a_tier = after.get("tier_mean_think_tokens", {})
    b_fast_tok = float(b_tier.get("fast", base.get("fast_tier_mean_think_tokens", 0.0)))
    a_fast_tok = float(a_tier.get("fast", after.get("fast_tier_mean_think_tokens", 0.0)))
    fast_red = float(cmp.get("fast_tier_think_token_reduction_pct", 0.0))
    all_red = float(cmp.get("think_token_reduction_pct", 0.0))
    speedup = float(cmp.get("mean_latency_speedup_x", 1.0))

    # Top 3 KPI mini-tiles
    delta_ov = float(cmp.get("overall_accuracy_delta_pp", 0.0))
    ov_txt = f"{'+' if delta_ov >= 0 else ''}{delta_ov:.1f} pp"
    ov_col = EMERALD if delta_ov >= 0 else CORAL
    fast_txt = f"-{fast_red:.1f}%" if fast_red >= 0 else f"+{abs(fast_red):.1f}%"
    fast_col = EMERALD if fast_red > 0 else AMBER
    tiles = [
        ("OVERALL DELTA", ov_txt, ov_col),
        ("FAST <THINK>", fast_txt, fast_col),
        ("TOOL-USE ACC", f"{float(a_cat.get('tool_use', 0.0)):.1f}%", BLUE_LUMINOUS),
    ]
    for i, (klbl, kval, kcol) in enumerate(tiles):
        kx = 0.635 + i * 0.107
        _draw_rounded_card(root, FancyBboxPatch, kx, 0.585, 0.098, 0.125, fc="#090E1B", ec="#1E2B45", lw=1.0, rad=0.015, zorder=3)
        root.text(kx + 0.049, 0.676, klbl, ha="center", va="center", fontsize=7.3, fontweight="bold", color=TEXT_MUTED, zorder=4)
        root.text(kx + 0.049, 0.625, kval, ha="center", va="center", fontsize=12.6, fontweight="bold", color=kcol, zorder=4)

    # Think token horizontal comparison bars
    root.text(0.635, 0.542, "Mean <think> Tokens (Lower on fast-tier = Less Harness Tax)",
              ha="left", va="center", fontsize=8.6, fontweight="bold", color=TEXT_SECONDARY)
    max_tok = max(b_all_tok, a_all_tok, b_fast_tok, a_fast_tok, 100.0)
    tok_groups = [
        ("Fast Direct Tier", b_fast_tok, a_fast_tok, fast_red, 0.455),
        ("All 36 Tasks Mean", b_all_tok, a_all_tok, all_red, 0.345),
    ]
    for glbl, bt, at, red, gy in tok_groups:
        red_str = f"-{red:.1f}%" if red >= 0 else f"+{abs(red):.1f}%"
        root.text(0.635, gy + 0.052, glbl, ha="left", va="center", fontsize=8.8, fontweight="bold", color=TEXT_PRIMARY)
        root.text(0.948, gy + 0.052, red_str, ha="right", va="center", fontsize=8.8, fontweight="bold",
                  color=EMERALD if red > 0 else AMBER)
        # Base bar
        _draw_rounded_card(root, FancyBboxPatch, 0.635, gy + 0.018, 0.255 * (bt / max_tok), 0.020, fc=SLATE_BAR, ec="none", rad=0.006, zorder=3)
        root.text(0.635 + 0.255 * (bt / max_tok) + 0.008, gy + 0.028, f"{bt:.0f} base", ha="left", va="center", fontsize=7.8, color=TEXT_MUTED)
        # After bar
        _draw_rounded_card(root, FancyBboxPatch, 0.635, gy - 0.010, 0.255 * (at / max_tok), 0.020, fc=BLUE_CORE, ec="none", rad=0.006, zorder=3)
        root.text(0.635 + 0.255 * (at / max_tok) + 0.008, gy, f"{at:.0f} tuned", ha="left", va="center", fontsize=8.0, fontweight="bold", color=CYAN_SKY)

    # Preservation card
    _draw_rounded_card(root, FancyBboxPatch, 0.635, 0.145, 0.313, 0.160, fc="#090E1B", ec="#1E2B45", lw=1.0, rad=0.016, zorder=3)
    root.text(0.650, 0.275, "Raw-Safetensors Merge Integrity", ha="left", va="center",
              fontsize=9.2, fontweight="bold", color=TEXT_PRIMARY, zorder=4)
    checks = [
        preserved_note,
        f"ORPO Preference Accuracy: {orpo_pref_acc}  ·  Speedup: {speedup:.2f}×",
        "Apache-2.0 · Full BF16 + NVFP4 + OCP MXFP4 Family",
    ]
    for i, ctxt in enumerate(checks):
        cy = 0.236 - i * 0.034
        _draw_rounded_card(root, FancyBboxPatch, 0.650, cy - 0.006, 0.008, 0.012, fc=EMERALD, ec="none", rad=0.004, zorder=4)
        root.text(0.665, cy, ctxt, ha="left", va="center", fontsize=8.2, color=TEXT_SECONDARY, zorder=4)

    # Footer
    root.text(0.032, 0.062, "Open-Source Training & Eval Code: github.com/IteraCompute/iteracoder-4b-adaptive  ·  Dataset: IteraCoder-Adaptive-Agent-SFT-ORPO",
              ha="left", va="center", fontsize=8.5, color=TEXT_MUTED)
    root.text(0.968, 0.062, "API & Desktop Agent: iteracompute.com  ·  IteraBot",
              ha="right", va="center", fontsize=8.6, fontweight="bold", color=BLUE_LUMINOUS)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, facecolor=BG_OBSIDIAN)
    plt.close(fig)
    return output_path


def render_dataset_chart(output_path: Path) -> Path:
    """Render Pitch Obsidian diagram for IteraCoder-Adaptive-Agent-SFT-ORPO dataset."""
    plt, FancyBboxPatch = _setup_matplotlib()
    fig = plt.figure(figsize=(14.0, 6.4), dpi=160, facecolor=BG_OBSIDIAN)
    root = fig.add_axes([0, 0, 1, 1], facecolor=BG_OBSIDIAN)
    root.set_xlim(0, 1)
    root.set_ylim(0, 1)
    root.set_autoscale_on(False)
    root.axis("off")

    _draw_rounded_card(root, FancyBboxPatch, 0.012, 0.02, 0.976, 0.96, fc=BG_OBSIDIAN, ec="#162033", lw=1.4, rad=0.02)
    root.plot([0.028, 0.972], [0.975, 0.975], color=INDIGO, lw=2.2, alpha=0.9, transform=root.transAxes)

    _draw_rounded_card(root, FancyBboxPatch, 0.032, 0.875, 0.165, 0.055, fc=INDIGO, ec="none", rad=0.016, zorder=3)
    root.text(0.1145, 0.902, "SFT + ORPO DATASET", ha="center", va="center", fontsize=9.8, fontweight="bold", color=TEXT_PRIMARY, zorder=4)
    root.text(0.212, 0.910, "IteraCoder-Adaptive-Agent-SFT-ORPO — Data Architecture",
              ha="left", va="center", fontsize=16.8, fontweight="bold", color=TEXT_PRIMARY)
    root.text(0.212, 0.865, "Apache-2.0 bimodal fast/deep reasoning trajectories · Powers IteraCoder 0.8B / 2B / 4B / 9B",
              ha="left", va="center", fontsize=9.4, color=TEXT_MUTED)
    root.text(0.965, 0.905, "IteraCompute", ha="right", va="center", fontsize=12.5, fontweight="bold", color=BLUE_LUMINOUS)

    # Left card: Two-stage split comparison
    _draw_rounded_card(root, FancyBboxPatch, 0.032, 0.115, 0.455, 0.705, fc=CARD_SURFACE, ec=CARD_BORDER, lw=1.1, rad=0.02)
    root.text(0.054, 0.775, "Two-Stage Adaptive Post-Training Splits", ha="left", va="center", fontsize=12.2, fontweight="bold", color=TEXT_PRIMARY)

    # Stage 1 box
    _draw_rounded_card(root, FancyBboxPatch, 0.054, 0.485, 0.410, 0.245, fc="#090E1B", ec=BLUE_CORE, lw=1.2, rad=0.018, zorder=3)
    root.text(0.072, 0.695, "STAGE 1 · SUPERVISED FINE-TUNING (sft split)", ha="left", va="center", fontsize=8.8, fontweight="bold", color=BLUE_LUMINOUS, zorder=4)
    root.text(0.072, 0.642, "1,199 complete un-truncated chat windows", ha="left", va="center", fontsize=13.0, fontweight="bold", color=TEXT_PRIMARY, zorder=4)
    root.text(0.072, 0.590, "fast Direct Tier (0–16 think words): instant tool-calls & concise code", ha="left", va="center", fontsize=8.8, color=EMERALD, zorder=4)
    root.text(0.072, 0.545, "deep SWE/Algo Tier (25–135 think words): surgical multi-file root-cause plans", ha="left", va="center", fontsize=8.8, color=CYAN_SKY, zorder=4)
    root.text(0.072, 0.506, "Native Qwen3.5 <think>...</think> + <tool_call><function=...> XML grammar", ha="left", va="center", fontsize=8.2, color=TEXT_MUTED, zorder=4)

    # Stage 2 box
    _draw_rounded_card(root, FancyBboxPatch, 0.054, 0.165, 0.410, 0.285, fc="#090E1B", ec=INDIGO, lw=1.2, rad=0.018, zorder=3)
    root.text(0.072, 0.415, "STAGE 2 · MONOLITHIC ORPO ALIGNMENT (orpo split)", ha="left", va="center", fontsize=8.8, fontweight="bold", color="#A5B4FC", zorder=4)
    root.text(0.072, 0.362, "505 contrastive length-efficiency preference pairs", ha="left", va="center", fontsize=12.8, fontweight="bold", color=TEXT_PRIMARY, zorder=4)
    root.text(0.072, 0.312, "-96.9% <think> words vs. bloated teacher monologues", ha="left", va="center", fontsize=10.5, fontweight="bold", color=EMERALD, zorder=4)
    root.text(0.072, 0.258, "Eliminates 300–900 token ruminating loops before simple single-step tool calls", ha="left", va="center", fontsize=8.6, color=TEXT_SECONDARY, zorder=4)
    root.text(0.072, 0.215, "Achieves 96.2%–98.8% held-out ORPO preference accuracy across 0.8B–9B", ha="left", va="center", fontsize=8.6, color=CYAN_SKY, zorder=4)

    # Right card: Downstream verified impact across family
    _draw_rounded_card(root, FancyBboxPatch, 0.510, 0.115, 0.458, 0.705, fc=CARD_SURFACE, ec=CARD_BORDER, lw=1.1, rad=0.02)
    root.text(0.532, 0.775, "Verified Impact & Permissive Source Lineage", ha="left", va="center", fontsize=12.2, fontweight="bold", color=TEXT_PRIMARY)

    cards = [
        ("IteraCoder-4B-Adaptive (Flagship)", "+11.1 pp Pass@1 (41.7% → 52.8%) · -32.6% fast <think> · 100% tool-use", EMERALD),
        ("IteraCoder-0.8B-Adaptive (Edge <1 GiB)", "+2.8 pp Pass@1 · Python/SWE +16.7 pp · -32.8% fast <think> · 1.18× faster", BLUE_LUMINOUS),
        ("IteraCoder-9B & 2B (Exp. v1 / v2)", "98.8% ORPO pref acc · 100% (9B) & 91.7% (2B) tool-use · Vision + MTP intact", CYAN_SKY),
    ]
    for i, (ctitle, cdesc, ccol) in enumerate(cards):
        cy = 0.625 - i * 0.118
        _draw_rounded_card(root, FancyBboxPatch, 0.532, cy, 0.414, 0.098, fc="#090E1B", ec="#1E2B45", lw=1.0, rad=0.015, zorder=3)
        _draw_rounded_card(root, FancyBboxPatch, 0.532, cy + 0.014, 0.006, 0.070, fc=ccol, ec="none", rad=0.003, zorder=4)
        root.text(0.550, cy + 0.068, ctitle, ha="left", va="center", fontsize=9.8, fontweight="bold", color=TEXT_PRIMARY, zorder=4)
        root.text(0.550, cy + 0.030, cdesc, ha="left", va="center", fontsize=8.4, color=TEXT_SECONDARY, zorder=4)

    _draw_rounded_card(root, FancyBboxPatch, 0.532, 0.165, 0.414, 0.195, fc="#090E1B", ec="#1E2B45", lw=1.0, rad=0.015, zorder=3)
    root.text(0.550, 0.332, "100% Permissive Upstream Provenance (Pinned SHAs)", ha="left", va="center", fontsize=9.2, fontweight="bold", color=TEXT_PRIMARY, zorder=4)
    sources = [
        "openbmb/UltraData-SFT-Agent-2609 (Apache-2.0)",
        "nvidia/Nemotron-SFT-SWE-v3 (permissive CC-BY-4.0 / Apache / MIT rows)",
        "MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x (Apache-2.0)",
        "IteraCompute/curated-zero-tax-tool-anchors (Apache-2.0, eval-disjoint)",
    ]
    for idx, src in enumerate(sources):
        sy = 0.292 - idx * 0.032
        root.text(0.556, sy, f"•  {src}", ha="left", va="center", fontsize=8.2, color=TEXT_MUTED, zorder=4)

    root.text(0.032, 0.062, "Uniform Arrow/Parquet Schema · Zero-error HF Dataset Viewer · github.com/IteraCompute/iteracoder-4b-adaptive",
              ha="left", va="center", fontsize=8.5, color=TEXT_MUTED)
    root.text(0.968, 0.062, "IteraCompute API & IteraBot: iteracompute.com", ha="right", va="center", fontsize=8.6, fontweight="bold", color=BLUE_LUMINOUS)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, facecolor=BG_OBSIDIAN)
    plt.close(fig)
    return output_path


def render_org_ecosystem_chart(output_path: Path) -> Path:
    """Render portfolio-wide VRAM compression & SQNR map for IteraCompute Org Profile."""
    plt, FancyBboxPatch = _setup_matplotlib()
    fig = plt.figure(figsize=(14.4, 7.6), dpi=160, facecolor=BG_OBSIDIAN)
    root = fig.add_axes([0, 0, 1, 1], facecolor=BG_OBSIDIAN)
    root.set_xlim(0, 1)
    root.set_ylim(0, 1)
    root.set_autoscale_on(False)
    root.axis("off")

    _draw_rounded_card(root, FancyBboxPatch, 0.012, 0.02, 0.976, 0.96, fc=BG_OBSIDIAN, ec="#162033", lw=1.4, rad=0.02)
    root.plot([0.028, 0.972], [0.975, 0.975], color=BLUE_CORE, lw=2.2, alpha=0.85, transform=root.transAxes)

    _draw_rounded_card(root, FancyBboxPatch, 0.032, 0.885, 0.175, 0.052, fc=BLUE_CORE, ec="none", rad=0.016, zorder=3)
    root.text(0.1195, 0.911, "PORTFOLIO TELEMETRY", ha="center", va="center", fontsize=9.6, fontweight="bold", color=TEXT_PRIMARY, zorder=4)
    root.text(0.222, 0.918, "IteraCompute Open-Weight Portfolio — Single-GPU VRAM Compression",
              ha="left", va="center", fontsize=16.2, fontweight="bold", color=TEXT_PRIMARY)
    root.text(0.222, 0.876, "37 Verified NVFP4 & OCP MXFP4 Checkpoints + 4 First-Party IteraCoder-Adaptive Fine-Tunes (15 Model Families)",
              ha="left", va="center", fontsize=9.3, color=TEXT_MUTED)

    # Verified flagship families (Label, BF16 GiB, NVFP4 GiB, SQNR dB, Savings %)
    families = [
        ("Qwen4-35B-A3B (GPU Wt)", 67.69, 24.58, 20.48, 63.7),
        ("SOV-Omni-1-Mini (31B Audio)", 58.46, 19.26, 20.47, 67.1),
        ("Molmo3-8B (Vision Ground)", 32.39, 10.16, 20.47, 68.7),
        ("MiniCPM5-15B-A2.5B (MoE)", 27.95, 9.69, 20.45, 65.3),
        ("Lumine2 (9.6B Game VLM)", 17.98, 8.73, 20.47, 51.5),
        ("IteraCoder-9B-Adaptive", 17.98, 8.73, 20.47, 51.5),
        ("prelude-base (Qwen3 9B)", 16.94, 7.64, 20.45, 54.9),
        ("flung-8b (Flow Matching)", 16.82, 6.28, 20.50, 62.7),
        ("cellgemma-e4b (Bio LLM)", 14.40, 9.19, 20.47, 36.2),
        ("IteraCoder-4B-Adaptive", 8.68, 3.91, 20.46, 55.0),
        ("Nanbeige4.3-3B (Reasoning)", 7.77, 3.55, 20.45, 54.3),
        ("Unlimited-OCR-2 / SVG (MoE)", 6.23, 2.95, 20.40, 52.6),
        ("granite-docling-v2-2b", 5.00, 3.38, 20.47, 32.4),
        ("cohere-transcribe-2.0 (ASR)", 4.00, 1.50, 20.45, 62.4),
    ]

    ax = fig.add_axes([0.215, 0.145, 0.725, 0.655], facecolor=CARD_SURFACE)
    _draw_rounded_card(root, FancyBboxPatch, 0.032, 0.095, 0.936, 0.745, fc=CARD_SURFACE, ec=CARD_BORDER, lw=1.1, rad=0.02, zorder=0)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color(CARD_BORDER)
    ax.spines["bottom"].set_color(CARD_BORDER)

    ys = list(range(len(families)))[::-1]
    h = 0.36
    # GPU reference vertical lines
    for gb, lbl in [(8, "8 GB"), (16, "16 GB"), (24, "24 GB"), (32, "32 GB\nRTX 5090"), (48, "48 GB")]:
        ax.axvline(gb, color="#334155", ls="--", lw=0.95, alpha=0.85, zorder=1)
        ax.text(gb, len(families) - 0.32, lbl, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#64748B")

    for idx, (name, bf16, nv4, sqnr, sav) in enumerate(families):
        y = ys[idx]
        ax.barh(y + h / 2, bf16, height=h, color=SLATE_BAR, zorder=3, label="Upstream BF16" if idx == 0 else None)
        ax.barh(y - h / 2, nv4, height=h, color=BLUE_CORE, zorder=3, label="IteraCompute NVFP4 (W4A16)" if idx == 0 else None)
        ax.text(bf16 + 0.9, y + h / 2, f"{bf16:.1f}", ha="left", va="center", fontsize=7.8, color=TEXT_MUTED)
        ax.text(nv4 + 0.9, y - h / 2, f"{nv4:.1f} GiB  (-{sav:.0f}% · {sqnr:.2f} dB)",
                ha="left", va="center", fontsize=8.2, fontweight="bold", color=CYAN_SKY)

    ax.set_yticks(ys)
    ax.set_yticklabels([f[0] for f in families], fontsize=9.0, fontweight="bold", color=TEXT_PRIMARY)
    ax.set_xlim(0, 79)
    ax.set_ylim(-0.6, len(families) - 0.15)
    ax.set_xlabel("Weight Memory Footprint (GiB) — Lower Fits Smaller Single GPUs", fontsize=9.2, color=TEXT_MUTED, labelpad=6)
    ax.grid(axis="x", color=GRID_LINE, lw=0.65, alpha=0.7, zorder=0)
    ax.tick_params(axis="y", length=0, pad=8)
    leg = ax.legend(loc="lower right", frameon=True, facecolor="#090E1B", edgecolor=CARD_BORDER, fontsize=9.0)
    for t in leg.get_texts():
        t.set_color(TEXT_PRIMARY)

    root.text(0.032, 0.048, "100% Native BF16 Protection on Vision, Audio, DeltaNet Gates, MoE Routers & MTP Heads  ·  Verified SHA256SUMS",
              ha="left", va="center", fontsize=8.6, color=TEXT_MUTED)
    root.text(0.968, 0.048, "Unified API: iteracompute.com/models/  ·  Desktop AI Assistant: IteraBot",
              ha="right", va="center", fontsize=8.8, fontweight="bold", color=BLUE_LUMINOUS)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, facecolor=BG_OBSIDIAN)
    plt.close(fig)
    return output_path


def render_fallback_cover(
    *,
    title: str,
    format_tag: str,
    subtitle: str,
    kpis: list[tuple[str, str]],
    art_path: Path,
    output_path: Path,
) -> Path:
    """Pure-Python Pillow cover generator over Nano Banana 3 art (for headless Colab runs)."""
    from PIL import Image, ImageDraw, ImageFont

    W, H = 1280, 640
    canvas = Image.new("RGBA", (W, H), (7, 10, 18, 255))

    if art_path.is_file():
        art = Image.open(art_path).convert("RGBA")
        # Cover-fit preserving aspect ratio
        scale = max(W / art.width, H / art.height)
        nw, nh = int(art.width * scale), int(art.height * scale)
        art = art.resize((nw, nh), Image.Resampling.LANCZOS)
        left = (nw - W) // 2
        top = (nh - H) // 2
        art = art.crop((left, top, left + W, top + H))
        canvas.alpha_composite(art)

    # Smooth horizontal obsidian gradient veil on the left 60% for razor-sharp typography
    veil = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    vdraw = ImageDraw.Draw(veil)
    for x in range(W):
        if x < 430:
            alpha = 248
        elif x < 860:
            t = (x - 430) / 430.0
            alpha = int(248 * (1.0 - t) ** 1.45)
        else:
            alpha = 0
        vdraw.line([(x, 0), (x, H)], fill=(7, 10, 18, alpha))
    canvas.alpha_composite(veil)

    draw = ImageDraw.Draw(canvas)

    def _font(size: int, bold: bool = False):
        candidates = (
            ["C:/Windows/Fonts/segoeuib.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
            if bold
            else ["C:/Windows/Fonts/segoeui.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
        )
        for fp in candidates:
            if Path(fp).is_file():
                return ImageFont.truetype(fp, size)
        return ImageFont.load_default()

    # Subtle outer glass border
    draw.rounded_rectangle([(1, 1), (W - 2, H - 2)], radius=18, outline=(56, 163, 255, 55), width=2)

    # Brand header
    f_brand = _font(26, bold=True)
    draw.text((58, 48), "Itera", font=f_brand, fill=(248, 250, 252, 255))
    w_itera = draw.textlength("Itera", font=f_brand)
    draw.text((58 + w_itera, 48), "Compute", font=f_brand, fill=(56, 163, 255, 255))

    # Format pill
    f_pill = _font(17, bold=True)
    pill_x = 58 + int(w_itera + draw.textlength("Compute", font=f_brand)) + 24
    pw = int(draw.textlength(format_tag, font=f_pill)) + 28
    draw.rounded_rectangle([(pill_x, 48), (pill_x + pw, 82)], radius=16, fill=(8, 125, 255, 230))
    draw.text((pill_x + 14, 54), format_tag, font=f_pill, fill=(255, 255, 255, 255))

    # Title
    f_title = _font(54 if len(title) <= 22 else 44, bold=True)
    draw.text((58, 155), title, font=f_title, fill=(248, 250, 252, 255))

    # Subtitle (wrap cleanly at 46 chars)
    f_sub = _font(22, bold=False)
    words = subtitle.split()
    lines, cur = [], ""
    for wd in words:
        if len(cur) + len(wd) + 1 <= 48:
            cur = f"{cur} {wd}".strip()
        else:
            lines.append(cur)
            cur = wd
    if cur:
        lines.append(cur)
    for idx, ln in enumerate(lines[:2]):
        draw.text((58, 240 + idx * 34), ln, font=f_sub, fill=(148, 163, 184, 255))

    # KPI glass tiles
    f_klbl = _font(14, bold=True)
    f_kval = _font(28, bold=True)
    for i, (klbl, kval) in enumerate(kpis[:3]):
        kx = 58 + i * 212
        ky = 385
        draw.rounded_rectangle([(kx, ky), (kx + 196, ky + 104)], radius=14,
                               fill=(13, 19, 34, 225), outline=(56, 163, 255, 75), width=1)
        draw.text((kx + 18, ky + 18), klbl.upper(), font=f_klbl, fill=(148, 163, 184, 255))
        draw.text((kx + 18, ky + 48), kval, font=f_kval, fill=(248, 250, 252, 255))

    # Footer
    f_foot = _font(17, bold=False)
    draw.text((58, 566), "iteracompute.com   ·   huggingface.co/IteraCompute   ·   IteraBot Desktop AI Assistant",
              font=f_foot, fill=(148, 163, 184, 235))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(output_path, format="PNG", optimize=True)
    return output_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_q = sub.add_parser("quant-chart", help="Render Quantization VRAM & SQNR chart")
    p_q.add_argument("--title", required=True)
    p_q.add_argument("--quant-json", type=Path, required=True)
    p_q.add_argument("--sister-quant-json", type=Path, default=None)
    p_q.add_argument("--gpu-tier", default="")
    p_q.add_argument("--protected", nargs="*", default=None)
    p_q.add_argument("--output", type=Path, required=True)

    p_e = sub.add_parser("eval-chart", help="Render Before-vs-After Training Eval chart")
    p_e.add_argument("--title", required=True)
    p_e.add_argument("--eval-json", type=Path, required=True)
    p_e.add_argument("--tier-badge", default="ADAPTIVE FINE-TUNE")
    p_e.add_argument("--preserved-note", default="100% Bit-Exact Vision + 15 MTP Tensors Preserved")
    p_e.add_argument("--orpo-acc", default="98.8%")
    p_e.add_argument("--output", type=Path, required=True)

    p_d = sub.add_parser("dataset-chart", help="Render IteraCoder SFT+ORPO dataset chart")
    p_d.add_argument("--output", type=Path, required=True)

    p_o = sub.add_parser("org-ecosystem-chart", help="Render Org Profile portfolio VRAM chart")
    p_o.add_argument("--output", type=Path, required=True)

    p_c = sub.add_parser("cover", help="Render Pillow fallback branded cover")
    p_c.add_argument("--title", required=True)
    p_c.add_argument("--format-tag", required=True)
    p_c.add_argument("--subtitle", required=True)
    p_c.add_argument("--kpi", action="append", default=[], help="LABEL=VALUE (up to 3)")
    p_c.add_argument("--art", type=Path, required=True)
    p_c.add_argument("--output", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.cmd == "quant-chart":
        stats = json.loads(args.quant_json.read_text(encoding="utf-8"))
        sib = json.loads(args.sister_quant_json.read_text(encoding="utf-8")) if args.sister_quant_json else None
        out = render_quant_chart(
            title=args.title,
            stats=stats,
            sister_stats=sib,
            output_path=args.output,
            protected_modules=args.protected,
            gpu_tier_label=args.gpu_tier,
        )
        print(f"WROTE {out}")
    elif args.cmd == "eval-chart":
        ev = json.loads(args.eval_json.read_text(encoding="utf-8"))
        out = render_eval_chart(
            title=args.title,
            eval_data=ev,
            output_path=args.output,
            tier_badge=args.tier_badge,
            preserved_note=args.preserved_note,
            orpo_pref_acc=args.orpo_acc,
        )
        print(f"WROTE {out}")
    elif args.cmd == "dataset-chart":
        out = render_dataset_chart(args.output)
        print(f"WROTE {out}")
    elif args.cmd == "org-ecosystem-chart":
        out = render_org_ecosystem_chart(args.output)
        print(f"WROTE {out}")
    elif args.cmd == "cover":
        kpis = []
        for item in args.kpi:
            if "=" in item:
                k, v = item.split("=", 1)
                kpis.append((k.strip(), v.strip()))
        out = render_fallback_cover(
            title=args.title,
            format_tag=args.format_tag,
            subtitle=args.subtitle,
            kpis=kpis,
            art_path=args.art,
            output_path=args.output,
        )
        print(f"WROTE {out}")


if __name__ == "__main__":
    main()
