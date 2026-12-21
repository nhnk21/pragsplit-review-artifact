"""Generate crisp, readable ACL vector PDF architecture diagram for PragSplit.

Visual encoding:
- Solid arrows/borders: inference-time forward paths (raw text only, zero gold inputs).
- Dashed purple arrows/box: training-only detached cue supervision path (exact 0.0 grad to shared trunk & lexical branch).
- Minimum font >= 8.0 pt when rendered at ~0.92 textwidth (6.0 in) in ACL two-column layout.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_PDF = Path(__file__).resolve().parents[1] / "paper" / "figures" / "fig0_pragsplit_arch.pdf"
OUT_PNG = Path(__file__).resolve().parents[1] / "paper" / "figures" / "fig0_pragsplit_arch_preview.png"

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_PURPLE = "#7D3C98"
C_GRAY = "#3D3D3D"
C_BG_LEX = "#EBF5FB"
C_BG_EVAL = "#FEF5E7"
C_BG_AUX = "#F5EEF8"
C_BG_SH = "#F2F3F4"


def draw_box(ax, x, y, w, h, text, fc, ec, lw=1.25, fs=8.0, bold=False, ls="-", tc="#1A1A1A"):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.004,rounding_size=0.016",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fs,
        fontweight="bold" if bold else "normal",
        color=tc, linespacing=1.18, zorder=4,
    )


def arrow(ax, x0, y0, x1, y1, color=C_GRAY, ls="-", lw=1.4, rad=0.0):
    arr = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>,head_length=5.0,head_width=3.0",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linestyle=ls, linewidth=lw, zorder=5,
    )
    ax.add_patch(arr)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate the PragSplit vector PDF architecture diagram.")
    ap.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory in which to write fig0_pragsplit_arch.pdf (defaults to paper/figures).",
    )
    args = ap.parse_args()
    out_pdf = (args.output_dir / "fig0_pragsplit_arch.pdf") if args.output_dir is not None else OUT_PDF
    out_png = (args.output_dir / "fig0_pragsplit_arch_preview.png") if args.output_dir is not None else OUT_PNG

    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "DejaVu Sans",
    })

    # Target printed width ~6.0 in (0.94\textwidth in ACL) -> figsize=(6.2, 2.55) keeps 8.0 pt fonts at exact ~7.8-8.2 pt printed!
    fig, ax = plt.subplots(figsize=(6.4, 2.65))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Subtle group frames (solid = inference branch; dashed purple = training-only)
    lex_bg = FancyBboxPatch(
        (0.285, 0.595), 0.705, 0.375,
        boxstyle="round,pad=0.004,rounding_size=0.016",
        facecolor="#F7FBFE", edgecolor=C_BLUE, lw=1.0, ls="-", zorder=1,
    )
    eval_bg = FancyBboxPatch(
        (0.285, 0.03), 0.705, 0.525,
        boxstyle="round,pad=0.004,rounding_size=0.016",
        facecolor="#FFFAF2", edgecolor=C_ORANGE, lw=1.0, ls="-", zorder=1,
    )
    ax.add_patch(lex_bg)
    ax.add_patch(eval_bg)

    ax.text(0.30, 0.953, "Lexical Branch (+Fork: Span-Local)", fontsize=8.0, fontweight="bold", color=C_BLUE, ha="left", va="top")
    ax.text(0.30, 0.538, "Evaluative Branch (+Fork & +Cue)", fontsize=8.0, fontweight="bold", color=C_ORANGE, ha="left", va="top")

    # Legend pill at top-left
    ax.plot([0.015, 0.055], [0.92, 0.92], color=C_GRAY, lw=1.4, ls="-")
    ax.text(0.065, 0.92, "Inference", fontsize=7.2, va="center", color=C_GRAY, fontweight="bold")
    ax.plot([0.015, 0.055], [0.84, 0.84], color=C_PURPLE, lw=1.4, ls="--")
    ax.text(0.065, 0.84, "Train only", fontsize=7.2, va="center", color=C_PURPLE, fontweight="bold")

    # Left: Input + Shared Trunk (solid inference path)
    draw_box(ax, 0.008, 0.30, 0.105, 0.32, "Text $x$\n(No Gold\nat Eval)", "#FFFFFF", C_GRAY, lw=1.2, fs=7.6, bold=True)
    draw_box(ax, 0.140, 0.25, 0.116, 0.42, "Shared\nTrunk\n$0\\dots L{-}4$\n$H_{\\mathrm{sh}}, H_{\\mathrm{mid}}$", C_BG_SH, C_GRAY, lw=1.25, fs=7.5, bold=True)
    arrow(ax, 0.117, 0.46, 0.136, 0.46, C_GRAY)

    # Top: Lexical Branch (solid inference path)
    draw_box(ax, 0.302, 0.635, 0.148, 0.245, "LexLayers\nTop $k=3$\nCloned", C_BG_LEX, C_BLUE, lw=1.2, fs=7.6, bold=True)
    draw_box(ax, 0.482, 0.635, 0.195, 0.245, "Mid Mix ($\\omega_j$)\n+ Token Pool", C_BG_LEX, C_BLUE, lw=1.1, fs=7.5)
    draw_box(ax, 0.708, 0.635, 0.268, 0.245, "Lexical (ASL+Platt)\nidiom, code-switch", "#FFFFFF", C_BLUE, lw=1.2, fs=7.5, bold=True)

    arrow(ax, 0.260, 0.58, 0.298, 0.755, C_BLUE, rad=-0.12)
    arrow(ax, 0.454, 0.758, 0.478, 0.758, C_BLUE)
    arrow(ax, 0.681, 0.758, 0.704, 0.758, C_BLUE)

    # Bottom: Evaluative Branch (solid inference path)
    draw_box(ax, 0.302, 0.238, 0.148, 0.232, "EvalLayers\nTop $k=3$\n($\\eta=0.5$)", C_BG_EVAL, C_ORANGE, lw=1.2, fs=7.5, bold=True)
    draw_box(ax, 0.482, 0.238, 0.195, 0.232, "+Cue Scorer\n$\\alpha_{\\mathrm{cue}} \\rightarrow c_{\\mathrm{eval}}$\n$[h_{\\mathrm{cls}}; c_{\\mathrm{eval}}]$", C_BG_EVAL, C_ORANGE, lw=1.1, fs=7.4)
    draw_box(ax, 0.708, 0.238, 0.268, 0.232, "Eval-4 (ASL+Platt):\nimp, sar, iro, mck\nPol (CE+Temp)", "#FFFFFF", C_ORANGE, lw=1.2, fs=6.9, bold=True)

    # Training-only detached cue supervision strip (dashed purple!)
    draw_box(ax, 0.302, 0.055, 0.674, 0.128,
             "Train-Only: EvalLayers($\\mathrm{sg}(H_{\\mathrm{sh}})$) $\\rightarrow$ Cue-Span BCE ($\\lambda_{\\mathrm{cue}}=0.5$)\n"
             "Exact 0.0 grad to Trunk & LexLayers  |  Omitted at inference",
             C_BG_AUX, C_PURPLE, lw=1.2, ls="--", fs=7.1, tc="#3B1F47")

    arrow(ax, 0.260, 0.36, 0.298, 0.354, C_ORANGE, rad=0.12)
    arrow(ax, 0.454, 0.354, 0.478, 0.354, C_ORANGE)
    arrow(ax, 0.681, 0.354, 0.704, 0.354, C_ORANGE)
    arrow(ax, 0.376, 0.188, 0.376, 0.234, C_PURPLE, ls="--", lw=1.35)
    arrow(ax, 0.580, 0.188, 0.580, 0.234, C_PURPLE, ls="--", lw=1.35)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.03, metadata={"CreationDate": None})
    fig.savefig(out_png, dpi=180, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("WROTE:", out_pdf)


if __name__ == "__main__":
    main()
