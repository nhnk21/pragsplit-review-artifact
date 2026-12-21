"""Render the PragSplit architecture as an editable, print-sized vector PDF."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as DrawPath
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def main():
    width, height = 465, 179
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
    })
    figure = plt.figure(figsize=(width / 72, height / 72))
    ax = figure.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(0, height))
    ax.set_axis_off()

    ink = "#253444"
    neutral = ("#F1F4F6", "#536576")
    blue = ("#E7F2F9", "#0072B2")
    green = ("#E6F3EE", "#08785C")
    purple = ("#F3EEF6", "#74468B")

    def block(x, y, w, h, labels, palette):
        fill, accent = palette
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=3",
            linewidth=0.7, edgecolor=accent, facecolor=fill, zorder=2,
        ))
        for i, label in enumerate(labels):
            offset = ((len(labels) - 1) / 2 - i) * 11
            ax.text(x + w / 2, y + h / 2 + offset, label, color=ink,
                    ha="center", va="center", zorder=3)

    def path(points, color=ink, dashed=False):
        route = DrawPath(points, [DrawPath.MOVETO] + [DrawPath.LINETO] * (len(points) - 1))
        ax.add_patch(FancyArrowPatch(
            path=route, arrowstyle="-|>", mutation_scale=8, color=color,
            linewidth=1.0, linestyle=(0, (3, 2)) if dashed else "solid",
            clip_on=False, zorder=1,
        ))

    block(4, 104, 67, 30, ("Comment", "text"), neutral)
    block(86, 101, 82, 36, ("Shared encoder", r"$L-3$ layers"), neutral)
    block(192, 129, 93, 30, ("Lexical branch", "Top 3 layers"), blue)
    block(296, 129, 84, 30, ("Mix states", "+ token pooling"), blue)
    block(393, 129, 68, 30, ("2 lexical", "labels"), blue)
    block(192, 72, 93, 30, ("Evaluative branch", "Top 3 layers"), green)
    block(296, 72, 84, 30, ("Pooled state", "+ cue summary"), green)
    block(393, 72, 68, 30, ("4 eval. labels", "+ polarity"), green)

    path([(71, 119), (86, 119)])
    path([(168, 124), (181, 124), (181, 144), (192, 144)], blue[1])
    path([(168, 111), (181, 111), (181, 87), (192, 87)], green[1])
    ax.plot([181, 190], [105, 112], color=green[1], lw=0.65, zorder=1)
    ax.text(193, 114, r"Backward scale $\eta=0.5$", ha="left", va="center",
            fontsize=8.7, color=green[1])
    path([(285, 144), (296, 144)], blue[1])
    path([(380, 144), (393, 144)], blue[1])
    path([(285, 87), (296, 87)], green[1])
    path([(380, 87), (393, 87)], green[1])
    path([(126, 137), (126, 170), (338, 170), (338, 159)], blue[1])
    ax.text(232, 170, r"Intermediate state $H_{\mathrm{mid}}$", ha="center", va="center",
            color=blue[1], bbox=dict(facecolor="white", edgecolor="none", pad=1.1),
            zorder=4)

    ax.plot([4, 461], [60, 60], color="#CAD1D8", lw=0.7)
    ax.text(4, 58, "Training only", va="top", fontweight="bold", color=purple[1])
    ax.text(124, 72, "stop-gradient", va="center", ha="right", color=purple[1])
    block(144, 16, 134, 30, ("Reuse eval. branch", "and cue scorer"), purple)
    block(297, 4, 83, 23, ("Human spans",), purple)
    block(397, 16, 64, 30, ("Cue loss",), purple)
    path([(126, 101), (126, 31), (144, 31)], purple[1], dashed=True)
    path([(278, 36), (397, 36)], purple[1], dashed=True)
    path([(380, 15.5), (387, 15.5), (387, 23), (397, 23)], purple[1], dashed=True)

    out = Path(__file__).parent / "fig0_pragsplit_arch.pdf"
    figure.savefig(out, metadata={"CreationDate": None, "Creator": "Matplotlib"})
    plt.close(figure)


if __name__ == "__main__":
    main()
