"""The method in one picture: figures/overview.png (a drawing, no data).

    .venv/bin/python experiments/overview_figure.py
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import wp2_style as style  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402  (after wp2_style picks the backend)
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

PALE = "#f3f5f7"


def box(ax, x, y, w, h, title, lines, colour=style.AXIS):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=PALE, ec=colour, lw=1.2))
    ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=9, weight="bold", color=style.INK)
    ax.text(x + w / 2, y + h - 0.62, lines, ha="center", va="top", fontsize=7.6, color=style.SECONDARY, linespacing=1.35)


def arrow(ax, a, b, colour=style.SECONDARY, bend=0.0, lw=1.4):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, color=colour, lw=lw,
                                 connectionstyle=f"arc3,rad={bend}", shrinkA=0, shrinkB=0))


def loop(ax):
    ax.set(xlim=(0, 20.2), ylim=(0.35, 3.75))
    ax.axis("off")
    ax.set_title("1  The brain plays a game: only the last step is trained", fontsize=10)
    ax.add_patch(Rectangle((0.2, 1.35), 2.9, 1.9, fc="#dfe5ea", ec=style.AXIS, lw=0.8))
    ax.add_patch(Rectangle((2.05, 1.35), 0.32, 1.9, fc="#1d232a", ec="none"))
    ax.text(1.65, 3.42, "What the fly sees", ha="center", fontsize=9, weight="bold")
    boxes = [(4.1, 2.9, "Eye", "4,526 entry neurons\nturn the picture\ninto activity"),
             (8.0, 4.2, "Wiring (fixed)", "125,214 neurons pass signals\nalong 2.66 million links.\nReal or shuffled."),
             (13.2, 2.9, "Outputs", "1,256 neurons that\nlead to legs\nand wings"),
             (17.1, 3.0, "Readout (trained)", "adds them up:\nturn left or right,\nand how hard")]
    for x, w, title, lines in boxes:
        box(ax, x, 1.25, w, 2.1, title, lines, style.REAL if "Wiring" in title else style.AXIS)
    for a, b in ((3.2, 4.0), (7.1, 7.9), (12.3, 13.1), (16.2, 17.0)):
        arrow(ax, (a, 2.3), (b, 2.3))
    ax.plot([18.6, 18.6, 1.65], [1.15, 0.55, 0.55], color=style.SECONDARY, lw=1.4, solid_capstyle="butt")
    arrow(ax, (1.65, 0.55), (1.65, 1.27))
    ax.text(10, 0.68, "the turn moves the picture, and the next step begins", ha="center", va="bottom",
            fontsize=8, color=style.SECONDARY)


# in all three drawings every neuron has the same number of links in and out
EYE, MIDDLE, OUT = [(0, y) for y in (0, 1, 2, 3)], [(1.5, y) for y in (0, 1, 2, 3)], [(3, y) for y in (0.5, 1.5, 2.5)]
REAL_LINKS = [((0, i), (1, i)) for i in range(4)] + [((0, 1), (1, 2)), ((1, 0), (2, 0)), ((1, 1), (2, 0)),
                                                     ((1, 2), (2, 1)), ((1, 3), (2, 2)), ((1, 2), (2, 2))]
RANDOM_LINKS = [((0, 0), (2, 1)), ((0, 1), (1, 3)), ((0, 2), (2, 0)), ((0, 3), (1, 0)), ((0, 1), (2, 2)),
                ((1, 0), (1, 2)), ((1, 1), (2, 0)), ((1, 2), (1, 1)), ((1, 3), (1, 2)), ((1, 2), (2, 2))]
TYPE_LINKS = [((0, 0), (1, 2)), ((0, 1), (1, 0)), ((0, 1), (1, 3)), ((0, 2), (1, 2)), ((0, 3), (1, 1)),
              ((1, 0), (2, 2)), ((1, 1), (2, 0)), ((1, 2), (2, 2)), ((1, 2), (2, 0)), ((1, 3), (2, 1))]


def toy(ax, links, title, text):
    layers = [EYE, MIDDLE, OUT]
    colours = [style.VIOLET, "#8b8f94", style.OCHRE]
    ax.set(xlim=(-0.4, 3.5), ylim=(-1.5, 3.3))
    ax.axis("off")
    for (la, a), (lb, b) in links:
        if (la, a) == (lb, b):
            continue
        start, end = np.array(layers[la][a], float), np.array(layers[lb][b], float)
        gap = (end - start) / np.linalg.norm(end - start) * 0.17
        shortcut = lb - la == 2
        arrow(ax, tuple(start + gap), tuple(end - gap), style.PINK if shortcut else "#a9adb2",
              bend=0.25 if la == lb else 0.0, lw=2.0 if shortcut else 1.1)
    for layer, colour in zip(layers, colours):
        ax.scatter(*zip(*layer), s=62, color=colour, zorder=5, edgecolors="white", linewidths=1)
    ax.set_title(title, fontsize=9.2, loc="center", weight="bold")
    ax.text(1.5, -0.55, text, ha="center", va="top", fontsize=7.8, color=style.SECONDARY, linespacing=1.4)


def main():
    style.apply()
    fig = plt.figure(figsize=(10, 5.2))
    grid = fig.add_gridspec(2, 4, height_ratios=[1, 1.25], hspace=0.3, wspace=0.12, left=0.02, right=0.98, top=0.95, bottom=0.01)
    loop(fig.add_subplot(grid[0, :]))
    axes = [fig.add_subplot(grid[1, k]) for k in range(4)]
    toy(axes[0], REAL_LINKS, "Real wiring", "eye cells reach the outputs\nonly through cells in between")
    toy(axes[1], RANDOM_LINKS, "N1: random partners", "every neuron keeps its number of\nlinks; shortcuts appear by chance")
    toy(axes[2], TYPE_LINKS, "N6: same cell types", "links go to the right type of cell,\nbut to a random cell of that type")
    ax = axes[3]
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    for k, (colour, name) in enumerate(((style.VIOLET, "eye cells"), ("#8b8f94", "cells in between"), (style.OCHRE, "outputs"))):
        ax.scatter(0.1, 0.84 - 0.1 * k, s=62, color=colour)
        ax.text(0.2, 0.84 - 0.1 * k, name, va="center", fontsize=8.4)
    ax.plot([0.04, 0.16], [0.54, 0.54], color=style.PINK, lw=2.2)
    ax.text(0.2, 0.54, "shortcut, eye to output", va="center", fontsize=8.4)
    ax.text(0.04, 0.40, "If the real brain beats a shuffled\nbrain that kept property X, the\nadvantage must come from\nsomething finer than X.", va="top", fontsize=8.4,
            color=style.SECONDARY, linespacing=1.45)
    top = axes[0].get_position().y1
    fig.text(0.02, top + 0.062, "2  The comparison: shuffle the links, keep one property at a time", fontsize=10, color=style.INK)
    fig.savefig(ROOT / "figures" / "overview.png")
    print("wrote figures/overview.png")


if __name__ == "__main__":
    main()
