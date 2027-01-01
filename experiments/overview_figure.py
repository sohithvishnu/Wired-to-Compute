"""The method in one picture: figures/overview.png (a drawing, no data).

    .venv/bin/python experiments/overview_figure.py

Top: one step of a game. Bottom: what each research question changes or measures.
The null models have a figure of their own (experiments/method_figures.py).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import wp2_style as style  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402  (after wp2_style picks the backend)
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

PALE, BLUE = "#f3f5f7", "#eaf2fc"
STEPS = [
    ("2  Eye", "The eye cells turn\nthe picture into\nsignals. Each cell\nsees one small part.", False),
    ("3  Brain wiring", "Signals spread from\nneuron to neuron.\nThe wiring is fixed:\nwe never train it.", True),
    ("4  Outputs", "The signals arrive at\nthe neurons that\nsend commands\nto the body.", False),
    ("5  Readout", "A simple formula\nturns the outputs\ninto a move. Only\nthis part is trained.", False),
]
QUESTIONS = [
    ("RQ1  Structure", "Measure the wiring.\nWhat is different\nfrom a shuffled\nbrain?"),
    ("RQ2  Function", "Play the games with\nthe real and with\nshuffled brains.\nWhich is better?"),
    ("RQ3  Fragility", "Switch neurons off.\nWhich ones does the\nfly need to steer?"),
    ("RQ4  Validity", "Compare with known\nfly biology, a second\nfly and other model\nsettings."),
    ("RQ5  Plan", "Rebuild the brain\nfrom a table of\ncell types. Which\nabilities return?"),
]


def box(ax, x, y, w, h, title, lines, blue=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.14", fc=BLUE if blue else PALE,
                                ec=style.REAL if blue else style.AXIS, lw=1.6 if blue else 1.1))
    ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="top", fontsize=10, weight="bold", color=style.INK)
    ax.text(x + w / 2, y + h - 0.68, lines, ha="center", va="top", fontsize=8.1, color="#444444", linespacing=1.4)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=13, color=style.SECONDARY, lw=1.6, shrinkA=0, shrinkB=0))


def main():
    style.apply()
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.set(xlim=(0, 20), ylim=(-0.1, 9.3))
    ax.axis("off")

    ax.text(0, 9.1, "How one step of a game works", fontsize=11, weight="bold", va="top")
    ax.text(1.6, 8.3, "1  Picture", ha="center", va="top", fontsize=10, weight="bold")
    ax.add_patch(Rectangle((0.1, 6.1), 3.0, 1.65, fc="#dfe5ea", ec=style.AXIS, lw=0.8))
    ax.add_patch(Rectangle((2.1, 6.1), 0.3, 1.65, fc="#1d232a", ec="none"))
    ax.text(1.6, 5.95, "what the fly sees,\nhere a bar", ha="center", va="top", fontsize=8.6, color="#444444", linespacing=1.3)
    width, gap = 3.62, 0.6
    for k, (title, lines, blue) in enumerate(STEPS):
        x = 3.72 + k * (width + gap)
        box(ax, x, 5.75, width, 2.65, title, lines, blue)
        arrow(ax, (x - gap + 0.05, 7.0), (x - 0.06, 7.0))
    end = 3.72 + 3 * (width + gap) + width / 2
    ax.plot([end, end, 1.6], [5.68, 4.55, 4.55], color=style.SECONDARY, lw=1.6, solid_capstyle="butt")
    arrow(ax, (1.6, 4.55), (1.6, 5.1))
    ax.text(10, 4.65, "the move changes the picture, and the next step begins", ha="center", va="bottom", fontsize=9, color="#444444")

    ax.text(0, 3.75, "What we do with it: one set of experiments per research question", fontsize=11, weight="bold", va="top")
    width, gap = 3.8, 0.25
    for k, (title, lines) in enumerate(QUESTIONS):
        box(ax, k * (width + gap), 0.35, width, 2.65, title, lines)
    fig.savefig(ROOT / "figures" / "overview.png")
    print("wrote figures/overview.png")


if __name__ == "__main__":
    main()
