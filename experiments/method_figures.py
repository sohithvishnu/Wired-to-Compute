"""Figures for the Methodology section: drawings and the real screens of the tasks, no results.

    .venv/bin/python experiments/method_figures.py [nulls] [games]      # default: both

nulls   figures/null_models.png: one small made-up network, shuffled by the rules of N0, N1, N3, N4, N6, N8
games   figures/games.png: what the model fly sees in every task, drawn by the task code itself (src/tasks/)
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "src")]

import wp2_style as style  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

from eye import Eye  # noqa: E402
from tasks import bar, chase, optomotor, pong  # noqa: E402

# ---------------------------------------------------------------- null models

NEW, KEPT = style.REAL, "#a4a9af"         # links that moved, links as in the real wiring
ROWS, COLUMNS = 6, 4                       # neuron = column * ROWS + row; column = steps from the eye
COLUMN = np.repeat(np.arange(COLUMNS), ROWS)
TYPE = COLUMN * 2 + (np.tile(np.arange(ROWS), COLUMNS) >= 3)   # two cell types per column
# as in the brain, a region holds several stages, so a link can stay between its regions and still skip a stage
REGION = np.where(COLUMN == 3, 2, np.where((COLUMN == 0) | (TYPE == 2), 0, 1))
LINKS = np.array([(0, 6), (1, 7), (2, 8), (1, 6), (3, 9), (4, 10), (5, 11), (4, 11),
                  (6, 12), (7, 13), (8, 14), (7, 12), (9, 15), (10, 16), (11, 17), (10, 15),
                  (12, 18), (13, 19), (14, 20), (13, 20), (15, 21), (16, 22), (17, 23), (16, 21)])
INHIBITS = np.array([7, 10, 15])


def readable(pre, post):
    """No link between direct neighbours in one column: too short to draw."""
    return not ((COLUMN[pre] == COLUMN[post]) & (abs(pre - post) == 1)).any()


def simple_graph(pre, post):
    return (pre != post).all() and len(set(zip(pre, post))) == len(pre)


def shuffled(group, rng):
    """New receivers inside each group of links; most links must really move."""
    pre, post = LINKS.T
    best, moved = None, -1
    for _ in range(20000):
        new = post.copy()
        for g in np.unique(group):
            at = np.flatnonzero(group == g)
            new[at] = post[rng.permutation(at)]
        if simple_graph(pre, new) and readable(pre, new) and (new != post).sum() > moved:
            best, moved = new, (new != post).sum()
    return np.stack([pre, best], axis=1)


def toy_networks():
    rng = np.random.default_rng(3)
    pre, post = LINKS.T
    n = len(COLUMN)
    every = np.array([(a, b) for a in range(n) for b in range(n) if a != b and readable(np.array([a]), np.array([b]))])
    return {
        "Real wiring": (LINKS, INHIBITS, "signals pass from stage to stage"),
        "N0: fully random": (rng.permutation(every)[:len(LINKS)], [], "keeps only the number of\nneurons and links"),
        "N1: random partners": (shuffled(np.zeros(len(pre)), rng), [], "every neuron keeps its\nnumber of links"),
        "N3: same regions": (shuffled(REGION[pre] * 9 + REGION[post], rng), INHIBITS,
                             "links stay between the same\nbrain regions (shaded areas)"),
        "N4: shuffled signs": (LINKS, [6, 11, 13], "all links stay; other neurons\nbecome the inhibiting ones"),
        "N6: same cell types": (shuffled(TYPE[pre] * 99 + TYPE[post], rng), INHIBITS,
                                "links go to another cell\nof the same type (shape)"),
        "N8: same distances": (shuffled(COLUMN[pre] * 9 + COLUMN[post], rng), INHIBITS,
                               "every neuron stays as many\nsteps from the eye as before"),
    }


def draw(ax, title, links, inhibits, text):
    at = np.stack([COLUMN * 1.15, 3 - 0.6 * np.tile(np.arange(ROWS), COLUMNS)], axis=1).astype(float)
    ax.set(xlim=(-0.6, 4.05), ylim=(-1.75, 3.5))
    ax.axis("off")
    ax.set_title(title, loc="center", weight="bold", fontsize=9.5)
    if title.startswith("N3"):
        for k, (x, y) in enumerate(at):
            ax.add_patch(Rectangle((x - 0.575, y - 0.3), 1.15, 0.6, lw=0, zorder=0, antialiased=False,
                                   color=("#dcebdc", "#fbeecb", "#e4e4ee")[REGION[k]]))
    real = set(map(tuple, LINKS))
    for a, b in links:
        gap = (at[b] - at[a]) / np.linalg.norm(at[b] - at[a]) * 0.17
        forward = COLUMN[b] - COLUMN[a]
        short = COLUMN[a] == 0 and COLUMN[b] == 3
        skip = forward > 1
        kept = (a, b) in real
        colour = style.PINK if skip else KEPT if kept else NEW
        ax.add_patch(FancyArrowPatch(at[a] + gap, at[b] - gap, arrowstyle="-|>", mutation_scale=8, color=colour,
                                     lw=2.4 if short else 1.8 if skip else 1.1 if kept else 1.6,
                                     linestyle=(0, (3, 2)) if kept else "-", shrinkA=0, shrinkB=0, zorder=3 if skip else 1 if kept else 2,
                                     connectionstyle=f"arc3,rad={0.35 if forward == 0 else 0.13 if forward != 1 else 0}"))
    colours = np.array([style.VIOLET, "#6d7278", "#6d7278", style.OCHRE])[COLUMN]
    for k, (x, y) in enumerate(at):
        ax.scatter(x, y, s=52, marker="os"[TYPE[k] % 2], color=colours[k], zorder=5,
                   edgecolors="#111111" if k in inhibits else "white", linewidths=2 if k in inhibits else 0.8)
    ax.text(1.72, -0.5, text, ha="center", va="top", fontsize=8.3, color=style.SECONDARY, linespacing=1.35)


def nulls():
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.6))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.01, wspace=0.05, hspace=0.12)
    for ax, (title, (links, inhibits, text)) in zip(axes.flat, toy_networks().items()):
        draw(ax, title, links, inhibits, text)
    dot = dict(marker="o", ls="", ms=8)
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(loc="center", fontsize=8.8, labelspacing=0.9, handles=[
        Line2D([], [], color=style.VIOLET, label="eye cell", **dot),
        Line2D([], [], color="#6d7278", label="cell in between", **dot),
        Line2D([], [], color=style.OCHRE, label="output", **dot),
        Line2D([], [], color="#6d7278", marker="s", ls="", ms=8, label="another shape: another cell type"),
        Line2D([], [], color="#6d7278", mec="#111111", mew=2, label="black ring: inhibiting neuron", **dot),
        Line2D([], [], color=style.PINK, lw=2.2, label="new link that skips a stage (shortcut)"),
        Line2D([], [], color=NEW, lw=1.8, label="new link"),
        Line2D([], [], color=KEPT, lw=1.3, ls=(0, (3, 2)), label="link as in the real wiring")])
    fig.savefig(ROOT / "figures" / "null_models.png")
    print("wrote figures/null_models.png")


# ---------------------------------------------------------------- games

SCREEN = SimpleNamespace(azimuth=np.arange(-177.5, 180, 5), elevation=np.arange(-57.5, 75, 5))
SCREEN.shape = (len(SCREEN.elevation), len(SCREEN.azimuth))
EXTENT = (-180, 180, -60, 75)


def show(ax, pixels, title, goal, limit=180):
    ax.imshow(np.asarray(pixels, float).reshape(SCREEN.shape), origin="lower", extent=EXTENT, cmap="gray",
              vmin=-0.25, vmax=1.05, aspect="auto", interpolation="nearest")
    ax.set(xlim=(-limit, limit), ylim=(-60, 75), yticks=[], xticks=[-limit, 0, limit])
    ax.set_xticklabels(["left", "front", "right"], fontsize=7.5)
    ends(ax)
    ax.grid(False)
    label(ax, title, goal)


def ends(ax):
    """Outer tick labels stay inside the panel."""
    first, *_, last = ax.get_xticklabels()
    first.set_ha("left")
    last.set_ha("right")


def label(ax, title, goal):
    ax.set_title(title, loc="center", weight="bold", fontsize=9.5)
    ax.text(0.5, -0.2, goal, transform=ax.transAxes, ha="center", va="top", fontsize=8.3,
            color=style.SECONDARY, linespacing=1.35)


def move(ax, start, end, colour=style.N1):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12, color=colour, lw=1.8))


def games():
    fig, axes = plt.subplots(2, 4, figsize=(10, 4.5))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.13, wspace=0.1, hspace=0.75)
    a = axes.flat

    show(a[0], bar.screens(SCREEN, np.array([62.5])), "Bar fixation", "turn so that the drifting bar\nstays in front")
    move(a[0], (75, 10), (125, 10))
    show(a[1], chase.screens(SCREEN, np.array([62.5]), np.array([12.5])), "Chasing",
         "turn so that the small target\nstays in front")
    move(a[1], (75, 12), (125, 22))

    for ax, hidden, title, goal in ((a[2], False, "Pong", "move the paddle under the ball"),
                                    (a[3], True, "Hidden Pong", "the same, but the ball is\ninvisible in the grey band")):
        spec = {"bx": np.array([32.5 / pong.AZIMUTH]), "vx": np.array([-0.03]), "vy": np.array([0.04]), "px": np.array([-0.2])}
        game = pong.Game(spec, hidden)
        game.by[:] = (32.5 - pong.BOTTOM) / (pong.TOP - pong.BOTTOM)
        show(ax, game.screens(SCREEN), title, goal, limit=90)
        height = pong.TOP - pong.BOTTOM
        move(ax, (30, pong.BOTTOM + 0.74 * height), (12, pong.BOTTOM + 0.56 * height))
        move(ax, (4, -40), (28, -40), style.REAL)
        move(ax, (-34, -40), (-58, -40), style.REAL)
        if hidden:
            low, high = (pong.BOTTOM + height * h for h in pong.HIDDEN)
            ax.axhspan(low, high, color="#8d939a", alpha=0.75, lw=0)
            ax.text(0, (low + high) / 2, "ball not shown here", ha="center", va="center", fontsize=8, color="white")

    show(a[4], optomotor.screens(SCREEN, np.array([0.0])), "Rotating stripes", "read how fast and in which\ndirection the stripes move")
    move(a[4], (-60, 8), (60, 8))

    u = np.random.default_rng(1).uniform(-1, 1, 40)
    a[5].imshow(u[None], cmap="gray", vmin=-1, vmax=1, aspect="auto", extent=(-40, 0, 0, 1), interpolation="nearest")
    a[5].set(yticks=[], xticks=[-40, -20, 0])
    a[5].set_xticklabels(["40 steps ago", "20", "now"], fontsize=7.5)
    ends(a[5])
    a[5].grid(False)
    label(a[5], "Flicker (memory)", "recall how bright the whole\nscreen was up to 30 steps ago")

    show(a[6], 1 - Eye.dot(SCREEN, 50.0, 10.0, 28.0), "Approaching object", "no training: does the escape\nneuron react to a growing disc?", limit=120)
    for radius in (10, 28, 45):
        t = np.linspace(0, 2 * np.pi, 100)
        a[6].plot(50 + radius * np.cos(t), 10 + radius * np.sin(t), color=style.N1, lw=1.2, ls="--")

    angle = np.linspace(-180, 180, 200)
    a[7].plot(angle, np.sin(np.radians(angle)), color=style.REAL, label="right side")
    a[7].plot(angle, -np.sin(np.radians(angle)), color=style.OCHRE, label="left side")
    a[7].set(xticks=[-180, 0, 180], yticks=[], xlim=(-180, 180), ylim=(-1.1, 1.65))
    a[7].set_xticklabels(["source behind", "front", "behind"], fontsize=7.5)
    ends(a[7])
    a[7].legend(loc="upper center", ncol=2, fontsize=7.5, handlelength=1.2, columnspacing=1)
    label(a[7], "Six senses", "turn towards a source, told only\nby left and right input strength")

    fig.savefig(ROOT / "figures" / "games.png")
    print("wrote figures/games.png")


if __name__ == "__main__":
    style.apply()
    for name in sys.argv[1:] or ("nulls", "games"):
        {"nulls": nulls, "games": games}[name]()
