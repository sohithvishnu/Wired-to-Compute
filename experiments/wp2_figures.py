"""WP2 report figures, drawn from the result files (no simulation).

    .venv/bin/python experiments/wp2_figures.py [tasks|memory|decoding|all]

tasks     figures/wp2_tasks.png (and wp2_tasks_relative.png once the
          relative-noise grid exists): the real network against 20 networks
          of each null family on the three closed-loop tasks.
memory    figures/wp2_memory.png (and wp2_memory_relative.png once that run
          is complete): memory capacity, and recall per delay.
decoding  figures/wp2_decoding.png: what the readouts know about the ball
          while it is hidden.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import wp2_style as style  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402  (after wp2_style picks the backend)
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

RESULTS, FIG = ROOT / "results", ROOT / "figures"
FAMILIES = ("N0", "N1", "N2", "N3", "N4")
TASKS = {"bar": "Bar fixation", "pong": "Pong", "pong_hidden": "Pong, ball hidden mid-flight"}
READOUTS = {"descending": "descending neurons", "all": "all neurons"}


def performance(task, score, reference):
    """0 = doing nothing, 1 = the ideal controller; higher is better on every task."""
    none, ideal = reference.loc[task, "no_control"], reference.loc[task, "ideal"]
    return (np.asarray(score, float) - none) / (ideal - none)


def strip(ax, values, rng):
    """Null networks: one grey dot each, a short dark bar at the family mean."""
    for i, family in enumerate(FAMILIES):
        y = values.get(family, np.array([]))
        if len(y) == 0:
            continue
        ax.scatter(i + rng.uniform(-0.17, 0.17, len(y)), y, s=12, color=style.CONTEXT,
                   edgecolors="white", linewidths=0.5, zorder=3)
        ax.plot([i - 0.3, i + 0.3], [y.mean()] * 2, color=style.INK, lw=1.3, zorder=4,
                solid_capstyle="butt")
    ax.set_xticks(range(len(FAMILIES)), FAMILIES)
    ax.set_xlim(-0.6, len(FAMILIES) - 0.4)
    ax.tick_params(axis="x", length=0)


def real_band(ax, centre, low, high):
    ax.axhspan(min(low, high), max(low, high), color=style.REAL, alpha=0.13, lw=0, zorder=1)
    ax.axhline(centre, color=style.REAL, lw=1.6, zorder=2)


def tasks(noise=""):
    """figures/wp2_tasks{noise}.png; noise is "" or "_relative"."""
    data = pd.read_csv(RESULTS / f"wp2_tasks{noise}.csv")
    summary = pd.read_csv(RESULTS / f"wp2_summary{noise}.csv")
    reference = pd.read_csv(RESULTS / "wp2_reference.csv").pivot(
        index="task", columns="controller", values="test_score")
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharey=True)
    for col, (task, title) in enumerate(TASKS.items()):
        eye = data[(data.family == "eye_only") & (data.task == task)].test_score.iloc[0]
        for row, readout in enumerate(READOUTS):
            ax = axes[row, col]
            block = data[(data.task == task) & (data.readout == readout)]
            real = summary[(summary.task == task) & (summary.readout == readout)
                           & (summary.family == "real")].iloc[0]
            real_band(ax, *performance(task, [real["mean"], real.ci_low, real.ci_high], reference))
            ax.axhline(performance(task, eye, reference), color=style.SECONDARY, lw=1.1,
                       ls=style.REFERENCE, zorder=2)
            strip(ax, {f: performance(task, g.test_score, reference)
                       for f, g in block.groupby("family") if f in FAMILIES}, rng)
            ax.set_ylim(-0.14, 1.06)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
            if row == 0:
                ax.set_title(title)
        nulls = data[data.family.isin(FAMILIES)].groupby("family").seed.nunique().max()
    axes[0, 0].set_ylabel("Read from the\ndescending neurons")
    axes[1, 0].set_ylabel("Read from\nall neurons")
    fig.supylabel("Performance (0 = no control, 1 = ideal controller)", fontsize=8.5,
                  color=style.SECONDARY, x=0.0)
    handles = [
        (Line2D([], [], color=style.REAL, lw=1.6), "real network (first run)"),
        (Patch(color=style.REAL, alpha=0.13, lw=0), "its 95% interval (test episodes)"),
        (Line2D([], [], ls="", marker="o", ms=4.5, color=style.CONTEXT, markeredgecolor="white"),
         f"null networks ({nulls} per family; bar = mean)"),
        (Line2D([], [], color=style.SECONDARY, lw=1.1, ls=style.REFERENCE), "eye only, no brain"),
    ]
    fig.legend(*zip(*handles), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.06),
               handlelength=2.2, columnspacing=1.4)
    fig.tight_layout(h_pad=1.2, w_pad=0.8)
    fig.savefig(FIG / f"wp2_tasks{noise}.png")
    plt.close(fig)
    print("wrote", FIG / f"wp2_tasks{noise}.png")


DELAYS = [f"r2_delay_{k}" for k in range(1, 31)]


def legend(fig, handles, ncol, y=1.06):
    fig.legend(*zip(*handles), loc="upper center", ncol=ncol, bbox_to_anchor=(0.5, y),
               handlelength=2.2, columnspacing=1.4)


def null_dots(count):
    return (Line2D([], [], ls="", marker="o", ms=4.5, color=style.CONTEXT,
                   markeredgecolor="white"), f"null networks ({count} per family; bar = mean)")


def memory(noise=""):
    """figures/wp2_memory{noise}.png: capacity per network, and recall per delay."""
    data = pd.read_csv(RESULTS / f"wp2_memory{noise}.csv")
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), sharey="col",
                             gridspec_kw={"width_ratios": [1, 1.7]})
    delays = np.arange(1, len(DELAYS) + 1)
    top = 0.0
    for row, readout in enumerate(READOUTS):
        block = data[data.readout == readout]
        ax = axes[row, 0]
        ax.axhline(block[block.family == "real"].test_capacity.iloc[0], color=style.REAL,
                   lw=1.6, zorder=2)
        strip(ax, {f: g.test_capacity.to_numpy() for f, g in block.groupby("family")
                   if f in FAMILIES}, rng)
        ax.set_ylim(0, 7)
        ax = axes[row, 1]
        for family in ("N0", "N2", "N1", "N3", "N4", "real"):  # real last, on top
            colour, dash = style.LINES[family]
            curve = block[block.family == family][DELAYS].clip(lower=0).mean()
            top = max(top, curve.max())
            ax.plot(delays, curve, color=colour, ls=dash, lw=2.0 if family == "real" else 1.3,
                    zorder=3 if family == "real" else 2)
        ax.set_xlim(1, len(DELAYS))
        ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
        ax.set_ylabel("Test R²")
    # The right column shares one y-axis: set it once both rows are drawn, or the
    # first row's range clips the second.
    axes[0, 1].set_ylim(0, 1.05 * top)
    axes[0, 0].set_title("Memory capacity (sum of R²)")
    axes[0, 1].set_title("Recall of the screen flicker k steps back (mean per family)")
    axes[0, 0].set_ylabel("Read from the\ndescending neurons")
    axes[1, 0].set_ylabel("Read from\nall neurons")
    axes[1, 1].set_xlabel("Delay k (steps)")
    nulls = data[data.family.isin(FAMILIES)].groupby("family").seed.nunique().max()
    handles = [(Line2D([], [], color=style.REAL, lw=1.8), "real network"), null_dots(nulls)]
    handles += [(Line2D([], [], color=style.LINES[f][0], ls=style.LINES[f][1], lw=1.3),
                 style.NAMES[f]) for f in FAMILIES]
    legend(fig, handles, ncol=4, y=1.09)
    fig.tight_layout(h_pad=1.2, w_pad=1.2)
    fig.savefig(FIG / f"wp2_memory{noise}.png")
    plt.close(fig)
    print("wrote", FIG / f"wp2_memory{noise}.png")


BALL = {"r2_ball_x": "Ball's left–right position", "r2_ball_vx": "Ball's left–right speed"}


def decoding():
    """figures/wp2_decoding.png: the hidden ball, decoded while it is invisible."""
    data = pd.read_csv(RESULTS / "wp2_decoding.csv")
    band = data[(data.game == "hidden") & (data.rows == "band")]
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.4), sharey=True)
    for col, (target, title) in enumerate(BALL.items()):
        eye = band[band.readout == "eye"][target].iloc[0]
        for row, readout in enumerate(READOUTS):
            ax = axes[row, col]
            block = band[band.readout == readout]
            ax.axhline(block[block.family == "real"][target].iloc[0], color=style.REAL,
                       lw=1.6, zorder=2)
            ax.axhline(eye, color=style.SECONDARY, lw=1.1, ls=style.REFERENCE, zorder=2)
            strip(ax, {f: g[target].to_numpy() for f, g in block.groupby("family")
                       if f in FAMILIES}, rng)
            ax.set_ylim(-0.1, 1.0)
            if row == 0:
                ax.set_title(title)
    axes[0, 0].set_ylabel("Read from the\ndescending neurons")
    axes[1, 0].set_ylabel("Read from\nall neurons")
    fig.supylabel("Test R² while the ball is hidden", fontsize=8.5, color=style.SECONDARY, x=0.0)
    nulls = band[band.family.isin(FAMILIES)].groupby("family").seed.nunique().max()
    legend(fig, [(Line2D([], [], color=style.REAL, lw=1.6), "real network"), null_dots(nulls),
                 (Line2D([], [], color=style.SECONDARY, lw=1.1, ls=style.REFERENCE),
                  "eye only, no brain")], ncol=3)
    fig.tight_layout(h_pad=1.2, w_pad=0.8)
    fig.savefig(FIG / "wp2_decoding.png")
    plt.close(fig)
    print("wrote", FIG / "wp2_decoding.png")


def networks(name):
    return len(pd.read_csv(RESULTS / name, usecols=["family", "seed"]).drop_duplicates())


def main(which):
    style.apply()
    if which in ("tasks", "all"):
        tasks()
        if (RESULTS / "wp2_summary_relative.csv").exists():
            tasks("_relative")
    if which in ("memory", "all"):
        memory()
        # The relative-noise file grows while its run is going: draw it once complete.
        if ((RESULTS / "wp2_memory_relative.csv").exists()
                and networks("wp2_memory_relative.csv") >= networks("wp2_memory.csv")):
            memory("_relative")
    if which in ("decoding", "all"):
        decoding()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
