"""A film of one signal on its way through the brain, for the talk and the report.

    .venv/bin/python experiments/film.py

A dark bar appears on the fly's right and stays there. Nothing is trained and
nothing is noisy. A neuron lights up once it has reached half of its own
strongest answer, so the film shows when each part of the brain gets the news,
not how loud it is. Left: the real wiring. Right: N1, the same neurons with the
same numbers of links to random partners. Every neuron is drawn at its true
position in the fly's head, seen from the front. Both networks run at the same
recurrent strength, 0.5, as in wp3_damage.py. The delay does not hinge on it:
the median output needs 17-18 steps in the real network at 0.25, 0.5 and 1, and
9-10 steps in N1 at 0.25 and 0.5. Above that the networks start to ring, and
"half of the strongest answer" loses its meaning.

Outputs: figures/film_signal.gif (and .mp4 if ffmpeg is there),
figures/film_strip.png (six moments, for the report) and
results/film_latency.csv (when each class of neurons gets the news).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import wp2  # noqa: E402  (also puts src/ on the path)
import wp2_style as style  # noqa: E402
from tasks import bar  # noqa: E402
from wp4_innate import respond  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402  (after wp2_style picks the backend)
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

FIG = ROOT / "figures"
RHO, STEPS, SHOWN, ANGLE, PIXELS = 0.5, 60, 30, 60.0, 260
MOMENTS = (2, 5, 8, 11, 15, 20)
NETWORKS = (("real", "Real wiring"), ("N1", "Random partners, same number of links"))
DARK = "#101418"
GLOW = LinearSegmentedColormap.from_list("glow", ["#26303a", "#2a78d6", "#9cc7ff", "#ffffff"])


def arrival(family):
    """Step at which every neuron reaches half of its own largest answer."""
    net, eye, _ = wp2.setup()
    drive = -(eye.B @ bar.screens(eye, np.array([ANGLE])))
    activity = np.abs(respond(wp2.weights(family, 0), RHO, (drive for _ in range(STEPS)), np.arange(net.n))[:, :, 0])
    peak = activity.max(axis=0)
    when = (activity >= peak / 2).argmax(axis=0).astype(float) + 1
    when[peak == 0] = np.inf
    return when


def main():
    style.apply()
    net, _, outputs = wp2.setup()
    x, y = net.nodes.pos_x.to_numpy(float), net.nodes.pos_y.to_numpy(float)
    known = np.isfinite(x) & np.isfinite(y)
    span = max(np.ptp(x[known]), np.ptp(y[known]))
    columns = np.clip(((x - np.nanmin(x)) / span * PIXELS), 0, PIXELS - 1)
    lines = np.clip(((y - np.nanmin(y)) / span * PIXELS), 0, PIXELS - 1)
    columns, lines = np.where(known, columns, 0).astype(int), np.where(known, lines, 0).astype(int)
    height, width = lines[known].max() + 1, columns[known].max() + 1
    crowd = np.zeros((height, width))
    np.add.at(crowd, (lines[known], columns[known]), 1)

    when = {family: arrival(family) for family, _ in NETWORKS}
    group = net.nodes.super_class.replace({"visual_projection": "eye to brain", "optic": "eye (optic lobes)",
                                           "central": "central brain", "descending": "outputs (descending)"})
    table = pd.DataFrame({"class": group} | {f"{f}": when[f] for f, _ in NETWORKS})
    table = table[table["class"].isin(["eye (optic lobes)", "eye to brain", "central brain", "outputs (descending)"])]
    quantiles = table.groupby("class").quantile([0.1, 0.5, 0.9]).unstack()
    quantiles.columns = [f"{family}_{int(100 * q)}%" for family, q in quantiles.columns]
    print(quantiles.to_string())
    quantiles.to_csv(wp2.OUT / "film_latency.csv")

    def picture(family, step):
        lit = np.zeros((height, width))
        ready = known & (when[family] <= step)
        np.add.at(lit, (lines[ready], columns[ready]), 1)
        return np.where(crowd > 0, lit / np.maximum(crowd, 1), np.nan)

    reached = {f: [(when[f][outputs] <= t).mean() * 100 for t in range(SHOWN + 1)] for f, _ in NETWORKS}

    # ---- the film
    fig = plt.figure(figsize=(9.6, 4.9), facecolor=DARK, dpi=110)
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 0.5], hspace=0.1, wspace=0.04,
                            left=0.09, right=0.97, top=0.86, bottom=0.12)
    shown = []
    for k, (family, title) in enumerate(NETWORKS):
        ax = fig.add_subplot(grid[0, k])
        ax.set_title(title, color="white", fontsize=11, loc="center")
        ax.axis("off")
        shown.append(ax.imshow(picture(family, 0), cmap=GLOW, vmin=0, vmax=1, interpolation="nearest"))
    ax = fig.add_subplot(grid[1, :], facecolor=DARK)
    lines_drawn = [ax.plot([], [], color=c, lw=2.4)[0] for c in ("#5aa2f5", "#ff9a6b")]
    ax.set(xlim=(0, SHOWN), ylim=(0, 104))
    ax.set_xlabel("time steps since the bar appeared", color="#c9ced4", fontsize=9)
    ax.set_ylabel("% of outputs\nwith the news", color="#c9ced4", fontsize=9)
    ax.tick_params(colors="#c9ced4", labelcolor="#c9ced4", labelsize=8)
    ax.grid(color="#2c3640", lw=0.6)
    for spine in ax.spines.values():
        spine.set_color("#46525e")
    for (family, _), name, colour in zip(NETWORKS, ("real wiring", "random"), ("#5aa2f5", "#ff9a6b")):
        middle = next(t for t, v in enumerate(reached[family]) if v >= 50)
        ax.text(middle + 0.8, 38, name, color=colour, fontsize=10)
    heading = fig.suptitle("", color="white", fontsize=12, y=0.975)

    def frame(step):
        for image, (family, _) in zip(shown, NETWORKS):
            image.set_data(picture(family, step))
        for drawn, (family, _) in zip(lines_drawn, NETWORKS):
            drawn.set_data(range(step + 1), reached[family][:step + 1])
        heading.set_text(f"A bar appears on the right: who has heard of it after {step} step{'s' * (step != 1)}?")
        return [*shown, *lines_drawn, heading]

    film = FuncAnimation(fig, frame, frames=[0] * 3 + list(range(SHOWN + 1)) + [SHOWN] * 12, blit=False)
    film.save(FIG / "film_signal.gif", writer=PillowWriter(fps=6), savefig_kwargs={"facecolor": DARK})
    print("wrote figures/film_signal.gif")
    if FFMpegWriter.isAvailable():
        film.save(FIG / "film_signal.mp4", writer=FFMpegWriter(fps=6, bitrate=2400), savefig_kwargs={"facecolor": DARK})
        print("wrote figures/film_signal.mp4")
    plt.close(fig)

    # ---- six moments for the report
    fig, axes = plt.subplots(2, len(MOMENTS), figsize=(10.2, 2.35), layout="constrained")
    paper = LinearSegmentedColormap.from_list("paper", ["#e6e8ea", "#8fbcf0", "#2a78d6", "#0d366b"])
    for row, (family, title) in zip(axes, NETWORKS):
        for ax, step in zip(row, MOMENTS):
            drawn = ax.imshow(picture(family, step), cmap=paper, vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_xlabel(f"{reached[family][step]:.0f}% of outputs", fontsize=8)
            if family == "real":
                ax.set_title(f"step {step}", loc="center")
        row[0].set_ylabel("real wiring" if family == "real" else "random partners\n(N1)", color=style.INK, fontsize=8.5)
    bar_ax = fig.colorbar(drawn, ax=axes, shrink=0.75, aspect=24, pad=0.01)
    bar_ax.set_label("share of neurons that have reacted", fontsize=8)
    bar_ax.outline.set_visible(False)
    fig.savefig(FIG / "film_strip.png")
    plt.close(fig)
    print("wrote figures/film_strip.png")


if __name__ == "__main__":
    main()
