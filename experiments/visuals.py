"""Figures for the checkpoint talk.

    .venv/bin/python experiments/visuals.py [findings|animation|html]

The animation is preliminary: one sample per shuffle, one noise level.
"""

import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter

import wp2
from wp2 import ROOT, TEST, bar

REAL, N1, N3, GREY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#8a8a86", "#222222"
FIG = ROOT / "figures"
NOISE = 1e-5
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10, "text.color": INK})


def findings():
    s = pd.read_csv(ROOT / "results" / "structure_summary.csv").set_index(["statistic", "null"])
    c = pd.read_csv(ROOT / "results" / "communities_null.csv").groupby("family").mean(numeric_only=True)
    figure, axes = plt.subplots(2, 2, figsize=(11, 7.5))

    def bars(axis, names, values, colours, title, fmt):
        drawn = axis.bar(names, values, color=colours, width=0.6)
        axis.bar_label(drawn, fmt=fmt, padding=2)
        axis.set_title(title, loc="left", fontweight="bold")
        axis.set_yticks([])
        axis.spines["left"].set_visible(False)
        axis.margins(y=0.15)

    names = ["Real brain", "N1\nsame degrees", "N3\nsame regions too"]
    for axis, stat, title in ((axes[0, 0], "reciprocity", "Links that go both ways"),
                              (axes[0, 1], "avg_clustering", "Clustering")):
        values = [s.loc[(stat, "N1"), "real"], s.loc[(stat, "N1"), "null_mean"],
                  s.loc[(stat, "N3"), "null_mean"]]
        bars(axis, names, values, [REAL, N1, N3], title, "%.3f")
    bars(axes[1, 0], names, [c.loc[f, "modularity"] for f in ("real", "N1", "N3")],
         [REAL, N1, N3], "Strength of communities (modularity)", "%.2f")

    axis = axes[1, 1]
    labels = ["Excitatory pair,\nboth ways", "Excitatory-inhibitory\npair, both ways",
              "Feed-forward\ninhibition"]
    ratio = [s.loc[(k, "N4"), "ratio"] for k in ("mutual_ee", "mutual_ei", "ff_ei")]
    drawn = axis.barh(labels[::-1], ratio[::-1], color=REAL, height=0.55)
    axis.bar_label(drawn, fmt="%.2fx", padding=3)
    axis.axvline(1, color=GREY, linestyle="--", linewidth=1)
    axis.set_title("Real compared with N4 (inhibitors shuffled)", loc="left", fontweight="bold")
    axis.set_xlim(0, 2)
    axis.set_xlabel("1x = same as chance")
    figure.tight_layout(h_pad=2.5, w_pad=3)
    figure.savefig(FIG / "findings.png", dpi=170)


def trajectories():
    """Bar angle over one test episode for each controller."""
    net, eye, outputs = wp2.setup()
    wp2.NOISE = NOISE
    start, velocity = wp2.episodes(TEST)

    def run(policy, brain):
        angle, track = start.copy(), []
        for t, v in enumerate(velocity):
            seen = brain.step(bar.screens(eye, angle)) if brain else None
            turn = np.clip(policy(seen, angle), -1, 1) if t >= bar.BURN_IN else 0.0
            angle = bar.wrap(angle + v - bar.MAX_TURN * turn)
            track.append(angle)
        return np.array(track)[bar.BURN_IN:]

    tracks = {"Perfect controller": run(lambda s, a: bar.ideal(a), None)}
    for name, family in (("Shuffled brain (N1)", "N1"), ("Real fly brain", "real")):
        w = wp2.normalise((net if family == "real" else wp2.sample(net, family, 0)).matrix())
        tried = [(*wp2.fit_and_validate(w, outputs, rho), rho) for rho in (0.25, 0.5, 1, 2, 3)]
        _, _, readout, brain, rho = min(tried, key=lambda t: t[0])
        tracks[name] = run(lambda s, a: readout.predict(s), brain(len(start), 4))
        print(name, "rho", rho, "mean error", np.abs(tracks[name]).mean(), flush=True)
    tracks["No steering"] = run(lambda s, a: np.zeros(len(a)), None)
    return tracks


def animation():
    tracks = trajectories()
    # the typical episode for the real brain, not the best or worst one
    per_episode = np.abs(tracks["Real fly brain"]).mean(axis=0)
    k = int(np.argsort(per_episode)[len(per_episode) // 2])
    colours = [GREY, N1, REAL, GREY]
    means = {n: np.abs(t).mean() for n, t in tracks.items()}

    figure = plt.figure(figsize=(11, 4.2))
    needles = []
    for i, (name, colour) in enumerate(zip(tracks, colours)):
        axis = figure.add_subplot(1, 4, i + 1, projection="polar")
        axis.set_theta_zero_location("N")
        axis.set_theta_direction(-1)
        axis.set_ylim(0, 1)
        axis.set_yticks([])
        axis.set_xticks(np.radians([0, 90, 180, 270]), ["front", "right", "back", "left"])
        axis.plot(0, 0, "o", color=INK, markersize=9)
        axis.set_title(f"{name}\naverage error {means[name]:.0f}°", color=INK, pad=16)
        needles.append(axis.plot([], [], color=colour, linewidth=7, solid_capstyle="round")[0])
    figure.suptitle("Steering test: keep the bar in front of the fly", fontweight="bold")
    figure.text(0.5, 0.03, "One typical episode. Preliminary: one shuffle sample, one noise "
                "level. Averages are over 40 episodes.", ha="center", color=GREY)
    figure.subplots_adjust(top=0.72, bottom=0.13, left=0.05, right=0.95, wspace=0.8)

    def draw(t):
        for needle, track in zip(needles, tracks.values()):
            a = np.radians(track[t, k])
            needle.set_data([a, a], [0.65, 0.95])
        return needles

    frames = range(0, len(tracks["No steering"]), 2)
    FuncAnimation(figure, draw, frames=frames).save(
        FIG / "bar_test.gif", writer=PillowWriter(fps=15), dpi=100)
    draw(len(tracks["No steering"]) // 2)
    figure.savefig(FIG / "bar_test_still.png", dpi=120)


def html():
    """Interactive replay of every test episode."""
    tracks = trajectories()
    per_episode = np.abs(tracks["Real fly brain"]).mean(axis=0)
    velocity = wp2.episodes(TEST)[1][bar.BURN_IN:]
    data = {"tracks": {n: np.round(t, 1).tolist() for n, t in tracks.items()},
            "velocity": np.round(velocity, 2).tolist(),
            "typical": int(np.argsort(per_episode)[len(per_episode) // 2])}
    page = (ROOT / "experiments" / "bar_test_template.html").read_text()
    (FIG / "bar_test.html").write_text(page.replace("/*DATA*/", json.dumps(data)))


if __name__ == "__main__":
    for step in sys.argv[1:] or ["findings", "animation", "html"]:
        globals()[step]()
