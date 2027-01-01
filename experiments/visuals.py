"""Figures for the checkpoint talk.

    .venv/bin/python experiments/visuals.py [findings|animation|html|pong_animation]

The replays show the real brain and one shuffled copy (N1, seed 0) at the settings of the
main runs: relative readout noise, and the recurrent strength each network chose in
results/wp2_tasks_relative.csv. Every replay is checked against the score stored there.
"""

import json
import sys
from functools import lru_cache

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter

import wp2
from wp2 import ROOT, TASKS, bar
from tasks import pong
from wp2_relative import relative_noise

REAL, N1, N3, GREY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#8a8a86", "#222222"
FIG = ROOT / "figures"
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


def trained(task, family):
    """Readout and brain of one network as in the main runs, and its stored test score."""
    _, eye, outputs = wp2.setup()
    alone = family == "eye_only"
    table = pd.read_csv(ROOT / "results" / "wp2_tasks_relative.csv")
    row = table[(table.task == task.name) & (table.family == family) & (table.seed == 0)
                & (table.readout == ("eye" if alone else "descending"))].iloc[0]
    w, features, rho = None if alone else wp2.weights(family, 0), eye.index if alone else outputs, row.rho
    wp2.NOISE = relative_noise(task, w, features, rho, alone)
    _, _, readout, brain = wp2.fit_and_validate(task, w, features, rho, from_input=alone)
    return readout, brain(task.test[0], wp2.SEEDS["test_brain"]), row.test_score


def check(name, score, stored, tolerance):
    print(f"{name}: {score:.4f}, stored {stored:.4f}", flush=True)
    assert abs(score - stored) < tolerance, "the replay does not match the main run"


@lru_cache(maxsize=1)
def trajectories():
    """Bar angle over one test episode for each controller."""
    _, eye, _ = wp2.setup()
    spec = TASKS["bar"].episodes("test")
    start, velocity = spec["start"], spec["velocity"]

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
        readout, brain, stored = trained(TASKS["bar"], family)
        tracks[name] = run(lambda s, a: readout.predict(s), brain)
        check(f"bar, {name}", np.abs(tracks[name]).mean(), stored, 1.0)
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
    figure.text(0.5, 0.03, "One typical episode. One shuffled network (N1). "
                "Averages are over the 40 test episodes of the first run.", ha="center", color=GREY)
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
    velocity = TASKS["bar"].episodes("test")["velocity"][bar.BURN_IN:]
    data = {"tracks": {n: np.round(t, 1).tolist() for n, t in tracks.items()},
            "velocity": np.round(velocity, 2).tolist(),
            "typical": int(np.argsort(per_episode)[len(per_episode) // 2])}
    page = (ROOT / "experiments" / "bar_test_template.html").read_text()
    (FIG / "bar_test.html").write_text(page.replace("/*DATA*/", json.dumps(data)))


# ------------------------------------------------------------------ Pong

EYE = "#6b4fbb"


def pong_play(task, brain, policy):
    """Replay `task`'s test episodes, recording ball, paddle and score."""
    _, eye, _ = wp2.setup()
    spec = task.episodes("test")
    game = pong.Game(spec, task.options["hidden"])
    keys = ("bx", "by", "px", "returned", "missed")
    track = {k: [] for k in keys}
    for t in range(len(spec["kick"])):
        seen = brain.step(game.screens(eye)) if brain is not None else None
        action = policy(seen, game) if t >= bar.BURN_IN else 0.0
        game.advance(t, action, score=t >= bar.BURN_IN)
        for k in keys:
            track[k].append(getattr(game, k).copy())
    return {k: np.array(v)[bar.BURN_IN:] for k, v in track.items()}


def pong_games(hidden):
    task = TASKS["pong_hidden" if hidden else "pong"]
    games = {"Perfect controller": pong_play(task, None, pong.ideal_policy)}
    for name, family in (("Eye only (no brain)", "eye_only"), ("Shuffled brain (N1)", "N1"), ("Real fly brain", "real")):
        readout, brain, stored = trained(task, family)
        games[name] = g = pong_play(task, brain, lambda s, _: readout.predict(s))
        returned, missed = g["returned"][-1], g["missed"][-1]
        check(f"{task.name}, {name}", (returned / np.maximum(returned + missed, 1)).mean(), stored, 0.04)
    games["No steering"] = pong_play(task, None, lambda s, g: 0.0)
    return games


def pong_animation():
    rows = {False: pong_games(False), True: pong_games(True)}
    colours = [GREY, EYE, N1, REAL, GREY]
    names = list(rows[False])
    # a typical episode for the real brain (median share returned, visible level)
    real = rows[False]["Real fly brain"]
    share = real["returned"][-1] / np.maximum(real["returned"][-1] + real["missed"][-1], 1)
    k = int(np.argsort(share)[len(share) // 2])

    figure, axes = plt.subplots(2, len(names), figsize=(16, 7.4))
    artists = []
    for r, hidden in enumerate((False, True)):
        for c, (name, colour) in enumerate(zip(names, colours)):
            g = rows[hidden][name]
            returned, missed = g["returned"][-1], g["missed"][-1]
            mean = (returned / np.maximum(returned + missed, 1)).mean()
            axis = axes[r, c]
            axis.set(xlim=(-pong.AZIMUTH - 5, pong.AZIMUTH + 5),
                     ylim=(pong.BOTTOM - 12, pong.TOP + 5), xticks=[], yticks=[])
            for side in ("left", "bottom"):
                axis.spines[side].set_visible(False)
            axis.add_patch(plt.Rectangle((-pong.AZIMUTH, pong.BOTTOM), 2 * pong.AZIMUTH,
                                         pong.TOP - pong.BOTTOM, fill=False, color=GREY, lw=1))
            if hidden:
                low, high = (pong.BOTTOM + (pong.TOP - pong.BOTTOM) * h for h in pong.HIDDEN)
                axis.add_patch(plt.Rectangle((-pong.AZIMUTH, low), 2 * pong.AZIMUTH, high - low,
                                             color="#d9d9d6", lw=0))
                axis.text(0, (low + high) / 2, "ball hidden here", ha="center", va="center",
                          color=GREY, fontsize=8)
            title = f"{name}\nreturned {mean:.0%} on average" if r == 0 else f"returned {mean:.0%}"
            axis.set_title(title, color=INK, fontsize=10)
            paddle, = axis.plot([], [], color=colour, lw=6, solid_capstyle="butt")
            ball, = axis.plot([], [], "o", color=INK, markersize=9)
            count = axis.text(0, pong.BOTTOM - 8, "", ha="center", color=INK, fontsize=9)
            artists.append((hidden, g, paddle, ball, count))
    axes[0, 0].set_ylabel("Ball always visible", fontsize=11, fontweight="bold")
    axes[1, 0].set_ylabel("Ball hidden mid-flight\n(needs memory)", fontsize=11,
                          fontweight="bold")
    figure.suptitle("Pong: move the paddle to return the ball", fontweight="bold")
    figure.text(0.5, 0.015, "One typical episode, the same balls for every controller. "
                "One shuffled network (N1). "
                "Averages are over the 40 test episodes of the first run.", ha="center", color=GREY)
    figure.subplots_adjust(top=0.86, bottom=0.06, left=0.05, right=0.99, wspace=0.08, hspace=0.3)

    def draw(t):
        out = []
        for hidden, g, paddle, ball, count in artists:
            px = pong.AZIMUTH * g["px"][t, k]
            paddle.set_data([px - pong.AZIMUTH * pong.PADDLE, px + pong.AZIMUTH * pong.PADDLE],
                            [pong.BOTTOM, pong.BOTTOM])
            by = g["by"][t, k]
            ball.set_data([pong.AZIMUTH * g["bx"][t, k]],
                          [pong.BOTTOM + (pong.TOP - pong.BOTTOM) * by])
            # the brain cannot see the ball in the band: draw it faint there
            ball.set_alpha(0.25 if hidden and pong.HIDDEN[0] < by < pong.HIDDEN[1] else 1)
            count.set_text(f"returned {g['returned'][t, k]:.0f}   missed {g['missed'][t, k]:.0f}")
            out += [paddle, ball, count]
        return out

    steps = len(artists[0][1]["px"])
    FuncAnimation(figure, draw, frames=range(steps)).save(
        FIG / "pong_test.gif", writer=PillowWriter(fps=20), dpi=80)
    draw(steps // 2)
    figure.savefig(FIG / "pong_test_still.png", dpi=110)


if __name__ == "__main__":
    for step in sys.argv[1:] or ["findings", "animation", "html"]:
        globals()[step]()
