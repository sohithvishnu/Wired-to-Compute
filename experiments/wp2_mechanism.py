"""Why does the real wiring deliver less to its outputs? Distance and signal from the eye.

    .venv/bin/python experiments/wp2_mechanism.py         # distances and signal
    .venv/bin/python experiments/wp2_mechanism.py lags    # when the information arrives
    .venv/bin/python experiments/wp2_mechanism.py figures # redraw both figures from results/

For the real network and a few null samples:

1. Hop distance from the eye (the L1-L3 neurons the screen drives) to every
   neuron, following link direction (breadth-first search).
2. Open-loop bar episodes, noise-free, at the rho each network chose on the
   bar task in WP2 (results/wp2_tasks.csv). By hop distance: the typical
   activity spread of a neuron, and how well a linear readout recovers the
   ideal turn from an equal-sized random group of neurons (held-out R^2),
   with no readout noise and with the WP2 noise of 1e-3. The same for the
   descending neurons, which the WP2 readout uses.

Outputs: results/wp2_paths.csv, results/wp2_signal_by_distance.csv,
figures/wp2_mechanism.png.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import wp2  # noqa: E402  (also puts src/ on the path)
from reservoir import ridge_path  # noqa: E402
from tasks.common import BURN_IN  # noqa: E402

NETWORKS = [("real", 0), ("N0", 0), ("N1", 0), ("N1", 1), ("N3", 0), ("N3", 1), ("N4", 0)]
MAX_HOP = 8           # distances above this are pooled
TRAIN_EPISODES = 30   # of the 40 training episodes; the rest are held out
PENALTIES = (0.1, 1.0, 10.0, 100.0, 1000.0)
NOISE = 1e-3          # the WP2 readout noise


def hop_distance(w, sources):
    """Steps from the nearest source to every node along links (-1: unreachable)."""
    step = (w != 0).astype(np.float32).tocsr()  # W[i, j] != 0: a link j -> i
    dist = np.full(w.shape[0], -1)
    dist[sources] = 0
    frontier = np.zeros(w.shape[0], np.float32)
    frontier[sources] = 1
    d = 0
    while frontier.any():
        d += 1
        reached = (step @ frontier > 0) & (dist < 0)
        dist[reached] = d
        frontier = reached.astype(np.float32)
    return dist


def held_out_r2(x, y, episodes, noise, rng):
    """Best held-out R^2 of a ridge readout of y from the columns of x."""
    if noise:
        x = x + noise * rng.standard_normal(x.shape).astype(np.float32)
    train = (np.arange(len(y)) % episodes) < TRAIN_EPISODES
    readouts = ridge_path(np.array(x[train], np.float64), y[train], PENALTIES)
    test_y = y[~train]
    total = ((test_y - test_y.mean()) ** 2).sum()
    return max(1 - ((r.predict(x[~train]) - test_y) ** 2).sum() / total for r in readouts)


def chosen_rho(family, seed):
    runs = pd.read_csv(ROOT / "results" / "wp2_tasks.csv")
    r = runs[(runs.task == "bar") & (runs.readout == "descending")
             & (runs.family == family) & (runs.seed == seed)]
    return float(r.rho.iloc[0])


def analyse(family, seed):
    net, eye, outputs = wp2.setup()
    w = wp2.weights(family, seed)
    rho = chosen_rho(family, seed)
    dist = hop_distance(w, eye.index)

    paths = []
    for d in sorted(set(dist)):
        paths.append({"family": family, "seed": seed, "hop": int(d),
                      "neurons": int((dist == d).sum()),
                      "descending": int((dist[outputs] == d).sum())})

    task = wp2.TASKS["bar"]
    wp2.NOISE = 0.0  # clean activity; noise is added per group below
    episodes = task.train[0]
    brain = wp2.make_brain(w, None, rho, False, episodes, wp2.SEEDS["train_brain"])
    x, y = task.collect(brain, eye)  # rows: sampled steps x episodes; all neurons
    spread = x.std(axis=0)

    rng = np.random.default_rng(seed + 7)
    pooled = np.minimum(dist, MAX_HOP + 1)
    groups = {f"hop {h}" if h <= MAX_HOP else f"hop >{MAX_HOP}": np.flatnonzero(pooled == h)
              for h in range(MAX_HOP + 2)}
    groups["unreachable from the eye"] = np.flatnonzero(dist < 0)
    groups["descending"] = outputs
    signal = []
    for name, members in groups.items():
        if len(members) < 50:
            continue
        size = len(outputs)  # equal-sized groups: as many as the readout uses
        pick = members if len(members) <= size else rng.choice(members, size, replace=False)
        part = x[:, pick]
        signal.append({
            "family": family, "seed": seed, "rho": rho, "group": name,
            "neurons_in_group": len(members), "neurons_used": len(pick),
            "spread_median": float(np.median(spread[pick])),
            "spread_p95": float(np.percentile(spread[pick], 95)),
            "r2_clean": float(held_out_r2(part, y, episodes, 0.0, rng)),
            "r2_noise_1e-3": float(held_out_r2(part, y, episodes, NOISE, rng)),
        })
    del x
    return paths, signal


ORDER = ("real", "N0", "N1", "N3", "N4")  # drawing and legend order


def figure(paths, signal):
    """figures/wp2_mechanism.png. One sample per null family (seed 0); the
    second samples of N1 and N3 in the result files give the same curves."""
    import wp2_style as style
    import matplotlib.pyplot as plt

    style.apply()
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    first = paths[(paths.seed == 0) & (paths.hop >= 0)]
    for family in ORDER:
        d = first[first.family == family]
        if family == "N4" or d.empty:  # N4 has the real wiring: the same distances
            continue
        style.line(axes[0], d.hop, d.descending / d.descending.sum(), family)
    axes[0].set(xlabel="steps from the eye", ylabel="share of descending neurons",
                title="a  Distance to the outputs")

    hops = signal[signal.group.str.startswith("hop") & (signal.seed == 0)].copy()
    hops["h"] = hops.group.str.extract(r"(\d+)").astype(int)
    for family in ORDER:
        d = hops[hops.family == family].sort_values("h")
        style.line(axes[1], d.h, d.spread_median, family, label=False)
        style.line(axes[2], d.h, d.r2_clean, family, label=False)
    axes[1].set_yscale("log")
    axes[1].axhline(NOISE, color=style.SECONDARY, lw=1.1, ls=style.REFERENCE)
    # Lower left, under the line: every curve is far above it there.
    axes[1].text(-0.3, NOISE / 1.7, "readout noise", ha="left", va="top", fontsize=7.5,
                 color=style.SECONDARY)
    axes[1].set(xlabel="steps from the eye", ylabel="median activity spread",
                title="b  Signal left")
    axes[2].set(xlabel="steps from the eye", ylabel="held-out R² of the ideal turn",
                ylim=(-0.05, 1.03), title="c  Information left")
    for ax in axes:
        ax.set_xticks(range(0, MAX_HOP + 2, 2))
    handles = [plt.Line2D([], [], color=style.LINES[f][0], ls=style.LINES[f][1], marker="o",
                          ms=3.6, mec="white", mew=0.6) for f in ORDER]
    fig.legend(handles, [style.NAMES[f] for f in ORDER], loc="upper center", ncol=5,
               bbox_to_anchor=(0.5, 1.09), handlelength=2.4, columnspacing=1.2)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(ROOT / "figures" / "wp2_mechanism.png")
    plt.close(fig)


LAGS = range(0, 21)


def lag_profile(family, seed):
    """Held-out R^2 of the ideal turn at time t from the descending neurons at t + lag.

    Open-loop bar episodes as in `analyse`, every step recorded, with the WP2
    readout noise. A peak at a large lag means the information reaches the
    outputs late, which hurts closed-loop steering even when it is there.
    """
    net, eye, outputs = wp2.setup()
    w = wp2.weights(family, seed)
    rho = chosen_rho(family, seed)
    task = wp2.TASKS["bar"]
    wp2.NOISE = NOISE
    episodes, steps = task.train
    brain = wp2.make_brain(w, outputs, rho, False, episodes, wp2.SEEDS["train_brain"])
    rng = np.random.default_rng(wp2.SEEDS["train_world"])
    # the bar's path, as in tasks.bar.collect, every step kept
    from tasks import bar
    angle = rng.uniform(-140, 140, episodes)
    velocity = bar.drift(steps, episodes, rng, sd=6.0)
    states, targets = [], []
    for t in range(steps):
        states.append(brain.step(bar.screens(eye, angle)))
        targets.append(bar.ideal(angle))
        angle = angle + velocity[t]
        bounce = np.abs(angle) > 150
        angle = np.where(bounce, np.sign(angle) * 300 - angle, angle)
        velocity[t + 1:, bounce] *= -1
    states, targets = np.stack(states), np.stack(targets)  # (steps, episodes, n), (steps, episodes)
    rows = []
    start = BURN_IN
    for lag in LAGS:
        x = states[start + lag:].reshape(-1, states.shape[2])
        y = targets[start:steps - lag].reshape(-1)
        rows.append({"family": family, "seed": seed, "rho": rho, "lag": lag,
                     "r2": float(held_out_r2(x, y, episodes, 0.0, rng))})
    return rows


def lags():
    out = []
    for family, seed in NETWORKS:
        out += lag_profile(family, seed)
        d = pd.DataFrame(out)
        d = d[(d.family == family) & (d.seed == seed)]
        best = d.loc[d.r2.idxmax()]
        print(f"{family} seed {seed}: R2 at lag 0 {d.r2.iloc[0]:.2f}; best {best.r2:.2f} "
              f"at lag {int(best.lag)}", flush=True)
        pd.DataFrame(out).to_csv(ROOT / "results" / "wp2_lags.csv", index=False)
    lag_figure()


def lag_figure():
    """figures/wp2_lags.png from results/wp2_lags.csv (seed 0 of each family);
    the open circle marks each curve's best lag."""
    import wp2_style as style
    import matplotlib.pyplot as plt

    style.apply()
    data = pd.read_csv(ROOT / "results" / "wp2_lags.csv")
    data = data[data.seed == 0]
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    for family in ORDER:
        d = data[data.family == family].sort_values("lag")
        colour, dash = style.LINES[family]
        ax.plot(d.lag, d.r2, color=colour, ls=dash, label=style.NAMES[family])
        peak = d.loc[d.r2.idxmax()]
        ax.plot(peak.lag, peak.r2, "o", ms=5.5, mfc="white", mec=colour, mew=1.4, zorder=4)
    ax.set(xlabel="lag (steps from the bar's position to the outputs)",
           ylabel="held-out R² from the descending neurons", ylim=(0, 1.03), xlim=(0, max(LAGS)),
           title="When the bar's position reaches the outputs")
    ax.legend(loc="lower right", handlelength=2.4)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "wp2_lags.png")
    plt.close(fig)


def figures():
    """Redraw both figures from the result files, without rerunning anything."""
    figure(pd.read_csv(ROOT / "results" / "wp2_paths.csv"),
           pd.read_csv(ROOT / "results" / "wp2_signal_by_distance.csv"))
    lag_figure()


def main():
    all_paths, all_signal = [], []
    for family, seed in NETWORKS:
        paths, signal = analyse(family, seed)
        all_paths += paths
        all_signal += signal
        dn = pd.DataFrame(paths)
        mean_hop = (dn.hop * dn.descending).sum() / dn.descending.sum()
        s = pd.DataFrame(signal).set_index("group")
        print(f"{family} seed {seed}: mean steps eye->descending {mean_hop:.2f}; descending "
              f"spread {s.loc['descending', 'spread_median']:.2e}, R2 clean "
              f"{s.loc['descending', 'r2_clean']:.2f}, with noise {s.loc['descending', 'r2_noise_1e-3']:.2f}",
              flush=True)
        pd.DataFrame(all_paths).to_csv(ROOT / "results" / "wp2_paths.csv", index=False)
        pd.DataFrame(all_signal).to_csv(ROOT / "results" / "wp2_signal_by_distance.csv", index=False)
    figure(pd.DataFrame(all_paths), pd.DataFrame(all_signal))


if __name__ == "__main__":
    {"lags": lags, "figures": figures}.get(sys.argv[1] if len(sys.argv) > 1 else "", main)()
