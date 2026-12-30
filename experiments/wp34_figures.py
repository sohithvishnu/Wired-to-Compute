"""Figures for the follow-up to WP2, WP3 and WP4, drawn from the result files.

    .venv/bin/python experiments/wp34_figures.py [name ...]      # default: all that have data

shortcuts   figures/wp2_shortcuts.png: a few shortcuts repair the steering
fragility   figures/wp3_fragility.png: structure against function under damage
neurons     figures/wp3_neurons.png: how few neurons matter, and what predicts them
innate      figures/wp4_innate.png: what the wiring does without training
tuning      figures/wp4_tuning.png: the steering neurons' answer to a bar
resilience  figures/wp3_resilience.png: the network holds together, steering does not
minimal     figures/wp3_minimal.png: how few neurons are enough to steer
escape      figures/wp4_escape.png: the map of the visual field on the escape neurons (both brains)

BRAIN=male draws the same from results/male/ into figures/male_*.png.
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

import os  # noqa: E402

MALE = os.environ.get("BRAIN") == "male"
RESULTS = ROOT / "results" / "male" if MALE else ROOT / "results"
FIG, PREFIX = ROOT / "figures", "male_" if MALE else ""
FAMILIES = ("N0", "N1", "N2", "N3", "N4")


def save(fig, name):
    path = FIG / f"{PREFIX}{name}.png"
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path.relative_to(ROOT))


def share_axis(ax, shares, zero):
    """Log axis for shares of links or neurons, with 0 drawn at its left end."""
    ax.set_xscale("log")
    ticks = [zero] + [s for s in shares if s > 0]
    ax.set_xticks(ticks, ["0"] + [f"{100 * s:g}%" for s in shares if s > 0])
    ax.minorticks_off()


def strip(ax, data, column, families=FAMILIES, seed=0):
    """Null networks as grey dots with their mean, the real network as a line."""
    rng = np.random.default_rng(seed)
    for i, family in enumerate(families):
        y = data.loc[data.family == family, column].dropna().to_numpy()
        if not len(y):
            continue
        ax.scatter(i + rng.uniform(-0.17, 0.17, len(y)), y, s=14, color=style.CONTEXT,
                   edgecolors="white", linewidths=0.5, zorder=3)
        ax.plot([i - 0.3, i + 0.3], [y.mean()] * 2, color=style.INK, lw=1.3, zorder=4, solid_capstyle="butt")
    real = data.loc[data.family == "real", column].iloc[0]
    ax.axhline(real, color=style.REAL, lw=1.8, zorder=2)
    ax.set_xticks(range(len(families)), families)
    ax.set_xlim(-0.6, len(families) - 0.4)
    ax.tick_params(axis="x", length=0)
    return real


# ------------------------------------------------------------- shortcuts

def shortcuts():
    data = pd.read_csv(RESULTS / "wp2_shortcuts.csv").groupby("share").mean()
    zero = data.index[1] / 4
    x = np.where(data.index == 0, zero, data.index)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), layout="constrained")
    ax = axes[0]
    ax.plot(x, data.error_absolute, color=style.REAL, marker="o", ms=4, mec="white", mew=0.6,
            label="fixed readout noise")
    ax.plot(x, data.error_relative, color=style.REAL, ls=style.DASH, marker="o", ms=4, mec="white", mew=0.6,
            label="noise in step with the signal")
    ax.legend(loc="upper right")
    ax.axhline(9.7, color=style.SECONDARY, lw=0.9, ls=style.REFERENCE)
    ax.text(x[-1], 7.6, "ideal controller", color=style.SECONDARY, fontsize=7.5, ha="right", va="top")
    ax.set(title="Steering gets better", ylabel="mean |angle| of the bar (degrees)", ylim=(0, 62))
    ax = axes[1]
    curves = {"mean_length_um": ("short wires", style.OCHRE), "clustering": ("local clusters", style.VIOLET),
              "steps_to_outputs": ("long routes, eye to outputs", style.PINK)}
    for column, (label, colour) in curves.items():
        y = (data[column] - data[column].iloc[-1]) / (data[column].iloc[0] - data[column].iloc[-1])
        ax.plot(x, 100 * y, color=colour, marker="o", ms=4, mec="white", mew=0.6, label=label)
    ax.set(title="Only the long routes are lost early", ylabel="% of the real value left", ylim=(-4, 106))
    ax.legend(loc="lower left")
    for ax in axes:
        share_axis(ax, data.index, zero)
        ax.set_xlabel("share of links rewired at random")
    save(fig, "wp2_shortcuts")


# ------------------------------------------------------------- fragility

LESIONS = {"random": ("random neurons", style.CONTEXT), "degree": ("hubs (most links)", style.VIOLET),
           "flow": ("on the route (most flow)", style.OCHRE),
           "participation": ("bridges between communities", style.PINK)}


def real_lesions():
    """Group lesions of the real brain; the random ones include the 20 extra draws of wp3_extra.csv."""
    lesions = pd.read_csv(RESULTS / "wp3_lesions.csv").query("family == 'real'")
    extra = pd.read_csv(RESULTS / "wp3_extra.csv")
    percent = extra.lesion.str.extract(r"^random ([\d.]+)%$")[0].astype(float)
    extra = pd.DataFrame({"strategy": "random", "size": (percent / 100).round(6), "acute": extra.error})
    return pd.concat([lesions, extra[percent.notna()]], ignore_index=True)


def fragility():
    lesions = real_lesions()
    cuts = pd.read_csv(RESULTS / "wp3_percolation.csv").query("family == 'real'")
    intact = lesions[lesions.strategy == "intact"]
    sizes = sorted(lesions["size"].unique())
    zero = sizes[1] / 3
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.0), layout="constrained", sharex=True)
    for strategy, (label, colour) in LESIONS.items():
        name = "neurons at random" if strategy == "random" else f"neurons by {strategy}"
        block = cuts[(cuts.strategy == name) & (cuts.share <= 0.1)].groupby("share").outputs_reached.mean()
        axes[0].plot(np.where(block.index == 0, zero, block.index), 100 * block, color=colour, marker="o",
                     ms=3.6, mec="white", mew=0.5, label=label)
        for ax, column in zip(axes[1:], ("acute", "retrained")):
            block = lesions[lesions.strategy == strategy].groupby("size")[column]
            x, y = np.array([zero, *block.mean().index]), np.array([intact[column].mean(), *block.mean()])
            ax.plot(x, y, color=colour, marker="o", ms=3.6, mec="white", mew=0.5, label=label)
            if strategy == "random":
                ax.fill_between(x, [y[0], *block.min()], [y[0], *block.max()], color=colour, alpha=0.25, lw=0)
    axes[0].set(title="Structure: outputs the eye still reaches", ylabel="% of descending neurons", ylim=(0, 104))
    axes[1].set(title="Function: steering, trained before the damage", ylabel="mean |angle| (degrees)", ylim=(0, 100))
    axes[2].set(title="Function: steering, retrained after it", ylabel="mean |angle| (degrees)", ylim=(0, 100))
    for ax in axes[1:]:
        ax.axhline(85.4, color=style.SECONDARY, lw=0.9, ls=style.REFERENCE)
    axes[2].text(sizes[-1], 87.5, "no steering at all", color=style.SECONDARY, fontsize=7.5, ha="right")
    for ax in axes:
        share_axis(ax, sizes, zero)
        ax.set_xlabel("share of neurons silenced")
    axes[0].legend(loc="lower left")
    save(fig, "wp3_fragility")


# --------------------------------------------------------- single neurons

MEASURES = {"flow": "flow from eye to outputs", "betweenness": "betweenness", "out_degree": "out-degree",
            "degree": "degree", "strength": "strength", "coreness": "k-core", "pagerank": "PageRank",
            "in_degree": "in-degree", "participation": "participation (bridges)", "clustering": "clustering",
            "steps_from_eye": "steps from the eye", "steps_to_output": "steps to an output",
            "module_z": "hub within its community"}


def neurons():
    table = pd.read_csv(RESULTS / "wp3_neurons.csv.gz", usecols=["role", "effect"])
    effect = np.sort(table.effect[table.role == "inner"].to_numpy() ** 2)[::-1]
    share = np.cumsum(effect) / effect.sum()
    row = pd.read_csv(RESULTS / "wp3_concentration.csv").query("family == 'real'").iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), layout="constrained", width_ratios=[1, 1.15])
    ax = axes[0]
    x = np.arange(1, len(share) + 1) / len(share)
    ax.plot(100 * x, 100 * share, color=style.REAL)
    ax.set_xscale("log")
    for s in (0.001, 0.01, 0.1):
        y = 100 * share[round(s * len(share)) - 1]
        ax.plot(100 * s, y, "o", color=style.REAL, ms=5, mec="white", mew=0.8)
        ax.annotate(f"{100 * s:g}% carry {y:.0f}%", (100 * s, y), xytext=(6, -5),
                    textcoords="offset points", fontsize=8, va="top")
    ax.set(title="A few neurons carry almost everything", xlabel="% of neurons, most important first",
           ylabel="% of the total effect", ylim=(0, 104), xlim=(0.001, 300))
    ax.set_xticks([0.001, 0.01, 0.1, 1, 10, 100], ["0.001", "0.01", "0.1", "1", "10", "100"])
    ax = axes[1]
    r = pd.Series({label: row[f"spearman_{m}"] for m, label in MEASURES.items()}).sort_values()
    colours = [style.REAL if name.startswith("flow") else style.CONTEXT for name in r.index]
    ax.barh(range(len(r)), r, color=colours, height=0.68)
    for i, v in enumerate(r):
        ax.text(v + (0.012 if v >= 0 else -0.012), i, f"{v:.2f}", va="center", fontsize=7.5,
                ha="left" if v >= 0 else "right", color=style.SECONDARY)
    ax.axvline(0, color=style.AXIS, lw=0.8)
    ax.set_yticks(range(len(r)), r.index, fontsize=7.5)
    ax.tick_params(axis="y", length=0)
    ax.set(title="What predicts a neuron's importance", xlabel="rank correlation with its effect on steering",
           xlim=(min(r.min() - 0.2, 0), 0.85))
    ax.grid(False)
    save(fig, "wp3_neurons")


# --------------------------------------------------------- untrained wiring

def innate():
    data = pd.read_csv(RESULTS / "wp4_innate.csv").query("rho == 1")
    panels = [("mirror_median", "Left and right mirror each other", "median correlation of partner neurons"),
              ("index_DNa02", "DNa02 follows the bar's side", "correlation with the ideal turn"),
              ("loom_without_detectors", "Escape route: silence LPLC2 and LC4", "giant fibre's answer that is left")]
    families = [f for f in FAMILIES if f in set(data.family)]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.9), layout="constrained")
    for ax, (column, title, label) in zip(axes, panels):
        real = strip(ax, data, column, families)
        ax.set(title=title, ylabel=label)
        ax.text(len(families) - 0.45, real, f" real {real:.2f}", color=style.INK, fontsize=8, va="center")
        ax.axhline(0, color=style.AXIS, lw=0.8, zorder=1)
    axes[2].axhline(1, color=style.SECONDARY, lw=0.9, ls=style.REFERENCE)
    axes[2].text(len(families) - 0.45, 1, " nothing lost", color=style.SECONDARY, fontsize=8, va="center")
    save(fig, "wp4_innate")


def tuning():
    data = pd.read_csv(RESULTS / "wp4_tuning.csv").query("rho == 1 and neuron == 'DNa02'")
    panels = (("real", 0, "Real wiring"), ("N1", 0, "N1, same degrees (one example)"),
              ("N4", 0, "N4, signs shuffled (one example)"))
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.7), layout="constrained")
    for ax, (family, seed, title) in zip(axes, panels):
        d = data[(data.family == family) & (data.seed == seed)]
        top = np.abs(d[["left", "right"]].to_numpy()).max()
        ax.plot(d.angle, d.left / top, color=style.VIOLET, label="left DNa02")
        ax.plot(d.angle, d.right / top, color=style.OCHRE, label="right DNa02")
        ax.axvline(0, color=style.AXIS, lw=0.8)
        ax.axhline(0, color=style.AXIS, lw=0.8)
        ax.set(title=title, xlabel="where the bar stands (degrees, right is positive)", ylim=(-1.1, 1.1))
        ax.set_xticks([-120, -60, 0, 60, 120])
    axes[0].set_ylabel("activity (share of its largest)")
    axes[0].legend(loc="lower left")
    save(fig, "wp4_tuning")


# ------------------------------------------------- structure against function

def resilience():
    """Share of the intact value left: connectedness by theory and in the data, and steering."""
    cuts = pd.read_csv(RESULTS / "wp3_percolation.csv").query("family == 'real'")
    theory = pd.read_csv(RESULTS / "wp3_theory.csv").set_index("share").theory
    lesions = real_lesions()
    intact, idle = lesions[lesions.strategy == "intact"].acute.mean(), 85.4
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.0), layout="constrained", sharey=True)
    for strategy, colour, name in (("neurons at random", style.CONTEXT, "random neurons"),
                                   ("neurons by degree", style.VIOLET, "hubs first")):
        part = cuts[cuts.strategy == strategy].groupby("share").largest_part.mean()
        x = 100 * part.index[1:]
        axes[0].plot(x, 100 * part.iloc[1:] / part.iloc[0], color=colour, marker="o", ms=3.8, mec="white", mew=0.5, label=name)
        damage = lesions[lesions.strategy == strategy.split()[-1]].groupby("size").acute
        left = lambda error: 100 * np.clip((idle - error) / (idle - intact), 0, None)  # noqa: E731
        axes[1].plot(100 * damage.mean().index, left(damage.mean()), color=colour, marker="o", ms=3.8, mec="white",
                     mew=0.5, label=name)
        if strategy.endswith("random"):
            axes[1].fill_between(100 * damage.mean().index, left(damage.max()), left(damage.min()), color=colour, alpha=0.25, lw=0)
    axes[0].plot(100 * theory.index[1:], 100 * theory.iloc[1:] / theory.iloc[0], color=style.INK, lw=1, ls=style.REFERENCE,
                 label="formula for a random graph", zorder=5)
    axes[0].set(title="The network hangs together ...", ylabel="% of the intact value left", ylim=(-3, 104))
    axes[1].set(title="... but steering breaks at once")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks([0.1, 0.3, 1, 3, 10, 30, 90], ["0.1", "0.3", "1", "3", "10", "30", "90"])
        ax.minorticks_off()
        ax.set(xlabel="% of neurons silenced", xlim=(0.085, 105))
    axes[0].legend(loc="lower left")
    save(fig, "wp3_resilience")


# --------------------------------------------- where the escape neurons look

def escape():
    """LC4 cells by viewing direction, and their synapses onto a forward and a rearward escape neuron."""
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.1), layout="constrained", width_ratios=[1, 1, 1.15])
    wanted = (("DNp02", style.VIOLET), ("DNp11", style.OCHRE))
    for ax, folder, title in ((axes[0], ROOT / "results", "Female brain"), (axes[1], ROOT / "results" / "male", "Male brain")):
        cells = pd.read_csv(folder / "wp4_lc4.csv").dropna(subset="azimuth")
        for name, colour in wanted:
            r = cells[["azimuth", name]].corr("spearman").iloc[0, 1]
            ax.scatter(cells.azimuth, cells[name], s=11, color=colour, alpha=0.35, linewidths=0)
            groups = cells.groupby(pd.qcut(cells.azimuth, 5, labels=False))
            middle = groups[["azimuth", name]].mean()
            ax.plot(middle.azimuth, middle[name], color=colour, lw=2.2, marker="o", ms=5, mec="white", mew=0.8,
                    label=f"onto {name} (r = {r:+.2f})")
        ax.set(title=title, xlabel="where the LC4 cell looks (degrees; 0 = ahead)", xlim=(-8, 148))
        ax.set_xticks([0, 45, 90, 135])
        ax.legend(loc="upper center", fontsize=7.5)
        ax.set_ylim(top=ax.get_ylim()[1] * 1.22, bottom=0)
    axes[0].set_ylabel("synapses from this cell")
    ax = axes[2]
    names = ("DNp02", "DNp04", "DNp01", "DNp11")
    crowd = pd.read_csv(ROOT / "results" / "wp4_direction.csv").query("rho == 1")
    from wp4_biology import front_rear  # imported late: it loads the whole model code
    crowd = front_rear(crowd)
    male = ROOT / "results" / "male" / "wp4_direction.csv"
    rng = np.random.default_rng(0)
    for i, name in enumerate(names):
        nulls = crowd.drop("real")[name]
        ax.scatter(i + rng.uniform(-0.2, 0.2, len(nulls)), nulls, s=11, color=style.CONTEXT, linewidths=0, alpha=0.7,
                   label="random networks" if i == 0 else None)
    ax.plot(range(4), crowd.loc["real"][list(names)].iloc[0], "o", ms=8, color=style.REAL, mec="white", label="female", zorder=5)
    if male.exists():
        own = front_rear(pd.read_csv(male).query("rho == 1 and family == 'real'"))
        ax.plot(range(4), own[list(names)].iloc[0], "D", ms=7, color=style.REAL, mfc="white", mew=1.6, label="male", zorder=5)
    ax.axhline(0, color=style.AXIS, lw=0.8)
    ax.set_xticks(range(4), names)
    ax.set(title="Simulated: threat from the front or behind?", ylabel="front (+1) or behind (-1)", ylim=(-1.05, 1.45), xlim=(-0.5, 3.5))
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.legend(loc="upper center", ncols=3, fontsize=7.5, handletextpad=0.2, columnspacing=0.9)
    save(fig, "wp4_escape")


# ------------------------------------------------------- the smallest brain

KEPT = {"random": ("picked at random", style.CONTEXT), "degree": ("most links", style.VIOLET),
        "flow": ("on the route (most flow)", style.OCHRE), "effect": ("largest effect when silenced", style.INK)}


def minimal():
    data = pd.read_csv(RESULTS / "wp3_minimal.csv")
    whole = pd.read_csv(RESULTS / "wp3_lesions.csv").query("family == 'real' and strategy == 'intact'")
    shares = sorted(data.share.unique())
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), layout="constrained", sharey=True)
    for ax, column, full, title in ((axes[0], "trained_again", whole.retrained.mean(), "Outputs trained again for the small brain"),
                                    (axes[1], "same_readout", whole.acute.mean(), "Outputs as trained on the whole brain")):
        for picked, (label, colour) in KEPT.items():
            block = data[data.picked_by == picked].groupby("share")[column]
            x, y = [*shares, 1.0], [*block.mean(), full]
            ax.plot(x, y, color=colour, marker="o", ms=4.2, mec="white", mew=0.6, label=label, zorder=3 + (picked == "effect"))
            if picked == "random":
                ax.fill_between(x, [*block.min(), full], [*block.max(), full], color=colour, alpha=0.25, lw=0)
        ax.axhline(85.4, color=style.SECONDARY, lw=0.9, ls=style.REFERENCE)
        ax.axhline(full, color=style.REAL, lw=1.1, ls=style.REFERENCE)
        ax.set_xscale("log")
        ax.set_xticks([*shares, 1.0], [f"{100 * v:g}%" for v in (*shares, 1.0)])
        ax.minorticks_off()
        ax.set(title=title, xlabel="share of the 119,432 inner neurons that is left", ylim=(0, 118))
    axes[0].set_ylabel("steering error (degrees, lower is better)")
    axes[0].text(1.0, 88, "no steering at all", color=style.SECONDARY, fontsize=8, ha="right")
    axes[0].text(shares[0], whole.retrained.mean() - 7.5, "whole brain", color=style.REAL, fontsize=8, ha="left")
    axes[0].legend(loc="upper right", bbox_to_anchor=(1.0, 0.71))
    best = data[(data.picked_by == "effect") & (data.share == 0.01)].iloc[0]
    axes[0].annotate(f"{best.neurons:,.0f} neurons:\n{best.trained_again:.0f}°", (0.01, best.trained_again), (0.0125, 7), fontsize=8,
                     color=style.INK, arrowprops={"arrowstyle": "-", "color": style.SECONDARY, "lw": 0.7})
    save(fig, "wp3_minimal")


FIGURES = {"shortcuts": (shortcuts, ["wp2_shortcuts.csv"]),
           "minimal": (minimal, ["wp3_minimal.csv", "wp3_lesions.csv"]),
           "fragility": (fragility, ["wp3_lesions.csv", "wp3_extra.csv", "wp3_percolation.csv"]),
           "neurons": (neurons, ["wp3_neurons.csv.gz", "wp3_concentration.csv"]),
           "innate": (innate, ["wp4_innate.csv"]),
           "tuning": (tuning, ["wp4_tuning.csv"]),
           "resilience": (resilience, ["wp3_percolation.csv", "wp3_theory.csv", "wp3_lesions.csv", "wp3_extra.csv"]),
           "escape": (escape, ["wp4_lc4.csv", "wp4_direction.csv"])}


if __name__ == "__main__":
    style.apply()
    for name in sys.argv[1:] or FIGURES:
        draw, files = FIGURES[name]
        missing = [f for f in files if not (RESULTS / f).exists()]
        if missing:
            print(f"skipped {name}: no {', '.join(missing)}")
        else:
            draw()
