"""Figures for the runs of 28 and 29 December, drawn from the result files (no simulation).

    .venv/bin/python experiments/round6_figures.py [name ...]      # default: all that have data

repeats     figures/wp2_repeats.png: the real network in nine runs, against 20 null networks each
price       figures/wp4_price.png: what a few shortcuts take away besides the steering gap
plan        figures/wp4_plan.png: how short a list of cell groups can be and still keep the abilities
transfer    figures/wp4_transfer.png: brains built from their own plan and from the other brain's plan
senses      figures/wp2_six_senses.png: steps to the outputs and steering error for six senses
mirror      figures/wp4_mirror.png: a neuron's own partner against a wrong partner
swap        figures/wp4_swap.png: a readout trained on one brain and used in the other
robustness  figures/robustness.png: which findings survive which change
verdicts    figures/verdicts.png: all predictions with their verdicts, read from the table in notes/wp3_wp4_findings.md

Colours as in wp2_style.py: blue is the real network; violet, ochre and pink are
never a network. A filled circle is the female brain, an open diamond the male.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import wp2_style as style  # noqa: E402
from wp34_figures import save, share_axis  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402  (after wp2_style picks the backend)

FEMALE, MALE = ROOT / "results", ROOT / "results" / "male"
BRAINS = ((FEMALE, "female"), (MALE, "male"))
RANDOM = ("N1", "N2", "N3")


def dots(ax, x, y, colour=style.CONTEXT, size=16, **kw):
    return ax.scatter(x, y, s=size, color=colour, edgecolors="white", linewidths=0.5, **kw)


def level_line(ax, value, label, x=0.99, below=False):
    """A dashed reference line with its name at the right end."""
    ax.axhline(value, color=style.SECONDARY, lw=0.9, ls=style.REFERENCE, zorder=1)
    ax.annotate(label, (x, value), xycoords=("axes fraction", "data"), xytext=(0, -3 if below else 2), textcoords="offset points",
                fontsize=7.5, color=style.SECONDARY, ha="right", va="top" if below else "bottom")


# ----------------------------------------------------- the real network again

def repeats():
    """Raw scores read from the outputs. The null networks played the first run's episodes."""
    fresh = pd.read_csv(FEMALE / "wp2_repeats.csv")
    pong = pd.read_csv(FEMALE / "wp2_pong_repeat.csv").query("family == 'real'").assign(task="pong", noise="absolute")
    fresh = pd.concat([fresh, pong], ignore_index=True)
    reference = pd.read_csv(FEMALE / "wp2_reference.csv").pivot(index="task", columns="controller", values="test_score")
    families = ("N0", "N1", "N2", "N3", "N4")
    fig, axes = plt.subplots(2, 3, figsize=(8.8, 5.2), layout="constrained", sharex=True, sharey="col")
    rng = np.random.default_rng(0)
    for row, (noise, suffix, name) in enumerate((("relative", "_relative", "noise in step\nwith the signal"), ("absolute", "", "fixed noise"))):
        data = pd.read_csv(FEMALE / f"wp2_tasks{suffix}.csv").query("readout == 'descending'")
        for col, (task, title, label) in enumerate((("bar", "Keep the bar in front", "mean error (degrees, lower is better)"),
                                                    ("pong", "Pong", "share of balls caught"),
                                                    ("pong_hidden", "Pong, ball hidden", "share of balls caught"))):
            ax, block = axes[row, col], data[data.task == task]
            for i, family in enumerate(families, start=1):
                y = block[block.family == family].test_score
                dots(ax, i + rng.uniform(-0.2, 0.2, len(y)), y, size=12, zorder=3,
                     label="null networks (10 each above, 20 below)" if i == 1 else None)
                ax.plot([i - 0.32, i + 0.32], [y.mean()] * 2, color=style.INK, lw=1.3, zorder=4, solid_capstyle="butt")
            y = fresh[(fresh.task == task) & (fresh.noise == noise)].score
            dots(ax, rng.uniform(-0.2, 0.2, len(y)), y, style.REAL, 20, zorder=4, label="real brain, 8 fresh runs")
            ax.plot([-0.32, 0.32], [y.mean()] * 2, color=style.INK, lw=1.3, zorder=5, solid_capstyle="butt")
            ax.axhline(y.mean(), color=style.REAL, lw=1.0, alpha=0.55, zorder=2)
            first = block[block.family == "real"].test_score.iloc[0]
            ax.scatter([0], [first], s=34, facecolors="white", edgecolors=style.REAL, linewidths=1.4, zorder=4, label="real brain, first run")
            level_line(ax, reference.loc[task, "ideal"], "ideal controller", below=True)
            level_line(ax, reference.loc[task, "no_control"], "doing nothing", x=0.99 if task == "bar" else 0.62, below=True)
            ax.set_ylim((0, 92) if task == "bar" else (0, 1.04))
            ax.tick_params(axis="x", length=0)
            if row == 0:
                ax.set_title(title)
            ax.set_ylabel(f"{name}\n\n{label}" if col == 0 else label if col == 1 else "")
    for ax in axes[1]:
        ax.set_xticks(range(6), ["real", *families])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, handletextpad=0.2)
    save(fig, "wp2_repeats")


# --------------------------------------------------------- price of shortcuts

def price():
    """Every curve is the share of the real brain's special value that is left: 100% real, 0% all links rewired."""
    curves = (("escape_line", "private escape route", style.PINK, "-"), ("motion", "motion detectors", style.CONTEXT, "-"),
              ("DNa02", "DNa02 follows the bar", style.OCHRE, "-"), ("steering", "steering disadvantage", style.INK, style.REFERENCE),
              ("mirror", "left and right mirror each other", style.VIOLET, "-"))
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), layout="constrained", sharey=True)
    for ax, (folder, brain) in zip(axes, BRAINS):
        data = pd.read_csv(folder / "wp4_price.csv")
        data["motion"] = data.motion_measured
        steering = pd.read_csv(folder / "wp2_shortcuts.csv").groupby("share").error_relative.mean()
        mean = data.groupby("share").mean(numeric_only=True)
        mean["steering"] = steering
        shares = mean.index.to_numpy()
        zero = shares[1] / 3
        x = np.where(shares == 0, zero, shares)
        for column, label, colour, dash in curves:
            left = lambda v, m=mean[column]: 100 * (v - m.iloc[-1]) / (m.iloc[0] - m.iloc[-1])  # noqa: E731
            y = left(mean[column])
            if column != "steering":
                spread = data.groupby("share")[column]
                ax.vlines(x[1:-1], left(spread.min())[1:-1], left(spread.max())[1:-1], color=colour, lw=1, alpha=0.45, zorder=2)
            ax.plot(x, y, color=colour, ls=dash, marker="o", ms=4.2, mec="white", mew=0.6, label=label,
                    lw=2 if column == "steering" else 1.6, zorder=4 if column == "steering" else 3)
        share_axis(ax, shares, zero)
        ax.axhline(0, color=style.AXIS, lw=0.8)
        ax.set(title=f"{brain.capitalize()} brain", xlabel="share of links rewired at random", ylim=(-24, 112))
    axes[0].set_ylabel("% of the real brain's value left")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncols=5, fontsize=7.8, columnspacing=1.3)
    save(fig, "wp4_price")


# ----------------------------------------------------- how short a plan can be

PLANS = (("sides only", "sides\nonly"), ("super class", "super\nclass"), ("30 groups", "30"), ("100 groups", "100"), ("300 groups", "300"),
         ("1000 groups", "1,000"), ("3000 groups", "3,000"), ("cell types", "cell\ntypes"))


def plan():
    bits = pd.read_csv(FEMALE / "wp4_plan_bits.csv").set_index("level").loc[[k for k, _ in PLANS]]
    kept = pd.read_csv(FEMALE / "wp4_plan_levels.csv")
    types = pd.read_csv(FEMALE / "wp4_ladder.csv").query("family == 'N6'").assign(family="cell types")
    kept = pd.concat([kept, types], ignore_index=True)
    kept["escape"] = 1 - kept.escape_left_over
    real = kept[kept.family == "real"].iloc[0]
    x, names = np.arange(len(PLANS)), [n for _, n in PLANS]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.5), layout="constrained", width_ratios=[1, 1.15])

    ax = axes[0]
    total = bits.plan_mbit + bits.left_open_mbit
    ax.bar(x, bits.left_open_mbit, width=0.7, color="#d9d9d6", label="which cell of the group, left open")
    ax.bar(x, bits.plan_mbit, bottom=bits.left_open_mbit + 0.25, width=0.7, color=style.VIOLET, label="the plan itself")
    best = int(np.argmin(total.to_numpy()))
    for i, v in enumerate(total):
        ax.text(i, v + 0.8, f"{v:.1f}", ha="center", fontsize=8, color=style.INK, fontweight="bold" if i == best else "normal")
    ax.set_xticks(x, names)
    ax.tick_params(axis="x", length=0)
    ax.set(title="How much must be written down", ylabel="million bits for the whole wiring", ylim=(0, 48), xlabel="groups of cells on each side")
    ax.legend(loc="upper right", ncols=1)

    ax = axes[1]
    rng = np.random.default_rng(0)
    for column, label, colour in (("escape", "private escape route", style.PINK), ("DNa02", "DNa02 follows the bar", style.OCHRE),
                                  ("mirror", "left and right mirror each other", style.VIOLET)):
        share = 100 * kept[column] / real[column]
        middle = [share[kept.family == k].mean() for k, _ in PLANS]
        ax.plot(x, middle, color=colour, lw=1.7, label=label, zorder=3)
        for i, (k, _) in enumerate(PLANS):
            v = share[kept.family == k]
            dots(ax, i + rng.uniform(-0.12, 0.12, len(v)), v, colour, 15, zorder=4)
    ax.axhline(100, color=style.REAL, lw=1.2, ls=style.REFERENCE, zorder=2)
    ax.text(-0.35, 103, "real brain", color=style.REAL, fontsize=8)
    ax.axhline(0, color=style.AXIS, lw=0.8)
    ax.set_xticks(x, names)
    ax.tick_params(axis="x", length=0)
    ax.set(title="What is left after shuffling within the plan", ylabel="% of the real brain's value", ylim=(-62, 125),
           xlabel="groups of cells on each side")
    ax.legend(loc="lower right")
    save(fig, "wp4_plan")


# --------------------------------------------------- the other brain's plan

def transfer():
    both = [pd.read_csv(folder / "wp4_plan_transfer.csv") for folder, _ in BRAINS]
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.3), layout="constrained")
    panels = (("mirror", "Left and right mirror each other", "correlation of partner neurons", (-0.08, 0.92)),
              ("steps_to_outputs", "Length of the routes", "steps from the eye to the outputs", (1.2, 4.0)),
              ("error_relative", "Trained steering", "error (degrees, noise in step)", (0, 29)))
    rng = np.random.default_rng(1)
    for ax, (column, title, label, limits) in zip(axes, panels):
        for data, cells, colour, marker in ((both[0], "female cells", style.VIOLET, "o"), (both[1], "male cells", style.OCHRE, "D")):
            own, other = (0, 1) if cells.startswith("female") else (1, 0)
            means = {}
            for family, place in (("own plan", own), ("other plan", other)):
                y = data[data.family == family][column]
                means[place] = y.mean()
                ax.scatter(place + rng.uniform(-0.05, 0.05, len(y)), y, s=20, color=colour, marker=marker, edgecolors="white",
                           linewidths=0.5, zorder=4)
            ax.plot([0, 1], [means[0], means[1]], color=colour, lw=1.8, zorder=3, label=f"built with {cells}")
            real = data[data.family == "real"][column].iloc[0]
            ax.scatter([own + (-0.17 if own == 0 else 0.17)], [real], s=46, marker=marker, facecolors="white", edgecolors=style.REAL,
                       linewidths=1.6, zorder=5, label=f"real {cells.split()[0]} brain (shared types)")
            chance = data[data.family == "N1"][column].mean()
            ax.plot([-0.3, 1.3], [chance] * 2, color=style.CONTEXT, lw=1.0, ls=style.REFERENCE, zorder=1,
                    label="random partners (N1)" if own == 0 else None)
        ax.set_xticks([0, 1], ["female plan", "male plan"])
        ax.tick_params(axis="x", length=0)
        ax.set(title=title, ylabel=label, xlim=(-0.35, 1.35), ylim=limits)
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(k) for k in ("built with female cells", "built with male cells", "real female brain (shared types)",
                                          "real male brain (shared types)", "random partners (N1)")]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="outside lower center", ncols=3, columnspacing=1.6)
    save(fig, "wp4_transfer")


# ---------------------------------------------------------------- six senses

SENSES = {"sight": "sight", "smell": "smell", "warmth": "warmth, moisture", "taste": "taste", "touch and hearing": "touch, hearing",
          "body": "own body"}


def senses():
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.4), layout="constrained", width_ratios=[1, 1, 1.25])
    points = []
    for ax, (folder, brain) in zip(axes, BRAINS):
        data = pd.read_csv(folder / "wp2_senses.csv")
        table = data[data.sense != "none"].pivot_table(index="sense", columns="family", values=["steps", "error"])
        order = list(SENSES)
        for i, sense in enumerate(order[::-1]):
            row = table.loc[sense, "steps"]
            ax.plot([row.N2, row.real], [i, i], color=style.GRID, lw=3.2, zorder=1, solid_capstyle="round")
            dots(ax, [row.N2], [i], style.CONTEXT, 46, zorder=3, label="same degrees (N2)" if i == 0 else None)
            dots(ax, [row.real], [i], style.REAL, 46, zorder=3, label="real wiring" if i == 0 else None)
        ax.set_yticks(range(6), [SENSES[s] for s in order[::-1]] if folder == FEMALE else [])
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x")
        ax.grid(False, axis="y")
        ax.set(title=f"{brain.capitalize()}: way to the outputs", xlabel="mean number of steps", xlim=(0.9, 3.85), ylim=(-0.6, 5.5))
        extra = pd.DataFrame({"steps": table["steps", "real"] - table["steps", "N2"], "error": table["error", "real"] - table["error", "N2"]})
        points.append(extra.assign(brain=brain))
    axes[1].legend(loc="lower right", handletextpad=0.1)
    ax, points = axes[2], pd.concat(points)
    for brain, marker, face in (("female", "o", style.REAL), ("male", "D", "white")):
        p = points[points.brain == brain]
        r = p.steps.corr(p.error, "spearman")
        ax.scatter(p.steps, p.error, s=44, marker=marker, facecolors=face, edgecolors="white" if brain == "female" else style.REAL,
                   linewidths=0.8 if brain == "female" else 1.5, zorder=4, label=f"{brain} (rank r = {r:.2f})")
    slope, start = np.polyfit(points.steps, points.error, 1)
    ends = np.array([points.steps.min() - 0.1, points.steps.max() + 0.1])
    ax.plot(ends, start + slope * ends, color=style.AXIS, lw=1.2, zorder=1)
    ax.axhline(0, color=style.AXIS, lw=0.8)
    ax.axvline(0, color=style.AXIS, lw=0.8)
    female = points[points.brain == "female"]
    for sense, (dx, dy, ha) in {"sight": (-7, 3, "right"), "smell": (-7, 4, "right"), "warmth": (-7, 5, "right"), "taste": (7, -9, "left"),
                                "touch and hearing": (8, -4, "left"), "body": (7, 6, "left")}.items():
        ax.annotate(SENSES[sense], female.loc[sense, ["steps", "error"]], xytext=(dx, dy), textcoords="offset points", fontsize=7.5,
                    color=style.SECONDARY, ha=ha)
    ax.set(title="Longer way, worse steering", xlabel="extra steps of the real wiring", ylabel="extra steering error (degrees)")
    ax.legend(loc="upper left", handletextpad=0.2)
    save(fig, "wp2_six_senses")


# ------------------------------------------------ own partner, wrong partner

def mirror():
    cases = ((FEMALE / "wp4_mirror.csv", "Female brain"), (MALE / "wp4_mirror.csv", "Male brain"),
             (FEMALE / "glutamate_excitatory" / "wp4_mirror.csv", "Female, glutamate excites"))
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0), layout="constrained", sharey=True)
    for ax, (path, title) in zip(axes, cases):
        data = pd.read_csv(path)
        for i, family in enumerate(("real", *RANDOM)):
            block = data[data.family == family]
            own, wrong = block.own.mean(), block.wrong.mean()
            colour = style.REAL if family == "real" else style.CONTEXT
            ax.plot([i, i], [wrong, own], color=style.GRID, lw=5, zorder=1, solid_capstyle="butt")
            ax.scatter([i], [wrong], s=38, facecolors="white", edgecolors=colour, linewidths=1.5, zorder=3,
                       label="wrong partner" if i == 0 else None)
            dots(ax, [i], [own], colour, 48, zorder=4, label="own partner" if i == 0 else None)
            gap = f"{own - wrong:+.2f}"
            ax.text(i + 0.16, (own + wrong) / 2, gap.lstrip("+-") if not float(gap) else gap, fontsize=7.8, color=style.INK, va="center")
        ax.axhline(0, color=style.AXIS, lw=0.8)
        ax.set_xticks(range(4), ("real", *RANDOM))
        ax.tick_params(axis="x", length=0)
        ax.set(title=title, xlim=(-0.5, 3.7), ylim=(-0.06, 0.9))
    axes[0].set_ylabel("correlation with the partner's activity")
    axes[0].legend(loc="upper right", handletextpad=0.2)
    save(fig, "wp4_mirror")


# ------------------------------------------------------- one readout, two brains

def swap():
    data = pd.read_csv(FEMALE / "wp4_transplant_second.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.4), layout="constrained", sharey=True)
    names = ["its own readout", "moved across its midline", "from the other brain", "... into wiring shuffled within the plan (N6)",
             "... into random wiring (N1)", "... cell names shuffled", "... left and right exchanged"]
    rng = np.random.default_rng(0)
    for ax, brain in zip(axes, ("female", "male")):
        here = data[data.tested_on == brain]
        own, other = here[here.trained_on == brain], here[here.trained_on != brain]
        picks = [own[own.condition == "own"], own[own.condition == "across the midline"],
                 other[(other.family == "real") & (other.condition == "transplanted")], other[other.family == "N6"], other[other.family == "N1"],
                 other[other.condition == "names shuffled"], other[other.condition == "sides exchanged"]]
        for i, block in enumerate(picks):
            y = len(picks) - 1 - i
            strong = i == 2
            colour = style.REAL if i <= 2 else style.CONTEXT
            dots(ax, block.error, y + (rng.uniform(-0.2, 0.2, len(block)) if len(block) > 1 else np.zeros(1)), colour, 62 if strong else 26 if i > 2 else 44,
                 zorder=4)
            if len(block) > 1:
                ax.plot([block.error.mean()] * 2, [y - 0.32, y + 0.32], color=style.INK, lw=1.3, zorder=5, solid_capstyle="butt")
            ax.annotate(f"{block.error.mean():.0f}°", (block.error.max(), y), xytext=(7, 0), textcoords="offset points", va="center",
                        fontsize=8, color=style.INK, fontweight="bold" if strong else "normal")
        ax.axvline(85.4, color=style.SECONDARY, lw=0.9, ls=style.REFERENCE, zorder=1)
        ax.annotate("doing nothing", (85.4, 1), xycoords=("data", "axes fraction"), xytext=(3, -3), textcoords="offset points", fontsize=7.5,
                    color=style.SECONDARY, va="top")
        ax.set(title=f"Steering the {brain} brain", xlabel="steering error (degrees, lower is better)", xlim=(0, 140), ylim=(-0.6, 6.9))
        ax.grid(axis="x")
        ax.grid(False, axis="y")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(7), names[::-1], fontsize=8)
    axes[0].get_yticklabels()[4].set(color=style.INK, fontweight="bold")
    save(fig, "wp4_swap")


# --------------------------------------------------- which finding survives what

FINDINGS = (  # column, name, does the real brain lie above (+1) or below (-1) the random ones, format
    ("steps_to_outputs", "the way from the eye is longer", 1, "{:.1f}"),
    ("error_relative", "trained steering is worse (°)", 1, "{:.0f}"),
    ("mirror", "left and right mirror each other", 1, "{:.2f}"),
    ("escape_left_over", "private escape route (% left)", -1, "{:.0%}"),
    ("lc4_gradient", "map of the view on escape cells", 1, "{:.2f}"),
    ("DNa02", "DNa02 follows the bar", 1, "{:+.2f}"),
    ("motion", "motion detectors, preference (%)", 1, "{:+.2f}"),
)
CHANGES = ((FEMALE, "female\nbrain"), (MALE, "male\nbrain"), (FEMALE / "threshold_10", "links of 10+\nsynapses"),
           (FEMALE / "glutamate_excitatory", "glutamate\nexcites"), (FEMALE / "eye_10", "blurred\neye (10°)"), (FEMALE / "eye_2.5", "sharp\neye (2.5°)"))


def finding_table():
    """Real value, range of all N1-N3 networks, and whether the real one lies outside it on the expected side."""
    rows = []
    for folder, change in CHANGES:
        data = pd.read_csv(folder / "wp4_ladder.csv")
        partner = folder / "wp4_mirror.csv"
        for column, name, side, form in FINDINGS:
            values = data
            if column == "mirror" and partner.exists():  # own minus wrong partner: the strict version where it was measured
                values, column = pd.read_csv(partner), "own_minus_wrong"
            real = values[values.family == "real"][column].iloc[0]
            crowd = values[values.family.isin(RANDOM)][column]
            holds = real > crowd.max() if side > 0 else real < crowd.min()
            rows.append({"change": change, "finding": name, "real": real, "low": crowd.min(), "high": crowd.max(), "holds": holds,
                         "scale": 100 if name.startswith("motion") else 1, "format": form})
    return pd.DataFrame(rows)


def robustness():
    table = finding_table()
    fig, ax = plt.subplots(figsize=(8.8, 4.0), layout="constrained")
    names, changes = [n for _, n, *_ in FINDINGS], [c for _, c in CHANGES]
    for _, row in table.iterrows():
        x, y = changes.index(row.change), names.index(row.finding)
        ax.add_patch(plt.Rectangle((x - 0.48, y - 0.45), 0.96, 0.9, color="#cfe0f7" if row.holds else "#f1f1ef", lw=0))
        ax.text(x, y - 0.13, row["format"].format(row.real * row.scale), ha="center", va="center", fontsize=9.5,
                color=style.INK if row.holds else style.SECONDARY, fontweight="bold" if row.holds else "normal")
        ends = [row["format"].format(v * row.scale) for v in (row.low, row.high)]
        span = " to ".join(v.lstrip("+-") if not float(v.strip("%")) else v for v in ends)
        ax.text(x, y + 0.24, span, ha="center", va="center", fontsize=6.8, color=style.SECONDARY)
    wins = pd.read_csv(FEMALE / "wp4_settings_summary.csv").query("family in ('N1', 'N3')").groupby("score").wins.agg(["min", "max"])
    lost = pd.read_csv(FEMALE / "wp4_errors.csv").query("lost == 0.2")
    x = len(changes) + 0.15
    for name, score in (("trained steering is worse (°)", "trained steering"), ("left and right mirror each other", "left-right mirror symmetry, untrained"),
                        ("private escape route (% left)", "dedicated escape route, untrained"), ("DNa02 follows the bar", "DNa02 follows the bar, untrained")):
        low, high = wins.loc[score]
        if score == "trained steering":
            low, high = 1 - high, 1 - low
        y = names.index(name)
        ax.add_patch(plt.Rectangle((x - 0.48, y - 0.45), 0.96, 0.9, color="#cfe0f7" if low > 0.5 else "#f1f1ef", lw=0))
        ax.text(x, y, f"{100 * low:.0f}%" if round(low, 2) == round(high, 2) else f"{100 * low:.0f}–{100 * high:.0f}%", ha="center", va="center", fontsize=9.5,
                fontweight="bold", color=style.INK)
    intact = pd.read_csv(FEMALE / "wp4_ladder.csv").query("family in @RANDOM")
    for name, column, form in (("the way from the eye is longer", "steps", "{:.1f}"), ("left and right mirror each other", "mirror", "{:.2f}"),
                               ("private escape route (% left)", "escape_left_over", "{:.0%}"), ("DNa02 follows the bar", "DNa02", "{:+.2f}")):
        y = names.index(name)
        source, _, side, _ = FINDINGS[y]
        crowd = intact[source]
        holds = lost[column].mean() > crowd.max() if side > 0 else lost[column].mean() < crowd.min()
        ax.add_patch(plt.Rectangle((x + 1 - 0.48, y - 0.45), 0.96, 0.9, color="#cfe0f7" if holds else "#f1f1ef", lw=0))
        ax.text(x + 1, y - 0.13, form.format(lost[column].mean()), ha="center", va="center", fontsize=9.5, fontweight="bold", color=style.INK)
        ax.text(x + 1, y + 0.24, f"{form.format(lost[column].min())} to {form.format(lost[column].max())}", ha="center", va="center", fontsize=6.8,
                color=style.SECONDARY)
    heads = [*range(len(changes)), x, x + 1]
    for place, head in zip(heads, [*changes, "80 random\nsettings", "20% of the\nsynapses lost"]):
        ax.text(place, -0.62, head, ha="center", va="bottom", fontsize=8.2, color=style.INK)
    for y, name in enumerate(names):
        ax.text(-0.6, y, name, ha="right", va="center", fontsize=8.6, color=style.INK)
    ax.set(xlim=(-3.4, x + 1.55), ylim=(len(names) - 0.1, -1.55))
    ax.axis("off")
    ax.text(-3.35, len(names) - 0.28, "Large: the real brain. Small: lowest and highest of all N1, N2 and N3 networks. Blue and bold: the real brain lies outside that range.\n"
            "Mirror row: own minus wrong partners for female, male and glutamate; own partners only in the other columns.\n"
            "80 random settings: share of settings in which the finding holds (range over N1 and N3 and two ways to match strength); blue: in most of them.\n"
            "20% lost: mean and range of five repeats; blue: the mean lies outside the range of the undamaged random networks. Empty: not measured.",
            fontsize=7.2, color=style.SECONDARY, va="top")
    save(fig, "robustness")


# ------------------------------------------------------- predictions and verdicts

NOTE = ROOT / "notes" / "wp3_wp4_findings.md"
ROUNDS = (  # first and last number, when written, what the round asked (notes/wp3_wp4_plan.md)
    (1, 12, "24 Dec", "untrained abilities, shortcuts, damage"), (13, 25, "25 Dec", "the male brain, other settings, fly tasks"),
    (26, 33, "25 Dec", "null models with cell types"), (34, 39, "25 Dec", "two injuries, speeds of the cells"),
    (40, 48, "28 Dec", "distance alone, smallest brain, two brains"), (49, 68, "29 Dec", "what is written in the wiring?"))
VERDICTS = {"right": (style.VIOLET, "white"), "half": ("#c9c3ea", style.INK), "wrong": (style.OCHRE, "white"), "undecided": ("white", style.INK)}


def verdicts():
    rows = re.findall(r"^\| (\d+) \|.*\| (right|half|wrong|undecided) \|$", NOTE.read_text(), flags=re.M)
    verdict = {int(n): v for n, v in rows}
    assert sorted(verdict) == list(range(1, 69)), "the table in the note is incomplete"
    fig, ax = plt.subplots(figsize=(9.6, 2.9), layout="constrained")
    for y, (first, last, when, topic) in enumerate(ROUNDS):
        ax.text(-0.9, y - 0.13, topic, ha="right", va="center", fontsize=8.6, color=style.INK)
        ax.text(-0.9, y + 0.24, f"written {when}", ha="right", va="center", fontsize=6.8, color=style.SECONDARY)
        for n in range(first, last + 1):
            fill, ink = VERDICTS[verdict[n]]
            edge = style.SECONDARY if verdict[n] == "undecided" else fill
            ax.add_patch(plt.Rectangle((n - first - 0.44, y - 0.4), 0.88, 0.8, facecolor=fill, edgecolor=edge, lw=0.9))
            ax.text(n - first, y, n, ha="center", va="center", fontsize=8, color=ink, fontweight="bold")
    counts = pd.Series(verdict).value_counts()
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=fill, edgecolor=style.SECONDARY if name == "undecided" else fill) for name, (fill, _) in VERDICTS.items()]
    fig.legend(handles, [f"{counts[name]} {name}" for name in VERDICTS], loc="outside upper right", ncols=4, handlelength=1, handleheight=1)
    ax.set(xlim=(-9.6, 19.6), ylim=(len(ROUNDS) - 0.4, -0.6))
    ax.axis("off")
    save(fig, "verdicts")


FIGURES = {"repeats": (repeats, [FEMALE / "wp2_repeats.csv", FEMALE / "wp2_pong_repeat.csv"]),
           "price": (price, [FEMALE / "wp4_price.csv", MALE / "wp4_price.csv"]),
           "plan": (plan, [FEMALE / "wp4_plan_bits.csv", FEMALE / "wp4_plan_levels.csv"]),
           "transfer": (transfer, [FEMALE / "wp4_plan_transfer.csv", MALE / "wp4_plan_transfer.csv"]),
           "senses": (senses, [FEMALE / "wp2_senses.csv", MALE / "wp2_senses.csv"]),
           "mirror": (mirror, [FEMALE / "wp4_mirror.csv", MALE / "wp4_mirror.csv"]),
           "swap": (swap, [FEMALE / "wp4_transplant_second.csv"]),
           "robustness": (robustness, [folder / "wp4_ladder.csv" for folder, _ in CHANGES]),
           "verdicts": (verdicts, [NOTE])}


if __name__ == "__main__":
    style.apply()
    for name in sys.argv[1:] or FIGURES:
        draw, files = FIGURES[name]
        missing = [f.name for f in files if not f.exists()]
        if missing:
            print(f"skipped {name}: no {', '.join(missing)}")
        else:
            draw()
