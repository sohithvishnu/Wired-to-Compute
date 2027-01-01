"""Figures for rounds 2 to 4 of the experiments, drawn from the result files.

    .venv/bin/python experiments/followup_figures.py [name ...]      # default: all that have data

ladder       figures/wp4_ladder.png: which null model brings back which property
celltypes    figures/wp3_celltypes.png: silencing whole cell types
rescue       figures/wp3_rescue.png: a second injury can repair the first
detectors    figures/wp4_detectors.png: direction preference of T4 and T5
speeds       figures/wp4_speeds.png: the same detectors with the measured speeds of their inputs
male_ladder, male_speeds: both again for the male brain (figures/male_*.png)
learning     figures/wp4_learning.png: how much training each wiring needs
settings     figures/wp4_settings.png: in how many settings each verdict holds
errors       figures/wp4_errors.png: the untrained scores when synapses are missing
tradeoff     figures/wp2_tradeoff.png: memory against steering
senses       figures/wp3_senses.png: distance from every sense to the outputs
flytasks     figures/wp5_flytasks.png: chasing a target, reading the rotation speed
twobrains    figures/wp4_twobrains.png: female and male, cell type by cell type
replication  figures/replication.png: the untrained scores in both brains

Colours as in wp2_style.py: blue is the real network, orange N1, green N3;
violet, ochre and pink are never a network.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import wp2_style as style  # noqa: E402
from wp34_figures import save, strip  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402  (after wp2_style picks the backend)
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

FEMALE, MALE = ROOT / "results", ROOT / "results" / "male"
INTACT, IDLE = 23.1, 85.4  # degrees: the intact brain in wp3_damage.py, and no steering at all
RECOVERED = LinearSegmentedColormap.from_list("recovered", ["#f4f6f9", "#a9c8f0", style.REAL, "#174a8c"])


def dots(ax, x, y, colour=style.CONTEXT, size=14, **kw):
    return ax.scatter(x, y, s=size, color=colour, edgecolors="white", linewidths=0.5, **kw)


def reference(ax, value, label, where="top", **kw):
    """A dashed line across the panel, named at its end."""
    ax.axvline(value, color=style.SECONDARY, lw=0.9, ls=style.REFERENCE, zorder=1)
    ax.annotate(label, (value, 1.0 if where == "top" else 0.0), xycoords=("data", "axes fraction"), xytext=(3, -3),
                textcoords="offset points", fontsize=7.5, color=style.SECONDARY, va="top", **kw)


# ------------------------------------------------------------------ the ladder

LADDER = [  # column, label, format, group
    ("steps_to_outputs", "steps from eye to outputs", "{:.1f}", "structure"),
    ("clustering", "clustering", "{:.3f}", "structure"),
    ("reciprocity", "two-way links", "{:.1%}", "structure"),
    ("mean_length_um", "mean link length (µm)", "{:.0f}", "structure"),
    ("mirror", "left and right mirror each other", "{:.2f}", "without training"),
    ("DNa02", "DNa02 follows the bar", "{:+.2f}", "without training"),
    ("escape_left_over", "escape answer left without LPLC2, LC4", "{:.0%}", "without training"),
    ("lc4_gradient", "front-to-rear map onto escape neurons", "{:+.2f}", "without training"),
    ("motion", "T4, T5 prefer their direction", "{:+.1%}", "without training"),
    ("error_relative", "steering error, noise in step (°)", "{:.0f}", "trained readout"),
]  # not the error with fixed noise: the real network's first run was unlucky (wp2_repeats.csv)
RUNGS = {"N1": "N1\ndegrees", "N2": "N2\n+ signs,\nweights", "N8": "N8\n+ distance\nfrom the eye", "N3": "N3\n+ region\npairs",
         "N5": "N5\n+ link\nlengths", "N6": "N6\n+ cell\ntypes", "N7": "N7\ntypes and\nlengths", "real": "real\nwiring",
         "N4": "N4\nreal links,\nsigns shuffled"}


def ladder(folder=FEMALE, name="wp4_ladder"):
    """Raw values as numbers, the recovered share (N1 = 0, real = 1) as colour."""
    data = pd.read_csv(folder / "wp4_ladder.csv")
    mean, count = data.groupby("family")[[c for c, *_ in LADDER]].mean(), data.groupby("family").size()
    rungs = [r for r in RUNGS if r in mean.index]
    share = (mean - mean.loc["N1"]) / (mean.loc["real"] - mean.loc["N1"])
    fig, ax = plt.subplots(figsize=(0.67 * len(rungs) + 2.8, 0.34 * len(LADDER) + 1.3), layout="constrained")
    y, positions, group = 0.0, [], None
    for column, label, form, part in LADDER:
        if part != group and group is not None:
            y += 0.45
        if part != group:
            ax.text(-3.85, y - 0.62, part, fontsize=8, fontweight="bold", color=style.INK, va="center")
        group = part
        for i, rung in enumerate(rungs):
            x = i + (0.25 if rungs.index("real") <= i else 0) + (0.25 if rung == "N4" else 0)
            level = float(np.clip(share.loc[rung, column], 0, 1))
            ax.add_patch(plt.Rectangle((x - 0.48, y - 0.46), 0.96, 0.92, color=RECOVERED(level), lw=0))
            text = form.format(mean.loc[rung, column])
            ax.text(x, y, text.lstrip("+-") if not float(text.strip("%")) else text, ha="center", va="center", fontsize=8,
                    color="white" if level > 0.55 else style.INK)
        ax.text(-0.6, y, label, ha="right", va="center", fontsize=8, color=style.INK)
        positions.append(y)
        y += 1
    for i, rung in enumerate(rungs):
        x = i + (0.25 if rungs.index("real") <= i else 0) + (0.25 if rung == "N4" else 0)
        ax.text(x, y - 0.35, RUNGS[rung] + (f"\n(n = {count[rung]})" if rung != "real" else ""), ha="center", va="top",
                fontsize=7.5, color=style.SECONDARY)
    ax.set(xlim=(-3.9, len(rungs) + 0.1), ylim=(y + 1.0, -1.0))
    ax.axis("off")
    ax.set_title("What must be kept before each property of the real brain comes back", x=0.0, fontsize=9.5)
    bar = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, 100), RECOVERED), ax=ax, orientation="horizontal",
                       shrink=0.35, aspect=30, pad=0.01, location="bottom")
    bar.set_label("% of the way from N1 to the real wiring", fontsize=7.5)
    bar.ax.tick_params(labelsize=7.5)
    bar.outline.set_visible(False)
    save(fig, name)


# ------------------------------------------------------------ whole cell types

def celltypes():
    table = pd.read_csv(FEMALE / "wp3_extra.csv")
    alone = table[~table.lesion.str.contains(r"random|intact")].set_index("lesion")
    instead = table[table.lesion.str.endswith(", random instead")]
    instead = instead.assign(lesion=instead.lesion.str.removesuffix(", random instead"))
    single = alone[~alone.index.str.contains("all | and ")].sort_values("error").tail(25)
    fig, ax = plt.subplots(figsize=(6.4, 5.2), layout="constrained")
    for i, (name, row) in enumerate(single.iterrows()):
        spare = instead[instead.lesion == name].error.to_numpy()
        ax.plot([spare.mean(), row.error], [i, i], color=style.GRID, lw=2.4, zorder=2, solid_capstyle="round")
        ax.plot([spare.mean()] * 2, [i - 0.3, i + 0.3], color=style.INK, lw=1.2, zorder=3, solid_capstyle="butt")
        dots(ax, spare, np.full(len(spare), i), zorder=3, label="as many random neurons" if i == 0 else None)
        dots(ax, [row.error], [i], style.REAL, 42, zorder=4, label="this cell type" if i == 0 else None)
    ax.set_yticks(range(len(single)), [f"{n}  ({int(r.neurons):,})" for n, r in single.iterrows()], fontsize=7.5)
    ax.tick_params(axis="y", length=0)
    ax.set(xlim=(15, 108), ylim=(-0.8, len(single) + 0.6), xlabel="steering error after silencing (degrees)",
           title="Silencing one cell type (number of neurons)")
    ax.grid(axis="x")
    ax.grid(False, axis="y")
    reference(ax, INTACT, "intact")
    reference(ax, IDLE, "no steering")
    ax.legend(loc="lower right", bbox_to_anchor=(84, 0.2), bbox_transform=ax.transData, handletextpad=0.2)
    save(fig, "wp3_celltypes")


# ------------------------------------------------------------------- rescues

def rescue():
    from wp3_rescue import MARGIN, rescues
    extra = pd.read_csv(FEMALE / "wp3_extra.csv").groupby("lesion").error.mean()
    data, pairs = pd.read_csv(FEMALE / "wp3_rescue.csv"), rescues()
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.5), layout="constrained", width_ratios=[1.3, 1, 1.15])

    ax = axes[0]
    shown = [("all T4", style.VIOLET), ("all T5", style.OCHRE), ("all T4 and T5", style.PINK), None,
             ("LC4", style.VIOLET), ("LPLC2", style.OCHRE), ("LPLC2 and LC4", style.PINK)]
    labels = ["T4", "T5", "both", "", "LC4", "LPLC2", "both"]
    for i, item in enumerate(shown):
        if item:
            ax.bar(i, extra[item[0]], width=0.72, color=item[1])
            ax.text(i, extra[item[0]] + 1.5, f"{extra[item[0]]:.0f}", ha="center", fontsize=8, color=style.INK)
    ax.axhline(INTACT, color=style.SECONDARY, lw=0.9, ls=style.REFERENCE)
    ax.text(3, INTACT + 1.5, "intact", ha="center", fontsize=7.5, color=style.SECONDARY)
    ax.set_xticks(range(len(shown)), labels, fontsize=7.8)
    ax.tick_params(axis="x", length=0)
    ax.set(title="Losing both hurts less than losing one", ylabel="steering error (degrees)", ylim=(0, 104))

    ax = axes[1]
    better = pairs[["error_a", "error_b"]].min(axis=1)
    limits = (18, 112)
    ax.plot(limits, limits, color=style.AXIS, lw=0.9)
    ax.fill_between(limits, [limits[0]] * 2, np.array(limits) - MARGIN, color=style.PINK, alpha=0.07, lw=0)
    for chosen, colour, name in ((pairs.alignment >= 0, style.CONTEXT, "same direction"),
                                 (pairs.alignment < 0, style.PINK, "opposite directions")):
        dots(ax, better[chosen], pairs.error_pair[chosen], colour, 20, zorder=3, label=name)
    ax.text(110, 22, "rescue", color=style.PINK, fontsize=8.5, ha="right")
    ax.set(title=f"All {len(pairs)} pairs of 16 harmful types", xlabel="error after losing the milder one alone",
           ylabel="error after losing both", xlim=limits, ylim=(limits[0], 134))
    ax.legend(loc="upper left", title="effects on the command", title_fontsize=7.5, handletextpad=0.1, ncols=2, columnspacing=1)

    ax = axes[2]
    wide = data.pivot_table(index="lesion", columns="side", values="error").dropna()
    wide = wide[~wide.index.str.startswith("random")]
    one = wide[["left", "right"]].mean(axis=1)
    order = (wide.both - one).sort_values().index
    for i, name in enumerate(order):
        helps = wide.both[name] < one[name] - MARGIN
        ax.plot([one[name], wide.both[name]], [i, i], color=style.PINK if helps else style.GRID, lw=1.6, zorder=2)
        dots(ax, [one[name]], [i], style.VIOLET, 26, zorder=3, label="one side only" if i == 0 else None)
        dots(ax, [wide.both[name]], [i], style.OCHRE, 26, zorder=3, label="both sides" if i == 0 else None)
    ax.set_yticks(range(len(order)), order, fontsize=7)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x")
    ax.grid(False, axis="y")
    ax.set(title="Silencing one side, or both", xlabel="steering error (degrees)", ylim=(-0.8, len(order) + 1.6))
    ax.legend(loc="upper right", ncols=2, handletextpad=0.1)
    save(fig, "wp3_rescue")


# ----------------------------------------------------------- motion detectors

def detectors():
    from wp4_biology import PERIOD, direction_scores
    types = [f"{t}{k}" for t in ("T4", "T5") for k in "abcd"]
    known = dict(zip("abcd", ("front\nto back", "back\nto front", "up", "down")))
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2), layout="constrained", sharey=True)
    for ax, rho in zip(axes, (1.0, 2.0)):  # wp4_biology.py fixed 1 as the headline; 2 shows more
        rng = np.random.default_rng(0)
        for folder, marker, face, name in ((FEMALE, "o", style.REAL, "female"), (MALE, "D", "white", "male")):
            path = folder / "wp4_motion.csv"
            if not path.exists():
                continue
            rows = pd.read_csv(path)
            s = direction_scores(rows[(rows.rho == rho) & (rows.period == PERIOD)])
            if folder == FEMALE:
                nulls = s[s.family != "real"]
                for i, t in enumerate(types):
                    v = 100 * nulls.selectivity[nulls.type == t]
                    dots(ax, i + rng.uniform(-0.2, 0.2, len(v)), v, size=11, zorder=2,
                         label="random networks" if i == 0 else None)
                v = 100 * nulls.groupby(["family", "seed"]).selectivity.mean()
                dots(ax, 8.6 + rng.uniform(-0.2, 0.2, len(v)), v, size=11, zorder=2)
            real = s[s.family == "real"].set_index("type").selectivity.reindex(types)
            ax.plot([*range(8), 8.6], 100 * np.array([*real, real.mean()]), marker, ms=7, mfc=face, mec=style.REAL if face == "white" else "white", mew=1.4,
                    label=name, zorder=4, ls="none")
        ax.axhline(0, color=style.AXIS, lw=0.9)
        ax.axvline(7.8, color=style.GRID, lw=0.9)
        ax.set_xticks([*range(8), 8.6], [f"{t}\n{known[t[-1]]}" for t in types] + ["mean\nof all"], fontsize=6.6)
        ax.tick_params(axis="x", length=0)
        ax.set(title=f"Recurrent strength {rho:g}")
    axes[0].set_ylabel("known direction over the opposite one (%)")
    axes[0].legend(loc="upper left", ncols=3, handletextpad=0.2, columnspacing=0.9)
    low, high = axes[0].get_ylim()
    axes[0].set_ylim(low, high + 0.15 * (high - low))
    save(fig, "wp4_detectors")


def speeds(folder=FEMALE, name="wp4_speeds"):
    from wp4_speeds import SPEEDS, scores
    s = scores(pd.read_csv(folder / "wp4_speeds.csv")).query("rho == 1")
    order = ["swapped x3", "equal", "slow x2", "slow x3", "slow x5"]
    names = ["swapped\n(3x)", "all\nequal", "slow cells\n2x slower", "slow cells\n3x slower", "slow cells\n5x slower"]
    assert set(order) == set(SPEEDS)
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.3), layout="constrained", width_ratios=[1, 1.2])
    ax, rng = axes[0], np.random.default_rng(0)
    mean = 100 * s.groupby(["speeds", "family", "seed"]).selectivity.mean()
    for i, speed in enumerate(order):
        block = mean[speed]
        for families, colour, label in ((("N1", "N2", "N3"), style.CONTEXT, "random wiring (N1-N3)"),
                                        (("N6", "N7"), style.OCHRE, "same cell types (N6, N7)")):
            v = block[block.index.get_level_values("family").isin(families)]
            dots(ax, i + rng.uniform(-0.2, 0.2, len(v)), v, colour, 12, zorder=2, label=label if i == 0 else None)
    ax.plot(range(5), [mean[n, "real", 0] for n in order], color=style.REAL, marker="o", ms=7, mec="white", mew=1, zorder=4,
            label="real wiring")
    ax.axhline(0, color=style.AXIS, lw=0.9)
    ax.set_xticks(range(5), names, fontsize=7)
    ax.set(title="Average of the eight motion detectors", ylabel="known direction over the opposite one (%)")
    ax.legend(loc="lower right", fontsize=7.5, handletextpad=0.2)
    ax = axes[1]
    wide = 100 * s[s.family == "real"].pivot_table(index="type", columns="speeds", values="selectivity")
    known = dict(zip("abcd", ("front\nto back", "back\nto front", "up", "down")))
    for i, (kind, row) in enumerate(wide.iterrows()):
        ax.plot([i, i], [row["swapped x3"], row["slow x3"]], color=style.GRID, lw=2.4, zorder=1, solid_capstyle="round")
    for column, colour, label in (("slow x3", style.REAL, "measured speeds"), ("equal", style.CONTEXT, "all equal"),
                                  ("swapped x3", style.PINK, "speeds swapped")):
        dots(ax, range(len(wide)), wide[column], colour, 40, zorder=3, label=label)
    ax.axhline(0, color=style.AXIS, lw=0.9)
    ax.set_xticks(range(len(wide)), [f"{k}\n{known[k[-1]]}" for k in wide.index], fontsize=6.8)
    ax.tick_params(axis="x", length=0)
    ax.set(title="Real wiring, one detector type at a time")
    ax.legend(loc="lower right", fontsize=7.5, handletextpad=0.1)
    save(fig, name)


# ------------------------------------------------------------------- learning

def learning():
    data = pd.read_csv(FEMALE / "wp4_learning.csv")
    by = data.groupby(["way", "examples", "family", "seed"]).error.mean().reset_index()
    sizes = sorted(by.examples.unique())
    place = {n: i for i, n in enumerate(sizes)}
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2), layout="constrained", sharey=True)
    for ax, way, title in zip(axes, ("from scratch", "on instinct"),
                              ("Starting from nothing", 'Starting from the rule "turn towards DNa02"')):
        block = by[by.way == way]
        for family in ("N0", "N2", "N4", "N3", "N1", "real"):
            mean = block[block.family == family].groupby("examples").error.mean()
            if len(mean):
                style.line(ax, [place[n] for n in mean.index], mean, family, zorder=5 if family == "real" else 3)
        ax.axhline(IDLE, color=style.SECONDARY, lw=0.9, ls=style.REFERENCE)
        ax.text(len(sizes) - 0.8, IDLE - 1.5, "no steering at all", ha="right", va="top", fontsize=7.5, color=style.SECONDARY)
        ax.set_xticks(range(len(sizes)), [f"{n:,}" for n in sizes])
        ax.set(title=title, xlabel="examples the readout has learned from")
    axes[0].set_ylabel("steering error (degrees)")
    axes[0].set_ylim(bottom=0)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=6, fontsize=7.2, columnspacing=1.2)
    save(fig, "wp4_learning")


# ------------------------------------------------------------------- settings

def settings():
    table = pd.read_csv(FEMALE / "wp4_settings_summary.csv")
    order = ["trained steering", "DNa02 follows the bar, untrained", "left-right mirror symmetry, untrained",
             "dedicated escape route, untrained"]
    names = ["steers better\n(trained readout)", "DNa02 follows\nthe bar better", "left and right mirror\neach other better",
             "escape route is\nmore private"]
    look = {"N1": (style.N1, "o", "than N1 (same degrees)"), "N3": (style.N3, "s", "than N3 (same region pairs)"),
            "N4": ("white", "D", "than N4 (signs shuffled)")}
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.9), layout="constrained", sharey=True)
    for ax, kind, title in zip(axes, ("radius", "input"), ("Strength matched by the loudest loop", "Strength matched by total input")):
        block = table[table["strength matched by"] == kind]
        for k, (family, (face, marker, label)) in enumerate(look.items()):
            wins = block[block.family == family].set_index("score").wins.reindex(order)
            ax.plot(100 * wins, np.arange(4) + 0.2 * (k - 1), marker, ms=7, mfc=face,
                    mec=style.REAL if family == "N4" else "white", mew=1.2, label=label, ls="none", zorder=3)
        ax.axvline(50, color=style.SECONDARY, lw=0.9, ls=style.REFERENCE, zorder=1)
        ax.set(title=f"{title} ({int(block.settings.iloc[0])} settings)", xlabel="% of settings in which the real wiring wins",
               xlim=(-4, 104), ylim=(3.6, -0.6))
        ax.grid(axis="x")
        ax.grid(False, axis="y")
    axes[0].set_yticks(range(4), names)
    axes[0].tick_params(axis="y", length=0)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncols=3, handletextpad=0.2)
    save(fig, "wp4_settings")


# ------------------------------------------------------------- lost synapses

def errors():
    data = pd.read_csv(FEMALE / "wp4_errors.csv")
    nulls = pd.read_csv(FEMALE / "wp4_innate.csv").query("rho == 1 and family != 'real'")
    panels = [("mirror", "mirror_median", "Left and right mirror each other"), ("DNa02", "index_DNa02", "DNa02 follows the bar"),
              ("escape_left_over", "loom_without_detectors", "Escape answer left without LPLC2, LC4")]
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 2.7), layout="constrained")
    for ax, (column, other, title) in zip(axes, panels):
        crowd = nulls[other]
        ax.axhspan(crowd.quantile(0.05), crowd.quantile(0.95), color=style.CONTEXT, alpha=0.22, lw=0)
        ax.text(31, crowd.quantile(0.5), "90% of the\nrandom networks", ha="right", va="center", fontsize=7.5, color=style.SECONDARY)
        mean = data.groupby("lost")[column].mean()
        ax.plot(100 * mean.index, mean, color=style.REAL, lw=1.6, zorder=3)
        dots(ax, 100 * data.lost, data[column], style.REAL, 22, zorder=4)
        ax.axhline(0, color=style.AXIS, lw=0.8)
        ax.set(title=title, xlabel="% of all synapses lost", xlim=(-2, 32))
        ax.set_xticks([0, 10, 20, 30])
    save(fig, "wp4_errors")


# ------------------------------------------------------ memory against steering

def tradeoff():
    memory = pd.concat([pd.read_csv(FEMALE / "wp2_tradeoff.csv"), pd.read_csv(FEMALE / "wp2_memory.csv")], ignore_index=True)
    memory = memory[memory.readout == "all"].groupby(memory.family.astype(str)).test_capacity.mean()
    steps = pd.read_csv(FEMALE / "wp2_shortcuts.csv").groupby("share").error_relative.mean()
    tasks = pd.read_csv(FEMALE / "wp2_tasks_relative.csv")
    other = tasks[(tasks.task == "bar") & (tasks.readout == "descending")].groupby("family").test_error.mean()
    ladder_file = FEMALE / "wp4_ladder.csv"
    if ladder_file.exists():
        own = pd.read_csv(ladder_file).groupby("family").error_relative.mean()
        other = pd.concat([other, own[[f for f in own.index if f not in other.index]]])
    fig, ax = plt.subplots(figsize=(5.4, 3.7), layout="constrained")
    path = [(0.0, "real")] + [(float(f), f) for f in memory.index if f.replace(".", "").isdigit()] + [(1.0, "N2")]
    path = [(s, steps[s], memory[f]) for s, f in sorted(path) if f in memory.index and s in steps.index]
    ax.plot([p[1] for p in path], [p[2] for p in path], color=style.REAL, lw=1.4, zorder=2)
    for share, x, y in path:
        dots(ax, [x], [y], style.REAL, 52 if share == 0 else 30, zorder=4)
        name = {0: "real wiring", 1: "all links\nrewired"}.get(share, f"{100 * share:g}%")
        ax.annotate(name, (x, y), xytext={1: (-7, 0), 0.1: (-9, 4), 0.03: (4, 7)}.get(share, (0, 7)), textcoords="offset points", fontsize=7.5, color=style.INK,
                    ha="right" if share == 1 else "center", va="center" if share == 1 else "bottom")
    ax.text(16.8, 6.75, "share of links rewired", ha="center", fontsize=7.5, color=style.SECONDARY)
    for family in ("N0", "N1", "N3", "N4", "N5", "N6"):
        if family in memory.index and family in other.index:
            dots(ax, [other[family]], [memory[family]], size=30, zorder=3)
            ax.annotate(family, (other[family], memory[family]), xytext=(5, -9), textcoords="offset points", fontsize=7.5,
                        color=style.SECONDARY)
    ax.set(title="A few shortcuts give quick steering and cost no memory", xlabel="steering error, noise in step (degrees; left is better)",
           ylabel="memory capacity, read from all neurons", xlim=(7, 27.5), ylim=(4.1, 6.95))
    save(fig, "wp2_tradeoff")


# --------------------------------------------------------------- other senses

def senses():
    data = pd.read_csv(FEMALE / "wp3_senses.csv")
    steps = data.pivot_table(index="sense", columns="family", values="steps").sort_values("real")
    count = data.groupby("sense").neurons.first()
    fig, ax = plt.subplots(figsize=(6.0, 2.6), layout="constrained")
    for i, (name, row) in enumerate(steps.iterrows()):
        ax.plot([row.N2, row.real], [i, i], color=style.GRID, lw=3, zorder=1, solid_capstyle="round")
    for family, colour, label in (("N2", style.CONTEXT, "same degrees (N2)"), ("N3", style.N3, "same region pairs (N3)"),
                                  ("real", style.REAL, "real wiring")):
        dots(ax, steps[family], range(len(steps)), colour, 100 if family == "N3" else 44, label=label, zorder=3)
    ax.set_yticks(range(len(steps)), [f"{s} ({count[s]:,})" for s in steps.index])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x")
    ax.grid(False, axis="y")
    ax.set(xlabel="mean number of steps to the descending neurons", title="From every sense to the outputs (number of sensory cells)",
           ylim=(-0.6, len(steps) - 0.1))
    ax.legend(loc="lower right", fontsize=7.5, handletextpad=0.1)
    save(fig, "wp3_senses")


# ------------------------------------------------------------------ fly tasks

def flytasks():
    data, motion = pd.read_csv(FEMALE / "wp5_flytasks.csv"), pd.read_csv(FEMALE / "wp5_motion.csv")
    families = ("N1", "N2", "N3", "N4")
    fixed = data[data.family.isin(["ideal", "no control"])].set_index("family").error
    fig, axes = plt.subplots(1, 4, figsize=(9.0, 2.8), layout="constrained")
    for ax, noise, title in ((axes[0], "absolute", "Chasing, fixed noise"), (axes[1], "relative", "Chasing, noise in step")):
        block = data[data.noise == noise]
        strip(ax, block, "error", families)
        ax.axhline(fixed["no control"], color=style.SECONDARY, lw=0.9, ls=style.REFERENCE)
        ax.axhline(fixed["ideal"], color=style.SECONDARY, lw=0.9, ls=style.REFERENCE)
        ax.text(-0.55, fixed["no control"] - 2, "no control", ha="left", va="top", fontsize=7.5, color=style.SECONDARY)
        ax.text(3.55, fixed["ideal"] - 1.5, "ideal", ha="right", va="top", fontsize=7.5, color=style.SECONDARY)
        ax.set(title=title, ylim=(0, 92))
    axes[0].set_ylabel("distance to the target (degrees)")
    for ax, readout, title in ((axes[2], "descending", "Rotation, from the outputs"),
                               (axes[3], "T4 and T5", "Rotation, from T4 and T5")):
        strip(ax, motion[motion.readout == readout], "r2", families)
        ax.set(title=title, ylim=(-0.05, 1))
    axes[2].set_ylabel("R² for the speed of the stripes")
    save(fig, "wp5_flytasks")


# ------------------------------------------------------------- female and male

def twobrains():
    types = pd.read_csv(MALE / "wp4_matched_types.csv")
    summary = pd.read_csv(MALE / "wp4_matched_summary.csv").set_index("comparison")
    ready = "effect_male" in types
    fig, axes = plt.subplots(1, 3 if ready else 2, figsize=(10.4 if ready else 7.4, 3.1), layout="constrained")
    ax = axes[0]
    rng = np.random.default_rng(0)
    jitter = lambda v: v * np.exp(rng.uniform(-0.09, 0.09, len(v)))  # noqa: E731
    ax.scatter(jitter(types.neurons_female), jitter(types.neurons_male), s=5, color=style.VIOLET, alpha=0.25, lw=0)
    ax.plot([1, 3000], [1, 3000], color=style.AXIS, lw=0.9)
    r = np.corrcoef(np.log(types.neurons_female), np.log(types.neurons_male))[0, 1]
    ax.set(xscale="log", yscale="log", xlabel="neurons in the female", ylabel="neurons in the male",
           title=f"{len(types):,} cell types, same numbers (r = {r:.2f})")
    ax = axes[1]
    column = "similarity of a type's inputs (median cosine)"
    rows = [("halves of\nfemale", summary[column]["left against right, female"], style.CONTEXT),
            ("halves of\nmale", summary[column]["left against right, male"], style.CONTEXT),
            ("female\nvs male", summary[column][["female against male, left halves", "female against male, right halves"]].mean(), style.VIOLET),
            ("names\nshuffled", summary[column]["chance: female, senders shuffled"], style.CONTEXT)]
    for i, (_, value, colour) in enumerate(rows):
        ax.bar(i, value, width=0.66, color=colour)
        ax.text(i, value + 0.015, f"{value:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(4), [name for name, *_ in rows], fontsize=7.5)
    ax.tick_params(axis="x", length=0)
    ax.set(ylim=(0, 1.08), ylabel="median similarity (1 = identical)", title="Where a type gets its input from")
    if ready:
        ax = axes[2]
        d = types.dropna(subset=["effect_female", "effect_male"])
        everything = d[(d.effect_female > 0) & (d.effect_male > 0)]  # as in wp4_twobrains.py; the dots leave out tiny effects
        d = d[(d.effect_female > 1e-6) & (d.effect_male > 1e-6)]
        ax.scatter(d.effect_female, d.effect_male, s=5, color=style.VIOLET, alpha=0.25, lw=0)
        ax.set(xscale="log", yscale="log", xlabel="effect in the female", ylabel="effect in the male",
               title=f"Importance for steering (rank r = {everything.effect_female.corr(everything.effect_male, 'spearman'):.2f})")
    save(fig, "wp4_twobrains")


def replication():
    panels = [("steps", "Steps from eye to outputs"), ("mirror_median", "Left and right mirror each other"),
              ("index_DNa02", "DNa02 follows the bar"), ("loom_without_detectors", "Escape answer without LPLC2, LC4")]
    fig, axes = plt.subplots(2, 4, figsize=(10.4, 4.7), layout="constrained", sharey="col")
    for row, (line, (folder, brain)) in enumerate(zip(axes, ((FEMALE, "female"), (MALE, "male")))):
        data = pd.read_csv(folder / "wp4_innate.csv").query("rho == 1")
        ladder_file = folder / "wp4_ladder.csv"
        steps = pd.read_csv(ladder_file)[["family", "steps_to_outputs"]].rename(columns={"steps_to_outputs": "steps"}) if ladder_file.exists() else None
        for ax, (column, title) in zip(line, panels):
            block = steps if column == "steps" else data
            if block is None:
                ax.axis("off")
                continue
            families = [f for f in ("N0", "N1", "N2", "N3", "N4") if f in set(block.family)] if column != "steps" else [
                f for f in ("N1", "N2", "N3", "N5", "N6", "N7") if f in set(block.family)]
            real = strip(ax, block, column, families)
            ax.annotate(f"real {real:.3g}" if column == "steps" else f"real {real:.2f}", (0.02, real), xycoords=("axes fraction", "data"),
                        xytext=(0, 3), textcoords="offset points", fontsize=7.5, color=style.REAL)
            if row == 0:
                ax.set_title(title)
        line[0].set_ylabel(f"{brain} brain", color=style.INK, fontsize=9)
    save(fig, "replication")


FIGURES = {"ladder": (ladder, [FEMALE / "wp4_ladder.csv"]),
           "celltypes": (celltypes, [FEMALE / "wp3_extra.csv"]),
           "rescue": (rescue, [FEMALE / "wp3_rescue.csv", FEMALE / "wp3_rescue_open_loop.csv", FEMALE / "wp3_extra.csv"]),
           "detectors": (detectors, [FEMALE / "wp4_motion.csv"]),
           "speeds": (speeds, [FEMALE / "wp4_speeds.csv"]),
           "male_ladder": (lambda: ladder(MALE, "male_wp4_ladder"), [MALE / "wp4_ladder.csv"]),
           "male_speeds": (lambda: speeds(MALE, "male_wp4_speeds"), [MALE / "wp4_speeds.csv"]),
           "learning": (learning, [FEMALE / "wp4_learning.csv"]),
           "settings": (settings, [FEMALE / "wp4_settings_summary.csv"]),
           "errors": (errors, [FEMALE / "wp4_errors.csv", FEMALE / "wp4_innate.csv"]),
           "tradeoff": (tradeoff, [FEMALE / "wp2_tradeoff.csv"]),
           "senses": (senses, [FEMALE / "wp3_senses.csv"]),
           "flytasks": (flytasks, [FEMALE / "wp5_flytasks.csv", FEMALE / "wp5_motion.csv"]),
           "twobrains": (twobrains, [MALE / "wp4_matched_types.csv"]),
           "replication": (replication, [MALE / "wp4_innate.csv"])}


if __name__ == "__main__":
    style.apply()
    for name in sys.argv[1:] or FIGURES:
        draw, files = FIGURES[name]
        missing = [f.name for f in files if not f.exists()]
        if missing:
            print(f"skipped {name}: no {', '.join(missing)}")
        else:
            draw()
