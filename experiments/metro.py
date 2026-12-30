"""A metro map of the shortest routes from the eye to the outputs.

    .venv/bin/python experiments/metro.py

For eight outputs (descending neurons known for turning or escape, and the two
with the largest effect on steering, experiments/wp3_damage.py) the shortest
route from any L1-L3 neuron of the eye is found; among equally short routes, the
one with the largest product of input shares wins. Left: the real wiring, right
members of each pair, stations named by cell type. Right: the same outputs in
N1, where every neuron has as many links as before but random partners. Below,
the number of steps to all 1,256 outputs.

Outputs: figures/metro.png and results/metro_routes.csv (both sides of both
brains, and two N1 copies).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import dijkstra

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "data"), str(ROOT / "src")]

import wp2_style as style  # noqa: E402
from nullmodels import sample  # noqa: E402
from portraits import cell_types, network  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402  (after wp2_style picks the backend)

EYE = ("L1", "L2", "L3")
OUTPUTS = {"DNp71": "", "DNb05": "", "DNp11": "escape", "DNa02": "turning", "DNa01": "turning",
           "DNp01": "escape", "DNp04": "escape", "DNge141": ""}
HEIGHT = {  # station -> height on the map; chosen by hand so that lines rarely cross
    "L1": 7.0, "L2": 5.4, "L3": 2.4,
    "L5": 7.0, "Tm2": 6.0, "Tm4": 4.9, "TmY10": 3.6, "Tm20": 2.4, "Mi9": 0.9,
    "MTe31": 7.0, "LPLC4": 6.0, "LT51": 4.1, "LPLC2": 2.1, "MeLp1": 0.9,
    "DNp71": 7.0, "DNb05": 6.0, "DNp11": 5.2, "DNa02": 4.5, "DNa01": 3.7, "DNp01": 2.5, "DNp04": 1.7, "DNge141": 0.9}


def routes(net):
    """Shortest route from the eye to every output on the list, and the steps to all outputs."""
    e, label, side = net.edges, cell_types(net), net.nodes.side.to_numpy()
    pre, post = e.pre.to_numpy(), e.post.to_numpy()
    share = e.weight.to_numpy() / np.bincount(post, weights=e.weight, minlength=net.n)[post]
    cost = sparse.csr_matrix((1000 - np.log(share), (pre, post)), (net.n, net.n))  # few steps first, then strong ones
    far, back, _ = dijkstra(cost, indices=np.flatnonzero(np.isin(label, EYE)), return_predecessors=True, min_only=True)
    synapses = sparse.csr_matrix((e.weight.to_numpy(), (pre, post)), (net.n, net.n))
    rows = []
    for output in OUTPUTS:
        for i in np.flatnonzero(label == output):
            path = [i]
            while back[path[-1]] >= 0:
                path.append(back[path[-1]])
            path = path[::-1]
            rows.append({"output": output, "side": side[i], "steps": len(path) - 1, "route": " > ".join(label[path]),
                         "synapses": " ".join(str(int(synapses[a, b])) for a, b in zip(path, path[1:]))})
    steps = np.round(far[np.flatnonzero(net.nodes.super_class == "descending")] / 1000)
    return pd.DataFrame(rows), steps[np.isfinite(steps)].astype(int)


def track(ax, x, y, colour, bend=0.16):
    """A line between two stations that leaves and arrives level, as on a metro map."""
    middle = (x[0] + x[1]) / 2
    points = [(x[0], y[0]), (middle - bend, y[0]), (middle + bend, y[1]), (x[1], y[1])]
    ax.plot(*zip(*points), color=colour, lw=5, solid_joinstyle="round", solid_capstyle="round", zorder=2)


def station(ax, x, y, name, ha="center", dx=0.0, dy=0.36, note=""):
    ax.scatter([x], [y], s=70, facecolor="white", edgecolor=style.INK, linewidth=1.6, zorder=4)
    ax.text(x + dx, y + dy, name, ha=ha, va="center", fontsize=8.5, zorder=5,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6, "alpha": 0.85})
    if note:
        ax.text(x + dx + 0.52, y + dy, note, ha="left", va="center", fontsize=8, color=style.SECONDARY)


def panel(ax, table, colour, title):
    stops = {}
    for route in table.route:
        names = route.split(" > ")
        for k, name in enumerate(names):
            stops[name] = 3 if name in OUTPUTS else k
        for a, b in zip(names, names[1:]):
            track(ax, (stops[a], stops[b]), (HEIGHT[a], HEIGHT[b]), colour)
    for name, x in stops.items():
        if name in OUTPUTS:
            station(ax, x, HEIGHT[name], name, "left", dx=0.1, dy=0, note=OUTPUTS[name])
        elif x == 0:
            station(ax, x, HEIGHT[name], name, "right", dx=-0.1, dy=0)
        else:
            station(ax, x, HEIGHT[name], name)
    ax.set(xlim=(-0.35, 4.0), ylim=(0.2, 8.1))
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    for x, text in ((0, "eye"), (3, "outputs")):
        ax.text(x, 7.85, text, ha="center", fontsize=8.5, color=style.SECONDARY)


def main():
    style.apply()
    female = network("female")
    tables, steps = [], {}
    for brain, family, seed in (("female", "real", 0), ("male", "real", 0), ("female", "N1", 0), ("female", "N1", 1)):
        net = network(brain)
        table, steps[brain, family, seed] = routes(net if family == "real" else sample(net, family, seed))
        tables.append(table.assign(brain=brain, family=family, seed=seed))
        every = steps[brain, family, seed]
        print(f"{brain} {family} {seed}: {every.mean():.2f} steps on average, direct links from the eye to "
              f"{(every == 1).sum()} of {len(every)} outputs")
    data = pd.concat(tables)
    data.to_csv(ROOT / "results" / "metro_routes.csv", index=False)
    print(data[data.family == "real"].to_string(index=False))

    fig = plt.figure(figsize=(10.2, 5.6))
    grid = fig.add_gridspec(2, 2, height_ratios=[3.6, 1], hspace=0.16, wspace=0.08, left=0.03, right=0.99, top=0.94, bottom=0.09)
    for k, (family, colour, title) in enumerate((("real", style.REAL, "Real wiring: no direct line to any output"),
                                                 ("N1", style.N1, "Random partners (N1): direct lines to most outputs"))):
        chosen = data[(data.brain == "female") & (data.family == family) & (data.seed == 0) & (data.side == "right")]
        panel(fig.add_subplot(grid[0, k]), chosen, colour, title)
        every = steps["female", family, 0]
        ax = fig.add_subplot(grid[1, k])
        share = [100 * (every == s).mean() for s in range(1, 7)]
        ax.bar(range(1, 7), share, width=0.62, color=colour)
        for s, v in zip(range(1, 7), share):
            ax.text(s, v + 2, f"{v:.0f}%" if v >= 0.5 or v == 0 else "<1%", ha="center", fontsize=8, color=style.INK)
        ax.set(xlim=(0.3, 6.7), ylim=(0, 66), yticks=[], xticks=range(1, 7))
        ax.set_xlabel(f"steps from the eye to each of the {len(every):,} outputs (mean {every.mean():.1f})", fontsize=8.5)
        ax.grid(False)
        ax.spines["left"].set_visible(False)
    fig.savefig(ROOT / "figures" / "metro.png")
    print("wrote figures/metro.png")


if __name__ == "__main__":
    main()
