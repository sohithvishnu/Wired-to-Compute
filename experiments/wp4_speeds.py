"""What a wiring diagram leaves out: give some cells their measured speed, and motion vision appears.

    .venv/bin/python experiments/wp4_speeds.py run [nulls_per_family] [workers]
    .venv/bin/python experiments/wp4_speeds.py report

The model gives every neuron the same speed, because a connectome holds no
speeds. The motion detectors T4 and T5 then hardly prefer any direction of
motion (wp4_biology.py). But motion can only be told from the comparison of a
fast signal with a slow one. Arenz et al. (2017, Current Biology 27:929) have
measured the cells that feed the detectors: Mi1, Tm3, Tm1, Tm2 and Tm4 respond
fast, Mi4, Mi9 and Tm9 slowly. Here these eight types get their speeds; the
wiring, the strengths and all other neurons stay as they are.

equal       every neuron as fast as before (time constant 2.8 steps)
slow x2-x5  Mi4, Mi9 and Tm9 are 2, 3 or 5 times slower than that
swapped x3  control: the fast group is 3 times slower instead

If the wiring holds the right spatial arrangement, the detectors must come to
prefer their known direction, and the opposite one when the speeds are
swapped. Random wiring must do neither. Predictions: notes/wp3_wp4_plan.md,
items 37 and 38. Stimulus and score as in wp4_biology.py.

Output: results/wp4_speeds.csv, one row per network, speed setting, recurrent
strength, detector type and stripe speed. BRAIN=male runs the male brain,
FAMILIES=N6,N7 only these null models, THRESHOLD=10 links of ten synapses.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import wp2  # noqa: E402  (also puts src/ on the path)
import wp4_biology as biology  # noqa: E402
from wp4_innate import run_all  # noqa: E402

RESULTS = "wp4_speeds.csv"
FAST, SLOW = ("Mi1", "Tm3", "Tm1", "Tm2", "Tm4"), ("Mi4", "Mi9", "Tm9")
SPEEDS = {"equal": (1, 1), "slow x2": (1, 2), "slow x3": (1, 3), "slow x5": (1, 5), "swapped x3": (3, 1)}
RHOS = (1.0, 2.0)
FAMILIES = ("N1", "N2", "N3", "N4", "N6", "N7") if wp2.BRAIN == "female" else ("N1", "N2", "N3")
FAMILIES = tuple(os.environ["FAMILIES"].split(",")) if "FAMILIES" in os.environ else FAMILIES


def alphas(types, slower_fast, slower_slow):
    """Update rate of every neuron; `slower_*` say how many times slower a group is."""
    constant = np.full(len(types), -1 / np.log(1 - wp2.ALPHA))  # in steps
    constant[np.isin(types, FAST)] *= slower_fast
    constant[np.isin(types, SLOW)] *= slower_slow
    return (1 - np.exp(-1 / constant)).astype(np.float32)[:, None]


def evaluate(job):
    family, seed = job
    net, eye, _ = wp2.setup()
    w = wp2.weights(family, seed)
    types, side = net.nodes.cell_type.fillna("").to_numpy(), net.nodes.side.to_numpy()
    cells = np.flatnonzero(net.nodes.cell_type.str.fullmatch(r"T[45][abcd]").fillna(False))
    usual, rows = wp2.ALPHA, []
    for name, factors in SPEEDS.items():
        rate = alphas(types, *factors)
        for rho in RHOS:
            wp2.ALPHA = rate  # read by wp4_innate.respond
            swing = biology.motion(w, rho, eye, cells, side[cells])
            wp2.ALPHA = usual
            for kind in sorted(set(types[cells])):
                mean = swing[types[cells] == kind].mean(axis=0)
                rows += [{"family": family, "seed": seed, "speeds": name, "rho": rho, "type": kind, "period": period}
                         | dict(zip(biology.DIRECTIONS, mean[p])) for p, period in enumerate(biology.PERIODS)]
    s = scores(pd.DataFrame(rows))
    head = s[s.rho == 1].groupby("speeds").selectivity.mean()
    return (rows,), "mean preference " + ", ".join(f"{n} {100 * head[n]:+.2f}%" for n in SPEEDS)


def scores(data, period=biology.PERIOD):
    """Preference of every detector type for its known direction over the opposite one."""
    data = data[data.period == period].copy()
    known = data.type.str[-1].map(biology.PREFERS)
    a = data.to_numpy()[np.arange(len(data)), data.columns.get_indexer(known)].astype(float)
    b = data.to_numpy()[np.arange(len(data)), data.columns.get_indexer(known.map(biology.OPPOSITE))].astype(float)
    return data[["family", "seed", "speeds", "rho", "type"]].assign(selectivity=(a - b) / (a + b))


def report():
    data = pd.read_csv(wp2.OUT / RESULTS)
    for period in biology.PERIODS:
        s = scores(data, period)
        mean = s.groupby(["rho", "speeds", "family", "seed"]).selectivity.mean()
        table = 100 * mean.groupby(["rho", "speeds", "family"]).mean().unstack()
        print(f"\nmean preference for the known direction in %, stripes with a period of {period} steps")
        print(table.reindex(pd.MultiIndex.from_product([RHOS, SPEEDS])).round(2).to_string())
        if period == biology.PERIOD:
            for rho in RHOS:
                for name in SPEEDS:
                    block = mean[rho, name]
                    nulls = block.drop("real")
                    real = block["real"].iloc[0]
                    right = (s[(s.rho == rho) & (s.speeds == name) & (s.family == "real")].selectivity > 0).sum()
                    print(f"rho {rho:g}, {name}: real {100 * real:+.2f}%, {right}/8 types right; nulls "
                          f"{100 * nulls.min():+.2f} to {100 * nulls.max():+.2f}%, rank p {biology.rank_p(real, nulls):.3f}")
            real = s[s.family == "real"].pivot_table(index="type", columns=["rho", "speeds"], values="selectivity")
            print("\nreal wiring, every type (%)\n", (100 * real).round(1).to_string())


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command == "run":
        nulls, workers = (int(a) for a in (sys.argv[2:4] + ["5", "4"][len(sys.argv[2:4]):]))
        wp2.FAMILIES = FAMILIES
        run_all(evaluate, (RESULTS,), nulls, workers)
    else:
        report()
