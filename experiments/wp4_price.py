"""The price of shortcuts: what happens to the abilities that need no training?

    .venv/bin/python experiments/wp4_price.py run [samples] [workers]
    .venv/bin/python experiments/wp4_price.py report

wp2_shortcuts.py rewires a small share of the real links at random: 3% are
enough to repair the trained steering. Why, then, does the brain have so few
shortcuts? Here the same rewired networks (same shares, same seeds) take the
tests of the untrained wiring: mirror symmetry of left and right, DNa02 follows
the bar, the escape line of DNp01 that depends on LPLC2 and LC4 (wp4_innate.py),
the map that tells front from rear, and the motion detectors with the measured
speeds of their input cells (wp4_biology.py, wp4_speeds.py). If a random link
helps a readout but blurs the plan, shortcuts have a price, and the best share
of them depends on what a brain needs at birth.

Predictions: notes/wp3_wp4_plan.md, items 49-51. Output: results/wp4_price.csv,
one row per network; the report sets it against results/wp2_shortcuts.csv.
`run` is resumable, BRAIN=male takes the male brain.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import wp2  # noqa: E402  (also puts src/ on the path)
import wp4_innate as innate  # noqa: E402
from reservoir import normalise  # noqa: E402
from wp2_mechanism import hop_distance  # noqa: E402
from wp2_shortcuts import RESULTS as STEERING, SHARES, build  # noqa: E402
from wp4_ladder import gradient, motion  # noqa: E402
from wp4_settings import untrained  # noqa: E402
from wp4_speeds import SPEEDS, alphas  # noqa: E402

RESULTS, SUMMARY = "wp4_price.csv", "wp4_price_summary.csv"
MEASURED = "slow x3"  # Mi4, Mi9 and Tm9 three times slower, as in wp4_speeds.py
ABILITIES = {  # column -> what it says
    "mirror": "left and right mirror each other",
    "DNa02": "steering neuron follows the bar",
    "escape_line": "escape needs its two detectors",
    "lc4_gradient": "map: front against rear",
    "motion_measured": "motion detectors prefer their direction",
}


def evaluate(job):
    name, seed = job  # "share 0.03"; run_all adds the job "real"
    share = 0.0 if name == "real" else float(name.split()[1])
    net, eye, outputs = wp2.setup()
    this = build(share, seed)
    w = normalise(this.matrix())
    setting = pd.Series({"rho": innate.RHO, "alpha": wp2.ALPHA, "gain": wp2.GAIN})
    hops = hop_distance(this.matrix(signed=False), eye.index)[outputs]
    row = {"family": name, "seed": seed, "share": share, "steps_to_outputs": hops[hops > 0].mean()}
    row |= untrained(w, net, eye, outputs, innate.partners(net), setting)
    row |= {"escape_line": 1 - row["escape_left_over"], "lc4_gradient": gradient(this), "motion": motion(w, net, eye)}
    usual, wp2.ALPHA = wp2.ALPHA, alphas(net.nodes.cell_type.fillna("").to_numpy(), *SPEEDS[MEASURED])
    row["motion_measured"] = motion(w, net, eye)
    wp2.ALPHA = usual
    return ([row],), ", ".join(f"{c} {row[c]:.3f}" for c in ABILITIES)


def report():
    """Share of every ability that is left, next to the share of the steering gap that is closed."""
    data = pd.read_csv(wp2.OUT / RESULTS)
    steering = pd.read_csv(wp2.OUT / STEERING).groupby("share")[["error_absolute", "error_relative"]].mean()
    mean = data.groupby("share")[["steps_to_outputs", *ABILITIES]].mean()
    left = mean[list(ABILITIES)] / mean.loc[0.0, list(ABILITIES)]
    for column in steering:
        e = steering[column]
        left[f"repaired_{column.split('_')[1]}"] = (e[0.0] - e) / (e[0.0] - e[1.0])
    table = mean.join(left, rsuffix="_left")
    table["networks"] = data.groupby("share").size()
    table.to_csv(wp2.OUT / SUMMARY, float_format="%.5g")
    print("mean of every measure\n", mean.round(3).to_string())
    print("\nshare that is left (real = 1), and share of the steering gap that is closed\n", left.round(2).to_string())


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command == "run":
        samples, workers = (int(a) for a in (sys.argv[2:4] + ["5", "8"][len(sys.argv[2:4]):]))
        wp2.FAMILIES = tuple(f"share {s:g}" for s in (*SHARES, 1.0))
        innate.run_all(evaluate, (RESULTS,), samples, workers)
    else:
        report()
