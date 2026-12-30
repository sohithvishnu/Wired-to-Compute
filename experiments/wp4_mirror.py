"""Is mirror symmetry more than a common up and down of all outputs?

    .venv/bin/python experiments/wp4_mirror.py run [nulls_per_family] [workers]
    .venv/bin/python experiments/wp4_mirror.py report

wp4_innate.py found that the left and the right neuron of a descending type
answer a standing bar as mirror images of each other. But if all outputs rise
and fall together, every left neuron looks like the mirror image of every right
one, and the symmetry says nothing about the wiring of a type. So the true
partner is compared with all wrong ones:

own      similarity (r) of a right neuron and the mirror image of its left partner
wrong    the same with the left neurons of all other types
rank     share of the wrong partners that are less alike than the true one
found    share of neurons whose true partner is the most alike of all

Every number is a median or mean over about 400 types. Nothing is trained.
Predictions: notes/wp3_wp4_plan.md, items 61 and 62. GLUTAMATE=1 counts
glutamate as excitatory, BRAIN=male takes the male brain.

Output: results/wp4_mirror.csv, one row per network. `run` is resumable.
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
import wp4_innate as innate  # noqa: E402

RESULTS = "wp4_mirror.csv"
FAMILIES = tuple(os.environ.get("FAMILIES", "N1,N2,N3").split(","))
SCORES = ("own", "wrong", "own_minus_wrong", "rank", "found")


def likeness(right, left):
    """r of every right neuron (rows) with the mirror image of every left neuron (columns); nan if flat."""
    def unit(a):
        a = a - a.mean(axis=1, keepdims=True)
        size = np.sqrt((a**2).sum(axis=1, keepdims=True))
        return np.divide(a, size, out=np.full_like(a, np.nan), where=size > 0)

    return unit(right.astype(float)) @ unit(left[:, ::-1].astype(float)).T


def scores(r):
    """True against wrong partners in a square table of similarities."""
    known = ~np.isnan(r).all(axis=1) & ~np.isnan(r).all(axis=0)
    r = r[np.ix_(known, known)]
    own, others = np.diag(r), r[~np.eye(len(r), dtype=bool)].reshape(len(r), len(r) - 1)
    return {"own": np.median(own), "wrong": np.median(others), "own_minus_wrong": np.median(own) - np.median(others),
            "rank": (others < own[:, None]).mean(), "found": (others < own[:, None]).all(axis=1).mean(), "types": len(r)}


def evaluate(job):
    family, seed = job
    net, eye, _ = wp2.setup()
    pairs = innate.partners(net)
    curves = innate.tuning(wp2.weights(family, seed), innate.RHO, eye, np.concatenate([pairs.left, pairs.right]))
    row = {"family": family, "seed": seed} | scores(likeness(curves[len(pairs):], curves[:len(pairs)]))
    return ([row],), ", ".join(f"{c} {row[c]:.2f}" for c in SCORES)


def report():
    data = pd.read_csv(wp2.OUT / RESULTS)
    print(data.groupby("family")[list(SCORES)].mean().T.round(3).to_string())
    real = data[data.family == "real"].iloc[0]
    for family, group in data[data.family != "real"].groupby("family"):
        p = {c: wp2.crawford_howell(real[c], group[c])[2] for c in SCORES}
        print(f"real against {family} ({len(group)} copies): " + ", ".join(f"{c} p {v:.2g}" for c, v in p.items()))


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command == "run":
        nulls, workers = (int(a) for a in (sys.argv[2:4] + ["5", "6"][len(sys.argv[2:4]):]))
        wp2.FAMILIES = FAMILIES
        innate.run_all(evaluate, (RESULTS,), nulls, workers)
    else:
        report()
