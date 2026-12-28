"""The price of shortcuts: do they cost memory?

    .venv/bin/python experiments/wp2_tradeoff.py run [samples] [workers]
    .venv/bin/python experiments/wp2_tradeoff.py report

wp2_shortcuts.py showed that rewiring a few per cent of the real links repairs
its steering. wp2_memory.py showed that the real wiring holds more memory than
any random one. Here the memory of the partly rewired networks is measured,
with the same flicker, readouts and scoring as in wp2_memory.py (absolute
noise). If long routes are what holds the memory, the shortcuts that repair
steering must cost memory. Two null models are added: N5 (same link lengths)
and N6 (same cell types and sides, so the same long routes).

Output: results/wp2_tradeoff.csv, one row per network and readout. The ends of
the scale (the real network and N2) are in results/wp2_memory.csv. A memory
worker needs about 2.2 GB, so keep to 5 workers or fewer.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import wp2  # noqa: E402  (also puts src/ on the path)
import wp2_memory as memory  # noqa: E402
import wp4_innate as innate  # noqa: E402
from reservoir import normalise  # noqa: E402
from wp2_shortcuts import build  # noqa: E402

RESULTS = "wp2_tradeoff.csv"
SHARES = (0.003, 0.01, 0.03, 0.1)
RHOS = (1, 2, 3, 4, 6, 8, 12, 16)  # the real network peaks at 12, N2 at 1-2


def evaluate(job):
    share, seed = job
    if share != "real" and not share.startswith("N"):
        rewired = normalise(build(float(share), seed).matrix())
        wp2.weights = lambda family, number: rewired  # what wp2_memory.evaluate asks for
    rows = memory.evaluate((share, seed, False), RHOS)
    note = "; ".join(f"{r['readout']} rho {r['rho']} memory {r['test_capacity']:.2f}" for r in rows)
    return (rows,), note


def report():
    data = pd.read_csv(wp2.OUT / RESULTS)
    ends = pd.read_csv(wp2.OUT / "wp2_memory.csv")
    ends = ends[ends.family.isin(["real", "N2"])]
    table = pd.concat([data, ends]).groupby(["readout", "family"]).test_capacity.agg(["mean", "min", "max", "size"])
    print(table.round(2).to_string())


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command == "run":
        nulls, workers = (int(a) for a in (sys.argv[2:4] + ["2", "5"][len(sys.argv[2:4]):]))
        wp2.FAMILIES = tuple(str(s) for s in SHARES) + ("N5", "N6")
        innate.run_all(evaluate, (RESULTS,), nulls, workers)
    else:
        report()
