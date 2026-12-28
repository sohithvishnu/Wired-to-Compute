"""WP1 again on the male brain: does the structure hold in a second animal?

    .venv/bin/python experiments/wp1_male.py run [nulls_per_family] [workers]
    .venv/bin/python experiments/wp1_male.py report

The same statistics (src/metrics.py) and null families as experiments/wp1.py,
on the whole male brain instead of FlyWire's female one. `report` puts the two
brains side by side: the real value over the mean of the null family, which is
the effect size WP1 reports.

Outputs: results/male/structure_nulls.csv and results/male/structure_compared.csv.
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

from wp2 import save_table  # noqa: E402  (also puts src/ on the path)

import metrics  # noqa: E402
from male import male_network  # noqa: E402
from nullmodels import sample, simple  # noqa: E402

OUT = ROOT / "results" / "male"
KINDS = {"real": ("topology", "signed"), "N1": ("topology", "signed"), "N3": ("topology", "signed"),
         "N2": ("signed",), "N4": ("signed",)}
SHOWN = {"reciprocity": "two-way links", "avg_clustering": "clustering", "transitivity": "transitivity",
         "rich_club_50": "rich club, degree > 50", "rich_club_100": "rich club, degree > 100",
         "rich_club_200": "rich club, degree > 200", "rich_club_400": "rich club, degree > 400",
         "mutual_ee": "two-way, both excitatory", "mutual_ii": "two-way, both inhibitory",
         "mutual_ei": "two-way, one of each", "ff_ei": "feed-forward inhibition", "balance": "balanced triangles"}


@lru_cache(maxsize=1)
def real(threshold):
    return simple(male_network(threshold))


def one(job):
    threshold, family, seed = job
    net = real(threshold)
    size = {"neurons": net.n, "links": len(net.edges)}
    if family != "real":
        net = sample(net, family, seed)
    row = {"threshold": threshold, "family": family, "seed": seed} | size
    for kind in KINDS[family]:
        row |= getattr(metrics, kind)(net)
    return row


def run(nulls=5, workers=5):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "structure_nulls.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(r["threshold"], r["family"], r["seed"]) for r in rows}
    jobs = [(t, "real", 0) for t in (5, 10)] + [(5, f, s) for s in range(nulls) for f in ("N1", "N2", "N3", "N4")]
    jobs += [(10, "N1", s) for s in range(3)]
    jobs = [j for j in jobs if j not in done]
    start = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(one, j): j for j in jobs}
        for k, future in enumerate(as_completed(futures), 1):
            rows.append(future.result())
            save_table(rows, path)
            print(f"{k}/{len(jobs)} {futures[future]} ({(time.perf_counter() - start) / 60:.1f} min)", flush=True)


def ratios(data):
    """Real value over the null mean, per null family and statistic."""
    truth = data[data.family == "real"].iloc[0]
    nulls = data[data.family != "real"].groupby("family")[[c for c in SHOWN if c in data]].mean()
    return (truth[nulls.columns].astype(float) / nulls).T


def report():
    male = pd.read_csv(OUT / "structure_nulls.csv")
    female = pd.read_csv(ROOT / "results" / "structure_nulls.csv")
    female = female[(female.threshold == 5) & (female.glutamate == -1) & (female.family != "N0")]
    table = pd.concat({"female": ratios(female), "male": ratios(male[male.threshold == 5]),
                       "male, 10 synapses": ratios(male[male.threshold == 10])}, axis=1)
    table.insert(0, ("real", "male"), male[(male.family == "real") & (male.threshold == 5)].iloc[0][list(SHOWN)])
    table.insert(0, ("real", "female"), female[female.family == "real"].iloc[0][list(SHOWN)])
    table.index = [SHOWN[s] for s in table.index]
    table.to_csv(OUT / "structure_compared.csv")
    print("real value, and real / null for each null family")
    print(table.astype(float).round(3).to_string())


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command == "run":
        run(*(int(a) for a in sys.argv[2:4]))
    else:
        report()
