"""How little brain is enough to steer? The counterpart of the lesions.

    .venv/bin/python experiments/wp3_minimal.py run [random_draws] [workers]
    .venv/bin/python experiments/wp3_minimal.py report

wp3_damage.py silences a few neurons and asks which ones are necessary. Here
nearly all inner neurons are silenced, and the question is which few are
sufficient. The eye's L1-L3 neurons and the descending neurons always stay. Of
the ~119,000 neurons in between, 0.1% to 30% are kept, picked by

* flow    how much they lie on the way from the eye to the outputs (a network
          measure, no simulation needed);
* effect  how much the turn command changes without them (wp3_damage.py);
* degree  their number of links;
* random  at random.

Every small brain is scored on the WP2 bar task twice: with the readout of the
whole brain ("same readout"), and after choosing the recurrent strength and
training the readout again, exactly as every other network in WP2 ("trained
again"; relative readout noise, so the whole brain scores 22.7 degrees).
Predictions: notes/wp3_wp4_plan.md, items 43 and 44.

Output: results/wp3_minimal.csv, one row per small brain. `run` is resumable.
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import wp2  # noqa: E402  (also puts src/ on the path)
import wp3_damage as damage  # noqa: E402
from damage import lesioned  # noqa: E402
from wp2_mechanism import hop_distance  # noqa: E402
from wp2_shortcuts import steering  # noqa: E402

RESULTS = "wp3_minimal.csv"
SHARES = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3)
RANKED = ("flow", "effect", "degree")


def plan(draws):
    """(picked by, draw, share, neurons that stay)."""
    table = pd.read_csv(wp2.OUT / "wp3_neurons.csv.gz")
    inner = np.flatnonzero(table.role == "inner")
    rng = np.random.default_rng(43)
    shuffled = rng.permutation(inner)  # ties are broken at random
    orders = [(m, 0, shuffled[np.argsort(-table[m].to_numpy()[shuffled], kind="stable")]) for m in RANKED]
    orders += [("random", d, rng.permutation(inner)) for d in range(draws)]
    return inner, [(name, d, s, order[:round(s * len(inner))]) for s in SHARES for name, d, order in orders]


def score(job):
    name, draw, share, silenced, kept = job
    _, w, noise, readout = damage.prepare("real", 0)
    _, eye, outputs = wp2.setup()
    small = lesioned(w, silenced)
    small.eliminate_zeros()  # same brain, but silenced links cost no time
    hops = hop_distance(small, eye.index)[outputs]
    row = {"picked_by": name, "draw": draw, "share": share, "neurons": kept,
           "outputs_reached": (hops > 0).mean(), "steps_to_outputs": hops[hops > 0].mean() if (hops > 0).any() else np.nan,
           "same_readout": damage.steer(small, noise, readout).mean()}
    again = steering(small, True)
    return row | {"trained_again": again["error_relative"], "rho": again["rho_relative"]}


def run(draws=3, workers=8):
    path = wp2.OUT / RESULTS
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(r["picked_by"], r["draw"], r["share"]) for r in rows}
    inner, todo = plan(draws)
    todo = [(n, d, s, np.setdiff1d(inner, kept), len(kept)) for n, d, s, kept in todo if (n, d, s) not in done]
    print(f"{len(todo)} small brains to run, {len(done)} already done", flush=True)
    start = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        for k, future in enumerate(as_completed([pool.submit(score, j) for j in todo]), 1):
            rows.append(future.result())
            wp2.save_table(sorted(rows, key=lambda r: (r["picked_by"], r["draw"], r["share"])), path)
            r = rows[-1]
            print(f"{k}/{len(todo)} ({(time.perf_counter() - start) / 60:.1f} min) {r['picked_by']} {r['draw']}, "
                  f"{100 * r['share']:g}% = {r['neurons']} neurons: same readout {r['same_readout']:.1f}, "
                  f"trained again {r['trained_again']:.1f} degrees", flush=True)


def report():
    data = pd.read_csv(wp2.OUT / RESULTS)
    for column in ("same_readout", "trained_again", "outputs_reached"):
        print(f"\n{column}\n", data.pivot_table(index="picked_by", columns="share", values=column).round(2).to_string())


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command == "run":
        run(*(int(a) for a in sys.argv[2:4]))
    else:
        report()
