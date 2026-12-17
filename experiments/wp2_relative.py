"""B2: the WP2 grid again, with readout noise relative to each neuron's own signal.

    .venv/bin/python experiments/wp2_relative.py run [seeds_per_family] [workers]
    .venv/bin/python experiments/wp2_relative.py report

experiments/wp2.py adds absolute noise (1e-3) to what the readout sees. That
acts as a detection floor: output neurons with small signals are drowned even
when they carry the information (see experiments/wp2_mechanism.py). Here each
readout feature instead gets noise equal to REL_NOISE times its own spread,
measured on noise-free training episodes at the same rho. Everything else
(tasks, episodes, rho sweep, penalties, test episodes, the three readouts) is
experiments/wp2.py unchanged.

Outputs: results/wp2_tasks_relative.csv and results/wp2_summary_relative.csv.
`run` is resumable.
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

REL_NOISE = 0.1
TASKS_FILE, SUMMARY_FILE = "wp2_tasks_relative.csv", "wp2_summary_relative.csv"


def column_std(x, chunk=8192):
    """Standard deviation of every column, a block of columns at a time.

    `x.std(axis=0)` would build a temporary as large as `x` (1.5 GB for an
    all-neuron Pong readout); one block needs a few hundred MB at most.
    """
    return np.concatenate([x[:, c:c + chunk].std(axis=0, dtype=np.float64)
                           for c in range(0, x.shape[1], chunk)])


def relative_noise(task, w, features, rho, from_input=False):
    """Noise per readout feature: REL_NOISE x its spread on clean training episodes."""
    _, eye, _ = wp2.setup()
    wp2.NOISE = 0.0
    brain = wp2.make_brain(w, features, rho, from_input, task.train[0], wp2.SEEDS["train_brain"])
    x, _ = task.collect(brain, eye)
    spread = column_std(x)
    del x
    floor = max(spread.max() * 1e-6, 1e-12)  # silent features: tiny noise, no signal
    return (REL_NOISE * np.maximum(spread, floor)).astype(np.float32)[:, None]


def evaluate(job):
    """experiments/wp2.py `evaluate`, with relative noise for every readout."""
    family, seed = job
    _, eye, outputs = wp2.setup()
    rows = []
    if family == "eye_only":
        for task in wp2.TASKS.values():
            wp2.NOISE = relative_noise(task, None, eye.index, 0, from_input=True)
            error, penalty, readout, brain = wp2.fit_and_validate(
                task, None, eye.index, 0, from_input=True)
            rows.append(wp2.row(task, family, seed, "eye", 0, penalty, error,
                                wp2.test(task, readout, brain)))
        return rows

    w = wp2.weights(family, seed)
    for task in wp2.TASKS.values():
        tried, noise = {}, {}
        for rho in wp2.RHOS:
            noise[rho] = wp2.NOISE = relative_noise(task, w, outputs, rho)
            tried[rho] = wp2.fit_and_validate(task, w, outputs, rho)
        rho = min(tried, key=lambda r: tried[r][0])
        error, penalty, readout, brain = tried[rho]
        wp2.NOISE = noise[rho]
        sweep = {f"valid_rho_{r}": t[0] for r, t in tried.items()}
        rows.append(wp2.row(task, family, seed, "descending", rho, penalty, error,
                            wp2.test(task, readout, brain), sweep))
        del tried, noise
        wp2.NOISE = relative_noise(task, w, None, rho)
        error, penalty, readout, brain = wp2.fit_and_validate(task, w, None, rho, wp2.PENALTIES_ALL)
        rows.append(wp2.row(task, family, seed, "all", rho, penalty, error,
                            wp2.test(task, readout, brain)))
    return rows


def run(seeds=20, workers=4):
    wp2.setup()
    path = ROOT / "results" / TASKS_FILE
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["family", "seed"])
    done = set(zip(old.family, old.seed))
    jobs = [("real", 0), ("eye_only", 0)] + [(f, s) for s in range(seeds) for f in wp2.FAMILIES]
    jobs = [j for j in jobs if j not in done]
    print(f"{len(jobs)} networks to run, {len(done)} already done", flush=True)
    rows, start = old.to_dict("records"), time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(evaluate, j): j for j in jobs}
        for k, future in enumerate(as_completed(futures), 1):
            try:
                new = future.result()
            except Exception as error:  # report it and keep the other runs
                print("FAILED", futures[future], repr(error), flush=True)
                continue
            rows += new
            pd.DataFrame(rows).to_csv(path, index=False)
            hours = (time.perf_counter() - start) / 3600
            print(f"{k}/{len(jobs)} {futures[future]} ({hours:.1f} h): " + "; ".join(
                f"{r['task']}/{r['readout']} rho={r['rho']} score={r['test_score']:.3g}"
                for r in new), flush=True)


def report():
    wp2.report(TASKS_FILE, SUMMARY_FILE)


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command == "run":
        run(*(int(a) for a in sys.argv[2:4]))
    else:
        report()
