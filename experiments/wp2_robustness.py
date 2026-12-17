"""B1: does the real-versus-null gap on the bar task survive other settings?

    .venv/bin/python experiments/wp2_robustness.py run [seeds_per_family] [workers]
    .venv/bin/python experiments/wp2_robustness.py report

Same machinery as experiments/wp2.py (tasks, episodes, rho sweep, ridge
penalties, test episodes), with one setting changed at a time around the WP2
defaults (gain 5, alpha 0.3, readout noise 1e-3):

* input gain 1 or 20;
* leak alpha 0.1 or 0.6;
* readout noise 1e-5 (absolute), or *relative*: each output neuron gets noise
  equal to REL_NOISE times its own activity spread, measured on noise-free
  training episodes. Absolute noise acts as a detection floor, so a network
  whose output neurons carry small signals loses to one with large signals
  even when both carry the same information. Relative noise removes that
  advantage.

Only the readout from the descending neurons is trained (the WP2 main
readout). Networks: the real one and seeds 0.. of N1 and N3.
`run` is resumable; rows go to results/wp2_robustness.csv.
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

OUT = ROOT / "results" / "wp2_robustness.csv"
FAMILIES = ("N1", "N3")
REL_NOISE = 0.1
DEFAULT = {"gain": 5.0, "alpha": 0.3, "noise": 1e-3}
CONDITIONS = {
    "default": {},
    "gain_1": {"gain": 1.0},
    "gain_20": {"gain": 20.0},
    "alpha_0.1": {"alpha": 0.1},
    "alpha_0.6": {"alpha": 0.6},
    "noise_1e-5": {"noise": 1e-5},
    "noise_relative": {"noise": "relative"},
}


def relative_noise(task, w, outputs, rho):
    """Noise per output neuron: REL_NOISE x its spread on clean training episodes."""
    wp2.NOISE = 0.0
    brain = wp2.make_brain(w, outputs, rho, False, task.train[0], wp2.SEEDS["train_brain"])
    x, _ = task.collect(brain, wp2.setup()[1])
    spread = x.std(axis=0)
    floor = max(spread.max() * 1e-6, 1e-12)  # silent neurons: tiny noise, no signal
    return (REL_NOISE * np.maximum(spread, floor)).astype(np.float32)[:, None], spread


def evaluate(job):
    condition, family, seed = job
    settings = {**DEFAULT, **CONDITIONS[condition]}
    wp2.ALPHA, wp2.GAIN = settings["alpha"], settings["gain"]
    net, eye, outputs = wp2.setup()
    w = wp2.weights(family, seed)
    task = wp2.TASKS["bar"]

    tried, noise_for, spread_for = {}, {}, {}
    for rho in wp2.RHOS:
        if settings["noise"] == "relative":
            noise_for[rho], spread_for[rho] = relative_noise(task, w, outputs, rho)
        else:
            noise_for[rho] = settings["noise"]
        wp2.NOISE = noise_for[rho]
        tried[rho] = wp2.fit_and_validate(task, w, outputs, rho)
    rho = min(tried, key=lambda r: tried[r][0])
    error, penalty, readout, brain = tried[rho]
    wp2.NOISE = noise_for[rho]
    result = wp2.test(task, readout, brain)

    row = {"condition": condition, "family": family, "seed": seed,
           **{k: (v if not isinstance(v, str) else -1.0) for k, v in settings.items()},
           "relative_noise": settings["noise"] == "relative",
           "rho": rho, "penalty": penalty, "valid_error": error,
           "test_score": result["score"].mean()}
    row.update({f"valid_rho_{r}": t[0] for r, t in tried.items()})
    if spread_for:
        s = spread_for[rho]
        row.update({"output_spread_median": float(np.median(s)),
                    "output_spread_p95": float(np.percentile(s, 95))})
    row.update({f"ep{i}": v for i, v in enumerate(result["score"])})
    return row


def run(seeds=3, workers=6):
    wp2.setup()  # build the network cache once, before the workers start
    jobs = [(c, "real", 0) for c in CONDITIONS]
    jobs += [(c, f, s) for c in CONDITIONS for f in FAMILIES for s in range(seeds)]
    old = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["condition", "family", "seed"])
    done = set(zip(old.condition, old.family, old.seed))
    jobs = [j for j in jobs if j not in done]
    print(f"{len(jobs)} runs to do, {len(done)} already done", flush=True)
    rows, start = old.to_dict("records"), time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(evaluate, j): j for j in jobs}
        for k, future in enumerate(as_completed(futures), 1):
            try:
                rows.append(future.result())
            except Exception as error:  # report it and keep the other runs
                print("FAILED", futures[future], repr(error), flush=True)
                continue
            pd.DataFrame(rows).to_csv(OUT, index=False)
            r = rows[-1]
            print(f"{k}/{len(jobs)} {futures[future]} ({(time.perf_counter() - start) / 60:.0f} min): "
                  f"rho={r['rho']} score={r['test_score']:.1f} deg", flush=True)


def report():
    """Mean |angle| (lower is better) per condition: real, null means, and the gap."""
    data = pd.read_csv(OUT)
    out = []
    for condition in CONDITIONS:
        d = data[data.condition == condition]
        if d.empty:
            continue
        real = d[d.family == "real"].test_score
        line = {"condition": condition,
                "real": real.iloc[0] if len(real) else np.nan,
                "real_rho": d[d.family == "real"].rho.iloc[0] if len(real) else np.nan}
        for f in FAMILIES:
            s = d[d.family == f].test_score
            line[f"{f}_mean"], line[f"{f}_min"], line[f"{f}_max"] = s.mean(), s.min(), s.max()
            line[f"{f}_n"] = len(s)
            line[f"gap_vs_{f}"] = line["real"] - s.mean()
        out.append(line)
    table = pd.DataFrame(out)
    table.to_csv(ROOT / "results" / "wp2_robustness_summary.csv", index=False)
    print(table.round(2).to_string(index=False))


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command == "run":
        run(*(int(a) for a in sys.argv[2:4]))
    else:
        report()
