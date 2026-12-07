"""WP2, task T1: bar fixation, real wiring against the null-model ladder.

    .venv/bin/python experiments/wp2.py [seeds_per_family] [workers]

For each network: for every rho, train the readout, pick the ridge penalty and
rho by closed-loop error on validation episodes, then score once on test
episodes that are the same for all networks.
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys                                              # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from functools import lru_cache                         # noqa: E402
from pathlib import Path                                # noqa: E402

import numpy as np                                      # noqa: E402
import pandas as pd                                     # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from eye import Eye                                     # noqa: E402
from networks import neuron_network, visual_to_motor    # noqa: E402
from nullmodels import sample, simple                   # noqa: E402
from reservoir import Readout, normalise                # noqa: E402
from tasks import bar                                   # noqa: E402

OUT = ROOT / "results"
RHOS = (0.5, 1, 2, 3, 4, 6, 8)
PENALTIES = (1.0, 10.0, 100.0, 1000.0)
ALPHA, GAIN, NOISE = 0.3, 5.0, 1e-3
TRAIN, VALID, TEST = (40, 150), (16, 200), (40, 300)  # episodes, steps


@lru_cache(maxsize=1)
def setup():
    net = simple(visual_to_motor(neuron_network()))
    outputs = np.flatnonzero(net.nodes.super_class == "descending")
    return net, Eye(net), outputs  # the same eye and outputs for every network


def episodes(split):
    n, steps = split
    rng = np.random.default_rng({VALID: 101, TEST: 202}[split])
    return rng.uniform(-120, 120, n), bar.drift(steps, n, rng)


def fit_and_validate(w, features, rho, from_input=False):
    net, eye, _ = setup()
    brain = lambda k, seed: bar.Brain(
        w, eye, features, k, np.random.default_rng(seed), rho, ALPHA, GAIN, NOISE, from_input)
    x, y = bar.collect(brain(TRAIN[0], 1), eye, *TRAIN, np.random.default_rng(2))
    readouts = [Readout().fit(x, y, p) for p in PENALTIES]

    # all penalties run side by side
    start, velocity = episodes(VALID)
    n, k = len(start), len(PENALTIES)

    def policy(seen, angle):
        return np.concatenate([r.predict(seen[i * n:(i + 1) * n]) for i, r in enumerate(readouts)])

    error = bar.closed_loop(brain(n * k, 3), eye, np.tile(start, k),
                            np.tile(velocity, (1, k)), policy).reshape(k, n).mean(axis=1)
    best = int(error.argmin())
    return error[best], PENALTIES[best], readouts[best], brain


def evaluate(job):
    family, seed, source = job
    net, eye, outputs = setup()
    if source == "eye_only":
        w, features, rhos = None, eye.index, (0,)
    else:
        w = normalise((net if family == "real" else sample(net, family, seed)).matrix())
        features, rhos = outputs, RHOS

    tried = []
    for rho in rhos:
        tried.append((*fit_and_validate(w, features, rho, source == "eye_only"), rho))
    error, penalty, readout, brain, rho = min(tried, key=lambda t: t[0])

    start, velocity = episodes(TEST)
    test = bar.closed_loop(brain(len(start), 4), eye, start, velocity,
                           lambda seen, angle: readout.predict(seen))
    row = {"family": family, "seed": seed, "readout": source, "rho": rho,
           "penalty": penalty, "valid_error": error, "test_error": test.mean()}
    row.update({f"valid_rho_{t[4]}": t[0] for t in tried})
    row.update({f"ep{i}": v for i, v in enumerate(test)})
    return row


def reference():
    _, eye, _ = setup()
    start, velocity = episodes(TEST)
    return {name: bar.closed_loop(None, eye, start, velocity, policy).mean()
            for name, policy in (("no_control", lambda s, a: np.zeros(len(a))),
                                 ("ideal", lambda s, a: bar.ideal(a)))}


def main(seeds=20, workers=6):
    print("reference (mean error, degrees):", reference(), flush=True)
    jobs = [("real", 0, "descending"), ("real", 0, "eye_only")]
    jobs += [(f, s, "descending") for s in range(seeds)
             for f in ("N0", "N1", "N2", "N3", "N4")]
    path = OUT / "bar_task.csv"
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(evaluate, j): j for j in jobs}
        for future in as_completed(futures):
            try:
                rows.append(future.result())
            except Exception as error:  # report it and keep the other runs
                print("FAILED", futures[future], repr(error), flush=True)
                continue
            pd.DataFrame(rows).to_csv(path, index=False)
            r = rows[-1]
            print(f"{len(rows)}/{len(jobs)} {r['family']} {r['seed']} {r['readout']}: "
                  f"rho={r['rho']} test={r['test_error']:.1f}", flush=True)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
