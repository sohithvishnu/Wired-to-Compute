"""Nature or nurture: how much training does each wiring need before it can steer?

    .venv/bin/python experiments/wp4_learning.py run [nulls_per_family] [workers]
    .venv/bin/python experiments/wp4_learning.py report

WP2 trained the readout on about 1,700 examples and random wiring won. The
untrained test (wp4_innate.py) used none and the real wiring won. This script
fills the space in between (notes/wp3_wp4_plan.md, item 20).

One example is a snapshot of the descending neurons together with the turn an
ideal pilot would make at that moment. A readout learns from 3 to 1,000
examples, or from the whole pool, in two ways:

* from scratch: the readout starts at zero and knows nothing;
* on top of instinct: it starts from the untrained rule "turn towards the side
  whose DNa02 neuron is more active" and only learns corrections to it.

Examples with a teacher are scarce, plain looking around is not: the mean and
spread that scale each neuron's activity come from the whole pool, without
using its answers. The readout has no constant term (nothing to see, no turn).
Recurrent strength and penalty are chosen for every network and every number
of examples by the error on separate examples; the score is the mean |angle|
of the bar in closed loop on the first 16 test episodes of WP2. Readout noise
is 10% of each neuron's own spread, as in wp2_relative.py.

Output: results/wp4_learning.csv, one row per network, way of learning,
number of examples and draw of the examples.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import wp2  # noqa: E402  (also puts src/ on the path)
import wp4_innate as innate  # noqa: E402
from tasks import bar  # noqa: E402
from tasks.common import Brain, tile  # noqa: E402

RESULTS = "wp4_learning.csv"
SIZES = (3, 10, 30, 100, 300, 1000)
DRAWS = 4                          # different random sets of examples per size
RHOS = (0.25, 0.5, 1.0, 2.0)
PENALTIES = (10.0, 100.0, 1e3, 1e4)
POOL, VALID = (40, 150, 2), (16, 150, 5)  # episodes, steps, seed of the bar's wandering
TEST_EPISODES = 16
WAYS = ("from scratch", "on instinct")
STRENGTH = 0.3                     # of the instinct, if wp4_steering.csv has no better value


class States:
    """Pool and validation examples of one network at one recurrent strength."""

    def __init__(self, w, rho, dark, eye, outputs, pair, strength):
        self.rho = rho
        clean = {}
        for name, (episodes, steps, world) in (("pool", POOL), ("valid", VALID)):
            brain = Brain(w, dark, outputs, episodes, np.random.default_rng(0), rho, wp2.ALPHA, wp2.GAIN, 0.0)
            clean[name] = bar.collect(brain, eye, episodes, steps, np.random.default_rng(world))
        x = clean["pool"][0]
        self.mean = x.mean(axis=0)
        spread = x.std(axis=0, dtype=np.float64)
        self.spread = np.maximum(spread, max(spread.max() * 1e-6, 1e-12)).astype(np.float32)
        self.noise = innate.REL_NOISE * self.spread
        # the instinct, scaled by the neurons' answers to standing bars
        left, right = innate.tuning(w, rho, eye, np.array(outputs[pair]))
        difference = right - left
        self.instinct = np.zeros(len(outputs), np.float32)
        size = np.sqrt((difference**2).mean())
        if size > 0:
            self.instinct[pair[1]], self.instinct[pair[0]] = strength / size, -strength / size
        rng = np.random.default_rng(7)
        for name, (x, y) in clean.items():
            seen = x + self.noise * rng.standard_normal(x.shape, np.float32)
            setattr(self, name, ((seen - self.mean) / self.spread, y, seen @ self.instinct))


def learn(z, y, penalties):
    """Ridge weights without a constant term, one column per penalty."""
    gram = (z @ z.T).astype(np.float64)
    values, vectors = np.linalg.eigh(gram)
    turned = vectors.T @ y
    dual = np.stack([vectors @ (turned / (np.clip(values, 0, None) + p)) for p in penalties], axis=1)
    return z.T @ dual.astype(np.float32)


def evaluate(job):
    family, seed = job
    net, eye, outputs = wp2.setup()
    w = wp2.weights(family, seed)
    pairs = innate.partners(net)
    pair = np.searchsorted(outputs, pairs.loc["DNa02"].to_numpy())  # left, right
    dark = SimpleNamespace(B=-eye.B)
    strength = STRENGTH
    steering = wp2.OUT / innate.STEER
    if steering.exists():
        s = pd.read_csv(steering).set_index(["family", "seed"])
        strength = s["DNa02, chosen towards"].get((family, seed), STRENGTH)
    states = [States(w, rho, dark, eye, outputs, pair, strength) for rho in RHOS]

    rng = np.random.default_rng(seed + 100)
    total = len(states[0].pool[1])
    draws = [(n, d, rng.choice(total, n, replace=False)) for n in SIZES for d in range(DRAWS)]
    draws.append((total, 0, np.arange(total)))
    plan = []  # everything to be scored in closed loop
    for way in WAYS:
        on_instinct = way == "on instinct"
        if on_instinct:  # no examples at all: the bare instinct, at the best rho for it
            error = [((np.clip(s.valid[2], -1, 1) - s.valid[1]) ** 2).mean() for s in states]
            plan.append((way, 0, 0, int(np.argmin(error)), np.nan, np.zeros(len(outputs), np.float32)))
        for n in sorted({d[0] for d in draws}):
            own = [d for d in draws if d[0] == n]
            weights, errors = {}, np.zeros((len(states), len(PENALTIES)))
            for k, s in enumerate(states):
                z, y, base = s.pool
                zv, yv, bv = s.valid
                for _, d, rows in own:
                    weights[k, d] = learn(z[rows], y[rows] - on_instinct * base[rows], PENALTIES)
                    guess = np.clip(zv @ weights[k, d] + on_instinct * bv[:, None], -1, 1)
                    errors[k] += ((guess - yv[:, None]) ** 2).mean(axis=0) / len(own)
            k, p = np.unravel_index(errors.argmin(), errors.shape)
            plan += [(way, n, d, int(k), PENALTIES[p], weights[k, d][:, p]) for _, d, _ in own]

    task = wp2.TASKS["bar"]
    spec = {name: v[..., :TEST_EPISODES] for name, v in task.episodes("test").items()}
    rows = []
    for k, s in enumerate(states):
        chosen = [p for p in plan if p[3] == k]
        if not chosen:
            continue
        # each readout as weights on raw activity, with the instinct added where it is used
        raw = np.stack([p[5] / s.spread + (s.instinct if p[0] == "on instinct" else 0) for p in chosen])
        offset = np.array([-(p[5] / s.spread) @ s.mean for p in chosen])
        brain = Brain(w, dark, outputs, TEST_EPISODES * len(chosen), np.random.default_rng(wp2.SEEDS["test_brain"]),
                      s.rho, wp2.ALPHA, wp2.GAIN, s.noise[:, None])

        def policy(seen, angle):
            each = seen.reshape(len(chosen), TEST_EPISODES, -1)
            return (np.einsum("kef,kf->ke", each, raw) + offset[:, None]).ravel()

        error = bar.run(brain, eye, tile(spec, len(chosen)), policy)["error"].reshape(len(chosen), -1)
        rows += [{"family": family, "seed": seed, "way": way, "examples": n, "draw": d, "rho": s.rho,
                  "penalty": penalty, "error": e.mean()} for (way, n, d, _, penalty, _), e in zip(chosen, error)]
    table = pd.DataFrame(rows)
    mean = table.groupby(["way", "examples"]).error.mean()
    note = "; ".join(f"{way}: " + " ".join(f"{e:.0f}" for e in mean[way]) for way in WAYS)
    return (rows,), note


def report():
    data = pd.read_csv(wp2.OUT / RESULTS)
    by_network = data.groupby(["way", "examples", "family", "seed"]).error.mean().reset_index()
    for way in WAYS:
        table = by_network[by_network.way == way].pivot_table(index="family", columns="examples", values="error")
        print(f"mean |angle| in degrees, {way}\n{table.round(1).to_string()}\n")
    rows = []
    for (way, n), block in by_network.groupby(["way", "examples"]):
        real = block[block.family == "real"].error.iloc[0]
        nulls = block[block.family != "real"]
        rows.append({"way": way, "examples": n, "real": real, "all nulls": nulls.error.mean(),
                     "nulls better": int((nulls.error < real).sum()), "of": len(nulls)}
                    | {f"p {f}": wp2.crawford_howell(real, g.error)[2] for f, g in nulls.groupby("family")})
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command == "run":
        nulls, workers = (int(a) for a in (sys.argv[2:4] + ["6", "8"][len(sys.argv[2:4]):]))
        innate.run_all(evaluate, (RESULTS,), nulls, workers)
    else:
        report()
