"""Is it a law of distance? The same steering task through six senses.

    .venv/bin/python experiments/wp2_senses.py run [nulls_per_family] [workers]
    .venv/bin/python experiments/wp2_senses.py report

In WP2 the real wiring steers worse than random wiring, because the news from
the eye has to pass 3.6 links and no link skips a stage. If distance is the
reason, it must hold for every sense: the more extra steps a sense has compared
with random wiring, the more its steering must lag behind.

The task is the bar task (same episodes, movements and scoring) with another
stimulus. A source moves around the fly at the angle a. All sensory neurons on
the right side get the input +sin(a), all on the left side -sin(a), so one
number per side is all the brain is told. A readout of the descending neurons
has to turn the fly towards the source. Nothing differs between the senses but
the neurons that receive the input:

sight               L1, L2 and L3 of both eyes, all of one eye alike
smell, taste        olfactory and gustatory receptor neurons
touch and hearing   mechanosensory neurons
warmth              thermo- and hygrosensory neurons
body                ascending neurons, which come up from the nerve cord

Noise is a tenth of every output's own spread, as in wp2_relative.py, so weak and
strong senses are treated alike. Recurrent strength and penalty are chosen on
validation episodes, as in wp2.py. Predictions: notes/wp3_wp4_plan.md, items 58
and 59. Outputs: results/wp2_senses.csv (one row per network and sense) and
results/wp2_senses_summary.csv. `run` is resumable; BRAIN=male takes the male.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse, stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import wp2  # noqa: E402  (also puts src/ on the path)
from reservoir import ridge_path  # noqa: E402
from tasks import bar  # noqa: E402
from tasks.common import Brain, tile  # noqa: E402
from wp2_mechanism import hop_distance  # noqa: E402
from wp2_relative import REL_NOISE  # noqa: E402
from wp4_innate import run_all  # noqa: E402

RESULTS, SUMMARY = "wp2_senses.csv", "wp2_senses_summary.csv"
FAMILIES = ("N2", "N3")
RHOS = (0.1, 0.25, 0.5, 1, 2)
GAIN = 1.0  # sin(a) is at most 1: the sensory neurons stay in their linear range
SENSES = {"sight": None, "smell": ("olfactory",), "taste": ("gustatory",), "touch and hearing": ("mechanosensory",),
          "warmth": ("thermosensory", "hygrosensory"), "body": ("AN",)}


def two_sides(organ, angle):
    """What the left and the right half of a sense feel of a source at `angle` (2 x episodes)."""
    right = np.sin(np.radians(angle)).astype(np.float32)
    return np.stack([-right, right])


TASK = wp2.Task("source", bar, (40, 150), (16, 200), (40, 300), {"valid": 141, "test": 242}, look=two_sides)


def organ(nodes, sense):
    """The neurons of one sense, and the matrix that hands them the input of their side."""
    classes = SENSES[sense]
    if classes is None:
        chosen = nodes.cell_type.isin(("L1", "L2", "L3"))
    elif classes == ("AN",):
        chosen = nodes.super_class == "ascending"
    else:
        chosen = nodes.super_class.isin(("sensory", "sensory_ascending")) & nodes.cell_class.isin(classes)
    cells = np.flatnonzero(chosen & nodes.side.isin(("left", "right")))
    column = (nodes.side.to_numpy()[cells] == "right").astype(int)
    return SimpleNamespace(index=cells, B=sparse.csr_matrix(
        (np.ones(len(cells), np.float32), (cells, column)), shape=(len(nodes), 2)))


def steer(w, entry, outputs):
    """The readout of the outputs, chosen and scored as in wp2.py; the noise is added after the simulation."""
    def brain(rho, noise, episodes, seed):
        return Brain(w, entry, outputs, episodes, np.random.default_rng(seed), rho, wp2.ALPHA, GAIN, noise)

    best = None
    for rho in RHOS:
        x, y = TASK.collect(brain(rho, 0.0, TASK.train[0], 0), entry)
        spread = x.std(axis=0, dtype=np.float64)
        noise = (REL_NOISE * np.maximum(spread, max(spread.max() * 1e-6, 1e-12))).astype(np.float32)
        x += noise * np.random.default_rng(wp2.SEEDS["train_brain"]).standard_normal(x.shape, np.float32)
        readouts = ridge_path(x, y, wp2.PENALTIES, inplace=True)
        n, k = TASK.valid[0], len(readouts)

        def policy(seen, angle):
            return np.concatenate([r.predict(seen[i * n:(i + 1) * n]) for i, r in enumerate(readouts)])

        error = TASK.run(brain(rho, noise[:, None], n * k, wp2.SEEDS["valid_brain"]), entry,
                         tile(TASK.episodes("valid"), k), policy)["error"].reshape(k, n).mean(axis=1)
        if best is None or error.min() < best[0]:
            best = error.min(), rho, wp2.PENALTIES[int(error.argmin())], readouts[int(error.argmin())], noise
    valid, rho, penalty, readout, noise = best
    test = TASK.run(brain(rho, noise[:, None], TASK.test[0], wp2.SEEDS["test_brain"]), entry, TASK.episodes("test"),
                    lambda seen, angle: readout.predict(seen))["error"]
    return {"rho": rho, "penalty": penalty, "valid_error": valid, "error": test.mean()} | {f"ep{i}": e for i, e in enumerate(test)}


def evaluate(job):
    family, seed = job
    net, _, outputs = wp2.setup()
    this = net if family == "real" else wp2.null_network(family, seed)
    links, w, rows = this.matrix(signed=False), wp2.weights(family, seed), []
    for sense in SENSES:
        entry = organ(net.nodes, sense)
        hops = hop_distance(links, entry.index)[outputs]
        rows.append({"family": family, "seed": seed, "sense": sense, "neurons": len(entry.index),
                     "steps": hops[hops > 0].mean()} | steer(w, entry, outputs))
    if family == "real":  # what the episodes ask for, without any brain
        for name, policy in (("ideal", bar.ideal_policy), ("no control", lambda seen, angle: 0.0)):
            rows.append({"family": name, "seed": 0, "sense": "none",
                         "error": TASK.run(None, None, TASK.episodes("test"), policy)["error"].mean()})
    return (rows,), "; ".join(f"{r['sense']} {r['steps']:.2f} steps {r['error']:.1f}" for r in rows if r["sense"] != "none")


def report():
    data = pd.read_csv(wp2.OUT / RESULTS)
    print(data[data.sense == "none"][["family", "error"]].to_string(index=False))
    data = data[data.sense != "none"]
    rows = []
    for sense, block in data.groupby("sense", sort=False):
        real = block[block.family == "real"].iloc[0]
        for family, group in block[block.family != "real"].groupby("family"):
            rows.append({"sense": sense, "neurons": real.neurons, "family": family, "networks": len(group),
                         "steps_real": real.steps, "steps_null": group.steps.mean(), "extra_steps": real.steps - group.steps.mean(),
                         "error_real": real.error, "error_null": group.error.mean(), "lag": real.error - group.error.mean(),
                         "p": wp2.crawford_howell(real.error, group.error)[2]})
    table = pd.DataFrame(rows).sort_values(["family", "extra_steps"])
    table.to_csv(wp2.OUT / SUMMARY, index=False)
    print(table.round(3).to_string(index=False))
    for family, block in table.groupby("family"):
        print(f"extra steps against extra error, {family}: rank correlation {stats.spearmanr(block.extra_steps, block.lag).statistic:.2f}, "
              f"r {np.corrcoef(block.extra_steps, block.lag)[0, 1]:.2f}, over {len(block)} senses")
    everything = data.groupby(["family", "sense"])[["steps", "error"]].mean()
    print(f"steps against error over all kinds of wiring and senses: rank correlation "
          f"{stats.spearmanr(everything.steps, everything.error).statistic:.2f}")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command == "run":
        nulls, workers = (int(a) for a in (sys.argv[2:4] + ["3", "7"][len(sys.argv[2:4]):]))
        wp2.FAMILIES = FAMILIES
        run_all(evaluate, (RESULTS,), nulls, workers)
    else:
        report()
