"""How much detail of the wiring does each ability need? One ladder, one table.

    .venv/bin/python experiments/wp4_ladder.py run [samples] [workers]
    .venv/bin/python experiments/wp4_ladder.py report

Every null model keeps a little more of the real wiring than the one before
and shuffles the rest (src/nullmodels.py, src/spatial.py):

N1  degrees                       N5  degrees and link lengths
N2  degrees, senders' own signs   N6  cell types and sides (the blueprint)
N3  degrees and region pairs      N7  cell types, sides and link lengths
N8  degrees and the distance of every neuron from the eye
N4  every link, but the signs of the neurons are shuffled

All of them go through the same list of properties, so that the table shows at
which rung each property of the real brain comes back:

* structure: distance from the eye to the outputs, clustering, two-way links,
  mean length of the links;
* untrained: mirror symmetry of left and right, DNa02 follows the bar, and the
  escape response of DNp01 that depends on LPLC2 and LC4 (wp4_innate.py);
* maps of the visual field, untrained: LC4 cells that look forward feed DNp02
  and those that look back feed DNp11; the motion detectors T4 and T5 prefer
  their known direction (wp4_biology.py);
* trained steering under both noise models (wp2.py, wp2_relative.py).

Predictions: notes/wp3_wp4_plan.md, items 8, 21, 26-28, 40 and 42. The report rescales
every property to 0 (the mean of N1) and 1 (the real network).

Sensitivity checks promised in the proposal: GLUTAMATE=1 counts glutamate as
excitatory, THRESHOLD=10 asks for ten synapses per link, FAMILIES=N1,N2,N3
limits the run to these null models.

Outputs: results/wp4_ladder.csv, one row per network, and
results/wp4_ladder_summary.csv. `run` is resumable.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import wp2  # noqa: E402  (also puts src/ on the path)
import wp4_biology as biology  # noqa: E402
import wp4_innate as innate  # noqa: E402
from reservoir import normalise  # noqa: E402
from wp2_shortcuts import steering, structure  # noqa: E402
from wp4_settings import untrained  # noqa: E402

RESULTS, SUMMARY = "wp4_ladder.csv", "wp4_ladder_summary.csv"
FAMILIES = (("N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8") if wp2.BRAIN == "female"
            else ("N1", "N2", "N3", "N5", "N6", "N7", "N8"))
FAMILIES = tuple(os.environ["FAMILIES"].split(",")) if "FAMILIES" in os.environ else FAMILIES
PROPERTIES = {  # column -> what it says
    "steps_to_outputs": "long routes from eye to outputs",
    "mean_length_um": "short wires",
    "clustering": "local clusters",
    "reciprocity": "two-way links",
    "error_absolute": "poor trained steering, fixed noise",
    "error_relative": "poor trained steering, relative noise",
    "mirror": "left-right mirror symmetry",
    "DNa02": "DNa02 follows the bar",
    "escape_left_over": "dedicated escape route",
    "lc4_gradient": "front-to-rear map of the escape route",
    "motion": "T4 and T5 prefer their direction",
}


def gradient(net):
    """How strongly LC4 cells that look back prefer DNp11 and those that look forward DNp02."""
    lc4 = biology.lc4_table(net)
    seen = lc4.azimuth.notna()

    def follows(name):
        return stats.spearmanr(lc4.azimuth[seen], lc4[name][seen]).statistic if lc4[name][seen].nunique() > 1 else 0.0

    return follows("DNp11") - follows("DNp02")


def motion(w, net, eye):
    """Mean selectivity of T4 and T5 for their known direction over the opposite one."""
    cells = np.flatnonzero(net.nodes.cell_type.str.fullmatch(r"T[45][abcd]").fillna(False))
    swing = biology.motion(w, innate.RHO, eye, cells, net.nodes.side.to_numpy()[cells])
    swing = swing[:, biology.PERIODS.index(biology.PERIOD)]
    types = net.nodes.cell_type.to_numpy()[cells]
    rows = pd.DataFrame([{"family": "", "seed": 0, "type": t} | dict(zip(biology.DIRECTIONS, swing[types == t].mean(axis=0)))
                         for t in sorted(set(types))])
    return biology.direction_scores(rows).selectivity.mean()


def measure(this):
    """Every property of the network `this` on the cells of wp2.setup()."""
    net, eye, outputs = wp2.setup()
    real = net.edges.pre.to_numpy(np.int64) * net.n + net.edges.post.to_numpy()
    kept = np.isin(this.edges.pre.to_numpy(np.int64) * net.n + this.edges.post.to_numpy(), real).mean()
    w = normalise(this.matrix())
    setting = pd.Series({"rho": innate.RHO, "alpha": wp2.ALPHA, "gain": wp2.GAIN})
    row = {"links_kept": kept} | structure(this, eye, outputs)
    row |= untrained(w, net, eye, outputs, innate.partners(net), setting)
    row |= {"lc4_gradient": gradient(this), "motion": motion(w, net, eye)}
    return row | steering(w, False) | steering(w, True)


def summary(row):
    return (f"{row['links_kept']:.2f} of links kept, {row['steps_to_outputs']:.2f} steps, clustering {row['clustering']:.3f}, "
            f"mirror {row['mirror']:.2f}, DNa02 {row['DNa02']:+.2f}, escape left {row['escape_left_over']:.2f}, "
            f"LC4 map {row['lc4_gradient']:+.2f}, T4/T5 {row['motion']:+.3f}, "
            f"error {row['error_absolute']:.1f} / {row['error_relative']:.1f}")


def evaluate(job):
    family, seed = job
    row = {"family": family, "seed": seed} | measure(
        wp2.setup()[0] if family == "real" else wp2.null_network(family, seed))
    return ([row],), summary(row)


def rescaled(data):
    """Family means of every property, with N1 at 0 and the real network at 1."""
    mean = data.groupby("family")[list(PROPERTIES)].mean()
    return (mean - mean.loc["N1"]) / (mean.loc["real"] - mean.loc["N1"])


def report():
    data = pd.read_csv(wp2.OUT / RESULTS)
    names = ["links_kept", *PROPERTIES]
    with pd.option_context("display.width", 200, "display.float_format", "{:.3g}".format):
        print(data.groupby("family")[names].mean().T.to_string())
        print("\nrescaled: N1 = 0, real = 1")
        table = rescaled(data).T
        table.index = [PROPERTIES[p] for p in table.index]
        print(table.round(2).to_string())
        real = data[data.family == "real"].iloc[0]
        p = pd.DataFrame({f: {c: wp2.crawford_howell(real[c], g[c])[2] for c in names[1:]}
                          for f, g in data[data.family != "real"].groupby("family")})
        print("\nCrawford-Howell p of the real network against each family")
        print(p.to_string())
    table.to_csv(wp2.OUT / SUMMARY, index_label="property", float_format="%.4g")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command == "run":
        nulls, workers = (int(a) for a in (sys.argv[2:4] + ["5", "6"][len(sys.argv[2:4]):]))
        wp2.FAMILIES = FAMILIES
        innate.run_all(evaluate, (RESULTS,), nulls, workers)
    else:
        report()
