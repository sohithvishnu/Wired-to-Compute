"""Textbook network science on the same data, and how sure the results are.

    .venv/bin/python experiments/wp3_theory.py percolation      # seconds; needs wp3_percolation.csv
    .venv/bin/python experiments/wp3_theory.py control [seeds]  # driver neurons and echo loops
    .venv/bin/python experiments/wp3_theory.py senses [seeds]   # the other senses, on the whole brain
    .venv/bin/python experiments/wp3_theory.py errors [draws] [workers]
    .venv/bin/python experiments/wp3_theory.py report

Predictions: notes/wp3_wp4_plan.md, items 29-32.

percolation  When neurons are removed at random, how large is the largest
    strongly connected part? For random graphs with given degrees there is an
    exact formula (Newman, Strogatz and Watts 2001; Callaway et al. 2000). It is
    compared with the simulated removals of wp3_percolation.py: N1 is such a
    random graph, the real network is not.
control  How many neurons must be driven from outside to steer the state of the
    whole network? For linear dynamics it is the number of neurons that a
    maximum matching leaves without a partner (Liu, Slotine and Barabasi 2011).
    Also: which loop returns its own signal most strongly? That loop fixes the
    spectral radius, and with it what "the same recurrent strength" means.
senses  Is the eye unusual? Steps from every sense to the descending neurons,
    on the whole brain, against N2 and N3.
errors  The reconstruction misses synapses. Every synapse is lost with a
    probability of 10-30%, links below 5 synapses drop out, and the untrained
    scores of wp4_innate.py are measured again.

Outputs: wp3_theory.csv, wp3_control.csv, wp3_senses.csv, wp4_errors.csv.
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.sparse.linalg import eigs

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import wp2  # noqa: E402  (also puts src/ on the path)
import wp4_innate as innate  # noqa: E402
from networks import COLUMNAR, Network, neuron_network  # noqa: E402
from nullmodels import sample, simple  # noqa: E402
from reservoir import normalise  # noqa: E402
from wp2_mechanism import hop_distance  # noqa: E402

SENSES = {"eye (L1-L3)": None, "smell": ("olfactory",), "taste": ("gustatory",),
          "touch and hearing": ("mechanosensory",), "warmth and moisture": ("thermosensory", "hygrosensory"),
          "body, via the nerve cord": ("AN",)}
LOSS = (0.1, 0.2, 0.3)


# ----------------------------------------------------------- percolation theory

def giant_part(into, out, keep):
    """Expected share of nodes in the giant strongly connected part.

    `into` and `out` are the in- and out-degrees, `keep` each node's probability
    of being kept. x is the chance that a random link leads forward into a dead
    end, y that it leads back into one.
    """
    links, x, y = into.sum(), 0.0, 0.0
    for _ in range(10_000):
        new_x = (into * (1 - keep + keep * x ** out)).sum() / links
        new_y = (out * (1 - keep + keep * y ** into)).sum() / links
        change = max(abs(new_x - x), abs(new_y - y))
        x, y = new_x, new_y
        if change < 1e-12:
            break
    return (keep * (1 - x ** out) * (1 - y ** into)).mean()


def percolation():
    net, eye, outputs = wp2.setup()
    into = np.bincount(net.edges.post, minlength=net.n).astype(float)
    out = np.bincount(net.edges.pre, minlength=net.n).astype(float)
    safe = np.zeros(net.n, bool)
    safe[eye.index] = safe[outputs] = True  # these are never removed in wp3_percolation.py
    cuts = pd.read_csv(wp2.OUT / "wp3_percolation.csv").query("strategy == 'neurons at random'")
    table = cuts.pivot_table(index="share", columns="family", values="largest_part")
    table["theory"] = [giant_part(into, out, np.where(safe, 1.0, 1 - s)) for s in table.index]
    table.to_csv(wp2.OUT / "wp3_theory.csv")
    # where the giant part of a random graph with these degrees would vanish
    critical = into.sum() / (into * out).sum()
    print(table.round(3).to_string())
    print(f"by theory the network falls apart when {100 * (1 - critical):.2f}% of all neurons are gone at random")


# ------------------------------------------------------------- driver neurons

def echo(net, k=12):
    """Radius of the network whose inputs sum to 1, and how many neurons carry the leading loops."""
    w = net.matrix()
    total = np.asarray(abs(w).sum(axis=1)).ravel()
    w = (sparse.diags(1 / np.where(total > 0, total, 1)) @ w).astype(np.float64)
    values, vectors = eigs(w, k=k, which="LM", v0=np.random.default_rng(0).random(net.n), tol=1e-6, maxiter=10_000)
    first = np.argmax(abs(values))
    power = np.sort(abs(vectors[:, first]) ** 2)[::-1]
    return {"radius": abs(values[first]), "neurons_with_90%_of_echo": int(np.searchsorted(
        np.cumsum(power) / power.sum(), 0.9)) + 1,
        "types": " ".join(net.nodes.cell_type.fillna("?").to_numpy()[np.argsort(-abs(vectors[:, first]))[:6]])}


def control(seeds=3):
    rows = []
    for family in ("real", "N0", "N1", "N2", "N3", "N4", "N5", "N6", "N7"):
        for seed in range(1 if family == "real" else seeds):
            net = wp2.setup()[0] if family == "real" else wp2.null_network(family, seed)
            matched = (maximum_bipartite_matching(net.matrix(signed=False), perm_type="column") >= 0).sum()
            rows.append({"family": family, "seed": seed, "drivers": 1 - matched / net.n} | echo(net))
            print(rows[-1], flush=True)
            wp2.save_table(rows, wp2.OUT / "wp3_control.csv")


# ---------------------------------------------------------------- other senses

def senses(seeds=3):
    if wp2.BRAIN == "male":
        from male import male_network as whole
    else:
        whole = neuron_network
    brain = simple(whole(wp2.THRESHOLD))
    nodes, rows = brain.nodes, []
    outputs = np.flatnonzero(nodes.super_class == "descending")
    sources = {}
    for name, classes in SENSES.items():
        if classes is None:
            chosen = nodes.cell_type.isin(COLUMNAR[:3])
        elif classes == ("AN",):
            chosen = nodes.super_class == "ascending"
        else:
            chosen = nodes.super_class.isin(["sensory", "sensory_ascending"]) & nodes.cell_class.isin(classes)
        sources[name] = np.flatnonzero(chosen)
    for family in ("real", "N2", "N3"):
        for seed in range(1 if family == "real" else seeds):
            w = (brain if family == "real" else sample(brain, family, seed)).matrix(signed=False)
            for name, start in sources.items():
                if len(start) == 0:
                    continue
                hops = hop_distance(w, start)[outputs]
                rows.append({"sense": name, "neurons": len(start), "family": family, "seed": seed,
                             "steps": hops[hops > 0].mean(), "reached": (hops > 0).mean(),
                             "within_1": (hops == 1).mean(), "within_2": ((hops > 0) & (hops <= 2)).mean()})
            print(family, seed, flush=True)
    wp2.save_table(rows, wp2.OUT / "wp3_senses.csv")


# ------------------------------------------------------------- lost synapses

def lose(net, share, seed):
    """Every synapse is missed with probability `share`; links under the threshold drop out."""
    e = net.edges
    left = np.random.default_rng(seed).binomial(e.weight.to_numpy(), 1 - share)
    keep = left >= wp2.THRESHOLD
    return Network(net.nodes, e.assign(weight=left)[keep].reset_index(drop=True))


def one_loss(job):
    share, draw = job
    from wp4_settings import untrained
    net, eye, outputs = wp2.setup()
    this = lose(net, share, draw) if share else net
    setting = pd.Series({"rho": innate.RHO, "alpha": wp2.ALPHA, "gain": wp2.GAIN})
    hops = hop_distance(this.matrix(signed=False), eye.index)[outputs]
    return {"lost": share, "draw": draw, "links_left": len(this.edges) / len(net.edges),
            "steps": hops[hops > 0].mean()} | untrained(
                normalise(this.matrix()), this, eye, outputs, innate.partners(net), setting)


def errors(draws=5, workers=4):
    wp2.setup()
    jobs, rows = [(0.0, 0)] + [(s, d) for d in range(draws) for s in LOSS], []
    with ProcessPoolExecutor(workers) as pool:
        for row in pool.map(one_loss, jobs):
            rows.append(row)
            print({k: round(float(v), 3) for k, v in row.items()}, flush=True)
            wp2.save_table(rows, wp2.OUT / "wp4_errors.csv")


def report():
    with pd.option_context("display.width", 200, "display.float_format", "{:.3g}".format):
        path = wp2.OUT / "wp3_theory.csv"
        if path.exists():
            print("largest strongly connected part after random removal\n", pd.read_csv(path).to_string(index=False))
        path = wp2.OUT / "wp3_control.csv"
        if path.exists():
            d = pd.read_csv(path)
            print("\ndriver neurons and echo loops\n", d.groupby("family")[
                ["drivers", "radius", "neurons_with_90%_of_echo"]].mean().to_string())
            print(d.drop_duplicates("family")[["family", "types"]].to_string(index=False))
        path = wp2.OUT / "wp3_senses.csv"
        if path.exists():
            d = pd.read_csv(path)
            t = d.pivot_table(index=["sense", "neurons"], columns="family", values="steps")
            t["real minus N2"] = t["real"] - t["N2"]
            print("\nsteps from every sense to the descending neurons\n", t.sort_values("real").to_string())
            print(d[d.family == "real"][["sense", "reached", "within_1", "within_2"]].to_string(index=False))
        path = wp2.OUT / "wp4_errors.csv"
        if path.exists():
            d = pd.read_csv(path).groupby("lost").agg(["mean", "min", "max"]).drop(columns="draw")
            print("\nuntrained scores after losing synapses\n", d.T.to_string())


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    {"percolation": percolation, "control": control, "senses": senses, "errors": errors,
     "report": report}[command](*(int(a) for a in sys.argv[2:4]))
