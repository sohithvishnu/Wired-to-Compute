"""WP3: how does the wiring fall apart? Percolation of neurons and of links.

    .venv/bin/python experiments/wp3_percolation.py run [nulls] [workers]
    .venv/bin/python experiments/wp3_percolation.py report

Neurons are removed in a fixed order: at random, or the highest first by a
network measure of the intact network. Links are removed weakest first,
strongest first, or at random. After every step:

* the largest strongly connected part, as a share of all neurons;
* the share of descending neurons the eye still reaches;
* the share of the eye's L1-L3 neurons that still reach a descending neuron;
* the mean number of steps from the eye to the descending neurons it reaches.

As in wp3_damage.py, the eye's L1-L3 neurons and the descending neurons are
never removed themselves. The real network is compared with N1 (same degrees)
and N3 (same links between regions).

Output: results/wp3_percolation.csv.
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import wp2  # noqa: E402  (also puts src/ on the path)
from damage import measures  # noqa: E402
from networks import reachable  # noqa: E402
from nullmodels import sample  # noqa: E402
from wp2_mechanism import hop_distance  # noqa: E402

RESULTS = "wp3_percolation.csv"
SHARES = (0, 0.001, 0.003, 0.01, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
MEASURES = ("degree", "in_degree", "out_degree", "strength", "pagerank", "betweenness",
            "coreness", "participation", "flow")
DRAWS = 3  # random orders


def state(w, eye, outputs):
    """What is left of the network; w[i, j] != 0 is a link j -> i."""
    label = connected_components(w, directed=True, connection="strong")[1]
    hops = hop_distance(w, eye)[outputs]
    back = reachable(w, outputs)  # w's rows are receivers, so this walks upstream
    return {"largest_part": np.bincount(label).max() / w.shape[0],
            "outputs_reached": (hops > 0).mean(), "eye_connected": back[eye].mean(),
            "steps": hops[hops > 0].mean() if (hops > 0).any() else np.nan}


def evaluate(job):
    family, seed = job
    net, eye, outputs = wp2.setup()
    if family != "real":
        net = sample(net, family, seed)
    w = net.matrix(signed=False)
    table = measures(net, eye.index, outputs)
    rng = np.random.default_rng(seed)
    inner = np.setdiff1d(np.arange(net.n), np.concatenate([eye.index, outputs]))
    shuffled = rng.permutation(inner)
    orders = {(f"neurons by {m}", 0): shuffled[np.argsort(-table[m].to_numpy()[shuffled], kind="stable")]
              for m in MEASURES}
    orders |= {("neurons at random", d): rng.permutation(inner) for d in range(DRAWS)}
    rows = []

    def add(strategy, draw, share, cut):
        cut.eliminate_zeros()
        rows.append({"family": family, "seed": seed, "strategy": strategy, "draw": draw,
                     "share": share} | state(cut, eye.index, outputs))

    owner = np.repeat(np.arange(net.n), np.diff(w.indptr))  # the receiver of every stored link
    for (strategy, draw), order in orders.items():
        for share in SHARES:
            keep = np.ones(net.n, np.float32)
            keep[order[:round(share * len(order))]] = 0
            cut = w.copy()
            cut.data *= keep[cut.indices] * keep[owner]
            add(strategy, draw, share, cut)

    noise = rng.random(w.nnz)  # equal weights are removed in random order
    links = {("links, weakest first", 0): np.lexsort((noise, w.data)),
             ("links, strongest first", 0): np.lexsort((noise, -w.data))}
    links |= {("links at random", d): rng.permutation(w.nnz) for d in range(DRAWS)}
    for (strategy, draw), order in links.items():
        for share in SHARES:
            cut = w.copy()
            cut.data[order[:round(share * w.nnz)]] = 0
            add(strategy, draw, share, cut)
    return rows


def run(nulls=3, workers=7):
    path = wp2.OUT / RESULTS
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(r["family"], r["seed"]) for r in rows}
    jobs = [("real", 0)] + [(f, s) for s in range(nulls) for f in ("N1", "N3")]
    jobs = [j for j in jobs if j not in done]
    wp2.setup()
    start = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(evaluate, j): j for j in jobs}
        for future in as_completed(futures):
            rows += future.result()
            wp2.save_table(rows, path, float_format="%.6g")
            print(f"{futures[future]} done ({(time.perf_counter() - start) / 60:.1f} min)", flush=True)


def report():
    data = pd.read_csv(wp2.OUT / RESULTS)
    with pd.option_context("display.width", 220, "display.float_format", "{:.2f}".format):
        for column in ("largest_part", "outputs_reached", "steps"):
            for family, block in data.groupby("family"):
                print(f"{column}, {family}")
                print(block[block.share.isin([0, 0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9])].pivot_table(
                    index="strategy", columns="share", values=column).to_string(), "\n")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command == "run":
        run(*(int(a) for a in sys.argv[2:4]))
    else:
        report()
