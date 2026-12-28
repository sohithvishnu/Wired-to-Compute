"""Why does random wiring steer better? Give the real wiring shortcuts, a few at a time.

    .venv/bin/python experiments/wp2_shortcuts.py run [samples] [workers]
    .venv/bin/python experiments/wp2_shortcuts.py report

Watts and Strogatz (1998) turned a regular lattice into a random graph by
rewiring a growing share of its links: a few shortcuts already make every
distance short, long before the local structure is gone. Here the real wiring
takes the place of the lattice. A share of its links, picked at random, swap
their receivers; every neuron keeps its in- and out-degree, and every link
keeps its sender, weight and sign. Share 0 is the real network, share 1 is
the null model N2.

For every share: the distance from the eye to the descending neurons, the
local structure that is left, the length of the links in space, and the
steering error on the WP2 bar task (descending readout, both noise models).
If shortcuts are what random wiring has and the brain lacks, the error must
fall together with the distance.

Link length is the straight line between the two neurons' marker points in
the FlyWire annotation, a rough stand-in for the wire a link needs. It is
only used to compare networks with one another.

Outputs: results/wp2_shortcuts.csv (one row per network) and
results/wp2_wire.csv (link lengths of the null families). `run` is resumable.
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import igraph as ig
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import wp2  # noqa: E402  (also puts src/ on the path)
from networks import Network  # noqa: E402
from nullmodels import sample  # noqa: E402
from reservoir import normalise  # noqa: E402
from wp2_mechanism import hop_distance  # noqa: E402
from wp2_relative import relative_noise  # noqa: E402

SHARES = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3) if wp2.BRAIN == "female" else (0.003, 0.01, 0.03, 0.1)
RESULTS, WIRE = "wp2_shortcuts.csv", "wp2_wire.csv"
VOXEL_UM = np.array([0.004, 0.004, 0.04])  # FlyWire voxels in micrometres


def shortcut(net: Network, share: float, seed: int, rounds: int = 200) -> Network:
    """Swap the receivers of a random `share` of the links; the graph stays simple."""
    rng = np.random.default_rng(seed)
    e = net.edges
    pre, post = e.pre.to_numpy().astype(np.int64), e.post.to_numpy().astype(np.int64)
    chosen = rng.choice(len(e), round(share * len(e)), replace=False)
    new = post.copy()
    new[chosen] = post[rng.permutation(chosen)]
    for _ in range(rounds):
        key = pre * net.n + new
        order = np.argsort(key, kind="stable")
        twin = np.flatnonzero(key[order[1:]] == key[order[:-1]])
        clash = pre == new  # self-loops, and both copies of a doubled link
        clash[order[twin]] = clash[order[twin + 1]] = True
        bad = chosen[clash[chosen]]
        if not len(bad):
            break
        for i, j in zip(bad, rng.choice(chosen, len(bad))):  # one at a time: stays a permutation
            new[i], new[j] = new[j], new[i]
    else:
        raise RuntimeError("could not make the rewired network simple")
    return Network(net.nodes, pd.DataFrame({"pre": pre, "post": new, "weight": e.weight.to_numpy(),
                                            "sign": e.sign.to_numpy()}))


def link_length(net: Network) -> np.ndarray:
    """Straight-line length of every link in micrometres (nan without a position)."""
    position = net.nodes[["pos_x", "pos_y", "pos_z"]].to_numpy(float) * VOXEL_UM
    return np.linalg.norm(position[net.edges.pre] - position[net.edges.post], axis=1)


def structure(net: Network, eye, outputs) -> dict:
    pre, post = net.edges.pre.to_numpy(), net.edges.post.to_numpy()
    hops = hop_distance(net.matrix(signed=False), eye.index)[outputs]
    key = pre.astype(np.int64) * net.n + post
    length = link_length(net)
    graph = ig.Graph(net.n, np.column_stack([pre, post])).simplify()
    return {"steps_to_outputs": hops[hops > 0].mean(),
            "outputs_within_2_steps": ((hops > 0) & (hops <= 2)).mean(),
            "clustering": graph.transitivity_avglocal_undirected(mode="zero"),
            "reciprocity": np.isin(key, post.astype(np.int64) * net.n + pre).mean(),
            "mean_length_um": np.nanmean(length),
            "wire_um": np.nansum(length)}


def steering(w, relative: bool) -> dict:
    """The descending readout on the bar task, as in wp2.py or wp2_relative.py."""
    _, _, outputs = wp2.setup()
    task, tried, noise = wp2.TASKS["bar"], {}, {}
    for rho in wp2.RHOS:
        noise[rho] = wp2.NOISE = relative_noise(task, w, outputs, rho) if relative else 1e-3
        tried[rho] = wp2.fit_and_validate(task, w, outputs, rho)
    rho = min(tried, key=lambda r: tried[r][0])
    _, _, readout, brain = tried[rho]
    wp2.NOISE = noise[rho]
    name = "relative" if relative else "absolute"
    return {f"error_{name}": wp2.test(task, readout, brain)["error"].mean(), f"rho_{name}": rho}


def build(share, seed):
    net, _, _ = wp2.setup()
    if share == 0:
        return net
    return sample(net, "N2", seed) if share == 1 else shortcut(net, share, seed)


def evaluate(job):
    share, seed = job
    _, eye, outputs = wp2.setup()
    net = build(share, seed)
    row = {"share": share, "seed": seed} | structure(net, eye, outputs)
    w = normalise(net.matrix())
    return row | steering(w, False) | steering(w, True)


def wire(samples=3):
    """Link lengths of the null ladder (N4 keeps the real links)."""
    net, _, _ = wp2.setup()
    rows = []
    for family in ("real", "N0", "N1", "N3"):
        for seed in range(1 if family == "real" else samples):
            length = link_length(net if family == "real" else sample(net, family, seed))
            rows.append({"family": family, "seed": seed, "mean_length_um": np.nanmean(length),
                         "median_length_um": np.nanmedian(length),
                         "share_under_50_um": np.nanmean(length < 50)})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(wp2.OUT / WIRE, index=False)


def run(samples=3, workers=8):
    wp2.setup()
    path = wp2.OUT / RESULTS
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(r["share"], r["seed"]) for r in rows}
    jobs = [(0.0, 0)] + [(s, k) for k in range(samples) for s in SHARES + (1.0,)]
    jobs = [j for j in jobs if j not in done]
    print(f"{len(jobs)} networks to run, {len(done)} already done", flush=True)
    start = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(evaluate, j): j for j in jobs}
        for k, future in enumerate(as_completed(futures), 1):
            try:
                rows.append(future.result())
            except Exception as error:  # report it and keep the other runs
                print("FAILED", futures[future], repr(error), flush=True)
                continue
            wp2.save_table(sorted(rows, key=lambda r: (r["share"], r["seed"])), path)
            r = rows[-1]
            print(f"{k}/{len(jobs)} share {r['share']:g} seed {r['seed']} "
                  f"({(time.perf_counter() - start) / 60:.1f} min): {r['steps_to_outputs']:.2f} steps, "
                  f"clustering {r['clustering']:.3f}, error {r['error_absolute']:.1f} / "
                  f"{r['error_relative']:.1f} degrees", flush=True)


def report():
    data = pd.read_csv(wp2.OUT / RESULTS)
    columns = [c for c in data.columns if c not in ("seed", "wire_um")]
    with pd.option_context("display.width", 200, "display.float_format", "{:.3g}".format):
        print(data[columns].groupby("share").mean().to_string())
        path = wp2.OUT / WIRE
        if path.exists():
            print(pd.read_csv(path).groupby("family").mean().drop(columns="seed").to_string())


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command == "run":
        run(*(int(a) for a in sys.argv[2:4]))
    else:
        {"wire": wire, "report": report}[command]()
