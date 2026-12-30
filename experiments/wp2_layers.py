"""Is it really the distance? Rewire links, but let no route from the eye get shorter.

    .venv/bin/python experiments/wp2_layers.py run [samples] [workers]
    .venv/bin/python experiments/wp2_layers.py report

wp2_shortcuts.py repaired the steering of the real wiring by rewiring 3% of its
links at random. That creates shortcuts from the eye to the outputs, but it
also breaks up everything else a little. This is the control: the same share of
links is rewired, but a link may only move to a receiver that is as many steps
from the eye as the old one. Every neuron keeps its in- and out-degree and its
distance from the eye, so no shortcut can appear.

If the missing shortcuts are the reason for the poor steering, this must not
repair it. Rewiring all links in this way gives the null model N8
(src/nullmodels.py), which wp4_ladder.py runs with all the others.
Predictions: notes/wp3_wp4_plan.md, items 40 and 41.

Output: results/wp2_layers.csv, one row per network, with the same columns as
results/wp2_shortcuts.csv. `run` is resumable.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import wp2  # noqa: E402  (also puts src/ on the path)
import wp4_innate as innate  # noqa: E402
from networks import Network  # noqa: E402
from nullmodels import between_layers  # noqa: E402
from reservoir import normalise  # noqa: E402
from wp2_shortcuts import steering, structure  # noqa: E402

RESULTS = "wp2_layers.csv"
SHARES = (0.01, 0.03, 0.1, 0.3)


def within_layers(net: Network, share: float, seed: int, rounds: int = 200) -> Network:
    """Swap the receivers of a random `share` of the links, only between links of the same two layers."""
    rng = np.random.default_rng(seed)
    e = net.edges
    pre, post = e.pre.to_numpy().astype(np.int64), e.post.to_numpy().astype(np.int64)
    layers = between_layers(net)
    chosen = rng.choice(len(e), round(share * len(e)), replace=False)
    chosen = chosen[np.argsort(layers[chosen], kind="stable")]
    kind = layers[chosen]
    start = np.searchsorted(kind, kind, "left")
    size = np.searchsorted(kind, kind, "right") - start
    place = np.full(len(e), -1)
    place[chosen] = np.arange(len(chosen))

    new = post.copy()
    new[chosen] = post[chosen[np.lexsort((rng.random(len(chosen)), kind))]]
    for _ in range(rounds):
        key = pre * net.n + new
        order = np.argsort(key, kind="stable")
        twin = np.flatnonzero(key[order[1:]] == key[order[:-1]])
        clash = pre == new  # self-loops, and both copies of a doubled link
        clash[order[twin]] = clash[order[twin + 1]] = True
        bad = chosen[clash[chosen]]
        if not len(bad):
            break
        at = place[bad]
        for i, j in zip(bad, chosen[start[at] + rng.integers(0, size[at])]):
            new[i], new[j] = new[j], new[i]
    else:  # pairs of layers with hardly any links keep what they had
        stuck = np.isin(layers, np.unique(layers[clash])) & (place >= 0)
        new[stuck] = post[stuck]
    return Network(net.nodes, e.assign(post=new))


def evaluate(job):
    family, seed = job
    net, eye, outputs = wp2.setup()
    this = net if family == "real" else within_layers(net, float(family), seed)
    moved = (this.edges.post.to_numpy() != net.edges.post.to_numpy()).mean()
    w = normalise(this.matrix())
    row = {"family": family, "seed": seed, "share": 0.0 if family == "real" else float(family), "moved": moved}
    row |= structure(this, eye, outputs) | steering(w, False) | steering(w, True)
    note = (f"{100 * moved:.1f}% of links moved, {row['steps_to_outputs']:.2f} steps, clustering {row['clustering']:.3f}, "
            f"error {row['error_absolute']:.1f} / {row['error_relative']:.1f} degrees")
    return ([row],), note


def report():
    columns = ["steps_to_outputs", "clustering", "error_absolute", "error_relative"]
    inside = pd.read_csv(wp2.OUT / RESULTS).groupby("share")[columns].agg(["mean", "min", "max"])
    print("rewired inside the layers (no shortcuts)\n", inside.round(2).to_string())
    path = wp2.OUT / "wp4_ladder.csv"
    if path.exists():
        ladder = pd.read_csv(path)
        print("\nall links rewired inside the layers (N8)\n",
              ladder[ladder.family == "N8"][columns].agg(["mean", "min", "max"]).round(2).to_string())
    free = pd.read_csv(wp2.OUT / "wp2_shortcuts.csv").groupby("share")[columns].mean()
    print("\nrewired freely (wp2_shortcuts.py)\n", free.round(2).to_string())


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command == "run":
        samples, workers = (int(a) for a in (sys.argv[2:4] + ["3", "6"][len(sys.argv[2:4]):]))
        wp2.FAMILIES = tuple(str(s) for s in SHARES)
        innate.run_all(evaluate, (RESULTS,), samples, workers)
    else:
        report()
