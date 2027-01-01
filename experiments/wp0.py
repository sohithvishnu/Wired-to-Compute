"""WP0: build the networks and the eye, run the smoke test, time it.

    .venv/bin/python experiments/wp0.py
"""

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from eye import Eye                                              # noqa: E402
from networks import coarse_network, neuron_network, visual_to_motor  # noqa: E402
from reservoir import Readout, Reservoir, normalise              # noqa: E402

SEED = 0
STEPS = 30  # time steps per trial


def sizes(name, threshold, net):
    return {"network": name, "threshold": threshold, "nodes": net.n,
            "links": len(net.edges), "synapses": int(net.edges.weight.sum()),
            "frac_excitatory": (net.edges.sign > 0).mean(),
            "frac_inhibitory": (net.edges.sign < 0).mean()}


def trials(res, eye, outputs, n, rng):
    """A dot sweeping 20 degrees at a random place in the left or right field.

    Returns the output-neuron states at the end of each trial and the side.
    """
    states, side = [], []
    for k in range(n):
        s = 1 if k % 2 else -1
        start = s * rng.uniform(15, 100)
        elevation = rng.uniform(-30, 30)
        direction = rng.choice([-1, 1])
        res.reset()
        for t in range(STEPS):
            x = res.step(eye(eye.dot(start + direction * 20 * t / STEPS, elevation)))
        states.append(x[outputs].copy())
        side.append(s)
    return np.array(states), np.array(side, float)


def main():
    t0 = time.perf_counter()
    net = neuron_network()
    print(f"neuron network: {net.n:,} nodes, {len(net.edges):,} links "
          f"({time.perf_counter() - t0:.0f} s)")
    assert (net.n, len(net.edges)) == (134_181, 2_700_513), "differs from proposal"

    table = [sizes("neuron", 5, net),
             sizes("cell_type", 5, coarse_network(net, "cell_type")),
             sizes("region", 5, coarse_network(net, "region"))]
    table += [sizes("neuron", t, neuron_network(t)) for t in (1, 3, 10, 20)]
    sub = visual_to_motor(net)
    table.append(sizes("visual_to_motor", 5, sub))
    table = pd.DataFrame(table)
    table.to_csv(ROOT / "results" / "network_sizes.csv", index=False)
    print(table.to_string(index=False))

    outputs = np.flatnonzero(sub.nodes.super_class == "descending")
    eye = Eye(sub)
    print(f"descending neurons in subnetwork: {len(outputs)}; "
          f"eye inputs: {len(eye.index)}")

    figure, axis = plt.subplots(figsize=(9, 4.4))
    right = (sub.nodes.side.iloc[eye.index] == "right").to_numpy()
    for mask, colour, name in ((~right, "C1", "Left eye"), (right, "C0", "Right eye")):
        axis.scatter(eye.az[mask], eye.el[mask], s=4, c=colour, label=name)
    axis.axvline(0, color="0.5", lw=1, ls="--", zorder=0)
    axis.set(xlabel="Left  \u2190  horizontal viewing direction (0\u00b0 = straight ahead)  \u2192  Right",
             ylabel="Down  \u2190  vertical direction  \u2192  Up",
             title="Where each eye cell (L1, L2, L3) looks")
    axis.xaxis.set_major_formatter("{x:.0f}\u00b0")
    axis.yaxis.set_major_formatter("{x:.0f}\u00b0")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, markerscale=3)
    figure.tight_layout()
    figure.savefig(ROOT / "figures" / "eye_map.png", dpi=150)

    t0 = time.perf_counter()
    w_hat = normalise(sub.matrix())
    print(f"normalise + spectral radius: {time.perf_counter() - t0:.0f} s")

    res = Reservoir(w_hat)
    u = eye(eye.dot(30))
    t0 = time.perf_counter()
    for _ in range(100):
        res.step(u)
    per_step = (time.perf_counter() - t0) / 100
    print(f"one step: {per_step * 1000:.1f} ms")

    rng = np.random.default_rng(SEED)
    rows = []
    for gain in (1.0, 5.0):
        res = Reservoir(w_hat, gain=gain)
        x_train, y_train = trials(res, eye, outputs, 200, rng)
        x_test, y_test = trials(res, eye, outputs, 100, rng)
        readout = Readout().fit(x_train, y_train, penalty=10.0)
        accuracy = (np.sign(readout.predict(x_test)) == y_test).mean()
        size = np.abs(x_test)
        rows.append({"gain": gain, "accuracy": accuracy,
                     "median_abs_dn": np.median(size),
                     "p95_abs_dn": np.quantile(size, 0.95),
                     "max_abs_dn": size.max(),
                     "frac_dn_above_1e-3": (size.max(axis=0) > 1e-3).mean(),
                     "step_ms": per_step * 1000, "seed": SEED})
    smoke = pd.DataFrame(rows)
    smoke.to_csv(ROOT / "results" / "smoke_test.csv", index=False)
    print(smoke.to_string(index=False))


if __name__ == "__main__":
    main()
