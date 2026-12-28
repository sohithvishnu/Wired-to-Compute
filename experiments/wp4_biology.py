"""WP4: two more tests of the untrained wiring against known fly biology.

    .venv/bin/python experiments/wp4_biology.py run [nulls_per_family] [workers]
    .venv/bin/python experiments/wp4_biology.py report

As in wp4_innate.py nothing is trained: the activity of named neurons is read
directly and compared with what recordings in real flies have shown. The
predictions were written down first (notes/wp3_wp4_plan.md, items 17 and 18).

1. Escape direction. A dark disc expands at 10-150 degrees on a neuron's own
   side. In real flies DNp02 answers more to threats from the front, DNp11 to
   threats from behind, and DNp01 and DNp04 have no preference (Dombrovski et
   al. 2023). Index: (front - rear) / (front + rear) of the peak responses.
2. Motion detectors. Stripes move in four directions. In real flies the types
   T4a and T5a prefer front-to-back motion, b back-to-front, c upward and d
   downward (Maisak et al. 2013). The model is close to linear, so the average
   response to moving stripes carries no direction; what can differ is how
   strongly a cell's activity swings with the stripes. That amplitude is used.

BRAIN=male runs the same on the male brain.

Outputs: results/wp4_direction.csv (peak response of the four escape types by
disc position), wp4_escape_ranks.csv (rank of every named descending type for
the looming disc), wp4_motion.csv (amplitude of T4 and T5 types by direction)
and, for the real network, wp4_lc4.csv (where each LC4 cell looks, traced from
the wiring, and its synapses onto the four escape types).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import wp2  # noqa: E402  (also puts src/ on the path)
from eye import column_directions  # noqa: E402
from wp4_innate import HOLD, looming_radius, respond, run_all  # noqa: E402

RHO, RHOS = 1.0, (0.5, 1.0, 2.0)
AZIMUTHS = np.arange(10.0, 151.0, 20.0)      # degrees on a neuron's own side
FRONT = AZIMUTHS < 80
ESCAPE = ("DNp01", "DNp02", "DNp04", "DNp11")
EXPECTED = {"DNp02": "front", "DNp11": "rear"}
KNOWN_ESCAPE = ESCAPE + ("DNp06",)           # LC4 targets named in Dombrovski et al.
DIRECTIONS = ("front-to-back", "back-to-front", "up", "down")
PREFERS = dict(zip("abcd", DIRECTIONS))
OPPOSITE = dict(zip(DIRECTIONS, ("back-to-front", "front-to-back", "down", "up")))
WAVELENGTH = 30.0                            # degrees per stripe pair
PERIODS = (10, 20, 40)                       # steps per stripe pair passing by
PERIOD = 20                                  # headline, fixed in advance
MOTION_STEPS, SCORED = 120, 80               # the scored part holds whole periods


def disc_peaks(w, rho, eye, features):
    """Peak response of `features` to a disc looming at each signed azimuth."""
    signed = np.concatenate([-AZIMUTHS, AZIMUTHS])
    radius = looming_radius()

    def inputs():
        for t in range(HOLD):
            yield -(eye.B @ np.stack([eye.dot(a, 10.0, radius[t]).ravel() for a in signed], axis=1))

    peak = respond(w, rho, inputs(), features).max(axis=0)
    return peak[:, :len(AZIMUTHS)], peak[:, len(AZIMUTHS):]  # disc on the left, on the right


def stripes(eye):
    """Drive of stripes moving right, left, up and down at every speed."""
    az, el = np.meshgrid(eye.azimuth, eye.elevation)
    for t in range(MOTION_STEPS):
        screens = []
        for period in PERIODS:
            shift = t / period
            for position, sign in ((az, 1), (az, -1), (el, 1), (el, -1)):
                screens.append(0.5 + 0.5 * np.cos(2 * np.pi * (position / WAVELENGTH - sign * shift)).ravel())
        yield eye.B @ np.stack(screens, axis=1).astype(np.float32)


def motion(w, rho, eye, cells, side):
    """Amplitude of each cell's swing with the stripes: cells x speeds x DIRECTIONS."""
    activity = respond(w, rho, stripes(eye), cells)[-SCORED:]
    t = np.arange(MOTION_STEPS - SCORED, MOTION_STEPS)
    amplitude = np.empty((len(cells), len(PERIODS), 4))
    for p, period in enumerate(PERIODS):
        wave = np.exp(-2j * np.pi * t / period)
        block = activity[:, :, 4 * p:4 * p + 4]
        amplitude[:, p] = 2 / SCORED * np.abs(np.tensordot(wave, block, axes=(0, 0)))
    # rightward motion runs front to back for the right eye, back to front for the left
    left = side == "left"
    amplitude[left] = amplitude[left][:, :, [1, 0, 2, 3]]
    return amplitude


def looks_at(net, cells):
    """Where each cell looks, from the wiring alone: azimuth on its own side, elevation.

    The centre of the medulla columns (Mi1 neurons) that feed it through one
    neuron in between, each column weighted by the share of input it gives.
    Only columns of the cell's own side count.
    """
    index, azimuth, elevation = column_directions(net, ("Mi1",))
    w = net.matrix(signed=False)
    share = (sparse.diags(1 / np.maximum(np.asarray(w.sum(axis=1)).ravel(), 1)) @ w).tocsr()
    field = (share[cells] @ share[:, index]).toarray()
    side = net.nodes.side.to_numpy()
    field *= side[index][None, :] == side[cells][:, None]
    total = np.where(field.sum(axis=1) > 0, field.sum(axis=1), np.nan)
    towards = np.where(side[cells] == "right", 1, -1)  # own side counts as positive
    return towards * (field @ azimuth) / total, (field @ elevation) / total


def lc4_table(net):
    """Where each LC4 cell looks and how many synapses it gives each escape type."""
    nodes, table = net.nodes, {}
    cells = np.flatnonzero(nodes.cell_type == "LC4")
    side = nodes.side.to_numpy()[cells]
    count = net.matrix(signed=False)
    for name in ESCAPE:
        target = {s: np.flatnonzero((nodes.cell_type == name) & (nodes.side == s))[0] for s in ("left", "right")}
        table[name] = [count[target[s], c] for c, s in zip(cells, side)]
    azimuth, elevation = looks_at(net, cells)
    return pd.DataFrame({"root_id": nodes.root_id.to_numpy()[cells], "side": side,
                         "azimuth": azimuth, "elevation": elevation} | table)


def evaluate(job):
    family, seed = job
    net, eye, outputs = wp2.setup()
    nodes = net.nodes
    w = wp2.weights(family, seed)
    named = nodes.cell_type.fillna(nodes.hemibrain_type).to_numpy()
    out_side, out_type = nodes.side.to_numpy()[outputs], named[outputs]
    detectors = np.flatnonzero(nodes.cell_type.str.fullmatch(r"T[45][abcd]").fillna(False))
    direction, ranks, motions = [], [], []
    key = {"family": family, "seed": seed}
    for rho in RHOS:
        left, right = disc_peaks(w, rho, eye, outputs)
        own = np.where((out_side == "left")[:, None], left, right)
        for name in ESCAPE:
            for azimuth, value in zip(AZIMUTHS, own[out_type == name].mean(axis=0)):
                direction.append(key | {"rho": rho, "neuron": name, "azimuth": azimuth, "peak": value})
        # rank of every descending type for a disc at 50 degrees on its own side
        at = own[:, AZIMUTHS == 50][:, 0]
        rank = at.argsort().argsort() / (len(at) - 1)
        for name, group in pd.Series(rank).groupby(out_type):
            if name in KNOWN_ESCAPE or family == "real":
                ranks.append(key | {"rho": rho, "neuron": name, "rank": group.mean()})
        swing = motion(w, rho, eye, detectors, nodes.side.to_numpy()[detectors])
        for name in sorted(set(named[detectors])):
            mean = swing[named[detectors] == name].mean(axis=0)
            for p, period in enumerate(PERIODS):
                motions.append(key | {"rho": rho, "type": name, "period": period}
                               | dict(zip(DIRECTIONS, mean[p])))
    if family == "real":
        lc4_table(net).to_csv(wp2.OUT / "wp4_lc4.csv", index=False)
    d = pd.DataFrame(direction)
    index = front_rear(d[d.rho == RHO]).loc[(family, seed)]
    m = direction_scores(pd.DataFrame(motions).query("rho == @RHO and period == @PERIOD"))
    note = (", ".join(f"{n} {index[n]:+.2f}" for n in ESCAPE)
            + f"; {int(m.best.sum())}/8 types prefer their direction, {int((m.selectivity > 0).sum())}/8 over the opposite")
    return (direction, ranks, motions), note


def front_rear(direction):
    """(front - rear) / (front + rear) for every network and escape type."""
    front = direction.azimuth.isin(AZIMUTHS[FRONT])
    keys = ["family", "seed", "neuron"]
    f = direction[front].groupby(keys).peak.mean()
    r = direction[~front].groupby(keys).peak.mean()
    return ((f - r) / (f + r)).unstack()


def direction_scores(motion_rows):
    """For every type: is its known direction the strongest, and by how much over the opposite?"""
    rows = []
    for _, r in motion_rows.iterrows():
        known = PREFERS[r["type"][-1]]
        values = r[list(DIRECTIONS)].astype(float)
        rows.append({"family": r.family, "seed": r.seed, "type": r["type"], "best": values.idxmax() == known,
                     "selectivity": (r[known] - r[OPPOSITE[known]]) / (r[known] + r[OPPOSITE[known]]),
                     "strength": values.mean()})
    return pd.DataFrame(rows)


def rank_p(real, nulls):
    """One-sided: share of networks, the real one included, at least as extreme."""
    nulls = np.asarray(nulls)
    return (1 + (nulls >= real).sum()) / (1 + len(nulls))


def report():
    direction = pd.read_csv(wp2.OUT / "wp4_direction.csv")
    ranks = pd.read_csv(wp2.OUT / "wp4_escape_ranks.csv")
    motions = pd.read_csv(wp2.OUT / "wp4_motion.csv")
    for rho in RHOS:
        index = front_rear(direction[direction.rho == rho])
        gap = index.DNp02 - index.DNp11
        nulls = gap.drop("real")
        print(f"rho {rho}: front-rear index of the real network " + ", ".join(
            f"{n} {index.loc[('real', 0), n]:+.3f}" for n in ESCAPE))
        print(f"  DNp02 minus DNp11: real {gap['real'].iloc[0]:+.3f}, nulls {nulls.mean():+.3f} "
              f"[{nulls.min():+.2f}, {nulls.max():+.2f}], one-sided rank p {rank_p(gap['real'].iloc[0], nulls):.3f}")
        by_network = ranks[(ranks.rho == rho) & ranks.neuron.isin(KNOWN_ESCAPE)].groupby(["family", "seed"])["rank"].mean()
        nulls = by_network.drop("real")
        print(f"  mean rank of the {len(KNOWN_ESCAPE)} known LC4 targets: real {by_network['real'].iloc[0]:.3f}, "
              f"nulls {nulls.mean():.3f} (best {nulls.max():.3f}), p {rank_p(by_network['real'].iloc[0], nulls):.3f}")
        for period in PERIODS:
            s = direction_scores(motions[(motions.rho == rho) & (motions.period == period)])
            best = s.groupby(["family", "seed"]).best.sum()
            over = s.groupby(["family", "seed"]).selectivity.mean()
            print(f"  stripes, period {period}: real {best['real'].iloc[0]}/8 types prefer their direction "
                  f"(nulls {best.drop('real').mean():.1f}), mean selectivity over the opposite "
                  f"{over['real'].iloc[0]:+.3f} (nulls {over.drop('real').mean():+.3f} "
                  f"[{over.drop('real').min():+.3f}, {over.drop('real').max():+.3f}]), "
                  f"p {rank_p(over['real'].iloc[0], over.drop('real')):.3f}")
    s = direction_scores(motions[(motions.rho == RHO) & (motions.period == PERIOD) & (motions.family == "real")])
    print(s.drop(columns=["family", "seed"]).round(3).to_string(index=False))
    lc4 = pd.read_csv(wp2.OUT / "wp4_lc4.csv")
    print("LC4 cells: Spearman correlation of viewing azimuth with synapses (positive: more from behind)")
    for name in ESCAPE:
        r = stats.spearmanr(lc4.azimuth, lc4[name])
        print(f"  {name}: {r.statistic:+.2f} (p {r.pvalue:.1g}), {int(lc4[name].sum())} synapses")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command == "run":
        nulls, workers = (int(a) for a in (sys.argv[2:4] + ["10", "8"][len(sys.argv[2:4]):]))
        run_all(evaluate, ("wp4_direction.csv", "wp4_escape_ranks.csv", "wp4_motion.csv"), nulls, workers)
    else:
        report()
