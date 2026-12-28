"""WP4: what does the wiring do with no training at all?

    .venv/bin/python experiments/wp4_innate.py run [nulls_per_family] [workers]    # parts 1, 3
    .venv/bin/python experiments/wp4_innate.py steer [nulls_per_family] [workers]  # parts 2, 4
    .venv/bin/python experiments/wp4_innate.py report

WP2 trains a readout, and a trained readout can use almost any network. Here
nothing is trained. The activity of known descending neurons is read directly
and compared with what is known from experiments, on the real network and on
the null ladder. The predictions were written down first, in
notes/wp3_wp4_plan.md.

1. Tuning. A dark vertical bar stands at one of 30 positions. Is DNa02, which
   drives turns towards its own side, more active on the bar's side? Do left
   and right partners respond as mirror images of each other?
2. Steering with a fixed rule: turn towards the side whose neuron is more
   active, with DNa02 alone or with every left-right pair voting. Scored on
   the WP2 test episodes three times: with nothing fitted, with one fitted
   number (how hard to turn), and with the sign fitted as well, which is the
   fair chance for a null network.
3. Escape. Does an expanding dark disc drive DNp01, the giant fibre, more than
   other descending neurons? Does that depend on LPLC2 and LC4, the looming
   detectors that feed it?
4. For comparison, a trained bar readout: how large are its weights on the
   steering neurons, and do left and right have opposite signs?

Polarity: light hyperpolarises L1-L3, so a dark object drives them up. The
model is odd (flipping the input flips all activity), so a bright bar would
give exactly the opposite activity.

Outputs: results/wp4_innate.csv (one row per network and rho),
results/wp4_tuning.csv (tuning curves of the key neurons),
results/wp4_escape_top.csv (every descending neuron's response to the disc,
real network), results/wp4_steering.csv (one row per network) and
results/wp4_innate_summary.csv. `run` and `steer` are resumable.
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import wp2  # noqa: E402  (also puts src/ on the path)
from reservoir import ridge_path  # noqa: E402
from tasks import bar  # noqa: E402
from tasks.common import BURN_IN, Brain, tile  # noqa: E402

RESULTS, TUNING, STEER = "wp4_innate.csv", "wp4_tuning.csv", "wp4_steering.csv"
TOP, SUMMARY = "wp4_escape_top.csv", "wp4_innate_summary.csv"
RHO = 1.0                 # headline setting, fixed in advance
RHOS = (0.5, 1.0, 2.0)    # the others show whether it matters
ANGLES = np.arange(-145.0, 150.0, 10.0)  # bar positions, symmetric around 0
HOLD = 60                 # steps each stimulus lasts
REL_NOISE = 0.1           # as in wp2_relative.py
STEERING = ("DNa02", "DNa01", "DNae001")  # DNae001 is what the hemibrain calls DNa01
ESCAPE, LOOMING = "DNp01", ("LPLC2", "LC4")
RANDOM_SETS = 20          # random lesions to compare the looming lesion with
STRENGTHS = (0.1, 0.3, 1.0)  # how hard the fixed rule turns; 1 is the unfitted rule
TRAIN_WORLDS = (2, 12, 22)  # training episodes for the trained readouts


def partners(net):
    """Descending types with exactly one left and one right neuron."""
    d = net.nodes[net.nodes.super_class == "descending"]
    label = d.cell_type.fillna(d.hemibrain_type)
    table = {}
    for name, group in d.groupby(label):
        left, right = group.index[group.side == "left"], group.index[group.side == "right"]
        if len(left) == len(right) == 1:
            table[name] = (left[0], right[0])
    return pd.DataFrame.from_dict(table, orient="index", columns=["left", "right"]).sort_index()


def respond(w, rho, inputs, features, gate=None):
    """Noise-free activity of `features` (steps x features x episodes).

    `inputs` yields the drive (neurons x episodes) of every step. Where `gate`
    is 0 a neuron is silenced: it sends nothing.
    """
    scaled = (rho * w).astype(np.float32)
    x, out = None, []
    for u in inputs:
        x = np.zeros_like(u) if x is None else x
        sent = x if gate is None else x * gate
        x = (1 - wp2.ALPHA) * x + wp2.ALPHA * np.tanh(scaled @ sent + wp2.GAIN * u)
        out.append(x[features])
    return np.stack(out)


def correlation(a, b):
    """Pearson r along the last axis; nan where a row does not vary."""
    a, b = a - a.mean(-1, keepdims=True), b - b.mean(-1, keepdims=True)
    size = np.sqrt((a**2).sum(-1) * (b**2).sum(-1))
    return np.divide((a * b).sum(-1), size, out=np.full(np.shape(size), np.nan), where=size > 0)


# ------------------------------------------------------------ 1. tuning

def tuning(w, rho, eye, neurons):
    """Mean response of every neuron to a standing dark bar (neurons x angles)."""
    drive = -(eye.B @ bar.screens(eye, ANGLES))  # dark: the opposite of a bright bar
    return respond(w, rho, (drive for _ in range(HOLD)), neurons)[BURN_IN:].mean(axis=0)


# ------------------------------------------------ 2. steering with a rule

def steer(w, eye, pairs, left, right):
    """Mean |angle| on the WP2 test episodes under each untrained rule.

    A rule adds up right minus left over its pairs, each divided by its own
    size over the bar positions; the sum is scaled the same way, so one unit
    is a typical response, and strength 1 turns fully at one unit. `left` and
    `right` are the tuning curves.
    """
    task = wp2.TASKS["bar"]
    difference = right - left
    size = np.sqrt((difference**2).mean(axis=1))
    scale = np.divide(1, size, out=np.zeros_like(size), where=size > 0)
    members = {"DNa02": np.flatnonzero(pairs.index == "DNa02"), "all pairs": np.arange(len(pairs))}
    features = np.concatenate([pairs.right, pairs.left])
    spread = np.concatenate([right.std(axis=1), left.std(axis=1)])
    noise = (REL_NOISE * np.maximum(spread, 1e-12)).astype(np.float32)[:, None]
    dark = SimpleNamespace(B=-eye.B)

    def score(split, rows, strengths):
        """Error of one rule at each signed strength (strengths x episodes)."""
        total = np.sqrt(((scale[rows, None] * difference[rows]).sum(axis=0) ** 2).mean())
        count, k = getattr(task, split)[0], len(strengths)
        brain = Brain(w, dark, features, count * k, np.random.default_rng(wp2.SEEDS[f"{split}_brain"]),
                      RHO, wp2.ALPHA, wp2.GAIN, noise)
        factor = np.repeat(strengths, count) / max(total, 1e-12)

        def policy(seen, angle):
            votes = (seen[:, rows] - seen[:, len(pairs) + rows]) * scale[rows]
            return factor * votes.sum(axis=1)

        return bar.run(brain, eye, tile(task.episodes(split), k), policy)["error"].reshape(k, count)

    row = {}
    for rule, rows in members.items():
        signed = np.array(STRENGTHS + tuple(-s for s in STRENGTHS))
        valid = np.concatenate([score("valid", rows, half).mean(axis=1)
                                for half in np.split(signed, 2)])
        towards = signed[:len(STRENGTHS)][valid[:len(STRENGTHS)].argmin()]
        best = signed[valid.argmin()]
        tried = sorted({1.0, towards, best})
        error = {s: score("test", rows, [s])[0] for s in tried}
        for name, strength in (("unfitted", 1.0), ("strength fitted", towards),
                               ("strength and sign fitted", best)):
            row[f"{rule}, {name}"] = error[strength].mean()
        row |= {f"{rule}, chosen towards": towards, f"{rule}, chosen any": best}
        row |= {f"{rule}, strength fitted, ep{i}": e for i, e in enumerate(error[towards])}
    return row


# ------------------------------------------------------------- 3. escape

def looming_radius(steps=HOLD, impact=40, size=4.0, largest=45.0):
    """Angular radius of an object approaching at constant speed, then held."""
    left = np.maximum(impact - np.arange(steps), 1e-6)
    return np.minimum(np.degrees(np.arctan(size / left)), largest)


def disc_inputs(eye, names):
    """Drive for each named stimulus, step by step (neurons x stimuli)."""
    radius = looming_radius()
    active = radius < radius.max()
    receding = np.concatenate([radius[active][::-1], np.full((~active).sum(), radius[0])])
    for t in range(HOLD):
        screens = []
        for name in names:
            kind, side = name.split()
            azimuth = {"left": -50.0, "right": 50.0, "both": 0.0}[side]
            if kind == "loom":
                screen = eye.dot(azimuth, 10.0, radius[t])
            elif kind == "recede":
                screen = eye.dot(azimuth, 10.0, receding[t])
            elif kind == "small":
                screen = eye.dot(azimuth, 10.0, 10.0)
            else:  # dim: the looming disc's darkness spread evenly over the screen
                screen = np.full(eye.shape, eye.dot(50.0, 10.0, radius[t]).mean(), np.float32)
            screens.append(screen.ravel())
        yield -(eye.B @ np.stack(screens, axis=1))


def escape(w, rho, net, eye, outputs, seed):
    """Peak response of DNp01 to discs, its rank, and what the detectors add."""
    nodes = net.nodes
    fibre = {s: np.flatnonzero((nodes.cell_type == ESCAPE) & (nodes.side == s))[0]
             for s in ("left", "right")}
    names = [f"{kind} {side}" for kind in ("loom", "recede", "small") for side in ("left", "right")]
    names.append("dim both")
    peak = respond(w, rho, disc_inputs(eye, names), outputs).max(axis=0)  # outputs x stimuli
    at = {s: np.searchsorted(outputs, i) for s, i in fibre.items()}
    everyone = pd.DataFrame(peak, columns=names).assign(
        neuron=nodes.cell_type.fillna(nodes.hemibrain_type).to_numpy()[outputs],
        side=nodes.side.to_numpy()[outputs])
    row = {}
    for kind in ("loom", "recede", "small"):
        own = [peak[at[s], names.index(f"{kind} {s}")] for s in at]
        rank = [(peak[:, names.index(f"{kind} {s}")] < peak[at[s], names.index(f"{kind} {s}")]).mean()
                for s in at]
        other = [peak[at[s], names.index(f"{kind} {o}")] for s, o in (("left", "right"), ("right", "left"))]
        row |= {f"{kind}_peak": np.mean(own), f"{kind}_rank": np.mean(rank),
                f"{kind}_other_side": np.mean(other)}
    row["dim_peak"] = np.mean([peak[at[s], -1] for s in at])

    # silence the looming detectors, or as many other visual projection neurons
    rng = np.random.default_rng(seed + 1000)
    detectors = np.flatnonzero(nodes.cell_type.isin(LOOMING))
    pool = np.flatnonzero((nodes.super_class == "visual_projection") & ~nodes.cell_type.isin(LOOMING))
    sets = [np.empty(0, int), detectors] + [np.flatnonzero(nodes.cell_type == t) for t in LOOMING]
    sets += [rng.choice(pool, len(detectors), replace=False) for _ in range(RANDOM_SETS)]
    gate = np.ones((net.n, 2 * len(sets)), np.float32)
    for k, silenced in enumerate(sets):
        gate[silenced, 2 * k:2 * k + 2] = 0
    peak = respond(w, rho, (np.tile(u, (1, len(sets))) for u in disc_inputs(eye, ["loom left", "loom right"])),
                   np.array([fibre["left"], fibre["right"]]), gate).max(axis=0)
    own = np.array([(peak[0, 2 * k] + peak[1, 2 * k + 1]) / 2 for k in range(len(sets))])
    left_over = own / own[0]
    row |= {"loom_without_detectors": left_over[1], "loom_without_LPLC2": left_over[2],
            "loom_without_LC4": left_over[3], "loom_without_random_mean": left_over[4:].mean(),
            "loom_without_random_min": left_over[4:].min()}
    return row, everyone


# ----------------------------------------------------- 4. trained weights

def trained_weights(w, eye, outputs, pairs):
    """Where the trained bar readout puts its weight (mean over training sets)."""
    dark = SimpleNamespace(B=-eye.B)
    episodes, steps = wp2.TASKS["bar"].train
    weight = 0
    noise = 0.0
    for k, world in enumerate((TRAIN_WORLDS[0],) + TRAIN_WORLDS):
        brain = Brain(w, dark, outputs, episodes, np.random.default_rng(wp2.SEEDS["train_brain"] + k),
                      RHO, wp2.ALPHA, wp2.GAIN, noise)
        x, y = bar.collect(brain, eye, episodes, steps, np.random.default_rng(world))
        if k == 0:  # first pass, noise-free: how much noise each neuron gets
            noise = (REL_NOISE * np.maximum(x.std(axis=0), 1e-12)).astype(np.float32)[:, None]
            continue
        weight = weight + ridge_path(x, y, [10.0], inplace=True)[0].weight / len(TRAIN_WORLDS)
    rank = np.abs(weight).argsort().argsort() / (len(weight) - 1)
    row = {}
    for name in STEERING:
        left, right = np.searchsorted(outputs, pairs.loc[name].to_numpy())
        row |= {f"{name}_weight_rank": (rank[left] + rank[right]) / 2,
                f"{name}_weight_left": weight[left], f"{name}_weight_right": weight[right]}
    return row


# ------------------------------------------------------------------ runs

def evaluate(job):
    """Parts 1 and 3 for one network, at every rho."""
    family, seed = job
    net, eye, outputs = wp2.setup()
    pairs = partners(net)
    w = wp2.weights(family, seed)
    target = bar.ideal(ANGLES)
    rows, curves = [], []
    for rho in RHOS:
        response = tuning(w, rho, eye, np.concatenate([pairs.left, pairs.right]))
        left, right = response[:len(pairs)], response[len(pairs):]
        difference = right - left
        index = correlation(difference, target[None])
        mirror = correlation(right, left[:, ::-1])
        size = np.sqrt((difference**2).mean(axis=1, keepdims=True))
        votes = np.divide(difference, size, out=np.zeros_like(difference), where=size > 0)
        row = {"family": family, "seed": seed, "rho": rho,
               "mirror_median": np.nanmedian(mirror),
               "pairs_towards_bar": np.nanmean(index > 0),
               "index_all_pairs": float(correlation(votes.mean(axis=0), target))}
        for name in STEERING:
            k = pairs.index.get_loc(name)
            row |= {f"index_{name}": index[k], f"mirror_{name}": mirror[k],
                    f"index_rank_{name}": np.nanmean(index < index[k])}
            curves += [{"family": family, "seed": seed, "rho": rho, "neuron": name,
                        "angle": a, "left": left[k, i], "right": right[k, i]}
                       for i, a in enumerate(ANGLES)]
        looming, everyone = escape(w, rho, net, eye, outputs, seed)
        rows.append(row | looming)
        if family == "real" and rho == RHO:
            everyone.to_csv(wp2.OUT / TOP, index=False)
    r = rows[RHOS.index(RHO)]
    note = (f"DNa02 index {r['index_DNa02']:+.2f}, mirror {r['mirror_median']:+.2f}, DNp01 loom rank "
            f"{r['loom_rank']:.2f}, left without detectors {r['loom_without_detectors']:.2f}")
    return (rows, curves), note


def evaluate_steering(job):
    """Parts 2 and 4 for one network, at the headline rho."""
    family, seed = job
    net, eye, outputs = wp2.setup()
    pairs = partners(net)
    w = wp2.weights(family, seed)
    response = tuning(w, RHO, eye, np.concatenate([pairs.left, pairs.right]))
    row = {"family": family, "seed": seed}
    row |= steer(w, eye, pairs, response[:len(pairs)], response[len(pairs):])
    row |= trained_weights(w, eye, outputs, pairs)
    note = "; ".join(f"{k} {v:.0f}" for k, v in row.items() if k.endswith("fitted"))
    return ([row],), note


def run_all(function, files, nulls, workers):
    """Every network through `function`; networks already in the first file are skipped."""
    wp2.setup()
    paths = [wp2.OUT / f for f in files]
    kept = [pd.read_csv(p).to_dict("records") if p.exists() else [] for p in paths]
    done = {(r["family"], r["seed"]) for r in kept[0]}
    jobs = [("real", 0)] + [(f, s) for s in range(nulls) for f in wp2.FAMILIES]
    jobs = [j for j in jobs if j not in done]
    print(f"{len(jobs)} networks to run, {len(done)} already done", flush=True)
    start = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(function, j): j for j in jobs}
        for k, future in enumerate(as_completed(futures), 1):
            try:
                tables, note = future.result()
            except Exception as error:  # report it and keep the other runs
                print("FAILED", futures[future], repr(error), flush=True)
                continue
            for records, path, extra in zip(kept, paths, tables):
                records += extra
                wp2.save_table(records, path)
            minutes = (time.perf_counter() - start) / 60
            print(f"{k}/{len(jobs)} {futures[future]} ({minutes:.1f} min): {note}", flush=True)


STATISTICS = {
    "index_DNa02": "DNa02 follows the bar's side (r)",
    "index_DNa01": "DNa01 follows the bar's side (r)",
    "index_DNae001": "DNae001 follows the bar's side (r)",
    "pairs_towards_bar": "share of pairs more active on the bar's side",
    "index_all_pairs": "all pairs together follow the bar's side (r)",
    "mirror_median": "left-right mirror symmetry (median r)",
    "loom_rank": "DNp01's rank among descending neurons, looming disc",
    "small_rank": "DNp01's rank, small standing disc",
    "loom_without_detectors": "DNp01's looming response left without LPLC2 and LC4",
    "loom_without_random_mean": "same, without as many random projection neurons",
}
for _rule in ("DNa02", "all pairs"):
    for _fit in ("unfitted", "strength fitted", "strength and sign fitted"):
        STATISTICS[f"{_rule}, {_fit}"] = f"steering error of the fixed rule: {_rule}, {_fit} (degrees)"
STATISTICS |= {f"{_n}_weight_rank": f"rank of {_n}'s trained weight" for _n in STEERING}


def compare(block, rho):
    """The real network against each null family, for every statistic in `block`."""
    real, rows = block[block.family == "real"].iloc[0], []
    for column, label in STATISTICS.items():
        if column not in block or pd.isna(real[column]):
            continue
        tested = []
        for family, group in block[block.family != "real"].groupby("family"):
            x = group[column].dropna().to_numpy()
            t, _, p = wp2.crawford_howell(real[column], x)
            tested.append({"rho": rho, "statistic": column, "label": label, "real": real[column],
                           "family": family, "networks": len(x), "null_mean": x.mean(),
                           "null_min": x.min(), "null_max": x.max(), "t": t, "p": p})
        for r, p in zip(tested, wp2.holm([np.nan_to_num(r["p"], nan=1.0) for r in tested])):
            rows.append(r | {"p_holm": p})
    return rows


def report():
    results, rows = wp2.OUT, []
    for rho, block in pd.read_csv(results / RESULTS).groupby("rho"):
        rows += compare(block, rho)
    if (results / STEER).exists():
        rows += compare(pd.read_csv(results / STEER), RHO)
    summary = pd.DataFrame(rows)
    summary.to_csv(results / SUMMARY, index=False)
    for rho, part in summary.groupby("rho"):
        table = part.pivot(index="statistic", columns="family", values="null_mean")
        table.insert(0, "real", part.groupby("statistic").real.first())
        p = part.pivot(index="statistic", columns="family", values="p_holm").add_prefix("p_")
        print(f"rho {rho}")
        with pd.option_context("display.width", 220, "display.float_format", "{:.2g}".format):
            print(table.join(p).loc[[s for s in STATISTICS if s in table.index]].to_string(), "\n")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    nulls, workers = (int(a) for a in (sys.argv[2:4] + ["10", "8"][len(sys.argv[2:4]):]))
    if command == "run":
        run_all(evaluate, (RESULTS, TUNING), nulls, workers)
    elif command == "steer":
        run_all(evaluate_steering, (STEER,), nulls, workers)
    else:
        report()
