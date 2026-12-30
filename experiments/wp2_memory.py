"""B4: memory capacity of the real wiring against the null-model ladder.

    .venv/bin/python experiments/wp2_memory.py run [seeds_per_family] [workers] [--relative]
    .venv/bin/python experiments/wp2_memory.py edge [workers] [--relative]
    .venv/bin/python experiments/wp2_memory.py report

The whole screen flickers: at every step it takes a random contrast u(t) in
[-1, 1]. A linear readout tries to recover u(t - k) for k = 1..K from the
network's state; the memory capacity is the sum over k of the held-out R^2
(Jaeger 2002). Readouts: the descending neurons (the WP2 main readout) and
all neurons.

Each readout picks its own rho and ridge penalty on validation episodes, and
is then scored once on separate test episodes. This differs from
experiments/wp2.py, where the all-neuron readout reuses the rho chosen for the
descending readout: here the question is how much memory the whole network
holds, so each readout is compared at its own best setting. The rho and
penalty grids are wider than in WP2 because the first run of this script
(15 Dec) put the real network at the top of both. Every rho is simulated once
with all neurons recorded; the descending readout uses its columns. Families
still improving at the top rho (on 16 Dec: the real network and N4, read from
all neurons) are then swept further by `edge`, up to rho 64, which updates
the results file.

The readout noise follows WP2 (absolute 1e-3) unless --relative is given
(REL_NOISE times each neuron's own spread on noise-free training episodes,
as in experiments/wp2_relative.py).

`run` is resumable: networks already in the results file are skipped.
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import wp2  # noqa: E402  (also puts src/ on the path)
from tasks.common import BURN_IN, Brain  # noqa: E402
from wp2_relative import REL_NOISE, column_std  # noqa: E402

K = 30                      # delays 1..K
STEPS, EVERY = 320, 2       # steps per episode; keep every 2nd step as a row
EPISODES = {"train": (24, 11), "valid": (8, 12), "test": (8, 13)}  # (episodes, seed)
RHOS = (0.1, 0.25, 0.5, 1, 2, 3, 4, 6)      # WP2's sweep plus 4 and 6
PENALTIES = tuple(10.0 ** k for k in range(8))  # 1 .. 1e7
READOUTS = ("descending", "all")
FAMILIES = ("N0", "N1", "N2", "N3", "N4")


def run_episodes(w, features, rho, split, noise):
    """Rows of readout features and their targets u(t-1..t-K) for one split.

    Rows are written into one preallocated array (time-major, then episode),
    so an all-neuron split (1.6 GB for training) is never held twice.
    """
    n, seed = EPISODES[split]
    rng = np.random.default_rng(seed)
    u = rng.uniform(-1, 1, (STEPS, n)).astype(np.float32)
    _, eye, _ = wp2.setup()
    brain = Brain(w, eye, features, n, np.random.default_rng(seed + 100),
                  rho, wp2.ALPHA, wp2.GAIN, noise)
    ones = np.ones((eye.B.shape[1], 1), np.float32)
    times = [t for t in range(BURN_IN + K, STEPS) if t % EVERY == 0]
    x, y = None, np.empty((len(times) * n, K), np.float32)
    for t in range(STEPS):
        seen = brain.step(ones * u[t][None, :])
        if t in times:
            if x is None:
                x = np.empty((len(times) * n, seen.shape[1]), np.float32)
            i = times.index(t) * n
            x[i:i + n] = seen
            y[i:i + n] = u[t - np.arange(1, K + 1)].T  # episodes x K
    return x, y


def standardise(x, mean, std):
    """In place: (x - mean) / std, column by column."""
    x -= mean
    x /= std
    return x


def fit(x, y, penalties=PENALTIES, chunk=8192):
    """Ridge readouts for all K targets at once, one weight matrix per penalty.

    Dual form. `x` (float32) is standardised in place, and the Gram matrix is
    summed block by block, so an all-neuron readout needs no float64 copy.
    Returns (mean, std, offset, [weights per penalty]).
    """
    mean = np.empty(x.shape[1], np.float32)
    std = np.empty(x.shape[1], np.float32)
    gram = np.zeros((len(x), len(x)))
    for c in range(0, x.shape[1], chunk):
        block = x[:, c:c + chunk]
        m = block.mean(axis=0, dtype=np.float64)
        s = block.std(axis=0, dtype=np.float64)
        s[s < 1e-12] = np.inf  # silent features get no weight
        mean[c:c + chunk], std[c:c + chunk] = m, s
        standardise(block, mean[c:c + chunk], std[c:c + chunk])
        gram += block @ block.T
    values, vectors = np.linalg.eigh(gram)
    values = np.clip(values, 0, None)
    offset = y.mean(axis=0)
    projected = vectors.T @ (y - offset)
    weights = [x.T @ (vectors @ (projected / (values[:, None] + p))).astype(np.float32)
               for p in penalties]
    return mean, std, offset, weights


def capacity(z, y, offset, weight):
    """Sum over delays of R^2 (each clipped at 0), and R^2 per delay; `z` standardised."""
    pred = z @ weight + offset
    r2 = 1 - ((pred - y) ** 2).sum(axis=0) / ((y - y.mean(axis=0)) ** 2).sum(axis=0)
    return float(np.clip(r2, 0, None).sum()), r2


def noise_for(w, rho, relative):
    """WP2's absolute readout noise, or REL_NOISE x each neuron's clean spread."""
    if not relative:
        return wp2.NOISE
    x, _ = run_episodes(w, None, rho, "train", 0.0)
    spread = column_std(x)
    del x
    floor = max(spread.max() * 1e-6, 1e-12)  # silent neurons: tiny noise, no signal
    return (REL_NOISE * np.maximum(spread, floor)).astype(np.float32)[:, None]


def columns(x, source, outputs):
    """The readout's features: a copy of the descending columns, or `x` itself."""
    return x[:, outputs] if source == "descending" else x


def evaluate(job, rhos=RHOS, readouts=READOUTS, w=None):
    """The readouts of one network; each picks its own rho and penalty.

    `w` is the scaled weight matrix of a network that wp2.weights does not know.
    """
    family, seed, relative = job
    _, _, outputs = wp2.setup()
    w = wp2.weights(family, seed) if w is None else w
    best = {source: None for source in readouts}
    sweep = {source: {} for source in readouts}
    noise = {}
    # READOUTS lists "descending" first: its columns are copied out of each
    # matrix before the all-neuron readout standardises that matrix in place.
    for rho in rhos:
        noise[rho] = noise_for(w, rho, relative)
        x, y = run_episodes(w, None, rho, "train", noise[rho])
        models = {}
        for source in readouts:
            models[source] = fit(columns(x, source, outputs), y)
        del x
        xv, yv = run_episodes(w, None, rho, "valid", noise[rho])
        for source in readouts:
            mean, std, offset, weights = models.pop(source)
            z = standardise(columns(xv, source, outputs), mean, std)
            scores = [capacity(z, yv, offset, wk)[0] for wk in weights]
            k = int(np.argmax(scores))
            sweep[source][f"valid_rho_{rho}"] = scores[k]
            if best[source] is None or scores[k] > best[source][0]:
                best[source] = (scores[k], rho, k, (mean, std, offset, weights[k]))
            del z, weights
        del xv

    rows = []
    for rho in sorted({b[1] for b in best.values()}):
        xt, yt = run_episodes(w, None, rho, "test", noise[rho])
        for source in readouts:
            valid_mc, chosen, k, (mean, std, offset, weight) = best[source]
            if chosen != rho:
                continue
            mc, r2 = capacity(standardise(columns(xt, source, outputs), mean, std),
                              yt, offset, weight)
            rows.append({"family": family, "seed": seed, "readout": source,
                         "relative_noise": relative, "rho": rho, "penalty": PENALTIES[k],
                         "valid_capacity": valid_mc, "test_capacity": mc,
                         **{f"r2_delay_{d + 1}": float(v) for d, v in enumerate(r2)},
                         **sweep[source]})
        del xt
    return rows


def results_path(relative):
    return ROOT / "results" / ("wp2_memory_relative.csv" if relative else "wp2_memory.csv")


def run(seeds=10, workers=5, relative=False):
    wp2.setup()
    out = results_path(relative)
    jobs = [("real", 0, relative)] + [(f, s, relative) for s in range(seeds) for f in FAMILIES]
    old = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=["family", "seed"])
    done = set(zip(old.family, old.seed))
    jobs = [j for j in jobs if (j[0], j[1]) not in done]
    print(f"{len(jobs)} networks to run, {len(done)} already done", flush=True)
    rows, start = old.to_dict("records"), time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(evaluate, j): j for j in jobs}
        for i, future in enumerate(as_completed(futures), 1):
            try:
                new = future.result()
            except Exception as error:  # report it and keep the other runs
                print("FAILED", futures[future], repr(error), flush=True)
                continue
            rows += new
            write(pd.DataFrame(rows), out)
            print(f"{i}/{len(jobs)} {futures[future][:2]} ({(time.perf_counter() - start) / 60:.0f} min): "
                  + "; ".join(f"{r['readout']} rho={r['rho']} MC={r['test_capacity']:.2f}" for r in new),
                  flush=True)


EXTRA_RHOS = (8, 12, 16, 24, 32, 48, 64)
DELAYS = [f"r2_delay_{k}" for k in range(1, K + 1)]


def write(data, path):
    """Write to a temporary file first, so a failed write never truncates the results."""
    tmp = path.with_suffix(".tmp")
    data.to_csv(tmp, index=False)
    tmp.replace(path)


def edge(workers=3, relative=False, extra=EXTRA_RHOS):
    """Extend the rho sweep where it stopped too early, and update the results file.

    A family is checked, for one readout, when any of its networks chose the
    top rho tried: the family is still improving there, so its other networks
    may gain too. Only the rhos in `extra` are simulated, because the results
    file already holds every readout's validation capacity at each rho tried.
    A readout moves to a new rho only if that rho's validation capacity beats
    its old best, which is the choice a full rerun with the wider sweep would
    make. Moved rows replace the old ones in the results file, and `rho_max`
    records the largest rho tried for every row.
    results/wp2_memory_edge[_relative].csv lists every readout checked.
    """
    path = results_path(relative)
    data = pd.read_csv(path)
    if "rho_max" not in data:
        data["rho_max"] = float(RHOS[-1])
    before = data.copy()
    at_top = data[(data.rho == data.rho_max) & (data.rho_max < max(extra))]
    groups = set(zip(at_top.readout, at_top.family))
    if not groups:
        print("no family chose the top rho tried", flush=True)
        return
    jobs = {}
    for readout, family, seed in zip(data.readout, data.family, data.seed):
        if (readout, family) in groups:
            jobs.setdefault((family, int(seed), relative), set()).add(readout)
    print(f"checking {len(jobs)} networks ({', '.join(f'{f} {r}' for r, f in sorted(groups))}) "
          f"at rho {', '.join(map(str, extra))}", flush=True)
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(evaluate, job, extra, tuple(r for r in READOUTS if r in wanted)): job
                   for job, wanted in jobs.items()}
        for future in as_completed(futures):
            family, seed, _ = futures[future]
            for new in future.result():
                i = data.index[(data.family == family) & (data.seed == seed)
                               & (data.readout == new["readout"])][0]
                old = data.loc[i].copy()
                moves = bool(new["valid_capacity"] > old.valid_capacity)
                sweep = {f"valid_rho_{r}": new[f"valid_rho_{r}"] for r in extra}
                rows.append({"family": family, "seed": seed, "readout": new["readout"],
                             "old_rho": old.rho, "old_valid": old.valid_capacity,
                             "old_test": old.test_capacity, **sweep,
                             "new_rho": new["rho"], "new_penalty": new["penalty"],
                             "new_valid": new["valid_capacity"],
                             "new_test": new["test_capacity"], "moves": moves})
                for column, value in sweep.items():
                    data.loc[i, column] = value
                data.loc[i, "rho_max"] = float(max(extra))
                if moves:
                    for column in ["rho", "penalty", "valid_capacity", "test_capacity", *DELAYS]:
                        data.loc[i, column] = new[column]
                print(f"{family} {seed} {new['readout']}: valid {old.valid_capacity:.2f} at rho "
                      f"{old.rho:g}, {new['valid_capacity']:.2f} at rho {new['rho']:g}"
                      + (f" -> moves, test {old.test_capacity:.2f} -> {new['test_capacity']:.2f}"
                         if moves else " -> stays"), flush=True)
    out = ROOT / "results" / ("wp2_memory_edge_relative.csv" if relative else "wp2_memory_edge.csv")
    write(pd.DataFrame(rows).sort_values(["readout", "family", "seed"]), out)
    write(data, path)
    print(f"wrote {out} and updated {path.name}")
    for readout in sorted({r for r, _ in groups}):
        means = pd.DataFrame({
            "before": before[before.readout == readout].groupby("family").test_capacity.mean(),
            "after": data[data.readout == readout].groupby("family").test_capacity.mean()})
        print(f"== {readout} readout: mean test capacity before and after the wider sweep")
        print(means.round(2).to_string())


def report():
    """Capacity per family, the delay bands it comes from, and grid-edge checks."""
    r2 = [f"r2_delay_{k}" for k in range(1, K + 1)]
    for relative in (False, True):
        path = results_path(relative)
        if not path.exists():
            continue
        data = pd.read_csv(path)
        clipped = data[r2].clip(lower=0)
        data["delays_1_5"] = clipped.iloc[:, :5].sum(axis=1)
        data["delays_6_15"] = clipped.iloc[:, 5:15].sum(axis=1)
        data["delays_16_30"] = clipped.iloc[:, 15:].sum(axis=1)
        data["best_delay"] = data[r2].to_numpy().argmax(axis=1) + 1
        table = data.groupby(["readout", "family"]).agg(
            networks=("test_capacity", "size"), capacity=("test_capacity", "mean"),
            low=("test_capacity", "min"), high=("test_capacity", "max"),
            delays_1_5=("delays_1_5", "mean"), delays_6_15=("delays_6_15", "mean"),
            delays_16_30=("delays_16_30", "mean"), best_delay=("best_delay", "median"))
        print(f"== {path.name}: memory capacity (sum of R^2 over {K} delays; higher is better)")
        print(table.round(2).to_string())
        tests = []
        for readout, block in data.groupby("readout"):
            real = block[block.family == "real"].test_capacity
            if real.empty:
                continue
            for family, group in block[block.family.isin(FAMILIES)].groupby("family"):
                x = group.test_capacity.to_numpy()
                t, _, p = wp2.crawford_howell(real.iloc[0], x)
                tests.append({"readout": readout, "family": family, "real": real.iloc[0],
                              "null_mean": x.mean(), "null_max": x.max(),
                              "nulls_above_real": int((x >= real.iloc[0]).sum()), "t": t, "p_t": p})
        if tests:
            tests = pd.DataFrame(tests)
            tests["p_t_holm"] = tests.groupby("readout").p_t.transform(wp2.holm)
            print("real network against each family: Crawford-Howell t-test, "
                  "Holm-corrected over the five families of each readout")
            print(tests.round({"real": 2, "null_mean": 2, "null_max": 2, "t": 2})
                  .to_string(index=False, float_format=lambda v: f"{v:.3g}"))
        rho_max = data["rho_max"] if "rho_max" in data else RHOS[-1]
        wider = data[rho_max > RHOS[-1]] if "rho_max" in data else data.iloc[:0]
        if len(wider):
            print(f"rho swept up to {wider.rho_max.max():g} (`edge`) for: "
                  + ", ".join(f"{f} {r}" for r, f in sorted(set(zip(wider.readout, wider.family)))))
        edge = data[(data.rho == rho_max) | data.penalty.isin([PENALTIES[0], PENALTIES[-1]])]
        print(f"networks at the edge of the rho or penalty grid: {len(edge)} of {len(data)}")
        if len(edge):
            print(edge[["readout", "family", "seed", "rho", "penalty"]].to_string(index=False))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    command = args[0] if args else "report"
    if command == "run":
        run(*(int(a) for a in args[1:3]), relative="--relative" in sys.argv)
    elif command == "edge":
        edge(*(int(a) for a in args[1:2]), relative="--relative" in sys.argv)
    else:
        report()
