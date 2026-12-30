"""One readout, two brains: train it on the female, let it steer the male, and the other way round.

    .venv/bin/python experiments/wp4_transplant.py run [n1_copies] [workers]
    .venv/bin/python experiments/wp4_transplant.py explore [workers]
    .venv/bin/python experiments/wp4_transplant.py second [workers]
    .venv/bin/python experiments/wp4_transplant.py report

The female (FlyWire) and the male (male CNS) brain share about 430 types of
descending neurons that have a left and a right member in both. The readout
sees one number per type and side: the mean activity of its neurons. That is
the only thing the two brains have in common; no single neuron is matched. A
readout trained on one brain is then used in the other without any training
there. If the wiring that matters is laid down by cell type, it must still
steer.

Conditions, all on the WP2 bar task with relative readout noise:

own              trained and tested in the same brain (the yardstick)
transplanted     trained in one brain, tested in the other; the receiving brain
                 only scales its own activity (mean and spread of every number
                 while it watches a bar), for which no answers are needed
not rescaled     the same with the scale of the donor brain
names shuffled   transplanted, but the types are given wrong names (20 draws)
sides exchanged  transplanted, but left and right are exchanged
N1 receiver      transplanted into N1 copies of the receiving brain

Recurrent strength and penalty are chosen on the donor alone.

Tuning: with no readout at all, do the shared types answer a standing dark bar
alike in both brains (correlation over 30 positions, wp4_innate.py)?
Predictions: notes/wp3_wp4_plan.md, items 45-47.

The transplant failed, so `explore` asks why. These three tests were thought up
after seeing the result and have no predictions:

every setting    the transplant at every recurrent strength and penalty
across the       the readout goes to the other half of the same brain: left and
midline          right types trade places and the turn changes sign
trained on both  one readout learns from both brains at once, with the right
                 names or with the male's types given wrong names (8 draws). If
                 right names steer better, the brains share a code after all.

What `explore` found became a plan with predictions (items 63 and 64), `second`:
the readout is chosen on the donor alone, by how well it still steers after
moving to the other half of the donor's own brain. Heavier penalties are allowed.
Noise and episodes are new, the controls are those of the first attempt, and the
receivers include N6 copies, which keep only the plan of the receiving brain.

Outputs: results/wp4_transplant.csv (one row per test),
results/wp4_transplant_tuning.csv (one row per type and side),
results/wp4_transplant_explore.csv and results/wp4_transplant_second.csv.
"""

from __future__ import annotations

import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import copy
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import wp2  # noqa: E402  (also puts src/ on the path)
import wp4_innate as innate  # noqa: E402
from eye import Eye  # noqa: E402
from networks import Network  # noqa: E402
from nullmodels import sample  # noqa: E402
from reservoir import normalise, ridge_path  # noqa: E402
from tasks import bar  # noqa: E402
from tasks.common import Brain, tile  # noqa: E402

RESULTS, TUNING = "wp4_transplant.csv", "wp4_transplant_tuning.csv"
OUT = ROOT / "results"
BRAINS = ("female", "male")
RHOS = (0.25, 0.5, 1.0, 2.0)
SHUFFLES = 20
SIDES = ("left", "right")


@lru_cache(maxsize=1)
def brains():
    """Both networks with their eyes, and the matrix that averages outputs by type and side."""
    both = {}
    for name in BRAINS:
        path = ROOT / "data" / "cache" / f"{'male_' if name == 'male' else ''}visual_to_motor_5.pkl"
        net = pickle.loads(path.read_bytes())
        outputs = np.flatnonzero(net.nodes.super_class == "descending")
        label = net.nodes.cell_type.fillna(net.nodes.hemibrain_type).fillna("").to_numpy()[outputs]
        both[name] = SimpleNamespace(net=net, eye=Eye(net), outputs=outputs, label=label,
                                     side=net.nodes.side.to_numpy()[outputs])
    complete = [{t for t in set(b.label[b.side == "left"]) & set(b.label[b.side == "right"]) if t} for b in both.values()]
    names = sorted(complete[0] & complete[1])
    for b in both.values():
        rows = pd.Series(range(len(names)), index=names).reindex(b.label).to_numpy()
        row = rows + np.where(b.side == "right", len(names), 0)
        use = np.flatnonzero(~np.isnan(rows) & np.isin(b.side, SIDES))
        members = sparse.csr_matrix((np.ones(len(use), np.float32), (row[use].astype(int), use)),
                                    shape=(2 * len(names), len(b.outputs)))
        b.mean = sparse.diags(1 / np.asarray(members.sum(axis=1)).ravel()).astype(np.float32) @ members
        b.names = names
    return both


@lru_cache(maxsize=2)
def wiring(name, family, seed):
    net = brains()[name].net
    kept = ROOT / "data" / "cache" / f"{'male_' if name == 'male' else ''}visual_to_motor_5_{family}_{seed}.npy"
    if kept.exists():  # N5 to N7 take minutes to make (wp2.null_network)
        net = Network(net.nodes, net.edges.assign(post=np.load(kept)))
    elif family != "real":
        net = sample(net, family, seed)
    return normalise(net.matrix())


def watch(name, family, seed, rho):
    """The features while the brain watches a wandering bar, the right turns, and the readout noise."""
    b = brains()[name]
    episodes, steps = wp2.TASKS["bar"].train
    brain = Brain(wiring(name, family, seed), b.eye, b.outputs, episodes, np.random.default_rng(1),
                  rho, wp2.ALPHA, wp2.GAIN, 0.0)
    x, y = bar.collect(brain, b.eye, episodes, steps, np.random.default_rng(wp2.SEEDS["train_world"]))
    spread = x.std(axis=0, dtype=np.float64)
    noise = (innate.REL_NOISE * np.maximum(spread, max(spread.max() * 1e-6, 1e-12))).astype(np.float32)
    x = x + noise * np.random.default_rng(2).standard_normal(x.shape, np.float32)
    return (b.mean @ x.T).T, y, noise


def play(name, family, seed, rho, noise, readouts, split):
    """Error of every readout on every episode (readouts x episodes)."""
    b, task = brains()[name], wp2.TASKS["bar"]
    spec, n = task.episodes(split), getattr(task, split)[0]
    brain = Brain(wiring(name, family, seed), b.eye, b.outputs, n * len(readouts),
                  np.random.default_rng(wp2.SEEDS[f"{split}_brain"]), rho, wp2.ALPHA, wp2.GAIN, noise[:, None])

    def policy(seen, angle):
        features = (b.mean @ seen.T).T
        return np.concatenate([r.predict(features[i * n:(i + 1) * n]) for i, r in enumerate(readouts)])

    return bar.run(brain, b.eye, tile(spec, len(readouts)), policy)["error"].reshape(len(readouts), n)


def train(job):
    """The best readout of one brain at one recurrent strength."""
    name, rho = job
    x, y, noise = watch(name, "real", 0, rho)
    readouts = ridge_path(x, y, wp2.PENALTIES)
    error = play(name, "real", 0, rho, noise, readouts, "valid").mean(axis=1)
    best = int(error.argmin())
    return {"brain": name, "rho": rho, "penalty": wp2.PENALTIES[best], "valid": error[best], "readout": readouts[best]}


def rescaled(readout, x):
    """The same weights on activity scaled by the receiving brain's own mean and spread."""
    r = copy(readout)
    r.mean, spread = x.mean(axis=0), x.std(axis=0)
    r.std = np.where(spread < 1e-12, np.inf, spread)
    return r


def reordered(readout, order):
    r = copy(readout)
    r.weight = readout.weight[order]
    return r


def transplant(job):
    """Every test of one receiving network with the readout of the other brain (or its own)."""
    donor, receiver, family, seed, chosen = job
    readout, rho = chosen["readout"], chosen["rho"]
    key = {"trained_on": donor, "tested_on": receiver, "family": family, "seed": seed, "rho": rho,
           "penalty": chosen["penalty"]}
    x, _, noise = watch(receiver, family, seed, rho)
    if donor == receiver:
        tests = [("own", 0, readout)]
    else:
        moved, k = rescaled(readout, x), len(brains()[receiver].names)
        tests = [("transplanted", 0, moved)]
        if family == "real":
            tests += [("not rescaled", 0, readout),
                      ("sides exchanged", 0, reordered(moved, np.r_[k:2 * k, 0:k]))]
            for draw in range(SHUFFLES):
                order = np.random.default_rng(draw).permutation(k)
                tests.append(("names shuffled", draw, reordered(moved, np.r_[order, order + k])))
    rows = []
    for part in range(0, len(tests), 4):  # four at a time keep the memory small
        block = tests[part:part + 4]
        for (condition, draw, _), error in zip(block, play(receiver, family, seed, rho, noise,
                                                          [t[2] for t in block], "test")):
            rows.append(key | {"condition": condition, "draw": draw, "error": error.mean()}
                        | {f"ep{i}": e for i, e in enumerate(error)})
    return rows


def tuning(job):
    """Answer of every shared type and side to a standing dark bar (features x angles)."""
    name, family, seed = job
    b = brains()[name]
    return b.mean @ innate.tuning(wiring(name, family, seed), innate.RHO, b.eye, b.outputs)


def run(copies=5, workers=6):
    start = time.perf_counter()
    minutes = lambda: f"({(time.perf_counter() - start) / 60:.1f} min)"  # noqa: E731
    names = brains()["female"].names
    print(f"{len(names)} types of descending neurons with a left and a right member in both brains", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        curves = dict(zip(BRAINS, pool.map(tuning, [(b, "real", 0) for b in BRAINS])))
        table = pd.DataFrame({"type": names * 2, "side": np.repeat(SIDES, len(names)),
                              "r": innate.correlation(curves["female"], curves["male"])})
        rng, k = np.random.default_rng(0), len(names)
        chance = []
        for _ in range(100):
            order = rng.permutation(k)
            chance.append(np.nanmedian(innate.correlation(curves["female"][np.r_[order, order + k]], curves["male"])))
        table["chance_median"], table["chance_max"] = np.mean(chance), np.max(chance)
        wp2.save_table(table, OUT / TUNING)
        print(f"tuning alike in both brains: median r {table.r.median():.2f}, shuffled names {np.mean(chance):+.3f} "
              f"(at most {np.max(chance):+.2f}) {minutes()}", flush=True)

        trained = list(pool.map(train, [(b, rho) for b in BRAINS for rho in RHOS]))
        best = {b: min((t for t in trained if t["brain"] == b), key=lambda t: t["valid"]) for b in BRAINS}
        for t in trained:
            print(f"trained on {t['brain']} at rho {t['rho']}: {t['valid']:.1f} degrees on validation", flush=True)
        jobs = [(b, b, "real", 0, best[b]) for b in BRAINS]
        for donor, receiver in (BRAINS, BRAINS[::-1]):
            jobs.append((donor, receiver, "real", 0, best[donor]))
            jobs += [(donor, receiver, "N1", s, best[donor]) for s in range(copies)]
        rows = []
        for new in pool.map(transplant, jobs):
            rows += new
            wp2.save_table(rows, OUT / RESULTS)
            r = new[0]
            print(f"{r['trained_on']} to {r['tested_on']} {r['family']} {r['seed']}, {r['condition']}: "
                  f"{r['error']:.1f} degrees {minutes()}", flush=True)
    report()


def flipped(readout, k):
    """The mirror image: left and right types trade places and the turn changes sign."""
    r = reordered(readout, np.r_[k:2 * k, 0:k])
    order = np.r_[k:2 * k, 0:k]
    r.mean, r.std = readout.mean[order], readout.std[order]
    r.weight, r.offset = -r.weight, -readout.offset
    return r


def one_setting(job):
    """The transplant and the step across the midline at one recurrent strength, for every penalty."""
    donor, rho = job
    receiver = BRAINS[1 - BRAINS.index(donor)]
    k = len(brains()[donor].names)
    x, y, noise = watch(donor, "real", 0, rho)
    readouts = ridge_path(x, y, wp2.PENALTIES)
    other, _, other_noise = watch(receiver, "real", 0, rho)
    tests = (("every setting", receiver, other_noise, [rescaled(r, other) for r in readouts]),
             ("across the midline", donor, noise, [rescaled(flipped(r, k), x) for r in readouts]),
             ("own", donor, noise, readouts))
    return [{"test": name, "trained_on": donor, "tested_on": where, "rho": rho, "penalty": penalty, "draw": 0, "error": e.mean()}
            for name, where, scale, made in tests
            for penalty, e in zip(wp2.PENALTIES, play(where, "real", 0, rho, scale, made, "test"))]


def both_brains(job):
    """One readout for both brains, with right names (draw 0) or wrong ones, tested in one of them."""
    where, draw, rho = job
    k = len(brains()["male"].names)
    order = np.arange(k) if draw == 0 else np.random.default_rng(draw).permutation(k)
    order = np.r_[order, order + k]
    seen = {b: watch(b, "real", 0, rho) for b in BRAINS}
    scaled = {b: (x - x.mean(axis=0)) / np.where(x.std(axis=0) < 1e-12, np.inf, x.std(axis=0)) for b, (x, _, _) in seen.items()}
    together = np.concatenate([scaled["female"], scaled["male"][:, order]])
    readouts = ridge_path(together, np.concatenate([seen[b][1] for b in BRAINS]), wp2.PENALTIES)
    made = []
    for r in readouts:
        r = copy(r)
        weight = r.weight / r.std
        r.offset, r.std, r.mean = r.offset - r.mean @ weight, np.ones(2 * k), np.zeros(2 * k)
        if where == "male":
            back = np.empty_like(weight)
            back[order] = weight
            weight = back
        r.weight = weight.astype(np.float32)
        made.append(rescaled(r, seen[where][0]))
    return [{"test": "trained on both", "trained_on": "both", "tested_on": where, "rho": rho, "penalty": penalty, "draw": draw,
             "error": e.mean()} for penalty, e in zip(wp2.PENALTIES, play(where, "real", 0, rho, seen[where][2], made, "test"))]


def explore(workers=4):
    path, start = OUT / "wp4_transplant_explore.csv", time.perf_counter()
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(r["test"], r["tested_on"], r["rho"], r["draw"]) for r in rows}
    jobs = [(one_setting, (b, rho)) for rho in RHOS for b in BRAINS if ("own", b, rho, 0) not in done]
    jobs += [(both_brains, (b, d, 0.25)) for d in range(9) for b in BRAINS if ("trained on both", b, 0.25, d) not in done]
    with ProcessPoolExecutor(workers) as pool:
        for future in as_completed([pool.submit(f, j) for f, j in jobs]):
            new = future.result()
            rows += new
            wp2.save_table(rows, path)
            print(f"({(time.perf_counter() - start) / 60:.1f} min) " + "; ".join(
                f"{r['test']} {r['trained_on']} to {r['tested_on']} rho {r['rho']} penalty {r['penalty']:g} draw {r['draw']}: {r['error']:.0f}"
                for r in new), flush=True)
    report_explore()


# ------------------------------------------------- second attempt, with predictions

HEAVIER = (*wp2.PENALTIES, 1e4, 1e5)
FRESH = 5000  # added to the seeds of noise and episodes, so that nothing is tested on what `explore` has seen
SEEDS, EPISODES = dict(wp2.SEEDS), dict(wp2.TASKS["bar"].seeds)


def fresh():
    wp2.SEEDS.update({k: v + FRESH for k, v in SEEDS.items() if k != "train_world"})
    wp2.TASKS["bar"].seeds = {k: v + FRESH for k, v in EPISODES.items()}


def choose(job):
    """The readout of one donor that crosses the midline of its own brain best, at one recurrent strength."""
    fresh()
    name, rho = job
    k = len(brains()[name].names)
    x, y, noise = watch(name, "real", 0, rho)
    readouts = ridge_path(x, y, HEAVIER)
    crossed = play(name, "real", 0, rho, noise, [rescaled(flipped(r, k), x) for r in readouts], "valid").mean(axis=1)
    best = int(crossed.argmin())
    return {"brain": name, "rho": rho, "penalty": HEAVIER[best], "valid": crossed[best], "readout": readouts[best]}


def second_tests(donor, receiver, family):
    """(condition, draw) of everything that is tested in one receiving network."""
    if donor == receiver:
        return [("own", 0), ("across the midline", 0)]
    if family != "real":
        return [("transplanted", 0)]
    return [("transplanted", 0), ("not rescaled", 0), ("sides exchanged", 0)] + [("names shuffled", d) for d in range(SHUFFLES)]


def one_block(job):
    """Up to four tests in one receiving network."""
    fresh()
    donor, receiver, family, seed, tests, chosen = job
    readout, rho, k = chosen["readout"], chosen["rho"], len(brains()[receiver].names)
    x, _, noise = watch(receiver, family, seed, rho)
    moved, made = rescaled(readout, x), []
    for condition, draw in tests:
        if condition in ("own", "not rescaled"):
            made.append(readout)
        elif condition == "across the midline":
            made.append(rescaled(flipped(readout, k), x))
        elif condition == "sides exchanged":
            made.append(reordered(moved, np.r_[k:2 * k, 0:k]))
        elif condition == "names shuffled":
            order = np.random.default_rng(FRESH + draw).permutation(k)
            made.append(reordered(moved, np.r_[order, order + k]))
        else:
            made.append(moved)
    return [{"trained_on": donor, "tested_on": receiver, "family": family, "seed": seed, "condition": c, "draw": d,
             "rho": rho, "penalty": chosen["penalty"], "error": e.mean()} | {f"ep{i}": v for i, v in enumerate(e)}
            for (c, d), e in zip(tests, play(receiver, family, seed, rho, noise, made, "test"))]


def second(workers=6, n1=5, n6=3):
    start, path = time.perf_counter(), OUT / "wp4_transplant_second.csv"
    with ProcessPoolExecutor(workers) as pool:
        tried = list(pool.map(choose, [(b, rho) for b in BRAINS for rho in RHOS]))
        for t in tried:
            print(f"{t['brain']} at rho {t['rho']}: {t['valid']:.1f} degrees across its own midline, "
                  f"penalty {t['penalty']:g}", flush=True)
        best = {b: min((t for t in tried if t["brain"] == b), key=lambda t: t["valid"]) for b in BRAINS}
        jobs = []
        for donor in BRAINS:
            for receiver in BRAINS:
                networks = [("real", 0)] + ([] if donor == receiver else
                                            [("N1", s) for s in range(n1)] + [("N6", s) for s in range(n6)])
                for family, seed in networks:
                    tests = second_tests(donor, receiver, family)
                    jobs += [(donor, receiver, family, seed, tests[i:i + 4], best[donor]) for i in range(0, len(tests), 4)]
        rows = []
        for future in as_completed([pool.submit(one_block, j) for j in jobs]):
            new = future.result()
            rows += new
            wp2.save_table(rows, path)
            print(f"({(time.perf_counter() - start) / 60:.1f} min) " + "; ".join(
                f"{r['trained_on']} to {r['tested_on']} {r['family']} {r['seed']}, {r['condition']} {r['draw']}: {r['error']:.0f}"
                for r in new), flush=True)
    report_second()


def report_second():
    data = pd.read_csv(OUT / "wp4_transplant_second.csv")
    data["condition"] = np.where(data.family == "real", data.condition, data.family + " receiver")
    print("\nsecond attempt\n", data.groupby(["trained_on", "tested_on", "condition"])[["error"]].agg(
        ["mean", "min", "max", "size"]).round(1).to_string())
    for (donor, receiver), block in data[data.trained_on != data.tested_on].groupby(["trained_on", "tested_on"]):
        moved, wrong = block[block.condition == "transplanted"].error.iloc[0], block[block.condition == "names shuffled"].error
        print(f"{donor} to {receiver}: {moved:.1f} degrees, {(wrong <= moved).sum()} of {len(wrong)} readouts with shuffled "
              f"names are as good, Crawford-Howell p {wp2.crawford_howell(moved, wrong)[2]:.2g}")


def report_explore():
    data = pd.read_csv(OUT / "wp4_transplant_explore.csv")
    single = data[data.test != "trained on both"]
    print(single.pivot_table(index=["test", "trained_on", "tested_on", "rho"], columns="penalty", values="error").round(1).to_string())
    joint = data[data.test == "trained on both"].assign(names=lambda d: np.where(d.draw == 0, "right names", "wrong names"))
    print("\none readout trained on both brains\n",
          joint.groupby(["tested_on", "names", "penalty"]).error.agg(["mean", "min", "max", "size"]).round(1).to_string())


def report():
    if (OUT / "wp4_transplant_second.csv").exists():
        report_second()
    data = pd.read_csv(OUT / RESULTS)
    data.loc[data.family == "N1", "condition"] = "N1 receiver"
    print(data.groupby(["trained_on", "tested_on", "condition"]).error.agg(["mean", "min", "max", "size"]).round(1).to_string())
    table = pd.read_csv(OUT / TUNING)
    print(f"\ntuning alike in both brains: median r {table.r.median():.2f} over {table.r.notna().sum()} types and sides, "
          f"{(table.r > 0.5).mean():.0%} above 0.5; shuffled names: median {table.chance_median[0]:+.3f}, "
          f"at most {table.chance_max[0]:+.2f} in 100 draws")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command == "run":
        run(*(int(a) for a in sys.argv[2:4]))
    elif command == "explore":
        explore(*(int(a) for a in sys.argv[2:3]))
    elif command == "second":
        second(*(int(a) for a in sys.argv[2:3]))
    else:
        report()
