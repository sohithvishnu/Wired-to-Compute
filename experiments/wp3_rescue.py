"""Can a second injury repair the first? Pairs of lesions, and lesions on one side.

    .venv/bin/python experiments/wp3_rescue.py pairs [types] [workers]
    .venv/bin/python experiments/wp3_rescue.py sides [types] [workers]
    .venv/bin/python experiments/wp3_rescue.py balance [nulls] [workers]
    .venv/bin/python experiments/wp3_rescue.py report

Setting as in wp3_damage.py: the bar task with relative readout noise at rho
0.5; the readout is trained once on the intact network and never again.
Predictions: notes/wp3_wp4_plan.md, items 34-36 and 39.

pairs  The cell types whose silencing hurts most (wp3_extra.csv) are silenced
    two at a time. If both together hurt less than either alone, one injury
    repairs the other: a synthetic rescue (Motter 2010). For the prediction, the
    intact brain and every lesioned one see the same recorded picture; the
    change of the turn command after losing A plus the change after losing B
    should give the change after losing both.
sides  Every type is silenced on the left only, and on the right only. The
    mean turn shows whether the fly circles. If silencing the other side as
    well restores the balance, this is the Sprague effect (Sprague 1966).
balance  Is the turn command a small difference between large opposing pulls?
    For the outputs, the sizes of all contributions are added up and divided by
    the size of their sum. For the cell types in between, the change of the
    command after losing a type is compared with the command itself.

Outputs: results/wp3_rescue.csv (one row per lesion, with the error of every
test episode), wp3_rescue_open_loop.csv and wp3_balance.csv. All runs can be
resumed.
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import wp2  # noqa: E402  (also puts src/ on the path)
import wp3_damage as damage  # noqa: E402
from damage import lesioned, run_output  # noqa: E402

RESULTS, OPEN = "wp3_rescue.csv", "wp3_rescue_open_loop.csv"
MARGIN = 5.0         # degrees; a smaller gain does not count as a rescue
RANDOM = (750, 10)   # neurons per side and draws of the random one-sided lesions


def harmful(count):
    """The single cell types with the largest error after silencing."""
    table = pd.read_csv(wp2.OUT / "wp3_extra.csv")
    single = table[~table.lesion.str.contains(r"random|all |intact| and ")]
    return single.sort_values("error", ascending=False).lesion.head(count).tolist()


def inner_types():
    """Label and side of every neuron, and which ones may be silenced."""
    net, eye, outputs = wp2.setup()
    label = net.nodes.cell_type.fillna(net.nodes.hemibrain_type).fillna("").to_numpy()
    inner = np.ones(net.n, bool)
    inner[eye.index] = inner[outputs] = False
    return label, net.nodes.side.to_numpy(), inner


def play(w, noise, readout):
    """Error of every test episode, and the mean turn (right is positive, 1 is the fastest)."""
    _, eye, outputs = wp2.setup()
    task, wp2.NOISE = wp2.TASKS["bar"], noise
    brain = wp2.make_brain(w, outputs, damage.RHO, False, task.test[0], wp2.SEEDS["test_brain"])
    turns = []

    def policy(seen, angle):
        turns.append(np.clip(readout.predict(seen), -1, 1))
        return turns[-1]

    error = task.run(brain, eye, task.episodes("test"), policy)["error"]
    return error, float(np.mean(turns))


def score(job):
    _, w, noise, readout = damage.prepare("real", 0)
    rows = []
    for name, side, silenced in job:
        error, turn = play(lesioned(w, silenced), noise, readout)
        rows.append({"lesion": name, "side": side, "neurons": len(silenced), "error": error.mean(), "turn": turn}
                    | {f"ep{i}": e for i, e in enumerate(error)})
    return rows


def run(plan, workers):
    path, start = wp2.OUT / RESULTS, time.perf_counter()
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(r["lesion"], r["side"]) for r in rows}
    todo = [p for p in plan if p[:2] not in done]
    print(f"{len(plan)} lesions, {len(plan) - len(todo)} already done", flush=True)
    batches = [todo[k::6 * workers] for k in range(6 * workers) if todo[k::6 * workers]]
    with ProcessPoolExecutor(workers) as pool:
        for k, future in enumerate(as_completed([pool.submit(score, b) for b in batches]), 1):
            rows += future.result()
            wp2.save_table(sorted(rows, key=lambda r: (r["side"], r["lesion"])), path)
            print(f"{k}/{len(batches)} ({(time.perf_counter() - start) / 60:.1f} min)", flush=True)


def open_loop(sets):
    """Change of the turn command after each lesion, for the same recorded picture."""
    _, w, _, readout = damage.prepare("real", 0)
    net, _, outputs = wp2.setup()
    show, scaled = damage.wandering_bar(), (damage.RHO * w).astype(np.float32).tocsr()
    gate = np.ones((net.n, damage.EPISODES * (len(sets) + 1)), np.float32)
    for k, silenced in enumerate(sets):  # block 0 stays intact
        gate[silenced, damage.EPISODES * (k + 1):damage.EPISODES * (k + 2)] = 0
    y = run_output(scaled, wp2.ALPHA, wp2.GAIN, lambda t: np.tile(show(t), (1, len(sets) + 1)), damage.STEPS,
                   outputs, damage.raw_weight(readout), gate)[damage.START:]
    y = y.reshape(len(y), len(sets) + 1, damage.EPISODES)
    return [(y[:, k + 1] - y[:, 0]).ravel() for k in range(len(sets))]


def pairs(count=16, workers=4):
    label, _, inner = inner_types()
    types = harmful(count)
    members = {t: np.flatnonzero(inner & (label == t)) for t in types}
    couples = list(combinations(types, 2))
    plan = [("intact", "both", np.empty(0, int))] + [(t, "both", members[t]) for t in types]
    plan += [(f"{a} + {b}", "both", np.concatenate([members[a], members[b]])) for a, b in couples]
    if not (wp2.OUT / OPEN).exists():
        change = {}
        for k in range(0, len(types), 4):
            change |= dict(zip(types[k:k + 4], open_loop([members[t] for t in types[k:k + 4]])))
        size = lambda d: float(np.sqrt((d**2).mean()))  # noqa: E731
        wp2.save_table([{"a": a, "b": b, "change_a": size(change[a]), "change_b": size(change[b]),
                         "change_sum": size(change[a] + change[b]),
                         "alignment": float(change[a] @ change[b] / np.sqrt((change[a]**2).sum() * (change[b]**2).sum()))}
                        for a, b in couples], wp2.OUT / OPEN)
        print("open loop done", flush=True)
    run(plan, workers)


def sides(count=25, workers=4):
    label, side, inner = inner_types()
    types = harmful(count)
    plan = [(t, e, np.flatnonzero(inner & (label == t) & (side == e))) for t in types for e in ("left", "right")]
    plan += [(t, "both", np.flatnonzero(inner & (label == t))) for t in types]
    rng = np.random.default_rng(34)
    size, draws = RANDOM
    for d in range(draws):
        half = {e: rng.choice(np.flatnonzero(inner & (side == e)), size, replace=False) for e in ("left", "right")}
        plan += [(f"random {d}", e, half[e]) for e in half] + [(f"random {d}", "both", np.concatenate(list(half.values())))]
    run([p for p in plan if len(p[2])], workers)


def pulls(job):
    """How strongly the parts of one network pull against each other."""
    family, seed = job
    _, w, noise, readout = damage.prepare(family, seed)
    _, _, outputs = wp2.setup()
    scaled, show = (damage.RHO * w).astype(np.float32).tocsr(), damage.wandering_bar()
    x, seen = None, []
    for t in range(damage.STEPS):
        u = show(t)
        x = np.zeros_like(u) if x is None else x
        x = (1 - wp2.ALPHA) * x + wp2.ALPHA * np.tanh(scaled @ x + wp2.GAIN * u)
        seen.append(x[outputs])
    seen = np.concatenate(seen[damage.START:], axis=1)            # outputs x (steps and episodes)
    parts = damage.raw_weight(readout)[:, None] * (seen - seen.mean(axis=1, keepdims=True))
    command = parts.sum(axis=0)
    size = float(np.sqrt((command**2).mean()))
    _, types = damage.neuron_table(family, seed, with_types=True)
    effect = types.effect.to_numpy() / size
    return {"family": family, "seed": seed, "error": damage.steer(w, noise, readout).mean(), "command": size,
            "pull_ratio": float(np.abs(parts).sum(axis=0).mean() / np.abs(command).mean()),
            "largest_type": effect.max(), "types_over_half": int((effect > 0.5).sum()),
            "types_over_tenth": int((effect > 0.1).sum()), "sum_of_types": effect.sum()}


def balance(nulls=3, workers=3):
    path = wp2.OUT / "wp3_balance.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(r["family"], r["seed"]) for r in rows}
    jobs = [j for j in [("real", 0)] + [(f, s) for s in range(nulls) for f in ("N1", "N2", "N3", "N4")] if j not in done]
    with ProcessPoolExecutor(workers) as pool:
        for future in as_completed([pool.submit(pulls, j) for j in jobs]):
            rows.append(future.result())
            wp2.save_table(rows, path)
            print({k: round(v, 2) if isinstance(v, float) else v for k, v in rows[-1].items()}, flush=True)


def rescues():
    """Every pair with the errors of its members, the prediction and the verdict."""
    data = pd.read_csv(wp2.OUT / RESULTS).query("side == 'both'").set_index("lesion")
    table = pd.read_csv(wp2.OUT / OPEN)
    names = table.a + " + " + table.b
    table = table[names.isin(data.index)].assign(name=names)
    episodes = [c for c in data if c.startswith("ep")]
    for who in "ab":
        table[f"error_{who}"] = data.error.reindex(table[who]).to_numpy()
    table["error_pair"] = data.error.reindex(table.name).to_numpy()
    table["gain"] = table[["error_a", "error_b"]].min(axis=1) - table.error_pair
    better = np.where(table.error_a < table.error_b, table.a, table.b)
    table["episodes_better"] = [(data.loc[b, episodes].to_numpy(float) > data.loc[n, episodes].to_numpy(float)).mean()
                                for b, n in zip(better, table.name)]
    table["rescue"] = table.gain > MARGIN
    return table.sort_values("gain", ascending=False)


def report():
    data = pd.read_csv(wp2.OUT / RESULTS)
    intact = data[data.lesion == "intact"].error.mean()
    print(f"intact {intact:.1f} degrees")
    if (wp2.OUT / OPEN).exists():
        t = rescues()
        worse = t[["error_a", "error_b"]].max(axis=1)
        print(f"\n{len(t)} pairs: {t.rescue.sum()} rescues (the pair is {MARGIN:g} degrees better than either alone), "
              f"{(t.error_pair < worse - MARGIN).sum()} pairs better than the worse one alone")
        print(t[t.rescue][["name", "error_a", "error_b", "error_pair", "episodes_better", "alignment"]]
              .round(2).to_string(index=False))
        rho = lambda x, y: stats.spearmanr(x, y).statistic  # noqa: E731
        print(f"rank correlation with the error of the pair: sum of the two changes {rho(t.change_sum, t.error_pair):.2f}, "
              f"larger single change {rho(t[['change_a', 'change_b']].max(axis=1), t.error_pair):.2f}, "
              f"larger single error {rho(worse, t.error_pair):.2f}")
        print(f"rank correlation of alignment with error of the pair minus larger single error: "
              f"{rho(t.alignment, t.error_pair - worse):.2f}")
        print("rescues with opposite effects on the command:", int((t[t.rescue].alignment < 0).sum()), "of", int(t.rescue.sum()))
    if (wp2.OUT / "wp3_balance.csv").exists():
        print("\nopposing pulls\n", pd.read_csv(wp2.OUT / "wp3_balance.csv").groupby("family").mean().drop(columns="seed")
              .round(2).to_string())
    wide = data.pivot_table(index="lesion", columns="side", values=["error", "turn"])
    if "left" in wide["error"]:
        wide = wide.dropna()
        one = wide["error"][["left", "right"]].mean(axis=1)
        table = pd.DataFrame({"left only": wide["error"]["left"], "right only": wide["error"]["right"],
                              "both": wide["error"]["both"], "turn, left only": wide["turn"]["left"],
                              "turn, right only": wide["turn"]["right"], "turn, both": wide["turn"]["both"]})
        table["second side helps"] = wide["error"]["both"] < one - MARGIN
        is_random = table.index.str.startswith("random")
        print("\n", table[~is_random].sort_values("left only", ascending=False).round(2).to_string())
        print("\nrandom neurons, mean over the draws\n", table[is_random].drop(columns="second side helps").mean().round(2).to_string())
        print(f"\nsecond side helps for {table[~is_random]['second side helps'].sum()} of {(~is_random).sum()} types "
              f"and {table[is_random]['second side helps'].sum()} of {is_random.sum()} random sets; left and right lesions turn "
              f"in opposite directions for {(np.sign(table['turn, left only']) != np.sign(table['turn, right only']))[~is_random].sum()} types")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    {"pairs": pairs, "sides": sides, "balance": balance, "report": report}[command](*(int(a) for a in sys.argv[2:4]))
