"""WP4 / C4: do the WP3 damage predictors also work in a published spiking model?

    .venv/bin/python experiments/wp4_spiking.py download            # 200 MB, once
    .venv/bin/python experiments/wp4_spiking.py validate [workers]  # against published spikes
    .venv/bin/python experiments/wp4_spiking.py run [workers]       # resumable
    .venv/bin/python experiments/wp4_spiking.py report

Sugar-sensing neurons drive the feeding motor neuron MN9 in the model of Shiu
et al. (2024). We silence single neurons and groups picked by the network
measures of WP3, and ask which measures find the neurons feeding depends on.
Setup and predictions, written before the runs: notes/c4_spiking.md.

Outputs: results/wp4_spiking_validation.csv, wp4_spiking_neurons.csv (every
neuron that fires, with its measures), wp4_spiking_groups.csv and
wp4_spiking_measures.csv.
"""

from __future__ import annotations

import sys
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import wp2  # noqa: E402  (also puts src/ on the path)
from networks import neuron_network  # noqa: E402
from spiking import poisson_trains, simulate  # noqa: E402

DATA = ROOT / "data" / "shiu"
SOURCE = ("https://raw.githubusercontent.com/philshiu/Drosophila_brain_model/"
          "91bdd1e7dcf193f3e7ca5a8933497fcef63b7960/")
FILES = {783: ("Completeness_783.csv", "Connectivity_783.parquet"),
         630: ("2023_03_23_completeness_630_final.csv", "2023_03_23_connectivity_630_final.parquet")}
# published runs: name -> (input rate in Hz, silenced neuron)
PUBLISHED = {"sugarR": (200, None), "sugarR_100Hz": (100, None)} | {
    f"sugarR-{i}": (100, i) for i in (720575940617937543, 720575940621754367, 720575940622695448)}
MN9 = 720575940660219265
# the sugar neurons of the published example.ipynb; 720575940620900446 is not in 783
SUGAR = (720575940624963786, 720575940630233916, 720575940637568838, 720575940638202345,
         720575940617000768, 720575940630797113, 720575940632889389, 720575940621754367,
         720575940621502051, 720575940640649691, 720575940639332736, 720575940616885538,
         720575940639198653, 720575940620900446, 720575940617937543, 720575940632425919,
         720575940633143833, 720575940612670570, 720575940628853239, 720575940629176663,
         720575940611875570)
RATE, TRIALS, STEPS, SEED = 100, 30, 10_000, 1
SIZES, DRAWS, CRITICAL = (0.001, 0.003, 0.01, 0.03), 20, 0.10
MEASURES = ("in_degree", "out_degree", "degree", "strength", "pagerank", "betweenness", "coreness",
            "clustering", "participation", "module_z", "steps_from_source", "steps_to_output", "flow")
RANKED = tuple(m for m in MEASURES if m != "clustering" and not m.startswith("steps"))
RESULTS = wp2.OUT


def download():
    DATA.mkdir(parents=True, exist_ok=True)
    names = [f for pair in FILES.values() for f in pair]
    names += [f"results/example/{n}.parquet" for n in PUBLISHED]
    for name in names:
        path = DATA / Path(name).name
        if not path.exists():
            part = path.with_suffix(".part")
            urllib.request.urlretrieve(SOURCE + name, part)
            part.rename(path)
        print("OK", path.name)


@lru_cache(maxsize=1)
def model(version=783):
    """(root ids, signed synapse counts [receiver, sender]) of the published model."""
    neurons, links = FILES[version]
    ids = pd.read_csv(DATA / neurons, index_col=0).index.to_numpy()
    c = pd.read_parquet(DATA / links, columns=[
        "Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"]).to_numpy()
    return ids, sparse.csc_matrix((c[:, 2].astype(np.float32), (c[:, 1], c[:, 0])), shape=(len(ids),) * 2)


def rows_of(ids, wanted):
    return np.flatnonzero(np.isin(ids, wanted))


def firing(silenced=(), version=783, rate=RATE):
    """Spike counts (neurons x trials) with the sugar neurons stimulated."""
    ids, w = model(version)
    sugar = rows_of(ids, SUGAR)
    return simulate(w, sugar, poisson_trains(len(sugar), STEPS, TRIALS, rate, SEED), silenced)


# ------------------------------------------------------------- validation

def compare_published(name):
    rate, silenced = PUBLISHED[name]
    ids, _ = model(630)
    ours = firing(rows_of(ids, [silenced] if silenced else []), 630, rate).mean(axis=1)
    spikes = pd.read_parquet(DATA / f"{name}.parquet")
    theirs = spikes.groupby("flywire_id").size().reindex(ids, fill_value=0).to_numpy() / 30
    fires, busy, k = (ours > 0) | (theirs > 0), (ours > 1) | (theirs > 1), rows_of(ids, [MN9])[0]
    return {"run": name, "input_hz": rate, "MN9_ours": ours[k], "MN9_published": theirs[k],
            "correlation": np.corrcoef(ours[fires], theirs[fires])[0, 1],
            "mean_abs_difference_hz": np.abs(ours - theirs)[busy].mean(),
            "active_ours": (ours > 1).sum(), "active_published": (theirs > 1).sum()}


def validate(workers=5):
    with ProcessPoolExecutor(min(workers, 5)) as pool:
        table = pd.DataFrame(pool.map(compare_published, PUBLISHED))
    table.to_csv(RESULTS / "wp4_spiking_validation.csv", index=False)
    print(table.round(4).to_string(index=False))


# ------------------------------------------------------------------- runs

def measure_table():
    """WP3's network measures for every neuron of the model (nan: no 5-synapse link)."""
    from damage import measures

    net = neuron_network(5)
    root = net.nodes.root_id.to_numpy()
    table = measures(net, rows_of(root, SUGAR), rows_of(root, [MN9]))
    table = table.rename(columns={"steps_from_eye": "steps_from_source"})
    for steps in ("steps_from_source", "steps_to_output"):  # -1 means out of reach: farthest
        table[steps] = table[steps].where(table[steps] >= 0, table[steps].max() + 1)
    table.insert(0, "root_id", root)
    table["type"] = net.nodes.cell_type.fillna(net.nodes.hemibrain_type).to_numpy()
    table["super_class"] = net.nodes.super_class.to_numpy()
    return table


def lesion(job):
    name, silenced = job
    ids, _ = model()
    return name, firing(silenced)[rows_of(ids, [MN9])[0]]


def run(workers=7):
    start = time.perf_counter()
    ids, _ = model()
    intact = firing()
    base = intact[rows_of(ids, [MN9])[0]]
    print(f"intact MN9 {base.mean():.1f} Hz, {(intact.sum(axis=1) > 0).sum()} neurons fire", flush=True)

    cache = DATA / "measures.pkl"
    if not cache.exists():
        measure_table().to_pickle(cache)
    table = pd.read_pickle(cache).set_index("root_id").reindex(ids)
    print(f"measures ready ({(time.perf_counter() - start) / 60:.1f} min)", flush=True)
    allowed = ~np.isin(ids, SUGAR) & (table.super_class != "motor").to_numpy() & table.degree.notna().to_numpy()
    fires = intact.sum(axis=1) > 0
    single = np.flatnonzero(fires & ~np.isin(ids, SUGAR) & (table.super_class != "motor").to_numpy())

    rng = np.random.default_rng(0)
    pool_ = rng.permutation(np.flatnonzero(allowed))  # ties are broken at random
    jobs = [(("single", int(ids[i]), 0, 1), np.array([i])) for i in single]
    for m in RANKED:
        order = pool_[np.argsort(-table[m].to_numpy()[pool_], kind="stable")]
        jobs += [(("group", m, 0, s), order[:round(s * len(pool_))]) for s in SIZES]
    for d in range(DRAWS):
        order = rng.permutation(pool_)
        jobs += [(("group", "random", d, s), order[:round(s * len(pool_))]) for s in SIZES]

    store = DATA / "lesions.pkl"          # MN9 count of every trial, for resuming
    done = pd.read_pickle(store) if store.exists() else {}
    todo = [j for j in jobs if j[0] not in done]
    print(f"{len(todo)} lesions to run, {len(done)} done", flush=True)
    with ProcessPoolExecutor(workers) as pool:
        for k, future in enumerate(as_completed([pool.submit(lesion, j) for j in todo]), 1):
            name, counts = future.result()
            done[name] = counts
            if k % 25 == 0 or k == len(todo):
                pd.to_pickle(done, store)
                print(f"{k}/{len(todo)} ({(time.perf_counter() - start) / 60:.1f} min)", flush=True)

    size = {name: len(silenced) for name, silenced in jobs}
    rows = [{"root_id": n[1], "MN9_hz": c.mean(), "change": c.mean() / base.mean() - 1,
             "change_se": (c - base).std(ddof=1) / np.sqrt(TRIALS) / base.mean()}
            for n, c in done.items() if n[0] == "single"]
    neurons = pd.DataFrame(rows).set_index("root_id")
    neurons = neurons.join(pd.Series(intact.mean(axis=1), ids, name="own_hz")).join(table)
    neurons.sort_values("change").to_csv(RESULTS / "wp4_spiking_neurons.csv", float_format="%.6g")
    pd.DataFrame([{"strategy": n[1], "draw": n[2], "size": n[3], "neurons": size[n], "MN9_hz": c.mean(),
                   "change": c.mean() / base.mean() - 1} for n, c in done.items() if n[0] == "group"]
                 ).to_csv(RESULTS / "wp4_spiking_groups.csv", index=False, float_format="%.6g")


# ----------------------------------------------------------------- report

def auc(score, positive):
    """Chance that a positive outranks a negative (ties count half)."""
    rank, k = stats.rankdata(score), positive.sum()
    return (rank[positive].sum() - k * (k + 1) / 2) / (k * (len(rank) - k))


def report():
    neurons = pd.read_csv(RESULTS / "wp4_spiking_neurons.csv").set_index("root_id")
    groups = pd.read_csv(RESULTS / "wp4_spiking_groups.csv")
    table = pd.read_pickle(DATA / "measures.pkl").set_index("root_id")
    table = table[~table.index.isin(SUGAR) & (table.super_class != "motor")]
    change = neurons.change.reindex(table.index).fillna(0)  # silent neurons: no effect
    critical = (change <= -CRITICAL).to_numpy()
    active = table.index.isin(neurons.index)
    steering = pd.read_csv(RESULTS / "wp3_neurons.csv.gz").rename(
        columns={"steps_from_eye": "steps_from_source"})
    steering = steering[steering.role == "inner"]
    top = (steering.effect.rank(ascending=False, method="first") <= critical.sum()).to_numpy()

    rows = []
    for m in MEASURES:
        sign = -1 if m.startswith("steps") else 1  # nearer should matter more
        rows.append({"measure": m, "auc_feeding": auc(sign * table[m], critical),
                     "auc_steering": auc(sign * steering[m], top),
                     "auc_feeding_among_firing": auc(sign * table[m][active], critical[active]),
                     "spearman_among_firing": stats.spearmanr(
                         sign * table[m][active], -change[active]).statistic})
    out = pd.DataFrame(rows).sort_values("auc_feeding", ascending=False)
    out.to_csv(RESULTS / "wp4_spiking_measures.csv", index=False)
    print(f"{active.sum()} firing neurons silenced one by one; {critical.sum()} critical "
          f"(MN9 down {CRITICAL:.0%} or more), {(change >= CRITICAL).sum()} raise MN9 as much")
    print(neurons[["type", "super_class", "own_hz", "MN9_hz", "change", "change_se", "degree"]].head(12).round(3).to_string(), "\n")
    print(out.round(3).to_string(index=False))
    r = stats.spearmanr(out.auc_feeding, out.auc_steering)
    print(f"\norder of the measures, feeding against steering: rank correlation {r.statistic:.2f} (p = {r.pvalue:.3f})\n")
    ranked = groups[groups.strategy != "random"].pivot(index="strategy", columns="size", values="change")
    chance = groups[groups.strategy == "random"].groupby("size").change.agg(["mean", "min", "max"]).T
    print("change of MN9 after silencing groups")
    print(pd.concat([ranked, chance.rename(index=lambda s: f"random, {s}")]).round(2).to_string())


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    {"download": download, "validate": validate, "run": run, "report": report}[command](
        *(int(a) for a in sys.argv[2:3]))
