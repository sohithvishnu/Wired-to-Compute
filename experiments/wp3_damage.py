"""WP3: which neurons does steering depend on, and which network measures predict it?

    .venv/bin/python experiments/wp3_damage.py neurons [nulls] [workers]  # every neuron, estimated
    .venv/bin/python experiments/wp3_damage.py check [workers]            # the estimate against real lesions
    .venv/bin/python experiments/wp3_damage.py groups [nulls] [workers]   # hub and random lesions, steering
    .venv/bin/python experiments/wp3_damage.py extra [workers]            # 20 random sets, whole cell types
    .venv/bin/python experiments/wp3_damage.py draws [count] [workers]    # 100 more random sets per size
    .venv/bin/python experiments/wp3_damage.py predict                    # damage from network measures
    .venv/bin/python experiments/wp3_damage.py report

Setting: the WP2 bar task with relative readout noise, at rho 0.5, where the
real network, N1 and N3 are all within about one degree of their best (WP2
sweeps). The readout from the descending neurons is trained once on the
intact network. A silenced neuron sends nothing. Only neurons between the eye
and the outputs are silenced: without the L1-L3 inputs or the descending
neurons themselves, the damage would be trivial.

* `neurons` estimates, for each of the ~125,000 neurons and for each cell
  type as a whole, how much the turn command changes if it is silenced
  (src/damage.py), and stores it next to the neuron's network measures.
* `groups` silences 0.1-10% of the neurons, picked by a network measure or at
  random, and scores steering in closed loop on the WP2 test episodes: with
  the readout as it was (acute), and for the real network also after
  retraining the readout (what can be compensated).
* `extra` repeats the random lesions 20 times, so that a ranked lesion can be
  tested against them, and silences whole cell types, as fly geneticists do.

Outputs: results/wp3_neurons.csv.gz, wp3_types.csv, wp3_concentration.csv,
wp3_check.csv, wp3_lesions.csv, wp3_extra.csv, wp3_draws.csv, wp3_prediction.csv.
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import wp2  # noqa: E402  (also puts src/ on the path)
from damage import lesioned, measures, run_output, silence_effects  # noqa: E402
from nullmodels import sample  # noqa: E402
from reservoir import normalise, ridge_path  # noqa: E402
from tasks import bar  # noqa: E402
from wp2_mechanism import hop_distance  # noqa: E402
from wp2_relative import relative_noise  # noqa: E402

RHO, PENALTY = 0.5, 10.0
EPISODES, STEPS, START, PROBES, WORLD = 16, 100, 20, 16, 303
SIZES = (0.001, 0.003, 0.01, 0.03, 0.1)
RANKED = ("in_degree", "out_degree", "degree", "strength", "pagerank", "betweenness",
          "coreness", "participation", "module_z", "flow", "effect")
RANKED_NULL = ("degree", "pagerank", "betweenness", "participation", "flow", "effect")
PREDICTORS = ("in_degree", "out_degree", "degree", "strength", "pagerank", "betweenness",
              "coreness", "clustering", "participation", "module_z", "steps_from_eye",
              "steps_to_output", "flow")
RESULTS = wp2.OUT


@lru_cache(maxsize=1)
def prepare(family, seed):
    """One network, its readout noise and its trained readout."""
    net, eye, outputs = wp2.setup()
    this = net if family == "real" else sample(net, family, seed)
    w = normalise(this.matrix())
    noise = relative_noise(wp2.TASKS["bar"], w, outputs, RHO)
    return this, w, noise, train(w, noise)


def train(w, noise):
    _, eye, outputs = wp2.setup()
    task, wp2.NOISE = wp2.TASKS["bar"], noise
    brain = wp2.make_brain(w, outputs, RHO, False, task.train[0], wp2.SEEDS["train_brain"])
    x, y = task.collect(brain, eye)
    return ridge_path(x, y, [PENALTY], inplace=True)[0]


def steer(w, noise, readout):
    """Mean |angle| on the WP2 test episodes."""
    _, _, outputs = wp2.setup()
    wp2.NOISE = noise
    brain = lambda n, seed: wp2.make_brain(w, outputs, RHO, False, n, seed)  # noqa: E731
    return wp2.test(wp2.TASKS["bar"], readout, brain)["error"]


def wandering_bar():
    """The input of every step: a bar wandering as in tasks/bar.py `collect`."""
    _, eye, _ = wp2.setup()
    rng = np.random.default_rng(WORLD)
    angle = rng.uniform(-140, 140, EPISODES)
    velocity = bar.drift(STEPS, EPISODES, rng, sd=6.0)
    inputs = []
    for t in range(STEPS):
        inputs.append(sparse.csr_matrix(eye.B @ bar.screens(eye, angle)))
        angle = angle + velocity[t]
        bounce = np.abs(angle) > 150
        angle = np.where(bounce, np.sign(angle) * 300 - angle, angle)
        velocity[t + 1:, bounce] *= -1
    return lambda t: inputs[t].toarray()


def raw_weight(readout):
    """Readout weights on raw activity (the readout itself standardises first)."""
    return (readout.weight / readout.std).astype(np.float32)


def roles(net, eye, outputs):
    role = np.full(net.n, "inner", dtype=object)
    role[eye.index], role[outputs] = "eye", "output"
    return role


def neuron_table(family, seed, with_types=False):
    """Network measures and estimated effect of every neuron of one network."""
    net, w, _, readout = prepare(family, seed)
    _, eye, outputs = wp2.setup()
    table = measures(net, eye.index, outputs)
    role = roles(net, eye, outputs)
    label = net.nodes.cell_type.fillna(net.nodes.hemibrain_type)
    code, names = pd.factorize(label)
    typed = (code >= 0) & (role == "inner")
    groups = sparse.csr_matrix((np.ones(typed.sum()), (code[typed], np.flatnonzero(typed))),
                               shape=(len(names), net.n))
    scaled = (RHO * w).astype(np.float32).tocsr()
    table["effect"], by_type = silence_effects(
        scaled, wp2.ALPHA, wp2.GAIN, wandering_bar(), STEPS, outputs, raw_weight(readout), START,
        PROBES, np.random.default_rng(seed), groups)
    table["role"], table["type"] = role, label.to_numpy()
    if not with_types:
        return table
    inner = np.asarray(groups.sum(axis=1)).ravel().astype(int)
    types = pd.DataFrame({"type": names, "neurons": inner, "effect": by_type})
    types["super_class"] = types.type.map(net.nodes.assign(label=label)
                                          .groupby("label").super_class.agg(lambda s: s.mode()[0]))
    return table, types[types.neurons > 0].sort_values("effect", ascending=False)


def concentration(job):
    """How unevenly the effect is spread, and which measures follow it."""
    family, seed = job
    if family == "real":
        table = pd.read_csv(RESULTS / "wp3_neurons.csv.gz")
    else:
        table = neuron_table(family, seed)
    inner = table[table.role == "inner"]
    power = np.sort(inner.effect.to_numpy() ** 2)[::-1]
    _, w, noise, readout = prepare(family, seed)
    row = {"family": family, "seed": seed, "error": steer(w, noise, readout).mean(),
           "largest_effect": inner.effect.max(), "median_effect": inner.effect.median()}
    row |= {f"top_{100 * s:g}%": power[:round(s * len(power))].sum() / power.sum()
            for s in (0.001, 0.01, 0.1)}
    return row | {f"spearman_{m}": stats.spearmanr(inner[m], inner.effect).statistic
                  for m in PREDICTORS}


def save(rows, name):
    wp2.save_table(rows, RESULTS / name)


def neurons(nulls=5, workers=6):
    start = time.perf_counter()
    if not (RESULTS / "wp3_neurons.csv.gz").exists():
        net, _, _ = wp2.setup()
        table, types = neuron_table("real", 0, with_types=True)
        table.insert(0, "root_id", net.nodes.root_id.to_numpy())
        table["super_class"], table["region"] = net.nodes.super_class, net.nodes.region
        table["sign"] = net.nodes.top_nt.map({"acetylcholine": 1, "gaba": -1, "glutamate": -1}).fillna(0)
        table.to_csv(RESULTS / "wp3_neurons.csv.gz", index=False, float_format="%.6g")
        types.to_csv(RESULTS / "wp3_types.csv", index=False, float_format="%.6g")
        print(f"real network done ({(time.perf_counter() - start) / 60:.1f} min)", flush=True)
    path = RESULTS / "wp3_concentration.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(r["family"], r["seed"]) for r in rows}
    jobs = [("real", 0)] + [(f, s) for s in range(nulls) for f in ("N1", "N3")]
    jobs = [j for j in jobs if j not in done]
    with ProcessPoolExecutor(workers) as pool:
        for future in as_completed({pool.submit(concentration, j): j for j in jobs}):
            rows.append(future.result())
            save(rows, path.name)
            r = rows[-1]
            print(f"{r['family']} {r['seed']} ({(time.perf_counter() - start) / 60:.1f} min): "
                  f"error {r['error']:.1f}, top 1% of neurons carry {r['top_1%']:.2f}, "
                  f"Spearman degree {r['spearman_degree']:.2f}, flow {r['spearman_flow']:.2f}", flush=True)


# --------------------------------------------- the estimate against real lesions

def silence_exactly(chosen):
    _, w, _, readout = prepare("real", 0)
    net, _, outputs = wp2.setup()
    drive = wandering_bar()
    scaled = (RHO * w).astype(np.float32).tocsr()
    gate = np.ones((net.n, EPISODES * (len(chosen) + 1)), np.float32)
    for k, i in enumerate(chosen):
        gate[i, EPISODES * (k + 1):EPISODES * (k + 2)] = 0  # block 0 stays intact
    y = run_output(scaled, wp2.ALPHA, wp2.GAIN, lambda t: np.tile(drive(t), (1, len(chosen) + 1)),
                   STEPS, outputs, raw_weight(readout), gate)[START:]
    y = y.reshape(len(y), len(chosen) + 1, EPISODES)
    return [np.sqrt(((y[:, k + 1] - y[:, 0]) ** 2).mean()) for k in range(len(chosen))]


def check(workers=8, count=240):
    """Silence neurons one at a time, from the least to the most important."""
    table = pd.read_csv(RESULTS / "wp3_neurons.csv.gz")
    inner = table.index[(table.role == "inner") & (table.effect > 0)]
    order = inner[np.argsort(-table.effect[inner].to_numpy())]
    chosen = order[np.unique(np.geomspace(1, len(order), count).astype(int)) - 1].to_numpy()
    parts = np.array_split(chosen, int(np.ceil(len(chosen) / 3)))
    with ProcessPoolExecutor(workers) as pool:
        exact = np.concatenate(list(pool.map(silence_exactly, parts)))
    out = pd.DataFrame({"neuron": chosen, "type": table.type[chosen].to_numpy(),
                        "estimate": table.effect[chosen].to_numpy(), "exact": exact})
    out.to_csv(RESULTS / "wp3_check.csv", index=False)
    r = np.corrcoef(np.log(out.estimate), np.log(out.exact))[0, 1]
    print(f"{len(out)} neurons silenced one by one: correlation of log effects {r:.3f}, "
          f"median error {np.median(np.abs(out.estimate / out.exact - 1)):.1%}")


# ------------------------------------------------------------- group lesions

def lesion_sets(table, ranked, draws, seed=0):
    """(strategy, draw, size, neurons) for every planned lesion."""
    rng = np.random.default_rng(seed)
    inner = np.flatnonzero(table.role == "inner")
    shuffled = rng.permutation(inner)  # ties are broken at random
    plan = []
    for strategy in ranked:
        order = shuffled[np.argsort(-table[strategy].to_numpy()[shuffled], kind="stable")]
        plan += [(strategy, 0, s, order[:round(s * len(inner))]) for s in SIZES]
    pools = {"random": inner}
    if "sign" in table:
        sign = table.sign.to_numpy()[inner]
        pools |= {"random excitatory": inner[sign > 0], "random inhibitory": inner[sign < 0]}
    for strategy, pool in pools.items():
        for draw in range(draws):
            order = rng.permutation(pool)
            plan += [(strategy, draw, s, order[:round(s * len(inner))]) for s in SIZES]
    return plan


def score_lesions(job):
    """Steering after each lesion of `plan` (None: plan the null network's own lesions)."""
    family, seed, plan, draws = job
    _, eye, outputs = wp2.setup()
    if plan is None:
        table = neuron_table(family, seed)
        plan = [("intact", 0, 0.0, np.empty(0, int))] + lesion_sets(table, RANKED_NULL, draws, seed)
    _, w, noise, readout = prepare(family, seed)
    rows = []
    for strategy, draw, size, silenced in plan:
        cut = lesioned(w, silenced)
        hops = hop_distance(cut, eye.index)[outputs]
        row = {"family": family, "seed": seed, "strategy": strategy, "draw": draw, "size": size,
               "neurons": len(silenced), "acute": steer(cut, noise, readout).mean(),
               "outputs_reached": (hops > 0).mean(),
               "steps_to_outputs": hops[hops > 0].mean() if (hops > 0).any() else np.nan}
        if family == "real":
            row["retrained"] = steer(cut, noise, train(cut, noise)).mean()
        rows.append(row)
    return rows


def groups(nulls=2, workers=8):
    path = RESULTS / "wp3_lesions.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(r["family"], r["seed"], r["strategy"], r["draw"], r["size"]) for r in rows}
    table = pd.read_csv(RESULTS / "wp3_neurons.csv.gz")
    plan = [("intact", 0, 0.0, np.empty(0, int))] + lesion_sets(table, RANKED, 3)
    plan = [p for p in plan if ("real", 0, *p[:3]) not in done]
    batches = 4 * workers  # small batches, so that a stopped run loses little
    jobs = [("real", 0, plan[k::batches], 0) for k in range(batches) if plan[k::batches]]
    jobs += [(f, s, None, 3) for s in range(nulls) for f in ("N1", "N3")
             if (f, s) not in {d[:2] for d in done}]
    print(f"{len(jobs)} batches of lesions", flush=True)
    start = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(score_lesions, j): j for j in jobs}
        for k, future in enumerate(as_completed(futures), 1):
            try:
                rows += future.result()
            except Exception as error:  # report it and keep the other runs
                print("FAILED", futures[future][:2], repr(error), flush=True)
                continue
            save(rows, path.name)
            print(f"{k}/{len(jobs)} {futures[future][:2]} ({(time.perf_counter() - start) / 60:.1f} min), "
                  f"{len(rows)} lesions scored", flush=True)


def score_acute(job):
    """Steering with the intact readout after silencing each named set of neurons."""
    _, w, noise, readout = prepare("real", 0)
    return [{"lesion": name, "draw": draw, "neurons": len(silenced),
             "error": steer(lesioned(w, silenced), noise, readout).mean()} for name, draw, silenced in job]


def extra(workers=8, draws=20, top=25):
    """20 random sets at every size, and the cell types a fly geneticist would silence."""
    table = pd.read_csv(RESULTS / "wp3_neurons.csv.gz")
    inner = np.flatnonzero(table.role == "inner")
    label = table.type.to_numpy()
    types = pd.read_csv(RESULTS / "wp3_types.csv").sort_values("effect", ascending=False)
    rng = np.random.default_rng(11)
    plan = [("intact", 0, np.empty(0, int))]
    plan += [(f"random {100 * s:g}%", d, rng.choice(inner, round(s * len(inner)), replace=False))
             for s in SIZES for d in range(draws)]

    def members(*names):
        return inner[np.isin(label[inner], names)]

    t4, t5 = ([f"{t}{k}" for k in "abcd"] for t in ("T4", "T5"))
    sets = {"all T4": t4, "all T5": t5, "all T4 and T5": t4 + t5, "LPLC2 and LC4": ["LPLC2", "LC4"]}
    sets |= {t: [t] for t in [*types.type[:top], "LC4", "LPLC2", "LC10a", "Mi1", "Tm3", "T3", "LC9"]}
    for name, names in sets.items():
        plan.append((name, 0, members(*names)))
        # as many neurons at random, twice, for comparison
        plan += [(f"{name}, random instead", d, rng.choice(inner, len(plan[-1][2]), replace=False)) for d in range(2)]
    run_acute(plan, "wp3_extra.csv", workers)


def run_acute(plan, name, workers):
    """Score every lesion of `plan`; those already in the file are skipped."""
    path, start = RESULTS / name, time.perf_counter()
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(r["lesion"], r["draw"]) for r in rows}  # the plan is the same in every run, so it can be resumed
    print(f"{len(plan)} lesions, {len(done)} already done", flush=True)
    plan = [p for p in plan if p[:2] not in done]
    batches = [plan[k::8 * workers] for k in range(8 * workers) if plan[k::8 * workers]]
    with ProcessPoolExecutor(workers) as pool:
        for k, future in enumerate(as_completed([pool.submit(score_acute, b) for b in batches]), 1):
            rows += future.result()
            save(sorted(rows, key=lambda r: (r["lesion"], r["draw"])), name)
            print(f"{k}/{len(batches)} ({(time.perf_counter() - start) / 60:.1f} min)", flush=True)


def draws(count=100, workers=8):
    """`count` more random sets at every size, so that a ranked lesion can reach a small p-value."""
    table = pd.read_csv(RESULTS / "wp3_neurons.csv.gz")
    inner = np.flatnonzero(table.role == "inner")
    rng = np.random.default_rng(28)
    run_acute([(f"random {100 * s:g}%", 100 + d, rng.choice(inner, round(s * len(inner)), replace=False))
               for d in range(count) for s in SIZES], "wp3_draws.csv", workers)


# -------------------------------------------------------- which measure predicts

def predict():
    """Spearman correlations and cross-validated models of the single-neuron effect.

    Neurons of one cell type are near copies of each other, so whole cell
    types are held out together; otherwise a model could look the answer up.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import QuantileTransformer

    table = pd.read_csv(RESULTS / "wp3_neurons.csv.gz")
    d = table[(table.role == "inner") & (table.effect > 0)].copy()
    d["target"] = np.log10(d.effect)
    whole = d.type.fillna("untyped_" + d.root_id.astype(str))
    folds = list(GroupKFold(5).split(d, groups=whole))

    def held_out(columns, model):
        guess = np.empty(len(d))
        for fit, test in folds:
            model.fit(d[columns].iloc[fit], d.target.iloc[fit])
            guess[test] = model.predict(d[columns].iloc[test])
        return 1 - ((d.target - guess) ** 2).sum() / ((d.target - d.target.mean()) ** 2).sum()

    def linear():
        return make_pipeline(QuantileTransformer(output_distribution="normal"), RidgeCV())

    def trees():
        return HistGradientBoostingRegressor(max_iter=300, random_state=0)

    hubs = ["in_degree", "out_degree", "degree", "strength", "pagerank", "betweenness", "coreness"]
    rows = [{"model": "one measure", "measures": m,
             "spearman": stats.spearmanr(d[m], d.effect).statistic,
             "r2_linear": held_out([m], linear()), "r2_trees": held_out([m], trees())}
            for m in PREDICTORS]
    for name, columns in (("all hub measures", hubs),
                          ("hub measures and flow", hubs + ["flow"]),
                          ("all measures", list(PREDICTORS))):
        rows.append({"model": name, "measures": ", ".join(columns), "spearman": np.nan,
                     "r2_linear": held_out(columns, linear()), "r2_trees": held_out(columns, trees())})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "wp3_prediction.csv", index=False)
    print(out.drop(columns="measures").assign(measure=out.measures.str.slice(0, 30)).to_string(index=False))


def report():
    with pd.option_context("display.width", 220, "display.float_format", "{:.3g}".format):
        path = RESULTS / "wp3_concentration.csv"
        if path.exists():
            print(pd.read_csv(path).groupby("family").mean().drop(columns="seed").T.to_string(), "\n")
        path = RESULTS / "wp3_lesions.csv"
        if path.exists():
            d = pd.read_csv(path)
            for (family, score), block in ((k, d[d.family == k[0]]) for k in (
                    ("real", "acute"), ("real", "retrained"), ("N1", "acute"), ("N3", "acute"))):
                if block.empty:
                    continue
                print(f"{family}, {score}: intact {block[block.strategy == 'intact'][score].mean():.1f} degrees")
                print(block[block.strategy != "intact"].pivot_table(
                    index="strategy", columns="size", values=score).sort_values(0.03).to_string(), "\n")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    {"neurons": neurons, "check": check, "groups": groups, "extra": extra, "draws": draws, "predict": predict,
     "report": report}[command](*(int(a) for a in sys.argv[2:4]))
