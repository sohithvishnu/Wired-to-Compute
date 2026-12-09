"""WP2: the brain as a controller. Real wiring against the null-model ladder.

    .venv/bin/python experiments/wp2.py run [seeds_per_family] [workers]
    .venv/bin/python experiments/wp2.py report

Tasks: T1 bar fixation, T2 Pong (ball visible) and T2 Pong (ball hidden for
part of its flight). For every network and task:

1. For each rho, train a readout from the descending neurons and pick the
   ridge penalty by closed-loop error on validation episodes.
2. Keep the rho with the lowest validation error.
3. At that rho, also train a readout from *all* neurons (second baseline).
4. Score both readouts once on test episodes that are the same for every
   network.

The first baseline, a readout straight from the eye (no brain), and the
ideal and do-nothing controllers are run once per task.

`run` is resumable: networks already in results/wp2_tasks.csv are skipped.
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import pickle                                            # noqa: E402
import sys                                               # noqa: E402
import time                                              # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from functools import lru_cache, partial                 # noqa: E402
from pathlib import Path                                 # noqa: E402

import numpy as np                                       # noqa: E402
import pandas as pd                                      # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from eye import Eye                                      # noqa: E402
from networks import neuron_network, visual_to_motor     # noqa: E402
from nullmodels import sample, simple                    # noqa: E402
from reservoir import normalise, ridge_path              # noqa: E402
from tasks import bar, pong                              # noqa: E402
from tasks.common import Brain, tile                     # noqa: E402

OUT = ROOT / "results"
CACHE = ROOT / "data" / "cache" / "visual_to_motor_5.pkl"
FAMILIES = ("N0", "N1", "N2", "N3", "N4")
# From a sweep of 0.5-8 on the real network and one N1 sample (9 Dec): the real
# network is best near 2, N1 at 0.5 (the edge), and 4-8 is near chance for both.
RHOS = (0.1, 0.25, 0.5, 1, 2, 3)
PENALTIES = (1.0, 10.0, 100.0, 1000.0)
PENALTIES_ALL = (10.0, 100.0, 1e3, 1e4, 1e5)  # 125k features: allow more shrinkage
ALPHA, GAIN, NOISE = 0.3, 5.0, 1e-3
SEEDS = {"train_brain": 1, "train_world": 2, "valid_brain": 3, "test_brain": 4}


class Task:
    """One task: its module, options, and episode sizes (episodes, steps)."""

    def __init__(self, name, module, train, valid, test, seeds, **options):
        self.name, self.module, self.options = name, module, options
        self.train, self.valid, self.test, self.seeds = train, valid, test, seeds

    def collect(self, brain, eye):
        rng = np.random.default_rng(SEEDS["train_world"])
        return self.module.collect(brain, eye, *self.train, rng, **self.options)

    def episodes(self, split):
        n, steps = getattr(self, split)
        return self.module.episodes(n, steps, self.seeds[split])

    def run(self, brain, eye, spec, policy):
        return self.module.run(brain, eye, spec, policy, **self.options)


TASKS = {
    "bar": Task("bar", bar, (40, 150), (16, 200), (40, 300),
                {"valid": 101, "test": 202}),
    "pong": Task("pong", pong, (40, 250), (24, 300), (40, 500),
                 {"valid": 111, "test": 212}, hidden=False),
    "pong_hidden": Task("pong_hidden", pong, (40, 250), (24, 300), (40, 500),
                        {"valid": 121, "test": 222}, hidden=True),
}


@lru_cache(maxsize=1)
def setup():
    """The real visual-to-motor network, its eye and its descending neurons.

    The network is cached on disk so that worker processes do not each load
    the 850 MB connection table.
    """
    if CACHE.exists():
        net = pickle.loads(CACHE.read_bytes())
    else:
        net = simple(visual_to_motor(neuron_network()))
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_bytes(pickle.dumps(net))
    outputs = np.flatnonzero(net.nodes.super_class == "descending")
    return net, Eye(net), outputs  # the same eye and outputs for every network


def weights(family, seed):
    net, _, _ = setup()
    return normalise((net if family == "real" else sample(net, family, seed)).matrix())


def make_brain(w, features, rho, from_input, episodes, seed):
    _, eye, _ = setup()
    return Brain(w, eye, features, episodes, np.random.default_rng(seed),
                 rho, ALPHA, GAIN, NOISE, from_input)


def fit_and_validate(task, w, features, rho, penalties=PENALTIES, from_input=False):
    """Train readouts for every penalty; keep the best on validation episodes.

    Returns (validation error, penalty, readout, brain factory).
    """
    _, eye, _ = setup()
    brain = partial(make_brain, w, features, rho, from_input)
    x, y = task.collect(brain(task.train[0], SEEDS["train_brain"]), eye)
    readouts = ridge_path(x, y, penalties, inplace=True)
    del x

    # all penalties run side by side on the same episodes
    spec = task.episodes("valid")
    n, k = task.valid[0], len(penalties)

    def policy(seen, state):
        return np.concatenate([r.predict(seen[i * n:(i + 1) * n])
                               for i, r in enumerate(readouts)])

    error = task.run(brain(n * k, SEEDS["valid_brain"]), eye, tile(spec, k),
                     policy)["error"].reshape(k, n).mean(axis=1)
    best = int(error.argmin())
    return error[best], penalties[best], readouts[best], brain


def test(task, readout, brain):
    _, eye, _ = setup()
    spec = task.episodes("test")
    return task.run(brain(task.test[0], SEEDS["test_brain"]), eye, spec,
                    lambda seen, state: readout.predict(seen))


def row(task, family, seed, source, rho, penalty, valid_error, result, extra=None):
    r = {"task": task.name, "family": family, "seed": seed, "readout": source,
         "rho": rho, "penalty": penalty, "valid_error": valid_error,
         "test_score": result["score"].mean(), "test_error": result["error"].mean()}
    r.update(extra or {})
    r.update({f"ep{i}": v for i, v in enumerate(result["score"])})
    return r


def evaluate(job):
    """Every task for one network (or for the eye-only baseline)."""
    family, seed = job
    _, eye, outputs = setup()
    rows = []
    if family == "eye_only":
        for task in TASKS.values():
            error, penalty, readout, brain = fit_and_validate(
                task, None, eye.index, 0, from_input=True)
            rows.append(row(task, family, seed, "eye", 0, penalty, error,
                            test(task, readout, brain)))
        return rows

    w = weights(family, seed)
    for task in TASKS.values():
        tried = {rho: fit_and_validate(task, w, outputs, rho) for rho in RHOS}
        rho = min(tried, key=lambda r: tried[r][0])
        error, penalty, readout, brain = tried[rho]
        sweep = {f"valid_rho_{r}": t[0] for r, t in tried.items()}
        rows.append(row(task, family, seed, "descending", rho, penalty, error,
                        test(task, readout, brain), sweep))
        del tried
        # second baseline: the same network, read from every neuron
        error, penalty, readout, brain = fit_and_validate(
            task, w, None, rho, PENALTIES_ALL)
        rows.append(row(task, family, seed, "all", rho, penalty, error,
                        test(task, readout, brain)))
    return rows


def reference():
    """Ideal and do-nothing controllers on the test episodes."""
    _, eye, _ = setup()
    rows = []
    for task in TASKS.values():
        spec = task.episodes("test")
        for name, policy in (("no_control", lambda s, state: 0.0),
                             ("ideal", task.module.ideal_policy)):
            result = task.run(None, eye, spec, policy)
            rows.append({"task": task.name, "controller": name,
                         "test_score": result["score"].mean(),
                         "test_error": result["error"].mean()})
    return pd.DataFrame(rows)


def run(seeds=20, workers=6):
    setup()  # builds the cache once, before the workers start
    ref = reference()
    ref.to_csv(OUT / "wp2_reference.csv", index=False)
    print(ref.to_string(index=False), flush=True)

    path = OUT / "wp2_tasks.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["family", "seed"])
    done = set(zip(old.family, old.seed))
    jobs = [("real", 0), ("eye_only", 0)]
    jobs += [(f, s) for s in range(seeds) for f in FAMILIES]
    jobs = [j for j in jobs if j not in done]
    print(f"{len(jobs)} networks to run, {len(done)} already done", flush=True)

    rows = old.to_dict("records")
    start = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(evaluate, j): j for j in jobs}
        for k, future in enumerate(as_completed(futures), 1):
            try:
                new = future.result()
            except Exception as error:  # report it and keep the other runs
                print("FAILED", futures[future], repr(error), flush=True)
                continue
            rows += new
            pd.DataFrame(rows).to_csv(path, index=False)
            hours = (time.perf_counter() - start) / 3600
            print(f"{k}/{len(jobs)} {futures[future]} ({hours:.1f} h): " + "; ".join(
                f"{r['task']}/{r['readout']} rho={r['rho']} score={r['test_score']:.3g}"
                for r in new), flush=True)


# ---------------------------------------------------------------- report

def bootstrap(values, rng, n=10_000):
    values = np.asarray(values, float)
    means = rng.choice(values, (n, len(values))).mean(axis=1)
    return np.quantile(means, [0.025, 0.975])


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]).clip(max=1)
    out = np.empty_like(p)
    out[order] = adjusted
    return out


def report():
    """results/wp2_summary.csv: real network against each null family.

    The real network is one network, so it is compared with the spread of the
    null networks: an empirical two-sided p-value (rank of the real score
    among the null scores), Holm-corrected within each task and readout. The
    95% intervals are bootstrapped over episodes (real) or networks (nulls).
    """
    data = pd.read_csv(OUT / "wp2_tasks.csv")
    episodes = [c for c in data.columns if c.startswith("ep")]
    rng = np.random.default_rng(0)
    rows = []
    for (task, source), block in data[data.family != "eye_only"].groupby(["task", "readout"]):
        real = block[block.family == "real"]
        if real.empty:
            continue
        truth = real.test_score.iloc[0]
        low, high = bootstrap(real[episodes].iloc[0].dropna(), rng)
        rows.append({"task": task, "readout": source, "family": "real", "networks": 1,
                     "mean": truth, "ci_low": low, "ci_high": high})
        for family, group in block[block.family != "real"].groupby("family"):
            x = group.test_score.to_numpy()
            low, high = bootstrap(x, rng)
            p = (1 + min((x >= truth).sum(), (x <= truth).sum())) / (1 + len(x))
            rows.append({"task": task, "readout": source, "family": family,
                         "networks": len(x), "mean": x.mean(), "ci_low": low,
                         "ci_high": high, "real_minus_null": truth - x.mean(),
                         "z": (truth - x.mean()) / x.std(ddof=1) if len(x) > 1 else np.nan,
                         "p_two_sided": min(1, 2 * p)})
    summary = pd.DataFrame(rows)
    tested = summary.p_two_sided.notna()
    summary.loc[tested, "p_holm"] = summary[tested].groupby(["task", "readout"]).p_two_sided.transform(holm)

    eye = data[data.family == "eye_only"].set_index("task").test_score.rename("eye_only")
    ref = pd.read_csv(OUT / "wp2_reference.csv").pivot(index="task", columns="controller",
                                                       values="test_score")
    summary = summary.join(eye, on="task").join(ref, on="task")
    summary.to_csv(OUT / "wp2_summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(summary.to_string(index=False))


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "run"
    globals()[command](*map(int, sys.argv[2:]))
