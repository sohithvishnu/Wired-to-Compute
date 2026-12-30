"""WP2: do the scores of the real brain hold in fresh games?

    .venv/bin/python experiments/wp2_pong_repeat.py run [repeats] [workers]
    .venv/bin/python experiments/wp2_pong_repeat.py first      # the real brain, first run again
    .venv/bin/python experiments/wp2_pong_repeat.py others [repeats] [workers]
    .venv/bin/python experiments/wp2_pong_repeat.py fair [repeats] [workers]
    .venv/bin/python experiments/wp2_pong_repeat.py report

The real network chose rho 2 for Pong, where small differences grow. On
Sohith's computer rounding alone moved its share of returned balls from 0.27
to 0.31 (`pong_html` in visuals.py); on the Mac that made our tables, `first`
gives the stored 0.2663 again, with one and with three BLAS threads. The
difference to N3 is significant at 0.27 and not at 0.31.

So the real network and all N3 and N4 copies are trained, validated and tested
again, with new noise, new training games and new test games in every repeat.
All networks of one repeat get the same games. rho stays as chosen in
results/wp2_tasks.csv. A network's score is the mean of its repeats; the first
run is not part of it, so this is an independent repeat. The prediction is
number 48 in notes/wp3_wp4_plan.md.

`others` repeats every other score of the real network in the same way: the bar
and hidden Pong at both noise levels, and Pong at relative noise (prediction
60). They are compared with the first run of the null networks, where every
network was scored once; a single run only widens the spread of the nulls.

`fair` removes the last difference. With fixed noise the first bar episodes were
hard for the real brain (57 degrees, 37 on average in fresh ones) and probably
for other networks with long routes too. So five copies of every null model (ten
of N4, the only open verdict) and five networks each with 0.3, 1 and 3% of the
links rewired play the first four sets of fresh episodes that the real brain has
played, at both noise levels (predictions 69-72).

Outputs: results/wp2_pong_repeat.csv, results/wp2_repeats.csv and
results/wp2_fair.csv. `run`, `others` and `fair` are resumable.
"""

from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import wp2  # noqa: E402  (also puts src/ on the path)
from reservoir import normalise  # noqa: E402
from wp2_relative import relative_noise  # noqa: E402
from wp2_shortcuts import shortcut  # noqa: E402

FAMILIES = ("N3", "N4")  # the two families whose p-value lies close to 0.05
PATH = wp2.OUT / "wp2_pong_repeat.csv"
SEEDS, GAMES = dict(wp2.SEEDS), dict(wp2.TASKS["pong"].seeds)
OTHERS = (("bar", "absolute"), ("bar", "relative"), ("pong", "relative"), ("pong_hidden", "absolute"),
          ("pong_hidden", "relative"))
FIRST = {"absolute": "wp2_tasks.csv", "relative": "wp2_tasks_relative.csv"}
GAMES_OF = {name: dict(task.seeds) for name, task in wp2.TASKS.items()}
FAIR = ("N0", "N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "0.3%", "1%", "3%")  # %: share of the links rewired
COPIES = {family: 10 if family == "N4" else 5 for family in FAIR}


def first_run():
    t = pd.read_csv(wp2.OUT / "wp2_tasks.csv")
    return t[(t.task == "pong") & (t.readout == "descending")].set_index(["family", "seed"])


def play(job):
    """Train, validate and test one network once. Repeat 0 is the first run."""
    family, seed, rho, repeat = job
    task = wp2.TASKS["pong"]
    wp2.SEEDS.update({k: v + 1000 * repeat for k, v in SEEDS.items()})
    task.seeds = {k: v + 1000 * repeat for k, v in GAMES.items()}
    _, _, outputs = wp2.setup()
    error, penalty, readout, brain = wp2.fit_and_validate(task, wp2.weights(family, seed), outputs, rho)
    return {"family": family, "seed": seed, "rho": rho, "repeat": repeat, "penalty": penalty,
            "valid_error": error, "score": wp2.test(task, readout, brain)["score"].mean()}


def run(repeats=4, workers=8):
    rho = first_run().rho
    jobs = [("real", 0, float(rho["real", 0]), k) for k in range(1, 2 * repeats + 1)]
    jobs += [(f, s, float(rho[f, s]), k) for k in range(1, repeats + 1) for f in FAMILIES for s in rho[f].index]
    rows = pd.read_csv(PATH).to_dict("records") if PATH.exists() else []
    done = {(r["family"], r["seed"], r["repeat"]) for r in rows}
    jobs = [j for j in jobs if (j[0], j[1], j[3]) not in done]
    print(f"{len(jobs)} runs to do, {len(done)} done", flush=True)
    start = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        for k, future in enumerate(as_completed([pool.submit(play, j) for j in jobs]), 1):
            rows.append(future.result())
            wp2.save_table(rows, PATH)
            r = rows[-1]
            print(f"{k}/{len(jobs)} {r['family']} {r['seed']}, repeat {r['repeat']}: "
                  f"{r['score']:.3f} ({(time.perf_counter() - start) / 60:.1f} min)", flush=True)


def first():
    """The first run of the real network once more: it should give the stored score."""
    stored = first_run().loc[("real", 0)]
    again = play(("real", 0, float(stored.rho), 0))
    print(f"real, first run: stored {stored.test_score:.4f}, again {again['score']:.4f}")


def first_scores(name, kind):
    t = pd.read_csv(wp2.OUT / FIRST[kind])
    return t[(t.task == name) & (t.readout == "descending")].set_index(["family", "seed"])


def fresh(name, kind, w, rho, repeat):
    """Train, validate and test the network `w` with the noise and the episodes of this repeat."""
    task = wp2.TASKS[name]
    wp2.SEEDS.update({k: v + 1000 * repeat for k, v in SEEDS.items()})
    task.seeds = {k: v + 1000 * repeat for k, v in GAMES_OF[name].items()}
    _, _, outputs = wp2.setup()
    wp2.NOISE = relative_noise(task, w, outputs, rho) if kind == "relative" else 1e-3
    error, penalty, readout, brain = wp2.fit_and_validate(task, w, outputs, rho)
    return {"task": name, "noise": kind, "rho": rho, "repeat": repeat, "penalty": penalty, "valid_error": error,
            "score": wp2.test(task, readout, brain)["score"].mean()}


def play_other(job):
    """The real network once more on one task and noise model."""
    name, kind, rho, repeat = job
    return fresh(name, kind, wp2.weights("real", 0), rho, repeat)


def others(repeats=8, workers=8):
    path = wp2.OUT / "wp2_repeats.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(r["task"], r["noise"], r["repeat"]) for r in rows}
    jobs = [(name, kind, float(first_scores(name, kind).rho["real", 0]), k) for k in range(1, repeats + 1)
            for name, kind in OTHERS if (name, kind, k) not in done]
    print(f"{len(jobs)} runs to do, {len(done)} done", flush=True)
    start = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        for k, future in enumerate(as_completed([pool.submit(play_other, j) for j in jobs]), 1):
            rows.append(future.result())
            wp2.save_table(rows, path)
            r = rows[-1]
            print(f"{k}/{len(jobs)} {r['task']} {r['noise']}, repeat {r['repeat']}: {r['score']:.3f} "
                  f"({(time.perf_counter() - start) / 60:.1f} min)", flush=True)
    report_others()


def report_others():
    """The mean of the fresh runs against the first run of every null family (Holm over the families)."""
    new, rows = pd.read_csv(wp2.OUT / "wp2_repeats.csv"), []
    for (name, kind), block in new.groupby(["task", "noise"]):
        first, real, tested = first_scores(name, kind).test_score, block.score.mean(), []
        for family in ("N0", "N1", "N2", "N3", "N4"):
            tested.append({"task": name, "noise": kind, "first": first["real", 0], "repeats": len(block), "mean": real,
                           "sd": block.score.std(), "low": block.score.min(), "high": block.score.max(), "family": family,
                           "null_mean": first[family].mean(), "p": wp2.crawford_howell(real, first[family])[2]})
        rows += [r | {"p_holm": p} for r, p in zip(tested, wp2.holm([r["p"] for r in tested]))]
    table = pd.DataFrame(rows)
    table.to_csv(wp2.OUT / "wp2_repeats_summary.csv", index=False)
    print(table.round(4).to_string(index=False))


def first_bar(kind):
    """Coupling and error of every network in its first run on the bar, at one noise level."""
    ladder = pd.read_csv(wp2.OUT / "wp4_ladder.csv")
    rewired = pd.read_csv(wp2.OUT / "wp2_shortcuts.csv")
    rewired["family"] = [f"{100 * share:g}%" for share in rewired.share]
    more = pd.concat([ladder, rewired]).rename(columns={f"rho_{kind}": "rho", f"error_{kind}": "test_score"})
    table = pd.concat([first_scores("bar", kind), more.set_index(["family", "seed"])])[["rho", "test_score"]]
    return table[~table.index.duplicated()].sort_index()


def play_fair(job):
    """One null or rewired network on the fresh bar episodes of the real brain."""
    family, seed, kind, rho, repeats = job
    if family.endswith("%"):
        w = normalise(shortcut(wp2.setup()[0], float(family[:-1]) / 100, seed).matrix())
    else:
        w = wp2.weights(family, seed)
    return [{"family": family, "seed": seed} | fresh("bar", kind, w, rho, k) for k in repeats]


def fair_jobs(repeats, done):
    """One job per network and noise level; fixed noise first, because only there the episodes differ much."""
    jobs, networks = [], [(f, seed) for seed in range(max(COPIES.values())) for f in FAIR if seed < COPIES[f]]
    for kind in ("absolute", "relative"):
        rho = first_bar(kind).rho
        for family, seed in networks:
            missing = [k for k in range(1, repeats + 1) if (family, seed, kind, k) not in done]
            jobs += [(family, seed, kind, float(rho[family, seed]), missing)] if missing else []
    return jobs


def fair(repeats=4, workers=8):
    path = wp2.OUT / "wp2_fair.csv"
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    jobs = fair_jobs(repeats, {(r["family"], r["seed"], r["noise"], r["repeat"]) for r in rows})
    print(f"{len(jobs)} networks to run, {len(rows)} runs done", flush=True)
    start = time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        for k, future in enumerate(as_completed([pool.submit(play_fair, j) for j in jobs]), 1):
            new = future.result()
            rows += new
            wp2.save_table(rows, path)
            r, scores = new[0], " ".join(f"{r['score']:.1f}" for r in new)
            print(f"{k}/{len(jobs)} {r['family']} {r['seed']} {r['noise']}: {scores} "
                  f"({(time.perf_counter() - start) / 60:.1f} min)", flush=True)
    report_fair()


def report_fair():
    """All networks on the same fresh episodes: the real brain against the copies of every family."""
    new, rows = pd.read_csv(wp2.OUT / "wp2_fair.csv"), []
    brain = pd.read_csv(wp2.OUT / "wp2_repeats.csv").query("task == 'bar'")
    for kind, block in new.groupby("noise"):
        real = brain[(brain.noise == kind) & brain["repeat"].isin(block["repeat"])].score.mean()
        first, tested = first_bar(kind).test_score, []
        for family in [f for f in FAIR if f in set(block.family)]:
            mean = block[block.family == family].groupby("seed").score.mean()
            tested.append({"noise": kind, "family": family, "networks": len(mean), "real": real,
                           "first": first[family].loc[mean.index].mean(), "mean": mean.mean(), "sd": mean.std(),
                           "low": mean.min(), "high": mean.max(), "p": wp2.crawford_howell(real, mean)[2]})
        rows += [r | {"p_holm": p} for r, p in zip(tested, wp2.holm([r["p"] for r in tested]))]
    table = pd.DataFrame(rows)
    table.to_csv(wp2.OUT / "wp2_fair_summary.csv", index=False)
    print(table.round(4).to_string(index=False))


def report():
    if (wp2.OUT / "wp2_fair.csv").exists():
        report_fair()
    if (wp2.OUT / "wp2_repeats.csv").exists():
        report_others()
    stored, new = first_run(), pd.read_csv(PATH)
    spread = new.groupby(["family", "seed"]).score.std().groupby("family").mean()
    mean = new.groupby(["family", "seed"]).score.mean()
    real, rows = mean["real", 0], []
    for family in FAMILIES:
        first_nulls = stored.test_score[family]
        rows.append({"family": family, "networks": len(mean[family]),
                     "first_real": stored.test_score["real", 0], "first_mean": first_nulls.mean(),
                     "first_p": wp2.crawford_howell(stored.test_score["real", 0], first_nulls)[2],
                     "new_real": real, "new_mean": mean[family].mean(),
                     "new_min": mean[family].min(), "new_max": mean[family].max(),
                     "new_p": wp2.crawford_howell(real, mean[family])[2]})
    out = pd.DataFrame(rows)
    out["new_p_holm"] = wp2.holm(out.new_p)
    print(out.round(4).to_string(index=False))
    print("\nspread of one network between repeats (standard deviation):")
    print(spread.round(4).to_string())


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    {"run": run, "first": first, "others": others, "fair": fair, "report": report}[command](*(int(a) for a in sys.argv[2:4]))
