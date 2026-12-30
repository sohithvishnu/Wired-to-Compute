"""H6: is the wiring a specialist? Two tasks that flies evolved for.

    .venv/bin/python experiments/wp5_flytasks.py run [nulls_per_family] [workers]
    .venv/bin/python experiments/wp5_flytasks.py chase [nulls_per_family] [workers]  # E1 only
    .venv/bin/python experiments/wp5_flytasks.py rely [draws] [workers]
    .venv/bin/python experiments/wp5_flytasks.py report

E1 chasing (src/tasks/chase.py) runs exactly like the bar and Pong in wp2.py:
a readout from the descending neurons, recurrent strength and penalty chosen on
validation episodes, one score on test episodes shared by all networks. Both
noise models are used: absolute (wp2.py) and relative (wp2_relative.py). The
proposal compares these tasks with N1 and N2; N3 and N4 are added.

E2, the optomotor reflex (src/tasks/optomotor.py), did not work as a game: in a
first trial neither the real network nor N1 held the stripes still better than
doing nothing (error 5.2 and 5.7 against 2.5 degrees per step). So the question
behind it is asked directly: how well can the speed and direction of the
rotating stripes be read from the activity (R^2 on separate episodes, relative
noise), at the outputs and at the motion detectors T4 and T5?

H6 predicts that the real wiring compares better with random wiring here than
on the bar and Pong. To compare tasks, the gap is expressed as a share of what
control can gain: (random - real) / (no control - ideal), so 0 means equal and
negative numbers mean that the real wiring is worse.

`rely` asks which neurons the trained readouts depend on: groups of visual
neurons with a known job are silenced in the real network, the readout stays as
it is, and the loss is compared with silencing as many random visual projection
neurons. LC10 cells are what a male needs to chase (Ribeiro et al. 2018). The
bar takes the same test for comparison.

Outputs: results/wp5_flytasks.csv (one row per network, task and noise model),
results/wp5_motion.csv (R^2 of the rotation speed), wp5_flytasks_summary.csv and
results/wp5_rely.csv. BRAIN=male runs the male brain.
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import wp2  # noqa: E402  (also puts src/ on the path)
from damage import lesioned  # noqa: E402
from reservoir import ridge_path  # noqa: E402
from tasks import chase, optomotor  # noqa: E402
from tasks.common import Brain  # noqa: E402
from wp2_relative import REL_NOISE, relative_noise  # noqa: E402
from wp4_innate import run_all  # noqa: E402

RESULTS, MOTION, SUMMARY = "wp5_flytasks.csv", "wp5_motion.csv", "wp5_flytasks_summary.csv"
TASKS = {
    "chase": wp2.Task("chase", chase, (40, 150), (16, 200), (40, 300), {"valid": 131, "test": 232}),
}
NOISES = ("absolute", "relative")
FAMILIES = tuple(os.environ.get("FAMILIES", "N1,N2,N3,N4").split(","))
RELY = "wp5_rely.csv"
GROUPS = {  # pattern of cell type names -> the job they are known for
    "LC10": r"LC10.*", "LC10a": r"LC10a", "LC4 and LPLC2": r"LC4|LPLC2", "T4 and T5": r"T[45][abcd]",
    "HS and VS": r"HS[NES]|VS\d?.*", "LC9": r"LC9",
}
MOTION_PENALTIES = (10.0, 100.0, 1e3, 1e4, 1e5)


def score(task, w, features, kind, rhos, from_input=False):
    """Best readout over the recurrent strengths, scored on the test episodes."""
    tried, noise = {}, {}
    for rho in rhos:
        noise[rho] = wp2.NOISE = (relative_noise(task, w, features, rho, from_input)
                                  if kind == "relative" else 1e-3)
        tried[rho] = wp2.fit_and_validate(task, w, features, rho, from_input=from_input)
    rho = min(tried, key=lambda r: tried[r][0])
    error, penalty, readout, brain = tried[rho]
    wp2.NOISE = noise[rho]
    result = wp2.test(task, readout, brain)
    return {"task": task.name, "noise": kind, "rho": rho, "penalty": penalty, "valid_error": error,
            "error": result["error"].mean()} | {f"ep{i}": e for i, e in enumerate(result["error"])}


def motion_knowledge(w, features, rho, from_input=False):
    """R^2 of the rotation speed of the stripes, read from `features` on new episodes."""
    _, eye, _ = wp2.setup()

    def examples(episodes, world):
        brain = Brain(w, eye, features, episodes, np.random.default_rng(0), rho, wp2.ALPHA, wp2.GAIN, 0.0, from_input)
        return optomotor.collect(brain, eye, episodes, 150, np.random.default_rng(world))

    (x, y), (xv, yv), (xt, yt) = examples(40, 2), examples(16, 5), examples(16, 6)
    spread = x.std(axis=0, dtype=np.float64)
    noise = (REL_NOISE * np.maximum(spread, max(spread.max() * 1e-6, 1e-12))).astype(np.float32)
    rng = np.random.default_rng(1)
    x, xv, xt = (v + noise * rng.standard_normal(v.shape, np.float32) for v in (x, xv, xt))
    readouts = ridge_path(x, y, MOTION_PENALTIES, inplace=True)
    r2 = lambda r, a, b: 1 - ((r.predict(a) - b) ** 2).sum() / ((b - b.mean()) ** 2).sum()  # noqa: E731
    best = max(readouts, key=lambda r: r2(r, xv, yv))
    return r2(best, xv, yv), r2(best, xt, yt)


def motion_rows(family, seed, w):
    net, eye, outputs = wp2.setup()
    detectors = np.flatnonzero(net.nodes.cell_type.str.fullmatch(r"T[45][abcd]").fillna(False))
    rows = []
    for name, features in (("descending", outputs), ("T4 and T5", detectors)):
        tried = {rho: motion_knowledge(w, features, rho) for rho in wp2.RHOS}
        rho = max(tried, key=lambda r: tried[r][0])
        rows.append({"family": family, "seed": seed, "readout": name, "rho": rho, "r2": tried[rho][1]})
    return rows


def evaluate_chase(job):
    """Only the chasing task, for the male brain (prediction 33)."""
    family, seed = job
    _, eye, outputs = wp2.setup()
    rows, task = [], TASKS["chase"]
    if family == "real":
        for name, policy in (("ideal", task.module.ideal_policy), ("no control", lambda seen, state: 0.0)):
            result = task.run(None, eye, task.episodes("test"), policy)
            rows.append({"family": name, "seed": 0, "task": task.name, "error": result["error"].mean()})
        rows += [{"family": "eye only", "seed": 0} | score(task, None, eye.index, kind, (0,), True) for kind in NOISES]
    w = wp2.weights(family, seed)
    own = [{"family": family, "seed": seed} | score(task, w, outputs, kind, wp2.RHOS) for kind in NOISES]
    return (own + rows,), "; ".join(f"{r['noise']} {r['error']:.2f} (rho {r['rho']})" for r in own)


@lru_cache(maxsize=2)
def trained(name):
    """The real network with a readout trained on one task (relative noise), at the best recurrent strength."""
    task = TASKS.get(name) or wp2.TASKS[name]
    _, _, outputs = wp2.setup()
    w, tried, noise = wp2.weights("real", 0), {}, {}
    for rho in (0.1, 0.25, 0.5, 1):  # both tasks chose one of these in the first run
        noise[rho] = wp2.NOISE = relative_noise(task, w, outputs, rho)
        tried[rho] = wp2.fit_and_validate(task, w, outputs, rho)
    rho = min(tried, key=lambda r: tried[r][0])
    return task, w, rho, noise[rho], tried[rho][2]


def silence(job):
    name, label, draw, silenced = job
    task, w, rho, noise, readout = trained(name)
    _, _, outputs = wp2.setup()
    wp2.NOISE = noise
    cut = lesioned(w, silenced)
    brain = lambda n, seed: wp2.make_brain(cut, outputs, rho, False, n, seed)  # noqa: E731
    return {"task": name, "silenced": label, "draw": draw, "neurons": len(silenced), "rho": rho,
            "error": wp2.test(task, readout, brain)["error"].mean()}


def rely(draws=20, workers=8):
    net, _, _ = wp2.setup()
    types = net.nodes.cell_type.fillna("")
    groups = {name: np.flatnonzero(types.str.fullmatch(pattern)) for name, pattern in GROUPS.items()}
    pool = np.flatnonzero((net.nodes.super_class == "visual_projection") & ~types.str.fullmatch("|".join(GROUPS.values())))
    rng = np.random.default_rng(65)
    jobs = [("nothing", 0, np.empty(0, int))] + [(name, 0, cells) for name, cells in groups.items()]
    for like in ("LC10", "LC10a", "LC4 and LPLC2"):  # as many random visual projection neurons
        jobs += [(f"random, as many as {like}", d, rng.choice(pool, len(groups[like]), replace=False)) for d in range(draws)]
    jobs = [(task, *j) for task in ("chase", "bar") for j in jobs]  # one task after the other: fewer readouts to train
    with ProcessPoolExecutor(workers) as workers_:
        rows = []
        for row in workers_.map(silence, jobs, chunksize=4):
            rows.append(row)
            print(row, flush=True)
            wp2.save_table(rows, wp2.OUT / RELY)
    report_rely()


def report_rely():
    data = pd.read_csv(wp2.OUT / RELY)
    for task, block in data.groupby("task"):
        intact = block[block.silenced == "nothing"].error.iloc[0]
        print(f"\n{task}: intact {intact:.1f} degrees")
        for name, group in block[block.silenced != "nothing"].groupby("silenced"):
            print(f"  {name} ({group.neurons.iloc[0]} neurons): {group.error.mean():.1f} "
                  f"({group.error.min():.1f} to {group.error.max():.1f}, n = {len(group)})")
        for like in ("LC10", "LC10a", "LC4 and LPLC2"):
            own = block[block.silenced == like].error.iloc[0]
            random = block[block.silenced == f"random, as many as {like}"].error
            print(f"  {like} against random: {(random < own).sum()} of {len(random)} draws hurt less, "
                  f"Crawford-Howell p {wp2.crawford_howell(own, random)[2]:.3g}")


def evaluate(job):
    family, seed = job
    _, eye, outputs = wp2.setup()
    rows, motion = [], []
    if family == "real":  # the reference points are run along with the real network
        for task in TASKS.values():
            for name, policy in (("ideal", task.module.ideal_policy), ("no control", lambda seen, state: 0.0)):
                result = task.run(None, eye, task.episodes("test"), policy)
                rows.append({"family": name, "seed": 0, "task": task.name, "error": result["error"].mean()})
            rows += [{"family": "eye only", "seed": 0} | score(task, None, eye.index, kind, (0,), True)
                     for kind in NOISES]
        motion.append({"family": "eye only", "seed": 0, "readout": "eye", "rho": 0,
                       "r2": motion_knowledge(None, eye.index, 0, True)[1]})
    w = wp2.weights(family, seed)
    own = [{"family": family, "seed": seed} | score(task, w, outputs, kind, wp2.RHOS)
           for task in TASKS.values() for kind in NOISES]
    own_motion = motion_rows(family, seed, w)
    note = "; ".join([f"{r['task']} {r['noise']} {r['error']:.2f} (rho {r['rho']})" for r in own]
                     + [f"motion from {r['readout']} R2 {r['r2']:.2f}" for r in own_motion])
    return (own + rows, own_motion + motion), note


def report():
    data = pd.read_csv(wp2.OUT / RESULTS)
    reference = data[data.family.isin(["ideal", "no control"])].set_index(["task", "family"]).error
    rows = []
    for (task, noise), block in data[data.noise.notna()].groupby(["task", "noise"]):
        real = block[block.family == "real"].error.iloc[0]
        room = reference[task, "no control"] - reference[task, "ideal"]
        tested = []
        for family, group in block[~block.family.isin(["real", "eye only"])].groupby("family"):
            t, _, p = wp2.crawford_howell(real, group.error)
            tested.append({"task": task, "noise": noise, "real": real, "family": family, "networks": len(group),
                           "null_mean": group.error.mean(), "real_better_by_share": (group.error.mean() - real) / room,
                           "p": p})
        for r, p in zip(tested, wp2.holm([np.nan_to_num(r["p"], nan=1.0) for r in tested])):
            rows.append(r | {"p_holm": p, "eye_only": block[block.family == "eye only"].error.iloc[0],
                             "ideal": reference[task, "ideal"], "no_control": reference[task, "no control"]})
    summary = pd.DataFrame(rows)
    summary.to_csv(wp2.OUT / SUMMARY, index=False)
    print(summary.round(3).to_string(index=False))
    if (wp2.OUT / RELY).exists():
        report_rely()
    if not (wp2.OUT / MOTION).exists():  # `chase` alone
        return
    motion = pd.read_csv(wp2.OUT / MOTION)
    print("\nR^2 of the rotation speed of the stripes")
    print(motion.pivot_table(index="readout", columns="family", values="r2").round(3).to_string())


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command in ("run", "chase"):
        nulls, workers = (int(a) for a in (sys.argv[2:4] + ["6", "8"][len(sys.argv[2:4]):]))
        wp2.FAMILIES = FAMILIES
        if command == "run":
            run_all(evaluate, (RESULTS, MOTION), nulls, workers)
        else:
            run_all(evaluate_chase, (RESULTS,), nulls, workers)
    elif command == "rely":
        rely(*(int(a) for a in sys.argv[2:4]))
    else:
        report()
