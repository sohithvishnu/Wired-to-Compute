"""Does the verdict depend on settings nobody has measured?

    .venv/bin/python experiments/wp4_settings.py run [nulls_per_family] [workers]
    .venv/bin/python experiments/wp4_settings.py report

The model has four numbers that no connectome contains: how strongly neurons
drive each other (rho), how fast they react (alpha), how strong the input is
(gain) and how noisy the readout is. WP2 varied them one at a time. Here all
four are drawn at random, together and over wide ranges, and every setting is
given to the real network and to nulls alike. The answer is a share: in how
many settings does the real wiring win? (Suggested by Liu 2026, arXiv
2611.14508, who found that such verdicts can flip.)

"The same recurrent strength" can mean two things, and it matters. WP2 scales
every network to spectral radius 1 before applying rho. Small closed loops give
the real network a radius of 1.00 when the inputs of every neuron sum to 1;
random networks reach only about 0.3, so the same rho makes their synapses
three times stronger. Half of the settings therefore match the radius, as in
WP2, and half match the total input of every neuron, which is what a neuron
could regulate itself. The report keeps the two apart.

Scores, for every network and setting:
* trained steering error: readout from the descending neurons, penalty chosen
  on separate examples, closed loop on 12 WP2 test episodes;
* mirror symmetry of left and right partners, and whether DNa02 follows the
  bar's side, both untrained (wp4_innate.py);
* the giant fibre's answer to a looming disc that is left without LPLC2 and
  LC4, untrained; lower means that the escape route is a dedicated one.

A setting counts as a win for the real wiring if it beats the mean of the
null networks of a family. Outputs: results/wp4_settings.csv and
results/wp4_settings_summary.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import wp2  # noqa: E402  (also puts src/ on the path)
import wp4_innate as innate  # noqa: E402
from reservoir import ridge_path  # noqa: E402
from tasks import bar  # noqa: E402
from tasks.common import Brain  # noqa: E402

RESULTS, SUMMARY = "wp4_settings.csv", "wp4_settings_summary.csv"
SETTINGS, TRAIN_EPISODES, TEST_EPISODES = 80, 24, 12
FAMILIES = ("N1", "N3", "N4")
PENALTIES = (1.0, 10.0, 100.0, 1000.0)
SCORES = {  # column -> (label, True if a higher value is better)
    "steering_error": ("trained steering", False),
    "mirror": ("left-right mirror symmetry, untrained", True),
    "DNa02": ("DNa02 follows the bar, untrained", True),
    "escape_left_over": ("dedicated escape route, untrained", False),
}


def settings(count):
    """The same random settings for every network."""
    rng = np.random.default_rng(2611)
    return pd.DataFrame({
        "rho": np.exp(rng.uniform(np.log(0.25), np.log(4), count)),
        "alpha": np.exp(rng.uniform(np.log(0.1), np.log(0.9), count)),
        "gain": np.exp(rng.uniform(np.log(0.5), np.log(20), count)),
        # absolute noise of 1e-5 to 1e-2, or 1% to 100% of each neuron's own spread
        "relative": rng.random(count) < 0.5,
        "noise": 10 ** rng.uniform(0, 1, count),
        "matched": np.where(np.arange(count) % 2 == 0, "radius", "input")})


def noise_level(setting, spread):
    if setting.relative:
        share = 0.01 * setting.noise ** 2
        return (share * np.maximum(spread, max(spread.max() * 1e-6, 1e-12))).astype(np.float32)
    return np.full(len(spread), 1e-5 * setting.noise ** 3, np.float32)


def trained_error(w, eye, outputs, s):
    """Steering error of a readout trained at this setting."""
    def examples(episodes, world):
        brain = Brain(w, eye, outputs, episodes, np.random.default_rng(0), s.rho, s.alpha, s.gain, 0.0)
        return bar.collect(brain, eye, episodes, 150, np.random.default_rng(world))

    (x, y), (xv, yv) = examples(TRAIN_EPISODES, 2), examples(16, 5)
    noise = noise_level(s, x.std(axis=0, dtype=np.float64))
    rng = np.random.default_rng(1)
    x, xv = (v + noise * rng.standard_normal(v.shape, np.float32) for v in (x, xv))
    readouts = ridge_path(x, y, PENALTIES, inplace=True)
    miss = [((np.clip(r.predict(xv), -1, 1) - yv) ** 2).mean() for r in readouts]
    best = readouts[int(np.argmin(miss))]
    brain = Brain(w, eye, outputs, TEST_EPISODES, np.random.default_rng(wp2.SEEDS["test_brain"]),
                  s.rho, s.alpha, s.gain, noise[:, None])
    spec = {name: v[..., :TEST_EPISODES] for name, v in wp2.TASKS["bar"].episodes("test").items()}
    return bar.run(brain, eye, spec, lambda seen, angle: best.predict(seen))["error"].mean()


def untrained(w, net, eye, outputs, pairs, s):
    """Mirror symmetry, DNa02's side and the escape route at this setting."""
    left, right = np.split(innate.tuning(w, s.rho, eye, np.concatenate([pairs.left, pairs.right])), 2)
    k = pairs.index.get_loc("DNa02")
    types, side = net.nodes.cell_type, net.nodes.side
    fibre = np.array([np.flatnonzero((types == innate.ESCAPE) & (side == e))[0] for e in ("left", "right")])
    gate = np.ones((net.n, 4), np.float32)
    gate[np.flatnonzero(types.isin(innate.LOOMING)), 2:] = 0
    drive = (np.tile(u, (1, 2)) for u in innate.disc_inputs(eye, ["loom left", "loom right"]))
    peak = innate.respond(w, s.rho, drive, fibre, gate).max(axis=0)
    whole, cut = peak[0, 0] + peak[1, 1], peak[0, 2] + peak[1, 3]
    return {"mirror": np.nanmedian(innate.correlation(right, left[:, ::-1])),
            "DNa02": float(innate.correlation(right[k] - left[k], bar.ideal(innate.ANGLES))),
            "escape_left_over": cut / whole if whole > 0 else np.nan}


def evaluate(job):
    family, seed = job
    net, eye, outputs = wp2.setup()
    w, pairs = wp2.weights(family, seed), innate.partners(net)
    # wp2.weights divides by the spectral radius, so every row sums to 1 / radius
    radius = 1 / float(np.asarray(abs(w).sum(axis=1)).max())
    rows = []
    for number, setting in settings(SETTINGS).iterrows():
        s = setting.copy()
        if s.matched == "input":
            s["rho"] = setting.rho * radius
        wp2.ALPHA, wp2.GAIN = s.alpha, s.gain  # read by wp4_innate.respond
        rows.append({"family": family, "seed": seed, "setting": number, "radius": radius} | setting.to_dict()
                    | {"steering_error": trained_error(w, eye, outputs, s)}
                    | untrained(w, net, eye, outputs, pairs, s))
    d = pd.DataFrame(rows)
    note = ", ".join(f"{c} {d[c].median():.2f}" for c in SCORES)
    return (rows,), f"medians: {note}"


def verdicts(data):
    """Per score, family and setting: real minus the mean of the nulls."""
    keys = ["setting"]
    real = data[data.family == "real"].set_index(keys)[list(SCORES)]
    nulls = data[data.family != "real"].groupby(["family"] + keys)[list(SCORES)].mean()
    gap = nulls.copy()
    for column, (_, higher) in SCORES.items():
        gap[column] = (real[column].reindex(nulls.index.get_level_values("setting")).to_numpy()
                       - nulls[column]) * (1 if higher else -1)
    return gap


def report():
    data = pd.read_csv(wp2.OUT / RESULTS)
    gap = verdicts(data)
    matched = data.drop_duplicates("setting").set_index("setting").matched
    gap["matched"] = matched.reindex(gap.index.get_level_values("setting")).to_numpy()
    print("share of settings in which the real wiring wins, and its median advantage")
    rows = []
    for (kind, family), block in gap.groupby(["matched", "family"]):
        for column, (label, _) in SCORES.items():
            rows.append({"strength matched by": kind, "score": label, "family": family, "settings": len(block),
                         "wins": (block[column] > 0).mean(), "median advantage": block[column].median()})
    table = pd.DataFrame(rows)
    table.to_csv(wp2.OUT / SUMMARY, index=False)
    print(table.pivot_table(index=["score", "strength matched by"], columns="family",
                            values=["wins", "median advantage"]).round(2).to_string())
    steering = data.pivot_table(index=["matched", "setting", "rho", "alpha", "gain", "relative"], columns="family",
                                values="steering_error").reset_index()
    print("\nmedian steering error over the settings, and share of settings with an error below 40 degrees")
    for kind, block in data.groupby("matched"):
        by = block.groupby("family").steering_error
        print(kind, by.median().round(1).to_dict(), by.apply(lambda e: (e < 40).mean()).round(2).to_dict())
    print("\nwhere the real wiring steers better than N1\n",
          steering[steering.real < steering.N1].sort_values(["matched", "rho"]).round(2).to_string(index=False))


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command == "run":
        nulls, workers = (int(a) for a in (sys.argv[2:4] + ["3", "8"][len(sys.argv[2:4]):]))
        wp2.FAMILIES = FAMILIES
        innate.run_all(evaluate, (RESULTS,), nulls, workers)
    else:
        report()
