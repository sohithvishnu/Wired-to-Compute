"""B4: what the network knows about the Pong game, real wiring against the nulls.

    .venv/bin/python experiments/wp2_decoding.py run [seeds_per_family] [workers]
    .venv/bin/python experiments/wp2_decoding.py report

Open-loop Pong. The paddle wanders at random, independently of the ball, so
the eye learns nothing about the ball from where the paddle is (in the WP2
training data the paddle follows the ball). Linear ridge readouts decode six
game variables from three sources: the eye's own drive (no brain), the
descending neurons, and all neurons. The variables are the ball's position
(x and height), its velocity (x and height), the paddle's position and the
ideal move. Each readout picks its penalty per variable on validation
episodes and is scored by R^2 on test episodes.

Two sets of rows:

* every step;
* the band: steps when the ball is between heights HIDDEN[0] and HIDDEN[1].
  In the hidden-ball game the ball is invisible there, so the eye carries
  nothing about it, and whatever a readout finds must have been remembered.
  In the visible game the same band is the control.

Each network runs at the rho it chose for its descending readout in WP2
(results/wp2_tasks.csv: the pong rho for the visible game, the pong_hidden rho
for the hidden one), with WP2's readout noise. Every run records all neurons;
the descending readout uses their columns.

Outputs: results/wp2_decoding.csv (one row per network, game, source and row
set). `run` is resumable.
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
from tasks import pong  # noqa: E402
from tasks.common import BURN_IN, Brain  # noqa: E402
from wp2_memory import fit  # noqa: E402

EVERY = 3
SPLITS = {"train": (24, 250, 31), "valid": (8, 250, 32), "test": (8, 250, 33)}  # episodes, steps, seed
TARGETS = ("ball_x", "ball_height", "ball_vx", "ball_vy", "paddle_x", "ideal_move")
PENALTIES = tuple(10.0 ** k for k in range(8))
GAMES = {"visible": "pong", "hidden": "pong_hidden"}  # game -> WP2 task (for rho)
FAMILIES = ("N0", "N1", "N2", "N3", "N4")
WANDER = 0.3  # paddle: push(t+1) = 0.9 push(t) + WANDER * noise
OUT = ROOT / "results" / "wp2_decoding.csv"


def play(brain, eye, split, hidden):
    """Open-loop Pong with a wandering paddle.

    Returns the rows the readout sees, the targets, and a mask of the band
    rows (ball between HIDDEN[0] and HIDDEN[1], invisible if `hidden`).
    """
    n, steps, seed = SPLITS[split]
    rng = np.random.default_rng(seed)
    game = pong.Game(pong.episodes(n, steps, seed + 1000), hidden)
    times = [t for t in range(BURN_IN, steps) if t % EVERY == 0]
    x, y = None, np.empty((len(times) * n, len(TARGETS)), np.float32)
    band = np.zeros(len(times) * n, bool)
    push = np.zeros(n)
    for t in range(steps):
        seen = brain.step(game.screens(eye))
        if t in times:
            i = times.index(t) * n
            if x is None:
                x = np.empty((len(times) * n, seen.shape[1]), np.float32)
            x[i:i + n] = seen
            y[i:i + n] = np.stack([game.bx, game.by, game.vx, game.vy, game.px,
                                   game.ideal()], axis=1)
            band[i:i + n] = (game.by > pong.HIDDEN[0]) & (game.by < pong.HIDDEN[1])
        push = 0.9 * push + WANDER * rng.standard_normal(n)
        game.advance(t, push, score=False)
    return x, y, band


def predict(x, model):
    """Readout output without standardising (or copying) `x`."""
    mean, std, offset, weight = model
    scaled = weight / std[:, None]  # silent features: std is inf, weight 0
    return x @ scaled + (offset - (mean / std) @ weight)


def r2(pred, y):
    return 1 - ((pred - y) ** 2).sum(axis=0) / ((y - y.mean(axis=0)) ** 2).sum(axis=0)


def readout(x, y, valid, test):
    """Train on `x` (standardised in place), choose a penalty per target on
    `valid`, and return (test R^2, penalty) per target. `valid` and `test` are
    (x, y, mask) with `mask` selecting the rows to score."""
    mean, std, offset, weights = fit(x, y, PENALTIES)
    del x
    xv, yv, mv = valid
    xt, yt, mt = test
    scores = np.array([r2(predict(xv, (mean, std, offset, w))[mv], yv[mv]) for w in weights])
    best = scores.argmax(axis=0)  # per target
    out = []
    for j, k in enumerate(best):
        model = (mean, std, offset[j:j + 1], weights[k][:, j:j + 1])
        out.append((float(r2(predict(xt, model)[mt], yt[mt][:, j:j + 1])[0]), PENALTIES[k]))
    return out


def decode(make_brain, sources, game):
    """Every source and row set for one network and game."""
    _, eye, _ = wp2.setup()
    hidden = game == "hidden"
    data = {split: play(make_brain(SPLITS[split][0], SPLITS[split][2] + 100), eye, split, hidden)
            for split in SPLITS}
    x, y, band = data["train"]
    rows = []
    # `fit` standardises its input in place, so every training matrix is a
    # copy except the very last one (all neurons, every step), which is `x`
    for i, (source, columns) in enumerate(sources):
        for rowset in ("band", "every step"):
            last = i == len(sources) - 1 and rowset == "every step"
            keep = band if rowset == "band" else slice(None)
            if rowset == "band":
                train = x[band] if columns is None else x[:, columns][band]
            elif columns is None:
                train = x if last else x.copy()
            else:
                train = x[:, columns]
            valid, test = ((data[s][0] if columns is None else data[s][0][:, columns],
                            data[s][1], data[s][2] if rowset == "band" else slice(None))
                           for s in ("valid", "test"))
            result = readout(train, y[keep], valid, test)
            del train
            rows.append({"game": game, "readout": source, "rows": rowset,
                         **{f"r2_{t}": r for t, (r, _) in zip(TARGETS, result)},
                         **{f"penalty_{t}": p for t, (_, p) in zip(TARGETS, result)}})
    return rows


def chosen_rho(family, seed, task):
    data = pd.read_csv(ROOT / "results" / "wp2_tasks.csv")
    row = data[(data.family == family) & (data.seed == seed) & (data.task == task)
               & (data.readout == "descending")]
    return float(row.rho.iloc[0])


def evaluate(job):
    """Both games for one network (or for the eye-only baseline)."""
    family, seed = job
    _, eye, outputs = wp2.setup()
    w = None if family == "eye_only" else wp2.weights(family, seed)
    rows = []
    for game, task in GAMES.items():
        if w is None:
            rho, sources = 0.0, [("eye", None)]
        else:
            rho, sources = chosen_rho(family, seed, task), [("descending", outputs), ("all", None)]

        def make_brain(n, s):
            return Brain(w, eye, eye.index if w is None else None, n, np.random.default_rng(s),
                         rho, wp2.ALPHA, wp2.GAIN, wp2.NOISE, from_input=w is None)
        for r in decode(make_brain, sources, game):
            rows.append({"family": family, "seed": seed, "rho": rho, **r})
    return rows


def run(seeds=10, workers=2):
    wp2.setup()
    old = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["family", "seed"])
    done = set(zip(old.family, old.seed))
    jobs = [("eye_only", 0), ("real", 0)] + [(f, s) for s in range(seeds) for f in FAMILIES]
    jobs = [j for j in jobs if j not in done]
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
            pd.DataFrame(rows).to_csv(OUT, index=False)
            minutes = (time.perf_counter() - start) / 60
            print(f"{i}/{len(jobs)} {futures[future]} ({minutes:.0f} min): " + "; ".join(
                f"{r['game']}/{r['readout']}/{r['rows']} ball_x={r['r2_ball_x']:.2f}"
                for r in new), flush=True)


def report():
    data = pd.read_csv(OUT)
    cols = [f"r2_{t}" for t in TARGETS]
    table = data.groupby(["game", "rows", "readout", "family"])[cols].mean()
    table.columns = TARGETS
    with pd.option_context("display.width", 200):
        print("Test R^2 (mean over networks; higher is better)")
        print(table.round(2).to_string())


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    if command == "run":
        run(*(int(a) for a in sys.argv[2:4]))
    else:
        report()
