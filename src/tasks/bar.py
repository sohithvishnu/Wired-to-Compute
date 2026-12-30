"""T1 bar fixation: turn so that a drifting bar stays straight ahead.

Angle > 0 means the bar is to the right; turn > 0 turns right. Many episodes
run side by side: activity is a (neurons x episodes) matrix. `look(eye, angle)`
replaces the bar by another stimulus (experiments/wp2_senses.py).
"""

from __future__ import annotations

import numpy as np

from tasks.common import BURN_IN, Brain, Recorder  # noqa: F401  (Brain re-exported)

MAX_TURN = 8.0      # degrees per step
GAIN_ANGLE = 30.0   # ideal controller: full turn beyond this angle
BAR_WIDTH = 10.0


def wrap(a):
    return (a + 180) % 360 - 180


def drift(steps, episodes, rng, sd=3.0, memory=0.95):
    """Smooth random bar velocity, degrees per step."""
    v = np.zeros((steps, episodes))
    v[0] = sd * rng.standard_normal(episodes)
    for t in range(1, steps):
        v[t] = memory * v[t - 1] + sd * np.sqrt(1 - memory**2) * rng.standard_normal(episodes)
    return v


def screens(eye, angle):
    """(pixels x episodes) screens with a full-height bar at `angle`."""
    columns = (np.abs(wrap(eye.azimuth[:, None] - angle[None, :])) <= BAR_WIDTH / 2)
    return np.tile(columns, (eye.shape[0], 1)).astype(np.float32)


def ideal(angle):
    return np.clip(angle / GAIN_ANGLE, -1, 1)


def collect(brain, eye, episodes, steps, rng, every=3, look=screens):
    """Open-loop training data: bar wandering over the visible field."""
    angle = rng.uniform(-140, 140, episodes)
    velocity = drift(steps, episodes, rng, sd=6.0)
    store = Recorder(steps, every)
    for t in range(steps):
        store.add(t, brain.step(look(eye, angle)), ideal(angle))
        angle = angle + velocity[t]
        bounce = np.abs(angle) > 150
        angle = np.where(bounce, np.sign(angle) * 300 - angle, angle)
        velocity[t + 1:, bounce] *= -1
    return store.result()


def closed_loop(brain, eye, start, velocity, policy, look=screens):
    """Mean |angle| per episode. `policy(seen, angle)` returns turns in [-1, 1].

    `brain` may be None for policies that do not look at the activity.
    """
    angle, error = start.copy(), np.zeros(len(start))
    for t, v in enumerate(velocity):
        seen = brain.step(look(eye, angle)) if brain is not None else None
        turn = np.clip(policy(seen, angle), -1, 1) if t >= BURN_IN else 0.0
        angle = wrap(angle + v - MAX_TURN * turn)
        if t >= BURN_IN:
            error += np.abs(angle)
    return error / (len(velocity) - BURN_IN)


# The interface experiments/wp2.py uses for every task.

def episodes(n, steps, seed):
    rng = np.random.default_rng(seed)
    return {"start": rng.uniform(-120, 120, n), "velocity": drift(steps, n, rng)}


def run(brain, eye, spec, policy, look=screens):
    """Per-episode `error` (lower is better; used to choose settings) and `score`.

    For the bar both are the mean |angle| in degrees. `policy(seen, angle)`.
    """
    error = closed_loop(brain, eye, spec["start"], spec["velocity"], policy, look)
    return {"error": error, "score": error}


def ideal_policy(seen, state):
    return ideal(state)
