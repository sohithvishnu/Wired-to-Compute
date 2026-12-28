"""E1 chasing: keep a small moving target straight ahead, as males do when courting.

The bar task with a fly-sized target: a disc 10 degrees across that wanders
sideways like the bar and slowly up and down. Only the sideways angle counts.
"""

from __future__ import annotations

import numpy as np

from tasks import bar
from tasks.common import BURN_IN, Recorder

RADIUS = 5.0               # degrees
ELEVATION = (10.0, 15.0)   # mean and spread of the target's height, degrees


def heights(steps, episodes, rng):
    """Slow random up and down movement of the target (steps x episodes)."""
    return ELEVATION[0] + bar.drift(steps, episodes, rng, sd=ELEVATION[1], memory=0.98)


def screens(eye, angle, elevation):
    """(pixels x episodes) screens with a disc at (angle, elevation)."""
    az, el = np.meshgrid(eye.azimuth, eye.elevation)
    d_az = bar.wrap(az.ravel()[:, None] - angle[None, :])
    d_el = el.ravel()[:, None] - elevation[None, :]
    return (d_az**2 + d_el**2 <= RADIUS**2).astype(np.float32)


def collect(brain, eye, episodes, steps, rng, every=3):
    """Open-loop training data: the target wanders over the visible field."""
    angle = rng.uniform(-140, 140, episodes)
    velocity = bar.drift(steps, episodes, rng, sd=6.0)
    elevation = heights(steps, episodes, rng)
    store = Recorder(steps, every)
    for t in range(steps):
        store.add(t, brain.step(screens(eye, angle, elevation[t])), bar.ideal(angle))
        angle = angle + velocity[t]
        bounce = np.abs(angle) > 150
        angle = np.where(bounce, np.sign(angle) * 300 - angle, angle)
        velocity[t + 1:, bounce] *= -1
    return store.result()


def episodes(n, steps, seed):
    rng = np.random.default_rng(seed)
    return {"start": rng.uniform(-120, 120, n), "velocity": bar.drift(steps, n, rng),
            "elevation": heights(steps, n, rng)}


def run(brain, eye, spec, policy):
    """Mean |angle| per episode in degrees, as `error` and as `score`."""
    angle, velocity = spec["start"].copy(), spec["velocity"]
    error = np.zeros(len(angle))
    for t, v in enumerate(velocity):
        seen = brain.step(screens(eye, angle, spec["elevation"][t])) if brain is not None else None
        turn = np.clip(policy(seen, angle), -1, 1) if t >= BURN_IN else 0.0
        angle = bar.wrap(angle + v - bar.MAX_TURN * turn)
        if t >= BURN_IN:
            error += np.abs(angle)
    error /= len(velocity) - BURN_IN
    return {"error": error, "score": error}


ideal_policy = bar.ideal_policy
