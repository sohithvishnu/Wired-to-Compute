"""E2 optomotor reflex: hold still while the striped world turns around you.

The world rotates at a randomly changing speed. The fly speeds its own
rotation up or down so that the stripes stand still on its eyes. Position is
useless here, because all stripes look alike: the brain has to work out from
changes over time how fast and in which direction the stripes move. The eye
alone, one snapshot at a time, cannot do it.

Speeds are in degrees per step; > 0 is rightward. The error is the mean
|slip|, the speed at which the stripes still move across the eye.
"""

from __future__ import annotations

import numpy as np

from tasks.bar import drift
from tasks.common import BURN_IN, Recorder

WAVELENGTH = 30.0   # degrees per stripe pair
MAX_CHANGE = 1.0    # largest change of the fly's own speed per step
GAIN_SLIP = 3.0     # ideal controller: full change beyond this slip
MAX_SPEED = 12.0    # of the fly's own rotation


def screens(eye, phase):
    """(pixels x episodes) screens with vertical stripes shifted by `phase` degrees."""
    wave = 0.5 + 0.5 * np.cos(2 * np.pi * (eye.azimuth[:, None] - phase[None, :]) / WAVELENGTH)
    return np.tile(wave, (eye.shape[0], 1)).astype(np.float32)


def ideal(slip):
    return np.clip(slip / GAIN_SLIP, -1, 1)


def collect(brain, eye, episodes, steps, rng, every=3):
    """Open-loop training data: the fly does not turn and watches the world rotate."""
    phase = rng.uniform(0, WAVELENGTH, episodes)
    speed = drift(steps, episodes, rng, sd=4.0)
    store = Recorder(steps, every)
    for t in range(steps):
        phase = phase + speed[t]
        store.add(t, brain.step(screens(eye, phase)), ideal(speed[t]))
    return store.result()


def episodes(n, steps, seed):
    rng = np.random.default_rng(seed)
    return {"phase": rng.uniform(0, WAVELENGTH, n), "speed": drift(steps, n, rng)}


def run(brain, eye, spec, policy):
    """Mean |slip| per episode (degrees per step), as `error` and as `score`."""
    phase, own = spec["phase"].copy(), np.zeros(len(spec["phase"]))
    error = np.zeros(len(phase))
    for t, speed in enumerate(spec["speed"]):
        slip = speed - own
        phase = phase + slip
        seen = brain.step(screens(eye, phase)) if brain is not None else None
        if t >= BURN_IN:
            error += np.abs(slip)
            own = np.clip(own + MAX_CHANGE * np.clip(policy(seen, slip), -1, 1), -MAX_SPEED, MAX_SPEED)
    error /= len(spec["speed"]) - BURN_IN
    return {"error": error, "score": error}


def ideal_policy(seen, slip):
    return ideal(slip)
