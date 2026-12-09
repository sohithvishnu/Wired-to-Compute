"""Pieces shared by the closed-loop tasks.

Many episodes run side by side: activity is a (neurons x episodes) matrix.
"""

from __future__ import annotations

import numpy as np

BURN_IN = 20  # steps before control starts and before scoring


class Brain:
    """The reservoir and what the readout sees (`features` rows plus noise).

    `features=None` reads every neuron. `from_input=True` is the no-brain
    baseline: the readout sees the eye's drive itself.
    """

    def __init__(self, w, eye, features, episodes, rng, rho, alpha, gain, noise,
                 from_input=False):
        self.w = None if from_input else (rho * w).astype(np.float32)
        self.B, self.features = eye.B, features
        self.alpha, self.gain, self.noise, self.rng = alpha, gain, noise, rng
        self.x = np.zeros((eye.B.shape[0], episodes), np.float32)

    def step(self, screen):
        u = self.B @ screen
        if self.w is None:  # baseline: read the eye itself, no brain
            self.x = u
        else:
            drive = np.tanh(self.w @ self.x + self.gain * u)
            self.x = (1 - self.alpha) * self.x + self.alpha * drive
        seen = self.x if self.features is None else self.x[self.features]
        seen = seen + self.noise * self.rng.standard_normal(seen.shape, np.float32)
        return seen.T


class Recorder:
    """Training rows (brain states) and targets, stored without copies.

    A readout from all ~125k neurons needs about 1 GB per training set, so
    rows go straight into one preallocated float32 array.
    """

    def __init__(self, steps, every):
        self.times = [t for t in range(BURN_IN, steps) if t % every == 0]
        self.x = self.y = None
        self.k = 0

    def add(self, t, seen, target):
        if t not in self.times:
            return
        n = len(seen)
        if self.x is None:
            self.x = np.empty((len(self.times) * n, seen.shape[1]), np.float32)
            self.y = np.empty(len(self.times) * n)
        self.x[self.k:self.k + n] = seen
        self.y[self.k:self.k + n] = target
        self.k += n

    def result(self):
        return self.x, self.y


def tile(spec: dict, k: int) -> dict:
    """Repeat every episode k times (the last axis indexes episodes)."""
    return {name: np.tile(v, (1,) * (v.ndim - 1) + (k,)) for name, v in spec.items()}
