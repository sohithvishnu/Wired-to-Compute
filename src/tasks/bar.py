"""T1 bar fixation: turn so that a drifting bar stays straight ahead.

Angle > 0 means the bar is to the right; turn > 0 turns right. Many episodes
run side by side: activity is a (neurons x episodes) matrix.
"""

from __future__ import annotations

import numpy as np

MAX_TURN = 8.0      # degrees per step
GAIN_ANGLE = 30.0   # ideal controller: full turn beyond this angle
BAR_WIDTH = 10.0
BURN_IN = 20        # steps before control starts and before scoring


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


class Brain:
    """The reservoir and what the readout sees (`features` rows plus noise)."""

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
        seen = self.x[self.features]
        return (seen + self.noise * self.rng.standard_normal(seen.shape, np.float32)).T


def collect(brain, eye, episodes, steps, rng, every=3):
    """Open-loop training data: bar wandering over the visible field."""
    angle = rng.uniform(-140, 140, episodes)
    velocity = drift(steps, episodes, rng, sd=6.0)
    states, targets = [], []
    for t in range(steps):
        seen = brain.step(screens(eye, angle))
        if t >= BURN_IN and t % every == 0:
            states.append(seen)
            targets.append(ideal(angle))
        angle = angle + velocity[t]
        bounce = np.abs(angle) > 150
        angle = np.where(bounce, np.sign(angle) * 300 - angle, angle)
        velocity[t + 1:, bounce] *= -1
    return np.concatenate(states), np.concatenate(targets)


def closed_loop(brain, eye, start, velocity, policy):
    """Mean |angle| per episode. `policy(seen, angle)` returns turns in [-1, 1].

    `brain` may be None for policies that do not look at the activity.
    """
    angle, error = start.copy(), np.zeros(len(start))
    for t, v in enumerate(velocity):
        seen = brain.step(screens(eye, angle)) if brain is not None else None
        turn = np.clip(policy(seen, angle), -1, 1) if t >= BURN_IN else 0.0
        angle = wrap(angle + v - MAX_TURN * turn)
        if t >= BURN_IN:
            error += np.abs(angle)
    return error / (len(velocity) - BURN_IN)
