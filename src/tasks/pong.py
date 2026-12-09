"""T2 Pong: move a paddle along the bottom of the screen to return the ball.

The arena fills the front of the fly's view. x in [-1, 1] spans azimuth
-AZIMUTH..AZIMUTH (both eyes see the middle), and y in [0, 1] spans elevation
BOTTOM..TOP. The paddle slides along y = 0. The ball bounces off the side
walls and the top. If it reaches y = 0 within PADDLE of the paddle's centre
it is returned; otherwise it is lost and a new ball starts near the top.

Two levels (proposal, T2):
* visible: the ball is always drawn;
* hidden: the ball is not drawn while HIDDEN[0] < y < HIDDEN[1]. It reappears
  only a few steps before it lands, so the readout must carry the ball's
  position and direction through the gap: a memory test.

The ideal controller always knows where the ball is and moves the paddle
under it. Score: the share of balls returned.
"""

from __future__ import annotations

import numpy as np

from tasks.common import BURN_IN, Recorder

AZIMUTH = 75.0               # degrees at x = +-1
BOTTOM, TOP = -40.0, 50.0    # elevation (degrees) at y = 0 and y = 1
BALL_RADIUS = 7.0            # degrees
PADDLE = 0.2                 # half-width, arena units (15 degrees)
PADDLE_HEIGHT = 8.0          # degrees
PADDLE_SPEED = 0.06          # arena units per step at full speed
SPEED_X = 0.04               # largest horizontal ball speed, units per step
SPEED_Y = (0.03, 0.05)       # vertical ball speed range, units per step
KICK = 0.015                 # random change of horizontal speed on a return
RESTART_Y = 0.9              # where a new ball starts
HIDDEN = (0.15, 0.55)        # band where the ball is invisible (hidden level)
GAIN_DISTANCE = 0.1          # ideal controller: full speed beyond this distance


class Game:
    """Many Pong games side by side. All randomness comes from `spec`, drawn
    in advance, so every controller faces the same balls."""

    def __init__(self, spec, hidden):
        self.spec, self.hidden = spec, hidden
        self.bx, self.by = spec["bx"].copy(), np.full(len(spec["bx"]), RESTART_Y)
        self.vx, self.vy = spec["vx"].copy(), -spec["vy"].copy()
        self.px = spec["px"].copy()
        n = len(self.bx)
        self.returned, self.missed, self.distance = np.zeros(n), np.zeros(n), np.zeros(n)

    def screens(self, eye):
        """(pixels x episodes) screens with the ball and the paddle."""
        az, el = np.meshgrid(eye.azimuth, eye.elevation)
        az, el = az.ravel()[:, None], el.ravel()[:, None]
        ball_az = AZIMUTH * self.bx
        ball_el = BOTTOM + (TOP - BOTTOM) * self.by
        ball = (az - ball_az) ** 2 + (el - ball_el) ** 2 <= BALL_RADIUS**2
        if self.hidden:
            ball &= ~((self.by > HIDDEN[0]) & (self.by < HIDDEN[1]))
        paddle = ((np.abs(az - AZIMUTH * self.px) <= AZIMUTH * PADDLE)
                  & (np.abs(el - BOTTOM) <= PADDLE_HEIGHT / 2))
        return (ball | paddle).astype(np.float32)

    def ideal(self):
        return np.clip((self.bx - self.px) / GAIN_DISTANCE, -1, 1)

    def advance(self, t, action, score=True):
        s = self.spec
        self.px = np.clip(self.px + PADDLE_SPEED * np.clip(action, -1, 1), -1, 1)

        self.bx = self.bx + self.vx
        wall = np.abs(self.bx) > 1
        self.bx = np.where(wall, np.sign(self.bx) * 2 - self.bx, self.bx)
        self.vx = np.where(wall, -self.vx, self.vx)
        self.by = self.by + self.vy
        top = self.by > 1
        self.by = np.where(top, 2 - self.by, self.by)
        self.vy = np.where(top, -self.vy, self.vy)

        land = self.by <= 0
        gap = np.abs(self.bx - self.px)
        hit, miss = land & (gap <= PADDLE), land & (gap > PADDLE)
        if score:
            self.returned += hit
            self.missed += miss
            self.distance += np.where(land, gap, 0)
        # returned: bounce up, with a small random change of direction
        self.by = np.where(hit, -self.by, self.by)
        self.vy = np.where(hit, -self.vy, self.vy)
        self.vx = np.where(hit, np.clip(self.vx + s["kick"][t], -SPEED_X, SPEED_X), self.vx)
        # lost: a new ball near the top
        self.bx = np.where(miss, s["new_x"][t], self.bx)
        self.by = np.where(miss, RESTART_Y, self.by)
        self.vx = np.where(miss, s["new_vx"][t], self.vx)
        self.vy = np.where(miss, -s["new_vy"][t], self.vy)


def episodes(n, steps, seed):
    rng = np.random.default_rng(seed)
    return {
        "bx": rng.uniform(-0.8, 0.8, n), "vx": rng.uniform(-SPEED_X, SPEED_X, n),
        "vy": rng.uniform(*SPEED_Y, n), "px": rng.uniform(-0.5, 0.5, n),
        "new_x": rng.uniform(-0.8, 0.8, (steps, n)),
        "new_vx": rng.uniform(-SPEED_X, SPEED_X, (steps, n)),
        "new_vy": rng.uniform(*SPEED_Y, (steps, n)),
        "kick": rng.uniform(-KICK, KICK, (steps, n)),
    }


def collect(brain, eye, n, steps, rng, hidden=False, every=3):
    """Training data. The paddle follows the ideal controller plus slow random
    pushes, so the brain sees the paddle both under the ball and away from it.
    The target is always the ideal move."""
    game = Game(episodes(n, steps, rng.integers(2**32)), hidden)
    push = np.zeros(n)
    store = Recorder(steps, every)
    for t in range(steps):
        target = game.ideal()
        store.add(t, brain.step(game.screens(eye)), target)
        push = 0.9 * push + 0.6 * rng.standard_normal(n)
        game.advance(t, target + push if t >= BURN_IN else 0.0, score=False)
    return store.result()


def run(brain, eye, spec, policy, hidden=False):
    """Closed-loop play. `policy(seen, game)` returns paddle moves in [-1, 1].

    `score` is the share of balls returned. `error`, used to choose settings,
    is the share lost plus a small term for how far the paddle was from the
    ball at each landing (breaks ties between equal shares).
    """
    game = Game(spec, hidden)
    for t in range(len(spec["kick"])):
        seen = brain.step(game.screens(eye)) if brain is not None else None
        action = policy(seen, game) if t >= BURN_IN else 0.0
        game.advance(t, action, score=t >= BURN_IN)
    landings = np.maximum(game.returned + game.missed, 1)
    score = game.returned / landings
    return {"error": 1 - score + 0.01 * game.distance / landings, "score": score,
            "landings": game.returned + game.missed}


def ideal_policy(seen, game):
    return game.ideal()
