import sys
from pathlib import Path

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from spiking import (DELAY, DT, KICK, REFRACTORY, TAU_G, TAU_M, THRESHOLD, W_SYN,  # noqa: E402
                     poisson_trains, simulate)


def plain(w, stimulated, kicks, silenced=()):
    """The same model written out neuron by neuron, for one trial."""
    n, steps = w.shape[0], len(kicks)
    w = w.toarray() * W_SYN
    w[:, list(silenced)] = 0
    v, g, last, spikes = np.zeros(n), np.zeros(n), np.full(n, -10**6), np.zeros((steps, n), bool)
    hold = np.full(n, REFRACTORY)
    hold[stimulated] = 0
    a, b = np.exp(-DT / TAU_M), np.exp(-DT / TAU_G)
    for t in range(steps):
        free = t - last >= hold
        v = np.where(free, v * a + g * TAU_G / (TAU_G - TAU_M) * (b - a), v)
        g = np.where(free, g * b, g)
        fire = free & (v > THRESHOLD)
        if t >= DELAY:
            g += np.where(free, w @ spikes[t - DELAY], 0)
        v[stimulated] += KICK * kicks[t]
        v[fire] = g[fire] = 0
        last[fire], spikes[t] = t, fire
    return spikes.sum(axis=0)


def network(seed=0, n=60):
    rng = np.random.default_rng(seed)
    w = rng.integers(5, 120, (n, n)) * (rng.random((n, n)) < 0.12) * rng.choice([1, 1, -1], n)
    np.fill_diagonal(w, 0)
    return sparse.csc_matrix(w.astype(np.float32))


def test_matches_the_plain_model():
    w, stimulated = network(), np.array([0, 1, 2])
    kicks = poisson_trains(3, 3000, 2, 150, seed=4)
    for silenced in ([], [5, 9, 20]):
        ours = simulate(w, stimulated, kicks, silenced)
        assert (ours[3:].sum(axis=0) > 100).all()  # the network itself is active
        for k in range(2):
            reference = plain(w, stimulated, kicks[:, :, k], silenced)
            assert np.abs(ours[:, k] - reference).max() <= 1  # float32 against float64


def test_silencing_a_silent_neuron_changes_nothing():
    w, kicks = network(1), poisson_trains(2, 1500, 1, 40, seed=0)
    w = sparse.csc_matrix(w.multiply(np.random.default_rng(3).random(w.shape) < 0.35))
    intact = simulate(w, np.array([0, 1]), kicks)
    silent = np.flatnonzero(intact[:, 0] == 0)
    assert len(silent)
    assert (simulate(w, np.array([0, 1]), kicks, silent) == intact).all()


def test_silenced_input_reaches_nobody():
    kicks = poisson_trains(1, 1000, 1, 200, seed=0)
    counts = simulate(network(2), np.array([0]), kicks, [0])
    assert counts[0, 0] > 0 and counts[1:].sum() == 0
