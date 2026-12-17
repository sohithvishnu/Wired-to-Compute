import sys
from pathlib import Path

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import wp2_mechanism as mechanism  # noqa: E402
import wp2_memory as memory        # noqa: E402


def test_hop_distance_follows_link_direction():
    # links 0 -> 1, 1 -> 2, 3 -> 0; W[i, j] is the link j -> i
    w = sparse.csr_matrix((np.ones(3), ([1, 2, 0], [0, 1, 3])), shape=(4, 4))
    assert mechanism.hop_distance(w, np.array([0])).tolist() == [0, 1, 2, -1]


def test_memory_readout_recovers_a_delay_line():
    # a perfect memory: the state is u(t-1), ..., u(t-K)
    rng = np.random.default_rng(0)
    u = rng.uniform(-1, 1, 1500)
    t = np.arange(memory.K + 1, len(u))
    lagged = np.stack([u[t - d] for d in range(1, memory.K + 1)], axis=1)
    x, y = lagged.astype(np.float32), lagged
    split = 1000
    mean, std, offset, weights = memory.fit(x[:split].copy(), y[:split], penalties=(1e-6,))
    z = memory.standardise(x[split:].copy(), mean, std)
    total, r2 = memory.capacity(z, y[split:], offset, weights[0])
    assert total > memory.K - 0.01
    assert np.all(r2 > 0.999)


def test_memory_capacity_ignores_noise_only_features():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((800, 20)).astype(np.float32)
    y = rng.uniform(-1, 1, (800, memory.K))
    mean, std, offset, weights = memory.fit(x[:600].copy(), y[:600], penalties=(100.0,))
    total, _ = memory.capacity(memory.standardise(x[600:].copy(), mean, std), y[600:],
                               offset, weights[0])
    assert total < 1.0


def test_decoding_predict_needs_no_standardised_copy():
    # predict() on raw rows equals the readout on standardised rows,
    # including a silent feature (std 0 -> no weight)
    import wp2_decoding as decoding
    rng = np.random.default_rng(2)
    x = rng.standard_normal((300, 12)).astype(np.float32) * 3 + 1
    x[:, 4] = 2.0
    y = x[:, :3] @ rng.standard_normal((3, 2)) + 0.5
    mean, std, offset, weights = memory.fit(x[:200].copy(), y[:200], penalties=(1.0,))
    expected = memory.standardise(x[200:].copy(), mean, std) @ weights[0] + offset
    got = decoding.predict(x[200:], (mean, std, offset, weights[0]))
    assert np.allclose(got, expected, atol=1e-4)
    assert np.all(decoding.r2(got, y[200:]) > 0.99)
