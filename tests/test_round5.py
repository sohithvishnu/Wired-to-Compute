import struct
import sys
from copy import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments"), str(ROOT / "data")]

import neuron_shapes as shapes          # noqa: E402
import wp2                              # noqa: E402
import wp2_memory as memory             # noqa: E402
import wp2_tradeoff as tradeoff         # noqa: E402
import wp4_transplant as transplant     # noqa: E402
from networks import Network            # noqa: E402
from nullmodels import sample           # noqa: E402
from reservoir import ridge_path        # noqa: E402
from wp2_layers import within_layers    # noqa: E402
from wp2_mechanism import hop_distance  # noqa: E402


def layered(n=600, links=9000, seed=0):
    """A small network with 30 eye cells whose links mostly go one step further from the eye."""
    rng = np.random.default_rng(seed)
    layer = np.r_[np.zeros(30, int), rng.integers(1, 5, n - 30)]
    pre, post = rng.integers(0, n, (2, 6 * links))
    keep = (pre != post) & (layer[post] - layer[pre] <= 1) & (layer[post] > 0)
    key = pd.unique(pre[keep] * n + post[keep])[:links]
    nodes = pd.DataFrame({"cell_type": np.where(np.arange(n) < 30, "L1", "x"), "region": "A"})
    edges = pd.DataFrame({"pre": key // n, "post": key % n, "weight": rng.integers(5, 50, len(key)),
                          "sign": rng.choice([-1, 1], n)[key // n]})
    return Network(nodes, edges)


def check_same_distances(old, new):
    eye = np.arange(30)
    assert np.array_equal(hop_distance(old.matrix(signed=False), eye), hop_distance(new.matrix(signed=False), eye))
    for end in ("pre", "post"):
        assert np.array_equal(np.bincount(old.edges[end], minlength=old.n), np.bincount(new.edges[end], minlength=old.n))
    assert not new.edges.duplicated(["pre", "post"]).any() and not (new.edges.pre == new.edges.post).any()


def test_n8_keeps_every_distance_from_the_eye():
    net = layered()
    null = sample(net, "N8", 0)
    check_same_distances(net, null)
    assert (null.edges.post.to_numpy() != net.edges.post.to_numpy()).mean() > 0.5


def test_n1_does_not_keep_the_distances():
    net, eye = layered(), np.arange(30)
    null = sample(net, "N1", 0)
    assert not np.array_equal(hop_distance(net.matrix(signed=False), eye), hop_distance(null.matrix(signed=False), eye))


def test_every_network_is_measured_on_its_own_wiring(monkeypatch):
    """A worker that had measured a rewired network used to give its wiring to the null model that came next."""
    seen = []
    monkeypatch.setattr(wp2, "setup", lambda: (None, None, None))
    monkeypatch.setattr(wp2, "weights", lambda family, seed: f"{family}-{seed}")
    monkeypatch.setattr(tradeoff, "build", lambda share, seed: layered(seed=seed))
    monkeypatch.setattr(memory, "noise_for", lambda w, rho, relative: seen.append(w) or 1 / 0)  # stops there
    for job in (("0.01", 0), ("N5", 1), ("0.03", 1)):
        with pytest.raises(ZeroDivisionError):
            tradeoff.evaluate(job)
    assert seen[1] == "N5-1" and abs(seen[0] - seen[2]).sum() > 0


def test_rewiring_within_layers_moves_the_given_share():
    net = layered()
    new = within_layers(net, 0.1, 1)
    check_same_distances(net, new)
    moved = (new.edges.post.to_numpy() != net.edges.post.to_numpy()).mean()
    assert 0.07 < moved <= 0.1


def test_skeleton_bundles_and_reduction():
    # the public server keeps neuron 720575940639314229 (DNge141) in the second half of bundle 7dee
    code = shapes.murmur(720575940639314229)
    assert (code & 1, f"{code >> 1 & 0xFFFF:04x}") == (1, "7dee")
    xyz = np.array([[0, 0, 0], [1000, 0, 0]], "<f4")
    data = struct.pack("<II", 2, 1) + xyz.tobytes() + np.array([0, 1], "<u4").tobytes() + np.array([90, 90], "<f4").tobytes()
    points, links, radius = shapes.unpack(data)
    cells = shapes.reduce((points, links, radius))
    assert np.array_equal(points, xyz) and links.tolist() == [[0, 1]]
    assert cells[:, 0].tolist() == [0, 1, 2, 3, 4] and (cells[:, 3] == 4).all()  # a 1 um thread fills five 0.2 um cells


def readout(k=5, steps=400):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(steps, 2 * k)) * rng.uniform(0.5, 3, 2 * k) + rng.normal(size=2 * k)
    y = x @ rng.normal(size=2 * k) + 0.1 * rng.normal(size=steps)
    return x, y, ridge_path(x, y, [1.0])[0]


def test_mirrored_readout_turns_the_other_way():
    k = 5
    x, _, r = readout(k)
    assert np.allclose(transplant.flipped(r, k).predict(x[:, np.r_[k:2 * k, 0:k]]), -r.predict(x), atol=1e-4)


def test_rescaling_undoes_a_change_of_scale():
    x, _, r = readout()
    other = 7 * x + 3
    assert np.allclose(transplant.rescaled(copy(r), other).predict(other), r.predict(x), atol=1e-3)
