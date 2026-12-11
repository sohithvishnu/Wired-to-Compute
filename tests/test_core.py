import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from networks import Network, coarse_network, visual_to_motor  # noqa: E402
from reservoir import Readout, normalise, spectral_radius      # noqa: E402


def toy():
    # R7 -> a -> descending; "dead" is reached but leads nowhere.
    nodes = pd.DataFrame({
        "cell_type": ["R7", "a", "d", "dead", "a"],
        "super_class": ["sensory", "central", "descending", "central", "central"],
        "hemibrain_type": [None] * 5, "root_id": range(5)})
    edges = pd.DataFrame({"pre": [0, 1, 1, 0], "post": [1, 2, 3, 4],
                          "weight": [5, 6, 7, 8], "sign": [-1, 1, 1, -1]})
    return Network(nodes, edges)


def test_matrix_is_post_by_pre_and_signed():
    assert toy().matrix()[1, 0] == -5


def test_visual_to_motor_keeps_only_paths():
    assert visual_to_motor(toy()).nodes.cell_type.tolist() == ["R7", "a", "d"]


def test_coarse_network_sums_weights():
    c = coarse_network(toy(), "cell_type")
    link = c.edges[(c.edges.pre == 0) & (c.edges.post == 1)].iloc[0]
    assert (c.n, link.weight, link.sign) == (4, 13, -1)


def test_normalise_gives_radius_one():
    w = sparse.random(60, 60, 0.2, random_state=1, format="csr")
    assert np.isclose(spectral_radius(normalise(w)), 1, atol=1e-4)


def test_readout_learns_a_linear_target():
    x = np.random.default_rng(0).standard_normal((100, 5))
    y = x @ np.arange(5.0)
    assert np.allclose(Readout().fit(x, y, 1e-8).predict(x), y)


def random_net(n=80, m=900, seed=0):
    from nullmodels import _random_links
    rng = np.random.default_rng(seed)
    pre, post = _random_links(n, m, rng)
    node_sign = rng.choice([-1, 1], n)
    nodes = pd.DataFrame({"region": rng.choice(list("abc"), n)})
    return Network(nodes, pd.DataFrame(
        {"pre": pre, "post": post, "weight": rng.integers(5, 50, m),
         "sign": node_sign[pre]}))


def test_null_models_keep_what_they_claim():
    from nullmodels import sample
    net = random_net()
    pairs = lambda x: sorted(zip(x.nodes.region.to_numpy()[x.edges.pre],
                                 x.nodes.region.to_numpy()[x.edges.post]))
    for family in ("N0", "N1", "N2", "N3", "N4"):
        e = sample(net, family, 1).edges
        assert len(e) == 900 and not (e.pre == e.post).any()
        assert not e.duplicated(["pre", "post"]).any()
        assert sorted(e.weight) == sorted(net.edges.weight)
        if family != "N0":
            for end in ("pre", "post"):
                assert (np.bincount(e[end], minlength=80)
                        == np.bincount(net.edges[end], minlength=80)).all()
        if family in ("N2", "N3", "N4"):  # Dale's law
            assert (e.groupby("pre").sign.nunique() == 1).all()
        if family == "N3":
            assert pairs(sample(net, "N3", 1)) == pairs(net)


def test_motif_counts_match_brute_force():
    from metrics import signed
    net = random_net(25, 150)
    s = np.zeros((25, 25))
    s[net.edges.pre, net.edges.post] = net.edges.sign
    ffi = sum(s[a, b] == 1 and s[b, c] == -1 and s[a, c] == 1
              for a in range(25) for b in range(25) for c in range(25))
    pair = np.sign(s + s.T)
    tri = [pair[a, b] * pair[b, c] * pair[a, c] for a in range(25)
           for b in range(a + 1, 25) for c in range(b + 1, 25)]
    tri = [t for t in tri if t]
    result = signed(net)
    assert result["ff_ei"] == ffi
    assert np.isclose(result["balance"], np.mean(np.array(tri) > 0))


def test_ideal_controller_keeps_the_bar_in_front():
    from types import SimpleNamespace
    from tasks import bar
    eye = SimpleNamespace(azimuth=np.arange(-177.5, 180, 5), shape=(2, 72))
    rng = np.random.default_rng(0)
    start, velocity = rng.uniform(-120, 120, 20), bar.drift(200, 20, rng)
    still = bar.closed_loop(None, eye, start, velocity, lambda s, a: np.zeros(20))
    good = bar.closed_loop(None, eye, start, velocity, lambda s, a: bar.ideal(a))
    assert good.mean() < 20 < 40 < still.mean()


def test_ridge_path_matches_direct_solution():
    from reservoir import ridge_path
    rng = np.random.default_rng(1)
    x = rng.standard_normal((50, 300)).astype(np.float32)
    y = rng.standard_normal(50)
    z = (x - x.mean(0)) / x.std(0)
    for penalty, r in zip((1.0, 100.0), ridge_path(x, y, (1.0, 100.0), chunk=64)):
        dual = np.linalg.solve(z @ z.T + penalty * np.eye(50), y - y.mean())
        assert np.allclose(r.weight, z.T @ dual, atol=1e-3)


def test_pong_ideal_controller_returns_the_ball():
    from types import SimpleNamespace
    from tasks import pong
    eye = SimpleNamespace(azimuth=np.arange(-177.5, 180, 5), elevation=np.arange(-57.5, 75, 5))
    spec = pong.episodes(30, 400, 0)
    for hidden in (False, True):
        good = pong.run(None, eye, spec, pong.ideal_policy, hidden=hidden)
        still = pong.run(None, eye, spec, lambda s, g: 0.0, hidden=hidden)
        assert good["score"].mean() > 0.95 and still["score"].mean() < 0.4
        assert good["landings"].min() >= 4


def test_pong_hides_the_ball_in_the_band():
    from types import SimpleNamespace
    from tasks import pong
    eye = SimpleNamespace(azimuth=np.arange(-177.5, 180, 5), elevation=np.arange(-57.5, 75, 5))
    spec = pong.episodes(2, 10, 0)
    shown, hidden = pong.Game(spec, False), pong.Game(spec, True)
    for g in (shown, hidden):
        g.by[:] = 0.35
    assert shown.screens(eye).sum() > hidden.screens(eye).sum()


def test_crawford_howell_matches_hand_computation():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    from scipy import stats
    from wp2 import crawford_howell
    controls = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    t, df, p = crawford_howell(10.0, controls)
    expected = (10 - 3) / (controls.std(ddof=1) * np.sqrt(1.2))
    assert np.isclose(t, expected) and df == 4
    assert np.isclose(p, 2 * stats.t.sf(expected, 4))
    assert np.isclose(crawford_howell(3.0, controls)[2], 1.0)
