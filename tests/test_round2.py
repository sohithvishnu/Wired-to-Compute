import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import spatial                        # noqa: E402
import wp4_biology as biology         # noqa: E402
import wp4_learning as learning       # noqa: E402
import wp4_settings as sweep          # noqa: E402
import wp4_twobrains as twobrains     # noqa: E402
from tasks import chase, optomotor    # noqa: E402


def cloud(n=400, links=6000, seed=0):
    """Neurons in a box of 100 um with random links."""
    rng = np.random.default_rng(seed)
    key = rng.choice(n * n, links + n, replace=False)
    pre, post = key // n, key % n
    keep = pre != post
    return pre[keep][:links], post[keep][:links], rng.uniform(0, 100, (n, 3))


def test_spatial_null_keeps_degrees_and_lengths_but_changes_partners():
    pre, post, position = cloud()
    new, swaps = spatial.swap_partners(pre, post, position, np.random.default_rng(1), rounds=60)
    n = len(position)
    assert np.array_equal(np.bincount(new, minlength=n), np.bincount(post, minlength=n))
    old_bin = spatial.length_bins(np.linalg.norm(position[pre] - position[post], axis=1))
    new_bin = spatial.length_bins(np.linalg.norm(position[pre] - position[new], axis=1))
    # every sender, and every receiver, keeps its number of links at every distance
    for end_old, end_new in ((pre, pre), (post, new)):
        assert np.array_equal(np.sort(end_old * 100 + old_bin), np.sort(end_new * 100 + new_bin))
    key = pre * n + new
    assert len(np.unique(key)) == len(key) and not (pre == new).any()
    assert swaps > 1 and (new == post).mean() < 0.5


def test_spatial_null_leaves_links_without_a_position_alone():
    pre, post, position = cloud()
    position[7] = np.nan
    new, _ = spatial.swap_partners(pre, post, position, np.random.default_rng(1), rounds=20)
    unknown = (pre == 7) | (post == 7)
    assert np.array_equal(new[unknown], post[unknown])


def test_blueprint_null_keeps_types_and_changes_cells():
    pre, post, position = cloud(n=300, links=5000)
    rng = np.random.default_rng(3)
    nodes = pd.DataFrame({"cell_type": rng.choice(["a", "b", "c", None], 300), "hemibrain_type": None,
                          "side": rng.choice(["left", "right"], 300), "super_class": "x", "region": "y"})
    kind = spatial.blueprint(nodes, pre, post)
    apart = spatial.swap_alike(pre, post, kind, np.random.default_rng(4))[0]
    near = spatial.swap_partners(pre, post, position, np.random.default_rng(4), rounds=80, kind=kind)[0]
    for new in (apart, near):
        assert np.array_equal(spatial.blueprint(nodes, pre, new), kind)  # every link keeps its kind
        assert np.array_equal(np.bincount(new, minlength=300), np.bincount(post, minlength=300))
        key = pre * 300 + new
        assert len(np.unique(key)) == len(key) and not (pre == new).any()
    assert (apart == post).mean() < 0.2 and (near == post).mean() < 0.97  # few trades exist in a toy this small
    bins = [spatial.length_bins(np.linalg.norm(position[pre] - position[v], axis=1)) for v in (post, near)]
    assert np.array_equal(*(np.sort(pre * 100 + b) for b in bins))


def test_two_links_of_a_kind_end_up_either_way():
    pre, post, kind = np.array([0, 1]), np.array([2, 3]), np.zeros(2, int)
    ends = {tuple(spatial.swap_alike(pre, post, kind, np.random.default_rng(s))[0]) for s in range(20)}
    assert ends == {(2, 3), (3, 2)}


def eye():
    e = SimpleNamespace(azimuth=np.arange(-177.5, 180, 5.0), elevation=np.arange(-57.5, 75, 5.0))
    e.shape = (len(e.elevation), len(e.azimuth))
    return e


def test_chase_target_is_a_small_disc_at_the_right_place():
    e = eye()
    screen = chase.screens(e, np.array([60.0]), np.array([10.0]))[:, 0].reshape(e.shape)
    rows, columns = np.nonzero(screen)
    assert 1 <= len(rows) <= 9
    assert abs(e.azimuth[columns].mean() - 60) < 3 and abs(e.elevation[rows].mean() - 10) < 3


def test_ideal_controllers_beat_doing_nothing():
    for task in (chase, optomotor):
        spec = task.episodes(12, 200, seed=3)
        ideal = task.run(None, eye(), spec, task.ideal_policy)["error"].mean()
        nothing = task.run(None, eye(), spec, lambda seen, state: 0.0)["error"].mean()
        assert ideal < 0.6 * nothing


def test_stripes_move_with_the_phase():
    e = eye()
    still, moved = (optomotor.screens(e, np.array([p]))[:, 0].reshape(e.shape)[0] for p in (0.0, 5.0))
    assert np.allclose(moved[1:], still[:-1], atol=1e-6)  # 5 degrees = one pixel to the right


def test_ridge_without_constant_matches_the_textbook_formula():
    rng = np.random.default_rng(0)
    z, y = rng.standard_normal((20, 50)).astype(np.float32), rng.standard_normal(20)
    weight = learning.learn(z, y, (3.0,))[:, 0]
    expected = np.linalg.solve(z.T @ z + 3.0 * np.eye(50), z.T @ y)
    assert np.allclose(weight, expected, atol=1e-3)


def test_front_rear_index_and_known_directions():
    rows = [{"family": "real", "seed": 0, "neuron": "DNp02", "azimuth": a, "peak": 3.0 if a < 80 else 1.0}
            for a in biology.AZIMUTHS]
    assert np.isclose(biology.front_rear(pd.DataFrame(rows)).loc[("real", 0), "DNp02"], 0.5)
    motion = pd.DataFrame([{"family": "real", "seed": 0, "type": "T4c", "front-to-back": 1.0,
                            "back-to-front": 1.0, "up": 3.0, "down": 1.0}])
    score = biology.direction_scores(motion).iloc[0]
    assert score.best and np.isclose(score.selectivity, 0.5)


def test_settings_are_the_same_for_every_network_and_cover_both_definitions():
    a, b = sweep.settings(20), sweep.settings(20)
    assert a.equals(b)
    assert set(a.matched) == {"radius", "input"}
    assert a.rho.between(0.25, 4).all() and a.alpha.between(0.1, 0.9).all()


def test_input_shares_sum_to_the_covered_part_of_the_input():
    edges = pd.DataFrame({"pre": [0, 1, 2, 3], "post": [2, 2, 3, 2], "weight": [10, 30, 5, 60], "sign": 1})
    net = SimpleNamespace(edges=edges)
    share = twobrains.input_shares(net, np.array(["a", "b", "c", "x"], dtype=object), ["a", "b", "c"]).toarray()
    assert np.allclose(share[2], [0.1, 0.3, 0.0])  # type c: 10 + 30 of 100 come from a and b, 60 from an unknown
