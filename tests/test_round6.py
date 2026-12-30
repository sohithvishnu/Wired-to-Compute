import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "experiments")]

import wp2_pong_repeat as again  # noqa: E402
import wp2_senses as senses  # noqa: E402
import wp4_mirror as mirror  # noqa: E402
import wp4_plan as plan    # noqa: E402
from networks import Network  # noqa: E402


def curves(types=40, angles=30, common=0.0, seed=0):
    """Left and right answers of `types` pairs that are mirror images, plus a rise and fall shared by all."""
    rng = np.random.default_rng(seed)
    left = rng.normal(size=(types, angles)) + common * np.cos(np.linspace(-3, 3, angles))
    return left[:, ::-1] + 0.1 * rng.normal(size=left.shape), left


def test_true_partners_are_found():
    s = mirror.scores(mirror.likeness(*curves()))
    assert s["own"] > 0.95 and abs(s["wrong"]) < 0.1 and s["found"] == 1 and s["types"] == 40


def test_a_common_up_and_down_is_not_mirror_symmetry():
    right, _ = curves(common=8)
    _, left = curves(common=8, seed=1)  # partners that have nothing in common but the shared rise and fall
    s = mirror.scores(mirror.likeness(right, left))
    assert s["own"] > 0.8 and abs(s["own_minus_wrong"]) < 0.05 and s["found"] < 0.2


def test_silent_neurons_are_left_out():
    right, left = curves()
    left[3] = 0
    assert mirror.scores(mirror.likeness(right, left))["types"] == 39


def two_kinds(n=400, links=6000, seed=0):
    """A small network in which types A and B on two sides connect with different strength."""
    rng = np.random.default_rng(seed)
    nodes = pd.DataFrame({"cell_type": np.where(rng.random(n) < 0.5, "A", "B"), "hemibrain_type": None,
                          "side": rng.choice(["left", "right"], n), "super_class": "central", "region": "X"})
    code = pd.factorize(nodes.cell_type + nodes.side)[0]
    pre, post = rng.integers(0, n, (2, 6 * links))
    chance = np.random.default_rng(1).random((4, 4))
    keep = (pre != post) & (rng.random(len(pre)) < chance[code[pre], code[post]])
    key = pd.unique(pre[keep] * n + post[keep])[:links]
    sign = np.where(nodes.cell_type == "A", 1, -1)
    return Network(nodes, pd.DataFrame({"pre": key // n, "post": key % n, "weight": rng.integers(5, 50, len(key)),
                                        "sign": sign[key // n]}))


def table_of(net, code):
    k = code.max() + 1
    return np.bincount(code[net.edges.pre] * k + code[net.edges.post], minlength=k * k).reshape(k, k)


def test_a_coarse_plan_keeps_its_table_and_the_degrees():
    net = two_kinds()
    for level in ("sides only", "cell types"):
        code = plan.groups(net, level)
        new = plan.coarse(net, code, 0)
        assert np.array_equal(table_of(net, code), table_of(new, code))
        for end in ("pre", "post"):
            assert np.array_equal(np.bincount(net.edges[end], minlength=net.n), np.bincount(new.edges[end], minlength=net.n))
        assert not new.edges.duplicated(["pre", "post"]).any() and (new.edges.post != net.edges.post).mean() > 0.5


def test_a_network_drawn_from_a_plan_follows_the_table():
    net = two_kinds()
    code = plan.groups(net, "cell types")
    new, full = plan.draw(net, code, net.nodes, code, 0)
    assert full == 0 and np.array_equal(table_of(net, code), table_of(new, code))
    assert not new.edges.duplicated(["pre", "post"]).any() and (new.edges.pre != new.edges.post).all()
    assert (new.edges.sign.to_numpy() == np.where(net.nodes.cell_type.to_numpy()[new.edges.pre] == "A", 1, -1)).all()


def test_a_plan_grows_with_the_number_of_receivers():
    net = two_kinds()
    code = plan.groups(net, "cell types")
    twice = pd.concat([net.nodes, net.nodes], ignore_index=True)
    new, _ = plan.draw(net, code, twice, np.r_[code, code], 0)
    assert len(new.edges) == 2 * len(net.edges)


def test_a_finer_plan_is_longer_and_leaves_less_open():
    net = two_kinds()
    short, long = (plan.bits(net, plan.groups(net, level)) for level in ("sides only", "cell types"))
    assert short["plan_mbit"] < long["plan_mbit"] and short["left_open_mbit"] > long["left_open_mbit"]


def test_types_with_the_same_wiring_are_merged():
    rng = np.random.default_rng(0)
    n, kinds = 600, np.repeat(np.arange(6), 100)  # types 0-2 send to 3, types 3-5 send to 0
    pre = rng.integers(0, n, 20_000)
    post = np.where(kinds[pre] < 3, 300, 0) + rng.integers(0, 100, len(pre))
    nodes = pd.DataFrame({"cell_type": [f"T{k}" for k in kinds], "hemibrain_type": None, "super_class": "x", "region": "y"})
    net = Network(nodes, pd.DataFrame({"pre": pre, "post": post, "weight": 5, "sign": 1}))
    merged = plan.merge_types(net, sizes=(4,), dimensions=4).set_index("type")["4 groups"]
    assert merged["T1"] == merged["T2"] and merged["T4"] == merged["T5"] and merged["T1"] != merged["T4"]


def test_a_source_on_the_right_drives_the_right_side_up():
    nodes = pd.DataFrame({"cell_type": "x", "super_class": ["ascending"] * 4 + ["central"], "cell_class": "AN",
                          "side": ["left", "right", "left", "center", "right"]})
    entry = senses.organ(nodes, "body")
    drive = entry.B @ senses.two_sides(entry, np.array([90.0, -90.0]))
    assert np.allclose(drive, [[-1, 1], [1, -1], [-1, 1], [0, 0], [0, 0]]) and entry.index.tolist() == [0, 1, 2]


def test_all_networks_play_the_fresh_episodes_of_the_real_brain(monkeypatch):
    """No brain here: only the seeds, the noise and the network that would be used are written down."""
    wp2, played = again.wp2, []
    bar = wp2.TASKS["bar"]

    def test(task, readout, brain):
        played.append((dict(task.seeds), dict(wp2.SEEDS), wp2.NOISE))
        return {"score": np.array([10.0, 20.0])}

    monkeypatch.setattr(wp2, "SEEDS", dict(wp2.SEEDS))
    monkeypatch.setattr(wp2, "NOISE", wp2.NOISE)
    monkeypatch.setattr(bar, "seeds", bar.seeds)
    monkeypatch.setattr(wp2, "setup", lambda: (None, None, None))
    monkeypatch.setattr(wp2, "weights", lambda family, seed: (family, seed))
    monkeypatch.setattr(wp2, "fit_and_validate", lambda task, w, outputs, rho: (0.0, 1.0, None, None))
    monkeypatch.setattr(wp2, "test", test)
    monkeypatch.setattr(again, "relative_noise", lambda *_: 0.5)
    for kind, noise in (("absolute", 1e-3), ("relative", 0.5)):
        played.clear()
        real = [again.play_other(("bar", kind, 2.0, k)) for k in (1, 2)]
        copy = again.play_fair(("N3", 4, kind, 1.0, [1, 2]))
        assert played[:2] == played[2:] and played[0] != played[1] and played[0][2] == noise
        assert [r["repeat"] for r in copy] == [1, 2] and copy[0]["family"] == "N3" and copy[0]["score"] == real[0]["score"]


def test_fair_runs_what_is_missing_with_the_first_coupling(monkeypatch):
    index = pd.MultiIndex.from_tuples([(f, seed) for f in again.FAIR for seed in range(again.COPIES[f])])
    table = pd.DataFrame({"rho": np.arange(len(index), dtype=float)}, index=index)
    monkeypatch.setattr(again, "first_bar", lambda kind: table)
    jobs = again.fair_jobs(4, {("N1", 0, "absolute", k) for k in (1, 2, 3, 4)} | {("3%", 2, "relative", 1)})
    assert len(jobs) == 2 * len(index) - 1 and [j[2] for j in jobs] == sorted(j[2] for j in jobs)
    assert ("3%", 2, "relative", table.rho["3%", 2], [2, 3, 4]) in jobs
