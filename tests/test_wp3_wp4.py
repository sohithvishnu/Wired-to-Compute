import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import damage                      # noqa: E402
import wp2_shortcuts as shortcuts  # noqa: E402
import wp4_innate as innate        # noqa: E402
from networks import Network       # noqa: E402


def small_network(n=60, links=600, seed=0):
    rng = np.random.default_rng(seed)
    key = rng.choice(n * n, links * 2, replace=False)
    pre, post = key // n, key % n
    keep = pre != post
    pre, post = pre[keep][:links], post[keep][:links]
    sign = rng.choice([-1, 1], n)
    return Network(pd.DataFrame({"root_id": np.arange(n)}), pd.DataFrame({
        "pre": pre, "post": post, "weight": rng.integers(5, 50, len(pre)), "sign": sign[pre]}))


def test_shortcuts_move_only_the_chosen_share_and_keep_degrees():
    net = small_network()
    new = shortcuts.shortcut(net, 0.1, seed=1)
    a, b = net.edges, new.edges
    assert (a.post.to_numpy() != b.post.to_numpy()).sum() <= 60
    assert np.array_equal(np.bincount(a.post, minlength=net.n), np.bincount(b.post, minlength=net.n))
    for column in ("pre", "weight", "sign"):
        assert np.array_equal(a[column], b[column])
    assert not (b.pre == b.post).any()
    assert not b.duplicated(["pre", "post"]).any()


def model(n=60, episodes=6, steps=40):
    """A small random network with a driven input group and a random readout."""
    rng = np.random.default_rng(3)
    w = small_network(n).matrix()
    w = (0.6 * w / np.abs(np.linalg.eigvals(w.toarray())).max()).tocsr().astype(np.float32)
    u = np.zeros((steps, n, episodes), np.float32)
    u[:, :10] = 0.05 * rng.standard_normal((steps, 10, episodes))
    outputs = np.arange(40, n)
    return w, u, outputs, rng.standard_normal(len(outputs)).astype(np.float32)


def test_estimated_silencing_matches_silencing_each_neuron():
    w, u, outputs, weight = model()
    steps, n, episodes = u.shape
    arguments = (w, 0.3, 1.0, lambda t: u[t], steps, outputs, weight)
    intact = damage.run_output(*arguments)[5:]
    exact = np.empty(n)
    for i in range(n):
        gate = np.ones((n, episodes), np.float32)
        gate[i] = 0
        exact[i] = np.sqrt(((damage.run_output(*arguments, gate)[5:] - intact) ** 2).mean())
    estimate = damage.silence_effects(*arguments, start=5, probes=400, rng=np.random.default_rng(0))
    # first order: exact for small effects, close for the largest ones
    assert np.corrcoef(np.log(exact + 1e-9), np.log(estimate + 1e-9))[0, 1] > 0.97
    assert np.median(np.abs(estimate / exact - 1)) < 0.1


def test_group_effect_adds_the_members_before_squaring():
    w, u, outputs, weight = model()
    arguments = (w, 0.3, 1.0, lambda t: u[t], len(u), outputs, weight)
    n = u.shape[1]
    single = sparse.csr_matrix((np.ones(3), ([0, 1, 1], [12, 13, 14])), shape=(2, n))
    neurons, groups = damage.silence_effects(*arguments, start=5, probes=300,
                                             rng=np.random.default_rng(1), groups=single)
    assert np.isclose(groups[0], neurons[12])  # a group of one is that neuron
    gate = np.ones((n, u.shape[2]), np.float32)
    gate[[13, 14]] = 0
    change = damage.run_output(*arguments, gate)[5:] - damage.run_output(*arguments)[5:]
    assert np.isclose(groups[1], np.sqrt((change**2).mean()), rtol=0.25)


def test_lesion_removes_outgoing_links_only():
    w = small_network().matrix()
    cut = damage.lesioned(w, np.array([4, 7]))
    assert abs(cut[:, [4, 7]]).sum() == 0
    keep = np.setdiff1d(np.arange(w.shape[0]), [4, 7])
    assert abs(cut[:, keep] - w[:, keep]).sum() == 0


def test_flow_is_zero_off_the_path_and_positive_on_it():
    # 0 -> 1 -> 2 is the route; 3 hangs off the source, 4 feeds the target
    edges = pd.DataFrame({"pre": [0, 1, 0, 4], "post": [1, 2, 3, 2], "weight": 5, "sign": 1})
    net = Network(pd.DataFrame({"root_id": range(5)}), edges)
    f = damage.flow(net, np.array([0]), np.array([2]))
    assert f[1] > 0
    assert f[3] == 0 and f[4] == 0


def test_looming_disc_grows_and_then_stays():
    radius = innate.looming_radius()
    assert np.all(np.diff(radius) >= 0)
    assert radius[0] < 10 and radius[-1] == 45


def test_correlation_handles_silent_rows():
    x = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    r = innate.correlation(x, np.array([[2.0, 4.0, 6.0]]))
    assert np.isclose(r[0], 1) and np.isnan(r[1])
