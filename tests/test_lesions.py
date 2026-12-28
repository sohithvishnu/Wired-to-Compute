import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from lesions import betweenness, degree, lesion, node_sign, select  # noqa: E402
from networks import Network  # noqa: E402


def bridge_net():
    # Two triangles (0,1,2) and (4,5,6) joined only through node 3: every
    # shortest path between the two sides runs through it.
    pre = [0, 1, 2, 1, 4, 5, 6, 5, 2, 3, 3, 4]
    post = [1, 2, 0, 0, 5, 6, 4, 4, 3, 2, 4, 3]
    nodes = pd.DataFrame({
        "region": ["a"] * 3 + ["bridge"] + ["b"] * 3,
        "root_id": range(7),
    })
    edges = pd.DataFrame({"pre": pre, "post": post,
                          "weight": [1] * len(pre), "sign": [1] * len(pre)})
    return Network(nodes, edges)


def signed_net():
    nodes = pd.DataFrame({"region": ["x"] * 4, "root_id": range(4)})
    # 0, 1 are excitatory senders; 2 is inhibitory; 3 sends nothing
    edges = pd.DataFrame({"pre": [0, 0, 1, 2], "post": [1, 2, 2, 0],
                          "weight": [1, 1, 1, 1], "sign": [1, 1, 1, -1]})
    return Network(nodes, edges)


def test_degree_counts_in_and_out_separately():
    net = bridge_net()
    assert degree(net, "out")[3] == 2  # 3 -> 2, 3 -> 4
    assert degree(net, "in")[3] == 2   # 2 -> 3, 4 -> 3
    assert degree(net, "total")[3] == 4


def test_betweenness_is_highest_on_the_cut_vertex():
    net = bridge_net()
    b = betweenness(net)
    assert np.argmax(b) == 3


def test_bridge_strategy_removes_the_cut_vertex_first():
    net = bridge_net()
    assert select(net, "bridge", 1)[0] == 3


def test_hub_strategy_removes_highest_degree_first():
    net = bridge_net()
    k = select(net, "hub", 2, mode="total")
    assert set(k) == {2, 4}  # degree 4 each, the two nodes touching node 3


def test_region_strategy_ignores_k_and_takes_the_named_region():
    net = bridge_net()
    assert sorted(select(net, "region", 0, region="a")) == [0, 1, 2]
    assert sorted(select(net, "region", 0, region=["a", "bridge"])) == [0, 1, 2, 3]


def test_node_sign_follows_outgoing_links():
    net = signed_net()
    assert node_sign(net).tolist() == [1, 1, -1, 0]


def test_sign_strategy_removes_only_that_class():
    net = signed_net()
    rng = np.random.default_rng(0)
    assert set(select(net, "excitatory", 5, rng)) == {0, 1}
    assert set(select(net, "inhibitory", 5, rng)) == {2}


def test_random_strategy_removes_exactly_k_distinct_nodes():
    net = bridge_net()
    removed = select(net, "random", 3, np.random.default_rng(1))
    assert len(removed) == 3 and len(set(removed)) == 3


def test_lesion_drops_the_node_and_every_incident_link():
    net = bridge_net()
    out = lesion(net, "bridge", 1, seed=0)
    assert out.n == 6
    assert 3 not in out.nodes.root_id.to_numpy()  # node 3 itself is gone
    # the two sides are no longer connected: every surviving link stays
    # within its own former region (a or b), none crosses between them
    assert (out.nodes.region.to_numpy()[out.edges.pre]
            == out.nodes.region.to_numpy()[out.edges.post]).all()
