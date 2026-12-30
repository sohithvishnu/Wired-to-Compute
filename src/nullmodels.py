"""D4: the null-model ladder. Samples are regenerated from seeds, never stored.

N0 Erdos-Renyi: neurons and link count; weights and signs reshuffled.
N1 in- and out-degrees; weights and signs reshuffled over links.
N2 N1, but every link keeps its sender, weight and sign (Dale's law).
N3 N2, rewiring only among links with the same (sender, receiver) region pair.
N4 real wiring and weights; which neurons are excitatory/inhibitory shuffled.
N5 N2, but every neuron keeps its number of links at every distance (spatial.py).
N6 N2, but every link keeps the cell type and side of its receiver.
N7 N5 and N6 together: the right cell type at the right distance.
N8 N2, but every link keeps how many steps its sender and its receiver are from the eye,
   so every shortest route from the eye keeps its length.

N1 and N2 have the same topology distribution; they differ in weights and signs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from networks import Network
from spatial import blueprint, swap_alike, swap_partners

VOXEL_UM = np.array([0.004, 0.004, 0.04])  # FlyWire voxels in micrometres


def _bad(pre, post, n):
    """Self-loops, and every copy of a duplicated link after the first."""
    key = pre.astype(np.int64) * n + post
    order = np.argsort(key, kind="stable")
    bad = pre == post
    bad[order[1:][key[order[1:]] == key[order[:-1]]]] = True
    return bad


def rewire(pre, post, group, n, rng, rounds=200):
    """Permute receivers within each group, keeping the graph simple.

    Exactly preserves in- and out-degrees. Groups that cannot be made simple
    keep their original links. Expects an input without self-loops.
    """
    order = np.argsort(group, kind="stable")
    start = np.searchsorted(group[order], group[order], "left")
    size = np.searchsorted(group[order], group[order], "right") - start
    slot = np.empty(len(order), np.int64)
    slot[order] = np.arange(len(order))

    new = post.copy()
    new[order] = post[np.lexsort((rng.random(len(post)), group))]
    for _ in range(rounds):
        bad = np.flatnonzero(_bad(pre, new, n))
        if not len(bad):
            return new
        at = slot[bad]
        partner = order[start[at] + rng.integers(0, size[at])]
        for i, j in zip(bad, partner):  # one at a time keeps it a permutation
            new[i], new[j] = new[j], new[i]
    stuck = np.isin(group, group[_bad(pre, new, n)])
    new[stuck] = post[stuck]
    return new


def between_layers(net: Network) -> np.ndarray:
    """For every link, the pair of layers it connects; a neuron's layer is its number of steps from L1-L3.

    A link never skips a layer on its way out, and links that are swapped within
    one pair of layers cannot create a shorter route, so all distances stay.
    """
    n, pre, post = net.n, net.edges.pre.to_numpy(), net.edges.post.to_numpy()
    onward = sparse.csr_matrix((np.ones(len(pre), np.int8), (pre, post)), shape=(n, n))
    layer = np.full(n, -1)  # -1: not reached from the eye
    front, step = np.flatnonzero(net.nodes.cell_type.isin(("L1", "L2", "L3"))), 0
    while len(front):
        layer[front] = step
        front, step = np.unique(onward[front].indices), step + 1
        front = front[layer[front] < 0]
    return (layer[pre] + 1) * (layer.max() + 2) + layer[post] + 1


def _random_links(n, m, rng):
    key = np.empty(0, np.int64)
    while len(key) < m:
        a, b = rng.integers(0, n, (2, int((m - len(key)) * 1.05) + 10))
        key = np.unique(np.concatenate([key, a[a != b] * n + b[a != b]]))
    key = rng.choice(key, m, replace=False)
    return key // n, key % n


def sample(net: Network, family: str, seed: int) -> Network:
    """One null network. `net` must have no self-loops (see `simple`)."""
    rng = np.random.default_rng(seed)
    e = net.edges
    pre, post = e.pre.to_numpy(), e.post.to_numpy()
    weight, sign = e.weight.to_numpy(), e.sign.to_numpy()

    if family == "N0":
        pre, post = _random_links(net.n, len(e), rng)
    elif family in ("N1", "N2"):
        post = rewire(pre, post, np.zeros(len(e), np.int64), net.n, rng)
    elif family == "N3":
        region = pd.factorize(net.nodes.region)[0]
        group = region[pre] * (region.max() + 1) + region[post]
        post = rewire(pre, post, group, net.n, rng)
    elif family == "N5":
        position = net.nodes[["pos_x", "pos_y", "pos_z"]].to_numpy(float) * VOXEL_UM
        post, _ = swap_partners(pre, post, position, rng)
    elif family == "N6":
        post, _ = swap_alike(pre, post, blueprint(net.nodes, pre, post), rng)
    elif family == "N7":
        position = net.nodes[["pos_x", "pos_y", "pos_z"]].to_numpy(float) * VOXEL_UM
        post, _ = swap_partners(pre, post, position, rng, kind=blueprint(net.nodes, pre, post))
    elif family == "N8":
        post = rewire(pre, post, between_layers(net), net.n, rng)
    elif family == "N4":
        node_sign = np.zeros(net.n, np.int8)
        node_sign[pre] = sign
        # shuffle among senders with a sign; modulatory ones stay at 0
        signed = np.flatnonzero(node_sign)
        node_sign[signed] = rng.permutation(node_sign[signed])
        sign = node_sign[pre]
    else:
        raise ValueError(family)

    if family in ("N0", "N1"):
        weight, sign = rng.permutation(weight), rng.permutation(sign)
    return Network(net.nodes, pd.DataFrame(
        {"pre": pre, "post": post, "weight": weight, "sign": sign}))


def simple(net: Network) -> Network:
    """Drop self-loops."""
    return Network(net.nodes, net.edges[net.edges.pre != net.edges.post]
                   .reset_index(drop=True))
