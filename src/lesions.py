"""C1: lesion the visual-to-motor network. A lesion removes whole neurons
(every synapse in and out), never single links; C2 adds link-level removal.
"""

from __future__ import annotations

import igraph as ig
import numpy as np

from networks import Network


def node_sign(net: Network) -> np.ndarray:
    """Each neuron's sign, from its first outgoing link (Dale's law: every
    outgoing link from one neuron shares a sign, except in N0/N1 nulls,
    which do not keep it). 0 for a neuron with no outgoing link."""
    sign = np.zeros(net.n, np.int8)
    pre, s = net.edges.pre.to_numpy(), net.edges.sign.to_numpy()
    if len(pre):
        order = np.argsort(pre, kind="stable")
        first = order[np.concatenate(([True], pre[order][1:] != pre[order][:-1]))]
        sign[pre[first]] = s[first]
    return sign


def degree(net: Network, mode: str = "total") -> np.ndarray:
    out_k = np.bincount(net.edges.pre, minlength=net.n)
    in_k = np.bincount(net.edges.post, minlength=net.n)
    return {"out": out_k, "in": in_k, "total": out_k + in_k}[mode]


def betweenness(net: Network) -> np.ndarray:
    """Node betweenness on the undirected, unweighted, simple graph: how
    often a neuron sits on the shortest path between two others (a bridge)."""
    g = ig.Graph(net.n, list(zip(net.edges.pre, net.edges.post))).simplify()
    return np.asarray(g.betweenness(directed=False))


def select(net: Network, strategy: str, k: int, rng=None, **kwargs) -> np.ndarray:
    """Indices of the `k` nodes `strategy` removes, ranked nodes first.

    Strategies: 'random', 'hub' (highest degree; `mode` as in `degree`),
    'bridge' (highest betweenness), 'region' (every neuron in `region`, a
    name or list of names; ignores `k`), 'excitatory', 'inhibitory'
    (random within that sign class).
    """
    rng = rng if rng is not None else np.random.default_rng()
    if strategy == "random":
        return rng.choice(net.n, min(k, net.n), replace=False)
    if strategy == "hub":
        order = np.argsort(-degree(net, kwargs.get("mode", "total")), kind="stable")
        return order[:k]
    if strategy == "bridge":
        order = np.argsort(-betweenness(net), kind="stable")
        return order[:k]
    if strategy == "region":
        region = kwargs["region"]
        names = [region] if isinstance(region, str) else list(region)
        return np.flatnonzero(net.nodes.region.isin(names))
    if strategy in ("excitatory", "inhibitory"):
        want = 1 if strategy == "excitatory" else -1
        members = np.flatnonzero(node_sign(net) == want)
        return rng.choice(members, min(k, len(members)), replace=False)
    raise ValueError(strategy)


def lesion(net: Network, strategy: str, k: int, seed: int | None = None, **kwargs) -> Network:
    """Remove nodes chosen by `strategy` (see `select`) and return the
    surviving subnetwork."""
    rng = np.random.default_rng(seed)
    removed = select(net, strategy, k, rng, **kwargs)
    keep = np.ones(net.n, bool)
    keep[removed] = False
    return net.subnetwork(keep)
