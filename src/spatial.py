"""Null models that keep more of the real wiring than its degrees: N5, N6, N7.

All three keep every neuron's number of incoming and outgoing links, and every
link keeps its sender, weight and sign, as in N2. What else they keep:

N5  how many links every neuron sends and receives *at every distance*, so the
    wire is as long as in the real brain (issue A2);
N6  the blueprint: how many links every neuron sends to, and receives from,
    every cell type on either side of the brain; which individual cells of a
    type are connected is random;
N7  both: the right cell type at the right distance.

How: two links a -> b and c -> d of the same kind trade receivers, giving
a -> d and c -> b. A trade that would create a self-loop or a double link is
refused. Every accepted trade can be undone by an equally likely one, so all
networks with the same counts are equally likely in the long run.

For N5 and N7, links are also sorted into bins of similar length (each bin 15%
wider than the one before), and both new links must fall into the same bin
again. For that a and c (or b and d) must be near each other, so in every round
the links of a bin are paired within cubes of about their own length,
alternately around the senders and around the receivers, with cubes at random
offsets.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SHORTEST_UM, GROWTH = 5.0, 1.15  # all links below 5 um share one bin


def length_bins(length: np.ndarray) -> np.ndarray:
    return np.floor(np.log(np.maximum(length, SHORTEST_UM) / SHORTEST_UM) / np.log(GROWTH)).astype(np.int64)


def blueprint(nodes: pd.DataFrame, pre: np.ndarray, post: np.ndarray) -> np.ndarray:
    """The kind of every link: cell type and side of its sender and of its receiver.

    The few neurons without a cell type (0.3%) are grouped by class and region.
    """
    label = nodes.cell_type.fillna(nodes.hemibrain_type)
    label = label.fillna("untyped " + nodes.super_class.astype(str) + " " + nodes.region.astype(str))
    code = pd.factorize(label.astype(str) + "|" + nodes.side.astype(str))[0].astype(np.int64)
    return code[pre] * (code.max() + 1) + code[post]


def _trade(pre, post, i, j, n):
    """Links i and j trade receivers where that is allowed; returns the number of links moved."""
    a, b, c, d = pre[i], post[i], pre[j], post[j]
    ok = (a != d) & (c != b) & (a != c) & (b != d)
    i, j, a, b, c, d = (v[ok] for v in (i, j, a, b, c, d))
    existing = np.sort(pre * n + post)
    new = np.stack([a * n + d, c * n + b])
    at = np.minimum(np.searchsorted(existing, new), len(existing) - 1)
    free = (existing[at] != new).all(axis=0)
    _, where, count = np.unique(new, return_inverse=True, return_counts=True)
    free &= (count[where].reshape(new.shape) == 1).all(axis=0)  # two trades must not make the same link
    i, j = i[free], j[free]
    post[i], post[j] = post[j], post[i]
    return 2 * len(i)


def _movable(kind, pre, post):
    """Links whose kind has at least two senders and two receivers; no other link can trade."""
    code = pd.factorize(kind)[0]
    several = np.ones(code.max() + 1, bool)
    for end in (pre, post):
        low, high = np.full(len(several), np.iinfo(np.int64).max), np.full(len(several), -1)
        np.minimum.at(low, code, end)
        np.maximum.at(high, code, end)
        several &= low < high
    return several[code]


def _pairs(key, rng):
    """Random pairs of neighbours after sorting by `key`; most pairs share their key."""
    order = rng.permutation(len(key))
    order = order[np.argsort(key[order], kind="stable")][rng.integers(2):]  # random start: pairs shift
    return order[:len(order) // 2 * 2:2], order[1::2]


def swap_alike(pre, post, kind, rng, rounds=60):
    """N6: new receivers, traded only between links of the same `kind`.

    Returns the receivers and the number of accepted trades per link.
    """
    pre, post = pre.astype(np.int64), post.astype(np.int64).copy()
    n, accepted = max(pre.max(), post.max()) + 1, 0
    usable = np.flatnonzero(_movable(kind, pre, post))
    kind = kind[usable]
    for _ in range(rounds):
        first, second = _pairs(kind, rng)
        same = kind[first] == kind[second]
        accepted += _trade(pre, post, usable[first[same]], usable[second[same]], n)
    return post, accepted / len(pre)


def swap_partners(pre, post, position, rng, rounds=100, kind=None):
    """N5, or N7 if `kind` is given: new receivers at the same distances.

    `position` is in micrometres (neurons x 3). Links whose length is unknown
    (a neuron without a position) stay as they are. Returns the receivers and
    the number of accepted trades per link.
    """
    n = len(position)
    pre, post = pre.astype(np.int64), post.astype(np.int64).copy()
    length = np.linalg.norm(position[pre] - position[post], axis=1)
    known = np.isfinite(length)
    bins = np.where(known, length_bins(np.where(known, length, 0)), -1)
    kind = bins if kind is None else pd.factorize(kind)[0].astype(np.int64) * 64 + bins
    usable = np.flatnonzero(known & _movable(kind, pre, post))
    bins, kind = bins[usable], kind[usable]
    width = SHORTEST_UM * GROWTH ** (bins + 1)
    accepted = 0
    for k in range(rounds):
        anchor = position[(pre if k % 2 == 0 else post)[usable]]
        size = width * rng.choice([0.5, 1.0, 2.0])
        cube = np.floor(anchor / size[:, None] + rng.random(3)).astype(np.int64)
        place = (cube[:, 0] * 73856093) ^ (cube[:, 1] * 19349663) ^ (cube[:, 2] * 83492791)
        first, second = _pairs(place * 1000003 ^ kind * 2654435761, rng)
        same = (place[first] == place[second]) & (kind[first] == kind[second])
        first, second = first[same], second[same]
        i, j = usable[first], usable[second]
        ok = length_bins(np.linalg.norm(position[pre[i]] - position[post[j]], axis=1)) == bins[first]
        ok &= length_bins(np.linalg.norm(position[pre[j]] - position[post[i]], axis=1)) == bins[second]
        accepted += _trade(pre, post, i[ok], j[ok], n)
    return post, accepted / len(pre)
