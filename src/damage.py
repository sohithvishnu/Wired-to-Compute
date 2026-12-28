"""Silencing neurons: exactly for chosen sets, and estimated for every neuron at once.

A silenced neuron sends nothing, neither to other neurons nor to the readout.

The readout's output is y[t] = v . x[t+1] (summed over the output neurons) for
the model in reservoir.py. Silencing one neuron after another would take one
run per neuron. `silence_effects` needs one forward run and a few backward
runs for all of them together:

* A backward run (backpropagation through time) gives the derivative of any
  weighted sum of the outputs, sum_t z[t] y[t], with respect to a gate on
  every neuron. To first order, closing neuron i's gate changes that sum by
  minus the derivative.
* With random signs z[t] = +-1, the expected square of this change is the sum
  over t of the squared change of y[t] (Hutchinson's trick). Averaging over a
  few random draws and over episodes gives every neuron's effect.

`measures` collects the network measures that might predict the damage.
"""

from __future__ import annotations

import igraph as ig
import numpy as np
import pandas as pd
from scipy import sparse

from networks import Network


def lesioned(w: sparse.csr_matrix, silenced: np.ndarray) -> sparse.csr_matrix:
    """The same wiring with the outgoing links of `silenced` set to zero."""
    keep = np.ones(w.shape[1], w.dtype)
    keep[silenced] = 0
    out = w.copy()
    out.data *= keep[out.indices]
    return out


def run_output(w, alpha, gain, drive, steps, outputs, weight, gate=None):
    """Readout output (steps x episodes), noise-free. `w` includes rho.

    `drive(t)` is the input (neurons x episodes); `gate` (neurons x episodes)
    is 0 where a neuron is silenced.
    """
    x, y = None, []
    for t in range(steps):
        u = drive(t)
        x = np.zeros_like(u) if x is None else x
        sent = x if gate is None else x * gate
        x = (1 - alpha) * x + alpha * np.tanh(w @ sent + gain * u)
        seen = x[outputs] if gate is None else x[outputs] * gate[outputs]
        y.append(weight @ seen)
    return np.stack(y)


def silence_effects(w, alpha, gain, drive, steps, outputs, weight, start, probes, rng,
                    groups=None):
    """First-order effect of silencing each neuron on the readout's output.

    Returns the root-mean-square change of the output over the scored steps
    (t >= start) and episodes, one value per neuron. With `groups` (a sparse
    groups x neurons matrix of ones), also one value per group silenced as a
    whole. `w` includes rho and `weight` acts on the raw output activity.
    """
    states = []
    for t in range(steps):
        u = drive(t)
        x = states[-1] if states else np.zeros_like(u)
        if not states:
            states.append(x)
        states.append((1 - alpha) * x + alpha * np.tanh(w @ x + gain * u))
    n, episodes = states[0].shape
    back = w.T.tocsr()
    total = np.zeros(n)
    grouped = None if groups is None else np.zeros(groups.shape[0])

    for _ in range(probes):
        z = rng.choice(np.array([-1, 1], np.float32), (steps, episodes))
        z[:start] = 0
        carry = np.zeros((n, episodes), np.float32)   # d(sum)/d(state), without y[t] itself
        slope = np.zeros((n, episodes), np.float32)   # d(sum)/d(gate), per episode
        for t in reversed(range(steps)):
            after, before = states[t + 1], states[t]
            direct = np.outer(weight, z[t]).astype(np.float32)
            slope[outputs] += direct * after[outputs]
            carry[outputs] += direct
            squashed = (after - (1 - alpha) * before) / alpha          # tanh of the input
            sent = back @ (alpha * (1 - squashed**2) * carry)
            slope += before * sent
            carry = (1 - alpha) * carry + sent
        total += (slope.astype(np.float64) ** 2).sum(axis=1)
        if groups is not None:
            grouped += np.asarray((groups @ slope.astype(np.float64)) ** 2).sum(axis=1)

    scale = probes * episodes * (steps - start)
    effect = np.sqrt(total / scale)
    return effect if groups is None else (effect, np.sqrt(grouped / scale))


def flow(net: Network, sources, targets, damping=0.85, rounds=60) -> np.ndarray:
    """How much a neuron lies on walks from `sources` to `targets`.

    PageRank from both ends: the share of a neuron's input that stems from the
    sources, times the share of the targets' input that stems from the neuron.
    Each link counts by its share of the receiver's synapses; signs are
    ignored, and every further step is damped.
    """
    w = net.matrix(signed=False)
    total = np.asarray(w.sum(axis=1)).ravel()
    p = (sparse.diags(1 / np.where(total > 0, total, 1)) @ w).tocsr()

    def spread(matrix, start):
        first = np.zeros(net.n)
        first[start] = 1
        x = first
        for _ in range(rounds):
            x = first + damping * (matrix @ x)
        return x - first

    return spread(p, sources) * spread(p.T.tocsr(), targets)


def measures(net: Network, sources, targets, seed=0, samples=500) -> pd.DataFrame:
    """Network measures of every neuron, from the whole network's point of view."""
    from wp2_mechanism import hop_distance

    e = net.edges
    pre, post, weight = e.pre.to_numpy(), e.post.to_numpy(), e.weight.to_numpy(float)
    graph = ig.Graph(net.n, np.column_stack([pre, post]), directed=True)
    graph.es["weight"] = weight
    whole = graph.as_undirected(combine_edges={"weight": "sum"})
    rng = np.random.default_rng(seed)
    ig.set_random_number_generator(__import__("random").Random(seed))
    community = np.array(whole.community_leiden(
        objective_function="modularity", weights="weight", n_iterations=3).membership)

    strength = np.bincount(pre, weight, net.n) + np.bincount(post, weight, net.n)
    # participation: 1 - sum over communities of (share of a neuron's synapses)^2
    ends, others = np.concatenate([pre, post]), np.concatenate([post, pre])
    per = sparse.csr_matrix((np.tile(weight, 2), (ends, community[others])),
                            shape=(net.n, community.max() + 1))
    share = sparse.diags(1 / np.where(strength > 0, strength, 1)) @ per
    inside = np.asarray(per[np.arange(net.n), community]).ravel()
    group = pd.Series(inside).groupby(community)
    spread = group.transform("std").fillna(0).to_numpy()
    incoming = net.matrix(signed=False)
    return pd.DataFrame({
        "in_degree": np.bincount(post, minlength=net.n),
        "out_degree": np.bincount(pre, minlength=net.n),
        "degree": np.bincount(pre, minlength=net.n) + np.bincount(post, minlength=net.n),
        "strength": strength,
        "pagerank": graph.pagerank(weights="weight"),
        "betweenness": graph.betweenness(
            sources=rng.choice(net.n, samples, replace=False).tolist(), targets=None),
        "coreness": graph.coreness(mode="all"),
        "clustering": whole.transitivity_local_undirected(mode="zero"),
        "participation": 1 - np.asarray(share.multiply(share).sum(axis=1)).ravel(),
        "module_z": np.divide(inside - group.transform("mean").to_numpy(), spread,
                              out=np.zeros(net.n), where=spread > 0),
        "steps_from_eye": hop_distance(incoming, sources),
        "steps_to_output": hop_distance(incoming.T.tocsr(), targets),
        "flow": flow(net, sources, targets),
        "community": community,
    })
