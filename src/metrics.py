"""WP1 statistics: topology, signed wiring, degree fits."""

from __future__ import annotations

import igraph as ig
import numpy as np
from scipy import optimize, sparse, special, stats

from networks import Network

RICH_K = (25, 50, 100, 200, 400)
CHUNK = 5000


def _adj(pre, post, n):
    return sparse.csr_matrix((np.ones(len(pre), np.float32), (pre, post)), (n, n))


def topology(net: Network) -> dict:
    n, pre, post = net.n, net.edges.pre.to_numpy(), net.edges.post.to_numpy()
    a = _adj(pre, post, n)
    out_k, in_k = np.bincount(pre, minlength=n), np.bincount(post, minlength=n)
    und = ig.Graph(n, np.column_stack([pre, post])).simplify()
    result = {
        "reciprocity": a.multiply(a.T).nnz / len(pre),
        "avg_clustering": und.transitivity_avglocal_undirected(mode="zero"),
        "transitivity": und.transitivity_undirected(),
        "assortativity_out_in": np.corrcoef(out_k[pre], in_k[post])[0, 1],
        "max_core": max(und.coreness()),
    }
    degree = out_k + in_k
    low = np.minimum(degree[pre], degree[post])
    for k in RICH_K:
        rich = (degree > k).sum()
        result[f"rich_club_{k}"] = (low > k).sum() / (rich * (rich - 1)) if rich > 1 else np.nan
    return result


def _triads(first, second, closing) -> float:
    """Number of (A, B, C) with A->B in first, B->C in second, A->C in closing."""
    total = 0.0
    for i in range(0, first.shape[0], CHUNK):
        total += (first[i:i + CHUNK] @ second).multiply(closing[i:i + CHUNK]).sum(dtype=np.float64)
    return total


def signed(net: Network) -> dict:
    """Signed motif counts and structural balance. Sign-0 links are left out."""
    e = net.edges[net.edges.sign != 0]
    n, pre, post, s = net.n, e.pre.to_numpy(), e.post.to_numpy(), e.sign.to_numpy()
    m = {"e": _adj(pre[s > 0], post[s > 0], n), "i": _adj(pre[s < 0], post[s < 0], n)}
    result = {}

    # Feed-forward triads A->B->C, A->C. Under Dale's law A->C has A's sign.
    for a in "ei":
        for b in "ei":
            result[f"ff_{a}{b}"] = _triads(m[a], m[b], m[a])
    # Chains A->B->C (disinhibition is "ii").
    for a in "ei":
        into = np.asarray(m[a].sum(axis=0)).ravel()
        for b in "ei":
            result[f"chain_{a}{b}"] = float(into @ np.asarray(m[b].sum(axis=1)).ravel())
    # Reciprocal pairs.
    result["mutual_ee"] = m["e"].multiply(m["e"].T).nnz / 2
    result["mutual_ii"] = m["i"].multiply(m["i"].T).nnz / 2
    result["mutual_ei"] = float(m["e"].multiply(m["i"].T).nnz)

    # Balance: share of undirected triangles with a positive sign product.
    # A pair linked both ways with opposite signs has no sign and is dropped.
    both = m["e"] - m["i"]
    pair = (both + both.T).tocsr()
    pair.data = np.sign(pair.data)
    pair.eliminate_zeros()
    upper = sparse.triu(pair, 1).tocsr()
    absolute = abs(upper)
    product = _triads(upper, upper, upper)
    count = _triads(absolute, absolute, absolute)
    result["balance"] = (1 + product / count) / 2
    return result


def degree_fits(values: np.ndarray, cutoffs=(None, 10, 30, 100, 300)) -> list[dict]:
    """Discrete power law against discrete log-normal above each cutoff.

    None means the cutoff with the smallest KS distance. A negative
    `loglik_ratio` favours the log-normal (Vuong test).
    """
    values = values[values > 0]

    def power(x, xmin):
        res = optimize.minimize_scalar(
            lambda a: len(x) * np.log(special.zeta(a, xmin)) + a * np.log(x).sum(),
            bounds=(1.01, 6), method="bounded")
        return res.x

    def ks(xmin):
        x = np.sort(values[values >= xmin])
        a = power(x, xmin)
        u = np.unique(x)
        model = 1 - special.zeta(a, u + 1) / special.zeta(a, xmin)
        return np.abs(np.searchsorted(x, u, "right") / len(x) - model).max()

    candidates = np.unique(np.geomspace(1, np.quantile(values, 0.99), 40).astype(int))
    best = min(candidates, key=ks)
    rows = []
    for cutoff in cutoffs:
        xmin = best if cutoff is None else cutoff
        x = values[values >= xmin].astype(float)
        if len(x) < 100:
            continue
        alpha = power(x, xmin)
        pl = -alpha * np.log(x) - np.log(special.zeta(alpha, xmin))

        def lognormal(p):
            mu, sigma = p[0], np.exp(p[1])
            low = stats.norm.logsf((np.log(x - 0.5) - mu) / sigma)
            high = stats.norm.logsf((np.log(x + 0.5) - mu) / sigma)
            norm = stats.norm.logsf((np.log(xmin - 0.5) - mu) / sigma)
            return low + np.log(-np.expm1(np.minimum(high - low, -1e-15))) - norm

        fit = optimize.minimize(lambda p: -lognormal(p).sum(),
                                [np.log(x).mean(), np.log(np.log(x).std())],
                                method="Nelder-Mead", options={"maxiter": 2000})
        diff = pl - lognormal(fit.x)
        z = diff.sum() / (np.sqrt(len(x)) * diff.std())
        rows.append({"xmin": int(xmin), "ks_optimal": cutoff is None, "tail_n": len(x),
                     "alpha": alpha, "lognormal_mu": fit.x[0],
                     "lognormal_sigma": np.exp(fit.x[1]),
                     "loglik_ratio": diff.sum(), "p": 2 * stats.norm.sf(abs(z))})
    return rows
