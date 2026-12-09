"""Leaky rate model on the fixed wiring, with a trained linear readout.

    x[t+1] = (1 - alpha) x[t] + alpha tanh(rho W x[t] + gain u[t])
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigs


def spectral_radius(w: sparse.spmatrix) -> float:
    v0 = np.random.default_rng(0).random(w.shape[0])
    values = eigs(w.astype(np.float64), k=6, which="LM", v0=v0,
                  return_eigenvectors=False, tol=1e-6, maxiter=10_000)
    return float(np.abs(values).max())


def normalise(w: sparse.spmatrix) -> sparse.csr_matrix:
    """Divide each neuron's inputs by its total input, then scale to radius 1."""
    total = np.asarray(abs(w).sum(axis=1)).ravel()
    w = sparse.diags(1 / np.where(total > 0, total, 1)) @ w
    return (w / spectral_radius(w)).tocsr().astype(np.float32)


class Reservoir:
    def __init__(self, w_hat, rho=0.95, alpha=0.3, gain=1.0):
        self.w = (rho * w_hat).tocsr().astype(np.float32)
        self.alpha, self.gain = alpha, gain
        self.reset()

    def reset(self):
        self.x = np.zeros(self.w.shape[0], np.float32)

    def step(self, u: np.ndarray) -> np.ndarray:
        drive = np.tanh(self.w @ self.x + self.gain * u)
        self.x = (1 - self.alpha) * self.x + self.alpha * drive
        return self.x


class Readout:
    """Ridge regression on standardised features, solved in the dual."""

    def fit(self, x: np.ndarray, y: np.ndarray, penalty: float = 1.0):
        fitted = ridge_path(np.array(x, np.float64), y, [penalty], inplace=True)[0]
        self.__dict__.update(fitted.__dict__)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std @ self.weight + self.offset


def ridge_path(x: np.ndarray, y: np.ndarray, penalties, inplace: bool = False,
               chunk: int = 8192) -> list[Readout]:
    """One readout per ridge penalty, from a single eigendecomposition.

    Works column block by column block, so a readout from all ~125k neurons
    needs no second copy of `x`. With `inplace=True`, `x` is overwritten by
    its standardised version.
    """
    z = x if inplace else x.copy()
    rows, features = z.shape
    mean = np.empty(features, z.dtype)
    std = np.empty(features, z.dtype)
    gram = np.zeros((rows, rows))
    for c in range(0, features, chunk):
        block = z[:, c:c + chunk]
        m = block.mean(axis=0, dtype=np.float64)
        s = block.std(axis=0, dtype=np.float64)
        s[s < 1e-12] = np.inf  # silent neurons get no weight
        block -= m.astype(z.dtype)
        block /= s.astype(z.dtype)
        mean[c:c + chunk], std[c:c + chunk] = m, s
        gram += block @ block.T

    values, vectors = np.linalg.eigh(gram)
    values = np.clip(values, 0, None)
    offset = y.mean()
    projected = vectors.T @ (y - offset)
    duals = np.stack([vectors @ (projected / (values + p)) for p in penalties], axis=1)
    weights = z.T @ duals.astype(z.dtype)  # features x penalties

    readouts = []
    for k in range(len(penalties)):
        r = Readout()
        r.mean, r.std, r.offset = mean, std, offset
        r.weight = np.ascontiguousarray(weights[:, k])
        readouts.append(r)
    return readouts
