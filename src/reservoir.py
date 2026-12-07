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
        x = np.asarray(x, np.float64)
        self.mean, self.std = x.mean(axis=0), x.std(axis=0)
        self.std[self.std < 1e-12] = np.inf  # silent neurons get no weight
        z = (x - self.mean) / self.std
        self.offset = y.mean()
        dual = np.linalg.solve(z @ z.T + penalty * np.eye(len(z)), y - self.offset)
        self.weight = z.T @ dual
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std @ self.weight + self.offset
