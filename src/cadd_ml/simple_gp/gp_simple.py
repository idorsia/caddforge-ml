"""Lightweight Gaussian Process utilities."""

from __future__ import annotations

from typing import Callable

import numpy as np
import scipy.linalg

KernelFunc = Callable[[np.ndarray, np.ndarray], np.ndarray]


def tanimoto_kernel(x1: np.ndarray, x2: np.ndarray, eps: float = 1e-6, power: int = 4) -> np.ndarray:
    """Tanimoto kernel commonly used for bit vectors."""
    prod = np.matmul(x1, x2.T)
    x1_sq = (x1 * x1).sum(axis=-1)
    x2_sq = (x2 * x2).sum(axis=-1)
    denom = np.expand_dims(x1_sq, -1) + np.expand_dims(x2_sq, 0) - prod
    denom = np.clip(denom, a_min=eps, a_max=None)
    return (prod / denom) ** power


def rbf_kernel(x1: np.ndarray, x2: np.ndarray, length_scale: float = 1.0) -> np.ndarray:
    """Standard RBF kernel with configurable length scale."""
    x1 = x1 / length_scale
    x2 = x2 / length_scale
    dists = np.sum(x1 * x1, axis=1)[:, None] + np.sum(x2 * x2, axis=1) - 2 * np.dot(x1, x2.T)
    return np.exp(-0.5 * dists)


class SimpleGP:
    """Minimal GP regressor with configurable kernel and noise."""

    def __init__(self, kernel: KernelFunc, noise: float = 0.1, **kernel_kwargs):
        self.kernel = kernel
        self.noise = float(noise)
        self.kernel_kwargs = kernel_kwargs
        self.X: np.ndarray | None = None
        self.L: np.ndarray | None = None
        self.lower = True
        self.alpha: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SimpleGP":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        Kxx = self.kernel(X, X, **self.kernel_kwargs)
        Kxx = 0.5 * (Kxx + Kxx.T)  # enforce symmetry
        n = Kxx.shape[0]
        Kxx[np.diag_indices(n)] += self.noise

        L, lower = scipy.linalg.cho_factor(Kxx, lower=True, check_finite=False)
        alpha = scipy.linalg.cho_solve((L, lower), y, check_finite=False)

        self.X, self.L, self.lower, self.alpha = X, L, lower, alpha
        return self

    def predict_mean(self, Xstar: np.ndarray) -> np.ndarray:
        if self.alpha is None or self.X is None:
            raise RuntimeError("Model must be fit before prediction.")
        Kxz = self.kernel(self.X, Xstar, **self.kernel_kwargs)
        return Kxz.T @ self.alpha

    def predict(self, Xstar: np.ndarray, diag_only: bool = False) -> tuple[np.ndarray, np.ndarray]:
        if self.alpha is None or self.X is None or self.L is None:
            raise RuntimeError("Model must be fit before prediction.")

        Kxz = self.kernel(self.X, Xstar, **self.kernel_kwargs)
        mu = Kxz.T @ self.alpha

        V = scipy.linalg.solve_triangular(self.L, Kxz, lower=self.lower, check_finite=False)

        if diag_only:
            # diag var: k(x*,x*) - ||V||^2 (column-wise)
            kdiag = np.diag(self.kernel(Xstar, Xstar, **self.kernel_kwargs))
            var = kdiag - np.sum(V * V, axis=0)
            return mu, np.maximum(var, 0.0)

        Kzz = self.kernel(Xstar, Xstar, **self.kernel_kwargs)
        cov = Kzz - V.T @ V
        cov = 0.5 * (cov + cov.T)
        return mu, cov
