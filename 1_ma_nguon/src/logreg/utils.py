"""Các hàm số học ổn định dùng chung (sigmoid, log-sum-exp, softmax)."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def sigmoid(z):
    """sigma(z) = 1/(1+e^{-z}) tính ổn định cho cả z rất âm và rất dương."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def log1pexp(z):
    """log(1 + e^z) không tràn số (softplus)."""
    return np.logaddexp(0.0, z)


def logsumexp(Z, axis=-1, keepdims=False):
    """log sum_k exp(Z_k) = m + log sum_k exp(Z_k - m), m = max_k Z_k."""
    Z = np.asarray(Z, dtype=float)
    m = np.max(Z, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    out = m + np.log(np.sum(np.exp(Z - m), axis=axis, keepdims=True))
    return out if keepdims else np.squeeze(out, axis=axis)


def log_softmax(Z, axis=-1):
    return Z - logsumexp(Z, axis=axis, keepdims=True)


def softmax(Z, axis=-1):
    return np.exp(log_softmax(Z, axis=axis))


def logit(p, eps=1e-12):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p) - np.log1p(-p)


def add_intercept(X):
    """Thêm cột 1 ở đầu ma trận thiết kế (hỗ trợ ma trận thưa)."""
    n = X.shape[0]
    if sp.issparse(X):
        return sp.hstack([sp.csr_matrix(np.ones((n, 1))), X], format="csr")
    return np.hstack([np.ones((n, 1)), np.asarray(X, dtype=float)])


def one_hot(y, K=None):
    y = np.asarray(y, dtype=int)
    K = int(y.max()) + 1 if K is None else K
    Y = np.zeros((y.size, K))
    Y[np.arange(y.size), y] = 1.0
    return Y
