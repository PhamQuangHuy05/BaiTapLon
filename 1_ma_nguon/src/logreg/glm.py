"""Khung GLM với hàm liên kết chính tắc, giải bằng MỘT thủ tục IRLS dùng chung.

Họ mũ: p(y|theta) = h(y) exp{(y theta - b(theta))/phi}
    E[Y] = mu = b'(theta),  Var(Y) = phi b''(theta) = phi V(mu)
Liên kết chính tắc: eta = g(mu) = theta  =>  g'(mu) = 1/V(mu).

IRLS tổng quát:  z = eta + (y - mu) g'(mu),   W = a / (V(mu) g'(mu)^2)
                 beta <- (X^T W X + lam D)^{-1} X^T W z
Với liên kết chính tắc W = a V(mu) và bước IRLS trùng với bước Newton (B.3).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln, xlogy

from .utils import add_intercept, sigmoid


class Family:
    name = "base"

    def link(self, mu): ...
    def inv_link(self, eta): ...
    def link_deriv(self, mu): ...
    def variance(self, mu): ...
    def init_mu(self, y): ...
    def deviance(self, y, mu, a): ...
    def loglik(self, y, mu, a, phi=1.0): ...


class Bernoulli(Family):
    name = "bernoulli"

    def link(self, mu):
        return np.log(mu) - np.log1p(-mu)

    def inv_link(self, eta):
        return sigmoid(eta)

    def link_deriv(self, mu):
        return 1.0 / (mu * (1 - mu))

    def variance(self, mu):
        return mu * (1 - mu)

    def init_mu(self, y):
        return (y + 0.5) / 2.0

    def deviance(self, y, mu, a):
        return 2 * np.sum(a * (xlogy(y, y / mu) + xlogy(1 - y, (1 - y) / (1 - mu))))

    def loglik(self, y, mu, a, phi=1.0):
        return np.sum(a * (xlogy(y, mu) + xlogy(1 - y, 1 - mu)))


class Poisson(Family):
    name = "poisson"

    def link(self, mu):
        return np.log(mu)

    def inv_link(self, eta):
        return np.exp(np.clip(eta, -700, 700))

    def link_deriv(self, mu):
        return 1.0 / mu

    def variance(self, mu):
        return mu

    def init_mu(self, y):
        return y + 0.1

    def deviance(self, y, mu, a):
        return 2 * np.sum(a * (xlogy(y, y / mu) - (y - mu)))

    def loglik(self, y, mu, a, phi=1.0):
        return np.sum(a * (y * np.log(mu) - mu - gammaln(y + 1)))


class Gaussian(Family):
    name = "gaussian"

    def link(self, mu):
        return mu

    def inv_link(self, eta):
        return eta

    def link_deriv(self, mu):
        return np.ones_like(mu)

    def variance(self, mu):
        return np.ones_like(mu)

    def init_mu(self, y):
        return y.astype(float)

    def deviance(self, y, mu, a):
        return np.sum(a * (y - mu) ** 2)

    def loglik(self, y, mu, a, phi=1.0):
        return np.sum(a * (-0.5 * np.log(2 * np.pi * phi) - (y - mu) ** 2 / (2 * phi)))


FAMILIES = {"bernoulli": Bernoulli, "binomial": Bernoulli, "poisson": Poisson, "gaussian": Gaussian}


@dataclass
class GLM:
    family: str | Family = "bernoulli"
    lam: float = 0.0
    fit_intercept: bool = True
    max_iter: int = 100
    tol: float = 1e-10

    def __post_init__(self):
        if isinstance(self.family, str):
            self.family = FAMILIES[self.family]()

    def _design(self, X):
        X = np.asarray(X, dtype=float)
        return add_intercept(X) if self.fit_intercept else X

    def fit(self, X, y, sample_weight=None, offset=None):
        fam = self.family
        Xd = self._design(X)
        y = np.asarray(y, dtype=float)
        n, d = Xd.shape
        a = np.ones(n) if sample_weight is None else np.asarray(sample_weight, float)
        off = np.zeros(n) if offset is None else np.asarray(offset, float)
        pen = np.ones(d)
        if self.fit_intercept:
            pen[0] = 0.0
        mu = fam.init_mu(y)
        eta = fam.link(mu)
        dev = fam.deviance(y, mu, a)
        beta = np.zeros(d)
        self.deviance_path_ = [dev]
        for it in range(1, self.max_iter + 1):
            gp = fam.link_deriv(mu)
            z = (eta - off) + (y - mu) * gp
            W = a / (fam.variance(mu) * gp ** 2)
            A = Xd.T @ (Xd * W[:, None]) + self.lam * np.diag(pen)
            beta = np.linalg.solve(A, Xd.T @ (W * z))
            eta = Xd @ beta + off
            mu = fam.inv_link(eta)
            if isinstance(fam, Bernoulli):
                mu = np.clip(mu, 1e-15, 1 - 1e-15)
            dev_new = fam.deviance(y, mu, a)
            self.deviance_path_.append(dev_new)
            if abs(dev - dev_new) < self.tol * (abs(dev_new) + 0.1):
                dev = dev_new
                break
            dev = dev_new
        self.coef_, self.n_iter_, self.deviance_ = beta, it, dev
        # phân tán phi: = 1 cho Bernoulli/Poisson; ước lượng Pearson cho Gauss
        if isinstance(fam, Gaussian):
            self.scale_ = float(np.sum(a * (y - mu) ** 2) / max(n - d, 1))
        else:
            self.scale_ = 1.0
        W = a / (fam.variance(mu) * fam.link_deriv(mu) ** 2)
        info = Xd.T @ (Xd * W[:, None]) + self.lam * np.diag(pen)
        self.cov_ = self.scale_ * np.linalg.inv(info)
        self.bse_ = np.sqrt(np.diag(self.cov_))
        self.loglik_ = fam.loglik(y, mu, a, self.scale_)
        return self

    def predict(self, X, offset=None):
        eta = self._design(X) @ self.coef_
        if offset is not None:
            eta = eta + offset
        return self.family.inv_link(eta)
