"""Hồi quy logistic nhị phân (Newton/IRLS) và hồi quy softmax đa lớp
(hạ gradient + tìm bước Armijo), cài đặt từ đầu bằng NumPy.

Quy ước: ma trận thiết kế X đã có cột hệ số chặn ở vị trí 0 nếu
``fit_intercept=True`` (lớp tự thêm). Hệ số chặn KHÔNG bị phạt L2.

Hàm mục tiêu (nhị phân, có trọng số mẫu a_i):
    l(w) = sum_i a_i [log(1+e^{z_i}) - y_i z_i] + (lam/2) ||D w||^2,  z = X w
    grad = X^T A (p - y) + lam D w
    hess = X^T A S X + lam D,   S = diag(p_i (1 - p_i))
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from .utils import add_intercept, log1pexp, log_softmax, one_hot, sigmoid, softmax


def _pen_mask(d, fit_intercept):
    m = np.ones(d)
    if fit_intercept:
        m[0] = 0.0
    return m


# ----------------------------------------------------------------------------
# Nhị phân
# ----------------------------------------------------------------------------
def binary_nll(w, X, y, lam=0.0, sample_weight=None, pen=None):
    a = np.ones(X.shape[0]) if sample_weight is None else sample_weight
    pen = np.ones_like(w) if pen is None else pen
    z = X @ w
    return float(np.sum(a * (log1pexp(z) - y * z)) + 0.5 * lam * np.sum(pen * w * w))


def binary_grad(w, X, y, lam=0.0, sample_weight=None, pen=None):
    a = np.ones(X.shape[0]) if sample_weight is None else sample_weight
    pen = np.ones_like(w) if pen is None else pen
    p = sigmoid(X @ w)
    return np.asarray(X.T @ (a * (p - y))).ravel() + lam * pen * w


def binary_hess(w, X, y, lam=0.0, sample_weight=None, pen=None):
    a = np.ones(X.shape[0]) if sample_weight is None else sample_weight
    pen = np.ones_like(w) if pen is None else pen
    p = sigmoid(X @ w)
    s = a * p * (1 - p)
    if sp.issparse(X):
        H = (X.T @ sp.diags(s) @ X).toarray()
    else:
        H = X.T @ (X * s[:, None])
    return H + lam * np.diag(pen)


@dataclass
class LogisticRegressionIRLS:
    """Hồi quy logistic nhị phân giải bằng Newton dưới dạng IRLS.

    Mỗi vòng: z = X w + S^{-1}(y - p);  w <- (X^T S X + lam D)^{-1} X^T S z.
    Có cơ chế giảm nửa bước (step halving) để bảo đảm hàm mục tiêu giảm,
    cần thiết khi dữ liệu khả tách (MLE không tồn tại, xem B.2).
    """

    lam: float = 0.0
    fit_intercept: bool = True
    max_iter: int = 100
    tol: float = 1e-10
    step_halving: bool = True
    coef_: np.ndarray | None = None
    history: list = field(default_factory=list)
    n_iter_: int = 0

    def _design(self, X):
        return add_intercept(X) if self.fit_intercept else X

    def fit(self, X, y, sample_weight=None, w0=None):
        Xd = self._design(X)
        y = np.asarray(y, dtype=float)
        n, d = Xd.shape
        a = np.ones(n) if sample_weight is None else np.asarray(sample_weight, float)
        pen = _pen_mask(d, self.fit_intercept)
        w = np.zeros(d) if w0 is None else np.array(w0, dtype=float)
        f = binary_nll(w, Xd, y, self.lam, a, pen)
        self.history = [dict(it=0, loss=f, wnorm=float(np.linalg.norm(w)), w=w.copy())]
        for it in range(1, self.max_iter + 1):
            eta = Xd @ w
            p = sigmoid(eta)
            s = np.clip(a * p * (1 - p), 1e-12, None)
            zwork = eta + a * (y - p) / s  # biến phản hồi làm việc
            if sp.issparse(Xd):
                A = (Xd.T @ sp.diags(s) @ Xd).toarray()
                b = np.asarray(Xd.T @ (s * zwork)).ravel()
            else:
                A = Xd.T @ (Xd * s[:, None])
                b = Xd.T @ (s * zwork)
            A = A + self.lam * np.diag(pen)
            try:
                w_new = np.linalg.solve(A, b)
            except np.linalg.LinAlgError:
                w_new = np.linalg.lstsq(A, b, rcond=None)[0]
            # giảm nửa bước nếu hàm mục tiêu không giảm
            step, f_new = 1.0, binary_nll(w_new, Xd, y, self.lam, a, pen)
            if self.step_halving:
                while f_new > f + 1e-12 and step > 1e-8:
                    step *= 0.5
                    w_try = w + step * (w_new - w)
                    f_new = binary_nll(w_try, Xd, y, self.lam, a, pen)
                    if f_new <= f + 1e-12:
                        w_new = w_try
            dw = np.linalg.norm(w_new - w)
            w, f_old, f = w_new, f, f_new
            self.history.append(dict(it=it, loss=f, wnorm=float(np.linalg.norm(w)), w=w.copy()))
            if dw < self.tol * (1 + np.linalg.norm(w)) or abs(f_old - f) < self.tol * (1 + abs(f)):
                break
        self.coef_, self.n_iter_ = w, it
        return self

    @property
    def intercept_(self):
        return self.coef_[0] if self.fit_intercept else 0.0

    @property
    def weights_(self):
        return self.coef_[1:] if self.fit_intercept else self.coef_

    def decision_function(self, X):
        return np.asarray(self._design(X) @ self.coef_).ravel()

    def predict_proba(self, X):
        p1 = sigmoid(self.decision_function(X))
        return np.column_stack([1 - p1, p1])

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


# ----------------------------------------------------------------------------
# Đa lớp (softmax)
# ----------------------------------------------------------------------------
def softmax_nll(W, X, Y, lam=0.0, sample_weight=None, pen=None):
    a = np.ones(X.shape[0]) if sample_weight is None else sample_weight
    pen = np.ones(W.shape[0]) if pen is None else pen
    Z = np.asarray(X @ W)
    L = log_softmax(Z, axis=1)
    return float(-np.sum(a * np.sum(Y * L, axis=1)) + 0.5 * lam * np.sum(pen[:, None] * W * W))


def softmax_grad(W, X, Y, lam=0.0, sample_weight=None, pen=None):
    a = np.ones(X.shape[0]) if sample_weight is None else sample_weight
    pen = np.ones(W.shape[0]) if pen is None else pen
    P = softmax(np.asarray(X @ W), axis=1)
    return np.asarray(X.T @ (a[:, None] * (P - Y))) + lam * pen[:, None] * W


@dataclass
class SoftmaxRegression:
    """Hồi quy softmax đa lớp, chính quy hóa L2 (không phạt hệ số chặn).

    solver="gd"   : hạ gradient, tìm bước quay lui Armijo
                    f(W - t G) <= f(W) - c t ||G||^2, bước khởi tạo
                    Barzilai–Borwein (vẫn là hạ gradient thuần).
    solver="lbfgs": dùng scipy.optimize (L-BFGS-B) trên CÙNG hàm mục tiêu
                    và gradient tự cài đặt — chỉ để đối chiếu (Phần A.2).
    """

    lam: float = 1e-3
    fit_intercept: bool = True
    solver: str = "gd"
    max_iter: int = 2000
    tol: float = 1e-7
    armijo_c: float = 1e-4
    armijo_beta: float = 0.5
    coef_: np.ndarray | None = None
    classes_: np.ndarray | None = None
    history: list = field(default_factory=list)
    n_iter_: int = 0

    def _design(self, X):
        return add_intercept(X) if self.fit_intercept else X

    def fit(self, X, y, sample_weight=None):
        Xd = self._design(X)
        self.classes_, yi = np.unique(np.asarray(y), return_inverse=True)
        K, (n, d) = len(self.classes_), Xd.shape
        Y = one_hot(yi, K)
        a = np.ones(n) if sample_weight is None else np.asarray(sample_weight, float)
        pen = _pen_mask(d, self.fit_intercept)
        f_ = lambda W: softmax_nll(W, Xd, Y, self.lam, a, pen)
        g_ = lambda W: softmax_grad(W, Xd, Y, self.lam, a, pen)
        W = np.zeros((d, K))
        if self.solver == "lbfgs":
            from scipy.optimize import minimize

            res = minimize(lambda v: f_(v.reshape(d, K)), W.ravel(),
                           jac=lambda v: g_(v.reshape(d, K)).ravel(),
                           method="L-BFGS-B",
                           options=dict(maxiter=self.max_iter, gtol=self.tol, ftol=1e-15))
            self.coef_, self.n_iter_ = res.x.reshape(d, K), res.nit
            self.history = [dict(it=res.nit, loss=res.fun)]
            return self

        f, G = f_(W), g_(W)
        g0 = np.linalg.norm(G) + 1e-300
        t = 1.0
        W_prev = G_prev = None
        self.history = [dict(it=0, loss=f, gnorm=float(np.linalg.norm(G)))]
        for it in range(1, self.max_iter + 1):
            if W_prev is not None:  # bước Barzilai–Borwein làm bước thử đầu tiên
                s, r = (W - W_prev).ravel(), (G - G_prev).ravel()
                sr = s @ r
                t = (s @ s) / sr if sr > 1e-300 else t * 2
            gg = np.sum(G * G)
            while True:  # quay lui Armijo
                W_new = W - t * G
                f_new = f_(W_new)
                if f_new <= f - self.armijo_c * t * gg or t < 1e-20:
                    break
                t *= self.armijo_beta
            W_prev, G_prev = W, G
            W, f_old, f = W_new, f, f_new
            G = g_(W)
            gn = float(np.linalg.norm(G))
            self.history.append(dict(it=it, loss=f, gnorm=gn, step=t))
            if gn <= self.tol * max(1.0, g0) or abs(f_old - f) <= 1e-15 * max(1.0, abs(f)):
                break
        self.coef_, self.n_iter_ = W, it
        return self

    def decision_function(self, X):
        return np.asarray(self._design(X) @ self.coef_)

    def predict_proba(self, X):
        return softmax(self.decision_function(X), axis=1)

    def predict(self, X):
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]
