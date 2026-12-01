"""Hiệu chuẩn xác suất hậu nghiệm và các độ đo hiệu chuẩn.

- PlattScaling       : p = sigma(A s + B), khớp bằng IRLS (Phần A.2) trên nhãn
                       đã làm trơn kiểu Platt (N+ + 1)/(N+ + 2), 1/(N- + 2).
- IsotonicPAVA       : hồi quy đẳng trương bằng thuật toán Pool Adjacent Violators.
- TemperatureScaling : softmax(z / T); tối ưu theo u = 1/T, hàm NLL lồi theo u
                       nên dùng Newton một chiều.
- ece, brier, murphy_decomposition, reliability_diagram.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .logistic import LogisticRegressionIRLS
from .utils import logsumexp, sigmoid, softmax


# ----------------------------------------------------------------------------
@dataclass
class PlattScaling:
    platt_targets: bool = True

    def fit(self, scores, y):
        s = np.asarray(scores, float).reshape(-1, 1)
        y = np.asarray(y, float)
        if self.platt_targets:
            npos, nneg = y.sum(), (1 - y).sum()
            t = np.where(y == 1, (npos + 1) / (npos + 2), 1 / (nneg + 2))
        else:
            t = y
        m = LogisticRegressionIRLS(lam=0.0).fit(s, t)
        self.B_, self.A_ = m.coef_
        return self

    def predict_proba(self, scores):
        return sigmoid(self.A_ * np.asarray(scores, float) + self.B_)


# ----------------------------------------------------------------------------
def pava(y, w=None):
    """Nghiệm của min sum w_i (f_i - y_i)^2 với f_1 <= ... <= f_n (y đã sắp theo x)."""
    y = np.asarray(y, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    vals, wts, cnts = [], [], []
    for yi, wi in zip(y, w):
        vals.append(yi), wts.append(wi), cnts.append(1)
        # gộp khối khi vi phạm tính đơn điệu
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, c2 = vals.pop(), wts.pop(), cnts.pop()
            v1, w1, c1 = vals.pop(), wts.pop(), cnts.pop()
            wt = w1 + w2
            vals.append((w1 * v1 + w2 * v2) / wt), wts.append(wt), cnts.append(c1 + c2)
    return np.repeat(vals, cnts)


@dataclass
class IsotonicPAVA:
    def fit(self, scores, y, sample_weight=None):
        s = np.asarray(scores, float)
        y = np.asarray(y, float)
        w = np.ones_like(s) if sample_weight is None else np.asarray(sample_weight, float)
        order = np.lexsort((y, s))
        s, y, w = s[order], y[order], w[order]
        # gộp các điểm có cùng điểm số trước (trung bình có trọng số)
        us, inv = np.unique(s, return_inverse=True)
        wy = np.bincount(inv, weights=w * y)
        ws = np.bincount(inv, weights=w)
        fitted = pava(wy / ws, ws)
        self.x_, self.y_ = us, fitted
        return self

    def predict_proba(self, scores):
        return np.interp(np.asarray(scores, float), self.x_, self.y_)


# ----------------------------------------------------------------------------
@dataclass
class TemperatureScaling:
    max_iter: int = 100
    tol: float = 1e-12

    def fit(self, logits, y):
        Z = np.asarray(logits, float)
        y = np.asarray(y, int)
        zy = Z[np.arange(len(y)), y]
        u = 1.0
        nll = lambda u: float(np.sum(logsumexp(u * Z, axis=1) - u * zy))
        f = nll(u)
        for _ in range(self.max_iter):
            P = softmax(u * Z, axis=1)
            Ez = np.sum(P * Z, axis=1)
            g = float(np.sum(Ez - zy))                     # d/du NLL
            h = float(np.sum(np.sum(P * Z * Z, axis=1) - Ez ** 2))  # d2/du2 = sum Var_p[z] >= 0
            step = g / max(h, 1e-12)
            t = 1.0
            while True:  # Newton có quay lui, giữ u > 0
                u_new = u - t * step
                if u_new > 0 and nll(u_new) <= f + 1e-12:
                    break
                t *= 0.5
                if t < 1e-12:
                    u_new = u
                    break
            f_new = nll(u_new)
            done = abs(u_new - u) < self.tol * max(1.0, u)
            u, f = u_new, f_new
            if done:
                break
        self.T_ = 1.0 / u
        return self

    def predict_proba(self, logits):
        return softmax(np.asarray(logits, float) / self.T_, axis=1)


# ----------------------------------------------------------------------------
def ece(conf, correct, n_bins=10, strategy="uniform"):
    """ECE = sum_m |B_m|/n |acc(B_m) - conf(B_m)|.

    conf    : độ tin cậy (nhị phân: xác suất lớp dương; đa lớp: max_k p_k)
    correct : nhị phân: nhãn y in {0,1}; đa lớp: 1{dự đoán đúng}
    Thùng đều [0,1/M), ..., [(M-1)/M, 1]; strategy="quantile" chia theo phân vị.
    """
    conf = np.asarray(conf, float)
    correct = np.asarray(correct, float)
    if strategy == "uniform":
        edges = np.linspace(0, 1, n_bins + 1)
    else:
        edges = np.quantile(conf, np.linspace(0, 1, n_bins + 1))
        edges[0], edges[-1] = 0.0, 1.0
    idx = np.clip(np.searchsorted(edges, conf, side="right") - 1, 0, n_bins - 1)
    total, rows = 0.0, []
    for m in range(n_bins):
        mask = idx == m
        if mask.any():
            acc, cf = correct[mask].mean(), conf[mask].mean()
            total += mask.mean() * abs(acc - cf)
            rows.append((edges[m], edges[m + 1], int(mask.sum()), acc, cf))
        else:
            rows.append((edges[m], edges[m + 1], 0, np.nan, np.nan))
    return float(total), rows


def multiclass_ece(P, y, n_bins=15):
    P = np.asarray(P)
    pred = P.argmax(1)
    return ece(P.max(1), (pred == np.asarray(y)).astype(float), n_bins)[0]


def brier(p, y):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def multiclass_brier(P, y):
    Y = np.eye(P.shape[1])[np.asarray(y, int)]
    return float(np.mean(np.sum((P - Y) ** 2, axis=1)))


def murphy_decomposition(p, y, n_bins=None):
    """Phân rã Murphy (1973): Brier = REL - RES + UNC.

    n_bins=None: nhóm theo từng giá trị dự báo phân biệt -> đẳng thức đúng tuyệt đối.
    n_bins=M   : nhóm theo M thùng đều -> đẳng thức xấp xỉ (có thêm số hạng
                 phương sai trong thùng), trả về cả phần dư.
    """
    p, y = np.asarray(p, float), np.asarray(y, float)
    n, ybar = len(y), y.mean()
    if n_bins is None:
        keys = p
    else:
        keys = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    rel = res = 0.0
    for k in np.unique(keys):
        m = keys == k
        nk, fk, ok = m.sum(), p[m].mean(), y[m].mean()
        rel += nk * (fk - ok) ** 2
        res += nk * (ok - ybar) ** 2
    rel, res, unc = rel / n, res / n, ybar * (1 - ybar)
    bs = brier(p, y)
    return dict(brier=bs, reliability=rel, resolution=res, uncertainty=unc,
                residual=bs - (rel - res + unc))


def nll(P, y, eps=1e-15):
    P = np.clip(np.asarray(P, float), eps, 1)
    return float(-np.mean(np.log(P[np.arange(len(y)), np.asarray(y, int)])))


def reliability_diagram(ax, conf, correct, n_bins=10, label=None, **kw):
    _, rows = ece(conf, correct, n_bins)
    mids = [(a + b) / 2 for a, b, c, *_ in rows if c > 0]
    accs = [r[3] for r in rows if r[2] > 0]
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.plot(mids, accs, "o-", label=label, **kw)
    ax.set_xlabel("Độ tin cậy dự báo")
    ax.set_ylabel("Tần suất thực nghiệm")
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    return ax
