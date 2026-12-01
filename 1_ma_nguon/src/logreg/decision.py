"""Lý thuyết quyết định: ngưỡng Bayes theo chi phí, quyết định đa lớp theo
ma trận chi phí, điều chỉnh xác suất khi tỷ lệ lớp thay đổi (B.6) và
ước lượng tỷ lệ lớp mới bằng EM (Saerens và cộng sự, 2002).
"""
from __future__ import annotations

import numpy as np

from .utils import logit, sigmoid


def bayes_threshold(c_fp, c_fn):
    """B.5: gán nhãn dương khi P(Y=1|x) >= c_FP / (c_FP + c_FN)."""
    return c_fp / (c_fp + c_fn)


def cost_sensitive_predict(P, C):
    """C[k, j] = chi phí khi dự đoán k mà nhãn thật là j.
    Quy tắc Bayes: argmin_k sum_j C[k, j] P(Y=j|x)."""
    return np.argmin(np.asarray(P) @ np.asarray(C).T, axis=1)


def expected_cost(y_true, y_pred, C):
    C = np.asarray(C)
    return float(np.mean(C[np.asarray(y_pred), np.asarray(y_true)]))


def prior_shift_binary(p, pi, pi_new):
    """B.6: logit p' = logit p + log[pi'(1-pi) / (pi(1-pi'))]."""
    return sigmoid(logit(p) + np.log(pi_new * (1 - pi) / (pi * (1 - pi_new))))


def prior_shift_multiclass(P, pi, pi_new):
    """Tổng quát đa lớp: p'_k(x) ∝ p_k(x) pi'_k / pi_k."""
    Q = np.asarray(P) * (np.asarray(pi_new) / np.asarray(pi))[None, :]
    return Q / Q.sum(1, keepdims=True)


def em_prior_estimate(P, pi_train, max_iter=1000, tol=1e-10):
    """Ước lượng tỷ lệ lớp trên dữ liệu triển khai KHÔNG nhãn (Saerens 2002)."""
    pi = np.asarray(pi_train, float).copy()
    for _ in range(max_iter):
        Q = prior_shift_multiclass(P, pi_train, pi)
        new = Q.mean(0)
        if np.max(np.abs(new - pi)) < tol:
            pi = new
            break
        pi = new
    return pi, prior_shift_multiclass(P, pi_train, pi)


def recall_at_fpr(scores, y_pos, target_fpr):
    """Recall của lớp dương khi chọn ngưỡng sao cho FPR trên lớp âm <= target_fpr."""
    s, y = np.asarray(scores, float), np.asarray(y_pos, int)
    neg = np.sort(s[y == 0])[::-1]
    k = int(np.floor(target_fpr * len(neg)))
    thr = neg[k] if k < len(neg) else -np.inf
    # dự đoán dương khi s > thr  => số âm tính giả dương <= k
    pred = s > thr
    fpr = pred[y == 0].mean() if (y == 0).any() else 0.0
    rec = pred[y == 1].mean() if (y == 1).any() else np.nan
    return float(rec), float(fpr), float(thr)
