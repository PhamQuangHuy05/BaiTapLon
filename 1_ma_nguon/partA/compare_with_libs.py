"""Phần A — đối chiếu các cài đặt tự viết với thư viện chuẩn.

Xuất: results/partA_compare.csv, results/partA_compare.md,
      report/figures/A_convergence.pdf (tốc độ hội tụ IRLS / GD-Armijo / L-BFGS).
Chạy: python partA/compare_with_libs.py
"""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from logreg import (GLM, IsotonicPAVA, LogisticRegressionIRLS, PlattScaling, SoftmaxRegression,
                    TemperatureScaling, softmax)
from logreg.utils import logsumexp

ROOT = Path(__file__).resolve().parents[1]
# hình lưu thẳng vào thư mục báo cáo (2_bao_cao_nop/report/figures) để LaTeX dùng
OUT, FIG = ROOT / "results", ROOT.parent / "2_bao_cao_nop" / "report" / "figures"
OUT.mkdir(exist_ok=True), FIG.mkdir(parents=True, exist_ok=True)
SEED = 2026
rows = []


def rec(task, ours, ref, metric, diff, t_ours=None, t_ref=None, note=""):
    rows.append(dict(task=task, ours=ours, reference=ref, metric=metric, max_abs_diff=diff,
                     time_ours_s=t_ours, time_ref_s=t_ref, note=note))


def timed(f):
    t = time.perf_counter(); r = f(); return r, time.perf_counter() - t


rng = np.random.default_rng(SEED)

# 1. Nhị phân: IRLS vs sklearn -----------------------------------------------
n, d = 2000, 10
X = rng.normal(size=(n, d)); w = rng.normal(size=d)
y = (rng.random(n) < 1 / (1 + np.exp(-(X @ w + 0.5)))).astype(float)
for lam in [0.0, 1.0, 10.0]:
    ours, to = timed(lambda: LogisticRegressionIRLS(lam=lam).fit(X, y))
    sk, ts = timed(lambda: LogisticRegression(C=np.inf if lam == 0 else 1 / lam, tol=1e-12,
                                              max_iter=10000).fit(X, y))
    diff = np.max(np.abs(ours.coef_ - np.r_[sk.intercept_, sk.coef_.ravel()]))
    rec(f"Logistic nhị phân, lambda={lam}", f"IRLS ({ours.n_iter_} vòng)", "sklearn lbfgs",
        "hệ số", diff, to, ts)

# 2. Softmax: GD-Armijo vs L-BFGS (SciPy) vs sklearn --------------------------
n, d, K = 3000, 20, 4
X3 = rng.normal(size=(n, d))
y3 = np.argmax(X3 @ rng.normal(size=(d, K)) * 0.7 + rng.gumbel(size=(n, K)), axis=1)
lam = 1.0
gd, tg = timed(lambda: SoftmaxRegression(lam=lam, solver="gd", tol=1e-9, max_iter=50000).fit(X3, y3))
lb, tl = timed(lambda: SoftmaxRegression(lam=lam, solver="lbfgs", tol=1e-10).fit(X3, y3))
sk, ts = timed(lambda: LogisticRegression(C=1 / lam, tol=1e-12, max_iter=10000).fit(X3, y3))
Pg, Pl, Ps = gd.predict_proba(X3), lb.predict_proba(X3), sk.predict_proba(X3)
rec("Softmax K=4, lambda=1", f"GD+Armijo ({gd.n_iter_} vòng)", "SciPy L-BFGS-B", "xác suất",
    np.max(np.abs(Pg - Pl)), tg, tl)
rec("Softmax K=4, lambda=1", f"GD+Armijo ({gd.n_iter_} vòng)", "sklearn multinomial", "xác suất",
    np.max(np.abs(Pg - Ps)), tg, ts)
fstar = lb.history[-1]["loss"]

# hình hội tụ
f_irls = [h["loss"] for h in LogisticRegressionIRLS(lam=1.0, tol=1e-16, max_iter=12).fit(X, y).history]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].semilogy(np.maximum(np.array(f_irls) - min(f_irls), 1e-16), "o-")
ax[0].set_title("IRLS (Newton), nhị phân, $\\lambda=1$")
ax[0].set_xlabel("vòng lặp"); ax[0].set_ylabel("$\\ell(w_k)-\\ell^\\star$")
fg = np.array([h["loss"] for h in gd.history])
ax[1].semilogy(np.maximum(fg - fstar, 1e-16), label="GD + Armijo (bước BB)")
ax[1].axhline(1e-16, color="gray", lw=0.5)
ax[1].set_title("Softmax K=4: hạ gradient"); ax[1].set_xlabel("vòng lặp"); ax[1].legend()
fig.tight_layout(); fig.savefig(FIG / "A_convergence.pdf"); fig.savefig(FIG / "A_convergence.png", dpi=150); plt.close(fig)

# 3. GLM: một thủ tục IRLS cho 3 họ vs statsmodels -----------------------------
Xg = rng.normal(size=(1500, 4)); eta = 0.3 + Xg @ np.array([0.4, -0.2, 0.1, 0.3])
for fam, smf, yg in [("bernoulli", sm.families.Binomial(), (rng.random(1500) < 1 / (1 + np.exp(-eta))).astype(float)),
                     ("poisson", sm.families.Poisson(), rng.poisson(np.exp(eta)).astype(float)),
                     ("gaussian", sm.families.Gaussian(), eta + rng.normal(size=1500))]:
    ours, to = timed(lambda: GLM(fam).fit(Xg, yg))
    ref, ts = timed(lambda: sm.GLM(yg, sm.add_constant(Xg), family=smf).fit(tol=1e-12))
    rec(f"GLM {fam}", f"IRLS chung ({ours.n_iter_} vòng)", "statsmodels GLM", "hệ số",
        np.max(np.abs(ours.coef_ - ref.params)), to, ts)
    rec(f"GLM {fam}", "IRLS chung", "statsmodels GLM", "sai số chuẩn",
        np.max(np.abs(ours.bse_ - ref.bse)))
    rec(f"GLM {fam}", "IRLS chung", "statsmodels GLM", "deviance",
        abs(ours.deviance_ - ref.deviance))

# 4. Hiệu chuẩn ---------------------------------------------------------------
s = rng.normal(size=5000) * 2
yc = (rng.random(5000) < 1 / (1 + np.exp(-(1.7 * s - 0.4)))).astype(float)
pl = PlattScaling(platt_targets=False).fit(s, yc)
skp = LogisticRegression(C=np.inf, tol=1e-12).fit(s[:, None], yc)
rec("Platt scaling", "IRLS 1 chiều", "sklearn LogisticRegression", "(A, B)",
    max(abs(pl.A_ - skp.coef_[0, 0]), abs(pl.B_ - skp.intercept_[0])))
iso = IsotonicPAVA().fit(s, yc)
ski = IsotonicRegression(out_of_bounds="clip").fit(s, yc)
grid = np.linspace(s.min(), s.max(), 1000)
rec("Hồi quy đẳng trương", "PAVA", "sklearn IsotonicRegression", "giá trị khớp",
    np.max(np.abs(iso.predict_proba(grid) - ski.predict(grid))))
Z = rng.normal(scale=3, size=(5000, 5))
yt = np.array([rng.choice(5, p=p) for p in softmax(Z / 1.8, axis=1)])
ts_ = TemperatureScaling().fit(Z, yt)
zy = Z[np.arange(5000), yt]
ref = minimize_scalar(lambda T: np.sum(logsumexp(Z / T, axis=1) - zy / T), bounds=(0.05, 20),
                      method="bounded", options=dict(xatol=1e-12))
rec("Temperature scaling", f"Newton theo u=1/T (T={ts_.T_:.4f})", "SciPy minimize_scalar",
    "T", abs(ts_.T_ - ref.x))

# 5. Ổn định số log-sum-exp -------------------------------------------------
Zbig = np.array([[1000.0, 999.0, -1000.0]])
with np.errstate(over="ignore"):
    naive = np.log(np.sum(np.exp(Zbig)))  # inf (minh họa tràn số)
rec("log-sum-exp", f"ổn định = {logsumexp(Zbig, axis=1)[0]:.6f}", f"ngây thơ = {naive}", "giá trị",
    abs(logsumexp(Zbig, axis=1)[0] - (1000 + np.log1p(np.exp(-1)))), note="ngây thơ tràn số")

df = pd.DataFrame(rows)
df.to_csv(OUT / "partA_compare.csv", index=False)
with open(OUT / "partA_compare.md", "w", encoding="utf-8") as f:
    f.write(df.to_markdown(index=False, floatfmt=".2e"))
print(df.to_string())
