"""C.3 — Dữ liệu khả tách: quỹ đạo ||w_k|| khi không / có chính quy hóa (đối chiếu B.2).

Hạ gradient bước 1/L với L = ||X||_2^2 / 4 (hằng số Lipschitz của gradient).
Không chính quy: ||w_k|| tăng không giới hạn (xấp xỉ log k), loss -> 0.
Có lambda > 0: ||w_k|| hội tụ về ||w*_lambda|| hữu hạn.
"""
import numpy as np

from common import FIG, SEEDS, mean_std, plt, save_json
from logreg import LogisticRegressionIRLS
from logreg.logistic import binary_grad
from logreg.utils import add_intercept

T = 100_000
checkpoints = np.unique(np.logspace(0, np.log10(T), 60).astype(int))
curves = {0.0: [], 0.1: [], 1.0: []}
slopes = []
for seed in SEEDS:
    r = np.random.default_rng(seed)
    n = 100
    X = r.normal(size=(n, 2))
    w_true = np.array([2.0, -1.0])
    margin = X @ w_true
    keep = np.abs(margin) > 0.3                 # tạo lề dương -> khả tách chặt
    X, y = X[keep], (margin[keep] > 0).astype(float)
    Xd = add_intercept(X)
    L = np.linalg.norm(Xd, 2) ** 2 / 4
    for lam in curves:
        pen = np.array([0.0, 1, 1])
        w = np.zeros(3)
        eta = 1 / (L + lam)
        traj = []
        for k in range(1, T + 1):
            w -= eta * binary_grad(w, Xd, y, lam, pen=pen)
            if k in set(checkpoints):
                traj.append(np.linalg.norm(w))
        curves[lam].append(traj)
    tr = np.array(curves[0.0][-1])
    # độ dốc của ||w_k|| theo log k ở nửa sau
    half = len(checkpoints) // 2
    slopes.append(np.polyfit(np.log(checkpoints[half:]), tr[half:], 1)[0])

# Newton/IRLS không chính quy: ||w|| tăng gần tuyến tính theo số vòng
r = np.random.default_rng(0)
X = r.normal(size=(100, 2)); m = X @ np.array([2.0, -1.0]); k = np.abs(m) > 0.3
irls = LogisticRegressionIRLS(lam=0.0, max_iter=30, tol=0).fit(X[k], (m[k] > 0).astype(float))
irls_norms = [h["wnorm"] for h in irls.history]

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for lam, c in zip(curves, ["C3", "C0", "C2"]):
    A = np.array(curves[lam])
    mu, sd = A.mean(0), A.std(0, ddof=1)
    ax[0].semilogx(checkpoints, mu, color=c, label=f"$\\lambda={lam}$")
    ax[0].fill_between(checkpoints, mu - sd, mu + sd, color=c, alpha=0.2)
ax[0].set_xlabel("vòng lặp $k$ (thang log)"); ax[0].set_ylabel("$\\|w_k\\|$")
ax[0].set_title("Hạ gradient bước $1/L$, trung bình ± đlc (5 hạt giống)"); ax[0].legend()
ax[1].plot(irls_norms, "o-", ms=3)
ax[1].set_xlabel("vòng Newton/IRLS"); ax[1].set_ylabel("$\\|w_k\\|$")
ax[1].set_title("IRLS không chính quy hóa trên dữ liệu khả tách")
fig.tight_layout(); fig.savefig(FIG / "C3_separable.pdf"); fig.savefig(FIG / "C3_separable.png", dpi=150); plt.close(fig)

final = {str(l): mean_std([c[-1] for c in curves[l]]) for l in curves}
print("||w_T|| cuối (mean, std):", final)
print("độ dốc d||w||/d log k (lambda=0):", mean_std(slopes))
save_json("C3_separable.json", dict(final_norm=final, slope_vs_logk=mean_std(slopes),
                                     irls_norms=irls_norms))
