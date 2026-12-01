"""C.5 — ROC và precision–recall khi tỷ lệ lớp dương giảm từ 50% xuống 1%.

Điểm số: s | y=1 ~ N(1.5, 1), s | y=0 ~ N(0, 1) (phân phối có điều kiện cố định,
chỉ tỷ lệ lớp thay đổi). TPR, FPR chỉ phụ thuộc phân phối có điều kiện nên ROC
không đổi; precision = pi TPR / (pi TPR + (1-pi) FPR) phụ thuộc trực tiếp pi.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from common import FIG, SEEDS, plt, save_json

mu1 = 1.5
prevs = [0.5, 0.2, 0.05, 0.01]
N = 100_000
rows = []
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for pi in prevs:
    for seed in SEEDS:
        r = np.random.default_rng(seed)
        y = (r.random(N) < pi).astype(int)
        s = r.normal(size=N) + mu1 * y
        rows.append(dict(pi=pi, seed=seed, auc=roc_auc_score(y, s), ap=average_precision_score(y, s),
                         prec_at_tpr80=None))
        if seed == 0:
            fpr, tpr, _ = roc_curve(y, s)
            pr, rc, _ = precision_recall_curve(y, s)
            ax[0].plot(fpr, tpr, label=f"$\\pi$={pi:.0%}")
            ax[1].plot(rc, pr, label=f"$\\pi$={pi:.0%}")
    # precision lý thuyết tại TPR = 0.8
    t = mu1 + norm.ppf(0.2)
    fpr_t = 1 - norm.cdf(t)
    for rr in rows[-len(SEEDS):]:
        rr["prec_at_tpr80"] = pi * 0.8 / (pi * 0.8 + (1 - pi) * fpr_t)
ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR"); ax[0].set_title("ROC (các đường gần trùng nhau)")
ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].set_title("Precision–Recall")
for a in ax:
    a.legend()
fig.tight_layout(); fig.savefig(FIG / "C5_roc_pr.pdf"); fig.savefig(FIG / "C5_roc_pr.png", dpi=150); plt.close(fig)
df = pd.DataFrame(rows)
summ = df.groupby("pi").agg(auc_mean=("auc", "mean"), auc_std=("auc", "std"), ap_mean=("ap", "mean"),
                            ap_std=("ap", "std"), prec_at_tpr80_theory=("prec_at_tpr80", "first"))
summ["auc_theory"] = norm.cdf(mu1 / np.sqrt(2))
print(summ.to_string())
save_json("C5_roc_pr.json", summ.reset_index().to_dict("records"))
