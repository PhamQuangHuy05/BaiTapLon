"""C.4 — Trọng số lớp (a1, a0) dịch logit tối ưu một lượng log(a1/a0).

Mô hình đúng: logit P(Y=1|x) = b0 + b^T x. Huấn luyện có trọng số (IRLS, Phần A)
=> hệ số chặn dịch log(a1/a0), các hệ số còn lại không đổi.
Liên hệ B.5: a1 = c_FN, a0 = c_FP với ngưỡng 0.5 <=> không trọng số với
ngưỡng c_FP/(c_FP + c_FN).
"""
import numpy as np
import pandas as pd

from common import SEEDS, mean_std, save_json
from logreg import LogisticRegressionIRLS, bayes_threshold

b0, b = -1.0, np.array([1.5, -0.8])
pairs = [(1, 1), (2, 1), (5, 1), (10, 1), (1, 4)]
rows = []
agree = []
for seed in SEEDS:
    r = np.random.default_rng(seed)
    n = 200_000
    X = r.normal(size=(n, 2))
    y = (r.random(n) < 1 / (1 + np.exp(-(b0 + X @ b)))).astype(float)
    base = LogisticRegressionIRLS().fit(X, y)
    for a1, a0 in pairs:
        sw = np.where(y == 1, a1, a0).astype(float)
        m = LogisticRegressionIRLS().fit(X, y, sample_weight=sw)
        rows.append(dict(seed=seed, a1=a1, a0=a0, shift=m.intercept_ - base.intercept_,
                         theory=np.log(a1 / a0),
                         slope_change=np.max(np.abs(m.weights_ - base.weights_))))
    # tương đương quyết định: c_FP=1, c_FN=5
    c_fp, c_fn = 1.0, 5.0
    mw = LogisticRegressionIRLS().fit(X, y, sample_weight=np.where(y == 1, c_fn, c_fp))
    d1 = mw.predict_proba(X)[:, 1] >= 0.5
    d2 = base.predict_proba(X)[:, 1] >= bayes_threshold(c_fp, c_fn)
    agree.append(np.mean(d1 == d2))
df = pd.DataFrame(rows)
summ = df.groupby(["a1", "a0"]).agg(shift_mean=("shift", "mean"), shift_std=("shift", "std"),
                                    theory=("theory", "first"),
                                    slope_change_max=("slope_change", "max")).reset_index()
print(summ.to_string(index=False))
print("Tỷ lệ quyết định trùng (trọng số c_FN/c_FP, ngưỡng .5) vs (không trọng số, ngưỡng B.5):",
      mean_std(agree))
save_json("C4_class_weights.json", dict(summary=summ.to_dict("records"), decision_agreement=mean_std(agree)))
