"""Phần D — Huấn luyện, hiệu chuẩn, quyết định nhạy chi phí và đánh giá
phát hiện tin nhắn lừa đảo tiếng Việt.

Dữ liệu vào (CSV, đã ẩn danh): id, text, label in {hop_le, quang_cao, lua_dao}, date, source
Chạy:
    python partD/train_eval.py --data data/messages.csv --tag real
    python partD/train_eval.py --data data/demo_messages.csv --tag demo   (kiểm tra pipeline)

Thiết kế đánh giá (chống rò rỉ & đo trôi khái niệm):
  * Bản trùng nguyên văn (cùng nội dung) gom thành một nhóm, luôn nằm cùng một phía.
  * Tập kiểm tra: 20% tin MỚI NHẤT của TỪNG LỚP (--split per_class, mặc định) hoặc của toàn bộ
    (--split global); chỉ dùng một lần ở cuối.
  * Phần còn lại chia 6 khối liên tiếp B0..B5 (cắt tại ranh giới nhóm); kiểm định chéo gốc thời gian mở rộng
    5 phần gập: huấn luyện B0..B(k-1), kiểm định Bk (k=1..5). Bộ vector hóa TF-IDF
    được khớp lại TRÊN TẬP HUẤN LUYỆN của từng phần gập.
  * Siêu tham số chọn theo F1 macro trung bình trên 5 phần gập (chỉ dữ liệu kiểm định).
  * Mô hình cuối: huấn luyện B0..B4, hiệu chuẩn (temperature scaling) trên B5,
    đánh giá trên tập kiểm tra; khoảng tin cậy 95% bằng bootstrap.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from text_norm import normalize  # noqa: E402

from logreg import (SoftmaxRegression, TemperatureScaling, cost_sensitive_predict,  # noqa: E402
                    em_prior_estimate, expected_cost, multiclass_brier, multiclass_ece, nll,
                    prior_shift_multiclass, recall_at_fpr)
from logreg.calibration import ece, reliability_diagram  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["hop_le", "quang_cao", "lua_dao"]
SCAM = LABELS.index("lua_dao")
# Ma trận chi phí C[dự đoán, thật] do nhóm đề xuất (biện luận trong báo cáo, mục D.4)
COST = np.array([
    #  thật: hop_le  quang_cao  lua_dao
    [0.0, 1.0, 20.0],   # dự đoán hop_le     (bỏ lọt lừa đảo rất đắt)
    [3.0, 0.0, 10.0],   # dự đoán quang_cao  (lừa đảo chỉ bị xếp vào rác, không cảnh báo)
    [5.0, 1.0, 0.0],    # dự đoán lua_dao    (cảnh báo nhầm tin hợp lệ, ví dụ OTP thật)
])
GRIDS = {
    "LR-softmax (Phần A)": [0.1, 0.3, 1.0, 3.0, 10.0],
    "Naive Bayes đa thức": [0.01, 0.03, 0.1, 0.3, 1.0],
    "SVM tuyến tính": [0.03, 0.1, 0.3, 1.0, 3.0],
}
TOKEN = r"(?u)<[A-Z]+>|\b\w+\b"


def make_vectorizer():
    return [TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                            token_pattern=TOKEN, lowercase=False),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True,
                            max_features=50000, lowercase=False)]


def vec_fit(texts):
    vs = make_vectorizer()
    X = sp.hstack([v.fit_transform(texts) for v in vs], format="csr")
    return vs, X


def vec_tf(vs, texts):
    return sp.hstack([v.transform(texts) for v in vs], format="csr")


def feat_names(vs):
    return np.r_[["w:" + f for f in vs[0].get_feature_names_out()],
                 ["c:" + f for f in vs[1].get_feature_names_out()]]


def make_model(name, hp):
    if name.startswith("LR"):
        return SoftmaxRegression(lam=hp, solver="gd", tol=1e-5, max_iter=3000)
    if name.startswith("Naive"):
        return MultinomialNB(alpha=hp)
    return LinearSVC(C=hp, max_iter=20000, random_state=0)   # cố định hạt giống (tái lập)


def scores(model, X):
    """Điểm số dạng logit cho hiệu chuẩn: LR -> logit, NB -> log-xác suất, SVM -> lề."""
    if isinstance(model, SoftmaxRegression):
        return model.decision_function(X)
    if isinstance(model, MultinomialNB):
        return model.predict_log_proba(X)
    return model.decision_function(X)


def ensure_classes(model, Z):
    """Đưa cột điểm số về đúng thứ tự LABELS (0..2)."""
    cls = list(model.classes_)
    out = np.full((Z.shape[0], len(LABELS)), -1e9)
    for j, c in enumerate(cls):
        out[:, c] = Z[:, j]
    return out


def split_by_time(df: pd.DataFrame, frac: float, mode: str):
    """Chia theo thời gian, KHÔNG rò rỉ bản trùng.

    * Nhóm = nội dung đã chuẩn hóa: các bản trùng nguyên văn (cùng một tin gửi hàng loạt) luôn ở cùng một phía.
    * Tập kiểm tra: các nhóm MỚI NHẤT (theo lần xuất hiện cuối) chiếm ~frac số bản ghi — tính riêng cho từng
      lớp (per_class) hoặc trên toàn bộ (global). per_class bảo đảm lớp nào cũng có tin mới trong tập kiểm tra
      khi ngày thu thập của các lớp không trùng nhau (bộ nền: tin mới nhất toàn là tin hợp lệ).
    * Phần phát triển (dev) xếp theo lần xuất hiện ĐẦU của nhóm rồi cắt 6 khối liên tiếp tại ranh giới nhóm.
    """
    df["grp"] = df.clean.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    g = df.groupby("grp").agg(first=("date", "min"), last=("date", "max"), size=("id", "size"),
                              label=("label", lambda s: s.mode().iloc[0]))
    g = g.sort_values(["last", "first"], ascending=False)
    test_groups = set()
    parts = [g] if mode == "global" else [g[g.label == lab] for lab in LABELS]
    for part in parts:
        target, acc = frac * part["size"].sum(), 0
        for grp, row in part.iterrows():
            if acc >= target:
                break
            test_groups.add(grp)
            acc += row["size"]
    is_test = df.grp.isin(test_groups)
    test = df[is_test].sort_values(["date", "id"]).reset_index(drop=True)
    dev = df[~is_test].copy()
    dev["g_first"] = dev.grp.map(g["first"])
    dev = dev.sort_values(["g_first", "grp", "date", "id"]).reset_index(drop=True)
    starts = np.flatnonzero(np.r_[True, dev.grp.values[1:] != dev.grp.values[:-1]])  # đầu mỗi nhóm
    cuts = [starts[np.searchsorted(starts, round(k * len(dev) / 6))] if round(k * len(dev) / 6) <= starts[-1]
            else len(dev) for k in range(1, 6)]
    edges = [0, *cuts, len(dev)]
    blocks = [np.arange(edges[i], edges[i + 1]) for i in range(6)]
    return dev, test, blocks


def bootstrap(fn, n, B=1000, seed=0):
    r = np.random.default_rng(seed)
    vals = [fn(r.integers(0, n, n)) for _ in range(B)]
    return np.nanpercentile(vals, [2.5, 97.5]).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "messages.csv"))
    ap.add_argument("--tag", default="real")
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--split", choices=["per_class", "global"], default="per_class",
                    help="per_class: 20%% tin mới nhất CỦA TỪNG LỚP làm tập kiểm tra; global: 20%% mới nhất toàn bộ")
    a = ap.parse_args()
    tag = a.tag
    out_res, out_fig = ROOT / "results", ROOT.parent / "2_bao_cao_nop" / "report" / "figures"
    out_res.mkdir(exist_ok=True), out_fig.mkdir(parents=True, exist_ok=True)
    demo_note = " [DỮ LIỆU DEMO TỔNG HỢP]" if "demo" in tag else ""

    df = pd.read_csv(a.data)
    df = df[df.label.isin(LABELS)].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if df.date.isna().any():  # không biết thời điểm -> không xếp được vào chia tách theo thời gian
        print(f"Bỏ {int(df.date.isna().sum())} tin thiếu ngày (không chia được theo thời gian).")
        df = df.dropna(subset=["date"])
    df = df.sort_values(["date", "id"]).reset_index(drop=True)
    df["clean"] = df.text.map(normalize)
    dev, test, blocks = split_by_time(df, a.test_frac, a.split)
    y_dev = dev.label.map(LABELS.index).to_numpy()
    y_test = test.label.map(LABELS.index).to_numpy()
    n = len(df)
    print(f"Chia '{a.split}': {df.grp.nunique()} nội dung khác nhau / {n} bản ghi; "
          f"bản trùng nằm cùng phía: {not set(dev.grp) & set(test.grp)}")
    print(f"n={n}; dev={len(dev)} ({dev.date.min().date()}..{dev.date.max().date()}); "
          f"test={len(test)} ({test.date.min().date()}..{test.date.max().date()})")
    print("Phân bố nhãn dev:", np.bincount(y_dev, minlength=3), "test:", np.bincount(y_test, minlength=3))
    missing = [LABELS[k] for k in range(3) if (y_test == k).sum() < 10]
    if missing:
        print(f"CẢNH BÁO: tập test (tin mới nhất) có < 10 tin của lớp {missing} -> recall/chi phí của lớp này "
              "không đánh giá được. Cần bổ sung tin MỚI của lớp đó (nhóm tự thu thập) trước khi báo cáo kết quả.")

    # ---------------- 1. Kiểm định chéo gốc thời gian (5 phần gập) ----------------
    cv_rows = []
    for k in range(1, 6):
        tr = np.concatenate(blocks[:k]); va = blocks[k]
        vs, Xtr = vec_fit(dev.clean.iloc[tr])
        Xva = vec_tf(vs, dev.clean.iloc[va])
        for name, grid in GRIDS.items():
            for hp in grid:
                m = make_model(name, hp).fit(Xtr, y_dev[tr])
                Z = ensure_classes(m, scores(m, Xva))
                f1 = f1_score(y_dev[va], Z.argmax(1), average="macro", labels=[0, 1, 2], zero_division=0)
                cv_rows.append(dict(fold=k, model=name, hp=hp, val_macro_f1=f1))
        print(f"  xong phần gập {k}/5")
    cv = pd.DataFrame(cv_rows)
    agg = cv.groupby(["model", "hp"]).val_macro_f1.agg(["mean", "std"]).reset_index()
    best = agg.loc[agg.groupby("model")["mean"].idxmax()].set_index("model")
    print("\nSiêu tham số tốt nhất (F1 macro kiểm định, mean ± std qua 5 phần gập):")
    print(best.to_string())

    # ---------------- 2. Mô hình cuối, hiệu chuẩn, kiểm tra ----------------
    tr = np.concatenate(blocks[:5]); cal = blocks[5]
    vs, Xtr = vec_fit(dev.clean.iloc[tr])
    Xcal, Xte = vec_tf(vs, dev.clean.iloc[cal]), vec_tf(vs, test.clean)
    results, probs = {}, {}
    for name in GRIDS:
        hp = float(best.loc[name, "hp"])
        m = make_model(name, hp).fit(Xtr, y_dev[tr])
        Zc, Zt = ensure_classes(m, scores(m, Xcal)), ensure_classes(m, scores(m, Xte))
        ts = TemperatureScaling().fit(Zc, y_dev[cal])
        P_raw = np.exp(Zt - Zt.max(1, keepdims=True)); P_raw /= P_raw.sum(1, keepdims=True)
        P = ts.predict_proba(Zt)
        probs[name] = (P_raw, P, m)
        yhat = P.argmax(1)
        ycost = cost_sensitive_predict(P, COST)
        r_at1 = recall_at_fpr(P[:, SCAM], (y_test == SCAM).astype(int), 0.01)
        r_at5 = recall_at_fpr(P[:, SCAM], (y_test == SCAM).astype(int), 0.05)
        res = dict(
            hp=hp, T=ts.T_,
            macro_f1=f1_score(y_test, yhat, average="macro", labels=[0, 1, 2], zero_division=0),
            macro_f1_ci=bootstrap(lambda i: f1_score(y_test[i], yhat[i], average="macro", labels=[0, 1, 2],
                                                     zero_division=0), len(y_test)),
            macro_f1_costdecision=f1_score(y_test, ycost, average="macro", labels=[0, 1, 2], zero_division=0),
            exp_cost_argmax=expected_cost(y_test, yhat, COST),
            exp_cost_bayes=expected_cost(y_test, ycost, COST),
            exp_cost_bayes_ci=bootstrap(lambda i: expected_cost(y_test[i], ycost[i], COST), len(y_test)),
            scam_recall_at_fpr1=r_at1[0], scam_recall_at_fpr5=r_at5[0],
            scam_recall_at_fpr1_ci=bootstrap(lambda i: recall_at_fpr(P[i, SCAM], (y_test[i] == SCAM).astype(int),
                                                                     0.01)[0], len(y_test)),
            ece_raw=multiclass_ece(P_raw, y_test), ece_cal=multiclass_ece(P, y_test),
            ece_cal_ci=bootstrap(lambda i: multiclass_ece(P[i], y_test[i]), len(y_test)),
            ece_scam_binary=ece(P[:, SCAM], (y_test == SCAM).astype(float), 10)[0],
            nll_raw=nll(P_raw, y_test), nll_cal=nll(P, y_test),
            brier_cal=multiclass_brier(P, y_test),
            val_macro_f1_mean=float(best.loc[name, "mean"]), val_macro_f1_std=float(best.loc[name, "std"]),
        )
        # Trung bình ± độ lệch chuẩn trên tập kiểm tra qua 5 mô hình của 5 phần gập
        # (phần gập k: huấn luyện B0..B(k-1), hiệu chuẩn trên Bk, cùng siêu tham số đã chọn)
        fold_f1, fold_rec, fold_ece = [], [], []
        for k in range(1, 6):
            trk, calk = np.concatenate(blocks[:k]), blocks[k]
            vsk, Xk = vec_fit(dev.clean.iloc[trk])
            mk = make_model(name, hp).fit(Xk, y_dev[trk])
            Zck = ensure_classes(mk, scores(mk, vec_tf(vsk, dev.clean.iloc[calk])))
            Ztk = ensure_classes(mk, scores(mk, vec_tf(vsk, test.clean)))
            Pk = TemperatureScaling().fit(Zck, y_dev[calk]).predict_proba(Ztk)
            fold_f1.append(f1_score(y_test, Pk.argmax(1), average="macro", labels=[0, 1, 2], zero_division=0))
            fold_rec.append(recall_at_fpr(Pk[:, SCAM], (y_test == SCAM).astype(int), 0.01)[0])
            fold_ece.append(multiclass_ece(Pk, y_test))
        res.update(test_f1_folds_mean=float(np.mean(fold_f1)), test_f1_folds_std=float(np.std(fold_f1, ddof=1)),
                   test_rec1_folds_mean=float(np.mean(fold_rec)), test_rec1_folds_std=float(np.std(fold_rec, ddof=1)),
                   test_ece_folds_mean=float(np.mean(fold_ece)), test_ece_folds_std=float(np.std(fold_ece, ddof=1)))
        results[name] = res
    tab = pd.DataFrame(results).T
    print("\nKẾT QUẢ TẬP KIỂM TRA (tin mới nhất)" + demo_note)
    print(tab[["hp", "T", "val_macro_f1_mean", "val_macro_f1_std", "macro_f1", "test_f1_folds_mean",
               "test_f1_folds_std", "exp_cost_argmax",
               "exp_cost_bayes", "scam_recall_at_fpr1", "ece_raw", "ece_cal", "nll_cal"]].to_string())

    # ---------------- 3. Điều chỉnh khi tỷ lệ lừa đảo thay đổi (B.6) ----------------
    P_lr = probs["LR-softmax (Phần A)"][1]
    pi_tr = np.bincount(y_dev[np.concatenate([tr, cal])], minlength=3) / (len(tr) + len(cal))
    c_fp, c_fn = COST[SCAM, 0], COST[0, SCAM]
    shift_rows = []
    scam_idx, rest_idx = np.where(y_test == SCAM)[0], np.where(y_test != SCAM)[0]
    for pi_new in [0.02, 0.05, 0.10, 0.30]:
        for seed in range(5):
            r = np.random.default_rng(seed)
            n_rest = len(rest_idx)
            n_scam = int(round(pi_new / (1 - pi_new) * n_rest))
            if n_scam > len(scam_idx):
                n_scam = len(scam_idx); n_rest = int(round(n_scam * (1 - pi_new) / pi_new))
            idx = np.r_[r.choice(scam_idx, n_scam, replace=False), r.choice(rest_idx, n_rest, replace=False)]
            Pi, yi = P_lr[idx], (y_test[idx] == SCAM).astype(float)
            rest_share = pi_tr[[0, 1]] / pi_tr[[0, 1]].sum()
            pi_target = np.r_[(1 - pi_new) * rest_share, pi_new]   # giả định giữ tỷ lệ hop_le:quang_cao
            P_known = prior_shift_multiclass(Pi, pi_tr, pi_target)
            pi_em, P_em = em_prior_estimate(Pi, pi_tr)
            for meth, Q in [("không điều chỉnh", Pi), ("điều chỉnh π' đã biết", P_known), ("điều chỉnh π' ước lượng EM", P_em)]:
                q = np.clip(Q[:, SCAM], 1e-12, 1 - 1e-12)
                dec = q >= c_fp / (c_fp + c_fn)
                cost = np.mean(np.where(dec & (yi == 0), c_fp, 0) + np.where(~dec & (yi == 1), c_fn, 0))
                shift_rows.append(dict(pi_new=pi_new, seed=seed, method=meth,
                                       nll=-np.mean(yi * np.log(q) + (1 - yi) * np.log(1 - q)),
                                       ece=ece(q, yi, 10)[0], cost=cost,
                                       pi_em=pi_em[SCAM] if meth.endswith("EM") else np.nan))
    shift = pd.DataFrame(shift_rows)
    shift_s = shift.groupby(["pi_new", "method"]).agg(nll_mean=("nll", "mean"), nll_std=("nll", "std"),
                                                      ece_mean=("ece", "mean"), ece_std=("ece", "std"),
                                                      cost_mean=("cost", "mean"), cost_std=("cost", "std"),
                                                      pi_em=("pi_em", "mean")).reset_index()
    print(f"\nĐIỀU CHỈNH TỶ LỆ LỚP (π_train(lừa đảo)={pi_tr[SCAM]:.3f}, 5 lần lấy mẫu con)" + demo_note)
    print(shift_s.to_string(index=False))

    # ---------------- 3b. Độ nhạy theo ma trận chi phí ----------------
    sens_rows = []
    for c_miss in [10.0, 20.0, 50.0]:
        Cs = COST.copy()
        Cs[0, SCAM], Cs[1, SCAM] = c_miss, c_miss / 2
        dec = cost_sensitive_predict(P_lr, Cs)
        am = P_lr.argmax(1)
        is_scam, is_legit = y_test == SCAM, y_test == 0
        sens_rows.append(dict(
            c_miss=c_miss,
            exp_cost_argmax=expected_cost(y_test, am, Cs), exp_cost_bayes=expected_cost(y_test, dec, Cs),
            scam_recall=float(np.mean(dec[is_scam] == SCAM)) if is_scam.any() else float("nan"),
            legit_flagged_as_scam=float(np.mean(dec[is_legit] == SCAM)) if is_legit.any() else float("nan"),
            macro_f1=f1_score(y_test, dec, average="macro", labels=[0, 1, 2], zero_division=0)))
    sens = pd.DataFrame(sens_rows)
    print("\nĐỘ NHẠY THEO CHI PHÍ BỎ LỌT LỪA ĐẢO (LR-softmax)" + demo_note)
    print(sens.to_string(index=False))

    # ---------------- 4. Đặc trưng có trọng số lớn & lỗi điển hình ----------------
    m_lr = probs["LR-softmax (Phần A)"][2]
    W = m_lr.coef_[1:]
    W = W - W.mean(1, keepdims=True)          # tương phản đồng nhất hóa (softmax không định danh)
    names = feat_names(vs)
    top = {LABELS[k]: [(names[i], float(W[i, k])) for i in np.argsort(-W[:, k])[:15]] for k in range(3)}
    yhat_lr = cost_sensitive_predict(P_lr, COST)
    err = test.assign(true=[LABELS[i] for i in y_test], pred=[LABELS[i] for i in yhat_lr],
                      p_hop_le=P_lr[:, 0], p_quang_cao=P_lr[:, 1], p_lua_dao=P_lr[:, 2])
    err = err[err.true != err.pred].sort_values("p_lua_dao", ascending=False)
    err[["id", "date", "text", "true", "pred", "p_hop_le", "p_quang_cao", "p_lua_dao"]].to_csv(
        out_res / f"partD_errors_{tag}.csv", index=False, encoding="utf-8-sig")

    # ---------------- 5. Hình ----------------
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for name, (Praw, Pc, _) in probs.items():
        if name.startswith("LR"):
            reliability_diagram(ax[0], Praw.max(1), (Praw.argmax(1) == y_test).astype(float), 10, label="trước hiệu chuẩn")
            reliability_diagram(ax[0], Pc.max(1), (Pc.argmax(1) == y_test).astype(float), 10, label="sau temperature scaling")
    ax[0].set_title("LR-softmax: độ tin cậy (top-label)" + demo_note, fontsize=9); ax[0].legend(fontsize=8)
    for name, (_, Pc, _) in probs.items():
        reliability_diagram(ax[1], Pc[:, SCAM], (y_test == SCAM).astype(float), 10, label=name)
    ax[1].set_title("P(lừa đảo) đã hiệu chuẩn", fontsize=9); ax[1].legend(fontsize=7)
    cm = confusion_matrix(y_test, yhat_lr, labels=[0, 1, 2])
    ax[2].imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3):
            ax[2].text(j, i, cm[i, j], ha="center", va="center")
    ax[2].set_xticks(range(3), LABELS); ax[2].set_yticks(range(3), LABELS)
    ax[2].set_xlabel("dự đoán (quyết định Bayes theo chi phí)"); ax[2].set_ylabel("thật")
    ax[2].set_title("Ma trận nhầm lẫn LR-softmax", fontsize=9)
    fig.tight_layout(); fig.savefig(out_fig / f"D_eval_{tag}.pdf"); plt.close(fig)

    summary = dict(tag=tag, data=str(a.data), n=n, n_unique=int(df.grp.nunique()), split=a.split,
                   n_dev=len(dev), n_test=len(test), label_counts_all=df.label.value_counts()[LABELS].tolist(),
                   test_period_by_class={lab: [str(test[test.label == lab].date.min().date()),
                                               str(test[test.label == lab].date.max().date())] for lab in LABELS},
                   test_period=[str(test.date.min().date()), str(test.date.max().date())],
                   label_counts_test=np.bincount(y_test, minlength=3).tolist(),
                   cost_matrix=COST.tolist(), cv=agg.to_dict("records"), best=best.reset_index().to_dict("records"),
                   test=results, prior_shift=shift_s.to_dict("records"), top_features=top,
                   cost_sensitivity=sens.to_dict("records"),
                   pi_train=pi_tr.tolist())
    with open(out_res / f"partD_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=float)
    print(f"\n-> results/partD_{tag}.json, results/partD_errors_{tag}.csv, {out_fig / f'D_eval_{tag}.pdf'}")


if __name__ == "__main__":
    main()
