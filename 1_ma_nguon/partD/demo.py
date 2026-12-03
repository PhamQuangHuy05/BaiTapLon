"""Demo Phần D: phân loại một tin nhắn bằng mô hình cuối (LR-softmax tự cài đặt ở Phần A).

Mô hình được huấn luyện ĐÚNG như train_eval.py: dữ liệu cũ hơn tập kiểm tra, khối B0..B4 để
huấn luyện, khối B5 để học nhiệt độ T (temperature scaling), λ lấy từ results/partD_real.json.
Lần chạy đầu huấn luyện và lưu tạm vào results/demo_model.pkl (không đưa lên git).

Mỗi tin đi qua đúng đường ống của dự án:
    che thông tin cá nhân (anonymize) -> chuẩn hóa (text_norm) -> TF-IDF -> logit -> /T -> softmax
    -> chi phí kỳ vọng R(a) = Σ_y C[a, y]·P(y | x) -> quyết định Bayes = argmin_a R(a)

Dùng:
    python partD/demo.py                       # gõ tin nhắn, Enter để phân loại, dòng trống để thoát
    python partD/demo.py --text "Tin nhắn..."   # phân loại một tin
    python partD/demo.py --test 6               # lấy ngẫu nhiên 6 tin trong TẬP KIỂM TRA, so với nhãn thật
    python partD/demo.py --text "..." --pi 0.02 # điều chỉnh khi tỷ lệ lừa đảo lúc triển khai là 2% (B.6)
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_eval as te  # noqa: E402  (dùng lại đúng hàm chia dữ liệu, vector hóa, ma trận chi phí)
from anonymize import anonymize  # noqa: E402
from text_norm import normalize  # noqa: E402

from logreg import SoftmaxRegression, TemperatureScaling, prior_shift_multiclass  # noqa: E402

ROOT = te.ROOT
CACHE = ROOT / "results" / "demo_model.pkl"
TEN = {"hop_le": "hợp lệ", "quang_cao": "quảng cáo", "lua_dao": "LỪA ĐẢO"}
HANH_DONG = {"hop_le": "đưa vào hộp thư chính", "quang_cao": "chuyển vào mục quảng cáo/rác",
             "lua_dao": "CẢNH BÁO lừa đảo"}


def train(data: Path):
    """Huấn luyện lại mô hình cuối giống hệt bước 2 của train_eval.py."""
    t0 = time.time()
    df = pd.read_csv(data)
    df = df[df.label.isin(te.LABELS)].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values(["date", "id"]).reset_index(drop=True)
    df["clean"] = df.text.map(normalize)
    dev, test, blocks = te.split_by_time(df, 0.2, "per_class")
    y_dev = dev.label.map(te.LABELS.index).to_numpy()
    lam = 0.1
    res = ROOT / "results" / "partD_real.json"
    if res.exists():
        best = json.loads(res.read_text(encoding="utf-8"))["best"]
        lam = float(next(b["hp"] for b in best if b["model"].startswith("LR")))
    tr, cal = np.concatenate(blocks[:5]), blocks[5]
    vs, Xtr = te.vec_fit(dev.clean.iloc[tr])
    m = SoftmaxRegression(lam=lam, solver="gd", tol=1e-5, max_iter=3000).fit(Xtr, y_dev[tr])
    Zc = te.ensure_classes(m, te.scores(m, te.vec_tf(vs, dev.clean.iloc[cal])))
    ts = TemperatureScaling().fit(Zc, y_dev[cal])
    pi_tr = np.bincount(y_dev[np.concatenate([tr, cal])], minlength=3) / (len(tr) + len(cal))
    model = dict(vs=vs, W=m.coef_, T=float(ts.T_), lam=lam, pi_tr=pi_tr, names=te.feat_names(vs),
                 test=test[["id", "date", "text", "label"]].reset_index(drop=True),
                 n_train=len(tr), data_mtime=data.stat().st_mtime)
    print(f"Đã huấn luyện LR-softmax (λ={lam}, {len(tr)} tin huấn luyện, T={ts.T_:.2f}) "
          f"trong {time.time() - t0:.0f} giây.")
    return model


def load(data: Path, retrain: bool):
    if CACHE.exists() and not retrain:
        model = pickle.loads(CACHE.read_bytes())
        if model.get("data_mtime") == data.stat().st_mtime:
            return model
        print("Dữ liệu đã thay đổi từ lần huấn luyện trước -> huấn luyện lại.")
    print("Đang huấn luyện mô hình cuối (chỉ lần chạy đầu, vài giây)...")
    model = train(data)
    CACHE.write_bytes(pickle.dumps(model))
    return model


def bar(p, width=30):
    k = int(round(p * width))
    return "█" * k + "·" * (width - k)


def classify(model, text: str, pi_new: float | None = None, true_label: str | None = None, top: int = 5):
    text = str(text).replace("﻿", "").strip()   # BOM vô hình khi dán/chuyển tiếp từ PowerShell
    anon, _ = anonymize(text)
    clean = normalize(anon)
    x = te.vec_tf(model["vs"], [clean])
    W = model["W"]                                   # (1 + số đặc trưng) x 3, hàng 0 là hệ số chặn
    z = np.asarray(x @ W[1:] + W[0]).ravel()         # logit
    zt = z / model["T"]                              # temperature scaling
    P = np.exp(zt - zt.max()); P /= P.sum()
    if pi_new is not None:                           # điều chỉnh tỷ lệ lớp (Mệnh đề B.6)
        pi_tr = model["pi_tr"]
        rest = pi_tr[:2] / pi_tr[:2].sum()
        P = prior_shift_multiclass(P[None], pi_tr, np.r_[(1 - pi_new) * rest, pi_new])[0]
    R = te.COST @ P                                  # R(a) = Σ_y C[a, y] P(y|x)
    a_bayes, a_max = int(R.argmin()), int(P.argmax())

    print("─" * 78)
    print("Tin gốc    :", text if len(text) <= 160 else text[:157] + "...")
    if anon != " ".join(str(text).split()):
        print("Sau khi che:", anon)
    print("Xác suất đã hiệu chuẩn" + (f" (điều chỉnh cho π' = {pi_new:.0%} lừa đảo)" if pi_new else "") + ":")
    for k, lab in enumerate(te.LABELS):
        print(f"   {TEN[lab]:<10} {bar(P[k])} {P[k]:6.1%}   chi phí kỳ vọng nếu chọn: {R[k]:6.2f}")
    lab = te.LABELS[a_bayes]
    print(f"=> Quyết định Bayes (chi phí nhỏ nhất): {TEN[lab]} -> {HANH_DONG[lab]}")
    if a_max != a_bayes:
        print(f"   (argmax xác suất sẽ chọn {TEN[te.LABELS[a_max]]}; ma trận chi phí đổi quyết định "
              f"vì bỏ lọt lừa đảo đắt gấp 4 lần cảnh báo nhầm)")
    if true_label is not None:
        ok = "ĐÚNG" if true_label == lab else "SAI"
        print(f"   Nhãn thật: {TEN[true_label]}  ->  {ok}")
    # đặc trưng đẩy mạnh nhất về lớp được chọn: x_j · (w_jk − trung bình_l w_jl)
    contrast = W[1:] - W[1:].mean(1, keepdims=True)
    xj = x.tocsr()
    contrib = xj.data * contrast[xj.indices, a_bayes]
    order = np.argsort(-contrib)[:top]
    feats = [f"{model['names'][xj.indices[i]]} (+{contrib[i]:.2f})" for i in order if contrib[i] > 0]
    if feats:
        print(f"   Dấu hiệu chính cho '{TEN[lab]}':", ", ".join(feats))
    return lab


def main():
    for s in (sys.stdout, sys.stdin):
        try:
            s.reconfigure(encoding="utf-8")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data" / "messages.csv"))
    ap.add_argument("--text", help="tin nhắn cần phân loại")
    ap.add_argument("--test", type=int, metavar="N", help="lấy ngẫu nhiên N tin trong tập kiểm tra")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--pi", type=float, help="tỷ lệ lừa đảo lúc triển khai, vd. 0.02 (Mệnh đề B.6)")
    ap.add_argument("--retrain", action="store_true", help="bỏ mô hình đã lưu, huấn luyện lại")
    a = ap.parse_args()

    model = load(Path(a.data), a.retrain)
    print(f"Mô hình: LR-softmax tự cài đặt (Phần A), λ={model['lam']}, T={model['T']:.2f}; "
          f"tỷ lệ lừa đảo khi huấn luyện π={model['pi_tr'][2]:.3f}")
    print("Ma trận chi phí C[dự đoán, thật]: bỏ lọt lừa đảo = 20, cảnh báo nhầm tin hợp lệ = 5.")

    if a.text:
        classify(model, a.text, a.pi)
    elif a.test:
        t = model["test"].sample(a.test, random_state=a.seed)
        ok = sum(classify(model, r.text, a.pi, r.label) == r.label for r in t.itertuples())
        print("─" * 78)
        print(f"Đúng {ok}/{len(t)} tin lấy từ tập kiểm tra (mô hình chưa từng thấy các tin này).")
    else:
        print("Gõ (hoặc dán) một tin nhắn rồi nhấn Enter. Dòng trống để thoát.")
        while True:
            try:
                s = input("\nTin nhắn> ").strip()
            except EOFError:
                break
            if not s:
                break
            classify(model, s, a.pi)


if __name__ == "__main__":
    main()
