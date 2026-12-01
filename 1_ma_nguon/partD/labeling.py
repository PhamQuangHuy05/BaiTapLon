"""Công cụ gán nhãn kép, Cohen's kappa và phân xử (D.2).

Quy trình:
  1) python partD/labeling.py sample  data/raw_anon.csv --frac 0.2
       -> data/labeling/double_A.csv, double_B.csv (cùng >=20% tin, phân tầng theo
          nguồn), mỗi người gán ĐỘC LẬP vào cột ``label``.
  2) python partD/labeling.py kappa   data/labeling/double_A.csv data/labeling/double_B.csv
       -> in kappa, ma trận đồng thuận, khoảng tin cậy bootstrap; xuất danh sách bất đồng
          data/labeling/disagreements.csv để người thứ ba PHÂN XỬ (cột ``final``).
  3) python partD/labeling.py merge   data/raw_anon.csv data/labeling/single.csv
                                       data/labeling/disagreements.csv -> data/messages.csv
Nhãn hợp lệ: hop_le, quang_cao, lua_dao.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ["hop_le", "quang_cao", "lua_dao"]


def cohen_kappa(a, b, labels=LABELS):
    """kappa = (p_o - p_e) / (1 - p_e)."""
    idx = {l: i for i, l in enumerate(labels)}
    K = len(labels)
    M = np.zeros((K, K))
    for x, y in zip(a, b):
        M[idx[x], idx[y]] += 1
    n = M.sum()
    po = np.trace(M) / n
    pe = float((M.sum(1) / n) @ (M.sum(0) / n))
    return (po - pe) / (1 - pe), po, pe, M


def kappa_ci(a, b, B=2000, seed=0):
    r = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    ks = []
    for _ in range(B):
        i = r.integers(0, len(a), len(a))
        ks.append(cohen_kappa(a[i], b[i])[0])
    return np.percentile(ks, [2.5, 97.5])


def cmd_sample(a):
    df = pd.read_csv(a.inp)
    strat = "source" if "source" in df.columns else None
    if strat:
        samp = df.groupby(strat, group_keys=False).apply(lambda g: g.sample(frac=a.frac, random_state=a.seed))
    else:
        samp = df.sample(frac=a.frac, random_state=a.seed)
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    cols = ["id", "text"]
    for who in ["A", "B"]:
        s = samp[cols].sample(frac=1, random_state=a.seed + ord(who)).assign(label="")
        s.to_csv(out / f"double_{who}.csv", index=False, encoding="utf-8-sig")
    df[~df.id.isin(samp.id)][cols].assign(label="").to_csv(out / "single.csv", index=False, encoding="utf-8-sig")
    print(f"{len(samp)} tin gán nhãn kép ({len(samp)/len(df):.1%}); {len(df)-len(samp)} tin gán nhãn đơn -> {out}")


def cmd_kappa(a):
    A = pd.read_csv(a.a).set_index("id")
    B = pd.read_csv(a.b).set_index("id")
    j = A[["text", "label"]].join(B[["label"]], lsuffix="_A", rsuffix="_B", how="inner").dropna()
    bad = set(j.label_A) | set(j.label_B)
    assert bad <= set(LABELS), f"Nhãn không hợp lệ: {bad - set(LABELS)}"
    k, po, pe, M = cohen_kappa(j.label_A, j.label_B)
    lo, hi = kappa_ci(j.label_A.to_numpy(), j.label_B.to_numpy())
    print(f"n = {len(j)}; đồng thuận quan sát p_o = {po:.3f}; kỳ vọng p_e = {pe:.3f}")
    print(f"Cohen's kappa = {k:.3f}  (KTC 95% bootstrap: [{lo:.3f}, {hi:.3f}])")
    print(pd.DataFrame(M.astype(int), index=[f"A:{l}" for l in LABELS], columns=[f"B:{l}" for l in LABELS]))
    import json
    res_dir = Path(__file__).resolve().parents[1] / "results"
    res_dir.mkdir(exist_ok=True)
    with open(res_dir / "kappa.json", "w", encoding="utf-8") as f:
        json.dump(dict(n=int(len(j)), p_o=po, p_e=pe, kappa=k, ci=[float(lo), float(hi)],
                       n_disagree=int((j.label_A != j.label_B).sum()), labels=LABELS,
                       matrix=M.astype(int).tolist()), f, ensure_ascii=False, indent=2)
    dis = j[j.label_A != j.label_B].assign(final="")
    out = Path(a.a).parent / "disagreements.csv"
    dis.reset_index().to_csv(out, index=False, encoding="utf-8-sig")
    print(f"{len(dis)} tin bất đồng -> {out} (người thứ ba điền cột 'final')")


def cmd_merge(a):
    raw = pd.read_csv(a.raw).set_index("id")
    single = pd.read_csv(a.single).set_index("id")[["label"]]
    dA = pd.read_csv(Path(a.single).parent / "double_A.csv").set_index("id")[["label"]]
    dis = pd.read_csv(a.dis).set_index("id")
    lab = pd.concat([single, dA])
    lab.loc[dis.index, "label"] = dis["final"]
    out = raw.drop(columns=[c for c in ["label"] if c in raw]).join(lab, how="inner")
    out["double_labeled"] = out.index.isin(dA.index)
    assert out.label.isin(LABELS).all(), "Còn tin chưa có nhãn hợp lệ"
    out.reset_index().to_csv(a.out, index=False, encoding="utf-8")
    print(out.label.value_counts(), f"\n-> {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample"); s.add_argument("inp"); s.add_argument("--frac", type=float, default=0.2)
    s.add_argument("--outdir", default="data/labeling"); s.add_argument("--seed", type=int, default=2026)
    k = sub.add_parser("kappa"); k.add_argument("a"); k.add_argument("b")
    m = sub.add_parser("merge"); m.add_argument("raw"); m.add_argument("single"); m.add_argument("dis")
    m.add_argument("--out", default="data/messages.csv")
    args = ap.parse_args()
    {"sample": cmd_sample, "kappa": cmd_kappa, "merge": cmd_merge}[args.cmd](args)
