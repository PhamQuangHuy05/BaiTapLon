r"""Sinh các bảng LaTeX của Chương D từ kết quả đã chạy, để không phải chép số tay.

Đầu vào : results/partD_<tag>.json (train_eval.py), results/kappa.json (labeling.py kappa),
          tệp dữ liệu đã gộp nhãn (mặc định data/messages.csv).
Đầu ra  : report/generated/D_*.tex — chương 4_phanD.tex tự \input nếu tệp tồn tại,
          nếu không thì giữ bảng có ô "CẦN ĐIỀN".
Chạy    : python partD/make_tex_tables.py --tag real
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["LR-softmax (Phần A)", "Naive Bayes đa thức", "SVM tuyến tính"]
LABELS = ["hop_le", "quang_cao", "lua_dao"]


def f(x, d=3):
    """Số kiểu Việt Nam trong chế độ toán: 0{,}912."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    s = f"{x:.{d}f}".replace(".", "{,}")
    return f"${s}$"


def ci(v, lo_hi, d=3):
    return f"{f(v, d)} [{f(lo_hi[0], d)}; {f(lo_hi[1], d)}]"


def tex_escape(s: str) -> str:
    rep = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
           "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
           "<": r"\textless{}", ">": r"\textgreater{}", "π": r"$\pi$"}  # pdfLaTeX không có glyph π
    return "".join(rep.get(c, c) for c in s)


def table(body, cols, caption, label):
    return ("\\begin{table}[H]\\centering\\footnotesize\n\\begin{tabular}{" + cols + "}\\toprule\n" + body +
            "\\bottomrule\n\\end{tabular}\n\\caption{" + caption + "}\\label{" + label + "}\n\\end{table}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="real")
    ap.add_argument("--data", default=str(ROOT / "data" / "messages.csv"))
    ap.add_argument("--outdir", default=str(ROOT.parent / "2_bao_cao_nop" / "report" / "generated"))
    ap.add_argument("--docs", default=str(ROOT.parent / "2_bao_cao_nop" / "docs"))
    a = ap.parse_args()
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    R = json.load(open(ROOT / "results" / f"partD_{a.tag}.json", encoding="utf-8"))
    written = []

    # --- Bảng thống kê dữ liệu & kappa ---
    kpath = ROOT / "results" / "kappa.json"
    if Path(a.data).exists():
        df = pd.read_csv(a.data)
        cnt = df.label.value_counts()
        n = len(df)
        rows = [f"Tổng số bản ghi (hợp lệ / quảng cáo / lừa đảo) & ${n}$ (${cnt.get('hop_le', 0)}$ / "
                f"${cnt.get('quang_cao', 0)}$ / ${cnt.get('lua_dao', 0)}$)\\\\\n"]
        n_dup = int(df["label_from_duplicate"].sum()) if "label_from_duplicate" in df else 0
        if n_dup:
            rows.append(f"Bản trùng nguyên văn (nhãn theo tin gốc) & ${n_dup}$; tin khác nhau: ${n - n_dup}$\\\\\n")
        if "source" in df:
            src = ", ".join(f"{tex_escape(k)}: ${v}$" for k, v in df.source.value_counts().items())
            rows.append(f"Theo nguồn & {src}\\\\\n")
        if "date" in df:
            rows.append(f"Khoảng thời gian & {tex_escape(str(df.date.min()))} -- {tex_escape(str(df.date.max()))}\\\\\n")
        if kpath.exists():
            K = json.load(open(kpath, encoding="utf-8"))
            n_dbl_rec = int(df["double_labeled"].sum()) if "double_labeled" in df else K["n"]
            n_dbl_u = int((df["double_labeled"] & ~df["label_from_duplicate"]).sum()) \
                if {"double_labeled", "label_from_duplicate"} <= set(df.columns) else K["n"]
            pct_u = f"{100 * n_dbl_u / (n - n_dup):.1f}".replace(".", "{,}")
            pct_r = f"{100 * n_dbl_rec / n:.1f}".replace(".", "{,}")
            rows += [f"Gán nhãn kép (mọi đợt) & ${n_dbl_u}$ tin (${pct_u}\\%$ số tin khác nhau); ${n_dbl_rec}$ bản ghi (${pct_r}\\%$)\\\\\n",
                     f"Đợt 1: $p_o$, $p_e$ & ${K['n']}$ tin; {f(K['p_o'])}, {f(K['p_e'])}\\\\\n",
                     f"Đợt 1: Cohen's $\\kappa$ (KTC 95\\%) & {ci(K['kappa'], K['ci'])}\\\\\n",
                     f"Số tin phải phân xử & ${K['n_disagree']}$\\\\\n"]
        (out / "D_kappa.tex").write_text(table("Đại lượng & Giá trị\\\\\\midrule\n" + "".join(rows), "p{5.4cm}p{7.6cm}",
                                               "Thống kê bộ dữ liệu và mức đồng thuận gán nhãn.", "tab:D-kappa"),
                                         encoding="utf-8")
        written.append("D_kappa.tex")

    # --- Bảng so sánh mô hình ---
    T = R["test"]
    hpname = {"LR-softmax (Phần A)": "\\lambda", "Naive Bayes đa thức": "\\alpha", "SVM tuyến tính": "C"}
    def row(name, fn):
        return name + " & " + " & ".join(fn(T[m], m) for m in MODELS) + "\\\\\n"
    body = ("& LR-softmax (Phần A) & Naive Bayes & SVM tuyến tính\\\\\\midrule\n" +
            row("Siêu tham số chọn", lambda t, m: f"${hpname[m]}=" + f"{t['hp']:g}".replace(".", "{,}") + "$") +
            row("F1 macro kiểm định (5 phần gập)", lambda t, m: f"{f(t['val_macro_f1_mean'])} $\\pm$ {f(t['val_macro_f1_std'])}") +
            row("F1 macro kiểm tra [KTC 95\\%]", lambda t, m: ci(t["macro_f1"], t["macro_f1_ci"])) +
            row("F1 macro kiểm tra, 5 mô hình gập", lambda t, m: f"{f(t['test_f1_folds_mean'])} $\\pm$ {f(t['test_f1_folds_std'])}") +
            row("Recall @ FPR 1\\%, 5 mô hình gập", lambda t, m: f"{f(t['test_rec1_folds_mean'])} $\\pm$ {f(t['test_rec1_folds_std'])}") +
            row("Recall lừa đảo @ FPR 1\\% [KTC]", lambda t, m: ci(t["scam_recall_at_fpr1"], t["scam_recall_at_fpr1_ci"])) +
            row("Recall lừa đảo @ FPR 5\\%", lambda t, m: f(t["scam_recall_at_fpr5"])) +
            row("ECE trước / sau hiệu chuẩn", lambda t, m: f"{f(t['ece_raw'])} / {f(t['ece_cal'])}") +
            row("Nhiệt độ $T$", lambda t, m: f(t["T"], 2)) +
            row("Log-loss sau hiệu chuẩn", lambda t, m: f(t["nll_cal"])) +
            row("Chi phí kỳ vọng: argmax / Bayes", lambda t, m: f"{f(t['exp_cost_argmax'])} / {f(t['exp_cost_bayes'])}"))
    (out / "D_main.tex").write_text(table(body, "p{4.6cm}ccc", "So sánh ba mô hình trên tập kiểm tra (tin mới nhất).",
                                          "tab:D-main"), encoding="utf-8")
    written.append("D_main.tex")

    # --- Bảng điều chỉnh tỷ lệ lớp ---
    S = pd.DataFrame(R["prior_shift"])
    lines = []
    for pi, g in S.groupby("pi_new"):
        for i, (_, r) in enumerate(g.iterrows()):
            lab = f"{f(pi * 100, 0)}\\%" if i == 0 else ""
            em = f" ($\\hat\\pi'=$ {f(r['pi_em'])})" if isinstance(r["pi_em"], float) and not math.isnan(r["pi_em"]) else ""
            lines.append(f"{lab} & {tex_escape(r['method'])}{em} & {f(r['nll_mean'])} $\\pm$ {f(r['nll_std'])} & "
                         f"{f(r['ece_mean'])} $\\pm$ {f(r['ece_std'])} & {f(r['cost_mean'])} $\\pm$ {f(r['cost_std'])}\\\\\n")
        lines.append("\\midrule\n")
    lines = lines[:-1]
    (out / "D_shift.tex").write_text(table("$\\pi'$ & Cách dùng xác suất & Log-loss & ECE & Chi phí kỳ vọng\\\\\\midrule\n" +
                                           "".join(lines), "cp{5.2cm}ccc",
                                           "Hiệu quả của điều chỉnh tỷ lệ lớp (trung bình $\\pm$ độ lệch chuẩn qua 5 lần lấy mẫu con).",
                                           "tab:D-shift"), encoding="utf-8")
    written.append("D_shift.tex")

    # --- Bảng độ nhạy chi phí ---
    if "cost_sensitivity" in R:
        rows = "".join(f"${r['c_miss']:g}$ & {f(r['exp_cost_argmax'])} & {f(r['exp_cost_bayes'])} & {f(r['scam_recall'])} & "
                       f"{f(r['legit_flagged_as_scam'])} & {f(r['macro_f1'])}\\\\\n" for r in R["cost_sensitivity"])
        (out / "D_cost.tex").write_text(table(
            "$C_{\\text{hop\\_le},\\text{lua\\_dao}}$ & \\makecell{Chi phí\\\\argmax} & \\makecell{Chi phí\\\\Bayes} & \\makecell{Recall\\\\lừa đảo} & \\makecell{Tin hợp lệ bị\\\\báo lừa đảo} & F1 macro\\\\\\midrule\n" + rows,
            "cccccc", "Độ nhạy của quyết định Bayes theo chi phí bỏ lọt tin lừa đảo (LR-softmax; $C_{\\text{quang\\_cao},\\text{lua\\_dao}}$ bằng một nửa).",
            "tab:D-cost"), encoding="utf-8")
        written.append("D_cost.tex")

    # --- Bảng đặc trưng ---
    top = R["top_features"]
    k = min(len(v) for v in top.values())
    rows = "".join(" & ".join(f"\\texttt{{{tex_escape(top[l][i][0])}}} ({f(top[l][i][1], 2)})" for l in LABELS) + "\\\\\n"
                   for i in range(min(k, 12)))
    (out / "D_features.tex").write_text(table("\\texttt{hop\\_le} & \\texttt{quang\\_cao} & \\texttt{lua\\_dao}\\\\\\midrule\n" + rows,
                                              "lll", "Đặc trưng có trọng số tương phản lớn nhất của LR-softmax (\\texttt{w:} n-gram từ, \\texttt{c:} n-gram ký tự).",
                                              "tab:D-feat"), encoding="utf-8")
    written.append("D_features.tex")
    # --- Giá trị đơn lẻ cho phụ lục (datasheet, model card) và tài liệu markdown ---
    P = {}  # giá trị dạng chữ thường (dùng cho markdown và LaTeX)
    lr = T["LR-softmax (Phần A)"]
    vn = lambda x, d=3: f"{x:.{d}f}".replace(".", ",")
    P.update(Lambda=f"{lr['hp']:g}".replace(".", ","), Temp=vn(lr["T"], 2),
             Fone=f"{vn(lr['macro_f1'])} [{vn(lr['macro_f1_ci'][0])}; {vn(lr['macro_f1_ci'][1])}]",
             Recall=f"{vn(lr['scam_recall_at_fpr1'])} [{vn(lr['scam_recall_at_fpr1_ci'][0])}; {vn(lr['scam_recall_at_fpr1_ci'][1])}]",
             ECE=f"{vn(lr['ece_raw'])} trước, {vn(lr['ece_cal'])} sau hiệu chuẩn",
             TestPeriod=f"{R['test_period'][0]} – {R['test_period'][1]}",
             ExpCost=f"{vn(lr['exp_cost_argmax'])} (argmax) / {vn(lr['exp_cost_bayes'])} (quyết định Bayes)")
    if Path(a.data).exists():
        P.update(Ntotal=str(n), Nhople=str(cnt.get("hop_le", 0)), Nquangcao=str(cnt.get("quang_cao", 0)),
                 Nluadao=str(cnt.get("lua_dao", 0)))
        if "source" in df:
            P["Sources"] = ", ".join(f"{k}: {v}" for k, v in df.source.value_counts().items())
        if "date" in df:
            P["Period"] = f"{df.date.min()} – {df.date.max()}"
        if kpath.exists():
            # số tin khác nhau được gán kép qua mọi đợt (không đếm bản trùng điền nhãn tự động)
            n_uniq = n - (int(df["label_from_duplicate"].sum()) if "label_from_duplicate" in df else 0)
            n_dbl = int((df["double_labeled"] & ~df.get("label_from_duplicate", False)).sum()) \
                if "double_labeled" in df else K["n"]
            P.update(Ndouble=str(n_dbl), Pdouble=f"{100 * n_dbl / n_uniq:.1f}% số tin khác nhau".replace(".", ","),
                     Kappa=vn(K["kappa"]), KappaCI=f"[{vn(K['ci'][0])}; {vn(K['ci'][1])}]")
    lines = [f"\\newcommand{{\\Dv{k}}}{{{tex_escape(v)}}}\n" for k, v in P.items()]
    (out / "D_values.tex").write_text("% Sinh tự động bởi make_tex_tables.py — không sửa tay\n" + "".join(lines),
                                      encoding="utf-8")
    written.append("D_values.tex")

    # Điền datasheet.md và model_card.md từ mẫu (ô chưa có số giữ nguyên "……")
    tpl_dir, doc_dir = ROOT / "partD" / "templates", Path(a.docs)
    for name in ["datasheet.md", "model_card.md"]:
        tpl = tpl_dir / name
        if tpl.exists():
            s = tpl.read_text(encoding="utf-8")
            for k, v in P.items():
                s = s.replace("{{" + k + "}}", v)
            import re as _re
            s = _re.sub(r"\{\{[A-Za-z]+\}\}", "……", s)
            doc_dir.mkdir(parents=True, exist_ok=True)
            (doc_dir / name).write_text(s, encoding="utf-8")
            written.append(name)
    print("Đã ghi:", ", ".join(written), "->", out)


if __name__ == "__main__":
    main()
