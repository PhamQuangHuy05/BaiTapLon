"""Công cụ gán nhãn kép, Cohen's kappa và phân xử (D.2).

Quy trình:
  1) python partD/labeling.py sample  data/raw_anon.csv --frac 0.2
       -> data/labeling/double_A.xlsx, double_B.xlsx (cùng >=20% tin, phân tầng theo
          nguồn), mỗi người gán ĐỘC LẬP vào cột ``label``.
  2) python partD/labeling.py kappa   data/labeling/double_A.xlsx data/labeling/double_B.xlsx [A2 B2 ...]
       -> in kappa (gộp mọi đợt), ma trận đồng thuận, khoảng tin cậy bootstrap; xuất danh sách bất đồng
          <thư mục đợt>/disagreements.xlsx để người thứ ba PHÂN XỬ (cột ``final``).
  3) python partD/labeling.py merge   data/raw_anon.csv data/labeling [data/labeling_nhom ...]
       -> data/messages.csv (mỗi thư mục là một đợt: single, double_A, disagreements; .xlsx hoặc .csv)
Đợt sau (tin nhóm tự thu thập ghép thêm vào raw_anon.csv): lấy mẫu CHỈ trên tin chưa có ở đợt trước
  python partD/labeling.py sample data/raw_anon.csv --outdir data/labeling_nhom --skip data/labeling
Nhãn hợp lệ: hop_le, quang_cao, lua_dao.
"""
from __future__ import annotations

import argparse
import unicodedata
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
    # p_e = 1 khi cả hai người chỉ dùng một lớp duy nhất: kappa không xác định (0/0)
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    return kappa, po, pe, M


def kappa_ci(a, b, B=2000, seed=0):
    r = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    ks = []
    for _ in range(B):
        i = r.integers(0, len(a), len(a))
        ks.append(cohen_kappa(a[i], b[i])[0])
    return np.percentile(ks, [2.5, 97.5])


# ---------- đọc / ghi tệp gán nhãn: Excel (.xlsx, có danh sách chọn nhãn) hoặc CSV ----------
def find_tab(d: Path, name: str) -> Path:
    """Tệp <name>.xlsx trong thư mục d (ưu tiên) hoặc <name>.csv."""
    for ext in (".xlsx", ".csv"):
        if (d / f"{name}{ext}").exists():
            return d / f"{name}{ext}"
    raise FileNotFoundError(f"Không thấy {name}.xlsx / {name}.csv trong {d}")


def read_singles(d: Path) -> pd.DataFrame:
    """Gộp các tệp gán nhãn đơn của một đợt: single_<Ten>.xlsx (mỗi người một tệp để tránh xung đột Git)."""
    files = sorted(d.glob("single*.xlsx")) or sorted(d.glob("single*.csv"))
    if not files:
        raise FileNotFoundError(f"Không thấy single_<Ten>.xlsx trong {d}")
    return pd.concat([read_tab(f) for f in files], ignore_index=True)


# Người gán có thể ghi nhãn bằng chữ tiếng Việt thay cho mã: ánh xạ 1-1, không đổi ý nghĩa
_ALIAS = {"hợp lệ": "hop_le", "hop le": "hop_le", "quảng cáo": "quang_cao", "quang cao": "quang_cao",
          "lừa đảo": "lua_dao", "lua dao": "lua_dao"}


def _norm_label(v):
    if not isinstance(v, str):
        return v
    k = unicodedata.normalize("NFC", v).strip().lower().replace("_", " ")
    return _ALIAS.get(k, v)


def read_tab(path) -> pd.DataFrame:
    path = Path(path)
    df = (pd.read_excel(path, dtype=str) if path.suffix == ".xlsx"
          else pd.read_csv(path, dtype=str, keep_default_na=False))
    for c in df.columns:  # bỏ khoảng trắng thừa; ô trống -> None
        df[c] = df[c].map(lambda v: (v.strip() or None) if isinstance(v, str) else None).astype(object)
    for c in ("label", "final"):
        if c in df.columns:
            df[c] = df[c].map(_norm_label).astype(object)
    return df


def write_tab(df: pd.DataFrame, path: Path, pick=("label",)) -> None:
    """Ghi Excel: cột nhãn có danh sách chọn hop_le/quang_cao/lua_dao, cột text tự xuống dòng, có bộ lọc."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    wb = Workbook()
    ws = wb.active
    ws.title = "gan_nhan"
    cols = list(df.columns)
    ws.append(cols)
    for row in df.itertuples(index=False):
        ws.append([None if (v is None or v == "" or (isinstance(v, float) and np.isnan(v))) else v for v in row])
    n = len(df) + 1
    width = {"text": 90, "ghi_chu": 30, "id": 14, "nguoi_gan": 11, "goi_y": 12}
    for j, c in enumerate(cols, 1):
        L = ws.cell(1, j).column_letter
        ws.column_dimensions[L].width = width.get(c, 13)
        ws.cell(1, j).font = Font(bold=True)
        if c == "text":
            for i in range(2, n + 1):
                ws.cell(i, j).alignment = Alignment(wrap_text=True, vertical="top")
        if c in pick:
            dv = DataValidation(type="list", formula1='"' + ",".join(LABELS) + '"', allow_blank=True,
                                showErrorMessage=True, errorTitle="Nhãn không hợp lệ",
                                error="Chọn một trong: " + ", ".join(LABELS))
            ws.add_data_validation(dv)
            dv.add(f"{L}2:{L}{max(n, 2)}")
            for i in range(1, n + 1):
                ws.cell(i, j).fill = PatternFill("solid", fgColor="FFF2CC")
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    wb.save(path)


def cmd_sample(a):
    df = pd.read_csv(a.inp)
    for d in a.skip:  # bỏ các tin đã nằm trong đợt gán nhãn trước (không ghi đè bài đã gán)
        done = pd.concat([read_singles(Path(d))[["id", "text"]], read_tab(find_tab(Path(d), "double_A"))[["id", "text"]]])
        # bỏ cả bản trùng nguyên văn của tin đã gán (khác id, cùng nội dung -> nhãn điền tự động khi merge)
        df = df[~df.id.isin(done.id) & ~df.text.isin(done.text)]
    if a.skip_labeled and Path(a.skip_labeled).exists():  # tin đã có nhãn cuối (kể cả bản trùng điền tự động)
        lab = pd.read_csv(a.skip_labeled)
        df = df[~df.id.isin(lab.id) & ~df.text.isin(lab.text)]
    if df.empty:
        raise SystemExit("Không còn tin mới để gán nhãn.")
    out = Path(a.outdir)
    existing = [f for f in out.glob("*.xlsx") if f.name.startswith(("double_", "single"))]
    if existing and not a.force:
        raise SystemExit(f"{existing[0]} đã tồn tại (có thể đã gán nhãn). Dùng --outdir khác hoặc --force.")
    # lấy mẫu phân tầng theo nguồn (và nhãn gốc nếu có) để phần gán kép đại diện cho toàn bộ dữ liệu
    strata = [c for c in ("source", "original_label") if c in df.columns]
    if strata:
        samp = df.groupby(strata, group_keys=False, dropna=False).apply(
            lambda g: g.sample(frac=a.frac, random_state=a.seed))
    else:
        samp = df.sample(frac=a.frac, random_state=a.seed)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["id", "text"]
    # Gán kép: KHÔNG kèm nhãn gợi ý, để hai người gán thật sự độc lập (kappa không bị thổi phồng)
    for who in ["A", "B"]:
        s = samp[cols].sample(frac=1, random_state=a.seed + ord(who)).assign(label="", ghi_chu="")
        write_tab(s, out / f"double_{who}.xlsx")
    # Gán đơn: chia đều cho các thành viên; được kèm nhãn gợi ý (goi_y) để gán nhanh hơn
    rest = df[~df.id.isin(samp.id)].sample(frac=1, random_state=a.seed)
    keep = cols + (["goi_y"] if "goi_y" in df.columns else [])
    single = rest[keep].assign(label="", ghi_chu="")
    single.insert(0, "nguoi_gan", [a.members[i % len(a.members)] for i in range(len(single))])
    for m in a.members:  # mỗi người một tệp: không ai sửa chung tệp -> không xung đột khi push Git
        write_tab(single[single.nguoi_gan == m].sort_values("id"), out / f"single_{m}.xlsx")
    print(f"{len(samp)} tin gán nhãn kép ({len(samp)/len(df):.1%}) -> double_A.xlsx, double_B.xlsx")
    print(f"{len(single)} tin gán nhãn đơn -> single_<Ten>.xlsx, chia cho: "
          + ", ".join(f"{m} {int((single.nguoi_gan == m).sum())}" for m in a.members))


def cmd_kappa(a):
    files = a.files
    assert len(files) % 2 == 0, "Truyền theo cặp: A1 B1 [A2 B2 ...]"
    parts = []
    for fa, fb in zip(files[::2], files[1::2]):
        A = read_tab(fa).set_index("id")
        B = read_tab(fb).set_index("id")
        jp = (A[["text", "label"]].rename(columns={"label": "label_A"})
              .join(B[["label"]].rename(columns={"label": "label_B"}), how="inner")
              .dropna(subset=["label_A", "label_B"]))
        dis_p = jp[jp.label_A != jp.label_B].assign(final="")
        d = Path(fa).parent
        try:  # giữ lại các nhãn 'final' đã phân xử từ lần chạy trước
            old = read_tab(find_tab(d, "disagreements")).set_index("id")["final"].dropna()
            dis_p.loc[dis_p.index.intersection(old.index), "final"] = old
        except FileNotFoundError:
            pass
        fdis = d / "disagreements.xlsx"
        write_tab(dis_p.reset_index(), fdis, pick=("final",))
        print(f"{fa}: {len(jp)} tin cả hai đã gán; {len(dis_p)} tin bất đồng "
              f"({(dis_p.final != '').sum()} đã phân xử) -> {fdis} (người thứ ba điền cột 'final')")
        parts.append(jp)
    j = pd.concat(parts)
    if j.empty:
        raise SystemExit("Chưa có tin nào được cả hai người gán nhãn.")
    bad = set(j.label_A) | set(j.label_B)
    assert bad <= set(LABELS), f"Nhãn không hợp lệ: {bad - set(LABELS)}"
    k, po, pe, M = cohen_kappa(j.label_A, j.label_B)
    lo, hi = kappa_ci(j.label_A.to_numpy(), j.label_B.to_numpy())
    print(f"n = {len(j)}; đồng thuận quan sát p_o = {po:.3f}; kỳ vọng p_e = {pe:.3f}")
    print(f"Cohen's kappa = {k:.3f}  (KTC 95% bootstrap: [{lo:.3f}, {hi:.3f}])")
    print(pd.DataFrame(M.astype(int), index=[f"A:{l}" for l in LABELS], columns=[f"B:{l}" for l in LABELS]))
    import json
    res_dir = Path(a.results) if a.results else Path(__file__).resolve().parents[1] / "results"
    res_dir.mkdir(exist_ok=True)
    with open(res_dir / "kappa.json", "w", encoding="utf-8") as f:
        json.dump(dict(n=int(len(j)), p_o=po, p_e=pe, kappa=k, ci=[float(lo), float(hi)],
                       n_disagree=int((j.label_A != j.label_B).sum()), labels=LABELS,
                       matrix=M.astype(int).tolist()), f, ensure_ascii=False, indent=2)


def cmd_merge(a):
    raw = pd.read_csv(a.raw).set_index("id")
    labs, dbl = [], []
    for d in map(Path, a.dirs):
        single = read_singles(d).set_index("id")[["label"]]
        dA = read_tab(find_tab(d, "double_A")).set_index("id")[["label"]]
        lab = pd.concat([single, dA]).astype(object)
        try:
            dis = read_tab(find_tab(d, "disagreements")).set_index("id")
            lab.loc[dis.index, "label"] = dis["final"].astype(object)  # chưa phân xử -> None -> báo lỗi bên dưới
        except FileNotFoundError:
            pass
        labs.append(lab)
        dbl.append(dA.index)
    lab = pd.concat(labs)
    lab = lab[~lab.index.duplicated(keep="last")]
    # Xem lại nhãn sau khi phân tích lỗi: <thư mục>/xem_lai_nhan.xlsx (cột id, final) — nhóm thống nhất nhãn cho
    # các ca khó; áp cho tin đó và mọi bản trùng cùng nội dung. Ô final trống = giữ nhãn cũ.
    relabel = {}
    for d in map(Path, a.dirs):
        try:
            rv = read_tab(find_tab(d, "xem_lai_nhan"))
        except FileNotFoundError:
            continue
        rv = rv.dropna(subset=["final"])
        bad = set(rv.final) - set(LABELS)
        assert not bad, f"xem_lai_nhan: nhãn không hợp lệ {bad}"
        relabel.update(dict(zip(rv.id, rv.final)))
    out = raw.drop(columns=[c for c in ["label"] if c in raw]).join(lab, how="left")
    out["double_labeled"] = out.index.isin(pd.Index([]).append(dbl))
    out["label_from_duplicate"] = False
    if a.fill_duplicates:  # bản trùng nguyên văn của một tin đã gán -> cùng nhãn (cùng nội dung thì cùng lớp)
        known = out.dropna(subset=["label"]).drop_duplicates("text").set_index("text").label
        miss = out.label.isna() & out.text.isin(known.index)
        out.loc[miss, "label"] = out.loc[miss, "text"].map(known)
        out.loc[miss, "label_from_duplicate"] = True
        # bản trùng của tin đã gán kép: nội dung đó đã được hai người gán độc lập
        dbl_text = set(out.loc[out.double_labeled, "text"])
        out["double_labeled"] = out.double_labeled | (out.label_from_duplicate & out.text.isin(dbl_text))
        print(f"Điền nhãn cho {int(miss.sum())} bản trùng nguyên văn từ tin đã gán cùng nội dung.")
    # áp nhãn chốt SAU khi điền bản trùng: chỉ đếm là "đổi nhãn" khi bản ghi đã có nhãn khác
    out["relabeled"] = False
    if relabel:
        texts = {raw.loc[i, "text"]: lab_ for i, lab_ in relabel.items() if i in raw.index}
        hit = out.text.isin(texts.keys())
        changed = hit & out.label.notna() & (out.text.map(texts) != out.label)
        out.loc[hit, "label"] = out.loc[hit, "text"].map(texts)
        out.loc[changed, "relabeled"] = True
        print(f"Xem lại nhãn: {len(relabel)} tin trong xem_lai_nhan.xlsx -> đổi nhãn {int(changed.sum())} bản ghi.")
    out = out.dropna(subset=["label"])
    bad = out[~out.label.isin(LABELS)]
    assert bad.empty, f"Còn {len(bad)} tin chưa có nhãn hợp lệ, ví dụ: {bad.index[:5].tolist()}"
    if len(out) < len(raw):
        print(f"Lưu ý: {len(raw) - len(out)} tin trong {a.raw} chưa nằm trong đợt gán nhãn nào.")
    out.reset_index().to_csv(a.out, index=False, encoding="utf-8")
    print(out.label.value_counts(), f"\n-> {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample"); s.add_argument("inp"); s.add_argument("--frac", type=float, default=0.2)
    s.add_argument("--outdir", default="data/labeling"); s.add_argument("--seed", type=int, default=2026)
    s.add_argument("--members", nargs="+", default=["Trinh", "Huy", "Quang"],
                   help="thành viên chia nhau phần gán nhãn đơn")
    s.add_argument("--skip", nargs="*", default=[], help="thư mục đợt gán nhãn trước, bỏ các tin đã có")
    s.add_argument("--force", action="store_true", help="cho phép ghi đè tệp gán nhãn đã có")
    s.add_argument("--skip-labeled", help="bỏ các tin đã có nhãn trong tệp này (vd. data/messages.csv)")
    k = sub.add_parser("kappa"); k.add_argument("files", nargs="+", help="cặp tệp gán kép: A1 B1 [A2 B2 ...]")
    k.add_argument("--results", help="thư mục ghi kappa.json (mặc định: results/)")
    m = sub.add_parser("merge"); m.add_argument("raw"); m.add_argument("dirs", nargs="+")
    m.add_argument("--out", default="data/messages.csv")
    m.add_argument("--fill-duplicates", action="store_true",
                   help="gán nhãn cho bản trùng nguyên văn theo tin đã gán cùng nội dung")
    args = ap.parse_args()
    {"sample": cmd_sample, "kappa": cmd_kappa, "merge": cmd_merge}[args.cmd](args)
