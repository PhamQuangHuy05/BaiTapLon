"""Nhập bộ dữ liệu SMS tiếng Việt công khai làm nền cho Phần D.

Nguồn: trannguyenthaituan/vietnamese_sms_dataset (Hugging Face, giấy phép CC BY 4.0) —
Tran, Le, Nguyen, Nguyen, Mai (2026), "Vietnamese SMS Dataset with Quality Assurance", IEEE Access.
Bộ gốc có 2 nhãn (0 = hợp lệ, 1 = rác/lừa đảo); quảng cáo của nhà mạng nằm trong nhãn 0.
Nhóm GÁN LẠI thành 3 lớp hop_le / quang_cao / lua_dao theo docs/huong_dan_gan_nhan.md.

Script này:
  1. đọc data/raw/hf_vietnamese_sms/full_dataset.csv (tải từ Hugging Face),
  2. đổi thẻ che của nguồn [NUMBER] -> <NUMBER> ... cho khớp quy ước của nhóm,
  3. bỏ tin trùng nguyên văn,
  4. chạy lại công cụ che thông tin cá nhân của nhóm (anonymize.py) và gắn cờ needs_review,
  5. chuẩn hóa ngày về YYYY-MM-DD (nguồn ghi ngày/tháng/năm),
  6. thêm cột goi_y = NHÃN GỢI Ý tự động (chỉ để gán nhanh hơn; người gán quyết định nhãn cuối),
và ghi data/raw_anon.csv. Tin nhóm tự thu thập được nối thêm vào sau bằng --append.

Chạy:  python partD/import_hf.py --download-only   (chỉ tải dữ liệu gốc + trang giới thiệu README.md về máy)
       python partD/import_hf.py                  (tự tải nếu máy chưa có, rồi xử lý)
       python partD/import_hf.py --append data/raw/nhom_thu_thap.csv   (cột id,text,date,source,url)
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anonymize import anonymize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "raw" / "hf_vietnamese_sms" / "full_dataset.csv"
OUT = ROOT / "data" / "raw_anon.csv"
HF_URL = "https://huggingface.co/datasets/trannguyenthaituan/vietnamese_sms_dataset"
HF_FILES = ["full_dataset.csv", "README.md"]


def download(dest: Path) -> None:
    """Tải bộ dữ liệu gốc từ Hugging Face về data/raw/hf_vietnamese_sms/ (bỏ qua tệp đã có)."""
    import urllib.request
    dest.mkdir(parents=True, exist_ok=True)
    for name in HF_FILES:
        f = dest / name
        if f.exists() and f.stat().st_size > 0:
            continue
        url = f"{HF_URL}/resolve/main/{name}"
        print(f"Đang tải {url} ...")
        tmp = f.with_suffix(f.suffix + ".part")
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as out:
            out.write(r.read())
        tmp.replace(f)
    print(f"Dữ liệu gốc ở {dest}")

AD = re.compile(r"(?i)\(qc\)|\[qc\]|\bqc\b|khuy[eế]n\s*m[aạã]i|\bkm\b|[uư]u\s*[dđ][aã]i|gi[aả]m\s*gi[aá]|"
                r"so[aạ]n\s.{0,40}g[uử]i|t[uừ]\s*ch[oố]i|\btc\s*g[uử]i|g[oó]i\s*c[uư][oớ]c|\bdata\b|n[aạ]p\s*th[eẻ]|"
                r"\bsale\b|voucher|mua\s*ngay|ch[uư][oơ]ng\s*tr[iì]nh")
SCAM = re.compile(r"(?i)telegram|zalo|t[aà]i\s*kho[aả]n\s.{0,30}(kh[oó]a|t[aạ]m\s*ng[uư]ng|b[iị])|"
                  r"x[aá]c\s*(minh|th[uự]c).{0,40}(link|http|<URL>)|c[aả]nh\s*s[aá]t|c[oô]ng\s*an|vi\s*ph[aạ]m|"
                  r"vi[eệ]c\s*l[aà]m|thu\s*nh[aậ]p|hoa\s*h[oồ]ng|nh[aậ]n\s*(th[uư][oở]ng|qu[aà])|tr[uú]ng\s*th[uư][oở]ng|"
                  r"vay\s|kho[aả]n\s*vay|n[oợ]\s*x[aấ]u|\bđ[aầ]u\s*t[uư]|l[oợ]i\s*nhu[aậ]n|c[aá]\s*c[uư][oợ]c|"
                  r"casino|n[oổ]\s*h[uũ]|g[aá]m\s*b[aà]i|ho[aà]n\s*ti[eề]n|\.(top|xyz|vip|club|cc|icu|live)\b")


REVIEW = ROOT / "data" / "raw" / "soat_tay.csv"


def apply_manual_review(df: pd.DataFrame) -> pd.DataFrame:
    """Áp các chỗ che thủ công trong data/raw/soat_tay.csv (cột id,find,replace,ly_do).

    Dòng có find rỗng = đã soát, không cần sửa. Tin đã soát được bỏ cờ needs_review.
    Lưu ở tệp riêng để chạy lại script (vd. khi --append tin mới) không làm mất phần soát tay.
    Tệp nằm trong data/raw/ (KHÔNG đưa lên Git) vì cột find chứa chính thông tin cần che.
    """
    if not REVIEW.exists():
        print(f"CẢNH BÁO: chưa có {REVIEW} -> các chỗ che tay sẽ không được áp dụng.")
        return df
    rv = pd.read_csv(REVIEW, dtype=str, keep_default_na=False)
    df = df.set_index("id")
    n_fix = 0
    for r in rv.itertuples():
        if r.id not in df.index:
            continue
        # áp cho tin đã soát VÀ mọi bản trùng nguyên văn của nó (khác id) để không sót thông tin cá nhân
        same = df.index[df.text == df.at[r.id, "text"]]
        if r.find:
            if r.find not in df.at[r.id, "text"]:
                print(f"CẢNH BÁO soát tay: không thấy '{r.find}' trong {r.id}")
                continue
            for i in same:
                df.at[i, "text"] = df.at[i, "text"].replace(r.find, r.replace)
            n_fix += 1
        df.loc[same, "needs_review"] = False
    print(f"Soát tay ({REVIEW.name}): {rv.id.nunique()} tin đã soát, {n_fix} chỗ đã che thêm.")
    return df.reset_index()


def fill_ids(own: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Tự đánh số id cho các dòng để trống id: <ten>_0001, <ten>_0002... (ten lấy từ tên tệp
    nhom_thu_thap_<Ten>.csv), nối tiếp số lớn nhất đã có. Ghi id ngược lại vào tệp để id CỐ ĐỊNH:
    sau này chèn/xóa dòng cũng không làm lệch nhãn đã gán."""
    if "id" not in own.columns:
        own.insert(0, "id", "")
    blank = own.id.str.strip() == ""
    if not blank.any():
        return own
    prefix = re.sub(r"^nhom_thu_thap_?", "", path.stem).lower() or "nhom"
    used = own.id.str.extract(rf"^{re.escape(prefix)}_(\d+)$")[0].dropna().astype(int)
    start = int(used.max()) + 1 if len(used) else 1
    own.loc[blank, "id"] = [f"{prefix}_{k:04d}" for k in range(start, start + int(blank.sum()))]
    write_own(own, path)
    print(f"{path.name}: đã tự đánh số {int(blank.sum())} id ({own.id[blank].iloc[0]} ...) và lưu lại vào tệp.")
    return own


OWN_COLS = ["id", "text", "date", "source", "url", "partial", "ghi_chu"]


def read_own(path: Path) -> pd.DataFrame:
    """Đọc tệp tin tự thu: .xlsx (khuyên dùng) hoặc .csv (dấu phân cách , hoặc ; tùy cài đặt Excel)."""
    if path.suffix == ".xlsx":
        own = pd.read_excel(path, dtype=str).fillna("")
    else:
        own = pd.read_csv(path, dtype=str, keep_default_na=False, sep=None, engine="python", encoding="utf-8-sig")
    own.columns = [str(c).strip().strip(";") for c in own.columns]
    own = own[[c for c in own.columns if c and not c.startswith("Unnamed")]]
    missing = {"text", "date"} - set(own.columns)
    assert not missing, f"{path.name}: thiếu cột {missing}. Các cột cần có: {OWN_COLS}"
    for c in OWN_COLS:
        if c not in own.columns:
            own[c] = ""
    own = own.apply(lambda s: s.astype(str).str.strip())
    return own[OWN_COLS + [c for c in own.columns if c not in OWN_COLS]]


def write_own(own: pd.DataFrame, path: Path) -> None:
    if path.suffix == ".xlsx":
        from openpyxl.styles import Alignment, Font
        with pd.ExcelWriter(path, engine="openpyxl") as w:
            own.to_excel(w, index=False, sheet_name="tin_thu_thap")
            ws = w.sheets["tin_thu_thap"]
            for col, wd in zip("ABCDEFG", [12, 80, 13, 18, 30, 8, 25]):
                ws.column_dimensions[col].width = wd
            for c in ws[1]:
                c.font = Font(bold=True)
            for row in ws.iter_rows(min_row=2, min_col=2, max_col=2):
                row[0].alignment = Alignment(wrap_text=True, vertical="top")
            ws.freeze_panes = "A2"
    else:
        own.to_csv(path, index=False, encoding="utf-8-sig")


def parse_date(s: pd.Series) -> pd.Series:
    """Ngày nhận: chấp nhận 2026-11-25, 25/11/2026, 25-11-2026 hoặc ô ngày của Excel (đọc là ngày/tháng/năm)."""
    iso = pd.to_datetime(s.where(s.str.match(r"^\d{4}-\d{2}-\d{2}")), format="%Y-%m-%d", errors="coerce", exact=False)
    vn = pd.to_datetime(s.where(~s.str.match(r"^\d{4}-")), dayfirst=True, format="mixed", errors="coerce")
    return iso.fillna(vn).dt.date.astype("string")


def suggest(text: str, orig: int) -> str:
    """Nhãn gợi ý (KHÔNG phải nhãn cuối): dựa trên nhãn gốc 2 lớp + dấu hiệu quảng cáo / lừa đảo."""
    ad, scam = bool(AD.search(text)), bool(SCAM.search(text))
    if orig == 0:
        return "quang_cao" if ad else "hop_le"
    if scam or not ad:
        return "lua_dao"
    return "quang_cao"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--append", nargs="+", default=[],
                    help="một hoặc nhiều tệp tin nhóm tự thu (.xlsx hoặc .csv; cột id,text,date,source,url,partial,ghi_chu)")
    ap.add_argument("--download-only", action="store_true", help="chỉ tải dữ liệu gốc về, không xử lý")
    ap.add_argument("--keep-duplicates", action="store_true",
                    help="giữ cả tin trùng nguyên văn (cùng một tin gửi hàng loạt); train_eval.py luôn xếp các "
                         "bản trùng vào CÙNG một phía khi chia dữ liệu để không rò rỉ")
    a = ap.parse_args()

    if Path(a.src) == SRC:  # chưa có dữ liệu gốc trên máy -> tự tải từ Hugging Face
        download(SRC.parent)
    if a.download_only:
        return
    h = pd.read_csv(a.src)
    n0 = len(h)
    h["text"] = h["message"].astype(str).str.replace(r"\[([A-Z_]+)\]", r"<\1>", regex=True).str.strip()
    h = h[h.text.str.len() > 0]
    n_dup = int(h.text.duplicated().sum())
    if not a.keep_duplicates:
        h = h.drop_duplicates("text", keep="first")
    res = h.text.map(anonymize)
    df = pd.DataFrame({
        "id": "hf_" + h["message_id"].astype(str),
        "text": res.map(lambda r: r[0]),
        "date": pd.to_datetime(h["date"], dayfirst=True, errors="coerce").dt.date.astype("string"),
        "source": "hf_vietnamese_sms",
        "url": HF_URL,
        "original_label": h["label"].astype(int),
        "needs_review": res.map(lambda r: r[1]),
    })
    df["goi_y"] = [suggest(t, o) for t, o in zip(df.text, df.original_label)]
    if df.id.duplicated().any():  # mã tin trùng trong nguồn -> thêm hậu tố
        df["id"] = df.id + df.groupby("id").cumcount().map(lambda k: "" if k == 0 else f"_{k}")

    for path in a.append:
        path = Path(path)
        own = read_own(path)
        own = own[own.text != ""].reset_index(drop=True)
        own = fill_ids(own, path)
        if (own.partial == "1").any():
            print(f"CẢNH BÁO {path.name}: {int((own.partial == '1').sum())} tin bị cắt dở (partial=1), "
                  "hãy chép đủ hoặc xóa trước khi gán nhãn.")
        dates = parse_date(own.date)
        if dates.isna().any():
            print(f"CẢNH BÁO {path.name}: {int(dates.isna().sum())} tin thiếu/sai ngày "
                  f"({own.id[dates.isna()].tolist()[:5]}) -> sẽ bị bỏ khi huấn luyện.")
        r2 = own.text.map(anonymize)
        own = own.assign(text=r2.map(lambda r: r[0]), needs_review=r2.map(lambda r: r[1]),
                         date=dates, source=own.source.replace("", "tinh_nguyen_vien"),
                         original_label=pd.NA, goi_y="")
        print(f"Nối thêm {len(own)} tin từ {path.name} (ngày {own.date.min()} -> {own.date.max()})")
        df = pd.concat([df, own[df.columns.intersection(own.columns)]], ignore_index=True)
    assert not df.id.duplicated().any(), f"Trùng id: {df.id[df.id.duplicated()].tolist()[:5]}"

    df = apply_manual_review(df)
    df.to_csv(a.out, index=False, encoding="utf-8")
    print(f"Nguồn: {n0} tin; {n_dup} tin trùng nguyên văn ({'GIỮ LẠI' if a.keep_duplicates else 'đã bỏ'}); "
          f"còn {len(df)} bản ghi, {df.text.nunique()} nội dung khác nhau -> {a.out}")
    print(f"Thiếu ngày: {int(df.date.isna().sum())}; cần rà soát tay (needs_review): {int(df.needs_review.sum())}")
    print("Nhãn gốc:", df.original_label.value_counts(dropna=False).to_dict())
    print("Nhãn GỢI Ý (chưa phải nhãn cuối):", df.goi_y.value_counts().to_dict())
    print("Khoảng ngày:", df.date.min(), "->", df.date.max())


if __name__ == "__main__":
    main()
