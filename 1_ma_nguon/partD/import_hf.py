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
        if r.find:
            t = df.at[r.id, "text"]
            if r.find not in t:
                print(f"CẢNH BÁO soát tay: không thấy '{r.find}' trong {r.id}")
                continue
            df.at[r.id, "text"] = t.replace(r.find, r.replace)
            n_fix += 1
        df.at[r.id, "needs_review"] = False
    print(f"Soát tay ({REVIEW.name}): {rv.id.nunique()} tin đã soát, {n_fix} chỗ đã che thêm.")
    return df.reset_index()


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
                    help="một hoặc nhiều CSV tin nhóm tự thu thập (id,text,date,source,url) để nối thêm")
    ap.add_argument("--download-only", action="store_true", help="chỉ tải dữ liệu gốc về, không xử lý")
    a = ap.parse_args()

    if Path(a.src) == SRC:  # chưa có dữ liệu gốc trên máy -> tự tải từ Hugging Face
        download(SRC.parent)
    if a.download_only:
        return
    h = pd.read_csv(a.src)
    n0 = len(h)
    h["text"] = h["message"].astype(str).str.replace(r"\[([A-Z_]+)\]", r"<\1>", regex=True).str.strip()
    h = h[h.text.str.len() > 0]
    h = h.drop_duplicates("text", keep="first")
    n_dup = n0 - len(h)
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
        own = pd.read_csv(path, dtype=str, keep_default_na=False)
        own = own[own.text.str.strip() != ""]
        if "partial" in own.columns and (own.partial == "1").any():
            print(f"CẢNH BÁO {path}: {int((own.partial == '1').sum())} tin bị cắt dở (partial=1), "
                  "hãy chép đủ hoặc xóa trước khi gán nhãn.")
        r2 = own.text.map(anonymize)
        own = own.assign(text=r2.map(lambda r: r[0]), needs_review=r2.map(lambda r: r[1]),
                         date=pd.to_datetime(own.date, errors="coerce").dt.date.astype("string"),
                         original_label=pd.NA, goi_y="")
        print(f"Nối thêm {len(own)} tin từ {path}")
        df = pd.concat([df, own[df.columns.intersection(own.columns)]], ignore_index=True)
    assert not df.id.duplicated().any(), f"Trùng id: {df.id[df.id.duplicated()].tolist()[:5]}"

    df = apply_manual_review(df)
    df.to_csv(a.out, index=False, encoding="utf-8")
    print(f"Nguồn: {n0} tin; bỏ {n_dup} tin trùng; còn {len(df)} tin -> {a.out}")
    print(f"Thiếu ngày: {int(df.date.isna().sum())}; cần rà soát tay (needs_review): {int(df.needs_review.sum())}")
    print("Nhãn gốc:", df.original_label.value_counts(dropna=False).to_dict())
    print("Nhãn GỢI Ý (chưa phải nhãn cuối):", df.goi_y.value_counts().to_dict())
    print("Khoảng ngày:", df.date.min(), "->", df.date.max())


if __name__ == "__main__":
    main()
