"""Che thông tin cá nhân (PII) trong tin nhắn TRƯỚC khi lưu trữ (D.1, D.3).

Thay bằng thẻ đặc trưng: <URL> <EMAIL> <PHONE> <ACCOUNT> <ID> <CODE> <MONEY> <NAME>.
- Không truy cập bất kỳ đường dẫn nào (chỉ khớp chuỗi bằng biểu thức chính quy).
- Che tên người chỉ dựa trên heuristic (sau danh xưng: anh/chị/em/ông/bà/bạn/cô/chú
  + các từ viết hoa); BẮT BUỘC rà soát thủ công: cột ``needs_review`` = True khi
  phát hiện từ viết hoa liên tiếp có thể là tên mà chưa được che.

Dùng:  python partD/anonymize.py raw.csv out.csv --text-col text
"""
from __future__ import annotations

import argparse
import re
import unicodedata

import pandas as pd

# thứ tự quan trọng: URL/email trước số; tài khoản/CCCD trước số điện thoại
_URL = re.compile(r"""(?ix)\b(?:https?://|www\.)\S+ |
                   \b[a-z0-9][a-z0-9\-]{1,62}\.(?:com|vn|net|org|info|xyz|top|cc|me|io|link|site|online|shop|club|app|ly|gl)(?:\.vn)?(?:/\S*)?""")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")
_MONEY = re.compile(r"""(?ix)
    \b\d{1,3}(?:[.,\s]\d{3})+\s*(?:đ|d|vnd|vnđ|đồng|dong)\b |
    \b\d+(?:[.,]\d+)?\s*(?:k|nghìn|ngàn|ng|tr|triệu|trieu|củ|cu|tỷ|ty|m|million)\b |
    \b\d+(?:[.,]\d+)?\s*(?:đ|vnd|vnđ|đồng|usd|\$)""")
_PHONE = re.compile(r"(?<!\d)(?:\+?84|0)(?:[\s.\-]?\d){8,10}(?!\d)")
_HOTLINE = re.compile(r"(?<!\d)(?:1800|1900)[\s.\-]?\d{3,4}[\s.\-]?\d{0,4}(?!\d)")
_ID12 = re.compile(r"(?<!\d)\d{12}(?!\d)")                       # CCCD
_ACCOUNT = re.compile(r"(?ix)(?:stk|số\s*tk|so\s*tk|tài\s*khoản|tai\s*khoan|tk|account)\s*[:#]?\s*(\d[\d\s.\-]{5,20}\d)")
_LONGNUM = re.compile(r"(?<!\d)\d{8,19}(?!\d)")                   # số dài còn lại -> tài khoản/thẻ
_CODE = re.compile(r"(?ix)\b(?:otp|mã|ma|code|mgd|ftid|ref|mã\s*gd|ma\s*gd)\s*[:#]?\s*([A-Z0-9]{4,12})\b")
_HONOR = r"(?i:anh|chị|chi|em|ông|ong|bà|ba|bạn|ban|cô|co|chú|chu|a|c|e)"
_NAME = re.compile(rf"(?<![\wÀ-ỹ])({_HONOR})\s+((?:[A-ZĐÀ-Ỹ][a-zà-ỹđ]+)(?:\s+[A-ZĐÀ-Ỹ][a-zà-ỹđ]+){{0,3}})")
_CAPSEQ = re.compile(r"(?:[A-ZĐÀ-Ỹ][a-zà-ỹđ]+\s+){1,3}[A-ZĐÀ-Ỹ][a-zà-ỹđ]+")


def anonymize(text: str) -> tuple[str, bool]:
    t = unicodedata.normalize("NFC", str(text))
    t = _EMAIL.sub(" <EMAIL> ", t)
    t = _URL.sub(" <URL> ", t)
    t = _ACCOUNT.sub(lambda m: m.group(0).replace(m.group(1), " <ACCOUNT> "), t)
    t = _CODE.sub(lambda m: m.group(0).replace(m.group(1), " <CODE> "), t)
    t = _MONEY.sub(" <MONEY> ", t)
    t = _HOTLINE.sub(" <PHONE> ", t)
    t = _ID12.sub(" <ID> ", t)
    t = _PHONE.sub(" <PHONE> ", t)
    t = _LONGNUM.sub(" <ACCOUNT> ", t)
    t = _NAME.sub(lambda m: f"{m.group(1)} <NAME>", t)
    t = re.sub(r"\s+", " ", t).strip()
    # cờ rà soát: còn chuỗi từ viết hoa liên tiếp (có thể là họ tên) hoặc còn >=6 chữ số
    stripped = re.sub(r"<[A-Z]+>", "", t)
    needs_review = bool(_CAPSEQ.search(stripped) or re.search(r"\d{6,}", stripped))
    return t, needs_review


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"), ap.add_argument("out")
    ap.add_argument("--text-col", default="text")
    a = ap.parse_args()
    df = pd.read_csv(a.inp) if a.inp.endswith(".csv") else pd.read_excel(a.inp)
    res = df[a.text_col].map(anonymize)
    df[a.text_col] = res.map(lambda r: r[0])
    df["needs_review"] = res.map(lambda r: r[1])
    df.to_csv(a.out, index=False, encoding="utf-8")
    print(f"Đã che {len(df)} tin; {df.needs_review.sum()} tin cần rà soát thủ công -> {a.out}")


if __name__ == "__main__":
    main()
