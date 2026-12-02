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
# tên đăng nhập sau "account/username/user" có chữ số hoặc dấu gạch dưới (vd. t008_ftth_thanglq24 chứa tên người)
_USER = re.compile(r"(?i)\b(?:account|acc|username|user|tên đăng nhập|ten dang nhap)\s*[:=]?\s*"
                   r"((?=[\w.]*[\d_])[a-z][\w.]{5,})")
# mật khẩu / mã PIN / OTP đứng sau "... là|la|is|:" (vd. "Mat khau dang nhap ... la: vM9KUy", "Ma OTP la 3972");
# giá trị phải có chữ số hoặc ký tự đặc biệt để không che nhầm từ thường
_SECRET = re.compile(r"(?i)\b(?:mật\s*khẩu|mat\s*khau|password|mã\s*pin|ma\s*pin|pin\s*code|otp)\b[^.<\n]{0,40}?"
                     r"(?:\blà\b|\bla\b|\bis\b|:)\s*:?\s*((?=[A-Za-z0-9$@#!%*?&]*[\d$@#!%*?&])[A-Za-z0-9$@#!%*?&]{4,16})(?![\w$@#!%*?&])")
# tên tài khoản mạng xã hội dạng @ten (Telegram, TikTok...); email đã được che trước đó
_HANDLE = re.compile(r"(?<![\w.@</])@[A-Za-z][A-Za-z0-9_]{3,31}\b(?!\.\w)")  # không che @ten.mien (mã OTP tự điền)
# tên tài khoản Internet cáp quang của nhà mạng (vd. t008_ftth_thanglq24, l072_gftth_tranlhn0), dù đứng ở đâu
_FTTH = re.compile(r"(?i)\b[a-z]{1,3}\d{2,4}_g?ftth_[a-z0-9_]+\b")
_LONGNUM = re.compile(r"(?<!\d)\d{8,19}(?!\d)")                   # số dài còn lại -> tài khoản/thẻ
# mã phải có ít nhất 1 chữ số (tránh che nhầm từ thường: "marketing" = "ma" + "rketing")
_CODE = re.compile(r"(?ix)\b(?:otp|mã|ma|code|mgd|ftid|ref|mã\s*gd|ma\s*gd)\s*[:#]?\s*((?=[A-Z]*\d)[A-Z0-9]{4,12})\b")
# Danh xưng đứng trước họ tên. Bỏ các dạng không dấu dễ trùng từ thường (ban = "ủy ban",
# ba = "ba", co = "có", chi = "chi tiết"...) để không che nhầm.
_HONOR = r"(?i:anh|chị|em|ông|bà|bạn|cô|chú)"
_NAME = re.compile(rf"(?<![\wÀ-ỹ])({_HONOR})\s+((?:[A-ZĐÀ-Ỹ][a-zà-ỹđ]+)(?:\s+[A-ZĐÀ-Ỹ][a-zà-ỹđ]+){{0,3}})")
# Cờ nghi họ tên: chuỗi từ viết hoa BẮT ĐẦU bằng một họ phổ biến (có dấu hoặc không dấu),
# tránh gắn cờ nhầm các cụm viết hoa thường gặp như "Quý Khách", "Trân Trọng", tên thương hiệu.
_SURNAMES = ("Nguyễn|Nguyen|Trần|Tran|Lê|Le|Phạm|Pham|Hoàng|Hoang|Huỳnh|Huynh|Phan|Vũ|Vu|Võ|Vo|Đặng|Dang|"
             "Bùi|Bui|Đỗ|Do|Hồ|Ho|Ngô|Ngo|Dương|Duong|Lý|Ly|Đinh|Dinh|Trịnh|Trinh|Đào|Dao|Mai|Lương|Luong|"
             "Cao|Tạ|Ta|Lâm|Lam|Trương|Truong|Hà|Ha|Chu|Đoàn|Doan|Tô|To|Kiều|Kieu|Thái|Thai|Văn|Van|Vi")
_CAPSEQ = re.compile(rf"\b(?:{_SURNAMES})(?:\s+[A-ZĐÀ-Ỹ][a-zà-ỹđ]+){{1,3}}\b")
# mã giao dịch/mã đơn ngẫu nhiên: chữ IN HOA và số xen kẽ (>= 2 lần đổi), dài 8-16 (vd. 6130MSCBD28,
# QM6E5PASGKA8). Không che tên gói cước/thương hiệu (5G135N, 2048MB, 7ELEVEN) vì đó là đặc trưng hữu ích.
_MIXTOK = re.compile(r"(?<![\w<])(?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])[A-Z0-9]{8,16}(?![\w>])")


def _mix_sub(m: re.Match) -> str:
    s = m.group(0)
    runs = len(re.findall(r"\d+|[A-Z]+", s))
    return " <CODE> " if runs >= 3 else s
_CODE6 = re.compile(r"(?<![\d<])\d{6,7}(?!\d)")                 # mã OTP/mã giao dịch 6-7 chữ số còn sót


def anonymize(text: str) -> tuple[str, bool]:
    t = unicodedata.normalize("NFC", str(text))
    t = _EMAIL.sub(" <EMAIL> ", t)
    t = _HANDLE.sub(" <ACCOUNT> ", t)  # trước _URL: tránh '@ten.mien' bị cắt thành '@ten. <URL>'
    t = _URL.sub(" <URL> ", t)
    t = _ACCOUNT.sub(lambda m: m.group(0).replace(m.group(1), " <ACCOUNT> "), t)
    t = _USER.sub(lambda m: m.group(0).replace(m.group(1), " <ACCOUNT> "), t)
    t = _FTTH.sub(" <ACCOUNT> ", t)
    t = _CODE.sub(lambda m: m.group(0).replace(m.group(1), " <CODE> "), t)
    t = _SECRET.sub(lambda m: m.group(0)[: m.start(1) - m.start(0)] + " <CODE> ", t)
    t = _MONEY.sub(" <MONEY> ", t)
    t = _HOTLINE.sub(" <PHONE> ", t)
    t = _ID12.sub(" <ID> ", t)
    t = _PHONE.sub(" <PHONE> ", t)
    t = _LONGNUM.sub(" <ACCOUNT> ", t)
    t = _CODE6.sub(" <CODE> ", t)
    t = _MIXTOK.sub(_mix_sub, t)
    t = _NAME.sub(lambda m: f"{m.group(1)} <NAME>", t)
    t = re.sub(r"\s+", " ", t).strip()
    # cờ rà soát: còn chuỗi bắt đầu bằng họ phổ biến + từ viết hoa (có thể là họ tên) hoặc còn >=6 chữ số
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
