"""Tiền xử lý văn bản tiếng Việt cho tin nhắn (D.3).

1. Chuẩn hóa Unicode NFC.
2. Chuẩn hóa vị trí dấu thanh kiểu cũ -> kiểu mới cho các vần oa, oe, uy
   (ví dụ "hoà" -> "hòa", "thuỷ" -> "thủy"), để hai cách gõ cho cùng token.
3. Khử biến thể chính tả cố ý: chữ cách nhau bằng dấu chấm/cách
   ("t.a.i k.h.o.a.n" -> "tai khoan"), chữ số thay chữ trong từ ("v1p" -> "vip",
   "kh0ng" -> "khong"), ký tự lặp ("nhanhhhh" -> "nhanhh").
4. Mở rộng từ viết tắt/teencode phổ biến (từ điển có thể bổ sung).
5. Giữ nguyên thẻ đặc trưng <URL>, <PHONE>, <MONEY>... sinh ở bước ẩn danh.
"""
from __future__ import annotations

import re
import unicodedata

# Dấu thanh tổ hợp (sau khi tách NFD)
_TONES = {"̀", "́", "̃", "̉", "̣"}

# Hai cách đặt dấu cùng tồn tại: "hoà/thuỷ/khoẻ" và "hòa/thủy/khỏe".
# Quy ước chuẩn hóa của nhóm: đưa về dạng "hòa, thủy, khỏe" (dấu trên nguyên âm
# thứ nhất của vần oa/oe/uy khi vần KHÔNG có phụ âm cuối), dạng phổ biến hơn
# trong văn bản gõ trên điện thoại.


def _move_tone(word: str) -> str:
    """Chuẩn hóa vị trí dấu thanh của vần oa/oe/uy mở: hoà -> hòa, thuỷ -> thủy."""
    d = unicodedata.normalize("NFD", word)
    tones = [c for c in d if c in _TONES]
    if len(tones) != 1:
        return word
    base = "".join(c for c in d if c not in _TONES)
    nfc_base = unicodedata.normalize("NFC", base)
    low = nfc_base.lower()
    m = re.search(r"(oa|oe|uy)$", low)
    if not m:
        return word
    if m.group(1) == "uy" and low.endswith("quy"):   # "qu" là phụ âm: quý, quỷ giữ dấu trên y
        return word
    pos = len(nfc_base) - 2
    chars = list(nfc_base)
    chars[pos] = unicodedata.normalize("NFC", chars[pos] + tones[0])
    return "".join(chars)


ABBREV = {
    "ko": "không", "k": "không", "kh": "không", "khong": "không", "hok": "không", "hong": "không",
    "dc": "được", "đc": "được", "duoc": "được", "dk": "đăng ký", "đk": "đăng ký", "dky": "đăng ký",
    "tk": "tài khoản", "stk": "số tài khoản", "ck": "chuyển khoản", "sdt": "số điện thoại",
    "sđt": "số điện thoại", "nh": "ngân hàng", "nhan": "nhận", "vs": "với", "j": "gì", "z": "vậy",
    "ib": "nhắn tin", "inbox": "nhắn tin", "add": "thêm", "lh": "liên hệ", "a": "anh", "e": "em",
    "mn": "mọi người", "mk": "mật khẩu", "otp": "otp", "km": "khuyến mãi", "kmai": "khuyến mãi",
    "free": "miễn phí", "fre": "miễn phí", "tr": "triệu", "trieu": "triệu", "nv": "nhân viên",
    "cskh": "chăm sóc khách hàng", "gd": "giao dịch", "bhxh": "bảo hiểm xã hội", "cccd": "căn cước",
}

_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
_TAG = re.compile(r"(<[A-Z]+>)")


def _deobfuscate(seg: str) -> str:
    # "t.a.i k.h.o.a.n" / "t a i" -> ghép các chữ cái đơn lẻ liên tiếp
    seg = re.sub(r"\b(?:[^\W\d_][.\-_*]){2,}[^\W\d_]\b",
                 lambda m: re.sub(r"[.\-_*]", "", m.group(0)), seg)
    seg = re.sub(r"\b(?:[^\W\d_] ){3,}[^\W\d_]\b", lambda m: m.group(0).replace(" ", ""), seg)
    # chữ số chen trong từ có chữ cái (v1p, kh0ng) -> chữ cái; giữ nguyên số thuần
    # (không áp dụng cho dạng số + đơn vị như "50tr", "100k", "4g")
    seg = re.sub(r"\b(?=\w*[^\W\d_])(?=\w*\d)\w+\b",
                 lambda m: m.group(0) if re.fullmatch(r"\d+[^\W\d_]{1,4}", m.group(0))
                 else m.group(0).translate(_LEET), seg)
    # ký tự lặp >= 3 lần -> 2 lần
    seg = re.sub(r"(\w)\1{2,}", r"\1\1", seg)
    return seg


def normalize(text: str, expand_abbrev: bool = True) -> str:
    t = unicodedata.normalize("NFC", str(text))
    parts = _TAG.split(t)
    out = []
    for p in parts:
        if _TAG.fullmatch(p):
            out.append(f" {p} ")
            continue
        p = p.lower()
        p = _deobfuscate(p)
        words = re.findall(r"[^\W_]+|[^\w\s]", p)
        res = []
        for w in words:
            w = _move_tone(w)
            if expand_abbrev and w in ABBREV:
                res.append(ABBREV[w])
            else:
                res.append(w)
        out.append(" ".join(res))
    return re.sub(r"\s+", " ", " ".join(out)).strip()


if __name__ == "__main__":
    for s in ["Chúc mừng bạn trúng thưởng 50tr, ck phí qua stk <ACCOUNT> nhé!!!",
              "Hoà bình, thuỷ lợi, khoẻ", "T.A.I K.H.O.A.N cua ban bi kh0a, dang nhap <URL> ngayyyyy",
              "KM v1p: tang 100% gia tri the nap"]:
        print(s, "->", normalize(s))
