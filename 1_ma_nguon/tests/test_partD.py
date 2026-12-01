"""Kiem Thu Cong Cu Phan D: Che Thong Tin Ca Nhan, Chuan Hoa Tieng Viet, Cohen's kappa."""
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "partD"))
from anonymize import anonymize  # noqa: E402
from labeling import LABELS, cohen_kappa  # noqa: E402
from text_norm import normalize  # noqa: E402


@pytest.mark.parametrize("raw,must_have,must_not", [
    ("Goi ngay 0912 345 678 de nhan qua", "<PHONE>", "0912"),
    ("Lien he +84 98 765 4321", "<PHONE>", "765"),
    ("Chuyen 5.000.000d vao STK 0123456789012", "<ACCOUNT>", "0123456789012"),
    ("Chuyen 5.000.000d ngay", "<MONEY>", "5.000.000"),
    ("Nhan 500k tai day", "<MONEY>", "500k"),
    ("Truy cap http://vcb-xacminh.top/login ngay", "<URL>", "vcb-xacminh"),
    ("Vao bit.ly/abc123 nhe", "<URL>", "bit.ly"),
    ("Email thuong@gmail.com", "<EMAIL>", "thuong@"),
    ("CCCD 001203004567 het han", "<ID>", "001203004567"),
    ("Ma OTP: 834512 cua ban", "<CODE>", "834512"),
    ("Anh Nguyen Van An oi", "<NAME>", "Nguyen"),
    ("Tong dai 1900 1234", "<PHONE>", "1900"),
])
def test_anonymize_masks_pii(raw, must_have, must_not):
    out, _ = anonymize(raw)
    assert must_have in out and must_not not in out


def test_anonymize_flags_unmasked_name():
    _, flag = anonymize("Gui Tran Thi Mai Lan nhe")
    assert flag


def test_normalize_tone_and_nfc():
    import unicodedata
    nfd = unicodedata.normalize("NFD", "Hoà bình thuỷ lợi khoẻ")
    assert normalize(nfd) == "hòa bình thủy lợi khỏe"
    assert normalize("quý khách") == "quý khách"       # 'qu' giữ dấu trên y


def test_normalize_obfuscation_and_abbrev():
    assert "tai khoan" in normalize("t.a.i k.h.o.a.n")
    assert "khoa" in normalize("bi kh0a")
    assert "50tr" in normalize("trung 50tr")          # số + đơn vị không bị đổi
    assert "chuyển khoản" in normalize("ck ngay")
    assert normalize("<URL>") == "<URL>"


def test_cohen_kappa_matches_sklearn():
    r = np.random.default_rng(0)
    a = r.choice(LABELS, 300)
    b = np.where(r.random(300) < 0.8, a, r.choice(LABELS, 300))
    k, po, pe, M = cohen_kappa(a, b)
    assert abs(k - cohen_kappa_score(a, b)) < 1e-12
    assert M.sum() == 300 and abs(po - np.mean(a == b)) < 1e-12
