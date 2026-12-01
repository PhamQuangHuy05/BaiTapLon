"""Sinh BỘ DỮ LIỆU DEMO TỔNG HỢP để kiểm tra pipeline Phần D chạy đầu–cuối.

!!! KHÔNG phải dữ liệu thật, KHÔNG dùng số liệu này trong báo cáo kết quả Phần D.
Các tin được ghép từ mẫu câu do nhóm tự viết, đã ở dạng ẩn danh (thẻ <PHONE>,
<URL>, ...). Có mô phỏng trôi khái niệm: một số kịch bản lừa đảo chỉ xuất hiện
ở các tháng cuối; có 4% nhiễu nhãn và các tin hợp lệ "giống lừa đảo" (OTP thật).

Chạy: python partD/make_demo_data.py  -> data/demo_messages.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

R = np.random.default_rng(2026)
ROOT = Path(__file__).resolve().parents[1]

BANK = ["Vietcombank", "BIDV", "Techcombank", "MB", "ACB", "VPBank", "Agribank"]
SHOP = ["Shopee", "Lazada", "Tiki", "Điện Máy Xanh", "Highlands", "Pharmacity", "FPT Shop"]
CARRIER = ["Viettel", "Vinaphone", "Mobifone"]

SCAM_EARLY = [
    "Chúc mừng quý khách đã trúng thưởng {m} từ chương trình tri ân {s}. Vui lòng truy cập <URL> và nộp phí <MONEY> để nhận giải",
    "{b} thông báo tài khoản của quý khách bị tạm khóa do đăng nhập bất thường. Xác minh ngay tại <URL> để tránh bị khóa vĩnh viễn",
    "Con đang cấp cứu ở bệnh viện, mẹ chuyển gấp <MONEY> vào stk <ACCOUNT> giúp con, đừng gọi điện con đang không nghe được",
    "Bạn được nhận việc làm thêm online, hoa hồng {p}% mỗi đơn, thu nhập <MONEY>/ngày. Nhắn zalo <PHONE> để nhận nhiệm vụ",
    "Cục thuế thông báo bạn có khoản hoàn thuế <MONEY>. Cung cấp số căn cước và mã OTP qua <URL> để nhận tiền",
    "Đơn hàng của bạn bị giữ tại kho do sai địa chỉ, thanh toán phí <MONEY> tại <URL> trong 24h nếu không đơn sẽ bị hủy",
]
SCAM_LATE = [  # trôi khái niệm: kịch bản mới xuất hiện ở các tháng cuối
    "Tài khoản định danh điện tử VNeID của bạn sắp hết hạn, cập nhật sinh trắc học tại <URL> để không bị gián đoạn",
    "Điện lực thông báo: hộ gia đình nợ tiền điện <MONEY>, sẽ cắt điện trong 2 giờ. Liên hệ <PHONE> để thanh toán",
    "Bạn có bưu phẩm từ nước ngoài chứa tài liệu vi phạm, cơ quan điều tra yêu cầu liên hệ <PHONE> ngay để làm rõ",
    "Ứng dụng đầu tư tiền số lợi nhuận {p}% mỗi tuần, cam kết không lỗ, tải app tại <URL> nhận thưởng <MONEY>",
]
ADS = [
    "{s} siêu sale cuối tuần giảm đến {p}% toàn bộ sản phẩm, mua ngay tại <URL>",
    "{c} ưu đãi: đăng ký gói cước data 4G chỉ <MONEY>/tháng, soạn DK gửi 191. Từ chối nhận tin soạn TC gửi 9241",
    "Khai trương chi nhánh mới, tặng voucher <MONEY> cho 100 khách đầu tiên. Hotline <PHONE>",
    "Vay tiêu dùng lãi suất ưu đãi {p}%/năm, giải ngân trong ngày, chỉ cần căn cước. Gọi <PHONE>",
    "Bất động sản ven biển giá chỉ từ <MONEY>, sổ hồng lâu dài, chiết khấu {p}%. Liên hệ <PHONE> để xem dự án",
    "Học tiếng Anh giao tiếp cấp tốc, giảm {p}% học phí khi đăng ký trong tuần này tại <URL>",
]
LEGIT = [
    "Mã OTP của bạn là <CODE>. Tuyệt đối không cung cấp mã này cho bất kỳ ai, kể cả nhân viên {b}",
    "TK <ACCOUNT> {b} +<MONEY> lúc 10:2{d}. SD: <MONEY>. ND: chuyen tien an trua",
    "Mẹ ơi tối nay con về muộn, mẹ đừng chờ cơm nhé",
    "Đơn hàng {s} của bạn đã được giao thành công. Cảm ơn bạn đã mua sắm",
    "Lịch học môn Học máy chuyển sang phòng D{d}0{d}, sáng thứ năm nhé cả lớp",
    "Nhà mình chiều nay đi ăn lẩu không, 6h tập trung ở cổng nhé",
    "{c}: thuê bao của quý khách đã được cộng <MONEY> vào tài khoản chính",
    "Xin lỗi anh, em đến trễ 10 phút do kẹt xe",
    "Ngân hàng {b} không bao giờ yêu cầu khách hàng cung cấp OTP qua điện thoại hay đường link",
    "Bạn ơi mai nộp báo cáo bài tập lớn rồi, nhớ gửi phần chứng minh cho mình trước 9h tối",
]
NOISE_WORDS = ["nhé", "ạ", "!!", "gấp", "ngay", "", "", "", "..."]


def fill(t):
    return (t.format(m=R.choice(["<MONEY>", "một xe máy SH", "iPhone 16"]), s=R.choice(SHOP),
                     b=R.choice(BANK), c=R.choice(CARRIER), p=R.integers(5, 90), d=R.integers(0, 10))
            + " " + R.choice(NOISE_WORDS)).strip()


def obfuscate(t):
    # biến thể chính tả cố ý: bỏ dấu hoặc chèn dấu chấm giữa chữ
    if R.random() < 0.25:
        import unicodedata
        t = "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")
        t = t.replace("đ", "d").replace("Đ", "D")
    if R.random() < 0.1:
        t = t.replace("tài khoản", "t.à.i k.h.o.ả.n").replace("tai khoan", "t.a.i k.h.o.a.n")
    return t


rows = []
start = pd.Timestamp("2025-06-01")
for i in range(1500):
    day = int(R.integers(0, 365))
    date = start + pd.Timedelta(days=day)
    late = day > 270
    u = R.random()
    if u < 0.30:
        pool = SCAM_EARLY + (SCAM_LATE if late else [])
        label = "lua_dao"
    elif u < 0.55:
        pool, label = ADS, "quang_cao"
    else:
        pool, label = LEGIT, "hop_le"
    text = obfuscate(fill(R.choice(pool))) if label != "hop_le" else fill(R.choice(pool))
    if R.random() < 0.04:  # nhiễu nhãn
        label = R.choice(["hop_le", "quang_cao", "lua_dao"])
    rows.append(dict(id=f"demo{i:05d}", text=text, label=label, date=date.date().isoformat(),
                     source=R.choice(["canh_bao_co_quan", "bao_chi", "tinh_nguyen_vien"])))
df = pd.DataFrame(rows).sort_values("date")
out = ROOT / "data" / "demo_messages.csv"
out.parent.mkdir(exist_ok=True)
df.to_csv(out, index=False, encoding="utf-8")
print(df.label.value_counts(), "\n->", out)
