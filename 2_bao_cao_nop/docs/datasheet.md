# Thẻ dữ liệu (Datasheet) — Bộ tin nhắn lừa đảo tiếng Việt

*Theo khung "Datasheets for Datasets" (Gebru và cộng sự, 2021). Các số liệu được điền tự động bởi
`1_ma_nguon/partD/make_tex_tables.py` từ dữ liệu và kết quả thật; ô "……" là số liệu chưa có.*

## 1. Động cơ
- **Mục đích:** huấn luyện và đánh giá bộ phân loại ba lớp (hợp lệ, quảng cáo rác, lừa đảo) cho tin nhắn
  tiếng Việt; đo khả năng chống trôi khái niệm theo thời gian (kịch bản lừa đảo thay đổi).
- **Người tạo:** nhóm sinh viên Văn Đức Trình (232631057), Phạm Quang Huy (232631009),
  Vi Minh Quang (232631044) — Bài tập lớn môn Học máy cơ bản, Đề tài 2.
- **Tài trợ:** không có.

## 2. Thành phần
- **Đơn vị dữ liệu:** một tin nhắn văn bản (SMS hoặc tin nhắn ứng dụng OTT) đã ẩn danh hóa.
- **Số lượng:** 3039 tin — hợp lệ 890, quảng cáo rác 1419, lừa đảo 730.
- **Theo nguồn:** hf_vietnamese_sms: 2991, tinh_nguyen_vien: 39, bao_chi: 9.
- **Khoảng thời gian:** 2021-02-05 – 2026-11-30.
- **Các trường:**

  | Trường | Ý nghĩa |
  |---|---|
  | `id` | mã tin nhắn do nhóm đặt |
  | `text` | nội dung tin nhắn, thông tin cá nhân đã thay bằng thẻ |
  | `label` | `hop_le`, `quang_cao` hoặc `lua_dao` |
  | `date` | ngày nhận tin hoặc ngày bài báo công bố |
  | `source` | `canh_bao_co_quan`, `bao_chi` hoặc `tinh_nguyen_vien` |
  | `double_labeled` | `True` nếu tin được hai người gán nhãn độc lập |

- **Thông tin nhạy cảm:** số điện thoại, số tài khoản/thẻ, căn cước, mã OTP/mã giao dịch, số tiền, đường dẫn,
  email, họ tên đã được thay bằng `<PHONE> <ACCOUNT> <ID> <CODE> <MONEY> <URL> <EMAIL> <NAME>`, sau đó
  rà soát thủ công các tin bị gắn cờ `needs_review`.
- **Lệch mẫu đã biết:** ngày trong bộ nền là theo đợt thu thập (hai tuần cuối chỉ có tin hợp lệ), nên tập
  kiểm tra theo thời gian chủ yếu gồm tin nhóm tự thu; tin lừa đảo lấy từ bản tin cảnh báo và báo chí là các
  kịch bản *đã bị phát hiện công khai*; tin tình nguyện viên đóng góp lệch về nhóm tuổi sinh viên.

## 3. Quy trình thu thập
- **Nguồn:** (1) **bộ nền** — bộ SMS tiếng Việt công khai của Tran và cộng sự (2026, *IEEE Access*),
  <https://huggingface.co/datasets/trannguyenthaituan/vietnamese_sms_dataset>, giấy phép **CC BY 4.0**:
  tin thật, người gửi đã đồng ý, đã che thông tin cá nhân; nhóm bỏ tin trùng nguyên văn, chạy lại công cụ che
  của nhóm và **gán lại toàn bộ** từ 2 nhãn gốc sang 3 lớp; (2) tình nguyện viên tự chọn tin trong điện thoại
  của mình, có ký phiếu đồng ý (`phieu_dong_y.md`); (3) báo chí và bản tin cảnh báo công khai trích nguyên văn
  tin nhắn (kể cả chép lại từ ảnh chụp màn hình, có ghi đường dẫn bài).
- **Giấy phép phần dữ liệu nền:** CC BY 4.0 — được phân phối lại phiên bản đã sửa, kèm ghi nguồn và nêu rõ
  các thay đổi (bỏ trùng, che lại, gán lại 3 lớp).
- **Tuân thủ:** chỉ chép văn bản tin nhắn đã công bố công khai; tôn trọng điều khoản sử dụng, `robots.txt`
  và giới hạn tần suất truy cập của trang nguồn; **không truy cập** đường dẫn nằm trong tin nhắn.
- **Ẩn danh trước khi lưu:** `1_ma_nguon/partD/anonymize.py`; dữ liệu thô chưa ẩn danh chỉ nằm trên máy người
  thu thập (`data/raw/`, loại khỏi Git) và không bao giờ được đưa lên kho.

## 4. Gán nhãn
- **Hướng dẫn:** `huong_dan_gan_nhan.md` (phiên bản 1.1; bản 1.0 dùng cho đợt gán kép 1) — định nghĩa, dấu hiệu, quy tắc ca khó, ví dụ.
- **Gán nhãn kép:** 536 tin (20,0% số tin khác nhau) do hai người gán độc lập, lấy mẫu phân tầng theo nguồn
  (đợt 1: 526 tin bộ nền; đợt 2: 10 tin tự thu).
- **Mức đồng thuận:** đợt 1 Cohen's κ = 0,671, khoảng tin cậy 95% (bootstrap) [0,615; 0,726]; đợt 2 hai người
  đồng ý 10/10 tin nhưng cả 10 tin cùng một lớp nên κ không xác định; gộp hai đợt κ = 0,683.
- **Phân xử:** tin bất đồng do người thứ ba quyết định nhãn cuối.

## 5. Tiền xử lý
Chuẩn hóa Unicode NFC, chuẩn hóa vị trí dấu thanh (hoà → hòa), khử biến thể chính tả cố ý
(t.a.i k.h.o.a.n → tai khoan, kh0a → khoa), mở rộng từ viết tắt — `1_ma_nguon/partD/text_norm.py`.

## 6. Sử dụng
- **Phù hợp:** học tập và nghiên cứu về phân loại văn bản, hiệu chuẩn xác suất, quyết định nhạy chi phí.
- **Không phù hợp:** suy luận về cá nhân; triển khai chặn tin nhắn thực tế khi chưa đánh giá thêm.

## 7. Phân phối và bảo trì
Bản đã ẩn danh được công bố trong kho GitHub công khai của nhóm (https://github.com/PhamQuangHuy05/BaiTapLon)
để kiểm tra và tái lập; phần dữ liệu nền giữ giấy phép CC BY 4.0 của tác giả gốc (ghi nguồn, nêu rõ thay đổi:
che lại thông tin, gán lại 3 lớp). Dữ liệu thô chưa ẩn danh chỉ nằm trên máy người thu thập. Người đóng góp
có thể yêu cầu rút tin; tin sẽ bị xóa ở phiên bản tiếp theo của kho.
