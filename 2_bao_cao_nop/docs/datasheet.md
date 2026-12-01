# Thẻ dữ liệu (Datasheet) — Bộ tin nhắn lừa đảo tiếng Việt
*(theo Gebru và cộng sự, 2021 — điền các mục ………… sau khi thu thập xong)*

## Động cơ
- **Mục đích tạo:** huấn luyện/đánh giá bộ phân loại 3 lớp (lừa đảo, quảng cáo rác, hợp lệ) cho tin nhắn tiếng Việt, đo trôi khái niệm theo thời gian.
- **Người tạo / tài trợ:** nhóm sinh viên ………… ; không có tài trợ.

## Thành phần
- **Đơn vị dữ liệu:** một tin nhắn văn bản (SMS/OTT) đã ẩn danh.
- **Số lượng:** ………… tin (lừa đảo …… / quảng cáo …… / hợp lệ ……). Mục tiêu ≥ 3.000.
- **Trường:** `id`, `text` (đã che PII), `label`, `date` (ngày nhận/công bố), `source` (`canh_bao_co_quan` | `bao_chi` | `tinh_nguyen_vien`), `double_labeled`.
- **Thông tin nhạy cảm:** đã che bằng thẻ `<PHONE> <ACCOUNT> <ID> <CODE> <MONEY> <URL> <EMAIL> <NAME>`; đã rà soát thủ công ………… tin bị gắn cờ `needs_review`.
- **Lệch mẫu đã biết:** tin lừa đảo lấy từ bản tin cảnh báo/báo chí là các kịch bản *đã bị phát hiện*; tin tình nguyện viên lệch về nhóm tuổi sinh viên.

## Quy trình thu thập
- **Nguồn:** (1) bản tin cảnh báo công khai của cơ quan chức năng: …………; (2) báo chí: …………; (3) tình nguyện viên có phiếu đồng ý (`docs/phieu_dong_y.md`).
- **Thời gian:** từ …………… đến ……………
- **Tuân thủ:** chỉ sao chép văn bản tin nhắn được trích dẫn công khai; tôn trọng điều khoản sử dụng và robots.txt của trang nguồn; **không truy cập** đường dẫn trong tin nhắn.

## Gán nhãn
- Hướng dẫn: `docs/huong_dan_gan_nhan.md` (phiên bản ……).
- Gán nhãn kép: ………… tin (……%), Cohen's κ = ………… (KTC 95%: [……, ……]); phân xử bởi người thứ ba.

## Tiền xử lý
- Ẩn danh: `partD/anonymize.py`; chuẩn hóa: `partD/text_norm.py` (NFC, vị trí dấu thanh, biến thể chính tả, từ viết tắt).

## Sử dụng
- **Phù hợp:** nghiên cứu học tập về phân loại văn bản, hiệu chuẩn xác suất.
- **Không phù hợp:** suy luận về cá nhân; triển khai chặn tin thực tế khi chưa đánh giá thêm.

## Phân phối và bảo trì
- Không công bố công khai; chia sẻ cho giảng viên/hội đồng. Xóa sau ngày ……………
- Liên hệ: …………
