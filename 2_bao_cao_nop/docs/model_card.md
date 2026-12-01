# Thẻ mô hình (Model card) — Bộ phát hiện tin nhắn lừa đảo tiếng Việt
*(theo Mitchell và cộng sự, 2019 — các số liệu ………… lấy từ `results/partD_real.json`)*

## Chi tiết mô hình
- **Loại:** hồi quy logistic đa lớp (softmax) với chính quy hóa L2, cài đặt từ đầu (`src/logreg/logistic.py`, hạ gradient + Armijo); đặc trưng TF-IDF n-gram từ (1–2) và n-gram ký tự (2–5); hiệu chuẩn bằng temperature scaling; quyết định Bayes theo ma trận chi phí.
- **Phiên bản:** 1.0 · **Ngày:** ………… · **Nhóm:** …………
- **Siêu tham số:** λ = ………… (chọn bằng kiểm định chéo gốc thời gian 5 phần gập), T = …………

## Mục đích sử dụng
- **Dự kiến:** công cụ hỗ trợ cảnh báo, minh họa học thuật.
- **Ngoài phạm vi:** tự động chặn/xóa tin nhắn của người dùng; dùng làm bằng chứng pháp lý.

## Dữ liệu
- Huấn luyện/kiểm định: tin trước ngày ………… ; kiểm tra: ………… tin **mới nhất** (từ ………… đến …………). Xem `docs/datasheet.md`.

## Chỉ số (tập kiểm tra, KTC 95% bootstrap)
| Chỉ số | Giá trị |
|---|---|
| F1 macro | ………… [……, ……] |
| Recall lớp lừa đảo tại FPR = 1% | ………… [……, ……] |
| ECE (top-label, 15 thùng) trước / sau hiệu chuẩn | ………… / ………… |
| Chi phí kỳ vọng (argmax / quyết định Bayes) | ………… / ………… |

## Cân nhắc đạo đức và giới hạn
- Báo động giả có thể khiến người dùng bỏ qua tin OTP/giao dịch thật → chi phí `C[lua_dao, hop_le] = 5`.
- Kẻ gian thay đổi kịch bản nhanh (trôi khái niệm) → cần đánh giá và hiệu chuẩn lại định kỳ; khi tỷ lệ lừa đảo lúc triển khai khác tập huấn luyện, điều chỉnh xác suất theo công thức B.6.
- Mô hình chỉ thấy văn bản đã ẩn danh; không dùng thông tin người gửi.
