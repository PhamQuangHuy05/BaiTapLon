# Thẻ mô hình (Model card) — Bộ phát hiện tin nhắn lừa đảo tiếng Việt

*Theo khung "Model Cards for Model Reporting" (Mitchell và cộng sự, 2019). Các số liệu được điền tự động bởi
`1_ma_nguon/partD/make_tex_tables.py` từ `1_ma_nguon/results/partD_real.json`; ô "……" là số liệu chưa có.*

## 1. Chi tiết mô hình
- **Loại mô hình:** hồi quy logistic đa lớp (softmax) chính quy hóa L2, **cài đặt từ đầu** bằng NumPy
  (`1_ma_nguon/src/logreg/logistic.py`, hạ gradient với tìm bước Armijo).
- **Đặc trưng:** TF-IDF theo n-gram từ (1–2, giữ thẻ `<URL>`, `<MONEY>`… làm token) và n-gram ký tự (2–5).
- **Hiệu chuẩn:** temperature scaling tự cài đặt, khớp trên khối dữ liệu hiệu chuẩn riêng.
- **Quyết định:** quy tắc Bayes theo ma trận chi phí (bỏ lọt tin lừa đảo chi phí 20; báo nhầm tin hợp lệ là lừa
  đảo chi phí 5).
- **Siêu tham số:** λ = 0,1 (chọn bằng kiểm định chéo gốc thời gian 5 phần gập), nhiệt độ T = 0,80.
- **Mô hình so sánh:** Naive Bayes đa thức, SVM tuyến tính (scikit-learn).
- **Nhóm phát triển:** Văn Đức Trình, Phạm Quang Huy, Vi Minh Quang — 12/2026.

## 2. Mục đích sử dụng
- **Dự kiến:** công cụ hỗ trợ cảnh báo tin nhắn đáng ngờ; minh họa học thuật về hiệu chuẩn xác suất và quyết
  định nhạy chi phí.
- **Ngoài phạm vi:** tự động chặn hoặc xóa tin nhắn của người dùng; làm bằng chứng pháp lý; dùng cho ngôn ngữ
  khác tiếng Việt.

## 3. Dữ liệu
- Huấn luyện và kiểm định trên các tin cũ hơn; **kiểm tra trên 20% tin mới nhất của từng lớp** (2026-05-28 – 2026-11-30; bản trùng nguyên văn luôn cùng một phía) để đo khả
  năng chống trôi khái niệm. Chi tiết bộ dữ liệu: `datasheet.md`.

## 4. Chỉ số (tập kiểm tra, khoảng tin cậy 95% bằng bootstrap)

| Chỉ số | Giá trị |
|---|---|
| F1 macro | 0,837 [0,806; 0,866] |
| Recall lớp lừa đảo tại tỷ lệ báo động giả 1% | 0,510 [0,167; 0,699] |
| ECE (top-label, 15 thùng) | 0,028 trước, 0,037 sau hiệu chuẩn |
| Chi phí kỳ vọng | 1,393 (argmax) / 0,974 (quyết định Bayes) |

Bảng so sánh đầy đủ với Naive Bayes và SVM: báo cáo, Bảng D (`tab:D-main`). Trên 17 tin lừa đảo nhóm tự thu
(08–11/2026, mới hơn mọi tin huấn luyện) mô hình phát hiện đúng 16 tin; tin bỏ lọt là quảng cáo cờ bạc.
Lỗi thường gặp: cảnh báo nhầm tin giao dịch thật có đường dẫn; bỏ lọt kịch bản lừa đảo không có đường dẫn
("chuyển nhầm tiền", đọc mã xác thực qua điện thoại).

## 5. Cân nhắc đạo đức và giới hạn
- **Báo động giả** có thể khiến người dùng bỏ qua tin OTP hoặc thông báo giao dịch thật → được tính chi phí
  riêng trong ma trận chi phí.
- **Trôi khái niệm:** kẻ gian thay đổi kịch bản nhanh → cần đánh giá và hiệu chuẩn lại định kỳ.
- **Tỷ lệ lớp thay đổi:** tỷ lệ tin lừa đảo trong hộp thư thật thấp hơn nhiều so với dữ liệu huấn luyện → điều
  chỉnh xác suất theo công thức B.6 (có thể ước lượng tỷ lệ mới bằng EM từ dữ liệu không nhãn).
- **Quyền riêng tư:** mô hình chỉ thấy văn bản đã ẩn danh; không dùng thông tin người gửi.
