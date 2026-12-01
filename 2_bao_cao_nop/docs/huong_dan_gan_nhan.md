# Hướng dẫn gán nhãn tin nhắn (phiên bản 1.0)

Mỗi tin nhắn được gán **đúng một** trong ba nhãn. Người gán nhãn làm việc **độc lập**,
không trao đổi trong lúc gán; chỉ nhìn thấy văn bản đã ẩn danh (không thấy nguồn).

## 1. Định nghĩa

| Nhãn | Định nghĩa | Dấu hiệu thường gặp |
|---|---|---|
| `lua_dao` | Tin nhằm **chiếm đoạt tiền, tài khoản hoặc thông tin** của người nhận bằng cách giả mạo, đe dọa hoặc hứa hẹn không có thật. | Giả danh ngân hàng/cơ quan nhà nước/người thân; yêu cầu chuyển tiền, nộp "phí nhận thưởng"; yêu cầu cung cấp OTP, mật khẩu, căn cước; đường dẫn lạ để "xác minh"; tạo áp lực thời gian ("trong 2 giờ", "bị khóa vĩnh viễn"); việc nhẹ lương cao, đầu tư cam kết lãi. |
| `quang_cao` | Tin **tiếp thị hàng hóa/dịch vụ có thật**, gửi hàng loạt, người nhận không chủ động yêu cầu; không nhằm chiếm đoạt. | Khuyến mãi, gói cước, vay tiêu dùng của đơn vị có tên rõ ràng, bất động sản, khóa học; thường có cú pháp từ chối nhận tin. |
| `hop_le` | Tin **giao dịch hoặc cá nhân** mà người nhận mong đợi hoặc liên quan trực tiếp. | OTP do chính người dùng yêu cầu (KHÔNG đòi gửi lại mã), biến động số dư, thông báo giao hàng, tin nhắn gia đình/bạn bè/lớp học. |

## 2. Quy tắc phân định ca khó

1. **Có yêu cầu cung cấp OTP / mật khẩu / chuyển tiền cho bên thứ ba → `lua_dao`**, kể cả khi tin
   trông giống tin ngân hàng.
2. Tin OTP **cảnh báo** "không cung cấp mã cho ai" và không có đường dẫn → `hop_le`.
3. Quảng cáo vay tiền **"không cần thẩm định, chỉ cần CCCD, nhận tiền ngay, phí trước"** → `lua_dao`;
   vay tiêu dùng có tên đơn vị, lãi suất công bố → `quang_cao`.
4. "Việc làm online, hoa hồng mỗi đơn, nhận nhiệm vụ qua Zalo/Telegram" → `lua_dao`.
5. Không đủ thông tin để quyết định → chọn nhãn khả dĩ nhất và ghi `uncertain=1` ở cột ghi chú.

## 3. Ví dụ (đã ẩn danh)

- `lua_dao`: "Vietcombank thông báo tài khoản của quý khách bị tạm khóa. Xác minh tại <URL>"
- `lua_dao`: "Con đang cấp cứu, mẹ chuyển gấp <MONEY> vào stk <ACCOUNT>"
- `quang_cao`: "Viettel ưu đãi gói data <MONEY>/tháng, soạn DK gửi 191. Từ chối nhận tin soạn TC gửi 9241"
- `hop_le`: "Mã OTP của bạn là <CODE>. Không cung cấp mã này cho bất kỳ ai"
- `hop_le`: "Lịch học môn Học máy chuyển sang phòng D303 sáng thứ năm"

## 4. Quy trình phân xử

1. ≥ 20% tin (lấy mẫu phân tầng theo nguồn) được hai người A, B gán độc lập (`partD/labeling.py sample`).
2. Tính Cohen's κ và khoảng tin cậy bootstrap (`partD/labeling.py kappa`). Mục tiêu κ ≥ 0,8;
   nếu κ < 0,7: họp thống nhất, sửa hướng dẫn (tăng phiên bản), gán lại một lô mới.
3. Các tin bất đồng do **người thứ ba** quyết định nhãn cuối (cột `final`), ghi lý do ngắn.
4. Ghi lại các quy tắc mới phát sinh vào mục 2 của tài liệu này.
