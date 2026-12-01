# Kế hoạch thu thập dữ liệu Phần D (≥ 3.000 tin)

## Vì sao không lấy tự động từ báo chí được

Ngày 01/12/2026 nhóm đã cho máy đọc 35 bài báo và trang cảnh báo của ngân hàng, công an, điện lực.
Kết quả: **chỉ được 9 tin, phần lớn bị cắt dở**. Lý do:
- Phần lớn bài viết chỉ **mô tả lại** kịch bản lừa đảo, không trích nguyên văn tin nhắn.
- Tin nhắn thật thường nằm trong **ảnh chụp màn hình**, máy không đọc được mà người thì đọc được.
- Một số trang chặn truy cập tự động (403) hoặc tải nội dung bằng JavaScript.

Bộ dữ liệu SMS công khai gần nhất (6.599 tin Viettel/Vinaphone, 2017) **không công bố toàn bộ**:
kho GitHub của tác giả chỉ có một tệp mẫu khoảng 1 KB. Bộ ViSpamDetectionv2 trên Hugging Face
là **bình luận sản phẩm**, không phải tin nhắn, và không ghi giấy phép.

9 tin đã thu nằm ở `data/raw/seed_bao_chi.csv` (có đường dẫn nguồn; cột `partial=1` là tin bị cắt,
cần mở bài gốc chép đủ).

## Cách thu thực tế: mỗi thành viên ~1.000 tin

| Lớp | Nguồn dễ nhất | Ước lượng |
|---|---|---|
| `hop_le` | Hộp thư SMS/Zalo **của chính mình**: OTP, biến động số dư, giao hàng, tin gia đình, lớp học | rất nhiều, mỗi người vài trăm |
| `quang_cao` | Tin quảng cáo từ nhà mạng, cửa hàng, vay tiêu dùng trong máy mình | mỗi người 200–500 |
| `lua_dao` | (1) Tin lừa đảo trong máy mình và người thân **có phiếu đồng ý**; (2) **chép tay** tin trong ảnh chụp màn hình ở các bài báo cảnh báo (ghi URL bài); (3) nhóm cộng đồng cảnh báo lừa đảo có chia sẻ ảnh tin nhắn | khó nhất, nhắm ≥ 600 tin cả nhóm |

Tin trong máy của chính mình: người đóng góp là thành viên nhóm, vẫn ký phiếu đồng ý cho thống nhất.

## Quy trình mỗi tin

1. Chép văn bản tin vào `data/raw/raw.csv` với các cột `id,text,date,source,url`
   (`source` ∈ `tinh_nguyen_vien`, `bao_chi`, `canh_bao_co_quan`; `date` là ngày nhận hoặc ngày bài báo).
2. **Không mở** đường dẫn trong tin.
3. Cuối mỗi ngày chạy `python partD/anonymize.py data/raw/raw.csv data/raw_anon.csv`,
   soát tay các dòng `needs_review`, rồi xóa tệp thô.
4. Đủ số lượng → làm theo các bước gán nhãn kép trong `README.md`.

## Mốc

| Mốc | Số tin cả nhóm |
|---|---|
| Cuối ngày 2 | 1.000 |
| Cuối ngày 4 | 2.000 |
| Cuối ngày 6 | ≥ 3.000, bắt đầu gán nhãn kép |
