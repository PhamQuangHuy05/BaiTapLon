# Kế hoạch dữ liệu Phần D (≥ 3.000 tin)

> **Kết quả thực hiện (12/2026)** — kế hoạch bên dưới là bản lập ban đầu; kết quả cuối cùng:
> - **3.039 bản ghi** có nhãn (890 hợp lệ / 1.419 quảng cáo / 730 lừa đảo): 2.991 tin bộ nền (giữ 362 bản trùng
>   nguyên văn, tức 2.629 nội dung khác nhau) + 48 tin tự thu (39 tin lừa đảo từ hộp thư của thành viên Huy,
>   9 tin trích báo chí). Tổng **2.677 nội dung khác nhau**.
> - Không thu đủ khoảng 600 tin tự thu như kế hoạch (hộp thư các thành viên ít tin mới; báo chí chủ yếu đăng
>   ảnh chụp, không trích nguyên văn). Vì vậy tập kiểm tra được lấy là **20% tin mới nhất của từng lớp**.
> - Gán nhãn: đợt 1 gán kép 526 tin, κ = 0,671, phân xử 102 tin; đợt 2 gán kép 10 tin (đồng ý 10/10, κ không
>   xác định vì một lớp). Hướng dẫn gán nhãn nâng lên bản 1.1.
> - Chi tiết: báo cáo, chương Phần D; `datasheet.md`.

## 1. Dữ liệu nền: bộ SMS tiếng Việt công khai (đã tải)

- **Nguồn:** [trannguyenthaituan/vietnamese_sms_dataset](https://huggingface.co/datasets/trannguyenthaituan/vietnamese_sms_dataset)
  trên Hugging Face, giấy phép **CC BY 4.0** (được dùng lại, bắt buộc ghi nguồn).
- **Trích dẫn:** Tran, Le, Nguyen, Nguyen, Mai (2026), *Vietnamese SMS Dataset with Quality Assurance*, IEEE Access.
- **Nội dung:** 2.991 tin SMS thật, người gửi đã đồng ý, đã được tác giả che thông tin cá nhân; 2 nhãn
  (0 = hợp lệ, 1 = rác/lừa đảo); có ngày nhận.
- **Nhóm đã xử lý** (`python partD/import_hf.py --keep-duplicates`):
  362 bản trùng nguyên văn được giữ lại (2.629 nội dung khác nhau, 2.991 bản ghi); chạy lại công cụ che của nhóm (`anonymize.py`);
  76 tin bị gắn cờ `needs_review` **đã soát tay**: 10 tin phải che thêm (họ tên kèm ngày sinh, tên chủ tài
  khoản, tên người liên hệ, địa chỉ, mã vé, phần còn lại của số điện thoại), ghi ở `data/raw/soat_tay.csv`; thêm cột `goi_y` (nhãn gợi ý 3 lớp, **chưa phải nhãn cuối**).
  Kết quả ở `1_ma_nguon/data/raw_anon.csv`.
- **Không dùng** kho `tocong282/vietnamese-fraud-detection`: không ghi giấy phép, nhãn 4 lớp do luật từ khóa
  tự sinh, có tin tổng hợp (không phải tin thật), 442 tin trùng trong tập huấn luyện và 427 tin trùng giữa
  huấn luyện/kiểm tra.

## 2. Vì sao nhóm VẪN phải tự thu thập thêm

1. 2.629 tin < 3.000 tin đề yêu cầu → cần thêm **≥ 371 tin**.
2. **Tập test phải là tin mới nhất**, nhưng ngày trong bộ gốc là theo đợt thu thập: hai tuần cuối
   (27/7–3/8/2026) có 840 tin, **toàn bộ là tin hợp lệ, không có tin rác/lừa đảo nào**.
   Nếu chỉ dùng bộ gốc, tập test không có lớp `lua_dao` → không đo được recall lừa đảo và chi phí
   (script `train_eval.py` sẽ in CẢNH BÁO).
3. Bộ gốc gộp quảng cáo và lừa đảo vào cùng nhãn 1 → cần thêm ví dụ thật cho cả ba lớp.

**Mục tiêu:** **khoảng 600 tin**, ngày nhận **sau 03/8/2026**, trong đó **≥ 150 tin lừa đảo** và
**≥ 100 tin quảng cáo**. Khi đó 20% tin mới nhất (khoảng 640 tin) gần như toàn bộ là tin nhóm tự thu → đúng yêu cầu
"đánh giá trên tin mới nhất" và đo được cả ba lớp.

| Lớp | Nguồn dễ nhất | Mỗi người |
|---|---|---|
| `hop_le` | Hộp thư SMS/Zalo của chính mình: OTP, biến động số dư, giao hàng, tin gia đình, lớp học | ~120 |
| `quang_cao` | Tin quảng cáo nhà mạng, cửa hàng, vay tiêu dùng trong máy mình | ~35 |
| `lua_dao` | Tin lừa đảo trong máy mình/người thân **có phiếu đồng ý**; chép tay tin trong ảnh chụp ở bài báo cảnh báo (ghi URL bài) | ~50 |

## 3. Quy trình cho tin tự thu thập

1. Mỗi người chép văn bản tin vào tệp riêng `1_ma_nguon/data/raw/nhom_thu_thap_<Ten>.xlsx`
   (vd. `nhom_thu_thap_Huy.xlsx`; mở tệp mẫu `data/mau_nhom_thu_thap.xlsx` bằng Excel rồi *Lưu thành* tên đó, dạng Excel .xlsx), cột `id,text,date,source,url,partial,ghi_chu`
   (`id` **để trống**, máy tự đánh số `huy_0010`, `trinh_0001`...; `source` ∈ `tinh_nguyen_vien`, `bao_chi`, `canh_bao_co_quan`;
   `date` = ngày nhận hoặc ngày đăng bài, dạng `25/11/2026` hoặc `2026-11-25`). Thư mục `data/raw/` **không** đưa lên Git.
2. **Không mở** đường dẫn trong tin.
3. Ghép với bộ nền và che thông tin cá nhân:
   `python partD/import_hf.py --keep-duplicates --append data/raw/nhom_thu_thap_Trinh.xlsx data/raw/nhom_thu_thap_Huy.xlsx data/raw/nhom_thu_thap_Quang.xlsx`
   (ghi đè `data/raw_anon.csv`; **đừng** chạy `anonymize.py` trực tiếp lên `raw_anon.csv`).
   Tệp của Huy đã có sẵn 9 tin lừa đảo trích từ báo; 7 tin `partial=1` bị cắt dở, phải mở bài gốc chép đủ hoặc xóa.
4. Soát tay mọi dòng `needs_review = True`. Chỗ cần che thêm ghi vào `1_ma_nguon/data/raw/soat_tay.csv`
   (cột `id,find,replace,ly_do`; tin đã xem mà không cần sửa thì để trống `find`) rồi chạy lại lệnh bước 3.
   **Không sửa trực tiếp `raw_anon.csv`**, vì chạy lại sẽ mất.
5. Gán nhãn theo mục 4.

## 4. Gán nhãn (đã chuẩn bị sẵn tệp cho 2.629 tin bộ nền)

| Tệp | Ai làm | Ghi chú |
|---|---|---|
| `data/labeling/double_A.xlsx` (526 tin, 20%) | **Trình** | gán độc lập, **không** có cột gợi ý |
| `data/labeling/double_B.xlsx` (cùng 526 tin) | **Quang** | gán độc lập, không xem bài của Trình |
| `data/labeling/single_<Ten>.xlsx` (2.103 tin) | Trình / Huy / Quang, mỗi người 701 tin (cột `nguoi_gan`) | có cột `goi_y` để gán nhanh, **phải đọc từng tin** |
| `data/labeling/disagreements.xlsx` | **Huy** phân xử (cột `final`) | sinh ra ở bước `kappa` |

Điền cột `label` ∈ `hop_le`, `quang_cao`, `lua_dao` theo `huong_dan_gan_nhan.md`; ca khó ghi vào `ghi_chu`.
Tin tự thu thập là **đợt 2**, chia tệp riêng (không đụng tới bài đã gán ở đợt 1):

```
python partD/labeling.py sample data/raw_anon.csv --outdir data/labeling_nhom --skip data/labeling
python partD/labeling.py kappa data/labeling/double_A.xlsx data/labeling/double_B.xlsx data/labeling_nhom/double_A.xlsx data/labeling_nhom/double_B.xlsx
python partD/labeling.py merge data/raw_anon.csv data/labeling data/labeling_nhom --fill-duplicates
python partD/train_eval.py --data data/messages.csv --tag real
```

Chạy lại `kappa` không làm mất các nhãn `final` đã phân xử. `merge` báo lỗi nếu còn tin chưa gán hoặc chưa phân xử.

## 5. Mốc

| Mốc | Việc |
|---|---|
| Ngày 1–3 | Gán kép 526 tin (Trình, Quang) + mỗi người bắt đầu 701 tin đơn; thu ~200 tin mới/người |
| Ngày 4 | Tính κ, Huy phân xử; ghép tin tự thu, soát `needs_review` |
| Ngày 5–6 | Gán nhãn tin tự thu (có 20% gán kép), `merge`, chạy `train_eval.py --tag real` |
