# Đề tài 2 — Hồi quy logistic, GLM và hiệu chuẩn xác suất
### Ứng dụng: phát hiện tin nhắn lừa đảo tiếng Việt

Bài tập lớn môn Học máy cơ bản (TS. Phạm Văn Khánh). Mọi thuật toán của Phần A được cài
đặt từ đầu bằng NumPy (không dùng hàm huấn luyện dựng sẵn) và đối chiếu với thư viện chuẩn.

## Cấu trúc

```
src/logreg/            Phần A — thư viện tự cài đặt
  utils.py             sigmoid, log-sum-exp, softmax ổn định số
  logistic.py          logistic nhị phân (Newton/IRLS), softmax đa lớp (GD + Armijo; L-BFGS để đối chiếu)
  glm.py               khung GLM liên kết chính tắc: Bernoulli, Poisson, Gauss — MỘT thủ tục IRLS chung
  calibration.py       Platt, đẳng trương (PAVA), temperature scaling, ECE, Brier, phân rã Murphy
  decision.py          ngưỡng Bayes theo chi phí, điều chỉnh tỷ lệ lớp (B.6), EM ước lượng tỷ lệ lớp
tests/test_partA.py    kiểm tra gradient/Hessian bằng sai phân hữu hạn + đối chiếu sklearn/statsmodels/SciPy
partA/compare_with_libs.py   bảng đối chiếu (results/partA_compare.md) + hình hội tụ
partC/c1..c5_*.py      Phần C — bài tập thực nghiệm (hình ở ../2_bao_cao_nop/report/figures, số ở results/)
partD/                 Phần D — pipeline ứng dụng
  anonymize.py         che PII tự động (+ cờ rà soát thủ công)
  text_norm.py         NFC, chuẩn hóa dấu thanh, biến thể chính tả cố ý, từ viết tắt
  labeling.py          tạo mẫu gán nhãn kép, Cohen's kappa (+KTC), phân xử, gộp nhãn
  train_eval.py        TF-IDF; LR-softmax (Phần A) vs Naive Bayes vs SVM; hiệu chuẩn; quyết định
                       theo chi phí; đánh giá trên tin mới nhất; điều chỉnh tỷ lệ lớp
  demo.py              phân loại một tin nhắn bằng mô hình cuối: che thông tin, xác suất đã hiệu
                       chuẩn, chi phí kỳ vọng, quyết định Bayes, dấu hiệu chính
  make_demo_data.py    dữ liệu DEMO tổng hợp chỉ để kiểm tra pipeline (KHÔNG dùng làm kết quả)
data/, results/        dữ liệu và kết quả số
```

Báo cáo LaTeX và tài liệu (datasheet, model card, hướng dẫn gán nhãn, phiếu đồng ý) nằm ở
thư mục bên cạnh: `../2_bao_cao_nop/report/` và `../2_bao_cao_nop/docs/`. Các script tự lưu
hình vào `../2_bao_cao_nop/report/figures/`.

## Cài đặt và tái lập

Mở **thư mục `1_ma_nguon`** trong VS Code (File → Open Folder), rồi chạy trong terminal:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
.\run_all.ps1 -Demo
```

Trên **macOS / Linux** chỉ cần một lệnh (tự tạo `.venv` và cài thư viện nếu chưa có):

```bash
./run_all.sh --demo
```

(lần đầu có thể cần `chmod +x run_all.sh`; bỏ `--demo` để không chạy dữ liệu demo.)

Python 3.12; phiên bản thư viện cố định trong `requirements.txt`; mọi script cố định hạt giống
ngẫu nhiên; kết quả ngẫu nhiên báo cáo dạng trung bình ± độ lệch chuẩn qua 5 hạt giống/5 phần gập.

## Demo: phân loại tin nhắn

```powershell
.\.venv\Scripts\python.exe partD\demo.py                # gõ tin nhắn, Enter để phân loại, dòng trống để thoát
.\.venv\Scripts\python.exe partD\demo.py --test 6       # 6 tin ngẫu nhiên của tập kiểm tra, so với nhãn thật
.\.venv\Scripts\python.exe partD\demo.py --pi 0.02      # điều chỉnh cho tỷ lệ lừa đảo 2% lúc triển khai (B.6)
.\.venv\Scripts\python.exe partD\demo.py --text "..."   # phân loại một tin
```

Lần chạy đầu huấn luyện lại mô hình cuối đúng như `train_eval.py` (vài giây) và lưu tạm vào
`results/demo_model.pkl` (không đưa lên git).

## Bài C.2 (bảng của giảng viên)

Lưu bảng 20 xác suất của giảng viên vào `data/c2_table.csv` (hai cột `p,y`, xem mẫu `data/c2_table_MAU.csv`),
rồi chạy `python partC/c2_calibration_table.py`: bảng, số liệu và hình C.2 trong báo cáo tự cập nhật
(`../2_bao_cao_nop/report/generated/C2.tex`). Khi chưa có tệp, script dùng bảng minh họa và báo cáo hiện ô đỏ.

## Quy trình dữ liệu Phần D (nhóm tự thực hiện)

Chi tiết và phân công: `../2_bao_cao_nop/docs/ke_hoach_thu_thap.md`.

1. **Dữ liệu nền (đã làm):** bộ SMS tiếng Việt công khai
   [trannguyenthaituan/vietnamese_sms_dataset](https://huggingface.co/datasets/trannguyenthaituan/vietnamese_sms_dataset)
   (CC BY 4.0) tải vào `data/raw/hf_vietnamese_sms/`; `python partD/import_hf.py --keep-duplicates` (giữ 362 bản trùng nguyên văn), che thông tin
   cá nhân, thêm nhãn gợi ý `goi_y` → `data/raw_anon.csv` (2.991 bản ghi, 2.629 nội dung khác nhau).
   Máy khác muốn có bản gốc (kèm trang giới thiệu `README.md` có mục Đạo đức nghiên cứu, Trích dẫn) thì chạy
   `python partD/import_hf.py --download-only` — script tự tải từ link Hugging Face trên về `data/raw/hf_vietnamese_sms/`.
2. **Tin nhóm tự thu thập** (hiện có 48 tin của Huy) vào `data/raw/nhom_thu_thap_<Ten>.xlsx`
   (mẫu `data/mau_nhom_thu_thap.xlsx`; cột `id` để trống thì máy tự đánh số), tình nguyện viên **có phiếu đồng ý** (`../2_bao_cao_nop/docs/phieu_dong_y.md`);
   không mở đường dẫn trong tin. Ghép và che: `python partD/import_hf.py --keep-duplicates --append data/raw/nhom_thu_thap_<Ten>.xlsx`,
   soát tay các dòng `needs_review=True`. Thư mục `data/raw/` bị loại khỏi Git.
3. **Gán nhãn** theo `../2_bao_cao_nop/docs/huong_dan_gan_nhan.md`. Đợt 1 (bộ nền) đã chia sẵn trong
   `data/labeling/`: `double_A.xlsx`, `double_B.xlsx` (20%, gán độc lập), `single_<Ten>.xlsx` (cột `nguoi_gan`).
   Đợt 2 (tin tự thu, đã làm): `python partD/labeling.py sample data/raw_anon.csv --outdir data/labeling_nhom --skip data/labeling --skip-labeled data/messages.csv`.
   Sau đó:
   `python partD/labeling.py kappa data/labeling/double_A.xlsx data/labeling/double_B.xlsx data/labeling_nhom/double_A.xlsx data/labeling_nhom/double_B.xlsx`
   → người thứ ba điền cột `final` trong mỗi `disagreements.xlsx` →
   `python partD/labeling.py merge data/raw_anon.csv data/labeling data/labeling_nhom --fill-duplicates` → `data/messages.csv`
   (bản trùng nguyên văn nhận nhãn của tin cùng nội dung).
4. `.\run_all.ps1` → chạy mô hình (`results/partD_real.json`, `results/partD_errors_real.csv`,
   hình `D_eval_real.pdf`) và tự sinh bảng LaTeX vào `../2_bao_cao_nop/report/generated/`, cùng
   `../2_bao_cao_nop/docs/datasheet.md`, `model_card.md` (điền số từ mẫu trong `partD/templates/`).
   Mặc định tập kiểm tra là 20% tin mới nhất **của từng lớp**, bản trùng luôn cùng một phía (`--split`).

## Báo cáo

Nén thư mục `../2_bao_cao_nop/report/` thành .zip → Overleaf → *New Project → Upload Project* → biên dịch bằng
**pdfLaTeX** (mặc định). Các chỗ cần nhóm điền được tô đỏ bằng lệnh `\TODO{...}`.
