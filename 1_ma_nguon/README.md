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

## Bài C.2 (bảng của giảng viên)

Lưu bảng 20 xác suất của giảng viên vào `data/c2_table.csv` (hai cột `p,y`, xem mẫu `data/c2_table_MAU.csv`),
rồi chạy `python partC/c2_calibration_table.py`: bảng, số liệu và hình C.2 trong báo cáo tự cập nhật
(`../2_bao_cao_nop/report/generated/C2.tex`). Khi chưa có tệp, script dùng bảng minh họa và báo cáo hiện ô đỏ.

## Quy trình dữ liệu Phần D (nhóm tự thực hiện)

1. Thu thập tin (≥ 3.000; ba lớp) từ bản tin cảnh báo công khai, báo chí, tình nguyện viên
   **có phiếu đồng ý** (`../2_bao_cao_nop/docs/phieu_dong_y.md`) vào `data/raw/raw.csv` (cột `id,text,date,source`).
   Không mở các đường dẫn trong tin nhắn. Thư mục `data/raw/` bị loại khỏi Git.
2. Ẩn danh **trước khi lưu**: `python partD/anonymize.py data/raw/raw.csv data/raw_anon.csv`,
   rà soát thủ công các dòng `needs_review=True`, rồi xóa bản thô.
3. Gán nhãn kép ≥ 20%: `python partD/labeling.py sample data/raw_anon.csv` → hai người điền
   `data/labeling/double_A.csv`, `double_B.csv` độc lập theo `../2_bao_cao_nop/docs/huong_dan_gan_nhan.md`;
   `python partD/labeling.py kappa data/labeling/double_A.csv data/labeling/double_B.csv`;
   người thứ ba phân xử `disagreements.csv`; một người gán `single.csv`;
   `python partD/labeling.py merge data/raw_anon.csv data/labeling/single.csv data/labeling/disagreements.csv`.
4. `.\run_all.ps1` → chạy mô hình (`results/partD_real.json`, `results/partD_errors_real.csv`,
   hình `D_eval_real.pdf`) và tự sinh bảng LaTeX vào `../2_bao_cao_nop/report/generated/`.
   Điền nhận xét vào báo cáo, `docs/datasheet.md`, `docs/model_card.md`.

## Báo cáo

Nén thư mục `../2_bao_cao_nop/report/` thành .zip → Overleaf → *New Project → Upload Project* → biên dịch bằng
**pdfLaTeX** (mặc định). Các chỗ cần nhóm điền được tô đỏ bằng lệnh `\TODO{...}`.
