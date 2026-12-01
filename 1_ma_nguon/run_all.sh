#!/usr/bin/env bash
# Tái lập toàn bộ kết quả trên macOS / Linux (bản tương đương run_all.ps1 cho Windows).
#   ./run_all.sh          # kiểm thử, Phần A, Phần C và Phần D trên dữ liệu thật (nếu có data/messages.csv)
#   ./run_all.sh --demo   # thêm chạy thử Phần D trên dữ liệu demo tổng hợp
# Yêu cầu: Python 3.10+ (đã thử với 3.12). Hạt giống ngẫu nhiên cố định trong từng script.
set -euo pipefail

cd "$(dirname "$0")"
DEMO=0
[[ "${1:-}" == "--demo" || "${1:-}" == "-Demo" ]] && DEMO=1

# Tìm python trong môi trường ảo (.venv); nếu chưa có thì tạo và cài thư viện
if [[ -x .venv/bin/python ]]; then
  PY=.venv/bin/python
elif [[ -x .venv/Scripts/python.exe ]]; then   # Git Bash trên Windows
  PY=.venv/Scripts/python.exe
else
  PYTHON_BIN="$(command -v python3 || command -v python)"
  "$PYTHON_BIN" -m venv .venv
  PY=.venv/bin/python
  [[ -x "$PY" ]] || PY=.venv/Scripts/python.exe
  "$PY" -m pip install --upgrade pip
  "$PY" -m pip install -r requirements.txt
  "$PY" -m pip install -e .
fi
export PYTHONIOENCODING=utf-8

"$PY" -m pytest -q
"$PY" partA/compare_with_libs.py
for f in c1_newton_by_hand c2_calibration_table c3_separable c4_class_weights c5_roc_pr; do
  "$PY" "partC/$f.py"
done

if [[ -f data/messages.csv ]]; then
  "$PY" partD/train_eval.py --data data/messages.csv --tag real
  "$PY" partD/make_tex_tables.py --tag real
else
  echo "Chưa có data/messages.csv (dữ liệu thật) -> bỏ qua Phần D thật."
fi

if [[ $DEMO -eq 1 ]]; then
  "$PY" partD/make_demo_data.py
  "$PY" partD/train_eval.py --data data/demo_messages.csv --tag demo
fi
