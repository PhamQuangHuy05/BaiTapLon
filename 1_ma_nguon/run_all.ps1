# Tái lập toàn bộ kết quả (Windows PowerShell). Hạt giống ngẫu nhiên cố định trong từng script.
#   .\run_all.ps1              # Phần A, C và Phần D trên dữ liệu thật (nếu có data\messages.csv)
#   .\run_all.ps1 -Demo        # thêm chạy thử Phần D trên dữ liệu demo tổng hợp
param([switch]$Demo)
$ErrorActionPreference = "Stop"
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    python -m venv (Join-Path $PSScriptRoot ".venv")
    & $py -m pip install -r (Join-Path $PSScriptRoot "requirements.txt")
    & $py -m pip install -e $PSScriptRoot
}
Set-Location $PSScriptRoot
& $py -m pytest -q
& $py partA\compare_with_libs.py
Push-Location partC
foreach ($f in "c1_newton_by_hand", "c2_calibration_table", "c3_separable", "c4_class_weights", "c5_roc_pr") { & $py "$f.py" }
Pop-Location
if (Test-Path data\messages.csv) {
    & $py partD\train_eval.py --data data\messages.csv --tag real
    & $py partD\make_tex_tables.py --tag real
}
else { Write-Host "Chưa có data\messages.csv (dữ liệu thật) -> bỏ qua Phần D thật." }
if ($Demo) { & $py partD\make_demo_data.py; & $py partD\train_eval.py --data data\demo_messages.csv --tag demo }
