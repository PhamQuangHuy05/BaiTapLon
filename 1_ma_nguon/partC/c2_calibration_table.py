"""C.2 — ECE (M=5), điểm Brier và phân rã Murphy cho bảng 20 xác suất dự báo.

Bảng THẬT do giảng viên cung cấp: đặt vào data/c2_table.csv với hai cột ``p,y``.
Nếu chưa có tệp, script dùng BẢNG MINH HỌA bên dưới (ghi rõ trong kết quả) —
phải thay bằng bảng của giảng viên trước khi nộp.
"""
import pandas as pd

from common import FIG, ROOT, plt, save_json
from logreg import brier, ece, murphy_decomposition
from logreg.calibration import reliability_diagram

path = ROOT / "data" / "c2_table.csv"
if path.exists():
    df = pd.read_csv(path)
    source = "giảng viên (data/c2_table.csv)"
else:
    df = pd.DataFrame({
        "p": [0.05, 0.10, 0.10, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
              0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.90, 0.95],
        "y": [0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1]})
    source = "BẢNG MINH HỌA (thay bằng bảng giảng viên)"
p, y = df["p"].to_numpy(float), df["y"].to_numpy(float)
e, rows = ece(p, y, n_bins=5)
bins = pd.DataFrame(rows, columns=["lo", "hi", "n", "acc", "conf"])
bins["|acc-conf|"] = (bins.acc - bins.conf).abs()
bins["trọng số"] = bins.n / len(p)
m_exact = murphy_decomposition(p, y)            # theo giá trị dự báo phân biệt
m_bin = murphy_decomposition(p, y, n_bins=5)    # theo 5 thùng (xấp xỉ)
print("Nguồn bảng:", source)
print(bins.to_string(index=False))
print(f"ECE(M=5) = {e:.4f}   Brier = {brier(p, y):.4f}")
print("Murphy (giá trị phân biệt):", {k: round(v, 5) for k, v in m_exact.items()})
print("Murphy (5 thùng):", {k: round(v, 5) for k, v in m_bin.items()})
fig, ax = plt.subplots(figsize=(4, 4))
reliability_diagram(ax, p, y, n_bins=5, label=f"ECE={e:.3f}")
ax.legend(); ax.set_title("C.2: biểu đồ độ tin cậy (M=5)")
fig.tight_layout(); fig.savefig(FIG / "C2_reliability.pdf"); fig.savefig(FIG / "C2_reliability.png", dpi=150); plt.close(fig)
save_json("C2_calibration.json", dict(source=source, ece=e, bins=bins.to_dict("records"),
                                       brier=brier(p, y), murphy_exact=m_exact, murphy_5bins=m_bin))
