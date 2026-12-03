"""C.2 — ECE (M=5), điểm Brier và phân rã Murphy cho bảng 20 xác suất dự báo.

Mặc định dùng BẢNG MINH HỌA bên dưới (20 dự báo). Để tính cho một bảng khác (vd. bảng của
giảng viên), đặt vào data/c2_table.csv với hai cột ``p,y`` rồi chạy lại: bảng, số liệu và hình
C.2 trong báo cáo tự cập nhật.
"""
import pandas as pd

from common import FIG, ROOT, plt, save_json
from logreg import brier, ece, murphy_decomposition
from logreg.calibration import reliability_diagram

path = ROOT / "data" / "c2_table.csv"
if path.exists():
    df = pd.read_csv(path)
    source = "bảng nhập từ data/c2_table.csv"
else:
    df = pd.DataFrame({
        "p": [0.05, 0.10, 0.10, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
              0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.90, 0.95],
        "y": [0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1]})
    source = "bảng minh họa (20 dự báo)"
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

# ---- Sinh đoạn LaTeX cho báo cáo (2_bao_cao_nop/report/generated/C2.tex) ----
is_teacher = path.exists()
v = lambda x, d=3: f"{x:.{d}f}".replace(".", "{,}")
edge = lambda a: "0" if a == 0 else ("1" if a == 1 else v(a, 1))
data_rows = []
for i in range(0, len(p), 10):  # bảng dữ liệu đầu vào, 10 cột mỗi hàng
    ps, ys = p[i:i + 10], y[i:i + 10]
    data_rows.append("$p$ & " + " & ".join(v(t, 2) for t in ps) + "\\\\\n" +
                     "$y$ & " + " & ".join(str(int(t)) for t in ys) + "\\\\\\midrule\n")
bin_rows = "".join(
    f"$[{edge(r.lo)};{edge(r.hi)}{']' if r.hi == 1 else ')'}$ & {int(r.n)} & "
    + (f"{v(r.conf)} & {v(r.acc)} & {v(abs(r.acc - r.conf))} & {v(r.n / len(p) * abs(r.acc - r.conf), 4)}"
       if r.n > 0 else "-- & -- & -- & 0") + "\\\\\n"
    for r in bins.itertuples())
ybar = y.mean()
note = ("bảng xác suất dự báo nhập từ \\path{1_ma_nguon/data/c2_table.csv}" if is_teacher
        else "bảng minh họa gồm 20 xác suất dự báo. Script \\path{partC/c2_calibration_table.py} tính được cho "
             "bảng bất kỳ: lưu bảng vào \\path{1_ma_nguon/data/c2_table.csv} (hai cột \\texttt{p,y}) rồi chạy lại, "
             "bảng, số liệu và hình dưới đây tự cập nhật")
tex = f"""\\paragraph{{Kết quả.}} Dữ liệu ($n={len(p)}$, {int(y.sum())} nhãn dương): {note}.

\\begin{{table}}[H]\\centering\\footnotesize
\\begin{{tabular}}{{l{'c' * min(10, len(p))}}}\\toprule
{''.join(data_rows)[:-len('\\midrule' + chr(10))] + '\\bottomrule' + chr(10)}\\end{{tabular}}
\\caption{{Bảng xác suất dự báo $p$ và nhãn thực $y$ dùng cho C.2.}}
\\end{{table}}

\\begin{{table}}[H]\\centering\\small
\\begin{{tabular}}{{cccccc}}\\toprule
Thùng & $|B_m|$ & $\\mathrm{{conf}}(B_m)$ & $\\mathrm{{acc}}(B_m)$ & $|\\mathrm{{acc}}-\\mathrm{{conf}}|$ & $\\frac{{|B_m|}}{{n}}|\\cdot|$\\\\\\midrule
{bin_rows}\\midrule
\\multicolumn{{5}}{{r}}{{ECE}} & \\textbf{{{v(e, 4)}}}\\\\\\bottomrule
\\end{{tabular}}
\\caption{{ECE với $M=5$ thùng đều.}}\\label{{tab:C2}}
\\end{{table}}
Điểm Brier $={v(m_exact['brier'], 5)}$. Phân rã Murphy theo từng giá trị dự báo phân biệt (đẳng thức đúng
tuyệt đối): REL $={v(m_exact['reliability'], 5)}$, RES $={v(m_exact['resolution'], 5)}$,
UNC $=\\bar o(1-\\bar o)={v(ybar, 2)}\\cdot{v(1 - ybar, 2)}={v(m_exact['uncertainty'], 5)}$, và
${v(m_exact['reliability'], 5)}-{v(m_exact['resolution'], 5)}+{v(m_exact['uncertainty'], 5)}={v(m_exact['brier'], 5)}$
(phần dư ${v(abs(m_exact['residual']), 5)}$). Theo 5 thùng: REL $={v(m_bin['reliability'], 5)}$,
RES $={v(m_bin['resolution'], 5)}$, UNC $={v(m_bin['uncertainty'], 5)}$, phần dư ${v(m_bin['residual'], 5)}$
(do dự báo trong cùng thùng không bằng nhau). Nhận xét: với $n={len(p)}$, mỗi giá trị dự báo chỉ có rất ít mẫu
nên REL ``theo giá trị'' bị nhiễu chi phối; gộp thùng làm giảm nhiễu nhưng đánh đổi bằng phần dư. ECE và REL
đều là ước lượng chệch, phụ thuộc cách chia thùng --- cần thận trọng khi so sánh mô hình trên tập nhỏ (ở Phần D
chúng tôi báo cáo ECE kèm khoảng tin cậy bootstrap).

\\begin{{figure}}[H]\\centering
\\includegraphics[width=0.45\\linewidth]{{figures/C2_reliability.pdf}}
\\caption{{Biểu đồ độ tin cậy cho bảng C.2.}}
\\end{{figure}}
"""
gen = FIG.parent / "generated"
gen.mkdir(exist_ok=True)
(gen / "C2.tex").write_text(tex, encoding="utf-8")
print("-> đã cập nhật", gen / "C2.tex")
