from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT.parent / "2_bao_cao_nop" / "report" / "figures"   # hình dùng trong báo cáo LaTeX
RES = ROOT / "results"
FIG.mkdir(parents=True, exist_ok=True)
RES.mkdir(exist_ok=True)
SEEDS = [0, 1, 2, 3, 4]

plt.rcParams.update({"font.size": 10, "figure.dpi": 120})


def save_json(name, obj):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(type(o))
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=conv)


def mean_std(a):
    a = np.asarray(a, float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0
