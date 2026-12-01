"""C.1 — Hai bước Newton cho x=(-2,-1,0,1,2), y=(0,0,1,0,1), xuất phát (0,0).
In đầy đủ p, S, gradient, Hessian, bước Newton để đối chiếu với lời giải tay."""
import numpy as np

from common import save_json
from logreg import LogisticRegressionIRLS
from logreg.utils import sigmoid

x = np.array([-2, -1, 0, 1, 2], float)
y = np.array([0, 0, 1, 0, 1], float)
X = np.column_stack([np.ones(5), x])
w = np.zeros(2)
log = []
np.set_printoptions(precision=6, suppress=True)
for k in range(1, 3):
    p = sigmoid(X @ w)
    S = p * (1 - p)
    g = X.T @ (p - y)
    H = X.T @ (X * S[:, None])
    step = np.linalg.solve(H, g)
    w_new = w - step
    nll = float(np.sum(np.logaddexp(0, X @ w) - y * (X @ w)))
    print(f"--- Bước {k} ---\nw_{k-1} = {w}\np = {p}\ndiag S = {S}\ngrad = {g}\nH =\n{H}\n"
          f"H^-1 grad = {step}\nw_{k} = {w_new}\nNLL(w_{k-1}) = {nll:.6f}")
    log.append(dict(k=k, w_prev=w, p=p, S=S, grad=g, H=H, step=step, w=w_new, nll_prev=nll))
    w = w_new
full = LogisticRegressionIRLS(tol=1e-14).fit(x[:, None], y)
print("MLE hội tụ (IRLS):", full.coef_, "sau", full.n_iter_, "vòng")
save_json("C1_newton.json", dict(steps=log, mle=full.coef_, mle_iters=full.n_iter_,
                                 nll_after2=float(np.sum(np.logaddexp(0, X @ w) - y * (X @ w)))))
