"""Kiem Thu Phan A: gradient/Hessian bằng sai phân hữu hạn, đối chiếu thư viện."""
import numpy as np
import pytest
import statsmodels.api as sm
from scipy.optimize import check_grad
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from logreg import (GLM, IsotonicPAVA, LogisticRegressionIRLS, SoftmaxRegression,
                    TemperatureScaling, add_intercept, ece, logsumexp, murphy_decomposition,
                    prior_shift_binary, softmax)
from logreg.logistic import (binary_grad, binary_hess, binary_nll, softmax_grad,
                             softmax_nll)
from logreg.utils import one_hot

RNG = np.random.default_rng(0)


def _binary_data(n=400, d=5, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, d))
    w = r.normal(size=d)
    y = (r.random(n) < 1 / (1 + np.exp(-(X @ w - 0.3)))).astype(float)
    return X, y


def test_binary_gradient_and_hessian_fd():
    X, y = _binary_data()
    Xd = add_intercept(X)
    w = RNG.normal(size=Xd.shape[1])
    err = check_grad(lambda v: binary_nll(v, Xd, y, 0.7), lambda v: binary_grad(v, Xd, y, 0.7), w)
    assert err / np.linalg.norm(binary_grad(w, Xd, y, 0.7)) < 1e-6
    H = binary_hess(w, Xd, y, 0.7)
    eps = 1e-6
    Hfd = np.column_stack([(binary_grad(w + eps * e, Xd, y, 0.7) - binary_grad(w - eps * e, Xd, y, 0.7)) / (2 * eps)
                           for e in np.eye(len(w))])
    assert np.max(np.abs(H - Hfd)) / np.max(np.abs(H)) < 1e-6


def test_softmax_gradient_fd():
    X = RNG.normal(size=(200, 4))
    Xd = add_intercept(X)
    Y = one_hot(RNG.integers(0, 3, 200), 3)
    W = RNG.normal(size=(5, 3))
    f = lambda v: softmax_nll(v.reshape(5, 3), Xd, Y, 0.3)
    g = lambda v: softmax_grad(v.reshape(5, 3), Xd, Y, 0.3).ravel()
    assert check_grad(f, g, W.ravel()) / np.linalg.norm(g(W.ravel())) < 1e-6


@pytest.mark.parametrize("lam", [0.0, 1.0])
def test_irls_matches_sklearn(lam):
    X, y = _binary_data()
    ours = LogisticRegressionIRLS(lam=lam).fit(X, y)
    kw = dict(C=np.inf) if lam == 0 else dict(C=1 / lam)
    sk = LogisticRegression(tol=1e-12, max_iter=10000, **kw).fit(X, y)
    ref = np.r_[sk.intercept_, sk.coef_.ravel()]
    assert np.max(np.abs(ours.coef_ - ref)) < 1e-5


def test_softmax_gd_matches_lbfgs_and_sklearn():
    r = np.random.default_rng(1)
    X = r.normal(size=(300, 4))
    y = np.argmax(X @ r.normal(size=(4, 3)) + r.gumbel(size=(300, 3)), axis=1)
    lam = 0.5
    gd = SoftmaxRegression(lam=lam, solver="gd", tol=1e-9, max_iter=20000).fit(X, y)
    lb = SoftmaxRegression(lam=lam, solver="lbfgs", tol=1e-10).fit(X, y)
    sk = LogisticRegression(C=1 / lam, tol=1e-12, max_iter=10000).fit(X, y)
    Pg, Pl, Ps = gd.predict_proba(X), lb.predict_proba(X), sk.predict_proba(X)
    assert np.max(np.abs(Pg - Pl)) < 1e-5
    assert np.max(np.abs(Pg - Ps)) < 1e-5


def test_logsumexp_stability():
    Z = np.array([[1000.0, 1000.0, -1000.0], [-1e4, -1e4, -1e4]])
    assert np.allclose(logsumexp(Z, axis=1), [1000 + np.log(2), -1e4 + np.log(3)])
    P = softmax(Z, axis=1)
    assert np.all(np.isfinite(P)) and np.allclose(P.sum(1), 1)


@pytest.mark.parametrize("fam,smfam", [("bernoulli", sm.families.Binomial()),
                                       ("poisson", sm.families.Poisson()),
                                       ("gaussian", sm.families.Gaussian())])
def test_glm_matches_statsmodels(fam, smfam):
    r = np.random.default_rng(2)
    X = r.normal(size=(500, 3))
    eta = 0.2 + X @ np.array([0.5, -0.3, 0.2])
    y = {"bernoulli": (r.random(500) < 1 / (1 + np.exp(-eta))).astype(float),
         "poisson": r.poisson(np.exp(eta)).astype(float),
         "gaussian": eta + r.normal(size=500)}[fam]
    ours = GLM(fam).fit(X, y)
    ref = sm.GLM(y, sm.add_constant(X), family=smfam).fit(tol=1e-12)
    assert np.max(np.abs(ours.coef_ - ref.params)) < 1e-7
    assert np.max(np.abs(ours.bse_ - ref.bse)) < 1e-6


def test_glm_bernoulli_equals_irls_logistic():
    X, y = _binary_data()
    assert np.allclose(GLM("bernoulli").fit(X, y).coef_, LogisticRegressionIRLS().fit(X, y).coef_, atol=1e-8)


def test_pava_matches_sklearn():
    r = np.random.default_rng(3)
    s = r.random(300)
    y = (r.random(300) < s ** 2).astype(float)
    ours = IsotonicPAVA().fit(s, y)
    sk = IsotonicRegression(out_of_bounds="clip").fit(s, y)
    t = np.linspace(0, 1, 101)
    assert np.max(np.abs(ours.predict_proba(t) - sk.predict(t))) < 1e-10


def test_temperature_scaling_recovers_T():
    r = np.random.default_rng(4)
    Z = r.normal(scale=3, size=(5000, 4))
    y = np.array([r.choice(4, p=p) for p in softmax(Z / 2.0, axis=1)])
    ts = TemperatureScaling().fit(Z, y)
    assert abs(ts.T_ - 2.0) < 0.1


def test_ece_perfect_calibration_small():
    r = np.random.default_rng(5)
    p = r.random(200000)
    y = (r.random(200000) < p).astype(float)
    assert ece(p, y, 10)[0] < 0.01


def test_murphy_exact_identity():
    r = np.random.default_rng(6)
    p = np.round(r.random(100), 1)
    y = (r.random(100) < p).astype(float)
    d = murphy_decomposition(p, y)
    assert abs(d["residual"]) < 1e-12


def test_prior_shift_identity():
    p = np.array([0.1, 0.5, 0.9])
    assert np.allclose(prior_shift_binary(p, 0.3, 0.3), p)
    # logit dịch đúng một lượng hằng
    q = prior_shift_binary(p, 0.5, 0.1)
    lg = lambda v: np.log(v / (1 - v))
    assert np.allclose(lg(q) - lg(p), np.log(0.1 / 0.9))
