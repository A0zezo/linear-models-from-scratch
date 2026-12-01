import numpy as np, pytest
from sklearn.linear_model import Ridge as SkRidge
from models import GDLinear, Logistic, Ridge, sigmoid, standardize

rng = np.random.default_rng(0)
X = rng.standard_normal((200, 4)); w = np.array([1.0, -2.0, 0.5, 3.0])
y = X @ w + 4.0 + 0.01 * rng.standard_normal(200)


def test_ridge_recovers_weights():
    m = Ridge(0).fit(X, y)
    assert np.allclose(m.coef_, w, atol=0.05) and abs(m.intercept_ - 4.0) < 0.05


def test_ridge_matches_sklearn():
    a, b = Ridge(5.0).fit(X, y), SkRidge(alpha=5.0).fit(X, y)
    assert np.allclose(a.coef_, b.coef_, atol=1e-8) and a.intercept_ == pytest.approx(b.intercept_)


def test_ridge_shrinks():
    assert np.linalg.norm(Ridge(100).fit(X, y).coef_) < np.linalg.norm(Ridge(0).fit(X, y).coef_)


def test_gd_loss_decreases_and_converges():
    g = GDLinear(lr=0.1, epochs=400).fit(X, y)
    assert g.history[-1] < g.history[0] and np.allclose(g.coef_, w, atol=0.05)


def test_sigmoid_stable():
    z = np.array([-1000.0, 0.0, 1000.0])
    assert np.allclose(sigmoid(z), [0, 0.5, 1]) and np.all(np.isfinite(sigmoid(z)))


def test_logistic_separable():
    Xc = np.r_[rng.normal(-2, 1, (100, 2)), rng.normal(2, 1, (100, 2))]
    yc = np.r_[np.zeros(100), np.ones(100)]
    assert (Logistic().fit(Xc, yc).predict(Xc) == yc).mean() > 0.95


def test_standardize_and_negative_alpha():
    Z, m, s = standardize(X)
    assert np.allclose(Z.mean(0), 0, atol=1e-9) and np.allclose(Z.std(0), 1)
    with pytest.raises(ValueError):
        Ridge(-1)
