import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge as SkRidge
from sklearn.datasets import make_classification, make_regression
from models import GDLinear, Logistic, Ridge, standardize

X, y = make_regression(n_samples=400, n_features=8, noise=10.0, random_state=0)
Xs, m, s = standardize(X)
for a in (0.0, 10.0):
    mine, ref = Ridge(a).fit(Xs, y), SkRidge(alpha=a).fit(Xs, y)
    print(f"ridge alpha={a:<4} max |coef diff| vs sklearn = {np.abs(mine.coef_-ref.coef_).max():.2e}  intercept diff = {abs(mine.intercept_-ref.intercept_):.2e}")
gd = GDLinear(lr=0.1, epochs=300).fit(Xs, y)
print(f"gradient descent: MSE {gd.history[0]:.1f} -> {gd.history[-1]:.1f}; max |coef diff| vs closed form = {np.abs(gd.coef_-Ridge(0).fit(Xs,y).coef_).max():.2e}")

Xc, yc = make_classification(n_samples=1000, n_features=10, n_informative=5, random_state=1)
Xtr, Xte, ytr, yte = Xc[:700], Xc[700:], yc[:700], yc[700:]
Xtr, m, s = standardize(Xtr); Xte, _, _ = standardize(Xte, m, s)
mine = Logistic(lr=0.3, epochs=1000).fit(Xtr, ytr)
ref = LogisticRegression(C=1e6, max_iter=2000).fit(Xtr, ytr)
print(f"logistic test accuracy: mine {np.mean(mine.predict(Xte)==yte):.3f}  sklearn {ref.score(Xte, yte):.3f}")
print(f"agreement on test predictions: {np.mean(mine.predict(Xte)==ref.predict(Xte)):.3f}")
