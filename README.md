# linear-models-from-scratch

Ridge regression (closed form), full-batch gradient descent, and logistic regression with a numerically stable sigmoid, all in numpy, verified against scikit-learn.

## Contents

- `Ridge`: normal equations with L2 penalty (intercept never penalized).
- `GDLinear`: gradient descent on MSE with loss history.
- `Logistic`: binary logistic regression, gradient descent, optional L2, stable sigmoid for |z| up to 1000+.
- `standardize`: zero-mean/unit-std helper that tolerates constant columns.

## Real output (python demo.py)

```
ridge alpha=0.0  max |coef diff| vs sklearn = 3.55e-14  intercept diff = 0.00e+00
ridge alpha=10.0 max |coef diff| vs sklearn = 3.55e-14  intercept diff = 1.78e-15
gradient descent: MSE 20088.0 -> 100.0; max |coef diff| vs closed form = 4.97e-14
logistic test accuracy: mine 0.810  sklearn 0.810
agreement on test predictions: 1.000
```

## Honest limits

- The point is correctness, not novelty: coefficients match sklearn to floating-point noise.
- Logistic test accuracy (0.810) equals sklearn's on this synthetic dataset because both fit the same model; agreement of 1.000 means identical predicted labels on the 300 test points.
- No regularization path, no sparse support, no multiclass. Synthetic data only (sklearn make_regression / make_classification).

## Run

```
pip install -r requirements.txt
python demo.py
python -m pytest -q   # 7 tests
```
