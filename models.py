"""Ridge regression (closed form), gradient descent, and logistic regression in numpy."""
from __future__ import annotations
import numpy as np


def standardize(X, mean=None, std=None):
    mean = X.mean(0) if mean is None else mean
    std = X.std(0) if std is None else std
    std = np.where(std == 0, 1.0, std)
    return (X - mean) / std, mean, std


class Ridge:
    def __init__(self, alpha: float = 0.0):
        if alpha < 0:
            raise ValueError("alpha must be >= 0")
        self.alpha = alpha

    def fit(self, X, y):
        Xb = np.c_[np.ones(len(X)), X]
        reg = self.alpha * np.eye(Xb.shape[1]); reg[0, 0] = 0.0  # never penalise the intercept
        w = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y)
        self.intercept_, self.coef_ = w[0], w[1:]
        return self

    def predict(self, X):
        return X @ self.coef_ + self.intercept_


class GDLinear:
    def __init__(self, lr=0.05, epochs=500):
        self.lr, self.epochs = lr, epochs
        self.history: list[float] = []

    def fit(self, X, y):
        n, d = X.shape
        self.coef_, self.intercept_ = np.zeros(d), 0.0
        for _ in range(self.epochs):
            err = X @ self.coef_ + self.intercept_ - y
            self.history.append(float(np.mean(err ** 2)))
            self.coef_ -= self.lr * 2 * X.T @ err / n
            self.intercept_ -= self.lr * 2 * err.mean()
        return self

    def predict(self, X):
        return X @ self.coef_ + self.intercept_


def sigmoid(z):
    return np.where(z >= 0, 1 / (1 + np.exp(-np.abs(z))), np.exp(-np.abs(z)) / (1 + np.exp(-np.abs(z))))


class Logistic:
    def __init__(self, lr=0.2, epochs=800, l2=0.0):
        self.lr, self.epochs, self.l2 = lr, epochs, l2

    def fit(self, X, y):
        n, d = X.shape
        self.coef_, self.intercept_ = np.zeros(d), 0.0
        for _ in range(self.epochs):
            p = sigmoid(X @ self.coef_ + self.intercept_)
            self.coef_ -= self.lr * (X.T @ (p - y) / n + self.l2 * self.coef_)
            self.intercept_ -= self.lr * (p - y).mean()
        return self

    def predict_proba(self, X):
        return sigmoid(X @ self.coef_ + self.intercept_)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)
