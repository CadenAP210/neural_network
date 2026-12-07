import numpy as np

EPS = 1e-12


def mse(y_pred, y_true):
    return np.mean((y_pred - y_true) ** 2)


def mse_der(y_pred, y_true):
    return 2 * (y_pred - y_true) / y_pred.size


def binary_cross_entropy(y_pred, y_true):
    y_pred = np.clip(y_pred, EPS, 1 - EPS)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
