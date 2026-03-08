"""Loss functions used by training and inference."""

import numpy as np


def _ensure_one_hot(y_true, num_classes):
    y = np.asarray(y_true)
    if y.ndim == 2 and y.shape[1] == num_classes:
        return y
    if y.ndim == 2 and y.shape[1] == 1:
        y = y.reshape(-1)
    if y.ndim != 1:
        raise ValueError("Targets must be one-hot or class indices.")

    y_int = y.astype(np.int64)
    out = np.zeros((y_int.shape[0], num_classes), dtype=np.float64)
    out[np.arange(y_int.shape[0]), y_int] = 1.0
    return out


def cross_entropy(y_pred, y_true):
    y_pred = np.asarray(y_pred)
    y_true_oh = _ensure_one_hot(y_true, y_pred.shape[1])

    eps = 1e-15
    y_pred_clipped = np.clip(y_pred, eps, 1.0 - eps)
    losses = -np.sum(y_true_oh * np.log(y_pred_clipped), axis=1)
    return float(np.mean(losses))


def mse(y_pred, y_true):
    return float(np.mean((np.asarray(y_pred) - np.asarray(y_true)) ** 2))
