import numpy as np


def sigmoid(z):
    # clip to avoid overflow in np.exp for large negative inputs
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def sigmoid_der(z):
    s = sigmoid(z)
    return s * (1 - s)


def relu(z):
    return np.maximum(0, z)


def relu_der(z):
    return (z > 0).astype(z.dtype)


def softmax(z):
    # subtract the column max for numerical stability
    e = np.exp(z - np.max(z, axis=0, keepdims=True))
    return e / np.sum(e, axis=0, keepdims=True)
