import numpy as np


class SGD:
    def __init__(self, lr=0.001):
        self.lr = lr

    def update(self, layer):
        layer.W -= self.lr * layer.grad_W
        layer.b -= self.lr * layer.grad_b


class Momentum:
    def __init__(self, lr=0.001, beta=0.9):
        self.lr = lr
        self.beta = beta
        self.v_W = None
        self.v_b = None

    def update(self, layer):
        if self.v_W is None:
            self.v_W = np.zeros_like(layer.W)
            self.v_b = np.zeros_like(layer.b)

        self.v_W = self.beta * self.v_W + layer.grad_W
        self.v_b = self.beta * self.v_b + layer.grad_b
        layer.W -= self.lr * self.v_W
        layer.b -= self.lr * self.v_b


class NAG:
    def __init__(self, lr=0.001, beta=0.9):
        self.lr = lr
        self.beta = beta
        self.v_W = None
        self.v_b = None

    def update(self, layer):
        if self.v_W is None:
            self.v_W = np.zeros_like(layer.W)
            self.v_b = np.zeros_like(layer.b)

        self.v_W = self.beta * self.v_W + layer.grad_W
        self.v_b = self.beta * self.v_b + layer.grad_b
        layer.W -= self.lr * (self.beta * self.v_W + layer.grad_W)
        layer.b -= self.lr * (self.beta * self.v_b + layer.grad_b)


class RMSProp:
    def __init__(self, lr=0.001, beta=0.9, eps=1e-8):
        self.lr = lr
        self.beta = beta
        self.eps = eps
        self.v_W = None
        self.v_b = None

    def update(self, layer):
        if self.v_W is None:
            self.v_W = np.zeros_like(layer.W)
            self.v_b = np.zeros_like(layer.b)

        self.v_W = self.beta * self.v_W + (1.0 - self.beta) * (layer.grad_W ** 2)
        self.v_b = self.beta * self.v_b + (1.0 - self.beta) * (layer.grad_b ** 2)
        layer.W -= self.lr * layer.grad_W / (np.sqrt(self.v_W) + self.eps)
        layer.b -= self.lr * layer.grad_b / (np.sqrt(self.v_b) + self.eps)


class Adam:
    def __init__(self, lr=0.001, b1=0.9, b2=0.999, eps=1e-8):
        self.lr = lr
        self.b1 = b1
        self.b2 = b2
        self.eps = eps
        self.m_W = None
        self.v_W = None
        self.m_b = None
        self.v_b = None
        self.t = 0

    def update(self, layer):
        if self.m_W is None:
            self.m_W = np.zeros_like(layer.W)
            self.v_W = np.zeros_like(layer.W)
            self.m_b = np.zeros_like(layer.b)
            self.v_b = np.zeros_like(layer.b)

        self.t += 1

        self.m_W = self.b1 * self.m_W + (1.0 - self.b1) * layer.grad_W
        self.v_W = self.b2 * self.v_W + (1.0 - self.b2) * (layer.grad_W ** 2)
        m_hat_w = self.m_W / (1.0 - self.b1 ** self.t)
        v_hat_w = self.v_W / (1.0 - self.b2 ** self.t)
        layer.W -= self.lr * m_hat_w / (np.sqrt(v_hat_w) + self.eps)

        self.m_b = self.b1 * self.m_b + (1.0 - self.b1) * layer.grad_b
        self.v_b = self.b2 * self.v_b + (1.0 - self.b2) * (layer.grad_b ** 2)
        m_hat_b = self.m_b / (1.0 - self.b1 ** self.t)
        v_hat_b = self.v_b / (1.0 - self.b2 ** self.t)
        layer.b -= self.lr * m_hat_b / (np.sqrt(v_hat_b) + self.eps)


class Nadam:
    def __init__(self, lr=0.001, b1=0.9, b2=0.999, eps=1e-8):
        self.lr = lr
        self.b1 = b1
        self.b2 = b2
        self.eps = eps
        self.m_W = None
        self.v_W = None
        self.m_b = None
        self.v_b = None
        self.t = 0

    def update(self, layer):
        if self.m_W is None:
            self.m_W = np.zeros_like(layer.W)
            self.v_W = np.zeros_like(layer.W)
            self.m_b = np.zeros_like(layer.b)
            self.v_b = np.zeros_like(layer.b)

        self.t += 1

        self.m_W = self.b1 * self.m_W + (1.0 - self.b1) * layer.grad_W
        self.v_W = self.b2 * self.v_W + (1.0 - self.b2) * (layer.grad_W ** 2)
        m_hat_w = self.m_W / (1.0 - self.b1 ** self.t)
        v_hat_w = self.v_W / (1.0 - self.b2 ** self.t)
        nesterov_w = self.b1 * m_hat_w + ((1.0 - self.b1) * layer.grad_W) / (1.0 - self.b1 ** self.t)
        layer.W -= self.lr * nesterov_w / (np.sqrt(v_hat_w) + self.eps)

        self.m_b = self.b1 * self.m_b + (1.0 - self.b1) * layer.grad_b
        self.v_b = self.b2 * self.v_b + (1.0 - self.b2) * (layer.grad_b ** 2)
        m_hat_b = self.m_b / (1.0 - self.b1 ** self.t)
        v_hat_b = self.v_b / (1.0 - self.b2 ** self.t)
        nesterov_b = self.b1 * m_hat_b + ((1.0 - self.b1) * layer.grad_b) / (1.0 - self.b1 ** self.t)
        layer.b -= self.lr * nesterov_b / (np.sqrt(v_hat_b) + self.eps)
