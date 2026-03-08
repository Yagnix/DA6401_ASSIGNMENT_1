import numpy as np


class NeuralLayer:
    """Fully connected layer with explicit gradient storage."""

    def __init__(self, input_size, output_size, weight_init="xavier"):
        input_size = int(input_size)
        output_size = int(output_size)

        if weight_init == "xavier":
            limit = np.sqrt(6.0 / (input_size + output_size))
            self.W = np.random.uniform(-limit, limit, (input_size, output_size))
        elif weight_init == "random":
            self.W = np.random.randn(input_size, output_size) * 0.01
        elif weight_init == "zeros":
            self.W = np.zeros((input_size, output_size), dtype=np.float64)
        else:
            raise ValueError(f"Unsupported weight_init: {weight_init}")

        self.b = np.zeros((1, output_size), dtype=np.float64)

        self.A_prev = None
        self.grad_W = None
        self.grad_b = None
        self.optimizer = None

    def forward(self, A_prev):
        """Return linear transform Z = A_prev @ W + b."""
        self.A_prev = A_prev
        return A_prev @ self.W + self.b

    def backward(self, dZ, weight_decay=0.0):
        """
        Compute gradients for this layer and return dA_prev.

        dZ is the upstream gradient wrt this layer's pre-activation.
        """
        m = self.A_prev.shape[0]
        self.grad_W = (self.A_prev.T @ dZ) / m
        self.grad_b = np.sum(dZ, axis=0, keepdims=True) / m

        if weight_decay and float(weight_decay) > 0.0:
            self.grad_W = self.grad_W + float(weight_decay) * self.W

        dA_prev = dZ @ self.W.T
        return dA_prev
