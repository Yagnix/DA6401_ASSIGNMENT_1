import numpy as np

from ann.activations import ReLU, Sigmoid, Tanh
from ann.neural_layer import NeuralLayer
from ann.objective_functions import cross_entropy, mse
from ann.optimizers import Adam, Momentum, NAG, Nadam, RMSProp, SGD


class NeuralNetwork:
    """Configurable MLP with manual forward/backward passes."""

    def __init__(self, cli_args):
        self.args = cli_args
        self.layers = []
        self.activations = []
        self.grad_W = []
        self.grad_b = []
        self.grad_norms = {}

        activation_map = {"sigmoid": Sigmoid, "tanh": Tanh, "relu": ReLU}
        optimizer_map = {
            "sgd": SGD,
            "momentum": Momentum,
            "nag": NAG,
            "rmsprop": RMSProp,
            "adam": Adam,
            "nadam": Nadam,
        }

        activation_name = str(getattr(self.args, "activation", "relu")).lower()
        optimizer_name = str(getattr(self.args, "optimizer", "adam")).lower()
        learning_rate = float(getattr(self.args, "learning_rate", 0.001))
        weight_init = str(getattr(self.args, "weight_init", "xavier")).lower()

        if activation_name not in activation_map:
            raise ValueError(f"Unsupported activation: {activation_name}")
        if optimizer_name not in optimizer_map:
            raise ValueError(f"Unsupported optimizer: {optimizer_name}")

        hidden_sizes = self._resolve_hidden_sizes(
            getattr(self.args, "hidden_size", [128]),
            int(getattr(self.args, "num_layers", 3)),
        )

        input_dim = 784
        for hidden_dim in hidden_sizes:
            layer = NeuralLayer(input_dim, int(hidden_dim), weight_init=weight_init)
            layer.optimizer = optimizer_map[optimizer_name](lr=learning_rate)
            self.layers.append(layer)
            self.activations.append(activation_map[activation_name]())
            input_dim = int(hidden_dim)

        output_layer = NeuralLayer(input_dim, 10, weight_init=weight_init)
        output_layer.optimizer = optimizer_map[optimizer_name](lr=learning_rate)
        self.layers.append(output_layer)

    @staticmethod
    def _resolve_hidden_sizes(hidden_size, num_layers):
        if num_layers <= 0:
            return []

        if isinstance(hidden_size, (list, tuple, np.ndarray)):
            sizes = [int(v) for v in hidden_size]
        else:
            sizes = [int(hidden_size)]

        if len(sizes) == 0:
            return [128] * num_layers
        if len(sizes) == 1:
            return sizes * num_layers
        if len(sizes) < num_layers:
            sizes.extend([sizes[-1]] * (num_layers - len(sizes)))
            return sizes
        return sizes[:num_layers]

    @staticmethod
    def _normalize_loss_name(loss_name):
        return str(loss_name).strip().lower().replace("-", "_").replace(" ", "_")

    @classmethod
    def _is_cross_entropy_loss(cls, loss_name):
        normalized = cls._normalize_loss_name(loss_name)
        return normalized == "ce" or ("cross" in normalized and "entropy" in normalized)

    @staticmethod
    def _softmax(logits):
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        return exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    @staticmethod
    def _to_one_hot(y, num_classes):
        y_arr = np.asarray(y)

        if y_arr.ndim == 2 and y_arr.shape[1] == num_classes:
            return y_arr

        if y_arr.ndim == 2 and y_arr.shape[1] == 1:
            y_arr = y_arr.reshape(-1)

        if y_arr.ndim != 1:
            raise ValueError("Targets must be class indices or one-hot vectors.")

        y_int = y_arr.astype(np.int64)
        one_hot = np.zeros((y_int.shape[0], num_classes), dtype=np.float64)
        one_hot[np.arange(y_int.shape[0]), y_int] = 1.0
        return one_hot

    def forward(self, X):
        out = X
        for idx in range(len(self.layers) - 1):
            z = self.layers[idx].forward(out)
            out = self.activations[idx].forward(z)
        logits = self.layers[-1].forward(out)
        return logits

    def backward(self, y_true, y_logits):
        num_classes = y_logits.shape[1]
        loss_name = getattr(self.args, "loss", "cross_entropy")
        use_cross_entropy = self._is_cross_entropy_loss(loss_name)

        if use_cross_entropy:
            y_targets = self._to_one_hot(y_true, num_classes)
            y_probs = self._softmax(y_logits)
            dZ = y_probs - y_targets
        else:
            y_targets = np.asarray(y_true)
            if y_targets.ndim == 1 or (y_targets.ndim == 2 and y_targets.shape[1] == 1):
                y_targets = self._to_one_hot(y_targets, num_classes)
            dZ = y_logits - y_targets

        weight_decay = float(getattr(self.args, "weight_decay", 0.0))
        self.grad_norms = {}
        grad_w = [None] * len(self.layers)
        grad_b = [None] * len(self.layers)

        for i in reversed(range(len(self.layers))):
            dA_prev = self.layers[i].backward(dZ, weight_decay=weight_decay)
            grad_w[i] = self.layers[i].grad_W
            grad_b[i] = self.layers[i].grad_b
            self.grad_norms[f"layer_{i}_grad_norm"] = float(np.linalg.norm(self.layers[i].grad_W))

            if i > 0:
                dZ = self.activations[i - 1].backward(dA_prev)

        self.grad_W = grad_w
        self.grad_b = grad_b
        return self.grad_W, self.grad_b

    def update_weights(self):
        for layer in self.layers:
            layer.optimizer.update(layer)

    def train_step(self, X_batch, y_batch):
        logits = self.forward(X_batch)
        self.backward(y_batch, logits)
        self.update_weights()

        if self._is_cross_entropy_loss(getattr(self.args, "loss", "cross_entropy")):
            probs = self._softmax(logits)
            targets = self._to_one_hot(y_batch, probs.shape[1])
            return float(cross_entropy(probs, targets))

        targets = np.asarray(y_batch)
        if targets.ndim == 1 or (targets.ndim == 2 and targets.shape[1] == 1):
            targets = self._to_one_hot(targets, logits.shape[1])
        return float(mse(logits, targets))

    def get_weights(self, style="flat"):
        if style not in {"flat", "nested", "both"}:
            raise ValueError("style must be one of: flat, nested, both")

        weights = {}
        for i, layer in enumerate(self.layers):
            if style in {"flat", "both"}:
                weights[f"W{i}"] = layer.W.copy()
                weights[f"b{i}"] = layer.b.copy()
            if style in {"nested", "both"}:
                weights[f"layer_{i}"] = {"W": layer.W.copy(), "b": layer.b.copy()}
        return weights

    def set_weights(self, weights_dict):
        for i, layer in enumerate(self.layers):
            nested_key = f"layer_{i}"
            flat_w_key = f"W{i}"
            flat_b_key = f"b{i}"

            if nested_key in weights_dict:
                obj = weights_dict[nested_key]
                if not isinstance(obj, dict) or "W" not in obj or "b" not in obj:
                    raise KeyError(nested_key)
                layer.W = np.array(obj["W"], copy=True)
                layer.b = np.array(obj["b"], copy=True)
                continue

            if flat_w_key in weights_dict and flat_b_key in weights_dict:
                layer.W = np.array(weights_dict[flat_w_key], copy=True)
                layer.b = np.array(weights_dict[flat_b_key], copy=True)
                continue

            raise KeyError(nested_key)
