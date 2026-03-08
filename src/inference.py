import argparse
import os
import re
import numpy as np
from utils.data_loader import load_and_preprocess_data
from ann.neural_network import NeuralNetwork
from ann.objective_functions import cross_entropy, mse
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def parse_arguments():
    parser = argparse.ArgumentParser(description="Run inference on test set")
    parser.add_argument("--model_path", type=str, default="src/best_model.npy", help="Path to saved model weights")
    parser.add_argument("-d", "--dataset", type=str, default="fashion_mnist", choices=["mnist", "fashion_mnist"])
    parser.add_argument("-b", "--batch_size", type=int, default=32)
    parser.add_argument("-nhl", "--num_layers", type=int, default=3)
    parser.add_argument("-sz", "--hidden_size", type=int, nargs="+", default=[128])
    parser.add_argument("-a", "--activation", type=str, default="relu", choices=["sigmoid", "tanh", "relu"])
    parser.add_argument("-o", "--optimizer", type=str, default="adam", choices=["sgd", "momentum", "nag", "rmsprop", "adam", "nadam"])
    parser.add_argument("-lr", "--learning_rate", type=float, default=0.001)
    parser.add_argument("-wd", "--weight_decay", type=float, default=0.0)
    parser.add_argument("-w_i", "--weight_init", type=str, default="xavier", choices=["random", "xavier", "zeros"])
    parser.add_argument("-l", "--loss", type=str, default="cross_entropy", choices=["cross_entropy", "mean_squared_error", "mse"])
    return parser.parse_args()


def _load_weights(model_path):
    candidate_paths = [model_path]
    candidate_paths.append(os.path.join(os.path.dirname(__file__), os.path.basename(model_path)))

    for candidate_path in candidate_paths:
        if os.path.exists(candidate_path):
            return np.load(candidate_path, allow_pickle=True).item(), candidate_path

    raise FileNotFoundError(model_path)


def _infer_hidden_sizes(weights):
    if any(key.startswith("layer_") for key in weights):
        indices = []
        for key in weights:
            if key.startswith("layer_"):
                suffix = key.split("_", 1)[1]
                if suffix.isdigit() and isinstance(weights[key], dict) and "W" in weights[key]:
                    indices.append(int(suffix))
        indices = sorted(indices)
        if not indices:
            return None
        matrices = [weights[f"layer_{i}"]["W"] for i in indices]
    else:
        w_indices = []
        for key in weights:
            match = re.fullmatch(r"W(\d+)", key)
            if match:
                w_indices.append(int(match.group(1)))
        w_indices = sorted(w_indices)
        if not w_indices:
            return None
        matrices = [weights[f"W{i}"] for i in w_indices]

    if len(matrices) < 1:
        return None
    if len(matrices) == 1:
        return []
    return [int(matrix.shape[1]) for matrix in matrices[:-1]]


def evaluate_model(model, X_test, y_test, loss_type="cross_entropy"):
    logits = model.forward(X_test)
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    y_pred_probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)

    normalized_loss = str(loss_type).strip().lower().replace("-", "_").replace(" ", "_")
    use_cross_entropy = normalized_loss == "ce" or ("cross" in normalized_loss and "entropy" in normalized_loss)
    if use_cross_entropy:
        loss = cross_entropy(y_pred_probs, y_test)
    else:
        loss = mse(logits, y_test)

    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test, axis=1)

    results = {
        "logits": logits,
        "loss": float(loss),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="macro")),
        "recall": float(recall_score(y_true, y_pred, average="macro")),
        "f1": float(f1_score(y_true, y_pred, average="macro")),
    }
    return results


def main():
    args = parse_arguments()
    weights, resolved_model_path = _load_weights(args.model_path)

    inferred_hidden_sizes = _infer_hidden_sizes(weights)
    if inferred_hidden_sizes is not None:
        args.hidden_size = inferred_hidden_sizes if len(inferred_hidden_sizes) > 0 else [1]
        args.num_layers = len(inferred_hidden_sizes)

    _, _, (x_test, y_test) = load_and_preprocess_data(args.dataset)
    model = NeuralNetwork(args)
    model.set_weights(weights)
    print(f"Successfully loaded weights from {resolved_model_path}")

    results = evaluate_model(model, x_test, y_test, args.loss)

    print("\n--- Evaluation Results ---")
    for metric in ["loss", "accuracy", "precision", "recall", "f1"]:
        print(f"{metric.capitalize()}: {results[metric]:.4f}")

    print("\nEvaluation complete!")
    return results


if __name__ == "__main__":
    main()
