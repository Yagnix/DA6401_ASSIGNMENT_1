import numpy as np
from keras.datasets import mnist, fashion_mnist
from sklearn.model_selection import train_test_split


def load_and_preprocess_data(dataset_name="fashion_mnist"):
    if dataset_name == "mnist":
        (x_train_raw, y_train_raw), (x_test_raw, y_test_raw) = mnist.load_data()
    elif dataset_name == "fashion_mnist":
        (x_train_raw, y_train_raw), (x_test_raw, y_test_raw) = fashion_mnist.load_data()
    else:
        raise ValueError("dataset_name must be either 'mnist' or 'fashion_mnist'")

    x_train = x_train_raw.reshape(x_train_raw.shape[0], 784).astype(np.float32) / 255.0
    x_test = x_test_raw.reshape(x_test_raw.shape[0], 784).astype(np.float32) / 255.0

    x_train, x_val, y_train_labels, y_val_labels = train_test_split(
        x_train,
        y_train_raw,
        test_size=0.1,
        random_state=42,
        stratify=y_train_raw,
    )

    num_classes = 10
    y_train = np.eye(num_classes, dtype=np.float32)[y_train_labels]
    y_val = np.eye(num_classes, dtype=np.float32)[y_val_labels]
    y_test = np.eye(num_classes, dtype=np.float32)[y_test_raw]

    return (x_train, y_train), (x_val, y_val), (x_test, y_test)
