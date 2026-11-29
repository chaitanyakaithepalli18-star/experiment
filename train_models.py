"""Train MNIST MLP (scikit-learn) and CNN (vectorized NumPy) models on
Dariel Dato-on's `oddrationale/mnist-in-csv` dataset and export weights to JS.
"""

import json
import os
import time
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from sklearn.neural_network import MLPClassifier

DATASET_URL = "https://www.kaggle.com/api/v1/datasets/download/oddrationale/mnist-in-csv"
DATA_DIR = Path(__file__).resolve().parent / "data"


def ensure_oddrationale_csv(data_dir: Path = DATA_DIR) -> tuple[Path, Path]:
    """Ensure mnist_train.csv and mnist_test.csv from oddrationale/mnist-in-csv exist locally."""
    train_csv = data_dir / "mnist_train.csv"
    test_csv = data_dir / "mnist_test.csv"
    if train_csv.exists() and test_csv.exists():
        return train_csv, test_csv

    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "mnist-in-csv.zip"
    print(f"Downloading oddrationale/mnist-in-csv to {zip_path}...")
    with requests.get(DATASET_URL, stream=True, allow_redirects=True, timeout=60) as resp:
        resp.raise_for_status()
        with open(zip_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir)
    zip_path.unlink(missing_ok=True)

    if not train_csv.exists() or not test_csv.exists():
        raise FileNotFoundError(
            f"Expected mnist_train.csv and mnist_test.csv in {data_dir} after extraction."
        )
    return train_csv, test_csv


def load_mnist(data_dir: Path = DATA_DIR):
    """Load Dariel Dato-on's oddrationale/mnist-in-csv train and test splits."""
    train_csv, test_csv = ensure_oddrationale_csv(data_dir)
    print(f"Loading {train_csv.name} and {test_csv.name}...")
    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)

    y_train = train_df.iloc[:, 0].to_numpy(dtype=np.int64)
    X_train = train_df.iloc[:, 1:].to_numpy(dtype=np.float32) / 255.0
    y_test = test_df.iloc[:, 0].to_numpy(dtype=np.int64)
    X_test = test_df.iloc[:, 1:].to_numpy(dtype=np.float32) / 255.0
    return X_train, y_train, X_test, y_test


def train_mlp(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    t0 = time.time()
    mlp = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=256,
        learning_rate_init=1e-3,
        max_iter=25,
        early_stopping=True,
        n_iter_no_change=5,
        random_state=42,
        verbose=False,
    )
    mlp.fit(X_train, y_train)
    acc = float(mlp.score(X_test, y_test))
    print(f"MLP test accuracy: {acc * 100:.2f}% (trained in {time.time() - t0:.1f}s)")

    return {
        "name": "MLP (784 -> 128 -> 64 -> 10)",
        "accuracy": round(acc, 4),
        "layers": [
            {
                "W": np.round(w.T, 4).tolist(),  # shape: [out, in] for fast dot product in JS
                "b": np.round(b, 4).tolist(),
            }
            for w, b in zip(mlp.coefs_, mlp.intercepts_)
        ],
    }


# --- Vectorized NumPy CNN ---

def im2col(x: np.ndarray, kh: int, kw: int) -> np.ndarray:
    """Extract sliding patches of shape (N * oh * ow, C * kh * kw)."""
    N, C, H, W = x.shape
    oh = H - kh + 1
    ow = W - kw + 1
    shape = (N, C, oh, ow, kh, kw)
    strides = (
        x.strides[0],
        x.strides[1],
        x.strides[2],
        x.strides[3],
        x.strides[2],
        x.strides[3],
    )
    patches = np.lib.stride_tricks.as_strided(x, shape=shape, strides=strides)
    # (N, oh, ow, C, kh, kw) -> (N * oh * ow, C * kh * kw)
    return patches.transpose(0, 2, 3, 1, 4, 5).reshape(N * oh * ow, C * kh * kw)


def col2im(dcol: np.ndarray, x_shape: tuple, kh: int, kw: int) -> np.ndarray:
    """Inverse of im2col for valid convolution."""
    N, C, H, W = x_shape
    oh = H - kh + 1
    ow = W - kw + 1
    dpatches = dcol.reshape(N, oh, ow, C, kh, kw).transpose(0, 3, 1, 2, 4, 5)
    dx = np.zeros(x_shape, dtype=np.float32)
    for i in range(kh):
        for j in range(kw):
            dx[:, :, i : i + oh, j : j + ow] += dpatches[:, :, :, :, i, j]
    return dx


class Conv2D:
    def __init__(self, in_c: int, out_c: int, k: int = 3, rng=None):
        scale = np.sqrt(2.0 / (in_c * k * k))
        self.W = (rng.standard_normal((out_c, in_c, k, k)) * scale).astype(np.float32)
        self.b = np.zeros(out_c, dtype=np.float32)
        self.k = k
        self.in_c = in_c
        self.out_c = out_c
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x_shape = x.shape
        N, _, H, W = x.shape
        oh = H - self.k + 1
        ow = W - self.k + 1
        self.col = im2col(x, self.k, self.k)  # (N*oh*ow, in_c*k*k)
        W_col = self.W.reshape(self.out_c, -1).T  # (in_c*k*k, out_c)
        out = self.col @ W_col + self.b  # (N*oh*ow, out_c)
        return out.reshape(N, oh, ow, self.out_c).transpose(0, 3, 1, 2)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        N, C_out, oh, ow = dout.shape
        dout_flat = dout.transpose(0, 2, 3, 1).reshape(N * oh * ow, C_out)
        self.db = dout_flat.sum(axis=0)
        dW_col = self.col.T @ dout_flat  # (in_c*k*k, out_c)
        self.dW = dW_col.T.reshape(self.W.shape)
        W_col = self.W.reshape(self.out_c, -1)  # (out_c, in_c*k*k)
        dcol = dout_flat @ W_col
        return col2im(dcol, self.x_shape, self.k, self.k)


class MaxPool2x2:
    def forward(self, x: np.ndarray) -> np.ndarray:
        N, C, H, W = x.shape
        H2, W2 = (H // 2) * 2, (W // 2) * 2
        self.x_shape = x.shape
        x_crop = x[:, :, :H2, :W2]
        x_reshaped = x_crop.reshape(N, C, H2 // 2, 2, W2 // 2, 2)
        out = x_reshaped.max(axis=(3, 5))
        # Store mask for backward
        self.mask = x_reshaped == out[:, :, :, None, :, None]
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        N, C, H, W = self.x_shape
        H2, W2 = (H // 2) * 2, (W // 2) * 2
        dx = np.zeros(self.x_shape, dtype=np.float32)
        dx_crop = self.mask * dout[:, :, :, None, :, None]
        # Normalize in case of ties
        counts = self.mask.sum(axis=(3, 5), keepdims=True)
        dx_crop = dx_crop / np.maximum(counts, 1)
        dx[:, :, :H2, :W2] = dx_crop.reshape(N, C, H2, W2)
        return dx


class Dense:
    def __init__(self, in_f: int, out_f: int, rng=None):
        scale = np.sqrt(2.0 / in_f)
        self.W = (rng.standard_normal((in_f, out_f)) * scale).astype(np.float32)
        self.b = np.zeros(out_f, dtype=np.float32)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def forward(self, x: np.ndarray) -> np.ndarray:
        self.x = x
        return x @ self.W + self.b

    def backward(self, dout: np.ndarray) -> np.ndarray:
        self.dW = self.x.T @ dout
        self.db = dout.sum(axis=0)
        return dout @ self.W.T


def train_cnn(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    t0 = time.time()
    rng = np.random.default_rng(42)

    conv1 = Conv2D(1, 8, 3, rng)
    pool1 = MaxPool2x2()
    conv2 = Conv2D(8, 16, 3, rng)
    pool2 = MaxPool2x2()
    fc1 = Dense(16 * 5 * 5, 64, rng)
    fc2 = Dense(64, 10, rng)

    params = [
        (conv1.W, conv1.dW), (conv1.b, conv1.db),
        (conv2.W, conv2.dW), (conv2.b, conv2.db),
        (fc1.W, fc1.dW), (fc1.b, fc1.db),
        (fc2.W, fc2.dW), (fc2.b, fc2.db),
    ]
    # Adam state
    m = [np.zeros_like(p) for p, _ in params]
    v = [np.zeros_like(p) for p, _ in params]
    lr = 0.003
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0

    X_tr = X_train.reshape(-1, 1, 28, 28)
    X_te = X_test.reshape(-1, 1, 28, 28)

    def forward_logits(xb: np.ndarray):
        z1 = conv1.forward(xb)
        a1 = np.maximum(0, z1)
        p1 = pool1.forward(a1)
        z2 = conv2.forward(p1)
        a2 = np.maximum(0, z2)
        p2 = pool2.forward(a2)
        flat = p2.reshape(xb.shape[0], -1)
        z3 = fc1.forward(flat)
        a3 = np.maximum(0, z3)
        logits = fc2.forward(a3)
        return logits, (z1, z2, z3, p2.shape)

    epochs = 5
    batch_size = 256
    N = X_tr.shape[0]

    for epoch in range(epochs):
        perm = rng.permutation(N)
        for i in range(0, N, batch_size):
            idx = perm[i : i + batch_size]
            xb = X_tr[idx]
            yb = y_train[idx]
            B = xb.shape[0]

            logits, (z1, z2, z3, p2_shape) = forward_logits(xb)
            shifted = logits - logits.max(axis=1, keepdims=True)
            exp_s = np.exp(shifted)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)

            dlogits = probs.copy()
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            da3 = fc2.backward(dlogits)
            dz3 = da3 * (z3 > 0)
            dflat = fc1.backward(dz3)
            dp2 = dflat.reshape(p2_shape)
            da2 = pool2.backward(dp2)
            dz2 = da2 * (z2 > 0)
            dp1 = conv2.backward(dz2)
            da1 = pool1.backward(dp1)
            dz1 = da1 * (z1 > 0)
            conv1.backward(dz1)

            step += 1
            # Refresh param gradient references
            grads = [
                conv1.dW, conv1.db,
                conv2.dW, conv2.db,
                fc1.dW, fc1.db,
                fc2.dW, fc2.db,
            ]
            for j, ((p, _), g) in enumerate(zip(params, grads)):
                m[j] = beta1 * m[j] + (1 - beta1) * g
                v[j] = beta2 * v[j] + (1 - beta2) * (g * g)
                m_hat = m[j] / (1 - beta1 ** step)
                v_hat = v[j] / (1 - beta2 ** step)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)

        # Evaluate epoch
        logits_te, _ = forward_logits(X_te)
        preds = logits_te.argmax(axis=1)
        acc = float((preds == y_test).mean())
        print(f"CNN epoch {epoch + 1}/{epochs} test accuracy: {acc * 100:.2f}%")

    print(f"CNN trained in {time.time() - t0:.1f}s")
    return {
        "name": "CNN (Conv 8x3x3 -> Pool -> Conv 16x3x3 -> Pool -> 64 -> 10)",
        "accuracy": round(acc, 4),
        "conv1": {
            "W": np.round(conv1.W, 4).tolist(),  # [8, 1, 3, 3]
            "b": np.round(conv1.b, 4).tolist(),
        },
        "conv2": {
            "W": np.round(conv2.W, 4).tolist(),  # [16, 8, 3, 3]
            "b": np.round(conv2.b, 4).tolist(),
        },
        "fc1": {
            "W": np.round(fc1.W.T, 4).tolist(),  # [64, 400]
            "b": np.round(fc1.b, 4).tolist(),
        },
        "fc2": {
            "W": np.round(fc2.W.T, 4).tolist(),  # [10, 64]
            "b": np.round(fc2.b, 4).tolist(),
        },
    }


def main():
    X_train, y_train, X_test, y_test = load_mnist()
    mlp_data = train_mlp(X_train, y_train, X_test, y_test)
    cnn_data = train_cnn(X_train, y_train, X_test, y_test)

    payload = {"mlp": mlp_data, "cnn": cnn_data}
    with open("weights.js", "w", encoding="utf-8") as f:
        f.write("window.DIGIT_MODELS = ")
        json.dump(payload, f, separators=(",", ":"))
        f.write(";\n")
    print("Exported weights.js successfully.")


if __name__ == "__main__":
    main()
