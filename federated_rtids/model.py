from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from typing import Tuple

from .utils import softmax


@dataclass
class MultinomialLogisticRegression:
    num_features: int
    num_classes: int
    weights: np.ndarray | None = None  # shape (C, F)
    bias: np.ndarray | None = None     # shape (C,)

    def __post_init__(self) -> None:
        if self.weights is None:
            limit = 0.01
            self.weights = np.random.default_rng().uniform(-limit, limit, size=(self.num_classes, self.num_features)).astype(np.float32)
        if self.bias is None:
            self.bias = np.zeros(self.num_classes, dtype=np.float32)

    def forward(self, X: np.ndarray) -> np.ndarray:
        return X @ self.weights.T + self.bias  # logits

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = self.forward(X)
        return softmax(logits)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1).astype(np.int64)

    def fit_epoch(
        self,
        X: np.ndarray,
        y: np.ndarray,
        lr: float = 0.05,
        l2: float = 1e-4,
        batch_size: int = 128,
        shuffle: bool = True,
        rng: np.random.Generator | None = None,
    ) -> float:
        if rng is None:
            rng = np.random.default_rng()
        n = X.shape[0]
        idx = np.arange(n)
        if shuffle:
            rng.shuffle(idx)
        Xs = X[idx]
        ys = y[idx]
        total_loss = 0.0
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            xb = Xs[start:end]
            yb = ys[start:end]
            logits = self.forward(xb)
            probs = softmax(logits)
            # One-hot labels
            C = self.num_classes
            y_onehot = np.zeros((yb.shape[0], C), dtype=np.float32)
            y_onehot[np.arange(yb.shape[0]), yb] = 1.0
            # Cross-entropy loss + L2
            eps = 1e-9
            ce = -np.sum(y_onehot * np.log(probs + eps)) / yb.shape[0]
            l2_term = 0.5 * l2 * np.sum(self.weights * self.weights)
            total_loss += float(ce + l2_term)
            # Gradients
            grad_logits = (probs - y_onehot) / yb.shape[0]
            grad_W = grad_logits.T @ xb + l2 * self.weights
            grad_b = grad_logits.sum(axis=0)
            self.weights -= lr * grad_W
            self.bias -= lr * grad_b
        return total_loss / max(1, (n + batch_size - 1) // batch_size)

    def get_state(self) -> dict:
        return {
            "num_features": self.num_features,
            "num_classes": self.num_classes,
            "weights": self.weights.copy(),
            "bias": self.bias.copy(),
        }

    @staticmethod
    def from_state(state: dict) -> "MultinomialLogisticRegression":
        model = MultinomialLogisticRegression(
            num_features=int(state["num_features"]),
            num_classes=int(state["num_classes"]),
        )
        model.weights = np.array(state["weights"], dtype=np.float32)
        model.bias = np.array(state["bias"], dtype=np.float32)
        return model
