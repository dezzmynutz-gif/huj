from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

@dataclass
class OnlineStandardScaler:
    feature_dim: int
    count: int = 0
    sum_: np.ndarray | None = None
    sumsq_: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.sum_ is None:
            self.sum_ = np.zeros(self.feature_dim, dtype=np.float64)
        if self.sumsq_ is None:
            self.sumsq_ = np.zeros(self.feature_dim, dtype=np.float64)

    def partial_fit(self, X: np.ndarray) -> None:
        X = np.asarray(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        self.count += int(X.shape[0])
        self.sum_ += X.sum(axis=0, dtype=np.float64)
        self.sumsq_ += np.square(X, dtype=np.float64).sum(axis=0, dtype=np.float64)

    @property
    def mean(self) -> np.ndarray:
        if self.count == 0:
            return np.zeros(self.feature_dim, dtype=np.float64)
        return self.sum_ / max(1, self.count)

    @property
    def var(self) -> np.ndarray:
        if self.count == 0:
            return np.ones(self.feature_dim, dtype=np.float64)
        mean = self.mean
        ex2 = self.sumsq_ / max(1, self.count)
        v = np.maximum(ex2 - np.square(mean), 1e-8)
        return v

    def transform(self, X: np.ndarray) -> np.ndarray:
        mu = self.mean
        sigma = np.sqrt(self.var)
        sigma[sigma < 1e-6] = 1.0
        return (X - mu) / sigma

    def get_state(self) -> Dict[str, np.ndarray | int]:
        return {
            "feature_dim": self.feature_dim,
            "count": self.count,
            "sum_": self.sum_.copy(),
            "sumsq_": self.sumsq_.copy(),
        }

    @staticmethod
    def from_state(state: Dict[str, np.ndarray | int]) -> "OnlineStandardScaler":
        scaler = OnlineStandardScaler(feature_dim=int(state["feature_dim"]))
        scaler.count = int(state["count"]) if isinstance(state["count"], (int, np.integer)) else int(state["count"])  # type: ignore
        scaler.sum_ = np.array(state["sum_"], dtype=np.float64)
        scaler.sumsq_ = np.array(state["sumsq_"], dtype=np.float64)
        return scaler


def combine_scaler_stats(stats_list: List[Dict[str, np.ndarray | int]]) -> Dict[str, np.ndarray | int]:
    if not stats_list:
        raise ValueError("stats_list is empty")
    feature_dim = int(stats_list[0]["feature_dim"])  # type: ignore
    total_count = 0
    total_sum = np.zeros(feature_dim, dtype=np.float64)
    total_sumsq = np.zeros(feature_dim, dtype=np.float64)
    for s in stats_list:
        total_count += int(s["count"])  # type: ignore
        total_sum += np.array(s["sum_"], dtype=np.float64)
        total_sumsq += np.array(s["sumsq_"], dtype=np.float64)
    return {
        "feature_dim": feature_dim,
        "count": total_count,
        "sum_": total_sum,
        "sumsq_": total_sumsq,
    }
