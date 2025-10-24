from __future__ import annotations
import math
import numpy as np
from typing import Dict, Any


def create_rng(seed: int | None) -> np.random.Generator:
    if seed is None:
        return np.random.default_rng()
    return np.random.default_rng(seed)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def entropy_from_probs(probs: np.ndarray) -> float:
    # Compute Shannon entropy (base 2) from a probability vector
    p = probs.astype(float)
    p = p[p > 0]
    if p.size == 0:
        return 0.0
    return float(-(p * np.log2(p)).sum())


def softmax(z: np.ndarray) -> np.ndarray:
    # Numerically stable softmax over last axis
    z_max = np.max(z, axis=-1, keepdims=True)
    exp_z = np.exp(z - z_max)
    return exp_z / np.sum(exp_z, axis=-1, keepdims=True)


def one_hot(index: int, num_classes: int) -> np.ndarray:
    vec = np.zeros(num_classes, dtype=np.float32)
    vec[index] = 1.0
    return vec
