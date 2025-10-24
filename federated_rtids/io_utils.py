from __future__ import annotations
from typing import Tuple, Dict, Any, List
import numpy as np

from .model import MultinomialLogisticRegression
from .scaler import OnlineStandardScaler
from .data import FEATURE_SPEC


def save_artifacts(path: str, model: MultinomialLogisticRegression, scaler: OnlineStandardScaler, feature_names: List[str] | None = None) -> None:
    if feature_names is None:
        feature_names = FEATURE_SPEC.names
    state = model.get_state()
    sc_state = scaler.get_state()
    np.savez_compressed(
        path,
        num_features=state["num_features"],
        num_classes=state["num_classes"],
        weights=state["weights"],
        bias=state["bias"],
        scaler_feature_dim=sc_state["feature_dim"],
        scaler_count=sc_state["count"],
        scaler_sum=sc_state["sum_"],
        scaler_sumsq=sc_state["sumsq_"],
        feature_names=np.array(feature_names),
    )


def load_artifacts(path: str) -> Tuple[MultinomialLogisticRegression, OnlineStandardScaler, List[str]]:
    data = np.load(path, allow_pickle=True)
    num_features = int(data["num_features"])  # type: ignore
    num_classes = int(data["num_classes"])    # type: ignore
    model = MultinomialLogisticRegression(num_features=num_features, num_classes=num_classes)
    model.weights = data["weights"].astype(np.float32)
    model.bias = data["bias"].astype(np.float32)
    scaler_state = {
        "feature_dim": int(data["scaler_feature_dim"]),
        "count": int(data["scaler_count"]),
        "sum_": data["scaler_sum"].astype(np.float64),
        "sumsq_": data["scaler_sumsq"].astype(np.float64),
    }
    scaler = OnlineStandardScaler.from_state(scaler_state)
    feature_names = list(data["feature_names"].tolist())  # type: ignore
    return model, scaler, feature_names
