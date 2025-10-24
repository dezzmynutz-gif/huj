from __future__ import annotations
import time
from dataclasses import dataclass
from typing import Dict, Any, Tuple
import numpy as np

from .data import vectorize_flow, FEATURE_SPEC
from .model import MultinomialLogisticRegression
from .scaler import OnlineStandardScaler


@dataclass
class RealTimeDetector:
    model: MultinomialLogisticRegression
    scaler: OnlineStandardScaler

    # Simple rule thresholds to augment model decisions
    ddos_pps_threshold: float = 2000.0
    scan_unique_ports_threshold: float = 10.0
    failed_auth_threshold: float = 0.2

    def classify_flow(self, flow: Dict[str, float]) -> Dict[str, Any]:
        x = vectorize_flow(flow).reshape(1, -1)
        xs = self.scaler.transform(x)
        probs = self.model.predict_proba(xs)[0]
        pred = int(np.argmax(probs))
        # Rule-based hints
        ddos_hint = flow.get("packets_per_second", 0.0) >= self.ddos_pps_threshold
        scanning_hint = flow.get("unique_dst_ports_window", 0.0) >= self.scan_unique_ports_threshold
        failed_auth_hint = flow.get("failed_auth_rate", 0.0) >= self.failed_auth_threshold
        hint_label = None
        if ddos_hint:
            hint_label = 1
        elif flow.get("payload_entropy", 0.0) >= 6.8 and flow.get("dst_port_is_registered", 0.0) > 0.5:
            hint_label = 2
        elif scanning_hint or failed_auth_hint:
            hint_label = 3
        fused = pred
        if hint_label is not None and hint_label != 0 and probs[hint_label] < 0.6 and probs[0] < 0.9:
            fused = hint_label
        return {
            "predicted_label": fused,
            "probs": probs.tolist(),
            "rule_hint": hint_label,
        }
