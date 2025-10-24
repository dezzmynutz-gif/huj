#!/usr/bin/env python3
from __future__ import annotations
import argparse
import time
import numpy as np

from federated_rtids.io_utils import load_artifacts
from federated_rtids.realtime import RealTimeDetector
from federated_rtids.data import generate_flow


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run real-time detection simulation")
    p.add_argument("--model", type=str, default="/workspace/out/fed_model.npz")
    p.add_argument("--secs", type=float, default=5.0, help="Simulation duration in seconds")
    p.add_argument("--rate", type=float, default=20.0, help="Flows per second")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--anomaly_prob", type=float, default=0.2, help="Probability a flow is anomalous")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    model, scaler, feature_names = load_artifacts(args.model)
    detector = RealTimeDetector(model=model, scaler=scaler)

    rng = np.random.default_rng(args.seed)
    start = time.time()
    interval = 1.0 / max(1e-6, args.rate)
    n_flows = 0
    counts = {0: 0, 1: 0, 2: 0, 3: 0}

    while time.time() - start < args.secs:
        # Sample label to simulate
        if rng.random() < args.anomaly_prob:
            label = int(rng.choice([1, 2, 3]))
        else:
            label = 0
        flow = generate_flow(label, rng)
        result = detector.classify_flow(flow)
        pred = result["predicted_label"]
        counts[pred] += 1
        n_flows += 1
        if pred != 0:
            print(f"ALERT label={pred} probs={np.array(result['probs']).round(3)} hint={result['rule_hint']}")
        time.sleep(interval)
    print(f"Processed {n_flows} flows. Predictions: {counts}")


if __name__ == "__main__":
    main()
