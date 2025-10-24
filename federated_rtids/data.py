from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Dict, Tuple, List
import numpy as np

from .utils import create_rng, clamp


@dataclass(frozen=True)
class FeatureSpec:
    names: List[str]

    @property
    def dim(self) -> int:
        return len(self.names)


FEATURE_NAMES: List[str] = [
    # Continuous
    "packets_per_second",            # traffic volume
    "bytes_per_packet",              # size characteristic
    "connection_duration",           # seconds
    "payload_entropy",               # 0..8 approx
    "unique_dst_ports_window",       # scanning heuristic
    # Binary (0/1) indicators
    "src_port_is_well_known",
    "src_port_is_registered",
    "src_port_is_dynamic",
    "dst_port_is_well_known",
    "dst_port_is_registered",
    "dst_port_is_dynamic",
    "is_tcp",
    "is_udp",
    "is_icmp",
    "syn_flag_rate",                 # 0..1
    "failed_auth_rate",              # 0..1
]

FEATURE_SPEC = FeatureSpec(FEATURE_NAMES)


def _sample_port_group(rng: np.random.Generator) -> Tuple[int, Tuple[int, int, int]]:
    # Return (port, one-hot group flags)
    r = rng.random()
    if r < 0.5:
        port = int(rng.integers(0, 1024))
        group = (1, 0, 0)
    elif r < 0.9:
        port = int(rng.integers(1024, 49152))
        group = (0, 1, 0)
    else:
        port = int(rng.integers(49152, 65536))
        group = (0, 0, 1)
    return port, group


def _choose_protocol(rng: np.random.Generator, probs=(0.7, 0.25, 0.05)) -> Tuple[str, Tuple[int, int, int]]:
    # probs for TCP, UDP, ICMP
    proto_idx = int(rng.choice(3, p=np.array(probs)))
    if proto_idx == 0:
        return "TCP", (1, 0, 0)
    if proto_idx == 1:
        return "UDP", (0, 1, 0)
    return "ICMP", (0, 0, 1)


def generate_flow(label: int, rng: np.random.Generator) -> Dict[str, float]:
    # Generate a synthetic flow with semantics per class
    # Base normal distributions
    packets_per_second = float(rng.normal(loc=200, scale=50))
    bytes_per_packet = float(rng.normal(loc=600, scale=120))
    connection_duration = float(rng.normal(loc=5.0, scale=1.0))
    payload_entropy = float(rng.normal(loc=5.8, scale=0.5))  # 0..8
    unique_dst_ports_window = float(rng.normal(loc=2.0, scale=1.0))
    syn_flag_rate = float(rng.beta(2.5, 10.0))
    failed_auth_rate = float(rng.beta(1.2, 30.0))

    src_port, src_group = _sample_port_group(rng)
    dst_port, dst_group = _sample_port_group(rng)
    proto, proto_flags = _choose_protocol(rng)

    # Adjust by class semantics
    if label == 1:  # DDoS
        packets_per_second = float(rng.normal(loc=5000, scale=800))
        bytes_per_packet = float(rng.normal(loc=400, scale=90))
        connection_duration = float(rng.normal(loc=1.2, scale=0.4))
        payload_entropy = float(rng.normal(loc=6.0, scale=0.4))
        syn_flag_rate = float(rng.beta(8.0, 2.0))  # many SYNs
        # Prefer UDP/TCP
        proto, proto_flags = _choose_protocol(rng, probs=(0.6, 0.35, 0.05))
        unique_dst_ports_window = float(rng.normal(loc=3.0, scale=1.0))
        # Often targets 80/443
        dst_group = (1, 0, 0)
    elif label == 2:  # Malware C2/beacon
        packets_per_second = float(rng.normal(loc=50, scale=15))
        bytes_per_packet = float(rng.normal(loc=300, scale=80))
        connection_duration = float(rng.normal(loc=30.0, scale=8.0))
        payload_entropy = float(rng.normal(loc=7.2, scale=0.3))
        syn_flag_rate = float(rng.beta(2.0, 4.0))
        failed_auth_rate = float(rng.beta(1.5, 20.0))
        # Uncommon dst ports
        dst_group = (0, 1, 0) if rng.random() < 0.8 else (0, 0, 1)
        proto, proto_flags = _choose_protocol(rng, probs=(0.65, 0.3, 0.05))
        unique_dst_ports_window = float(rng.normal(loc=2.0, scale=0.8))
    elif label == 3:  # Intrusion/scan
        packets_per_second = float(rng.normal(loc=350, scale=120))
        bytes_per_packet = float(rng.normal(loc=500, scale=150))
        connection_duration = float(rng.normal(loc=2.0, scale=0.7))
        payload_entropy = float(rng.normal(loc=5.5, scale=0.6))
        syn_flag_rate = float(rng.beta(6.0, 3.0))
        failed_auth_rate = float(rng.beta(4.0, 5.0))  # many failures
        proto, proto_flags = _choose_protocol(rng, probs=(0.75, 0.2, 0.05))
        unique_dst_ports_window = float(rng.normal(loc=20.0, scale=5.0))
        # Target well-known ports often
        dst_group = (1, 0, 0) if rng.random() < 0.7 else (0, 1, 0)
    else:  # Normal
        pass

    # Clamp to sensible ranges
    packets_per_second = clamp(packets_per_second, 1.0, 20000.0)
    bytes_per_packet = clamp(bytes_per_packet, 40.0, 1500.0)
    connection_duration = clamp(connection_duration, 0.05, 240.0)
    payload_entropy = clamp(payload_entropy, 0.0, 8.0)
    unique_dst_ports_window = clamp(unique_dst_ports_window, 0.0, 1000.0)
    syn_flag_rate = clamp(syn_flag_rate, 0.0, 1.0)
    failed_auth_rate = clamp(failed_auth_rate, 0.0, 1.0)

    flow = {
        "packets_per_second": packets_per_second,
        "bytes_per_packet": bytes_per_packet,
        "connection_duration": connection_duration,
        "payload_entropy": payload_entropy,
        "unique_dst_ports_window": unique_dst_ports_window,
        "src_port_is_well_known": float(src_group[0]),
        "src_port_is_registered": float(src_group[1]),
        "src_port_is_dynamic": float(src_group[2]),
        "dst_port_is_well_known": float(dst_group[0]),
        "dst_port_is_registered": float(dst_group[1]),
        "dst_port_is_dynamic": float(dst_group[2]),
        "is_tcp": float(proto_flags[0]),
        "is_udp": float(proto_flags[1]),
        "is_icmp": float(proto_flags[2]),
        "syn_flag_rate": syn_flag_rate,
        "failed_auth_rate": failed_auth_rate,
    }
    return flow


def vectorize_flow(flow: Dict[str, float]) -> np.ndarray:
    return np.array([flow[name] for name in FEATURE_NAMES], dtype=np.float32)


def make_client_dataset(
    num_samples: int,
    class_weights: np.ndarray | List[float],
    seed: int | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = create_rng(seed)
    class_weights = np.array(class_weights, dtype=float)
    class_weights = class_weights / class_weights.sum()

    labels = rng.choice(4, size=num_samples, p=class_weights)
    X = np.zeros((num_samples, FEATURE_SPEC.dim), dtype=np.float32)
    y = labels.astype(np.int64)
    for i, label in enumerate(labels):
        flow = generate_flow(int(label), rng)
        X[i] = vectorize_flow(flow)
    return X, y
