from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np

from .data import FEATURE_SPEC, make_client_dataset
from .model import MultinomialLogisticRegression
from .scaler import OnlineStandardScaler, combine_scaler_stats


@dataclass
class ClientNode:
    client_id: int
    class_weights: np.ndarray  # length 4
    num_samples: int
    seed: int

    X: np.ndarray | None = None
    y: np.ndarray | None = None

    def init_data(self) -> None:
        self.X, self.y = make_client_dataset(self.num_samples, self.class_weights, seed=self.seed)

    def local_scaler_stats(self) -> dict:
        scaler = OnlineStandardScaler(FEATURE_SPEC.dim)
        scaler.partial_fit(self.X)  # type: ignore
        return scaler.get_state()

    def local_train(
        self,
        global_model: MultinomialLogisticRegression,
        scaler: OnlineStandardScaler,
        local_epochs: int,
        batch_size: int,
        lr: float,
        l2: float,
        seed: int,
    ) -> Tuple[dict, int]:
        # Copy model
        model = MultinomialLogisticRegression(global_model.num_features, global_model.num_classes)
        model.weights = global_model.weights.copy()
        model.bias = global_model.bias.copy()
        # Standardize features using global scaler
        Xs = scaler.transform(self.X)  # type: ignore
        ys = self.y  # type: ignore
        rng = np.random.default_rng(seed)
        for _ in range(local_epochs):
            model.fit_epoch(Xs, ys, lr=lr, l2=l2, batch_size=batch_size, rng=rng)
        return model.get_state(), int(Xs.shape[0])


@dataclass
class FedServer:
    num_clients: int
    clients: List[ClientNode]
    model: MultinomialLogisticRegression
    scaler: OnlineStandardScaler

    def aggregate_models(self, client_states: List[Tuple[dict, int]]) -> None:
        # Weighted average by number of samples
        total = sum(n for _, n in client_states)
        if total == 0:
            return
        new_W = np.zeros_like(self.model.weights)
        new_b = np.zeros_like(self.model.bias)
        for state, n in client_states:
            w = np.array(state["weights"], dtype=np.float32)
            b = np.array(state["bias"], dtype=np.float32)
            weight = n / total
            new_W += weight * w
            new_b += weight * b
        self.model.weights = new_W
        self.model.bias = new_b

    def aggregate_scalers(self, scaler_states: List[dict]) -> None:
        agg = combine_scaler_stats(scaler_states)
        self.scaler = OnlineStandardScaler.from_state(agg)


def federated_train(
    num_clients: int = 5,
    rounds: int = 5,
    local_epochs: int = 2,
    batch_size: int = 128,
    samples_per_client: int = 2000,
    lr: float = 0.05,
    l2: float = 1e-4,
    seed: int = 42,
) -> Tuple[MultinomialLogisticRegression, OnlineStandardScaler]:
    rng = np.random.default_rng(seed)
    # Create clients with non-iid distributions
    clients: List[ClientNode] = []
    for cid in range(num_clients):
        base = np.array([0.7, 0.1, 0.1, 0.1])
        # Skew each client towards one anomaly type
        skew_idx = cid % 4
        skew = np.zeros(4)
        skew[skew_idx] = 0.2
        weights = base + skew
        weights /= weights.sum()
        clients.append(ClientNode(
            client_id=cid,
            class_weights=weights,
            num_samples=samples_per_client,
            seed=int(rng.integers(0, 1_000_000)),
        ))
    for c in clients:
        c.init_data()

    model = MultinomialLogisticRegression(num_features=FEATURE_SPEC.dim, num_classes=4)
    scaler = OnlineStandardScaler(FEATURE_SPEC.dim)
    server = FedServer(num_clients=num_clients, clients=clients, model=model, scaler=scaler)

    for r in range(rounds):
        # 1) Aggregate scaler stats first
        scaler_states = [c.local_scaler_stats() for c in clients]
        server.aggregate_scalers(scaler_states)
        # 2) Broadcast scaler and model, clients train locally
        client_states: List[Tuple[dict, int]] = []
        for c in clients:
            st, n = c.local_train(server.model, server.scaler, local_epochs, batch_size, lr, l2, seed=int(rng.integers(0, 1_000_000)))
            client_states.append((st, n))
        # 3) Aggregate models
        server.aggregate_models(client_states)
    return server.model, server.scaler
