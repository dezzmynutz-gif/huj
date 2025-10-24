#!/usr/bin/env python3
from __future__ import annotations
import argparse
import os
import time
import numpy as np

from federated_rtids.federated import federated_train
from federated_rtids.io_utils import save_artifacts


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Federated training for real-time IDS")
    p.add_argument("--num_clients", type=int, default=5)
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--local_epochs", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--samples_per_client", type=int, default=2000)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--l2", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default="/workspace/out/fed_model.npz")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    model, scaler = federated_train(
        num_clients=args.num_clients,
        rounds=args.rounds,
        local_epochs=args.local_epochs,
        batch_size=args.batch_size,
        samples_per_client=args.samples_per_client,
        lr=args.lr,
        l2=args.l2,
        seed=args.seed,
    )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    save_artifacts(args.out, model, scaler)
    dt = time.time() - t0
    print(f"Training complete. Saved model to {args.out} in {dt:.2f}s")


if __name__ == "__main__":
    main()
