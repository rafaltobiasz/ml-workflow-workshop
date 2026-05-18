"""Overfit-one-batch sanity check.

Run:
  python -m src.overfit_one_batch --config configs/baseline.yaml --steps 200
"""

from __future__ import annotations

import argparse

import torch
from torch import nn

from .data import build_dataloaders, one_batch_loader
from .models import build_model
from .train import build_optimizer, evaluate, train_one_epoch
from .utils import get_device, load_config, set_seed


def overfit_one_batch(config_path: str, steps: int = 200) -> None:
    cfg = load_config(config_path)
    set_seed(int(cfg.get("seed", 42)))
    device = get_device(cfg["training"].get("device", "auto"))

    data = build_dataloaders(
        data_dir=cfg.get("data_dir", "data"),
        batch_size=int(cfg["training"].get("batch_size", 64)),
        seed=int(cfg.get("seed", 42)),
        shuffled_labels=bool(cfg.get("bugs", {}).get("shuffled_labels", False)),
    )
    one_batch = one_batch_loader(data.train_loader)
    model = build_model(cfg["model"], num_classes=data.num_classes).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, cfg["training"])

    print(f"Overfit-one-batch check on device={device}")
    print("Expected: loss should fall and batch accuracy should get close to 1.0.")
    for step in range(1, steps + 1):
        train_loss = train_one_epoch(
            model,
            one_batch,
            loss_fn,
            optimizer,
            device,
            log_every=9999,
        )
        if step == 1 or step % 20 == 0 or step == steps:
            loss, acc = evaluate(model, one_batch, loss_fn, device)
            print(f"step={step:03d} train_loss={train_loss:.4f} batch_loss={loss:.4f} batch_acc={acc:.4f}")

    _, final_acc = evaluate(model, one_batch, loss_fn, device)
    print("\nInterpretation:")
    if final_acc >= 0.95:
        print("The model can overfit this batch. Basic model/loss/optimizer wiring looks plausible.")
    else:
        print("The model did not overfit this batch. Check labels, learning rate, loss, model output shape, and optimizer steps.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train on one FashionMNIST batch as a sanity check.")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--steps", type=int, default=200)
    args = parser.parse_args()
    overfit_one_batch(args.config, steps=args.steps)


if __name__ == "__main__":
    main()
