from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn

from .data import build_dataloaders
from .models import build_model
from .train import evaluate
from .utils import get_device, load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device(cfg["training"].get("device", "auto"))
    data = build_dataloaders(
        data_dir=cfg.get("data_dir", "data"),
        batch_size=int(cfg["training"].get("batch_size", 64)),
        seed=int(cfg.get("seed", 42)),
    )
    model = build_model(cfg["model"], num_classes=data.num_classes).to(device)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_loss, test_acc = evaluate(model, data.test_loader, nn.CrossEntropyLoss(), device)
    print(f"checkpoint={args.checkpoint}")
    print(f"test_loss={test_loss:.4f}")
    print(f"test_accuracy={test_acc:.4f}")


if __name__ == "__main__":
    main()
