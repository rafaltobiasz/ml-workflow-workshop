"""Small broken-training exercises for the workshop.

Examples:
  python -m src.debug_lab --bug normal --steps 30
  python -m src.debug_lab --bug wrong_lr --steps 30
  python -m src.debug_lab --bug shuffled_labels --steps 30
  python -m src.debug_lab --bug no_zero_grad --steps 30
  python -m src.debug_lab --bug eval_mode --steps 30
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import torch
from torch import nn

from .data import build_dataloaders
from .models import build_model
from .train import build_optimizer, evaluate
from .utils import get_device, load_config, set_seed


@dataclass(frozen=True)
class BugInfo:
    expected: str
    hint: str


BUGS = {
    "normal": BugInfo(
        expected="Loss should usually go down and accuracy should beat random guessing.",
        hint="This is the reference behavior. Compare broken cases against it.",
    ),
    "wrong_lr": BugInfo(
        expected="A very high learning rate can make loss unstable or prevent learning.",
        hint="Try lowering training.lr in the config and rerun.",
    ),
    "shuffled_labels": BugInfo(
        expected="Training labels are randomized, so test accuracy should stay poor.",
        hint="Inspect labels and run the overfit-one-batch check on real labels.",
    ),
    "no_zero_grad": BugInfo(
        expected="Gradients accumulate across steps, often making training noisy or unstable.",
        hint="Check whether optimizer.zero_grad() is called once per optimization step.",
    ),
    "eval_mode": BugInfo(
        expected="The model is accidentally left in eval mode during training.",
        hint="Check model.train() before training and model.eval() only for evaluation.",
    ),
}


def inspect_batch(config_path: str, bug: str) -> None:
    cfg = load_config(config_path)
    data = build_dataloaders(
        data_dir=cfg.get("data_dir", "data"),
        batch_size=int(cfg["training"].get("batch_size", 64)),
        seed=int(cfg.get("seed", 42)),
        shuffled_labels=bug == "shuffled_labels",
    )
    x, y = next(iter(data.train_loader))
    print("Batch sanity check")
    print(f"X shape: {tuple(x.shape)}")
    print(f"y shape: {tuple(y.shape)}")
    print(f"X min/max/mean/std: {x.min():.3f} / {x.max():.3f} / {x.mean():.3f} / {x.std():.3f}")
    print(f"Labels sample: {y[:20].tolist()}")
    print(f"Unique labels in batch: {sorted(y.unique().tolist())}")


def run_debug_case(config_path: str, bug: str, steps: int) -> None:
    cfg = load_config(config_path)
    set_seed(int(cfg.get("seed", 42)))
    training_cfg = dict(cfg["training"])
    if bug == "wrong_lr":
        training_cfg["lr"] = 10.0

    device = get_device(training_cfg.get("device", "auto"))
    data = build_dataloaders(
        data_dir=cfg.get("data_dir", "data"),
        batch_size=int(training_cfg.get("batch_size", 64)),
        seed=int(cfg.get("seed", 42)),
        shuffled_labels=bug == "shuffled_labels",
    )
    model = build_model(cfg["model"], num_classes=data.num_classes).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, training_cfg)

    print(f"\nDebug lab bug mode: {bug}")
    print(f"Expected symptom: {BUGS[bug].expected}")
    print(f"Device: {device}")
    print(f"Learning rate: {training_cfg.get('lr')}")

    if bug == "eval_mode":
        model.eval()
    else:
        model.train()

    train_iter = iter(data.train_loader)
    for step in range(1, steps + 1):
        try:
            x, y = next(train_iter)
        except StopIteration:
            train_iter = iter(data.train_loader)
            x, y = next(train_iter)

        x, y = x.to(device), y.to(device)
        pred = model(x)
        loss = loss_fn(pred, y)
        loss.backward()
        optimizer.step()
        if bug != "no_zero_grad":
            optimizer.zero_grad(set_to_none=True)

        if step == 1 or step % 5 == 0 or step == steps:
            with torch.no_grad():
                batch_acc = (pred.argmax(dim=1) == y).float().mean().item()
            print(f"step={step:03d} train_loss={loss.item():.4f} batch_acc={batch_acc:.4f}")

    test_loss, test_acc = evaluate(model, data.test_loader, loss_fn, device, max_batches=10)
    print(f"\nShort evaluation: test_loss={test_loss:.4f} test_accuracy={test_acc:.4f}")
    print(f"Hint: {BUGS[bug].hint}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a short ML debugging exercise on FashionMNIST.",
        epilog=(
            "Examples: python -m src.debug_lab --bug wrong_lr --steps 30 | "
            "python -m src.debug_lab --bug shuffled_labels --steps 30"
        ),
    )
    parser.add_argument("--bug", choices=sorted(BUGS), default="normal")
    parser.add_argument("--config", default="configs/baseline.yaml")
    parser.add_argument("--steps", type=int, default=30)
    args = parser.parse_args()

    inspect_batch(args.config, args.bug)
    run_debug_case(args.config, args.bug, args.steps)


if __name__ == "__main__":
    main()
