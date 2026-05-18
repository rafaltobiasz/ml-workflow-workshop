from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path
from typing import Dict, Tuple

import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from .data import build_dataloaders
from .models import build_model
from .utils import (
    RunResult,
    append_result_csv,
    ensure_dirs,
    get_device,
    load_config,
    now_run_id,
    save_json,
    set_seed,
    timestamp_now,
)


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    log_every: int = 100,
    max_batches: int | None = None,
    writer: SummaryWriter | None = None,
    global_step: int = 0,
) -> float:
    model.train()
    total_loss = 0.0
    total_examples = 0

    for batch_idx, (x, y) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        pred = model(x)
        loss = loss_fn(pred, y)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item() * x.size(0)
        total_examples += x.size(0)

        if batch_idx % log_every == 0:
            print(f"batch={batch_idx:04d} loss={loss.item():.4f}")
        if writer is not None:
            writer.add_scalar("train/batch_loss", loss.item(), global_step + batch_idx)

    return total_loss / max(total_examples, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    max_batches: int | None = None,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total_examples = 0

    for batch_idx, (x, y) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        pred = model(x)
        loss = loss_fn(pred, y)
        total_loss += loss.item() * x.size(0)
        correct += (pred.argmax(dim=1) == y).sum().item()
        total_examples += x.size(0)

    return total_loss / max(total_examples, 1), correct / max(total_examples, 1)


def build_optimizer(model: nn.Module, cfg: Dict) -> torch.optim.Optimizer:
    name = cfg.get("optimizer", "adam").lower()
    lr = float(cfg.get("lr", 1e-3))
    weight_decay = float(cfg.get("weight_decay", 0.0))
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unknown optimizer: {name}")


def run_training(config_path: str | Path) -> RunResult:
    cfg = load_config(config_path)
    set_seed(int(cfg.get("seed", 42)))

    output_dir = Path(cfg.get("output_dir", "runs"))
    checkpoint_dir = Path(cfg.get("checkpoint_dir", "checkpoints"))
    ensure_dirs(output_dir, checkpoint_dir)

    run_id = now_run_id(cfg["run_name"])
    run_dir = output_dir / run_id
    ensure_dirs(run_dir)
    shutil.copy2(config_path, run_dir / "config.yaml")

    training_cfg = cfg["training"]
    bugs_cfg = cfg.get("bugs", {})
    logging_cfg = cfg.get("logging", {})
    device = get_device(training_cfg.get("device", "auto"))
    print(f"Using device: {device}")

    data = build_dataloaders(
        data_dir=cfg.get("data_dir", "data"),
        batch_size=int(training_cfg.get("batch_size", 64)),
        seed=int(cfg.get("seed", 42)),
        shuffled_labels=bool(bugs_cfg.get("shuffled_labels", False)),
    )
    model = build_model(cfg["model"], num_classes=data.num_classes).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, training_cfg)
    writer = None
    if bool(logging_cfg.get("use_tensorboard", True)):
        tb_dir = Path(logging_cfg.get("tensorboard_dir", "runs/tensorboard")) / run_id
        writer = SummaryWriter(log_dir=str(tb_dir))
        print(f"TensorBoard logdir: {tb_dir}")

    start = time.time()
    last_train_loss = float("nan")
    test_loss = float("nan")
    test_acc = float("nan")
    epochs = int(training_cfg.get("epochs", 3))
    train_max_batches = training_cfg.get("max_train_batches")
    eval_max_batches = training_cfg.get("max_eval_batches")
    global_step = 0
    try:
        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")
            last_train_loss = train_one_epoch(
                model,
                data.train_loader,
                loss_fn,
                optimizer,
                device,
                log_every=int(logging_cfg.get("log_every", 100)),
                max_batches=int(train_max_batches) if train_max_batches is not None else None,
                writer=writer,
                global_step=global_step,
            )
            if train_max_batches is None:
                global_step += len(data.train_loader)
            else:
                global_step += int(train_max_batches)
            test_loss, test_acc = evaluate(
                model,
                data.test_loader,
                loss_fn,
                device,
                max_batches=int(eval_max_batches) if eval_max_batches is not None else None,
            )
            current_lr = optimizer.param_groups[0]["lr"]
            if writer is not None:
                writer.add_scalar("train/epoch_loss", last_train_loss, epoch + 1)
                writer.add_scalar("eval/loss", test_loss, epoch + 1)
                writer.add_scalar("eval/accuracy", test_acc, epoch + 1)
                writer.add_scalar("train/learning_rate", current_lr, epoch + 1)
            print(
                f"epoch={epoch+1} train_loss={last_train_loss:.4f} "
                f"test_loss={test_loss:.4f} test_acc={test_acc:.4f}"
            )
    finally:
        if writer is not None:
            writer.close()

    duration = time.time() - start
    checkpoint_path = checkpoint_dir / f"{run_id}.pt"
    torch.save({"model_state_dict": model.state_dict(), "config": cfg}, checkpoint_path)

    result = RunResult(
        run_name=cfg["run_name"],
        config_path=str(config_path),
        model_name=cfg["model"]["type"],
        dataset=cfg.get("dataset", "unknown"),
        learning_rate=float(training_cfg.get("lr", 1e-3)),
        batch_size=int(training_cfg.get("batch_size", 64)),
        epochs=epochs,
        model_type=cfg["model"]["type"],
        seed=int(cfg.get("seed", 42)),
        weight_decay=float(training_cfg.get("weight_decay", 0.0)),
        device=str(device),
        final_train_loss=float(last_train_loss),
        final_test_loss=float(test_loss),
        final_test_accuracy=float(test_acc),
        duration_seconds=float(duration),
        timestamp=timestamp_now(),
        checkpoint_path=str(checkpoint_path),
    )
    experiment_log_path = logging_cfg.get("experiment_log_path", str(output_dir / "runs.csv"))
    append_result_csv(result, csv_path=experiment_log_path)
    save_json(result.__dict__, run_dir / "result.json")
    print(f"\nSaved checkpoint: {checkpoint_path}")
    print(f"Logged result to: {experiment_log_path}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config")
    args = parser.parse_args()
    run_training(args.config)


if __name__ == "__main__":
    main()
