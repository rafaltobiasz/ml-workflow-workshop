from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms


class LabelShuffleWrapper(Dataset):
    """Intentionally broken dataset wrapper for debugging exercises."""

    def __init__(self, base: Dataset, seed: int = 123):
        self.base = base
        g = torch.Generator().manual_seed(seed)
        if hasattr(base, "targets"):
            labels = torch.as_tensor(base.targets)
        else:
            labels = torch.tensor([base[i][1] for i in range(len(base))])
        perm = torch.randperm(len(labels), generator=g)
        self.shuffled_labels = labels[perm].tolist()

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        x, _ = self.base[idx]
        return x, self.shuffled_labels[idx]


@dataclass
class DataBundle:
    train_loader: DataLoader
    test_loader: DataLoader
    train_dataset: Dataset
    test_dataset: Dataset
    num_classes: int = 10


def build_dataloaders(
    data_dir: str | Path,
    batch_size: int,
    seed: int = 42,
    num_workers: int = 0,
    shuffled_labels: bool = False,
) -> DataBundle:
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])

    train_dataset = datasets.FashionMNIST(
        root=str(data_dir), train=True, download=True, transform=transform
    )
    test_dataset = datasets.FashionMNIST(
        root=str(data_dir), train=False, download=True, transform=transform
    )

    if shuffled_labels:
        train_dataset = LabelShuffleWrapper(train_dataset, seed=seed)

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        generator=generator,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return DataBundle(train_loader, test_loader, train_dataset, test_dataset)


def one_batch_loader(loader: DataLoader) -> DataLoader:
    """Create a dataloader over exactly one batch for the overfit-one-batch check."""
    x, y = next(iter(loader))
    dataset = torch.utils.data.TensorDataset(x, y)
    return DataLoader(dataset, batch_size=len(dataset), shuffle=True)
