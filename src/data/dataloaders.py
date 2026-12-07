"""DataLoader factory.

Training loader: WeightedRandomSampler balances the 560 pos / 5231 neg imbalance
in TBX11K train (~9.3:1). Each positive is sampled ~9.3x more often, giving
roughly 50/50 batches on average. This is one of the two options the PRD
allows ("class weights or balanced sampling") — we pick the sampler because it
guarantees balanced batches without changing the loss shape (so switching
backbone or loss later doesn't break anything).

Validation / test / external loaders: no sampler, no shuffle, no augmentation.

`class_weights()` is exported so a future experiment can compare
sampler-based balancing vs pos_weight in BCEWithLogitsLoss.
"""
from collections import Counter
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.data.dataset import CXRDataset


def class_weights(manifest_csv: str, split: str = "train") -> torch.Tensor:
    """pos_weight for BCEWithLogitsLoss = n_neg / n_pos.
    Also useful for reporting; not used when sample_balanced=True."""
    ds = CXRDataset(manifest_csv, cfg={"image": {"size": 224, "mean": [0.5], "std": [0.5]}},
                    split=split)
    counts = Counter(ds.df["label"].tolist())
    n_pos = counts.get(1, 0)
    n_neg = counts.get(0, 0)
    return torch.tensor(n_neg / max(n_pos, 1), dtype=torch.float32)


def build_dataloader(
    manifest_csv: str,
    cfg: dict,
    split: str | None = None,
    dataset: str | None = None,
    augment: bool = False,
    sample_balanced: bool = False,
    num_workers: int | None = None,
    batch_size: int | None = None,
) -> DataLoader:
    ds = CXRDataset(manifest_csv, cfg, split=split, dataset=dataset, augment=augment)

    sampler = None
    shuffle = False
    if sample_balanced:
        labels = ds.df["label"].tolist()
        counts = Counter(labels)
        weights = [1.0 / counts[l] for l in labels]
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

    return DataLoader(
        ds,
        batch_size=batch_size or cfg["train"]["batch_size"],
        sampler=sampler,
        shuffle=shuffle,
        num_workers=cfg["train"]["num_workers"] if num_workers is None else num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )