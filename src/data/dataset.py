"""PyTorch Dataset wrapping the manifests from build_manifests.py.

Pipeline per image (must match demo exactly — NFR-02):
    PNG  -> preprocess_image (crop 8%, grayscale, resize 224)
         -> torchvision v2 transform (augment? -> tensor -> ImageNet normalise)
         -> (x: [3,224,224] float32, y: 0|1, relpath: str)

Augmentation is train-only. Val / test / demo use eval transform.
"""
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2

from src.data.preprocess import preprocess_image


def _build_transform(cfg: dict, augment: bool) -> v2.Compose:
    mean = cfg["image"]["mean"]
    std  = cfg["image"]["std"]
    steps = []
    if augment:
        # Horizontal flip: standard CXR augmentation, near-symmetric anatomy.
        steps.append(v2.RandomHorizontalFlip(p=0.5))
        # Small rotation: simulates mild positioning variation.
        steps.append(v2.RandomRotation(degrees=10))
        # Slight brightness/contrast jitter: CXR exposures vary across machines.
        steps.append(v2.ColorJitter(brightness=0.1, contrast=0.1))
    steps += [
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=mean, std=std),
    ]
    return v2.Compose(steps)


class CXRDataset(Dataset):
    def __init__(
        self,
        manifest_csv: str,
        cfg: dict,
        split: str | None = None,
        dataset: str | None = None,
        augment: bool = False,
    ):
        df = pd.read_csv(manifest_csv)
        if split is not None:
            df = df[df["split"] == split]
        if dataset is not None:
            df = df[df["dataset"] == dataset]
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.transform = _build_transform(cfg, augment=augment)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        # 1. preprocess_image = the SAME function the demo will call.
        img = preprocess_image(Image.open(row["path"]), size=self.cfg["image"]["size"])
        # 2. replicate grayscale -> RGB so the pretrained backbone's 3-channel
        #    ImageNet normalisation applies unchanged.
        img = img.convert("RGB")
        # 3. augment (train only) + tensor + normalise
        x = self.transform(img)
        y = int(row["label"])
        return x, y, row["relpath"]