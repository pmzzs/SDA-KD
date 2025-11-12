import io
import json
import os
from dataclasses import asdict, dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision import datasets, transforms

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2430, 0.2610)


def build_transforms(image_size: int) -> Tuple[transforms.Compose, transforms.Compose]:
    train_transform = transforms.Compose(
        [
            transforms.Resize(image_size + 32),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
        ]
    )
    return train_transform, eval_transform


def _gaussian_noise(arr: np.ndarray, severity: int) -> np.ndarray:
    sigma = {1: 0.03, 2: 0.06, 3: 0.09, 4: 0.12, 5: 0.15}[severity]
    noise = np.random.normal(scale=sigma, size=arr.shape)
    return arr + noise


def _shot_noise(arr: np.ndarray, severity: int) -> np.ndarray:
    scale = {1: 30, 2: 25, 3: 20, 4: 15, 5: 10}[severity]
    return np.random.poisson(arr * scale) / float(scale)


def _impulse_noise(arr: np.ndarray, severity: int) -> np.ndarray:
    prob = {1: 0.02, 2: 0.04, 3: 0.06, 4: 0.08, 5: 0.1}[severity]
    mask = np.random.rand(*arr.shape[:2], 1)
    salt = (mask < prob / 2).astype(arr.dtype)
    pepper = (mask > 1 - prob / 2).astype(arr.dtype)
    return arr * (1 - salt - pepper) + salt + 0 * pepper


def _defocus_blur(img: Image.Image, severity: int) -> Image.Image:
    radius = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}[severity]
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def _contrast(img: Image.Image, severity: int) -> Image.Image:
    factor = {1: 0.9, 2: 0.75, 3: 0.6, 4: 0.45, 5: 0.3}[severity]
    return ImageEnhance.Contrast(img).enhance(factor)


def _jpeg(img: Image.Image, severity: int) -> Image.Image:
    q = {1: 90, 2: 70, 3: 50, 4: 30, 5: 15}[severity]
    with io.BytesIO() as buf:
        img.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        out = Image.open(buf)
        return out.convert("RGB")


def apply_corruption(img: Image.Image, corruption: str, severity: int) -> Image.Image:
    img = img.convert("RGB")
    if corruption in {"gaussian_noise", "shot_noise", "impulse_noise"}:
        arr = np.array(img).astype(np.float32) / 255.0
        if corruption == "gaussian_noise":
            arr = _gaussian_noise(arr, severity)
        elif corruption == "shot_noise":
            arr = _shot_noise(arr, severity)
        else:
            arr = _impulse_noise(arr, severity)
        arr = np.clip(arr, 0.0, 1.0)
        return Image.fromarray((arr * 255).astype(np.uint8))
    if corruption == "defocus_blur":
        return _defocus_blur(img, severity)
    if corruption == "contrast":
        return _contrast(img, severity)
    if corruption == "jpeg_compression":
        return _jpeg(img, severity)
    raise ValueError(f"Unsupported corruption: {corruption}")


class SequentialCorruption:
    def __init__(self, corruptions: List[str], severity: int):
        self.corruptions = corruptions
        self.severity = severity

    def __call__(self, img: Image.Image) -> Image.Image:
        for name in self.corruptions:
            img = apply_corruption(img, name, self.severity)
        return img


def get_cifar_dataloaders(
    data_dir: str,
    image_size: int = 224,
    batch_size: int = 128,
    num_workers: int = 8,
):
    train_tf, eval_tf = build_transforms(image_size)
    train_set = datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_tf
    )
    val_set = datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=eval_tf
    )
    return {
        "train": DataLoader(
            train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
        ),
        "val": DataLoader(
            val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
        ),
    }


class CIFARCorrupted(Dataset):
    def __init__(
        self,
        base_dataset: datasets.CIFAR10,
        corruption_pipeline: SequentialCorruption,
        image_size: int,
    ):
        self.base = base_dataset
        self.corrupt = corruption_pipeline
        _, self.eval_tf = build_transforms(image_size)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx: int):
        img, label = self.base.data[idx], self.base.targets[idx]
        img = Image.fromarray(img)
        img = self.corrupt(img)
        img = self.eval_tf(img)
        return img, label


def get_corrupted_loader(
    data_dir: str,
    corruptions: List[str],
    severity: int,
    image_size: int,
    batch_size: int,
    num_workers: int = 4,
):
    base = datasets.CIFAR10(
        root=data_dir,
        train=False,
        download=True,
        transform=None,
    )
    dataset = CIFARCorrupted(base, SequentialCorruption(corruptions, severity), image_size)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)


def save_tensor_dataset(images: torch.Tensor, labels: torch.Tensor, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"images": images.cpu(), "labels": labels.cpu()}, path)


def load_tensor_dataset(path: str) -> TensorDataset:
    payload = torch.load(path)
    return TensorDataset(payload["images"], payload["labels"])


@dataclass
class DatasetSummary:
    name: str
    num_samples: int
    image_size: int
    notes: Optional[str] = None

    def dump(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)
