import argparse
import os
from typing import List

import torch
from PIL import Image
from torchvision import datasets, transforms
from tqdm import tqdm

from .data_utils import DatasetSummary, SequentialCorruption, save_tensor_dataset
from .diffusion_utils import diffusion_project, load_cifar10_diffusion


def parse_args():
    parser = argparse.ArgumentParser(description="Create corrupted and diffusion-aligned CIFAR-10 targets.")
    parser.add_argument("--data-dir", type=str, default="submission/data")
    parser.add_argument("--output-prefix", type=str, default="submission/artifacts/cifar10_target")
    parser.add_argument("--corruptions", type=str, default="gaussian_noise,defocus_blur,contrast")
    parser.add_argument("--severity", type=int, default=3)
    parser.add_argument("--apply-diffusion", action="store_true")
    parser.add_argument("--diffusion-strength", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="cuda:0")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.output_prefix), exist_ok=True)
    corruption_list: List[str] = [c.strip() for c in args.corruptions.split(",") if c.strip()]
    base = datasets.CIFAR10(root=args.data_dir, train=False, download=True)
    to_tensor = transforms.ToTensor()
    corruption = SequentialCorruption(corruption_list, args.severity)

    images = []
    for arr in tqdm(base.data, desc="Applying corruptions"):
        img = corruption(Image.fromarray(arr))
        images.append(to_tensor(img))
    images = torch.stack(images)
    labels = torch.tensor(base.targets)

    raw_path = f"{args.output_prefix}_raw.pt"
    save_tensor_dataset(images, labels, raw_path)
    DatasetSummary(
        name="cifar10-corrupted",
        num_samples=images.shape[0],
        image_size=images.shape[-1],
        notes=f"Corruptions={corruption_list}, severity={args.severity}",
    ).dump(f"{raw_path}.meta.json")
    print(f"Saved corrupted target set to {raw_path}")

    if args.apply_diffusion:
        pipe = load_cifar10_diffusion(device=args.device)
        aligned = diffusion_project(
            pipe,
            images,
            strength=args.diffusion_strength,
            num_inference_steps=1000,
            batch_size=256,
        )
        aligned_path = f"{args.output_prefix}_aligned.pt"
        save_tensor_dataset(aligned, labels, aligned_path)
        DatasetSummary(
            name="cifar10-corrupted-aligned",
            num_samples=aligned.shape[0],
            image_size=aligned.shape[-1],
            notes=f"Diffusion strength={args.diffusion_strength}",
        ).dump(f"{aligned_path}.meta.json")
        print(f"Saved diffusion-aligned set to {aligned_path}")


if __name__ == "__main__":
    main()
