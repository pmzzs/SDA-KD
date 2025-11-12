import argparse
import json
import os
from typing import List

import torch
from torchvision import transforms
from tqdm import tqdm

from .data_utils import CIFAR_MEAN, CIFAR_STD, DatasetSummary, save_tensor_dataset
from .diffusion_utils import load_cifar10_diffusion, sample_synthetic_images
from .models import create_classifier


def parse_args():
    parser = argparse.ArgumentParser(description="Generate pseudo-labeled synthetic CIFAR-10 data via diffusion.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to baseline classifier checkpoint.")
    parser.add_argument("--output-path", type=str, default="submission/artifacts/cifar10_synthetic.pt")
    parser.add_argument("--num-images", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--confidence-threshold", type=float, default=0.6)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--model-name", type=str, default="resnet18")
    parser.add_argument("--image-size", type=int, default=224)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)

    device = torch.device(args.device)
    pipe = load_cifar10_diffusion(device=str(device))

    model = create_classifier(args.model_name, num_classes=10, pretrained=False).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    eval_tf = transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize(args.image_size),
            transforms.CenterCrop(args.image_size),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
        ]
    )

    kept_images: List[torch.Tensor] = []
    kept_labels: List[torch.Tensor] = []

    collected = 0
    with torch.no_grad():
        pbar = tqdm(total=args.num_images, desc="Collecting synthetic samples")
        sample_seed = args.seed
        while collected < args.num_images:
            batch = sample_synthetic_images(
                pipe,
                num_images=min(args.batch_size * 2, args.num_images),
                batch_size=args.batch_size,
                num_inference_steps=args.num_steps,
                seed=sample_seed,
            )
            sample_seed += 1
            logits = []
            for idx in range(0, batch.shape[0], args.batch_size):
                chunk = batch[idx : idx + args.batch_size]
                proc = torch.stack([eval_tf(img.cpu()) for img in chunk])
                proc = proc.to(device)
                logits.append(model(proc))
            logits = torch.cat(logits, dim=0)
            probs = torch.softmax(logits, dim=1)
            conf, pred = probs.max(dim=1)
            mask = conf >= args.confidence_threshold
            mask_cpu = mask.cpu()
            if mask_cpu.sum() == 0:
                continue
            selected = batch[mask_cpu]
            kept_images.append(selected.cpu())
            kept_labels.append(pred[mask].cpu())
            gained = int(mask_cpu.sum().item())
            collected += gained
            pbar.update(gained)
        pbar.close()

    images = torch.cat(kept_images, dim=0)[: args.num_images]
    labels = torch.cat(kept_labels, dim=0)[: args.num_images]

    save_tensor_dataset(images, labels, args.output_path)
    summary = DatasetSummary(
        name="cifar10-sda-syn",
        num_samples=images.shape[0],
        image_size=images.shape[-1],
        notes=f"DDPM + pseudo labels threshold {args.confidence_threshold}",
    )
    summary.dump(f"{args.output_path}.meta.json")
    print(f"Saved synthetic dataset to {args.output_path} with {images.shape[0]} samples.")


if __name__ == "__main__":
    main()
