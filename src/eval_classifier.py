import argparse
import json
import os

import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from tqdm import tqdm

from .data_utils import CIFAR_MEAN, CIFAR_STD, build_transforms, load_tensor_dataset
from .models import create_classifier


class TensorEvalDataset(Dataset):
    def __init__(self, tensor_dataset, image_size: int):
        self.images = tensor_dataset.tensors[0]
        self.labels = tensor_dataset.tensors[1]
        self.transform = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize(image_size),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
            ]
        )

    def __len__(self):
        return self.images.shape[0]

    def __getitem__(self, idx):
        img = self.transform(self.images[idx])
        label = int(self.labels[idx].item())
        return img, label


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate classifier checkpoints.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--model-name", type=str, default="resnet18")
    parser.add_argument("--data-dir", type=str, default="submission/data")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--tensor-dataset", type=str, default="")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--output-json", type=str, default="")
    return parser.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device(args.device)
    model = create_classifier(args.model_name, num_classes=10, pretrained=False).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    if args.tensor_dataset:
        tensor_ds = load_tensor_dataset(args.tensor_dataset)
        dataset = TensorEvalDataset(tensor_ds, args.image_size)
    else:
        _, eval_tf = build_transforms(args.image_size)
        dataset = datasets.CIFAR10(root=args.data_dir, train=False, download=True, transform=eval_tf)

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    preds = []
    labels = []
    for images, target in tqdm(loader, desc="Evaluating"):
        images = images.to(device, non_blocking=True)
        logits = model(images)
        preds.append(logits.argmax(dim=1).cpu())
        labels.append(target)
    preds = torch.cat(preds).numpy()
    labels = torch.cat(labels).numpy()
    acc = (preds == labels).mean().item()
    cm = confusion_matrix(labels, preds).tolist()
    results = {
        "checkpoint": args.checkpoint,
        "accuracy": acc,
        "num_samples": len(dataset),
        "tensor_dataset": args.tensor_dataset,
        "confusion_matrix": cm,
    }
    if args.output_json:
        json_dir = os.path.dirname(args.output_json)
        if json_dir:
            os.makedirs(json_dir, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
