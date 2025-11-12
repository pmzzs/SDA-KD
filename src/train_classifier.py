import argparse
import json
import os
from typing import List, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from .data_utils import (
    CIFAR_MEAN,
    CIFAR_STD,
    build_transforms,
    get_cifar_dataloaders,
    load_tensor_dataset,
)
from .models import create_classifier, save_checkpoint


class TensorImageDataset(Dataset):
    def __init__(self, tensor_dataset, image_size: int):
        self.images = tensor_dataset.tensors[0]
        self.labels = tensor_dataset.tensors[1]
        _, self.eval_tf = build_transforms(image_size)
        self.to_pil = transforms.ToPILImage()

    def __len__(self):
        return self.images.shape[0]

    def __getitem__(self, idx):
        img = self.to_pil(self.images[idx])
        img = self.eval_tf(img)
        label = int(self.labels[idx].item())
        return img, label


def parse_args():
    parser = argparse.ArgumentParser(description="Train CIFAR-10 classifier for SDA pipeline.")
    parser.add_argument("--data-dir", type=str, default="submission/data")
    parser.add_argument("--save-path", type=str, required=True)
    parser.add_argument("--model-name", type=str, default="resnet18")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--train-on", choices=["clean", "synthetic", "mixed"], default="clean")
    parser.add_argument("--synthetic-dataset", type=str, default="")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--teacher-path", type=str, default="")
    parser.add_argument("--kd-weight", type=float, default=0.5)
    parser.add_argument("--kd-temperature", type=float, default=2.0)
    parser.add_argument("--init-checkpoint", type=str, default="")
    return parser.parse_args()


def evaluate(model, loader, device) -> float:
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / max(total, 1)


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    device = torch.device(args.device)

    loaders = get_cifar_dataloaders(
        data_dir=args.data_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    train_dataset = loaders["train"].dataset

    syn_dataset: Optional[Dataset] = None
    if args.synthetic_dataset:
        tensor_ds = load_tensor_dataset(args.synthetic_dataset)
        syn_dataset = TensorImageDataset(tensor_ds, args.image_size)

    if args.train_on == "synthetic":
        assert syn_dataset is not None, "Synthetic dataset path required for synthetic training."
        train_dataset = syn_dataset
    elif args.train_on == "mixed":
        assert syn_dataset is not None, "Synthetic dataset path required for mixed training."
        train_dataset = ConcatDataset([train_dataset, syn_dataset])

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    model = create_classifier(args.model_name, num_classes=10, pretrained=True).to(device)
    if args.init_checkpoint:
        ckpt = torch.load(args.init_checkpoint, map_location=device)
        model.load_state_dict(ckpt["state_dict"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = torch.nn.CrossEntropyLoss()

    teacher = None
    if args.teacher_path:
        teacher = create_classifier(args.model_name, num_classes=10, pretrained=False).to(device)
        ckpt = torch.load(args.teacher_path, map_location=device)
        teacher.load_state_dict(ckpt["state_dict"])
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False

    history: List[dict] = []
    best_acc = 0.0
    best_epoch = -1

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        total = 0
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}"):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            if teacher is not None:
                with torch.no_grad():
                    teacher_logits = teacher(images)
                kd_loss = F.kl_div(
                    F.log_softmax(logits / args.kd_temperature, dim=1),
                    F.softmax(teacher_logits / args.kd_temperature, dim=1),
                    reduction="batchmean",
                ) * (args.kd_temperature**2)
                loss = loss + args.kd_weight * kd_loss
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
            total += images.size(0)
        scheduler.step()

        val_acc = evaluate(model, loaders["val"], device)
        epoch_stats = {
            "epoch": epoch,
            "train_loss": running_loss / max(total, 1),
            "val_acc": val_acc,
            "lr": scheduler.get_last_lr()[0],
        }
        history.append(epoch_stats)
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            save_checkpoint(model, optimizer, epoch, args.save_path)

        print(f"Epoch {epoch}: loss={epoch_stats['train_loss']:.4f}, val_acc={val_acc:.4f}")

    with open(f"{args.save_path}.metrics.json", "w", encoding="utf-8") as f:
        json.dump({"history": history, "best_acc": best_acc, "best_epoch": best_epoch}, f, indent=2)
    print(f"Best accuracy {best_acc:.4f} at epoch {best_epoch}. Saved to {args.save_path}")


if __name__ == "__main__":
    main()
