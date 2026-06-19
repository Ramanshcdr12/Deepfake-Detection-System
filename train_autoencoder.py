import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms

from data.preprocess import FaceExtractor
from models.autoencoder import ConvolutionalAutoencoder


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def collect_real_images(data_dir):
    paths = []
    for root, _, filenames in os.walk(data_dir):
        root_parts = {part.lower() for part in Path(root).parts}
        if "fake" in root_parts or "deepfake" in root_parts:
            continue
        if "real" not in root_parts and "authentic" not in root_parts and "original" not in root_parts:
            continue
        for filename in filenames:
            if Path(filename).suffix.lower() in IMAGE_EXTENSIONS:
                paths.append(os.path.join(root, filename))
    return sorted(paths)


class RealFaceReconstructionDataset(Dataset):
    def __init__(self, image_paths, image_size=224, cache_faces=False):
        self.image_paths = image_paths
        self.extractor = FaceExtractor(image_size=image_size)
        self.cache_faces = cache_faces
        self.cache = {}
        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.06, hue=0.015),
                transforms.ToTensor(),
            ]
        )

    def __len__(self):
        return len(self.image_paths)

    def _load_face(self, path):
        if self.cache_faces and path in self.cache:
            return self.cache[path].copy()

        image = Image.open(path).convert("RGB")
        face, _ = self.extractor.extract_face_with_metadata(image)
        if face is None:
            face = image.resize((224, 224))
        if self.cache_faces:
            self.cache[path] = face.copy()
        return face

    def __getitem__(self, index):
        face = self._load_face(self.image_paths[index])
        tensor = self.transform(face)
        return tensor, tensor


def ssim_loss(x, y):
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    mu_x = nn.functional.avg_pool2d(x, 3, 1, 1)
    mu_y = nn.functional.avg_pool2d(y, 3, 1, 1)
    sigma_x = nn.functional.avg_pool2d(x * x, 3, 1, 1) - mu_x * mu_x
    sigma_y = nn.functional.avg_pool2d(y * y, 3, 1, 1) - mu_y * mu_y
    sigma_xy = nn.functional.avg_pool2d(x * y, 3, 1, 1) - mu_x * mu_y
    score = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    )
    return torch.clamp((1.0 - score.mean()) / 2.0, 0.0, 1.0)


def run_epoch(model, loader, optimizer, device, use_ssim=False):
    model.train(optimizer is not None)
    losses = []
    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        if optimizer:
            optimizer.zero_grad(set_to_none=True)

        outputs = model(inputs)
        loss = nn.functional.mse_loss(outputs, targets)
        if use_ssim:
            loss = loss + 0.35 * ssim_loss(outputs, targets)

        if optimizer:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else 0.0


def main():
    parser = argparse.ArgumentParser(description="Train a real-face convolutional autoencoder for anomaly localization.")
    parser.add_argument("--data_dir", default="data/Dataset", help="Dataset root containing Real/Authentic image folders.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val_split", type=float, default=0.12)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--use_ssim", action="store_true")
    parser.add_argument("--cache_faces", action="store_true")
    parser.add_argument("--output", default="models/weights/autoencoder_real_faces.pth")
    args = parser.parse_args()

    real_images = collect_real_images(args.data_dir)
    if not real_images:
        raise ValueError("No real/authentic image files found. Expected folders named Real, real, Authentic, or Original.")

    dataset = RealFaceReconstructionDataset(real_images, cache_faces=args.cache_faces)
    if len(dataset) < 2:
        raise ValueError("At least two real face images are required to create train/validation splits.")

    val_size = max(1, int(len(dataset) * args.val_split))
    val_size = min(val_size, len(dataset) - 1)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ConvolutionalAutoencoder().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    best_val = float("inf")
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, optimizer, device, use_ssim=args.use_ssim)
        val_loss = run_epoch(model, val_loader, None, device, use_ssim=args.use_ssim)
        scheduler.step()
        print(f"Epoch {epoch:03d}/{args.epochs} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "best_val_loss": best_val,
                    "image_size": 224,
                    "loss": "mse+ssim" if args.use_ssim else "mse",
                    "num_real_images": len(real_images),
                },
                output_path,
            )

    metrics_path = output_path.with_suffix(".json")
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump({"best_val_loss": best_val, "num_real_images": len(real_images), "weights": str(output_path)}, handle, indent=2)
    print(f"Saved best autoencoder weights to {output_path}")


if __name__ == "__main__":
    main()
