import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from torch.utils.data import DataLoader, WeightedRandomSampler

from data.dataset import DeepfakeDataset, get_transforms
from models.cnn_model import DeepfakeClassifier
from utils.evaluation import calculate_metrics, find_optimal_threshold, plot_confusion_matrix, plot_roc_curve


VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".mp4", ".avi", ".mov"}


def infer_label_from_path(file_path):
    parts = {part.lower() for part in Path(file_path).parts}
    # Positive class is FAKE so loss, threshold tuning, and recall all target fake detection.
    if "fake" in parts or "deepfake" in parts:
        return 1.0
    if "real" in parts or "legit" in parts:
        return 0.0
    raise ValueError(
        f"Could not infer label from path '{file_path}'. Expected parent folder names like real/ or fake/."
    )


def get_data_list(data_dir):
    files = []
    labels = {}
    for root, _, file_names in os.walk(data_dir):
        for filename in file_names:
            extension = Path(filename).suffix.lower()
            if extension not in VALID_EXTENSIONS:
                continue
            full_path = os.path.join(root, filename)
            labels[full_path] = infer_label_from_path(full_path)
            files.append(full_path)
    return sorted(files), labels


def get_predefined_splits(data_dir):
    data_path = Path(data_dir)
    split_map = {"train": data_path / "Train", "val": data_path / "Validation", "test": data_path / "Test"}
    if not split_map["train"].exists() or not split_map["val"].exists():
        return None

    split_files = {}
    labels = {}
    for split_name, split_dir in split_map.items():
        files = []
        if split_dir.exists():
            for root, _, file_names in os.walk(split_dir):
                for filename in file_names:
                    extension = Path(filename).suffix.lower()
                    if extension not in VALID_EXTENSIONS:
                        continue
                    full_path = os.path.join(root, filename)
                    labels[full_path] = infer_label_from_path(full_path)
                    files.append(full_path)
        split_files[split_name] = sorted(files)
    return split_files, labels


def infer_group_id(file_path):
    path = Path(file_path)
    stem = path.stem.lower()
    lead_token = stem.split("_")[0].split("-")[0]
    parent = path.parent.name.lower()
    return f"{parent}:{lead_token}"


def split_dataset(files, labels_dict, subject_aware=False, test_size=0.2, random_state=42):
    y = np.array([int(labels_dict[path]) for path in files])
    if not subject_aware:
        return train_test_split(files, test_size=test_size, random_state=random_state, stratify=y)
    groups = np.array([infer_group_id(path) for path in files])
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, val_idx = next(splitter.split(files, y, groups=groups))
    return [files[idx] for idx in train_idx], [files[idx] for idx in val_idx]


def print_label_summary(name, file_paths, labels_dict):
    targets = np.array([labels_dict[path] for path in file_paths], dtype=np.float32)
    fake_count = int(targets.sum())
    real_count = int(len(targets) - fake_count)
    print(f"{name} split -> total: {len(file_paths)}, REAL(label=0): {real_count}, FAKE(label=1): {fake_count}")


def limit_balanced_split(file_paths, labels_dict, max_samples, random_state=42):
    if max_samples is None or max_samples <= 0 or len(file_paths) <= max_samples:
        return file_paths

    rng = np.random.default_rng(random_state)
    real_paths = np.array([path for path in file_paths if int(labels_dict[path]) == 0], dtype=object)
    fake_paths = np.array([path for path in file_paths if int(labels_dict[path]) == 1], dtype=object)
    per_class = max_samples // 2
    real_take = min(len(real_paths), per_class)
    fake_take = min(len(fake_paths), max_samples - real_take)

    selected = []
    if real_take:
        selected.extend(rng.choice(real_paths, size=real_take, replace=False).tolist())
    if fake_take:
        selected.extend(rng.choice(fake_paths, size=fake_take, replace=False).tolist())

    rng.shuffle(selected)
    return selected


def assert_no_split_leakage(split_files):
    seen = {}
    for split_name, paths in split_files.items():
        normalized = {str(Path(path).resolve()).lower() for path in paths}
        overlap = normalized.intersection(seen.keys())
        if overlap:
            example = next(iter(overlap))
            raise ValueError(f"Data leakage detected: {example} appears in both {seen[example]} and {split_name}.")
        for path in normalized:
            seen[path] = split_name

    split_groups = {
        split_name: {infer_group_id(path) for path in paths}
        for split_name, paths in split_files.items()
        if paths
    }
    names = list(split_groups)
    for idx, left in enumerate(names):
        for right in names[idx + 1 :]:
            overlap = split_groups[left].intersection(split_groups[right])
            if overlap:
                print(
                    f"WARNING: {len(overlap)} subject/name groups appear in both {left} and {right}. "
                    "Consider a subject-aware split if these are related frames."
                )


def build_sampler(file_paths, labels_dict):
    targets = np.array([labels_dict[path] for path in file_paths], dtype=np.float32)
    class_counts = np.bincount(targets.astype(int), minlength=2)
    class_weights = 1.0 / np.maximum(class_counts, 1)
    sample_weights = [class_weights[int(labels_dict[path])] for path in file_paths]
    return WeightedRandomSampler(torch.DoubleTensor(sample_weights), num_samples=len(sample_weights), replacement=True)


class SmoothedBCEWithLogitsLoss(nn.Module):
    def __init__(self, pos_weight=None, smoothing=0.05):
        super().__init__()
        self.smoothing = smoothing
        self.base_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def forward(self, logits, targets):
        if self.smoothing > 0:
            targets = targets * (1.0 - self.smoothing) + (1.0 - targets) * self.smoothing
        return self.base_loss(logits, targets)


class BinaryFocalWithLogitsLoss(nn.Module):
    def __init__(self, pos_weight=None, gamma=2.0, alpha=0.65, smoothing=0.05):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.smoothing = smoothing
        self.pos_weight = pos_weight

    def forward(self, logits, targets):
        if self.smoothing > 0:
            targets = targets * (1.0 - self.smoothing) + (1.0 - targets) * self.smoothing
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=self.pos_weight,
            reduction="none",
        )
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1.0 - targets) * (1.0 - probs)
        alpha_t = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)
        focal = alpha_t * torch.pow(1.0 - pt, self.gamma) * bce
        return focal.mean()


def calibrate_temperature(logits, labels, device, max_iter=50):
    logits_tensor = torch.tensor(logits, dtype=torch.float32, device=device).view(-1, 1)
    labels_tensor = torch.tensor(labels, dtype=torch.float32, device=device).view(-1, 1)
    temperature = torch.nn.Parameter(torch.ones(1, device=device))
    optimizer = optim.LBFGS([temperature], lr=0.05, max_iter=max_iter, line_search_fn="strong_wolfe")
    criterion = nn.BCEWithLogitsLoss()

    def closure():
        optimizer.zero_grad()
        scaled_logits = logits_tensor / torch.clamp(temperature, min=1e-3)
        loss = criterion(scaled_logits, labels_tensor)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(torch.clamp(temperature.detach().cpu(), min=0.5, max=5.0).item())


def apply_temperature(logits, temperature):
    logits = np.array(logits, dtype=np.float32).reshape(-1)
    return 1.0 / (1.0 + np.exp(-(logits / max(temperature, 1e-3))))


def configure_fine_tuning_stage(model, epoch):
    if epoch < 2:
        model.freeze_backbone()
        stage = "head-only"
    elif epoch < 5:
        model.freeze_backbone()
        model.unfreeze_last_n_blocks(n_blocks=2)
        stage = "last-2-blocks"
    else:
        model.unfreeze_all()
        stage = "full-finetune"
    return stage


def get_optimizer_for_stage(model, lr, stage):
    if stage == "head-only":
        params = filter(lambda parameter: parameter.requires_grad, model.parameters())
        return optim.AdamW(params, lr=lr, weight_decay=1e-4)

    classifier_param_ids = {id(parameter) for parameter in model.encoder.classifier.parameters()}
    backbone_params = [
        parameter
        for parameter in model.encoder.parameters()
        if parameter.requires_grad and id(parameter) not in classifier_param_ids
    ]
    classifier_params = [
        parameter for parameter in model.encoder.classifier.parameters() if parameter.requires_grad
    ]

    if stage == "last-2-blocks":
        return optim.AdamW(
            [
                {"params": backbone_params, "lr": lr * 0.2},
                {"params": classifier_params, "lr": lr},
            ],
            weight_decay=1e-4,
        )
    return optim.AdamW(
        [
            {"params": backbone_params, "lr": lr * 0.1},
            {"params": classifier_params, "lr": lr * 0.5},
        ],
        weight_decay=1e-4,
    )


def run_epoch(model, dataloader, criterion, optimizer, device, scaler=None, training=True, max_grad_norm=1.0):
    model.train() if training else model.eval()
    autocast_enabled = device.type == "cuda"
    grad_context = torch.enable_grad if training else torch.no_grad

    running_loss = 0.0
    total = 0
    all_logits = []
    all_labels = []
    all_paths = []

    with grad_context():
        for batch_idx, batch in enumerate(dataloader):
            if len(batch) == 3:
                inputs, labels, paths = batch
            else:
                inputs, labels = batch
                paths = [""] * len(labels)

            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).unsqueeze(1)

            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=autocast_enabled):
                logits = model.forward_video(inputs) if inputs.ndim == 5 else model(inputs)
                loss = criterion(logits, labels)

            if not torch.isfinite(loss):
                print(f"Skipping non-finite loss at batch {batch_idx + 1}")
                continue

            if training:
                if scaler is not None and autocast_enabled:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
                    optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            total += inputs.size(0)
            all_logits.extend(logits.detach().float().cpu().numpy().reshape(-1))
            all_labels.extend(labels.detach().cpu().numpy().reshape(-1))
            all_paths.extend(paths)

            if training and batch_idx % 10 == 0:
                print(f"Batch {batch_idx + 1}/{len(dataloader)} Loss: {loss.item():.4f}")

    avg_loss = running_loss / max(total, 1)
    return avg_loss, np.array(all_logits), np.array(all_labels), all_paths


def save_false_negative_log(paths, labels, probs, threshold, save_path, image_dir=None, limit=200):
    records = []
    for path, label, prob in zip(paths, labels, probs):
        if int(label) == 1 and float(prob) < threshold:
            records.append({"path": path, "fake_probability": float(prob), "threshold": float(threshold)})
    records.sort(key=lambda item: item["fake_probability"])
    with open(save_path, "w", encoding="utf-8") as handle:
        json.dump(records[:limit], handle, indent=2)

    if image_dir:
        os.makedirs(image_dir, exist_ok=True)
        image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        for idx, record in enumerate(records[: min(limit, 50)]):
            source = Path(record["path"])
            if source.suffix.lower() not in image_extensions or not source.exists():
                continue
            safe_name = f"fn_{idx + 1:04d}_p{record['fake_probability']:.3f}_{source.name}"
            shutil.copy2(source, Path(image_dir) / safe_name)
    return len(records)


def main():
    parser = argparse.ArgumentParser(description="Train Deepfake Detection Model")
    parser.add_argument("--data_dir", type=str, default="./dataset")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--backbone", type=str, default="efficientnet_b4")
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--dropout_head", type=float, default=0.35)
    parser.add_argument("--dropout_mid", type=float, default=0.3)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--loss_type", type=str, choices=["bce", "focal"], default="focal")
    parser.add_argument("--focal_gamma", type=float, default=2.0)
    parser.add_argument("--focal_alpha", type=float, default=0.75)
    parser.add_argument("--positive_target_weight", type=float, default=1.25)
    parser.add_argument("--threshold_beta", type=float, default=3.0)
    parser.add_argument("--min_fake_recall", type=float, default=0.92)
    parser.add_argument("--is_video", type=lambda x: str(x).lower() in ["true", "1", "yes"], default=False)
    parser.add_argument("--num_frames", type=int, default=10)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--subject_aware_split", type=lambda x: str(x).lower() in ["true", "1", "yes"], default=True)
    parser.add_argument("--use_predefined_splits", type=lambda x: str(x).lower() in ["true", "1", "yes"], default=True)
    parser.add_argument("--use_weighted_sampler", type=lambda x: str(x).lower() in ["true", "1", "yes"], default=True)
    parser.add_argument("--max_train_samples", type=int, default=0)
    parser.add_argument("--max_val_samples", type=int, default=0)
    parser.add_argument("--resume_weights", type=str, default="")
    args = parser.parse_args()

    predefined = get_predefined_splits(args.data_dir) if args.use_predefined_splits else None
    if predefined is not None:
        split_files, labels_dict = predefined
        train_files = split_files["train"]
        val_files = split_files["val"]
        print("Split strategy -> using predefined Train/Validation folders")
        assert_no_split_leakage({name: paths for name, paths in split_files.items() if paths})
    else:
        files, labels_dict = get_data_list(args.data_dir)
        if not files:
            print(f"No valid files found in {args.data_dir}. Please check the dataset path.")
            return
        train_files, val_files = split_dataset(files, labels_dict, subject_aware=args.subject_aware_split)
        print(f"Split strategy -> {'subject-aware heuristic' if args.subject_aware_split else 'stratified random split'}")
        assert_no_split_leakage({"train": train_files, "val": val_files})

    train_files = limit_balanced_split(train_files, labels_dict, args.max_train_samples, random_state=42)
    val_files = limit_balanced_split(val_files, labels_dict, args.max_val_samples, random_state=43)
    if args.max_train_samples or args.max_val_samples:
        print(
            "Runtime cap -> using balanced subsets "
            f"(train max={args.max_train_samples or 'all'}, val max={args.max_val_samples or 'all'})"
        )

    print("Label contract -> REAL=0, FAKE=1 (positive class optimized for recall)")
    print_label_summary("Train", train_files, labels_dict)
    print_label_summary("Val", val_files, labels_dict)
    train_labels = np.array([labels_dict[path] for path in train_files], dtype=np.float32)
    num_fakes = int(train_labels.sum())
    num_reals = int(len(train_labels) - num_fakes)
    base_pos_weight = num_reals / max(num_fakes, 1)
    pos_weight_value = max(base_pos_weight, args.positive_target_weight)
    print(f"FAKE-positive loss weight -> real/fake ratio: {base_pos_weight:.3f}, pos_weight: {pos_weight_value:.3f}")

    train_dataset = DeepfakeDataset(
        train_files,
        labels_dict,
        transform=get_transforms(is_train=True),
        num_frames=args.num_frames,
        is_video=args.is_video,
        face_only=True,
        return_path=False,
    )
    val_dataset = DeepfakeDataset(
        val_files,
        labels_dict,
        transform=get_transforms(is_train=False),
        num_frames=args.num_frames,
        is_video=args.is_video,
        face_only=True,
        return_path=True,
    )

    sampler = build_sampler(train_files, labels_dict) if args.use_weighted_sampler else None
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model = DeepfakeClassifier(
        model_name=args.backbone,
        pretrained=True,
        num_classes=1,
        hidden_dim=args.hidden_dim,
        dropout_head=args.dropout_head,
        dropout_mid=args.dropout_mid,
    ).to(device)
    if args.resume_weights:
        if not os.path.exists(args.resume_weights):
            raise FileNotFoundError(f"Resume weights not found: {args.resume_weights}")
        model.load_state_dict(torch.load(args.resume_weights, map_location=device))
        print(f"Resumed model weights from {args.resume_weights}")

    pos_weight = torch.tensor([pos_weight_value], device=device)
    if args.loss_type == "focal":
        criterion = BinaryFocalWithLogitsLoss(
            pos_weight=pos_weight,
            gamma=args.focal_gamma,
            alpha=args.focal_alpha,
            smoothing=args.label_smoothing,
        )
    else:
        criterion = SmoothedBCEWithLogitsLoss(pos_weight=pos_weight, smoothing=args.label_smoothing)

    stage = configure_fine_tuning_stage(model, epoch=0)
    optimizer = get_optimizer_for_stage(model, args.lr, stage)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_f1 = -1.0
    best_val_loss = float("inf")
    best_threshold = 0.5
    best_temperature = 1.0
    early_stop_counter = 0

    os.makedirs("models/weights", exist_ok=True)
    os.makedirs("models/metrics", exist_ok=True)

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        print("-" * 48)

        new_stage = configure_fine_tuning_stage(model, epoch)
        if new_stage != stage:
            stage = new_stage
            optimizer = get_optimizer_for_stage(model, args.lr, stage)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=max(args.epochs - epoch, 1),
                eta_min=args.lr * 0.05,
            )
        print(f"Fine-tuning stage -> {stage}")

        train_loss, train_logits, train_targets, _ = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            scaler=scaler,
            training=True,
        )
        train_probs = apply_temperature(train_logits, temperature=1.0)
        train_metrics = calculate_metrics(train_targets, train_probs, threshold=best_threshold)
        print(
            "Train -> "
            f"loss: {train_loss:.4f}, acc: {train_metrics['accuracy']:.4f}, "
            f"fake_precision: {train_metrics['fake_precision']:.4f}, "
            f"fake_recall: {train_metrics['fake_recall']:.4f}, fake_f1: {train_metrics['fake_f1']:.4f}"
        )

        val_loss, val_logits, val_targets, val_paths = run_epoch(
            model,
            val_loader,
            criterion,
            optimizer=None,
            device=device,
            scaler=None,
            training=False,
        )
        temperature = calibrate_temperature(val_logits, val_targets, device=device)
        calibrated_probs = apply_temperature(val_logits, temperature=temperature)
        tuned_threshold = find_optimal_threshold(
            val_targets,
            calibrated_probs,
            beta=args.threshold_beta,
            min_recall=args.min_fake_recall,
        )
        val_metrics = calculate_metrics(val_targets, calibrated_probs, threshold=tuned_threshold)
        fake_predicted_real_count = save_false_negative_log(
            val_paths,
            val_targets,
            calibrated_probs,
            threshold=tuned_threshold,
            save_path=f"models/metrics/false_negative_fake_epoch_{epoch + 1}.json",
            image_dir=f"models/metrics/false_negative_fake_epoch_{epoch + 1}",
        )

        print(
            "Val   -> "
            f"loss: {val_loss:.4f}, acc: {val_metrics['accuracy']:.4f}, "
            f"fake_precision: {val_metrics['fake_precision']:.4f}, "
            f"fake_recall: {val_metrics['fake_recall']:.4f}, fake_f1: {val_metrics['fake_f1']:.4f}, "
            f"roc_auc: {val_metrics['roc_auc']:.4f}"
        )
        print(
            f"Best threshold this epoch: {tuned_threshold:.4f} | Temperature: {temperature:.4f} | "
            f"FAKE->REAL errors: {fake_predicted_real_count}"
        )
        print(
            "Confusion matrix (rows=true REAL/FAKE, cols=pred REAL/FAKE) -> "
            f"TN(real->real): {val_metrics['true_negative']} FP(real->fake): {val_metrics['false_positive']} "
            f"FN(fake->real): {val_metrics['false_negative']} TP(fake->fake): {val_metrics['true_positive']}"
        )

        plot_confusion_matrix(
            val_targets,
            calibrated_probs,
            threshold=tuned_threshold,
            save_path=f"models/metrics/confusion_matrix_epoch_{epoch + 1}.png",
        )
        plot_roc_curve(
            val_targets,
            calibrated_probs,
            save_path=f"models/metrics/roc_epoch_{epoch + 1}.png",
        )

        with open(f"models/metrics/epoch_{epoch + 1}_metrics.json", "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "threshold": tuned_threshold,
                    "temperature": temperature,
                    "train_metrics": train_metrics,
                    "val_metrics": val_metrics,
                    "fake_predicted_real": fake_predicted_real_count,
                },
                handle,
                indent=2,
            )

        scheduler.step()

        monitor_score = val_metrics["fake_f1"] + 0.25 * val_metrics["fake_recall"]
        if monitor_score > best_f1:
            best_f1 = monitor_score
            best_threshold = tuned_threshold
            best_temperature = temperature
            torch.save(model.state_dict(), "models/weights/best_model_fake_recall.pth")
            torch.save(model.state_dict(), "models/weights/best_model_bce.pth")
            with open("models/metrics/best_threshold.json", "w", encoding="utf-8") as handle:
                json.dump(
                    {
                        "threshold": best_threshold,
                        "temperature": best_temperature,
                        "monitor_score": best_f1,
                        "f1": val_metrics["fake_f1"],
                        "accuracy": val_metrics["accuracy"],
                        "precision": val_metrics["fake_precision"],
                        "recall": val_metrics["fake_recall"],
                        "roc_auc": val_metrics["roc_auc"],
                        "fake_miss_rate": val_metrics["fake_miss_rate"],
                        "fake_predicted_real": val_metrics["fake_predicted_real"],
                        "label_mapping": {"REAL": 0, "FAKE": 1},
                        "probability_name": "fake_probability",
                        "backbone": args.backbone,
                        "hidden_dim": args.hidden_dim,
                        "dropout_head": args.dropout_head,
                        "dropout_mid": args.dropout_mid,
                        "label_smoothing": args.label_smoothing,
                        "loss_type": args.loss_type,
                    },
                    handle,
                    indent=2,
                )
            print("Saved best model based on validation fake F1 plus fake recall.")
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            early_stop_counter = 0
        else:
            early_stop_counter += 1
            print(f"Early stopping counter: {early_stop_counter}/{args.patience}")
            if early_stop_counter >= args.patience:
                print("Early stopping triggered on validation loss.")
                break


if __name__ == "__main__":
    main()
