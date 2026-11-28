"""
Training CNN ResNet50 (PyTorch) pada ROI crops dari ketiga dataset Gomulu Zorluk
(Angulation, Class, Level).

Fitur utama:
  - Transfer learning ResNet50 (IMAGENET1K_V2) dengan warmup freeze backbone bertahap
  - Class-weighted CrossEntropyLoss untuk kelas tidak seimbang (distoangular, CLASS 3)
  - Automatic Mixed Precision (FP16) saat CUDA tersedia
  - CosineAnnealingLR + Early Stopping berbasis Validation Macro-F1
  - Menyimpan best.pt, last.pt, history.csv, training_curves.png, dan train_summary.json

Contoh pemakaian:
  python training/resnet50/train_resnet50.py --dataset all --epochs 30 --batch-size 16
  python training/resnet50/train_resnet50.py --dataset class --epochs 40 --batch-size 32 --lr 3e-4
"""

import argparse
import csv
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

TRAINING_ROOT = Path(__file__).resolve().parent.parent
RESNET_ROOT = Path(__file__).resolve().parent
for p in (str(TRAINING_ROOT), str(RESNET_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from config import DATASETS, DatasetSpec, resolve_dataset_keys
from dataset import ROICropDataset, build_transforms
from model import build_resnet50, set_backbone_trainable


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg.lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
) -> Tuple[float, float, float]:
    model.train()
    running_loss = 0.0
    total_samples = 0
    all_preds: List[int] = []
    all_targets: List[int] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        scaler.step(optimizer)
        scaler.update()

        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        total_samples += batch_size

        preds = logits.argmax(dim=1).detach().cpu().tolist()
        all_preds.extend(preds)
        all_targets.extend(targets.detach().cpu().tolist())

    avg_loss = running_loss / max(total_samples, 1)
    acc = float(accuracy_score(all_targets, all_preds))
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    return avg_loss, acc, macro_f1


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> Tuple[float, float, float]:
    model.eval()
    running_loss = 0.0
    total_samples = 0
    all_preds: List[int] = []
    all_targets: List[int] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)

        batch_size = targets.size(0)
        running_loss += loss.item() * batch_size
        total_samples += batch_size

        preds = logits.argmax(dim=1).detach().cpu().tolist()
        all_preds.extend(preds)
        all_targets.extend(targets.detach().cpu().tolist())

    avg_loss = running_loss / max(total_samples, 1)
    acc = float(accuracy_score(all_targets, all_preds))
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    return avg_loss, acc, macro_f1


def plot_training_curves(history: List[Dict[str, float]], out_path: Path, title: str) -> None:
    epochs = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train Loss")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="Val Loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, [h["train_acc"] for h in history], label="Train Acc")
    axes[1].plot(epochs, [h["val_acc"] for h in history], label="Val Acc")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    axes[2].plot(epochs, [h["train_f1"] for h in history], label="Train Macro-F1")
    axes[2].plot(epochs, [h["val_f1"] for h in history], label="Val Macro-F1")
    axes[2].set_title("Macro-F1")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylim(0.0, 1.02)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train_single_dataset(spec: DatasetSpec, args: argparse.Namespace) -> dict:
    train_dir = spec.resnet_dir / "train"
    val_dir = spec.resnet_dir / "val"
    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(
            f"Folder ROI crops belum tersedia di {spec.resnet_dir}.\n"
            f"Jalankan terlebih dahulu: python training/prepare_datasets.py --dataset {spec.key} --format resnet50"
        )

    seed_everything(args.seed)
    device = resolve_device(args.device)
    use_amp = (device.type == "cuda") and (not args.no_amp)

    run_name = args.run_name or "resnet50"
    out_dir = spec.resnet_output_dir / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    train_ds = ROICropDataset(train_dir, spec.classes, transform=build_transforms(args.img_size, is_train=True))
    val_ds = ROICropDataset(val_dir, spec.classes, transform=build_transforms(args.img_size, is_train=False))

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=pin_memory,
    )

    print(f"\n{'=' * 72}")
    print(f"[ResNet50] Mulai Training: {spec.display_name} ({spec.key})")
    print(f"  Train crops : {len(train_ds)} | Distribusi: {dict(zip(spec.classes, train_ds.get_class_counts()))}")
    print(f"  Val crops   : {len(val_ds)} | Distribusi: {dict(zip(spec.classes, val_ds.get_class_counts()))}")
    print(f"  Device      : {device} (AMP={use_amp}) | Epochs: {args.epochs} | Batch: {args.batch_size} | ImgSz: {args.img_size}")
    print(f"  Output      : {out_dir}")
    print(f"{'=' * 72}")

    model = build_resnet50(
        num_classes=len(spec.classes),
        pretrained=not args.no_pretrained,
        dropout=args.dropout,
    ).to(device)

    class_weights = None if args.no_class_weights else train_ds.compute_class_weights().to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)

    if args.freeze_epochs > 0:
        set_backbone_trainable(model, trainable=False)
        print(f"  -> Backbone dibekukan selama {args.freeze_epochs} epoch awal (warmup classifier head).")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.01
    )
    scaler = torch.amp.GradScaler(enabled=use_amp)

    best_val_f1 = -1.0
    best_val_acc = 0.0
    best_epoch = 0
    epochs_no_improve = 0
    history: List[Dict[str, float]] = []

    best_ckpt = out_dir / "best.pt"
    last_ckpt = out_dir / "last.pt"

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()

        # Unfreeze backbone setelah fase warmup selesai
        if args.freeze_epochs > 0 and epoch == args.freeze_epochs + 1:
            set_backbone_trainable(model, trainable=True)
            fine_tune_lr = args.lr * 0.3
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=fine_tune_lr,
                weight_decay=args.weight_decay,
            )
            remaining = max(args.epochs - args.freeze_epochs, 1)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=remaining, eta_min=fine_tune_lr * 0.01
            )
            print(f"  -> Epoch {epoch}: Backbone dibuka penuh (fine-tuning lr={fine_tune_lr:.2e}).")

        train_loss, train_acc, train_f1 = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, use_amp
        )
        val_loss, val_acc, val_f1 = evaluate_epoch(
            model, val_loader, criterion, device, use_amp
        )
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        elapsed = time.time() - t0

        record = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": round(train_loss, 5),
            "train_acc": round(train_acc, 5),
            "train_f1": round(train_f1, 5),
            "val_loss": round(val_loss, 5),
            "val_acc": round(val_acc, 5),
            "val_f1": round(val_f1, 5),
            "seconds": round(elapsed, 2),
        }
        history.append(record)

        marker = ""
        ckpt_payload = {
            "dataset": spec.key,
            "display_name": spec.display_name,
            "classes": spec.classes,
            "img_size": args.img_size,
            "dropout": args.dropout,
            "epoch": epoch,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_macro_f1": val_f1,
            "model_state_dict": model.state_dict(),
        }
        torch.save(ckpt_payload, last_ckpt)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_val_acc = val_acc
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(ckpt_payload, best_ckpt)
            marker = " *BEST*"
        else:
            epochs_no_improve += 1

        print(
            f"  Epoch {epoch:03d}/{args.epochs:03d} ({elapsed:5.1f}s) | "
            f"Tr Loss={train_loss:.4f} Acc={train_acc:.4f} F1={train_f1:.4f} | "
            f"Val Loss={val_loss:.4f} Acc={val_acc:.4f} F1={val_f1:.4f}{marker}"
        )

        if args.patience > 0 and epochs_no_improve >= args.patience:
            print(f"  -> Early stopping di epoch {epoch} (tidak membaik selama {args.patience} epoch).")
            break

    # Simpan riwayat training ke CSV dan kurva PNG
    history_csv = out_dir / "history.csv"
    with history_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    plot_training_curves(
        history,
        out_dir / "training_curves.png",
        title=f"CNN ResNet50 - {spec.display_name}",
    )

    summary = {
        "dataset": spec.key,
        "display_name": spec.display_name,
        "classes": spec.classes,
        "run_name": run_name,
        "device": str(device),
        "img_size": args.img_size,
        "batch_size": args.batch_size,
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "best_val_acc": round(best_val_acc, 4),
        "best_val_macro_f1": round(best_val_f1, 4),
        "best_checkpoint": str(best_ckpt),
        "last_checkpoint": str(last_ckpt),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[ResNet50] Selesai ({spec.key}). Best Epoch={best_epoch} | "
        f"Val Acc={best_val_acc:.4f} | Val Macro-F1={best_val_f1:.4f} | {best_ckpt}"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Training CNN ResNet50 pada ROI Crops dataset Gomulu Zorluk."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="all",
        help="Target dataset: all | angulation | class | level (atau dipisah koma)",
    )
    parser.add_argument("--epochs", type=int, default=30, help="Jumlah epoch training (default: 30)")
    parser.add_argument(
        "--freeze-epochs",
        type=int,
        default=3,
        help="Jumlah epoch awal dengan backbone ResNet50 dibekukan (default: 3, set 0 untuk langsung full fine-tune)",
    )
    parser.add_argument("--img-size", type=int, default=224, help="Ukuran input gambar (default: 224)")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size (default: 16 agar aman untuk GPU VRAM 2GB; naikkan ke 32/64 di GPU besar)",
    )
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate awal (default: 3e-4)")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay AdamW (default: 1e-4)")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout sebelum FC layer (default: 0.3)")
    parser.add_argument("--label-smoothing", type=float, default=0.05, help="Label smoothing (default: 0.05)")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience (default: 10)")
    parser.add_argument("--workers", type=int, default=2, help="Jumlah DataLoader workers (default: 2)")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto | cpu | cuda | cuda:0")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--run-name", type=str, default="resnet50", help="Nama subfolder run (default: resnet50)")
    parser.add_argument("--no-pretrained", action="store_true", help="Latih dari awal tanpa bobot ImageNet")
    parser.add_argument("--no-class-weights", action="store_true", help="Nonaktifkan pembobotan kelas otomatis")
    parser.add_argument("--no-amp", action="store_true", help="Nonaktifkan Automatic Mixed Precision (FP16)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    keys = resolve_dataset_keys(args.dataset)
    summaries = []

    for key in keys:
        summaries.append(train_single_dataset(DATASETS[key], args))

    print("\n=== Ringkasan Training CNN ResNet50 ===")
    for item in summaries:
        print(
            f"  {item['dataset']:10s} | Best Ep={item['best_epoch']:02d} | "
            f"Val Acc={item['best_val_acc']:.4f} | Val Macro-F1={item['best_val_macro_f1']:.4f}"
        )


if __name__ == "__main__":
    main()
