"""
Evaluasi model CNN ResNet50 terlatih pada split test (atau val) untuk ketiga dataset Gomulu Zorluk.
Menghasilkan metrik Accuracy, Macro/Weighted F1, Precision, Recall, ROC-AUC,
classification report, CSV prediksi, dan gambar Confusion Matrix.

Contoh pemakaian:
  python training/resnet50/eval_resnet50.py --dataset all --run-name resnet50
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

TRAINING_ROOT = Path(__file__).resolve().parent.parent
RESNET_ROOT = Path(__file__).resolve().parent
for p in (str(TRAINING_ROOT), str(RESNET_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from config import DATASETS, SUMMARY_OUTPUT_DIR, DatasetSpec, resolve_dataset_keys
from dataset import ROICropDataset, build_transforms
from model import build_resnet50


def find_checkpoint(spec: DatasetSpec, run_name: Optional[str], ckpt_override: Optional[str]) -> Path:
    if ckpt_override:
        p = Path(ckpt_override)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint tidak ditemukan: {p}")
        return p

    if run_name:
        candidate = spec.resnet_output_dir / run_name / "best.pt"
        if candidate.exists():
            return candidate
        raise FileNotFoundError(f"Checkpoint best.pt tidak ditemukan di: {candidate}")

    candidates = sorted(
        spec.resnet_output_dir.glob("*/best.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(
            f"Belum ada checkpoint best.pt di {spec.resnet_output_dir}. Jalankan train_resnet50.py terlebih dahulu."
        )
    return candidates[0]


def save_confusion_matrix_png(
    cm: np.ndarray,
    classes: List[str],
    out_path: Path,
    title: str,
) -> None:
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(float), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap=plt.cm.Blues, vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Proporsi per Kelas")

    tick_marks = np.arange(len(classes))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(classes, rotation=30, ha="right")
    ax.set_yticklabels(classes)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            text_color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(
                j,
                i,
                f"{cm[i, j]}\n({cm_norm[i, j] * 100:.1f}%)",
                ha="center",
                va="center",
                color=text_color,
                fontsize=9,
            )

    ax.set_ylabel("Label Aktual")
    ax.set_xlabel("Label Prediksi")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def evaluate_single_dataset(spec: DatasetSpec, args: argparse.Namespace) -> dict:
    ckpt_path = find_checkpoint(spec, args.run_name, args.checkpoint)
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device.lower() == "auto"
        else torch.device(args.device)
    )

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    classes = ckpt.get("classes", spec.classes)
    img_size = int(ckpt.get("img_size", args.img_size))
    dropout = float(ckpt.get("dropout", 0.3))

    split_dir = spec.resnet_dir / args.split
    if not split_dir.exists():
        raise FileNotFoundError(f"Folder split '{args.split}' tidak ditemukan di {split_dir}")

    ds = ROICropDataset(split_dir, classes, transform=build_transforms(img_size, is_train=False))
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
    )

    model = build_resnet50(num_classes=len(classes), pretrained=False, dropout=dropout).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    print(f"\n{'=' * 72}")
    print(f"[ResNet50 Eval] Dataset: {spec.display_name} ({spec.key})")
    print(f"  Checkpoint: {ckpt_path}")
    print(f"  Split     : {args.split} ({len(ds)} ROI crops) | ImgSz: {img_size} | Device: {device}")
    print(f"{'=' * 72}")

    all_targets: List[int] = []
    all_preds: List[int] = []
    all_probs: List[np.ndarray] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1).tolist()

        all_probs.append(probs)
        all_preds.extend(preds)
        all_targets.extend(targets.tolist())

    probs_matrix = np.concatenate(all_probs, axis=0)
    acc = float(accuracy_score(all_targets, all_preds))
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(all_targets, all_preds, average="weighted", zero_division=0))
    macro_prec = float(precision_score(all_targets, all_preds, average="macro", zero_division=0))
    macro_rec = float(recall_score(all_targets, all_preds, average="macro", zero_division=0))

    try:
        roc_auc = float(roc_auc_score(all_targets, probs_matrix, multi_class="ovr", average="macro"))
    except ValueError:
        roc_auc = float("nan")

    cm = confusion_matrix(all_targets, all_preds, labels=list(range(len(classes))))
    report_txt = classification_report(
        all_targets,
        all_preds,
        labels=list(range(len(classes))),
        target_names=classes,
        digits=4,
        zero_division=0,
    )
    report_dict = classification_report(
        all_targets,
        all_preds,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )

    out_dir = ckpt_path.parent
    (out_dir / f"classification_report_{args.split}.txt").write_text(report_txt, encoding="utf-8")
    save_confusion_matrix_png(
        cm,
        classes,
        out_dir / f"confusion_matrix_{args.split}.png",
        title=f"ResNet50 Confusion Matrix ({spec.key} - {args.split})",
    )

    # Simpan prediksi per crop
    preds_csv = out_dir / f"predictions_{args.split}.csv"
    with preds_csv.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["image_path", "true_class", "pred_class", "confidence", "correct"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for (img_path, true_idx), pred_idx, prob_vec in zip(ds.samples, all_preds, probs_matrix):
            writer.writerow(
                {
                    "image_path": str(img_path),
                    "true_class": classes[true_idx],
                    "pred_class": classes[pred_idx],
                    "confidence": round(float(prob_vec[pred_idx]), 5),
                    "correct": int(true_idx == pred_idx),
                }
            )

    result = {
        "dataset": spec.key,
        "display_name": spec.display_name,
        "split": args.split,
        "num_samples": len(ds),
        "checkpoint": str(ckpt_path),
        "accuracy": round(acc, 4),
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_roc_auc": None if np.isnan(roc_auc) else round(roc_auc, 4),
        "confusion_matrix": cm.tolist(),
        "per_class": {c: report_dict[c] for c in classes if c in report_dict},
    }
    (out_dir / f"{args.split}_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(report_txt)
    print(
        f"[ResNet50 Eval] {spec.key:10s} | Acc={acc:.4f} Macro-F1={macro_f1:.4f} "
        f"Weighted-F1={weighted_f1:.4f} ROC-AUC={roc_auc:.4f}"
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluasi CNN ResNet50 pada test/val set Gomulu Zorluk.")
    parser.add_argument("--dataset", type=str, default="all", help="all | angulation | class | level")
    parser.add_argument("--run-name", type=str, default="resnet50", help="Nama subfolder run (default: resnet50)")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path langsung ke best.pt (untuk 1 dataset)")
    parser.add_argument("--split", type=str, choices=["val", "test"], default="test", help="Split evaluasi")
    parser.add_argument("--img-size", type=int, default=224, help="Fallback ukuran input jika tidak ada di checkpoint")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size evaluasi")
    parser.add_argument("--workers", type=int, default=2, help="Jumlah DataLoader workers")
    parser.add_argument("--device", type=str, default="auto", help="auto | cpu | cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    keys = resolve_dataset_keys(args.dataset)
    if args.checkpoint and len(keys) > 1:
        raise ValueError("--checkpoint hanya dapat digunakan untuk satu dataset sekaligus.")

    rows = [evaluate_single_dataset(DATASETS[key], args) for key in keys]

    SUMMARY_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_csv = SUMMARY_OUTPUT_DIR / f"resnet50_{args.split}_summary.csv"
    fieldnames = [
        "dataset",
        "split",
        "num_samples",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
        "macro_roc_auc",
        "checkpoint",
    ]
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in fieldnames})

    print(f"\nRingkasan evaluasi CNN ResNet50 disimpan di: {summary_csv}")


if __name__ == "__main__":
    main()
