"""
Evaluasi model YOLO11 terlatih pada split test (atau val) untuk ketiga dataset Gomulu Zorluk.

Contoh pemakaian:
  python training/yolo11/eval_yolo11.py --dataset all --run-name yolo11n
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Optional

import torch

TRAINING_ROOT = Path(__file__).resolve().parent.parent
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

from config import DATASETS, SUMMARY_OUTPUT_DIR, DatasetSpec, resolve_dataset_keys


def find_best_weights(spec: DatasetSpec, run_name: Optional[str], weights_override: Optional[str]) -> Path:
    if weights_override:
        p = Path(weights_override)
        if not p.exists():
            raise FileNotFoundError(f"Weights tidak ditemukan: {p}")
        return p

    if run_name:
        candidate = spec.yolo_output_dir / run_name / "weights" / "best.pt"
        if candidate.exists():
            return candidate
        raise FileNotFoundError(f"Best weights tidak ditemukan di: {candidate}")

    # Cari best.pt terbaru di dalam spec.yolo_output_dir
    candidates = sorted(
        spec.yolo_output_dir.glob("*/weights/best.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(
            f"Belum ada checkpoint best.pt di {spec.yolo_output_dir}. Jalankan train_yolo11.py terlebih dahulu."
        )
    return candidates[0]


def evaluate_single_dataset(spec: DatasetSpec, args: argparse.Namespace) -> dict:
    if not spec.yolo_yaml.exists():
        raise FileNotFoundError(f"File data.yaml tidak ditemukan: {spec.yolo_yaml}")

    weights_path = find_best_weights(spec, args.run_name, args.weights)
    device = ("0" if torch.cuda.is_available() else "cpu") if args.device.lower() == "auto" else args.device

    print(f"\n{'=' * 72}")
    print(f"[YOLO11 Eval] Dataset: {spec.display_name} ({spec.key})")
    print(f"  Weights: {weights_path}")
    print(f"  Split  : {args.split} | ImgSz: {args.imgsz} | Device: {device}")
    print(f"{'=' * 72}")

    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    eval_project = weights_path.parent.parent / "eval"
    metrics = model.val(
        data=str(spec.yolo_yaml),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        conf=args.conf,
        iou=args.iou,
        project=str(eval_project),
        name=args.split,
        exist_ok=True,
        plots=True,
        verbose=True,
    )

    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)
    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    per_class = {}
    ap50_arr = getattr(metrics.box, "ap50", [])
    ap_arr = getattr(metrics.box, "ap", [])
    class_indices = getattr(metrics.box, "ap_class_index", list(range(len(ap50_arr))))
    for idx_pos, cls_idx in enumerate(class_indices):
        cls_name = spec.classes[int(cls_idx)] if int(cls_idx) < len(spec.classes) else str(cls_idx)
        per_class[cls_name] = {
            "AP50": float(ap50_arr[idx_pos]) if idx_pos < len(ap50_arr) else 0.0,
            "AP50_95": float(ap_arr[idx_pos]) if idx_pos < len(ap_arr) else 0.0,
        }

    result = {
        "dataset": spec.key,
        "display_name": spec.display_name,
        "split": args.split,
        "weights": str(weights_path),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mAP50": round(map50, 4),
        "mAP50_95": round(map50_95, 4),
        "per_class": per_class,
    }

    out_json = weights_path.parent.parent / f"{args.split}_metrics.json"
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"[YOLO11 Eval] {spec.key:10s} | P={precision:.4f} R={recall:.4f} "
        f"F1={f1:.4f} mAP50={map50:.4f} mAP50-95={map50_95:.4f}"
    )
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluasi YOLO11 pada test/val set Gomulu Zorluk.")
    parser.add_argument("--dataset", type=str, default="all", help="all | angulation | class | level")
    parser.add_argument("--run-name", type=str, default=None, help="Nama subfolder run (mis. yolo11n)")
    parser.add_argument("--weights", type=str, default=None, help="Path langsung ke file .pt (untuk 1 dataset)")
    parser.add_argument("--split", type=str, choices=["val", "test"], default="test", help="Split evaluasi")
    parser.add_argument("--imgsz", type=int, default=640, help="Ukuran input gambar")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--conf", type=float, default=0.001, help="Confidence threshold untuk mAP")
    parser.add_argument("--iou", type=float, default=0.6, help="NMS IoU threshold")
    parser.add_argument("--device", type=str, default="auto", help="auto | cpu | 0")
    parser.add_argument("--workers", type=int, default=2, help="Jumlah dataloader workers")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    keys = resolve_dataset_keys(args.dataset)
    if args.weights and len(keys) > 1:
        raise ValueError("--weights hanya dapat digunakan untuk satu dataset sekaligus.")

    rows = []
    for key in keys:
        res = evaluate_single_dataset(DATASETS[key], args)
        rows.append(res)

    SUMMARY_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_csv = SUMMARY_OUTPUT_DIR / f"yolo11_{args.split}_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["dataset", "split", "precision", "recall", "f1", "mAP50", "mAP50_95", "weights"],
        )
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in writer.fieldnames})

    print(f"\nRingkasan evaluasi YOLO11 disimpan di: {summary_csv}")


if __name__ == "__main__":
    main()
