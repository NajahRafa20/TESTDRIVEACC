"""
Training YOLO11 Object Detection untuk 3 dataset Gomulu Zorluk
(Angulation, Class, Level) menggunakan Ultralytics.

Contoh pemakaian:
  python training/yolo11/train_yolo11.py --dataset all --model yolo11n.pt --epochs 50 --batch 8
  python training/yolo11/train_yolo11.py --dataset angulation --model yolo11s.pt --epochs 100 --batch 16 --imgsz 640
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import torch

TRAINING_ROOT = Path(__file__).resolve().parent.parent
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

from config import DATASETS, DatasetSpec, resolve_dataset_keys


def resolve_device(device_arg: str) -> str:
    if device_arg.lower() != "auto":
        return device_arg
    return "0" if torch.cuda.is_available() else "cpu"


def train_single_dataset(spec: DatasetSpec, args: argparse.Namespace) -> dict:
    if not spec.yolo_yaml.exists():
        raise FileNotFoundError(
            f"File {spec.yolo_yaml} belum tersedia.\n"
            f"Jalankan terlebih dahulu: python training/prepare_datasets.py --dataset {spec.key} --format yolo"
        )

    device = resolve_device(args.device)
    project_dir = spec.yolo_output_dir
    project_dir.mkdir(parents=True, exist_ok=True)

    run_name = args.run_name or Path(args.model).stem
    print(f"\n{'=' * 72}")
    print(f"[YOLO11] Mulai Training: {spec.display_name} ({spec.key})")
    print(f"  Model  : {args.model}")
    print(f"  Data   : {spec.yolo_yaml}")
    print(f"  Device : {device} | Epochs: {args.epochs} | Batch: {args.batch} | ImgSz: {args.imgsz}")
    print(f"  Output : {project_dir / run_name}")
    print(f"{'=' * 72}")

    from ultralytics import YOLO

    model = YOLO(args.model)

    train_kwargs = dict(
        data=str(spec.yolo_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        patience=args.patience,
        optimizer=args.optimizer,
        lr0=args.lr0,
        seed=args.seed,
        project=str(project_dir),
        name=run_name,
        exist_ok=True,
        pretrained=True,
        amp=not args.no_amp,
        resume=args.resume,
        # Augmentasi aman untuk radiografi panoramik (OPG):
        # flipud=0.0 karena membalik atas-bawah merusak anatomi Level A/B/C & Angulation
        flipud=0.0,
        fliplr=0.5,
        degrees=10.0,
        translate=0.1,
        scale=0.3,
        mosaic=args.mosaic,
        plots=True,
        verbose=True,
    )

    results = model.train(**train_kwargs)

    save_dir = Path(results.save_dir)
    best_weights = save_dir / "weights" / "best.pt"
    last_weights = save_dir / "weights" / "last.pt"

    metrics_dict = {}
    if hasattr(results, "results_dict") and results.results_dict:
        metrics_dict = {k: float(v) for k, v in results.results_dict.items()}

    summary = {
        "dataset": spec.key,
        "display_name": spec.display_name,
        "classes": spec.classes,
        "model": args.model,
        "run_name": run_name,
        "device": device,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "save_dir": str(save_dir),
        "best_weights": str(best_weights),
        "last_weights": str(last_weights),
        "val_metrics": metrics_dict,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }

    summary_file = save_dir / "train_summary.json"
    summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[YOLO11] Selesai ({spec.key}). Best weights: {best_weights}")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Training YOLO11 pada dataset Gomulu Zorluk (Angulation, Class, Level)."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="all",
        help="Target dataset: all | angulation | class | level (atau dipisah koma)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11n.pt",
        help="Pretrained weights YOLO11: yolo11n.pt | yolo11s.pt | yolo11m.pt | yolo11l.pt | yolo11x.pt",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Jumlah epoch training (default: 50)")
    parser.add_argument("--imgsz", type=int, default=640, help="Ukuran input gambar YOLO11 (default: 640)")
    parser.add_argument(
        "--batch",
        type=int,
        default=8,
        help="Batch size (default: 8 agar aman untuk GPU VRAM 2GB; naikkan ke 16/32 di GPU lebih besar)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device komputasi: auto | cpu | 0 | 0,1 (default: auto)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Jumlah dataloader workers (default: 2; set 0 jika ada kendala multiprocessing di Windows)",
    )
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience (default: 15)")
    parser.add_argument("--optimizer", type=str, default="auto", help="Optimizer YOLO (default: auto)")
    parser.add_argument("--lr0", type=float, default=0.01, help="Initial learning rate (default: 0.01)")
    parser.add_argument("--mosaic", type=float, default=1.0, help="Probabilitas augmentasi mosaic (default: 1.0)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--run-name", type=str, default=None, help="Nama subfolder run (default: nama model)")
    parser.add_argument("--no-amp", action="store_true", help="Nonaktifkan Automatic Mixed Precision (FP16)")
    parser.add_argument("--resume", action="store_true", help="Lanjutkan training dari checkpoint terakhir")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    keys = resolve_dataset_keys(args.dataset)
    all_summaries = []

    for key in keys:
        spec = DATASETS[key]
        summary = train_single_dataset(spec, args)
        all_summaries.append(summary)

    print("\n=== Ringkasan Training YOLO11 ===")
    for item in all_summaries:
        m50 = item["val_metrics"].get("metrics/mAP50(B)", float("nan"))
        m5095 = item["val_metrics"].get("metrics/mAP50-95(B)", float("nan"))
        print(
            f"  {item['dataset']:10s} | mAP50={m50:.4f} | mAP50-95={m5095:.4f} | best={item['best_weights']}"
        )


if __name__ == "__main__":
    main()
