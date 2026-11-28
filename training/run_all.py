"""
Orchestrator satu perintah untuk menjalankan seluruh pipeline training & evaluasi:
  1. Persiapan data (Roboflow TF CSV -> YOLO11 + ROI Crops ResNet50)
  2. Training & Evaluasi YOLO11 pada ketiga dataset (Angulation, Class, Level)
  3. Training & Evaluasi CNN ResNet50 pada ketiga dataset (Angulation, Class, Level)

Contoh pemakaian:
  python training/run_all.py
  python training/run_all.py --dataset angulation --only both --yolo-epochs 50 --resnet-epochs 30
  python training/run_all.py --skip-prepare --only resnet50 --resnet-batch 32
"""

import argparse
import subprocess
import sys
from pathlib import Path

TRAINING_ROOT = Path(__file__).resolve().parent


def run_step(title: str, cmd: list) -> None:
    print(f"\n{'#' * 76}")
    print(f"# {title}")
    print(f"# CMD: {' '.join(cmd)}")
    print(f"{'#' * 76}")
    subprocess.run(cmd, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Jalankan pipeline lengkap persiapan data, training, dan evaluasi YOLO11 & CNN ResNet50."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="all",
        help="Target dataset: all | angulation | class | level (atau dipisah koma)",
    )
    parser.add_argument(
        "--only",
        type=str,
        choices=["both", "yolo11", "resnet50"],
        default="both",
        help="Model yang dijalankan (default: both)",
    )
    parser.add_argument("--skip-prepare", action="store_true", help="Lewati langkah prepare_datasets.py")
    parser.add_argument("--skip-eval", action="store_true", help="Lewati evaluasi test set setelah training")
    parser.add_argument("--device", type=str, default="auto", help="auto | cpu | 0 / cuda")

    # Hyperparameter YOLO11
    parser.add_argument("--yolo-model", type=str, default="yolo11n.pt", help="Weights YOLO11 (default: yolo11n.pt)")
    parser.add_argument("--yolo-epochs", type=int, default=50, help="Epoch YOLO11 (default: 50)")
    parser.add_argument("--yolo-batch", type=int, default=8, help="Batch size YOLO11 (default: 8)")
    parser.add_argument("--yolo-imgsz", type=int, default=640, help="Ukuran gambar YOLO11 (default: 640)")

    # Hyperparameter CNN ResNet50
    parser.add_argument("--resnet-epochs", type=int, default=30, help="Epoch ResNet50 (default: 30)")
    parser.add_argument("--resnet-batch", type=int, default=16, help="Batch size ResNet50 (default: 16)")
    parser.add_argument("--resnet-imgsz", type=int, default=224, help="Ukuran gambar ResNet50 (default: 224)")
    parser.add_argument("--resnet-lr", type=float, default=3e-4, help="Learning rate ResNet50 (default: 3e-4)")
    parser.add_argument("--crop-padding", type=float, default=0.20, help="Padding ROI crop ResNet50 (default: 0.20)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    py = sys.executable

    if not args.skip_prepare:
        fmt = "all" if args.only == "both" else ("yolo" if args.only == "yolo11" else "resnet50")
        run_step(
            f"Tahap 1: Persiapan Dataset ({args.dataset} | format={fmt})",
            [
                py,
                str(TRAINING_ROOT / "prepare_datasets.py"),
                "--dataset",
                args.dataset,
                "--format",
                fmt,
                "--crop-padding",
                str(args.crop_padding),
            ],
        )

    if args.only in ("both", "yolo11"):
        yolo_run_name = Path(args.yolo_model).stem
        yolo_device = args.device if args.device != "cuda" else "0"
        run_step(
            f"Tahap 2A: Training YOLO11 ({args.yolo_model}) pada dataset={args.dataset}",
            [
                py,
                str(TRAINING_ROOT / "yolo11" / "train_yolo11.py"),
                "--dataset",
                args.dataset,
                "--model",
                args.yolo_model,
                "--epochs",
                str(args.yolo_epochs),
                "--batch",
                str(args.yolo_batch),
                "--imgsz",
                str(args.yolo_imgsz),
                "--device",
                yolo_device,
                "--run-name",
                yolo_run_name,
            ],
        )
        if not args.skip_eval:
            run_step(
                f"Tahap 2B: Evaluasi Test Set YOLO11 ({yolo_run_name})",
                [
                    py,
                    str(TRAINING_ROOT / "yolo11" / "eval_yolo11.py"),
                    "--dataset",
                    args.dataset,
                    "--run-name",
                    yolo_run_name,
                    "--imgsz",
                    str(args.yolo_imgsz),
                    "--batch",
                    str(args.yolo_batch),
                    "--device",
                    yolo_device,
                ],
            )

    if args.only in ("both", "resnet50"):
        resnet_device = "cuda" if args.device == "0" else args.device
        run_step(
            f"Tahap 3A: Training CNN ResNet50 pada dataset={args.dataset}",
            [
                py,
                str(TRAINING_ROOT / "resnet50" / "train_resnet50.py"),
                "--dataset",
                args.dataset,
                "--epochs",
                str(args.resnet_epochs),
                "--batch-size",
                str(args.resnet_batch),
                "--img-size",
                str(args.resnet_imgsz),
                "--lr",
                str(args.resnet_lr),
                "--device",
                resnet_device,
            ],
        )
        if not args.skip_eval:
            run_step(
                "Tahap 3B: Evaluasi Test Set CNN ResNet50",
                [
                    py,
                    str(TRAINING_ROOT / "resnet50" / "eval_resnet50.py"),
                    "--dataset",
                    args.dataset,
                    "--batch-size",
                    str(args.resnet_batch),
                    "--device",
                    resnet_device,
                ],
            )

    print("\nSemua tahapan pipeline selesai! Lihat hasil di folder training/outputs/.")


if __name__ == "__main__":
    main()
