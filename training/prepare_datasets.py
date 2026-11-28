"""
Konversi dataset Roboflow TensorFlow Object Detection CSV (_annotations.csv)
ke dua format siap training:
  1. YOLO11 Object Detection  -> training/data/yolo/<dataset>/{images,labels}/{train,val,test} + data.yaml
  2. CNN ResNet50 ROI Crops   -> training/data/resnet50/<dataset>/{train,val,test}/<class_name>/*.jpg

Catatan Domain:
  Setiap gambar radiografi panoramik (OPG) dapat berisi 1-2 gigi molar ketiga impaksi
  dengan kelas berbeda di sisi kiri dan kanan. Oleh karena itu, untuk CNN ResNet50
  setiap bounding box di-crop dengan padding konteks (default 20%) agar hubungan
  dengan gigi molar kedua, bidang oklusal, dan ramus tetap terlihat.
"""

import argparse
import csv
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image

# Pastikan root folder training bisa di-import baik via module maupun direct script
TRAINING_ROOT = Path(__file__).resolve().parent
if str(TRAINING_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAINING_ROOT))

from config import DATASETS, RAW_TO_STD_SPLITS, DatasetSpec, resolve_dataset_keys

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _read_annotations_csv(csv_path: Path) -> Dict[str, List[dict]]:
    """Membaca _annotations.csv dengan aman (mengabaikan baris kosong atau tidak valid)."""
    grouped: Dict[str, List[dict]] = defaultdict(list)
    if not csv_path.exists():
        raise FileNotFoundError(f"File anotasi tidak ditemukan: {csv_path}")

    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row:
                continue
            filename = (row.get("filename") or "").strip()
            cls_name = (row.get("class") or "").strip()
            if not filename or not cls_name:
                continue
            try:
                width = float(row["width"])
                height = float(row["height"])
                xmin = float(row["xmin"])
                ymin = float(row["ymin"])
                xmax = float(row["xmax"])
                ymax = float(row["ymax"])
            except (KeyError, TypeError, ValueError):
                continue

            if width <= 0 or height <= 0 or xmax <= xmin or ymax <= ymin:
                continue

            grouped[filename].append(
                {
                    "width": width,
                    "height": height,
                    "class": cls_name,
                    "xmin": xmin,
                    "ymin": ymin,
                    "xmax": xmax,
                    "ymax": ymax,
                }
            )
    return grouped


def _link_or_copy(src: Path, dst: Path, mode: str) -> str:
    """Menyalin atau membuat hardlink/symlink gambar ke direktori tujuan."""
    if dst.exists():
        return "exists"

    if mode == "copy":
        shutil.copy2(src, dst)
        return "copy"

    if mode == "hardlink":
        os.link(src, dst)
        return "hardlink"

    if mode == "symlink":
        os.symlink(src, dst)
        return "symlink"

    # mode == "auto": coba hardlink (hemat disk), fallback ke copy
    try:
        os.link(src, dst)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def _write_yolo_yaml(spec: DatasetSpec) -> Path:
    """Menulis file data.yaml standar Ultralytics tanpa bergantung pada PyYAML."""
    yaml_path = spec.yolo_yaml
    yaml_path.parent.mkdir(parents=True, exist_ok=True)

    root_posix = spec.yolo_dir.resolve().as_posix()
    lines = [
        f"# Auto-generated for {spec.display_name}",
        f"path: {root_posix}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "",
        f"nc: {len(spec.classes)}",
        "names:",
    ]
    for idx, cls_name in enumerate(spec.classes):
        lines.append(f"  {idx}: '{cls_name}'")

    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


def prepare_yolo_dataset(
    spec: DatasetSpec,
    link_mode: str = "auto",
    overwrite: bool = False,
    max_images_per_split: Optional[int] = None,
) -> dict:
    """Menyiapkan dataset format YOLO11 untuk satu DatasetSpec."""
    class_to_id = {name: idx for idx, name in enumerate(spec.classes)}
    yolo_root = spec.yolo_dir

    if overwrite and yolo_root.exists():
        shutil.rmtree(yolo_root)

    summary = {"dataset": spec.key, "format": "yolo11", "splits": {}}

    for raw_split, std_split in RAW_TO_STD_SPLITS.items():
        raw_split_dir = spec.raw_dir / raw_split
        csv_path = raw_split_dir / "_annotations.csv"
        annotations = _read_annotations_csv(csv_path)

        out_img_dir = yolo_root / "images" / std_split
        out_lbl_dir = yolo_root / "labels" / std_split
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        image_files = sorted(
            p for p in raw_split_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        if max_images_per_split is not None:
            image_files = image_files[:max_images_per_split]

        box_count = 0
        bg_count = 0
        class_counts: Counter = Counter()
        link_methods: Counter = Counter()

        for img_path in image_files:
            dst_img = out_img_dir / img_path.name
            method = _link_or_copy(img_path, dst_img, link_mode)
            link_methods[method] += 1

            boxes = annotations.get(img_path.name, [])
            label_lines: List[str] = []
            for box in boxes:
                cls_name = box["class"]
                if cls_name not in class_to_id:
                    continue
                cls_id = class_to_id[cls_name]
                w_img = box["width"]
                h_img = box["height"]

                x1 = max(0.0, min(box["xmin"], w_img))
                y1 = max(0.0, min(box["ymin"], h_img))
                x2 = max(0.0, min(box["xmax"], w_img))
                y2 = max(0.0, min(box["ymax"], h_img))
                bw = x2 - x1
                bh = y2 - y1
                if bw <= 0 or bh <= 0:
                    continue

                cx = ((x1 + x2) / 2.0) / w_img
                cy = ((y1 + y2) / 2.0) / h_img
                nw = bw / w_img
                nh = bh / h_img

                cx = min(max(cx, 0.0), 1.0)
                cy = min(max(cy, 0.0), 1.0)
                nw = min(max(nw, 0.0), 1.0)
                nh = min(max(nh, 0.0), 1.0)

                label_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                box_count += 1
                class_counts[cls_name] += 1

            if not label_lines:
                bg_count += 1

            lbl_path = out_lbl_dir / f"{img_path.stem}.txt"
            lbl_path.write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")

        summary["splits"][std_split] = {
            "images": len(image_files),
            "background_images": bg_count,
            "boxes": box_count,
            "class_counts": dict(sorted(class_counts.items())),
            "link_methods": dict(link_methods),
        }

    yaml_path = _write_yolo_yaml(spec)
    summary["data_yaml"] = str(yaml_path)
    return summary


def _compute_padded_box(
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    img_w: int,
    img_h: int,
    padding: float,
) -> Tuple[int, int, int, int]:
    """Memperluas bounding box sebesar rasio padding sambil tetap di dalam batas gambar."""
    bw = xmax - xmin
    bh = ymax - ymin
    pad_x = bw * padding
    pad_y = bh * padding

    cx1 = max(0, int(round(xmin - pad_x)))
    cy1 = max(0, int(round(ymin - pad_y)))
    cx2 = min(img_w, int(round(xmax + pad_x)))
    cy2 = min(img_h, int(round(ymax + pad_y)))
    return cx1, cy1, cx2, cy2


def prepare_resnet_dataset(
    spec: DatasetSpec,
    crop_padding: float = 0.20,
    jpeg_quality: int = 95,
    overwrite: bool = False,
    max_images_per_split: Optional[int] = None,
) -> dict:
    """Menyiapkan dataset ROI Crop ImageFolder untuk klasifikasi CNN ResNet50."""
    class_to_id = {name: idx for idx, name in enumerate(spec.classes)}
    resnet_root = spec.resnet_dir

    if overwrite and resnet_root.exists():
        shutil.rmtree(resnet_root)

    summary = {
        "dataset": spec.key,
        "format": "resnet50_roi_crops",
        "crop_padding": crop_padding,
        "splits": {},
    }

    for raw_split, std_split in RAW_TO_STD_SPLITS.items():
        raw_split_dir = spec.raw_dir / raw_split
        csv_path = raw_split_dir / "_annotations.csv"
        annotations = _read_annotations_csv(csv_path)

        split_out_dir = resnet_root / std_split
        for cls_name in spec.classes:
            (split_out_dir / cls_name).mkdir(parents=True, exist_ok=True)

        annotated_names = sorted(annotations.keys())
        if max_images_per_split is not None:
            annotated_names = annotated_names[:max_images_per_split]

        meta_rows: List[dict] = []
        class_counts: Counter = Counter()
        skipped_missing = 0
        total_crops = 0

        for img_name in annotated_names:
            img_path = raw_split_dir / img_name
            if not img_path.exists():
                skipped_missing += 1
                continue

            boxes = annotations[img_name]
            with Image.open(img_path) as im:
                rgb_im = im.convert("RGB")
                img_w, img_h = rgb_im.size

                for box_idx, box in enumerate(boxes):
                    cls_name = box["class"]
                    if cls_name not in class_to_id:
                        continue

                    cx1, cy1, cx2, cy2 = _compute_padded_box(
                        box["xmin"],
                        box["ymin"],
                        box["xmax"],
                        box["ymax"],
                        img_w,
                        img_h,
                        crop_padding,
                    )
                    if cx2 <= cx1 or cy2 <= cy1:
                        continue

                    crop_filename = f"{Path(img_name).stem}__box{box_idx:02d}.jpg"
                    crop_path = split_out_dir / cls_name / crop_filename

                    if not crop_path.exists():
                        cropped = rgb_im.crop((cx1, cy1, cx2, cy2))
                        cropped.save(crop_path, format="JPEG", quality=jpeg_quality)

                    total_crops += 1
                    class_counts[cls_name] += 1
                    meta_rows.append(
                        {
                            "crop_relpath": f"{cls_name}/{crop_filename}",
                            "source_image": img_name,
                            "class": cls_name,
                            "class_id": class_to_id[cls_name],
                            "xmin": int(round(box["xmin"])),
                            "ymin": int(round(box["ymin"])),
                            "xmax": int(round(box["xmax"])),
                            "ymax": int(round(box["ymax"])),
                            "crop_xmin": cx1,
                            "crop_ymin": cy1,
                            "crop_xmax": cx2,
                            "crop_ymax": cy2,
                        }
                    )

        meta_csv = split_out_dir / "crops_metadata.csv"
        fieldnames = [
            "crop_relpath",
            "source_image",
            "class",
            "class_id",
            "xmin",
            "ymin",
            "xmax",
            "ymax",
            "crop_xmin",
            "crop_ymin",
            "crop_xmax",
            "crop_ymax",
        ]
        with meta_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(meta_rows)

        summary["splits"][std_split] = {
            "source_images": len(annotated_names) - skipped_missing,
            "missing_images": skipped_missing,
            "crops": total_crops,
            "class_counts": dict(sorted(class_counts.items())),
        }

    # Simpan daftar kelas dan urutan label konsisten
    classes_json = resnet_root / "classes.json"
    classes_json.write_text(
        json.dumps(
            {
                "dataset": spec.key,
                "display_name": spec.display_name,
                "classes": spec.classes,
                "crop_padding": crop_padding,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Siapkan ketiga dataset Gomulu Zorluk ke format YOLO11 dan CNN ResNet50."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="all",
        help="Target dataset: all | angulation | class | level (bisa dipisah koma, mis. angulation,class)",
    )
    parser.add_argument(
        "--format",
        type=str,
        choices=["all", "yolo", "resnet50"],
        default="all",
        help="Format output yang dibuat (default: all)",
    )
    parser.add_argument(
        "--link-mode",
        type=str,
        choices=["auto", "hardlink", "symlink", "copy"],
        default="auto",
        help="Cara menaruh gambar untuk YOLO11 (default: auto -> hardlink lalu fallback copy)",
    )
    parser.add_argument(
        "--crop-padding",
        type=float,
        default=0.20,
        help="Margin konteks (rasio ukuran box) saat cropping ROI untuk ResNet50 (default: 0.20)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Hapus dan bangun ulang folder data hasil konversi sebelumnya",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Batasi jumlah gambar per split (berguna untuk uji cepat / smoke test)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    keys = resolve_dataset_keys(args.dataset)
    report = []

    for key in keys:
        spec = DATASETS[key]
        if not spec.raw_dir.exists():
            raise FileNotFoundError(f"Folder dataset mentah tidak ditemukan: {spec.raw_dir}")

        print(f"\n{'=' * 70}")
        print(f"Dataset: {spec.display_name} ({spec.key})")
        print(f"Sumber : {spec.raw_dir}")
        print(f"Kelas  : {spec.classes}")
        print(f"{'=' * 70}")

        if args.format in ("all", "yolo"):
            print(f"[YOLO11] Mengonversi ke {spec.yolo_dir} ...")
            yolo_info = prepare_yolo_dataset(
                spec=spec,
                link_mode=args.link_mode,
                overwrite=args.overwrite,
                max_images_per_split=args.max_images,
            )
            report.append(yolo_info)
            for split, stats in yolo_info["splits"].items():
                print(
                    f"  - {split:5s}: {stats['images']:4d} imgs "
                    f"(bg={stats['background_images']:3d}), {stats['boxes']:4d} boxes | {stats['class_counts']}"
                )
            print(f"  - data.yaml: {yolo_info['data_yaml']}")

        if args.format in ("all", "resnet50"):
            print(
                f"[ResNet50] Memotong ROI (padding={args.crop_padding:.2f}) ke {spec.resnet_dir} ..."
            )
            resnet_info = prepare_resnet_dataset(
                spec=spec,
                crop_padding=args.crop_padding,
                overwrite=args.overwrite,
                max_images_per_split=args.max_images,
            )
            report.append(resnet_info)
            for split, stats in resnet_info["splits"].items():
                print(
                    f"  - {split:5s}: {stats['source_images']:4d} imgs -> "
                    f"{stats['crops']:4d} ROI crops | {stats['class_counts']}"
                )

    summary_path = TRAINING_ROOT / "data" / "prepare_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSelesai! Ringkasan persiapan data disimpan di: {summary_path}")


if __name__ == "__main__":
    main()
