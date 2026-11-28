"""Dataset PyTorch dan augmentasi radiografi panoramik (OPG) untuk CNN ResNet50."""

from pathlib import Path
from typing import List, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms(img_size: int = 224, is_train: bool = True) -> transforms.Compose:
    """
    Transformasi citra ROI gigi molar ketiga impaksi:
    - Horizontal flip valid secara anatomis (cermin sisi kiri <-> kanan rahang).
    - Vertical flip TIDAK dipakai karena membalik atas-bawah merusak definisi Level A/B/C & Angulation.
    """
    if is_train:
        return transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomAffine(
                    degrees=12,
                    translate=(0.08, 0.08),
                    scale=(0.90, 1.10),
                ),
                transforms.ColorJitter(brightness=0.20, contrast=0.20),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class ROICropDataset(Dataset):
    """Dataset klasifikasi gambar ROI berbasis folder kelas dengan urutan label deterministik."""

    def __init__(
        self,
        split_dir: Path,
        classes: List[str],
        transform: transforms.Compose = None,
    ) -> None:
        self.split_dir = Path(split_dir)
        self.classes = list(classes)
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.classes)}
        self.transform = transform

        self.samples: List[Tuple[Path, int]] = []
        for cls_name in self.classes:
            cls_dir = self.split_dir / cls_name
            if not cls_dir.exists():
                continue
            cls_idx = self.class_to_idx[cls_name]
            for img_path in sorted(cls_dir.iterdir()):
                if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTS:
                    self.samples.append((img_path, cls_idx))

        if not self.samples:
            raise RuntimeError(
                f"Tidak ada gambar ditemukan di {self.split_dir}. "
                "Pastikan training/prepare_datasets.py sudah dijalankan."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        img_path, label = self.samples[index]
        with Image.open(img_path) as im:
            img = im.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label

    def get_class_counts(self) -> List[int]:
        counts = [0] * len(self.classes)
        for _, label in self.samples:
            counts[label] += 1
        return counts

    def compute_class_weights(self) -> torch.Tensor:
        """Menghitung bobot inverse-frequency untuk menangani class imbalance."""
        counts = self.get_class_counts()
        total = sum(counts)
        num_classes = len(counts)
        weights = [
            (total / (num_classes * c)) if c > 0 else 0.0
            for c in counts
        ]
        return torch.tensor(weights, dtype=torch.float32)
