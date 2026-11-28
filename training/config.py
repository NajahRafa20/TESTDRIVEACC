"""Konfigurasi terpusat untuk training CNN ResNet50 dan YOLO11 pada 3 dataset Gomulu Zorluk."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


WORKSPACE_DIR: Path = Path(__file__).resolve().parent.parent
TRAINING_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = TRAINING_DIR / "data"
YOLO_DATA_DIR: Path = DATA_DIR / "yolo"
RESNET_DATA_DIR: Path = DATA_DIR / "resnet50"
OUTPUT_DIR: Path = TRAINING_DIR / "outputs"
YOLO_OUTPUT_DIR: Path = OUTPUT_DIR / "yolo11"
RESNET_OUTPUT_DIR: Path = OUTPUT_DIR / "resnet50"
SUMMARY_OUTPUT_DIR: Path = OUTPUT_DIR / "summary"

# Pemetaan nama folder split Roboflow -> standar training
RAW_TO_STD_SPLITS: Dict[str, str] = {
    "train": "train",
    "valid": "val",
    "test": "test",
}


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    display_name: str
    raw_folder_name: str
    classes: List[str]

    @property
    def raw_dir(self) -> Path:
        return WORKSPACE_DIR / self.raw_folder_name

    @property
    def yolo_dir(self) -> Path:
        return YOLO_DATA_DIR / self.key

    @property
    def yolo_yaml(self) -> Path:
        return self.yolo_dir / "data.yaml"

    @property
    def resnet_dir(self) -> Path:
        return RESNET_DATA_DIR / self.key

    @property
    def yolo_output_dir(self) -> Path:
        return YOLO_OUTPUT_DIR / self.key

    @property
    def resnet_output_dir(self) -> Path:
        return RESNET_OUTPUT_DIR / self.key


DATASETS: Dict[str, DatasetSpec] = {
    "angulation": DatasetSpec(
        key="angulation",
        display_name="Gomulu Zorluk - Angulation (Winter)",
        raw_folder_name="GOMULU ZORLUK ANGULATION.v4i.tensorflow",
        classes=["distoangular", "horizontal", "mesioangular", "vertical"],
    ),
    "class": DatasetSpec(
        key="class",
        display_name="Gomulu Zorluk - Class (Pell & Gregory Ramus)",
        raw_folder_name="GOMULU ZORLUK CLASS.v3i.tensorflow",
        classes=["CLASS 1", "CLASS 2", "CLASS 3"],
    ),
    "level": DatasetSpec(
        key="level",
        display_name="Gomulu Zorluk - Level (Pell & Gregory Depth)",
        raw_folder_name="GOMULU ZORLUK LEVEL.v3i.tensorflow",
        classes=["LEVEL A", "LEVEL B", "LEVEL C"],
    ),
}

DATASET_ORDER: List[str] = ["angulation", "class", "level"]


def resolve_dataset_keys(dataset_arg: str) -> List[str]:
    """Resolve argumen CLI seperti 'all', 'angulation', atau 'angulation,class'."""
    cleaned = dataset_arg.strip().lower()
    if cleaned == "all":
        return list(DATASET_ORDER)

    keys = [part.strip().lower() for part in cleaned.split(",") if part.strip()]
    invalid = [k for k in keys if k not in DATASETS]
    if invalid:
        valid_str = ", ".join(DATASET_ORDER)
        raise ValueError(
            f"Dataset tidak dikenali: {invalid}. Pilihan yang tersedia: all, {valid_str}"
        )
    return keys
