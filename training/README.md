# Pipeline Training CNN ResNet50 & YOLO11 — Dataset Gömülü Zorluk

Folder ini berisi pipeline lengkap untuk mengonversi, melatih, dan mengevaluasi model **YOLO11** (Object Detection) dan **CNN ResNet50** (ROI Classification) pada ketiga dataset radiografi panoramik (OPG) gigi molar ketiga impaksi:

| Key Dataset | Folder Sumber | Tugas Klasifikasi | Kelas | Train / Valid / Test (Box) |
| :--- | :--- | :--- | :--- | :--- |
| `angulation` | `GOMULU ZORLUK ANGULATION.v4i.tensorflow` | Winter's Classification (4 kelas) | `distoangular`, `horizontal`, `mesioangular`, `vertical` | 4.234 / 481 / 250 |
| `class` | `GOMULU ZORLUK CLASS.v3i.tensorflow` | Pell & Gregory Ramus (3 kelas) | `CLASS 1`, `CLASS 2`, `CLASS 3` | 4.307 / 497 / 255 |
| `level` | `GOMULU ZORLUK LEVEL.v3i.tensorflow` | Pell & Gregory Depth (3 kelas) | `LEVEL A`, `LEVEL B`, `LEVEL C` | 3.900 / 749 / 379 |

---

## Mengapa Format Data Berbeda untuk YOLO11 dan ResNet50?

Setiap foto panoramik (OPG) memiliki 1–2 gigi impaksi (sisi kiri dan kanan) yang **sering kali memiliki kelas berbeda dalam satu gambar yang sama** (misalnya kiri `horizontal`, kanan `vertical`).

1. **YOLO11 (`data/yolo/<dataset>/`)** — Mendeteksi lokasi setiap gigi impaksi sekaligus mengklasifikasikan kelasnya langsung pada gambar OPG penuh. Gambar tanpa anotasi tetap disimpan sebagai *background images* (file label `.txt` kosong).
2. **CNN ResNet50 (`data/resnet50/<dataset>/`)** — Setiap bounding box di-crop menjadi Region of Interest (ROI) dengan **padding konteks 20%** (`--crop-padding 0.20`) sehingga gigi molar kedua, bidang oklusal, dan ramus tetap terlihat untuk klasifikasi `Angulation`, `Class`, dan `Level`.

### Detail Penting Domain Radiografi Gigi
- **Tanpa Vertical Flip (`flipud=0.0`)**: membalik foto atas-bawah merusak anatomi *Level A/B/C* dan arah inklinasi, sehingga augmentasi hanya memakai *horizontal flip* (cermin sisi kiri ↔ kanan), rotasi ringan, dan variasi kontras/kecerahan.
- **Penanganan Class Imbalance**: kelas minoritas seperti `distoangular` dan `CLASS 3` ditangani otomatis di ResNet50 menggunakan *inverse-frequency class weights* pada `CrossEntropyLoss` dan pemilihan checkpoint terbaik berbasis **Validation Macro-F1**.

---

## Struktur Folder

```text
training/
├── config.py                # Konfigurasi path, kelas, dan spesifikasi 3 dataset
├── prepare_datasets.py      # Konversi Roboflow TF CSV -> format YOLO11 & ROI ResNet50
├── run_all.py               # Orchestrator 1 perintah (prepare -> train -> eval semua)
├── requirements.txt         # Daftar paket Python
├── yolo11/
│   ├── train_yolo11.py      # Training YOLO11 (Ultralytics)
│   └── eval_yolo11.py       # Evaluasi Test/Val set YOLO11 (mAP50, mAP50-95, P, R, F1)
├── resnet50/
│   ├── dataset.py           # PyTorch Dataset + augmentasi khusus OPG
│   ├── model.py             # ResNet50 pretrained (IMAGENET1K_V2) + freeze/unfreeze
│   ├── train_resnet50.py    # Training CNN ResNet50 (AMP, CosineLR, Early Stopping)
│   └── eval_resnet50.py     # Evaluasi Test/Val set + Confusion Matrix & ROC-AUC
├── data/                    # Dibuat otomatis oleh prepare_datasets.py
│   ├── yolo/{angulation,class,level}/
│   └── resnet50/{angulation,class,level}/
└── outputs/                 # Dibuat otomatis saat training & evaluasi
    ├── yolo11/{angulation,class,level}/
    ├── resnet50/{angulation,class,level}/
    └── summary/             # Ringkasan CSV lintas ketiga dataset
```

---

## Cara Menjalankan

Jalankan seluruh perintah dari folder root workspace (`TEST DRIVE`).

### 1. Siapkan Kedua Format Dataset (Wajib Langkah Pertama)
```powershell
python training/prepare_datasets.py --dataset all --format all
```
> **Tips hemat disk**: Secara default `--link-mode auto` membuat *hardlink* untuk gambar YOLO11 agar tidak menggandakan ribuan file JPG, dan otomatis fallback ke *copy* bila dibutuhkan.

### 2. Training & Evaluasi YOLO11 (Ketiga Dataset)
```powershell
# Training semua dataset sekaligus (angulation, class, level)
python training/yolo11/train_yolo11.py --dataset all --model yolo11n.pt --epochs 50 --batch 8 --imgsz 640

# Evaluasi pada test set
python training/yolo11/eval_yolo11.py --dataset all --run-name yolo11n
```

### 3. Training & Evaluasi CNN ResNet50 (Ketiga Dataset)
```powershell
# Training semua dataset sekaligus (angulation, class, level)
python training/resnet50/train_resnet50.py --dataset all --epochs 30 --batch-size 16 --img-size 224

# Evaluasi pada test set (menghasilkan Confusion Matrix PNG, classification report, ROC-AUC)
python training/resnet50/eval_resnet50.py --dataset all --run-name resnet50
```

### 4. Atau Jalankan Semua Sekaligus (1 Perintah)
```powershell
python training/run_all.py
```

Untuk melatih hanya satu dataset tertentu (misalnya `angulation` saja):
```powershell
python training/run_all.py --dataset angulation --yolo-epochs 50 --resnet-epochs 30
```

---

## Catatan Hardware & VRAM GPU

Perangkat lokal terdeteksi menggunakan **NVIDIA GeForce MX230 (2 GB VRAM)**. Pengaturan default sudah dibuat ringan (`yolo11n.pt`, `--batch 8`, ResNet50 `--batch-size 16`, `--workers 2`).

- Jika mengalami *CUDA Out of Memory (OOM)* di GPU 2 GB:
  - YOLO11: turunkan `--batch 4` atau `--imgsz 512`.
  - ResNet50: turunkan `--batch-size 8`.
- Jika menjalankan di **Google Colab / GPU 8–24 GB VRAM**:
  - YOLO11: gunakan `--model yolo11s.pt` atau `yolo11m.pt`, `--batch 16` atau `32`, `--epochs 100`.
  - ResNet50: gunakan `--batch-size 32` atau `64`, `--epochs 40`.
