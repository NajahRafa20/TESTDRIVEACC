# 🦷 Penilaian Tingkat Kesulitan Odontektomi Gigi Molar Ketiga Menggunakan Deep Learning & GUI Showcase

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![Keras 3](https://img.shields.io/badge/Keras-3.x-D00000.svg)](https://keras.io/)
[![YOLO11](https://img.shields.io/badge/Ultralytics-YOLO11-00FFFF.svg)](https://docs.ultralytics.com/)
[![GUI](https://img.shields.io/badge/GUI-Tkinter%2Fttk-orange.svg)](https://docs.python.org/3/library/tkinter.html)

Repositori ini menyediakan pipeline terstruktur berbasis Deep Learning serta **Aplikasi Desktop GUI (Dashboard Evaluator & Pameran Dosen)** untuk klasifikasi dan deteksi tingkat kesulitan ekstraksi gigi impaksi (odontektomi molar ketiga) berdasarkan **Indeks Pederson** (3 kelas klinis: *Slightly Difficult*, *Moderately Difficult*, dan *Very Difficult*).

---

## 🌟 Sorotan Utama (Key Highlights)

1. **🖥️ Dashboard Desktop GUI Interaktif (`app.py` / `gui_showcase.py`)**:
   - Dibuat khusus untuk presentasi dan pengujian langsung di hadapan dosen penguji/pembimbing.
   - **Tab 1: Bulk Test Set Analysis (Scrollable)**: Menampilkan tabel komprehensif data uji (Nama File, Ground Truth, Skor Pederson, Prediksi Model, Status Match/Mismatch, Confidence %). Mengklik baris tabel langsung menampilkan citra asli bersanding dengan visualisasi AI (*Bounding Box YOLO* atau *Grad-CAM Heatmap ResNet-50*), disertai Confusion Matrix dinamis dan Bar Chart Akurasi.
   - **Tab 2: Uji Citra Individual**: Uji coba citra panoramik tunggal di luar dataset dengan visualisasi aktivasi jaringan dan rekomendasi bedah mulut.
   - **Tab 3: Profil Model & Teori Pederson**: Ringkasan arsitektur model dan pedoman penilaian klinis Pederson Index.
2. **📦 Model Pre-trained Siap Pakai (Google Drive)**:
   - File model hasil pelatihan di Google Colab telah diunggah ke Google Drive sehingga teman-teman satu tim tidak perlu melatih ulang model dan tidak terbebani spesifikasi GPU lokal.
3. **⚙️ Arsitektur Modular & Clean Code**:
   - Skrip terpisah: download dataset, persiapan & pemotongan fokus gigi, dan pelatihan masing-masing model (ResNet-50 Panoramic, ResNet-50 Cropped, YOLO11m).
   - Seluruh skrip training mendukung opsi `--eval_only` untuk evaluasi langsung.
4. **🛡️ Repositori Bersih & Ringan**:
   - Dataset gambar dan file bobot model besar dikecualikan dari Git melalui `.gitignore` sehingga proses *clone* dan *pull* repositori sangat cepat dan bebas limit kuota.

---

## 📁 Struktur Direktori

```text
penilaian-kesulitan-odontektomi/
│
├── app.py                         # Shortcut peluncur GUI Showcase
├── gui_showcase.py                # Dashboard GUI Lengkap (1 File standalone)
│
├── download_data.py               # 1. Download 3 dataset dari Roboflow (Angulation, Level, Class)
├── prepare_data.py                # 2. Alignment anotasi, skor Pederson, oversampling & 3 varian dataset
├── train_resnet50_panoramic.py    # 3. Training & Evaluasi ResNet-50 citra panoramik utuh (256x512)
├── train_resnet50_cropped.py      # 4. Training & Evaluasi ResNet-50 fokus cropped gigi impaksi (224x224)
├── train_yolo11.py                # 5. Training & Evaluasi YOLO11m deteksi & klasifikasi panoramik
│
├── requirements.txt               # Daftar dependensi Python
├── .gitignore                     # Aturan pengecualian file cache, dataset & model besar
│
└── Model/                         # Folder penyimpanan bobot model
    ├── CNN/                       # Tempat meletakkan model ResNet-50 (.keras)
    │   ├── .gitkeep
    │   ├── resnet50_pederson_classifier.keras          <-- Download dari GDrive
    │   └── resnet50_cropped_pederson_classifier.keras  <-- Download dari GDrive
    └── YOLO/                      # Tempat meletakkan model YOLO (.pt)
        ├── .gitkeep
        └── yolo11m_best_pederson.pt                    <-- Download dari GDrive
```

---

## 🚀 Panduan Memulai Cepat (Quick Start)

### 1. Kloning Repositori
```bash
git clone https://github.com/yogadev1990/TESTDRIVEACC.git
cd TESTDRIVEACC
```

### 2. Instalasi Dependensi Python
Disarankan menggunakan *virtual environment* Python 3.10 - 3.13:
```bash
pip install -r requirements.txt
```

### 3. Unduh Model Pre-trained (PENTING untuk Evaluasi & GUI)
Karena model Deep Learning berukuran besar (>100 MB), file bobot model tidak disimpan langsung di Git, melainkan dapat diunduh melalui tautan Google Drive resmi berikut:

🔗 **[Download Model Odontektomi (Google Drive)](https://drive.google.com/drive/folders/17GWW156XP-kz_RgG7hEFIe50zq9lMSoH?usp=sharing)**

Setelah diunduh, tempatkan masing-masing file ke dalam folder berikut (buat foldernya jika belum ada):

| Nama File Model | Direktori Tujuan | Keterangan |
| :--- | :--- | :--- |
| `resnet50_pederson_classifier.keras` | `Model/CNN/` | Model ResNet-50 Citra Panoramik Utuh |
| `resnet50_cropped_pederson_classifier.keras` | `Model/CNN/` | Model ResNet-50 Potongan Fokus Gigi |
| `yolo11m_best_pederson.pt` | `Model/YOLO/` | Model YOLO11m Deteksi & Klasifikasi |

> **Catatan Struktur Folder:**  
> Pastikan struktur folder menjadi:  
> `Model/CNN/resnet50_pederson_classifier.keras`  
> `Model/CNN/resnet50_cropped_pederson_classifier.keras`  
> `Model/YOLO/yolo11m_best_pederson.pt`  

---

### 4. Menjalankan Dashboard GUI (Pameran / Presentasi Dosen)
Cukup jalankan satu perintah berikut:
```bash
python app.py
```
*(atau `python gui_showcase.py`)*

---

## ⚡ Evaluasi Model via Terminal (Tanpa Melatih Ulang)

Setelah file model ditempatkan pada folder `Model/CNN/` dan `Model/YOLO/`, evaluasi performa dapat langsung dijalankan via terminal:

- **Evaluasi ResNet-50 Cropped:**
  ```bash
  python train_resnet50_cropped.py --eval_only
  ```

- **Evaluasi ResNet-50 Panoramic (Disertai visualisasi Grad-CAM):**
  ```bash
  python train_resnet50_panoramic.py --eval_only
  ```

- **Evaluasi YOLO11m:**
  ```bash
  python train_yolo11.py --eval_only
  ```

---

## 🔄 Melatih Model dari Awal (Opsional / Reproduksi Penuh)

Jika ingin mengunduh dataset dan melatih ulang model secara mandiri:

### Tahap 1: Unduh Dataset dari Roboflow
```bash
python download_data.py --api_key YOUR_ROBOFLOW_API_KEY
```

### Tahap 2: Persiapan Data & Kalkulasi Indeks Pederson
Skrip ini akan memadukan anotasi 3 parameter (Angulasi Winter, Level Kedalaman Pell & Gregory, Hubungan Ramus Pell & Gregory), menghitung total skor Pederson, melakukan pemotongan (*crop*) gigi impaksi, dan menerapkan penyeimbangan kelas (*moderate oversampling*):
```bash
python prepare_data.py
```
Hasil pemrosesan akan menghasilkan:
- `pederson_dataset/` (Panoramik utuh terklasifikasi 3 kelas)
- `pederson_cropped_dataset/` (Potongan fokus gigi impaksi 3 kelas)
- `yolo_dataset/` (Format deteksi objek YOLO beserta `data.yaml`)

### Tahap 3: Pelatihan Model
```bash
# Pelatihan ResNet-50 Citra Panoramik Utuh
python train_resnet50_panoramic.py --epochs 30 --batch_size 16

# Pelatihan ResNet-50 Potongan Gigi Cropped
python train_resnet50_cropped.py --epochs 30 --batch_size 32

# Pelatihan YOLO11m
python train_yolo11.py --epochs 50 --imgsz 1024 --batch 8
```

---

## 🩺 Teori Indeks Kesulitan Pederson

Indeks Pederson dihitung dari penjumlahan nilai radiografis panoramik:

| Parameter | Klasifikasi Klinis | Nilai Skor |
| :--- | :--- | :---: |
| **Angulasi Molar Ketiga (Winter)** | Mesioangular | 1 |
| | Horisontal | 2 |
| | Vertikal | 3 |
| | Distoangular | 4 |
| **Kedalaman Oklusal (Pell & Gregory)** | Level A (Sejajar bidang oklusal molar kedua) | 1 |
| | Level B (Antara bidang oklusal & garis servikal) | 2 |
| | Level C (Di bawah garis servikal molar kedua) | 3 |
| **Hubungan Ramus / Ruang (Pell & Gregory)** | Kelas I (Ruang anterior cukup) | 1 |
| | Kelas II (Ruang anterior berkurang / tertutup sebagian) | 2 |
| | Kelas III (Tertutup penuh dalam ramus mandibula) | 3 |

**Kategori Tingkat Kesulitan:**
- **3 – 4**: *Slightly Difficult* (Tindakan rutin / bedah minor)
- **5 – 7**: *Moderately Difficult* (Memerlukan ostektomi / pemotongan tulang & odontotomi)
- **8 – 10**: *Very Difficult* (Kasus kompleks, risiko cedera N. Alveolaris Inferior tinggi, dianjurkan dokter gigi spesialis bedah mulut)

---

## 👥 Kontribusi & Lisensi

Proyek ini dikembangkan untuk keperluan akademik dan penelitian klinis kedokteran gigi. Model dan dataset ditujukan untuk edukasi serta bantuan penunjang keputusan (*decision support*), bukan sebagai pengganti diagnosis profesional dokter gigi spesialis bedah mulut.
