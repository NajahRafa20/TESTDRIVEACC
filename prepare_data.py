# -*- coding: utf-8 -*-
"""
Script: prepare_data.py
Deskripsi: Memproses dan menyiapkan data odontektomi untuk training:
           1. Menggabungkan anotasi dari ketiga aspek (Angulation, Level, Class).
           2. Menghitung skor Indeks Pederson dan menentukan kelas tingkat kesulitan.
           3. Menyiapkan dataset citra panoramik utuh (pederson_dataset) + Oversampling 40%.
           4. Menyiapkan dataset potongan fokus gigi impaksi (pederson_cropped_dataset) + Oversampling 40%.
           5. Menyiapkan dataset format YOLO (yolo_dataset) untuk deteksi objek dan data.yaml.
"""

import os
import re
import glob
import shutil
import argparse

try:
    import yaml
    import cv2
    import pandas as pd
    import numpy as np
    from tqdm import tqdm
except ImportError:
    pass

# Folder dataset default hasil download Roboflow
DEFAULT_DATASET_DIRS = {
    'angulation': 'GÖMÜLÜ-ZORLUK-ANGULATION-4',
    'level': 'GÖMÜLÜ-ZORLUK-LEVEL-3',
    'class': 'GÖMÜLÜ-ZORLUK-CLASS-3'
}

SPLITS = ['train', 'valid', 'test']
CLASSES = ['Slightly Difficult', 'Moderately Difficult', 'Very Difficult']

ANGULATION_SCORES = {
    'mesioangular': 1,
    'horizontal': 2,
    'vertical': 3,
    'distoangular': 4
}

LEVEL_SCORES = {
    'LEVEL A': 1,
    'LEVEL B': 2,
    'LEVEL C': 3
}

CLASS_SCORES = {
    'CLASS 1': 1,
    'CLASS 2': 2,
    'CLASS 3': 3
}

YOLO_DIFFICULTY_MAP = {
    'Slightly Difficult': 0,
    'Moderately Difficult': 1,
    'Very Difficult': 2
}


def find_dataset_dir(preferred_name):
    """Mencari direktori dataset jika nama folder sedikit berbeda."""
    if os.path.exists(preferred_name):
        return preferred_name
    
    # Alternatif pencarian berbasis prefix / case-insensitive
    base_prefix = preferred_name.split('-')[0].lower()
    for item in os.listdir('.'):
        if os.path.isdir(item) and base_prefix in item.lower():
            return item
    return preferred_name


def clean_filename(filename):
    """Menghapus hash Roboflow seperti '.rf.xxxxxx' di nama file."""
    return re.sub(r'\.rf\.[a-zA-Z0-9]+', '', str(filename))


def load_and_prepare(dataset_dir, aspect_name):
    """Membaca anotasi CSV dari split train, valid, dan test."""
    all_dfs = []
    for split in SPLITS:
        csv_path = os.path.join(dataset_dir, split, '_annotations.csv')
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path).copy()
            df['split'] = split
            df['base_file'] = df['filename'].apply(clean_filename)
            df['original_path'] = df.apply(
                lambda row: os.path.join(dataset_dir, row['split'], row['filename']), axis=1
            )
            df = df.rename(columns={'class': aspect_name})
            all_dfs.append(df[['base_file', aspect_name, 'original_path', 'split']])
    return pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()


def calculate_pederson(row):
    """Menghitung total skor Pederson dan menetapkan kategori kesulitan."""
    ang = str(row['angulation']).lower().strip()
    lvl = str(row['level']).upper().strip()
    cls = str(row['class']).upper().strip()

    score = ANGULATION_SCORES.get(ang, 0) + LEVEL_SCORES.get(lvl, 0) + CLASS_SCORES.get(cls, 0)

    if score <= 4:
        difficulty = 'Slightly Difficult'
    elif score <= 7:
        difficulty = 'Moderately Difficult'
    else:
        difficulty = 'Very Difficult'

    return pd.Series([score, difficulty], index=['pederson_score', 'difficulty'])


def apply_oversampling(train_dir, target_ratio=0.40, majority_class='Moderately Difficult'):
    """Melakukan oversampling moderat pada split data training."""
    # Bersihkan file oversampling lama
    for c in CLASSES:
        class_path = os.path.join(train_dir, c)
        if os.path.exists(class_path):
            for over_file in glob.glob(os.path.join(class_path, '*_over_*')):
                os.remove(over_file)

    # Hitung jumlah file asli
    counts = {}
    for c in CLASSES:
        class_path = os.path.join(train_dir, c)
        files = glob.glob(os.path.join(class_path, '*')) if os.path.exists(class_path) else []
        counts[c] = len(files)
        print(f"    - Sampel asli kelas '{c}': {len(files)}")

    if majority_class not in counts or counts[majority_class] == 0:
        print("    [!] Kelas mayoritas tidak memiliki sampel.")
        return

    majority_count = counts[majority_class]
    target_count = int(majority_count * target_ratio)
    print(f"    - Target sampel kelas minoritas ({int(target_ratio*100)}% dari {majority_class}): {target_count}")

    for c in CLASSES:
        if c == majority_class:
            continue
        class_path = os.path.join(train_dir, c)
        files = glob.glob(os.path.join(class_path, '*'))
        num_to_add = target_count - len(files)

        if num_to_add > 0 and len(files) > 0:
            print(f"    - Menambahkan {num_to_add} sampel replikasi ke kelas '{c}'...")
            for i in range(num_to_add):
                src_file = files[i % len(files)]
                filename = os.path.basename(src_file)
                name_part, ext_part = os.path.splitext(filename)
                dest_file = os.path.join(class_path, f"{name_part}_over_{i}{ext_part}")
                shutil.copy(src_file, dest_file)

    print("    Distribusi akhir setelah oversampling:")
    for c in CLASSES:
        class_path = os.path.join(train_dir, c)
        count = len(glob.glob(os.path.join(class_path, '*'))) if os.path.exists(class_path) else 0
        print(f"      * {c}: {count} gambar")


def prepare_panoramic_dataset(unique_images_df, output_dir='pederson_dataset'):
    """Mempersiapkan folder pederson_dataset untuk klasifikasi citra utuh."""
    print("\n" + "=" * 60)
    print("1. MEMPERSIAPKAN DATASET PANORAMIK (pederson_dataset)")
    print("=" * 60)

    for s in SPLITS:
        for c in CLASSES:
            os.makedirs(os.path.join(output_dir, s, c), exist_ok=True)

    copied = 0
    missing = 0
    for idx, row in tqdm(unique_images_df.iterrows(), total=len(unique_images_df), desc="Menyalin citra panoramik"):
        split_target = row['split_ang']
        class_target = row['difficulty']
        src_path = row['path_angulation']

        if os.path.exists(src_path):
            dest_path = os.path.join(output_dir, split_target, class_target, row['base_file'])
            shutil.copy(src_path, dest_path)
            copied += 1
        else:
            missing += 1

    print(f"[✓] Berhasil menyalin: {copied} gambar (Tidak ditemukan: {missing})")
    print("\nMelakukan oversampling pada data training panoramik...")
    apply_oversampling(os.path.join(output_dir, 'train'), target_ratio=0.40)


def cv2_imread_safe(file_path):
    """Membaca citra secara aman di Windows meski path mengandung karakter non-ASCII (seperti GÖMÜLÜ)."""
    try:
        data = np.fromfile(file_path, dtype=np.uint8)
        if len(data) == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def cv2_imwrite_safe(file_path, img):
    """Menyimpan citra secara aman di Windows meski path mengandung karakter non-ASCII."""
    try:
        ext = os.path.splitext(file_path)[1]
        if not ext:
            ext = '.jpg'
        success, encoded = cv2.imencode(ext, img)
        if success:
            encoded.tofile(file_path)
            return True
        return False
    except Exception:
        return False


def prepare_cropped_dataset(unique_images_df, angulation_dir, output_dir='pederson_cropped_dataset'):
    """Mempersiapkan folder pederson_cropped_dataset untuk klasifikasi citra terpotong."""
    print("\n" + "=" * 60)
    print("2. MEMPERSIAPKAN DATASET CROPPED GIGI IMPAKSI (pederson_cropped_dataset)")
    print("=" * 60)

    for s in SPLITS:
        for c in CLASSES:
            os.makedirs(os.path.join(output_dir, s, c), exist_ok=True)

    # Pre-load dan index anotasi per split agar cepat dan efisien
    print("Memuat dan mengindeks file anotasi bounding box...")
    ann_by_split = {}
    for s in SPLITS:
        csv_path = os.path.join(angulation_dir, s, '_annotations.csv')
        if os.path.exists(csv_path):
            df_ann = pd.read_csv(csv_path)
            df_ann['clean_base'] = df_ann['filename'].apply(clean_filename)
            ann_by_split[s] = df_ann.groupby('clean_base')
        else:
            ann_by_split[s] = None

    success_count = 0
    missing_count = 0

    for idx, row in tqdm(unique_images_df.iterrows(), total=len(unique_images_df), desc="Memotong gigi impaksi"):
        src_path = row['path_angulation']
        if not os.path.exists(src_path):
            missing_count += 1
            continue

        split_target = row['split_ang']
        class_target = row['difficulty']
        base_file = row['base_file']

        split_groups = ann_by_split.get(split_target)
        if split_groups is None or base_file not in split_groups.groups:
            missing_count += 1
            continue

        img = cv2_imread_safe(src_path)
        if img is None:
            missing_count += 1
            continue

        h_img, w_img, _ = img.shape
        matches = split_groups.get_group(base_file)
        if not matches.empty:
            first_match = matches.iloc[0]
            xmin = max(0, int(first_match['xmin']))
            ymin = max(0, int(first_match['ymin']))
            xmax = min(w_img, int(first_match['xmax']))
            ymax = min(h_img, int(first_match['ymax']))

            if xmax > xmin and ymax > ymin:
                cropped_img = img[ymin:ymax, xmin:xmax]
                dest_path = os.path.join(output_dir, split_target, class_target, base_file)
                if cv2_imwrite_safe(dest_path, cropped_img):
                    success_count += 1
                else:
                    missing_count += 1
            else:
                missing_count += 1
        else:
            missing_count += 1

    print(f"[✓] Berhasil melakukan cropping: {success_count} gambar (Gagal / dilewati: {missing_count})")
    print("\nMelakukan oversampling pada data training cropped...")
    apply_oversampling(os.path.join(output_dir, 'train'), target_ratio=0.40)


def prepare_yolo_dataset(unique_images_df, angulation_dir, output_dir='yolo_dataset'):
    """Mempersiapkan folder yolo_dataset dan file data.yaml untuk pelatihan YOLO."""
    print("\n" + "=" * 60)
    print("3. MEMPERSIAPKAN DATASET YOLO (yolo_dataset)")
    print("=" * 60)

    for s in SPLITS:
        os.makedirs(os.path.join(output_dir, 'images', s), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'labels', s), exist_ok=True)

    # Pre-load dan index anotasi per split
    ann_by_split = {}
    for s in SPLITS:
        csv_path = os.path.join(angulation_dir, s, '_annotations.csv')
        if os.path.exists(csv_path):
            df_ann = pd.read_csv(csv_path)
            df_ann['clean_base'] = df_ann['filename'].apply(clean_filename)
            ann_by_split[s] = df_ann.groupby('clean_base')
        else:
            ann_by_split[s] = None

    copied_images = 0
    written_labels = 0

    for base_file, group in tqdm(unique_images_df.groupby('base_file'), desc="Menyiapkan anotasi YOLO"):
        row = group.iloc[0]
        split_src = row['split_ang']
        split_dest = 'valid' if split_src == 'valid' else split_src
        difficulty_label = row['difficulty']
        class_idx = YOLO_DIFFICULTY_MAP[difficulty_label]

        src_image_path = row['path_angulation']
        if not os.path.exists(src_image_path):
            continue

        dest_image_path = os.path.join(output_dir, 'images', split_dest, base_file)
        shutil.copy(src_image_path, dest_image_path)
        copied_images += 1

        split_groups = ann_by_split.get(split_src)
        if split_groups is not None and base_file in split_groups.groups:
            matches = split_groups.get_group(base_file)
            label_file_name = os.path.splitext(base_file)[0] + '.txt'
            label_file_path = os.path.join(output_dir, 'labels', split_dest, label_file_name)

            with open(label_file_path, 'w') as f:
                for _, match in matches.iterrows():
                    xmin = float(match['xmin'])
                    ymin = float(match['ymin'])
                    xmax = float(match['xmax'])
                    ymax = float(match['ymax'])
                    w_img = float(match['width'])
                    h_img = float(match['height'])

                    x_center = ((xmin + xmax) / 2.0) / w_img
                    y_center = ((ymin + ymax) / 2.0) / h_img
                    width = (xmax - xmin) / w_img
                    height = (ymax - ymin) / h_img

                    f.write(f"{class_idx} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
                written_labels += 1

    print(f"[✓] Berhasil menyalin {copied_images} citra dan membuat {written_labels} file label YOLO.")

    # Buat file data.yaml dengan path absolut workspace agar tidak error di local maupun Colab
    abs_yolo_path = os.path.abspath(output_dir).replace('\\', '/')
    data_yaml = {
        'path': abs_yolo_path,
        'train': 'images/train',
        'val': 'images/valid',
        'test': 'images/test',
        'names': {
            0: 'Slightly Difficult',
            1: 'Moderately Difficult',
            2: 'Very Difficult'
        }
    }

    yaml_path = os.path.join(output_dir, 'data.yaml')
    with open(yaml_path, 'w') as f:
        yaml.dump(data_yaml, f, default_flow_style=False)

    print(f"[✓] File data.yaml berhasil dibuat di: {yaml_path}")


def main():
    parser = argparse.ArgumentParser(description="Persiapan dan Praproses Data Penilaian Kesulitan Odontektomi")
    parser.add_argument("--angulation_dir", type=str, default=DEFAULT_DATASET_DIRS['angulation'],
                        help="Direktori dataset Angulation")
    parser.add_argument("--level_dir", type=str, default=DEFAULT_DATASET_DIRS['level'],
                        help="Direktori dataset Level")
    parser.add_argument("--class_dir", type=str, default=DEFAULT_DATASET_DIRS['class'],
                        help="Direktori dataset Class")
    parser.add_argument("--save_metadata", action="store_true", default=True,
                        help="Simpan ringkasan metadata ke CSV (pederson_metadata.csv)")
    args = parser.parse_args()

    if 'pd' not in globals() or 'cv2' not in globals() or 'yaml' not in globals():
        print("[!] Error: Pustaka pandas/opencv-python/pyyaml/tqdm belum terinstal.")
        print("    Silakan jalankan: pip install -r requirements.txt")
        return

    ang_dir = find_dataset_dir(args.angulation_dir)
    lvl_dir = find_dataset_dir(args.level_dir)
    cls_dir = find_dataset_dir(args.class_dir)

    print("=" * 60)
    print("MEMERIKSA DIREKTORI DATASET INPUT:")
    print("=" * 60)
    print(f"Angulation : {ang_dir} (Ada: {os.path.exists(ang_dir)})")
    print(f"Level      : {lvl_dir} (Ada: {os.path.exists(lvl_dir)})")
    print(f"Class      : {cls_dir} (Ada: {os.path.exists(cls_dir)})")

    if not (os.path.exists(ang_dir) and os.path.exists(lvl_dir) and os.path.exists(cls_dir)):
        print("\n[!] PERINGATAN: Satu atau lebih direktori dataset belum ditemukan.")
        print("    Jalankan 'python download_data.py' terlebih dahulu untuk mengunduh dataset.")
        return

    # Memuat anotasi
    df_ang = load_and_prepare(ang_dir, 'angulation')
    df_lvl = load_and_prepare(lvl_dir, 'level')
    df_cls = load_and_prepare(cls_dir, 'class')

    print(f"\nJumlah anotasi Angulation: {len(df_ang)}")
    print(f"Jumlah anotasi Level     : {len(df_lvl)}")
    print(f"Jumlah anotasi Class     : {len(df_cls)}")

    # Merge ketiga aspek
    merged_df = pd.merge(df_ang, df_lvl, on='base_file', suffixes=('_ang', '_lvl'))
    merged_df = pd.merge(merged_df, df_cls, on='base_file')
    merged_df = merged_df.rename(columns={
        'original_path': 'path_class',
        'original_path_ang': 'path_angulation',
        'original_path_lvl': 'path_level',
        'split_x': 'split_ang',
        'split_y': 'split_lvl',
        'split': 'split_class'
    })

    print(f"Jumlah data terpadu (3 label lengkap): {len(merged_df)}")

    # Hitung Pederson
    merged_df[['pederson_score', 'difficulty']] = merged_df.apply(calculate_pederson, axis=1)

    print("\n=== Distribusi Kelas Kesulitan Pederson ===")
    print(merged_df['difficulty'].value_counts())
    print("\n=== Distribusi Total Skor ===")
    print(merged_df['pederson_score'].value_counts().sort_index())

    if args.save_metadata:
        merged_df.to_csv('pederson_metadata.csv', index=False)
        print("\n[✓] Metadata tersimpan di 'pederson_metadata.csv'")

    unique_images_df = merged_df.drop_duplicates(subset=['base_file'])
    print(f"\nJumlah citra panoramik unik: {len(unique_images_df)}")

    # 1. Panoramic dataset
    prepare_panoramic_dataset(unique_images_df, output_dir='pederson_dataset')

    # 2. Cropped dataset
    prepare_cropped_dataset(unique_images_df, ang_dir, output_dir='pederson_cropped_dataset')

    # 3. YOLO dataset
    prepare_yolo_dataset(unique_images_df, ang_dir, output_dir='yolo_dataset')

    print("\n" + "=" * 60)
    print("SELURUH PROSES PERSIAPAN DATA SELESAI DENGAN SUKSES!")
    print("=" * 60)


if __name__ == "__main__":
    main()
