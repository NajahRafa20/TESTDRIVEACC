# -*- coding: utf-8 -*-
"""
Script: train_yolo11.py
Deskripsi: Melatih model YOLO11m untuk deteksi dan klasifikasi tingkat kesulitan
           odontektomi (Indeks Pederson 3-kelas) pada citra panoramik.
           Mengadopsi protokol augmentasi radiologis (Balel & Sağtaş, 2025).
"""

import os
import glob
import shutil
import argparse


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLO11 on Panoramic Pederson Dataset")
    parser.add_argument("--data", type=str, default="yolo_dataset/data.yaml",
                        help="Path ke file data.yaml")
    parser.add_argument("--model", type=str, default="yolo11m.pt",
                        help="Pre-trained model YOLO (default: yolo11m.pt)")
    parser.add_argument("--epochs", type=int, default=150,
                        help="Jumlah epoch pelatihan (default: 150)")
    parser.add_argument("--patience", type=int, default=25,
                        help="Early stopping patience (default: 25)")
    parser.add_argument("--imgsz", type=int, default=1024,
                        help="Resolusi gambar (default: 1024)")
    parser.add_argument("--batch", type=int, default=-1,
                        help="Batch size (-1 untuk auto batch)")
    parser.add_argument("--device", type=str, default="0",
                        help="Device komputasi: '0', 'cpu', dll.")
    parser.add_argument("--project", type=str, default="pederson_yolo11",
                        help="Nama folder project output")
    parser.add_argument("--name", type=str, default="yolo11_panoramic_run",
                        help="Nama eksperimen run")
    parser.add_argument("--save_best_to", type=str, default="Model/YOLO/yolo11m_best_pederson.pt",
                        help="Path tujuan penyimpanan bobot terbaik")
    parser.add_argument("--eval_only", action="store_true", default=False,
                        help="Hanya jalankan evaluasi menggunakan model terbaik yang sudah ada di Model/YOLO/")
    parser.add_argument("--output_plots_dir", type=str, default="outputs/yolo11",
                        help="Folder output plotting sampel prediksi")
    return parser.parse_args()


def main():
    args = parse_args()

    try:
        import cv2
        import matplotlib.pyplot as plt
        from ultralytics import YOLO
    except ImportError as e:
        print(f"[!] Error dependensi belum lengkap: {e}")
        print("    Silakan jalankan 'pip install -r requirements.txt'")
        return
    os.makedirs(args.output_plots_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.save_best_to), exist_ok=True)

    yaml_abs_path = os.path.abspath(args.data)
    if not os.path.exists(yaml_abs_path):
        raise FileNotFoundError(f"File data config '{yaml_abs_path}' tidak ditemukan. "
                                f"Jalankan 'python prepare_data.py' terlebih dahulu.")

    print("=" * 60)
    print("MEMULAI PELATIHAN YOLO11 PADA DATASET PANORAMIK")
    print("=" * 60)
    print(f"Dataset YAML : {yaml_abs_path}")
    print(f"Base Model   : {args.model}")
    print(f"Epochs       : {args.epochs}")
    print(f"Image Size   : {args.imgsz}")
    print(f"Device       : {args.device}")

    if args.eval_only:
        print(f"\n[+] Mode Evaluasi: Menggunakan model terbaik dari '{args.save_best_to}'...")
        if not os.path.exists(args.save_best_to):
            raise FileNotFoundError(f"Model YOLO tidak ditemukan di '{args.save_best_to}'.")
        model_to_eval = args.save_best_to
    else:
        # 1. Muat base pre-trained model
        model = YOLO(args.model)

        # 2. Mulai Training
        train_results = model.train(
            data=yaml_abs_path,
            epochs=args.epochs,
            patience=args.patience,
            imgsz=args.imgsz,
            batch=args.batch,
            cache=True,
            amp=True,
            workers=4,
            # Hyperparameter Augmentasi Radiologis Jurnal (Balel & Sağtaş, 2025)
            degrees=10.0,
            fliplr=0.5,
            flipud=0.0,      # WAJIB 0 agar rahang atas dan bawah tidak terbalik
            scale=0.15,
            translate=0.05,
            hsv_h=0.0,       # 0 untuk citra radiografi grayscale
            hsv_s=0.0,
            hsv_v=0.2,       # Variasi kecerahan eksposur
            close_mosaic=15,
            cls=1.2,         # Penalti loss klasifikasi untuk data imbalanced
            device=args.device,
            project=args.project,
            name=args.name
        )

        print("\n[✓] Proses pelatihan selesai!")

        # 3. Temukan path weights terbaik
        best_weights_path = getattr(model.trainer, 'best', None)
        if not best_weights_path or not os.path.exists(best_weights_path):
            candidate_path = os.path.join(args.project, args.name, 'weights', 'best.pt')
            if os.path.exists(candidate_path):
                best_weights_path = candidate_path

        print(f"\n[+] Bobot terbaik ditemukan di: {best_weights_path}")

        # Salin bobot terbaik ke direktori target Model/YOLO
        if best_weights_path and os.path.exists(best_weights_path):
            shutil.copy(best_weights_path, args.save_best_to)
            print(f"[✓] Berhasil menyimpan model terbaik ke: {args.save_best_to}")
            model_to_eval = args.save_best_to
        else:
            print("[!] File bobot terbaik tidak ditemukan, menggunakan model saat ini.")
            model_to_eval = model

    # 4. Evaluasi pada Test Set
    print("\n" + "=" * 60)
    print("EVALUASI MODEL TERBAIK PADA TEST SET")
    print("=" * 60)

    model_eval = YOLO(model_to_eval)
    eval_results = model_eval.val(split='test', data=yaml_abs_path)

    print("\n=== HASIL METRIK TEST SET (YOLO11) ===")
    results_dict = getattr(eval_results, 'results_dict', {})
    map50 = results_dict.get('metrics/mAP50(B)', 0.0)
    map50_95 = results_dict.get('metrics/mAP50-95(B)', 0.0)
    precision = results_dict.get('metrics/precision(B)', 0.0)
    recall = results_dict.get('metrics/recall(B)', 0.0)

    print(f"  - Precision : {precision:.4f}")
    print(f"  - Recall    : {recall:.4f}")
    print(f"  - mAP50     : {map50:.4f}")
    print(f"  - mAP50-95  : {map50_95:.4f}")

    # 5. Visualisasi Sampel Prediksi Test
    print("\n[+] Membuat plotting sampel deteksi pada data test...")
    test_img_dir = os.path.join(os.path.dirname(yaml_abs_path), 'images', 'test')
    test_images = glob.glob(os.path.join(test_img_dir, '*.jpg')) + glob.glob(os.path.join(test_img_dir, '*.png'))

    if test_images:
        selected_imgs = test_images[:min(6, len(test_images))]
        n_imgs = len(selected_imgs)
        cols = 2
        rows = (n_imgs + 1) // 2

        plt.figure(figsize=(15, 5 * rows))
        for i, img_path in enumerate(selected_imgs):
            pred_res = model_eval(img_path, conf=0.25, verbose=False)[0]
            annotated_bgr = pred_res.plot()
            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

            plt.subplot(rows, cols, i + 1)
            plt.imshow(annotated_rgb)
            plt.title(f"Deteksi YOLO11 - Sampel {i+1} ({os.path.basename(img_path)})", fontsize=11)
            plt.axis('off')

        plot_path = os.path.join(args.output_plots_dir, 'sample_detections.png')
        plt.tight_layout()
        plt.savefig(plot_path, dpi=300)
        plt.close()
        print(f"[✓] Visualisasi deteksi disimpan di: {plot_path}")
    else:
        print("[!] Tidak ada gambar test yang ditemukan untuk visualisasi.")

    print("\nTraining dan Evaluasi YOLO11 Selesai!")


if __name__ == "__main__":
    main()
