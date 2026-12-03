# -*- coding: utf-8 -*-
"""
Script: train_resnet50_cropped.py
Deskripsi: Melatih model transfer learning ResNet-50 pada citra fokus potongan
           gigi impaksi (resolusi 224x224) untuk mengklasifikasikan tingkat kesulitan
           odontektomi menurut Indeks Pederson (3 kelas).
           Dilengkapi augmentasi radiologis dan evaluasi Confusion Matrix.
"""

import os
import argparse

try:
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    import tensorflow as tf
    from tensorflow.keras import layers, models
    from tensorflow.keras.applications import ResNet50
    from tensorflow.keras.utils import image_dataset_from_directory
    from sklearn.metrics import classification_report, confusion_matrix
except ImportError:
    pass


def parse_args():
    parser = argparse.ArgumentParser(description="Train ResNet-50 Cropped Tooth Classifier")
    parser.add_argument("--data_dir", type=str, default="pederson_cropped_dataset",
                        help="Path ke direktori dataset cropped")
    parser.add_argument("--epochs", type=int, default=20,
                        help="Jumlah epoch pelatihan")
    parser.add_argument("--batch_size", type=int, default=16,
                        help="Ukuran batch")
    parser.add_argument("--lr", type=float, default=5e-5,
                        help="Learning rate untuk optimizer Adam")
    parser.add_argument("--save_path", type=str, default="Model/CNN/resnet50_cropped_pederson_classifier.keras",
                        help="Path penyimpanan model terlatih (.keras)")
    parser.add_argument("--eval_only", action="store_true", default=False,
                        help="Hanya jalankan evaluasi menggunakan model yang sudah ada (tanpa training ulang)")
    parser.add_argument("--output_plots_dir", type=str, default="outputs/resnet50_cropped",
                        help="Folder penyimpanan visualisasi (Confusion Matrix)")
    return parser.parse_args()


def load_datasets(base_dir, img_size=(224, 224), batch_size=16):
    train_dir = os.path.join(base_dir, 'train')
    val_dir = os.path.join(base_dir, 'valid')
    test_dir = os.path.join(base_dir, 'test')

    for d in [train_dir, val_dir, test_dir]:
        if not os.path.exists(d):
            raise FileNotFoundError(f"Direktori '{d}' tidak ditemukan. Jalankan 'python prepare_data.py' terlebih dahulu.")

    print(f"[+] Memuat dataset cropped dari: {base_dir}")
    train_dataset = image_dataset_from_directory(
        train_dir,
        shuffle=True,
        batch_size=batch_size,
        image_size=img_size,
        label_mode='categorical'
    )

    val_dataset = image_dataset_from_directory(
        val_dir,
        shuffle=False,
        batch_size=batch_size,
        image_size=img_size,
        label_mode='categorical'
    )

    test_dataset = image_dataset_from_directory(
        test_dir,
        shuffle=False,
        batch_size=batch_size,
        image_size=img_size,
        label_mode='categorical'
    )

    return train_dataset, val_dataset, test_dataset


def build_cropped_resnet50(input_shape=(224, 224, 3), num_classes=3, lr=5e-5):
    # Bangun base model ResNet-50 untuk dimensi 224x224
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=input_shape)
    base_model.trainable = True

    # Buka 25 layer terakhir untuk fine-tuning adaptif
    fine_tune_at = len(base_model.layers) - 25
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    # Input pipeline
    inputs = tf.keras.Input(shape=input_shape)

    # Augmentasi radiologis yang aman
    x = layers.RandomTranslation(height_factor=0.05, width_factor=0.05)(inputs)
    x = layers.RandomZoom(height_factor=(-0.05, 0.05))(x)
    x = layers.RandomBrightness(factor=0.1)(x)
    x = layers.RandomContrast(factor=0.1)(x)

    # Preprocessing bawaan ResNet50
    x = tf.keras.applications.resnet50.preprocess_input(x)

    # Ekstraksi fitur dan Classification head
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inputs, outputs, name="ResNet50_Pederson_Cropped")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=['accuracy']
    )

    return model


def main():
    args = parse_args()

    # Pastikan dependensi tersedia
    if 'tf' not in globals() or 'np' not in globals():
        print("[!] Error: Pustaka TensorFlow/Scikit-learn/Seaborn belum terinstal.")
        print("    Silakan jalankan: pip install -r requirements.txt")
        return
    os.makedirs(args.output_plots_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)

    print("=" * 60)
    print("TRAINING RESNET-50 CITRA CROPPED GIGI IMPAKSI (PEDERSON CLASSIFIER)")
    print("=" * 60)

    # 1. Muat Dataset
    img_size = (224, 224)
    train_dataset, val_dataset, test_dataset = load_datasets(
        args.data_dir, img_size=img_size, batch_size=args.batch_size
    )
    class_names = train_dataset.class_names
    print(f"Kelas target: {class_names}")

    if args.eval_only:
        print(f"\n[+] Mode Evaluasi: Memuat model dari '{args.save_path}'...")
        if not os.path.exists(args.save_path):
            raise FileNotFoundError(f"Model tidak ditemukan di '{args.save_path}'.")
        import keras
        model = keras.saving.load_model(args.save_path)
        print("[✓] Model berhasil dimuat untuk evaluasi!")
    else:
        # 2. Bangun Model
        model = build_cropped_resnet50(input_shape=(224, 224, 3), num_classes=len(class_names), lr=args.lr)
        model.summary()

        # 3. Callbacks
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=8,
                restore_best_weights=True
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-7,
                verbose=1
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=args.save_path,
                monitor='val_loss',
                save_best_only=True,
                verbose=1
            )
        ]

        # 4. Pelatihan Model
        print(f"\n[+] Memulai pelatihan selama {args.epochs} epoch...")
        history = model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=args.epochs,
            callbacks=callbacks
        )

    # 5. Evaluasi Kinerja pada Test Dataset
    print("\n" + "=" * 60)
    print("EVALUASI TEST SET (RESNET-50 CROPPED)")
    print("=" * 60)

    y_true = []
    y_pred = []

    for images, labels in test_dataset:
        preds = model.predict(images, verbose=0)
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(preds, axis=1))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    print("\n=== CLASSIFICATION REPORT (CROPPED TOOTH DESIGN) ===")
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names, cmap='Oranges')
    plt.title('Confusion Matrix - Cropped ResNet50')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()

    cm_path = os.path.join(args.output_plots_dir, 'confusion_matrix_cropped.png')
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"[✓] Confusion Matrix disimpan di: {cm_path}")

    # 6. Simpan Model Akhir (jika belum tersimpan oleh checkpoint)
    model.save(args.save_path)
    print(f"[✓] Model cropped berhasil disimpan di: {args.save_path}")
    if os.path.exists(args.save_path):
        size_mb = os.path.getsize(args.save_path) / (1024 * 1024)
        print(f"    Ukuran file model: {size_mb:.2f} MB")

    print("\nTraining ResNet-50 Cropped Selesai!")


if __name__ == "__main__":
    main()
