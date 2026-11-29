# -*- coding: utf-8 -*-
"""
Script: train_resnet50_panoramic.py
Deskripsi: Melatih model transfer learning ResNet-50 pada citra panoramik utuh
           (resolusi 256x512) untuk mengklasifikasikan tingkat kesulitan
           odontektomi menurut Indeks Pederson (3 kelas).
           Dilengkapi augmentasi radiologis, evaluasi Confusion Matrix, dan Grad-CAM.
"""

import os
import argparse

try:
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns
    import cv2
    import tensorflow as tf
    from tensorflow.keras import layers, models
    from tensorflow.keras.applications import ResNet50
    from tensorflow.keras.utils import image_dataset_from_directory
    from sklearn.metrics import classification_report, confusion_matrix
except ImportError:
    pass


def parse_args():
    parser = argparse.ArgumentParser(description="Train ResNet-50 Panoramic Classifier")
    parser.add_argument("--data_dir", type=str, default="pederson_dataset",
                        help="Path ke direktori dataset panoramik")
    parser.add_argument("--epochs", type=int, default=20,
                        help="Jumlah epoch pelatihan")
    parser.add_argument("--batch_size", type=int, default=16,
                        help="Ukuran batch")
    parser.add_argument("--lr", type=float, default=5e-5,
                        help="Learning rate untuk optimizer Adam")
    parser.add_argument("--save_path", type=str, default="Model/CNN/resnet50_pederson_classifier.keras",
                        help="Path penyimpanan model terlatih (.keras)")
    parser.add_argument("--eval_only", action="store_true", default=False,
                        help="Hanya jalankan evaluasi & Grad-CAM menggunakan model yang sudah ada (tanpa training ulang)")
    parser.add_argument("--output_plots_dir", type=str, default="outputs/resnet50_panoramic",
                        help="Folder penyimpanan visualisasi (Confusion Matrix & Grad-CAM)")
    return parser.parse_args()


def load_datasets(base_dir, img_size=(256, 512), batch_size=16):
    train_dir = os.path.join(base_dir, 'train')
    val_dir = os.path.join(base_dir, 'valid')
    test_dir = os.path.join(base_dir, 'test')

    for d in [train_dir, val_dir, test_dir]:
        if not os.path.exists(d):
            raise FileNotFoundError(f"Direktori '{d}' tidak ditemukan. Jalankan 'python prepare_data.py' terlebih dahulu.")

    print(f"[+] Memuat dataset dari: {base_dir}")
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


def build_panoramic_resnet50(input_shape=(256, 512, 3), num_classes=3, lr=5e-5):
    # Bangun base model ResNet-50
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=input_shape)
    base_model.trainable = True

    # Hanya buka 25 layer terakhir untuk fine-tuning adaptif
    fine_tune_at = len(base_model.layers) - 25
    for layer in base_model.layers[:fine_tune_at]:
        layer.trainable = False

    # Input pipeline
    inputs = tf.keras.Input(shape=input_shape)

    # Augmentasi radiologis yang aman (tanpa rotasi ekstrem/flip vertikal)
    x = layers.RandomTranslation(height_factor=0.05, width_factor=0.05)(inputs)
    x = layers.RandomZoom(height_factor=(-0.05, 0.05))(x)
    x = layers.RandomBrightness(factor=0.1)(x)
    x = layers.RandomContrast(factor=0.1)(x)

    # Preprocessing bawaan ResNet50
    x = tf.keras.applications.resnet50.preprocess_input(x)

    # Forward feature extraction
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inputs, outputs, name="ResNet50_Pederson_Panoramic")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=['accuracy']
    )

    return model


def make_gradcam_heatmap(img_array, model, last_conv_layer_name='conv5_block3_out', pred_index=None):
    """Mengekstrak heatmap aktivasi Grad-CAM."""
    resnet_submodel = model.get_layer('resnet50')
    preprocessed_input = tf.keras.applications.resnet50.preprocess_input(img_array)

    grad_model = tf.keras.models.Model(
        inputs=[resnet_submodel.input],
        outputs=[resnet_submodel.get_layer(last_conv_layer_name).output, resnet_submodel.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(preprocessed_input)
        if pred_index is None:
            main_preds = model(img_array, training=False)
            pred_index = tf.argmax(main_preds[0])

        loss = predictions[:, pred_index]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
    return heatmap.numpy()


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
    print("TRAINING RESNET-50 CITRA PANORAMIK UTUH (PEDERSON CLASSIFIER)")
    print("=" * 60)

    # 1. Muat Dataset
    img_size = (256, 512)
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
        model = build_panoramic_resnet50(input_shape=(256, 512, 3), num_classes=len(class_names), lr=args.lr)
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
    print("EVALUASI TEST SET (RESNET-50 PANORAMIK)")
    print("=" * 60)

    y_true = []
    y_pred = []

    for images, labels in test_dataset:
        preds = model.predict(images, verbose=0)
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(preds, axis=1))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    print("\n=== CLASSIFICATION REPORT ===")
    print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=class_names, yticklabels=class_names, cmap='Blues')
    plt.title('Confusion Matrix - ResNet50 Panoramic')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()

    cm_path = os.path.join(args.output_plots_dir, 'confusion_matrix.png')
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"[✓] Confusion Matrix disimpan di: {cm_path}")

    # 6. Simpan Model Akhir (jika belum tersimpan oleh checkpoint)
    model.save(args.save_path)
    print(f"[✓] Model berhasil disimpan di: {args.save_path}")
    if os.path.exists(args.save_path):
        size_mb = os.path.getsize(args.save_path) / (1024 * 1024)
        print(f"    Ukuran file model: {size_mb:.2f} MB")

    # 7. Visualisasi Grad-CAM Heatmap
    print("\n[+] Menghasilkan visualisasi Grad-CAM...")
    try:
        for images, labels in test_dataset.take(1):
            sample_img = images[0].numpy()
            sample_label = np.argmax(labels[0].numpy())
            img_array = tf.expand_dims(sample_img, axis=0)

            preds = model.predict(img_array, verbose=0)
            pred_class = np.argmax(preds[0])

            heatmap = make_gradcam_heatmap(img_array, model, 'conv5_block3_out', pred_index=pred_class)

            heatmap_resized = cv2.resize(heatmap, (512, 256))
            heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
            heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

            superimposed_img = heatmap_color * 0.4 + sample_img * 0.6
            superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)

            plt.figure(figsize=(12, 5))
            plt.subplot(1, 2, 1)
            plt.imshow(sample_img.astype(np.uint8))
            plt.title(f"Citra Asli (Label: {class_names[sample_label]})")
            plt.axis('off')

            plt.subplot(1, 2, 2)
            plt.imshow(superimposed_img)
            plt.title(f"Grad-CAM Heatmap (Prediksi: {class_names[pred_class]})")
            plt.axis('off')

            gradcam_path = os.path.join(args.output_plots_dir, 'gradcam_sample.png')
            plt.tight_layout()
            plt.savefig(gradcam_path, dpi=300)
            plt.close()
            print(f"[✓] Grad-CAM disimpan di: {gradcam_path}")
            break
    except Exception as e:
        print(f"[!] Gagal membuat Grad-CAM heatmap: {e}")

    print("\nTraining ResNet-50 Panoramic Selesai!")


if __name__ == "__main__":
    main()
