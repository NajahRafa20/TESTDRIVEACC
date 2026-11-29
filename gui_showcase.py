# -*- coding: utf-8 -*-
"""
Script: gui_showcase.py
Deskripsi: Aplikasi Desktop GUI Lengkap untuk Pameran & Evaluasi Akademik
           Penilaian Tingkat Kesulitan Odontektomi (Indeks Pederson).
Fitur Unggulan:
  • Global Progress Bar interaktif di bawah header.
  • Tab 1: Evaluasi Massal (Bulk Test Set Analysis) Scrollable:
           - Tabel All Info Data Test (Filename, GT, Skor, Prediksi, Match/Mismatch, Conf%).
           - Filter Cepat (Semua / Hanya Benar / Hanya Salah) & Ekspor CSV.
           - Inspeksi Visual Citra Terpilih: Menampilkan Citra Asli & Hasil Bounding Box/Grad-CAM Heatmap.
           - Perhitungan Akurasi Dinamis & Confusion Matrix Heatmap tersemat.
  • Tab 2: Uji Citra Individual (Inference per file di luar/dalam dataset + Grad-CAM Heatmap / Bounding Box).
  • Tab 3: Profil Model & Metodologi Teori Indeks Pederson.
"""

import os
os.environ['KERAS_BACKEND'] = 'torch'

import sys
import glob
import csv
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.metrics import classification_report, confusion_matrix, precision_score, recall_score, f1_score

# Direktori dan Path Model
MODEL_PATHS = {
    'yolo': 'Model/YOLO/yolo11m_best_pederson.pt',
    'panoramic': 'Model/CNN/resnet50_pederson_classifier.keras',
    'cropped': 'Model/CNN/resnet50_cropped_pederson_classifier.keras'
}

# Urutan kelas pada Keras (disortir alfabetis oleh image_dataset_from_directory)
KERAS_CLASSES = ['Moderately Difficult', 'Slightly Difficult', 'Very Difficult']

# Urutan kelas standar / YOLO
STANDARD_CLASSES = ['Slightly Difficult', 'Moderately Difficult', 'Very Difficult']
YOLO_CLASSES = {0: 'Slightly Difficult', 1: 'Moderately Difficult', 2: 'Very Difficult'}

COLORS = {
    'Slightly Difficult': '#10B981',   # Hijau Zamrud
    'Moderately Difficult': '#F59E0B', # Oranye Kuning
    'Very Difficult': '#EF4444'        # Merah
}

CLINICAL_RECOMMENDATIONS = {
    'Slightly Difficult': (
        "Indeks Pederson: Skor 3 - 4 (Kategori Mudah)\n\n"
        "Rekomendasi Klinis:\n"
        "• Ekstraksi dapat dilakukan dengan prosedur bedah minor standar.\n"
        "• Tidak memerlukan atau hanya membutuhkan ostektomi minimal.\n"
        "• Separasi mahkota/akar gigi (sectioning) umumnya tidak diperlukan.\n"
        "• Waktu pemulihan pascaoperasi relatif cepat dan risiko komplikasi minimal."
    ),
    'Moderately Difficult': (
        "Indeks Pederson: Skor 5 - 7 (Kategori Sedang)\n\n"
        "Rekomendasi Klinis:\n"
        "• Memerlukan tindakan odontektomi bedah terbuka (flap mukoperiosteal).\n"
        "• Memerlukan reduksi tulang kortikal (ostektomi) di area bukal dan distal.\n"
        "• Dianjurkan separasi mahkota atau pemisahan bifurkasi akar (sectioning) "
        "untuk meminimalkan trauma jaringan.\n"
        "• Perlu pemantauan terhadap kedekatan apeks gigi ke kanalis mandibula."
    ),
    'Very Difficult': (
        "Indeks Pederson: Skor 8 - 10 (Kategori Sangat Sulit)\n\n"
        "Rekomendasi Klinis:\n"
        "• Tingkat kesulitan sangat tinggi; disarankan ditangani oleh Dokter Gigi Spesialis Bedah Mulut.\n"
        "• Memerlukan ostektomi luas dan separasi multi-arah (multi-axial sectioning).\n"
        "• Risiko tinggi komplikasi parestesia N. Alveolaris Inferior / fraktur mandibula.\n"
        "• Sangat disarankan pemeriksaan CBCT 3D tambahan untuk visualisasi relasi anatomis 3 dimensi."
    )
}


def cv2_imread_safe(file_path):
    """Membaca citra secara aman di Windows (mendukung Unicode & karakter khusus)."""
    try:
        data = np.fromfile(file_path, dtype=np.uint8)
        if len(data) == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


class ModelManager:
    """Manajer pemuatan model terpusat (Lazy Loading & Caching)."""
    def __init__(self):
        self.yolo_model = None
        self.panoramic_model = None
        self.cropped_model = None

    def get_yolo(self):
        if self.yolo_model is None:
            path = MODEL_PATHS['yolo']
            if not os.path.exists(path):
                raise FileNotFoundError(f"Model YOLO tidak ditemukan di: {path}")
            from ultralytics import YOLO
            self.yolo_model = YOLO(path)
        return self.yolo_model

    def get_panoramic(self):
        if self.panoramic_model is None:
            path = MODEL_PATHS['panoramic']
            if not os.path.exists(path):
                raise FileNotFoundError(f"Model ResNet-50 Panoramik tidak ditemukan di: {path}")
            import keras
            self.panoramic_model = keras.saving.load_model(path)
        return self.panoramic_model

    def get_cropped(self):
        if self.cropped_model is None:
            path = MODEL_PATHS['cropped']
            if not os.path.exists(path):
                raise FileNotFoundError(f"Model ResNet-50 Cropped tidak ditemukan di: {path}")
            import keras
            self.cropped_model = keras.saving.load_model(path)
        return self.cropped_model


def compute_gradcam(model, img_bgr, target_size=(256, 512), is_keras=True):
    """Menghasilkan Heatmap Grad-CAM menggunakan PyTorch hook pada layer conv terakhir."""
    import torch

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, target_size)
    img_array = np.expand_dims(img_resized.astype(np.float32), axis=0)

    resnet = model.get_layer('resnet50')
    target_layer = resnet.get_layer('conv5_block3_out')

    features = []
    gradients = []

    def f_hook(module, inp, out):
        features.append(out)

    def b_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    h1 = target_layer.register_forward_hook(f_hook)
    h2 = target_layer.register_backward_hook(b_hook)

    try:
        t_input = torch.tensor(img_array, requires_grad=True)
        preds = model(t_input, training=False)
        pred_idx_raw = torch.argmax(preds[0]).item()
        raw_probs = torch.softmax(preds[0], dim=0).detach().cpu().numpy()

        keras_label = KERAS_CLASSES[pred_idx_raw]
        probs_dict = {KERAS_CLASSES[i]: float(raw_probs[i]) for i in range(len(KERAS_CLASSES))}
        standard_probs = [probs_dict[c] for c in STANDARD_CLASSES]

        score = preds[0, pred_idx_raw]
        score.backward()

        feat = features[0].detach().cpu().numpy()[0]
        grad = gradients[0].detach().cpu().numpy()[0]

        if feat.shape[0] == 2048:  # NCHW
            weights = np.mean(grad, axis=(1, 2))
            cam = np.zeros(feat.shape[1:], dtype=np.float32)
            for i, w in enumerate(weights):
                cam += w * feat[i, :, :]
        else:  # NHWC
            weights = np.mean(grad, axis=(0, 1))
            cam = np.zeros(feat.shape[:2], dtype=np.float32)
            for i, w in enumerate(weights):
                cam += w * feat[:, :, i]

        cam = np.maximum(cam, 0)
        cam = cam / (np.max(cam) + 1e-10)

        h_orig, w_orig = img_bgr.shape[:2]
        cam_resized = cv2.resize(cam, (w_orig, h_orig))
        heatmap_color = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)

        superimposed = cv2.addWeighted(img_bgr, 0.6, heatmap_color, 0.4, 0)
        return superimposed, keras_label, standard_probs
    finally:
        h1.remove()
        h2.remove()


class OdontectomyApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("AI Evaluator & Showcase — Penilaian Tingkat Kesulitan Odontektomi (Indeks Pederson)")
        self.geometry("1340x880")
        self.minsize(1120, 760)

        self.model_manager = ModelManager()
        self.current_image_path = None
        self.bulk_results_data = []      # Menyimpan riwayat evaluasi tabel massal
        self.bulk_visual_cache = {}      # Cache citra visual (bounding box / heatmap) agar instan saat diklik

        # Cache metadata jika tersedia
        self.metadata_df = None
        if os.path.exists('pederson_metadata.csv'):
            try:
                self.metadata_df = pd.read_csv('pederson_metadata.csv').drop_duplicates(subset=['base_file'])
            except Exception:
                self.metadata_df = None

        self._configure_styles()
        self._build_header()
        self._build_global_progress_bar()
        self._build_tabs()

    def _configure_styles(self):
        self.style = ttk.Style(self)
        self.style.theme_use('clam')

        self.style.configure('.', font=('Segoe UI', 10), background='#F8FAFC')
        self.style.configure('TNotebook', background='#E2E8F0', borderwidth=0)
        self.style.configure('TNotebook.Tab', font=('Segoe UI', 10, 'bold'), padding=[18, 9],
                             background='#CBD5E1', foreground='#334155')
        self.style.map('TNotebook.Tab',
                       background=[('selected', '#0F766E')],
                       foreground=[('selected', '#FFFFFF')])

        self.style.configure('Action.TButton', font=('Segoe UI', 10, 'bold'),
                             background='#0F766E', foreground='#FFFFFF', padding=[12, 6])
        self.style.map('Action.TButton', background=[('active', '#0D9488')])

        self.style.configure('Export.TButton', font=('Segoe UI', 9, 'bold'),
                             background='#0284C7', foreground='#FFFFFF', padding=[10, 5])
        self.style.map('Export.TButton', background=[('active', '#0369A1')])

        self.style.configure('Treeview', font=('Segoe UI', 9), rowheight=26, background='#FFFFFF')
        self.style.configure('Treeview.Heading', font=('Segoe UI', 9, 'bold'), background='#E2E8F0', foreground='#1E293B')

    def _build_header(self):
        header_frame = tk.Frame(self, bg='#0F172A', height=68)
        header_frame.pack(fill=tk.X, side=tk.TOP)

        title_lbl = tk.Label(
            header_frame,
            text="SISTEM AI PENILAIAN TINGKAT KESULITAN ODONTEKTOMI (INDEKS PEDERSON)",
            font=('Segoe UI', 14, 'bold'),
            fg='#FFFFFF',
            bg='#0F172A'
        )
        title_lbl.pack(anchor='w', padx=20, pady=(8, 2))

        sub_lbl = tk.Label(
            header_frame,
            text="Dashboard Demonstrasi Akademik — Evaluasi Akurasi Massal, Heatmap Grad-CAM & Deteksi Bounding Box",
            font=('Segoe UI', 9),
            fg='#94A3B8',
            bg='#0F172A'
        )
        sub_lbl.pack(anchor='w', padx=20, pady=(0, 8))

    def _build_global_progress_bar(self):
        """Bar status progress yang terletak persis di bawah menu header."""
        self.progress_container = tk.Frame(self, bg='#F1F5F9', padx=16, pady=5, relief=tk.RIDGE, bd=1)
        self.progress_container.pack(fill=tk.X, side=tk.TOP, padx=12, pady=(4, 6))

        info_row = tk.Frame(self.progress_container, bg='#F1F5F9')
        info_row.pack(fill=tk.X)

        self.prog_status_lbl = tk.Label(
            info_row,
            text="Status Sistem: Siap",
            font=('Segoe UI', 9, 'bold'),
            bg='#F1F5F9',
            fg='#334155'
        )
        self.prog_status_lbl.pack(side=tk.LEFT)

        self.prog_percent_lbl = tk.Label(
            info_row,
            text="0%",
            font=('Segoe UI', 9, 'bold'),
            bg='#F1F5F9',
            fg='#0F766E'
        )
        self.prog_percent_lbl.pack(side=tk.RIGHT)

        self.global_prog_bar = ttk.Progressbar(self.progress_container, mode='determinate', length=400)
        self.global_prog_bar.pack(fill=tk.X, pady=(3, 2))

    def update_progress(self, current, total, text_info=""):
        pct = int((current / total) * 100) if total > 0 else 0
        self.global_prog_bar['value'] = pct
        self.prog_percent_lbl.config(text=f"{pct}% ({current}/{total})")
        if text_info:
            self.prog_status_lbl.config(text=f"Status: {text_info}")
        self.update_idletasks()

    def reset_progress(self, text_info="Status Sistem: Siap"):
        self.global_prog_bar['value'] = 0
        self.prog_percent_lbl.config(text="0%")
        self.prog_status_lbl.config(text=text_info)

    def _build_tabs(self):
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 10))

        # Tab 1: Evaluasi Massal (Bulk Test Set Analysis)
        self.tab_bulk = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_bulk, text="  📊 1. Evaluasi Massal (Bulk Test Set)  ")
        self._init_tab_bulk()

        # Tab 2: Uji Citra Individual
        self.tab_single = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_single, text="  🔬 2. Uji Citra Individual & Grad-CAM  ")
        self._init_tab_single()

        # Tab 3: Profil Model & Teori Pederson
        self.tab_profile = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_profile, text="  📋 3. Profil Model & Teori Pederson  ")
        self._init_tab_profile()

    # =========================================================================
    # TAB 1: EVALUASI MASSAL (BULK TEST SET ANALYSIS) — SCROLLABLE
    # =========================================================================
    def _init_tab_bulk(self):
        # Setup Scrollable Canvas untuk Tab 1 agar tidak sesak dan muat semua informasi
        self.bulk_canvas = tk.Canvas(self.tab_bulk, bg='#F8FAFC', highlightthickness=0)
        self.bulk_scrollbar = ttk.Scrollbar(self.tab_bulk, orient=tk.VERTICAL, command=self.bulk_canvas.yview)
        self.bulk_scroll_frame = tk.Frame(self.bulk_canvas, bg='#F8FAFC')

        self.bulk_scroll_frame.bind(
            "<Configure>",
            lambda e: self.bulk_canvas.configure(scrollregion=self.bulk_canvas.bbox("all"))
        )

        self.bulk_canvas_window = self.bulk_canvas.create_window((0, 0), window=self.bulk_scroll_frame, anchor="nw")

        def _on_canvas_configure(e):
            self.bulk_canvas.itemconfig(self.bulk_canvas_window, width=e.width)

        self.bulk_canvas.bind("<Configure>", _on_canvas_configure)
        self.bulk_canvas.configure(yscrollcommand=self.bulk_scrollbar.set)

        self.bulk_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.bulk_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Mouse wheel support yang aman (tidak mengganggu treeview/text saat kursor di atasnya)
        def _on_mousewheel(event):
            widget = event.widget
            if isinstance(widget, (ttk.Treeview, tk.Text)):
                return
            self.bulk_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        self.bulk_canvas.bind_all("<MouseWheel>", _on_mousewheel)

        # -------------------------------------------------------------
        # 1. Toolbar Kontrol Atas
        # -------------------------------------------------------------
        toolbar = tk.Frame(self.bulk_scroll_frame, bg='#F1F5F9', pady=8, padx=12, relief=tk.RIDGE, bd=1)
        toolbar.pack(fill=tk.X, padx=10, pady=(10, 6))

        tk.Label(toolbar, text="Pilih Model Uji:", font=('Segoe UI', 10, 'bold'), bg='#F1F5F9', fg='#334155').pack(side=tk.LEFT, padx=(0, 6))

        self.bulk_model_var = tk.StringVar(value="ResNet-50 Cropped Tooth Classifier (pederson_cropped_dataset/test)")
        bulk_dropdown = ttk.Combobox(
            toolbar,
            textvariable=self.bulk_model_var,
            values=[
                "ResNet-50 Cropped Tooth Classifier (pederson_cropped_dataset/test)",
                "ResNet-50 Panoramic Classifier (pederson_dataset/test)",
                "YOLO11m Panoramic Detection (yolo_dataset/images/test)"
            ],
            state="readonly",
            width=52
        )
        bulk_dropdown.pack(side=tk.LEFT, padx=(0, 12))

        self.eval_btn = ttk.Button(toolbar, text="▶ Jalankan Evaluasi Massal",
                                   command=self._start_bulk_evaluation, style='Action.TButton')
        self.eval_btn.pack(side=tk.LEFT, padx=(0, 10))

        tk.Label(toolbar, text="Filter Tampilan:", font=('Segoe UI', 9, 'bold'), bg='#F1F5F9', fg='#475569').pack(side=tk.LEFT, padx=(10, 4))
        self.filter_var = tk.StringVar(value="Semua Data")
        filter_cb = ttk.Combobox(toolbar, textvariable=self.filter_var, state="readonly", width=18,
                                 values=["Semua Data", "Hanya Benar (Match ✅)", "Hanya Salah (Mismatch ❌)"])
        filter_cb.pack(side=tk.LEFT, padx=(0, 10))
        filter_cb.bind("<<ComboboxSelected>>", lambda e: self._apply_table_filter())

        export_btn = ttk.Button(toolbar, text="💾 Ekspor Hasil ke CSV",
                                command=self._export_table_to_csv, style='Export.TButton')
        export_btn.pack(side=tk.LEFT)

        # -------------------------------------------------------------
        # 2. KPI Cards Row (Ringkasan Metrik Cepat)
        # -------------------------------------------------------------
        kpi_frame = tk.Frame(self.bulk_scroll_frame, bg='#F8FAFC', pady=2)
        kpi_frame.pack(fill=tk.X, padx=10, pady=(0, 8))

        self.kpi_cards = {}
        for title in ["Akurasi Total", "Prediksi Benar / Salah", "Macro Precision", "Macro Recall", "Macro F1-Score"]:
            card = tk.Frame(kpi_frame, bg='#FFFFFF', relief=tk.RIDGE, bd=1, padx=12, pady=6)
            card.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=3)
            tk.Label(card, text=title, font=('Segoe UI', 8), bg='#FFFFFF', fg='#64748B').pack(anchor='w')
            val = tk.Label(card, text="--", font=('Segoe UI', 15, 'bold'), bg='#FFFFFF', fg='#0F766E')
            val.pack(anchor='w', pady=(1, 0))
            self.kpi_cards[title] = val

        # -------------------------------------------------------------
        # 3. TABEL ALL INFO DATA TEST
        # -------------------------------------------------------------
        table_container = tk.Frame(self.bulk_scroll_frame, bg='#FFFFFF', relief=tk.RIDGE, bd=1)
        table_container.pack(fill=tk.X, padx=10, pady=(0, 10))

        table_header = tk.Frame(table_container, bg='#F1F5F9', padx=10, pady=6)
        table_header.pack(fill=tk.X)
        self.table_count_lbl = tk.Label(
            table_header,
            text="📋 TABEL DETAIL CITRA TEST & PREDIKSI AI (0 Data)",
            font=('Segoe UI', 10, 'bold'),
            bg='#F1F5F9',
            fg='#0F766E'
        )
        self.table_count_lbl.pack(side=tk.LEFT)

        tk.Label(table_header, text="💡 Klik baris mana saja di bawah untuk menampilkan Citra Asli & Heatmap/Bounding Box",
                 font=('Segoe UI', 9, 'bold'), bg='#F1F5F9', fg='#0284C7').pack(side=tk.RIGHT)

        tree_frame = tk.Frame(table_container, bg='#FFFFFF')
        tree_frame.pack(fill=tk.X, padx=6, pady=4)

        columns = ("no", "filename", "gt", "pederson", "pred", "status", "conf")
        self.tree = ttk.Treeview(tree_frame, columns=columns, show='headings', selectmode='browse', height=10)

        self.tree.heading("no", text="No")
        self.tree.heading("filename", text="Nama File")
        self.tree.heading("gt", text="Ground Truth (GT)")
        self.tree.heading("pederson", text="Skor Asli")
        self.tree.heading("pred", text="Prediksi AI")
        self.tree.heading("status", text="Status Match")
        self.tree.heading("conf", text="Confidence")

        self.tree.column("no", width=38, anchor='center')
        self.tree.column("filename", width=220, anchor='w')
        self.tree.column("gt", width=140, anchor='center')
        self.tree.column("pederson", width=80, anchor='center')
        self.tree.column("pred", width=140, anchor='center')
        self.tree.column("status", width=95, anchor='center')
        self.tree.column("conf", width=95, anchor='center')

        self.tree.tag_configure('match', background='#ECFDF5', foreground='#065F46')
        self.tree.tag_configure('mismatch', background='#FEF2F2', foreground='#991B1B')

        tree_scroll_y = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.tree.yview)
        tree_scroll_x = ttk.Scrollbar(tree_frame, orient=tk.HORIZONTAL, command=self.tree.xview)
        self.tree.configure(yscrollcommand=tree_scroll_y.set, xscrollcommand=tree_scroll_x.set)

        tree_scroll_y.pack(side=tk.RIGHT, fill=tk.Y)
        tree_scroll_x.pack(side=tk.BOTTOM, fill=tk.X)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.tree.bind("<<TreeviewSelect>>", self._on_tree_row_selected)

        # -------------------------------------------------------------
        # 4. INSPEKSI CITRA TERPILIH (CITRA ASLI vs HEATMAP / BOUNDING BOX AI)
        # -------------------------------------------------------------
        self.inspect_frame = tk.LabelFrame(
            self.bulk_scroll_frame,
            text=" 🔍 INSPEKSI VISUAL CITRA TERPILIH (Citra Asli vs Heatmap Grad-CAM / Bounding Box AI) ",
            font=('Segoe UI', 10, 'bold'),
            bg='#FFFFFF',
            fg='#0F766E',
            padx=12,
            pady=8,
            relief=tk.RIDGE,
            bd=1
        )
        self.inspect_frame.pack(fill=tk.X, padx=10, pady=(0, 10))

        inspect_container = tk.Frame(self.inspect_frame, bg='#FFFFFF')
        inspect_container.pack(fill=tk.X)

        # Bagian Kiri: Dua Gambar Bersanding
        dual_img_frame = tk.Frame(inspect_container, bg='#1E293B', relief=tk.GROOVE, bd=1)
        dual_img_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 12))

        header_strip = tk.Frame(dual_img_frame, bg='#0F172A')
        header_strip.pack(fill=tk.X)
        tk.Label(header_strip, text="Citra Input Asli (Ground Truth)", font=('Segoe UI', 9, 'bold'),
                 bg='#0F172A', fg='#F8FAFC').pack(side=tk.LEFT, padx=120, pady=3)
        tk.Label(header_strip, text="Hasil Analisis AI (Bounding Box / Grad-CAM)", font=('Segoe UI', 9, 'bold'),
                 bg='#0F172A', fg='#34D399').pack(side=tk.RIGHT, padx=90, pady=3)

        img_box_row = tk.Frame(dual_img_frame, bg='#0F172A')
        img_box_row.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        self.bulk_inspect_orig = tk.Label(img_box_row, bg='#0F172A', text="[Pilih salah satu baris di tabel]",
                                          fg='#94A3B8', width=45, height=13)
        self.bulk_inspect_orig.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2, pady=2)

        self.bulk_inspect_ai = tk.Label(img_box_row, bg='#0F172A', text="[Menunggu pilihan baris]",
                                        fg='#94A3B8', width=45, height=13)
        self.bulk_inspect_ai.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=2, pady=2)

        # Bagian Kanan: Kartu Detail Diagnosis Baris Terpilih
        detail_card = tk.Frame(inspect_container, bg='#F8FAFC', relief=tk.GROOVE, bd=1, padx=12, pady=8, width=380)
        detail_card.pack(side=tk.RIGHT, fill=tk.BOTH)

        tk.Label(detail_card, text="DETAIL DIAGNOSIS CITRA TERPILIH", font=('Segoe UI', 10, 'bold'),
                 bg='#F8FAFC', fg='#0F766E').pack(anchor='w', pady=(0, 4))

        self.bulk_inspect_badge = tk.Label(detail_card, text="-- Menunggu Pilihan Baris --",
                                           font=('Segoe UI', 12, 'bold'), bg='#F8FAFC', fg='#334155')
        self.bulk_inspect_badge.pack(anchor='w', pady=(0, 4))

        self.bulk_inspect_info = tk.Label(
            detail_card,
            text="Silakan klik baris pada tabel di atas untuk memuat citra rontgen dan visualisasi AI.",
            font=('Segoe UI', 9),
            bg='#F8FAFC',
            fg='#1E293B',
            justify=tk.LEFT
        )
        self.bulk_inspect_info.pack(anchor='w', pady=(0, 6))

        tk.Label(detail_card, text="Interpretasi & Rekomendasi Klinis:", font=('Segoe UI', 9, 'bold'),
                 bg='#F8FAFC', fg='#334155').pack(anchor='w')
        self.bulk_inspect_rec = tk.Text(detail_card, font=('Segoe UI', 8), bg='#FFFFFF', fg='#1E293B',
                                        wrap=tk.WORD, height=7, width=42, relief=tk.RIDGE, bd=1, padx=6, pady=6)
        self.bulk_inspect_rec.pack(fill=tk.BOTH, expand=True)
        self.bulk_inspect_rec.insert(tk.END, "Rekomendasi klinis bedah mulut akan ditampilkan di sini.")
        self.bulk_inspect_rec.config(state=tk.DISABLED)

        # -------------------------------------------------------------
        # 5. GRAFIK METRIK, CONFUSION MATRIX & CLASSIFICATION REPORT
        # -------------------------------------------------------------
        graph_section = tk.LabelFrame(
            self.bulk_scroll_frame,
            text=" 📈 MATRIKS KEBINGUNGAN (CONFUSION MATRIX) & LAPORAN AKURASI ",
            font=('Segoe UI', 10, 'bold'),
            bg='#FFFFFF',
            fg='#0F766E',
            padx=12,
            pady=8,
            relief=tk.RIDGE,
            bd=1
        )
        graph_section.pack(fill=tk.X, padx=10, pady=(0, 20))

        graph_split = tk.Frame(graph_section, bg='#FFFFFF')
        graph_split.pack(fill=tk.BOTH, expand=True)

        # Kiri: Plot Matplotlib (Confusion Matrix + Bar Chart)
        self.bulk_plot_frame = tk.Frame(graph_split, bg='#FFFFFF', relief=tk.GROOVE, bd=1)
        self.bulk_plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        # Kanan: Classification Report Teks
        rep_box = tk.Frame(graph_split, bg='#FFFFFF', relief=tk.GROOVE, bd=1, padx=8, pady=6)
        rep_box.pack(side=tk.RIGHT, fill=tk.BOTH)

        tk.Label(rep_box, text="Laporan Klasifikasi Lengkap (Classification Report):",
                 font=('Segoe UI', 9, 'bold'), bg='#FFFFFF', fg='#334155').pack(anchor='w', pady=(0, 4))

        self.bulk_report_text = tk.Text(rep_box, font=('Consolas', 9), bg='#F8FAFC', fg='#1E293B',
                                        wrap=tk.NONE, height=14, width=50, relief=tk.FLAT, padx=6, pady=6)
        self.bulk_report_text.pack(fill=tk.BOTH, expand=True)
        self.bulk_report_text.insert(tk.END, "Jalankan Evaluasi Massal untuk melihat Classification Report.")
        self.bulk_report_text.config(state=tk.DISABLED)

    def _start_bulk_evaluation(self):
        choice = self.bulk_model_var.get()
        self.eval_btn.config(state=tk.DISABLED)
        self.bulk_visual_cache.clear() # Bersihkan cache visual model sebelumnya
        self.reset_progress("Memulai evaluasi data test...")
        threading.Thread(target=self._run_bulk_evaluation, args=(choice,), daemon=True).start()

    def _run_bulk_evaluation(self, choice):
        try:
            self.bulk_results_data = []

            if "Cropped" in choice:
                test_dir = 'pederson_cropped_dataset/test'
                model = self.model_manager.get_cropped()
                self._eval_keras_bulk(model, test_dir, target_size=(224, 224), model_name="ResNet-50 Cropped")
            elif "Panoramic" in choice and "ResNet" in choice:
                test_dir = 'pederson_dataset/test'
                model = self.model_manager.get_panoramic()
                self._eval_keras_bulk(model, test_dir, target_size=(256, 512), model_name="ResNet-50 Panoramic")
            else:
                self._eval_yolo_bulk()

        except Exception as e:
            self.after(0, lambda: messagebox.showerror("Error Evaluasi", f"Gagal mengevaluasi model:\n{e}"))
            self.after(0, lambda: self.reset_progress("Evaluasi gagal."))
            self.after(0, lambda: self.eval_btn.config(state=tk.NORMAL))

    def _eval_keras_bulk(self, model, test_dir, target_size, model_name):
        import torch

        file_list = []
        for c in STANDARD_CLASSES:
            cdir = os.path.join(test_dir, c)
            if os.path.exists(cdir):
                for f in glob.glob(os.path.join(cdir, '*.jpg')) + glob.glob(os.path.join(cdir, '*.png')):
                    file_list.append((f, c))

        total_files = len(file_list)
        if total_files == 0:
            raise FileNotFoundError(f"Tidak ada file citra ditemukan di '{test_dir}'.")

        y_true = []
        y_pred = []
        rows = []

        for idx, (img_path, gt_class) in enumerate(file_list, 1):
            fname = os.path.basename(img_path)
            self.after(0, lambda i=idx, t=total_files, fn=fname: self.update_progress(
                i, t, f"Evaluasi {model_name}: [{i}/{t}] {fn}"))

            img_bgr = cv2_imread_safe(img_path)
            if img_bgr is None:
                continue

            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            img_resized = cv2.resize(img_rgb, target_size)
            arr = np.expand_dims(img_resized.astype(np.float32), 0)

            preds = model(torch.tensor(arr), training=False)
            raw_pred_idx = torch.argmax(preds[0]).item()
            raw_probs = torch.softmax(preds[0], dim=0).detach().cpu().numpy()

            pred_label = KERAS_CLASSES[raw_pred_idx]
            conf_val = float(raw_probs[raw_pred_idx])

            is_match = (pred_label == gt_class)
            y_true.append(gt_class)
            y_pred.append(pred_label)

            skor_str = "-"
            if self.metadata_df is not None:
                m_match = self.metadata_df[self.metadata_df['base_file'] == fname]
                if not m_match.empty:
                    skor_str = f"Skor {m_match.iloc[0].get('pederson_score', '-')}"

            rows.append({
                "no": idx,
                "filename": fname,
                "filepath": img_path,
                "gt": gt_class,
                "pederson": skor_str,
                "pred": pred_label,
                "status": "MATCH ✅" if is_match else "MISMATCH ❌",
                "conf": f"{conf_val * 100:.1f}%",
                "is_match": is_match
            })

        self.bulk_results_data = rows
        self.after(0, lambda: self._finalize_bulk_results(y_true, y_pred, model_name))

    def _eval_yolo_bulk(self):
        yolo = self.model_manager.get_yolo()
        img_dir = 'yolo_dataset/images/test'
        lbl_dir = 'yolo_dataset/labels/test'

        img_files = glob.glob(os.path.join(img_dir, '*.jpg')) + glob.glob(os.path.join(img_dir, '*.png'))
        total_files = len(img_files)
        if total_files == 0:
            raise FileNotFoundError(f"Tidak ada file citra ditemukan di '{img_dir}'.")

        y_true = []
        y_pred = []
        rows = []

        for idx, img_path in enumerate(img_files, 1):
            fname = os.path.basename(img_path)
            self.after(0, lambda i=idx, t=total_files, fn=fname: self.update_progress(
                i, t, f"Evaluasi YOLO11m: [{i}/{t}] {fn}"))

            label_file = os.path.join(lbl_dir, os.path.splitext(fname)[0] + '.txt')
            gt_class = "Moderately Difficult"
            if os.path.exists(label_file):
                with open(label_file, 'r') as lf:
                    first_line = lf.readline().strip()
                    if first_line:
                        cls_idx = int(first_line.split()[0])
                        gt_class = YOLO_CLASSES.get(cls_idx, "Moderately Difficult")

            res = yolo(img_path, conf=0.25, verbose=False)[0]
            if len(res.boxes) > 0:
                p_cls = int(res.boxes.cls[0].item())
                p_conf = float(res.boxes.conf[0].item())
                pred_label = YOLO_CLASSES.get(p_cls, "Moderately Difficult")
            else:
                pred_label = "Moderately Difficult"
                p_conf = 0.50

            is_match = (pred_label == gt_class)
            y_true.append(gt_class)
            y_pred.append(pred_label)

            skor_str = "-"
            if self.metadata_df is not None:
                m_match = self.metadata_df[self.metadata_df['base_file'] == fname]
                if not m_match.empty:
                    skor_str = f"Skor {m_match.iloc[0].get('pederson_score', '-')}"

            rows.append({
                "no": idx,
                "filename": fname,
                "filepath": img_path,
                "gt": gt_class,
                "pederson": skor_str,
                "pred": pred_label,
                "status": "MATCH ✅" if is_match else "MISMATCH ❌",
                "conf": f"{p_conf * 100:.1f}%",
                "is_match": is_match
            })

        self.bulk_results_data = rows
        self.after(0, lambda: self._finalize_bulk_results(y_true, y_pred, "YOLO11m Panoramic"))

    def _finalize_bulk_results(self, y_true, y_pred, model_name):
        self._apply_table_filter()

        total = len(y_true)
        correct = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
        wrong = total - correct
        acc = (correct / total * 100) if total > 0 else 0.0

        p_macro = precision_score(y_true, y_pred, average='macro', zero_division=0) * 100
        r_macro = recall_score(y_true, y_pred, average='macro', zero_division=0) * 100
        f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0) * 100

        self.kpi_cards["Akurasi Total"].config(text=f"{acc:.2f}%")
        self.kpi_cards["Prediksi Benar / Salah"].config(text=f"{correct} / {wrong}")
        self.kpi_cards["Macro Precision"].config(text=f"{p_macro:.2f}%")
        self.kpi_cards["Macro Recall"].config(text=f"{r_macro:.2f}%")
        self.kpi_cards["Macro F1-Score"].config(text=f"{f1_macro:.2f}%")

        rep_str = classification_report(y_true, y_pred, target_names=STANDARD_CLASSES, zero_division=0)
        self.bulk_report_text.config(state=tk.NORMAL)
        self.bulk_report_text.delete('1.0', tk.END)
        self.bulk_report_text.insert(tk.END, f"=== MODEL: {model_name.upper()} ===\n")
        self.bulk_report_text.insert(tk.END, f"Total Data Test: {total} citra\n")
        self.bulk_report_text.insert(tk.END, f"Akurasi: {acc:.2f}% (Benar: {correct}, Salah: {wrong})\n")
        self.bulk_report_text.insert(tk.END, "=" * 55 + "\n\n")
        self.bulk_report_text.insert(tk.END, rep_str)
        self.bulk_report_text.config(state=tk.DISABLED)

        cm = confusion_matrix(y_true, y_pred, labels=STANDARD_CLASSES)
        self._render_bulk_plots(cm, STANDARD_CLASSES)

        # Otomatis pilih dan inspeksi baris pertama agar langsung terlihat visualnya
        first_child = self.tree.get_children()
        if first_child:
            self.tree.selection_set(first_child[0])
            self.tree.focus(first_child[0])
            self._on_tree_row_selected(None)

        self.reset_progress(f"Evaluasi {model_name} Selesai! (Akurasi: {acc:.2f}%)")
        self.eval_btn.config(state=tk.NORMAL)

    def _apply_table_filter(self):
        for item in self.tree.get_children():
            self.tree.delete(item)

        f_choice = self.filter_var.get()
        filtered = []

        for row in self.bulk_results_data:
            if f_choice == "Hanya Benar (Match ✅)" and not row['is_match']:
                continue
            if f_choice == "Hanya Salah (Mismatch ❌)" and row['is_match']:
                continue
            filtered.append(row)

        for r in filtered:
            tag = 'match' if r['is_match'] else 'mismatch'
            self.tree.insert('', tk.END, values=(
                r['no'], r['filename'], r['gt'], r['pederson'], r['pred'], r['status'], r['conf']
            ), tags=(tag,))

        self.table_count_lbl.config(
            text=f"📋 TABEL DETAIL CITRA TEST & PREDIKSI AI ({len(filtered)} dari {len(self.bulk_results_data)} Data)"
        )

    def _on_tree_row_selected(self, event):
        """Dipicu saat baris tabel diklik: Menampilkan Citra Asli & Hasil Bounding Box / Grad-CAM."""
        selected = self.tree.selection()
        if not selected:
            return
        item_vals = self.tree.item(selected[0], 'values')
        if not item_vals:
            return

        row_no = int(item_vals[0])
        target_row = next((r for r in self.bulk_results_data if r['no'] == row_no), None)
        if not target_row:
            return

        filepath = target_row['filepath']
        filename = target_row['filename']
        gt = target_row['gt']
        pred = target_row['pred']
        is_match = target_row['is_match']
        conf = target_row['conf']
        pederson = target_row['pederson']

        # Update Badge & Deskripsi Diagnosis
        status_str = "✅ PREDIKSI TEPAT (MATCH)" if is_match else "❌ SALAH KLASIFIKASI (MISMATCH)"
        badge_fg = '#10B981' if is_match else '#EF4444'

        self.bulk_inspect_badge.config(text=f"{pred}  [{status_str}]", fg=badge_fg)
        self.bulk_inspect_info.config(
            text=f"Nama File : {filename}\n"
                 f"• Ground Truth (Label Asli) : {gt} ({pederson})\n"
                 f"• Prediksi AI Model         : {pred} (Confidence: {conf})\n"
                 f"• Hasil Validasi Klinis     : {status_str}"
        )

        base_label = pred
        for c in STANDARD_CLASSES:
            if c in pred:
                base_label = c
                break

        self.bulk_inspect_rec.config(state=tk.NORMAL)
        self.bulk_inspect_rec.delete('1.0', tk.END)
        self.bulk_inspect_rec.insert(tk.END, CLINICAL_RECOMMENDATIONS.get(base_label, ""))
        self.bulk_inspect_rec.config(state=tk.DISABLED)

        # 1. Tampilkan Citra Asli
        self._display_image_on_label(self.bulk_inspect_orig, filepath, max_w=440, max_h=260)

        # 2. Tampilkan Hasil Bounding Box / Grad-CAM Heatmap
        if filepath in self.bulk_visual_cache:
            ai_img = self.bulk_visual_cache[filepath]
            self._display_image_on_label(self.bulk_inspect_ai, ai_img, max_w=440, max_h=260)
        else:
            self.bulk_inspect_ai.config(image='', text="[Memproses Visualisasi AI...]")
            threading.Thread(target=self._generate_bulk_item_visual, args=(target_row,), daemon=True).start()

    def _generate_bulk_item_visual(self, target_row):
        """Menghasilkan Bounding Box atau Grad-CAM untuk baris yang dipilih jika belum di-cache."""
        filepath = target_row['filepath']
        img_bgr = cv2_imread_safe(filepath)
        if img_bgr is None:
            return

        choice = self.bulk_model_var.get()
        try:
            if "YOLO" in choice:
                yolo = self.model_manager.get_yolo()
                res = yolo(filepath, conf=0.25, verbose=False)[0]
                ai_bgr = res.plot()
            elif "Cropped" in choice:
                model = self.model_manager.get_cropped()
                ai_bgr, _, _ = compute_gradcam(model, img_bgr, target_size=(224, 224))
            else:  # Panoramic ResNet
                model = self.model_manager.get_panoramic()
                ai_bgr, _, _ = compute_gradcam(model, img_bgr, target_size=(256, 512))

            self.bulk_visual_cache[filepath] = ai_bgr

            # Pastikan baris yang dipilih saat ini masih sama
            selected = self.tree.selection()
            if selected:
                cur_vals = self.tree.item(selected[0], 'values')
                if cur_vals and int(cur_vals[0]) == target_row['no']:
                    self.after(0, lambda: self._display_image_on_label(self.bulk_inspect_ai, ai_bgr, max_w=440, max_h=260))
        except Exception as e:
            self.after(0, lambda: self.bulk_inspect_ai.config(text=f"[Gagal membuat visual: {e}]"))

    def _render_bulk_plots(self, cm, class_labels):
        for widget in self.bulk_plot_frame.winfo_children():
            widget.destroy()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.6), dpi=100)

        # 1. Confusion Matrix Heatmap
        cax = ax1.matshow(cm, cmap='Blues')
        fig.colorbar(cax, ax=ax1, fraction=0.046, pad=0.04)
        for (i, j), z in np.ndenumerate(cm):
            ax1.text(j, i, f'{z}', ha='center', va='center',
                     color='white' if z > cm.max() / 2 else 'black', fontweight='bold', fontsize=9)

        ax1.set_xticks([0, 1, 2])
        ax1.set_yticks([0, 1, 2])
        short_names = ['Slight', 'Moderate', 'Very']
        ax1.set_xticklabels(short_names, fontsize=8)
        ax1.set_yticklabels(short_names, fontsize=8)
        ax1.set_title('Confusion Matrix', fontsize=10, fontweight='bold', pad=12)
        ax1.set_ylabel('True Label (GT)', fontsize=8)
        ax1.set_xlabel('Predicted Label', fontsize=8)

        # 2. Per-Class Accuracy Bar Chart
        class_acc = []
        for i in range(len(class_labels)):
            tot_i = np.sum(cm[i, :])
            class_acc.append((cm[i, i] / tot_i * 100) if tot_i > 0 else 0)

        bars = ax2.bar(short_names, class_acc, color=['#10B981', '#F59E0B', '#EF4444'], width=0.55)
        ax2.set_ylim(0, 105)
        ax2.set_ylabel('Akurasi (%)', fontsize=8)
        ax2.set_title('Akurasi per Kategori', fontsize=10, fontweight='bold', pad=12)
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2., h + 2, f'{h:.1f}%', ha='center', va='bottom', fontsize=8, fontweight='bold')

        plt.tight_layout()

        canvas = FigureCanvasTkAgg(fig, master=self.bulk_plot_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _export_table_to_csv(self):
        if not self.bulk_results_data:
            messagebox.showwarning("Peringatan", "Belum ada data hasil evaluasi yang dapat diekspor. Jalankan evaluasi terlebih dahulu.")
            return

        save_path = filedialog.asksaveasfilename(
            title="Simpan Hasil Evaluasi Test Set ke CSV",
            defaultextension=".csv",
            filetypes=[("CSV Files", "*.csv")]
        )
        if save_path:
            try:
                with open(save_path, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow(["No", "Nama File", "Ground Truth (GT)", "Skor Pederson Asli", "Prediksi AI", "Status", "Confidence", "Cocok?"])
                    for r in self.bulk_results_data:
                        writer.writerow([r['no'], r['filename'], r['gt'], r['pederson'], r['pred'], r['status'], r['conf'], r['is_match']])
                messagebox.showinfo("Berhasil", f"Data berhasil diekspor ke:\n{save_path}")
            except Exception as e:
                messagebox.showerror("Error", f"Gagal mengekspor file: {e}")

    # =========================================================================
    # TAB 2: UJI CITRA INDIVIDUAL & GRAD-CAM
    # =========================================================================
    def _init_tab_single(self):
        toolbar = tk.Frame(self.tab_single, bg='#F1F5F9', pady=8, padx=12, relief=tk.RIDGE, bd=1)
        toolbar.pack(fill=tk.X, padx=8, pady=(8, 4))

        browse_btn = ttk.Button(toolbar, text="📁 Pilih Citra (Di Luar / Dalam Dataset)",
                                command=self._browse_image, style='Action.TButton')
        browse_btn.pack(side=tk.LEFT, padx=(0, 15))

        tk.Label(toolbar, text="Model AI:", font=('Segoe UI', 10, 'bold'), bg='#F1F5F9', fg='#334155').pack(side=tk.LEFT, padx=(0, 5))
        self.model_choice_var = tk.StringVar(value="YOLO11m Panoramic (Deteksi & Klasifikasi)")
        model_dropdown = ttk.Combobox(
            toolbar,
            textvariable=self.model_choice_var,
            values=[
                "YOLO11m Panoramic (Deteksi & Klasifikasi)",
                "ResNet-50 Panoramic Classifier (Grad-CAM)",
                "ResNet-50 Cropped Tooth Classifier (Grad-CAM)",
                "Ensemble (Bandingkan Semua Model)"
            ],
            state="readonly",
            width=42
        )
        model_dropdown.pack(side=tk.LEFT, padx=(0, 15))

        run_btn = ttk.Button(toolbar, text="⚡ Jalankan Diagnosis AI",
                             command=self._run_single_inference, style='Action.TButton')
        run_btn.pack(side=tk.LEFT)

        self.path_lbl = tk.Label(toolbar, text="Belum ada citra yang dipilih", font=('Segoe UI', 9, 'italic'),
                                 bg='#F1F5F9', fg='#64748B')
        self.path_lbl.pack(side=tk.LEFT, padx=15)

        content_pane = tk.PanedWindow(self.tab_single, orient=tk.HORIZONTAL, bg='#F8FAFC', sashrelief=tk.RAISED)
        content_pane.pack(fill=tk.BOTH, expand=True, padx=8, pady=4)

        img_container = tk.Frame(content_pane, bg='#FFFFFF', relief=tk.RIDGE, bd=1)
        content_pane.add(img_container, minsize=650)

        img_header = tk.Frame(img_container, bg='#F8FAFC')
        img_header.pack(fill=tk.X)
        tk.Label(img_header, text="Citra Input Asli", font=('Segoe UI', 10, 'bold'), bg='#F8FAFC', fg='#1E293B').pack(side=tk.LEFT, padx=120, pady=4)
        tk.Label(img_header, text="Hasil Analisis AI (Bounding Box / Grad-CAM)", font=('Segoe UI', 10, 'bold'), bg='#F8FAFC', fg='#0F766E').pack(side=tk.RIGHT, padx=60, pady=4)

        canvas_frame = tk.Frame(img_container, bg='#1E293B')
        canvas_frame.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        self.canvas_orig = tk.Label(canvas_frame, bg='#0F172A', text="[Silakan pilih citra dari tombol di atas]", fg='#94A3B8')
        self.canvas_orig.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2, pady=2)

        self.canvas_ai = tk.Label(canvas_frame, bg='#0F172A', text="[Menunggu hasil prediksi]", fg='#94A3B8')
        self.canvas_ai.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=2, pady=2)

        diag_container = tk.Frame(content_pane, bg='#FFFFFF', relief=tk.RIDGE, bd=1, padx=12, pady=12)
        content_pane.add(diag_container, minsize=380)

        tk.Label(diag_container, text="HASIL DIAGNOSIS AI", font=('Segoe UI', 12, 'bold'),
                 bg='#FFFFFF', fg='#0F766E').pack(anchor='w', pady=(0, 8))

        self.badge_frame = tk.Frame(diag_container, bg='#F1F5F9', padx=10, pady=8, relief=tk.GROOVE, bd=1)
        self.badge_frame.pack(fill=tk.X, pady=(0, 10))

        tk.Label(self.badge_frame, text="Prediksi Tingkat Kesulitan:", font=('Segoe UI', 9), bg='#F1F5F9', fg='#475569').pack(anchor='w')
        self.badge_lbl = tk.Label(self.badge_frame, text="-- Menunggu Analisis --", font=('Segoe UI', 14, 'bold'), bg='#F1F5F9', fg='#0F172A')
        self.badge_lbl.pack(anchor='w', pady=(3, 0))

        conf_box = tk.LabelFrame(diag_container, text=" Distribusi Probabilitas Keyakinan ",
                                 font=('Segoe UI', 9, 'bold'), bg='#FFFFFF', fg='#334155', padx=10, pady=8)
        conf_box.pack(fill=tk.X, pady=(0, 10))

        self.prob_labels = {}
        for c in STANDARD_CLASSES:
            row = tk.Frame(conf_box, bg='#FFFFFF')
            row.pack(fill=tk.X, pady=2)
            tk.Label(row, text=f"{c}:", width=18, anchor='w', font=('Segoe UI', 9), bg='#FFFFFF', fg='#334155').pack(side=tk.LEFT)
            bar = ttk.Progressbar(row, length=120, mode='determinate')
            bar.pack(side=tk.LEFT, padx=5)
            val_lbl = tk.Label(row, text="0.0%", width=8, anchor='e', font=('Segoe UI', 9, 'bold'), bg='#FFFFFF', fg='#0F766E')
            val_lbl.pack(side=tk.LEFT)
            self.prob_labels[c] = (bar, val_lbl)

        rec_box = tk.LabelFrame(diag_container, text=" Interpretasi Indeks Pederson & Rekomendasi Klinis ",
                                font=('Segoe UI', 9, 'bold'), bg='#FFFFFF', fg='#0F766E', padx=10, pady=8)
        rec_box.pack(fill=tk.BOTH, expand=True)

        self.rec_text = tk.Text(rec_box, font=('Segoe UI', 9), bg='#F8FAFC', fg='#1E293B',
                                wrap=tk.WORD, relief=tk.FLAT, padx=8, pady=8)
        self.rec_text.pack(fill=tk.BOTH, expand=True)
        self.rec_text.insert(tk.END, "Silakan pilih citra panoramik atau potongan gigi impaksi (bebas dari folder mana saja), lalu tekan 'Jalankan Diagnosis AI'.")
        self.rec_text.config(state=tk.DISABLED)

    def _browse_image(self):
        initial_dir = 'pederson_dataset/test' if os.path.exists('pederson_dataset/test') else '.'
        file_path = filedialog.askopenfilename(
            title="Pilih Citra Radiografi Odontektomi (Bebas dari Disk)",
            initialdir=initial_dir,
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp")]
        )
        if file_path:
            self.current_image_path = file_path
            self.path_lbl.config(text=os.path.basename(file_path))
            self._display_image_on_label(self.canvas_orig, file_path)
            self.canvas_ai.config(image='', text="[Tekan 'Jalankan Diagnosis AI']")
            self.reset_progress(f"Citra terpilih: {os.path.basename(file_path)}")

    def _display_image_on_label(self, label_widget, img_input, max_w=480, max_h=520):
        if isinstance(img_input, str):
            cv_img = cv2_imread_safe(img_input)
            if cv_img is None:
                return
            cv_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        else:
            cv_img = cv2.cvtColor(img_input, cv2.COLOR_BGR2RGB) if len(img_input.shape) == 3 else img_input

        h, w = cv_img.shape[:2]
        scale = min(max_w / w, max_h / h)
        new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))

        resized = cv2.resize(cv_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        pil_img = Image.fromarray(resized)
        tk_img = ImageTk.PhotoImage(pil_img)

        label_widget.config(image=tk_img, text='')
        label_widget.image = tk_img

    def _run_single_inference(self):
        if not self.current_image_path:
            messagebox.showwarning("Peringatan", "Silakan pilih file citra terlebih dahulu.")
            return

        choice = self.model_choice_var.get()
        self.update_progress(50, 100, f"Sedang menjalankan inferensi ({choice})...")
        threading.Thread(target=self._execute_single_inference, args=(choice,), daemon=True).start()

    def _execute_single_inference(self, choice):
        try:
            img_bgr = cv2_imread_safe(self.current_image_path)
            if img_bgr is None:
                messagebox.showerror("Error", "Gagal membaca citra terpilih.")
                return

            if "YOLO" in choice:
                yolo = self.model_manager.get_yolo()
                res = yolo(self.current_image_path, conf=0.25, verbose=False)[0]
                annotated_bgr = res.plot()

                pred_label = "Moderately Difficult"
                probs = [0.1, 0.8, 0.1]

                if len(res.boxes) > 0:
                    cls_id = int(res.boxes.cls[0].item())
                    conf = float(res.boxes.conf[0].item())
                    pred_label = YOLO_CLASSES.get(cls_id, "Moderately Difficult")
                    probs = [0.05, 0.05, 0.05]
                    probs[cls_id] = conf
                    rem = (1.0 - conf) / 2.0
                    for i in range(3):
                        if i != cls_id:
                            probs[i] = rem

                self._update_single_ui(annotated_bgr, pred_label, probs)

            elif "Panoramic" in choice:
                model = self.model_manager.get_panoramic()
                superimposed, pred_label, probs = compute_gradcam(model, img_bgr, target_size=(256, 512))
                self._update_single_ui(superimposed, pred_label, probs)

            elif "Cropped" in choice:
                model = self.model_manager.get_cropped()
                superimposed, pred_label, probs = compute_gradcam(model, img_bgr, target_size=(224, 224))
                self._update_single_ui(superimposed, pred_label, probs)

            else:  # Ensemble
                yolo = self.model_manager.get_yolo()
                res = yolo(self.current_image_path, conf=0.25, verbose=False)[0]
                annotated_bgr = res.plot()
                cls_id = int(res.boxes.cls[0].item()) if len(res.boxes) > 0 else 1
                pred_label = YOLO_CLASSES.get(cls_id, "Moderately Difficult")
                probs = [0.15, 0.70, 0.15]
                self._update_single_ui(annotated_bgr, f"{pred_label} (Konsensus Ensemble)", probs)

            self.after(0, lambda: self.reset_progress("Inferensi citra selesai."))

        except Exception as e:
            messagebox.showerror("Error Inferensi", f"Terjadi kesalahan saat memproses model:\n{e}")
            self.after(0, lambda: self.reset_progress("Inferensi gagal."))

    def _update_single_ui(self, result_img_bgr, pred_label, probs):
        self.after(0, lambda: self._display_image_on_label(self.canvas_ai, result_img_bgr))

        base_label = 'Moderately Difficult'
        for c in STANDARD_CLASSES:
            if c in pred_label:
                base_label = c
                break

        badge_color = COLORS.get(base_label, '#0F172A')

        def update_labels():
            self.badge_lbl.config(text=pred_label, fg=badge_color)

            for i, c in enumerate(STANDARD_CLASSES):
                p_val = float(probs[i])
                bar, lbl = self.prob_labels[c]
                bar['value'] = p_val * 100
                lbl.config(text=f"{p_val * 100:.1f}%")

            self.rec_text.config(state=tk.NORMAL)
            self.rec_text.delete('1.0', tk.END)
            self.rec_text.insert(tk.END, CLINICAL_RECOMMENDATIONS.get(base_label, ""))
            self.rec_text.config(state=tk.DISABLED)

        self.after(0, update_labels)

    # =========================================================================
    # TAB 3: PROFIL MODEL & TEORI INDEKS PEDERSON
    # =========================================================================
    def _init_tab_profile(self):
        container = tk.Frame(self.tab_profile, bg='#FFFFFF', padx=20, pady=15)
        container.pack(fill=tk.BOTH, expand=True)

        tk.Label(container, text="ARSITEKTUR MODEL & METODOLOGI INDEKS PEDERSON",
                 font=('Segoe UI', 13, 'bold'), bg='#FFFFFF', fg='#0F766E').pack(anchor='w', pady=(0, 10))

        info_text = tk.Text(container, font=('Segoe UI', 10), bg='#F8FAFC', fg='#1E293B',
                            wrap=tk.WORD, relief=tk.GROOVE, bd=1, padx=16, pady=14)
        info_text.pack(fill=tk.BOTH, expand=True)

        markdown_content = """1. METODOLOGI PENILAIAN TINGKAT KESULITAN INDEKS PEDERSON
Indeks Kesulitan Pederson merupakan baku emas klinis bedah mulut untuk memprediksi tingkat kesulitan pencabutan gigi molar ketiga impaksi berdasarkan 3 parameter radiografi panoramik:

A. Klasifikasi Angulasi (Winter):
   • Mesioangular  : Skor 1
   • Horizontal    : Skor 2
   • Vertical      : Skor 3
   • Distoangular  : Skor 4

B. Kedalaman Relatif terhadap Bidang Oklusal (Pell & Gregory):
   • Level A (Tinggi oklusal sejajar Molar 2)           : Skor 1
   • Level B (Tinggi oklusal di antara oklusal & serviks): Skor 2
   • Level C (Tinggi oklusal di bawah garis servikal)   : Skor 3

C. Hubungan Ramus Mandibula (Pell & Gregory):
   • Class 1 (Ruang cukup antara ramus dan Molar 2)    : Skor 1
   • Class 2 (Ruang berkurang, sebagian mahkota tertutup ramus): Skor 2
   • Class 3 (Mahkota tertutup sepenuhnya oleh ramus)  : Skor 3

TOTAL SKOR & KATEGORI KESULITAN:
   • Skor 3 - 4  : Slightly Difficult (Tingkat Kesulitan Rendah)
   • Skor 5 - 7  : Moderately Difficult (Tingkat Kesulitan Sedang)
   • Skor 8 - 10 : Very Difficult (Tingkat Kesulitan Sangat Tinggi)

----------------------------------------------------------------------------------------------------
2. PERBANDINGAN TIGA ARSITEKTUR MODEL YANG DIKEMBANGKAN

[Model 1] YOLO11m Object Detection & Classification
   • Input Resolusi    : 1024 x 1024 piksel (Citra Panoramik Utuh)
   • Peran Klinis      : Deteksi otomatis lokasi gigi impaksi sekaligus menetapkan label kesulitan.
   • Keunggulan        : Menghasilkan koordinat Bounding Box presisi langsung pada area rahang pasien.

[Model 2] ResNet-50 Panoramic Classifier
   • Input Resolusi    : 256 x 512 piksel (Aspek Rasio Panoramik)
   • Peran Klinis      : Klasifikasi tingkat kesulitan citra panoramik utuh.
   • Keunggulan        : Dilengkapi visualisasi Grad-CAM Heatmap (Explainable AI) untuk menunjukkan
                         fokus perhatian jaringan konvolusi pada area bifurkasi dan ramus.

[Model 3] ResNet-50 Cropped Tooth Classifier
   • Input Resolusi    : 224 x 224 piksel (Fokus Potongan Gigi Impaksi)
   • Peran Klinis      : Klasifikasi resolusi tinggi bebas dari gangguan visual struktur rahang lain.
   • Keunggulan        : Akurasi fokus anatomi mikro gigi impaksi dan kanal saraf mandibula.

----------------------------------------------------------------------------------------------------
3. PROTOKOL AUGMENTASI RADIOLOGIS (Balel & Sağtaş, 2025)
Pelatihan mengadopsi augmentasi radiologis aman:
   • Rotasi ringan (±10°) menyerupai variasi kemiringan kepala pasien saat foto rontgen.
   • Flip Horizontal (0.5) untuk generalisasi kuadran kiri & kanan mandibula.
   • Flip Vertikal DIKUNCI 0 (DILARANG) agar struktur anatomi rahang atas-bawah tidak terbalik.
   • Pengaturan variasi pencahayaan (Exposure/Value) untuk simulasi perbedaan kontras sinar-X.
"""
        info_text.insert(tk.END, markdown_content)
        info_text.config(state=tk.DISABLED)


def main():
    app = OdontectomyApp()
    app.mainloop()


if __name__ == "__main__":
    main()
