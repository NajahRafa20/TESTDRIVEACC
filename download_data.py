# -*- coding: utf-8 -*-
"""
Script: download_data.py
Deskripsi: Mengunduh 3 dataset Roboflow (Angulation, Level, dan Class)
           untuk klasifikasi & deteksi kesulitan odontektomi (Indeks Pederson).
"""

import os
import argparse

DEFAULT_API_KEY = "BTi3N9r3cARlP5SzBZ6j"
WORKSPACE_NAME = "mustafa-ustun-zmjrq"

DATASETS_CONFIG = [
    {
        "name": "Angulation",
        "project": "gomulu-zorluk-angulation",
        "version": 4,
        "format": "tensorflow"
    },
    {
        "name": "Level",
        "project": "gomulu-zorluk-level",
        "version": 3,
        "format": "tensorflow"
    },
    {
        "name": "Class",
        "project": "gomulu-zorluk-class",
        "version": 3,
        "format": "tensorflow"
    }
]

def download_datasets(api_key: str = DEFAULT_API_KEY):
    try:
        from roboflow import Roboflow
    except ImportError:
        print("[!] Error: Paket 'roboflow' belum terinstal. Silakan jalankan 'pip install roboflow'")
        return

    print("=" * 60)
    print("MEMULAI PROSES DOWNLOAD DATASET DARI ROBOFLOW")
    print("=" * 60)
    
    rf = Roboflow(api_key=api_key)
    workspace = rf.workspace(WORKSPACE_NAME)
    
    for item in DATASETS_CONFIG:
        print(f"\n[+] Mengunduh {item['name']} Dataset...")
        print(f"    Project: {item['project']}, Versi: {item['version']}, Format: {item['format']}")
        project = workspace.project(item['project'])
        version = project.version(item['version'])
        dataset = version.download(item['format'])
        print(f"    Berhasil diunduh ke: {dataset.location}")
        
    print("\n" + "=" * 60)
    print("VERIFIKASI FILE / FOLDER DI DIREKTORI:")
    print("=" * 60)
    for entry in sorted(os.listdir('.')):
        if os.path.isdir(entry):
            print(f"  [DIR]  {entry}")
        else:
            print(f"  [FILE] {entry}")
    print("\nProses download selesai.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download datasets from Roboflow")
    parser.add_argument("--api_key", type=str, default=os.getenv("ROBOFLOW_API_KEY", DEFAULT_API_KEY),
                        help="Roboflow API Key")
    args = parser.parse_args()
    
    download_datasets(api_key=args.api_key)
