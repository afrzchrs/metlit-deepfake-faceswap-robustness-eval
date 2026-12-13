# Evaluasi Komparatif Generalisasi Lintas Sumber Data dan Ketahanan terhadap Degradasi Visual pada Deteksi Face-Swap Deepfake

Kerangka kode (*boilerplate*) penelitian eksperimental komputasional untuk mata kuliah **Metode Penelitian (25TI3102)** — Program Studi D-4 Teknik Informatika, Politeknik Negeri Bandung.

**Penyusun:**

- Muhamad Sopiana Argiansah (241524016)
- Afriza Choirie Saputra (241524002)

## Ringkasan Research Questions (RQ)

- **RQ1 (Generalisasi Lintas Domain):** Membandingkan performa detektor (`Xception`, `EfficientNet-B4`, `MesoNet`) pada dataset internal (`FaceForensics++ C23`: `real`, `DeepFakes`, `FaceSwap`) terhadap dataset eksternal (`Celeb-DF v2`, `DFDCP`).
- **RQ2 (Ketahanan / Robustness):** Mengukur dampak empat jenis degradasi visual terkontrol pasca-split (*downsampling*, *JPEG compression*, *Gaussian blur*, dan *Gaussian noise*) pada salinan *test set*.
- **RQ3 (Strategi Perbaikan):** Mengevaluasi pengaruh *fine-tuning* detektor terpilih menggunakan augmentasi degradasi dibandingkan *baseline* kontrol (tanpa augmentasi degradasi) dengan minimal 5 *random seed* berpasangan (`[42, 123, 2025, 3407, 2026]`), serta melaporkan dampaknya pada data bersih (*clean*).

## Prinsip Metodologi & Anti-Leakage

1. **Evaluasi Opsi A (Jalur Terpisah):** Metrik *frame-level* dan *video-level* (rata-rata skor `fake` dari 16 frame per video) selalu dilaporkan secara terpisah.
2. **Group Splitting & Deduplikasi Ketat:** Pembagian 70/15/15 dilakukan di tingkat `group_id`/`video_id` sebelum ekstraksi frame, dilengkapi deteksi duplikat (*exact* SHA-256 & *perceptual hash*).
3. **Isolasi Test Set:** *Tuning hyperparameter*, pemilihan *checkpoint*, dan penentuan *threshold* hanya boleh menggunakan `validation set`.
4. **Degradasi Pasca-Split:** Degradasi hanya diterapkan pada salinan *test set* setelah split dikunci.

## Struktur Direktori

```text
deepfake-faceswap-robustness-eval/
├── configs/
│   ├── baseline_eval.yaml
│   └── finetune_rq3.yaml
├── data/
│   ├── manifests/
│   │   ├── manifest_split.csv
│   │   └── exclusion_log.csv
│   └── README_DATA.md
├── src/
│   ├── __init__.py
│   ├── preprocess/
│   │   ├── __init__.py
│   │   ├── audit_and_split.py
│   │   └── extract_frames.py
│   ├── degradations/
│   │   ├── __init__.py
│   │   └── corruptions.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── detectors.py
│   ├── train/
│   │   ├── __init__.py
│   │   └── finetune_rq3.py
│   ├── eval/
│   │   ├── __init__.py
│   │   ├── evaluate_metrics.py
│   │   └── benchmark_efficiency.py
│   └── utils/
│       ├── __init__.py
│       ├── seed.py
│       └── env_logger.py
├── tests/
│   ├── __init__.py
│   └── test_pipeline_integrity.py
├── results/
│   └── .gitkeep
├── .gitignore
├── requirements.txt
└── README.md
```

## Instalasi Virtual Environment

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

## Perintah CLI Utama

1. **Verifikasi Lingkungan & Reproducibility:**

   ```bash
   python -m src.utils.env_logger --output results/env_info.json
   ```
2. **Menjalankan Unit Test Integritas & Anti-Leakage:**

   ```bash
   pytest tests/test_pipeline_integrity.py -v
   ```
3. **Audit Dataset, Deduplikasi, dan Group Split (70/15/15):**

   ```bash
   python -m src.preprocess.audit_and_split --input-metadata data/manifests/raw_metadata.csv --output-manifest data/manifests/manifest_split.csv --exclusion-log data/manifests/exclusion_log.csv --seed 42
   ```
4. **Ekstraksi 16 Frame Deterministik & Face Crop (`224x224`):**

   ```bash
   python -m src.preprocess.extract_frames --manifest data/manifests/manifest_split.csv --raw-dir data/raw --output-dir data/processed_frames --num-frames 16 --size 224
   ```
5. **Evaluasi Metrik RQ1 & RQ2 (Frame-level & Video-level + Bootstrap CI 95%):**

   ```bash
   python -m src.eval.evaluate_metrics --predictions results/predictions.csv --output results/metrics_summary.json
   ```
6. **Benchmark Efisiensi Inferensi:**

   ```bash
   python -m src.eval.benchmark_efficiency --model xception --device cpu --frames-per-video 16
   ```
7. **Fine-Tuning Berpasangan RQ3 (5 Random Seeds):**

   ```bash
   python -m src.train.finetune_rq3 --config configs/finetune_rq3.yaml --mode both --dry-run
   ```

## Batasan Akses Data

Repositori ini **tidak menyertakan** data video maupun citra wajah. Silakan baca [data/README_DATA.md](data/README_DATA.md) sebelum mengunduh dan memproses dataset secara lokal.
