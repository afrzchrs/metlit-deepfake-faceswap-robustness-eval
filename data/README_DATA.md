# Panduan Akses, Lisensi, dan Privasi Dataset

Dokumen ini mengatur kepatuhan penggunaan dataset untuk penelitian **Evaluasi Komparatif Generalisasi Lintas Sumber Data dan Ketahanan terhadap Degradasi Visual pada Deteksi Face-Swap Deepfake**.

## 1. Daftar Dataset Resmi

1. **FaceForensics++ (FF++ C23)** — *Internal Dataset*
   - Subset yang digunakan: `real` (YouTube), `DeepFakes`, dan `FaceSwap` dengan tingkat kompresi `C23`.
   - Akses: Mengajukan formulir permintaan akses resmi kepada pengelola FaceForensics++ (Technical University of Munich) dan menyetujui *Terms of Use*.
2. **Celeb-DF v2** — *External Test Dataset*
   - Digunakan secara eksklusif sebagai *external test set* (dilarang digunakan untuk pelatihan, *tuning hyperparameter*, pemilihan *checkpoint*, atau penentuan *threshold*).
   - Akses: Mengajukan permohonan akses melalui repositori resmi Celeb-DF (University at Albany, SUNY).
3. **Deepfake Detection Challenge Preview (DFDCP)** — *External Test Dataset*
   - Digunakan sebagai *external test set* tambahan untuk menguji generalisasi lintas domain.
   - Akses: Melalui portal resmi DFDC / Kaggle setelah menyetujui perjanjian lisensi dataset.

## 2. Aturan Ketat Privasi, PII, dan Redistribusi

- **Larangan Redistribusi:** Seluruh video mentah (`*.mp4`, `*.avi`, dll.) maupun frame wajah hasil ekstraksi (`*.jpg`, `*.png`) **dilarang keras** diunggah ke repositori Git, dibagikan ke pihak ketiga, atau didistribusikan ulang dalam bentuk apa pun.
- **Perlindungan Git:** Pastikan direktori `data/raw/` dan `data/processed_frames/` selalu tercakup dalam `.gitignore`.
- **Pseudonimisasi:** Kolom `video_id` dan `group_id` di dalam `data/manifests/manifest_split.csv` serta `data/manifests/exclusion_log.csv` harus menggunakan ID terpseudonimisasi atau hash anonim, bukan nama/identitas asli subjek.
- **Kepatuhan Etika:** Dataset hanya boleh digunakan untuk tujuan riset akademik non-komersial sesuai ketentuan masing-masing penyedia dataset.
