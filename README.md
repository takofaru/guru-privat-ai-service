# Guru Privat AI Service

**Proyek:** Digitalisasi Administrasi & Monitoring Keuangan UMKM Guru Privat (Tim A26-CS295 - Capstone Asah 2026)  
**PIC Peran A (Data Enrichment & Machine Learning):** Boy Ishwara Aditama  
**Partner AE (Peran B - GenAI & FastAPI Serving):** Adelio Rais Fikri  

Layanan REST API berbasis **FastAPI** untuk UMKM Guru Privat yang menyediakan dua kapabilitas utama:
1. **Estimasi Tarif Les Privat (`POST /predict-fee`)** — Model Machine Learning (*Random Forest Regressor*) untuk merekomendasikan tarif les yang konsisten dan adil bagi seluruh 8 tutor.
2. **Ringkasan Eksekutif Keuangan AI (`POST /ai-summary`)** — Fitur Generative AI berbasis LLM (*default*: Gemini 2.5 Flash via `any-llm-sdk`) yang menghasilkan ringkasan bisnis singkat berbahasa Indonesia ramah pengguna HP, lengkap dengan fallback deterministik.

---

## 1. Latar Belakang Masalah & Tujuan

Selama ini, penentuan tarif les privat di UMKM Guru Privat, khususnya ketika tutor datang langsung ke rumah siswa (tarif Rp 15.000-Rp 50.000), masih mengandalkan taksiran manual dari Founder (Mbak Nella). Cara tersebut cukup rawan tidak konsisten, terutama karena saat ini sudah ada 8 tutor dan 5 di antaranya (`T004`-`T008`) tinggal di luar Desa Tegalglagah (Slatri, Petunjungan, Sitanggal, Jagalempeni, dan Karangsari).

Selain itu, pemilik usaha membutuhkan ringkasan kondisi keuangan bulanan yang cepat dipahami di layar HP tanpa istilah teknis yang rumit atau risiko salah hitung.

Pada proyek ini, tim AI Engineer membangun:
- Pipeline data dan model Machine Learning yang ringan, adil untuk semua tutor, dan siap dipakai langsung oleh server FastAPI melalui file [`src/guru_privat_ai_service/model/model_tarif.pkl`](src/guru_privat_ai_service/model/model_tarif.pkl), tanpa mengubah 6 file tabel operasional milik tim DS/FS.
- Layanan REST API (`POST /predict-fee` dan `POST /ai-summary`) yang terintegrasi dengan backend Full-Stack menggunakan autentikasi `X-API-Key`.

---

## 2. Sumber Data, API, Library & Proses Persiapan Dataset

### Sumber Data, API, dan Library
- **Dataset operasional tim Data Science** (sumber: [darkblue14/guru-privat-management-system — `data-science`](https://github.com/darkblue14/guru-privat-management-system/tree/main/data-science), repositori privat tim):
  - `Data/siswa.csv` (155 baris data siswa, pemisah `;`)
  - `Data/tutor.csv` (8 tutor beserta wilayah domisilinya, pemisah `;`)
  - `Data/tarif.csv` (aturan resmi rentang tarif Guru Privat)
- **Dataset hasil olahan & augmentasi** (`model_plan/`):
  - [`model_plan/dataset_tarif_clean_155.csv`](model_plan/dataset_tarif_clean_155.csv) — 155 baris data awal yang telah dibersihkan dan diperkaya fiturnya.
  - [`model_plan/dataset_tarif_augmented.csv`](model_plan/dataset_tarif_augmented.csv) — 605 baris data latih seimbang.
- **API Model Generatif Eksternal:**
  - Proprietary LLM API melalui `any-llm-sdk[gemini,openai]` (default provider `gemini`, model `gemini-2.5-flash`; dapat dikonfigurasi via `LLM_PROVIDER`, `LLM_MODEL`, atau `LLM_PROVIDERS_JSON`).
- **Library & Platform (`pyproject.toml`):**
  - `fastapi`, `uvicorn` (REST API & Swagger/OpenAPI docs)
  - `scikit-learn`, `pandas`, `joblib` (preprocessing, training, evaluasi, dan serialisasi model)
  - `any-llm-sdk[gemini,openai]` (integrasi multi-provider LLM)
  - `python-dotenv` (konfigurasi environment variable)
  - Deployment: Vercel (`[tool.vercel] entrypoint = "src.guru_privat_ai_service.main:app"`)

### Proses Persiapan Dataset
Awalnya, dari hasil audit data mentah `siswa.csv`, ditemukan beberapa kendala nyata:
1. Belum ada kolom `durasi_menit` dan `jarak_km`.
2. Sebaran tarif sangat timpang, bahkan tarif **Rp 35.000** dan **Rp 45.000** kosong (0 siswa).
3. Terdapat 2 alamat `NaN` (`S035`, `S049`) serta 17 baris anomali siswa berstatus `Tempat` di luar Tegalglagah yang tarifnya bukan Rp 15.000, padahal aturan resmi `tarif.csv` menetapkan les di tempat selalu Rp 15.000.

Oleh karena itu, lewat skrip [`model_plan/prepare_dataset.py`](model_plan/prepare_dataset.py) dilakukan cleaning, menyelaraskan 17 baris anomali tersebut, melakukan *feature enrichment* untuk 155 data awal (`dataset_tarif_clean_155.csv`), lalu menambahkan 450 baris augmentasi sintetis terstruktur berbasis aturan `tarif.csv` sehingga totalnya menjadi **605 baris seimbang** (`dataset_tarif_augmented.csv`) yang bebas nilai `NaN`.

---

## 3. Alasan Penyederhanaan ke 4 Fitur Inti & Kalibrasi Jarak

Input model disederhanakan menjadi tepat **4 fitur inti universal**:
1. `jenis_les` (`Calistung` / `Mapel`)
2. `lokasi_les` (`Tempat` / `Rumah`)
3. `durasi_menit` (`30`, `45`, `60`, `90`)
4. `jarak_km` (`0.0` - `20.0` km kontinu, perjalanan sekali jalan naik motor dari rumah tutor ke rumah siswa)

Keputusan ini diambil berdasarkan data dan kondisi lapangan:

- **Kenapa parameter nama desa / `wilayah` dihapus?**  
  Berdasarkan uji empiris langsung 5 fitur (`+ desa`) pada 155 data nyata `siswa.csv + tutor.csv`, seluruh 6 nama desa jika digabung hanya menyumbang **0,49%** (`Tegalglagah` 0,27%, `Karangsari` 0,08%, `Jagalempeni` 0,05%, `Sitanggal` 0,05%, `Petunjungan` 0,02%, `Slatri` 0,02%), sedangkan 4 fitur inti sudah menjelaskan **99,51%** sisanya karena informasi jauh-dekat sudah terwakili oleh jarak tempuh. Selain itu, karena 5 dari 8 tutor tinggal di luar Tegalglagah, mengunci patokan jarak dari Tegalglagah justru menjadi tidak adil ketika tutor cabang mengajar di desanya sendiri. Dengan menggantinya menjadi jarak tempuh langsung dari rumah tutor ke rumah siswa, model menjadi berlaku merata untuk semua 8 tutor dan otomatis mendukung desa baru mana pun.

- **Kenapa `lokasi_les` tetap dipertahankan walaupun *Feature Importance*-nya 0,64%?**  
  Skor `lokasi_les` terlihat kecil (`Rumah`: 0,34%, `Tempat`: 0,30%) hanya karena setiap `lokasi_les = Tempat` selalu memiliki `jarak_km = 0.0`, sehingga kredit pemisahan pada pohon keputusan banyak tersedot ke `jarak_km` (66,41%). Walaupun begitu, `lokasi_les` tetap wajib dipertahankan karena secara bisnis dan UX ia adalah pembeda layanan inti (siswa datang ke tempat tetap Rp 15.000 vs tutor datang ke rumah tetangga dekat Rp 20.000), sekaligus menjadi kunci validasi silang di UI React, Express Joi, dan FastAPI Pydantic.

- **Dari mana dasar kalibrasi 4 zona jarak (0,5 - 20,0 km)?**  
  Konversi waktu tempuh ke kilometer dikalibrasi dari dua fakta lapangan: wawancara Mbak Nella (batas perjalanan terjauh sekitar 30 menit) dan rute darat nyata 6 desa Guru Privat di Brebes (misalnya Tegalglagah-Petunjungan ±2-3 km atau 5-7 menit, serta Tegalglagah-Jagalempeni/Karangsari ±10-14 km atau 20-30 menit, sehingga kecepatan motor efektif di jalan poros desa sekitar **22-28 km/jam**). Dari situ terbentuk 4 zona kontinu tanpa celah batas:
  - **Dekat (< 10 menit):** `0.5 - 3.0 km` (UI kirim titik tengah `2.0 km`)
  - **Sedang (10-20 menit):** `3.1 - 8.0 km` (UI kirim titik tengah `5.5 km`)
  - **Jauh (20-30 menit):** `8.1 - 14.0 km` (UI kirim titik tengah `11.0 km`)
  - **Sangat Jauh (> 30 menit):** `14.1 - 20.0 km` (UI kirim titik tengah `16.0 km`)

  Karena input model sudah berupa angka kontinu `jarak_km`, nantinya jika aplikasi ingin diintegrasikan dengan jarak presisi dari Maps/GPS, model ML ini tetap bisa dipakai tanpa perlu merombak arsitekturnya.

---

## 4. Perbandingan Model, Evaluasi Kritis & Hasil Uji

Preprocessing dibungkus langsung dalam `Pipeline` (`ColumnTransformer`: `OneHotEncoder(handle_unknown='ignore')` untuk fitur kategorikal + `StandardScaler()` untuk fitur numerik - catatan: scaling hanya dibutuhkan oleh `LinearRegression`, tetap disatukan agar perbandingan antar model adil tanpa duplikasi kode) dengan pembagian train/test **80/20 terstratifikasi (`stratify=y`, `random_state=42`)** supaya tangga tarif yang langka (seperti Rp 40.000 yang cuma 3 baris di data awal) tidak hilang saat split. Prediksi dibulatkan ke kelipatan Rp 5.000 dalam rentang Rp 15.000-Rp 50.000.

| Dataset | Model | MAE | RMSE | R² | Exact Match (%) | Tolerance ±Rp 5.000 (%) | 5-Fold CV MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sesudah Augmentasi (n=605) | Linear Regression | Rp 3.471 | Rp 4.326 | 0,809 | 52,1% | 94,2% | Rp 3.573 ± 193 |
| Sesudah Augmentasi (n=605) | Decision Tree (`max_depth=8`) | Rp 0 | Rp 0 | 1,000 | 100,0% | 100,0% | Rp 91 ± 71 |
| Sesudah Augmentasi (n=605) | Random Forest (`max_depth=5`) | Rp 282 | Rp 723 | 0,995 | 97,5% | 100,0% | Rp 255 ± 107 |
| **Sesudah Augmentasi (n=605)** | **Random Forest (`max_depth=10`) - Terpilih** | **Rp 155** | **Rp 587** | **0,996** | **98,3%** | **100,0%** | **Rp 131 ± 84** |

- **Kenapa tetap pilih `RandomForest_d10` dibanding `DecisionTree_d8`?** Pada data sintetis bersih saat ini, satu pohon tunggal (`DecisionTree_d8`) memang mencetak error lebih kecil. Namun untuk pemakaian jangka panjang ketika data transaksi nyata yang punya *noise* mulai masuk, satu pohon jauh lebih mudah *overfitting* dibanding rata-rata 100 pohon pada `RandomForest_d10`, sementara ukurannya tetap ringan (288 KB, training < 1 detik).
- **Bedah 2 kasus meleset pada test set:** Kedua baris yang meleset pada `RandomForest_d10` sama-sama berada di `jarak_km = 7.9 km` (Mapel Rumah 45 menit, tepat di garis batas zona `8.0 km`). Fakta ini membuktikan kenapa desain UI yang mengirim **titik tengah zona** (`2.0 / 5.5 / 11.0 / 16.0 km`) aman dari efek batas split pohon.
- **Feature Importances (`RandomForest_d10`):** `jarak_km` (66,41%), `durasi_menit` (12,72%), `jenis_les_Calistung` (12,34%), `jenis_les_Mapel` (7,89%), `lokasi_les_Rumah` (0,34%), `lokasi_les_Tempat` (0,30%).
- **Sanity Check 6 Skenario (termasuk tutor luar desa):** **6/6 PASS** (termasuk verifikasi ulang setelah `joblib.load('model_tarif.pkl')`).

---

## 5. Keterbatasan Jujur & Rencana Kalibrasi Pasca-UAT

Angka evaluasi yang tinggi (R² = 0,996, Exact Match = 98,3%) mencerminkan kemampuan model mempelajari pola **data teraugmentasi berbasis aturan resmi `tarif.csv`**, bukan klaim akurasi transaksi lapangan riil sebelum model dikalibrasi ulang dari log pemakaian aplikasi.

Selain itu, ada dua asumsi yang perlu dikonfirmasi langsung ke Mbak Nella saat sesi UAT:
1. Untuk tutor cabang di luar Tegalglagah yang mengajar privat dekat (< 10 menit dari rumah tutor tersebut), apakah tarifnya memakai tarif dekat (Rp 15.000/20.000) atau tetap tarif area luar.
2. Untuk Mapel privat 90 menit ke desa terjauh (20-30 menit), apakah biasanya dipatok Rp 45.000 atau langsung Rp 50.000.

Jika nantinya log transaksi nyata (lengkap dengan durasi dan jarak) sudah terkumpul di aplikasi, model ini tinggal dilatih ulang tanpa harus merombak kode aturan manual.

---

## 6. Layanan REST API & Integrasi Full-Stack

Server FastAPI di [`src/guru_privat_ai_service/main.py`](src/guru_privat_ai_service/main.py) melayani permintaan dari backend aplikasi Full-Stack dengan proteksi header `X-API-Key` (`AI_API_SECRET`):

- `GET /` & `GET /health` — Health check publik (`{"status": "awake", "model_loaded": true, "auth_enabled": true}`).
- `POST /predict-fee` — Prediksi tarif les + validasi kombinasi bisnis ketat (`@model_validator` -> HTTP 422), mengembalikan `recommended_fee`, `range_min`, `range_max`, `paket_8x`, `paket_12x`, dan `explanation`.
- `POST /ai-summary` — Ringkasan keuangan AI 2–3 kalimat polos tanpa markdown, dengan *timeout* (default 15 detik), multi-provider fallback, dan fallback teks bahasa Indonesia deterministik jika API LLM gagal/mencapai batas kuota.
- `GET /docs` & `GET /openapi.json` — Dokumentasi interaktif Swagger UI dan skema OpenAPI.

Detail kontrak API dan panduan integrasi tersedia di [`documents/plan.md`](documents/plan.md) dan [`documents/system.md`](documents/system.md). Contoh payload uji tersedia di [`model_plan/sample_ai_summary_payloads.json`](model_plan/sample_ai_summary_payloads.json).

---

## 7. Struktur File & Cara Menjalankan

### File Utama
- [`src/guru_privat_ai_service/main.py`](src/guru_privat_ai_service/main.py) — server FastAPI (`/health`, `/predict-fee`, `/ai-summary`).
- [`src/guru_privat_ai_service/model/model_tarif.pkl`](src/guru_privat_ai_service/model/model_tarif.pkl) — artefak model siap pakai untuk FastAPI (288 KB).
- [`model_plan/prepare_dataset.py`](model_plan/prepare_dataset.py) — skrip cleaning, feature enrichment, dan augmentasi (155 -> 605 baris).
- [`model_plan/dataset_tarif_clean_155.csv`](model_plan/dataset_tarif_clean_155.csv) & [`model_plan/dataset_tarif_augmented.csv`](model_plan/dataset_tarif_augmented.csv) — dataset latih siap pakai.
- [`model_plan/train_model.py`](model_plan/train_model.py) — skrip training, evaluasi, sanity check, dan ekspor `model_tarif.pkl`.

### Menjalankan Server API Secara Lokal
Prasyarat: Python `>= 3.12` dan [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync
export AI_API_SECRET="your-secret-key"
export GEMINI_API_KEY="your-gemini-api-key"
uv run uvicorn src.guru_privat_ai_service.main:app --reload --port 8000
```
Buka `http://localhost:8000/docs` untuk mencoba endpoint melalui Swagger UI.

### Melatih Ulang Model
```bash
uv run python model_plan/train_model.py
```

**Catatan Versi Dependensi ML (`pyproject.toml`):**
- `scikit-learn>=1.9.1` (disarankan versi sama persis saat `joblib.load('model_tarif.pkl')`)
- `joblib>=1.6.0`, `pandas>=3.1.2`
