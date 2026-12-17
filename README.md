# Guru Privat AI Service

Layanan REST API berbasis **FastAPI** untuk mendukung digitalisasi administrasi dan monitoring keuangan **UMKM Guru Privat** (Tim A26-CS295 — Capstone Asah 2026). Layanan ini menyediakan dua kapabilitas utama:

1. **Estimasi Tarif Les Privat (`POST /predict-fee`)** — Model Machine Learning (*Random Forest Regressor*) untuk merekomendasikan tarif les yang konsisten dan adil bagi seluruh 8 tutor.
2. **Ringkasan Eksekutif Keuangan AI (`POST /ai-summary`)** — Fitur Generative AI berbasis LLM (*default*: Gemini 2.5 Flash via `any-llm-sdk`) yang menghasilkan ringkasan bisnis singkat berbahasa Indonesia ramah pengguna HP, lengkap dengan fallback deterministik.

---

## 1. Permasalahan yang Diselesaikan

Selama ini, penentuan tarif les privat di UMKM Guru Privat (rentang **Rp 15.000 – Rp 50.000**) ketika tutor datang ke rumah siswa masih mengandalkan taksiran manual dari Founder (Mbak Nella). Cara tersebut rawan tidak konsisten, terutama karena saat ini terdapat **8 tutor** dan 5 di antaranya (`T004`–`T008`) berdomisili di luar Desa Tegalglagah (Slatri, Petunjungan, Sitanggal, Jagalempeni, dan Karangsari).

Selain itu, pemilik usaha membutuhkan ringkasan kondisi keuangan bulanan yang cepat dipahami di layar HP tanpa istilah teknis yang rumit atau risiko salah hitung.

**Solusi yang dibangun:**
- **Model ML Estimasi Tarif** menggunakan **4 fitur inti universal** (`jenis_les`, `lokasi_les`, `durasi_menit`, `jarak_km`) yang berlaku merata untuk seluruh 8 tutor di berbagai desa tanpa mengunci jarak dari satu titik desa saja.
- **Ringkasan AI Terstruktur** yang menghitung metrik tren dan perbandingan estimasi di Python terlebih dahulu sebelum disusun menjadi narasi 2–3 kalimat polos oleh LLM.

---

## 2. Sumber Data, API, dan Library yang Digunakan

### Sumber Data & Dataset
- **Dataset operasional tim Data Science** (folder `Data/`):
  - `Data/siswa.csv` (155 baris data siswa, pemisah `;`)
  - `Data/tutor.csv` (8 baris data tutor beserta wilayah domisili, pemisah `;`)
  - `Data/tarif.csv` (aturan resmi rentang tarif Guru Privat)
- **Dataset hasil olahan & augmentasi** (`model_plan/`):
  - [`model_plan/dataset_tarif_clean_155.csv`](model_plan/dataset_tarif_clean_155.csv) — 155 baris data awal yang telah dibersihkan dan diperkaya fiturnya.
  - [`model_plan/dataset_tarif_augmented.csv`](model_plan/dataset_tarif_augmented.csv) — 605 baris data latih seimbang (155 data bersih + 450 data augmentasi).

### API & Model Eksternal
- **Proprietary LLM API** melalui `any-llm-sdk` (`gemini`, dengan dukungan multi-provider seperti `openai` yang dapat diatur lewat environment variable `LLM_PROVIDER`, `LLM_MODEL`, atau `LLM_PROVIDERS_JSON`). Model default: `gemini-2.5-flash`.

### Library & Platform (`pyproject.toml`)
- **Web Framework & Serving:** `fastapi`, `uvicorn` (REST API + Swagger/OpenAPI docs)
- **Machine Learning & Data:** `scikit-learn`, `pandas`, `joblib`
- **Generative AI SDK:** `any-llm-sdk[gemini,openai]`
- **Konfigurasi:** `python-dotenv`
- **Deployment:** Vercel (`[tool.vercel] entrypoint = "src.guru_privat_ai_service.main:app"`)

---

## 3. Preprocessing, Keseimbangan Data, & Peningkatan Kinerja Model

Seluruh pipeline persiapan data dan pelatihan model terdokumentasi di [`model_plan/prepare_dataset.py`](model_plan/prepare_dataset.py), [`model_plan/train_model.py`](model_plan/train_model.py), dan [`model_plan/README.md`](model_plan/README.md).

1. **Pembersihan & Preprocessing Data:**
   - Normalisasi teks kategori (`strip().title()`) pada `jenis_les` dan `lokasi_les`.
   - Penyelarasan 17 baris anomali pada data awal yang berstatus `Tempat` namun bertarif di luar Rp 15.000 agar sesuai aturan resmi `tarif.csv`.
   - *Feature enrichment* untuk menghasilkan kolom `durasi_menit` (`30`, `45`, `60`, `90`) dan `jarak_km` (`0.0`–`20.0` km kontinu berdasarkan 4 zona jarak perjalanan motor di Brebes).
   - Penyederhanaan menjadi 4 fitur inti universal (`jenis_les`, `lokasi_les`, `durasi_menit`, `jarak_km`), menghapus fitur nama desa/wilayah karena uji fitur pada 155 data awal menunjukkan kontribusinya hanya **0,49%** dan tidak adil bagi tutor di luar Tegalglagah.
   - Preprocessing di dalam `scikit-learn` `Pipeline` menggunakan `ColumnTransformer`: `OneHotEncoder(handle_unknown='ignore')` untuk fitur kategorikal (`jenis_les`, `lokasi_les`) dan `StandardScaler()` untuk fitur numerik (`durasi_menit`, `jarak_km`).

2. **Penanganan Ketidakseimbangan Data (Augmentasi):**
   - Pada 155 data awal, sebaran tarif sangat timpang dan tangga tarif **Rp 35.000** serta **Rp 45.000** kosong (0 sampel).
   - Dilakukan augmentasi terstruktur sebanyak **450 baris** berbasis aturan resmi `tarif.csv` sehingga dataset menjadi **605 baris seimbang** tanpa nilai `NaN` (`dataset_tarif_augmented.csv`).

3. **Penyetelan Hyperparameter & Evaluasi pada Data Uji:**
   - Data dibagi menjadi **80% data latih dan 20% data uji** (`test_size=0.2`, `random_state=42`) dan dievaluasi juga dengan **5-Fold Cross-Validation**.
   - Dilakukan perbandingan antar model dan konfigurasi kedalaman pohon (`max_depth=5` vs `max_depth=10` pada `RandomForestRegressor`).

---

## 4. Perbandingan Model & Alasan Pemilihan Model Terbaik

Berikut ringkasan hasil evaluasi pada dataset teraugmentasi (`n=605`) sesuai dokumentasi di [`model_plan/README.md`](model_plan/README.md):

| Model / Konfigurasi | MAE | RMSE | R² | Exact Match (%) | Tolerance ±Rp 5.000 (%) | 5-Fold CV MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear Regression | Rp 3.471 | Rp 4.326 | 0,809 | 52,1% | 94,2% | Rp 3.573 ± 193 |
| Decision Tree (`max_depth=8`) | Rp 0 | Rp 0 | 1,000 | 100,0% | 100,0% | Rp 91 ± 71 |
| Random Forest (`max_depth=5`) | Rp 282 | Rp 723 | 0,995 | 97,5% | 100,0% | Rp 255 ± 107 |
| **Random Forest (`max_depth=10`) — Terpilih** | **Rp 155** | **Rp 587** | **0,996** | **98,3%** | **100,0%** | **Rp 131 ± 84** |

**Alasan Pemilihan Model Terbaik (`RandomForest_d10`):**
- `LinearRegression` tidak mampu menangkap aturan tarif yang bercabang (misalnya les di `Tempat` selalu tetap Rp 15.000, sedangkan `Rumah` bertingkat sesuai jarak dan durasi), sehingga menghasilkan MAE tinggi (Rp 3.471) dan Exact Match hanya 52,1%.
- Dibandingkan `RandomForest_d5`, menaikkan `max_depth=10` (100 estimators) menurunkan MAE test dari Rp 282 menjadi **Rp 155** dan menaikkan Exact Match menjadi **98,3%** (100% dalam toleransi ±Rp 5.000).
- Dibandingkan satu pohon `DecisionTree_d8`, `RandomForest_d10` jauh lebih tahan terhadap *overfitting* ketika data transaksi riil yang mengandung *noise* mulai masuk di produksi, serta lolos **6/6 skenario Sanity Check** (termasuk simulasi tutor luar desa) dan tersimpan ringan di [`src/guru_privat_ai_service/model/model_tarif.pkl`](src/guru_privat_ai_service/model/model_tarif.pkl).

> **Catatan Keterbatasan:** Skor evaluasi yang tinggi mencerminkan kemampuan model mempelajari pola data teraugmentasi berbasis aturan resmi `tarif.csv`, dan akan dikalibrasi ulang setelah log transaksi lapangan nyata (lengkap dengan durasi dan jarak) terkumpul melalui aplikasi.

---

## 5. Layanan REST API & Integrasi Full-Stack

Server FastAPI di [`src/guru_privat_ai_service/main.py`](src/guru_privat_ai_service/main.py) melayani permintaan dari backend aplikasi Full-Stack dengan proteksi header `X-API-Key` (`AI_API_SECRET`):

- `GET /` & `GET /health` — Health check publik (`{"status": "awake", "model_loaded": true, "auth_enabled": true}`).
- `POST /predict-fee` — Prediksi tarif les + validasi kombinasi bisnis ketat (`@model_validator` -> HTTP 422), mengembalikan `recommended_fee`, `range_min`, `range_max`, `paket_8x`, `paket_12x`, dan `explanation`.
- `POST /ai-summary` — Ringkasan keuangan AI 2–3 kalimat polos tanpa markdown, dengan *timeout* (default 15 detik), multi-provider fallback, dan fallback teks bahasa Indonesia deterministik jika API LLM gagal/mencapai batas kuota.
- `GET /docs` & `GET /openapi.json` — Dokumentasi interaktif Swagger UI dan skema OpenAPI.

Detail kontrak API dan panduan integrasi tersedia di [`documents/plan.md`](documents/plan.md) dan [`documents/system.md`](documents/system.md).

---

## 6. Menjalankan Secara Lokal

### Prasyarat
- Python `>= 3.12`
- [`uv`](https://docs.astral.sh/uv/)

### Menjalankan Server API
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
