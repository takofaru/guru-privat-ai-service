# Guru Privat AI Service

**Proyek:** Digitalisasi Administrasi & Monitoring Keuangan UMKM Guru Privat (Tim A26-CS295 - Capstone Asah 2026)  
**PIC Peran A (Data Enrichment & Machine Learning):** Boy Ishwara Aditama  
**Partner AE (Peran B - GenAI & FastAPI Serving):** Adelio Rais Fikri  

Layanan REST API berbasis **FastAPI** untuk UMKM Guru Privat dengan dua fitur utama:
1. **Estimasi Tarif Les Privat (`POST /predict-fee`):** Model Machine Learning (*Random Forest Regressor*) untuk memberi saran tarif les yang seragam bagi seluruh 8 tutor.
2. **Ringkasan Keuangan AI (`POST /ai-summary`):** Fitur Generative AI berbasis LLM (default: Gemini 2.5 Flash lewat `any-llm-sdk`) yang merangkum laporan keuangan bulanan dalam bahasa Indonesia yang santai dan mudah dibaca di HP, lengkap dengan teks cadangan (*fallback*) jika layanan AI sedang bermasalah.

---

## 1. Latar Belakang Masalah & Tujuan

Selama ini, penentuan tarif les privat di UMKM Guru Privat (kisaran Rp 15.000 - Rp 50.000) ketika tutor datang ke rumah siswa masih mengandalkan perkiraan manual dari Founder (Mbak Nella). Cara ini sering tidak konsisten, apalagi sekarang sudah ada 8 tutor dan 5 di antaranya (`T004`-`T008`) tinggal di luar Desa Tegalglagah (Slatri, Petunjungan, Sitanggal, Jagalempeni, dan Karangsari).

Selain itu, pemilik usaha membutuhkan ringkasan kondisi keuangan bulanan yang cepat dipahami di layar HP tanpa istilah teknis yang membingungkan.

Pada proyek ini, tim AI Engineer membangun:
- Pipeline data dan model Machine Learning yang ringan, adil untuk semua tutor, dan siap dipakai server FastAPI lewat file [`src/guru_privat_ai_service/model/model_tarif.pkl`](src/guru_privat_ai_service/model/model_tarif.pkl), tanpa mengubah 6 file tabel operasional milik tim DS/FS.
- Layanan REST API (`POST /predict-fee` dan `POST /ai-summary`) yang terhubung ke backend Full-Stack dengan pengamanan `X-API-Key`.

---

## 2. Sumber Data, API, Library & Persiapan Dataset

### Sumber Data, API, dan Library
- **Dataset operasional tim Data Science** (sumber: [darkblue14/guru-privat-management-system (folder `data-science`)](https://github.com/darkblue14/guru-privat-management-system/tree/main/data-science), repositori privat tim; disalin dari `data/cleaned/` ke [`model_plan/Data/`](model_plan/Data/)):
  - [`model_plan/Data/siswa.csv`](model_plan/Data/siswa.csv) (155 baris data siswa, pemisah `;`)
  - [`model_plan/Data/tutor.csv`](model_plan/Data/tutor.csv) (8 data tutor beserta domisilinya, pemisah `;`)
  - [`model_plan/Data/tarif.csv`](model_plan/Data/tarif.csv) (aturan resmi rentang tarif Guru Privat)
- **Dataset hasil olahan & augmentasi** (`model_plan/`):
  - [`model_plan/dataset_tarif_clean_155.csv`](model_plan/dataset_tarif_clean_155.csv): 155 baris data awal yang sudah dibersihkan dan ditambah kolom durasi & jarak.
  - [`model_plan/dataset_tarif_augmented.csv`](model_plan/dataset_tarif_augmented.csv): 605 baris data latih seimbang.
- **API Model Generatif Eksternal:**
  - Proprietary LLM API melalui `any-llm-sdk[gemini,openai]` (default provider `gemini`, model `gemini-2.5-flash`; bisa diganti lewat environment variable `LLM_PROVIDER`, `LLM_MODEL`, atau `LLM_PROVIDERS_JSON`).
- **Library & Platform (`pyproject.toml`):**
  - `fastapi`, `uvicorn` (REST API & dokumentasi Swagger/OpenAPI)
  - `scikit-learn`, `pandas`, `joblib` (preprocessing, training, evaluasi, dan penyimpanan model)
  - `any-llm-sdk[gemini,openai]` (integrasi multi-provider LLM)
  - `python-dotenv` (membaca file environment variable)
  - Deployment: Vercel (`[tool.vercel] entrypoint = "src.guru_privat_ai_service.main:app"`)

### Proses Persiapan Dataset
Dari pengecekan data mentah `siswa.csv`, ditemukan beberapa masalah:
1. Belum ada kolom `durasi_menit` dan `jarak_km`.
2. Sebaran tarif tidak merata, bahkan tarif **Rp 35.000** dan **Rp 45.000** kosong (0 siswa).
3. Ada 2 alamat `NaN` (`S035`, `S049`) serta 17 baris siswa berstatus `Tempat` di luar Tegalglagah yang tarifnya bukan Rp 15.000, padahal aturan resmi `tarif.csv` menetapkan les di tempat selalu Rp 15.000.

Melalui skrip [`model_plan/prepare_dataset.py`](model_plan/prepare_dataset.py), data dibersihkan, 17 baris anomali tersebut disesuaikan ke Rp 15.000, lalu ditambahkan kolom `durasi_menit` dan `jarak_km` (`dataset_tarif_clean_155.csv`). Setelah itu, ditambahkan 450 baris data buatan berdasarkan aturan `tarif.csv` sehingga totalnya menjadi **605 baris seimbang** (`dataset_tarif_augmented.csv`) tanpa nilai `NaN`.

---

## 3. Alasan Penyederhanaan ke 4 Fitur Inti & Kalibrasi Jarak

Input model disederhanakan menjadi tepat **4 fitur inti**:
1. `jenis_les` (`Calistung` / `Mapel`)
2. `lokasi_les` (`Tempat` / `Rumah`)
3. `durasi_menit` (`30`, `45`, `60`, `90`)
4. `jarak_km` (`0.0` - `20.0` km, jarak sekali jalan naik motor dari rumah tutor ke rumah siswa)

Alasan pemilihan 4 fitur ini:

- **Kenapa nama desa / `wilayah` dihapus?**  
  Berdasarkan uji coba 5 fitur (`+ desa`) pada 155 data awal `siswa.csv + tutor.csv`, seluruh 6 nama desa jika digabung hanya menyumbang **0,49%** (`Tegalglagah` 0,27%, `Karangsari` 0,08%, `Jagalempeni` 0,05%, `Sitanggal` 0,05%, `Petunjungan` 0,02%, `Slatri` 0,02%), sedangkan 4 fitur inti menjelaskan **99,51%** sisanya karena informasi jauh-dekat sudah terwakili oleh jarak tempuh. Selain itu, karena 5 dari 8 tutor tinggal di luar Tegalglagah, mematok jarak dari Tegalglagah menjadi tidak adil saat tutor cabang mengajar di desanya sendiri. Dengan memakai jarak langsung dari rumah tutor ke rumah siswa, model berlaku adil untuk semua 8 tutor dan tetap bisa dipakai untuk desa baru.

- **Kenapa `lokasi_les` tetap dipertahankan walau *Feature Importance*-nya 0,64%?**  
  Skor `lokasi_les` terlihat kecil (`Rumah`: 0,34%, `Tempat`: 0,30%) karena setiap `lokasi_les = Tempat` selalu punya `jarak_km = 0.0`, sehingga pengaruh pemisahan di pohon keputusan banyak masuk ke `jarak_km` (66,41%). Namun, dari sisi bisnis dan tampilan aplikasi, kolom ini membedakan jenis layanan utama (siswa datang ke tempat tetap Rp 15.000 vs tutor datang ke rumah dekat Rp 20.000), sekaligus menjadi dasar validasi di UI React, Express Joi, dan FastAPI Pydantic.

- **Dari mana dasar pembagian 4 zona jarak (0,5 - 20,0 km)?**  
  Konversi waktu tempuh ke kilometer dihitung dari dua hal: wawancara Mbak Nella (batas perjalanan terjauh sekitar 30 menit) dan jarak jalan darat antar 6 desa Guru Privat di Brebes (misalnya Tegalglagah-Petunjungan sekitar 2-3 km atau 5-7 menit, serta Tegalglagah-Jagalempeni/Karangsari sekitar 10-14 km atau 20-30 menit, sehingga kecepatan motor di jalan desa sekitar **22-28 km/jam**). Dari situ dibuat 4 zona jarak:
  - **Dekat (< 10 menit):** `0.5 - 3.0 km` (UI kirim titik tengah `2.0 km`)
  - **Sedang (10-20 menit):** `3.1 - 8.0 km` (UI kirim titik tengah `5.5 km`)
  - **Jauh (20-30 menit):** `8.1 - 14.0 km` (UI kirim titik tengah `11.0 km`)
  - **Sangat Jauh (> 30 menit):** `14.1 - 20.0 km` (UI kirim titik tengah `16.0 km`)

  Karena input model sudah berupa angka `jarak_km`, jika nanti aplikasi memakai jarak dari Maps/GPS, model ML ini tetap bisa dipakai tanpa mengubah strukturnya.

---

## 4. Perbandingan Model, Evaluasi & Hasil Uji

Preprocessing dimasukkan ke dalam `Pipeline` (`ColumnTransformer`: `OneHotEncoder(handle_unknown='ignore')` untuk fitur kategori + `StandardScaler()` untuk fitur angka; scaling dipakai agar perbandingan dengan `LinearRegression` tetap adil). Data dibagi **80% latih / 20% uji (`random_state=42`)**, dan hasil prediksi dibulatkan ke kelipatan Rp 5.000 dalam rentang Rp 15.000 - Rp 50.000.

| Dataset | Model | MAE | RMSE | R² | Exact Match (%) | Tolerance ±Rp 5.000 (%) | 5-Fold CV MAE |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sesudah Augmentasi (n=605) | Linear Regression | Rp 3.471 | Rp 4.326 | 0,809 | 52,1% | 94,2% | Rp 3.573 ± 193 |
| Sesudah Augmentasi (n=605) | Decision Tree (`max_depth=8`) | Rp 0 | Rp 0 | 1,000 | 100,0% | 100,0% | Rp 91 ± 71 |
| Sesudah Augmentasi (n=605) | Random Forest (`max_depth=5`) | Rp 282 | Rp 723 | 0,995 | 97,5% | 100,0% | Rp 255 ± 107 |
| **Sesudah Augmentasi (n=605)** | **Random Forest (`max_depth=10`) - Terpilih** | **Rp 155** | **Rp 587** | **0,996** | **98,3%** | **100,0%** | **Rp 131 ± 84** |

- **Kenapa pilih `RandomForest_d10` dibanding `DecisionTree_d8`?** Pada data buatan yang bersih saat ini, satu pohon tunggal (`DecisionTree_d8`) memang punya error lebih kecil. Tetapi untuk pemakaian nyata saat data transaksi punya variasi dan *noise*, satu pohon lebih mudah *overfitting* dibanding rata-rata 100 pohon pada `RandomForest_d10`, sementara ukuran file modelnya tetap ringan (288 KB, training < 1 detik).
- **Analisis 2 kasus meleset pada data uji:** Kedua baris yang meleset pada `RandomForest_d10` berada di `jarak_km = 7.9 km` (Mapel Rumah 45 menit, tepat di batas zona `8.0 km`). Ini membuktikan bahwa desain UI yang mengirim **titik tengah zona** (`2.0 / 5.5 / 11.0 / 16.0 km`) aman dari efek batas split pohon.
- **Feature Importances (`RandomForest_d10`):** `jarak_km` (66,41%), `durasi_menit` (12,72%), `jenis_les_Calistung` (12,34%), `jenis_les_Mapel` (7,89%), `lokasi_les_Rumah` (0,34%), `lokasi_les_Tempat` (0,30%).
- **Sanity Check 6 Skenario (termasuk tutor luar desa):** **6/6 PASS** (termasuk uji ulang setelah `joblib.load('model_tarif.pkl')`).

---

## 5. Keterbatasan & Rencana Kalibrasi Pasca-UAT

Nilai evaluasi yang tinggi (R² = 0,996, Exact Match = 98,3%) menunjukkan kemampuan model mempelajari pola **data hasil augmentasi berdasarkan aturan resmi `tarif.csv`**, bukan klaim akurasi transaksi lapangan sebelum model dilatih ulang dengan log pemakaian aplikasi.

Ada dua hal yang perlu dipastikan lagi ke Mbak Nella saat sesi UAT:
1. Untuk tutor cabang di luar Tegalglagah yang mengajar privat dekat (< 10 menit dari rumah tutor tersebut), apakah memakai tarif dekat (Rp 15.000/20.000) atau tetap tarif area luar.
2. Untuk Mapel privat 90 menit ke desa terjauh (20-30 menit), apakah biasanya dipatok Rp 45.000 atau langsung Rp 50.000.

Jika nanti log transaksi nyata (lengkap dengan durasi dan jarak) sudah terkumpul di aplikasi, model ini tinggal dilatih ulang tanpa mengubah kode aturan manual.

---

## 6. Layanan REST API & Integrasi Full-Stack

Server FastAPI di [`src/guru_privat_ai_service/main.py`](src/guru_privat_ai_service/main.py) melayani request dari backend Full-Stack dengan proteksi header `X-API-Key` (`AI_API_SECRET`):

- `GET /` & `GET /health`: Health check publik (`{"status": "awake", "model_loaded": true, "auth_enabled": true}`).
- `POST /predict-fee`: Prediksi tarif les + validasi kombinasi input (`@model_validator` -> HTTP 422), mengembalikan `recommended_fee`, `range_min`, `range_max`, `paket_8x`, `paket_12x`, dan `explanation`.
- `POST /ai-summary`: Ringkasan keuangan AI 2-3 kalimat teks polos tanpa markdown, dengan batas waktu (*timeout* default 15 detik), fallback antar-provider, dan teks cadangan bahasa Indonesia jika API LLM gagal atau mencapai batas kuota.
- `GET /docs` & `GET /openapi.json`: Dokumentasi interaktif Swagger UI dan skema OpenAPI.

Detail kontrak API dan panduan integrasi ada di [`documents/plan.md`](documents/plan.md) dan [`documents/system.md`](documents/system.md). Contoh payload uji ada di [`model_plan/sample_ai_summary_payloads.json`](model_plan/sample_ai_summary_payloads.json).

---

## 7. Struktur File & Cara Menjalankan

### File Utama
- [`src/guru_privat_ai_service/main.py`](src/guru_privat_ai_service/main.py): Server FastAPI (`/health`, `/predict-fee`, `/ai-summary`).
- [`src/guru_privat_ai_service/model/model_tarif.pkl`](src/guru_privat_ai_service/model/model_tarif.pkl): File model siap pakai untuk FastAPI (288 KB).
- [`model_plan/Data/`](model_plan/Data/): Salinan dataset bersih (`siswa.csv`, `tutor.csv`, `tarif.csv`).
- [`model_plan/prepare_dataset.py`](model_plan/prepare_dataset.py): Skrip cleaning, penambahan fitur, dan augmentasi (155 -> 605 baris).
- [`model_plan/dataset_tarif_clean_155.csv`](model_plan/dataset_tarif_clean_155.csv) & [`model_plan/dataset_tarif_augmented.csv`](model_plan/dataset_tarif_augmented.csv): Dataset latih siap pakai.
- [`model_plan/train_model.py`](model_plan/train_model.py): Skrip training, evaluasi, sanity check, dan ekspor `model_tarif.pkl`.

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
