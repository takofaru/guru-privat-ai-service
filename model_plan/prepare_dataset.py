# prepare_dataset.py
import os
import pandas as pd
import numpy as np

np.random.seed(42)

# 1. Load data mentah DS (wajib sep=';')
base_data = 'Data' if os.path.exists('Data') else '../Data'
siswa = pd.read_csv(f'{base_data}/siswa.csv', sep=';')
tutor = pd.read_csv(f'{base_data}/tutor.csv', sep=';')

# 2. Ekstrak desa tutor sementara untuk memperkirakan jarak 155 siswa awal
tutor['desa'] = tutor['wilayah'].apply(lambda x: str(x).split(',')[0].strip())
df = siswa.merge(tutor[['tutor_id', 'desa']], on='tutor_id', how='left')

# 3. Cleaning teks & selaraskan aturan tarif.csv untuk 'Tempat' -> tetap Rp 15.000
df['jenis_les'] = df['jenis_les'].astype(str).str.strip().str.title()
df['lokasi_les'] = df['lokasi_les'].astype(str).str.strip().str.title()
df['is_tegal'] = df['desa'].str.lower().str.contains('tegalglagah', na=False)
df.loc[df['lokasi_les'] == 'Tempat', 'tarif'] = 15000

def calc_rule_tarif(jenis: str, lokasi: str, dur: int, jarak: float) -> int:
    if lokasi == 'Tempat':
        return 15000
    if jarak <= 3.0:
        return 15000 if jenis == 'Calistung' else 20000
    if jenis == 'Calistung':
        if jarak > 8.0 or (dur == 45 and jarak > 3.0):
            return 25000
        return 20000
    base = 20000
    if jarak <= 8.0:
        dist_fee = 5000
    elif jarak <= 14.0:
        dist_fee = 15000
    else:
        dist_fee = 20000
    dur_fee = {45: 0, 60: 5000, 90: 10000}[dur]
    return int(max(25000, min(50000, base + dist_fee + dur_fee)))

# 4. Feature Enrichment 155 data awal agar selaras dengan skema jarak & durasi nyata Brebes
def enrich_row(row):
    if row['lokasi_les'] == 'Tempat':
        dur = 30 if row['jenis_les'] == 'Calistung' else 60
        return pd.Series([dur, 0.0])
    if row['is_tegal']:
        dur = 45 if row['jenis_les'] == 'Calistung' else 60
        return pd.Series([dur, round(np.random.uniform(0.5, 3.0), 1)])
    if row['jenis_les'] == 'Calistung':
        if row['tarif'] <= 20000:
            return pd.Series([30, round(np.random.uniform(3.1, 8.0), 1)])
        return pd.Series([45, round(np.random.uniform(8.1, 14.0), 1)])
    t = row['tarif']
    if t <= 25000:
        return pd.Series([45, round(np.random.uniform(3.1, 8.0), 1)])
    elif t <= 30000:
        return pd.Series([60, round(np.random.uniform(3.1, 8.0), 1)])
    elif t <= 40000:
        return pd.Series([60, round(np.random.uniform(8.1, 14.0), 1)])
    return pd.Series([90, round(np.random.uniform(14.1, 20.0), 1)])

df[['durasi_menit', 'jarak_km']] = df.apply(enrich_row, axis=1)
cols = ['jenis_les', 'lokasi_les', 'durasi_menit', 'jarak_km', 'tarif']
df_base = df[cols].copy()
df_base['durasi_menit'] = df_base['durasi_menit'].astype(int)
df_base.to_csv('dataset_tarif_clean_155.csv', index=False)

# 5. Augmentasi 450 baris terstruktur berbasis tarif.csv (total 605 baris)
aug_rows = []
for _ in range(450):
    jenis = str(np.random.choice(['Calistung', 'Mapel'], p=[0.40, 0.60]))
    lokasi = str(np.random.choice(['Tempat', 'Rumah'], p=[0.15, 0.85]))
    dur = int(np.random.choice([30, 45] if jenis == 'Calistung' else [45, 60, 90]))
    if lokasi == 'Tempat':
        jarak = 0.0
    else:
        z = np.random.choice([0, 1, 2, 3], p=[0.20, 0.30, 0.30, 0.20])
        bounds = [(0.5, 3.0), (3.1, 8.0), (8.1, 14.0), (14.1, 20.0)][z]
        jarak = round(float(np.random.uniform(*bounds)), 1)
    tarif = calc_rule_tarif(jenis, lokasi, dur, jarak)
    aug_rows.append({
        'jenis_les': jenis, 'lokasi_les': lokasi,
        'durasi_menit': dur, 'jarak_km': jarak, 'tarif': tarif
    })

df_final = pd.concat([df_base, pd.DataFrame(aug_rows)], ignore_index=True)
df_final.to_csv('dataset_tarif_augmented.csv', index=False)
print('Selesai! Total baris:', len(df_final))
print(df_final['tarif'].value_counts().sort_index())