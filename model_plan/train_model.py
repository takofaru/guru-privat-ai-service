# train_model.py
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

BASE_DIR = Path(__file__).resolve().parent
FEATURES = ['jenis_les', 'lokasi_les', 'durasi_menit', 'jarak_km']
REQUIRED_COLS = FEATURES + ['tarif']


def eval_dataset(csv_path: Path, label: str):
    df = pd.read_csv(csv_path)
    assert list(df.columns) == REQUIRED_COLS, f'Unexpected columns in {csv_path.name}: {list(df.columns)}'
    assert not df.isna().any().any(), f'NaN values found in {csv_path.name}'

    for col in ['jenis_les', 'lokasi_les']:
        df[col] = df[col].astype(str).str.strip().str.title()

    X = df[FEATURES]
    y = df['tarif']
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    prep = ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='ignore'), ['jenis_les', 'lokasi_les']),
        ('num', StandardScaler(), ['durasi_menit', 'jarak_km']),
    ])

    models = {
        'LinearRegression': Pipeline([('p', prep), ('m', LinearRegression())]),
        'DecisionTree_d8': Pipeline([('p', prep), ('m', DecisionTreeRegressor(max_depth=8, random_state=42))]),
        'RandomForest_d5': Pipeline([('p', prep), ('m', RandomForestRegressor(n_estimators=50, max_depth=5, random_state=42))]),
        'RandomForest_d10': Pipeline([('p', prep), ('m', RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42))]),
    }

    print(f'=== EVALUASI {label} (n={len(df)}) ===')
    results = {}
    for name, pipe in models.items():
        pipe.fit(X_tr, y_tr)
        preds = pipe.predict(X_te)
        mae = mean_absolute_error(y_te, preds)
        rmse = root_mean_squared_error(y_te, preds)
        r2 = r2_score(y_te, preds)
        preds_rnd = np.clip(np.round(preds / 5000.0) * 5000, 15000, 50000)
        exact_acc = float(np.mean(preds_rnd == y_te.values) * 100)
        tol_acc = float(np.mean(np.abs(preds_rnd - y_te.values) <= 5000) * 100)
        print(f'  {name:17s} | MAE: Rp {mae:5,.0f} | RMSE: Rp {rmse:5,.0f} | R2: {r2:.3f} | Exact: {exact_acc:5.1f}% | Tol(+-5k): {tol_acc:5.1f}%')
        results[name] = (pipe, {'mae': mae, 'rmse': rmse, 'r2': r2, 'exact': exact_acc, 'tol': tol_acc})

    # Pilih RandomForest_d10: lebih tahan noise dibanding single DecisionTree saat data transaksi nyata masuk
    selected_name = 'RandomForest_d10'
    selected_pipe, selected_metrics = results[selected_name]
    return selected_name, selected_pipe, selected_metrics, X, y


if __name__ == '__main__':
    eval_dataset(BASE_DIR / 'dataset_tarif_clean_155.csv', 'SEBELUM AUGMENTASI')
    best_name, best_model, best_metrics, X_aug, y_aug = eval_dataset(
        BASE_DIR / 'dataset_tarif_augmented.csv', 'SESUDAH AUGMENTASI'
    )

    assert best_metrics['mae'] <= 2000, f"MAE {best_metrics['mae']:.0f} exceeds Rp 2.000 target"
    assert best_metrics['exact'] >= 95.0, f"Exact match {best_metrics['exact']:.1f}% below 95% target"
    assert best_metrics['tol'] >= 99.0, f"Tolerance {best_metrics['tol']:.1f}% below 99% target"

    cv_mae = -cross_val_score(best_model, X_aug, y_aug, cv=5, scoring='neg_mean_absolute_error')
    print(f'\n5-Fold CV MAE ({best_name}): mean=Rp {cv_mae.mean():,.0f} +/- Rp {cv_mae.std():,.0f}')

    best_model.fit(X_aug, y_aug)
    if hasattr(best_model.named_steps['m'], 'feature_importances_'):
        print('Feature Importances:')
        fn = best_model.named_steps['p'].get_feature_names_out()
        for n, imp in sorted(zip(fn, best_model.named_steps['m'].feature_importances_), key=lambda x: -x[1]):
            print(f'  {n:26s}: {imp * 100:5.2f}%')

    print('\n=== SANITY CHECK 6 SKENARIO (TERMASUK TUTOR LUAR DESA) ===')
    cases = [
        ('Calistung Tempat 30m 0km', {'jenis_les': 'Calistung', 'lokasi_les': 'Tempat', 'durasi_menit': 30, 'jarak_km': 0.0}, 15000),
        ('Mapel Tempat 60m 0km', {'jenis_les': 'Mapel', 'lokasi_les': 'Tempat', 'durasi_menit': 60, 'jarak_km': 0.0}, 15000),
        ('Calistung Rumah Dekat 45m 2.0km', {'jenis_les': 'Calistung', 'lokasi_les': 'Rumah', 'durasi_menit': 45, 'jarak_km': 2.0}, 15000),
        ('Mapel Rumah Sedang 60m 5.5km', {'jenis_les': 'Mapel', 'lokasi_les': 'Rumah', 'durasi_menit': 60, 'jarak_km': 5.5}, 30000),
        ('Calistung Rumah Jauh 45m 11.0km', {'jenis_les': 'Calistung', 'lokasi_les': 'Rumah', 'durasi_menit': 45, 'jarak_km': 11.0}, 25000),
        ('Mapel Rumah Sangat Jauh 90m 16.0km', {'jenis_les': 'Mapel', 'lokasi_les': 'Rumah', 'durasi_menit': 90, 'jarak_km': 16.0}, 50000),
    ]
    for lbl, inp, exp in cases:
        raw = best_model.predict(pd.DataFrame([inp]))[0]
        rnd = int(max(15000, min(50000, round(raw / 5000.0) * 5000)))
        status = 'PASS' if rnd == exp else 'DIFF'
        print(f'  [{status}] {lbl:36s} -> Rp {rnd:,} (Exp: Rp {exp:,})')
        assert rnd == exp, f'Sanity check failed for {lbl}: got {rnd}, expected {exp}'

    model_path = BASE_DIR / 'model_tarif.pkl'
    joblib.dump(best_model, model_path)

    # Verify serialized artifact loads cleanly and reproduces predictions
    loaded = joblib.load(model_path)
    for lbl, inp, exp in cases:
        raw = loaded.predict(pd.DataFrame([inp]))[0]
        rnd = int(max(15000, min(50000, round(raw / 5000.0) * 5000)))
        assert rnd == exp, f'Reloaded model mismatch for {lbl}: got {rnd}, expected {exp}'

    print(f'\nModel ({best_name}) tersimpan di {model_path.name} ({model_path.stat().st_size:,} bytes).')
    print(f'Versi scikit-learn: {sklearn.__version__}')
