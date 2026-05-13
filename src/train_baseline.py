"""
train_baseline.py
=================
Baseline simple con LightGBM entrenando sobre el residuo.

Flujo:
  1. Carga data/processed/train.csv y test.csv
  2. Entrena LightGBM con GroupKFold(5) agrupando por well_id
  3. Imprime RMSE por fold y RMSE global
  4. Predice en test y guarda submission.csv

Uso:
    pip install lightgbm scikit-learn pandas numpy
    python train_baseline.py
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error

# ── config ─────────────────────────────────────────────────────────────────────
TRAIN_PATH  = "data/processed/train.csv"
TEST_PATH   = "data/processed/test.csv"
SUB_PATH    = "submission.csv"
SEED        = 42
N_FOLDS     = 5

# columnas que NO son features
NON_FEATURES = {
    "id", "well_id", "row_index",
    "tvt",        # target absoluto (no lo usamos directamente)
    "residual",   # target → esto es lo que predice el modelo
    "last_known_tvt",  # esto se usa al final para reconstruir TVT, no como feature
}

LGB_PARAMS = {
    "objective":       "regression",
    "metric":          "rmse",
    "learning_rate":   0.01,
    "num_leaves":      63,
    "n_estimators":    3000,
    "min_child_samples": 20,
    "subsample":       0.8,
    "colsample_bytree": 0.8,
    "random_state":    SEED,
    "n_jobs":          -1,
    "verbose":         -1,
}

# ── carga de datos ─────────────────────────────────────────────────────────────
print("Cargando datos...")
train = pd.read_csv(TRAIN_PATH)
test  = pd.read_csv(TEST_PATH)

print(f"  train: {len(train):,} filas | {train['well_id'].nunique()} pozos")
print(f"  test:  {len(test):,} filas  | {test['well_id'].nunique()} pozos")

# ── features ───────────────────────────────────────────────────────────────────
feature_cols = [c for c in train.columns if c not in NON_FEATURES]
print(f"\nFeatures ({len(feature_cols)}):")
print(" ", feature_cols)

X      = train[feature_cols].astype(np.float32)
y      = train["residual"].astype(np.float32)
groups = train["well_id"].values

X_test = test[feature_cols].astype(np.float32)

# ── entrenamiento con GroupKFold ───────────────────────────────────────────────
print(f"\nEntrenando con GroupKFold({N_FOLDS}) agrupando por well_id...")
print("-" * 50)

gkf     = GroupKFold(n_splits=N_FOLDS)
models  = []
oof     = np.zeros(len(train), dtype=np.float32)   # out-of-fold predictions
test_preds = np.zeros(len(test), dtype=np.float32)

for fold, (idx_tr, idx_val) in enumerate(gkf.split(X, y, groups), 1):
    X_tr, X_val = X.iloc[idx_tr], X.iloc[idx_val]
    y_tr, y_val = y.iloc[idx_tr], y.iloc[idx_val]

    model = lgb.LGBMRegressor(**LGB_PARAMS)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[
            lgb.early_stopping(stopping_rounds=100, verbose=False),
            lgb.log_evaluation(period=200),
        ],
    )

    val_pred       = model.predict(X_val, num_iteration=model.best_iteration_)
    oof[idx_val]   = val_pred
    rmse_fold      = np.sqrt(mean_squared_error(y_val, val_pred))

    # acumular predicciones de test (promedio de folds)
    test_preds    += model.predict(X_test, num_iteration=model.best_iteration_) / N_FOLDS

    models.append(model)
    print(f"  Fold {fold} | best iter: {model.best_iteration_:4d} | RMSE residual: {rmse_fold:.4f}")

# ── métricas globales ──────────────────────────────────────────────────────────
oof_rmse = np.sqrt(mean_squared_error(y, oof))

# RMSE en TVT absoluto (lo que mide Kaggle)
tvt_true = train["tvt"].values
tvt_pred = train["last_known_tvt"].values + oof
tvt_rmse = np.sqrt(mean_squared_error(tvt_true, tvt_pred))

print("-" * 50)
print(f"OOF RMSE residual : {oof_rmse:.4f} ft")
print(f"OOF RMSE TVT      : {tvt_rmse:.4f} ft  ← esto es lo que mide Kaggle")
print(f"Baseline tonto    : {train['residual'].std():.4f} ft  (predecir residual=0 siempre)")

# ── importancia de features ────────────────────────────────────────────────────
imp = pd.DataFrame({
    "feature": feature_cols,
    "importance": np.mean([m.feature_importances_ for m in models], axis=0)
}).sort_values("importance", ascending=False)

print("\nTop 15 features más importantes:")
print(imp.head(15).to_string(index=False))

# ── submission ─────────────────────────────────────────────────────────────────
test["tvt_pred"] = test["last_known_tvt"].values + test_preds

sub = test[["id", "tvt_pred"]].rename(columns={"tvt_pred": "tvt"})
sub.to_csv(SUB_PATH, index=False)

print(f"\n✓ submission.csv guardado → {SUB_PATH}")
print(f"  filas: {len(sub):,}")
print(sub.head())