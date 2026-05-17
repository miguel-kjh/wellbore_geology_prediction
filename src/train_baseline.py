"""
train_baseline.py
=================
Baseline con LightGBM optimizado para uso de memoria.

Mejoras vs versión anterior:
  - lgb.Dataset con free_raw_data=True  → no duplica los datos en RAM
  - gc.collect() entre folds            → libera memoria inmediatamente
  - carga en float32 desde el parquet   → la mitad de RAM que float64

Uso:
    pip install lightgbm scikit-learn pandas numpy pyarrow
    python train_baseline.py
"""

import gc

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupKFold

# ── config ─────────────────────────────────────────────────────────────────────
TRAIN_PATH = "data/processed/train.parquet"
TEST_PATH  = "data/processed/test.parquet"
SUB_PATH   = "submission.csv"
SEED       = 42
N_FOLDS    = 5

NON_FEATURES = {
    "id",
    "well",
    "target",
    "last_known_tvt",
}

# parámetros base del modelo (sin n_estimators, que va aparte en lgb.train)
LGB_PARAMS = {
    "objective":         "regression",
    "metric":            "rmse",
    "learning_rate":     0.01,
    "num_leaves":        127,
    "min_child_samples": 20,
    "subsample":         0.8,
    "colsample_bytree":  0.8,
    "reg_alpha":         0.1,
    "reg_lambda":        1.0,
    "random_state":      SEED,
    "n_jobs":            -1,
    "verbose":           -1,
}
N_ESTIMATORS     = 3000
EARLY_STOPPING   = 100
LOG_PERIOD       = 200

# ── carga de datos ─────────────────────────────────────────────────────────────
print("Cargando datos...")
train = pd.read_parquet(TRAIN_PATH)
test  = pd.read_parquet(TEST_PATH)

# asegurar float32 aunque el parquet estuviera en float64
float_cols_tr = train.select_dtypes(include="float64").columns
float_cols_te = test.select_dtypes(include="float64").columns
train[float_cols_tr] = train[float_cols_tr].astype(np.float32)
test[float_cols_te]  = test[float_cols_te].astype(np.float32)

print(f"  train: {len(train):,} filas | {train['well'].nunique()} pozos")
print(f"  test:  {len(test):,} filas  | {test['well'].nunique()} pozos")

# ── features ───────────────────────────────────────────────────────────────────
feature_cols = [c for c in train.columns
                if c not in NON_FEATURES and not c.startswith("_")]
print(f"  features: {len(feature_cols)} columnas")

X      = train[feature_cols]      # float32 ya, no copiar todavía
y      = train["target"].to_numpy(np.float32)
groups = train["well"].values

X_test = test[feature_cols].to_numpy(np.float32)

# ── entrenamiento con GroupKFold ───────────────────────────────────────────────
print(f"\nEntrenando con GroupKFold({N_FOLDS}) agrupando por well...")
print("-" * 50)

gkf        = GroupKFold(n_splits=N_FOLDS)
models     = []
oof        = np.zeros(len(train), dtype=np.float32)
test_preds = np.zeros(len(test),  dtype=np.float32)

for fold, (idx_tr, idx_val) in enumerate(gkf.split(X, y, groups), 1):

    X_tr = X.iloc[idx_tr].to_numpy(np.float32)
    X_val = X.iloc[idx_val].to_numpy(np.float32)
    y_tr  = y[idx_tr]
    y_val = y[idx_val]

    # lgb.Dataset con free_raw_data=True libera X_tr/X_val
    # de la memoria interna de lgb en cuanto termina de construir el Dataset
    dtrain = lgb.Dataset(X_tr, label=y_tr,
                         feature_name=feature_cols,
                         free_raw_data=True)
    dval   = lgb.Dataset(X_val, label=y_val,
                         feature_name=feature_cols,
                         reference=dtrain,
                         free_raw_data=True)

    # liberar los arrays numpy ya que lgb los tiene copiados
    del X_tr, X_val
    gc.collect()

    booster = lgb.train(
        LGB_PARAMS,
        dtrain,
        num_boost_round=N_ESTIMATORS,
        valid_sets=[dval],
        callbacks=[
            lgb.early_stopping(stopping_rounds=EARLY_STOPPING, verbose=False),
            lgb.log_evaluation(period=LOG_PERIOD),
        ],
    )

    val_arr      = X.iloc[idx_val].to_numpy(np.float32)
    val_pred     = booster.predict(val_arr)
    oof[idx_val] = val_pred
    rmse_fold    = np.sqrt(mean_squared_error(y_val, val_pred))

    test_preds  += booster.predict(X_test) / N_FOLDS

    models.append(booster)

    del dtrain, dval, val_arr, val_pred, y_tr, y_val
    gc.collect()

    print(f"  Fold {fold} | best iter: {booster.best_iteration:4d} | RMSE: {rmse_fold:.4f} ft")

# ── métricas globales ──────────────────────────────────────────────────────────
oof_rmse = np.sqrt(mean_squared_error(y, oof))
print("-" * 50)
print(f"OOF RMSE          : {oof_rmse:.4f} ft  ← esto es lo que mide Kaggle")
print(f"Baseline tonto    : {y.std():.4f} ft  (predecir target=0 siempre)")
print(f"Mejora vs baseline: {y.std() - oof_rmse:.4f} ft")

# ── importancia de features ────────────────────────────────────────────────────
imp = pd.DataFrame({
    "feature":    feature_cols,
    "importance": np.mean([m.feature_importance("gain") for m in models], axis=0),
}).sort_values("importance", ascending=False)

print("\nTop 20 features más importantes:")
print(imp.head(20).to_string(index=False))

# ── submission ─────────────────────────────────────────────────────────────────
test["tvt_pred"] = test["last_known_tvt"].values + test_preds
sub = test[["id", "tvt_pred"]].rename(columns={"tvt_pred": "tvt"})
sub.to_csv(SUB_PATH, index=False)

print(f"\n✓ submission.csv guardado → {SUB_PATH}")
print(f"  filas: {len(sub):,}")
print(sub.head())