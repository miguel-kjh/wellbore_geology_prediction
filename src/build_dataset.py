"""
build_dataset.py
================
Procesa todos los pozos de train y test y genera:
  - data/processed/train.csv  → una fila por metro a predecir, con target = residuo
  - data/processed/test.csv   → mismas features sin target, listo para submission

Uso:
    python build_dataset.py

Estructura esperada de entrada:
    data/raw/train/{id}__horizontal_well.csv
    data/raw/train/{id}__typewell.csv
    data/raw/test/{id}__horizontal_well.csv
    data/raw/test/{id}__typewell.csv

Columnas de salida (train y test comparten las mismas excepto el target):

  IDENTIFICACIÓN
    id                  → {well_id}_{row_index}  (formato submission)
    well_id             → hash de 8 chars del pozo

  POSICIÓN ABSOLUTA
    MD                  → profundidad medida en ese punto (ft)
    X, Y, Z             → coordenadas 3D de la broca

  ANCLA (último TVT conocido antes del corte)
    last_known_tvt      → TVT en el último punto con TVT_input no nulo
    last_known_md       → MD en ese mismo punto
    last_known_z        → Z en ese mismo punto
    last_known_gr       → GR en ese mismo punto

  DISTANCIA AL PUNTO DE CORTE
    rows_from_ps        → cuántas filas llevamos desde el corte
    md_from_ps          → cuántos ft de MD desde el corte
    z_from_ps           → cuánto ha cambiado Z desde el corte

  TENDENCIA DEL TRAMO CONOCIDO
    slope_tvt_md        → pendiente TVT vs MD en los últimos 200 puntos conocidos
    slope_tvt_md_50     → pendiente TVT vs MD en los últimos 50 puntos (más reciente)
    slope_tvt_md_20     → pendiente TVT vs MD en los últimos 20 puntos (muy reciente)
    known_tvt_std       → desviación típica del TVT en el tramo conocido
    known_gr_mean       → media del GR en el tramo conocido
    known_gr_std        → desviación típica del GR en el tramo conocido

  SENSOR GR EN EL PUNTO ACTUAL
    GR                  → lectura raw (puede ser NaN)
    gr_roll_mean_11     → media móvil ventana 11 filas (~11 ft)
    gr_roll_mean_51     → media móvil ventana 51 filas (~51 ft)
    gr_roll_mean_151    → media móvil ventana 151 filas (~151 ft)
    gr_roll_std_51      → std móvil ventana 51 filas
    gr_diff_1           → diferencia GR entre filas consecutivas
    gr_diff_10          → diferencia GR entre filas separadas 10 posiciones
    gr_missing          → 1 si GR es NaN en esta fila, 0 si no

  CORRELACIÓN CON EL TYPEWELL (features originales)
    tw_gr_at_last_tvt   → GR del typewell en la posición TVT del ancla
    tw_gr_at_baseline   → GR del typewell asumiendo TVT = last_known_tvt (sin cambio)
    gr_minus_tw         → GR actual - tw_gr_at_baseline
    tw_tvt_range        → rango de TVT cubierto por el typewell
    pfx_gr_tw_rmse      → RMSE entre GR del pozo y GR typewell en tramo conocido

  ── FEATURES NUEVAS (EDA) ──────────────────────────────────────────────────

  GRADIENTE LOCAL DEL TYPEWELL (pregunta 5 del EDA — reformulado)
    tw_grad_delta_w11   → delta TVT estimado usando GR de ventana 11 ft
    tw_grad_delta_w51   → delta TVT estimado usando GR de ventana 51 ft
    tw_grad_delta_w151  → delta TVT estimado usando GR de ventana 151 ft
    tw_grad_conf_w11/51/151 → |gradiente| del typewell (fiabilidad de la estimación)
    tw_grad_delta_weighted  → promedio ponderado por confianza de los 3 deltas

  DETECCIÓN DE DERIVA SISTEMÁTICA (pregunta 3 del EDA)
    pfx_gr_tw_bias      → sesgo medio (GR pozo - GR typewell) en tramo conocido
    pfx_gr_tw_trend     → tendencia del sesgo a lo largo del tramo conocido
    pfx_last50_gr_bias  → sesgo GR-typewell solo en los últimos 50 puntos conocidos

  TARGET (solo en train.csv)
    tvt                 → TVT absoluto en esta fila (verdad del geólogo)
    residual            → tvt - last_known_tvt  ← esto es lo que predice el modelo
"""

from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd

# ── rutas ──────────────────────────────────────────────────────────────────────
RAW_TRAIN = Path("data/raw/train")
RAW_TEST  = Path("data/raw/test")
OUT_DIR   = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── helpers ────────────────────────────────────────────────────────────────────
def well_id(path: Path) -> str:
    return path.name.split("__")[0]


def robust_slope(x: np.ndarray, y: np.ndarray, default: float = 0.0) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 2 or np.nanstd(x[m]) < 1e-6:
        return default
    return float(np.polyfit(x[m], y[m], 1)[0])


def safe_interp(x: np.ndarray, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    m = np.isfinite(xp) & np.isfinite(fp)
    if m.sum() < 2:
        return np.full_like(x, np.nan, dtype=np.float64)
    order = np.argsort(xp[m])
    return np.interp(x, xp[m][order], fp[m][order], left=np.nan, right=np.nan)


def load_typewell(wid: str, base: Path) -> pd.DataFrame:
    p = base / f"{wid}__typewell.csv"
    if p.exists():
        return pd.read_csv(p)
    return pd.DataFrame({"TVT": [], "GR": []})


def tw_gradient_delta(
    gr_current: float,
    tw_tvt: np.ndarray,
    tw_gr: np.ndarray,
    anchor_tvt: float,
    half_window: float = 15.0,
    max_delta: float = 40.0,
) -> tuple[float, float]:
    """
    Estima cuánto hay que moverse en TVT para que el GR actual encaje
    con el typewell, usando el gradiente local del typewell en el ancla.

    Si el GR actual es 80 y el typewell en anchor_tvt tiene GR 60 con
    pendiente +2 GR/ft, entonces hay que moverse +10 ft: (80-60)/2 = +10.

    Devuelve (delta_tvt, |gradiente|).
    Si el gradiente es ~0 (zona plana), delta=0 y confidence=0.
    """
    if not np.isfinite(gr_current):
        return 0.0, 0.0

    tvt_lo = anchor_tvt - half_window
    tvt_hi = anchor_tvt + half_window
    gr_anchor = float(safe_interp(np.array([anchor_tvt]), tw_tvt, tw_gr)[0])
    gr_lo     = float(safe_interp(np.array([tvt_lo]),     tw_tvt, tw_gr)[0])
    gr_hi     = float(safe_interp(np.array([tvt_hi]),     tw_tvt, tw_gr)[0])

    if not np.isfinite(gr_anchor) or not np.isfinite(gr_lo) or not np.isfinite(gr_hi):
        return 0.0, 0.0

    gradient   = (gr_hi - gr_lo) / (2.0 * half_window)
    confidence = abs(gradient)

    if confidence < 0.05:
        return 0.0, confidence

    delta = float(np.clip((gr_current - gr_anchor) / gradient, -max_delta, max_delta))
    return delta, confidence


# ── función principal por pozo ─────────────────────────────────────────────────
def process_well(hw_path: Path, base_dir: Path, split: str) -> pd.DataFrame:
    wid = well_id(hw_path)
    h   = pd.read_csv(hw_path)
    tw  = load_typewell(wid, base_dir)

    h["row_index"] = np.arange(len(h), dtype=np.int64)

    # filas a predecir
    if split == "train":
        mask_pred = h["TVT_input"].isna() & h["TVT"].notna()
    else:
        mask_pred = h["TVT_input"].isna()

    sel = h.index[mask_pred].to_numpy(np.int64)
    if len(sel) == 0:
        return pd.DataFrame()

    # tramo conocido
    known = h[h["TVT_input"].notna()].copy()
    if len(known) == 0:
        return pd.DataFrame()

    last     = known.iloc[-1]
    last_tvt = float(last["TVT_input"])
    last_md  = float(last["MD"])
    last_z   = float(last["Z"])
    last_gr  = float(last["GR"]) if "GR" in last.index else np.nan
    ps_idx   = int(sel[0])

    # pendientes a 3 escalas temporales
    rec200 = known.tail(min(200, len(known)))
    rec50  = known.tail(min(50,  len(known)))
    rec20  = known.tail(min(20,  len(known)))
    slope_200 = robust_slope(rec200["MD"].to_numpy(), rec200["TVT_input"].to_numpy())
    slope_50  = robust_slope(rec50["MD"].to_numpy(),  rec50["TVT_input"].to_numpy())
    slope_20  = robust_slope(rec20["MD"].to_numpy(),  rec20["TVT_input"].to_numpy())

    known_tvt_std = float(known["TVT_input"].std())
    known_gr_mean = float(known["GR"].mean()) if "GR" in known.columns else np.nan
    known_gr_std  = float(known["GR"].std())  if "GR" in known.columns else np.nan

    # dataframe de salida
    cur = h.loc[sel, ["MD", "X", "Y", "Z", "GR", "row_index"]].copy()
    cur["well_id"] = wid
    cur["id"]      = wid + "_" + cur["row_index"].astype(str)

    cur["last_known_tvt"]  = last_tvt
    cur["last_known_md"]   = last_md
    cur["last_known_z"]    = last_z
    cur["last_known_gr"]   = last_gr

    cur["rows_from_ps"]    = cur["row_index"] - ps_idx
    cur["md_from_ps"]      = cur["MD"] - last_md
    cur["z_from_ps"]       = cur["Z"] - last_z

    cur["slope_tvt_md"]    = slope_200
    cur["slope_tvt_md_50"] = slope_50
    cur["slope_tvt_md_20"] = slope_20
    cur["known_tvt_std"]   = known_tvt_std
    cur["known_gr_mean"]   = known_gr_mean
    cur["known_gr_std"]    = known_gr_std

    # features de GR
    grf = h["GR"].astype(float).interpolate(limit_direction="both")
    cur["gr_missing"] = cur["GR"].isna().astype(np.int8)
    for w in [11, 51, 151]:
        roll = grf.rolling(w, center=True, min_periods=max(2, w // 5))
        cur[f"gr_roll_mean_{w}"] = roll.mean().iloc[sel].to_numpy()
    cur["gr_roll_std_51"] = grf.rolling(51, center=True, min_periods=5).std().iloc[sel].to_numpy()
    cur["gr_diff_1"]      = grf.diff(1).iloc[sel].to_numpy()
    cur["gr_diff_10"]     = grf.diff(10).iloc[sel].to_numpy()

    # features del typewell
    has_tw = {"TVT", "GR"}.issubset(tw.columns) and len(tw) > 1
    if has_tw:
        twt = tw["TVT"].astype(float).to_numpy()
        twg = tw["GR"].astype(float).to_numpy()

        cur["tw_tvt_range"]      = float(twt.max() - twt.min())
        cur["tw_gr_at_last_tvt"] = safe_interp(np.array([last_tvt]), twt, twg)[0]
        cur["tw_gr_at_baseline"] = safe_interp(np.full(len(sel), last_tvt), twt, twg)
        cur["gr_minus_tw"]       = cur["GR"] - cur["tw_gr_at_baseline"]

        # sesgo y tendencia del tramo conocido vs typewell
        if len(known) > 0:
            kg   = safe_interp(known["TVT_input"].to_numpy(), twt, twg)
            diff = known["GR"].to_numpy() - kg
            diff_f = diff[np.isfinite(diff)]

            cur["pfx_gr_tw_rmse"] = float(np.sqrt(np.mean(diff_f ** 2))) if len(diff_f) else np.nan
            cur["pfx_gr_tw_bias"] = float(np.nanmean(diff_f))            if len(diff_f) else np.nan

            if len(diff_f) >= 10:
                cur["pfx_gr_tw_trend"] = robust_slope(
                    np.arange(len(diff_f), dtype=np.float64), diff_f
                )
            else:
                cur["pfx_gr_tw_trend"] = np.nan

            last50 = known.tail(50)
            kg50   = safe_interp(last50["TVT_input"].to_numpy(), twt, twg)
            diff50 = last50["GR"].to_numpy() - kg50
            diff50_f = diff50[np.isfinite(diff50)]
            cur["pfx_last50_gr_bias"] = float(np.nanmean(diff50_f)) if len(diff50_f) else np.nan
        else:
            for c in ["pfx_gr_tw_rmse", "pfx_gr_tw_bias",
                      "pfx_gr_tw_trend", "pfx_last50_gr_bias"]:
                cur[c] = np.nan

        # gradiente local del typewell → estimación de desplazamiento
        #
        # FIX clave: en vez de anclar siempre al last_known_tvt original,
        # usamos un ancla móvil que sigue la tendencia del pozo:
        #   anchor_tvt_i = last_known_tvt + slope * md_from_ps_i
        # Así comparamos el GR actual contra el punto del typewell donde
        # probablemente ESTÁ la broca ahora, no donde estaba al principio.
        #
        # Ejemplo: si llevamos 500 ft desde el corte con slope=0.08,
        # el ancla se desplaza a last_known_tvt + 40 ft en vez de quedarse fija.

        md_from_ps_arr = cur["md_from_ps"].to_numpy(dtype=np.float64)
        # ancla móvil basada en pendiente reciente (slope_50 más reactivo que slope_200)
        anchor_arr = last_tvt + slope_50 * md_from_ps_arr

        for w, hw in [(11, 15.0), (51, 20.0), (151, 30.0)]:
            gr_col  = f"gr_roll_mean_{w}"
            gr_vals = cur[gr_col].to_numpy(dtype=np.float64)
            deltas      = np.zeros(len(sel))
            confidences = np.zeros(len(sel))
            for j, (gr_val, anc) in enumerate(zip(gr_vals, anchor_arr)):
                d, c = tw_gradient_delta(gr_val, twt, twg, anchor_tvt=anc,
                                         half_window=hw, max_delta=40.0)
                deltas[j]      = d
                confidences[j] = c
            cur[f"tw_grad_delta_w{w}"]  = deltas
            cur[f"tw_grad_conf_w{w}"]   = confidences

        # delta ponderado por confianza
        d11  = cur["tw_grad_delta_w11"].to_numpy()
        d51  = cur["tw_grad_delta_w51"].to_numpy()
        d151 = cur["tw_grad_delta_w151"].to_numpy()
        c11  = cur["tw_grad_conf_w11"].to_numpy()
        c51  = cur["tw_grad_conf_w51"].to_numpy()
        c151 = cur["tw_grad_conf_w151"].to_numpy()
        total_conf = c11 + c51 + c151 + 1e-9
        cur["tw_grad_delta_weighted"] = (d11*c11 + d51*c51 + d151*c151) / total_conf

        # TVT absoluto estimado por el gradiente (ancla móvil + delta)
        # esta es la predicción directa del typewell: dónde creemos que estamos
        cur["tw_grad_tvt_est"] = anchor_arr + cur["tw_grad_delta_weighted"].to_numpy()
        cur["tw_grad_tvt_est_d"] = cur["tw_grad_tvt_est"] - last_tvt

    else:
        for c in ["tw_tvt_range", "tw_gr_at_last_tvt", "tw_gr_at_baseline",
                  "gr_minus_tw", "pfx_gr_tw_rmse", "pfx_gr_tw_bias",
                  "pfx_gr_tw_trend", "pfx_last50_gr_bias",
                  "tw_grad_delta_w11", "tw_grad_delta_w51", "tw_grad_delta_w151",
                  "tw_grad_conf_w11",  "tw_grad_conf_w51",  "tw_grad_conf_w151",
                  "tw_grad_delta_weighted",
                  "tw_grad_tvt_est", "tw_grad_tvt_est_d"]:
            cur[c] = np.nan

    # target (solo train)
    if split == "train":
        cur["tvt"]      = h.loc[sel, "TVT"].to_numpy()
        cur["residual"] = cur["tvt"] - last_tvt

    return cur.reset_index(drop=True)


# ── procesar todos los pozos ───────────────────────────────────────────────────
def build_split(raw_dir: Path, split: str) -> pd.DataFrame:
    paths = sorted(raw_dir.glob("*__horizontal_well.csv"))
    print(f"\n→ Procesando {len(paths)} pozos de {split}...")
    parts = []
    for i, p in enumerate(paths, 1):
        df = process_well(p, raw_dir, split)
        if not df.empty:
            parts.append(df)
        if i % 50 == 0 or i == len(paths):
            print(f"  {i}/{len(paths)} pozos procesados")
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    # TRAIN
    train = build_split(RAW_TRAIN, "train")
    out_train = OUT_DIR / "train.csv"
    train.to_csv(out_train, index=False)
    print(f"\n✓ train.csv guardado → {out_train}")
    print(f"  filas: {len(train):,}  |  pozos: {train['well_id'].nunique()}")
    print(f"  columnas ({len(train.columns)}): {list(train.columns)}")
    print(f"  residual — media: {train['residual'].mean():.2f}  "
          f"std: {train['residual'].std():.2f}  "
          f"min: {train['residual'].min():.2f}  max: {train['residual'].max():.2f}")

    # TEST
    test = build_split(RAW_TEST, "test")
    out_test = OUT_DIR / "test.csv"
    test.to_csv(out_test, index=False)
    print(f"\n✓ test.csv guardado → {out_test}")
    print(f"  filas: {len(test):,}  |  pozos: {test['well_id'].nunique()}")
    print(f"  columnas ({len(test.columns)}): {list(test.columns)}")