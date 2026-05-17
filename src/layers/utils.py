"""
utils.py
========
Funciones utilitarias compartidas por todas las capas.
Extraídas directamente del notebook original sin modificar.
"""
import numpy as np
import pandas as pd


def safe_interp(x, xp, fp):
    """Interpolación lineal robusta ignorando NaNs."""
    xp = np.asarray(xp, float); fp = np.asarray(fp, float)
    m = np.isfinite(xp) & np.isfinite(fp)
    if m.sum() < 2:
        return np.full(len(np.asarray(x)), np.nan)
    o = np.argsort(xp[m])
    return np.interp(np.asarray(x, float), xp[m][o], fp[m][o],
                     left=np.nan, right=np.nan)


def robust_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Pendiente de regresión lineal ignorando NaNs."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 2 or np.std(x[m]) < 1e-6:
        return 0.0
    return float(np.polyfit(x[m], y[m], 1)[0])


def nn_idx(arr: np.ndarray, v: float) -> int:
    """Índice del elemento más cercano a v en arr (asume arr ordenado)."""
    i = int(np.searchsorted(arr, v, "left"))
    n = len(arr)
    if i >= n:
        return n - 1
    if i > 0 and abs(arr[i - 1] - v) <= abs(arr[i] - v):
        return i - 1
    return i


def affine_cal(kgr: np.ndarray, tw_at_k: np.ndarray, min_pts: int = 20):
    """
    Calibración afín entre GR del pozo y GR del typewell en el tramo conocido.
    Devuelve (a, b) tal que GR_pozo ≈ a * GR_typewell + b.
    Permite corregir diferencias sistemáticas de escala y sesgo entre pozos.
    """
    v = np.isfinite(kgr) & np.isfinite(tw_at_k)
    if v.sum() < min_pts or np.std(tw_at_k[v]) < 1e-6:
        bias = float(np.nanmean(kgr) - np.nanmean(tw_at_k)) if v.any() else 0.0
        return 1.0, bias
    a, b = np.polyfit(tw_at_k[v], kgr[v], 1)
    return float(a), float(b)


def wls_b_well(ktvt: np.ndarray, kz: np.ndarray, form_kn_col: np.ndarray,
               decay: float = 0.02) -> float:
    """
    Constante b_well de la fórmula TVT = formación - Z + b_well.
    Estimada con mínimos cuadrados ponderados dando más peso a los puntos
    más recientes (los que están más cerca del punto de corte).
    """
    n = len(ktvt)
    if n < 3:
        return float(np.median(ktvt + kz - form_kn_col))
    w = np.exp(decay * np.arange(n, dtype=np.float64))
    w /= w.sum()
    return float(np.dot(w, ktvt + kz - form_kn_col))


def _rolling_std_cumsum(a: np.ndarray, w: int) -> np.ndarray:
    """Std móvil usando pandas rolling (más rápido que implementación manual)."""
    s = pd.Series(a.astype(np.float64))
    return s.rolling(w, center=True, min_periods=1).std().fillna(0.0).to_numpy(np.float32)


def _build_gr_rolls(gr_vals: np.ndarray, ev_iloc: np.ndarray) -> dict:
    """
    Calcula todas las features rolling de GR para las filas de evaluación.
    Ventanas: 5, 21, 51, 101 ft.
    Lags/leads: 1, 5, 15, 30 filas.
    Derivadas: diff1, diff2.
    """
    s = pd.Series(gr_vals.astype(np.float64))
    out = {}
    for w in (5, 21, 51, 101):
        rm = s.rolling(w, center=True, min_periods=1)
        out[f"grm{w}"] = rm.mean().to_numpy(np.float32)[ev_iloc]
        out[f"grs{w}"] = rm.std().fillna(0.0).to_numpy(np.float32)[ev_iloc]
    for lag in (1, 5, 15, 30):
        out[f"glag{lag}"]  = s.shift(lag).bfill().to_numpy(np.float32)[ev_iloc]
        out[f"glead{lag}"] = s.shift(-lag).ffill().to_numpy(np.float32)[ev_iloc]
    out["gr_d1"] = s.diff().fillna(0.0).to_numpy(np.float32)[ev_iloc]
    out["gr_d2"] = s.diff().diff().fillna(0.0).to_numpy(np.float32)[ev_iloc]
    return out


def gr_envelope(gr: np.ndarray, w: int = 21) -> np.ndarray:
    """Envolvente superior del GR (máximo móvil). Captura picos de arcilla."""
    return (pd.Series(gr).rolling(w, center=True, min_periods=1)
            .max().to_numpy(np.float32))


def gr_energy(gr: np.ndarray, w: int = 21) -> np.ndarray:
    """Energía RMS del GR en ventana móvil. Captura variabilidad local."""
    sq = gr.astype(np.float64) ** 2
    return np.sqrt(
        pd.Series(sq).rolling(w, center=True, min_periods=1)
        .mean().to_numpy().clip(0)
    ).astype(np.float32)
