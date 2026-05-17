"""
particle_filter.py
==================
Capa 1: Particle Filter

Genera dos estimaciones de TVT usando filtros de partículas:
  - pf_ancc : usa la fórmula física TVT = ANCC - Z + b_well
  - pf_z    : usa la derivada de Z para modelar el movimiento

Salida por fila:
  pf_ancc        → estimación de TVT del PF basado en ANCC
  pf_ancc_std    → incertidumbre (std de las partículas)
  pf_ancc_delta  → pf_ancc - last_known_tvt
  pf_z           → estimación de TVT del PF basado en Z
  pf_z_delta     → pf_z - last_known_tvt
  pf_vs_z        → diferencia entre los dos PFs (señal de discrepancia)
  pf_std_trend   → tendencia de la incertidumbre a lo largo del pozo
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

from .constants import (
    PF_N, ANCC_N,
    PF_MOM, PF_VN, PF_PN,
    PF_GR_SIG_MIN, PF_GR_SIG_MAX, PF_GR_SIG_DEF,
    PF_INIT_V_STD, PF_INIT_SPR, PF_RESAMP,
    PF_ROUGH_P, PF_ROUGH_V, PF_GR_WIN, PF_GR_WT,
    ANCC_ALPHA, ANCC_RN, ANCC_PN,
    ANCC_IR, ANCC_IS, ANCC_RP, ANCC_RR,
)

# ── intento de importar numba (opcional) ──────────────────────────────────────
try:
    from numba import njit as _njit
    _NUMBA = True
except ImportError:
    def _njit(*a, **kw):
        def _wrap(f): return f
        return _wrap
    _NUMBA = False


# ── helpers internos (extraídos del notebook) ─────────────────────────────────

def _cal_gr_sigma(hw: pd.DataFrame, tw_tvt: np.ndarray, tw_gr: np.ndarray) -> float:
    """
    Calibra la sigma del modelo de observación GR.
    Mide cuánto difiere el GR del pozo del GR del typewell en el tramo conocido.
    Si la diferencia es grande, el PF es menos exigente con el match de GR.
    """
    kn = hw[hw["TVT_input"].notna() & hw["GR"].notna()]
    if len(kn) < 20:
        return PF_GR_SIG_DEF
    ex = np.interp(kn["TVT_input"].values, tw_tvt, tw_gr)
    return float(np.clip(np.std(kn["GR"].values - ex),
                         PF_GR_SIG_MIN, PF_GR_SIG_MAX))


def _z_beta(hw: pd.DataFrame):
    """
    Estima la relación lineal entre la derivada de Z y la derivada de TVT
    en el tramo conocido. Devuelve (beta, intercept, sigma).
    El PF de Z usa esto para modelar cuánto cambia el TVT cuando cambia Z.
    """
    kn = hw[hw["TVT_input"].notna()]
    if len(kn) < 30:
        return -1.0, 0.0, 0.1
    dz   = np.diff(kn["Z"].values)
    dtvt = np.diff(kn["TVT_input"].values)
    dmd  = np.diff(kn["MD"].values)
    m    = dmd > 0
    if m.sum() < 10:
        return -1.0, 0.0, 0.1
    vz = dz[m] / dmd[m]; vt = dtvt[m] / dmd[m]
    A  = np.column_stack([vz, np.ones_like(vz)])
    c, _, _, _ = np.linalg.lstsq(A, vt, rcond=None)
    return float(c[0]), float(c[1]), max(float(np.std(vt - (c[0] * vz + c[1]))), 0.001)


def _init_v(hw: pd.DataFrame) -> float:
    """
    Velocidad inicial de TVT (ft de TVT por ft de MD).
    Estimada sobre los últimos 20 puntos conocidos.
    """
    kn = hw[hw["TVT_input"].notna()]
    if len(kn) < 10:
        return 0.0
    tail = kn.tail(20)
    dtvt = np.diff(tail["TVT_input"].values)
    dmd  = np.diff(tail["MD"].values)
    m    = dmd > 0
    return 0.0 if m.sum() < 3 else float(np.median(dtvt[m] / dmd[m]))


def run_pf_ancc(hw: pd.DataFrame, tw_tvt: np.ndarray, tw_gr: np.ndarray,
                N: int = ANCC_N):
    """
    Particle filter basado en la fórmula ANCC.

    Estado de cada partícula: ANCC (la profundidad de la formación).
    De ahí se obtiene TVT = ANCC - Z.

    El estado evoluciona suavemente (ANCC_ALPHA ≈ 1) y se actualiza
    cuando el GR del sensor coincide con lo que predice el typewell
    para esa posición de TVT.

    Devuelve: (tvt_estimado, std_estimado) para cada fila de evaluación.
    """
    tmin, tmax = float(tw_tvt.min()), float(tw_tvt.max())
    gs  = _cal_gr_sigma(hw, tw_tvt, tw_gr)
    kn  = hw[hw["TVT_input"].notna()]
    ev  = hw[hw["TVT_input"].isna()]
    if len(ev) == 0:
        return np.array([], np.float32), np.array([], np.float32)

    # inicializar desde el último punto conocido
    ls   = float(kn["TVT_input"].iloc[-1] + kn["Z"].iloc[-1])
    tail = kn.tail(30)
    dt   = np.diff(tail["TVT_input"].values)
    dz   = np.diff(tail["Z"].values)
    dm   = np.diff(tail["MD"].values)
    m    = dm > 0
    ir   = float(np.median((dt + dz)[m] / dm[m])) if m.sum() >= 3 else 0.0

    pos  = (ls + np.random.normal(0, ANCC_IS, N)).astype(np.float64)
    rate = (ir  + np.random.normal(0, ANCC_IR, N)).astype(np.float64)
    w    = np.full(N, 1.0 / N, np.float64)

    md_v = ev["MD"].to_numpy(np.float32)
    z_v  = ev["Z"].to_numpy(np.float32)
    gr_v = ev["GR"].to_numpy(np.float32)

    pm    = float(kn["MD"].iloc[-1])
    pts_l = np.empty(len(ev))
    std_l = np.empty(len(ev))

    for i in range(len(ev)):
        dm_s = max(md_v[i] - pm, 1.0)
        rate = ANCC_ALPHA * rate + np.random.normal(0, ANCC_RN, N)
        pos  = pos + rate * dm_s + np.random.normal(0, ANCC_PN, N)
        tvt_e = np.clip(pos - z_v[i], tmin - 50, tmax + 50)
        pos   = tvt_e + z_v[i]
        if not np.isnan(gr_v[i]):
            eg  = np.interp(tvt_e, tw_tvt, tw_gr)
            lk  = np.exp(-0.5 * ((gr_v[i] - eg) / gs) ** 2)
            lk  = np.maximum(lk, 1e-300); w *= lk
            ws  = w.sum(); w = (w / ws) if ws > 0 else np.full(N, 1.0 / N)
        # resamplear si ESS cae por debajo del umbral
        ne = 1.0 / np.sum(w ** 2)
        if ne < PF_RESAMP * N:
            cum = np.cumsum(w); u = (np.arange(N) + np.random.uniform()) / N
            ix  = np.searchsorted(cum, u)
            pos = pos[ix]; rate = rate[ix]; w[:] = 1.0 / N
            pos  += np.random.normal(0, ANCC_RP, N)
            rate += np.random.normal(0, ANCC_RR, N)
        tv = float(np.average(pos - z_v[i], weights=w))
        pts_l[i] = tv
        std_l[i] = np.sqrt(np.average((pos - z_v[i] - tv) ** 2, weights=w))
        pm = md_v[i]

    return pts_l.astype(np.float32), std_l.astype(np.float32)


def run_pf_z(hw: pd.DataFrame, tw_tvt: np.ndarray, tw_gr: np.ndarray,
             N: int = PF_N):
    """
    Particle filter basado en la derivada de Z.

    Estado de cada partícula: (posición TVT, velocidad TVT/MD).
    La velocidad se modela como función lineal de dZ/dMD
    (relación aprendida en el tramo conocido con _z_beta).

    Más robusto que run_pf_ancc cuando la imputación de ANCC es mala.

    Devuelve: (tvt_estimado, std_estimado) para cada fila de evaluación.
    """
    tw_s = (pd.Series(tw_gr).rolling(PF_GR_WIN, center=True, min_periods=1)
            .mean().to_numpy(np.float32))
    tmin, tmax = float(tw_tvt.min()), float(tw_tvt.max())
    gs = _cal_gr_sigma(hw, tw_tvt, tw_gr)
    beta, icpt, zsig = _z_beta(hw)
    kn = hw[hw["TVT_input"].notna()]
    ev = hw[hw["TVT_input"].isna()]
    if len(ev) == 0:
        return np.array([], np.float32), np.array([], np.float32)

    gr_sm_full = (hw["GR"].rolling(PF_GR_WIN, center=True, min_periods=1)
                  .mean().to_numpy(np.float32))
    ev_locs   = [hw.index.get_loc(idx) for idx in ev.index]
    gr_sm_ev  = gr_sm_full[ev_locs].astype(np.float32)

    pos  = float(kn["TVT_input"].iloc[-1]) + np.random.normal(0, PF_INIT_SPR, N).astype(np.float32)
    vel  = (_init_v(hw) + np.random.normal(0, PF_INIT_V_STD, N)).astype(np.float32)
    w    = np.full(N, 1.0 / N, np.float64)

    md_v = ev["MD"].to_numpy(np.float32)
    gr_v = ev["GR"].to_numpy(np.float32)
    z_v  = ev["Z"].to_numpy(np.float32)

    tf_p = interp1d(tw_tvt, tw_gr, bounds_error=False,
                    fill_value=(tw_gr[0], tw_gr[-1]))
    tf_s = interp1d(tw_tvt, tw_s,  bounds_error=False,
                    fill_value=(tw_s[0],  tw_s[-1]))

    pts_l = np.empty(len(ev))
    std_l = np.empty(len(ev))
    pm_py = float(kn["MD"].iloc[-1])
    pz    = float(kn["Z"].iloc[-1])

    for i, idx in enumerate(ev.index):
        dm  = max(md_v[i] - pm_py, 1.0)
        dzd = (z_v[i] - pz) / dm
        vel = PF_MOM * vel + np.random.normal(0, PF_VN, N)
        pos = pos + vel * dm + np.random.normal(0, PF_PN, N)
        pos = np.clip(pos, tmin - 50, tmax + 50)
        # actualizar pesos con GR
        if not np.isnan(gr_v[i]):
            ep = tf_p(pos)
            lp = np.exp(-0.5 * ((gr_v[i] - ep) / gs) ** 2)
            gs_sm = gr_sm_ev[i]
            if not np.isnan(gs_sm):
                es_ = tf_s(pos)
                ls  = np.exp(-0.5 * ((gs_sm - es_) / (gs * 1.5)) ** 2)
                lk  = (1 - PF_GR_WT) * lp + PF_GR_WT * ls
            else:
                lk = lp
            lk = np.maximum(lk, 1e-300); w *= lk
            ws = w.sum(); w = (w / ws) if ws > 0 else np.full(N, 1.0 / N)
        # actualizar pesos con velocidad esperada
        ve = beta * dzd + icpt; zs = max(zsig * 2.0, 0.005)
        lz = np.exp(-0.5 * ((vel - ve) / zs) ** 2)
        lz = np.maximum(lz, 1e-300); w *= lz
        ws = w.sum(); w = (w / ws) if ws > 0 else np.full(N, 1.0 / N)
        # resamplear
        ne = 1.0 / np.sum(w ** 2)
        if ne < PF_RESAMP * N:
            cum = np.cumsum(w); u = (np.arange(N) + np.random.uniform()) / N
            ix  = np.searchsorted(cum, u)
            pos = pos[ix]; vel = vel[ix]; w[:] = 1.0 / N
            pos += np.random.normal(0, PF_ROUGH_P, N)
            vel += np.random.normal(0, PF_ROUGH_V, N)
        tv = float(np.average(pos, weights=w))
        pts_l[i] = tv
        std_l[i] = np.sqrt(np.average((pos - tv) ** 2, weights=w))
        pm_py = md_v[i]; pz = z_v[i]

    return pts_l.astype(np.float32), std_l.astype(np.float32)


# ── clase principal ────────────────────────────────────────────────────────────

class ParticleFilterLayer:
    """
    Capa 1: Particle Filter.

    No necesita fit() porque no aprende de los pozos de train.
    Cada pozo se procesa de forma independiente.
    """

    def fit(self, train_wells: list) -> None:
        pass  # sin entrenamiento

    def transform(self, hw: pd.DataFrame, tw: pd.DataFrame, meta: dict) -> dict:
        """
        Parámetros
        ----------
        hw   : DataFrame completo del pozo horizontal (zonas conocida + eval)
        tw   : DataFrame del typewell con columnas TVT, GR
        meta : dict con last_tvt (último TVT conocido)

        Devuelve
        --------
        dict con arrays de longitud = número de filas de evaluación
        """
        tw_tvt = tw["TVT"].to_numpy(np.float32)
        tw_gr  = tw["GR"].to_numpy(np.float32)
        last_tvt = float(meta["last_tvt"])

        pf_a, std_a = run_pf_ancc(hw, tw_tvt, tw_gr)
        pf_z, std_z = run_pf_z(hw, tw_tvt, tw_gr)

        n = len(pf_a)
        has_z = (len(pf_z) == n) and not np.any(np.isnan(pf_z))

        return {
            "pf_ancc":       pf_a,
            "pf_ancc_std":   std_a,
            "pf_ancc_delta": (pf_a - np.float32(last_tvt)),
            "pf_z":          pf_z.astype(np.float32) if has_z else np.full(n, last_tvt, np.float32),
            "pf_z_delta":    (pf_z - np.float32(last_tvt)).astype(np.float32) if has_z else np.zeros(n, np.float32),
            "pf_vs_z":       (pf_a - pf_z.astype(np.float32)) if has_z else np.zeros(n, np.float32),
            "pf_std_trend":  (std_a - std_a[0]).astype(np.float32) if n > 0 else np.zeros(n, np.float32),
        }
