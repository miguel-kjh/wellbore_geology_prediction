"""
beam_search.py
==============
Capa 2: Beam Search

Busca la trayectoria de TVT más probable a través del typewell
usando búsqueda de haz con 7 configuraciones distintas.

Cada configuración varía:
  - bs  : tamaño del haz (cuántos caminos se mantienen activos)
  - mc  : penalización por movimiento (cuánto cuesta desplazarse)
  - es  : varianza del error de GR (cuán exigente es el match)
  - r   : radio de suavizado del GR antes de buscar

Salida por fila:
  beam_{tag}_d   → delta TVT de cada configuración (7 features)
  beam_mean_d    → media de los 7 deltas
  beam_std_d     → std entre los 7 (mide incertidumbre / desacuerdo)
  beam_med_d     → mediana de los 7
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .constants import _DELTAS, _ND
from .utils import nn_idx

# 7 configuraciones del beam search
# (beam_size, movement_cost, error_scale, smoothing_radius, tag)
BEAMS = [
    (10, 20.0, 144.0, 3, "cons"),    # conservador: penaliza mucho el movimiento
    (10,  8.0,  64.0, 3, "loose"),   # suelto: permite más movimiento
    ( 8, 35.0, 220.0, 1, "vcons"),   # muy conservador
    (10, 14.0,  90.0, 5, "sm5"),     # suavizado fuerte del GR
    (20,  4.0,  36.0, 3, "vloose"),  # muy suelto, haz amplio
    (12, 12.0, 100.0, 3, "mid"),     # intermedio
    (15, 25.0, 180.0, 2, "stiff"),   # rígido
]


def beam_search(
    gr_h: np.ndarray,
    tw_tvt: np.ndarray,
    tw_gr: np.ndarray,
    start_tvt: float,
    bs: int = 10,
    mc: float = 20.0,
    es: float = 144.0,
    r: int = 2,
) -> np.ndarray:
    """
    Búsqueda de haz sobre el typewell.

    Parámetros
    ----------
    gr_h      : señal GR del pozo horizontal (zona de evaluación)
    tw_tvt    : TVT del typewell (eje de profundidad)
    tw_gr     : GR del typewell
    start_tvt : TVT de partida (último TVT conocido)
    bs        : tamaño del haz (número de caminos activos)
    mc        : penalización por movimiento (por índice de typewell)
    es        : varianza del error GR (menor = más exigente)
    r         : radio de suavizado del GR antes de buscar

    Devuelve
    --------
    Array de TVT estimado para cada fila de evaluación.
    """
    tw_tvt = np.asarray(tw_tvt, np.float32)
    tw_gr  = np.asarray(tw_gr,  np.float32)
    T  = len(tw_tvt)
    fb = float(np.nanmean(tw_gr))

    # suavizar GR antes de buscar (reduce ruido del sensor)
    sg = pd.Series(gr_h, dtype="float32").interpolate(
        limit_direction="both").fillna(fb)
    if r > 0:
        sg = sg.rolling(r * 2 + 1, center=True, min_periods=1).mean()
    sg = sg.to_numpy(np.float32)

    si = nn_idx(tw_tvt, start_tvt)  # índice de inicio en el typewell
    ns = len(sg)

    # matrices de backtracking para reconstruir el camino ganador al final
    bps = np.empty((ns, bs), np.int32)  # padre de cada camino en cada paso
    bpb = np.empty((ns, bs), np.int32)  # posición de cada camino en cada paso

    bi  = np.full(bs, si, np.int32)     # posiciones actuales de los bs caminos
    bc  = np.zeros(bs, np.float64)      # costes acumulados

    mv = mc * np.abs(_DELTAS).astype(np.float64)  # penalización por movimiento

    _seen = np.zeros(T, dtype=np.bool_)

    for s, gv in enumerate(sg):
        # expandir cada camino con todos los movimientos posibles
        ci = np.clip(bi[:, None] + _DELTAS[None, :], 0, T - 1)  # (bs, ND)
        em = (gv - tw_gr[ci]) ** 2 / es                          # error GR
        cc = bc[:, None] + em + mv[None, :]                      # coste total

        fi  = ci.ravel()
        fc  = cc.ravel()
        fp  = np.repeat(np.arange(bs, dtype=np.int32), _ND)

        ord_ = np.argsort(fc, kind="stable")

        # mantener solo los bs mejores sin repetir posición
        _seen[:] = False
        kept = []
        for o in ord_:
            t = int(fi[o])
            if not _seen[t]:
                _seen[t] = True
                kept.append(o)
            if len(kept) == bs:
                break
        while len(kept) < bs:
            kept.append(kept[-1])
        kept_arr = np.array(kept, np.int32)

        bps[s] = fp[kept_arr]
        bpb[s] = fi[kept_arr]
        bi = fi[kept_arr].astype(np.int32)
        bc = fc[kept_arr]

    # reconstruir el camino ganador hacia atrás
    path = np.empty(ns, np.int32)
    cb   = int(np.argmin(bc))
    for s in range(ns - 1, -1, -1):
        path[s] = bpb[s, cb]
        cb      = bps[s, cb]

    return tw_tvt[path]


def run_all_beams(
    hw: pd.DataFrame,
    tw_tvt: np.ndarray,
    tw_gr: np.ndarray,
    last_tvt: float,
    gr_filled: pd.Series,
    eval_start_idx: int,
) -> dict:
    """Ejecuta las 7 configuraciones de beam search y devuelve un dict de trayectorias."""
    hgr    = gr_filled.iloc[eval_start_idx:].to_numpy(np.float32)
    n_eval = int((hw["TVT_input"].isna()).sum())
    result = {}
    for bs, mc, es, r, tag in BEAMS:
        pred = beam_search(hgr, tw_tvt, tw_gr, last_tvt, bs, mc, es, r)
        result[tag] = pred[:n_eval].astype(np.float32)
    return result


# ── clase principal ────────────────────────────────────────────────────────────

class BeamSearchLayer:
    """
    Capa 2: Beam Search.
    No necesita fit(), cada pozo se procesa de forma independiente.
    """

    def fit(self, train_wells: list) -> None:
        pass

    def transform(self, hw: pd.DataFrame, tw: pd.DataFrame, meta: dict) -> dict:
        """
        Parámetros
        ----------
        hw   : DataFrame completo del pozo horizontal
        tw   : DataFrame del typewell con columnas TVT, GR
        meta : dict con last_tvt, eval_start_idx, gr_filled

        Devuelve
        --------
        dict con arrays de longitud = número de filas de evaluación
        """
        tw_tvt   = tw["TVT"].to_numpy(np.float32)
        tw_gr    = tw["GR"].to_numpy(np.float32)
        last_tvt = float(meta["last_tvt"])

        gr_filled      = meta["gr_filled"]
        eval_start_idx = int(meta["eval_start_idx"])

        bpaths    = run_all_beams(hw, tw_tvt, tw_gr, last_tvt,
                                  gr_filled, eval_start_idx)
        beam_vals = np.stack(list(bpaths.values()), axis=1)  # (n_eval, 7)

        feats = {}
        # delta de cada configuración
        for tag, pred in bpaths.items():
            feats[f"beam_{tag}_d"] = (pred - np.float32(last_tvt)).astype(np.float32)

        # estadísticas de consenso entre las 7 configuraciones
        deltas = beam_vals - last_tvt
        feats["beam_mean_d"] = deltas.mean(1).astype(np.float32)
        feats["beam_std_d"]  = deltas.std(1).astype(np.float32)
        feats["beam_med_d"]  = np.median(deltas, axis=1).astype(np.float32)

        # referencia de consenso (media de cons y sm5, las dos más usadas)
        beam_ref = (bpaths["cons"] + bpaths["sm5"]) * 0.5
        feats["beam_ref"]   = beam_ref.astype(np.float32)
        feats["beam_ref_d"] = (beam_ref - last_tvt).astype(np.float32)

        return feats
