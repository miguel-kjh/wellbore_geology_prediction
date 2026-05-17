"""
self_correlation.py
===================
Capa 3: Multi-Scale Self-Correlation

Compara el patrón de GR del tramo a predecir con el patrón de GR
del tramo conocido a 3 escalas (8, 15, 25 ft).

No necesita el typewell: usa solo información interna del propio pozo.
Es complementaria al PF y al Beam Search porque funciona incluso
cuando el typewell es de mala calidad.

Salida por fila:
  sc8_d      → delta TVT estimado (escala 8 ft)
  sc8_score  → calidad del match (correlación)
  sc15_d     → delta TVT estimado (escala 15 ft)
  sc15_score → calidad del match
  sc25_d     → delta TVT estimado (escala 25 ft)
  sc25_score → calidad del match
  sc_cons_d  → consenso de las 3 escalas
  sc_trust   → cuánto nos fiamos de la self-correlation
               (sube cuando hay más puntos conocidos disponibles)
  hyb_d      → mezcla entre beam_ref y sc15 ponderada por sc_trust
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def multi_scale_sc(
    kgr: np.ndarray,
    ktvt: np.ndarray,
    hgr: np.ndarray,
    hws=(8, 15, 25),
    stride: int = 3,
):
    """
    Correlación normalizada cruzada entre ventanas del tramo conocido
    y ventanas del tramo a predecir.

    Parámetros
    ----------
    kgr    : GR del tramo conocido
    ktvt   : TVT del tramo conocido (usado para etiquetar los matches)
    hgr    : GR del tramo a predecir
    hws    : semi-ventanas a usar (en filas)
    stride : cada cuántas posiciones muestrea el tramo conocido

    Devuelve
    --------
    Lista de (tvt_estimado, score) para cada escala.
    """
    fallback = float(ktvt[-1]) if len(ktvt) > 0 else 0.0
    nh = len(hgr); nk = len(kgr)
    results = []

    # suavizar una vez, compartir entre escalas
    kg_sm = (pd.Series(kgr).rolling(5, center=True, min_periods=1)
             .mean().to_numpy(np.float32))
    hg_sm = (pd.Series(hgr).rolling(5, center=True, min_periods=1)
             .mean().to_numpy(np.float32))

    max_hw  = max(hws)
    max_win = 2 * max_hw + 1
    _hp_max = np.pad(hg_sm, max_hw, mode="edge")

    if nh > 0 and nk >= max_win + 1:
        _H_max = _hp_max[np.arange(nh)[:, None] + np.arange(max_win)[None, :]].astype(np.float32)
    else:
        _H_max = None

    for hw_sc in hws:
        win = 2 * hw_sc + 1
        if nk < win + 1 or nh == 0:
            results.append((np.full(nh, fallback, np.float32),
                            np.zeros(nh, np.float32)))
            continue

        sts = np.arange(0, nk - win + 1, stride, dtype=np.int32)
        if len(sts) == 0:
            results.append((np.full(nh, fallback, np.float32),
                            np.zeros(nh, np.float32)))
            continue

        # matriz Hankel del tramo conocido (cada fila es una ventana)
        idx_mat = sts[:, None] + np.arange(win, dtype=np.int32)[None, :]
        C  = kg_sm[idx_mat].astype(np.float32)
        mu = C.mean(1, keepdims=True); sd = C.std(1, keepdims=True) + 1e-6
        Cn = (C - mu) / sd

        # matriz Hankel del tramo a predecir
        if _H_max is not None and hw_sc == max_hw:
            H = _H_max
        else:
            pad_h = hw_sc
            hp = np.pad(hg_sm, pad_h, mode="edge")
            H  = hp[np.arange(nh)[:, None] + np.arange(win)[None, :]].astype(np.float32)

        mu_h = H.mean(1, keepdims=True); sd_h = H.std(1, keepdims=True) + 1e-6
        Hn   = (H - mu_h) / sd_h

        # correlación cruzada normalizada (nh × ns) via matmul
        ncc   = np.dot(Hn, Cn.T) / win
        best  = ncc.argmax(1)
        score = ncc.max(1).astype(np.float32)
        ctrs  = np.clip(sts[best] + hw_sc, 0, nk - 1)
        results.append((ktvt[ctrs].astype(np.float32), score))

    return results


# ── clase principal ────────────────────────────────────────────────────────────

class SelfCorrelationLayer:
    """
    Capa 3: Multi-Scale Self-Correlation.
    No necesita fit(), cada pozo se procesa de forma independiente.
    """

    def fit(self, train_wells: list) -> None:
        pass

    def transform(self, hw: pd.DataFrame, tw: pd.DataFrame, meta: dict) -> dict:
        """
        Parámetros
        ----------
        hw   : DataFrame completo del pozo horizontal
        tw   : no se usa en esta capa (la correlación es interna)
        meta : dict con last_tvt, beam_ref (opcional, para hyb_d)

        Devuelve
        --------
        dict con arrays de longitud = número de filas de evaluación
        """
        last_tvt = float(meta["last_tvt"])

        kn = hw[hw["TVT_input"].notna()]
        ev = hw[hw["TVT_input"].isna()]

        kgr  = kn["GR"].interpolate(limit_direction="both").fillna(0).to_numpy(np.float32)
        ktvt = kn["TVT_input"].to_numpy(np.float32)
        hgr  = ev["GR"].interpolate(limit_direction="both").fillna(0).to_numpy(np.float32)

        sc_results  = multi_scale_sc(kgr, ktvt, hgr, hws=(8, 15, 25), stride=3)
        sc8,  sc8s  = sc_results[0]
        sc15, sc15s = sc_results[1]
        sc25, sc25s = sc_results[2]

        sc_consensus = ((sc8 + sc15 + sc25) * (1.0 / 3.0)).astype(np.float32)

        # cuánto nos fiamos: sube con el número de puntos conocidos (máx 0.6)
        sc_trust = float(np.clip(len(kn) / 200.0, 0.0, 0.6))

        feats = {
            "sc8_d":     (sc8  - np.float32(last_tvt)),
            "sc8_score":  sc8s,
            "sc15_d":    (sc15 - np.float32(last_tvt)),
            "sc15_score": sc15s,
            "sc25_d":    (sc25 - np.float32(last_tvt)),
            "sc25_score": sc25s,
            "sc_cons_d": (sc_consensus - np.float32(last_tvt)),
            "sc_trust":  np.full(len(ev), np.float32(sc_trust), np.float32),
            # guardar sc15 para que BeamSearch pueda calcular hyb_d en build_dataset
            "_sc15":     sc15,
        }

        # hyb_d: mezcla beam_ref y sc15 ponderada por sc_trust
        if "beam_ref" in meta:
            beam_ref = meta["beam_ref"]
            hyb_ref  = ((1 - sc_trust) * beam_ref + sc_trust * sc15).astype(np.float32)
            feats["hyb_d"] = (hyb_ref - np.float32(last_tvt)).astype(np.float32)

        return feats
