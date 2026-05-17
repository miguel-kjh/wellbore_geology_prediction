"""
knn_formations.py
=================
Capa 4: KNN Espacial de Formaciones

Es la única capa que necesita fit() porque aprende de los pozos de train.

Construye dos imputers:
  - FormationPlaneKNN : para cada pozo, imputa las 6 profundidades de
                        formación usando los K pozos de train más cercanos
                        en el plano horizontal (X, Y). Ajusta un plano
                        3D (función afín de X, Y) por formación.
  - DenseANCCImputer  : imputa ANCC con mayor resolución espacial,
                        usando puntos individuales del pozo en vez de
                        centroides.

Con las formaciones imputadas aplica la fórmula física:
    TVT = formación - Z + b_well

donde b_well se estima en el tramo conocido de dos formas:
  - mediana simple (b_all)
  - mínimos cuadrados ponderados dando más peso a puntos recientes (b_wls)

Salida por fila:
  ANCC, ASTNU, ... BUDA         → TVT estimado por cada formación
  ANCC_wls, ...                  → variante WLS
  tvtF_{form}_d                  → delta respecto a last_known_tvt
  tvtFw_{form}_d                 → ídem WLS
  b_{form}, bw_{form}, b50_{form}→ constantes b_well estimadas
  form_rmse_{form}               → RMSE de la fórmula en tramo conocido
  form_mean_d, form_std_d        → estadísticas de consenso entre formaciones
  dense_ancc, tvt_dense_d        → estimación con ANCC denso
  spatial_knn_dist               → distancia al vecino más cercano
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .constants import FORMATIONS
from .utils import wls_b_well, safe_interp

# ── constantes ────────────────────────────────────────────────────────────────
PLANE_K   = 10   # vecinos para imputer de plano por formación
DENSE_K   = 20   # vecinos para imputer denso de ANCC
DENSE_SPW = 60   # muestras por pozo en el imputer denso


# ── imputers (extraídos del notebook) ─────────────────────────────────────────

class FormationPlaneKNN:
    """
    Imputer de formaciones usando KNN + ajuste de plano afín.

    Para cada punto de consulta (X, Y), busca los K pozos de train
    más cercanos y ajusta un plano f(X,Y) = aX + bY + c para cada
    formación. Más preciso que el promedio simple porque captura
    inclinaciones regionales de las formaciones.
    """

    def __init__(self, well_ids: list, data_dir: Path):
        rows = []
        for wid in well_ids:
            p = data_dir / f"{wid}__horizontal_well.csv"
            try:
                df = pd.read_csv(p, usecols=["X", "Y"] + FORMATIONS).dropna()
            except Exception:
                continue
            if len(df) == 0:
                continue
            row = {"wid": wid,
                   "x": float(df["X"].median()),
                   "y": float(df["Y"].median())}
            for c in FORMATIONS:
                row[f"{c}_m"] = float(df[c].median())
            rows.append(row)

        self.df    = pd.DataFrame(rows)
        self.wmap  = {w: i for i, w in enumerate(self.df["wid"])}
        xy         = self.df[["x", "y"]].to_numpy(np.float64)
        self.scale = np.where(xy.std(0) < 1e-3, 1.0, xy.std(0))
        self.tree  = cKDTree(xy / self.scale)
        self.xa    = self.df["x"].to_numpy(np.float64)
        self.ya    = self.df["y"].to_numpy(np.float64)
        self.fa    = self.df[[f"{c}_m" for c in FORMATIONS]].to_numpy(np.float64)
        self._fa_mean = self.fa.mean(0)

    def impute(self, xy_q: np.ndarray, self_wid=None, k: int = PLANE_K):
        """
        Imputa las 6 formaciones para cada punto de consulta.

        Parámetros
        ----------
        xy_q     : array (N, 2) con coordenadas X, Y de los puntos a imputar
        self_wid : ID del pozo actual (se excluye de los vecinos)
        k        : número de vecinos

        Devuelve
        --------
        pred     : array (N, 6) con profundidades imputadas de cada formación
        min_dist : distancia al vecino más cercano (proxy de incertidumbre)
        """
        q    = xy_q / self.scale
        nf   = min(k + 5, len(self.df))
        dist, idx = self.tree.query(q, k=nf, workers=-1)

        if self_wid in self.wmap:
            dist = np.where(idx == self.wmap[self_wid], np.inf, dist)

        if nf > k:
            ord_ = np.argpartition(dist, k - 1, axis=1)[:, :k]
            dk   = np.take_along_axis(dist, ord_, axis=1)
            ik   = np.take_along_axis(idx,  ord_, axis=1)
        else:
            dk, ik = dist, idx

        vk  = np.isfinite(dk)
        w   = np.where(vk, 1.0 / (dk + 1e-3), 0.0)

        xn = self.xa[ik]; yn = self.ya[ik]
        wx = w * xn;      wy = w * yn

        # sistema 3x3 para ajuste del plano f(X,Y) = aX + bY + c
        A = np.zeros((len(q), 3, 3), np.float64)
        A[:, 0, 0] = (wx * xn).sum(1);  A[:, 0, 1] = (wx * yn).sum(1)
        A[:, 0, 2] = wx.sum(1)
        A[:, 1, 0] = A[:, 0, 1];        A[:, 1, 1] = (wy * yn).sum(1)
        A[:, 1, 2] = wy.sum(1)
        A[:, 2, 0] = A[:, 0, 2];        A[:, 2, 1] = A[:, 1, 2]
        A[:, 2, 2] = w.sum(1)
        A[:, 0, 0] += 1e-9; A[:, 1, 1] += 1e-9; A[:, 2, 2] += 1e-9

        fn  = self.fa[ik]
        rhs = np.stack([
            (wx[:, :, None] * fn).sum(1),
            (wy[:, :, None] * fn).sum(1),
            (w[:, :, None]  * fn).sum(1),
        ], axis=1)

        try:
            coef = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            coef = np.zeros((len(q), 3, 6))
            for r in range(len(q)):
                try:
                    coef[r] = np.linalg.pinv(A[r]) @ rhs[r]
                except Exception:
                    pass

        Xq   = xy_q[:, 0]; Yq = xy_q[:, 1]
        pred = (Xq[:, None] * coef[:, 0, :]
                + Yq[:, None] * coef[:, 1, :]
                + coef[:, 2, :]).astype(np.float32)

        no_nbr = ~vk.any(1)
        pred[no_nbr] = self._fa_mean.astype(np.float32)

        min_dist = np.where(vk, dk, np.inf).min(1).astype(np.float32)
        return pred, min_dist


class DenseANCCImputer:
    """
    Imputer de ANCC de alta resolución espacial.

    En vez de usar centroides de pozos (como FormationPlaneKNN),
    usa puntos individuales a lo largo de cada pozo de train.
    Más granular pero solo para ANCC.
    """

    def __init__(self, well_ids: list, data_dir: Path, spw: int = DENSE_SPW):
        xs, ys, anccs, wids = [], [], [], []
        for wid in well_ids:
            p = data_dir / f"{wid}__horizontal_well.csv"
            try:
                df = pd.read_csv(p, usecols=["X", "Y", "ANCC"]).dropna()
            except Exception:
                continue
            if len(df) == 0:
                continue
            ix = np.linspace(0, len(df) - 1, min(spw, len(df)), dtype=int)
            s  = df.iloc[ix]
            xs.append(s["X"].values); ys.append(s["Y"].values)
            anccs.append(s["ANCC"].values)
            wids.extend([wid] * len(s))

        self.xy    = np.column_stack([np.concatenate(xs), np.concatenate(ys)])
        self.ancc  = np.concatenate(anccs).astype(np.float32)
        self.wids  = np.array(wids)
        self.scale = np.where(self.xy.std(0) < 1e-3, 1.0, self.xy.std(0))
        self.tree  = cKDTree(self.xy / self.scale)
        self._mean = float(self.ancc.mean())

    def impute(self, xy_q: np.ndarray, self_wid=None,
               k: int = DENSE_K, nfetch: int = 500):
        """
        Devuelve (ancc_imputado, std_imputado, dist_min) para cada punto.
        """
        xy_q = np.atleast_2d(xy_q)
        q    = xy_q / self.scale
        nf   = min(nfetch, len(self.ancc))

        dist, idx = self.tree.query(q, k=nf, workers=-1)
        if self_wid is not None:
            dist = np.where(self.wids[idx] == self_wid, np.inf, dist)

        if nf > k:
            ord_ = np.argpartition(dist, k - 1, axis=1)[:, :k]
            dk   = np.take_along_axis(dist, ord_, axis=1)
            ik   = np.take_along_axis(idx,  ord_, axis=1)
        else:
            dk, ik = dist, idx

        vk  = np.isfinite(dk)
        w   = np.where(vk, 1.0 / (dk + 1e-3), 0.0)
        sw  = w.sum(1); safe = np.where(sw < 1e-9, 1.0, sw)

        an  = self.ancc[ik]
        ap  = (an * w).sum(1) / safe
        ap  = np.where(sw < 1e-9, self._mean, ap)
        var = ((an - ap[:, None]) ** 2 * w).sum(1) / safe

        return (ap.astype(np.float32),
                np.sqrt(np.maximum(var, 0.0)).astype(np.float32),
                np.where(vk, dk, np.inf).min(1).astype(np.float32))


# ── clase principal ────────────────────────────────────────────────────────────

class KNNFormationsLayer:
    """
    Capa 4: KNN Espacial de Formaciones.

    Necesita fit() para construir los imputers a partir de los pozos de train.
    """

    def __init__(self):
        self._fi = None  # FormationPlaneKNN
        self._di = None  # DenseANCCImputer

    def fit(self, train_well_ids: list, data_dir: Path) -> None:
        """
        Construye los imputers a partir de todos los pozos de train.

        Parámetros
        ----------
        train_well_ids : lista de IDs de pozos de train
        data_dir       : directorio donde están los CSV de train
        """
        print(f"  KNNFormationsLayer.fit() con {len(train_well_ids)} pozos...")
        self._fi = FormationPlaneKNN(train_well_ids, data_dir)
        self._di = DenseANCCImputer(train_well_ids, data_dir)
        print(f"  FormationPlaneKNN: {len(self._fi.df)} pozos indexados")
        print(f"  DenseANCCImputer: {len(self._di.ancc)} puntos indexados")

    def transform(self, hw: pd.DataFrame, tw: pd.DataFrame,
                  meta: dict, wid: str = None) -> dict:
        """
        Parámetros
        ----------
        hw   : DataFrame completo del pozo horizontal
        tw   : no se usa en esta capa
        meta : dict con last_tvt
        wid  : ID del pozo (para excluirlo si está en train)

        Devuelve
        --------
        dict con arrays de longitud = número de filas de evaluación
        """
        assert self._fi is not None, "Llama a fit() antes de transform()"

        last_tvt = float(meta["last_tvt"])
        kn = hw[hw["TVT_input"].notna()]
        ev = hw[hw["TVT_input"].isna()]

        ktvt = kn["TVT_input"].to_numpy(np.float32)
        kz   = kn["Z"].to_numpy(np.float32)
        z_ev = ev["Z"].to_numpy(np.float32)

        xy_ev = ev[["X", "Y"]].to_numpy(np.float64)
        xy_kn = kn[["X", "Y"]].to_numpy(np.float64)

        # imputar formaciones
        form_ev, knn_d = self._fi.impute(xy_ev, self_wid=wid)
        form_kn, _     = self._fi.impute(xy_kn, self_wid=wid)

        # calcular b_well para cada formación
        ktvt_plus_zkn  = ktvt + kz
        residuals_all  = ktvt_plus_zkn[:, None] - form_kn

        b_all_v = np.median(residuals_all, axis=0).astype(np.float32)
        b_wls_v = np.array([wls_b_well(ktvt, kz, form_kn[:, fi])
                            for fi in range(6)], dtype=np.float32)
        b_50_v  = (np.median(residuals_all[-50:], axis=0).astype(np.float32)
                   if len(ktvt) >= 5 else b_all_v.copy())

        # predicciones de TVT por formación
        tvt_form_mat  = (-z_ev[:, None] + form_ev + b_all_v[None, :]).astype(np.float32)
        tvt_formw_mat = (-z_ev[:, None] + form_ev + b_wls_v[None, :]).astype(np.float32)

        # RMSE de cada formación en el tramo conocido
        kn_pred_mat  = (-kz[:, None] + form_kn + b_all_v[None, :]).astype(np.float32)
        form_rmse_v  = np.sqrt(np.mean((ktvt[:, None] - kn_pred_mat) ** 2, axis=0))

        # estadísticas de consenso entre las 6 formaciones
        form_mean_d  = (tvt_form_mat.mean(1)  - last_tvt).astype(np.float32)
        form_std_d   = tvt_form_mat.std(1).astype(np.float32)
        form_range_d = (tvt_form_mat.max(1) - tvt_form_mat.min(1)).astype(np.float32)

        # ANCC denso
        d_ancc, d_std, d_dist         = self._di.impute(xy_ev, self_wid=wid)
        d_kn,   d_std_kn, _           = self._di.impute(xy_kn, self_wid=wid)
        res_kn   = ktvt + kz - d_kn
        b_d      = float(np.median(res_kn))
        b_dw     = wls_b_well(ktvt, kz, d_kn)
        b_d50    = float(np.median(res_kn[-50:])) if len(ktvt) >= 5 else b_d
        tvt_dense = (-z_ev + d_ancc + b_d).astype(np.float32)
        tvt_dw    = (-z_ev + d_ancc + b_dw).astype(np.float32)
        tvt_d50   = (-z_ev + d_ancc + b_d50).astype(np.float32)
        d_rmse    = float(np.sqrt(np.mean(res_kn ** 2)))
        d_bias    = float(np.mean(res_kn))
        d_nb_std  = float(np.mean(d_std_kn))

        nh   = len(ev)
        def sc(v): return np.full(nh, np.float32(v), np.float32)

        feats = {}

        # TVT por formación (absoluto y delta)
        for fi, fn in enumerate(FORMATIONS):
            feats[fn]               = tvt_form_mat[:, fi]
            feats[fn + "_wls"]      = tvt_formw_mat[:, fi]
            feats[f"b_{fn}"]        = sc(float(b_all_v[fi]))
            feats[f"bw_{fn}"]       = sc(float(b_wls_v[fi]))
            feats[f"b50_{fn}"]      = sc(float(b_50_v[fi]))
            feats[f"tvtF_{fn}_d"]   = (tvt_form_mat[:,  fi] - last_tvt).astype(np.float32)
            feats[f"tvtFw_{fn}_d"]  = (tvt_formw_mat[:, fi] - last_tvt).astype(np.float32)
            feats[f"form_rmse_{fn}"]= sc(float(form_rmse_v[fi]))

        feats["form_mean_d"]      = form_mean_d
        feats["form_std_d"]       = form_std_d
        feats["form_range_d"]     = form_range_d
        feats["spatial_knn_dist"] = knn_d

        feats["dense_ancc"]    = d_ancc
        feats["dense_std"]     = d_std
        feats["dense_dist"]    = d_dist
        feats["tvt_dense_d"]   = (tvt_dense - last_tvt).astype(np.float32)
        feats["tvt_dw_d"]      = (tvt_dw    - last_tvt).astype(np.float32)
        feats["tvt_d50_d"]     = (tvt_d50   - last_tvt).astype(np.float32)
        feats["dense_rmse"]    = sc(d_rmse)
        feats["dense_bias"]    = sc(d_bias)
        feats["dense_nb_std"]  = sc(d_nb_std)

        # guardar ANCC para calcular pf_vs_spatial en el orquestador
        feats["_tvt_form_ancc"] = tvt_form_mat[:, 0]
        feats["_tvt_dense"]     = tvt_dense

        return feats
