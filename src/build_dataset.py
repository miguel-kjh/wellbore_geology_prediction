"""
build_dataset.py
================
Orquestador principal. Carga los pozos, los pasa por las 4 capas
y guarda train.csv y test.csv listos para entrenar el modelo.

Uso:
    python build_dataset.py

Estructura esperada:
    data/raw/train/{id}__horizontal_well.csv
    data/raw/train/{id}__typewell.csv
    data/raw/test/{id}__horizontal_well.csv
    data/raw/test/{id}__typewell.csv

Salida:
    data/processed/train.csv  → una fila por metro a predecir, con target = residual
    data/processed/test.csv   → mismas features sin target, listo para submission

Flujo por pozo:
    1. Carga hw y tw
    2. Separa tramo conocido (TVT_input notna) y tramo a predecir (TVT_input isna)
    3. Calcula meta (last_tvt, slopes, gr_filled, etc.)
    4. Pasa por Capa 1: ParticleFilterLayer  → pf_ancc, pf_z, ...
    5. Pasa por Capa 2: BeamSearchLayer      → beam_cons_d, beam_std_d, ...
    6. Pasa por Capa 3: SelfCorrelationLayer → sc8_d, sc15_d, sc25_d, ...
    7. Pasa por Capa 4: KNNFormationsLayer   → ANCC, tvt_dense_d, ...
    8. Calcula features de consenso entre capas
    9. Añade features base (posición, GR rolling, pendientes)
   10. Añade target (solo train)
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

# importar las 4 capas
import sys
sys.path.insert(0, str(Path(__file__).parent))
from layers import (
    ParticleFilterLayer,
    BeamSearchLayer,
    SelfCorrelationLayer,
    KNNFormationsLayer,
)
from layers.utils import (
    safe_interp, robust_slope,
    affine_cal, _build_gr_rolls,
    gr_envelope, gr_energy,
)
from layers.constants import FORMATIONS, BEAM_OFFS, SC_OFFS, ANCH_OFFS

# ── rutas ──────────────────────────────────────────────────────────────────────
RAW_TRAIN = Path("data/raw/train")
RAW_TEST  = Path("data/raw/test")
OUT_DIR   = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def well_id(path: Path) -> str:
    return path.name.split("__")[0]


def compute_meta(hw: pd.DataFrame, tw: pd.DataFrame, gr_mean: float) -> dict:
    """
    Calcula toda la información del tramo conocido que necesitan las capas.
    Se llama una sola vez por pozo antes de pasar por las capas.
    """
    kn = hw[hw["TVT_input"].notna()]
    ev = hw[hw["TVT_input"].isna()]

    last     = kn.iloc[-1]
    last_tvt = float(last["TVT_input"])

    # GR interpolado del pozo completo (para beam search y PF)
    gr_filled = (hw["GR"].astype(float)
                 .interpolate(limit_direction="both")
                 .fillna(gr_mean))

    # posición en iloc del primer row de evaluación
    eval_start_idx = hw.index.get_loc(ev.index[0])

    # pendientes del TVT en el tramo conocido (3 escalas)
    kmd  = kn["MD"].to_numpy(float)
    ktvt = kn["TVT_input"].to_numpy(float)
    kz   = kn["Z"].to_numpy(float)

    slp_all = robust_slope(kmd,       ktvt)
    slp_50  = robust_slope(kmd[-50:], ktvt[-50:])
    slp_z   = robust_slope(kz,        ktvt)

    # calibración afín GR pozo vs typewell en tramo conocido
    tw_tvt = tw["TVT"].to_numpy(float)
    tw_gr  = tw["GR"].to_numpy(float)
    tw_at_k = safe_interp(ktvt, tw_tvt, tw_gr)
    a_cal, b_cal = affine_cal(kn["GR"].to_numpy(float), tw_at_k)

    # RMSE del tramo conocido vs typewell
    kgr = gr_filled.iloc[:len(kn)].to_numpy(np.float32)
    pfx_rmse = float(np.sqrt(np.nanmean((kgr - tw_at_k.astype(np.float32)) ** 2)))

    return {
        "last_tvt":       last_tvt,
        "last_md":        float(last["MD"]),
        "last_z":         float(last["Z"]),
        "gr_filled":      gr_filled,
        "eval_start_idx": eval_start_idx,
        "slp_all":        slp_all,
        "slp_50":         slp_50,
        "slp_z":          slp_z,
        "a_cal":          a_cal,
        "b_cal":          b_cal,
        "pfx_rmse":       pfx_rmse,
        "known_len":      len(kn),
    }


def build_base_features(hw: pd.DataFrame, meta: dict,
                        tw_tvt: np.ndarray, tw_gr: np.ndarray) -> dict:
    """
    Features base que no pertenecen a ninguna capa específica:
    posición, GR rolling, pendientes, features de trayectoria.
    """
    kn = hw[hw["TVT_input"].notna()]
    ev = hw[hw["TVT_input"].isna()]
    nh = len(ev)

    last_tvt = meta["last_tvt"]
    slp_all  = meta["slp_all"]
    slp_50   = meta["slp_50"]
    gr_filled = meta["gr_filled"]
    eval_start_idx = meta["eval_start_idx"]

    gr_arr   = gr_filled.to_numpy(np.float32)
    ev_iloc  = np.array([hw.index.get_loc(i) for i in ev.index], dtype=np.int64)
    hgr      = gr_arr[ev_iloc]

    def sc(v): return np.full(nh, np.float32(v), np.float32)

    # GR rolling features
    roll_feats = _build_gr_rolls(gr_arr, ev_iloc)
    gr_d1 = roll_feats.pop("gr_d1")
    gr_d2 = roll_feats.pop("gr_d2")

    # trayectoria
    lk     = kn.iloc[-1]
    hmd    = ev["MD"].to_numpy(np.float32)
    md_since = hmd - float(lk["MD"])
    frac     = (np.arange(nh) / max(nh - 1, 1)).astype(np.float32)

    mdd    = hw["MD"].diff().replace(0, np.nan)
    dzdmd  = (hw["Z"].diff() / mdd).iloc[ev.index].to_numpy(np.float32)
    dxdmd  = (hw["X"].diff() / mdd).iloc[ev.index].to_numpy(np.float32)
    dydmd  = (hw["Y"].diff() / mdd).iloc[ev.index].to_numpy(np.float32)

    z_ev = ev["Z"].to_numpy(np.float32)

    # baselines de pendiente
    slp_base_all = (last_tvt + slp_all * md_since).astype(np.float32)
    slp_base_50  = (last_tvt + slp_50  * md_since).astype(np.float32)

    # GR vs typewell en distintos offsets del ancla
    anch_twgr = np.interp(float(last_tvt) + ANCH_OFFS, tw_tvt, tw_gr).astype(np.float32)

    feats = {
        "last_known_tvt": sc(last_tvt),
        "md_since":   md_since,
        "frac":       frac,
        "frac2":      frac ** 2,
        "sqrt_frac":  np.sqrt(frac),
        "z":          z_ev,
        "dx":         (ev["X"] - float(lk["X"])).to_numpy(np.float32),
        "dy":         (ev["Y"] - float(lk["Y"])).to_numpy(np.float32),
        "dz":         (z_ev    - float(lk["Z"])).astype(np.float32),
        "dxy":        np.sqrt(
            (ev["X"] - float(lk["X"])) ** 2 +
            (ev["Y"] - float(lk["Y"])) ** 2
        ).to_numpy(np.float32),
        "dzdmd":      dzdmd,
        "dxdmd":      dxdmd,
        "dydmd":      dydmd,
        "gr":         hgr,
        "gr_d1":      gr_d1,
        "gr_d2":      gr_d2,
        "gr_env":     gr_envelope(gr_arr)[ev_iloc].astype(np.float32),
        "gr_energy":  gr_energy(gr_arr)[ev_iloc].astype(np.float32),
        "gr_vs_tw_anc": hgr - float(np.interp(last_tvt, tw_tvt, tw_gr)),
        "gr_vs_slp_all": hgr - np.interp(slp_base_all, tw_tvt, tw_gr).astype(np.float32),
        "slp_base_d_all": (slp_base_all - last_tvt).astype(np.float32),
        "slp_base_d_50":  (slp_base_50  - last_tvt).astype(np.float32),
        "cal_a":      sc(meta["a_cal"]),
        "cal_b":      sc(meta["b_cal"]),
        "pfx_rmse":   sc(meta["pfx_rmse"]),
        "known_len":  sc(meta["known_len"]),
        "eval_len":   sc(nh),
        "slp_all":    sc(slp_all),
        "slp_50":     sc(slp_50),
        "slp_z":      sc(meta["slp_z"]),
        "ktvt_range": sc(float(np.ptp(kn["TVT_input"].values))),
        "ktvt_std":   sc(float(kn["TVT_input"].std())),
        "tw_range":   sc(float(np.ptp(tw_tvt))),
        "tw_gr_mean": sc(float(tw_gr.mean())),
        **{f"tda{int(o)}": hgr - anch_twgr[i] for i, o in enumerate(ANCH_OFFS)},
    }
    feats.update(roll_feats)
    return feats


def build_consensus_features(all_feats: dict, last_tvt: float) -> dict:
    """
    Features de consenso entre todas las señales.
    Se calcula después de tener todas las capas.
    """
    pf    = all_feats.get("pf_ancc")
    dense = all_feats.get("_tvt_dense")
    form  = all_feats.get("_tvt_form_ancc")

    feats = {}
    if pf is not None and form is not None:
        feats["pf_vs_spatial"]    = (pf - form).astype(np.float32)
    if pf is not None and dense is not None:
        feats["pf_vs_dense"]      = (pf - dense).astype(np.float32)
    if form is not None and dense is not None:
        feats["spatial_vs_dense"] = (form - dense).astype(np.float32)

    # std entre todas las señales disponibles (incertidumbre global)
    beam_ref = all_feats.get("beam_ref")
    sc15     = all_feats.get("_sc15")
    sc8      = all_feats.get("_sc8_raw")
    sc25     = all_feats.get("_sc25_raw")

    if beam_ref is not None and form is not None:
        feats["beam_vs_spatial"] = (beam_ref - form).astype(np.float32)
    if sc15 is not None and beam_ref is not None:
        feats["sc15_vs_beam_cons"] = (sc15 - beam_ref).astype(np.float32)

    sigs = [s for s in [pf, form, dense, beam_ref, sc8, sc15, sc25]
            if s is not None and len(s) > 0 and not np.any(np.isnan(s))]
    if len(sigs) >= 2:
        feats["signal_std"] = np.stack(sigs, axis=1).std(1).astype(np.float32)

    # limpiar claves internas (prefijo _)
    return feats


def process_well(hw_path: Path, tw_path: Path,
                 split: str,
                 pf_layer: ParticleFilterLayer,
                 bs_layer: BeamSearchLayer,
                 sc_layer: SelfCorrelationLayer,
                 knn_layer: KNNFormationsLayer) -> pd.DataFrame:
    """Procesa un único pozo pasándolo por las 4 capas."""

    wid = well_id(hw_path)
    hw  = pd.read_csv(hw_path)
    tw  = pd.read_csv(tw_path).sort_values("TVT").reset_index(drop=True)

    # validaciones básicas
    required_hw = {"MD", "GR", "X", "Y", "Z", "TVT_input"}
    if not required_hw.issubset(hw.columns):
        print(f"  [{wid}] faltan columnas hw: {required_hw - set(hw.columns)}")
        return pd.DataFrame()
    if "TVT" not in tw.columns or "GR" not in tw.columns:
        print(f"  [{wid}] typewell sin TVT/GR")
        return pd.DataFrame()

    kn = hw[hw["TVT_input"].notna()]
    ev = hw[hw["TVT_input"].isna()]
    if len(ev) == 0 or len(kn) < 10:
        return pd.DataFrame()
    if split == "train" and "TVT" not in hw.columns:
        return pd.DataFrame()

    tw_tvt  = tw["TVT"].to_numpy(np.float32)
    tw_gr   = tw["GR"].to_numpy(np.float32)
    gr_mean = float(np.nanmean(tw_gr))

    # meta: info del tramo conocido
    meta = compute_meta(hw, tw, gr_mean)

    # acumular todas las features
    all_feats: dict = {}

    # ── Capa 1: Particle Filter ────────────────────────────────────────────────
    pf_feats = pf_layer.transform(hw, tw, meta)
    all_feats.update(pf_feats)

    # ── Capa 2: Beam Search ────────────────────────────────────────────────────
    bs_feats = bs_layer.transform(hw, tw, meta)
    all_feats.update(bs_feats)

    # ── Capa 3: Self-Correlation ───────────────────────────────────────────────
    # pasamos beam_ref al meta para que sc pueda calcular hyb_d
    meta["beam_ref"] = all_feats.get("beam_ref", np.full(len(ev), meta["last_tvt"], np.float32))
    sc_feats = sc_layer.transform(hw, tw, meta)

    # guardar sc15 para features de consenso
    all_feats["_sc15"]     = sc_feats.pop("_sc15", None)
    all_feats.update(sc_feats)

    # ── Capa 4: KNN Formations ─────────────────────────────────────────────────
    knn_feats = knn_layer.transform(hw, tw, meta,
                                    wid=wid if split == "train" else None)
    # guardar las claves internas para consensus
    all_feats["_tvt_dense"]     = knn_feats.pop("_tvt_dense", None)
    all_feats["_tvt_form_ancc"] = knn_feats.pop("_tvt_form_ancc", None)
    all_feats.update(knn_feats)

    # ── Features de consenso entre capas ──────────────────────────────────────
    cons_feats = build_consensus_features(all_feats, meta["last_tvt"])
    all_feats.update(cons_feats)

    # ── Features base (GR rolling, trayectoria, pendientes) ───────────────────
    base_feats = build_base_features(hw, meta, tw_tvt, tw_gr)
    all_feats.update(base_feats)

    # ── Beam offsets GR ───────────────────────────────────────────────────────
    beam_ref = all_feats.get("beam_ref")
    sc15     = all_feats.get("_sc15")
    hgr      = all_feats["gr"]
    if beam_ref is not None:
        beam_offsets_tw = np.array([
            np.interp(beam_ref + o, tw_tvt, tw_gr) for o in BEAM_OFFS
        ], dtype=np.float32).T
        for i, o in enumerate(BEAM_OFFS):
            all_feats[f"tdbc{int(o)}"] = hgr - beam_offsets_tw[:, i]
    if sc15 is not None:
        sc_offsets_tw = np.array([
            np.interp(sc15 + o, tw_tvt, tw_gr) for o in SC_OFFS
        ], dtype=np.float32).T
        for i, o in enumerate(SC_OFFS):
            all_feats[f"tdsc{int(o)}"] = hgr - sc_offsets_tw[:, i]

    # ── ID y well ──────────────────────────────────────────────────────────────
    all_feats["well"]  = wid
    all_feats["id"]    = [f"{wid}_{i}" for i in ev.index]

    # ── Limpiar claves internas (prefijo _) ────────────────────────────────────
    all_feats = {k: v for k, v in all_feats.items() if not k.startswith("_")}

    # ── Target (solo train) ───────────────────────────────────────────────────
    if split == "train":
        all_feats["target"] = (ev["TVT"].to_numpy(np.float32)
                               - np.float32(meta["last_tvt"]))

    return pd.DataFrame(all_feats)


def build_split(raw_dir: Path, split: str,
                pf_layer, bs_layer, sc_layer, knn_layer) -> pd.DataFrame:
    paths = sorted(raw_dir.glob("*__horizontal_well.csv"))
    print(f"\n→ Procesando {len(paths)} pozos de {split}...")
    parts = []
    t0 = time.time()
    for i, hw_path in enumerate(paths, 1):
        wid     = well_id(hw_path)
        tw_path = raw_dir / f"{wid}__typewell.csv"
        if not tw_path.exists():
            continue
        df = process_well(hw_path, tw_path, split,
                          pf_layer, bs_layer, sc_layer, knn_layer)
        if not df.empty:
            parts.append(df)
        if i % 50 == 0 or i == len(paths):
            elapsed = time.time() - t0
            print(f"  {i}/{len(paths)} pozos | {elapsed:.0f}s")

    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


if __name__ == "__main__":
    print("Inicializando capas...")

    pf_layer  = ParticleFilterLayer()
    bs_layer  = BeamSearchLayer()
    sc_layer  = SelfCorrelationLayer()
    knn_layer = KNNFormationsLayer()

    # fit solo para KNNFormations (necesita los pozos de train)
    pf_layer.fit([])
    bs_layer.fit([])
    sc_layer.fit([])
    train_ids = [well_id(p) for p in sorted(RAW_TRAIN.glob("*__horizontal_well.csv"))]
    knn_layer.fit(train_ids, RAW_TRAIN)

    # TRAIN
    train = build_split(RAW_TRAIN, "train", pf_layer, bs_layer, sc_layer, knn_layer)
    out_train = OUT_DIR / "train.parquet"
    train.to_parquet(out_train, index=False)
    print(f"\n✓ train.parquet → {out_train}")
    print(f"  filas: {len(train):,} | pozos: {train['well'].nunique()}")
    print(f"  columnas: {len(train.columns)}")
    print(f"  target — media: {train['target'].mean():.2f}  std: {train['target'].std():.2f}")

    # TEST
    test = build_split(RAW_TEST, "test", pf_layer, bs_layer, sc_layer, knn_layer)
    out_test = OUT_DIR / "test.parquet"
    test.to_parquet(out_test, index=False)
    print(f"\n✓ test.parquet → {out_test}")
    print(f"  filas: {len(test):,} | pozos: {test['well'].nunique()}")
    print(f"  columnas: {len(test.columns)}")
