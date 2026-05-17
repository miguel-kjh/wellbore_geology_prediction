"""
constants.py
============
Constantes globales extraídas del notebook original.
Todas las capas las importan desde aquí para tener una única fuente de verdad.
"""
import numpy as np

SEED = 42
np.random.seed(SEED)

# ── Formaciones geológicas (orden fijo) ────────────────────────────────────────
FORMATIONS = ["ANCC", "ASTNU", "ASTNL", "EGFDU", "EGFDL", "BUDA"]

# ── Particle Filter ────────────────────────────────────────────────────────────
PF_N          = 150   # número de partículas (pf_z)
ANCC_N        = 150   # número de partículas (pf_ancc)

PF_MOM        = 0.993  # momentum de la velocidad entre pasos
PF_VN         = 0.005  # ruido en la velocidad
PF_PN         = 0.01   # ruido en la posición
PF_GR_SIG_MIN = 10.0   # sigma mínima del modelo de observación GR
PF_GR_SIG_MAX = 60.0   # sigma máxima
PF_GR_SIG_DEF = 30.0   # sigma por defecto si no se puede calibrar
PF_INIT_V_STD = 0.02   # std de la velocidad inicial de las partículas
PF_INIT_SPR   = 0.5    # dispersión inicial de posición alrededor del ancla
PF_RESAMP     = 0.5    # umbral de ESS para resamplear
PF_ROUGH_P    = 0.2    # roughening de posición tras resample
PF_ROUGH_V    = 0.003  # roughening de velocidad tras resample
PF_GR_WIN     = 5      # ventana de suavizado del GR antes de alimentar el PF
PF_GR_WT      = 0.3    # peso de la señal GR suavizada vs raw en la verosimilitud

# constantes del PF de ANCC (distinto al PF de Z)
ANCC_ALPHA    = 0.998  # decaimiento del estado ANCC entre pasos
ANCC_RN       = 0.002  # ruido del proceso ANCC
ANCC_PN       = 0.005  # ruido de posición ANCC
ANCC_IR       = 0.01   # innovation rate inicial
ANCC_IS       = 0.3    # innovation spread inicial
ANCC_RP       = 0.1    # roughening de posición ANCC
ANCC_RR       = 0.001  # roughening de velocidad ANCC

# ── Beam Search ────────────────────────────────────────────────────────────────
# Movimientos permitidos por paso (en índices del typewell)
_DELTAS = np.array([-2, -1, 0, 1, 2], dtype=np.int32)
_ND     = len(_DELTAS)

# Offsets para features de diferencia GR en torno a beam_ref y sc15
BEAM_OFFS = np.array([-40, -20, -10, -5, -3, 0, 3, 5, 10, 20, 40], dtype=np.float32)
SC_OFFS   = np.array([-30, -15,  -8, -4, -2, 0, 2, 4,  8, 15, 30], dtype=np.float32)
ANCH_OFFS = np.array([-80, -40, -20,-10, -5, 0, 5,10, 20, 40, 80], dtype=np.float32)

# ── Augmentación (cal-zone) ────────────────────────────────────────────────────
N_AUG_SPLITS      = 1   # splits de augmentación por pozo (1 = sin augmentación)
MIN_KNOWN_FOR_AUG = 20  # mínimo de filas conocidas para augmentar
