"""
layers/
=======
Cada capa recibe el pozo (hw, tw) y devuelve un dict de features nuevas.
El orquestador en build_dataset.py las aplica en orden y monta el DataFrame final.

Interfaz común de todas las capas:

    class XLayer:
        def fit(self, train_wells: list[dict]) -> None:
            # Aprende de los pozos de train (solo las capas que lo necesitan)
            # train_wells es una lista de dicts con keys: wid, hw, tw
            ...

        def transform(self, hw, tw, meta) -> dict:
            # hw   : DataFrame del pozo horizontal (solo filas a predecir)
            # tw   : DataFrame del typewell
            # meta : dict con info del tramo conocido
            #        keys: last_tvt, last_md, last_z, known_hw, slope_50, slope_all
            # Devuelve dict {nombre_feature: np.ndarray de longitud len(hw)}
            ...
"""
from .particle_filter   import ParticleFilterLayer
from .beam_search       import BeamSearchLayer
from .self_correlation  import SelfCorrelationLayer
from .knn_formations    import KNNFormationsLayer

__all__ = [
    "ParticleFilterLayer",
    "BeamSearchLayer",
    "SelfCorrelationLayer",
    "KNNFormationsLayer",
]
