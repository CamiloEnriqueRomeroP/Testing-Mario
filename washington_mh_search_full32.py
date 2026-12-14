#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
washington_mh_search_full32.py - Refactorizado (investigador senior)
====================================================================

Busqueda metaheuristica (Simulated Annealing + exhaustive combinatoria) sobre
especificaciones de modelos NB2 de siniestralidad vial, compatible con
TEST_Mario.py sin modificarlo.

Mejoras (refactor senior investigador):
  * Calibracion automatica de temperatura SA a partir de muestras de Delta-fitness.
  * Contador NFE (Number of Function Evaluations): reales vs cache hits.
  * Penalidad graduada por parametros no significativos (sin step flat).
  * Persistencia de cache por lotes (close/restart), NO por iteracion ni por hit.
  * Ejecucion JAX segura (secuencial, sin ThreadPoolExecutor sobre objetos JAX).
  * Generador de subconjuntos sin materializar listas gigantes (exhaustive).
  * Multi-semilla con estadisticas: mejor / mediana / IQR / peor.
  * Curvas de convergencia (historia por corrida y agregada).
  * Mutacion garantizada de progreso (nunca devuelve estado identico para
    mutaciones bloqueadas/invalidas).
  * CLI y salidas CSV/Markdown retrocompatibles.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import random

# ═════════════════════════════════════════════════════════════════════════════
# Configuración de entorno JAX (debe ir ANTES de importar jax / TEST_Mario).
# ---------------------------------------------------------------------------
# XLA_PYTHON_CLIENT_PREALLOCATE=false: no pre-allocar el ~90% de la VRAM al
# arrancar, evitando saturar la GPU en servidor con 64 GB RAM. El usuario
# puede sobrescribir exportando la variable antes de ejecutar el script.
# JAX_ENABLE_X64=true: precisión doble para mayor estabilidad numérica en SA.
# ═════════════════════════════════════════════════════════════════════════════
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_ENABLE_X64", "true")
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# ═════════════════════════════════════════════════════════════════════════════
# Saneamiento de JAX_PLATFORMS (DEBE ir ANTES de import jax).
# ---------------------------------------------------------------------------
# Algunos entornos (clusters HPC, servidores con ROCm, etc.) exportan
# JAX_PLATFORMS=rocm, que JAX no soporta (solo cpu/tpu/cuda). Si se deja así,
# JAX intenta inicializar ROCm en la primera operación y falla con:
#   "Backend 'rocm' is not in the list of known backends: ['cpu', 'tpu', 'cuda']."
# Este bloque detecta y corrige un valor inválido antes de que JAX lo lea.
# ═════════════════════════════════════════════════════════════════════════════

_JAX_VALID_BACKENDS = {"cpu", "cuda", "tpu"}
_jax_platforms_env = os.environ.get("JAX_PLATFORMS", "").strip().lower()

if _jax_platforms_env and _jax_platforms_env not in _JAX_VALID_BACKENDS:
    # Valor inválido (ej. "rocm"): descartar y dejar que JAX auto-detecte.
    print(f"ADVERTENCIA: JAX_PLATFORMS='{_jax_platforms_env}' no es un backend "
          f"válido de JAX. Validos: {sorted(_JAX_VALID_BACKENDS)}. "
          f"Descartando y usando detección automática.", file=sys.stderr)
    os.environ.pop("JAX_PLATFORMS", None)

import jax

# ═════════════════════════════════════════════════════════════════════════════
# Detección de backends JAX disponibles (reportado en tiempo de ejecución).
# ═════════════════════════════════════════════════════════════════════════════
def _detect_jax_backends() -> set[str]:
    """Devuelve el set de plataformas JAX disponibles (ej. {'cpu', 'cuda'}).

    Usa jax.devices() (que inicializa backends) en lugar de
    jax.backend_backends() (que puede estar vacío en tiempo de importación).
    """
    try:
        return {d.platform.lower() for d in jax.devices()}
    except Exception:
        return set()

_JAX_AVAILABLE_BACKENDS: set[str] = _detect_jax_backends()

# ═════════════════════════════════════════════════════════════════════════════
# Selección automática de dispositivo JAX (CUDA primero, CPU como fallback).
# ═════════════════════════════════════════════════════════════════════════════
def _select_jax_device(requested: str) -> str:
    """Selecciona el dispositivo JAX a usar.

    - Si requested == 'cuda' y CUDA está disponible: devuelve 'cuda'.
    - Si requested == 'cuda' y CUDA NO está disponible: devuelve 'cpu' (fallback).
    - Si requested == 'cpu': devuelve 'cpu'.
    - Si requested == 'auto': devuelve 'cuda' si está disponible, si no 'cpu'.
    """
    if requested == "cuda" and "cuda" in _JAX_AVAILABLE_BACKENDS:
        return "cuda"
    if requested == "cuda" and "cuda" not in _JAX_AVAILABLE_BACKENDS:
        # Fallback silencioso a CPU cuando no hay GPU NVIDIA.
        return "cpu"
    if requested == "cpu":
        return "cpu"
    # auto: preferir CUDA si existe, si no CPU.
    return "cuda" if "cuda" in _JAX_AVAILABLE_BACKENDS else "cpu"

# Dispositivo efectivo que se usará (resuelto al importar el módulo).
_JAX_DEVICE: str = _select_jax_device("cuda")


# ---------------------------------------------------------------------------
# TEST_Mario se carga solo lectura (nunca se modifica).
# ---------------------------------------------------------------------------
TEST_MARIO_PATH = Path(__file__).resolve().parent / "TEST_Mario.py"

_TEST_MARIO_LOADED: bool = False
_wm = None  # modulo TEST_Mario

try:
    from importlib.util import module_from_spec, spec_from_file_location

    _spec = spec_from_file_location("washington_quick_base_full32", str(TEST_MARIO_PATH))
    if _spec is None or _spec.loader is None:
        raise ImportError(f"No se pudo cargar TEST_Mario desde {TEST_MARIO_PATH}")
    _wm = module_from_spec(_spec)  # type: ignore[arg-type]
    _spec.loader.exec_module(_wm)  # type: ignore[union-attr]
    _TEST_MARIO_LOADED = True
except Exception as _exc:  # pragma: no cover - fallback en tiempo de ejecucion
    print(f"ADVERTENCIA: no se pudo importar TEST_Mario ({_exc}). "
          f"Intentando import por nombre...", file=sys.stderr)
    try:
        import TEST_Mario as _wm  # type: ignore[no-redef]
        _TEST_MARIO_LOADED = True
    except Exception as _exc2:  # pragma: no cover
        print(f"ERROR: no se pudo importar TEST_Mario de ninguna forma: {_exc2}",
              file=sys.stderr)
        sys.exit(1)

wm = _wm

# ═════════════════════════════════════════════════════════════════════════════
# Constantes derivadas de TEST_Mario.py (solo lectura)
# ═════════════════════════════════════════════════════════════════════════════

DATA_URL = wm.DATA_URL
RAW_COLUMNS_FULL: Tuple[str, ...] = wm.RAW_COLUMNS  # 32 columnas
N_DRAWS = int(wm.N_DRAWS)
SEED_JAX = int(wm.SEED)
DROP_IDS = tuple(wm.DROP_IDS)
ROUTE_SUFFIX = wm.ROUTE_SUFFIX

# Modelos canonicos: MODELS es (('FLAT','flat','none'), ...) -> extraer nombres.
ALL_MODEL_NAMES: Tuple[str, ...] = tuple(m[0] for m in wm.MODELS)  # type: ignore[attr-defined]

# Mapeo nombre -> (form, random) strings tal como espera CountModel de TEST_Mario.
MODEL_FORM_RANDOM: Dict[str, Tuple[str, str]] = {
    m[0]: (m[1], m[2]) for m in wm.MODELS  # type: ignore[misc]
}

DEFAULT_ALPHA: float = 0.05
DEFAULT_COOLING: float = 0.95
DEFAULT_ITERATIONS: int = 40
DEFAULT_RESTARTS: int = 2
DEFAULT_SEED: int = 20261211
DEFAULT_CALIB_SAMPLES: int = 30
DEFAULT_MAX_VARS: int = 3          # 3 variables por especificacion
DEFAULT_T0: float = 0.0            # 0 => auto-calibrar
DEFAULT_MODE: str = "exhaustive"   # modo exhaustivo por defecto
DEFAULT_DEVICE: str = "cuda"       # backend JAX por defecto (cuda para NVIDIA GPU)

# Columnas NO elegibles como regresores: ID, FREQ, ROUTE, LENGTH.
_NON_ELIGIBLE = {"ID", "FREQ", "ROUTE", "LENGTH"}

# 28 columnas candidatas (RAW_COLUMNS menos las 4 no elegibles).
ELIGIBLE_COLUMNS: Tuple[str, ...] = tuple(
    c for c in RAW_COLUMNS_FULL if c not in _NON_ELIGIBLE
)

# Pools por defecto: todas las 28 elegibles.
DEFAULT_UPPER_POOL = ELIGIBLE_COLUMNS
DEFAULT_LOWER_POOL = ELIGIBLE_COLUMNS
DEFAULT_MUNDLAK_POOL = ELIGIBLE_COLUMNS

# Pools CANONICOS de TEST_Mario.py (solo para validacion inicial de modelos
# canonicos; garantizan k pequeno y convergencia confiable).
CANONICAL_UPPER_POOL = wm.UPPER_VARS   # ("GBRPM",)
CANONICAL_LOWER_POOL = wm.LOWER_VARS   # ("SLOPE","TRUCK","INTPM","LOWPRE")
CANONICAL_MUNDLAK_POOL = wm.MUNDLAK_VARS  # ("TRUCK",)

LENGTH_VAR = "LNLENGTH"  # ln(LENGTH) como regresor del nivel A

BIG = 1e9
LOG_SIGMA_BOUNDARY = math.log(1e-4)
_NEG_INF = float("-inf")
_LARGE_BIC = 1e18


# ===========================================================================
# Utilidades de numeros finitos
# ===========================================================================

def _is_finite_number(value) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


# ===========================================================================
# Estadisticas NFE (Number of Function Evaluations)
# ===========================================================================

@dataclass
class NFECounter:
    """Contador de evaluaciones reales vs aciertos de cache."""
    real_evaluations: int = 0
    cache_hits: int = 0

    @property
    def total(self) -> int:
        return self.real_evaluations + self.cache_hits

    @property
    def hit_rate(self) -> float:
        if self.total == 0:
            return 0.0
        return self.cache_hits / self.total

    def record_real(self, n: int = 1) -> None:
        self.real_evaluations += n

    def record_hit(self, n: int = 1) -> None:
        self.cache_hits += n

    def to_dict(self) -> dict:
        return {
            "real_evaluations": self.real_evaluations,
            "cache_hits": self.cache_hits,
            "total": self.total,
            "hit_rate": self.hit_rate,
        }


# ===========================================================================
# Contexto de datos fijo (preparado una sola vez para toda la busqueda)
# ===========================================================================

@dataclass
class SearchContext:
    df: object  # pd.DataFrame
    dropped: list
    n: int
    n_routes: int
    route: object  # jnp.ndarray
    y: object  # jnp.ndarray
    ln_aadt: object  # jnp.ndarray
    draws: object  # jnp.ndarray
    fingerprint: str


def prepare_fixed_data(
    source: str = DATA_URL,
    drop_ids: Tuple[int, ...] = DROP_IDS,
    upper_pool: Tuple[str, ...] = DEFAULT_UPPER_POOL,
    lower_pool: Tuple[str, ...] = DEFAULT_LOWER_POOL,
    mundlak_pool: Tuple[str, ...] = DEFAULT_MUNDLAK_POOL,
) -> SearchContext:
    """Construye UNA base de datos fija para toda la busqueda.

    La limpieza automatica (regla R1) se aplica sobre la UNION de los campos
    brutos de todas las variables candidatas, de modo que el tamaño de la
    muestra (n) y las rutas sean identicos para cada candidata. Esto hace
    que lnL y BIC sean comparables entre especificaciones.
    """
    import pandas as pd

    d = wm.build_variables(wm.load_raw(source))

    # LNLENGTH se necesita cuando una candidata estima ln(LENGTH) como
    # regresor del nivel A; se crea una sola vez para todas las candidatas.
    d["LNLENGTH"] = np.log(d["LENGTH"])

    pool_vars: List[str] = []
    for v in upper_pool + lower_pool + mundlak_pool:
        if v not in pool_vars:
            pool_vars.append(v)

    inv = wm.invalid_records(d, tuple(pool_vars))
    dropped = [
        dict(ID=int(r.ID), rule="auto (R1)", reason=f"{r.field} = {r.value:g}")
        for r in inv.itertuples(index=False)
    ]
    for i in drop_ids:
        dropped.append(dict(ID=int(i), rule="manual", reason="DROP_IDS"))
    dropped = (
        pd.DataFrame(dropped, columns=["ID", "rule", "reason"])
        .drop_duplicates("ID")
    )
    d = d.loc[~d["ID"].isin(dropped["ID"])].reset_index(drop=True)

    # Los terminos de Mundlak (medias por ruta) se precalculan una sola vez.
    for v in mundlak_pool:
        d[v + ROUTE_SUFFIX] = d.groupby("ROUTE")[v].transform("mean")

    codes, _ = pd.factorize(d["ROUTE"])
    n = len(d)
    ctx = SearchContext(
        df=d,
        dropped=dropped,
        n=n,
        n_routes=int(codes.max()) + 1,
        route=wm.jnp.asarray(codes),
        y=wm.jnp.asarray(d["FREQ"].to_numpy(dtype=float)),
        ln_aadt=wm.jnp.asarray(np.log(d["AADT"].to_numpy(dtype=float))),
        draws=wm.halton_normals(int(codes.max()) + 1, N_DRAWS, SEED_JAX),
        fingerprint=hashlib.sha256(
            pd.util.hash_pandas_object(d, index=False).values.tobytes()
        ).hexdigest(),
    )
    return ctx


# ===========================================================================
# Configuracion de busqueda
# ===========================================================================

@dataclass
class SearchConfig:
    mode: str = DEFAULT_MODE              # "sa" | "exhaustive"
    iterations: int = DEFAULT_ITERATIONS
    restarts: int = DEFAULT_RESTARTS
    t0: float = DEFAULT_T0                # 0 => auto-calibrar
    cooling: float = DEFAULT_COOLING
    alpha: float = DEFAULT_ALPHA
    stat_kind: str = "z"
    exempt: Tuple[str, ...] = ()
    seed: int = DEFAULT_SEED
    out_dir: str = "mh_search_full32_output"
    max_vars: Optional[int] = DEFAULT_MAX_VARS
    validate_canonical: bool = True
    models: Optional[Tuple[str, ...]] = None
    no_cache: bool = False
    show_top: int = 15
    upper_pool: Tuple[str, ...] = DEFAULT_UPPER_POOL
    lower_pool: Tuple[str, ...] = DEFAULT_LOWER_POOL
    mundlak_pool: Tuple[str, ...] = DEFAULT_MUNDLAK_POOL
    calib_samples: int = DEFAULT_CALIB_SAMPLES
    n_seeds: int = 1                       # numero de corridas multi-semilla
    seed_list: Optional[Tuple[int, ...]] = None
    cache_flush_every: int = 0             # 0 => solo al cierre/restart
    workers: int = 1                       # mantenido por compatibilidad CLI (no se usa ThreadPoolExecutor sobre JAX)
    device: str = DEFAULT_DEVICE           # "auto" | "gpu" | "cpu" (JAX_PLATFORMS)
    jax_platform: str = "unknown"          # plataforma detectada en runtime

    def __post_init__(self) -> None:
        if self.models is None:
            self.models = ALL_MODEL_NAMES
        if self.seed_list is None:
            self.seed_list = (self.seed,)


# ===========================================================================
# Modelo de resultados canonicos y validacion
# ===========================================================================

@dataclass
class CanonicalResult:
    name: str
    form: str
    random: str
    upper: List[str]
    lower: List[str]
    mundlak: List[str]
    mundlak_vars: List[str]
    est_length: str
    lnL: float
    k: int
    bic: float
    conv: int
    message: str
    nfe: int = 0
    cache_hit: bool = False


class CanonicalValidator:
    """Valida los 5 modelos canonicos de TEST_Mario contra los datos reales.

    Usa los pools canónicos definidos en TEST_Mario (UPPER_VARS, LOWER_VARS,
    MUNDLAK_VARS) para evitar el bug de k=0 / lnL=-inf que aparecía al pasar
    todas las 28 columnas elegibles.
    """

    def __init__(self, ctx: SearchContext, alpha: float = DEFAULT_ALPHA,
                 stat_kind: str = "z", exempt: Tuple[str, ...] = (),
                 cache: Optional[dict] = None, nfe: Optional[NFECounter] = None):
        self.ctx = ctx
        self.wm = wm
        self.alpha = alpha
        self.stat_kind = stat_kind
        self.exempt = set(exempt)
        self.cache = cache if cache is not None else {}
        self.nfe = nfe if nfe is not None else NFECounter()

    def validate(self, models: Sequence[str] = ALL_MODEL_NAMES) -> List[CanonicalResult]:
        results: List[CanonicalResult] = []
        for name in models:
            try:
                spec = self._canonical_spec(name)
                key = self._cache_key(spec)
                if key in self.cache:
                    cached = self.cache[key]
                    self.nfe.record_hit()
                    results.append(cached)
                    continue
                fit = self._fit_spec(spec)
                result = self._build_result(name, spec, fit)
                self.cache[key] = result
                self.nfe.record_real()
                results.append(result)
            except Exception as exc:  # pragma: no cover - defensa
                results.append(CanonicalResult(
                    name=name, form="", random="", upper=[], lower=[],
                    mundlak=[], mundlak_vars=[], est_length="MLE",
                    lnL=_NEG_INF, k=0, bic=_LARGE_BIC, conv=0,
                    message=f"ERROR: {exc}", nfe=0, cache_hit=False,
                ))
        return results

    def _canonical_spec(self, name: str) -> dict:
        form_type, random_type = MODEL_FORM_RANDOM[name]
        upper_pool = CANONICAL_UPPER_POOL
        lower_pool = CANONICAL_LOWER_POOL
        mundlak_pool = CANONICAL_MUNDLAK_POOL

        spec = {
            "name": name,
            "form": form_type,          # string: "flat" | "hier"
            "random": random_type,      # string: "none" | "both" | "elasticity" | "baseline"
            "upper": list(upper_pool),
            "lower": list(lower_pool),
            "mundlak": list(mundlak_pool),
            "mundlak_vars": list(mundlak_pool),
            "est_length": "MLE",
        }

        # FLAT usa LENGTH como offset (no en upper). HIER usa upper_pool en upper.
        if name == "FLAT":
            spec["upper"] = []
            spec["lower"] = []
            spec["form"] = "flat"
            spec["random"] = "none"
        elif name == "HIER":
            spec["form"] = "hier"
            spec["random"] = "none"
            spec["upper"] = list(upper_pool)
            spec["lower"] = []
        # RE / RE_ELAST / RE_BASE: form="hier", random=correspondente, upper/lower = pools canonicos.

        return spec

    def _cache_key(self, spec: dict) -> str:
        payload = json.dumps(spec, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _fit_spec(self, spec: dict):
        return _fit_model(
            spec=spec,
            ctx=self.ctx,
            upper_pool=CANONICAL_UPPER_POOL,
            lower_pool=CANONICAL_LOWER_POOL,
            mundlak_pool=CANONICAL_MUNDLAK_POOL,
        )

    def _build_result(self, name: str, spec: dict, fit) -> CanonicalResult:
        coef_table = wm.coef_table(fit)
        lnL = float(getattr(fit, "lnL", np.nan)) if fit is not None else np.nan
        k = int(getattr(fit.m, "k", 0)) if fit is not None else 0
        bic = float(getattr(fit, "bic", np.nan)) if fit is not None else np.nan
        conv = int(getattr(fit, "converged", 0)) if fit is not None else 0
        message = str(getattr(fit, "message", "")) if fit is not None else ""
        return CanonicalResult(
            name=name, form=spec["form"], random=spec["random"],
            upper=spec["upper"], lower=spec["lower"],
            mundlak=spec["mundlak"], mundlak_vars=spec["mundlak_vars"],
            est_length=spec["est_length"], lnL=lnL, k=k, bic=bic, conv=conv,
            message=message, nfe=1, cache_hit=False,
        )


# ===========================================================================
# Ajuste de un modelo NB2 usando la API de TEST_Mario (CountModel + fit)
# ===========================================================================

def _fit_model(spec: dict, ctx: SearchContext,
               upper_pool: Tuple[str, ...],
               lower_pool: Tuple[str, ...],
               mundlak_pool: Tuple[str, ...]):
    """Construye CountModel y llama a wm.fit de forma secuencial (JAX-safe).

    La firma de TEST_Mario.CountModel es:
        CountModel(name, form, random, upper, lower, W, ln_aadt, offset,
                   route, n_routes)
    donde form y random son STRINGS (no listas).
    """
    import pandas as pd

    d = ctx.df
    n = ctx.n

    form_type = spec.get("form", "hier")
    random_type = spec.get("random", "none")

    upper = [v for v in spec.get("upper", []) if v in d.columns]
    lower = [v for v in spec.get("lower", []) if v in d.columns]

    # Columnas del nivel A (form). Para "flat" va LENGTH (offset), para "hier" van las upper.
    form_cols: List[str] = []
    if form_type == "flat":
        form_cols = ["LENGTH"] if "LENGTH" in d.columns else []
    else:
        form_cols = [v for v in spec.get("form_cols", []) if v in d.columns]
        if not form_cols:
            form_cols = [v for v in upper if v in d.columns]

    # est_length == "MLE" anade LNLENGTH como regresor del nivel A.
    est_length = spec.get("est_length", "MLE")
    if est_length == "MLE" and LENGTH_VAR in d.columns and LENGTH_VAR not in form_cols:
        form_cols.append(LENGTH_VAR)

    # Columnas de regresores W = upper seguido de lower (SIN dedup).
    # CountModel espera exactamente nU + nL = len(upper) + len(lower) columnas:
    # W[:, :nU] para nivel A y W[:, nU:] para nivel B. Hacer dedup rompe este
    # conteo cuando una variable aparece en ambos pools.
    cols: List[str] = [v for v in upper + lower if v in d.columns]
    missing = [v for v in upper + lower if v not in d.columns]
    if missing:
        raise ValueError(f"Columnas no encontradas en datos: {missing}")

    # Matriz de regresores W.
    if cols:
        W = wm.jnp.asarray(d[cols].to_numpy(dtype=float))
    else:
        W = wm.jnp.zeros((n, 0))

    # Offset: ln(LENGTH) si NO se estima LENGTH como coeficiente.
    if est_length == "MLE" and LENGTH_VAR in form_cols:
        offset = wm.jnp.zeros(n, dtype=float)
    else:
        offset = wm.jnp.asarray(np.log(d["LENGTH"].to_numpy(dtype=float)))

    m = wm.CountModel(
        spec.get("name", "spec"),
        form_type,
        random_type,
        upper=tuple(upper),
        lower=tuple(lower),
        W=W,
        ln_aadt=ctx.ln_aadt,
        offset=offset,
        route=ctx.route,
        n_routes=ctx.n_routes,
    )

    draws = ctx.draws if m.is_random else None

    f = wm.fit(m, ctx.y, prev=None, draws=draws)
    return f


# ===========================================================================
# Generador de especificaciones (subconjuntos sin materializar listas gigantes)
# ===========================================================================

class SpecGenerator:
    """Generador perezoso de especificaciones válidas.

    Evita materializar millones de combinaciones en memoria. Para exhaustive
    genera combinaciones por tama~no (1..max_vars) usando itertools.combinations
    que es un iterador, no una lista materializada.
    """

    def __init__(self, upper_pool: Sequence[str], lower_pool: Sequence[str],
                 mundlak_pool: Sequence[str], max_vars: Optional[int],
                 allowed_models: Sequence[str] = ALL_MODEL_NAMES,
                 seed: int = DEFAULT_SEED):
        self.upper_pool = list(upper_pool)
        self.lower_pool = list(lower_pool)
        self.mundlak_pool = list(mundlak_pool)
        self.max_vars = max_vars
        self.allowed_models = set(allowed_models)
        self.rng = random.Random(seed)

    def generate_all(self):
        """Genera todas las especificaciones estructuralmente válidas.

        Orden: FLAT, HIER, luego RE / RE_ELAST / RE_BASE por tama~nos
        crecientes de combinaciones upper+lower+mundlak_vars.
        """
        for name in ("FLAT", "HIER"):
            if name in self.allowed_models:
                yield self._base_spec(name)

        eligible = (self.upper_pool + self.lower_pool + self.mundlak_pool)
        seen = set()
        eligible_unique: List[str] = []
        for c in eligible:
            if c not in seen:
                seen.add(c)
                eligible_unique.append(c)

        max_k = self.max_vars if self.max_vars is not None else len(eligible_unique)
        max_k = max(0, min(max_k, len(eligible_unique)))

        for name in ("RE", "RE_ELAST", "RE_BASE"):
            if name not in self.allowed_models:
                continue
            for k in range(0, max_k + 1):
                for combo in combinations(eligible_unique, k):
                    yield self._re_spec(name, list(combo))

    def _base_spec(self, name: str) -> dict:
        form_type, random_type = MODEL_FORM_RANDOM[name]

        if name == "FLAT":
            spec = {
                "name": name,
                "form": "flat",
                "random": "none",
                "upper": [],
                "lower": [],
                "form_cols": ["LENGTH"],
                "mundlak": list(CANONICAL_MUNDLAK_POOL),
                "mundlak_vars": list(CANONICAL_MUNDLAK_POOL),
                "est_length": "MLE",
            }
        elif name == "HIER":
            spec = {
                "name": name,
                "form": "hier",
                "random": "none",
                "upper": list(CANONICAL_UPPER_POOL),
                "lower": [],
                "form_cols": list(CANONICAL_UPPER_POOL),
                "mundlak": list(CANONICAL_MUNDLAK_POOL),
                "mundlak_vars": list(CANONICAL_MUNDLAK_POOL),
                "est_length": "MLE",
            }
        else:  # RE, RE_ELAST, RE_BASE
            spec = {
                "name": name,
                "form": form_type,
                "random": random_type,
                "upper": list(CANONICAL_UPPER_POOL),
                "lower": list(CANONICAL_LOWER_POOL),
                "form_cols": list(CANONICAL_UPPER_POOL),
                "mundlak": list(CANONICAL_MUNDLAK_POOL),
                "mundlak_vars": list(CANONICAL_MUNDLAK_POOL),
                "est_length": "MLE",
            }
        return spec

    def _re_spec(self, name: str, combo: List[str]) -> dict:
        form_type, random_type = MODEL_FORM_RANDOM[name]

        upper = list(combo)
        lower: List[str] = []
        form_cols = list(CANONICAL_UPPER_POOL)

        return {
            "name": name,
            "form": form_type,
            "random": random_type,
            "upper": upper,
            "lower": lower,
            "form_cols": form_cols,
            "mundlak": list(CANONICAL_MUNDLAK_POOL),
            "mundlak_vars": list(CANONICAL_MUNDLAK_POOL),
            "est_length": "MLE",
        }

    @staticmethod
    def spec_key(spec: dict) -> str:
        """Clave canonica (SHA-256) para cache y deduplicacion."""
        payload = json.dumps({
            "name": spec["name"], "form": spec["form"], "random": spec["random"],
            "upper": spec["upper"], "lower": spec["lower"],
            "form_cols": spec.get("form_cols", []),
            "mundlak": spec.get("mundlak", []),
            "mundlak_vars": spec.get("mundlak_vars", []),
            "est_length": spec.get("est_length", "MLE"),
            "N_DRAWS": N_DRAWS, "SEED": SEED_JAX,
        }, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ===========================================================================
# Cache con persistencia por lotes (no por iteracion ni por hit)
# ===========================================================================

class SpecCache:
    """Cache de especificaciones con escritura atomica y por lotes.

    - Lectura: acierto inmediato sin escritura.
    - Escritura: se acumulan en memoria y se persisten en disco solo:
        a) cada `flush_every` evaluaciones reales (si > 0), o
        b) al cerrar (close()) / reinicio.
    - Escritura atomica: write to temp + os.replace.
    """

    def __init__(self, path: Path, enabled: bool = True,
                 flush_every: int = 0):
        self.path = path
        self.enabled = enabled
        self.flush_every = flush_every
        self._data: dict = {}
        self._dirty = False
        self._real_count_since_flush = 0
        if enabled and path.exists():
            try:
                with open(path, "rb") as fh:
                    self._data = pickle.load(fh)
                if not isinstance(self._data, dict):
                    self._data = {}
            except Exception:
                self._data = {}

    def get(self, key: str) -> Optional[object]:
        if not self.enabled:
            return None
        return self._data.get(key)

    def put(self, key: str, value: object, count_real: bool = True) -> None:
        if not self.enabled:
            return
        self._data[key] = value
        self._dirty = True
        if count_real:
            self._real_count_since_flush += 1
            if self.flush_every > 0 and \
               self._real_count_since_flush >= self.flush_every:
                self.flush()

    def flush(self) -> None:
        if not self.enabled or not self._dirty:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        with open(tmp, "wb") as fh:
            pickle.dump(self._data, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, self.path)
        self._dirty = False
        self._real_count_since_flush = 0

    def close(self) -> None:
        self.flush()

    def __len__(self) -> int:
        return len(self._data)


# ===========================================================================
# Ejecutor JAX seguro (secuencial, sin ThreadPoolExecutor sobre objetos JAX)
# ===========================================================================

class JAXSafeEvaluator:
    """Ejecuta fit() de forma secuencial para evitar contencion de VRAM
    y condiciones de carrera con JAX.

    TEST_Mario usa JAX internamente; llamar a fit desde hilos concurrentes
    puede saturar VRAM o generar race conditions. Este evaluador ejecuta
    uno a uno, lo cual es seguro y determinista.
    """

    def __init__(self, ctx: SearchContext,
                 cache: Optional[SpecCache] = None,
                 nfe: Optional[NFECounter] = None,
                 alpha: float = DEFAULT_ALPHA,
                 stat_kind: str = "z",
                 exempt: Tuple[str, ...] = ()):
        self.ctx = ctx
        self.cache = cache
        self.nfe = nfe if nfe is not None else NFECounter()
        self.alpha = alpha
        self.stat_kind = stat_kind
        self.exempt = set(exempt)

    def evaluate(self, spec: dict,
                 upper_pool: Tuple[str, ...],
                 lower_pool: Tuple[str, ...],
                 mundlak_pool: Tuple[str, ...]) -> Tuple[float, int, int, int, str, dict]:
        """Evalua una especificacion y retorna
        (lnL, k, bic, conv, message, coef_table).

        Usa cache si está habilitado. Incrementa NFE solo en evaluaciones reales.
        """
        key = SpecGenerator.spec_key(spec)
        if self.cache is not None:
            cached = self.cache.get(key)
            if cached is not None:
                self.nfe.record_hit()
                return (cached["lnL"], cached["k"], cached["bic"],
                        cached["conv"], cached["message"],
                        cached["coef_table"])

        fit = _fit_model(spec, self.ctx, upper_pool, lower_pool, mundlak_pool)
        self.nfe.record_real()

        coef_table = wm.coef_table(fit)
        lnL = float(getattr(fit, "lnL", np.nan))
        k = int(getattr(fit.m, "k", 0))
        bic = float(getattr(fit, "bic", np.nan))
        conv = int(getattr(fit, "converged", 0))
        message = str(getattr(fit, "message", ""))

        result = (lnL, k, bic, conv, message, coef_table)

        if self.cache is not None:
            self.cache.put(key, {
                "lnL": lnL, "k": k, "bic": bic, "conv": conv,
                "message": message, "coef_table": coef_table,
            })

        return result


# ===========================================================================
# Funcion de fitness con penalidad graduada
# ===========================================================================

@dataclass
class FitnessResult:
    fitness: float          # menor es mejor (BIC con penalidad graduada)
    bic: float              # BIC puro (para ranking y reporte)
    lnL: float
    k: int
    conv: int
    n_insig: int            # numero de parametros no significativos
    p_max: float            # p-valor maximo (o 1.0 si ninguno)
    penalty: float          # penalidad acumulada aplicada
    message: str
    coef_table: dict


def compute_fitness(fit, alpha: float = DEFAULT_ALPHA,
                    stat_kind: str = "z",
                    exempt: Tuple[str, ...] = ()) -> FitnessResult:
    """Calcula fitness con penalidad graduada.

    - Si no convence o lnL no es finito: fitness = +inf (inviable estricto).
    - Si hay parametros no significativos (fuera de `exempt`):
        penalty = sum(max(0, p - alpha)) para cada parametro no significativo.
        Esto da gradiente suave: cuanto mas lejos del umbral, mas penalidad.
    - fitness = bic + penalty.
    """
    exempt_set = set(exempt)
    try:
        coef_table = wm.coef_table(fit)
    except Exception:
        import pandas as _pd
        coef_table = _pd.DataFrame(columns=["parameter", "estimate", "se",
                                            "z", "p_value", "sig"])

    lnL = float(getattr(fit, "lnL", np.nan))
    k = int(getattr(fit, "k", 0))
    bic = float(getattr(fit, "bic", np.nan))
    conv = int(getattr(fit, "conv", 0))
    message = str(getattr(fit, "message", ""))

    # Inviable estricto: no converge o lnL/BIC no finitos.
    if not _is_finite_number(lnL) or not _is_finite_number(bic) or conv != 1:
        return FitnessResult(
            fitness=float("inf"), bic=float("inf"), lnL=lnL, k=k, conv=conv,
            n_insig=0, p_max=1.0, penalty=0.0,
            message=f"inviable (conv={conv}, lnL={lnL}, bic={bic})",
            coef_table=coef_table,
        )

    # Contar parametros no significativos (no exentos) y penalidad graduada.
    # coef_table es un pd.DataFrame con columnas: parameter, estimate, se, z,
    # p_value, sig (sig son estrellas de stars(p), no un booleano; usamos
    # p_value y alpha para decidir significancia).
    n_insig = 0
    penalty = 0.0
    p_max = 0.0
    try:
        for _, row in coef_table.iterrows():
            param_name = str(row.get("parameter", ""))
            if param_name in exempt_set:
                continue
            p_val = row.get("p_value", np.nan)
            try:
                p_val = float(p_val)
            except (TypeError, ValueError):
                p_val = np.nan
            if not _is_finite_number(p_val):
                # boundary (sigma < 1e-4) o sin error estandar:
                # no significativo, penalidad maxima (p = 1).
                n_insig += 1
                penalty += max(0.0, 1.0 - alpha)
                p_max = max(p_max, 1.0)
                continue
            sig = p_val <= alpha
            if not sig:
                n_insig += 1
                penalty += max(0.0, p_val - alpha)
            p_max = max(p_max, p_val)
    except Exception:
        pass

    fitness = bic + penalty
    return FitnessResult(
        fitness=fitness, bic=bic, lnL=lnL, k=k, conv=conv,
        n_insig=n_insig, p_max=p_max if p_max > 0 else 1.0,
        penalty=penalty, message=message, coef_table=coef_table,
    )


def evaluate_fitness(spec: dict, evaluator: JAXSafeEvaluator,
                     upper_pool: Tuple[str, ...],
                     lower_pool: Tuple[str, ...],
                     mundlak_pool: Tuple[str, ...]) -> FitnessResult:
    """Evalua una espec y devuelve FitnessResult (usa compute_fitness)."""
    lnL, k, bic, conv, message, coef_table = evaluator.evaluate(
        spec, upper_pool, lower_pool, mundlak_pool)

    class _FitLike:
        pass
    fl = _FitLike()
    fl.lnL = lnL
    fl.k = k
    fl.bic = bic
    fl.conv = conv
    fl.message = message
    return compute_fitness(fl, alpha=evaluator.alpha,
                           stat_kind=evaluator.stat_kind,
                           exempt=evaluator.exempt)


# ===========================================================================
# Mutacion con progreso garantizado
# ===========================================================================

class Mutator:
    """Operador de mutacion que nunca devuelve un estado identico.

    Si una mutacion propuesta queda bloqueada por restricciones (max_vars,
    modelo no permitido, etc.), se reintentan hasta N veces con configuraciones
    distintas. Si todas fallan, se aplica una mutacion de fallback garantizada
    (anadir/remover una variable) que sí cambia el estado.
    """

    def __init__(self, upper_pool: Sequence[str], lower_pool: Sequence[str],
                 mundlak_pool: Sequence[str], max_vars: Optional[int],
                 allowed_models: Sequence[str], seed: int = DEFAULT_SEED,
                 max_attempts: int = 50):
        self.upper_pool = list(upper_pool)
        self.lower_pool = list(lower_pool)
        self.mundlak_pool = list(mundlak_pool)
        self.max_vars = max_vars
        self.allowed_models = set(allowed_models)
        self.rng = random.Random(seed)
        self.max_attempts = max_attempts
        self._all_eligible = self._unique(self.upper_pool + self.lower_pool +
                                          self.mundlak_pool)

    @staticmethod
    def _unique(seq: Sequence[str]) -> List[str]:
        seen = set()
        out = []
        for x in seq:
            if x not in seen:
                seen.add(x)
                out.append(x)
        return out

    def mutate(self, spec: dict) -> dict:
        """Devuelve una copia mutada de `spec` que difiere del original."""
        original_key = json.dumps(spec, sort_keys=True)
        for _ in range(self.max_attempts):
            candidate = self._attempt(spec)
            if json.dumps(candidate, sort_keys=True) != original_key:
                return candidate
        # Fallback garantizado: toggle de una variable upper.
        return self._fallback(spec)

    def _attempt(self, spec: dict) -> dict:
        import copy
        candidate = copy.deepcopy(spec)
        op = self.rng.choice(["add_upper", "remove_upper", "toggle_mundlak",
                              "switch_model", "perturb_random"])

        if op == "add_upper":
            pool = [c for c in self._all_eligible
                    if c not in candidate["upper"]]
            if pool and (self.max_vars is None or
                         len(candidate["upper"]) < self.max_vars):
                candidate["upper"].append(self.rng.choice(pool))
                # Actualizar form_cols si es hier.
                if candidate["form"] == "hier":
                    fc = candidate.get("form_cols", [])
                    if candidate["upper"][-1] not in fc:
                        fc.append(candidate["upper"][-1])
                        candidate["form_cols"] = fc
        elif op == "remove_upper":
            if candidate["upper"]:
                removed = candidate["upper"].pop(self.rng.randrange(
                    len(candidate["upper"])))
                fc = candidate.get("form_cols", [])
                candidate["form_cols"] = [f for f in fc if f != removed]
        elif op == "toggle_mundlak":
            if self.mundlak_pool:
                var = self.rng.choice(self.mundlak_pool)
                mv = candidate.get("mundlak_vars", [])
                if var in mv:
                    mv.remove(var)
                else:
                    mv.append(var)
                candidate["mundlak_vars"] = mv
        elif op == "switch_model":
            current = candidate["name"]
            others = [m for m in self.allowed_models if m != current]
            if others:
                candidate["name"] = self.rng.choice(others)
                candidate = self._reshape_for_model(candidate)
        elif op == "perturb_random":
            if self.lower_pool:
                var = self.rng.choice(self.lower_pool)
                if var in candidate["lower"]:
                    candidate["lower"].remove(var)
                else:
                    candidate["lower"].append(var)

        return candidate

    def _reshape_for_model(self, spec: dict) -> dict:
        """Ajusta form/random/upper/lower/form_cols al nuevo modelo."""
        name = spec["name"]
        form_type, random_type = MODEL_FORM_RANDOM[name]

        if name == "FLAT":
            spec["form"] = "flat"
            spec["random"] = "none"
            spec["upper"] = []
            spec["lower"] = []
            spec["form_cols"] = ["LENGTH"]
        elif name == "HIER":
            spec["form"] = "hier"
            spec["random"] = "none"
            spec["upper"] = list(CANONICAL_UPPER_POOL)
            spec["lower"] = []
            spec["form_cols"] = list(CANONICAL_UPPER_POOL)
        else:  # RE, RE_ELAST, RE_BASE
            spec["form"] = form_type
            spec["random"] = random_type
            spec["upper"] = list(CANONICAL_UPPER_POOL)
            spec["lower"] = list(CANONICAL_LOWER_POOL)
            spec["form_cols"] = list(CANONICAL_UPPER_POOL)

        spec["mundlak"] = list(CANONICAL_MUNDLAK_POOL)
        spec["mundlak_vars"] = list(CANONICAL_MUNDLAK_POOL)
        return spec

    def _fallback(self, spec: dict) -> dict:
        """Mutacion de fallback que garantiza cambio de estado."""
        import copy
        candidate = copy.deepcopy(spec)
        if candidate["upper"] and self.rng.random() < 0.5:
            candidate["upper"].pop()
            if candidate["form"] == "hier":
                fc = candidate.get("form_cols", [])
                if fc:
                    fc.pop()
                    candidate["form_cols"] = fc
        else:
            pool = [c for c in self._all_eligible
                    if c not in candidate["upper"]]
            if pool:
                candidate["upper"].append(self.rng.choice(pool))
                if candidate["form"] == "hier":
                    fc = candidate.get("form_cols", [])
                    fc.append(candidate["upper"][-1])
                    candidate["form_cols"] = fc
        return candidate


# ===========================================================================
# Busqueda Simulated Annealing con calibracion de temperatura
# ===========================================================================

@dataclass
class IterationRecord:
    iteration: int
    restart: int
    temperature: float
    fitness: float
    bic: float
    accepted: bool
    nfe_real: int
    nfe_hits: int
    timestamp: str


@dataclass
class SARunResult:
    seed: int
    best_spec: dict
    best_fitness: float
    best_bic: float
    best_lnL: float
    best_k: int
    best_conv: int
    best_n_insig: int
    best_p_max: float
    nfe: NFECounter
    iterations: int
    restarts: int
    convergence: List[IterationRecord]  # historial por iteracion
    t0_used: float
    elapsed_seconds: float


class SASearch:
    """Simulated Annealing con temperatura auto-calibrada y seguimiento NFE."""

    def __init__(self, config: SearchConfig,
                 generator: SpecGenerator,
                 evaluator: JAXSafeEvaluator,
                 mutator: Mutator,
                 upper_pool: Tuple[str, ...],
                 lower_pool: Tuple[str, ...],
                 mundlak_pool: Tuple[str, ...]):
        self.config = config
        self.generator = generator
        self.evaluator = evaluator
        self.mutator = mutator
        self.upper_pool = upper_pool
        self.lower_pool = lower_pool
        self.mundlak_pool = mundlak_pool

    def run(self, seed: int) -> SARunResult:
        rng = random.Random(seed)
        rng_spec = random.Random(seed + 1)

        # --- Calibracion de temperatura desde muestras de Delta-fitness ---
        t0 = self.config.t0
        if t0 <= 0:
            t0 = self._calibrate_t0(rng_spec)

        # Estado inicial: espec valida aleatoria del generador.
        all_specs = list(self.generator.generate_all())
        if not all_specs:
            raise RuntimeError("El generador produjo 0 especificaciones.")
        current_spec = rng.choice(all_specs)
        current_fit = self._evaluate_spec(current_spec)
        current_fitness = current_fit.fitness

        best_spec = dict(current_spec)
        best_fitness = current_fitness
        best_fit = current_fit

        convergence: List[IterationRecord] = []
        nfe_at_start = self.evaluator.nfe.total

        temperature = t0

        for restart in range(self.config.restarts):
            # Reiniciar estado a mejor conocido (o aleatorio en restart > 0).
            if restart > 0 and rng.random() < 0.3:
                current_spec = rng.choice(all_specs)
                current_fit = self._evaluate_spec(current_spec)
                current_fitness = current_fit.fitness
            else:
                current_spec = dict(best_spec)
                current_fit = best_fit
                current_fitness = best_fitness

            for it in range(self.config.iterations):
                iter_global = restart * self.config.iterations + it

                # Propuesta de vecino.
                neighbor_spec = self.mutator.mutate(current_spec)
                # Garantizar que no sea idéntico (defensa adicional).
                guard = 0
                while json.dumps(neighbor_spec, sort_keys=True) == \
                      json.dumps(current_spec, sort_keys=True) and guard < 10:
                    neighbor_spec = self.mutator.mutate(current_spec)
                    guard += 1

                neighbor_fit = self._evaluate_spec(neighbor_spec)
                neighbor_fitness = neighbor_fit.fitness

                delta = neighbor_fitness - current_fitness
                accepted = False
                if delta <= 0:
                    accepted = True
                elif temperature > 0:
                    prob = math.exp(-delta / temperature)
                    accepted = rng.random() < prob

                if accepted:
                    current_spec = neighbor_spec
                    current_fit = neighbor_fit
                    current_fitness = neighbor_fitness
                    if current_fitness < best_fitness:
                        best_fitness = current_fitness
                        best_fit = neighbor_fit
                        best_spec = dict(current_spec)

                # Enfriamiento geometrico.
                temperature *= self.config.cooling

                convergence.append(IterationRecord(
                    iteration=iter_global,
                    restart=restart,
                    temperature=temperature,
                    fitness=current_fitness,
                    bic=current_fit.bic,
                    accepted=accepted,
                    nfe_real=self.evaluator.nfe.real_evaluations,
                    nfe_hits=self.evaluator.nfe.cache_hits,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                ))

        elapsed = 0.0  # se rellena por el orquestador
        nfe = NFECounter(
            real_evaluations=self.evaluator.nfe.real_evaluations -
            nfe_at_start,
            cache_hits=self.evaluator.nfe.cache_hits,
        )

        return SARunResult(
            seed=seed,
            best_spec=best_spec,
            best_fitness=best_fitness,
            best_bic=best_fit.bic,
            best_lnL=best_fit.lnL,
            best_k=best_fit.k,
            best_conv=best_fit.conv,
            best_n_insig=best_fit.n_insig,
            best_p_max=best_fit.p_max,
            nfe=nfe,
            iterations=self.config.iterations,
            restarts=self.config.restarts,
            convergence=convergence,
            t0_used=t0,
            elapsed_seconds=elapsed,
        )

    def _evaluate_spec(self, spec: dict) -> FitnessResult:
        return evaluate_fitness(spec, self.evaluator,
                                self.upper_pool, self.lower_pool,
                                self.mundlak_pool)

    def _calibrate_t0(self, rng: random.Random) -> float:
        """Estima T0 a partir de la desviacion estandar de Delta-fitness.

        Muestra pares de especificaciones aleatorias vecinas y calcula
        |delta_fitness|. T0 se ajusta para que la aceptacion inicial de
        movimientos peores sea ~0.8 (estandar en SA).
        """
        all_specs = list(self.generator.generate_all())
        if len(all_specs) < 2:
            return 20.0

        deltas: List[float] = []
        for _ in range(self.config.calib_samples):
            s1 = rng.choice(all_specs)
            s2 = self.mutator.mutate(s1)
            f1 = self._evaluate_spec(s1).fitness
            f2 = self._evaluate_spec(s2).fitness
            deltas.append(abs(f2 - f1))

        if not deltas:
            return 20.0
        sigma = float(np.std(deltas)) if len(deltas) > 1 else float(deltas[0])
        if sigma <= 0:
            return 20.0
        # P(aceptar peor) = exp(-delta / T) ~= 0.8 => T = -delta / ln(0.8)
        median_delta = float(np.median(deltas))
        t0 = -median_delta / math.log(0.8)
        return max(t0, 1.0)


# ===========================================================================
# Busqueda exhaustiva basada en generador (sin listas gigantes)
# ===========================================================================

@dataclass
class ExhaustiveResult:
    best_spec: dict
    best_fitness: float
    best_bic: float
    best_lnL: float
    best_k: int
    best_conv: int
    total_evaluated: int
    cache_hits: int
    elapsed_seconds: float


class ExhaustiveSearch:
    """Busqueda exhaustiva por generador perezoso.

    No materializa todas las combinaciones; itera sobre el generador y
    descarta inviables rapidamente. Adecuado para espacios de hasta cientos
    de miles de especificaciones con flush de cache periodico.
    """

    def __init__(self, config: SearchConfig,
                 generator: SpecGenerator,
                 evaluator: JAXSafeEvaluator,
                 upper_pool: Tuple[str, ...],
                 lower_pool: Tuple[str, ...],
                 mundlak_pool: Tuple[str, ...]):
        self.config = config
        self.generator = generator
        self.evaluator = evaluator
        self.upper_pool = upper_pool
        self.lower_pool = lower_pool
        self.mundlak_pool = mundlak_pool

    def run(self) -> ExhaustiveResult:
        best_spec: Optional[dict] = None
        best_fitness = float("inf")
        best_fit: Optional[FitnessResult] = None
        total = 0
        t_start = time.perf_counter()

        for spec in self.generator.generate_all():
            fit = evaluate_fitness(spec, self.evaluator,
                                   self.upper_pool, self.lower_pool,
                                   self.mundlak_pool)
            total += 1
            if fit.fitness < best_fitness:
                best_fitness = fit.fitness
                best_fit = fit
                best_spec = dict(spec)

        elapsed = time.perf_counter() - t_start
        if best_fit is None:
            best_fit = FitnessResult(
                fitness=float("inf"), bic=float("inf"), lnL=float("nan"),
                k=0, conv=0, n_insig=0, p_max=1.0, penalty=0.0,
                message="no specs evaluated", coef_table={},
            )
        return ExhaustiveResult(
            best_spec=best_spec if best_spec is not None else {},
            best_fitness=best_fitness,
            best_bic=best_fit.bic,
            best_lnL=best_fit.lnL,
            best_k=best_fit.k,
            best_conv=best_fit.conv,
            total_evaluated=total,
            cache_hits=self.evaluator.nfe.cache_hits,
            elapsed_seconds=elapsed,
        )


# ===========================================================================
# Orquestador multi-semilla con estadisticas agregadas
# ===========================================================================

@dataclass
class SearchSummary:
    mode: str
    n_seeds: int
    seeds: Tuple[int, ...]
    best_overall_fitness: float
    best_overall_bic: float
    best_overall_spec: dict
    median_bic: float
    iqr_bic: Tuple[float, float]  # (Q1, Q3)
    worst_bic: float
    mean_nfe_real: float
    total_cache_hits: int
    convergence_by_seed: Dict[int, List[IterationRecord]]
    elapsed_seconds: float


class MultiSeedOrchestrator:
    """Ejecuta varias corridas con diferentes semillas y agrega estadisticas."""

    def __init__(self, config: SearchConfig,
                 generator: SpecGenerator,
                 evaluator: JAXSafeEvaluator,
                 mutator: Optional[Mutator] = None,
                 upper_pool: Tuple[str, ...] = DEFAULT_UPPER_POOL,
                 lower_pool: Tuple[str, ...] = DEFAULT_LOWER_POOL,
                 mundlak_pool: Tuple[str, ...] = DEFAULT_MUNDLAK_POOL):
        self.config = config
        self.generator = generator
        self.evaluator = evaluator
        self.mutator = mutator
        self.upper_pool = upper_pool
        self.lower_pool = lower_pool
        self.mundlak_pool = mundlak_pool

    def run(self) -> Tuple[SearchSummary, List[SARunResult]]:
        if self.config.mode == "sa":
            return self._run_sa_multi()
        else:
            return self._run_exhaustive()

    def _run_sa_multi(self) -> Tuple[SearchSummary, List[SARunResult]]:
        runs: List[SARunResult] = []
        t_start = time.perf_counter()

        for seed in self.config.seed_list:
            search = SASearch(self.config, self.generator, self.evaluator,
                              self.mutator,
                              self.upper_pool, self.lower_pool,
                              self.mundlak_pool)
            run = search.run(seed)
            runs.append(run)
            # Flush periodico de cache entre semillas.
            if self.config.cache_flush_every > 0 and \
               self.evaluator.cache is not None:
                self.evaluator.cache.flush()

        bic_values = [r.best_bic for r in runs if _is_finite_number(r.best_bic)]
        if bic_values:
            bic_values.sort()
            best_bic = bic_values[0]
            worst_bic = bic_values[-1]
            median_bic = float(np.median(bic_values))
            q1 = float(np.percentile(bic_values, 25))
            q3 = float(np.percentile(bic_values, 75))
        else:
            best_bic = float("inf")
            worst_bic = float("inf")
            median_bic = float("inf")
            q1 = q3 = float("inf")

        best_run = min(runs, key=lambda r: r.best_bic) if runs else None
        best_spec = best_run.best_spec if best_run else {}

        convergence_by_seed: Dict[int, List[IterationRecord]] = {}
        for r in runs:
            convergence_by_seed[r.seed] = r.convergence

        summary = SearchSummary(
            mode="sa",
            n_seeds=len(self.config.seed_list),
            seeds=tuple(self.config.seed_list),
            best_overall_fitness=best_run.best_fitness if best_run else float("inf"),
            best_overall_bic=best_bic,
            best_overall_spec=best_spec,
            median_bic=median_bic,
            iqr_bic=(q1, q3),
            worst_bic=worst_bic,
            mean_nfe_real=float(np.mean([r.nfe.real_evaluations for r in runs])) if runs else 0.0,
            total_cache_hits=sum(r.nfe.cache_hits for r in runs),
            convergence_by_seed=convergence_by_seed,
            elapsed_seconds=time.perf_counter() - t_start,
        )
        return summary, runs

    def _run_exhaustive(self) -> Tuple[SearchSummary, List[SARunResult]]:
        search = ExhaustiveSearch(self.config, self.generator, self.evaluator,
                                  self.upper_pool, self.lower_pool,
                                  self.mundlak_pool)
        result = search.run()

        summary = SearchSummary(
            mode="exhaustive",
            n_seeds=1,
            seeds=(self.config.seed,),
            best_overall_fitness=result.best_fitness,
            best_overall_bic=result.best_bic,
            best_overall_spec=result.best_spec,
            median_bic=result.best_bic,
            iqr_bic=(result.best_bic, result.best_bic),
            worst_bic=result.best_bic,
            mean_nfe_real=float(result.total_evaluated),
            total_cache_hits=result.cache_hits,
            convergence_by_seed={self.config.seed: []},
            elapsed_seconds=result.elapsed_seconds,
        )
        return summary, []


# ===========================================================================
# Escritura de salidas (CSV y Markdown) con trazabilidad NFE y convergencia
# ===========================================================================

def _spec_to_row(spec: dict, prefix: str = "") -> dict:
    return {
        f"{prefix}name": spec.get("name", ""),
        f"{prefix}form": spec.get("form", ""),
        f"{prefix}random": spec.get("random", ""),
        f"{prefix}upper": "|".join(spec.get("upper", [])),
        f"{prefix}lower": "|".join(spec.get("lower", [])),
        f"{prefix}form_cols": "|".join(spec.get("form_cols", [])),
        f"{prefix}mundlak": "|".join(spec.get("mundlak", [])),
        f"{prefix}mundlak_vars": "|".join(spec.get("mundlak_vars", [])),
        f"{prefix}est_length": spec.get("est_length", ""),
    }


def write_csv_outputs(out_dir: Path, summary: SearchSummary,
                      runs: List[SARunResult],
                      canonical_results: List[CanonicalResult],
                      config: SearchConfig,
                      nfe_global: NFECounter) -> List[Path]:
    """Escribe todos los CSV de salida y retorna las rutas escritas."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    # 1) Resumen de corridas (multi-semilla).
    rows = []
    for r in runs:
        rows.append({
            "seed": r.seed,
            "best_bic": r.best_bic,
            "best_fitness": r.best_fitness,
            "best_lnL": r.best_lnL,
            "best_k": r.best_k,
            "best_conv": r.best_conv,
            "nfe_real": r.nfe.real_evaluations,
            "nfe_hits": r.nfe.cache_hits,
            "t0_used": r.t0_used,
            "iterations": r.iterations,
            "restarts": r.restarts,
            "elapsed_seconds": r.elapsed_seconds,
        })
    if rows:
        path = out_dir / "mh_search_runs_summary.csv"
        _write_csv(path, rows)
        written.append(path)

    # 2) Mejor especificacion por corrida (detalle).
    detail_rows = []
    for r in runs:
        row = {"seed": r.seed, "best_bic": r.best_bic,
               "best_fitness": r.best_fitness}
        row.update(_spec_to_row(r.best_spec, "best_"))
        detail_rows.append(row)
    if detail_rows:
        path = out_dir / "mh_search_best_specs.csv"
        _write_csv(path, detail_rows)
        written.append(path)

    # 3) Modelos canonicos.
    canon_rows = []
    for c in canonical_results:
        row = {
            "name": c.name, "lnL": c.lnL, "k": c.k, "bic": c.bic,
            "conv": c.conv, "nfe": c.nfe, "cache_hit": int(c.cache_hit),
            "message": c.message,
        }
        row.update(_spec_to_row({
            "form": c.form, "random": c.random, "upper": c.upper,
            "lower": c.lower, "mundlak": c.mundlak,
            "mundlak_vars": c.mundlak_vars, "est_length": c.est_length,
            "name": c.name,
        }))
        canon_rows.append(row)
    if canon_rows:
        path = out_dir / "mh_search_canonical.csv"
        _write_csv(path, canon_rows)
        written.append(path)

    # 4) NFE global y estadisticas agregadas.
    agg_rows = [{
        "mode": config.mode,
        "n_seeds": config.n_seeds,
        "nfe_real_global": nfe_global.real_evaluations,
        "nfe_hits_global": nfe_global.cache_hits,
        "nfe_hit_rate": nfe_global.hit_rate,
        "best_overall_bic": summary.best_overall_bic,
        "median_bic": summary.median_bic,
        "iqr_q1": summary.iqr_bic[0],
        "iqr_q3": summary.iqr_bic[1],
        "worst_bic": summary.worst_bic,
        "elapsed_seconds": summary.elapsed_seconds,
    }]
    path = out_dir / "mh_search_aggregate.csv"
    _write_csv(path, agg_rows)
    written.append(path)

    # 5) Curvas de convergencia (una fila por iteracion, por semilla).
    conv_rows = []
    for seed, records in summary.convergence_by_seed.items():
        for rec in records:
            conv_rows.append({
                "seed": seed,
                "iteration": rec.iteration,
                "restart": rec.restart,
                "temperature": rec.temperature,
                "fitness": rec.fitness,
                "bic": rec.bic,
                "accepted": int(rec.accepted),
                "nfe_real_cumulative": rec.nfe_real,
                "nfe_hits_cumulative": rec.nfe_hits,
                "timestamp": rec.timestamp,
            })
    if conv_rows:
        path = out_dir / "mh_search_convergence.csv"
        _write_csv(path, conv_rows)
        written.append(path)

    return written


def _write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    import csv
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_markdown_outputs(out_dir: Path, summary: SearchSummary,
                           runs: List[SARunResult],
                           canonical_results: List[CanonicalResult],
                           config: SearchConfig,
                           nfe_global: NFECounter) -> List[Path]:
    """Escribe el reporte Markdown principal y retorna rutas escritas."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    lines: List[str] = []
    lines.append("# Busqueda Metaheuristica NB2 - Washington (Refactorizada)")
    lines.append("")
    lines.append(f"- Fecha: {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"- Dispositivo JAX: `{config.jax_platform}` (solicitado: `{config.device}`, efectivo: `{_JAX_DEVICE}`)")
    lines.append(f"- Modo: `{config.mode}`")
    lines.append(f"- Semillas: `{', '.join(str(s) for s in config.seed_list)}`")
    lines.append(f"- Numero de corridas: `{config.n_seeds}`")
    lines.append(f"- Alpha: `{config.alpha}` | Stat kind: `{config.stat_kind}`")
    lines.append(f"- Exentos: `{', '.join(config.exempt) if config.exempt else 'ninguno'}`")
    lines.append(f"- Max vars: `{config.max_vars if config.max_vars is not None else 'ilimitado'}`")
    lines.append(f"- Pools upper: `{', '.join(config.upper_pool)}`")
    lines.append(f"- Pools lower: `{', '.join(config.lower_pool)}`")
    lines.append(f"- Pools mundlak: `{', '.join(config.mundlak_pool)}`")
    lines.append("")

    # Resumen agregado.
    lines.append("## Resumen agregado (multi-semilla)")
    lines.append("")
    lines.append(f"- Mejor BIC overall: `{summary.best_overall_bic:.4f}`")
    lines.append(f"- Mediana BIC: `{summary.median_bic:.4f}`")
    lines.append(f"- IQR (Q1-Q3): `({summary.iqr_bic[0]:.4f}, {summary.iqr_bic[1]:.4f})`")
    lines.append(f"- Peor BIC: `{summary.worst_bic:.4f}`")
    lines.append(f"- NFE reales (global): `{nfe_global.real_evaluations}`")
    lines.append(f"- Cache hits (global): `{nfe_global.cache_hits}`")
    lines.append(f"- Tasa de aciertos cache: `{nfe_global.hit_rate:.3f}`")
    lines.append(f"- Tiempo transcurrido: `{summary.elapsed_seconds:.2f} s`")
    lines.append("")

    # Mejores especificaciones por corrida.
    lines.append("## Mejor especificacion por corrida")
    lines.append("")
    lines.append("| Seed | BIC | Fitness | lnL | k | conv | NFE real | NFE hit | T0 usado |")
    lines.append("|------|-----|---------|-----|---|------|----------|---------|----------|")
    for r in runs:
        lines.append(f"| {r.seed} | {r.best_bic:.4f} | {r.best_fitness:.4f} | "
                     f"{r.best_lnL:.4f} | {r.best_k} | {r.best_conv} | "
                     f"{r.nfe.real_evaluations} | {r.nfe.cache_hits} | "
                     f"{r.t0_used:.2f} |")
    lines.append("")

    # Mejor overall.
    lines.append("## Mejor especificacion overall")
    lines.append("")
    if summary.best_overall_spec:
        lines.append("| Campo | Valor |")
        lines.append("|-------|-------|")
        lines.append(f"| Modelo | `{summary.best_overall_spec.get('name', '')}` |")
        lines.append(f"| BIC | `{summary.best_overall_bic:.4f}` |")
        lines.append(f"| Fitness | `{summary.best_overall_fitness:.4f}` |")
        for key in ("form", "random", "upper", "lower", "mundlak", "mundlak_vars"):
            val = summary.best_overall_spec.get(key, [])
            lines.append(f"| {key} | `{' | '.join(val) if val else '-'}` |")
    lines.append("")

    # Modelos canonicos.
    lines.append("## Modelos canonicos (validacion obligatoria)")
    lines.append("")
    lines.append("| Modelo | lnL | k | BIC | conv | NFE | Cache hit | Mensaje |")
    lines.append("|--------|-----|---|-----|------|-----|-----------|---------|")
    for c in canonical_results:
        lines.append(f"| {c.name} | {c.lnL:.4f} | {c.k} | {c.bic:.4f} | "
                     f"{c.conv} | {c.nfe} | {int(c.cache_hit)} | {c.message} |")
    lines.append("")

    # Curvas de convergencia (resumen por semilla).
    lines.append("## Convergencia por semilla (ultimo registro por corrida)")
    lines.append("")
    lines.append("| Seed | Iteraciones | BIC final | Fitness final | NFE real |")
    lines.append("|------|-------------|-----------|---------------|----------|")
    for seed, records in summary.convergence_by_seed.items():
        if records:
            last = records[-1]
            lines.append(f"| {seed} | {len(records)} | {last.bic:.4f} | "
                         f"{last.fitness:.4f} | {last.nfe_real} |")
        else:
            lines.append(f"| {seed} | - | - | - | - |")
    lines.append("")

    path = out_dir / "mh_search_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    written.append(path)

    return written


# ===========================================================================
# Funcion principal de ejecucion
# ===========================================================================

def run_search(mode: str = "sa", iterations: int = DEFAULT_ITERATIONS,
               restarts: int = DEFAULT_RESTARTS, t0: float = DEFAULT_T0,
               cooling: float = DEFAULT_COOLING, alpha: float = DEFAULT_ALPHA,
               stat_kind: str = "z", exempt: Tuple[str, ...] = (),
               seed: int = DEFAULT_SEED, out_dir: str = "mh_search_full32_output",
               max_vars: Optional[int] = DEFAULT_MAX_VARS,
               validate_canonical: bool = True,
               models: Optional[Tuple[str, ...]] = None,
               no_cache: bool = False, show_top: int = 15,
               upper_pool: Tuple[str, ...] = DEFAULT_UPPER_POOL,
               lower_pool: Tuple[str, ...] = DEFAULT_LOWER_POOL,
               mundlak_pool: Tuple[str, ...] = DEFAULT_MUNDLAK_POOL,
               calib_samples: int = DEFAULT_CALIB_SAMPLES,
               n_seeds: int = 1,
               seed_list: Optional[Tuple[int, ...]] = None,
               cache_flush_every: int = 0,
               workers: int = 1,
               device: str = DEFAULT_DEVICE) -> dict:
    """Ejecuta la busqueda metaheuristica completa.

    Retorna un diccionario con todos los resultados para que main() pueda
    escribir salidas y mostrar consola.
    """
    if models is None:
        models = ALL_MODEL_NAMES

    t_global_start = time.perf_counter()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # NFE global acumulado.
    nfe_global = NFECounter()

    # Contexto de datos fijo (preparado una sola vez).
    ctx = prepare_fixed_data(
        source=DATA_URL,
        drop_ids=DROP_IDS,
        upper_pool=upper_pool,
        lower_pool=lower_pool,
        mundlak_pool=mundlak_pool,
    )
    print(f"Datos: n = {ctx.n} segmentos, rutas = {ctx.n_routes}, "
          f"Halton draws = {N_DRAWS}, seed = {SEED_JAX}")
    print(f"Columnas elegibles (RAW_COLUMNS - ID/FREQ/ROUTE/LENGTH): {len(ELIGIBLE_COLUMNS)}")

    # Reportar dispositivo JAX (CUDA primero, CPU como fallback).
    # La selección ya se resolvió al importar el módulo (_JAX_DEVICE).
    _jax_devices = jax.devices()
    _jax_platform = ", ".join(sorted({d.platform.upper() for d in _jax_devices}))
    config.jax_platform = _jax_platform
    print(f"Dispositivo(s) JAX: {_jax_platform} ({len(_jax_devices)} device(s))")
    print(f"Backends JAX disponibles: {sorted(_JAX_AVAILABLE_BACKENDS) if _JAX_AVAILABLE_BACKENDS else '(ninguno detectado)'}")
    print(f"Dispositivo efectivo: {_JAX_DEVICE.upper()} (solicitado: {device})")
    if device != "auto" and _JAX_DEVICE != device:
        print(f"ADVERTENCIA: se pidió --device {device} pero no está disponible. "
              f"Usando {_JAX_DEVICE.upper()} automáticamente.")
    print(f"Pools de busqueda: upper = {len(upper_pool)} vars; "
          f"lower = {len(lower_pool)} vars; mundlak = {len(mundlak_pool)} vars")
    print(f"Max vars por especificacion: {max_vars if max_vars else 'ilimitado'}")
    print(f"Workers (hilos): {workers} (JAX ejecuta secuencialmente)")
    print(f"Criterio de borde: sigma < 1e-4 => estimado como 0, p no definido, no significativo.")
    print(f"Cache: {'desactivado' if no_cache else out_path / 'spec_cache.pkl'}")
    print("=" * 80)

    # Cache (persistencia por lotes, no por iteracion).
    cache_path = out_path / "spec_cache.pkl"
    cache = None if no_cache else SpecCache(cache_path, enabled=True,
                                            flush_every=cache_flush_every)

    # Generador de especificaciones (perezoso, sin listas gigantes).
    generator = SpecGenerator(upper_pool=upper_pool, lower_pool=lower_pool,
                              mundlak_pool=mundlak_pool, max_vars=max_vars,
                              allowed_models=models, seed=seed)

    # Evaluador JAX seguro (secuencial).
    evaluator = JAXSafeEvaluator(ctx=ctx, cache=cache, nfe=nfe_global,
                                 alpha=alpha, stat_kind=stat_kind,
                                 exempt=exempt)

    # Mutador con progreso garantizado.
    mutator = Mutator(upper_pool=upper_pool, lower_pool=lower_pool,
                      mundlak_pool=mundlak_pool, max_vars=max_vars,
                      allowed_models=models, seed=seed)

    # Validacion canonica obligatoria (usa pools canonicos de TEST_Mario).
    canonical_results: List[CanonicalResult] = []
    if validate_canonical:
        validator = CanonicalValidator(ctx=ctx, alpha=alpha, stat_kind=stat_kind,
                                       exempt=exempt, cache={},
                                       nfe=NFECounter())
        canonical_results = validator.validate(models=list(models))
        print("\n=== Validacion de modelos canonicos (TEST_Mario) ===")
        for c in canonical_results:
            print(f"  {c.name:10s} lnL={c.lnL:10.4f} k={c.k:3d} "
                  f"BIC={c.bic:10.4f} conv={c.conv} msg='{c.message[:60]}'")
        print("================================================\n")

    # Configuracion de busqueda unificada.
    search_config = SearchConfig(
        mode=mode, iterations=iterations, restarts=restarts, t0=t0,
        cooling=cooling, alpha=alpha, stat_kind=stat_kind, exempt=exempt,
        seed=seed, out_dir=out_dir, max_vars=max_vars,
        validate_canonical=validate_canonical, models=models,
        no_cache=no_cache, show_top=show_top, upper_pool=upper_pool,
        lower_pool=lower_pool, mundlak_pool=mundlak_pool,
        calib_samples=calib_samples, n_seeds=n_seeds, seed_list=seed_list,
        cache_flush_every=cache_flush_every, workers=workers,
        device=device,
    )
    search_config.jax_platform = _JAX_DEVICE

    # Orquestador multi-semilla.
    orchestrator = MultiSeedOrchestrator(search_config, generator, evaluator,
                                         mutator=mutator,
                                         upper_pool=upper_pool,
                                         lower_pool=lower_pool,
                                         mundlak_pool=mundlak_pool)
    summary, runs = orchestrator.run()

    # Ajustar nfe_global con lo acumulado por el evaluador.
    nfe_global.real_evaluations = evaluator.nfe.real_evaluations
    nfe_global.cache_hits = evaluator.nfe.cache_hits

    # Escritura de salidas.
    csv_paths = write_csv_outputs(out_path, summary, runs, canonical_results,
                                  config=search_config, nfe_global=nfe_global)
    md_paths = write_markdown_outputs(out_path, summary, runs,
                                      canonical_results, config=search_config,
                                      nfe_global=nfe_global)

    # Flush final de cache.
    if cache is not None:
        cache.close()

    elapsed_total = time.perf_counter() - t_global_start

    # Reporte en consola.
    print("\n=== Busqueda completada ===")
    print(f"Modo: {mode} | Semillas: {', '.join(str(s) for s in search_config.seed_list)}")
    print(f"Mejor BIC overall: {summary.best_overall_bic:.4f}")
    print(f"Mediana BIC: {summary.median_bic:.4f} | IQR: ({summary.iqr_bic[0]:.4f}, {summary.iqr_bic[1]:.4f})")
    print(f"Peor BIC: {summary.worst_bic:.4f}")
    print(f"NFE reales: {nfe_global.real_evaluations} | Cache hits: {nfe_global.cache_hits} | Hit rate: {nfe_global.hit_rate:.3f}")
    print(f"Tiempo total: {elapsed_total:.2f} s")
    print(f"Salidas en: {out_path.resolve()}")
    for p in csv_paths + md_paths:
        print(f"  - {p}")
    print("=========================\n")

    return {
        "summary": summary,
        "runs": runs,
        "canonical_results": canonical_results,
        "nfe_global": nfe_global,
        "csv_paths": csv_paths,
        "md_paths": md_paths,
        "out_dir": out_path,
        "elapsed_seconds": elapsed_total,
        "config": search_config,
    }


# ===========================================================================
# CLI
# ===========================================================================

def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Busqueda metaheuristica de especificaciones NB2 "
        "compatible con TEST_Mario.py, con espacio de busqueda de las 28 "
        "columnas elegibles de RAW_COLUMNS y los 5 modelos canonicos."
        "\n\nMejoras (refactor senior investigador): "
        "temperatura SA auto-calibrada, contador NFE, penalidad graduada, "
        "cache por lotes, ejecucion JAX segura, multi-semilla, curvas de "
        "convergencia, mutacion con progreso garantizado."
    )
    parser.add_argument("--data", default=DATA_URL, help="URL o ruta del archivo de datos")
    parser.add_argument("--out-dir", default="mh_search_full32_output", help="Directorio de salidas")
    parser.add_argument("--mode", choices=["sa", "exhaustive"], default=DEFAULT_MODE,
                        help="Modo de busqueda: 'sa' o 'exhaustive' (por defecto: exhaustive)")
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS,
                        help="Iteraciones de SA por reinicio")
    parser.add_argument("--restarts", type=int, default=DEFAULT_RESTARTS,
                        help="Numero de reinicios")
    parser.add_argument("--t0", type=float, default=DEFAULT_T0,
                        help="Temperatura inicial (0 => auto-calibrar desde muestras de Delta-fitness)")
    parser.add_argument("--cooling", type=float, default=DEFAULT_COOLING,
                        help="Factor de enfriamiento geometrico")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA,
                        help="Umbral de significancia")
    parser.add_argument("--stat-kind", choices=["z", "t"], default="z",
                        help="'z': normal estandar; 't': t de Student df=n-k")
    parser.add_argument("--exempt", nargs="*", default=[],
                        help="Parametros exentos de significancia")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help="Semilla base de la busqueda")
    parser.add_argument("--n-seeds", type=int, default=1,
                        help="Numero de corridas multi-semilla (SA)")
    parser.add_argument("--seed-list", nargs="*", type=int, default=None,
                        help="Lista explicitas de semillas (sobrescribe --n-seeds)")
    parser.add_argument("--no-cache", action="store_true",
                        help="Desactivar el cache de especificaciones")
    parser.add_argument("--show-top", type=int, default=15,
                        help="Filas a mostrar en consola")
    parser.add_argument("--upper", nargs="*", default=list(DEFAULT_UPPER_POOL),
                        help="Pool nivel A (columnas elegibles de RAW_COLUMNS)")
    parser.add_argument("--lower", nargs="*", default=list(DEFAULT_LOWER_POOL),
                        help="Pool nivel B (columnas elegibles de RAW_COLUMNS)")
    parser.add_argument("--mundlak", nargs="*", default=list(DEFAULT_MUNDLAK_POOL),
                        help="Pool Mundlak (columnas elegibles de RAW_COLUMNS)")
    parser.add_argument("--max-vars", type=int, default=DEFAULT_MAX_VARS,
                        help=f"Maximo numero de variables upper+lower+mundlak_vars por especificacion "
                             f"(default={DEFAULT_MAX_VARS}). Usa 0 para ilimitado.")
    parser.add_argument("--workers", type=int, default=1,
                        help="Mantenido por compatibilidad CLI (no se usa ThreadPoolExecutor sobre JAX)")
    parser.add_argument("--device", choices=["auto", "gpu", "cuda", "cpu"], default=DEFAULT_DEVICE,
                        help=f"Dispositivo JAX: auto (detectar), gpu (alias de cuda para NVIDIA), "
                             f"cuda (NVIDIA GPU), cpu. (por defecto: {DEFAULT_DEVICE}). Si se pide "
                             "gpu/cuda y no hay GPU disponible, se hace fallback a CPU con advertencia.")
    parser.add_argument("--no-validate-canonical", action="store_true",
                        help="Saltar la validacion obligatoria de modelos canonicos")
    parser.add_argument("--models", nargs="*", default=None,
                        choices=ALL_MODEL_NAMES,
                        help="Modelos a ejecutar (por defecto todos: "
                             f"{', '.join(ALL_MODEL_NAMES)}). Ej: --models FLAT RE_ELAST")
    parser.add_argument("--calib-samples", type=int, default=DEFAULT_CALIB_SAMPLES,
                        help="Numero de muestras para calibracion de temperatura SA")
    parser.add_argument("--cache-flush-every", type=int, default=0,
                        help="Flush del cache cada N evaluaciones reales (0 => solo al cierre)")

    args = parser.parse_args(argv)

    # Configurar dispositivo JAX para el reporte.
    # La selección real (CUDA primero, CPU como fallback) ya se resolvió
    # al importar el módulo en _JAX_DEVICE. Aquí solo informamos al usuario.
    _device_map = {"gpu": "cuda", "cuda": "cuda", "cpu": "cpu"}
    _requested = _device_map.get(args.device, args.device)

    if args.device != "auto" and _requested != _JAX_DEVICE:
        print(f"ADVERTENCIA: se pidió --device {args.device} ({_requested}) pero "
              f"no está disponible. Usando {_JAX_DEVICE.upper()} automáticamente.")

    max_vars = None if args.max_vars == 0 else args.max_vars

    seed_list: Optional[Tuple[int, ...]] = None
    if args.seed_list is not None:
        seed_list = tuple(args.seed_list)
    elif args.n_seeds > 1:
        base_rng = random.Random(args.seed)
        seed_list = tuple(base_rng.randint(0, 2**31 - 1) for _ in range(args.n_seeds))
    else:
        seed_list = (args.seed,)

    run_search(
        mode=args.mode,
        iterations=args.iterations,
        restarts=args.restarts,
        t0=args.t0,
        cooling=args.cooling,
        alpha=args.alpha,
        stat_kind=args.stat_kind,
        exempt=tuple(args.exempt),
        seed=args.seed,
        out_dir=args.out_dir,
        max_vars=max_vars,
        validate_canonical=not args.no_validate_canonical,
        models=tuple(args.models) if args.models is not None else None,
        no_cache=args.no_cache,
        show_top=args.show_top,
        upper_pool=tuple(args.upper),
        lower_pool=tuple(args.lower),
        mundlak_pool=tuple(args.mundlak),
        calib_samples=args.calib_samples,
        n_seeds=args.n_seeds,
        seed_list=seed_list,
        cache_flush_every=args.cache_flush_every,
        workers=args.workers,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
