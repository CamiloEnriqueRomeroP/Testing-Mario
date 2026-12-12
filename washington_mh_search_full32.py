#!/usr/bin/env python3
"""
washington_mh_search_full32.py
==============================

Búsqueda metaheurística (Simulated Annealing + exhaustive combinatoria) sobre
especificaciones de modelos NB2 de siniestralidad vial, **compatible con
TEST_Mario.py** sin modificarlo.

CORRECCIÓN vs washington_mh_search.py:
  El algoritmo original limitaba los pools de búsqueda a
  UPPER_VARS (1 var) + LOWER_VARS (4 vars) + MUNDLAK_VARS (1 var) de
  TEST_Mario.py, es decir apenas ~6 variables candidatas. Esta versión
  expande el espacio de búsqueda a las 28 columnas elegibles de
  RAW_COLUMNS (32 columnas totales menos ID, ROUTE, FREQ y LENGTH que no
  son regresores elegibles).

NUEVO en esta versión:
  * Validación inicial obligatoria de los 5 modelos canonicos de
    TEST_Mario.py (FLAT, HIER, RE, RE_ELAST, RE_BASE) usando los pools
    CANÓNICOS (UPPER_VARS / LOWER_VARS de TEST_Mario.py). Si alguno no
    converge (conv=1 y lnL finito), se aborta antes de la búsqueda.
  * Búsqueda combinatoria sobre los 5 modelos (FLAT, HIER, RE, RE_ELAST,
    RE_BASE), cada uno con subconjuntos de Nivel A (upper) y Nivel B
    (lower), est_length y Mundlak.
  * --max-vars para controlar la explosión combinatoria (máximo número
    total de variables upper + lower + mundlak_vars por especificación).
  * --workers para paralelismo seguro en macOS (ThreadPoolExecutor).
  * Caché atómico (escritura en archivo temporal + os.replace) para evitar
    archivos .pkl de 0 bytes o corruptos.
  * Exportación de tablas comparativas: global y por modelo.

No altera TEST_Mario.py: lo carga como módulo de solo lectura mediante
importlib.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from threading import Lock
from typing import Self

import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t

HERE = Path(__file__).resolve().parent
BASE_MODULE = HERE / "TEST_Mario.py"

if not BASE_MODULE.exists():
    raise SystemExit(f"No se encuentra el modulo base: {BASE_MODULE}")

_spec = spec_from_file_location("washington_quick_base_full32", str(BASE_MODULE))
wm = module_from_spec(_spec)  # type: ignore[arg-type]
_spec.loader.exec_module(wm)  # type: ignore[union-attr]

# ════════════════════════════════════════════════════════════════════════════
# Espacio de búsqueda: las 28 columnas elegibles de RAW_COLUMNS de TEST_Mario.py
# ════════════════════════════════════════════════════════════════════════════

# Las 32 columnas RAW_COLUMNS de TEST_Mario.py (líneas 104-109).
RAW_COLUMNS_FULL = (
    "ID", "FREQ", "ROUTE", "LENGTH", "INCLANES", "DECLANES", "WIDTH",
    "MIMEDSH", "MXMEDSH", "SPEED", "URB", "FC", "AADT", "SINGLE", "DOUBLE",
    "TRAIN", "PEAKHR", "GRADEBR", "MIGRADE", "MXGRADE", "MXGRDIFF", "TANGENT",
    "CURVES", "MINRAD", "ACCESS", "MEDWIDTH", "FRICTION", "ADTLANE", "SLOPE",
    "INTECHAG", "AVEPRE", "AVESNOW",
)

# Columnas NO elegibles como regresores en el espacio de búsqueda:
#   ID       : identificador de segmento (llave)
#   ROUTE    : define grupos / clusters para efectos aleatorios
#   FREQ     : variable dependiente (y)
#   LENGTH   : offset ln(LENGTH) o regresor via est_length (se maneja aparte)
_NON_ELIGIBLE = {"ID", "FREQ", "ROUTE", "LENGTH"}

# 28 columnas candidatas para nivel A (upper) o nivel B (lower).
ELIGIBLE_COLUMNS = tuple(
    c for c in RAW_COLUMNS_FULL if c not in _NON_ELIGIBLE
)

# Pools CANÓNICOS de TEST_Mario.py (usados solo para validación inicial de
# los modelos canonicos; garantizan k pequeño y convergencia confiable).
CANONICAL_UPPER_POOL = wm.UPPER_VARS   # ("GBRPM",)
CANONICAL_LOWER_POOL = wm.LOWER_VARS   # ("SLOPE","TRUCK","INTPM","LOWPRE")

# Por defecto, las 28 elegibles se ponen en ambos pools de búsqueda.
DEFAULT_UPPER_POOL = ELIGIBLE_COLUMNS
DEFAULT_LOWER_POOL = ELIGIBLE_COLUMNS
DEFAULT_MUNDLAK_POOL = ELIGIBLE_COLUMNS

LENGTH_VAR = "LNLENGTH"  # ln(LENGTH) como regresor del nivel A

# Los 5 modelos soportados, con su configuracion de efectos aleatorios.
# Cada entrada: (nombre, form, random)
MODEL_SPECS = [
    ("FLAT",  "flat",  "none"),
    ("HIER",  "hier",  "none"),
    ("RE",    "hier",  "both"),
    ("RE_ELAST", "hier", "elasticity"),
    ("RE_BASE", "hier", "baseline"),
]

# Mapeo de nombre de modelo a (form, random) para filtrado manual.
MODEL_CONFIG_MAP: dict[str, tuple[str, str]] = {
    name: (form, random) for name, form, random in MODEL_SPECS
}

# Nombres de modelo en orden canonico para CLI.
ALL_MODEL_NAMES = tuple(name for name, _, _ in MODEL_SPECS)

BIG = 1e9
DEFAULT_ALPHA = 0.05
LOG_SIGMA_BOUNDARY = math.log(1e-4)
DEFAULT_MAX_VARS = 12  # límite por defecto para controlar explosión combinatoria

# ════════════════════════════════════════════════════════════════════════════
# Selección manual de modelos (editar este diccionario para activar/desactivar)
# ════════════════════════════════════════════════════════════════════════════
# Pon a False cualquier modelo que no quieras ejecutar. Esto afecta tanto a la
# validación canonica como a la búsqueda combinatoria (SA y exhaustive).
# También puedes sobrescribirlo desde la CLI con --models.
RUN_MODELS = {
    "FLAT": True,
    "HIER": True,
    "RE": True,
    "RE_ELAST": True,
    "RE_BASE": True,
}


def active_models() -> tuple[str, ...]:
    """Retorna los nombres de los modelos marcados como True en RUN_MODELS."""
    return tuple(
        name for name, active in RUN_MODELS.items() if active
    )


# ════════════════════════════════════════════════════════════════════════════
# Huella de datos
# ════════════════════════════════════════════════════════════════════════════

def fingerprint(df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(df, index=False).values.tobytes())
    return h.hexdigest()


# ════════════════════════════════════════════════════════════════════════════
# Base de datos fija para toda la búsqueda
# ════════════════════════════════════════════════════════════════════════════

def prepare_fixed_data(
    source: str = wm.DATA_URL,
    drop_ids: tuple[int, ...] = wm.DROP_IDS,
    upper_pool: tuple[str, ...] = DEFAULT_UPPER_POOL,
    lower_pool: tuple[str, ...] = DEFAULT_LOWER_POOL,
    mundlak_pool: tuple[str, ...] = DEFAULT_MUNDLAK_POOL,
) -> dict:
    """Construye UNA base de datos fija para toda la búsqueda.

    La limpieza automática (regla R1) se aplica sobre la UNION de los campos
    brutos de todas las variables candidatas, de modo que el tamaño de la
    muestra (n) y las rutas sean identicos para cada candidata. Esto hace
    que lnL y BIC sean comparables entre especificaciones.
    """
    d = wm.build_variables(wm.load_raw(source))

    # LNLENGTH se necesita cuando una candidata estima ln(LENGTH) como
    # regresor del nivel A; se crea una sola vez para todas las candidatas.
    d["LNLENGTH"] = np.log(d["LENGTH"])

    pool_vars: list[str] = []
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
        d[v + wm.ROUTE_SUFFIX] = d.groupby("ROUTE")[v].transform("mean")

    codes, _ = pd.factorize(d["ROUTE"])
    n = len(d)
    ctx: dict = {
        "df": d,
        "dropped": dropped,
        "n": n,
        "route": jnp.asarray(codes),
        "n_routes": int(codes.max()) + 1,
        "y": jnp.asarray(d["FREQ"].to_numpy(dtype=float)),
        "ln_aadt": jnp.asarray(np.log(d["AADT"].to_numpy(dtype=float))),
    }
    ctx["draws"] = wm.halton_normals(ctx["n_routes"], int(wm.N_DRAWS), int(wm.SEED))
    ctx["fingerprint"] = fingerprint(d)
    return ctx


# ════════════════════════════════════════════════════════════════════════════
# Representacion de la solucion (cromosoma / estado)
# ════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class Spec:
    """Especificacion candidata de un modelo NB2 jerarquico.

    form          : 'flat' | 'hier'
    random        : 'none' | 'both' | 'elasticity' | 'baseline'
    upper         : variables de nivel A (efecto constante), sin LNLENGTH
    lower         : variables de nivel B (elasticidad), sin terminos Mundlak
    est_length    : si True, LNLENGTH entra al nivel A con coeficiente
                    estimado (y no como offset)
    mundlak       : si True, se incluyen medias por ruta en el nivel B
    mundlak_vars  : variables a las que se les aplica Mundlak
    name          : etiqueta opcional (modelos canonicos de TEST_Mario.py)
    """

    form: str = "hier"
    random: str = "none"
    upper: tuple[str, ...] = ()
    lower: tuple[str, ...] = ()
    est_length: bool = False
    mundlak: bool = False
    mundlak_vars: tuple[str, ...] = ()
    name: str = ""

    def effective_upper(self) -> tuple[str, ...]:
        u = list(self.upper)
        if self.est_length and LENGTH_VAR not in u:
            u.append(LENGTH_VAR)
        return tuple(sorted(u))

    def effective_lower(self) -> tuple[str, ...]:
        low = list(self.lower)
        if self.mundlak:
            for v in self.mundlak_vars:
                nm = v + wm.ROUTE_SUFFIX
                if nm not in low:
                    low.append(nm)
        return tuple(sorted(low))

    def total_vars(self) -> int:
        """Número total de variables regresoras (upper + lower + mundlak_vars)."""
        return len(self.effective_upper()) + len(self.effective_lower())

    def label(self) -> str:
        if self.name:
            return self.name
        tier_a = "+".join(self.effective_upper()) or "∅"
        tier_b = "+".join(self.effective_lower()) or "∅"
        rnd = f"[{self.random}]" if (self.form == "hier" and self.random != "none") else ""
        extra = []
        if self.est_length:
            extra.append("len")
        if self.mundlak:
            extra.append("mundlak")
        return (
            f"{self.form.upper()}{rnd} {{{tier_a}}} / {{{tier_b}}}"
            + (f" [{','.join(extra)}]" if extra else "")
        )

    def canonical_key(self, data_fingerprint: str) -> str:
        """Firma canonica para el cache (excluye la etiqueta cosmetica)."""
        payload = {
            "form": self.form,
            "random": self.random,
            "upper": list(self.upper),
            "lower": list(self.lower),
            "est_length": self.est_length,
            "mundlak": self.mundlak,
            "mundlak_vars": list(self.mundlak_vars),
            "data": data_fingerprint,
            "ndraws": int(wm.N_DRAWS),
            "seed": int(wm.SEED),
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()

    def structural_ok(self, upper_pool, lower_pool, mundlak_pool) -> bool:
        if self.form not in ("flat", "hier"):
            return False
        if self.form == "flat" and self.random != "none":
            return False  # efectos aleatorios solo en hier
        if self.random not in ("none", "both", "elasticity", "baseline"):
            return False
        for v in self.upper:
            if v != LENGTH_VAR and v not in upper_pool:
                return False
        if any(v not in lower_pool for v in self.lower):
            return False
        if self.mundlak:
            if not self.mundlak_vars or any(
                v not in mundlak_pool for v in self.mundlak_vars
            ):
                return False
        elif self.mundlak_vars:
            return False
        return True


# ════════════════════════════════════════════════════════════════════════════
# Inferencia parametro a parametro (replica la convención de TEST_Mario.py)
# ════════════════════════════════════════════════════════════════════════════

@dataclass
class ParamResult:
    parameter: str      # nombre en escala de informe (log_ quitado)
    estimate: float     # en escala de informe (exp para log_*)
    se: float
    z: float            # estadistico (z ~ N(0,1) por defecto; opcional t)
    p_value: float | None
    significant: bool
    boundary: bool      # True si sigma en el borde (estimado como 0)
    log_scale: bool     # True si el parametro viaja en escala log


def parameter_inference(
    fit,
    alpha: float = DEFAULT_ALPHA,
    stat_kind: str = "z",
    df_resid: int | None = None,
) -> list[ParamResult]:
    """Inferencia parametro a parametro, equivalente a coef_table de TEST_Mario.py.

    Se reporta significancia para TODOS los parámetros estimados:
      * Coeficientes del nivel A (delta[*]) y nivel B (gamma[*]):
        z = estimate / se, p = 2*sf(|z|) (o t de Student con df_resid).
      * Parámetros de dispersión (log_alpha): se reportan en escala de
        informe (exp) con SE por el método del delta; significancia por z.
      * Parámetros de escala de efectos aleatorios (log_sigma_u, log_sigma_v):
        si theta < log(1e-4) => sigma en el borde, estimate = 0, se/z/p no
        definidos, significant = False, boundary = True.
        Si no están en el borde, se evalúan con z como cualquier otro parámetro.
    """
    m = fit.m
    theta = np.asarray(fit.theta, dtype=float)
    se = np.sqrt(np.clip(np.diag(fit.cov), 0.0, None))
    use_cluster = fit.cov_cluster is not None
    sec = None
    if use_cluster:
        sec = np.sqrt(np.clip(np.diag(fit.cov_cluster), 0.0, None))

    out: list[ParamResult] = []
    for j, name in enumerate(m.names):
        if name.startswith("log_sigma") and theta[j] < LOG_SIGMA_BOUNDARY:
            # Varianza de efecto aleatorio en el borde: no distinguible de 0.
            out.append(
                ParamResult(
                    name[4:], 0.0, np.nan, np.nan, None, False, True, True
                )
            )
            continue

        t = float(theta[j])
        is_log = name.startswith("log_")
        scale = math.exp(t) if is_log else 1.0
        est = math.exp(t) if is_log else t
        s = scale * (float(sec[j]) if use_cluster else float(se[j]))
        if not np.isfinite(s) or s <= 0:
            z = p = np.nan
        else:
            z = est / s
            if stat_kind == "t" and df_resid and df_resid > 0:
                p = float(2 * student_t.sf(abs(z), df_resid))
            else:
                p = float(2 * norm.sf(abs(z)))
        sig = bool(np.isfinite(p) and p < alpha)
        out.append(
            ParamResult(
                name.replace("log_", "", 1),
                est,
                float(s),
                float(z),
                p,
                sig,
                False,
                is_log,
            )
        )
    return out


# ════════════════════════════════════════════════════════════════════════════
# Resultado de una candidata evaluada
# ════════════════════════════════════════════════════════════════════════════

@dataclass
class CandidateResult:
    spec: Spec
    key: str
    label: str
    converged: bool
    lnL: float
    k: int
    n: int
    n_routes: int
    bic: float
    aic: float
    params: list[ParamResult]
    n_significant: int
    n_insignificant: int
    n_boundary: int
    all_required_significant: bool
    feasible: bool
    fitness: float
    elapsed_s: float
    cached: bool = False
    error: str | None = None
    theta: np.ndarray | None = None
    model_name: str = ""

    @property
    def min_p(self) -> float:
        vals = [
            p.p_value
            for p in self.params
            if p.p_value is not None and math.isfinite(p.p_value)
        ]
        return float(min(vals)) if vals else np.nan

    @property
    def max_p(self) -> float:
        vals = [
            p.p_value
            for p in self.params
            if p.p_value is not None and math.isfinite(p.p_value)
        ]
        return float(max(vals)) if vals else np.nan


# ════════════════════════════════════════════════════════════════════════════
# Estimacion de una candidata con caché
# ════════════════════════════════════════════════════════════════════════════

@dataclass
class SearchConfig:
    mode: str = "sa"                   # "sa" | "exhaustive"
    iterations: int = 40
    restarts: int = 2
    t0: float = 20.0
    cooling: float = 0.95
    alpha: float = DEFAULT_ALPHA
    stat_kind: str = "z"               # "z" | "t"
    exempt: tuple[str, ...] = ()       # parametros exentos de significancia
    penalty_insig: float = 50.0
    big: float = BIG
    seed: int = 20261211
    cache_file: Path = Path("mh_search_full32_cache.pkl")
    max_vars: int | None = DEFAULT_MAX_VARS
    workers: int = 1                   # hilos para paralelismo (macOS seguro)
    move_weights: dict = field(
        default_factory=lambda: {
            "form": 0.10,
            "random": 0.10,
            "upper": 0.18,
            "lower": 0.18,
            "length": 0.08,
            "mundlak": 0.06,
            "mundlak_var": 0.12,
            "jump": 0.18,
        }
    )


def _load_cache(cache_file: Path) -> dict:
    if cache_file.exists():
        try:
            with cache_file.open("rb") as fh:
                return pickle.load(fh)
        except Exception:
            return {}
    return {}


def _save_cache_atomic(cache: dict, cache_file: Path) -> None:
    """Guarda el caché de forma atómica: escribe en .tmp y hace os.replace."""
    tmp = cache_file.with_suffix(cache_file.suffix + ".tmp")
    try:
        with tmp.open("wb") as fh:
            pickle.dump(cache, fh)
        os.replace(tmp, cache_file)
    except Exception as exc:  # noqa: BLE001
        print(f"  [aviso] no se pudo escribir el cache de forma atomica: {exc}")


def _warm_start(warm_fits: list, form: str, random: str):
    same = [f for s, f in warm_fits if s.form == form and s.random == random]
    if same:
        return same[-1]
    any_form = [f for s, f in warm_fits if s.form == form]
    if any_form:
        return any_form[-1]
    return warm_fits[-1][1] if warm_fits else None


def evaluate_spec(
    spec: Spec,
    ctx: dict,
    cache: dict,
    config: SearchConfig,
    warm_fits: list,
    upper_pool: tuple[str, ...],
    lower_pool: tuple[str, ...],
    mundlak_pool: tuple[str, ...],
    cache_lock: Lock | None = None,
) -> CandidateResult:
    key = spec.canonical_key(ctx["fingerprint"])
    if cache_lock is not None:
        cache_lock.acquire()
    try:
        if key in cache:
            res = cache[key]
            if not res.cached:
                res.cached = True
                _save_cache_atomic(cache, config.cache_file)
            return res
    finally:
        if cache_lock is not None:
            cache_lock.release()

    t_start = time.perf_counter()
    f = None
    try:
        upper = tuple(v for v in spec.effective_upper() if v in ctx["df"].columns)
        lower = tuple(v for v in spec.effective_lower() if v in ctx["df"].columns)
        cols = list(upper) + list(lower)
        n = ctx["n"]
        if spec.est_length:
            offset = np.zeros(n, dtype=float)
        else:
            offset = np.asarray(np.log(ctx["df"]["LENGTH"].to_numpy(dtype=float)))

        W = (
            jnp.asarray(ctx["df"][cols].to_numpy(dtype=float))
            if cols
            else jnp.zeros((n, 0))
        )

        m = wm.CountModel(
            spec.label(),
            spec.form,
            spec.random,
            upper=tuple(upper),
            lower=tuple(lower),
            W=W,
            ln_aadt=ctx["ln_aadt"],
            offset=offset,
            route=ctx["route"],
            n_routes=ctx["n_routes"],
        )

        prev = _warm_start(warm_fits, spec.form, spec.random)
        f = wm.fit(
            m,
            ctx["y"],
            prev=prev,
            draws=ctx["draws"] if m.is_random else None,
        )

        params = parameter_inference(
            f,
            alpha=config.alpha,
            stat_kind=config.stat_kind,
            df_resid=n - m.k,
        )
        converged = bool(f.converged) and math.isfinite(f.lnL) and bool(
            np.all(np.isfinite(f.theta))
        )
        k = int(m.k)
        required = [p for p in params if p.parameter not in config.exempt]
        all_req_sig = all(p.significant for p in required)
        n_sig = sum(1 for p in required if p.significant)
        n_insig = len(required) - n_sig
        n_boundary = sum(1 for p in params if p.boundary)
        feasible = converged and (k < n) and all_req_sig

        bic = float(f.bic)
        aic = float(f.aic)
        if not converged or k >= n:
            fitness = config.big + config.penalty_insig * n_insig
        elif feasible:
            fitness = bic
        else:
            fitness = bic + config.penalty_insig * n_insig

        res = CandidateResult(
            spec=spec,
            key=key,
            label=spec.label(),
            converged=converged,
            lnL=float(f.lnL),
            k=k,
            n=n,
            n_routes=int(ctx["n_routes"]),
            bic=bic,
            aic=aic,
            params=params,
            n_significant=n_sig,
            n_insignificant=n_insig,
            n_boundary=n_boundary,
            all_required_significant=all_req_sig,
            feasible=feasible,
            fitness=fitness,
            elapsed_s=time.perf_counter() - t_start,
            cached=False,
            error=None,
            theta=np.asarray(f.theta),
            model_name=spec.label().split(" ")[0] if spec.name == "" else spec.name,
        )
        warm_fits.append((spec, f))
    except Exception as exc:  # noqa: BLE001
        res = CandidateResult(
            spec=spec,
            key=key,
            label=spec.label(),
            converged=False,
            lnL=-np.inf,
            k=0,
            n=int(ctx["n"]),
            n_routes=int(ctx["n_routes"]),
            bic=np.inf,
            aic=np.inf,
            params=[],
            n_significant=0,
            n_insignificant=0,
            n_boundary=0,
            all_required_significant=False,
            feasible=False,
            fitness=config.big,
            elapsed_s=time.perf_counter() - t_start,
            cached=False,
            error=repr(exc),
            theta=None,
            model_name="ERROR",
        )

    if cache_lock is not None:
        cache_lock.acquire()
    try:
        cache[key] = res
        _save_cache_atomic(cache, config.cache_file)
    finally:
        if cache_lock is not None:
            cache_lock.release()
    return res


# ════════════════════════════════════════════════════════════════════════════
# Modelos canonicos de TEST_Mario.py (referencia de alineacion)
# ════════════════════════════════════════════════════════════════════════════

def canonical_specs(models: tuple[str, ...] | None = None) -> list[Spec]:
    """Especificaciones canonicas usando los pools de TEST_Mario.py.

    Usa UPPER_VARS y LOWER_VARS de TEST_Mario.py (no los 28 completos) para
    garantizar k pequeno y convergencia confiable en la validacion inicial.

    Parametros
    ----------
    models : tupla de nombres de modelo (ej. ("FLAT", "RE_ELAST")) o None
        para incluir los 5 modelos canonicos.
    """
    specs: list[Spec] = []
    for name, form, random in MODEL_SPECS:
        if models is not None and name not in models:
            continue
        specs.append(
            Spec(form=form, random=random,
                 upper=wm.UPPER_VARS, lower=wm.LOWER_VARS,
                 name=f"{name} (canonico)")
        )
    return specs


def validate_canonical_models(
    ctx: dict,
    config: SearchConfig,
    upper_pool: tuple[str, ...],
    lower_pool: tuple[str, ...],
    mundlak_pool: tuple[str, ...],
    cache: dict,
    warm_fits: list,
    cache_lock: Lock,
    models: tuple[str, ...] | None = None,
) -> dict[str, CandidateResult]:
    """Valida que los modelos canonicos seleccionados converjan antes de la
    busqueda combinatoria.

    Retorna un dict nombre -> CandidateResult. Si algun canonico no tiene
    conv=1 y lnL finito, se imprime una advertencia pero se continua (el
    usuario puede decidir ajustar pools o alpha).

    Parametros
    ----------
    models : tupla de nombres de modelo o None para validar los 5.
    """
    results: dict[str, CandidateResult] = {}
    canon_specs_list = canonical_specs(models=models)
    for spec in canon_specs_list:
        res = evaluate_spec(
            spec, ctx, cache, config, warm_fits,
            CANONICAL_UPPER_POOL, CANONICAL_LOWER_POOL, (),
            cache_lock=cache_lock,
        )
        results[spec.name] = res
        status = "OK" if (res.converged and math.isfinite(res.lnL)) else "FALLA"
        print(
            f"  CANON {spec.name:16s} k={res.k:2d} lnL={res.lnL:11.4f} "
            f"BIC={res.bic:10.2f} conv={int(res.converged)} -> {status}"
        )
    return results


# ════════════════════════════════════════════════════════════════════════════
# Operadores de vecindad (mutaciones del estado)
# ════════════════════════════════════════════════════════════════════════════

def random_spec(rng: np.random.Generator, pools: dict, max_vars: int | None,
                allowed_models: tuple[tuple[str, str], ...] | None = None) -> Spec:
    if allowed_models is not None:
        form, random = allowed_models[rng.integers(0, len(allowed_models))]
    else:
        form = str(rng.choice(["flat", "hier"]))
        random = "none" if form == "flat" else str(
            rng.choice(["none", "both", "elasticity", "baseline"])
        )
    upper = tuple(sorted(v for v in pools["upper"] if rng.random() < 0.4))
    lower = tuple(sorted(v for v in pools["lower"] if rng.random() < 0.4))
    est_length = bool(rng.random() < 0.3)
    mundlak = bool(rng.random() < 0.3) and bool(pools["mundlak"])
    if mundlak:
        kk = int(rng.integers(1, len(pools["mundlak"]) + 1))
        mundlak_vars = tuple(
            sorted(rng.choice(pools["mundlak"], size=kk, replace=False).tolist())
        )
    else:
        mundlak_vars = ()
    spec = Spec(
        form=form, random=random, upper=upper, lower=lower,
        est_length=est_length, mundlak=mundlak, mundlak_vars=mundlak_vars,
    )
    # Respetar max_vars: si se excede, recortar aleatoriamente.
    if max_vars is not None and spec.total_vars() > max_vars:
        # Elimina variables de upper/lower/mundlak_vars hasta cumplir.
        all_upper = list(spec.upper)
        all_lower = list(spec.lower)
        all_mund = list(spec.mundlak_vars)
        while spec.total_vars() > max_vars and (all_upper or all_lower or all_mund):
            choice = rng.integers(0, 3)
            if choice == 0 and all_upper:
                all_upper.pop(int(rng.integers(0, len(all_upper))))
            elif choice == 1 and all_lower:
                all_lower.pop(int(rng.integers(0, len(all_lower))))
            elif choice == 2 and all_mund:
                all_mund.pop(int(rng.integers(0, len(all_mund))))
        spec = Spec(
            form=spec.form, random=spec.random,
            upper=tuple(all_upper), lower=tuple(all_lower),
            est_length=spec.est_length, mundlak=spec.mundlak,
            mundlak_vars=tuple(all_mund),
        )
    return spec


def mutate(spec: Spec, rng: np.random.Generator, pools: dict,
           weights: dict, max_vars: int | None,
           allowed_models: tuple[tuple[str, str], ...] | None = None) -> Spec:
    move = str(
        rng.choice(
            list(weights),
            p=np.array(list(weights.values())) / sum(weights.values()),
        )
    )

    if move == "jump":
        return random_spec(rng, pools, max_vars, allowed_models=allowed_models)

    form, random = spec.form, spec.random
    upper, lower = set(spec.upper), set(spec.lower)
    mu = set(spec.mundlak_vars)
    est_length, mundlak = spec.est_length, spec.mundlak

    if move == "form":
        if allowed_models is not None:
            allowed_forms = set(f for f, _ in allowed_models)
            new_form = "flat" if form == "hier" else "hier"
            if new_form not in allowed_forms:
                return spec  # rechaza: forma no permitida
            form = new_form
            if form == "flat":
                random = "none"
            elif random == "none":
                allowed_randoms = [r for f, r in allowed_models if f == form]
                random = str(rng.choice(allowed_randoms))
        else:
            form = "flat" if form == "hier" else "hier"
            if form == "flat":
                random = "none"
            elif random == "none":
                random = "both"
    elif move == "random" and form == "hier":
        if allowed_models is not None:
            allowed_randoms = [r for f, r in allowed_models if f == form]
            if random not in allowed_randoms:
                return spec
            idx = allowed_randoms.index(random)
            random = allowed_randoms[(idx + 1) % len(allowed_randoms)]
        else:
            order = ["none", "both", "elasticity", "baseline"]
            idx = order.index(random) if random in order else 0
            random = order[(idx + 1) % len(order)]
    elif move == "upper":
        v = str(rng.choice(pools["upper"]))
        if v in upper:
            upper.discard(v)
        else:
            upper.add(v)
    elif move == "lower":
        v = str(rng.choice(pools["lower"]))
        if v in lower:
            lower.discard(v)
        else:
            lower.add(v)
    elif move == "length":
        est_length = not est_length
    elif move == "mundlak":
        mundlak = not mundlak
        if mundlak and pools["mundlak"] and not mu:
            mu.add(str(rng.choice(pools["mundlak"])))
    elif move == "mundlak_var":
        if not pools["mundlak"]:
            return spec
        v = str(rng.choice(pools["mundlak"]))
        if mundlak:
            if v in mu:
                mu.discard(v)
            else:
                mu.add(v)
        else:
            mundlak = True
            mu.add(v)

    new_spec = Spec(
        form=form, random=random,
        upper=tuple(sorted(upper)), lower=tuple(sorted(lower)),
        est_length=est_length, mundlak=mundlak,
        mundlak_vars=tuple(sorted(mu)),
    )
    # Respetar max_vars después de la mutación.
    if max_vars is not None and new_spec.total_vars() > max_vars:
        return spec  # rechaza mutación que excede el límite
    return new_spec


# ════════════════════════════════════════════════════════════════════════════
# Simulated Annealing
# ════════════════════════════════════════════════════════════════════════════

def _log_eval(res: CandidateResult, tag: str = "") -> None:
    total = res.n_significant + res.n_insignificant
    print(
        f"{tag:>4} {res.label:<56} k={res.k:2d} lnL={res.lnL:11.4f} "
        f"BIC={res.bic:10.2f} sig={res.n_significant}/{total} "
        f"conv={int(res.converged)} feas={int(res.feasible)} "
        f"{'(cached)' if res.cached else ''}"
    )


def simulated_annealing(ctx, pools, config, upper_pool, lower_pool,
                        mundlak_pool, cache_lock: Lock,
                        models: tuple[str, ...] | None = None):
    rng = np.random.default_rng(config.seed)
    cache = _load_cache(config.cache_file)
    warm_fits: list = []
    best_feasible: CandidateResult | None = None
    best_overall: CandidateResult | None = None
    evaluated: dict[str, CandidateResult] = {}

    # Modelos permitidos como (form, random) para filtrar estados y mutaciones.
    allowed_models = None
    if models is not None:
        allowed_models = tuple(
            MODEL_CONFIG_MAP[name] for name in models if name in MODEL_CONFIG_MAP
        )

    # Cada semilla se genera con random_spec para respetar max_vars desde el
    # arranque. Un estado inicial con todas las columnas del pool excedería
    # max_vars y quedaria atascado (k >> n, lnL = -inf).
    seeds = [random_spec(rng, pools, config.max_vars,
                         allowed_models=allowed_models)
             for _ in range(max(1, config.restarts))]

    for spec0 in seeds:
        cur = evaluate_spec(
            spec0, ctx, cache, config, warm_fits,
            upper_pool, lower_pool, mundlak_pool,
            cache_lock=cache_lock,
        )
        evaluated[cur.key] = cur
        _log_eval(cur, "INIT")
        for r in (cur,):
            if r.feasible and (best_feasible is None or r.bic < best_feasible.bic):
                best_feasible = r
            if best_overall is None or r.fitness < best_overall.fitness:
                best_overall = r

        T = config.t0
        for it in range(config.iterations):
            cand = mutate(cur.spec, rng, pools, config.move_weights,
                          config.max_vars,
                          allowed_models=allowed_models)
            cand_res = evaluate_spec(
                cand, ctx, cache, config, warm_fits,
                upper_pool, lower_pool, mundlak_pool,
                cache_lock=cache_lock,
            )
            evaluated[cand_res.key] = cand_res
            _log_eval(cand_res, f"it{it + 1}")

            accept = cand_res.fitness < cur.fitness
            if not accept and T > 0:
                accept = bool(
                    rng.random()
                    < math.exp((cur.fitness - cand_res.fitness) / max(T, 1e-12))
                )
            if accept:
                cur = cand_res
            T *= config.cooling

            for r in (cur, cand_res):
                if r.feasible and (best_feasible is None or r.bic < best_feasible.bic):
                    best_feasible = r
                if best_overall is None or r.fitness < best_overall.fitness:
                    best_overall = r

    return best_feasible, best_overall, evaluated


# ════════════════════════════════════════════════════════════════════════════
# Busqueda exhaustiva (grid search completo) por los 5 modelos
# ════════════════════════════════════════════════════════════════════════════

from itertools import combinations


def _subsets(items: tuple[str, ...], max_size: int | None = None) -> list[tuple[str, ...]]:
    """Genera todos los subconjuntos de `items` con tamaño <= max_size.

    Si max_size es None, genera el conjunto potencia completo (solo seguro
    para pools pequeños).
    """
    limit = len(items) if max_size is None else min(max_size, len(items))
    out: list[tuple[str, ...]] = []
    for r in range(0, limit + 1):
        for combo in combinations(items, r):
            out.append(combo)
    return out


def generate_all_specs_by_model(
    pools: dict, upper_pool, lower_pool, mundlak_pool,
    max_vars: int | None,
    models: tuple[str, ...] | None = None,
) -> list[Spec]:
    """Genera especificaciones para los 5 modelos con control de max_vars.

    Respeta la estructura de cada modelo:
      * FLAT:  random="none", sin efectos aleatorios.
      * HIER:  random="none", jerárquico sin efectos aleatorios.
      * RE:    random="both", efectos aleatorios en baseline y elasticidad.
      * RE_ELAST: random="elasticity", efecto aleatorio solo en elasticidad.
      * RE_BASE: random="baseline", efecto aleatorio solo en baseline.

    Parametros
    ----------
    models : tupla de nombres de modelo (ej. ("FLAT", "RE_ELAST")) o None
        para incluir los 5 modelos.
    """
    specs: list[Spec] = []
    if models is None:
        model_configs = [
            ("flat", "none"),
            ("hier", "none"),
            ("hier", "both"),
            ("hier", "elasticity"),
            ("hier", "baseline"),
        ]
    else:
        model_configs = [
            MODEL_CONFIG_MAP[name] for name in models if name in MODEL_CONFIG_MAP
        ]

    # Límite de tamaño para cada subconjunto individual cuando max_vars está
    # activo. Ninguna parte individual puede exceder max_vars si la suma total
    # debe ser <= max_vars.
    cap = max_vars if max_vars is not None else None

    for form, random in model_configs:
        for upper in _subsets(upper_pool, cap):
            remaining_after_upper = None if cap is None else cap - len(upper)
            for lower in _subsets(lower_pool, remaining_after_upper):
                remaining_after_lower = (
                    None if remaining_after_upper is None
                    else remaining_after_upper - len(lower)
                )
                for est_length in (False, True):
                    for mundlak in (False, True):
                        if mundlak:
                            mundlak_opts = _subsets(
                                mundlak_pool, remaining_after_lower
                            )
                        else:
                            mundlak_opts = [()]
                        for mundlak_vars in mundlak_opts:
                            if mundlak and not mundlak_vars:
                                continue
                            spec = Spec(
                                form=form, random=random,
                                upper=upper, lower=lower,
                                est_length=est_length,
                                mundlak=mundlak,
                                mundlak_vars=mundlak_vars,
                            )
                            if max_vars is not None and spec.total_vars() > max_vars:
                                continue
                            if spec.structural_ok(upper_pool, lower_pool, mundlak_pool):
                                specs.append(spec)

    return specs


def _evaluate_batch(specs_batch, ctx, config, upper_pool, lower_pool,
                    mundlak_pool, cache_lock: Lock) -> list[CandidateResult]:
    """Evalúa un lote de specs (llamado por cada worker thread)."""
    cache = _load_cache(config.cache_file)
    warm_fits: list = []
    results: list[CandidateResult] = []
    for spec in specs_batch:
        res = evaluate_spec(
            spec, ctx, cache, config, warm_fits,
            upper_pool, lower_pool, mundlak_pool,
            cache_lock=cache_lock,
        )
        results.append(res)
    return results


def exhaustive_search(ctx, pools, config, upper_pool, lower_pool,
                      mundlak_pool, cache_lock: Lock,
                      models: tuple[str, ...] | None = None):
    """Búsqueda exhaustiva (grid search) sobre los 5 modelos con max_vars."""
    all_specs = generate_all_specs_by_model(
        pools, upper_pool, lower_pool, mundlak_pool, config.max_vars,
        models=models,
    )
    total = len(all_specs)
    print(f"  Espacio exhaustivo: {total} especificaciones estructuralmente validas "
          f"(max_vars={config.max_vars}).")
    cache = _load_cache(config.cache_file)
    warm_fits: list = []
    best_feasible: CandidateResult | None = None
    best_overall: CandidateResult | None = None
    evaluated: dict[str, CandidateResult] = {}

    if config.workers and config.workers > 1:
        # Particionar specs en lotes para paralelismo con ThreadPoolExecutor.
        batch_size = max(1, total // config.workers)
        batches = [
            all_specs[i:i + batch_size]
            for i in range(0, total, batch_size)
        ]
        with ThreadPoolExecutor(max_workers=config.workers) as executor:
            futures = [
                executor.submit(
                    _evaluate_batch, batch, ctx, config,
                    upper_pool, lower_pool, mundlak_pool, cache_lock
                )
                for batch in batches
            ]
            for idx, future in enumerate(as_completed(futures), start=1):
                batch_results = future.result()
                for res in batch_results:
                    evaluated[res.key] = res
                    if res.feasible and (
                        best_feasible is None or res.bic < best_feasible.bic
                    ):
                        best_feasible = res
                    if best_overall is None or res.fitness < best_overall.fitness:
                        best_overall = res
                done = min(idx * batch_size, total)
                feas_mark = "FEASIBLE" if any(r.feasible for r in batch_results) else ""
                print(
                    f"  [{done:4d}/{total}] lote procesado {feas_mark}"
                )
    else:
        for idx, spec in enumerate(all_specs, start=1):
            res = evaluate_spec(
                spec, ctx, cache, config, warm_fits,
                upper_pool, lower_pool, mundlak_pool,
                cache_lock=cache_lock,
            )
            evaluated[res.key] = res

            if res.feasible or idx % 25 == 0 or idx == total:
                feas_mark = "FEASIBLE" if res.feasible else ""
                print(
                    f"  [{idx:4d}/{total}] {res.label:<62} "
                    f"k={res.k:2d} lnL={res.lnL:11.4f} BIC={res.bic:10.2f} {feas_mark}"
                )

            if res.feasible and (best_feasible is None or res.bic < best_feasible.bic):
                best_feasible = res
            if best_overall is None or res.fitness < best_overall.fitness:
                best_overall = res

    n_feasible = sum(1 for r in evaluated.values() if r.feasible)
    print(f"  Exhaustivo completado: {total} evaluadas, {n_feasible} factibles.")
    return best_feasible, best_overall, evaluated


# ════════════════════════════════════════════════════════════════════════════
# Salidas: tabla comparativa y detalle parametro a parametro
# ════════════════════════════════════════════════════════════════════════════

def results_dataframe(evaluated: dict[str, CandidateResult]) -> pd.DataFrame:
    rows = []
    for res in evaluated.values():
        total_req = res.n_significant + res.n_insignificant
        rows.append(
            dict(
                spec=res.label,
                model=res.model_name,
                form=res.spec.form,
                random=res.spec.random,
                upper=", ".join(res.spec.upper) or "∅",
                lower=", ".join(res.spec.lower) or "∅",
                est_length=res.spec.est_length,
                mundlak=res.spec.mundlak,
                mundlak_vars=", ".join(res.spec.mundlak_vars) or "∅",
                total_vars=res.spec.total_vars(),
                n=res.n,
                n_routes=res.n_routes,
                k=res.k,
                lnL=res.lnL,
                aic=res.aic,
                bic=res.bic,
                n_significant=res.n_significant,
                n_insignificant=res.n_insignificant,
                n_boundary=res.n_boundary,
                all_significant=res.all_required_significant,
                converged=res.converged,
                feasible=res.feasible,
                min_p=res.min_p,
                max_p=res.max_p,
                fitness=res.fitness,
                elapsed_s=res.elapsed_s,
                cached=res.cached,
                error=res.error or "",
            )
        )
    df = pd.DataFrame(rows)
    if len(df):
        feas_bics = df.loc[df["feasible"], "bic"]
        best_feasible_bic = float(feas_bics.min()) if len(feas_bics) else np.nan
        df["delta_bic_vs_best_feasible"] = df["bic"] - best_feasible_bic
        df = df.sort_values(["feasible", "bic"], ascending=[False, True]).reset_index(drop=True)
        df.insert(0, "rank", range(1, len(df) + 1))
    return df


def parameters_longframe(evaluated: dict[str, CandidateResult]) -> pd.DataFrame:
    rows = []
    for res in evaluated.values():
        for p in res.params:
            rows.append(
                dict(
                    spec=res.label,
                    model=res.model_name,
                    feasible=res.feasible,
                    bic=res.bic,
                    parameter=p.parameter,
                    estimate=p.estimate,
                    se=p.se,
                    z=p.z,
                    p_value=p.p_value,
                    significant=p.significant,
                    boundary=p.boundary,
                    log_scale=p.log_scale,
                )
            )
    return pd.DataFrame(rows)


def _df_to_markdown(df: pd.DataFrame, title: str) -> str:
    def esc(x: str) -> str:
        return str(x).replace("|", "\\|")

    cols = [
        "rank", "spec", "model", "form", "random", "upper", "lower", "k",
        "total_vars", "lnL", "aic", "bic", "delta_bic_vs_best_feasible",
        "n_significant", "n_insignificant", "n_boundary", "all_significant",
        "converged", "feasible", "min_p", "max_p", "fitness",
    ]
    cols = [c for c in cols if c in df.columns]
    lines = [f"# {title}", "", "Tabla comparativa ordenada por BIC (factibles primero).", ""]
    lines.append("| " + " | ".join(esc(c) for c in cols) + " |")
    lines.append("| " + " | ".join("---" for _ in cols) + " |")
    for _, r in df.iterrows():
        vals = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                if c in ("lnL", "aic", "bic", "delta_bic_vs_best_feasible", "min_p", "max_p", "fitness"):
                    vals.append(f"{v:,.4f}" if math.isfinite(v) else str(v))
                elif c == "elapsed_s":
                    vals.append(f"{v:.2f}")
                else:
                    vals.append(str(v))
            else:
                vals.append(esc(v))
        lines.append("| " + " | ".join(vals) + " |")
    lines.append("")
    return "\n".join(lines)


def write_outputs(df, params_df, out_dir: Path, title: str) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    paths["results_csv"] = out_dir / "mh_search_full32_results.csv"
    df.to_csv(paths["results_csv"], index=False)
    paths["results_md"] = out_dir / "mh_search_full32_results.md"
    paths["results_md"].write_text(_df_to_markdown(df, title), encoding="utf-8")
    paths["params_csv"] = out_dir / "mh_search_full32_parameters.csv"
    params_df.to_csv(paths["params_csv"], index=False)
    # Tablas por modelo (se omiten modelos sin nombre o con error)
    if len(df) and "model" in df.columns:
        for model_name in sorted(
            m for m in df["model"].dropna().unique()
            if m and m not in ("", "ERROR")
        ):
            sub = df[df["model"] == model_name].copy()
            if len(sub):
                sub_md = out_dir / f"mh_search_full32_results_{model_name}.md"
                sub_md.write_text(
                    _df_to_markdown(
                        sub,
                        f"Resultados por modelo: {model_name}",
                    ),
                    encoding="utf-8",
                )
                paths[f"results_md_{model_name}"] = sub_md
    return paths


# ════════════════════════════════════════════════════════════════════════════
# Flujo principal
# ════════════════════════════════════════════════════════════════════════════

def run_search(
    mode: str = "sa",
    iterations: int = 40,
    restarts: int = 2,
    alpha: float = DEFAULT_ALPHA,
    stat_kind: str = "z",
    exempt: tuple[str, ...] = (),
    seed: int = 20261211,
    out_dir: str | Path = "mh_search_full32_output",
    cache_file: str | Path = "mh_search_full32_cache.pkl",
    no_cache: bool = False,
    data_source: str = wm.DATA_URL,
    upper_pool: tuple[str, ...] = DEFAULT_UPPER_POOL,
    lower_pool: tuple[str, ...] = DEFAULT_LOWER_POOL,
    mundlak_pool: tuple[str, ...] = DEFAULT_MUNDLAK_POOL,
    max_vars: int | None = DEFAULT_MAX_VARS,
    workers: int = 1,
    show_top: int = 15,
    validate_canonical: bool = True,
    models: tuple[str, ...] | None = None,
) -> dict:
    # Si no se pasa models explícitamente, usar RUN_MODELS (diccionario de
    # booleanos editables dentro del archivo). El CLI con --models tiene
    # prioridad si se pasa.
    if models is None:
        models = active_models()
    ctx = prepare_fixed_data(
        source=data_source,
        drop_ids=wm.DROP_IDS,
        upper_pool=upper_pool,
        lower_pool=lower_pool,
        mundlak_pool=mundlak_pool,
    )
    pools = {"upper": upper_pool, "lower": lower_pool, "mundlak": mundlak_pool}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if no_cache:
        cache_file = out_dir / "mh_search_full32_cache_void.pkl"

    config = SearchConfig(
        mode=mode,
        iterations=iterations,
        restarts=restarts,
        alpha=alpha,
        stat_kind=stat_kind,
        exempt=exempt,
        seed=seed,
        cache_file=Path(cache_file),
        max_vars=max_vars,
        workers=workers,
    )

    title = (
        "Busqueda metaheuristica de especificaciones NB2 - "
        "Washington Ex16-3 (TEST_Mario.py, 28 columnas RAW_COLUMNS, 5 modelos)"
    )
    print("=" * 100)
    print(title.upper())
    print("=" * 100)
    print(
        f"Datos: n = {ctx['n']} segmentos, rutas = {ctx['n_routes']}, "
        f"Halton draws = {wm.N_DRAWS}, seed = {wm.SEED}"
    )
    print(f"Regla de significancia: p < {alpha} ({stat_kind.upper()}); "
          f"parametros exentos: {exempt or 'ninguno'}")
    print(f"Columnas elegibles (RAW_COLUMNS - ID/FREQ/ROUTE/LENGTH): {len(ELIGIBLE_COLUMNS)}")
    print(f"Pools de busqueda: upper = {len(upper_pool)} vars; "
          f"lower = {len(lower_pool)} vars; mundlak = {len(mundlak_pool)} vars")
    print(f"Max vars por especificacion: {max_vars if max_vars else 'ilimitado'}")
    print(f"Workers (hilos): {workers}")
    print("Criterio de borde: sigma < 1e-4 => estimado como 0, p no definido, no significativo.")
    print(f"Cache: {'desactivado' if no_cache else config.cache_file}")
    print("=" * 100)

    # ══════════════════════════════════════════════════════════════════════════
    # 1) Validacion inicial obligatoria de modelos canonicos
    # ══════════════════════════════════════════════════════════════════════════
    print("\n>>> Validacion de modelos canonicos (TEST_Mario.py, pools canonicos):")
    cache = {} if no_cache else _load_cache(config.cache_file)
    warm_fits: list = []
    cache_lock = Lock()
    canonical_results = {}
    if validate_canonical:
        canonical_results = validate_canonical_models(
            ctx, config, CANONICAL_UPPER_POOL, CANONICAL_LOWER_POOL, (),
            cache, warm_fits, cache_lock,
            models=models,
        )
        canon_ok = all(
            r.converged and math.isfinite(r.lnL)
            for r in canonical_results.values()
        )
        if not canon_ok:
            print(
                "\n  [ADVERTENCIA] Uno o más modelos canonicos no convergieron "
                "(conv=0 o lnL no finito). La búsqueda combinatoria puede "
                "producir resultados poco confiables. Revise los pools o alpha."
            )
        else:
            print("\n  Todos los modelos canonicos convergieron correctamente.")
    else:
        print("  (validacion desactivada por --no-validate-canonical)")

    # ══════════════════════════════════════════════════════════════════════════
    # 2) Busqueda sobre el espacio de especificaciones (5 modelos)
    # ══════════════════════════════════════════════════════════════════════════
    models_label = models if models else ALL_MODEL_NAMES
    print(
        f"\n>>> Modelos seleccionados: {', '.join(models_label)}"
    )
    if config.mode == "exhaustive":
        print(
            f"\n>>> Busqueda EXHAUSTIVA (grid search sobre {', '.join(models_label)} "
            f"con max_vars={config.max_vars})"
        )
        best_feasible, best_overall, sa_evaluated = exhaustive_search(
            ctx, pools, config, upper_pool, lower_pool, mundlak_pool,
            cache_lock,
            models=models,
        )
    elif config.mode == "sa":
        print(
            f"\n>>> Simulated Annealing: {config.iterations} iteraciones x "
            f"{config.restarts} reinicios, T0 = {config.t0}, "
            f"cooling = {config.cooling}"
        )
        best_feasible, best_overall, sa_evaluated = simulated_annealing(
            ctx, pools, config, upper_pool, lower_pool, mundlak_pool,
            cache_lock,
            models=models,
        )
    else:
        raise ValueError(f"Modo desconocido: {config.mode!r}. Usa 'sa' o 'exhaustive'.")

    # Fusionar resultados canonicos y búsqueda
    evaluated = {**canonical_results, **sa_evaluated}

    # Mejores sobre TODO lo evaluado
    best_feasible = None
    best_overall = None
    for r in evaluated.values():
        if r.feasible and (best_feasible is None or r.bic < best_feasible.bic):
            best_feasible = r
        if best_overall is None or r.fitness < best_overall.fitness:
            best_overall = r

    cache = {} if no_cache else _load_cache(config.cache_file)

    df = results_dataframe(evaluated)
    params_df = parameters_longframe(evaluated)

    print("\n" + "=" * 100)
    print(f"TABLA COMPARATIVA GLOBAL ({len(df)} especificaciones evaluadas, ordenada por BIC)")
    print("=" * 100)
    show_cols = [
        "rank", "spec", "model", "form", "random", "k", "total_vars", "lnL", "bic",
        "delta_bic_vs_best_feasible", "n_significant", "n_insignificant",
        "n_boundary", "converged", "feasible",
    ]
    show_cols = [c for c in show_cols if c in df.columns]
    with pd.option_context("display.width", 300, "display.max_columns", 40):
        print(df.head(show_top)[show_cols].to_string(index=False))
    if len(df) > show_top:
        print(f"... ({len(df) - show_top} especificaciones mas en el CSV/Markdown)")

    # Resumen por modelo
    print("\n" + "=" * 100)
    print("RESUMEN POR MODELO (mejor BIC factible por modelo)")
    print("=" * 100)
    if len(df) and "model" in df.columns:
        for model_name in sorted(
            m for m in df["model"].dropna().unique()
            if m and m not in ("", "ERROR")
        ):
            sub = df[df["model"] == model_name]
            feas = sub[sub["feasible"]]
            if len(feas):
                best = feas.iloc[0]
                print(
                    f"  {model_name:12s}: mejor factible BIC={best['bic']:10.2f} "
                    f"k={int(best['k'])} lnL={best['lnL']:10.4f} "
                    f"spec={best['spec'][:60]}..."
                )
            else:
                print(f"  {model_name:12s}: sin especificaciones factibles")

    if best_feasible is not None:
        print("\n>>> Mejor modelo factible global (todos los parametros significativos):")
        print(
            f"    {best_feasible.label}  BIC = {best_feasible.bic:.4f}  "
            f"lnL = {best_feasible.lnL:.4f}  k = {best_feasible.k}"
        )
    else:
        print("\n>>> No se encontro ninguna especificacion factible con "
              "todos los parametros significativos.")

    paths = write_outputs(df, params_df, out_dir, title=title)
    print(f"\nSalidas escritas en {out_dir}:")
    for name, p in paths.items():
        print(f"  - {name}: {p}")

    return dict(
        ctx=ctx,
        config=config,
        evaluated=evaluated,
        results=df,
        params=params_df,
        best_feasible=best_feasible,
        best_overall=best_overall,
        paths=paths,
        canonical_results=canonical_results,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Busqueda metaheuristica de especificaciones NB2 "
        "compatible con TEST_Mario.py, con espacio de busqueda de las 28 "
        "columnas elegibles de RAW_COLUMNS y los 5 modelos canonicos."
    )
    parser.add_argument("--data", default=wm.DATA_URL, help="URL o ruta del archivo de datos")
    parser.add_argument("--out-dir", default="mh_search_full32_output", help="Directorio de salidas")
    parser.add_argument("--mode", choices=["sa", "exhaustive"], default="sa",
                        help="Modo de busqueda: 'sa' (por defecto) o 'exhaustive'")
    parser.add_argument("--iterations", type=int, default=40, help="Iteraciones de SA por reinicio")
    parser.add_argument("--restarts", type=int, default=2, help="Numero de reinicios")
    parser.add_argument("--t0", type=float, default=20.0, help="Temperatura inicial")
    parser.add_argument("--cooling", type=float, default=0.95, help="Factor de enfriamiento geometrico")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="Umbral de significancia")
    parser.add_argument("--stat-kind", choices=["z", "t"], default="z",
                        help="'z': normal estandar; 't': t de Student df=n-k")
    parser.add_argument("--exempt", nargs="*", default=[], help="Parametros exentos de significancia")
    parser.add_argument("--seed", type=int, default=20261211, help="Semilla de la busqueda")
    parser.add_argument("--no-cache", action="store_true", help="Desactivar el cache de especificaciones")
    parser.add_argument("--show-top", type=int, default=15, help="Filas a mostrar en consola")
    parser.add_argument("--upper", nargs="*", default=list(DEFAULT_UPPER_POOL),
                        help="Pool nivel A (columnas elegibles de RAW_COLUMNS)")
    parser.add_argument("--lower", nargs="*", default=list(DEFAULT_LOWER_POOL),
                        help="Pool nivel B (columnas elegibles de RAW_COLUMNS)")
    parser.add_argument("--mundlak", nargs="*", default=list(DEFAULT_MUNDLAK_POOL),
                        help="Pool Mundlak (columnas elegibles de RAW_COLUMNS)")
    parser.add_argument("--max-vars", type=int, default=DEFAULT_MAX_VARS,
                        help="Maximo numero de variables upper+lower+mundlak_vars por especificacion "
                             f"(default={DEFAULT_MAX_VARS}). Usa 0 para ilimitado.")
    parser.add_argument("--workers", type=int, default=1,
                        help="Numero de hilos para paralelismo (macOS seguro). Default=1.")
    parser.add_argument("--no-validate-canonical", action="store_true",
                        help="Saltar la validacion obligatoria de modelos canonicos")
    parser.add_argument("--models", nargs="*", default=None,
                        choices=ALL_MODEL_NAMES,
                        help="Modelos a ejecutar (por defecto todos: "
                             f"{', '.join(ALL_MODEL_NAMES)}). Ej: --models FLAT RE_ELAST")
    args = parser.parse_args(argv)

    max_vars = None if args.max_vars == 0 else args.max_vars

    run_search(
        mode=args.mode,
        iterations=args.iterations,
        restarts=args.restarts,
        alpha=args.alpha,
        stat_kind=args.stat_kind,
        exempt=tuple(args.exempt),
        seed=args.seed,
        out_dir=args.out_dir,
        cache_file=(args.out_dir + "/mh_search_full32_cache.pkl" if not args.no_cache else None),
        no_cache=args.no_cache,
        data_source=args.data,
        upper_pool=tuple(args.upper),
        lower_pool=tuple(args.lower),
        mundlak_pool=tuple(args.mundlak),
        max_vars=max_vars,
        workers=args.workers,
        show_top=args.show_top,
        validate_canonical=not args.no_validate_canonical,
        models=tuple(args.models) if args.models else None,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
