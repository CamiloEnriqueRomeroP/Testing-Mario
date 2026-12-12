#!/usr/bin/env python3
"""
metaheuristic_florida_nb.py
===========================

Búsqueda metaheurística (Simulated Annealing) sobre especificaciones de
modelos NB2 de siniestralidad vial aplicada a los datos Florida FDOT/FLHSMV
2025, **independiente** (no modifica TEST_Mario.py ni washington_mh_search.py).

Reutiliza la lógica de estimación de TEST_Mario.py (cargada como módulo de
solo lectura mediante importlib):
  * CountModel, nb2_loglik, halton_normals, make_loglik, maximise, fit,
    start_values, halton_normals, N_DRAWS, SEED.

Explora combinaciones de:
  * forma del modelo: flat | hier
  * efectos aleatorios: none | both | elasticity | baseline (solo hier)
  * variables de nivel A (upper, efecto constante / CMF constante) y nivel B
    (lower, moduladoras de la elasticidad al AADT)
  * ln(LENGTH) como offset fijo o como regresor estimado del nivel A
  * términos de Mundlak (medias por ruta/ROADWAY_ID) en el nivel B

Para CADA candidata se reutiliza la lógica exacta de TEST_Mario.py:
  * la MISMA base de datos analítica fija entre iteraciones,
  * los MISMOS draws de Halton scrambled (misma semilla SEED y N_DRAWS),
  * CountModel, fit (multiarranque para modelos con efectos aleatorios) e
    inferencia de coeficientes.

Se calcula lnL, k, BIC/AIC y la inferencia parámetro a parámetro (z o t,
p-valor, significancia). Se exige significancia de CADA parámetro incluido
(el umbral es configurable). Los parámetros de escala aleatoria en el borde
(sigma ≈ 0) se reportan como 0 con p-valor no definido y cuentan como
NO significativos.

Construcción del dataset analítico (Florida):
  * FREQ          : conteo de choques por segmento, agregado desde
                    crash_roadway_vehicle_driver.csv (o crash_event.csv).
  * LENGTH / offset: LEN de roadway_segment.csv.
  * AADT          : AVG_AADT de roadway_segment.csv.
  * ROUTE / grupo : ROADWAY_ID de roadway_segment.csv.
  * covariatas    : columnas numéricas de roadway_segment.csv
                    (AVG_TRUCK_FACTOR, MAX_SPEED, NUM_THRU_LANES,
                    SHOULDER_WIDTH, MEDIAN_WIDTH, ...).

Suposición de unión (documentada y configurable, pendiente de verificación
en informe_datasets_csv.txt):
  * crash_roadway_vehicle_driver.csv.LRS_ROADWAY  ↔  roadway_segment.csv.ROADWAY_ID
    (solo valores numéricos de ROADWAY_ID; los alfanuméricos tipo "93A..." no
    hacen match con LRS_ROADWAY).
  * crash_roadway_vehicle_driver.csv.LRS_MILEPOINT  entre
    roadway_segment.csv.BMP y roadway_segment.csv.EMP del mismo ROADWAY_ID.
  * LRS_MILEPOINT = -999 se trata como missing y se descarta el choque para
    fines de geocodificación al segmento.

Sistema de caché por firma canónica (SHA-256 sobre la especificación, la
huella de los datos, N_DRAWS y SEED) para evitar re-estimar duplicados.

Resultados: pandas.DataFrame ordenado por BIC, exportado a CSV y Markdown,
más un CSV con el detalle parámetro a parámetro de cada candidata.

No altera TEST_Mario.py: lo carga como módulo de solo lectura mediante
importlib.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import re
import sys
import time
from dataclasses import dataclass, field
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Self

import jax.numpy as jnp
import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t

# ---------------------------------------------------------------------------
# Rutas de los datos Florida (ajustables por CLI)
# ---------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent

# Directorio que contiene carpetas "fdot tables" y "crash tables".
# Por defecto se asume la estructura descrita por el usuario. Se puede
# sobresalir con --data-dir.
DEFAULT_DATA_DIR = (
    HERE.parent
    / "Lecturas"
    / "Prioritario"
    / "Data"
    / "Crashes"
    / "2025_Crash_Snapshot-FLHSMV_Preliminary-FDOT_Preliminary-Release_2026_1"
)

FDOT_TABLES_DIR = DEFAULT_DATA_DIR / "fdot tables"
CRASH_TABLES_DIR = DEFAULT_DATA_DIR / "crash tables"

ROADWAY_SEGMENT_CSV = FDOT_TABLES_DIR / "roadway_segment.csv"
CRASH_ROADWAY_VEHICLE_DRIVER_CSV = FDOT_TABLES_DIR / "crash_roadway_vehicle_driver.csv"
CRASH_EVENT_CSV = CRASH_TABLES_DIR / "crash_event.csv"

# ---------------------------------------------------------------------------
# Carga de TEST_Mario.py como módulo de solo lectura (sin ejecutar su main)
# ---------------------------------------------------------------------------

BASE_MODULE = HERE / "TEST_Mario.py"

if not BASE_MODULE.exists():
    raise SystemExit(f"No se encuentra el módulo base: {BASE_MODULE}")

_spec = spec_from_file_location("florida_test_mario_base", str(BASE_MODULE))
wm = module_from_spec(_spec)  # type: ignore[arg-type]
_spec.loader.exec_module(wm)  # type: ignore[union-attr]

# Pools de variables Florida (se validan contra las columnas reales de
# roadway_segment.csv al preparar los datos; las que no existan se descartan
# con un aviso). Nivel A = efecto constante; Nivel B = modula elasticidad.
DEFAULT_UPPER_POOL = (
    "AVG_TRUCK_FACTOR",
    "MAX_SPEED",
    "NUM_THRU_LANES",
    "SHOULDER_WIDTH",
    "MEDIAN_WIDTH",
)
DEFAULT_LOWER_POOL = (
    "AVG_TRUCK_FACTOR",
    "MAX_SPEED",
    "NUM_THRU_LANES",
    "SHOULDER_WIDTH",
    "MEDIAN_WIDTH",
)
DEFAULT_MUNDLAK_POOL = (
    "AVG_TRUCK_FACTOR",
    "NUM_THRU_LANES",
)

LENGTH_VAR = "LNLENGTH"  # ln(LENGTH) como regresor del nivel A

BIG = 1e9
DEFAULT_ALPHA = 0.05
# Criterio de borde idéntico al de coef_table en TEST_Mario.py:
# log_sigma < log(1e-4)  =>  sigma en el borde (estimado como 0).
LOG_SIGMA_BOUNDARY = math.log(1e-4)

# ---------------------------------------------------------------------------
# Huella de datos (invalida el caché si cambian los datos)
# ---------------------------------------------------------------------------


def fingerprint(df: pd.DataFrame) -> str:
    h = hashlib.sha256()
    h.update(pd.util.hash_pandas_object(df, index=False).values.tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Construcción del dataset analítico Florida
# ---------------------------------------------------------------------------


def _numeric_roadway_ids(seg: pd.DataFrame) -> set[str]:
    """Devuelve el conjunto de ROADWAY_ID que son puramente numéricos.

    LRS_ROADWAY en crash_roadway_vehicle_driver.csv es numérico (8 dígitos),
    mientras que ROADWAY_ID incluye valores alfanuméricos (p. ej. "93A...").
    Solo los numéricos pueden hacer match.
    """
    ids = seg["ROADWAY_ID"].dropna().astype(str)
    return {v for v in ids if v.isdigit()}


def build_florida_dataset(
    roadway_csv: Path | str = ROADWAY_SEGMENT_CSV,
    crash_csv: Path | str = CRASH_ROADWAY_VEHICLE_DRIVER_CSV,
    upper_pool: tuple[str, ...] = DEFAULT_UPPER_POOL,
    lower_pool: tuple[str, ...] = DEFAULT_LOWER_POOL,
    mundlak_pool: tuple[str, ...] = DEFAULT_MUNDLAK_POOL,
    verbose: bool = True,
) -> dict:
    """Construye la base analítica fija para toda la búsqueda.

    Pasos:
      1. Lee roadway_segment.csv (segmentos, geometría y tráfico).
      2. Lee crash_roadway_vehicle_driver.csv (una fila por choque;
         REPORT_NUMBER sin duplicados) y conserva LRS_ROADWAY y
         LRS_MILEPOINT.
      3. Une choques a segmentos por ROADWAY_ID == LRS_ROADWAY (numérico)
         y BMP <= LRS_MILEPOINT <= EMP.
      4. Agrega conteo de choques FREQ por segmento (ROADWAY_ID, BMP, EMP).
      5. Une con LEN, AVG_AADT y covariatas del segmento.
      6. Descarta segmentos sin LEN o sin AVG_AADT (necesarios para el modelo).

    Retorna un dict con el dataframe, n, route codes, y, ln_aadt, draws,
    fingerprint y la tabla de segmentos descartados.
    """
    roadway_csv = Path(roadway_csv)
    crash_csv = Path(crash_csv)

    if not roadway_csv.exists():
        raise SystemExit(f"No se encuentra: {roadway_csv}")
    if not crash_csv.exists():
        raise SystemExit(f"No se encuentra: {crash_csv}")

    if verbose:
        print("Leyendo roadway_segment.csv ...")
    # Columnas mínimas necesarias; el resto se añade si existe.
    seg_cols = ["ROADWAY_ID", "BMP", "EMP", "LEN", "AVG_AADT"]
    cov_cols = [
        c
        for c in (
            "AVG_TRUCK_FACTOR",
            "MAX_SPEED",
            "NUM_THRU_LANES",
            "SHOULDER_WIDTH",
            "MEDIAN_WIDTH",
            "SURFACE_TYPE",
            "SKID_TEST_RESULTS",
            "RURAL_URBAN_DESG",
            "FUNC_CLASS",
            "CONTEXT_CLASS",
            "DIR",
        )
    ]
    # Leer todo roadway_segment pero solo columnas usadas para evitar problemas
    # de tipos mixtos; ROADWAY_ID como string para preservar alfanuméricos.
    seg = pd.read_csv(roadway_csv, dtype={"ROADWAY_ID": "string"})
    # Normalizar tipos numéricos
    for c in ["BMP", "EMP", "LEN", "AVG_AADT"] + cov_cols:
        if c in seg.columns:
            seg[c] = pd.to_numeric(seg[c], errors="coerce")

    if verbose:
        print(f"  segmentos leídos: {len(seg)}")

    # --- Validar pools contra columnas disponibles ---
    def available(names):
        out = []
        for n in names:
            if n in seg.columns:
                out.append(n)
            else:
                if verbose:
                    print(f"  [aviso] covariable '{n}' no existe en roadway_segment.csv; se ignora.")
        return tuple(out)

    upper_pool = available(upper_pool)
    lower_pool = available(lower_pool)
    mundlak_pool = available(mundlak_pool)

    # --- Leer choques (solo columnas clave para ahorrar memoria) ---
    if verbose:
        print("Leyendo crash_roadway_vehicle_driver.csv ...")
    crash = pd.read_csv(
        crash_csv,
        usecols=["REPORT_NUMBER", "LRS_ROADWAY", "LRS_MILEPOINT"],
        dtype={"REPORT_NUMBER": "Int64", "LRS_ROADWAY": "string"},
    )
    crash["LRS_MILEPOINT"] = pd.to_numeric(crash["LRS_MILEPOINT"], errors="coerce")
    crash["LRS_ROADWAY_NUM"] = pd.to_numeric(crash["LRS_ROADWAY"], errors="coerce")

    if verbose:
        print(f"  filas de choque leídas: {len(crash)}")
        print(f"  LRS_ROADWAY nulos: {crash['LRS_ROADWAY'].isna().sum()}")
        print(f"  LRS_ROADWAY no numéricos: {crash['LRS_ROADWAY_NUM'].isna().sum() - crash['LRS_ROADWAY'].isna().sum()}")
        print(f"  LRS_MILEPOINT nulos: {crash['LRS_MILEPOINT'].isna().sum()}")
        print(f"  LRS_MILEPOINT == -999: {(crash['LRS_MILEPOINT'] == -999).sum()}")

    # --- Filtrar choques geocodificables ---
    numeric_ids = _numeric_roadway_ids(seg)
    # Mapear ROADWAY_ID numérico -> filas del segmento para range-check
    seg_num = seg[seg["ROADWAY_ID"].notna()].copy()
    seg_num["ROADWAY_ID_NUM"] = pd.to_numeric(seg_num["ROADWAY_ID"], errors="coerce")
    seg_num = seg_num[seg_num["ROADWAY_ID_NUM"].notna()]

    crash_geo = crash[
        crash["LRS_ROADWAY_NUM"].notna()
        & crash["LRS_MILEPOINT"].notna()
        & (crash["LRS_MILEPOINT"] != -999)
    ].copy()

    if verbose:
        print(f"  choques con LRS_ROADWAY numérico y milepoint válido: {len(crash_geo)}")

    crash_geo["LRS_ROADWAY_INT"] = crash_geo["LRS_ROADWAY_NUM"].astype("Int64")

    # Match por ROADWAY_ID numérico
    crash_geo = crash_geo[crash_geo["LRS_ROADWAY_INT"].isin(set(seg_num["ROADWAY_ID_NUM"].astype("Int64")))]

    if verbose:
        print(f"  choques cuyo LRS_ROADWAY coincide con un segmento numérico: {len(crash_geo)}")

    # --- Range-check por segmento (BMP <= LRS_MILEPOINT <= EMP) ---
    # Para cada choque, encontrar segmento(s) del mismo ROADWAY_ID cuyo rango
    # contenga el milepoint. Un choque puede caer en más de un segmento si
    # los rangos se solapan; se cuenta una vez por segmento contenedor.
    matches = []
    # Iterar por ROADWAY_ID para acotar el range-check (evita producto cruzado completo)
    for rw_id, grp in seg_num.groupby("ROADWAY_ID_NUM"):
        sub = crash_geo[crash_geo["LRS_ROADWAY_INT"] == int(rw_id)]
        if sub.empty:
            continue
        for _, srow in grp.iterrows():
            m = sub[
                (sub["LRS_MILEPOINT"] >= srow["BMP"])
                & (sub["LRS_MILEPOINT"] <= srow["EMP"])
            ]
            if not m.empty:
                matches.append(
                    pd.DataFrame(
                        {
                            "REPORT_NUMBER": m["REPORT_NUMBER"].values,
                            "ROADWAY_ID": srow["ROADWAY_ID"],
                            "BMP": srow["BMP"],
                            "EMP": srow["EMP"],
                            "LEN": srow["LEN"],
                        }
                    )
                )

    if matches:
        crash_seg = pd.concat(matches, ignore_index=True)
    else:
        crash_seg = pd.DataFrame(
            columns=["REPORT_NUMBER", "ROADWAY_ID", "BMP", "EMP", "LEN"]
        )

    if verbose:
        print(f"  choques asignados a segmento (con range-check): {len(crash_seg)}")
        print(f"  choques únicos asignados: {crash_seg['REPORT_NUMBER'].nunique() if len(crash_seg) else 0}")

    # --- Agregar FREQ por segmento ---
    if len(crash_seg):
        freq = (
            crash_seg.groupby(["ROADWAY_ID", "BMP", "EMP", "LEN"])
            .size()
            .reset_index(name="FREQ")
        )
    else:
        freq = pd.DataFrame(columns=["ROADWAY_ID", "BMP", "EMP", "LEN", "FREQ"])

    # --- Unir con segmentos (todos los segmentos, incluso sin choques) ---
    seg_use = seg_num[["ROADWAY_ID", "BMP", "EMP", "LEN", "AVG_AADT"] + list(upper_pool) + list(lower_pool) + list(mundlak_pool)].copy()
    d = seg_use.merge(freq, on=["ROADWAY_ID", "BMP", "EMP", "LEN"], how="left")
    d["FREQ"] = d["FREQ"].fillna(0).astype(int)

    # --- Descargar segmentos sin LEN o AVG_AADT (necesarios para el modelo) ---
    before = len(d)
    d = d.loc[d["LEN"].notna() & (d["LEN"] > 0) & d["AVG_AADT"].notna() & (d["AVG_AADT"] > 0)].reset_index(drop=True)
    dropped_seg = before - len(d)
    if verbose:
        print(f"  segmentos descartados por LEN/AADT inválidos: {dropped_seg}")
        print(f"  segmentos finales: {len(d)}")

    # --- LNLENGTH (para estimar ln(LENGTH) como regresor del nivel A) ---
    d["LNLENGTH"] = np.log(d["LENGTH"]) if "LENGTH" in d.columns else np.log(d["LEN"])
    # Normalizar: la columna de longitud se llama LEN en Florida; crear LENGTH como alias
    d["LENGTH"] = d["LEN"]

    # --- Mundlak: medias por ROADWAY_ID (ruta/grupo) ---
    codes, _ = pd.factorize(d["ROADWAY_ID"])
    for v in mundlak_pool:
        d[v + wm.ROUTE_SUFFIX] = d.groupby("ROADWAY_ID")[v].transform("mean")

    n = len(d)
    ctx = {
        "df": d,
        "n": n,
        "route": jnp.asarray(codes),
        "n_routes": int(codes.max()) + 1,
        "y": jnp.asarray(d["FREQ"].to_numpy(dtype=float)),
        "ln_aadt": jnp.asarray(np.log(d["AVG_AADT"].to_numpy(dtype=float))),
        "upper_pool": upper_pool,
        "lower_pool": lower_pool,
        "mundlak_pool": mundlak_pool,
    }
    ctx["draws"] = wm.halton_normals(ctx["n_routes"], int(wm.N_DRAWS), int(wm.SEED))
    ctx["fingerprint"] = fingerprint(d)
    return ctx


# ---------------------------------------------------------------------------
# Representación de la solución (cromosoma / estado)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Spec:
    """Especificación candidata de un modelo NB2 jerárquico (Florida).

    form          : 'flat' | 'hier'
    random        : 'none' | 'both' | 'elasticity' | 'baseline'
    upper         : variables de nivel A (efecto constante), sin LNLENGTH
    lower         : variables de nivel B (elasticidad), sin términos Mundlak
    est_length    : si True, LNLENGTH entra al nivel A con coeficiente estimado
    mundlak       : si True, se incluyen medias por ruta en el nivel B
    mundlak_vars  : variables a las que se les aplica Mundlak
    name          : etiqueta opcional (modelos canonicos)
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
        """Firma canónica para el caché (excluye la etiqueta cosmética)."""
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


# ---------------------------------------------------------------------------
# Inferencia parámetro a parámetro (réplica la convención de TEST_Mario.py)
# ---------------------------------------------------------------------------


@dataclass
class ParamResult:
    parameter: str      # nombre en escala de informe (log_ quitado)
    estimate: float     # en escala de informe (exp para log_*)
    se: float
    z: float            # estadístico (z ~ N(0,1) por defecto; opcional t)
    p_value: float | None
    significant: bool
    boundary: bool      # True si sigma en el borde (estimado como 0)
    log_scale: bool     # True si el parámetro viaja en escala log


def parameter_inference(
    fit,
    alpha: float = DEFAULT_ALPHA,
    stat_kind: str = "z",
    df_resid: int | None = None,
) -> list[ParamResult]:
    """Inferencia parámetro a parámetro, equivalente a coef_table de TEST_Mario.py.

    * Parámetros log_* (beta, alpha, sigma_*): se reportan en escala de
      informe (exp) con SE por el método del delta; z = estimate / se.
    * Borde de varianza (log_sigma < log(1e-4)): estimate = 0, se/z/p no
      definidos, significant = False, boundary = True.
    * p-valor bilateral: normal estándar (z) o t de Student con df_resid
      (opcional). alpha configurable (0.05 => |z| >= 1.96).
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
                False,  # boundary: solo True en la rama del borde (arriba)
                is_log,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Resultado de una candidata evaluada
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Estimación de una candidata con caché
# ---------------------------------------------------------------------------


@dataclass
class SearchConfig:
    mode: str = "sa"  # "sa" = Simulated Annealing | "exhaustive" = grid completo
    iterations: int = 40
    restarts: int = 2
    t0: float = 20.0
    cooling: float = 0.95
    alpha: float = DEFAULT_ALPHA
    stat_kind: str = "z"  # "z" (TEST_Mario.py) | "t" (df = n - k)
    exempt: tuple[str, ...] = ()  # parámetros exentos de exigencia de significancia
    penalty_insig: float = 50.0  # penalización BIC por parámetro no significativo
    big: float = BIG
    seed: int = 20261211
    cache_file: Path = Path("mh_florida_cache.pkl")
    move_weights: dict = field(
        default_factory=lambda: {
            "form": 0.10,
            "random": 0.10,
            "upper": 0.22,
            "lower": 0.22,
            "length": 0.08,
            "mundlak": 0.06,
            "mundlak_var": 0.12,
            "jump": 0.10,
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


def _save_cache(cache: dict, cache_file: Path) -> None:
    try:
        with cache_file.open("wb") as fh:
            pickle.dump(cache, fh)
    except Exception as exc:  # noqa: BLE001
        print(f"  [aviso] no se pudo escribir el caché: {exc}")


def _warm_start(warm_fits: list, form: str, random: str):
    """Elige un Fit previo para valores iniciales (calentamiento).

    TEST_Mario.py ya usa este truco (FLAT -> HIER, y entre modelos RE).
    Aquí se reusa el ajuste más reciente del mismo (form, random); si no lo
    hay, cualquier ajuste del mismo form; si ninguno, None (valores por
    defecto de start_values).
    """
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
) -> CandidateResult:
    """Estima una candidata (con caché) y devuelve su resultado completo."""
    key = spec.canonical_key(ctx["fingerprint"])
    if key in cache:
        res = cache[key]
        if not res.cached:
            res.cached = True
            _save_cache(cache, config.cache_file)
        return res

    t_start = time.perf_counter()
    f = None
    try:
        # Las especificaciones efectivas deben coincidir con las columnas
        # realmente presentes en el dataframe analítico (defensa contra pools
        # con variables que no existan tras la validación de columnas).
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
        )
        warm_fits.append((spec, f))
    except Exception as exc:  # noqa: BLE001 - se registra y se sigue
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
        )

    cache[key] = res
    _save_cache(cache, config.cache_file)
    return res


# ---------------------------------------------------------------------------
# Operadores de vecindad (mutaciones del estado)
# ---------------------------------------------------------------------------


def random_spec(rng: np.random.Generator, pools: dict) -> Spec:
    form = str(rng.choice(["flat", "hier"]))
    random = "none" if form == "flat" else str(
        rng.choice(["none", "both", "elasticity", "baseline"])
    )
    upper = tuple(sorted(v for v in pools["upper"] if rng.random() < 0.5))
    lower = tuple(sorted(v for v in pools["lower"] if rng.random() < 0.5))
    est_length = bool(rng.random() < 0.3)
    mundlak = bool(rng.random() < 0.3) and bool(pools["mundlak"])
    if mundlak:
        kk = int(rng.integers(1, len(pools["mundlak"]) + 1))
        mundlak_vars = tuple(
            sorted(rng.choice(pools["mundlak"], size=kk, replace=False).tolist())
        )
    else:
        mundlak_vars = ()
    return Spec(
        form=form,
        random=random,
        upper=upper,
        lower=lower,
        est_length=est_length,
        mundlak=mundlak,
        mundlak_vars=mundlak_vars,
    )


def mutate(spec: Spec, rng: np.random.Generator, pools: dict, weights: dict) -> Spec:
    """Un paso de la vecindad de Simulated Annealing."""
    move = str(
        rng.choice(
            list(weights),
            p=np.array(list(weights.values())) / sum(weights.values()),
        )
    )

    if move == "jump":
        return random_spec(rng, pools)

    form, random = spec.form, spec.random
    upper, lower = set(spec.upper), set(spec.lower)
    mu = set(spec.mundlak_vars)
    est_length, mundlak = spec.est_length, spec.mundlak

    if move == "form":
        form = "flat" if form == "hier" else "hier"
        if form == "flat":
            random = "none"  # no efectos aleatorios en flat
        elif random == "none":
            random = "both"
    elif move == "random" and form == "hier":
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

    return Spec(
        form=form,
        random=random,
        upper=tuple(sorted(upper)),
        lower=tuple(sorted(lower)),
        est_length=est_length,
        mundlak=mundlak,
        mundlak_vars=tuple(sorted(mu)),
    )


# ---------------------------------------------------------------------------
# Simulated Annealing
# ---------------------------------------------------------------------------


def _log_eval(res: CandidateResult, tag: str = "") -> None:
    total = res.n_significant + res.n_insignificant
    print(
        f"{tag:>4} {res.label:<56} k={res.k:2d} lnL={res.lnL:11.4f} "
        f"BIC={res.bic:10.2f} sig={res.n_significant}/{total} "
        f"conv={int(res.converged)} feas={int(res.feasible)} "
        f"{'(cached)' if res.cached else ''}"
    )


def simulated_annealing(ctx, pools, config, upper_pool, lower_pool, mundlak_pool):
    """Búsqueda por Simulated Annealing con penalización y reinicios."""
    rng = np.random.default_rng(config.seed)
    cache = _load_cache(config.cache_file)
    warm_fits: list = []
    best_feasible: CandidateResult | None = None
    best_overall: CandidateResult | None = None
    evaluated: dict[str, CandidateResult] = {}

    seeds = [
        Spec(form="hier", random="none", upper=tuple(pools["upper"]), lower=tuple(pools["lower"]))
    ]
    seeds += [random_spec(rng, pools) for _ in range(max(0, config.restarts - 1))]

    for spec0 in seeds:
        cur = evaluate_spec(
            spec0, ctx, cache, config, warm_fits, upper_pool, lower_pool, mundlak_pool
        )
        evaluated[cur.key] = cur
        _log_eval(cur, "INIT")
        for r in (cur,):
            if r.feasible and (
                best_feasible is None or r.bic < best_feasible.bic
            ):
                best_feasible = r
            if best_overall is None or r.fitness < best_overall.fitness:
                best_overall = r

        T = config.t0
        for it in range(config.iterations):
            cand = mutate(cur.spec, rng, pools, config.move_weights)
            cand_res = evaluate_spec(
                cand, ctx, cache, config, warm_fits, upper_pool, lower_pool, mundlak_pool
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
                if r.feasible and (
                    best_feasible is None or r.bic < best_feasible.bic
                ):
                    best_feasible = r
                if best_overall is None or r.fitness < best_overall.fitness:
                    best_overall = r

    return best_feasible, best_overall, evaluated


# ---------------------------------------------------------------------------
# Búsqueda exhaustiva (grid search completo)
# ---------------------------------------------------------------------------


def _subsets(items: tuple[str, ...]) -> list[tuple[str, ...]]:
    """Todos los subconjuntos ordenados de una tupla (incluye vacío)."""
    n = len(items)
    out: list[tuple[str, ...]] = []
    for mask in range(1 << n):
        subset = tuple(sorted(items[i] for i in range(n) if mask & (1 << i)))
        out.append(subset)
    return out


def generate_all_specs(pools: dict, upper_pool, lower_pool, mundlak_pool) -> list[Spec]:
    """Genera TODAS las especificaciones estructuralmente válidas."""
    specs: list[Spec] = []

    # --- flat: random = none obligatorio ---
    for upper in _subsets(pools["upper"]):
        for lower in _subsets(pools["lower"]):
            for est_length in (False, True):
                for mundlak in (False, True):
                    mundlak_opts = [()] if not mundlak else _subsets(pools["mundlak"])
                    for mundlak_vars in mundlak_opts:
                        if mundlak and not mundlak_vars:
                            continue
                        spec = Spec(
                            form="flat",
                            random="none",
                            upper=upper,
                            lower=lower,
                            est_length=est_length,
                            mundlak=mundlak,
                            mundlak_vars=mundlak_vars,
                        )
                        if spec.structural_ok(upper_pool, lower_pool, mundlak_pool):
                            specs.append(spec)

    # --- hier: random puede ser none, both, elasticity o baseline ---
    for random in ("none", "both", "elasticity", "baseline"):
        for upper in _subsets(pools["upper"]):
            for lower in _subsets(pools["lower"]):
                for est_length in (False, True):
                    for mundlak in (False, True):
                        mundlak_opts = [()] if not mundlak else _subsets(pools["mundlak"])
                        for mundlak_vars in mundlak_opts:
                            if mundlak and not mundlak_vars:
                                continue
                            spec = Spec(
                                form="hier",
                                random=random,
                                upper=upper,
                                lower=lower,
                                est_length=est_length,
                                mundlak=mundlak,
                                mundlak_vars=mundlak_vars,
                            )
                            if spec.structural_ok(
                                upper_pool, lower_pool, mundlak_pool
                            ):
                                specs.append(spec)

    return specs


def exhaustive_search(ctx, pools, config, upper_pool, lower_pool, mundlak_pool):
    """Búsqueda exhaustiva (grid search) sobre todas las combinaciones válidas.

    GARANTIZA el óptimo global (menor BIC entre las factibles) dentro del
    espacio definido por los pools.
    """
    cache = _load_cache(config.cache_file)
    warm_fits: list = []
    all_specs = generate_all_specs(pools, upper_pool, lower_pool, mundlak_pool)
    total = len(all_specs)
    print(f"  Espacio exhaustivo: {total} especificaciones estructuralmente válidas.")
    best_feasible: CandidateResult | None = None
    best_overall: CandidateResult | None = None
    evaluated: dict[str, CandidateResult] = {}

    for idx, spec in enumerate(all_specs, start=1):
        res = evaluate_spec(
            spec, ctx, cache, config, warm_fits, upper_pool, lower_pool, mundlak_pool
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


# ---------------------------------------------------------------------------
# Modelos canonicos de TEST_Mario.py (referencia de alineación)
# ---------------------------------------------------------------------------


def canonical_specs(upper_pool, lower_pool) -> list[Spec]:
    """Especificaciones canonicas que replican los modelos de TEST_Mario.py."""
    return [
        Spec(form="flat", random="none", upper=tuple(upper_pool), lower=tuple(lower_pool),
             name="FLAT (canonico)"),
        Spec(form="hier", random="none", upper=tuple(upper_pool), lower=tuple(lower_pool),
             name="HIER (canonico)"),
        Spec(form="hier", random="both", upper=tuple(upper_pool), lower=tuple(lower_pool),
             name="RE (canonico)"),
        Spec(form="hier", random="elasticity", upper=tuple(upper_pool), lower=tuple(lower_pool),
             name="RE_ELAST (canonico)"),
        Spec(form="hier", random="baseline", upper=tuple(upper_pool), lower=tuple(lower_pool),
             name="RE_BASE (canonico)"),
    ]


# ---------------------------------------------------------------------------
# Salidas: tabla comparativa y detalle parámetro a parámetro
# ---------------------------------------------------------------------------


def results_dataframe(evaluated: dict[str, CandidateResult]) -> pd.DataFrame:
    rows = []
    for res in evaluated.values():
        total_req = res.n_significant + res.n_insignificant
        rows.append(
            dict(
                spec=res.label,
                form=res.spec.form,
                random=res.spec.random,
                upper=", ".join(res.spec.upper) or "∅",
                lower=", ".join(res.spec.lower) or "∅",
                est_length=res.spec.est_length,
                mundlak=res.spec.mundlak,
                mundlak_vars=", ".join(res.spec.mundlak_vars) or "∅",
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
        best_feasible_bic = df.loc[df["feasible"], "bic"].min()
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
        "rank", "spec", "form", "random", "upper", "lower", "k", "lnL", "aic",
        "bic", "delta_bic_vs_best_feasible", "n_significant", "n_insignificant",
        "n_boundary", "all_significant", "converged", "feasible", "min_p",
        "max_p", "fitness",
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
    paths["results_csv"] = out_dir / "mh_florida_results.csv"
    df.to_csv(paths["results_csv"], index=False)
    paths["results_md"] = out_dir / "mh_florida_results.md"
    paths["results_md"].write_text(_df_to_markdown(df, title), encoding="utf-8")
    paths["params_csv"] = out_dir / "mh_florida_parameters.csv"
    params_df.to_csv(paths["params_csv"], index=False)
    return paths


# ---------------------------------------------------------------------------
# Flujo principal
# ---------------------------------------------------------------------------


def run_search(
    mode: str = "sa",
    iterations: int = 40,
    restarts: int = 2,
    alpha: float = DEFAULT_ALPHA,
    stat_kind: str = "z",
    exempt: tuple[str, ...] = (),
    seed: int = 20261211,
    out_dir: str | Path = "mh_florida_output",
    cache_file: str | Path = "mh_florida_cache.pkl",
    no_cache: bool = False,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    roadway_csv: str | Path = ROADWAY_SEGMENT_CSV,
    crash_csv: str | Path = CRASH_ROADWAY_VEHICLE_DRIVER_CSV,
    upper_pool: tuple[str, ...] = DEFAULT_UPPER_POOL,
    lower_pool: tuple[str, ...] = DEFAULT_LOWER_POOL,
    mundlak_pool: tuple[str, ...] = DEFAULT_MUNDLAK_POOL,
    show_top: int = 15,
    verbose: bool = True,
) -> dict:
    """Ejecuta la búsqueda metaheurística y devuelve los resultados."""
    ctx = build_florida_dataset(
        roadway_csv=roadway_csv,
        crash_csv=crash_csv,
        upper_pool=upper_pool,
        lower_pool=lower_pool,
        mundlak_pool=mundlak_pool,
        verbose=verbose,
    )
    pools = {"upper": ctx["upper_pool"], "lower": ctx["lower_pool"], "mundlak": ctx["mundlak_pool"]}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if no_cache:
        cache_file = out_dir / "mh_florida_cache_void.pkl"

    config = SearchConfig(
        mode=mode,
        iterations=iterations,
        restarts=restarts,
        alpha=alpha,
        stat_kind=stat_kind,
        exempt=exempt,
        seed=seed,
        cache_file=Path(cache_file),
    )

    title = (
        "Búsqueda metaheurística de especificaciones NB2 - "
        "Florida FDOT/FLHSMV 2025 (TEST_Mario.py base)"
    )
    print("=" * 100)
    print(title.upper())
    print("=" * 100)
    print(
        f"Datos: n = {ctx['n']} segmentos, rutas = {ctx['n_routes']}, "
        f"Halton draws = {wm.N_DRAWS}, seed = {wm.SEED}"
    )
    print(f"Regla de significancia: p < {alpha} ({stat_kind.upper()}); "
          f"parámetros exentos: {exempt or 'ninguno'}")
    print(f"Pools: upper = {pools['upper']}; lower = {pools['lower']}; mundlak = {pools['mundlak']}")
    print("Criterio de borde: sigma < 1e-4 => estimado como 0, p no definido, no significativo.")
    print(f"Caché: {'desactivado' if no_cache else config.cache_file}")
    print("=" * 100)

    # 1) Modelos canonicos de referencia (alineación con TEST_Mario.py)
    print("\n>>> Modelos canonicos de referencia (base TEST_Mario.py):")
    cache = {} if no_cache else _load_cache(config.cache_file)
    warm_fits: list = []
    canonical_results: dict[str, CandidateResult] = {}
    for spec in canonical_specs(pools["upper"], pools["lower"]):
        res = evaluate_spec(
            spec, ctx, cache, config, warm_fits,
            pools["upper"], pools["lower"], pools["mundlak"]
        )
        canonical_results[res.key] = res
        _log_eval(res, "CANON")

    # 2) Búsqueda sobre el espacio de especificaciones
    if config.mode == "exhaustive":
        print(
            f"\n>>> Búsqueda EXHAUSTIVA (grid search completo sobre "
            f"{len(generate_all_specs(pools, pools['upper'], pools['lower'], pools['mundlak']))} especificaciones)"
        )
        best_feasible, best_overall, sa_evaluated = exhaustive_search(
            ctx, pools, config, pools["upper"], pools["lower"], pools["mundlak"]
        )
    elif config.mode == "sa":
        print(
            f"\n>>> Simulated Annealing: {config.iterations} iteraciones x {config.restarts} reinicios, "
            f"T0 = {config.t0}, cooling = {config.cooling}"
        )
        best_feasible, best_overall, sa_evaluated = simulated_annealing(
            ctx, pools, config, pools["upper"], pools["lower"], pools["mundlak"]
        )
    else:
        raise ValueError(f"Modo desconocido: {config.mode!r}. Usa 'sa' o 'exhaustive'.")

    # Fusionar resultados canonicos y búsqueda
    evaluated = {**canonical_results, **sa_evaluated}

    # Mejores sobre TODO lo evaluado (modelos canonicos + recorrido)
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
    print(f"TABLA COMPARATIVA ({len(df)} especificaciones evaluadas, ordenada por BIC)")
    print("=" * 100)
    show_cols = [
        "rank", "spec", "form", "random", "k", "lnL", "bic",
        "delta_bic_vs_best_feasible", "n_significant", "n_insignificant",
        "n_boundary", "converged", "feasible",
    ]
    show_cols = [c for c in show_cols if c in df.columns]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df.head(show_top)[show_cols].to_string(index=False))
    if len(df) > show_top:
        print(f"... ({len(df) - show_top} especificaciones más en el CSV/Markdown)")

    if best_feasible is not None:
        print("\n>>> Mejor modelo factible (todos los parámetros significativos):")
        print(
            f"    {best_feasible.label}  BIC = {best_feasible.bic:.4f}  "
            f"lnL = {best_feasible.lnL:.4f}  k = {best_feasible.k}"
        )
    else:
        print("\n>>> No se encontró ninguna especificación factible con "
              "todos los parámetros significativos.")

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
        description="Búsqueda metaheurística (Simulated Annealing) de especificaciones NB2 "
        "para datos Florida FDOT/FLHSMV 2025, sobre la base de TEST_Mario.py."
    )
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="Directorio con fdot tables y crash tables")
    parser.add_argument("--roadway-csv", default=str(ROADWAY_SEGMENT_CSV), help="Ruta a roadway_segment.csv")
    parser.add_argument("--crash-csv", default=str(CRASH_ROADWAY_VEHICLE_DRIVER_CSV), help="Ruta a crash_roadway_vehicle_driver.csv")
    parser.add_argument("--out-dir", default="mh_florida_output", help="Directorio de salidas")
    parser.add_argument("--mode", choices=["sa", "exhaustive"], default="sa",
                        help="Modo de búsqueda: 'sa' (por defecto) o 'exhaustive'")
    parser.add_argument("--iterations", type=int, default=40, help="Iteraciones de SA por reinicio")
    parser.add_argument("--restarts", type=int, default=2, help="Número de reinicios")
    parser.add_argument("--t0", type=float, default=20.0, help="Temperatura inicial")
    parser.add_argument("--cooling", type=float, default=0.95, help="Factor de enfriamiento geométrico")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="Umbral de significancia")
    parser.add_argument("--stat-kind", choices=["z", "t"], default="z",
                        help="'z': normal estándar; 't': t de Student df=n-k")
    parser.add_argument("--exempt", nargs="*", default=[], help="Parámetros exentos de significancia")
    parser.add_argument("--seed", type=int, default=20261211, help="Semilla de la búsqueda")
    parser.add_argument("--no-cache", action="store_true", help="Desactivar el caché de especificaciones")
    parser.add_argument("--show-top", type=int, default=15, help="Filas a mostrar en consola")
    parser.add_argument("--upper", nargs="*", default=list(DEFAULT_UPPER_POOL), help="Pool nivel A")
    parser.add_argument("--lower", nargs="*", default=list(DEFAULT_LOWER_POOL), help="Pool nivel B")
    parser.add_argument("--mundlak", nargs="*", default=list(DEFAULT_MUNDLAK_POOL), help="Pool Mundlak")
    args = parser.parse_args(argv)

    run_search(
        mode=args.mode,
        iterations=args.iterations,
        restarts=args.restarts,
        alpha=args.alpha,
        stat_kind=args.stat_kind,
        exempt=tuple(args.exempt),
        seed=args.seed,
        out_dir=args.out_dir,
        cache_file=(args.out_dir + "/mh_florida_cache.pkl" if not args.no_cache else None),
        no_cache=args.no_cache,
        data_dir=args.data_dir,
        roadway_csv=args.roadway_csv,
        crash_csv=args.crash_csv,
        upper_pool=tuple(args.upper),
        lower_pool=tuple(args.lower),
        mundlak_pool=tuple(args.mundlak),
        show_top=args.show_top,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
