#!/usr/bin/env python3
"""
washington_mh_search.py
=======================

Búsqueda metaheurística (Simulated Annealing) sobre especificaciones de
modelos NB2 de siniestralidad vial, **compatible con TEST_Mario.py**
(washington_quick.py) sin modificarlo.

Explora combinaciones de:
  * forma del modelo: flat | hier
  * efectos aleatorios: none | both | elasticity | baseline (solo hier)
  * variables de nivel A (upper, efecto constante / CMF constante) y nivel B
    (lower, moduladoras de la elasticidad al AADT)
  * ln(LENGTH) como offset fijo o como regresor estimado del nivel A
  * términos de Mundlak (medias por ruta) en el nivel B

Para CADA candidata se reutiliza la lógica exacta de TEST_Mario.py:
  * la MISMA base de datos (fija entre iteraciones; misma limpieza R1 +
    DROP_IDS para que lnL y BIC sean comparables),
  * los MISMOS draws de Halton scrambled (misma semilla SEED y N_DRAWS),
  * CountModel, fit (multiarranque para modelos con efectos aleatorios) e
    inferencia de coef_table (errores ML, y agrupados por ruta cuando
    proceden).

Se calcula lnL, k, BIC/AIC y la inferencia parámetro a parámetro (z o t,
p-valor, significancia). Se exige significancia de CADA parámetro incluido
(el umbral es configurable). Los parámetros de escala aleatoria en el borde
(sigma ≈ 0) se reportan como 0 con p-valor no definido y cuentan como
NO significativos.

Sistema de caché por firma canónica (SHA-1 sobre la especificación, la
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

HERE = Path(__file__).resolve().parent
BASE_MODULE = HERE / "TEST_Mario.py"

if not BASE_MODULE.exists():
    raise SystemExit(f"No se encuentra el modulo base: {BASE_MODULE}")

# ---------------------------------------------------------------------------
# Carga de TEST_Mario.py como modulo de solo lectura (sin ejecutar su main)
# ---------------------------------------------------------------------------

_spec = spec_from_file_location("washington_quick_base", str(BASE_MODULE))
wm = module_from_spec(_spec)  # type: ignore[arg-type]
_spec.loader.exec_module(wm)  # type: ignore[union-attr]

# Pools de variables: EXCLUSIVAMENTE los que declara TEST_Mario.py. No se
# inventa nombre de columna alguno.
UPPER_POOL = tuple(wm.UPPER_VARS)      # nivel A (efecto constante)
LOWER_POOL = tuple(wm.LOWER_VARS)      # nivel B (modula elasticidad al AADT)
MUNDLAK_POOL = tuple(wm.MUNDLAK_VARS)  # candidatas a efecto Mundlak (nivel B)
LENGTH_VAR = "LNLENGTH"                # ln(LENGTH) como regresor del nivel A

BIG = 1e9
DEFAULT_ALPHA = 0.05
# Criterio de borde idéntico al de coef_table en TEST_Mario.py:
# log_sigma < log(1e-4)  =>  sigma en el borde (estimado como 0).
LOG_SIGMA_BOUNDARY = math.log(1e-4)

# ---------------------------------------------------------------------------
# Huella de datos (asegura que el cache se invalide si cambian los datos)
# ---------------------------------------------------------------------------

def fingerprint(df: pd.DataFrame) -> str:
    h = hashlib.sha1()
    h.update(pd.util.hash_pandas_object(df, index=False).values.tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Base de datos fija para toda la búsqueda
# ---------------------------------------------------------------------------

def prepare_fixed_data(
    source: str = wm.DATA_URL,
    drop_ids: tuple[int, ...] = wm.DROP_IDS,
    upper_pool: tuple[str, ...] = UPPER_POOL,
    lower_pool: tuple[str, ...] = LOWER_POOL,
    mundlak_pool: tuple[str, ...] = MUNDLAK_POOL,
) -> dict:
    """Construye UNA base de datos fija para toda la búsqueda.

    La limpieza automática (regla R1) se aplica sobre la UNION de los campos
    brutos de todas las variables candidatas, de modo que el tamaño de la
    muestra (n) y las rutas sean identicos para cada candidata. Esto hace
    que lnL y BIC sean comparables entre especificaciones (condicion
    indispensable para comparar BIC).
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

    # Los terminos de Mundlak (medias por ruta) se precalculan una sola vez;
    # cada candidata decide cuales incluye.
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


# ---------------------------------------------------------------------------
# Representacion de la solucion (cromosoma / estado)
# ---------------------------------------------------------------------------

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
        return f"{self.form.upper()}{rnd} {{{tier_a}}} / {{{tier_b}}}{' [' + ','.join(extra) + ']' if extra else ''}"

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
        return hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def structural_ok(self) -> bool:
        if self.form not in ("flat", "hier"):
            return False
        if self.form == "flat" and self.random != "none":
            return False  # TEST_Mario.py: efectos aleatorios solo en hier
        if self.random not in ("none", "both", "elasticity", "baseline"):
            return False
        for v in self.upper:
            if v != LENGTH_VAR and v not in UPPER_POOL:
                return False
        if any(v not in LOWER_POOL for v in self.lower):
            return False
        if self.mundlak:
            if not self.mundlak_vars or any(v not in MUNDLAK_POOL for v in self.mundlak_vars):
                return False
        elif self.mundlak_vars:
            return False
        return True


# ---------------------------------------------------------------------------
# Inferencia parametro a parametro (replica la convención de TEST_Mario.py)
# ---------------------------------------------------------------------------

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

    * Parametros log_* (beta, alpha, sigma_*): se reportan en escala de
      informe (exp) con SE por el metodo del delta; z = estimate / se.
    * Borde de varianza (log_sigma < log(1e-4)): estimate = 0, se/z/p no
      definidos, significant = False, boundary = True.
    * p-valor bilateral: normal estandar (z) o t de Student con df_resid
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
                False,       # boundary: solo True en la rama del borde (arriba)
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
        vals = [p.p_value for p in self.params
                if p.p_value is not None and math.isfinite(p.p_value)]
        return float(min(vals)) if vals else np.nan

    @property
    def max_p(self) -> float:
        vals = [p.p_value for p in self.params
                if p.p_value is not None and math.isfinite(p.p_value)]
        return float(max(vals)) if vals else np.nan


# ---------------------------------------------------------------------------
# Estimacion de una candidata con cache
# ---------------------------------------------------------------------------

@dataclass
class SearchConfig:
    mode: str = "sa"                # "sa" = Simulated Annealing | "exhaustive" = grid search completo
    iterations: int = 40
    restarts: int = 2
    t0: float = 20.0
    cooling: float = 0.95
    alpha: float = DEFAULT_ALPHA
    stat_kind: str = "z"           # "z" (TEST_Mario.py) | "t" (df = n - k)
    exempt: tuple[str, ...] = ()   # parametros exentos de exigencia de significancia
    penalty_insig: float = 50.0    # penalizacion BIC por parametro no significativo
    big: float = BIG
    seed: int = 20261211
    cache_file: Path = Path("mh_search_cache.pkl")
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
        print(f"  [aviso] no se pudo escribir el cache: {exc}")


def _warm_start(warm_fits: list, form: str, random: str):
    """Elige un Fit previo para valores iniciales (calentamiento).

    TEST_Mario.py ya usa este truco (FLAT -> HIER, y entre modelos RE).
    Aqui se reusa el ajuste mas reciente del mismo (form, random); si no lo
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
) -> CandidateResult:
    """Estima una candidata (con cache) y devuelve su resultado completo."""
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
        upper = spec.effective_upper()
        lower = spec.effective_lower()
        cols = list(upper) + list(lower)
        n = ctx["n"]
        if spec.est_length:
            offset = np.zeros(n, dtype=float)
        else:
            offset = np.asarray(
                np.log(ctx["df"]["LENGTH"].to_numpy(dtype=float))
            )

        m = wm.CountModel(
            spec.label(),
            spec.form,
            spec.random,
            upper=tuple(upper),
            lower=tuple(lower),
            W=(jnp.asarray(ctx["df"][cols].to_numpy(dtype=float)) if cols
               else jnp.zeros((n, 0))),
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
        form=form, random=random, upper=upper, lower=lower,
        est_length=est_length, mundlak=mundlak, mundlak_vars=mundlak_vars,
    )


def mutate(spec: Spec, rng: np.random.Generator, pools: dict,
           weights: dict) -> Spec:
    """Un paso del vecindad de Simulated Annealing."""
    move = str(rng.choice(
        list(weights),
        p=np.array(list(weights.values())) / sum(weights.values()),
    ))

    if move == "jump":
        return random_spec(rng, pools)

    form, random = spec.form, spec.random
    upper, lower = set(spec.upper), set(spec.lower)
    mu = set(spec.mundlak_vars)
    est_length, mundlak = spec.est_length, spec.mundlak

    if move == "form":
        form = "flat" if form == "hier" else "hier"
        if form == "flat":
            random = "none"  # TEST_Mario.py: no random effects en flat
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
        form=form, random=random,
        upper=tuple(sorted(upper)), lower=tuple(sorted(lower)),
        est_length=est_length, mundlak=mundlak,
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


def simulated_annealing(ctx: dict, pools: dict, config: SearchConfig):
    """Busqueda por Simulated Annealing con penalizacion y reinicios.

    Fitness = BIC si la candidata es factible (convergente, k < n y todos
    los parametros requeridos significativos); en caso contrario BIC +
    penalizacion por parametro no significativo (+ BIG si no converge o
    k >= n). Se aceptan mejoras siempre y peores con probabilidad de
    Metropolis exp(-delta_fitness / T). Enfriamiento geometrico con T0 y
    cooling configurables, y varios reinicios desde estados base y aleatorios.
    """
    rng = np.random.default_rng(config.seed)
    cache = _load_cache(config.cache_file)
    warm_fits: list = []
    best_feasible: CandidateResult | None = None
    best_overall: CandidateResult | None = None
    evaluated: dict[str, CandidateResult] = {}

    seeds = [Spec(form="hier", random="none",
                  upper=tuple(pools["upper"]), lower=tuple(pools["lower"]))]
    seeds += [random_spec(rng, pools) for _ in range(max(0, config.restarts - 1))]

    for spec0 in seeds:
        cur = evaluate_spec(spec0, ctx, cache, config, warm_fits)
        evaluated[cur.key] = cur
        _log_eval(cur, "INIT")
        for r in (cur,):
            if r.feasible and (best_feasible is None or r.bic < best_feasible.bic):
                best_feasible = r
            if best_overall is None or r.fitness < best_overall.fitness:
                best_overall = r

        T = config.t0
        for it in range(config.iterations):
            cand = mutate(cur.spec, rng, pools, config.move_weights)
            cand_res = evaluate_spec(cand, ctx, cache, config, warm_fits)
            evaluated[cand_res.key] = cand_res
            _log_eval(cand_res, f"it{it + 1}")

            accept = cand_res.fitness < cur.fitness
            if not accept and T > 0:
                accept = bool(rng.random() < math.exp(
                    (cur.fitness - cand_res.fitness) / max(T, 1e-12)
                ))
            if accept:
                cur = cand_res
            T *= config.cooling

            for r in (cur, cand_res):
                if r.feasible and (best_feasible is None or r.bic < best_feasible.bic):
                    best_feasible = r
                if best_overall is None or r.fitness < best_overall.fitness:
                    best_overall = r

    return best_feasible, best_overall, evaluated


# ---------------------------------------------------------------------------
# Busqueda exhaustiva (grid search completo)
# ---------------------------------------------------------------------------

def _subsets(items: tuple[str, ...]) -> list[tuple[str, ...]]:
    """Todos los subconjuntos ordenados de una tupla de items (incluye vacio)."""
    n = len(items)
    out: list[tuple[str, ...]] = []
    for mask in range(1 << n):
        subset = tuple(sorted(items[i] for i in range(n) if mask & (1 << i)))
        out.append(subset)
    return out


def generate_all_specs(pools: dict) -> list[Spec]:
    """Genera TODAS las especificaciones estructuralmente validas del espacio
    definido por los pools de variables de TEST_Mario.py.

    El espacio es el producto cartesiano de:
      * form: flat (random=none forzado) | hier (random en {none,both,elasticity,baseline})
      * upper: cualquier subconjunto de UPPER_POOL
      * lower: cualquier subconjunto de LOWER_POOL
      * est_length: {False, True}
      * mundlak: {False, True}; si True, mundlak_vars = subconjunto no vacio de MUNDLAK_POOL
    Cada candidata se filtra con Spec.structural_ok().
    """
    specs: list[Spec] = []

    # --- flat: random = none obligatorio (TEST_Mario.py no permite random en flat)
    for upper in _subsets(pools["upper"]):
        for lower in _subsets(pools["lower"]):
            for est_length in (False, True):
                for mundlak in (False, True):
                    mundlak_opts = [()] if not mundlak else _subsets(pools["mundlak"])
                    for mundlak_vars in mundlak_opts:
                        if mundlak and not mundlak_vars:
                            continue
                        spec = Spec(
                            form="flat", random="none",
                            upper=upper, lower=lower,
                            est_length=est_length,
                            mundlak=mundlak,
                            mundlak_vars=mundlak_vars,
                        )
                        if spec.structural_ok():
                            specs.append(spec)

    # --- hier: random puede ser none, both, elasticity o baseline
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
                                form="hier", random=random,
                                upper=upper, lower=lower,
                                est_length=est_length,
                                mundlak=mundlak,
                                mundlak_vars=mundlak_vars,
                            )
                            if spec.structural_ok():
                                specs.append(spec)

    return specs


def exhaustive_search(ctx: dict, pools: dict, config: SearchConfig):
    """Busqueda exhaustiva (grid search) sobre todas las combinaciones
    estructuralmente validas.

    GARANTIZA el optimo global (menor BIC entre las factibles) dentro del
    espacio definido por los pools, a costa de evaluar cada candidata.
    Reutiliza el cache de firmas canónicas para no re-estimar especificaciones
    ya vistas (por ej. de una ejecucion previa de SA o canonica).
    """
    cache = _load_cache(config.cache_file)
    warm_fits: list = []
    all_specs = generate_all_specs(pools)
    total = len(all_specs)
    print(f"  Espacio exhaustivo: {total} especificaciones estructuralmente validas.")
    best_feasible: CandidateResult | None = None
    best_overall: CandidateResult | None = None
    evaluated: dict[str, CandidateResult] = {}

    for idx, spec in enumerate(all_specs, start=1):
        res = evaluate_spec(spec, ctx, cache, config, warm_fits)
        evaluated[res.key] = res

        # Progreso: cada 25, al final, o inmediatamente si es factible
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
# Modelos canonicos de TEST_Mario.py (referencia de alineacion)
# ---------------------------------------------------------------------------

CANONICAL_SPECS = [
    Spec(form="flat", random="none", upper=UPPER_POOL, lower=LOWER_POOL,
         name="FLAT (canonico)"),
    Spec(form="hier", random="none", upper=UPPER_POOL, lower=LOWER_POOL,
         name="HIER (canonico)"),
    Spec(form="hier", random="both", upper=UPPER_POOL, lower=LOWER_POOL,
         name="RE (canonico)"),
    Spec(form="hier", random="elasticity", upper=UPPER_POOL, lower=LOWER_POOL,
         name="RE_ELAST (canonico)"),
    Spec(form="hier", random="baseline", upper=UPPER_POOL, lower=LOWER_POOL,
         name="RE_BASE (canonico)"),
]


# ---------------------------------------------------------------------------
# Salidas: tabla comparativa y detalle parametro a parametro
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


def write_outputs(
    df: pd.DataFrame,
    params_df: pd.DataFrame,
    out_dir: Path,
    title: str,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    paths["results_csv"] = out_dir / "mh_search_results.csv"
    df.to_csv(paths["results_csv"], index=False)
    paths["results_md"] = out_dir / "mh_search_results.md"
    paths["results_md"].write_text(_df_to_markdown(df, title), encoding="utf-8")
    paths["params_csv"] = out_dir / "mh_search_parameters.csv"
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
    out_dir: str | Path = "mh_search_output",
    cache_file: str | Path = "mh_search_cache.pkl",
    no_cache: bool = False,
    data_source: str = wm.DATA_URL,
    show_top: int = 15,
) -> dict:
    """Ejecuta la busqueda metaheuristica y devuelve los resultados."""
    ctx = prepare_fixed_data(source=data_source)
    pools = {"upper": UPPER_POOL, "lower": LOWER_POOL, "mundlak": MUNDLAK_POOL}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if no_cache:
        cache_file = out_dir / "mh_search_cache_void.pkl"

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

    title = ("Busqueda metaheuristica de especificaciones NB2 - "
             "Washington Ex16-3 (TEST_Mario.py)")
    print("=" * 100)
    print(title.upper())
    print("=" * 100)
    print(f"Datos: n = {ctx['n']} segmentos, rutas = {ctx['n_routes']}, "
          f"Halton draws = {wm.N_DRAWS}, seed = {wm.SEED}")
    print(f"Regla de significancia: p < {alpha} ({stat_kind.upper()}); "
          f"parametros exentos: {exempt or 'ninguno'}")
    print(f"Pools: upper = {UPPER_POOL}; lower = {LOWER_POOL}; mundlak = {MUNDLAK_POOL}")
    print("Criterio de borde: sigma < 1e-4 => estimado como 0, p no definido, no significativo.")
    print(f"Cache: {'desactivado' if no_cache else config.cache_file}")
    print("=" * 100)

    # 1) Modelos canonicos de TEST_Mario.py (alineacion de referencia)
    print("\n>>> Modelos canonicos de referencia (TEST_Mario.py):")
    cache = {} if no_cache else _load_cache(config.cache_file)
    warm_fits: list = []
    canonical_results: dict[str, CandidateResult] = {}
    for spec in CANONICAL_SPECS:
        res = evaluate_spec(spec, ctx, cache, config, warm_fits)
        canonical_results[res.key] = res
        _log_eval(res, "CANON")

    # 2) Busqueda sobre el espacio de especificaciones
    if config.mode == "exhaustive":
        print(f"\n>>> Busqueda EXHAUSTIVA (grid search completo sobre {len(generate_all_specs(pools))} especificaciones)")
        best_feasible, best_overall, sa_evaluated = exhaustive_search(ctx, pools, config)
    elif config.mode == "sa":
        print(f"\n>>> Simulated Annealing: {config.iterations} iteraciones x {config.restarts} reinicios, "
              f"T0 = {config.t0}, cooling = {config.cooling}")
        best_feasible, best_overall, sa_evaluated = simulated_annealing(ctx, pools, config)
    else:
        raise ValueError(f"Modo desconocido: {config.mode!r}. Usa 'sa' o 'exhaustive'.")

    # Fusionar resultados canonicos y SA
    evaluated = {**canonical_results, **sa_evaluated}

    # Mejores sobre TODO lo evaluado (modelos canonicos + recorrido SA)
    best_feasible = None
    best_overall = None
    for r in evaluated.values():
        if r.feasible and (best_feasible is None or r.bic < best_feasible.bic):
            best_feasible = r
        if best_overall is None or r.fitness < best_overall.fitness:
            best_overall = r

    cache = {} if no_cache else _load_cache(config.cache_file)
    # (evaluate_spec ya guarda el cache en disco tras cada nueva estimacion)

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
        print(f"... ({len(df) - show_top} especificaciones mas en el CSV/Markdown)")

    if best_feasible is not None:
        print("\n>>> Mejor modelo factible (todos los parametros significativos):")
        print(f"    {best_feasible.label}  BIC = {best_feasible.bic:.4f}  "
              f"lnL = {best_feasible.lnL:.4f}  k = {best_feasible.k}")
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
        description="Busqueda metaheuristica (Simulated Annealing) de especificaciones NB2 "
        "compatible con TEST_Mario.py."
    )
    parser.add_argument("--data", default=wm.DATA_URL, help="URL o ruta del archivo de datos")
    parser.add_argument("--out-dir", default="mh_search_output", help="Directorio de salidas")
    parser.add_argument("--mode", choices=["sa", "exhaustive"], default="sa",
                        help="Modo de busqueda: 'sa' (Simulated Annealing, por defecto) o 'exhaustive' (grid search completo)")
    parser.add_argument("--iterations", type=int, default=40, help="Iteraciones de SA por reinicio (solo modo sa)")
    parser.add_argument("--restarts", type=int, default=2, help="Numero de reinicios (solo modo sa)")
    parser.add_argument("--t0", type=float, default=20.0, help="Temperatura inicial")
    parser.add_argument("--cooling", type=float, default=0.95, help="Factor de enfriamiento geometrico")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="Umbral de significancia")
    parser.add_argument("--stat-kind", choices=["z", "t"], default="z",
                        help="'z': normal estandar (TEST_Mario.py); 't': t de Student df=n-k")
    parser.add_argument("--exempt", nargs="*", default=[],
                        help="Parametros exentos de la exigencia de significancia")
    parser.add_argument("--seed", type=int, default=20261211, help="Semilla de la busqueda")
    parser.add_argument("--no-cache", action="store_true", help="Desactivar el cache de especificaciones")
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
        cache_file=args.out_dir + "/mh_search_cache.pkl" if not args.no_cache else None,
        no_cache=args.no_cache,
        data_source=args.data,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
