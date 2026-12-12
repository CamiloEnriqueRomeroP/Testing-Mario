"""
washington_quick.py
===================

Quick specification testing for the Washington Ex16-3 data.

Estimates NB2 models with ln(LENGTH) offset for the variables set in the
CONFIGURATION block:
  FLAT     : fully specified NB (constant CMFs)
  HIER     : hierarchical NB (Chen and Persaud, 2014), eta = beta0 exp(gamma'z)
  RE       : HIER + independent route random effects in the baseline (u_j)
             and in the elasticity (v_j)
  RE_ELAST : HIER + route random effect in the elasticity only (v_j)
Random effects: simulated ML with scrambled Halton draws.

Records: automatic drop of segments with -99 / invalid codes in the raw
fields of the variables in the model (rule R1), plus manual drops.

Screen output: coefficient tables (route-clustered p-values for the fixed
models) and a likelihood profile of sigma_u in RE.
Figures (time-stamped, never overwritten; specification under each):
  <G>_CMF-<time>.png          CMF vs AADT, all models of group G together
  <G>_CURE-<time>.png         CURE vs ln(AADT), all models of group G
  <G>_DIFF_<MODEL>-<time>.png CMF of a model against FLAT, % difference

Significance: *** p<0.01, ** p<0.05, * p<0.10.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm, qmc

import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln, logsumexp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

jax.config.update("jax_enable_x64", True)
logging.getLogger("jax._src.xla_bridge").setLevel(logging.WARNING)
log = logging.getLogger("washington_quick")


# ═══════════════════════════════════════════════════════════════════════════
# CONFIGURATION  (edit here)
# ═══════════════════════════════════════════════════════════════════════════

DATA_URL = "http://cee.eng.usf.edu/faculty/flm/StatEcon-Files/Ex16-3.txt"

UPPER_VARS = ("GBRPM",)

LOWER_VARS = ("SLOPE",  "TRUCK",  "INTPM", "LOWPRE")  # elasticity (tier B)

# Mundlak (1978): add the route mean of each variable (VAR_ROUTE) to tier B
MUNDLAK = False
MUNDLAK_VARS = ("TRUCK",)

# Segment length: False = ln(LENGTH) offset (coefficient fixed at 1);
# True = ln(LENGTH) enters tier A with an estimated coefficient
ESTIMATE_LENGTH = False

# Automatic drop (rule R1): a segment is dropped only if a raw field behind
# a variable IN THE MODEL has a missing (-99) or invalid code. E.g. PEAKHR
# in the model -> ID 221 dropped; SLPMED in the model -> ID 217 dropped.
AUTO_DROP_INVALID = False

# Manual drops: uncomment a line to drop that segment
DROP_IDS = [
     221,   # GBRPM = 20 (18 grade breaks in 0.9 mi): outlier on a record
    #        # with -99 codes (rule R2); not caught by the automatic rule
     217,   # SLOPE = -1 (caught automatically when SLPMED is used)
]

# Models: (name, form "flat"/"hier", random "none"/"both"/"elasticity")
MODELS = (("FLAT", "flat", "none"),
          ("HIER", "hier", "none"),
          ("RE", "hier", "both"),
          ("RE_ELAST", "hier", "elasticity"),
          ("RE_BASE", "hier", "baseline"),)

# Figure groups: one CMF figure and one CURE figure per group; one DIFF
# figure (vs FLAT) per model, without repeating a model already shown.
GROUPS = {"G1": ("FLAT", "HIER", "RE"),
          "G2": ("FLAT", "HIER", "RE_ELAST"),
          "G3": ("FLAT", "HIER", "RE_BASE")}

N_DRAWS = 1000                   # scrambled Halton draws per route
SEED = 28
SIGMA_U_PROFILE = (0.0, 0.05, 0.10, 0.20, 0.40)   # fixed sigma_u values
OUT_DIR = "quick_results"

CONTINUOUS_QUANTILES = (0.10, 0.90)   # CMF change for continuous variables
SUPPORT_QUANTILES = (0.25, 0.75)      # low/high groups for the AADT support

RAW_COLUMNS = (
    "ID", "FREQ", "ROUTE", "LENGTH", "INCLANES", "DECLANES", "WIDTH",
    "MIMEDSH", "MXMEDSH", "SPEED", "URB", "FC", "AADT", "SINGLE", "DOUBLE",
    "TRAIN", "PEAKHR", "GRADEBR", "MIGRADE", "MXGRADE", "MXGRDIFF", "TANGENT",
    "CURVES", "MINRAD", "ACCESS", "MEDWIDTH", "FRICTION", "ADTLANE", "SLOPE",
    "INTECHAG", "AVEPRE", "AVESNOW")

# Raw fields behind each derived variable (used by the automatic drop);
# a raw column used directly is checked itself.
SOURCE_FIELDS = {
    "GBRPM": ("GRADEBR", "LENGTH"), "INTPM": ("INTECHAG", "LENGTH"),
    "CPM": ("CURVES", "LENGTH"), "TRUCK": ("SINGLE", "DOUBLE", "TRAIN"),
    "TRUCKVOL": ("SINGLE", "DOUBLE", "TRAIN", "AADT"),
    "SLPMED": ("SLOPE",), "SLPFLAT": ("SLOPE",), "FLAT": ("SLOPE",),
    "SLIGHT": ("SLOPE",), "MEDIUM": ("SLOPE",),
    "LOWPRE": ("AVEPRE",), "MEDPRE": ("AVEPRE",), "HIPRE": ("AVEPRE",),
    "NORSNOW": ("AVESNOW",), "HISNOW": ("AVESNOW",),
    "LOWFRI": ("FRICTION",), "MEDFRI": ("FRICTION",), "HIFRI": ("FRICTION",),
    "LOWCVMIL": ("CURVES", "LENGTH"), "MEDCVMIL": ("CURVES", "LENGTH"),
    "HICVMIL": ("CURVES", "LENGTH"),
    "MED030": ("MEDWIDTH",), "MED3040": ("MEDWIDTH",),
    "MED4050": ("MEDWIDTH",), "MED5060": ("MEDWIDTH",), "MED60": ("MEDWIDTH",),
    "SPEED1": ("SPEED",), "SPEED2": ("SPEED",), "SPEED3": ("SPEED",),
    "SPEED4": ("SPEED",), "LOCAL": ("FC",), "INTSTATE": ("FC",),
    "NOACCESS": ("ACCESS",), "PARTIAL": ("ACCESS",), "FULL": ("ACCESS",),
    "LANEWID": ("WIDTH", "INCLANES", "DECLANES"),
    "LANEADT": ("AADT", "INCLANES", "DECLANES"),
    "LNLANADT": ("AADT", "INCLANES", "DECLANES"),
    "DENSITY": ("AADT", "INCLANES", "DECLANES", "LENGTH"),
}
CORE_FIELDS = ("FREQ", "AADT", "LENGTH", "ROUTE")
MISSING_CODE = -99
VALID_CODES = {"URB": {0, 1}, "ACCESS": {0, 1, 2}, "SLOPE": {0, 1, 2, 3},
               "MEDWIDTH": {1, 2, 3, 4, 5}, "FC": {1, 2, 5}}

ROUTE_SUFFIX = "_ROUTE"
COLOURS = {"FLAT": "#6b7280", "HIER": "#111827", "RE": "#2a78d6",
           "RE_ELAST": "#0f766e"}
STYLES = {"FLAT": "--", "HIER": "-", "RE": "-.", "RE_ELAST": (0, (6, 2))}
SUPPORT_COLOUR = "#f59e0b"


# ═══════════════════════════════════════════════════════════════════════════
# DATA
# ═══════════════════════════════════════════════════════════════════════════

def load_raw(source: str = DATA_URL) -> pd.DataFrame:
    """Read the whitespace-separated book file and name its 32 columns."""
    raw = pd.read_csv(source, sep=r"\s+", header=None, engine="python")
    if not pd.to_numeric(raw.iloc[0], errors="coerce").notna().all():
        raw = raw.iloc[1:].reset_index(drop=True)          # text header row
    raw = raw.iloc[:, :len(RAW_COLUMNS)].apply(pd.to_numeric)
    raw.columns = RAW_COLUMNS
    if len(raw) != 275:
        log.warning("Expected 275 segments, read %d", len(raw))
    return raw


def build_variables(raw: pd.DataFrame) -> pd.DataFrame:
    """All variables of the book NLOGIT script, errors corrected or flagged.

    Indicator variables are 0/1 for every segment (the NLOGIT 'if' without
    'else' leaves the other segments unassigned). Missing codes (-99) are
    kept in the raw fields; the exclusion rules deal with them.
    """
    d = raw.copy()
    lanes = d["INCLANES"] + d["DECLANES"]
    d["NLANES"] = lanes
    ind = lambda cond: cond.astype(int)

    # Traffic
    d["LANEADT"] = d["AADT"] / lanes
    d["LNLANADT"] = np.log(d["LANEADT"])
    d["LNAADT"] = np.log(d["AADT"])
    d["DENSITY"] = d["LANEADT"] / d["LENGTH"]
    d["TRUCK"] = d["SINGLE"] + d["DOUBLE"] + d["TRAIN"]          # % trucks
    d["TRUCKVOL"] = d["TRUCK"] / 100.0 * d["AADT"]    # trucks/day (book: notruck)
    d["EXPOSE"] = d["AADT"] * d["LENGTH"] * 365 / 1e8   # 100 million VMT
    # Friction (book thresholds: <=30, (30, 50), >=50)
    d["LOWFRI"] = ind(d["FRICTION"] <= 30)
    d["MEDFRI"] = ind((d["FRICTION"] > 30) & (d["FRICTION"] < 50))
    d["HIFRI"] = ind(d["FRICTION"] >= 50)
    # Horizontal alignment
    d["CPM"] = d["CURVES"] / d["LENGTH"]
    d["LOWCVMIL"] = ind(d["CPM"] <= 0.5)
    d["MEDCVMIL"] = ind((d["CPM"] > 0.5) & (d["CPM"] <= 2.5))
    d["HICVMIL"] = ind(d["CPM"] > 2.5)
    # Median width categories
    for code, name in zip((1, 2, 3, 4, 5),
                          ("MED030", "MED3040", "MED4050", "MED5060", "MED60")):
        d[name] = ind(d["MEDWIDTH"] == code)
    # Speed limit (book definitions overlap: SPEED1 within SPEED2, SPEED3
    # within SPEED4; never enter them together)
    d["SPEED1"] = ind(d["SPEED"] <= 50)
    d["SPEED2"] = ind(d["SPEED"] <= 55)
    d["SPEED3"] = ind(d["SPEED"] > 55)
    d["SPEED4"] = ind(d["SPEED"] >= 55)
    # Functional class and access control
    d["LOCAL"] = ind(d["FC"] == 1)
    d["INTSTATE"] = ind(d["FC"] == 5)
    d["NOACCESS"] = ind(d["ACCESS"] == 0)
    d["PARTIAL"] = ind(d["ACCESS"] == 1)
    d["FULL"] = ind(d["ACCESS"] == 2)
    # Slope classes
    d["FLAT"] = ind(d["SLOPE"] == 0)
    d["SLIGHT"] = ind(d["SLOPE"] == 1)
    d["MEDIUM"] = ind(d["SLOPE"] == 2)
    d["SLPFLAT"] = ind(d["SLOPE"].isin([0, 1]))
    d["SLPMED"] = ind(d["SLOPE"] == 2)
    # Climate
    d["LOWPRE"] = ind(d["AVEPRE"] <= 1.5)
    d["MEDPRE"] = ind((d["AVEPRE"] > 1.5) & (d["AVEPRE"] <= 2.5))
    d["HIPRE"] = ind(d["AVEPRE"] > 2.5)
    d["NORSNOW"] = ind(d["AVESNOW"] <= 1)
    d["HISNOW"] = ind(d["AVESNOW"] > 1)
    # Lane width: the book computes lanes/width (lanes per ft), so its
    # 12-ft thresholds classify every segment the same way. Both versions
    # are kept: LANEWID_BOOK (as published) and LANEWID (ft per lane).
    d["LANEWID_BOOK"] = lanes / d["WIDTH"]
    d["NLANWID_BOOK"] = ind(d["LANEWID_BOOK"] < 12)
    d["WLANWID_BOOK"] = ind(d["LANEWID_BOOK"] > 12)
    d["LANEWID"] = d["WIDTH"] / lanes
    # Per-mile densities
    d["INTPM"] = d["INTECHAG"] / d["LENGTH"]
    d["GBRPM"] = d["GRADEBR"] / d["LENGTH"]
    return d


def invalid_records(d: pd.DataFrame, variables) -> pd.DataFrame:
    """Rule R1: records with a missing (-99) or invalid code in a raw field
    behind any of `variables` (plus the core fields)."""
    fields = list(CORE_FIELDS)
    for v in variables:
        for f in SOURCE_FIELDS.get(v, (v,)):
            if f in RAW_COLUMNS and f not in fields:
                fields.append(f)
    rows = []
    for f in fields:
        bad = d[f] == MISSING_CODE
        if f in VALID_CODES:
            bad |= ~d[f].isin(VALID_CODES[f])
        for i, val in zip(d.loc[bad, "ID"], d.loc[bad, f]):
            rows.append(dict(ID=int(i), field=f, value=val))
    return pd.DataFrame(rows, columns=["ID", "field", "value"])


def prepare_data(source: str = DATA_URL):
    """Read, build variables, apply the automatic and manual drops, add the
    Mundlak terms. Returns the data, tiers and a table of dropped records."""
    d = build_variables(load_raw(source))
    dropped = []
    if AUTO_DROP_INVALID:
        inv = invalid_records(d, UPPER_VARS + LOWER_VARS)
        for r in inv.itertuples():
            dropped.append(dict(ID=r.ID, rule="auto (R1)",
                                reason=f"{r.field} = {r.value:g}"))
    for i in DROP_IDS:
        dropped.append(dict(ID=int(i), rule="manual", reason="DROP_IDS"))
    dropped = (pd.DataFrame(dropped, columns=["ID", "rule", "reason"])
               .drop_duplicates("ID"))
    d = d.loc[~d["ID"].isin(dropped["ID"])].reset_index(drop=True)
    lower = tuple(LOWER_VARS)
    if MUNDLAK:
        for v in MUNDLAK_VARS:
            d[v + ROUTE_SUFFIX] = d.groupby("ROUTE")[v].transform("mean")
        lower += tuple(v + ROUTE_SUFFIX for v in MUNDLAK_VARS)
    upper = tuple(UPPER_VARS)
    if ESTIMATE_LENGTH:
        d["LNLENGTH"] = np.log(d["LENGTH"])
        upper += ("LNLENGTH",)
    return d, upper, lower, dropped


def spec_text(n: int, dropped: pd.DataFrame) -> str:
    drops = (", ".join(f"{r.ID} ({r.rule})" for r in dropped.itertuples())
             if len(dropped) else "none")
    mund = f"on ({', '.join(MUNDLAK_VARS)})" if MUNDLAK else "off"
    return (f"Tier A: {', '.join(UPPER_VARS)}  |  Tier B: "
            f"{', '.join(LOWER_VARS)}  |  Mundlak: {mund}  |  "
            f"ln(LENGTH): {'estimated' if ESTIMATE_LENGTH else 'offset'}  |  "
            f"Dropped IDs: {drops}  |  n = {n}  |  Halton draws: {N_DRAWS}, "
            f"seed {SEED}")


# ═══════════════════════════════════════════════════════════════════════════
# MODELS
# ═══════════════════════════════════════════════════════════════════════════

class CountModel:
    """NB2 with ln(LENGTH) offset.
    flat: ln mu = a0 + d'w + beta ln A
    hier: ln mu = a0 + d'x + beta0 exp(g'z) ln A
    random 'both'      : + u_j and eta * exp(v_j), u_j, v_j independent
           'elasticity': eta * exp(v_j) only (no sigma_u parameter)."""

    def __init__(self, name, form, random, upper, lower, W, ln_aadt, offset,
                 route, n_routes):
        self.name, self.form, self.random = name, form, random
        self.upper, self.lower = upper, lower
        self.nU, self.nL = len(upper), len(lower)
        self.W, self.ln_aadt, self.offset = W, ln_aadt, offset
        self.route, self.n_routes = route, n_routes
        if form == "flat":
            names = (["alpha0"] + [f"delta[{v}]" for v in upper + lower]
                     + ["log_beta", "log_alpha"])
        else:
            names = (["alpha0"] + [f"delta[{v}]" for v in upper]
                     + ["log_beta0"] + [f"gamma[{v}]" for v in lower]
                     + ["log_alpha"])
        self.has_u = random in ("both", "baseline")
        self.has_v = random in ("both", "elasticity")
        names += ["log_sigma_u"] * self.has_u + ["log_sigma_v"] * self.has_v
        self.names, self.k = names, len(names)

    @property
    def is_random(self):
        return self.random != "none"

    def parts(self, th, W):
        """Baseline level and elasticity (route effects at zero)."""
        nU, nL = self.nU, self.nL
        if self.form == "flat":
            level = th[0] + W @ th[1:1 + nU + nL]
            eta = jnp.exp(th[1 + nU + nL]) * jnp.ones(W.shape[0])
            return level, eta
        i = 1 + nU
        level = th[0] + W[:, :nU] @ th[1:i]
        eta = jnp.exp(th[i] + W[:, nU:] @ th[i + 1:i + 1 + nL])
        return level, eta

    def log_alpha(self, th):
        return th[self.names.index("log_alpha")]

    def sigmas(self, th):
        """(sigma_u, sigma_v); 0 for a part the model does not have."""
        s_u = jnp.exp(th[self.names.index("log_sigma_u")]) if self.has_u else 0.0
        s_v = jnp.exp(th[self.names.index("log_sigma_v")]) if self.has_v else 0.0
        return s_u, s_v

    def logmu(self, th, W=None):
        level, eta = self.parts(th, self.W if W is None else W)
        return self.offset + level + eta * self.ln_aadt

    def logmu_draws(self, th, draws, W=None):
        e_u, e_v = draws
        level, eta = self.parts(th, self.W if W is None else W)
        s_u, s_v = self.sigmas(th)
        return ((self.offset + level)[:, None] + s_u * e_u[self.route]
                + (eta * self.ln_aadt)[:, None]
                * jnp.exp(s_v * e_v[self.route]))


def nb2_loglik(y, logmu, log_alpha):
    """Per-observation NB2 log-likelihood, Var = mu + alpha mu^2."""
    r = jnp.exp(-log_alpha)
    log_r_mu = jnp.logaddexp(jnp.log(r), logmu)
    return (gammaln(y + r) - gammaln(r) - gammaln(y + 1.0)
            + r * (jnp.log(r) - log_r_mu) + y * (logmu - log_r_mu))


def halton_normals(n_routes: int, n_draws: int, seed: int):
    """Scrambled Halton draws (2 dimensions) mapped to standard normals."""
    h = qmc.Halton(d=2, scramble=True, seed=seed).random(n_routes * n_draws)
    z = norm.ppf(np.clip(h, 1e-10, 1 - 1e-10)).reshape(n_routes, n_draws, 2)
    return jnp.asarray(z[..., 0]), jnp.asarray(z[..., 1])


def make_loglik(m: CountModel, y, draws=None):
    """Total log-likelihood (route integral over the draws if random)."""
    if not m.is_random:
        return jax.jit(lambda th: jnp.sum(
            nb2_loglik(y, m.logmu(th), m.log_alpha(th))))

    def ll(th):
        lli = nb2_loglik(y[:, None], m.logmu_draws(th, draws), m.log_alpha(th))
        per_route = jax.ops.segment_sum(lli, m.route, m.n_routes)
        return jnp.sum(logsumexp(per_route, axis=1)
                       - jnp.log(per_route.shape[1]))
    return jax.jit(ll)


def maximise(loglik, theta0):
    """Trust-region Newton with exact JAX gradient and Hessian.
    Converged when a further Newton step changes lnL by < 1e-6."""
    f = jax.jit(lambda t: -loglik(t))
    g, h = jax.jit(jax.grad(f)), jax.jit(jax.hessian(f))
    th = np.asarray(theta0, float)
    for _ in range(3):
        res = minimize(lambda t: float(f(t)), th,
                       jac=lambda t: np.asarray(g(t)),
                       hess=lambda t: np.asarray(h(t)),
                       method="trust-exact",
                       options={"gtol": 1e-7, "maxiter": 1000})
        th, H = res.x, np.asarray(h(res.x))
        gr = np.asarray(g(th))
        if abs(float(gr @ np.linalg.pinv(H) @ gr)) < 1e-6:
            return th, -float(res.fun), H, True
    return th, -float(res.fun), H, False


class Fit:
    def __init__(self, m, theta, H, lnL, converged, y):
        self.m, self.theta, self.lnL, self.converged = m, theta, lnL, converged
        self.n = len(y)
        self.cov = np.linalg.pinv(H)
        self.cov_cluster = None
        if not m.is_random:
            # Route-clustered sandwich H^-1 (sum_g s_g s_g') H^-1 x G/(G-1)
            score = jax.jacfwd(lambda t: nb2_loglik(
                y, m.logmu(t), m.log_alpha(t)))(jnp.asarray(theta))
            S = np.asarray(jax.ops.segment_sum(score, m.route, m.n_routes))
            G = m.n_routes
            self.cov_cluster = self.cov @ (S.T @ S) @ self.cov * G / (G - 1)

    @property
    def aic(self):
        return -2 * self.lnL + 2 * self.m.k

    @property
    def bic(self):
        return -2 * self.lnL + self.m.k * np.log(self.n)


def start_values(m: CountModel, y, prev: Fit | None = None):
    th = np.zeros(m.k)
    L = np.exp(np.asarray(m.offset))
    th[0] = np.log(np.sum(y) / L.sum()) - 0.6 * float(np.mean(m.ln_aadt))
    th[m.names.index("log_beta" if m.form == "flat" else "log_beta0")] = \
        np.log(0.6)
    th[m.names.index("log_alpha")] = np.log(0.4)
    if prev is not None:
        for j, nme in enumerate(prev.m.names):
            if nme in m.names:
                th[m.names.index(nme)] = prev.theta[j]
    return th


def fit(m: CountModel, y, prev=None, draws=None) -> Fit:
    """Fixed models: one start. Random models: multistart over the SDs,
    keeping the highest simulated lnL (a variance may sit at zero)."""
    loglik = make_loglik(m, y, draws)
    if not m.is_random:
        th, lnL, H, ok = maximise(loglik, start_values(m, y, prev))
        return Fit(m, th, H, lnL, ok, y)
    best = None
    if m.has_u and m.has_v:
        starts = (
            (0.1, 0.1),
            (0.3, 0.02),
            (0.02, 0.3),
            (0.005, 0.1),
            (0.3, 0.005),
        )

    elif m.has_u:
        starts = (
            (0.1, None),
            (0.3, None),
            (0.02, None),
        )

    elif m.has_v:
        starts = (
            (None, 0.1),
            (None, 0.3),
            (None, 0.02),
        )

    for su, sv in starts:
        th0 = start_values(m, y, prev)

        if m.has_u:
            th0[m.names.index("log_sigma_u")] = np.log(su)

        if m.has_v:
            th0[m.names.index("log_sigma_v")] = np.log(sv)
        th, lnL, H, ok = maximise(loglik, th0)
        if best is None or lnL > best.lnL + 1e-6:
            best = Fit(m, th, H, lnL, ok, y)
    return best


def stars(p):
    if p is None or not np.isfinite(p):
        return ""
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def coef_table(f: Fit) -> pd.DataFrame:
    """Estimates on the reporting scale with ML and clustered inference."""
    se = np.sqrt(np.clip(np.diag(f.cov), 0, None))
    sec = (np.sqrt(np.clip(np.diag(f.cov_cluster), 0, None))
           if f.cov_cluster is not None else None)
    rows = []
    for j, nme in enumerate(f.m.names):
        t = f.theta[j]
        if nme.startswith("log_sigma") and t < np.log(1e-4):
            rows.append(dict(parameter=nme[4:], estimate=0.0, se=np.nan,
                             z=np.nan, p_value=np.nan, sig="(boundary)"))
            continue
        scale = np.exp(t) if nme.startswith("log_") else 1.0
        est = np.exp(t) if nme.startswith("log_") else t
        s = scale * se[j]
        z = est / s if s > 0 else np.nan
        p = 2 * norm.sf(abs(z))
        row = dict(parameter=nme.replace("log_", ""), estimate=est, se=s,
                   z=z, p_value=p, sig=stars(p))
        if sec is not None:
            sc = scale * sec[j]
            zc = est / sc if sc > 0 else np.nan
            pc = 2 * norm.sf(abs(zc))
            row.update(se_cluster=sc, z_cluster=zc, p_cluster=pc,
                       sig_cluster=stars(pc))
        rows.append(row)
    return pd.DataFrame(rows)


def sigma_u_profile(f: Fit, y, draws, values) -> pd.DataFrame:
    """Likelihood profile of sigma_u: fix it, re-estimate the rest."""
    m = f.m
    iu = m.names.index("log_sigma_u")
    free = np.array([i for i in range(m.k) if i != iu])
    loglik = make_loglik(m, y, draws)
    rows = []
    for s in values:
        lsu = np.log(s) if s > 0 else -30.0
        ll = jax.jit(lambda tf, lsu=lsu: loglik(
            jnp.zeros(m.k).at[free].set(tf).at[iu].set(lsu)))
        th0 = f.theta[free].copy()
        iv = list(free).index(m.names.index("log_sigma_v"))
        th0[iv] = max(th0[iv], np.log(0.02))     # keep sigma_v off zero
        th, lnL, _, ok = maximise(ll, th0)
        sv = np.exp(th[iv])
        rows.append(dict(sigma_u_fixed=s, lnL=lnL, sigma_v=sv,
                         LR_vs_max=2 * (f.lnL - lnL), converged=ok))
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════
# CMFs
# ═══════════════════════════════════════════════════════════════════════════

def cmf_change(df, var):
    vals = df[var]
    if set(vals.unique()) <= {0, 1}:
        return 0.0, 1.0, "0 -> 1"
    lo, hi = vals.quantile(CONTINUOUS_QUANTILES)
    return float(lo), float(hi), f"p10 {lo:.3g} -> p90 {hi:.3g}"


def aadt_support(df, var):
    """AADT range where both levels are observed."""
    vals = df[var]
    if set(vals.unique()) <= {0, 1}:
        groups = (vals == 0, vals == 1)
    else:
        qa, qb = vals.quantile(SUPPORT_QUANTILES)
        groups = (vals <= qa, vals >= qb)
    p5 = [df.loc[g, "AADT"].quantile(0.05) for g in groups]
    p95 = [df.loc[g, "AADT"].quantile(0.95) for g in groups]
    return float(max(p5)), float(min(p95))


def cmf_curve(f: Fit, df, var, aadt):
    """CMF of the reported change at each AADT; other covariates at their
    sample means (route means included); route effects at zero."""
    m, th = f.m, jnp.asarray(f.theta)
    cols = list(m.upper + m.lower)
    lo, hi, _ = cmf_change(df, var)
    w = np.asarray(m.W).mean(axis=0)
    w0, w1 = w.copy(), w.copy()
    w0[cols.index(var)], w1[cols.index(var)] = lo, hi
    l0, e0 = m.parts(th, jnp.asarray(w0)[None, :])
    l1, e1 = m.parts(th, jnp.asarray(w1)[None, :])
    lnA = np.log(np.atleast_1d(np.asarray(aadt, float)))
    return np.exp(float(l1[0] - l0[0]) + float(e1[0] - e0[0]) * lnA)


def cmf_variables(m: CountModel):
    return [v for v in m.upper + m.lower
            if not v.endswith(ROUTE_SUFFIX) and v != "LNLENGTH"]


def predict(f: Fit, draws=None):
    th = jnp.asarray(f.theta)
    if f.m.is_random:
        return np.asarray(jnp.exp(f.m.logmu_draws(th, draws)).mean(axis=1))
    return np.exp(np.asarray(f.m.logmu(th)))


# ═══════════════════════════════════════════════════════════════════════════
# FIGURES
# ═══════════════════════════════════════════════════════════════════════════

THOUSANDS = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}")


def _finish(fig, path: Path, spec: str):
    fig.text(0.01, 0.005, spec, fontsize=7.5, color="#374151", ha="left",
             va="bottom", wrap=True)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"  saved {path}")


def _percentiles(df):
    a = df["AADT"]
    return {"p5": a.quantile(0.05), "p50": a.median(), "p95": a.quantile(0.95)}


def _pct_lines(ax, pts, transform=lambda x: x):
    for name, x in pts.items():
        ax.axvline(transform(x), color="#9ca3af", ls=":", lw=1)
        ax.text(transform(x), 0.98, f" {name} ",
                transform=ax.get_xaxis_transform(),
                ha="right" if name == "p95" else "left", va="top",
                fontsize=8, color="#6b7280")


def fig_cure(fits: list, preds: dict, df, y, path, spec):
    """CURE plot against ln(AADT) for several models, +/-2 sigma* limits
    (Hauer and Bamfo, 1997). The share of points outside the limits is
    written in each model's colour."""
    x = np.log(df["AADT"].to_numpy())
    order = np.argsort(x, kind="mergesort")
    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    for i, f in enumerate(fits):
        name, col = f.m.name, COLOURS.get(f.m.name, "#111827")
        e = (np.asarray(y) - preds[name])[order]
        cum, s2 = np.cumsum(e), np.cumsum(e ** 2)
        band = 2 * np.sqrt(s2 * (1 - s2 / s2[-1]))
        ax.step(x[order], cum, where="post", color=col,
                ls=STYLES.get(name, "-"), lw=1.8, label=name)
        ax.plot(x[order], band, color=col, ls=":", lw=0.9)
        ax.plot(x[order], -band, color=col, ls=":", lw=0.9)
        ax.text(0.01, 0.05 + 0.06 * i, f"{name}: {np.mean(np.abs(cum) > band):.0%}"
                " of points outside the limits", transform=ax.transAxes,
                color=col, fontsize=8.5, fontweight="bold")
    ax.axhline(0, color="black", lw=0.8)
    _pct_lines(ax, _percentiles(df), np.log)
    ax.set_title("CURE vs ln(AADT)  (dotted: +/- 2 sigma* limits)",
                 loc="left", fontsize=10.5)
    ax.set_xlabel("ln(AADT)")
    ax.set_ylabel("Cumulative residuals (observed - predicted)")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _finish(fig, path, spec)


def _cmf_axes(n_panels, extra_height=0.0):
    nrow = int(np.ceil(n_panels / 2))
    fig, axes = plt.subplots(nrow, 2, figsize=(12, (4.2 + extra_height) * nrow),
                             squeeze=False)
    axes = list(axes.flat)
    for ax in axes[n_panels:]:
        ax.axis("off")
    return fig, axes


def _format_aadt_axis(ax):
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(THOUSANDS)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks([1e4, 2e4, 5e4, 1e5])
    ax.set_xlabel("AADT (veh/day, log scale)")
    ax.grid(alpha=0.25)


def _label(ax, x, v, text, col, dy=9):
    ax.annotate(text, (x, v), textcoords="offset points", xytext=(0, dy),
                ha="center", fontsize=7.5, color=col, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none",
                          alpha=0.85))


# Label offsets (points) for successive AADT-varying curves in a panel
LABEL_OFFSETS = ((0, 9), (0, -14), (0, 21), (0, -26))


def fig_cmf(fits: list, df, path, spec):
    """CMF vs AADT for every model variable, all models in each panel.
    Tier-B curves are solid inside the AADT support (orange points) and
    dotted outside; values at p5, p50, p95 in each model's colour. A
    constant CMF is written once in the panel corner."""
    pts = _percentiles(df)
    grid = np.exp(np.linspace(np.log(pts["p5"]), np.log(pts["p95"]), 200))
    variables = cmf_variables(fits[0].m)
    anchor = next((f for f in fits if f.m.form == "hier"), fits[0])
    fig, axes = _cmf_axes(len(variables) + 1)
    for ax, var in zip(axes, variables):
        _, _, label = cmf_change(df, var)
        s0, s1 = aadt_support(df, var)
        inside = (grid >= s0) & (grid <= s1)
        allc, corner, n_vary = [], [], 0
        for f in fits:
            name, col = f.m.name, COLOURS.get(f.m.name, "#111827")
            ls = STYLES.get(name, "-")
            c = cmf_curve(f, df, var, grid)
            allc.append(c)
            if var in f.m.lower:
                ax.plot(grid, c, color=col, lw=1.0, ls=":", alpha=0.8)
                ax.plot(np.where(inside, grid, np.nan), c, color=col,
                        lw=2.3, ls=ls, label=name)
            else:
                ax.plot(grid, c, color=col, lw=2.3, ls=ls, label=name)
            if np.ptp(c) < 1e-9:
                corner.append((name, c[0], col))
                continue
            dx, dy = LABEL_OFFSETS[n_vary % len(LABEL_OFFSETS)]
            n_vary += 1
            for x in pts.values():
                v = cmf_curve(f, df, var, x)[0]
                _label(ax, x, v, f"{v:.3f}", col, dy=dy)
        for i, (name, v, col) in enumerate(corner):
            ax.text(0.02, 0.90 - 0.075 * i, f"{name}: {v:.3f}",
                    transform=ax.transAxes, fontsize=8, color=col,
                    fontweight="bold", va="top")
        if var in anchor.m.lower:
            for s in (s0, s1):
                if grid[0] <= s <= grid[-1]:
                    ax.plot(s, cmf_curve(anchor, df, var, s)[0], "o",
                            color=SUPPORT_COLOUR, ms=8, mec="white", zorder=5)
        allc = np.concatenate(allc)
        lo, hi = allc.min(), allc.max()
        pad = max(0.08 * (hi + lo) / 2, (hi - lo) * 0.7)
        ax.set_ylim(lo - pad, hi + pad)
        _format_aadt_axis(ax)
        _pct_lines(ax, pts)
        tier = "tier A" if var in fits[0].m.upper else "tier B"
        ax.set_title(f"{var} ({label}; {tier})", loc="left", fontsize=10.5)
        ax.set_ylabel("CMF")
    leg = axes[len(variables)]
    leg.axis("off")
    h, lab = axes[0].get_legend_handles_labels()
    h.append(matplotlib.lines.Line2D([], [], marker="o", ls="",
                                     color=SUPPORT_COLOUR, ms=8))
    lab.append("Limits of the AADT range with both levels observed")
    leg.legend(h, lab, loc="upper left", frameon=False, fontsize=9)
    leg.text(0.0, 0.40, "Dotted: outside the AADT range with data.\n"
             "Random-effects curves: typical route (u = v = 0).\n"
             "Values at the AADT 5th, 50th and 95th percentiles.",
             fontsize=8.5, color="#374151", transform=leg.transAxes,
             va="top")
    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=2.0)
    _finish(fig, path, spec)


def fig_diff(f: Fit, ref: Fit, df, path, spec):
    """CMF of a model against the fully specified CMF; % difference
    written at p5, p50 and p95."""
    pts = _percentiles(df)
    grid = np.exp(np.linspace(np.log(pts["p5"]), np.log(pts["p95"]), 200))
    variables = cmf_variables(f.m)
    col, rcol = COLOURS.get(f.m.name, "#111827"), COLOURS["FLAT"]
    fig, axes = _cmf_axes(len(variables) + 1)
    for ax, var in zip(axes, variables):
        _, _, label = cmf_change(df, var)
        c, r = cmf_curve(f, df, var, grid), cmf_curve(ref, df, var, grid)
        ax.plot(grid, r, color=rcol, lw=1.9, ls=STYLES.get(ref.m.name, "--"),
                label=ref.m.name)
        ax.plot(grid, c, color=col, lw=2.4, ls=STYLES.get(f.m.name, "-"),
                label=f.m.name)
        ax.fill_between(grid, r, c, color=col, alpha=0.08)
        for x in pts.values():
            v, vr = cmf_curve(f, df, var, x)[0], cmf_curve(ref, df, var, x)[0]
            _label(ax, x, v, f"{100 * (v / vr - 1):+.1f}%", col,
                   dy=9 if v >= vr else -14)
        both = np.concatenate([c, r])
        lo, hi = both.min(), both.max()
        pad = max(0.06 * (hi + lo) / 2, (hi - lo) * 0.6)
        ax.set_ylim(lo - pad, hi + pad)
        _format_aadt_axis(ax)
        _pct_lines(ax, pts)
        tier = "tier A" if var in f.m.upper else "tier B"
        ax.set_title(f"{var} ({label}; {tier})", loc="left", fontsize=10.5)
        ax.set_ylabel("CMF")
    leg = axes[len(variables)]
    leg.axis("off")
    h, lab = axes[0].get_legend_handles_labels()
    leg.legend(h, [f"{l} CMF" for l in lab], loc="upper left",
               frameon=False, fontsize=9)
    leg.text(0.0, 0.55, f"Labels: % difference of the {f.m.name} CMF from "
             f"the {ref.m.name} CMF\nat the AADT 5th, 50th and 95th "
             "percentiles.", fontsize=8.5, color="#374151",
             transform=leg.transAxes, va="top")
    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=2.0)
    _finish(fig, path, spec)


# ═══════════════════════════════════════════════════════════════════════════
# RUN
# ═══════════════════════════════════════════════════════════════════════════

def main(source: str = DATA_URL):
    out = Path(OUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    df, upper, lower, dropped = prepare_data(source)
    spec = spec_text(len(df), dropped)
    print("=" * 100 + f"\nSPECIFICATION  {spec}\n" + "=" * 100)
    if len(dropped):
        print("Dropped records:\n" + dropped.to_string(index=False))

    cols = list(upper + lower)
    codes, _ = pd.factorize(df["ROUTE"])
    y = jnp.asarray(df["FREQ"].to_numpy(float))
    common = dict(upper=upper, lower=lower,
                  W=jnp.asarray(df[cols].to_numpy(float)),
                  ln_aadt=jnp.asarray(np.log(df["AADT"].to_numpy(float))),
                  offset=jnp.asarray(np.log(df["LENGTH"].to_numpy(float))
                                     * (not ESTIMATE_LENGTH)),
                  route=jnp.asarray(codes), n_routes=int(codes.max() + 1))
    draws = halton_normals(common["n_routes"], N_DRAWS, SEED)

    fits = {}
    for name, form, random in MODELS:
        m = CountModel(name, form, random, **common)
        prev = (fits.get("FLAT") if form == "hier" and random == "none"
                else fits.get("HIER"))
        f = fit(m, y, prev, draws if m.is_random else None)
        fits[name] = f
        print(f"\n{name}  ({form}, random = {random})  lnL = {f.lnL:.4f}  "
              f"k = {m.k}  AIC = {f.aic:.2f}  BIC = {f.bic:.2f}  "
              f"converged = {f.converged}")
        with pd.option_context("display.width", 200,
                               "display.float_format", "{:.5f}".format):
            print(coef_table(f).to_string(index=False))
   
    for name, f in fits.items():
        if f.m.has_u and f.m.has_v:
            print(f"\nLikelihood profile of sigma_u in {name} (sigma_u "
                  "fixed, all other parameters re-estimated)")
            prof = sigma_u_profile(f, y, draws, SIGMA_U_PROFILE)
            print(prof.to_string(index=False, float_format="{:.4f}".format))
            print("LR_vs_max = 2 (lnL_max - lnL at fixed sigma_u); values "
                  "near 0 mean the data cannot tell sigma_u from zero.")
    """
    print("\nFigures:")
    preds = {name: predict(f, draws) for name, f in fits.items()}
    done = set()
    for g, names in GROUPS.items():
        group = [fits[n] for n in names if n in fits]
        fig_cmf(group, df, out / f"{g}_CMF-{stamp}.png", spec)
        fig_cure(group, preds, df, y, out / f"{g}_CURE-{stamp}.png", spec)
        for f in group:
            name = f.m.name
            if name == "FLAT" or name in done or "FLAT" not in fits:
                continue
            fig_diff(f, fits["FLAT"], df, out / f"{g}_DIFF_{name}-{stamp}.png",
                     spec)
            done.add(name)
    """


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    main()