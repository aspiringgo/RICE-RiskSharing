# /Users/zhengyangliu/PycharmProjects/DICE2023_Pyomo/lsmc_sdice_main.py
# ============================================================================
# Unified single-file runner for SDICE-style LSMC RICE with SINGLE-PERIOD
# risk-sharing only (no intertemporal carry Q).
#
# - Keeps risk-sharing switch: pool ON/OFF (--no_pool)
# - Keeps lognormal shocks by channel + heavy tails (normal / student-t)
# - Keeps regional structure (USA, JAP, EUR, RUS, CHI, ROW)
# - Produces validation plots of pool S: global + regional allocation
# - Produces reference plots of economic levels (I, S, C) global + regional
#
# This file replaces the old two-file setup:
#   - lsmc_sdice_main.py (runner)
#   - lsmc_sdice_rice.py (engine)
#
# Dependencies assumed to exist in your repo (unchanged):
#   - calibrate_bau.py: calibrate_bau_inputs(...)
#   - calibrate_sigma.py: calibrate_sigma_paths(...)
#
# NOTE: Units follow your calibration. In your mock example, GDP is in "trillions".
# ============================================================================

from __future__ import annotations

import os
import datetime
import argparse
from dataclasses import dataclass
from typing import Dict, List, Tuple, Callable

import numpy as np
import pandas as pd

from pyomo.environ import ConcreteModel, Var, Reals, value

TS = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


# ------------------------- Global settings ----------------------------------
REGIONS = ["USA", "JAP", "EUR", "RUS", "CHI", "ROW"]
EPS_CPC = 1e-6  # floor for per-capita consumption

# ------------------------- Plotting helpers ------------------------------------

from pathlib import Path

from pathlib import Path

def make_run_dir(base: str = "results", tag: str = "", ts: str = TS, args=None) -> str:
    """
    Create a run folder like:
      results/20260121_112233_damage_tau0.04_student_df10_GLOBAL_POOL_ON_pstart11/
    """
    scen  = getattr(args, "scenario", "scenario") if args is not None else "scenario"
    tau   = getattr(args, "tau", None)            if args is not None else None
    dist  = getattr(args, "eps_dist", None)       if args is not None else None
    df    = getattr(args, "student_df", None)     if args is not None else None
    scope = getattr(args, "shock_regions", "ALL") if args is not None else "ALL"
    pool  = ("POOL_OFF" if getattr(args, "no_pool", False) else "POOL_ON") if args is not None else "POOL_ON"

    # IMPORTANT: define poolstart BEFORE using it
    poolstart = getattr(args, "pool_start_t", 1) if args is not None else 1

    # sanitize
    scope = str(scope).replace(",", "-").replace(" ", "")
    tag_part = f"_{tag}" if tag else ""

    name = f"{ts}_{scen}_tau{tau}_{dist}_df{df}_{scope}_{pool}_pstart{poolstart}{tag_part}"
    p = Path(base) / name
    p.mkdir(parents=True, exist_ok=True)
    return str(p)

def pjoin(out_dir: str, filename: str) -> str:
    return str(Path(out_dir) / filename)

# ------------------------- Shock helpers ------------------------------------
def _shock_cols(shocks_t: dict, regions=REGIONS) -> dict:
    """
    Expand shocks_t into flat numeric columns:
      u_damage_USA, ..., u_damage_tot (if scalar then same for all)
    """
    out = {}
    for key in ["u_damage", "u_abatement", "u_e2y", "u_tfp"]:
        v = shocks_t.get(key, 1.0)
        if isinstance(v, (int, float, np.floating)):
            out[f"{key}_GLOBAL"] = float(v)
            for r in regions:
                out[f"{key}_{r}"] = float(v)
        else:
            out[f"{key}_GLOBAL"] = float(np.mean([float(v.get(r, 1.0)) for r in regions]))
            for r in regions:
                out[f"{key}_{r}"] = float(v.get(r, 1.0))
    return out


def _shock(shocks_t: Dict[str, float | Dict[str, float]], key: str, r: str) -> float:
    """Return scalar shock or per-region shock for region r."""
    v = shocks_t.get(key, 1.0)
    if isinstance(v, (int, float, np.floating)):
        return float(v)
    return float(v.get(r, 1.0))


def draw_eps(rng, T, dist="normal", df=10, match_var1=False) -> np.ndarray:
    if dist == "normal":
        z = rng.standard_normal(T)
    else:
        z = rng.standard_t(df, size=T)
        if match_var1:
            var = df / (df - 2)  # df>2
            z = z / np.sqrt(var)
    return z


def mean_one_lognormal_path(T: int, tau: float, seed=None, dist="normal", df=10, match_var1=False) -> Dict[int, float]:
    """u_t = exp(-0.5 tau^2 + tau eps_t) so E[u]=1."""
    rng = np.random.default_rng(seed)
    eps = draw_eps(rng, T, dist=dist, df=df, match_var1=match_var1)
    u = np.exp(-0.5 * tau**2 + tau * eps)
    return {t + 1: float(u[t]) for t in range(T)}


def draw_shocks(
    T: int,
    scenario: str,
    tau: float,
    seed=None,
    dist="normal",
    df=10,
    match_var1=False,
    regions: List[str] | None = None,
) -> Dict[str, Dict[int, float | Dict[str, float]]]:
    """
    Returns dict with keys u_damage/u_abatement/u_e2y/u_tfp each as {t: scalar or {r:val}}.
    If regions is None -> global scalar shocks.
    Else -> only those regions receive shock; others get 1.0.
    """
    path = mean_one_lognormal_path(T, tau, seed, dist, df, match_var1)

    u = dict(
        u_damage={t: 1.0 for t in range(1, T + 1)},
        u_abatement={t: 1.0 for t in range(1, T + 1)},
        u_e2y={t: 1.0 for t in range(1, T + 1)},
        u_tfp={t: 1.0 for t in range(1, T + 1)},
    )

    s = scenario.lower().strip()

    def per_region_or_scalar(t: int):
        if regions is None:
            return path[t]
        return {r: (path[t] if r in regions else 1.0) for r in REGIONS}

    if s == "damage":
        for t in range(1, T + 1):
            u["u_damage"][t] = per_region_or_scalar(t)
    elif s == "damage-abatement":
        for t in range(1, T + 1):
            u["u_damage"][t] = per_region_or_scalar(t)
            u["u_abatement"][t] = per_region_or_scalar(t)
    elif s == "emissions-to-output":
        for t in range(1, T + 1):
            u["u_e2y"][t] = per_region_or_scalar(t)
    elif s == "technological-efficiency":
        for t in range(1, T + 1):
            u["u_tfp"][t] = per_region_or_scalar(t)
    else:
        raise ValueError(f"Unknown scenario '{scenario}'")

    return u


# ------------------------- Model: params & state ----------------------------

@dataclass
class RiceParams:
    # time step
    dk: float
    tstep: float
    elasmu: float
    gama_r: Dict[str, float]

    # climate constants (DICE-ish)
    fco22x: float
    d1: float
    d2: float
    teq1: float
    teq2: float
    mat0: float
    mateq: float

    # damages and abatement
    a2base: float
    a3: float
    expcost2: float
    r_goods: float  # per annum

    # exogenous time series
    L: Dict[Tuple[str, int], float]
    TFP: Dict[Tuple[str, int], float]
    sigma: Dict[Tuple[str, int], float]
    emissrat: Dict[int, float]
    pbacktime: Dict[int, float]
    CO2E_GHGB: Dict[int, float]
    F_Misc: Dict[int, float]
    invest_rate: Dict[Tuple[str, int], float]

    # mitigation cap (optional)
    mu_up: Dict[int, float] | None = None

    # utility selection
    util: str = "power"  # "power" or "pareto"
    pareto_k: float = 2.0
    pareto_lambda: float = 12.0

    # shock distribution options
    eps_dist: str = "normal"
    student_df: int = 10
    match_var1: bool = False

    # pool switch
    no_pool: bool = False

    # pool turns ON at/after this time index (1-based). If >T => always OFF.
    pool_start_t: int = 1


@dataclass
class RiceState:
    K: Dict[str, float]
    MAT: float
    RES0: float
    RES1: float
    RES2: float
    RES3: float
    TBOX1: float
    TBOX2: float
    F_GHGabate: float

    @property
    def TATM(self) -> float:
        return self.TBOX1 + self.TBOX2

def pool_is_on(p: RiceParams, t: int) -> bool:
    # global off switch still respected
    if bool(getattr(p, "no_pool", False)):
        return False
    return int(getattr(p, "pool_start_t", 1)) <= int(t)

def discount_one_step(params: RiceParams) -> float:
    return (1.0 / (1.0 + params.r_goods)) ** params.tstep


def discount_to_t1(params: RiceParams, t_index: int) -> float:
    """PV factor from period t to t=1."""
    beta = discount_one_step(params)
    return beta ** (t_index - 1)


def _series_next(series: dict, t: int):
    if (t + 1) in series:
        return series[t + 1]
    return series[max(series.keys())]


def pack_state_vector(x: RiceState) -> np.ndarray:
    # No Q_tot in single-period RS
    return np.array(
        [x.K[r] for r in REGIONS] + [x.MAT, x.TBOX1, x.TBOX2, x.RES0, x.RES1, x.RES2, x.RES3, x.F_GHGabate],
        dtype=float,
    )


def Psi_quadratic(x_vec: np.ndarray) -> np.ndarray:
    X = np.atleast_2d(x_vec)
    scale = np.maximum(np.std(X, axis=0), 1.0)
    Z = X / scale
    Phi = np.concatenate([np.ones((Z.shape[0], 1)), Z, Z**2], axis=1)
    return Phi


# ------------------------- One-period problem --------------------------------

def one_period_optimize(
    x: RiceState,
    t: int,
    p: RiceParams,
    shocks_t: Dict[str, float | Dict[str, float]],
    Vhat_tp1: Callable[[RiceState], float],
    phi_fixed: float | Dict[str, float] | None = None,
):

    """
    SINGLE-PERIOD risk-sharing:
      - Pool OFF: phi=0, d_tot=0, no benefit, no redistribution
      - Pool ON:  X_tot = X_tot = sum(phi_r * DamageCap_r)
                 d_tot is forced to equal X_tot (clears within period)
                 carry does not exist.
    Controls:
      - mu_r in [1e-3, mu_ub]
      - phi_r in [0,1] (only meaningful if pool ON)
      - d_tot is pinned (0 or X_tot)
    """

    R = REGIONS

    # parameters for this step
    L = {r: p.L[(r, t)] for r in R}
    TFP_t = {r: p.TFP[(r, t)] * _shock(shocks_t, "u_tfp", r) for r in R}
    Yg = {r: TFP_t[r] * (x.K[r] ** p.gama_r[r]) * (L[r] ** (1.0 - p.gama_r[r])) for r in R}
    sigma = {r: p.sigma[(r, t)] for r in R}
    emissrat_t = p.emissrat[t]
    pback = p.pbacktime[t]
    CO2E_B = p.CO2E_GHGB[t]
    exp2 = p.expcost2
    invest_rate = {r: p.invest_rate[(r, t)] for r in R}

    mu_ub = (p.mu_up[t] if (p.mu_up is not None and t in p.mu_up) else 0.95)
    # NO_POOL = bool(getattr(p, "no_pool", False)) # ON vs OFF
    NO_POOL = (not pool_is_on(p, t)) # ON, OFF time switch

    # decision variables kept in tiny Pyomo model for value()
    m = ConcreteModel()
    m.mu = Var(R, bounds=(1e-3, mu_ub))
    m.phi = Var(R, bounds=(0.0, 1.0))
    m.d_tot = Var(within=Reals)  # pinned later

    # ---- optional: fix phi exogenously (POOL ON only) ----
    if (not NO_POOL) and (phi_fixed is not None):
        if isinstance(phi_fixed, (int, float, np.floating)):
            phi_map = {r: float(phi_fixed) for r in R}
        else:
            phi_map = {r: float(phi_fixed.get(r, 0.30)) for r in R}

        for r in R:
            v = float(np.clip(phi_map[r], 0.0, 1.0))
            m.phi[r].setlb(v)
            m.phi[r].setub(v)
            m.phi[r].set_value(v)

    if NO_POOL:
        for r in R:
            m.phi[r].setlb(0.0)
            m.phi[r].setub(0.0)
            m.phi[r].set_value(0.0)
        m.d_tot.setlb(0.0)
        m.d_tot.setub(0.0)
        m.d_tot.set_value(0.0)

    # init
    for r in R:
        m.mu[r].set_value(min(0.20, mu_ub))
        m.phi[r].set_value(0.30 if not NO_POOL else 0.0)
    m.d_tot.set_value(0.0)

    # damages
    damage_frac = {r: p.a2base * (x.TATM ** p.a3) * _shock(shocks_t, "u_damage", r) for r in R}
    Damage_r = {r: Yg[r] * damage_frac[r] for r in R}
    Damage_tot = float(sum(Damage_r.values()))

    # abatement costs
    COST1TOT = {r: pback * (sigma[r] * emissrat_t) / exp2 / 1000.0 for r in R}
    AbateCost = {r: Yg[r] * COST1TOT[r] * (_shock(shocks_t, "u_abatement", r) * m.mu[r]) ** exp2 for r in R}

    # Net output, investment, consumption (pre-pool)
    Y_net = {r: Yg[r] * (1.0 - damage_frac[r]) - AbateCost[r] for r in R}
    I = {r: invest_rate[r] * Y_net[r] for r in R}
    C = {r: Y_net[r] - I[r] for r in R}

    # carbon price diagnostics (DICE-ish)
    mu_now = {r: float(value(m.mu[r])) for r in R}
    # emissions proxy (industrial CO2) for e2y shock diagnostics
    u_e2y_now = {r: _shock(shocks_t, "u_e2y", r) for r in R}
    ECO2_r = {r: float(sigma[r] * Yg[r] * (1.0 - float(value(m.mu[r]))) * u_e2y_now[r]) for r in R}
    ECO2_tot = float(sum(ECO2_r.values()))

    EPS_MU = 1e-9
    CPRICE_r = {r: pback * (max(mu_now[r], EPS_MU) ** (exp2 - 1.0)) for r in R}
    Yg_sum = float(sum(Yg.values())) + 1e-12
    CPRICE_wavg = float(sum(CPRICE_r[r] * (Yg[r] / Yg_sum) for r in R))

    # shares rule (responsibility/capability)
    def _shares_numeric():
        u_e2y = {r: _shock(shocks_t, "u_e2y", r) for r in R}
        EIND = {r: (sigma[r] * Yg[r]) * (1.0 - float(value(m.mu[r]))) * u_e2y[r] for r in R}
        EIND_tot = float(sum(EIND.values())) + 1e-12
        L_tot = float(sum(L.values())) + 1e-12
        Ypc_world = (float(sum(Yg.values())) / L_tot) + 1e-12

        alloc_alpha, alloc_psi, alloc_phi = 0.7, 2.0, 1.0

        resp_share = {r: EIND[r] / EIND_tot for r in R}
        resp_pc = {r: (EIND[r] / (L[r] + 1e-12)) / (EIND_tot / L_tot) for r in R}
        capability = {r: (Yg[r] / (L[r] + 1e-12)) / Ypc_world for r in R}

        w = {
            r: (alloc_alpha * (resp_pc[r] ** alloc_psi) + (1.0 - alloc_alpha) * (resp_share[r] ** alloc_psi))
            * (capability[r] ** alloc_phi)
            + 1e-12
            for r in R
        }
        wsum = float(sum(w.values())) + 1e-12
        return {r: float(w[r] / wsum) for r in R}

    # ---------------- pooling terms (single-period) ----------------
    damage_cap_r = {r: Yg[r] * damage_frac[r] for r in R}

    # X_r = portion of damage put into pool (your "benefit_r" before)
    X_expr = {r: (0.0 if NO_POOL else m.phi[r] * damage_cap_r[r]) for r in R}

    # X_tot = sum_r X_r
    X_tot_expr = sum(X_expr[r] for r in R)

    # single-period budget balance: d_tot = X_tot
    d_tot_expr = X_tot_expr

    # utility
    def u_power_from_cpc(cpc: float, elasmu: float) -> float:
        if abs(1.0 - elasmu) < 1e-12:
            return np.log(cpc)
        return (cpc ** (1.0 - elasmu) - 1.0) / (1.0 - elasmu)

    def u_pareto_from_cpc(cpc: float, k: float, lam: float) -> float:
        return 1.0 - (1.0 + cpc / lam) ** (-k)

    def _C_adj_expr(shares: Dict[str, float]):
        return {r: C[r] + X_expr[r] - shares[r] * m.d_tot for r in R}

    def _u_period_numeric(shares: Dict[str, float]):
        C_adj = _C_adj_expr(shares)
        u_total = 0.0
        u_r = {}
        for r in R:
            cpc = 1e3 * float(value(C_adj[r])) / (L[r] + 1e-12)
            cpc = max(cpc, EPS_CPC)
            if getattr(p, "util", "power") == "pareto":
                term = u_pareto_from_cpc(cpc, getattr(p, "pareto_k", 2.0), getattr(p, "pareto_lambda", 12.0))
            else:
                term = u_power_from_cpc(cpc, p.elasmu)
            flow_r = float(L[r]) * float(term)
            u_r[r] = flow_r
            u_total += flow_r
        return float(u_total), u_r

    def _next_state_numeric():
        # emissions & carbon cycle
        u_e2y = {r: _shock(shocks_t, "u_e2y", r) for r in R}
        ECO2_sum = float(sum(sigma[r] * Yg[r] * (1.0 - float(value(m.mu[r]))) * u_e2y[r] for r in R))

        alpha = 0.12
        RES0_next = (0.2173 * 1e6 * (ECO2_sum / 3.667)) * (1.0 - np.exp(-p.tstep / (1e6 * alpha))) + x.RES0 * np.exp(
            -p.tstep / (1e6 * alpha)
        )
        RES1_next = (0.224 * 394.4 * (ECO2_sum / 3.667)) * (1.0 - np.exp(-p.tstep / (394.4 * alpha))) + x.RES1 * np.exp(
            -p.tstep / (394.4 * alpha)
        )
        RES2_next = (0.2824 * 36.53 * (ECO2_sum / 3.667)) * (1.0 - np.exp(-p.tstep / (36.53 * alpha))) + x.RES2 * np.exp(
            -p.tstep / (36.53 * alpha)
        )
        RES3_next = (0.2763 * 4.304 * (ECO2_sum / 3.667)) * (1.0 - np.exp(-p.tstep / (4.304 * alpha))) + x.RES3 * np.exp(
            -p.tstep / (4.304 * alpha)
        )
        MAT_next = p.mateq + RES0_next + RES1_next + RES2_next + RES3_next

        # non-CO2 forcing uses mu-bar
        mu_now_local = {r: float(value(m.mu[r])) for r in R}
        mu_bar = float(sum(mu_now_local[r] * Yg[r] for r in R) / (float(sum(Yg.values())) + 1e-12))
        F_GHGabate_next = 0.861 * x.F_GHGabate + 0.00955 * CO2E_B * (1.0 - mu_bar)

        F_Misc_next = _series_next(p.F_Misc, t)
        FORC_next = p.fco22x * (np.log((MAT_next / p.mateq)) / np.log(2.0)) + F_Misc_next + F_GHGabate_next
        TBOX1_next = x.TBOX1 * np.exp(-p.tstep / p.d1) + p.teq1 * FORC_next * (1.0 - np.exp(-p.tstep / p.d1))
        TBOX2_next = x.TBOX2 * np.exp(-p.tstep / p.d2) + p.teq2 * FORC_next * (1.0 - np.exp(-p.tstep / p.d2))

        # capital
        K_next = {
            r: (1.0 - p.dk) ** p.tstep * x.K[r] + float(value(invest_rate[r] * Y_net[r])) * p.tstep
            for r in R
        }

        return RiceState(
            K={r: float(K_next[r]) for r in R},
            MAT=float(MAT_next),
            RES0=float(RES0_next),
            RES1=float(RES1_next),
            RES2=float(RES2_next),
            RES3=float(RES3_next),
            TBOX1=float(TBOX1_next),
            TBOX2=float(TBOX2_next),
            F_GHGabate=float(F_GHGabate_next),
        )

    def _score():
        if NO_POOL:
            m.d_tot.set_value(0.0)
        else:
            m.d_tot.set_value(float(value(d_tot_expr)))  # d_tot = X_tot

        shares = _shares_numeric()
        u_now_total, u_now_r = _u_period_numeric(shares)
        U_flow = float(p.tstep * u_now_total)
        U_r_flow = {r: float(p.tstep * u_now_r[r]) for r in R}

        xnext = _next_state_numeric()
        obj_now = U_flow
        cont = float(discount_one_step(p) * float(Vhat_tp1(xnext)))
        return float(obj_now + cont), xnext, U_flow, U_r_flow, shares

    # greedy search over mu and phi (d_tot pinned)
    best_val, best_xnext, best_U_flow, best_U_r_flow, best_shares = _score()

    for _ in range(10):
        # tweak mu
        for r in R:
            cur = float(value(m.mu[r]))
            for step in (-0.1, 0.1):
                trial = float(np.clip(cur + step, 1e-3, mu_ub))
                m.mu[r].set_value(trial)
                val, xnext, U_flow, U_r_flow, shares = _score()
                if val > best_val:
                    best_val, best_xnext, best_U_flow, best_U_r_flow, best_shares = val, xnext, U_flow, U_r_flow, shares
                    cur = trial
                else:
                    m.mu[r].set_value(cur)

        # tweak phi (only when pool ON)
        if (not NO_POOL) and (phi_fixed is None):
            for r in R:
                cur = float(value(m.phi[r]))
                for step in (-0.1, 0.1):
                    trial = float(np.clip(cur + step, 0.0, 1.0))
                    m.phi[r].set_value(trial)
                    val, xnext, U_flow, U_r_flow, shares = _score()
                    if val > best_val:
                        best_val, best_xnext, best_U_flow, best_U_r_flow, best_shares = val, xnext, U_flow, U_r_flow, shares
                        cur = trial
                    else:
                        m.phi[r].set_value(cur)

    # ---------- finalize controls & accounting using best shares ----------
    shares_opt = best_shares
    mu_star = {r: float(value(m.mu[r])) for r in R}
    phi_star = {r: float(value(m.phi[r])) for r in R}

    # realized pool contribution X_r (numeric)
    X_r = {r: (0.0 if NO_POOL else float(phi_star[r]) * float(damage_cap_r[r])) for r in R}
    X_tot = float(sum(X_r.values()))

    # single-period budget balance
    d_tot = 0.0 if NO_POOL else X_tot

    # fairness premium: d_r = share_r * d_tot
    d_r = {r: float(shares_opt[r]) * float(d_tot) for r in R}

    # net transfer (positive = net receive into consumption)
    net_r = {r: float(X_r[r]) - float(d_r[r]) for r in R}

    # post-pool consumption
    C_adj_r = {r: float(value(C[r])) + float(X_r[r]) - float(d_r[r]) for r in R}

    # abatement and damages as realized flows this period
    AbateCost_r = {r: float(value(AbateCost[r])) for r in R}
    AbateCost_tot = float(sum(AbateCost_r.values()))

    # economic levels (same units as Yg; in your mock: trillions)
    Yg_r = {r: float(Yg[r]) for r in R}
    Ynet_r = {r: float(value(Y_net[r])) for r in R}
    I_r = {r: float(value(I[r])) for r in R}
    S_r = {r: float(value(I[r])) for r in R}  # closed-economy accounting: saving = investment
    C_r = {r: float(value(C[r])) for r in R}

    # optional: net contribution to pool (positive means pays into d burden net of benefit)
    # net_opt = {r: float(shares_opt[r]) * float(d_tot_opt) - float(benefit_opt[r]) for r in R}

    other_ctrls = {
        "phi": phi_star,
        "share": shares_opt,
        # pool objects (renamed)
        "X_r": X_r,
        "X_tot": X_tot,
        "d_tot": d_tot,
        "d_r": d_r,
        "net_r": net_r,
        "CPRICE_r": {r: float(CPRICE_r[r]) for r in R},
        "CPRICE_wavg": float(CPRICE_wavg),
        "U_t": float(best_U_flow),
        "U_r_t": {r: float(best_U_r_flow[r]) for r in R},
        "util_mode": getattr(p, "util", "power"),
        "elasmu": float(getattr(p, "elasmu", 0.95)),
        "pareto_k": float(getattr(p, "pareto_k", 2.0)),
        "pareto_lambda": float(getattr(p, "pareto_lambda", 12.0)),
        "Damage_r": {r: float(Damage_r[r]) for r in R},
        "Damage_tot": float(Damage_tot),
        "AbateCost_r": {r: float(AbateCost_r[r]) for r in R},
        "AbateCost_tot": float(AbateCost_tot),
        # econ
        "Yg_r": Yg_r,
        "Ynet_r": Ynet_r,
        "I_r": I_r,
        "S_r": S_r,
        "C_r": C_r,
        "C_adj_r": C_adj_r,
        "Yg_tot": float(sum(Yg_r.values())),
        "Ynet_tot": float(sum(Ynet_r.values())),
        "I_tot": float(sum(I_r.values())),
        "S_tot_econ": float(sum(S_r.values())),
        "C_tot": float(sum(C_r.values())),
        "C_adj_tot": float(sum(C_adj_r.values())),
        "ECO2_r": {r: float(ECO2_r[r]) for r in R},
        "ECO2_tot": float(ECO2_tot),

    }

    V_t = float(best_val)
    x_next = best_xnext
    return V_t, mu_star, other_ctrls, x_next


# ------------------------- LSMC backward & forward ---------------------------

def lsmc_backward(
    params: RiceParams,
    T: int,
    S: int,
    scenario: str,
    tau: float,
    seed: int,
    x_ref_path: List[RiceState],
    shock_regions: List[str] | None = None,
    Psi=Psi_quadratic,
):
    rng = np.random.default_rng(seed)
    betas: Dict[int, np.ndarray] = {}
    bases: Dict[int, Callable] = {}

    def Vhat_zero(_x: RiceState) -> float:
        return 0.0

    Vhat_tp1 = Vhat_zero

    for t in range(T, 0, -1):
        x0 = x_ref_path[t - 1]

        # sample cloud around reference state
        samples: List[RiceState] = []
        for _ in range(S):
            K_s = {r: x0.K[r] * float(np.exp(0.05 * rng.standard_normal())) for r in REGIONS}
            RES_s = [x0.RES0, x0.RES1, x0.RES2, x0.RES3]
            RES_s = [res * float(np.exp(0.02 * rng.standard_normal())) for res in RES_s]
            samples.append(
                RiceState(
                    K=K_s,
                    MAT=x0.MAT * float(np.exp(0.02 * rng.standard_normal())),
                    TBOX1=x0.TBOX1 + 0.02 * rng.standard_normal(),
                    TBOX2=x0.TBOX2 + 0.02 * rng.standard_normal(),
                    RES0=RES_s[0],
                    RES1=RES_s[1],
                    RES2=RES_s[2],
                    RES3=RES_s[3],
                    F_GHGabate=x0.F_GHGabate + 0.02 * rng.standard_normal(),
                )
            )

        # per-sample shocks (same as SDICE mean-one lognormal, but for backward regression)
        eps = rng.standard_normal(S)
        u_t = np.exp(-0.5 * tau**2 + tau * eps)

        Ys, Phis = [], []
        scen = scenario.lower().strip()

        for sidx, xs in enumerate(samples):
            val = float(u_t[sidx])

            def per_region_or_scalar():
                if shock_regions is None:
                    return val
                return {r: (val if r in shock_regions else 1.0) for r in REGIONS}

            shocks_t = {"u_damage": 1.0, "u_abatement": 1.0, "u_e2y": 1.0, "u_tfp": 1.0}

            if scen == "damage":
                shocks_t["u_damage"] = per_region_or_scalar()
            elif scen == "damage-abatement":
                shocks_t["u_damage"] = per_region_or_scalar()
                shocks_t["u_abatement"] = per_region_or_scalar()
            elif scen == "emissions-to-output":
                shocks_t["u_e2y"] = per_region_or_scalar()
            elif scen == "technological-efficiency":
                shocks_t["u_tfp"] = per_region_or_scalar()
            else:
                raise ValueError(f"Unknown scenario '{scenario}'")

            V_t, _, _, _ = one_period_optimize(xs, t, params, shocks_t, Vhat_tp1, phi_fixed=0.30)
            Ys.append(V_t)
            Phis.append(Psi(pack_state_vector(xs)).reshape(-1))

        Y = np.array(Ys)
        Phi = np.vstack(Phis)

        lam = 1e-6
        A = Phi.T @ Phi + lam * np.eye(Phi.shape[1])
        b = Phi.T @ Y
        beta_t = np.linalg.solve(A, b)

        betas[t] = beta_t
        bases[t] = Psi

        def Vhat_factory(beta_vec, psi_fun):
            return lambda x: float((psi_fun(pack_state_vector(x)).reshape(1, -1) @ beta_vec.reshape(-1, 1)).item())

        Vhat_tp1 = Vhat_factory(beta_t, Psi)

    return betas, bases


def lsmc_forward(
    params: RiceParams,
    T: int,
    betas: Dict[int, np.ndarray],
    bases: Dict[int, Callable[[np.ndarray], np.ndarray]],
    x_init: RiceState,
    scenario: str,
    tau: float,
    seed: int,
    shock_regions: List[str] | None = None,
):
    shocks = draw_shocks(
        T,
        scenario,
        tau,
        seed,
        dist=params.eps_dist,
        df=params.student_df,
        match_var1=params.match_var1,
        regions=shock_regions,
    )

    traj = [x_init]
    controls: List[dict] = []

    # cumulative trackers: utility
    U_cum = 0.0
    U_disc_cum = 0.0
    U_r_cum = {r: 0.0 for r in REGIONS}
    U_disc_r_cum = {r: 0.0 for r in REGIONS}

    # cumulative trackers: damages & abatement
    Damage_cum = 0.0
    Abate_cum = 0.0
    Damage_disc_cum = 0.0
    Abate_disc_cum = 0.0
    Damage_r_cum = {r: 0.0 for r in REGIONS}
    Abate_r_cum = {r: 0.0 for r in REGIONS}
    Damage_disc_r_cum = {r: 0.0 for r in REGIONS}
    Abate_disc_r_cum = {r: 0.0 for r in REGIONS}

    for t in range(1, T + 1):
        shocks_t = {k: shocks[k][t] for k in shocks}
        shock_cols = _shock_cols(shocks_t)

        Vhat_tp1 = (lambda _x: 0.0) if (t == T) else (
            lambda xnext, t=t: float((bases[t + 1](pack_state_vector(xnext)).reshape(1, -1) @ betas[t + 1].reshape(-1, 1)).item())
        )

        V_t, mu_star, other_ctrls, x_next = one_period_optimize(traj[-1], t, params, shocks_t, Vhat_tp1, phi_fixed=0.30)

        # utility
        U_flow = float(other_ctrls.get("U_t", np.nan))
        U_r_flow = other_ctrls.get("U_r_t", {r: np.nan for r in REGIONS})
        disc = discount_to_t1(params, t)
        U_disc_t = disc * U_flow

        U_cum += U_flow
        U_disc_cum += U_disc_t
        for r in REGIONS:
            ur = float(U_r_flow.get(r, np.nan))
            U_r_cum[r] += ur
            U_disc_r_cum[r] += disc * ur

        # damages & abatement
        dmg_t = float(other_ctrls.get("Damage_tot", 0.0))
        abat_t = float(other_ctrls.get("AbateCost_tot", 0.0))
        Damage_cum += dmg_t
        Abate_cum += abat_t
        Damage_disc_cum += disc * dmg_t
        Abate_disc_cum += disc * abat_t

        dmg_r = other_ctrls.get("Damage_r", {})
        abat_r = other_ctrls.get("AbateCost_r", {})
        for r in REGIONS:
            dr = float(dmg_r.get(r, 0.0))
            ar = float(abat_r.get(r, 0.0))
            Damage_r_cum[r] += dr
            Abate_r_cum[r] += ar
            Damage_disc_r_cum[r] += disc * dr
            Abate_disc_r_cum[r] += disc * ar

        row = {"t": t, "mu": mu_star, **other_ctrls}
        row.update(
            {
                "U_disc_t": U_disc_t,
                "U_cum": U_cum,
                "U_disc_cum": U_disc_cum,
                "Damage_t": dmg_t,
                "AbateCost_t": abat_t,
                "Damage_cum": Damage_cum,
                "Abate_cum": Abate_cum,
                "Damage_disc_t": disc * dmg_t,
                "Abate_disc_t": disc * abat_t,
                "Damage_disc_cum": Damage_disc_cum,
                "Abate_disc_cum": Abate_disc_cum,
            }
        )
        row.update(shock_cols)  # <-- ADD THIS

        for r in REGIONS:
            row[f"U_r_{r}"] = float(U_r_flow.get(r, np.nan))
            row[f"U_disc_r_{r}"] = disc * float(U_r_flow.get(r, np.nan))
            row[f"U_r_cum_{r}"] = U_r_cum[r]
            row[f"U_disc_r_cum_{r}"] = U_disc_r_cum[r]
            row[f"Damage_r_{r}"] = float(dmg_r.get(r, 0.0))
            row[f"AbateCost_r_{r}"] = float(abat_r.get(r, 0.0))
            row[f"Damage_r_cum_{r}"] = Damage_r_cum[r]
            row[f"Abate_r_cum_{r}"] = Abate_r_cum[r]
            row[f"Damage_disc_r_cum_{r}"] = Damage_disc_r_cum[r]
            row[f"Abate_disc_r_cum_{r}"] = Abate_disc_r_cum[r]

        controls.append(row)
        traj.append(x_next)

    return traj, controls


# ------------------------- Build params & reference path ---------------------

def params_from_cal(cal: dict, alpha_r: Dict[str, float], prstp: float = 0.03, tstep: float = 5.0, r_goods: float = None) -> RiceParams:
    if r_goods is None:
        r_goods = float(np.exp(prstp + 0.5 * 0.05) - 1.0)

    p = RiceParams(
        dk=0.05,
        tstep=tstep,
        elasmu=0.95,
        gama_r=alpha_r,
        fco22x=3.93,
        d1=236.0,
        d2=4.07,
        teq1=0.324,
        teq2=0.44,
        mat0=886.5128014,
        mateq=588.0,
        a2base=0.003467,
        a3=2.0,
        expcost2=2.6,
        r_goods=r_goods,
        L=cal["L"],
        TFP=cal["TFP"],
        sigma=cal["sigma"],
        invest_rate=cal["S"],
        emissrat=cal["emissrat"],
        pbacktime=cal["pbacktime"],
        CO2E_GHGB=cal["CO2E_GHGB"],
        F_Misc=cal["F_Misc"],
        mu_up=cal.get("mu_up", None),
        util=cal.get("util", "power"),
        pareto_k=cal.get("pareto_k", 2.0),
        pareto_lambda=cal.get("pareto_lambda", 12.0),
    )
    return p


def initial_state_from_main_defaults(cal: dict) -> RiceState:
    return RiceState(
        K=cal["K0"],
        MAT=886.5128014,
        RES0=150.093,
        RES1=102.698,
        RES2=39.534,
        RES3=6.1865,
        TBOX1=0.1477,
        TBOX2=1.099454,
        F_GHGabate=0.518,
    )


def build_reference_path(params: RiceParams, x0: RiceState, T: int, scenario="damage", tau=0.0, shock_regions: List[str] | None = None) -> List[RiceState]:
    x = x0
    path = [x0]

    shocks = draw_shocks(
        T, scenario, tau, seed=123,
        dist=params.eps_dist, df=params.student_df, match_var1=params.match_var1,
        regions=shock_regions
    )

    for t in range(1, T + 1):
        shocks_t = {k: shocks[k][t] for k in shocks}
        _, _, _, x_next = one_period_optimize(x, t, params, shocks_t, Vhat_tp1=lambda _x: 0.0, phi_fixed=0.30)
        path.append(x_next)
        x = x_next

    return path[:-1]  # states for t=1..T


# ------------------------- I/O: dataframes & plots ---------------------------

def states_to_df(traj: List[RiceState], years: List[int]) -> pd.DataFrame:
    rows = []
    for t, x in enumerate(traj[1:], start=1):
        row = {
            "year": years[t - 1],
            "TATM": x.TATM,
            "MAT": x.MAT,
            "RES0": x.RES0,
            "RES1": x.RES1,
            "RES2": x.RES2,
            "RES3": x.RES3,
            "TBOX1": x.TBOX1,
            "TBOX2": x.TBOX2,
            "F_GHGabate": x.F_GHGabate,
        }
        for r in REGIONS:
            row[f"K_{r}"] = x.K[r]
        rows.append(row)
    return pd.DataFrame(rows)


def controls_to_df(controls: List[dict], years: List[int]) -> pd.DataFrame:
    rows = []
    for t, c in enumerate(controls, start=1):
        row = {
            "year": years[t - 1],
            "X_tot": c.get("X_tot", np.nan),
            "d_tot": c.get("d_tot", np.nan),
            "U_t": c.get("U_t", np.nan),
            "U_disc_t": c.get("U_disc_t", np.nan),
            "U_cum": c.get("U_cum", np.nan),
            "U_disc_cum": c.get("U_disc_cum", np.nan),
            "CPRICE_wavg": c.get("CPRICE_wavg", np.nan),
            "Damage_t": c.get("Damage_t", np.nan),
            "AbateCost_t": c.get("AbateCost_t", np.nan),
            "Damage_cum": c.get("Damage_cum", np.nan),
            "Abate_cum": c.get("Abate_cum", np.nan),
            "Damage_disc_cum": c.get("Damage_disc_cum", np.nan),
            "Abate_disc_cum": c.get("Abate_disc_cum", np.nan),
            # econ globals
            "Yg_tot": c.get("Yg_tot", np.nan),
            "Ynet_tot": c.get("Ynet_tot", np.nan),
            "I_tot": c.get("I_tot", np.nan),
            "S_tot_econ": c.get("S_tot_econ", np.nan),
            "C_tot": c.get("C_tot", np.nan),
            "C_adj_tot": c.get("C_adj_tot", np.nan),
            "util_mode": c.get("util_mode", None),
            "elasmu": c.get("elasmu", np.nan),
            "pareto_k": c.get("pareto_k", np.nan),
            "pareto_lambda": c.get("pareto_lambda", np.nan),
            "ECO2_tot": c.get("ECO2_tot", np.nan),
            "X_tot": c.get("X_tot", np.nan),

        }

        # region specifics
        mu = c.get("mu", {})
        phi = c.get("phi", {})
        share = c.get("share", {})
        X_r = c.get("X_r", {})
        d_r = c.get("d_r", {})
        net_r = c.get("net_r", {})


        cprice = c.get("CPRICE_r", {})

        Yg_r = c.get("Yg_r", {})
        Ynet_r = c.get("Ynet_r", {})
        I_r = c.get("I_r", {})
        S_r = c.get("S_r", {})
        C_r = c.get("C_r", {})
        Cadj_r = c.get("C_adj_r", {})

        for r in REGIONS:
            row[f"mu_{r}"] = float(mu.get(r, np.nan))
            row[f"phi_{r}"] = float(phi.get(r, np.nan))
            row[f"share_{r}"] = float(share.get(r, np.nan))
            row[f"X_{r}"] = float(X_r.get(r, np.nan))
            row[f"d_{r}"] = float(d_r.get(r, np.nan))
            row[f"net_{r}"] = float(net_r.get(r, np.nan))

            row[f"cprice_{r}"] = float(cprice.get(r, np.nan))

            row[f"Yg_{r}"] = float(Yg_r.get(r, np.nan))
            row[f"Ynet_{r}"] = float(Ynet_r.get(r, np.nan))
            row[f"I_{r}"] = float(I_r.get(r, np.nan))
            row[f"S_{r}"] = float(S_r.get(r, np.nan))
            row[f"C_{r}"] = float(C_r.get(r, np.nan))
            row[f"C_adj_{r}"] = float(Cadj_r.get(r, np.nan))

            # per-region utility cum columns already embedded by forward()
            row[f"U_r_{r}"] = float(c.get(f"U_r_{r}", np.nan))
            row[f"U_disc_r_{r}"] = float(c.get(f"U_disc_r_{r}", np.nan))
            row[f"U_r_cum_{r}"] = float(c.get(f"U_r_cum_{r}", np.nan))
            row[f"U_disc_r_cum_{r}"] = float(c.get(f"U_disc_r_cum_{r}", np.nan))

            # per-region damage/abatement cum columns already embedded by forward()
            row[f"Damage_r_{r}"] = float(c.get(f"Damage_r_{r}", np.nan))
            row[f"AbateCost_r_{r}"] = float(c.get(f"AbateCost_r_{r}", np.nan))
            row[f"Damage_r_cum_{r}"] = float(c.get(f"Damage_r_cum_{r}", np.nan))
            row[f"Abate_r_cum_{r}"] = float(c.get(f"Abate_r_cum_{r}", np.nan))
            row[f"Damage_disc_r_cum_{r}"] = float(c.get(f"Damage_disc_r_cum_{r}", np.nan))
            row[f"Abate_disc_r_cum_{r}"] = float(c.get(f"Abate_disc_r_cum_{r}", np.nan))

            row[f"ECO2_{r}"] = float(c.get("ECO2_r", {}).get(r, np.nan))


        rows.append(row)
    return pd.DataFrame(rows)

#### plotting

def add_pool_stage_markers(ax, years, pool_start_t: int, shade: bool = True,
                           line_kw: dict | None = None, span_kw: dict | None = None):
    """
    years: list like [2020, 2025, ..., 2120] aligned with t=1..T
    pool_start_t: 1-based index where pool turns ON (t >= pool_start_t)
    """
    if years is None or len(years) == 0:
        return
    if pool_start_t is None:
        return

    T = len(years)
    t0 = int(pool_start_t)
    if t0 < 1 or t0 > T:
        return

    x0 = years[t0 - 1]  # year at pool start

    # defaults
    if line_kw is None:
        line_kw = dict(ls="--", lw=1.0, alpha=0.8)
    if span_kw is None:
        span_kw = dict(alpha=0.08)

    # dashed separator
    ax.axvline(x0, **line_kw)

    # pooled-stage shading
    if shade:
        ax.axvspan(x0, years[-1], **span_kw)

def plot_pool_S(df_ctrl: pd.DataFrame, out_dir="results", tag="POOL_ON", pool_start_t: int = 1):
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)

    # Global X_tot
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    ax.plot(df_ctrl["year"], df_ctrl["X_tot"], lw=2.0)

    add_pool_stage_markers(ax, df_ctrl["year"].tolist(), pool_start_t, shade=True)

    ax.set_title(f"Pool resources S (global) — {tag}")
    ax.set_xlabel("Year")
    ax.set_ylabel("X_tot (same units as output)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"pool_S_global_{tag}_{TS}.png"), bbox_inches="tight")

    # Regional allocation
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    for r in REGIONS:
        col = f"X_{r}"
        if col in df_ctrl.columns:
            ax.plot(df_ctrl["year"], df_ctrl[col], lw=1.8, label=r)
    ax.set_title(f"Pool resources S (regional allocation) — {tag}")
    ax.set_xlabel("Year")
    ax.set_ylabel("X_r (same units as output)")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, ncol=3)
    add_pool_stage_markers(ax, df_ctrl["year"].tolist(), pool_start_t, shade=True)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"pool_S_regional_{tag}_{TS}.png"), bbox_inches="tight")

def plot_phi_regional(df_ctrl: pd.DataFrame, out_dir="results", tag="POOL_ON", dpi: int = 200, pool_start_t: int = 1):
    import matplotlib.pyplot as plt
    import os
    os.makedirs(out_dir, exist_ok=True)

    # 1) regional phi paths
    fig, ax = plt.subplots(figsize=(9.0, 4.8), dpi=dpi)
    for r in REGIONS:
        col = f"phi_{r}"
        if col in df_ctrl.columns:
            ax.plot(df_ctrl["year"], df_ctrl[col], lw=2.0, label=r)
    ax.set_title(f"phi_r(t): pooled-risk fraction by region — {tag}")
    ax.set_xlabel("Year")
    ax.set_ylabel("phi in [0,1]")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, ncol=3)
    add_pool_stage_markers(ax, df_ctrl["year"].tolist(), pool_start_t, shade=True)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"phi_regional_{tag}_{TS}.png"), bbox_inches="tight")
    plt.close(fig)

    # 2) optional: phi-weighted pooled amount X_r compared to damages D_r
    # (helps you see whether phi changes or Damage changes is driving X_r)
    fig, ax = plt.subplots(figsize=(9.0, 4.8), dpi=dpi)
    for r in REGIONS:
        Xcol = f"X_{r}"
        Dcol = f"Damage_r_{r}"
        if Xcol in df_ctrl.columns and Dcol in df_ctrl.columns:
            # plot ratio X/D (should equal phi, but good to sanity check)
            ratio = df_ctrl[Xcol].values / (df_ctrl[Dcol].values + 1e-18)
            ax.plot(df_ctrl["year"], ratio, lw=2.0, label=r)
    ax.set_title(f"sanity: X_r / Damage_r (should equal phi_r) — {tag}")
    ax.set_xlabel("Year")
    ax.set_ylabel("X_r / D_r")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, ncol=3)
    add_pool_stage_markers(ax, df_ctrl["year"].tolist(), pool_start_t, shade=True)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"phi_sanity_XoverD_{tag}_{TS}.png"), bbox_inches="tight")
    plt.close(fig)

def plot_econ_global(df_ctrl: pd.DataFrame, out_dir="results", tag="POOL_ON", pool_start_t: int = 1):
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    for col in ["Ynet_tot", "I_tot", "C_tot", "C_adj_tot"]:
        if col in df_ctrl.columns:
            ax.plot(df_ctrl["year"], df_ctrl[col], lw=2.0, label=col)
    add_pool_stage_markers(ax, df_ctrl["year"].tolist(), pool_start_t, shade=True)
    ax.set_title(f"Global economic levels — {tag}")
    ax.set_xlabel("Year")
    ax.set_ylabel("Level (same units as output)")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"econ_global_{tag}_{TS}.png"), bbox_inches="tight")


def plot_econ_regional(df_ctrl: pd.DataFrame, out_dir="results", tag="POOL_ON", pool_start_t: int = 1):
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)

    for base in ["I_", "C_", "C_adj_"]:
        fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
        for r in REGIONS:
            col = f"{base}{r}"
            if col in df_ctrl.columns:
                ax.plot(df_ctrl["year"], df_ctrl[col], lw=1.8, label=r)
        ax.set_title(f"Regional {base.replace('_','')} levels — {tag}")
        ax.set_xlabel("Year")
        ax.set_ylabel("Level (same units as output)")
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=False, ncol=3)
        add_pool_stage_markers(ax, df_ctrl["year"].tolist(), pool_start_t, shade=True)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"econ_{base}{tag}_{TS}.png"), bbox_inches="tight")
def plot_shock_paths_mc(df_ctrl_paths: pd.DataFrame, out_dir: str, tag: str,
                        draw_id: int = 17, qlo: float = 0.05, qhi: float = 0.95, dpi: int = 250, pool_start_t: int = 1):
    """
    B1: Plot shock paths u_* (mean-one lognormal). Uses shocked runs only (is_shocked==1).
    Shows: mean across draws, band [qlo,qhi], and one draw trajectory.
    """
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)

    dfS = df_ctrl_paths[df_ctrl_paths["is_shocked"] == 1].copy()

    shock_cols = ["u_damage_GLOBAL", "u_abatement_GLOBAL", "u_e2y_GLOBAL", "u_tfp_GLOBAL"]
    for col in shock_cols:
        if col not in dfS.columns:
            continue

        g = dfS.groupby("year")[col]
        mean = g.mean()
        lo = g.quantile(qlo)
        hi = g.quantile(qhi)

        df_one = dfS[dfS["path"] == draw_id].set_index("year")
        one = df_one[col] if col in df_one.columns else None

        fig, ax = plt.subplots(figsize=(9.0, 4.8), dpi=dpi)
        ax.plot(mean.index, mean.values, lw=2.2, label="MC mean")
        add_pool_stage_markers(ax, mean.index.tolist(), pool_start_t, shade=True)
        ax.fill_between(mean.index, lo.values, hi.values, alpha=0.18, label=f"MC band [{qlo:.0%},{qhi:.0%}]")
        if one is not None and len(one) > 0:
            ax.plot(one.index, one.values, lw=1.8, ls="--", label=f"draw {draw_id}")
        ax.axhline(1.0, lw=1.2, ls=":", color="k")
        ax.set_title(f"Shock path {col} — {tag}")
        ax.set_xlabel("Year")
        ax.set_ylabel("u (mean-one)")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, ncol=3)
        fig.tight_layout()
        fn = os.path.join(out_dir, f"shockpath_{col}_{tag}_{TS}.png")
        fig.savefig(fn, bbox_inches="tight")
        plt.close(fig)

        # quick sanity prints
        overall_mean = float(dfS[col].mean())
        frac_below1 = float((dfS[col] < 1.0).mean())
        print(f"[SHOCK] {col}: overall_mean={overall_mean:.4f}, frac(u<1)={frac_below1:.3f}, should be ~1 and ~0.5")


def _build_delta_panel(df_paths: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """
    Make Δ panel by pairing (path,year) shocked and det.
    Returns df with columns: path, year, d<metric> for each metric.
    """
    key = ["tag", "pool_on", "scenario", "tau", "shock_scope", "eps_dist", "student_df", "match_var1", "path", "year"]

    dfS = df_paths[df_paths["is_shocked"] == 1].copy()
    df0 = df_paths[df_paths["is_shocked"] == 0].copy()

    keepS = key + metrics
    keep0 = key + metrics
    dfS = dfS[keepS]
    df0 = df0[keep0]

    merged = dfS.merge(df0, on=key, suffixes=("_shock", "_det"), how="inner")

    out = merged[key].copy()
    for m in metrics:
        out[f"d{m}"] = merged[f"{m}_shock"] - merged[f"{m}_det"]
    return out


def plot_impulse_response_mc(df_ctrl_paths: pd.DataFrame, df_state_paths: pd.DataFrame,
                             out_dir: str, tag: str, draw_id: int = 17,
                             qlo: float = 0.05, qhi: float = 0.95, dpi: int = 250, pool_start_t: int=1):
    """
    B2: Impulse response plots: Δ = shocked - deterministic
    For global metrics (economy, climate, costs, carbon price).
    """
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)

    # --- global ctrl metrics ---
    ctrl_metrics = ["Yg_tot", "Ynet_tot", "C_adj_tot", "I_tot",
                    "Damage_t", "AbateCost_t", "CPRICE_wavg"]
    # If you add ECO2_tot: include here
    if "ECO2_tot" in df_ctrl_paths.columns:
        ctrl_metrics.append("ECO2_tot")

    dctrl = _build_delta_panel(df_ctrl_paths, ctrl_metrics)

    # --- global state metrics ---
    state_metrics = ["MAT", "TATM"]
    dstate = _build_delta_panel(df_state_paths, state_metrics)

    # helper to plot one metric from delta df
    def _plot_delta(dfD: pd.DataFrame, dcol: str, title: str):
        g = dfD.groupby("year")[dcol]
        mean = g.mean()
        lo = g.quantile(qlo)
        hi = g.quantile(qhi)

        one = dfD[dfD["path"] == draw_id].set_index("year")[dcol]

        fig, ax = plt.subplots(figsize=(9.0, 4.8), dpi=dpi)
        ax.plot(mean.index, mean.values, lw=2.2, label="MC mean Δ")
        add_pool_stage_markers(ax, mean.index.tolist(), pool_start_t, shade=True)
        ax.fill_between(mean.index, lo.values, hi.values, alpha=0.18, label=f"MC band [{qlo:.0%},{qhi:.0%}]")
        if len(one) > 0:
            ax.plot(one.index, one.values, lw=1.8, ls="--", label=f"draw {draw_id} Δ")
        ax.axhline(0.0, lw=1.2, ls=":", color="k")
        ax.set_title(title)
        ax.set_xlabel("Year")
        ax.set_ylabel("Δ (shock − det)")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, ncol=3)
        fig.tight_layout()
        fn = os.path.join(out_dir, f"IRF_{dcol}_{tag}_{TS}.png")
        fig.savefig(fn, bbox_inches="tight")
        plt.close(fig)

    # plot ctrl IRFs
    for m in ctrl_metrics:
        dcol = f"d{m}"
        if dcol not in dctrl.columns:
            continue
        _plot_delta(dctrl, dcol, f"Impulse response: Δ{m} — {tag}")

    # plot state IRFs
    for m in state_metrics:
        dcol = f"d{m}"
        if dcol not in dstate.columns:
            continue
        _plot_delta(dstate, dcol, f"Impulse response: Δ{m} — {tag}")


# ------------------------- Utility compare print/save -------------------------

# ========================= ADD THIS BLOCK (near "Utility compare print/save") =========================
def _u_crra(cpc: float, eta: float) -> float:
    cpc = max(float(cpc), EPS_CPC)
    if abs(eta - 1.0) < 1e-12:
        return float(np.log(cpc))
    return float((cpc ** (1.0 - eta) - 1.0) / (1.0 - eta))


def _disc_vec(params: RiceParams, T: int) -> np.ndarray:
    return np.array([discount_to_t1(params, t) for t in range(1, T + 1)], dtype=float)


def _build_L_path_from_runner_constants(T: int) -> Dict[Tuple[str, int], float]:
    """
    IMPORTANT: This matches the exact runner population construction in main()
    (pop_base, ann_pop_g, 5-year steps). We do NOT touch model logic; we only
    replicate L_{r,t} for CEV post-processing.
    """
    pop_base = {"USA": 0.331, "JAP": 0.126, "EUR": 0.513, "RUS": 0.146, "CHI": 1.434, "ROW": 5.263}
    ann_pop_g = {"USA": 0.002, "JAP": -0.003, "EUR": 0.000, "RUS": -0.001, "CHI": -0.002, "ROW": 0.007}
    L = {}
    for r in REGIONS:
        for t in range(1, T + 1):
            L[(r, t)] = float(pop_base[r] * ((1.0 + ann_pop_g[r]) ** (5.0 * (t - 1))))
    return L


def _disc_utility_from_df(df_ctrl: pd.DataFrame, params: RiceParams, L_path: Dict[Tuple[str, int], float]) -> Tuple[float, Dict[str, float]]:
    """
    Recompute discounted utility from exported consumption using the exact CRRA form used in the code.
    Returns (U_disc_global, U_disc_by_region).
    """
    if getattr(params, "util", "power") != "power":
        # CEV is defined for CRRA scaling; for pareto utility, return NaNs
        return float("nan"), {r: float("nan") for r in REGIONS}

    eta = float(getattr(params, "elasmu", np.nan))
    T = len(df_ctrl)
    RR = _disc_vec(params, T)

    U_disc_r = {r: 0.0 for r in REGIONS}
    U_disc = 0.0

    for i in range(T):
        t = i + 1
        for r in REGIONS:
            L = float(L_path[(r, t)])
            C = float(df_ctrl.iloc[i][f"C_adj_{r}"])  # post-pool consumption (matches utility)
            cpc = 1e3 * C / (L + 1e-12)
            u = L * _u_crra(cpc, eta)
            U_disc_r[r] += RR[i] * params.tstep * u
            U_disc += RR[i] * params.tstep * u

    return float(U_disc), {r: float(U_disc_r[r]) for r in REGIONS}


def _disc_consumption_from_df(df_ctrl: pd.DataFrame, params: RiceParams) -> Tuple[float, Dict[str, float]]:
    """
    Discounted PV of consumption in model units (same units as damages/abatement in outputs).
    Returns (PV_C_global, PV_C_by_region).
    """
    T = len(df_ctrl)
    RR = _disc_vec(params, T)
    PV_r = {r: 0.0 for r in REGIONS}
    PV = 0.0
    for i in range(T):
        for r in REGIONS:
            C = float(df_ctrl.iloc[i][f"C_adj_{r}"])
            PV_r[r] += RR[i] * C
            PV += RR[i] * C
    return float(PV), {r: float(PV_r[r]) for r in REGIONS}


def _solve_lambda_bisect(target_U_disc: float, base_df: pd.DataFrame, params: RiceParams, L_path: Dict[Tuple[str, int], float],
                         region: str | None = None, lo: float = -0.5, hi: float = 0.5, iters: int = 80) -> float:
    """
    Solve lambda such that discounted utility from (1+lambda)*C_base equals target_U_disc.
    If region is not None, solve for that region's discounted utility only.
    """
    if getattr(params, "util", "power") != "power":
        return float("nan")

    eta = float(getattr(params, "elasmu", np.nan))
    T = len(base_df)
    RR = _disc_vec(params, T)

    def U_disc_at(lam: float) -> float:
        tot = 0.0
        for i in range(T):
            t = i + 1
            if region is None:
                regions = REGIONS
            else:
                regions = [region]
            for r in regions:
                L = float(L_path[(r, t)])
                C = float(base_df.iloc[i][f"C_adj_{r}"]) * (1.0 + lam)
                cpc = 1e3 * C / (L + 1e-12)
                u = L * _u_crra(cpc, eta)
                tot += RR[i] * params.tstep * u
        return float(tot)

    f_lo = U_disc_at(lo) - target_U_disc
    f_hi = U_disc_at(hi) - target_U_disc

    # expand bracket if needed
    k = 0
    while f_lo * f_hi > 0 and k < 25:
        lo *= 1.6
        hi *= 1.6
        f_lo = U_disc_at(lo) - target_U_disc
        f_hi = U_disc_at(hi) - target_U_disc
        k += 1

    if f_lo * f_hi > 0:
        return float("nan")

    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        f_mid = U_disc_at(mid) - target_U_disc
        if abs(f_mid) < 1e-10:
            return float(mid)
        if f_lo * f_mid <= 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return float(0.5 * (lo + hi))


def consumption_equivalent_metrics(df_off: pd.DataFrame, df_on: pd.DataFrame, params: RiceParams) -> dict:
    """
    Compute:
      - global lambda and dollar-equivalent welfare gain DeltaW$
      - regional lambdas and DeltaW$_r
    using OFF as the baseline.
    """
    T = len(df_off)
    L_path = _build_L_path_from_runner_constants(T)

    U_off_disc, Uoff_r = _disc_utility_from_df(df_off, params, L_path)
    U_on_disc,  Uon_r  = _disc_utility_from_df(df_on,  params, L_path)

    PV_C_off, PV_Coff_r = _disc_consumption_from_df(df_off, params)

    lam_glob = _solve_lambda_bisect(U_on_disc, df_off, params, L_path, region=None)
    dW_glob = float(lam_glob * PV_C_off) if np.isfinite(lam_glob) else float("nan")

    out = {
        "CE_lambda_global": float(lam_glob),
        "CE_DeltaW_global": float(dW_glob),
        "CE_PV_C_off_global": float(PV_C_off),
        "CE_Udisc_check_off": float(U_off_disc),
        "CE_Udisc_check_on": float(U_on_disc),
    }

    for r in REGIONS:
        lam_r = _solve_lambda_bisect(Uon_r[r], df_off, params, L_path, region=r)
        dW_r = float(lam_r * PV_Coff_r[r]) if np.isfinite(lam_r) else float("nan")
        out[f"CE_lambda_{r}"] = float(lam_r)
        out[f"CE_DeltaW_{r}"] = float(dW_r)
        out[f"CE_PV_C_off_{r}"] = float(PV_Coff_r[r])

    return out


# ========================= MODIFY THESE TWO FUNCTIONS =========================
def utility_summary_from_controls(df_ctrl: pd.DataFrame, tag: str, ce: dict | None = None) -> dict:
    last = df_ctrl.iloc[-1]
    out = {"run_tag": tag, "U_cum": float(last.get("U_cum", np.nan)), "U_disc_cum": float(last.get("U_disc_cum", np.nan))}
    for r in REGIONS:
        out[f"U_r_cum_{r}"] = float(last.get(f"U_r_cum_{r}", np.nan))
        out[f"U_disc_r_cum_{r}"] = float(last.get(f"U_disc_r_cum_{r}", np.nan))
    out["Damage_disc_cum"] = float(last.get("Damage_disc_cum", np.nan))
    out["Abate_disc_cum"] = float(last.get("Abate_disc_cum", np.nan))
    for r in REGIONS:
        out[f"Damage_disc_r_cum_{r}"] = float(last.get(f"Damage_disc_r_cum_{r}", np.nan))
        out[f"Abate_disc_r_cum_{r}"] = float(last.get(f"Abate_disc_r_cum_{r}", np.nan))

    # --- NEW: consumption-equivalent dollar welfare (OFF baseline = 0) ---
    if ce is not None:
        if tag == "POOL_OFF":
            out["CE_DeltaW_global"] = 0.0
            for r in REGIONS:
                out[f"CE_DeltaW_{r}"] = 0.0
        else:
            out["CE_DeltaW_global"] = float(ce.get("CE_DeltaW_global", np.nan))
            for r in REGIONS:
                out[f"CE_DeltaW_{r}"] = float(ce.get(f"CE_DeltaW_{r}", np.nan))
    else:
        out["CE_DeltaW_global"] = float("nan")
        for r in REGIONS:
            out[f"CE_DeltaW_{r}"] = float("nan")

    return out


def save_compare_csv(sum_a: dict, sum_b: dict, out_csv: str):
    keys = (
        ["run_tag", "U_cum", "U_disc_cum", "Damage_disc_cum", "Abate_disc_cum", "CE_DeltaW_global"]
        + [f"U_disc_r_cum_{r}" for r in REGIONS]
        + [f"Damage_disc_r_cum_{r}" for r in REGIONS]
        + [f"Abate_disc_r_cum_{r}" for r in REGIONS]
        + [f"CE_DeltaW_{r}" for r in REGIONS]
    )
    df = pd.DataFrame([{k: sum_a.get(k, np.nan) for k in keys}, {k: sum_b.get(k, np.nan) for k in keys}])
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))
    print(f"[COMPARE] saved {out_csv}")



# ------------------------- Runner -------------------------------------------

def _parse_shock_regions(s: str, all_regions: List[str]) -> List[str] | None:
    s = (s or "").strip()
    if s.upper() in ("ALL", ""):
        return None
    regions = [r.strip().upper() for r in s.split(",") if r.strip()]
    canon = []
    for r in regions:
        matches = [Rr for Rr in all_regions if Rr.upper() == r]
        if not matches:
            raise ValueError(f"Unknown region in --shock_regions: {r}")
        canon.append(matches[0])
    return sorted(set(canon))




def plot_draw_4way(
    draw_id: int,
    on_pack: dict,
    off_pack: dict,
    out_dir: str = "results",
    dpi: int = 600,
    pool_start_t: int = 1
):
    """
    on_pack/off_pack are captured[draw_id] from run_once(), containing:
      ctrl_shocked, ctrl_det (and optionally state dfs)
    Produces:
      - global overlay: Yg_tot, Ynet_tot, C_adj_tot, I_tot (4 curves each metric)
      - optional regional overlays for Ynet and C_adj
    """
    import os
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)

    A = on_pack[draw_id]["ctrl_shocked"]
    B = on_pack[draw_id]["ctrl_det"]
    C = off_pack[draw_id]["ctrl_shocked"]
    D = off_pack[draw_id]["ctrl_det"]

    x = A["year"] if "year" in A.columns else A.index

    # -------- Global overlay (one metric per figure = clean & publication ready) --------
    global_metrics = ["Yg_tot", "Ynet_tot", "C_adj_tot", "I_tot"]
    labels = {
        "ON_SHOCK":  A,
        "ON_DET":    B,
        "OFF_SHOCK": C,
        "OFF_DET":   D,
    }

    for m in global_metrics:
        fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=dpi)
        for name, df in labels.items():
            if m in df.columns:
                ax.plot(x, df[m].values, lw=2.4, label=name)
        add_pool_stage_markers(ax, list(x), pool_start_t, shade=True)
        ax.set_title(f"Draw {draw_id} — {m} (POOL x SHOCK)")
        ax.set_xlabel("Year" if "year" in A.columns else "t")
        ax.set_ylabel("Level (model units)")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, ncol=2)
        fig.tight_layout()
        fn = os.path.join(out_dir, f"draw{draw_id:03d}_{m}_4way_{TS}_dpi{dpi}.png")
        fig.savefig(fn, bbox_inches="tight")
        plt.close(fig)
        print(f"[PLOT] saved {fn}")


    # Region identity = marker (consistent across plots)
    REGION_MARKER = {
        "USA": "o",
        "JAP": "s",
        "EUR": "^",
        "RUS": "D",
        "CHI": "v",
        "ROW": "P",
    }

    def _assert_pool_clearing(df_on: pd.DataFrame):
        """
        Check (approximately):
          - d_tot == X_tot (single-period clearing by construction)
          - sum_r d_r == d_tot where d_r = share_r * d_tot
          - sum_r X_r == X_tot
        """
        if "d_tot" not in df_on.columns or "X_tot" not in df_on.columns:
            return

        # d_tot == X_tot
        max_gap_ds = float(np.nanmax(np.abs(df_on["d_tot"].values - df_on["X_tot"].values)))
        if max_gap_ds > 1e-8:
            print(f"[WARN] max|d_tot - X_tot| = {max_gap_ds:.3e} (expected ~0)")

        # sum_r d_r == d_tot and sum_r X_r == X_tot
        d_sum = np.zeros(len(df_on), dtype=float)
        s_sum = np.zeros(len(df_on), dtype=float)

        for r in REGIONS:
            share_col = f"share_{r}"
            s_col = f"X_{r}"
            if share_col in df_on.columns:
                d_sum += df_on[share_col].values * df_on["d_tot"].values
            if s_col in df_on.columns:
                s_sum += df_on[s_col].values

        max_gap_d = float(np.nanmax(np.abs(d_sum - df_on["d_tot"].values)))
        max_gap_s = float(np.nanmax(np.abs(s_sum - df_on["X_tot"].values)))

        if max_gap_d > 1e-8:
            print(f"[WARN] max|sum_r d_r - d_tot| = {max_gap_d:.3e} (expected ~0)")
        if max_gap_s > 1e-8:
            print(f"[WARN] max|sum_r X_r - X_tot| = {max_gap_s:.3e} (expected ~0)")

    # Only ON run has nonzero pool; still safe to call
    _assert_pool_clearing(A)

    # What to plot: (title_stub, base column prefix in df_ctrl)
    # df columns come from controls_to_df():
    #   Yg_{r}, Ynet_{r}, I_{r}, C_{r}, C_adj_{r},
    #   Damage_r_{r}, AbateCost_r_{r}, X_{r}, share_{r}, d_tot
    regional_specs = [
        ("Ygross (GDP)", "Yg_"),
        ("Damages D", "Damage_r_"),
        ("Abatement cost AC", "AbateCost_r_"),
        ("Ynet", "Ynet_"),  # already existed
        ("Investment I", "I_"),
        ("Consumption C", "C_"),
        ("Adjusted C_adj", "C_adj_"),  # already existed
        ("Pool allocation X_r", "X_"),  # from other_ctrls["X_r"]
    ]

    # Plot each spec as its own figure (all regions, ON vs OFF)
    for title_stub, base in regional_specs:
        fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=dpi)

        for r in REGIONS:
            col = f"{base}{r}"
            if col not in A.columns or col not in C.columns:
                continue

            mk = REGION_MARKER.get(r, "o")

            # ON shocked (solid)
            ax.plot(
                x, A[col].values,
                lw=2.0, ls="-",
                marker=mk, markevery=2, ms=5.0,
                label=f"{r} ON_shock",
            )

            # OFF shocked (dashed)
            ax.plot(
                x, C[col].values,
                lw=2.0, ls="--",
                marker=mk, markevery=2, ms=5.0,
                label=f"{r} OFF_shock",
            )

        add_pool_stage_markers(ax, list(x), pool_start_t, shade=True)
        ax.set_title(f"Draw {draw_id} — {title_stub} regional (SHOCKED, ON vs OFF)")
        ax.set_xlabel("Year" if "year" in A.columns else "t")
        ax.set_ylabel("Level")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False, ncol=3)
        fig.tight_layout()

        safe_name = base.rstrip("_").replace("Damage_r", "Damage").replace("AbateCost_r", "AbateCost")
        fn = os.path.join(out_dir, f"draw{draw_id:03d}_{safe_name}_regional_ONvsOFF_shock_{TS}_dpi{dpi}.png")
        fig.savefig(fn, bbox_inches="tight")
        plt.close(fig)
        print(f"[PLOT] saved {fn}")

    # -------- Premium paid d_r = share_r * d_tot (regional), ON vs OFF shocked --------
    # OFF_shock has d_tot=0 so all d_r=0; ON_shock uses shares & d_tot
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=dpi)

    for r in REGIONS:
        share_col = f"share_{r}"
        if share_col not in A.columns or share_col not in C.columns or "d_tot" not in A.columns or "d_tot" not in C.columns:
            continue

        mk = REGION_MARKER.get(r, "o")

        d_on = A[share_col].values * A["d_tot"].values
        d_off = C[share_col].values * C["d_tot"].values  # should be ~0 everywhere

        ax.plot(
            x, d_on,
            lw=2.0, ls="-",
            marker=mk, markevery=2, ms=5.0,
            label=f"{r} ON_shock",
        )
        ax.plot(
            x, d_off,
            lw=2.0, ls="--",
            marker=mk, markevery=2, ms=5.0,
            label=f"{r} OFF_shock",
        )
    add_pool_stage_markers(ax, list(x), pool_start_t, shade=True)
    ax.set_title(f"Draw {draw_id} — premium paid d_r regional (SHOCKED, ON vs OFF)")
    ax.set_xlabel("Year" if "year" in A.columns else "t")
    ax.set_ylabel("d_r (level)")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fn = os.path.join(out_dir, f"draw{draw_id:03d}_d_premium_regional_ONvsOFF_shock_{TS}_dpi{dpi}.png")
    fig.savefig(fn, bbox_inches="tight")
    plt.close(fig)
    print(f"[PLOT] saved {fn}")

    # -------- NEW: (ON shocked only) plot d_r and S_r in ONE diagram --------
    # d_r = share_r * d_tot
    # S_r = X_r (already exported as X_{r})
    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=dpi)

    for r in REGIONS:
        share_col = f"share_{r}"
        S_col = f"X_{r}"
        if share_col not in A.columns or "d_tot" not in A.columns or S_col not in A.columns:
            continue

        mk = REGION_MARKER.get(r, "o")

        d_r = A[share_col].values * A["d_tot"].values
        S_r = A[S_col].values

        # S_r (solid)
        ax.plot(
            x, S_r,
            lw=2.2, ls="-",
            marker=mk, markevery=2, ms=5.0,
            label=f"{r}  S_r (pool alloc)",
        )
        # d_r (dashed) - same marker to show same region, different linestyle to show variable
        ax.plot(
            x, d_r,
            lw=2.2, ls="--",
            marker=mk, markevery=2, ms=5.0,
            label=f"{r}  d_r (premium)",
        )
    add_pool_stage_markers(ax, list(x), pool_start_t, shade=True)
    ax.set_title(f"Draw {draw_id} — Pool allocation S_r vs premium d_r (POOL=ON, SHOCKED)")
    ax.set_xlabel("Year" if "year" in A.columns else "t")
    ax.set_ylabel("Level (model units)")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fn = os.path.join(out_dir, f"draw{draw_id:03d}_S_vs_d_regional_ON_shock_{TS}_dpi{dpi}.png")
    fig.savefig(fn, bbox_inches="tight")
    plt.close(fig)
    print(f"[PLOT] saved {fn}")



def main():
    parser = argparse.ArgumentParser()

    # core switches
    parser.add_argument("--lsmc", action="store_true", help="Run the LSMC module")
    parser.add_argument("--no_pool", action="store_true", help="Disable risk-sharing pool (single-period pool OFF)")

    # stochastic control
    parser.add_argument("--tau", type=float, default=0.04, help="Shock scale (0=deterministic)")
    parser.add_argument(
        "--scenario",
        type=str,
        default="damage",
        choices=["damage", "damage-abatement", "emissions-to-output", "technological-efficiency"],
        help="Shock channel",
    )
    parser.add_argument("--S", type=int, default=200, help="Samples per time in backward pass")
    parser.add_argument("--seed_back", type=int, default=42, help="Seed for backward pass")
    parser.add_argument("--seed_fwd", type=int, default=777, help="Seed for forward pass")

    # heavy tails
    parser.add_argument("--eps_dist", default="normal", choices=["normal", "student"])
    parser.add_argument("--student_df", type=int, default=10)
    parser.add_argument("--match_var1", action="store_true", help="Rescale Student-t to unit variance")

    # utility
    parser.add_argument("--util", default="power", choices=["power", "pareto"])
    parser.add_argument("--pareto_k", type=float, default=2.0)
    parser.add_argument("--pareto_lambda", type=float, default=12.0)

    # regional shocks
    parser.add_argument("--shock_regions", type=str, default="ALL", help='Comma-separated regions or "ALL"')

    # pool start time parsers
    parser.add_argument(
        "--pool_start_t",
        type=int,
        default=1,
        help="Pool turns ON at/after this time index t (1-based). Example: half-off-then-on => T//2+1",
    )
    parser.add_argument(
        "--pool_half_off_on",
        action="store_true",
        help="Convenience: pool OFF for first half, ON for second half (overrides --pool_start_t).",
    )

    args, _ = parser.parse_known_args()

    R = REGIONS
    T = 21
    if args.pool_half_off_on:
        args.pool_start_t = (T // 2) + 1  # e.g. T=21 -> start at t=11

    years = [2020 + 5 * (t - 1) for t in range(1, T + 1)]

    shock_regions = _parse_shock_regions(args.shock_regions, R)
    print(f"[SHOCK] scope = {'GLOBAL' if shock_regions is None else ','.join(shock_regions)}")
    print(f"[POOL] {'OFF' if args.no_pool else 'ON'} (single-period only)")

    run_dir = make_run_dir(base="results", tag="", ts=TS, args=args)
    print(f"[OUT] run_dir = {run_dir}")

    # -------------------- calibration (same spirit as your snippet) --------------------
    # MOCK population (billions)
    pop_base = {"USA": 0.331, "JAP": 0.126, "EUR": 0.513, "RUS": 0.146, "CHI": 1.434, "ROW": 5.263}
    ann_pop_g = {"USA": 0.002, "JAP": -0.003, "EUR": 0.000, "RUS": -0.001, "CHI": -0.002, "ROW": 0.007}
    vec_pop = {r: [pop_base[r] * ((1.0 + ann_pop_g[r]) ** (5 * (t - 1))) for t in range(1, T + 1)] for r in R}

    # MOCK GDP (trillions)
    gdp_base = {"USA": 20.0, "JAP": 5.0, "EUR": 18.0, "RUS": 3.0, "CHI": 24.0, "ROW": 40.0}
    ann_gdp_g = {"USA": 0.015, "JAP": 0.010, "EUR": 0.012, "RUS": 0.013, "CHI": 0.020, "ROW": 0.018}
    vec_gdp = {r: [gdp_base[r] * ((1.0 + ann_gdp_g[r]) ** (5 * (t - 1))) for t in range(1, T + 1)] for r in R}

    L_bil = {(r, tidx): vec_pop[r][tidx - 1] for r in R for tidx in range(1, T + 1)}
    Y_tril = {(r, tidx): vec_gdp[r][tidx - 1] for r in R for tidx in range(1, T + 1)}

    from calibrate_bau import calibrate_bau_inputs
    alpha_r = {"USA": 0.33, "EUR": 0.32, "JAP": 0.34, "RUS": 0.35, "CHI": 0.42, "ROW": 0.30}
    cal = calibrate_bau_inputs(R, T, L_bil=L_bil, Y_tril_bau=Y_tril, alpha_r=alpha_r)

    from calibrate_sigma import calibrate_sigma_paths

    def tgrid(y):
        return 1 + (y - 2020) // 5

    series = {
        "USA": [(2025, 4.6), (2030, 4.4), (2035, 4.1), (2040, 3.9), (2045, 3.6), (2050, 3.3),
                (2055, 3.0), (2060, 2.8), (2065, 2.6), (2070, 2.4), (2075, 2.3), (2080, 2.2),
                (2085, 2.1), (2090, 2.0), (2095, 2.0), (2100, 2.0)],
        "JAP": [(2025, 0.90), (2030, 0.80), (2035, 0.70), (2040, 0.60), (2045, 0.55), (2050, 0.50),
                (2055, 0.45), (2060, 0.40), (2065, 0.38), (2070, 0.36), (2075, 0.34), (2080, 0.32),
                (2085, 0.30), (2090, 0.30), (2095, 0.30), (2100, 0.30)],
        "EUR": [(2025, 2.6), (2030, 2.3), (2035, 2.0), (2040, 1.8), (2045, 1.6), (2050, 1.5),
                (2055, 1.4), (2060, 1.3), (2065, 1.2), (2070, 1.1), (2075, 1.0), (2080, 0.9),
                (2085, 0.85), (2090, 0.82), (2095, 0.80), (2100, 0.78)],
        "RUS": [(2025, 1.5), (2030, 1.4), (2035, 1.3), (2040, 1.2), (2045, 1.1), (2050, 1.0),
                (2055, 0.95), (2060, 0.90), (2065, 0.85), (2070, 0.80), (2075, 0.75), (2080, 0.70),
                (2085, 0.65), (2090, 0.62), (2095, 0.60), (2100, 0.58)],
        "CHI": [(2025, 9.5), (2030, 8.9), (2035, 8.2), (2040, 7.6), (2045, 7.0), (2050, 6.4),
                (2055, 5.8), (2060, 5.3), (2065, 4.8), (2070, 4.4), (2075, 4.0), (2080, 3.7),
                (2085, 3.4), (2090, 3.2), (2095, 3.1), (2100, 3.0)],
        "ROW": [(2025, 10.4), (2030, 10.2), (2035, 9.8), (2040, 9.5), (2045, 9.2), (2050, 8.9),
                (2055, 8.6), (2060, 8.3), (2065, 8.0), (2070, 7.7), (2075, 7.4), (2080, 7.1),
                (2085, 6.8), (2090, 6.6), (2095, 6.3), (2100, 6.0)],
    }
    EIND_targets = {(r, tgrid(yr)): val for r, pairs in series.items() for (yr, val) in pairs}

    sigma_tab = calibrate_sigma_paths(
        R=R,
        T=T,
        Y_tril_bau=Y_tril,
        EIND_targets=EIND_targets,
        mu_ref=0.0,
        sigma_hist_2020={},
        dice_sigma=None,
        tstep=5,
        ssp_multiplier=1.0,
    )
    cal["sigma"] = sigma_tab

    # exogenous series (mirror your earlier)
    def series_emissrat(T_):
        out = {}
        for tt in range(1, T_ + 1):
            out[tt] = (1.40 + ((1.21 - 1.40) / 16.0) * (tt - 1)) if tt <= 16 else 1.21
        return out

    def series_F_misc(T_):
        out = {}
        for tt in range(1, T_ + 1):
            out[tt] = (-0.054 + ((0.265 + 0.054) / 16.0) * (tt - 1)) if tt <= 16 else 0.265
        return out

    def series_CO2E_GHGB(T_):
        out = {}
        for tt in range(1, T_ + 1):
            out[tt] = (9.96 + ((15.5 - 9.96) / 16.0) * (tt - 1)) if tt <= 16 else 15.5
        return out

    def series_pbacktime(T_, pback2050=515.0):
        out = {}
        for tt in range(1, T_ + 1):
            out[tt] = pback2050 * np.exp(-5 * 0.001 * (tt - 7)) if tt > 7 else pback2050 * np.exp(-5 * 0.01 * (tt - 7))
        return out

    cal["emissrat"] = series_emissrat(T)
    cal["F_Misc"] = series_F_misc(T)
    cal["CO2E_GHGB"] = series_CO2E_GHGB(T)
    cal["pbacktime"] = series_pbacktime(T)

    # caps
    cal["mu_up"] = {tt: 0.95 for tt in range(1, T + 1)}

    # -------------------- run LSMC (ON and OFF) --------------------
    if not args.lsmc:
        print("[INFO] --lsmc not set; nothing to run.")
        return

    # helper to run a tag
    def run_once(pool_on: bool, tag: str, capture_draws: List[int] = None, capture_shocks: bool = True,
                 out_dir: str = "results"):
        params = params_from_cal(cal, alpha_r, prstp=0.03, tstep=5.0, r_goods=None)
        params.util = args.util
        params.pareto_k = args.pareto_k
        params.pareto_lambda = args.pareto_lambda
        params.eps_dist = args.eps_dist
        params.student_df = args.student_df
        params.match_var1 = args.match_var1
        params.no_pool = (not pool_on)
        params.pool_start_t = int(args.pool_start_t)

        x0 = initial_state_from_main_defaults(cal)
        x_ref = build_reference_path(params, x0, T, scenario=args.scenario, tau=0.0, shock_regions=shock_regions)

        betas, bases = lsmc_backward(
            params=params, T=T, S=args.S,
            scenario=args.scenario, tau=args.tau,
            seed=args.seed_back, x_ref_path=x_ref,
            shock_regions=shock_regions,
        )

        # -------------------- MULTI-PATH FORWARD: SHOCK INFLUENCE (paired Δ) --------------------
        Npaths = 200
        rows_level = []  # raw outcomes under shocks
        rows_delta = []  # shock effect = (tau) - (0)

        all_ctrl_s, all_state_s = [], []
        all_ctrl_0, all_state_0 = [], []


        capture_draws = set(capture_draws or [])
        captured = {}  # draw_id -> dict with dfs

        for i in range(Npaths):
            seed_i = args.seed_fwd + i

            # (A) shocked run
            traj_s, ctrls_s = lsmc_forward(
                params=params, T=T, betas=betas, bases=bases,
                x_init=x0, scenario=args.scenario, tau=args.tau,
                seed=seed_i, shock_regions=shock_regions,
            )
            df_ctrl_s = controls_to_df(ctrls_s, years)
            df_state_s = states_to_df(traj_s, years)

            # (B) deterministic baseline with SAME seed (tau=0 => all u_t = 1)
            traj_0, ctrls_0 = lsmc_forward(
                params=params, T=T, betas=betas, bases=bases,
                x_init=x0, scenario=args.scenario, tau=0.0,
                seed=seed_i, shock_regions=shock_regions,
            )
            df_ctrl_0 = controls_to_df(ctrls_0, years)
            df_state_0 = states_to_df(traj_0, years)

            if i in capture_draws:
                captured[i] = {
                    "ctrl_shocked": df_ctrl_s,
                    "ctrl_det": df_ctrl_0,
                    "state_shocked": df_state_s,
                    "state_det": df_state_0,
                    "meta": {"seed_fwd": seed_i, "tag": tag, "pool_on": pool_on}
                }

            meta = {
                "path": i,
                "seed_fwd": seed_i,
                "tag": tag,
                "pool_on": (not params.no_pool),
                "scenario": args.scenario,
                "tau": args.tau,
                "shock_scope": ("GLOBAL" if shock_regions is None else ",".join(shock_regions)),
                "eps_dist": params.eps_dist,
                "student_df": params.student_df,
                "match_var1": params.match_var1,
            }

            for df in (df_ctrl_s, df_state_s, df_ctrl_0, df_state_0):
                for k, v in meta.items():
                    df[k] = v

            df_ctrl_s["is_shocked"] = 1
            df_state_s["is_shocked"] = 1
            df_ctrl_0["is_shocked"] = 0
            df_state_0["is_shocked"] = 0

            all_ctrl_s.append(df_ctrl_s)
            all_state_s.append(df_state_s)
            all_ctrl_0.append(df_ctrl_0)
            all_state_0.append(df_state_0)

            # helper: pick year value safely
            def yval(df, year, col):
                v = df.loc[df["year"] == year, col].values
                return float(v[0]) if len(v) else float("nan")

            # -------- levels (under shocks) --------
            lvl = {
                "path": i,
                "seed_fwd": seed_i,
                "U_disc_cum": float(df_ctrl_s["U_disc_cum"].iloc[-1]),
                "Damage_disc_cum": float(df_ctrl_s["Damage_disc_cum"].iloc[-1]),
                "TATM_2100": yval(df_state_s, 2100, "TATM"),
                "MAT_2100": yval(df_state_s, 2100, "MAT"),
            }
            rows_level.append(lvl)

            # -------- shock influence (Δ = shocked - deterministic) --------
            dlt = {
                "path": i,
                "seed_fwd": seed_i,
                "dU_disc_cum": float(df_ctrl_s["U_disc_cum"].iloc[-1] - df_ctrl_0["U_disc_cum"].iloc[-1]),
                "dDamage_disc_cum": float(
                    df_ctrl_s["Damage_disc_cum"].iloc[-1] - df_ctrl_0["Damage_disc_cum"].iloc[-1]),
                "dTATM_2100": yval(df_state_s, 2100, "TATM") - yval(df_state_0, 2100, "TATM"),
                "dMAT_2100": yval(df_state_s, 2100, "MAT") - yval(df_state_0, 2100, "MAT"),
            }
            rows_delta.append(dlt)

        df_mc = pd.DataFrame(rows_level)
        df_delta = pd.DataFrame(rows_delta)

        print("\n[MC LEVELS under shocks]")
        print(df_mc.describe(percentiles=[0.05, 0.5, 0.95]))

        print("\n[MC SHOCK INFLUENCE Δ = shocked(tau) - deterministic(tau=0)]")
        print(df_delta.describe(percentiles=[0.05, 0.5, 0.95]))

        os.makedirs(out_dir, exist_ok=True)
        df_mc.to_csv(pjoin(out_dir, f"mc_levels_{tag}_{TS}.csv"), index=False)
        df_delta.to_csv(pjoin(out_dir, f"mc_delta_{tag}_{TS}.csv"), index=False)

        df_ctrl_paths = pd.concat(all_ctrl_s + all_ctrl_0, ignore_index=True)
        df_state_paths = pd.concat(all_state_s + all_state_0, ignore_index=True)

        df_ctrl_paths.to_csv(pjoin(out_dir, f"mc_controls_paths_{tag}_{TS}.csv"), index=False)
        df_state_paths.to_csv(pjoin(out_dir, f"mc_state_paths_{tag}_{TS}.csv"), index=False)

        print(f"[MC PATHS] saved controls: results/mc_controls_paths_{tag}_{TS}.csv")
        print(f"[MC PATHS] saved states:   results/mc_state_paths_{tag}_{TS}.csv")

        # ---- NEW: shock path diagnostics + impulse responses ----
        plot_shock_paths_mc(df_ctrl_paths, out_dir=out_dir, tag=tag, draw_id=17, dpi=250,
                            pool_start_t=params.pool_start_t)
        plot_impulse_response_mc(df_ctrl_paths, df_state_paths, out_dir=out_dir, tag=tag, draw_id=17, dpi=250,
                                 pool_start_t=params.pool_start_t)

        # -------------------- Representative single forward path (for plots/exports) --------------------
        traj, ctrls = lsmc_forward(
            params=params, T=T, betas=betas, bases=bases,
            x_init=x0, scenario=args.scenario, tau=args.tau,
            seed=args.seed_fwd, shock_regions=shock_regions,
        )

        df_state = states_to_df(traj, years)
        df_ctrl = controls_to_df(ctrls, years)

        df_state.to_csv(pjoin(out_dir, f"lsmc_state_{tag}.csv"), index=False)
        df_ctrl.to_csv(pjoin(out_dir, f"lsmc_controls_{tag}.csv"), index=False)
        df_state.to_csv(pjoin(out_dir, f"lsmc_state_{tag}_{TS}.csv"), index=False)
        df_ctrl.to_csv(pjoin(out_dir, f"lsmc_controls_{tag}_{TS}.csv"), index=False)

        # plots requested
        plot_pool_S(df_ctrl, out_dir=out_dir, tag=tag, pool_start_t=params.pool_start_t)
        plot_econ_global(df_ctrl, out_dir=out_dir, tag=tag, pool_start_t=params.pool_start_t)
        plot_econ_regional(df_ctrl, out_dir=out_dir, tag=tag, pool_start_t=params.pool_start_t)
        plot_phi_regional(df_ctrl, out_dir=out_dir, tag=tag, pool_start_t=params.pool_start_t, dpi=250)

        return df_state, df_ctrl, captured

    CAPTURE = [17]  # or [17, 23] etc

    df_state_on, df_ctrl_on, cap_on = run_once(pool_on=True, tag="POOL_ON_SINGLE", capture_draws=CAPTURE,
                                               out_dir=run_dir)
    df_state_off, df_ctrl_off, cap_off = run_once(pool_on=False, tag="POOL_OFF", capture_draws=CAPTURE, out_dir=run_dir)

    plot_draw_4way(draw_id=17, on_pack=cap_on, off_pack=cap_off, out_dir=run_dir, dpi=600,
                   pool_start_t=args.pool_start_t)
    # --- NEW: compute CEV $ metrics using OFF as baseline ---
    params_for_ce = params_from_cal(cal, alpha_r, prstp=0.03, tstep=5.0, r_goods=None)
    params_for_ce.util = args.util
    params_for_ce.elasmu = 0.95  # matches params_from_cal; keep explicit
    ce = consumption_equivalent_metrics(df_ctrl_off, df_ctrl_on, params_for_ce)

    # compare outputs (utility + discounted cost totals + CE $ welfare)
    sum_on = utility_summary_from_controls(df_ctrl_on, "POOL_ON_SINGLE", ce=ce)
    sum_off = utility_summary_from_controls(df_ctrl_off, "POOL_OFF", ce=ce)
    save_compare_csv(sum_on, sum_off, out_csv=pjoin(run_dir, f"compare_singleperiod_ON_vs_OFF_{TS}.csv"))




if __name__ == "__main__":
    main()
