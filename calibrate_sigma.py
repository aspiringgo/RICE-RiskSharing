# === calibrate_sigma.py ===
import math

def _t_years(T, tstep):  # 1..T -> [2020, 2025, ...]
    return {t: 2020 + (t-1)*tstep for t in range(1, T+1)}

def _exp_fill_segment(years_seg, sig0, sig1):
    """
    Exponential interpolation between (y0,sig0) and (y1,sig1).
    years_seg includes both endpoints [y0,...,y1] at 5y spacing.
    """
    y0, y1 = years_seg[0], years_seg[-1]
    if y1 == y0:  # degenerate
        return {y0: sig0}
    g = (1.0/(y1 - y0)) * math.log(max(sig1,1e-18)/max(sig0,1e-18))
    return { y: sig0 * math.exp(g*(y - y0)) for y in years_seg }

def calibrate_sigma_paths(
    R, T,                      # regions, horizon
    Y_tril_bau,                # {(r,t): BAU gross output in *trillions* (same units as in model)}
    EIND_targets,              # {(r,t): industrial CO2 targets in *GtCO2/yr*} for certain t (≥2020), includes Enerdata 2025–2040 and SSP 2045–2100 “markers”
    mu_ref=0.0,                # reference mitigation when fitting (paper assumes μ is endogenous later; use μ_ref=0 here)
    sigma_hist_2015=None,      # optional {(r): σ_r,2015}, *GtCO2 per trillion* (fix to historical)
    sigma_hist_2020=None,      # optional {(r): σ_r,2020}, *GtCO2 per trillion* (fix to historical)
    dice_sigma=None,           # optional {t: σ_global_DICE(t)} for t>2100 (same units) to blend toward
    tstep=5,
    ssp_multiplier=1.0         # region-independent multiplier m(SSP) for non-SSP2 scenarios
):
    """
    Returns sigma dict: {(r,t): σ_{r,t}} on the 5-year grid t=1..T.
    Implements:
      (1) σ_{r,t} from EIND targets via σ = EIND / (Ygross * (1-μ_ref))
      (2) Exponential evolution between target years; fix 2015/2020 if provided
      (3) After 2100, convex-combine continuation with DICE global σ (if given)
      (4) Multiply entire path by m(SSP) for non-SSP2 (Eq. 8)
    """
    years = _t_years(T, tstep)
    by_year = {t: years[t] for t in range(1,T+1)}
    sigma = {}  # (r,t) -> value

    # --- build per-region sigma at "knot" years from targets ---
    # Direct (non-circular): σ = EIND_target / (Ygross_BAU * (1 - μ_ref))
    # (units: GtCO2 / trillion PPP)
    knots_per_r = {r: {} for r in R}
    for (r,t), E in EIND_targets.items():
        Y = Y_tril_bau[(r,t)]
        sigma_rt = E / max(Y*(1.0 - mu_ref), 1e-18)
        knots_per_r[r][t] = max(sigma_rt, 1e-18)

    # inject historical fixes if provided
    # map 2015->t_index if you have it on grid; otherwise we store by year and match nearest t
    # here we only pin 2020 because t=1 is 2020 on your grid
    if sigma_hist_2020:
        for r in R:
            if r in sigma_hist_2020:
                knots_per_r[r][1] = float(sigma_hist_2020[r])  # t=1 ↔ 2020

    # --- fill the full 5-year path by exponential segments between available knots ---
    for r in R:
        # ensure we at least have t=1 (2020) either from targets or hist; if not, fall back to direct ratio
        if 1 not in knots_per_r[r]:
            Y2020 = Y_tril_bau[(r,1)]
            E2020 = EIND_targets.get((r,1), None)
            if E2020 is not None:
                knots_per_r[r][1] = max(E2020 / max(Y2020*(1.0 - mu_ref),1e-18), 1e-18)
            else:
                # last resort: infer from next target (copy)
                if len(knots_per_r[r])>0:
                    knots_per_r[r][1] = list(knots_per_r[r].values())[0]
                else:
                    knots_per_r[r][1] = 0.5  # harmless placeholder; replace with data

        knot_ts = sorted(knots_per_r[r].keys())  # e.g., [1,2,5,9,...] (t indices)
        # 1) fill each interior segment by exponential path in *years*
        for i in range(len(knot_ts)-1):
            t0, t1 = knot_ts[i], knot_ts[i+1]
            y0, y1 = by_year[t0], by_year[t1]
            seg_years = list(range(y0, y1+1, tstep))
            seg = _exp_fill_segment(seg_years, knots_per_r[r][t0], knots_per_r[r][t1])
            for y, val in seg.items():
                # back to t index
                tidx = 1 + (y - 2020)//tstep
                sigma[(r, tidx)] = val

        # 2) before first knot: hold exp trend backward using first two points if available, else flat
        t_first = knot_ts[0]; y_first = by_year[t_first]; sig_first = knots_per_r[r][t_first]
        if len(knot_ts) >= 2:
            t_next = knot_ts[1]; y_next = by_year[t_next]; sig_next = knots_per_r[r][t_next]
            g_back = (1.0/(y_next - y_first)) * math.log(max(sig_next,1e-18)/max(sig_first,1e-18))
        else:
            g_back = 0.0
        for t in range(1, t_first):
            y = by_year[t]
            sigma[(r,t)] = sig_first * math.exp(g_back*(y - y_first))

        # 3) after last knot through 2100: continue last exponential trend
        t_last = knot_ts[-1]; y_last = by_year[t_last]; sig_last = knots_per_r[r][t_last]
        if len(knot_ts) >= 2:
            t_prev = knot_ts[-2]; y_prev = by_year[t_prev]; sig_prev = knots_per_r[r][t_prev]
            g_fwd = (1.0/(y_last - y_prev)) * math.log(max(sig_last,1e-18)/max(sig_prev,1e-18))
        else:
            g_fwd = 0.0
        for t in range(t_last, T+1):
            y = by_year[t]
            sigma[(r,t)] = sig_last * math.exp(g_fwd*(y - y_last))

    # --- (7) Blend toward DICE global σ after 2100 (convex combination) ---
    # If you pass dice_sigma as {t: sigma_global}, we blend gradually from 2105 onward.
    if dice_sigma:
        for t in range(1, T+1):
            y = by_year[t]
            if y > 2100:
                # weight grows linearly to 1 by +50 years; adjust if you prefer
                w = min((y - 2100)/50.0, 1.0)
                sig_dice = dice_sigma.get(t, None)
                # If no DICE point for this t, skip blending
                if sig_dice is None:
                    continue
                for r in R:
                    # "continuation" piece is whatever we already computed above (sigma[(r,t)])
                    cont = sigma[(r,t)]
                    sigma[(r,t)] = (1.0 - w)*cont + w*sig_dice

    # --- (8) Non-SSP2 scenarios: apply region-independent multiplier m(SSP) ---
    if ssp_multiplier != 1.0:
        for key in sigma.keys():
            sigma[key] *= ssp_multiplier

    return sigma
