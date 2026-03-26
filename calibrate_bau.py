# === calibrate_bau.py ===
from math import pow

def calibrate_bau_inputs(
    R, T,
    L_bil,            # {(r,t): population in billions}
    Y_tril_bau,       # {(r,t): BAU GDP (trillion 2005$ PPP)}
    S_share=None,     # {(r,t): saving rate}, optional; else defaults by region
    K0_tril=None,     # {r: K_2020 in trillion 2005$ PPP}, optional
    ky_ratio=None,    # {r: K/Y ratio at 2020}, used iff K0_tril is None
    delta_k=0.05,     # annual depreciation
    tstep=5,          # years per step
    alpha_r=None      # {r: capital share gamma_r}; defaults to 0.30 if missing
):
    """
    Returns dicts for model indexing t=1..T:
      L[(r,t)], S[(r,t)], K0[r], TFP[(r,t)], alpha_r
    BAU reproduction: with damages off and mu=0, Cobb-Douglas hits Y_tril_bau exactly.
    """
    years = {t: 2020 + (t-1)*tstep for t in range(1, T+1)}

    # --- defaults ---
    if S_share is None:
        # conservative regional saving shares; feel free to pass your own
        default_S0 = {'USA':0.23,'EUR':0.23,'JAP':0.23,'RUS':0.25,'CHI':0.36,'ROW':0.24}
        S_share = {(r,t): default_S0.get(r,0.25) for r in R for t in range(1,T+1)}

    if K0_tril is None:
        if ky_ratio is None:
            ky_ratio = {'USA':3.2,'EUR':3.2,'JAP':3.2,'RUS':3.0,'CHI':3.8,'ROW':2.8}
        K0_tril = {r: ky_ratio.get(r,3.0) * Y_tril_bau[(r,1)] for r in R}

    if alpha_r is None:
        alpha_r = {}
    # fill missing regions with 0.30
    alpha_r = {r: float(alpha_r.get(r, 0.30)) for r in R}

    # --- 1) K path (I = S*Y; K_{t+1} = (1-δ)^Δt K_t + Δt*I) ---
    K_tril = {(r,1): K0_tril[r] for r in R}
    surv = pow(1.0 - delta_k, tstep)
    for t in range(1, T):
        for r in R:
            I = S_share[(r,t)] * Y_tril_bau[(r,t)]
            K_tril[(r,t+1)] = surv * K_tril[(r,t)] + tstep * I

    # --- 2) TFP so that Y^BAU = A * K^gamma_r * L^(1-gamma_r) ---
    TFP = {}
    for r in R:
        ar = alpha_r[r]
        one_minus = 1.0 - ar
        for t in range(1, T+1):
            K = max(K_tril[(r,t)], 1e-12)
            L = max(L_bil[(r,t)], 1e-12)
            denom = (K**ar) * (L**one_minus)
            TFP[(r,t)] = Y_tril_bau[(r,t)] / max(denom, 1e-12)

    # package
    out = {
        'L': L_bil,
        'S': S_share,
        'K0': K0_tril,
        'TFP': TFP,
        'alpha_r': alpha_r,
        'K_path': K_tril,   # optional, handy for checks
    }
    return out
