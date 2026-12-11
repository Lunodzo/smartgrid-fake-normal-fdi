#!/usr/bin/env python3
"""
Illustrative numerical case study for:
  "Adversarial Artificial Intelligence Threats in Smart Energy Grids:
   When Learning Systems Learn from the Attacker"  (Energy Reports, under review)

Illustrates the paper's main arguments with one coherent experiment on the
IEEE 14-bus test system (DC power-flow model):

  Part A  Static attacks: naive vs. classical stealth (a = Hc) vs. fake-normal
          (generative) FDI against a chi-square bad-data detector (BDD) and an
          autoencoder (AE) anomaly detector; plus a detection-envelope sweep
          that illustrates Eqs. (12)-(14).
  Part B  Dynamic attacks: Kalman-filter state estimation with Eqs. (3)-(4);
          abrupt stealth attack vs. a temporally consistent (A-consistent) attack.
  Part C  Cyber-physical loop: corrupted state estimate -> DC optimal power flow
          dispatch -> real physical line overload.

Run:   python3 case_study.py [output_dir]
All randomness is seeded, so the numbers are reproducible.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linprog
from scipy.stats import chi2
from sklearn.mixture import GaussianMixture
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

OUT = sys.argv[1] if len(sys.argv) > 1 else "outputs"
FIG = os.path.join(OUT, "figures")
TAB = os.path.join(OUT, "tables")
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

SEED = 2026
rng = np.random.default_rng(SEED)
BASE = 100.0          # MVA base
SIGMA = 0.01          # measurement noise std, p.u. (= 1 MW)
ALPHA = 0.01          # target false-alarm rate (1 %)

# --------------------------------------------------------------------------
# 1. IEEE 14-bus data (MATPOWER case14): from, to, reactance x (p.u.), tap ratio
# --------------------------------------------------------------------------
BRANCHES = [
    (1, 2, 0.05917, 1.0), (1, 5, 0.22304, 1.0), (2, 3, 0.19797, 1.0),
    (2, 4, 0.17632, 1.0), (2, 5, 0.17388, 1.0), (3, 4, 0.17103, 1.0),
    (4, 5, 0.04211, 1.0), (4, 7, 0.20912, 0.978), (4, 9, 0.55618, 0.969),
    (5, 6, 0.25202, 0.932), (6, 11, 0.19890, 1.0), (6, 12, 0.25581, 1.0),
    (6, 13, 0.13027, 1.0), (7, 8, 0.17615, 1.0), (7, 9, 0.11001, 1.0),
    (9, 10, 0.08450, 1.0), (9, 14, 0.27038, 1.0), (10, 11, 0.19207, 1.0),
    (12, 13, 0.19988, 1.0), (13, 14, 0.34802, 1.0),
]
NB, NL = 14, len(BRANCHES)
LINE_NAMES = [f"{f}-{t}" for f, t, _, _ in BRANCHES]
LOAD_MW = np.array([0, 21.7, 94.2, 47.8, 7.6, 11.2, 0, 0, 29.5, 9.0, 3.5, 6.1, 13.5, 14.9])
LOAD_BUSES = np.where(LOAD_MW > 0)[0]
GEN2_BASE_MW = 40.0   # bus-2 generator in the operating snapshot; bus 1 is the slack

# Incidence and susceptance matrices
Af = np.zeros((NL, NB))
b = np.zeros(NL)
for k, (f, t, x, tap) in enumerate(BRANCHES):
    Af[k, f - 1], Af[k, t - 1] = 1, -1
    b[k] = 1.0 / (x * tap)
Bf = np.diag(b) @ Af                      # branch flow = Bf @ theta
Bbus = Af.T @ np.diag(b) @ Af             # nodal injection = Bbus @ theta
Bf_r, Bbus_r = Bf[:, 1:], Bbus[:, 1:]     # remove slack (bus 1) angle
Bbus_r_inv = np.linalg.inv(Bbus_r[1:, :])  # non-slack rows/cols

# Measurement matrix H: all 20 branch flows + all 14 bus injections (m = 34, n = 13)
H = np.vstack([Bf_r, Bbus_r])
M, N = H.shape
G_WLS = np.linalg.inv(H.T @ H) @ H.T       # WLS with R = sigma^2 I
PTDF = np.hstack([np.zeros((NL, 1)), Bf_r @ Bbus_r_inv])  # flows from injections


def state_from_loads(load_mw, gen2_mw):
    """DC power flow: returns non-slack angles x (rad) for given loads and bus-2 generation."""
    p = -load_mw.copy() / BASE
    p[1] += gen2_mw / BASE
    return Bbus_r_inv @ p[1:]


def validate_with_pandapower():
    """Cross-check the hand-built DC model against pandapower's IEEE 14-bus DC power flow."""
    try:
        import pandapower as pp
        import pandapower.networks as pn
    except Exception as exc:  # pragma: no cover
        return {"status": f"skipped ({exc})"}
    net = pn.case14()
    pp.rundcpp(net)
    ref = {}
    for i, r in net.line.iterrows():
        key = tuple(sorted((int(r.from_bus) + 1, int(r.to_bus) + 1)))
        ref[key] = net.res_line.p_from_mw[i] * (1 if r.from_bus < r.to_bus else -1)
    for i, r in net.trafo.iterrows():
        key = tuple(sorted((int(r.hv_bus) + 1, int(r.lv_bus) + 1)))
        ref[key] = net.res_trafo.p_hv_mw[i] * (1 if r.hv_bus < r.lv_bus else -1)
    load = np.zeros(NB)
    for _, r in net.load.iterrows():
        load[int(r.bus)] += r.p_mw
    gen2 = float(net.gen.p_mw[net.gen.bus == 1].sum())
    x = state_from_loads(load, gen2)
    ours = Bf_r @ x * BASE
    diffs = [abs(ours[k] - ref[tuple(sorted((f, t)))]) for k, (f, t, _, _) in enumerate(BRANCHES)]
    return {"status": "ok", "max_abs_flow_difference_MW": float(max(diffs))}


# --------------------------------------------------------------------------
# 2. Historical operating data (what the defender trains on, and the attacker observes)
# --------------------------------------------------------------------------
LOAD_SPREAD = 0.12   # per-bus load variability around the system-wide level


def sample_operation(n, f_low=0.70, f_high=1.05, spread=LOAD_SPREAD):
    f = rng.uniform(f_low, f_high, n)                         # system-wide load level
    loads = LOAD_MW[None, :] * f[:, None] * (1 + spread * rng.standard_normal((n, NB)))
    loads[:, LOAD_MW == 0] = 0
    gen2 = GEN2_BASE_MW * f
    X = np.array([state_from_loads(loads[i], gen2[i]) for i in range(n)])
    return X, loads, gen2


def measure(X):
    return X @ H.T + SIGMA * rng.standard_normal((X.shape[0], M))


def bdd_stat(Z):
    r = Z - (Z @ G_WLS.T) @ H.T
    return np.sum(r ** 2, axis=1) / SIGMA ** 2


BDD_THR = chi2.ppf(1 - ALPHA, M - N)

X_train, L_train, _ = sample_operation(4000)
Z_train = measure(X_train)
X_val, _, _ = sample_operation(1000)
Z_val = measure(X_val)

scaler = StandardScaler().fit(Z_train)
ae = MLPRegressor(hidden_layer_sizes=(24, 6, 24), activation="tanh", max_iter=3000,
                  random_state=SEED, early_stopping=True, n_iter_no_change=50, tol=1e-6)
ae.fit(scaler.transform(Z_train), scaler.transform(Z_train))


def ae_score(Z):
    s = scaler.transform(Z)
    return np.mean((ae.predict(s) - s) ** 2, axis=1)


AE_THR = np.quantile(ae_score(Z_val), 1 - ALPHA)

# Attacker's generative model of "normal" operation.
# The attacker observes metered loads over time and fits a Gaussian mixture to them, then
# maps synthetic load patterns through the (known) DC power-flow physics to grid states.
gmm = GaussianMixture(n_components=6, covariance_type="full", random_state=SEED).fit(
    L_train[:, LOAD_BUSES])
GMM_LL_FLOOR = np.quantile(gmm.score_samples(L_train[:, LOAD_BUSES]), 0.25)
POOL_L, _ = gmm.sample(60000)
POOL_TOT = POOL_L.sum(axis=1)

TARGET = LINE_NAMES.index("2-4")            # line whose flow the attacker wants to hide
DECEIVE_MW = 15.0                           # desired under-reporting (classical attack)


def states_from_load_matrix(Lsub, gen2):
    """Vectorised DC power flow for many load patterns (rows) with fixed bus-2 generation."""
    P = np.zeros((Lsub.shape[0], NB))
    P[:, LOAD_BUSES] = -Lsub / BASE
    P[:, 1] += gen2 / BASE
    return P[:, 1:] @ Bbus_r_inv.T


def classical_stealth_c(delta_mw):
    """Minimum-norm c that shifts the perceived flow on TARGET by -delta (Liu et al. style)."""
    row = Bf_r[TARGET]
    return -(delta_mw / BASE) * row / (row @ row)


def fake_normal_candidates(load_true, gen2, band=0.03):
    """Plausible synthetic load patterns with exactly the true total load (so the slack
    generator / AGC sees nothing unusual) and the corresponding physically exact states."""
    tot = load_true.sum()
    sel = np.abs(POOL_TOT / tot - 1) <= band
    Lc = POOL_L[sel] * (tot / POOL_TOT[sel])[:, None]
    Lc = Lc[gmm.score_samples(Lc) >= GMM_LL_FLOOR]
    return Lc, states_from_load_matrix(Lc, gen2)


def fake_normal_c(x_true, load_true, gen2):
    """Generative attack: choose the plausible synthetic state that hides the most flow on
    TARGET and inject a = H (x_fake - x_true)."""
    _, Xc = fake_normal_candidates(load_true, gen2)
    hidden = (x_true - Xc) @ Bf_r[TARGET]
    return Xc[np.argmax(hidden)] - x_true


# --------------------------------------------------------------------------
# Part A: static detection
# --------------------------------------------------------------------------
N_TEST = 500
X_test, L_test, G2_test = sample_operation(N_TEST)
Z_clean = measure(X_test)

scen = {}
# A0 no attack
scen["No attack"] = (Z_clean, np.zeros_like(X_test))
# A1 naive random injection on 3 meters, 20 MW std
A1 = np.zeros_like(Z_clean)
for i in range(N_TEST):
    idx = rng.choice(M, 3, replace=False)
    A1[i, idx] = 0.20 * rng.standard_normal(3)
scen["Naive random injection"] = (Z_clean + A1, None)
# A2 classical stealth a = Hc
c2 = classical_stealth_c(DECEIVE_MW)
C2 = np.tile(c2, (N_TEST, 1))
scen["Classical stealth FDI (a = Hc)"] = (Z_clean + C2 @ H.T, C2)
# A3 fake-normal generative FDI
C3 = np.array([fake_normal_c(X_test[i], L_test[i], G2_test[i]) for i in range(N_TEST)])
scen["Fake-normal generative FDI"] = (Z_clean + C3 @ H.T, C3)

rows_a = []
for name, (Z, C) in scen.items():
    a = Z - Z_clean
    xhat = Z @ G_WLS.T
    xhat_clean = Z_clean @ G_WLS.T
    flow_err = (Bf_r[TARGET] @ (xhat - xhat_clean).T) * BASE
    rows_a.append({
        "Scenario": name,
        "Mean ||a||/sigma": float(np.mean(np.linalg.norm(a, axis=1)) / SIGMA),
        "BDD detection (%)": float(100 * np.mean(bdd_stat(Z) > BDD_THR)),
        "AE detection (%)": float(100 * np.mean(ae_score(Z) > AE_THR)),
        "Target-flow error (MW)": float(np.mean(flow_err)),
        "Max state error (deg)": float(np.mean(np.max(np.abs(np.degrees(xhat - xhat_clean)), axis=1))),
    })

# Detection-envelope sweep (Eqs. 12-14)
ratios = np.logspace(-1, 2, 25)
n_s = 300
Xs, Ls, G2s = sample_operation(n_s)
Zs = measure(Xs)
env = {"BDD, unstructured attack": [], "BDD, stealth attack (a = Hc)": [],
       "AE, stealth attack (a = Hc)": [], "AE, fake-normal attack": []}
dirs_u = rng.standard_normal((n_s, M))
dirs_u /= np.linalg.norm(dirs_u, axis=1, keepdims=True)
dirs_c = rng.standard_normal((n_s, N))
dirs_s = dirs_c @ H.T
dirs_s /= np.linalg.norm(dirs_s, axis=1, keepdims=True)
Cfn = np.array([fake_normal_c(Xs[i], Ls[i], G2s[i]) for i in range(n_s)])
Afn = Cfn @ H.T
Afn_unit = Afn / np.linalg.norm(Afn, axis=1, keepdims=True)
for rt in ratios:
    mag = rt * SIGMA
    env["BDD, unstructured attack"].append(np.mean(bdd_stat(Zs + mag * dirs_u) > BDD_THR))
    env["BDD, stealth attack (a = Hc)"].append(np.mean(bdd_stat(Zs + mag * dirs_s) > BDD_THR))
    env["AE, stealth attack (a = Hc)"].append(np.mean(ae_score(Zs + mag * dirs_s) > AE_THR))
fn_ratio = np.linalg.norm(Afn, axis=1) / SIGMA
fn_det = ae_score(Zs + Afn) > AE_THR

# --------------------------------------------------------------------------
# Part B: dynamic state estimation (Kalman filter), Eqs. (3)-(4)
# --------------------------------------------------------------------------
RHO, ETA = 0.95, 0.03          # dL_{t+1} = RHO dL_t + eta; eta ~ 3 % of load (stationary ~10 %)
T, T_ATT = 300, 100
A_dyn = RHO * np.eye(N)
S_eta = np.diag((ETA * LOAD_MW / BASE) ** 2)
# map load-deviation noise to state noise: x = -Bbus_r_inv @ dL (non-slack buses)
Mmap = -Bbus_r_inv
Q = Mmap @ S_eta[1:, 1:] @ Mmap.T
R = SIGMA ** 2 * np.eye(M)
x_bar = state_from_loads(LOAD_MW, GEN2_BASE_MW)

dL = np.zeros(NB)
D_true = np.zeros((T, N))
L_hist = np.zeros((T, NB))                        # true loads (MW) over time
for t in range(T):
    dL = RHO * dL + ETA * LOAD_MW / BASE * rng.standard_normal(NB)
    dL[LOAD_MW == 0] = 0
    D_true[t] = Mmap @ dL[1:]
    L_hist[t] = LOAD_MW + dL * BASE
E_meas = SIGMA * rng.standard_normal((T, M))

# Steady-state innovation covariance S of the (honest) Kalman filter
P_ss = Q.copy()
for _ in range(500):
    P_pred = A_dyn @ P_ss @ A_dyn.T + Q
    S_ss = H @ P_pred @ H.T + R
    K_ss = P_pred @ H.T @ np.linalg.inv(S_ss)
    P_ss = (np.eye(N) - K_ss @ H) @ P_pred
W_info = H.T @ np.linalg.inv(S_ss) @ H
bf = Bf_r[TARGET]
# Per-step push delta. The attacker keeps it load-shaped (delta = Mmap_L u: only real load
# buses change, total load unchanged, so zero-injection buses and the slack look normal) and
# picks the direction that moves the TARGET flow most per unit of Kalman 'surprise'
# (Mahalanobis distance of H delta under S). Normalised so that (H d)^T S^-1 (H d) = 1.
Bm = Mmap[:, LOAD_BUSES - 1]
G_u = Bm.T @ W_info @ Bm
Ccon = np.vstack([bf @ Bm, np.ones(len(LOAD_BUSES))])
Gi_Ct = np.linalg.solve(G_u, Ccon.T)
u = Gi_Ct @ np.linalg.solve(Ccon @ Gi_Ct, np.array([1.0, 0.0]))
d_dir = Bm @ u
d_dir /= np.sqrt(d_dir @ W_info @ d_dir)
HIDDEN_MAIN = 8.0                                 # MW hidden on line 2-4 at the end
UNIT_HIDDEN = abs(bf @ d_dir) / (1 - RHO) * (1 - RHO ** (T - T_ATT)) * BASE
STEP_BUDGET = HIDDEN_MAIN / UNIT_HIDDEN
delta = -STEP_BUDGET * d_dir * np.sign(bf @ d_dir)  # push to under-report the flow
C_consist = np.zeros((T, N))
for t in range(T_ATT, T):                          # c_t = A c_{t-1} + delta  (Eq. 3 form)
    C_consist[t] = A_dyn @ C_consist[t - 1] + delta
c_final = C_consist[-1]
C_abrupt = np.zeros((T, N))                        # classical stealth attack (Liu et al.):
C_abrupt[T_ATT:] = classical_stealth_c(-(bf @ c_final) * BASE)   # same hidden MW, one step


def kalman_run(C):
    d = np.zeros(N)
    P = Q.copy()
    est, nis = np.zeros((T, N)), np.zeros(T)
    for t in range(T):
        z = H @ (D_true[t] + C[t]) + E_meas[t]          # a_t = H c_t
        d_pred = A_dyn @ d
        P_pred = A_dyn @ P @ A_dyn.T + Q
        S = H @ P_pred @ H.T + R
        nu = z - H @ d_pred
        Sinv = np.linalg.inv(S)
        nis[t] = nu @ Sinv @ nu
        K = P_pred @ H.T @ Sinv
        d = d_pred + K @ nu
        P = (np.eye(N) - K @ H) @ P_pred
        est[t] = d
    return est, nis


NIS_THR = chi2.ppf(1 - ALPHA, M)
W = 20
NIS_W_THR = chi2.ppf(1 - ALPHA, M * W)
runs = {"No attack": np.zeros((T, N)), "Abrupt stealth attack": C_abrupt,
        "Temporally consistent attack": C_consist}
res_b, rows_b = {}, []
for name, C in runs.items():
    est, nis = kalman_run(C)
    win = np.convolve(nis, np.ones(W), "valid")          # sum over sliding 20-step window
    true_flow = (Bf_r[TARGET] @ (x_bar + D_true).T) * BASE
    est_flow = (Bf_r[TARGET] @ (x_bar + est).T) * BASE
    res_b[name] = dict(nis=nis, true_flow=true_flow, est_flow=est_flow, est=est,
                       alarm_at_end=bool(win[-1] > NIS_W_THR or nis[-1] > NIS_THR))
    alarms = np.where(nis[T_ATT:] > NIS_THR)[0]
    walarms = np.where(win[T_ATT - W + 1:] > NIS_W_THR)[0]
    bdd_b = [bdd_stat((H @ (x_bar + D_true[t] + C[t]) + E_meas[t])[None])[0] > BDD_THR
             for t in range(T_ATT, T)]
    rows_b.append({
        "Scenario": name,
        "BDD alarms after t0 (%)": float(100 * np.mean(bdd_b)),
        "Kalman NIS alarms after t0 (%)": float(100 * np.mean(nis[T_ATT:] > NIS_THR)),
        "First NIS alarm (steps after t0)": (int(alarms[0]) if len(alarms) else None),
        "Windowed NIS alarms after t0 (%)": float(100 * np.mean(win[T_ATT - W + 1:] > NIS_W_THR)),
        "Hidden flow at end (MW)": float(np.mean((true_flow - est_flow)[-20:])),
    })

# Impact-stealth trade-off: sweep the per-step budget, Monte Carlo over noise realisations
BUDGETS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0]
N_MC = 20
sweep_b = {"Abrupt stealth attack": [], "Temporally consistent attack": []}
hidden_b = []
saved = (D_true.copy(), E_meas.copy())
for bud in BUDGETS:
    dlt = -bud * d_dir * np.sign(bf @ d_dir)
    Cc = np.zeros((T, N))
    for t_ in range(T_ATT, T):
        Cc[t_] = A_dyn @ Cc[t_ - 1] + dlt
    Ca = np.zeros((T, N))
    Ca[T_ATT:] = classical_stealth_c(-(bf @ Cc[-1]) * BASE)
    hidden_b.append(float(-(bf @ Cc[-1]) * BASE))
    rates = {"Abrupt stealth attack": [], "Temporally consistent attack": []}
    for mc in range(N_MC):
        dL = np.zeros(NB)
        for t_ in range(T):
            dL = RHO * dL + ETA * LOAD_MW / BASE * rng.standard_normal(NB)
            dL[LOAD_MW == 0] = 0
            D_true[t_] = Mmap @ dL[1:]
        E_meas[:] = SIGMA * rng.standard_normal((T, M))
        for nm, C in [("Abrupt stealth attack", Ca), ("Temporally consistent attack", Cc)]:
            _, nis_ = kalman_run(C)
            win_ = np.convolve(nis_, np.ones(W), "valid")[T_ATT - W + 1:]
            rates[nm].append(np.mean(win_ > NIS_W_THR))
    for nm in rates:
        sweep_b[nm].append(100 * float(np.mean(rates[nm])))
D_true[:], E_meas[:] = saved

# --------------------------------------------------------------------------
# Part C: cyber-physical loop -> dispatch -> real overload
# --------------------------------------------------------------------------
GEN_BUS = np.array([1, 2, 3, 6, 8]) - 1
GEN_COST = np.array([20.0, 30.0, 40.0, 45.0, 50.0])     # EUR/MWh (illustrative)
GEN_PMAX = np.array([332.0, 140.0, 100.0, 100.0, 100.0])
LIMIT = np.full(NL, 120.0)
LIMIT[LINE_NAMES.index("1-2")] = 150.0
LIMIT[LINE_NAMES.index("2-4")] = 50.0


def dc_opf(load_mw):
    Cg = np.zeros((NB, len(GEN_BUS)))
    Cg[GEN_BUS, range(len(GEN_BUS))] = 1
    Fg = PTDF @ Cg
    f0 = -PTDF @ load_mw
    A_ub = np.vstack([Fg, -Fg])
    b_ub = np.concatenate([LIMIT - f0, LIMIT + f0])
    res = linprog(GEN_COST, A_ub=A_ub, b_ub=b_ub, A_eq=np.ones((1, len(GEN_BUS))),
                  b_eq=[load_mw.sum()], bounds=list(zip(np.zeros(5), GEN_PMAX)), method="highs")
    assert res.success, res.message
    return res.x


def flows(gen, load_mw):
    inj = -load_mw.copy()
    inj[GEN_BUS] += gen
    return PTDF @ inj


# The operator re-dispatches at the end of the Part B horizon, using the Kalman state
# estimate (as an EMS would). Generation is metered, so perceived loads = generation - p_hat.
T_STAR = T - 1
L_true = L_hist[T_STAR]
TARGET_C = TARGET


def perceived_loads_from_state(x_hat):
    p_hat = Bbus_r @ x_hat * BASE
    g = np.zeros(NB)
    g[1] = GEN2_BASE_MW
    g[0] = L_true.sum() - GEN2_BASE_MW
    loads = g - p_hat
    loads[LOAD_MW == 0] = 0
    return loads * (L_true.sum() / loads.sum())


rows_c, C_flows = [], {}
for name in ["No attack", "Abrupt stealth attack", "Temporally consistent attack"]:
    Lp = perceived_loads_from_state(x_bar + res_b[name]["est"][T_STAR])
    g = dc_opf(Lp)
    fp, fr = flows(g, Lp), flows(g, L_true)
    C_flows[name] = {"perceived": fp, "actual": fr}
    rows_c.append({
        "Scenario": name,
        "Alarm at dispatch time": res_b[name]["alarm_at_end"],
        "Perceived flow 2-4 (MW)": float(abs(fp[TARGET_C])),
        "Actual flow 2-4 (MW)": float(abs(fr[TARGET_C])),
        "Actual loading 2-4 (%)": float(100 * abs(fr[TARGET_C]) / LIMIT[TARGET_C]),
        "Dispatch G1/G2/G3/G6/G8 (MW)": "/".join(f"{v:.0f}" for v in g),
        "Dispatch cost (EUR/h)": float(GEN_COST @ g),
    })

# --------------------------------------------------------------------------
# Figures (Okabe-Ito colour-blind-safe palette, 300 dpi PNG + vector PDF)
# --------------------------------------------------------------------------
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8,
                     "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False})
OI = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]
ONE_COL, TWO_COL = 3.54, 7.48     # inches (90 mm / 190 mm, Elsevier widths)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300)
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    plt.close(fig)


# Fig A1: detection rates per scenario
fig, ax = plt.subplots(figsize=(ONE_COL, 2.5))
names = ["No\nattack", "Naive\nrandom", "Classical\nstealth\n(a = Hc)", "Fake-\nnormal\n(generative)"]
xi = np.arange(len(rows_a))
for off, key, col, lab in [(-0.18, "BDD detection (%)", OI[0], "χ² bad-data detector"),
                           (0.18, "AE detection (%)", OI[1], "Autoencoder detector")]:
    vals = [r[key] for r in rows_a]
    bars = ax.bar(xi + off, vals, 0.36, color=col, label=lab)
    for bx, v in zip(bars, vals):
        ax.text(bx.get_x() + bx.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", fontsize=6)
ax.axhline(100 * ALPHA, color="grey", lw=0.8, ls=":")
ax.set_xticks(xi, names)
ax.set_ylabel("Detection rate (%)")
ax.set_ylim(0, 118)
ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.12))
save(fig, "figA1_detection_rates")

# Fig A2: detection envelope
fig, ax = plt.subplots(figsize=(ONE_COL, 2.4))
for (k, v), col, ls in zip(env.items(), OI, ["-", "--", "-.", ":"]):
    if v:
        ax.semilogx(ratios, 100 * np.array(v), color=col, ls=ls, lw=1.3, label=k)
edges = np.logspace(np.log10(fn_ratio.min()), np.log10(fn_ratio.max()), 7)
mids, rates = [], []
for lo, hi in zip(edges[:-1], edges[1:]):
    sel = (fn_ratio >= lo) & (fn_ratio <= hi)
    if sel.sum() >= 10:
        mids.append(np.sqrt(lo * hi))
        rates.append(100 * fn_det[sel].mean())
ax.plot(mids, rates, "D", color=OI[3], ms=4, label="AE, fake-normal attack")
ax.axhline(100 * ALPHA, color="grey", lw=0.8, ls=":")
ax.text(0.11, 4, "false-alarm level", color="grey", fontsize=6)
ax.set_xlabel("Attack magnitude ‖a‖ / σ")
ax.set_ylabel("Detection probability (%)")
ax.set_ylim(-3, 103)
ax.legend(frameon=False, fontsize=6, loc="center left")
save(fig, "figA2_detection_envelope")

# Fig B: Kalman filter
fig, axs = plt.subplots(2, 1, figsize=(TWO_COL, 3.6), sharex=True)
t = np.arange(T)
axs[0].plot(t, res_b["No attack"]["true_flow"], color="black", lw=1.0, label="True flow")
axs[0].plot(t, res_b["Abrupt stealth attack"]["est_flow"], color=OI[1], lw=1.0,
            label="Estimated – abrupt attack")
axs[0].plot(t, res_b["Temporally consistent attack"]["est_flow"], color=OI[0], lw=1.0,
            label="Estimated – temporally consistent attack")
axs[0].axvline(T_ATT, color="grey", ls=":", lw=0.8)
axs[0].set_ylabel("Flow on line 2–4 (MW)")
axs[0].legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
axs[1].semilogy(t, res_b["Abrupt stealth attack"]["nis"], color=OI[1], lw=0.9, label="Abrupt")
axs[1].semilogy(t, res_b["Temporally consistent attack"]["nis"], color=OI[0], lw=0.9,
                label="Temporally consistent")
axs[1].axhline(NIS_THR, color="black", ls="--", lw=0.8, label="Alarm threshold (1 % FAR)")
axs[1].axvline(T_ATT, color="grey", ls=":", lw=0.8)
axs[1].set_ylabel("Kalman innovation test (NIS)")
axs[1].set_xlabel("Time step")
axs[1].legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
save(fig, "figB_kalman_temporal_attack")

# Fig B2: impact-stealth trade-off
fig, ax = plt.subplots(figsize=(ONE_COL, 2.4))
ax.plot(hidden_b, sweep_b["Abrupt stealth attack"], "o-", color=OI[1], ms=3, lw=1.2,
        label="Abrupt stealth attack")
ax.plot(hidden_b, sweep_b["Temporally consistent attack"], "s-", color=OI[0], ms=3, lw=1.2,
        label="Temporally consistent attack")
ax.axhline(100 * ALPHA, color="grey", lw=0.8, ls=":")
ax.set_xlabel("Flow hidden on line 2–4 at steady state (MW)")
ax.set_ylabel("Windowed Kalman alarms (%)")
ax.set_ylim(-3, 103)
ax.legend(frameon=False, loc="center right")
save(fig, "figB2_impact_stealth_tradeoff")

# Fig C: perceived vs actual line loading after dispatch
cons = C_flows["Temporally consistent attack"]
order = np.argsort(-np.abs(cons["actual"]) / LIMIT)[:6]
fig, ax = plt.subplots(figsize=(ONE_COL, 2.4))
xi = np.arange(len(order))
ax.bar(xi - 0.27, 100 * np.abs(C_flows["No attack"]["actual"][order]) / LIMIT[order], 0.27,
       color=OI[2], label="No attack")
ax.bar(xi, 100 * np.abs(cons["perceived"][order]) / LIMIT[order], 0.27, color=OI[0],
       label="Attack: seen by operator")
ax.bar(xi + 0.27, 100 * np.abs(cons["actual"][order]) / LIMIT[order], 0.27, color=OI[1],
       label="Attack: physical reality")
ax.axhline(100, color="black", ls="--", lw=0.8)
ax.set_xticks(xi, [LINE_NAMES[i] for i in order])
ax.set_xlabel("Line")
ax.set_ylabel("Loading (% of limit)")
ax.set_ylim(0, max(130, 100 * np.max(np.abs(cons["actual"][order]) / LIMIT[order]) + 10))
ax.legend(frameon=False, fontsize=6, loc="upper right")
save(fig, "figC_cyber_physical_impact")

# --------------------------------------------------------------------------
# Tables: CSV + LaTeX (booktabs)
# --------------------------------------------------------------------------
def write_table(rows, name, caption, label):
    keys = list(rows[0].keys())
    fmt = lambda v: ("–" if v is None else ("Yes" if v is True else "No" if v is False else
                     f"{v:.1f}" if isinstance(v, float) else str(v)))
    with open(os.path.join(TAB, name + ".csv"), "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(f'"{fmt(r[k])}"' for k in keys) + "\n")
    with open(os.path.join(TAB, name + ".tex"), "w") as f:
        f.write("\\begin{table}[t]\n\\centering\n\\caption{" + caption + "}\n\\label{" + label +
                "}\n\\footnotesize\n\\begin{tabular}{l" + "c" * (len(keys) - 1) + "}\n\\toprule\n")
        hdr = " & ".join(keys).replace("%", "\\%").replace("||a||/sigma", "$\\|\\mathbf{a}\\|/\\sigma$")
        f.write(hdr + " \\\\\n\\midrule\n")
        for r in rows:
            f.write(" & ".join(fmt(r[k]) for k in keys).replace("%", "\\%")
                    .replace("(a = Hc)", "($\\mathbf{a}=\\mathbf{H}\\mathbf{c}$)") + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")


write_table(rows_a, "tableA_static_detection",
            "Detection of static attacks on the IEEE 14-bus system (500 snapshots per scenario, "
            "1\\% false-alarm thresholds).", "tab:case_static")
write_table(rows_b, "tableB_temporal_attacks",
            "Kalman-filter detection of abrupt and temporally consistent stealth attacks "
            "(attack starts at $t_0=100$).", "tab:case_temporal")
write_table(rows_c, "tableC_cyber_physical",
            "Effect of the Part~B attacks on DC-OPF re-dispatch and physical line loading at $t=T$.",
            "tab:case_cps")

summary = {
    "validation_vs_pandapower": validate_with_pandapower(),
    "settings": {"seed": SEED, "sigma_MW": SIGMA * BASE, "m": M, "n": N, "false_alarm_rate": ALPHA,
                 "BDD_threshold": float(BDD_THR), "AE_threshold": float(AE_THR),
                 "NIS_threshold": float(NIS_THR), "target_line": LINE_NAMES[TARGET],
                 "fake_normal_mean_norm_over_sigma": float(np.mean(fn_ratio)),
                 "fake_normal_AE_detection_pct": float(100 * np.mean(fn_det))},
    "partA": rows_a, "partB": rows_b, "partB_sweep": {"budgets": BUDGETS, "hidden_MW": hidden_b, **sweep_b}, "partC": rows_c,
}
with open(os.path.join(OUT, "results_summary.json"), "w") as f:
    json.dump(summary, f, indent=2, default=str)
print(json.dumps(summary, indent=2, default=str))
