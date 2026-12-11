# %% [markdown]
# # When is it worth waiting for data? A vaccination game and the value of surveillance information
#
# A health authority must decide how hard to push seasonal influenza vaccination (a doctor-recommendation
# campaign) before it knows how fast this season's epidemic will grow. Individuals then decide for themselves
# whether to vaccinate, and they free-ride when others are protected. Waiting a few weeks for surveillance data
# reveals the growth rate, but the epidemic keeps spreading meanwhile. This notebook asks:
#
# 1. **Game.** How far does individual (equilibrium) vaccination fall short of the social optimum, using a
#    behavioural response estimated from a real survey (Flu Shot Learning, about 26,000 US respondents)?
# 2. **Value of information.** How much is perfect knowledge of R worth to the authority (EVPI), and how much
#    is the information from w weeks of surveillance worth once the cost of delay is counted?
# 3. **Real seasons.** With a prior over R built from early growth rates of real influenza seasons
#    (WHO FluNet), does "wait, then decide" beat "act now" season by season (leave-one-season-out)?
#
# Inputs (add both with *Add Input* on Kaggle): the **Flu Shot Learning** dataset and **Weekly Influenza
# Reports by Country (WHO FluNet)**. If either is missing, the notebook falls back to clearly labelled
# literature-based assumptions so it still runs, and says so in RESULTS.md.
# Runs on CPU in a few minutes; a GPU is not used.

# %%
import os, glob, json, time, math, zipfile, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde, norm
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings("ignore")

SEED = 2026
rng = np.random.default_rng(SEED)
OUT = "/kaggle/working/egvoi_run" if os.path.isdir("/kaggle/working") else "egvoi_run"
INPUT = "/kaggle/input" if os.path.isdir("/kaggle/input") else "data"
os.makedirs(f"{OUT}/figures", exist_ok=True)
T_START = time.time()
open(f"{OUT}/log.txt", "w").close()
def log(msg):
    line = f"[{time.time()-T_START:7.1f}s] {msg}"
    print(line, flush=True)
    with open(f"{OUT}/log.txt", "a") as fh: fh.write(line + "\n")
FALLBACKS = []

# Base assumptions (varied in the sensitivity analysis at the end)
BASE = dict(
    D_INF=3.0,           # infectious period of influenza, days
    EFF=0.5,             # vaccine efficacy against infection
    R_REF=None,          # R of the season the survey respondents lived through: set to the median of the FluNet prior
    LAMBDA=1.0,          # change in perceived-risk score (1-5 scale) per e-fold change in (risk + PI_FLOOR)
    PI_FLOOR=0.01,       # people never perceive their infection risk as much below about 1%
    COST_VACC=0.10,      # societal cost of one vaccination, relative to one infection
    COST_CAMPAIGN=0.02,  # cost of reaching one extra person with a recommendation, relative to one infection
)
I_SEED = 5e-4            # infectious fraction when the season is detected (decision clock starts)
W_FIT = 4                # weeks used to estimate a season's early growth rate
WAITS = [0, 2, 3, 4, 5, 6]
A_GRID = np.linspace(0, 1, 21)        # campaign intensity: share of the not-yet-recommended population reached
P_GRID = np.linspace(0, 1, 1001)      # vaccination coverage
R_GRID = np.linspace(1.01, 2.8, 140)  # reproduction number without this season's vaccination

files = sorted(p for p in glob.glob(f"{INPUT}/**/*", recursive=True) if os.path.isfile(p))
log(f"output -> {OUT}; {len(files)} input files found")
for p in files[:40]: log(f"  input: {p}")

# %% [markdown]
# ## 1. Survey: how vaccination responds to perceived risk and to a doctor's recommendation

# %%
FEATS = ["opinion_seas_risk", "opinion_seas_vacc_effective", "opinion_seas_sick_from_vacc", "age65", "doctor_recc_seasonal"]
feat_f = [p for p in files if "training_set_features" in os.path.basename(p).lower()]
lab_f = [p for p in files if "training_set_labels" in os.path.basename(p).lower()]
if feat_f and lab_f:
    sv = pd.read_csv(feat_f[0]).merge(pd.read_csv(lab_f[0]), on="respondent_id")
    sv["age65"] = (sv["age_group"].astype(str).str.startswith("65")).astype(float)
    sv = sv.dropna(subset=FEATS + ["seasonal_vaccine"]).reset_index(drop=True)
    SURVEY_SRC = f"Flu Shot Learning survey ({len(sv):,} complete respondents)"
else:
    FALLBACKS.append("Flu Shot Learning files not found: synthetic survey from assumed coefficients")
    n = 20000
    sv = pd.DataFrame({"opinion_seas_risk": rng.integers(1, 6, n), "opinion_seas_vacc_effective": rng.integers(1, 6, n),
                       "opinion_seas_sick_from_vacc": rng.integers(1, 6, n), "age65": rng.random(n) < .2,
                       "doctor_recc_seasonal": rng.random(n) < .33}).astype(float)
    lin = -4 + .6*sv.opinion_seas_risk + .6*sv.opinion_seas_vacc_effective - .1*sv.opinion_seas_sick_from_vacc + 1.*sv.age65 + 1.5*sv.doctor_recc_seasonal
    sv["seasonal_vaccine"] = (rng.random(n) < 1/(1+np.exp(-lin))).astype(float)
    SURVEY_SRC = "SYNTHETIC survey (fallback)"
log(SURVEY_SRC)

X = sv[FEATS].to_numpy(float); yv = sv["seasonal_vaccine"].to_numpy(float)
def fit_logit(X, y):
    m = LogisticRegression(C=1e6, max_iter=2000).fit(X, y)
    return m.intercept_[0], m.coef_[0]
b0, b = fit_logit(X, yv)
boot = []
for _ in range(100):
    i = rng.integers(0, len(yv), len(yv)); boot.append(fit_logit(X[i], yv[i])[1])
boot = np.array(boot)
OR = {f: dict(OR=float(np.exp(b[j])), lo=float(np.exp(np.quantile(boot[:, j], .025))), hi=float(np.exp(np.quantile(boot[:, j], .975))))
      for j, f in enumerate(FEATS)}
for f, v in OR.items(): log(f"odds ratio {f:30s} {v['OR']:.2f} [{v['lo']:.2f}, {v['hi']:.2f}]")
J_RISK, J_DOC = FEATS.index("opinion_seas_risk"), FEATS.index("doctor_recc_seasonal")
P_OBS = float(yv.mean()); Q0 = float(sv["doctor_recc_seasonal"].mean())
log(f"observed seasonal vaccination {P_OBS:.3f}; share with a doctor's recommendation {Q0:.3f}")

# Population vaccination coverage as a function of a shift `delta` in everyone's perceived-risk score,
# averaged over the real respondents (their own covariates), with or without a doctor's recommendation.
lin_nodoc = b0 + np.delete(X, J_DOC, 1) @ np.delete(b, J_DOC)
DELTA_GRID = np.linspace(-8, 8, 801)
sig = lambda z: 1 / (1 + np.exp(-z))
COV0 = np.array([sig(lin_nodoc + b[J_RISK]*d).mean() for d in DELTA_GRID])
COV1 = np.array([sig(lin_nodoc + b[J_RISK]*d + b[J_DOC]).mean() for d in DELTA_GRID])
def coverage(delta, q):
    return q*np.interp(delta, DELTA_GRID, COV1) + (1 - q)*np.interp(delta, DELTA_GRID, COV0)

# %% [markdown]
# ## 2. Epidemic model and the vaccination game
# SIR final size with a share `p` vaccinated (efficacy EFF). An unvaccinated person's infection risk is
# pi(p) = 1 - exp(-R x), where x is the final attack rate. People's perceived risk shifts with the actual risk,
# coverage follows the survey-estimated response, and the **behavioural equilibrium** is the coverage at which
# the response to the risk that coverage leaves is that same coverage (a logit / quantal-response equilibrium).
# The **social optimum** minimises vaccination cost plus infections.

# %%
def final_size(s0, R, iters=600):
    x = np.array(s0, dtype=float) * np.ones_like(R, dtype=float)
    for _ in range(iters): x = s0 * (1 - np.exp(-R * x))
    return x

def sir_until(R, days, D, S0, i0=I_SEED, dt=0.1):
    """Deterministic SIR (fractions) from S0 susceptible and i0 infectious, for `days` days; vectorised over R."""
    beta, gamma = R / D, 1 / D
    S = np.array(S0, dtype=float) * np.ones_like(R); I = np.full_like(R, i0)
    f = lambda S, I: (-beta*S*I, beta*S*I - gamma*I)
    for _ in range(int(round(days / dt))):
        a1, b1 = f(S, I); a2, b2 = f(S+.5*dt*a1, I+.5*dt*b1); a3, b3 = f(S+.5*dt*a2, I+.5*dt*b2); a4, b4 = f(S+dt*a3, I+dt*b3)
        S = S + dt/6*(a1+2*a2+2*a3+a4); I = I + dt/6*(b1+2*b2+2*b3+b4)
    return S, I

def attack_after(S_w, I_w, frac, R, eff, V0, iters=600):
    """Total share ever infected when, at state (S_w, I_w), a fraction `frac` of the not-yet-vaccinated
    population is vaccinated. V0 = share already immune from vaccination at the start of the season."""
    Sv = S_w * (1 - eff*frac); Vx = S_w * eff * frac; Sinf = np.zeros_like(Sv)
    for _ in range(iters): Sinf = Sv * np.exp(-R * (Sv + I_w - Sinf))
    return 1 - Sinf - Vx - V0

def analyse(cfg, prior=None):
    """Equilibria, social optimum and the cost table C[w, a, R] for one set of assumptions."""
    D, EFF = cfg["D_INF"], cfg["EFF"]
    x_ref = final_size(1 - EFF*P_OBS, np.array(cfg["R_REF"]))
    pi_ref = max(1 - math.exp(-cfg["R_REF"] * float(x_ref)), 1e-4)
    Xp = final_size(1 - EFF*P_GRID[:, None], R_GRID[None, :])                  # (P, R)
    PI = 1 - np.exp(-R_GRID[None, :] * Xp)
    delta = cfg["LAMBDA"] * np.log((PI + cfg["PI_FLOOR"]) / (pi_ref + cfg["PI_FLOOR"]))
    p_eq = np.zeros((len(A_GRID), len(R_GRID)))
    for ia, a in enumerate(A_GRID):
        q = Q0 + a*(1 - Q0)
        G = coverage(delta, q) - P_GRID[:, None]                               # decreasing in p
        i = np.argmax(G <= 0, axis=0); i = np.maximum(i, 1)
        g0, g1 = G[i-1, np.arange(len(R_GRID))], G[i, np.arange(len(R_GRID))]
        p_eq[ia] = P_GRID[i-1] + (P_GRID[i] - P_GRID[i-1]) * g0 / (g0 - g1)
    soc = cfg["COST_VACC"]*P_GRID[:, None] + Xp
    p_opt = P_GRID[soc.argmin(0)]
    # Baseline vaccination (no campaign) happens before the season in any case; only the EXTRA coverage
    # produced by a campaign is delayed when the authority waits w weeks before launching it.
    p0 = p_eq[0]; V0 = EFF * p0 * (1 - I_SEED); S0 = (1 - I_SEED) * (1 - EFF*p0)
    frac = np.clip((p_eq - p0[None, :]) / (1 - p0[None, :]), 0, 1)
    C = np.zeros((len(WAITS), len(A_GRID), len(R_GRID)))
    for iw, w in enumerate(WAITS):
        S_w, I_w = sir_until(R_GRID, 7*w, D, S0)
        C[iw] = (cfg["COST_VACC"]*p_eq + attack_after(S_w[None, :], I_w[None, :], frac, R_GRID[None, :], EFF, V0[None, :])
                 + cfg["COST_CAMPAIGN"]*A_GRID[:, None]*(1 - Q0))
    x_eq = C[0] - cfg["COST_VACC"]*p_eq - cfg["COST_CAMPAIGN"]*A_GRID[:, None]*(1 - Q0)
    return dict(p_eq=p_eq, p_opt=p_opt, C=C, x_opt=Xp[soc.argmin(0), np.arange(len(R_GRID))], x_eq0=x_eq[0], x_eqfull=x_eq[-1])


# %% [markdown]
# ## 3. Real seasons: early growth rates from WHO FluNet -> prior over R

# %%
def load_flunet(files):
    skip = ("training_set", "test_set", "submission")
    for p in [f for f in files if f.lower().endswith(".csv") and not any(s in f.lower() for s in skip)]:
        try: df = pd.read_csv(p, low_memory=False)
        except Exception: continue
        cols = {c.lower().strip(): c for c in df.columns}
        ctry = next((cols[c] for c in cols if "country" in c), None)
        if ctry is None: continue
        cnt = next((cols[c] for c in ["all_inf", "all_inf2", "inf_all", "total_inf", "total", "inf_a"] if c in cols), None)
        if cnt is None:
            num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and "inf" in c.lower()]
            cnt = num[0] if num else None
        if cnt is None: continue
        date = None
        for c in cols:
            if c in ("sdate", "edate", "iso_sdate", "date", "week_start_date") or "date" in c:
                d = pd.to_datetime(df[cols[c]], errors="coerce")
                if d.notna().mean() > .8: date = d; break
        if date is None and "year" in cols and "week" in cols:
            yy = pd.to_numeric(df[cols["year"]], errors="coerce"); ww = pd.to_numeric(df[cols["week"]], errors="coerce")
            ok = yy.between(1900, 2100) & ww.between(1, 53)
            jan4 = pd.to_datetime(pd.DataFrame({"year": yy.where(ok, 2000).astype(int), "month": 1, "day": 4}))
            date = jan4 - pd.to_timedelta(jan4.dt.weekday, unit="D") + pd.to_timedelta((ww.where(ok, 1) - 1) * 7, unit="D")
            date = date.where(ok)                                           # Monday of ISO week `ww` of year `yy`
        if date is None: continue
        out = pd.DataFrame({"country": df[ctry].astype(str), "date": date, "y": pd.to_numeric(df[cnt], errors="coerce")}).dropna()
        if len(out) > 1000:
            log(f"FluNet-style data: {p} (country={ctry}, count={cnt}, {len(out):,} rows, {out.country.nunique()} countries)")
            return out
    return None

def season_growth(fl):
    rows = []
    for c, g in fl.groupby("country"):
        s = g.groupby("date")["y"].sum().sort_index()
        s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="7D"), method="nearest", tolerance=pd.Timedelta("3D"))
        v = s.to_numpy(float); sm = pd.Series(v).fillna(0).rolling(3, center=True, min_periods=1).mean().to_numpy()
        peaks, _ = find_peaks(sm, height=50, distance=26)
        for pk in peaks:
            lo = max(0, pk - 20); below = np.where(sm[lo:pk] < 0.1*sm[pk])[0]
            if len(below) == 0: continue
            st = lo + below[-1] + 1; win = v[st:st + W_FIT]
            if st + W_FIT > pk + 1 or len(win) < W_FIT or not np.all(np.isfinite(win)) or np.any(win < 5): continue
            t = np.arange(W_FIT); ly = np.log(win); sl, ic = np.polyfit(t, ly, 1)
            if 0 < sl < 2:
                rows.append(dict(country=c, start=str(s.index[st].date()), growth=sl,
                                 resid_sd=float(np.std(ly - (ic + sl*t), ddof=2)), peak=float(sm[pk])))
    return pd.DataFrame(rows)

fl = load_flunet(files)
seasons = season_growth(fl) if fl is not None else pd.DataFrame()
if len(seasons) >= 20:
    PRIOR_SRC = f"WHO FluNet: {len(seasons)} seasons from {seasons.country.nunique()} countries"
    SIG = float(np.median(seasons.resid_sd))
else:
    FALLBACKS.append("FluNet data not found or too few seasons: R drawn from a literature-based prior (median 1.28)")
    PRIOR_SRC = "FALLBACK literature prior (seasonal influenza R median 1.28)"
    Rs = np.exp(rng.normal(np.log(1.28), 0.08, 300)); SIG = 0.25
    seasons = pd.DataFrame(dict(country="synthetic", start="", growth=7*(Rs - 1)/BASE["D_INF"], resid_sd=SIG, peak=np.nan))
# Early growth is observed AFTER the autumn's vaccinations, so it gives an effective R. The model's R is the
# reproduction number without this season's vaccination: R = R_eff / (1 - EFF * observed coverage).
seasons["R_eff"] = 1 + seasons["growth"] / 7 * BASE["D_INF"]
def to_R(R_eff, eff): return R_eff / (1 - eff * P_OBS)
seasons["R"] = to_R(seasons["R_eff"], BASE["EFF"])
seasons = seasons[(seasons.R > R_GRID[0]) & (seasons.R < R_GRID[-1])].reset_index(drop=True)
log(f"{PRIOR_SRC}; effective R median {seasons.R_eff.median():.2f}; R without vaccination median {seasons.R.median():.2f} "
    f"(IQR {seasons.R.quantile(.25):.2f}-{seasons.R.quantile(.75):.2f}); log-count noise SD {SIG:.3f}")

def kde_prior(r):
    d = gaussian_kde(r)(R_GRID); return d / d.sum()
PRIOR = kde_prior(seasons.R.to_numpy())
BASE["R_REF"] = float(seasons.R.median())

base = analyse(BASE)
ir_med = int(np.abs(R_GRID - seasons.R.median()).argmin())
log(f"game at median R {R_GRID[ir_med]:.2f}: equilibrium coverage {base['p_eq'][0, ir_med]:.3f} (full campaign "
    f"{base['p_eq'][-1, ir_med]:.3f}), social optimum {base['p_opt'][ir_med]:.3f}")

# %% [markdown]
# ## 4. Value of information: act now, or wait w weeks for surveillance?
# Waiting w weeks gives an estimate of the weekly growth rate g = 7 (R - 1) / D with standard error
# SIG / sqrt(sum (t - mean t)^2) over w weekly points. The authority then picks the campaign that minimises
# posterior expected cost, but vaccination starts w weeks later, after w weeks of unmitigated spread.

# %%
def g_of_R(R, D, eff=None):
    """Weekly growth seen by surveillance: driven by the effective R after baseline vaccination."""
    eff = BASE["EFF"] if eff is None else eff
    return 7 * (R * (1 - eff * P_OBS) - 1) / D
def obs_sd(w): t = np.arange(w); return SIG / math.sqrt(((t - t.mean())**2).sum())

def decision_values(C, prior, D, eff=None):
    out = {}
    E_now = (C[0] @ prior); a_now = int(E_now.argmin()); out["E_now"] = float(E_now.min()); out["a_now"] = float(A_GRID[a_now])
    out["EVPI"] = float(out["E_now"] - (C[0].min(0) * prior).sum())
    g = g_of_R(R_GRID, D, eff)
    for iw, w in enumerate(WAITS):
        if w == 0: out[w] = dict(E=out["E_now"], E_nodelay=out["E_now"]); continue
        s = obs_sd(w); gh = np.linspace(g.min() - 5*s, g.max() + 5*s, 800)
        joint = norm.pdf(gh[:, None], g[None, :], s) * prior[None, :]
        pj = joint.sum(1); pj /= pj.sum(); post = joint / joint.sum(1, keepdims=True)
        E_w = (pj * (post @ C[iw].T).min(1)).sum(); E_nd = (pj * (post @ C[0].T).min(1)).sum()
        out[w] = dict(E=float(E_w), E_nodelay=float(E_nd))
    # wait only if it lowers expected cost by more than numerical noise; ties go to acting now
    best = min(WAITS, key=lambda w: out[w]["E"])
    out["best_wait"] = int(best) if out[best]["E"] < out["E_now"] - 1e-6 else 0
    return out

DV = decision_values(base["C"], PRIOR, BASE["D_INF"])
per1000 = lambda v: 1000 * v
log(f"act now: campaign {DV['a_now']:.2f}, expected cost {per1000(DV['E_now']):.1f} infection-equivalents per 1,000 people; "
    f"EVPI {per1000(DV['EVPI']):.2f} per 1,000")
for w in WAITS[1:]:
    log(f"wait {w} weeks: value of information {per1000(DV['E_now']-DV[w]['E_nodelay']):.2f}, cost of delay "
        f"{per1000(DV[w]['E']-DV[w]['E_nodelay']):.2f}, net {per1000(DV['E_now']-DV[w]['E']):+.2f} per 1,000")
log(f"best waiting time: {DV['best_wait']} weeks")

# %% [markdown]
# ## 5. Leave-one-season-out on real seasons
# For each real season, the prior is built from all the other seasons; "act now" and "wait the prior-optimal
# number of weeks" are applied, the surveillance estimate is drawn around that season's own growth rate, and the
# realised cost is computed under that season's R.

# %%
def loso(seasons, C, D, n_obs=100):
    rows = []; Rv = seasons.R.to_numpy(); g = g_of_R(R_GRID, D)
    for i in range(len(Rv)):
        pr = kde_prior(np.delete(Rv, i)); dv = decision_values(C, pr, D)
        ir = int(np.abs(R_GRID - Rv[i]).argmin()); a0 = int(np.abs(A_GRID - dv["a_now"]).argmin())
        cost_now = C[0, a0, ir]; w = dv["best_wait"]; iw = WAITS.index(w)
        if w == 0: cost_wait = cost_now
        else:
            gh = g[ir] + obs_sd(w) * rng.standard_normal(n_obs)
            post = norm.pdf(gh[:, None], g[None, :], obs_sd(w)) * pr[None, :]; post /= post.sum(1, keepdims=True)
            a = (post @ C[iw].T).argmin(1); cost_wait = C[iw, a, ir].mean()
        rows.append(dict(R=Rv[i], wait=w, cost_now=cost_now, cost_wait=cost_wait, cost_oracle=C[0, :, ir].min()))
    return pd.DataFrame(rows)

LS = loso(seasons, base["C"], BASE["D_INF"])
LS_SUM = dict(n=len(LS), mean_now=per1000(LS.cost_now.mean()), mean_wait=per1000(LS.cost_wait.mean()),
              mean_oracle=per1000(LS.cost_oracle.mean()), share_wait_better=float((LS.cost_wait < LS.cost_now - 1e-9).mean()),
              share_wait_worse=float((LS.cost_wait > LS.cost_now + 1e-9).mean()), waits={int(k): int(v) for k, v in LS.wait.value_counts().items()})
log(f"leave-one-season-out ({LS_SUM['n']} seasons): act now {LS_SUM['mean_now']:.1f}, wait {LS_SUM['mean_wait']:.1f}, "
    f"oracle {LS_SUM['mean_oracle']:.1f} per 1,000; waiting better in {LS_SUM['share_wait_better']:.0%}, worse in {LS_SUM['share_wait_worse']:.0%}")

# %% [markdown]
# ## 6. Sensitivity to the main assumptions

# %%
SENS = []
for name, change in [("base", {}), ("vaccine cost 0.05", {"COST_VACC": .05}), ("vaccine cost 0.20", {"COST_VACC": .20}),
                     ("risk response 0.5", {"LAMBDA": .5}), ("risk response 2", {"LAMBDA": 2.}),
                     ("efficacy 0.4", {"EFF": .4}), ("efficacy 0.6", {"EFF": .6}), ("campaign cost 0.05", {"COST_CAMPAIGN": .05})]:
    cfg = BASE | change; pr = PRIOR
    if "EFF" in change:
        Rv = to_R(seasons.R_eff, cfg["EFF"]).to_numpy(); Rv = Rv[(Rv > R_GRID[0]) & (Rv < R_GRID[-1])]
        pr = kde_prior(Rv); cfg["R_REF"] = float(np.median(Rv))
    res = base if not change else analyse(cfg); dv = DV if not change else decision_values(res["C"], pr, cfg["D_INF"], cfg["EFF"])
    ir = int(np.abs(R_GRID - seasons.R.median()).argmin())
    SENS.append(dict(setting=name, eq_cov=float(res["p_eq"][0, ir]), opt_cov=float(res["p_opt"][ir]), campaign_now=dv["a_now"],
                     EVPI=per1000(dv["EVPI"]), best_wait=dv["best_wait"], net_wait=per1000(dv["E_now"] - dv[dv["best_wait"]]["E"])))
    log(f"sensitivity {name:20s}: eq {SENS[-1]['eq_cov']:.2f} vs opt {SENS[-1]['opt_cov']:.2f} at median R; EVPI {SENS[-1]['EVPI']:.2f}; best wait {dv['best_wait']}")

# %% [markdown]
# ## 6b. When does information about R matter? Sweep over the campaign's cost
# Information has value only if the best decision would change with R. With a cheap campaign, running it at
# full strength is best for every plausible R, so EVPI is zero. This sweep finds the range of campaign costs
# where the optimal campaign depends on R, and repeats the leave-one-season-out test at the cost where
# information is worth most.

# %%
CAMP_COSTS = np.round(np.geomspace(0.02, 2.0, 25), 4)
SWEEP = []
def with_campaign_cost(C, k): return C + (k - BASE["COST_CAMPAIGN"]) * A_GRID[None, :, None] * (1 - Q0)
for k in CAMP_COSTS:
    dv = decision_values(with_campaign_cost(base["C"], k), PRIOR, BASE["D_INF"]); bw = dv["best_wait"]
    SWEEP.append(dict(cost=float(k), a_now=dv["a_now"], EVPI=per1000(dv["EVPI"]), best_wait=bw,
                      net_best=per1000(dv["E_now"] - dv[bw]["E"]),
                      voi={w: per1000(dv["E_now"] - dv[w]["E_nodelay"]) for w in WAITS[1:]},
                      delay={w: per1000(dv[w]["E"] - dv[w]["E_nodelay"]) for w in WAITS[1:]}))
    log(f"campaign cost {k:6.3f}: act-now campaign {dv['a_now']:.2f}, EVPI {SWEEP[-1]['EVPI']:.2f}, best wait {bw}, "
        f"net value {SWEEP[-1]['net_best']:+.2f} per 1,000")
K_STAR = max(SWEEP, key=lambda s: s["EVPI"])["cost"]
C_STAR = with_campaign_cost(base["C"], K_STAR)
DV_STAR = decision_values(C_STAR, PRIOR, BASE["D_INF"])
A_KNOWN = A_GRID[C_STAR[0].argmin(0)]                      # optimal campaign if R were known
LS2 = loso(seasons, C_STAR, BASE["D_INF"])
LS2_SUM = dict(cost=K_STAR, n=len(LS2), mean_now=per1000(LS2.cost_now.mean()), mean_wait=per1000(LS2.cost_wait.mean()),
               mean_oracle=per1000(LS2.cost_oracle.mean()), share_wait_better=float((LS2.cost_wait < LS2.cost_now - 1e-9).mean()),
               share_wait_worse=float((LS2.cost_wait > LS2.cost_now + 1e-9).mean()), waits={int(k): int(v) for k, v in LS2.wait.value_counts().items()})
log(f"most decision-relevant campaign cost {K_STAR}: EVPI {per1000(DV_STAR['EVPI']):.2f}, best wait {DV_STAR['best_wait']}; "
    f"leave-one-season-out act now {LS2_SUM['mean_now']:.2f}, wait {LS2_SUM['mean_wait']:.2f}, oracle {LS2_SUM['mean_oracle']:.2f}; "
    f"waiting better in {LS2_SUM['share_wait_better']:.0%}, worse in {LS2_SUM['share_wait_worse']:.0%}")

# %% [markdown]
# ## 7. Figures

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for d, lab in [(0, "no recommendation"), (1, "doctor recommended")]:
    pr = [sig(lin_nodoc + b[J_RISK]*(s - X[:, J_RISK]) + d*b[J_DOC]).mean() for s in range(1, 6)]
    ax[0].plot(range(1, 6), pr, "o-", label=lab)
ax[0].set_xlabel("perceived risk of flu (1 = very low, 5 = very high)"); ax[0].set_ylabel("predicted share vaccinated"); ax[0].legend()
ax[0].set_title(SURVEY_SRC, fontsize=9)
names = list(OR); ax[1].errorbar([OR[n]["OR"] for n in names], range(len(names)),
                                 xerr=[[OR[n]["OR"]-OR[n]["lo"] for n in names], [OR[n]["hi"]-OR[n]["OR"] for n in names]], fmt="o")
ax[1].set_yticks(range(len(names))); ax[1].set_yticklabels(names, fontsize=8); ax[1].axvline(1, c="grey", ls=":"); ax[1].set_xscale("log")
ax[1].set_title("Odds ratios for seasonal vaccination (95% bootstrap CI)", fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/figures/1_survey_response.png", dpi=130); plt.show()

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(R_GRID, base["p_eq"][0], label="equilibrium, no campaign"); ax[0].plot(R_GRID, base["p_eq"][-1], label="equilibrium, full campaign")
ax[0].plot(R_GRID, base["p_opt"], "k--", label="social optimum"); ax2 = ax[0].twinx(); ax2.fill_between(R_GRID, PRIOR, alpha=.15, color="C3"); ax2.set_yticks([])
ax[0].set_xlabel("R"); ax[0].set_ylabel("vaccination coverage"); ax[0].legend(fontsize=8); ax[0].set_title("Free-riding gap (shaded: prior over R)", fontsize=9)
ax[1].plot(R_GRID, base["x_eq0"], label="equilibrium, no campaign"); ax[1].plot(R_GRID, base["x_eqfull"], label="equilibrium, full campaign")
ax[1].plot(R_GRID, base["x_opt"], "k--", label="social optimum")
ax[1].set_xlabel("R"); ax[1].legend(fontsize=8); ax[1].set_title("Share of population infected", fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/figures/2_game.png", dpi=130); plt.show()

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].hist(seasons.R, bins=30, density=True, alpha=.5); ax[0].plot(R_GRID, PRIOR / (R_GRID[1]-R_GRID[0]), "C3")
ax[0].set_xlabel("R without this season's vaccination (from early growth)"); ax[0].set_title(PRIOR_SRC, fontsize=9)
vi = [per1000(DV["E_now"] - DV[w]["E_nodelay"]) for w in WAITS]; dc = [per1000(DV[w]["E"] - DV[w]["E_nodelay"]) for w in WAITS]
ax[1].plot(WAITS, vi, "o-", label="value of information"); ax[1].plot(WAITS, dc, "o-", label="cost of delay")
ax[1].plot(WAITS, np.array(vi) - np.array(dc), "ko-", label="net value of waiting"); ax[1].axhline(per1000(DV["EVPI"]), c="grey", ls="--", label="EVPI")
ax[1].set_xlabel("weeks of surveillance before deciding"); ax[1].set_ylabel("infection-equivalents per 1,000 people"); ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/figures/3_value_of_information.png", dpi=130); plt.show()

fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(LS.R, per1000(LS.cost_now - LS.cost_wait), s=8); ax.axhline(0, c="grey")
ax.set_xlabel("season R"); ax.set_ylabel("saving from waiting (per 1,000)"); ax.set_title("Leave-one-season-out", fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/figures/4_loso.png", dpi=130); plt.show()

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
cs = [s["cost"] for s in SWEEP]
ax[0].plot(cs, [s["EVPI"] for s in SWEEP], "k--", label="EVPI")
for w in [2, 4]: ax[0].plot(cs, [s["voi"][w] for s in SWEEP], label=f"value of {w} weeks' information")
ax[0].plot(cs, [s["net_best"] for s in SWEEP], "o-", ms=3, label="net value of the best wait")
ax[0].set_xscale("log"); ax[0].set_xlabel("campaign cost per person reached (infection-equivalents)")
ax[0].set_ylabel("per 1,000 people"); ax[0].legend(fontsize=8); ax[0].set_title("When is information about R worth having?", fontsize=9)
ax[1].plot(R_GRID, A_KNOWN, label=f"optimal campaign if R known (cost {K_STAR})"); ax3 = ax[1].twinx(); ax3.fill_between(R_GRID, PRIOR, alpha=.15, color="C3"); ax3.set_yticks([])
ax[1].axhline(DV_STAR["a_now"], c="grey", ls=":", label="best campaign under the prior"); ax[1].set_xlabel("R"); ax[1].set_ylabel("campaign intensity")
ax[1].legend(fontsize=8); ax[1].set_title("Decision switches with R (shaded: prior)", fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/figures/5_campaign_cost_sweep.png", dpi=130); plt.show()

# %% [markdown]
# ## 8. Results summary (RESULTS.md)

# %%
L = ["# Results: vaccination game and value of surveillance information", "",
     f"Run {time.strftime('%Y-%m-%d %H:%M')}, {time.time()-T_START:.0f}s on CPU.", "",
     "**Fallbacks used:** " + ("; ".join(FALLBACKS) if FALLBACKS else "none (both real datasets loaded)."), "",
     f"Survey: {SURVEY_SRC}. Observed seasonal vaccination {P_OBS:.3f}; doctor's recommendation {Q0:.3f}.",
     f"Prior: {PRIOR_SRC}. Effective R median {seasons.R_eff.median():.2f}; R without vaccination median {seasons.R.median():.2f}, IQR {seasons.R.quantile(.25):.2f}-{seasons.R.quantile(.75):.2f}; log-count noise SD {SIG:.3f}.",
     f"Assumptions: {BASE}", "", "## Survey odds ratios (95% bootstrap CI)", "", "| feature | OR | 95% CI |", "|---|---|---|"]
L += [f"| {n} | {v['OR']:.2f} | {v['lo']:.2f}-{v['hi']:.2f} |" for n, v in OR.items()]
ir = int(np.abs(R_GRID - seasons.R.median()).argmin())
L += ["", f"## Game at the median R ({R_GRID[ir]:.2f})", "",
      f"- Equilibrium coverage, no campaign: {base['p_eq'][0, ir]:.3f}; with a full campaign: {base['p_eq'][-1, ir]:.3f}; social optimum: {base['p_opt'][ir]:.3f}.",
      f"- Attack rate at equilibrium: {base['x_eq0'][ir]:.3f} without a campaign, {base['x_eqfull'][ir]:.3f} with a full campaign; at the social optimum: {base['x_opt'][ir]:.3f}.",
      f"- Optimal campaign if R were known: {A_GRID[base['C'][0][:, ir].argmin()]:.2f} at the median R, "
      f"{A_GRID[base['C'][0][:, int(np.abs(R_GRID - seasons.R.quantile(.9)).argmin())].argmin()]:.2f} at the 90th-percentile R.",
      "", "## Value of information (infection-equivalents per 1,000 people)", "",
      f"- Act now: campaign intensity {DV['a_now']:.2f}, expected cost {per1000(DV['E_now']):.2f}. EVPI: {per1000(DV['EVPI']):.2f}.", "",
      "| weeks waited | value of information | cost of delay | net value of waiting |", "|---|---|---|---|"]
L += [f"| {w} | {per1000(DV['E_now']-DV[w]['E_nodelay']):.2f} | {per1000(DV[w]['E']-DV[w]['E_nodelay']):.2f} | {per1000(DV['E_now']-DV[w]['E']):+.2f} |" for w in WAITS]
L += ["", f"Best waiting time: **{DV['best_wait']} weeks**.", "", "## Leave-one-season-out", "",
      f"- {LS_SUM['n']} seasons. Mean realised cost per 1,000: act now {LS_SUM['mean_now']:.2f}, wait {LS_SUM['mean_wait']:.2f}, oracle {LS_SUM['mean_oracle']:.2f}.",
      f"- Waiting lowered the cost in {LS_SUM['share_wait_better']:.0%} of seasons and raised it in {LS_SUM['share_wait_worse']:.0%}. Waits chosen: {LS_SUM['waits']}.",
      "", "## When does information matter? Campaign-cost sweep (per 1,000 people)", "",
      "| campaign cost | campaign (act now) | EVPI | value of 2 weeks' info | cost of 2 weeks' delay | best wait | net value of best wait |",
      "|---|---|---|---|---|---|---|"]
L += [f"| {s['cost']:.3f} | {s['a_now']:.2f} | {s['EVPI']:.2f} | {s['voi'][2]:.2f} | {s['delay'][2]:.2f} | {s['best_wait']} | {s['net_best']:+.2f} |" for s in SWEEP]
L += ["", f"Most decision-relevant campaign cost: **{K_STAR}** (EVPI {per1000(DV_STAR['EVPI']):.2f} per 1,000; best wait {DV_STAR['best_wait']} weeks).",
      f"Leave-one-season-out at this cost ({LS2_SUM['n']} seasons): act now {LS2_SUM['mean_now']:.2f}, wait {LS2_SUM['mean_wait']:.2f}, "
      f"oracle {LS2_SUM['mean_oracle']:.2f} per 1,000; waiting lowered the cost in {LS2_SUM['share_wait_better']:.0%} of seasons and raised it in "
      f"{LS2_SUM['share_wait_worse']:.0%}. Waits chosen: {LS2_SUM['waits']}.",
      "", "## Sensitivity", "", "| setting | eq. coverage | optimal coverage | campaign (act now) | EVPI | best wait | net value of best wait |", "|---|---|---|---|---|---|---|"]
L += [f"| {s['setting']} | {s['eq_cov']:.3f} | {s['opt_cov']:.3f} | {s['campaign_now']:.2f} | {s['EVPI']:.2f} | {s['best_wait']} | {s['net_wait']:+.2f} |" for s in SENS]
open(f"{OUT}/RESULTS.md", "w").write("\n".join(L) + "\n")
seasons.to_csv(f"{OUT}/flunet_seasons.csv", index=False); LS.to_csv(f"{OUT}/loso.csv", index=False); LS2.to_csv(f"{OUT}/loso_kstar.csv", index=False)
json.dump(dict(fallbacks=FALLBACKS, survey=SURVEY_SRC, prior=PRIOR_SRC, odds_ratios=OR, p_obs=P_OBS, q0=Q0, decision=DV,
               loso=LS_SUM, sensitivity=SENS, sweep=SWEEP, k_star=K_STAR, loso_kstar=LS2_SUM), open(f"{OUT}/results.json", "w"), indent=1, default=str)
with zipfile.ZipFile(f"{OUT}.zip", "w") as z:
    for root, _, fs in os.walk(OUT):
        for fn in fs: z.write(os.path.join(root, fn), os.path.relpath(os.path.join(root, fn), os.path.dirname(OUT)))
print("\n".join(L)); log(f"done -> {OUT}/RESULTS.md and {OUT}.zip")
