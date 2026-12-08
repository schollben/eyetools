# %% pupil v2: pupil size and its fluctuations across EO
# notes:
# Pupil = R.{eye}_pupil from utils/load_eye_kinematics: equal-area diameter sqrt(major x minor) of the pupil
# ellipse, in "mm". The pipeline scales each eye by its median tear-duct-to-outer-corner distance (5.4 mm in every
# session), so mm = pupil size relative to the eye opening, not absolute size.
# Steps: 1) measurement, session mean and variability vs EO (this version); 2) arousal vs behavior;
# 3) running and turning (turns as eye_head_v2).
# Updates (2026-12-06; scratch exploration with sqrt(major x minor) read from the eye CSVs, normal cohort; results.pkl
# still holds the major axis until rebuilt):
# - Absolute size: eye-camera magnification is fixed, so if the eye opening is constant, mm ~ absolute size. Session
#   medians show no clear EO trend (EO0-3/4-7/8-20: 2.31/2.34/2.28 mm); the between-ferret spread exceeds the change
#   within ferrets. The neutral pupil is likely constant; session differences may reflect state. The weak LMM decline
#   (-0.018 mm/day, p=0.014) is LE-driven (RE p=0.17), so it is likely per-eye scale, not pupil.
# - Dynamics rise with EO, mostly within the first week (EO0-3 vs later): LE-RE shared SD 4.6/5.7/5.9 %, SD of the 1 s
#   change 3.2/3.8/4.1 %/s, dilation events 7.0/7.7/8.4 per min, event size 6.8/7.4/7.5 %. Slow (20-100 s) plateaus
#   after week 1; mid and fast (1-20 s) keep rising. Step 1 sd was n.s. with the major axis, significant with sqrt.
# - Delayed ferrets (EO1-3) resemble normal EO0-3, below normal EO8-20: time since EO, not age? (3 ferrets, untested)
# Potential additions:
# - Dynamics measures, in place of range and tau: speed (SD of the 1 s change), dilation events (rate, size; peaks with
#   prominence >= 3 %), shared band SD from the LE x RE cross-spectrum (slow 20-100 s, mid 5-20 s, fast 1-5 s).
# - compare_delayed: also compare delayed with EO-matched normal (EO0-3), not only EO8-20.
# - Behaviour control (step 2): pupil vs running, eye and head movement; dynamics in stationary periods only, since
#   older animals move more (locomotion dilates; gaze shifts change retinal luminance).
# - Shared LE-RE measures remove independent eye noise but not common artifacts (squint, lids).
# - Absolute size without the constant-anatomy assumption: eye_opening_px per eye from the server's
#   processing_metadata.json; pupil_px = mm x eye_opening_px / 5.4.
#
# main init
# Set your paths in local_config.py (copy local_config.py.example to get started): cd /Users/benjaminscholl/Documents/eyetools/
import sys
sys.path.insert(0, "")  # ensure cwd is on path so local_config.py is found
from setup_check import local_config
sys.path.insert(0, local_config.EYETOOLS_ROOT)
import pickle
import warnings
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, chi2
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import seaborn as sns
from analyses.helper_functions import (NORMAL_IDS, DELAYED_IDS, delayed_groups, FS, EO_BINS, AGE_COLORS, EYE_COLORS,
                                       eo_groups, eye_signal, set_style, save_fig, plot_mean_se, plot_vs_eo)
set_style()

# LOAD SAVED DATA
with open("./analyses/results.pkl", "rb") as f:
    Results = pickle.load(f)

# SETTINGS
SAVE_FIGS = False
compare_delayed = False   # True: normal EO 8-20 vs. all delayed sessions
fig_tag = " delayed" if compare_delayed else ""   # appended to saved figure names
exclude_sessions = True              # True: drop EXCLUDE sessions
EXCLUDE = ((757, 2), (757, 3))       # (id, EO): LE horizontal tracking jitter, RE untracked

if exclude_sessions:
    Results = [R for R in Results if (R.id, R.eo) not in EXCLUDE]

# OTHER SETTINGS
eye_max = 15             # deg, pupil NaN where |eye x| or |eye y| >= eye_max (axis changes < 1% within 10 deg)
outlier_sd = 5           # robust SDs (1.4826 x MAD) from the eye's session median -> NaN (ellipse-fit failures)
win = 120                # frames (1 s), pupil bins
min_valid = 0.5          # fraction of a bin's frames with a valid pupil, else the bin is NaN
min_bins = 60            # minimum valid 1 s bins for an eye, and for a session measure
max_lag = 60             # s, autocorrelation lags
examples = [(420, 3), (420, 7), (420, 12)]   # (ferret, EO) example sessions

if compare_delayed:
    groups, titles = delayed_groups(Results, normal_ids=NORMAL_IDS, delayed_ids=DELAYED_IDS)
    GROUP_COLORS = ["#222222", "#d62728"]
else:
    groups, titles = eo_groups(Results, pool_by_eo=True, eo_bins=EO_BINS, normal_ids=NORMAL_IDS)
    GROUP_COLORS = AGE_COLORS

for group, title in zip(groups, titles):
    print(f"{title}: {len(group)} sessions, {len(set(R.id for R in group))} animals")


# %% pupil per eye and binocular, 1 s bins
# METHODS: per eye, frames failing the eye-quality mask (utils/removeBadData) are NaN; the pupil is also NaN where
# |eye x| or |eye y| >= eye_max deg, or beyond outlier_sd robust SDs (1.4826 x MAD) of the eye's session median.
# An eye with < min_bins s of valid pupil is dropped. Each eye is expressed as % of its own session median (removes
# the LE/RE scale difference); binocular pupil = mean of the valid eyes per frame.
# METHODS: bins = non-overlapping win-frame (1 s) windows; bin pupil = mean of valid frames, NaN with < min_valid valid.
def bin_mean(a):
    """Mean of finite values per win-frame bin; NaN with < min_valid finite frames."""
    nb = len(a) // win
    a = np.asarray(a, float)[:nb * win].reshape(nb, win)
    k = np.isfinite(a)
    m = np.where(k, a, 0).sum(1) / np.maximum(k.sum(1), 1)
    m[k.mean(1) < min_valid] = np.nan
    return m


MM, PCT, B = {}, {}, {}
for R in Results:
    for eye in ("LE", "RE"):
        p = np.asarray(getattr(R, f"{eye}_pupil"), float).copy()
        p[(np.abs(eye_signal(R, eye, "x")) >= eye_max) | (np.abs(eye_signal(R, eye, "y")) >= eye_max)] = np.nan
        if np.isfinite(p).sum() >= min_bins * win:
            med = np.nanmedian(p)
            p[np.abs(p - med) > outlier_sd * 1.4826 * np.nanmedian(np.abs(p - med))] = np.nan
        if np.isfinite(p).sum() < min_bins * win:
            p[:] = np.nan
        MM[id(R), eye] = p
        PCT[id(R), eye] = 100 * p / np.nanmedian(p) if np.isfinite(p).any() else p
    pc = np.vstack([PCT[id(R), "LE"], PCT[id(R), "RE"]])
    k = np.isfinite(pc)
    PCT[id(R), "both"] = np.where(k.any(0), np.where(k, pc, 0).sum(0) / np.maximum(k.sum(0), 1), np.nan)
    B[id(R)] = pd.DataFrame({e: bin_mean(PCT[id(R), e]) for e in ("LE", "RE", "both")})


# %% per-session table + trends vs EO (sessions are the unit; one line per ferret)
# METHODS (data): valid_pct = % of frames with a binocular pupil. r_LR = Pearson r of LE vs RE 1 s bins (both eyes
# valid); the two pupils move together, so r_LR is the share of signal common to both eyes. LE_RE = ratio of the
# eyes' session medians (mm); the pupils are the same size, so != 1 is measurement scale.
# METHODS (size): pupil_mm = mean over valid eyes of the eye's session median (mm).
# CAVEAT: mm = 5.4 x pupil / eye-opening width; it changes with EO if pupil and eye opening grow at different rates.
# METHODS (variability, binocular 1 s bins, % of session median): sd = SD; range = 95th - 5th percentile;
# sd_shared = sqrt(LE-RE covariance of the 1 s bins, both eyes valid): the variability common to both eyes, without
# each eye's independent measurement noise.
# METHODS (dynamics): tau = first lag (s) at which the autocorrelation of the binocular 1 s bins falls below 1/e;
# drift = linear slope of the binocular 1 s bins over the session (% per min).
# Session measures are NaN with < min_bins valid bins (bins with both eyes valid for r_LR, LE_RE, sd_shared).
ACF, rows = {}, []
for gi, (group, title) in enumerate(zip(groups, titles)):
    for R in group:
        b = B[id(R)]
        p = b.both
        ok = p.notna().sum() >= min_bins
        ok2 = (b.LE.notna() & b.RE.notna()).sum() >= min_bins
        acf = np.array([p.autocorr(L) for L in range(max_lag + 1)]) if ok else np.full(max_lag + 1, np.nan)
        below = np.flatnonzero(acf < 1 / np.e)
        ACF[id(R)] = acf
        t = np.arange(len(p)) / 60
        meds = [np.nanmedian(MM[id(R), e]) for e in ("LE", "RE") if np.isfinite(MM[id(R), e]).any()]
        rows.append(dict(id=R.id, eo=R.eo, group=title, gi=gi, n_bins=p.notna().sum(),
                         valid_pct=100 * np.isfinite(PCT[id(R), "both"]).mean(),
                         r_LR=b.LE.corr(b.RE) if ok2 else np.nan,
                         LE_RE=meds[0] / meds[1] if ok2 else np.nan,
                         pupil_mm=np.mean(meds) if ok else np.nan,
                         sd=p.std() if ok else np.nan,
                         sd_shared=np.sqrt(max(b.LE.cov(b.RE), 0)) if ok2 else np.nan,
                         range=p.quantile(0.95) - p.quantile(0.05) if ok else np.nan,
                         tau=below[0] if ok and len(below) else np.nan,
                         drift=np.polyfit(t[p.notna()], p.dropna(), 1)[0] if ok else np.nan))
S = pd.DataFrame(rows)
families = dict(data=["valid_pct", "r_LR", "LE_RE"],
                size=["pupil_mm"],
                variability=["sd", "sd_shared", "range"],
                dynamics=["tau", "drift"])
print(S[["id", "eo", "n_bins"] + [c for cols in families.values() for c in cols]].round(2).to_string(index=False))

# METHODS: EO trend per ferret: Pearson r of session value vs EO, sessions treated as independent
# (ferrets with >= 3 sessions). Reported as the number of ferrets whose r has the sign of the global
# trend (r over all sessions pooled), and how many of those reach p < 0.05. Normal cohort only; in
# compare_delayed mode the only comparison is delayed vs oldest normal sessions (group model below).
# METHODS: global trend across EO groups: linear mixed model (LMM), measure ~ group index (EO bin
# 0, 1, 2; or oldest normal = 0, delayed = 1) as a linear fixed effect, random intercept per ferret.
# β = change per group step. p = likelihood-ratio test against the intercept-only model (both fit
# by ML), chi2 with 1 df, Holm-corrected within each family of measures.
group_stat = {}
ncol = max(len(c) for c in families.values())   # same panel size in every family figure
for fam, cols in families.items():
    print(f"--- {fam}")

    if not compare_delayed:
        fig, axes = plt.subplots(1, ncol, figsize=(2.2 * ncol, 2.4), squeeze=False)
        for ax in axes[0, len(cols):]:
            ax.axis("off")
        for ax, col in zip(axes[0], cols):
            plot_vs_eo(ax, S, col, color=None)
            d = S.dropna(subset=[col])
            lo = d[col].min() if fam == "dynamics" else 0   # y limits on whole tick steps
            step = np.diff(MaxNLocator(5, steps=[1, 2, 5, 10]).tick_values(lo, d[col].max())[:2])[0]
            lo, hi = np.floor(lo / step) * step, np.ceil(d[col].max() / step) * step
            ax.set_yticks(np.linspace(lo, hi, round((hi - lo) / step) + 1))
            ax.set_ylim(lo, hi)
            if col == "drift":
                ax.axhline(0, color="0.8", lw=0.5)
            up = pearsonr(d.eo, d[col])[0] > 0
            fr = {fid: pearsonr(g.eo, g[col]) for fid, g in d.groupby("id") if len(g) >= 3}
            same = [fid for fid, (r, p) in fr.items() if (r > 0) == up]
            ax.set_title(f"{col}\n{len(same)}/{len(fr)} ferrets {'↑' if up else '↓'} "
                         f"({sum(fr[fid][1] < 0.05 for fid in same)} with p<0.05)", fontsize=6)
            print(f"{col:12s} " + "  ".join(f"F{fid} r={r:+.2f} p={p:.2g}" for fid, (r, p) in fr.items()))
        axes[0, 0].legend(fontsize=4)
        sns.despine(fig)
        fig.subplots_adjust(left=0.07, right=0.98, bottom=0.2, top=0.8, wspace=0.5)

        if SAVE_FIGS:
            save_fig(fig, f"per-session pupil {fam} vs EO" + fig_tag)

    p_raw, beta = [], []
    for col in cols:
        d = S.dropna(subset=[col])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # few ferrets: convergence warnings are routine
            full = smf.mixedlm(f"{col} ~ gi", d, groups=d["id"]).fit(reml=False)
            null = smf.mixedlm(f"{col} ~ 1", d, groups=d["id"]).fit(reml=False)
        p_raw.append(chi2.sf(2 * (full.llf - null.llf), 1))
        beta.append(full.params["gi"])
    for col, b, p in zip(cols, beta, multipletests(p_raw, method="holm")[1]):
        group_stat[col] = f"group trend β={b:+.2g}/group, LMM p={p:.2g} (Holm)"
        desc = "  ".join(f"{t}: {S[col][S.group == t].mean():.3g} ± {S[col][S.group == t].std():.2g}" for t in titles)
        print(f"{col:12s} {desc}  (mean ± SD over sessions)  {group_stat[col]}")
    if compare_delayed:   # per-ferret means
        print(S.groupby(["group", "id"])[cols].mean().join(S.groupby(["group", "id"]).size().rename("n")).round(3).to_string())


# %% pupil distribution and autocorrelation per group
# Left: per-session density of the binocular 1 s bins (% of session median). Right: per-session autocorrelation of
# the binocular 1 s bins. Mean +- SEM across sessions with >= min_bins valid bins.
edges = np.arange(70, 131, 2.5)
fig, axes = plt.subplots(1, 2, figsize=(6, 2.4))
for group, title, c in zip(groups, titles, GROUP_COLORS):
    use = [R for R in group if B[id(R)].both.notna().sum() >= min_bins]
    H = [np.histogram(B[id(R)].both.dropna(), edges, density=True)[0] for R in use]
    plot_mean_se(axes[0], (edges[:-1] + edges[1:]) / 2, H, c, title, min_n=2)
    plot_mean_se(axes[1], np.arange(max_lag + 1), [ACF[id(R)] for R in use], c, title, min_n=2)
axes[0].set_xlabel("pupil (% of session median)")
axes[0].set_ylabel("density")
axes[0].set_title(f"sd: {group_stat['sd']}", fontsize=5)
axes[1].axhline(1 / np.e, color="0.8", lw=0.5)
axes[1].set_xlabel("lag (s)")
axes[1].set_ylabel("autocorrelation")
axes[1].set_title(f"tau: {group_stat['tau']}", fontsize=5)
axes[0].legend(fontsize=4)
sns.despine(fig)
fig.tight_layout()
if SAVE_FIGS:
    save_fig(fig, "pupil distribution and autocorrelation" + fig_tag)


# %% example sessions: LE, RE and binocular 1 s bins
fig, axes = plt.subplots(len(examples), 1, figsize=(8, 1.6 * len(examples)), sharey=True, squeeze=False)
for ax, ex in zip(axes[:, 0], examples):
    R = next(R for R in Results if (R.id, R.eo) == ex)
    b = B[id(R)]
    t = np.arange(len(b)) * win / FS
    for e in ("LE", "RE"):
        ax.plot(t, b[e], lw=0.6, color=EYE_COLORS[e], label=e)
    ax.plot(t, b.both, lw=1, color="k", label="binocular")
    ax.axhline(100, color="0.8", lw=0.5)
    ax.set_title(f"F{R.id} EO{R.eo}  r_LR = {b.LE.corr(b.RE):.2f}", fontsize=6)
    ax.set_ylabel("pupil (% median)")
axes[-1, 0].set_xlabel("time (s)")
axes[0, 0].legend(fontsize=4, ncol=3)
sns.despine(fig)
fig.tight_layout()
if SAVE_FIGS:
    save_fig(fig, "pupil example sessions" + fig_tag)
