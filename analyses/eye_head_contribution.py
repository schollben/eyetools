# %% eye / head contribution to gaze shifts
#
# Split from eye_head_v2.py: a small effect, reported as statistics in the paper (no figures).
# Figures are drawn when the script runs but not saved.
#
# NOTE (data quality): 407 EO11 and 757 EO15 have many head-pose flips; INCLUDED for now (see eye_head_v2.py).
# 402 EO4 is excluded (EXCLUDE_HEAD).
# Set your paths in local_config.py (copy local_config.py.example to get started): cd /Users/benjaminscholl/Documents/eyetools/
import sys
sys.path.insert(0, "")  # ensure cwd is on path so local_config.py is found
from setup_check import local_config
sys.path.insert(0, local_config.EYETOOLS_ROOT)
import pickle

import warnings
import numpy as np
import pandas as pd
from scipy.stats import chi2
from scipy.spatial.transform import Rotation
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
import seaborn as sns
from analyses.helper_functions import (NORMAL_IDS, DELAYED_IDS, delayed_groups, EO_BINS, AGE_COLORS, eo_groups,
                                       unwrap_deg, set_style, running_mask, plot_vs_eo)
set_style()

with open("./analyses/results.pkl", "rb") as f:
    Results = pickle.load(f)

# SETTINGS
compare_delayed = False   # True: normal EO 8-20 vs. all delayed sessions
EXCLUDE = ((757, 2), (757, 3))       # (id, EO): LE horizontal tracking jitter, RE untracked
EXCLUDE_HEAD = ((402, 4),)           # (id, EO): head-pose flips
Results = [R for R in Results if (R.id, R.eo) not in EXCLUDE + EXCLUDE_HEAD]
contrib_mode = "total"   # "total" (3D, along the gaze shift) or "horizontal" (head yaw / horizontal gaze)
gaze_state = "all"       # "all" or "stationary": gaze shifts by state at gaze onset
gaze_amp_bins = [0, 10, 20, 40, 360]   # deg, gaze shift amplitude (unwrapped)
head_still_deg = 2       # |head yaw, pitch and roll displacement| all below this = eye-only gaze shift
yaw_jump = 10            # deg/frame: a larger single-frame yaw step is a head-pose flip (shift excluded)
speed_threshold, min_bout = 20, 30   # running_mask (stationary state)
min_n = 3                # minimum shifts for a session's value in an amplitude bin

if compare_delayed:
    groups, titles = delayed_groups(Results, normal_ids=NORMAL_IDS, delayed_ids=DELAYED_IDS)
    GROUP_COLORS = ["#222222", "#d62728"]
else:
    groups, titles = eo_groups(Results, pool_by_eo=True, eo_bins=EO_BINS, normal_ids=NORMAL_IDS)
    GROUP_COLORS = AGE_COLORS


# %% gaze shifts: head / eye split
# METHODS: gaze shifts = R.df_LEgaze / R.df_REgaze (process_session), LE and RE pooled; shifts with a head-pose
# flip (single-frame unwrapped yaw step > yaw_jump deg) in [onset - 5, peak + 5] frames are dropped. Amplitude
# from unwrapped horizontal gaze and vertical gaze, onset -> peak.
# METHODS: head_contrib = head's share of each gaze shift (onset -> peak). "total": gaze direction vectors at
# onset g0 and peak g1 (from pipeline azimuth / elevation); g_head = g0 carried by the head rotation alone
# (yaw-pitch-roll, ZYX, as the pipeline; eye fixed in head). Head share = projection of (g_head - g0) on
# (g1 - g0) / |g1 - g0|; eye = the rest. Checked: gaze rotated back into the head frame matches eye position
# (r 0.998 horizontal, 0.992 vertical). "horizontal": head yaw / horizontal gaze displacement (gaze = yaw + eye).
# frac_eye_only = fraction with |head yaw|, |pitch| and |roll displacement| all < head_still_deg.
# frac_with_eye_sacc = fraction with an eye-saccade onset (same eye) between gaze onset and peak.
G = {}
for R in Results:
    yaw, pitch, roll = unwrap_deg(R.yaw), np.asarray(R.pitch, float), unwrap_deg(R.roll)
    jump = np.abs(np.diff(yaw)) > yaw_jump
    ypr = np.deg2rad(np.c_[R.yaw, R.pitch, R.roll].astype(float))
    head_ok = np.isfinite(ypr).all(1)
    head_rot = Rotation.from_euler("ZYX", np.where(head_ok[:, None], ypr, 0))
    rows = []
    for eye, df in (("LE", R.df_LEgaze), ("RE", R.df_REgaze)):
        on, pk = df["onset"].to_numpy().astype(int), df["peak"].to_numpy().astype(int)
        gaze_h = unwrap_deg(getattr(R, f"{eye}_gaze_horizontal_deg")) * (-1 if eye == "LE" else 1)   # head frame sign
        gaze_v = np.asarray(getattr(R, f"{eye}_gaze_vertical_deg"), float)
        sacc_on = np.sort((R.df_LE if eye == "LE" else R.df_RE)["onset"].to_numpy().astype(int))
        g = pd.DataFrame(dict(onset=on, peak=pk, eye=eye, gaze_disp=gaze_h[pk] - gaze_h[on], head_disp=yaw[pk] - yaw[on],
                              with_eye_sacc=np.searchsorted(sacc_on, pk, "right") > np.searchsorted(sacc_on, on)))
        g["amplitude_deg"] = np.hypot(g.gaze_disp, gaze_v[pk] - gaze_v[on])
        h_rad = np.deg2rad(np.asarray(getattr(R, f"{eye}_gaze_horizontal_deg"), float))
        v_rad = np.deg2rad(gaze_v)
        gvec = np.c_[np.cos(v_rad) * np.sin(h_rad), (1 if eye == "LE" else -1) * np.cos(v_rad) * np.cos(h_rad), np.sin(v_rad)]
        g0, g1 = gvec[on], gvec[pk]
        d_gaze = g1 - g0
        d_head = head_rot[pk].apply(head_rot[on].inv().apply(g0)) - g0 if len(g) else np.zeros((0, 3))
        n_gaze = np.linalg.norm(d_gaze, axis=1)
        bad = ~(head_ok[on] & head_ok[pk]) | (n_gaze == 0)
        g["gaze_disp_3d"] = np.where(bad, np.nan, np.degrees(n_gaze))
        g["head_disp_3d"] = np.where(bad, np.nan, np.degrees(np.sum(d_head * d_gaze, axis=1) / np.where(bad, 1, n_gaze)))
        g["eye_disp_3d"] = g.gaze_disp_3d - g.head_disp_3d
        rows.append(g)
    g = pd.concat(rows, ignore_index=True)
    g = g.loc[[not jump[max(o - 5, 0):p + 5].any() for o, p in zip(g.onset, g.peak)]].reset_index(drop=True)
    on, pk = g.onset.to_numpy(), g.peak.to_numpy()
    if contrib_mode == "total":   # positive = moved with gaze
        g["head_contrib"], g["head_x"], g["eye_x"] = g.head_disp_3d / g.gaze_disp_3d, g.head_disp_3d, g.eye_disp_3d
    else:
        s = np.sign(g.gaze_disp)
        g["head_contrib"], g["head_x"] = g.head_disp / g.gaze_disp, g.head_disp * s
        g["eye_x"] = (g.gaze_disp - g.head_disp) * s
    head_3ax = np.abs(np.stack([yaw[pk] - yaw[on], pitch[pk] - pitch[on], roll[pk] - roll[on]]))
    g["eye_only"] = pd.Series((head_3ax < head_still_deg).all(0)).where(np.isfinite(head_3ax).all(0))
    state = {"all": np.ones(len(yaw), bool),
             "stationary": np.isfinite(np.asarray(R.speed, float)) & ~running_mask(R, speed_threshold, min_bout)}
    G[id(R)] = g[state[gaze_state][on]].reset_index(drop=True)


# %% figures (not saved): contribution distributions, head share by gaze amplitude
fig, axes = plt.subplots(1, 3, figsize=(7.5, 2))
for group, title, c in zip(groups, titles, GROUP_COLORS):
    g = pd.concat([G[id(R)] for R in group])
    for ax, col, bins in ((axes[0], "head_contrib", np.linspace(-1, 2, 61)), (axes[1], "head_x", np.linspace(-20, 60, 81)),
                          (axes[2], "eye_x", np.linspace(-30, 30, 61))):
        sns.histplot(ax=ax, x=g[col], bins=bins, element="step", fill=False, stat="density", color=c, label=title)
for ax in axes:
    ax.axvline(0, color="0.8", lw=0.5)
axes[0].axvline(1, color="0.8", lw=0.5)
axes[0].set_xlabel(f"head share of gaze shift ({contrib_mode})")
axes[1].set_xlabel(f"head displacement (deg, gaze +, {contrib_mode})")
axes[2].set_xlabel(f"eye displacement (deg, gaze +, {contrib_mode})")
axes[0].legend(fontsize=6, frameon=False)
fig.suptitle(f"gaze shifts: {gaze_state}")
sns.despine(fig)
fig.tight_layout()

# session median head share per gaze-amplitude bin (>= min_n shifts), mean +- SEM across sessions
fig, ax = plt.subplots(figsize=(2.4, 2.2))
x = np.arange(len(gaze_amp_bins) - 1)
for group, title, c in zip(groups, titles, GROUP_COLORS):
    share = np.array([[hc.median() if len(hc := G[id(R)].head_contrib[(G[id(R)].amplitude_deg >= lo) &
                                                                    (G[id(R)].amplitude_deg < hi)]) >= min_n else np.nan
                       for lo, hi in zip(gaze_amp_bins[:-1], gaze_amp_bins[1:])] for R in group], float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # bins with no sessions stay NaN
        ax.errorbar(x, np.nanmean(share, 0), yerr=np.nanstd(share, 0) / np.sqrt(np.isfinite(share).sum(0)),
                    fmt="o-", ms=3, lw=1, capsize=2, color=c, label=title)
ax.set_xticks(x, [f"{lo}-{hi}" if hi < 360 else f"≥{lo}" for lo, hi in zip(gaze_amp_bins[:-1], gaze_amp_bins[1:])])
ax.set_xlabel("gaze amplitude (deg)")
ax.set_ylabel("head share of gaze shift")
ax.set_ylim(0, 1.1)
ax.legend(fontsize=6, frameon=False)
ax.set_title(f"gaze shifts: {gaze_state}")
sns.despine(fig)
fig.tight_layout()


# %% per-session measures + group trend (LMM), as eye_head_v2.py
# METHODS: session values = median head_contrib, frac_eye_only, frac_with_eye_sacc over the session's gaze shifts.
# Group trend: LMM measure ~ group index, random intercept per ferret, LRT vs intercept-only (ML), chi2 1 df,
# Holm-corrected across the three measures.
measures = ["head_contrib", "frac_eye_only", "frac_with_eye_sacc"]
LABELS = dict(head_contrib="head share of gaze shift", frac_eye_only="fraction eye-only gaze shifts",
              frac_with_eye_sacc="fraction with eye saccade")
session_df = pd.DataFrame([dict(id=R.id, eo=R.eo, group=title, group_idx=gi, n_gaze=len(G[id(R)]),
                                head_contrib=G[id(R)].head_contrib.median(), frac_eye_only=G[id(R)].eye_only.mean(),
                                frac_with_eye_sacc=G[id(R)].with_eye_sacc.mean())
                           for gi, (group, title) in enumerate(zip(groups, titles)) for R in group])
lrt_p, lmm_beta = [], []
for measure in measures:
    valid = session_df.dropna(subset=[measure])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # few ferrets: convergence warnings are routine
        full = smf.mixedlm(f"{measure} ~ group_idx", valid, groups=valid["id"]).fit(reml=False)
        null = smf.mixedlm(f"{measure} ~ 1", valid, groups=valid["id"]).fit(reml=False)
    lrt_p.append(chi2.sf(2 * (full.llf - null.llf), 1))
    lmm_beta.append(full.params["group_idx"])
lmm_p = multipletests(lrt_p, method="holm")[1]

fig, axes = plt.subplots(1, len(measures), figsize=(2.2 * len(measures), 2.4), squeeze=False)
for ax, measure, b, p in zip(axes[0], measures, lmm_beta, lmm_p):
    plot_vs_eo(ax, session_df, measure, color=None)
    ax.set_ylabel(LABELS[measure])
    ax.set_title(f"group trend β={b:+.2g}/group, LMM p={p:.2g} (Holm)", fontsize=6)
axes[0, 0].legend(fontsize=6, frameon=False)
fig.suptitle(f"gaze shifts: {gaze_state}, {contrib_mode}")
sns.despine(fig)
fig.tight_layout()

stats_df = pd.DataFrame([dict(measure=m, **{t: f"{session_df[m][session_df.group == t].mean():.3g} ± "
                                                f"{session_df[m][session_df.group == t].std():.2g}" for t in titles},
                              n_sessions=session_df[m].notna().sum(), lmm_beta=b, lmm_p_holm=p)
                         for m, b, p in zip(measures, lmm_beta, lmm_p)])
print(f"gaze shifts: {gaze_state}, contrib_mode = {contrib_mode}")
print(stats_df.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
