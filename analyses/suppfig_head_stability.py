## Supp Fig. Head stability (supplemental)
#
# Candidate message: stabilization improves through the head more than the eye. All
# eye-velocity analyses use intersaccadic samples only (saccades masked); yaw and pitch only.
#
# - **A.** Distribution of total head angular speed |ω| = √(ωx²+ωy²+ωz²) from the gyro (log scale), by group. Compare windows OUTSIDE of saccades as well? (NEW ANAYLSIS)
# - **B.** Share of eye-in-head variance explained by head rotation: cross-validated R² of eye version on head ω and pitch, intersaccadic, by axis and group (NEW ANAYLSIS)
# - **C.** Compensatory gain (which includes the VOR) per axis: eye velocity vs −head velocity, using version (mean of both eyes), by group (from vor_v2.py)?
# - **D.** Residual gaze velocity (slip) during intersaccadic intervals by group (NEW ANAYLSIS)


# %% Supp figure: head stability across EO groups (each panel saved as its own figure)
# Set your paths in local_config.py (copy local_config.py.example to get started).
import sys
sys.path.insert(0, "")  # ensure cwd is on path so local_config.py is found
from setup_check import local_config
sys.path.insert(0, local_config.EYETOOLS_ROOT)
from utils.config import SAVELOC
import pickle
import warnings
import numpy as np
import pandas as pd
from scipy.stats import chi2
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import seaborn as sns
from analyses.helper_functions import (NORMAL_IDS, FERRET_COLORS, EO_BINS, FS, eo_groups,
                                       unwrap_deg, eye_signal, head_signal, running_mask, set_style, save_fig)
set_style()

with open("./analyses/results.pkl", "rb") as f:
    Results = pickle.load(f)

# SETTINGS
SAVE_FIGS = True                      # figures + stats file
eo_bins = EO_BINS                     # EO groups to compare
state = "stationary"                  # "stationary" or "all": frames used
EXCLUDE = ((757, 2), (757, 3))        # (id, EO): LE horizontal tracking jitter, RE untracked
EXCLUDE_HEAD = ((402, 4),)            # (id, EO): head-pose flips
Results = [R for R in Results if (R.id, R.eo) not in EXCLUDE + EXCLUDE_HEAD]

flip_eye = "LE"                       # head frame: eye + = head yaw +
speed_threshold, min_bout = 20, 30    # running_mask (mm/s, frames): stationary = not in a running bout
yaw_jump = 10                         # deg/frame: head-pose flip; frames within 5 of one are dropped
sacc_pad = (12, 20)                   # frames masked before onset / after peak of every eye saccade and gaze shift
                                      # (LE, RE), as vor_v2
nan_margin = 6                        # frames masked around eye-tracking gaps (either eye)
min_frames = 500                      # intersaccadic frames for a session's B-D values
gain_max_head = 180                   # deg/s: B-D use intersaccadic frames with head |ω| <= this (as vor_v2)
n_folds = 5                           # contiguous cross-validation folds (B)
omega_edges = np.linspace(-0.5, 3, 36)   # log10 deg/s histogram bins (A)
vel_edges = np.arange(-150, 151, 5)   # deg/s, head velocity bins (C curves)
min_bin = 30                          # frames per bin (C curves)
# eye axes from vor_v2 (head velocity (roll_v, pitch_v, yaw_v) projected onto each eye's horizontal / vertical axis);
# version (mean of both eyes) uses the mean of the two eyes' axes
EYE_AXIS = {"h": {"LE": (-0.47, -0.52, 0.71), "RE": (-0.47, 0.52, 0.71)},
            "v": {"LE": (0.74, -0.68, 0.0),   "RE": (-0.73, -0.68, 0.0)}}
AXES = {"h": ("horizontal", "vx"), "v": ("vertical", "vy")}
B_HEAD = {"yaw": (2, "h"), "pitch": (1, "v")}   # B: head component (column of w: roll, pitch, yaw) -> version axis
V_AXIS = {a: np.mean([EYE_AXIS[a]["LE"], EYE_AXIS[a]["RE"]], 0) for a in AXES}

groups, titles = eo_groups(Results, pool_by_eo=True, eo_bins=eo_bins, normal_ids=NORMAL_IDS)
GROUP_COLORS = sns.color_palette("Greys", len(groups) + 1)[1:]
fig_tag = f" {state} ({len(groups)} EO groups)"

stats_lines = []


def report(s=""):
    """Print a stats line and keep it for the stats text file."""
    print(s)
    stats_lines.append(s)


def save(fig, name):
    if SAVE_FIGS:
        save_fig(fig, f"suppfig{name}{fig_tag}")


def tick_ylim(ax, lo=None, hi=None):
    """Y limits on the first and last tick, so both ends of the axis are labeled."""
    lo0, hi0 = ax.get_ylim()
    ticks = MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]).tick_values(lo0 if lo is None else lo, hi0 if hi is None else hi)
    ax.set_yticks(ticks)
    ax.set_ylim(ticks[0], ticks[-1])


def cv_r2(X, y):
    """Cross-validated R² of y on X (+ intercept), n_folds contiguous folds in time order."""
    X = np.c_[np.ones(len(y)), X]
    pred = np.empty(len(y))
    for f in np.array_split(np.arange(len(y)), n_folds):
        tr = np.ones(len(y), bool)
        tr[f] = False
        pred[f] = X[f] @ np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
    return 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)


report(f"Supp figure stats. State: {state}. EO groups: {', '.join(titles)}")


# %% per-session values
# METHODS: head |ω| = magnitude of head angular velocity (gyro, deg/s). Head-pose flips (single-frame unwrapped yaw
# step > yaw_jump deg) are tracking artifacts: head signals are NaN within 5 frames of one. stationary = body speed
# tracked and not in a running bout (running_mask).
# METHODS: intersaccadic frames = in state, not within sacc_pad of any eye saccade or gaze shift of either eye (onset -
# sacc_pad[0] to peak + sacc_pad[1]), both eyes tracked and >= nan_margin frames from a tracking gap, head tracked.
# METHODS: eye version velocity = mean of LE and RE velocity (horizontal in the head frame, LE flipped); head velocity
# on each version axis = (roll_v, pitch_v, yaw_v) . mean of the two eyes' axes (EYE_AXIS, from vor_v2). B-D use
# intersaccadic frames with head |ω| <= gain_max_head; sessions with < min_frames such frames are NaN.
# METHODS (B): cross-validated R² (n_folds contiguous folds) of version velocity on one measured head velocity +
# intercept: r2_yaw = horizontal version on head yaw_v; r2_pitch = vertical version on head pitch_v.
# B_HEAD gives the head component and eye axis for each.
# METHODS (C, D): per axis, OLS fit e = c + b h (e = version velocity, h = head velocity on that axis); gain = -b
# (1 = full compensation); slip = e + h (gaze velocity on that axis); slip_a = SD of slip (mean removed); H_a = SD of h;
# D_a = SD of the fit residual (eye velocity not explained by the head). Because the OLS residual is uncorrelated with
# h, slip_a² = (1 - gain)² H_a² + D_a² exactly. slip = sqrt(slip_h² + slip_v²).
SESS, rows = {}, []
for gi, (group, title) in enumerate(zip(groups, titles)):
    for R in group:
        n = len(R.yaw)
        yaw = unwrap_deg(R.yaw)
        flip = np.zeros(n, bool)
        for j in np.flatnonzero(np.abs(np.diff(yaw)) > yaw_jump):
            flip[max(j - 5, 0):j + 6] = True
        omega = np.where(flip, np.nan, head_signal(R, "speed"))
        w = np.column_stack([np.where(flip, np.nan, head_signal(R, k)) for k in ("roll_v", "pitch_v", "yaw_v")])
        st = (np.ones(n, bool) if state == "all"
              else np.isfinite(np.asarray(R.speed, float)) & ~running_mask(R, speed_threshold, min_bout))
        sacc = np.zeros(n, bool)
        for df in (R.df_LE, R.df_RE, R.df_LEgaze, R.df_REgaze):
            for o, p in zip(df["onset"].to_numpy(int), df["peak"].to_numpy(int)):
                sacc[max(o - sacc_pad[0], 0):p + sacc_pad[1] + 1] = True
        e = {a: (eye_signal(R, "LE", k, flip_eye) + eye_signal(R, "RE", k, flip_eye)) / 2 for a, (_, k) in AXES.items()}
        h = {a: w @ V_AXIS[a] for a in AXES}
        gap = ~(np.isfinite(e["h"]) & np.isfinite(e["v"]))
        gap = np.convolve(gap, np.ones(2 * nan_margin + 1), "same") > 0
        isi = st & ~sacc & ~gap & np.isfinite(w).all(1) & np.isfinite(omega)
        use = isi & (omega <= gain_max_head)

        om_st, om_isi = omega[st & np.isfinite(omega)], omega[isi]
        hist = {k: np.histogram(np.clip(np.log10(np.maximum(x, 1e-3)), omega_edges[0], omega_edges[-1]),
                                omega_edges)[0] / max(len(x), 1) for k, x in (("all", om_st), ("isi", om_isi))}
        row = dict(id=R.id, eo=R.eo, group=title, gi=gi, om_all=np.median(om_st), om_isi=np.median(om_isi),
                   frac_isi=isi.sum() / max(st.sum(), 1), n_use=use.sum())
        if use.sum() >= min_frames:
            for k, (j, a) in B_HEAD.items():
                row[f"r2_{k}"] = cv_r2(w[use, j], e[a][use])
            for a in AXES:
                y, x = e[a][use], h[a][use]
                b, c = np.polyfit(x, y, 1)
                row[f"gain_{a}"] = -b
                row[f"slip_{a}"] = np.std(y + x)
                row[f"H_{a}"] = np.std(x)
                row[f"D_{a}"] = np.std(y - (b * x + c))
        rows.append(row)
        SESS[id(R)] = dict(hist=hist, he={a: (h[a][use], e[a][use]) for a in AXES} if use.sum() >= min_frames else None)

S = pd.DataFrame(rows)
A = S.groupby(["id", "group", "gi"], as_index=False).mean(numeric_only=True).sort_values(["id", "gi"])

for gi, title in enumerate(titles):
    d = S[S.gi == gi]
    report(f"{title}: {len(d)} sessions, {d.id.nunique()} animals; intersaccadic {100 * d.frac_isi.mean():.1f}% of "
           f"{state} time (session mean, range {100 * d.frac_isi.min():.1f}-{100 * d.frac_isi.max():.1f}%); "
           f"{d.gain_h.notna().sum()} sessions with >= {min_frames} frames for B-D")

LABELS = dict(om_all=f"median head |ω|, {state} (deg/s)", om_isi=f"median head |ω|, {state} intersaccadic (deg/s)",
              **{f"r2_{k}": f"CV R² of {AXES[a][0]} version velocity on head {k} velocity" for k, (_, a) in B_HEAD.items()},
              **{f"gain_{a}": f"{nm} compensatory gain" for a, (nm, _) in AXES.items()},
              **{f"slip_{a}": f"{nm} slip SD (deg/s)" for a, (nm, _) in AXES.items()},
              **{f"H_{a}": f"{nm} head velocity SD (deg/s)" for a, (nm, _) in AXES.items()},
              **{f"D_{a}": f"{nm} eye velocity SD not explained by head (deg/s)" for a, (nm, _) in AXES.items()})

# METHODS: group effect on per-animal values: linear mixed model, measure ~ C(group) with a random
# intercept per animal; p = likelihood-ratio test vs intercept-only (ML fits, chi2, df = groups - 1),
# Holm-corrected within each family. Linear trend (measure ~ group index) reported alongside.
families = dict(head_speed=["om_all", "om_isi"], variance_explained=["r2_yaw", "r2_pitch"], gain=["gain_h", "gain_v"],
                slip=["slip_h", "slip_v"], slip_parts=["H_h", "H_v", "D_h", "D_v"])


def lmm_lr(d, col, fixed):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # few animals: convergence warnings are routine
        full = smf.mixedlm(f"{col} ~ {fixed}", d, groups=d["id"]).fit(reml=False)
        null = smf.mixedlm(f"{col} ~ 1", d, groups=d["id"]).fit(reml=False)
    return full, chi2.sf(2 * (full.llf - null.llf), len(full.fe_params) - 1)


def describe(col):
    d = A.dropna(subset=[col])
    return "  ".join(f"{t}: {d[col][d.group == t].mean():.3g} ± {d[col][d.group == t].std():.2g} "
                     f"(n={d[col][d.group == t].notna().sum()})" for t in titles)


report("\n=== group comparisons on per-animal values (LMM, animal random intercept) ===")
for fam, cols in families.items():
    report(f"--- {fam}")
    res = []
    for col in cols:
        d = A.dropna(subset=[col])
        _, p_grp = lmm_lr(d, col, "C(gi)")
        trend, p_tr = lmm_lr(d, col, "gi")
        res.append((col, p_grp, trend.params["gi"], p_tr))
    p_grp_h = multipletests([r[1] for r in res], method="holm")[1]
    p_tr_h = multipletests([r[3] for r in res], method="holm")[1]
    for (col, _, b, _), pg, pt in zip(res, p_grp_h, p_tr_h):
        report(f"{LABELS[col]}")
        report(f"    {describe(col)}   (mean ± SD over animals)")
        report(f"    group effect LR p={pg:.3g}; linear trend β={b:+.3g}/group, p={pt:.3g} (Holm)")


# %% plotting helpers
def animal_lines(ax, col):
    """One line per animal across groups (FERRET_COLORS), black = mean ± SEM over animals."""
    for fid, g in A.dropna(subset=[col]).groupby("id"):
        ax.plot(g.gi, g[col], marker="o", mfc="w", ms=3, lw=0.8, color=FERRET_COLORS[fid], label=f"F{fid}")
    d = A.dropna(subset=[col]).groupby("gi")[col]
    ax.errorbar(d.mean().index + 0.15, d.mean(), yerr=d.sem(), fmt="o", ms=4, capsize=3, color="k")
    ax.set_xticks(range(len(titles)), titles, rotation=30)
    ax.set_xlim(-0.5, len(titles) - 0.5)
    ax.set_ylabel(LABELS[col])


def summary_pair(cols, name, titles_ax, ylabel, lo=None, hi=None):
    """Per-animal values by group, one panel per column, shared y."""
    fig, axes = plt.subplots(1, len(cols), figsize=(2.2 * len(cols) + 0.6, 2.4), sharey=True)
    for ax, col, t in zip(axes, cols, titles_ax):
        animal_lines(ax, col)
        ax.set_title(t, fontsize=7)
        ax.set_ylabel(ylabel if ax is axes[0] else "")
    tick_ylim(axes[0], lo, hi)
    axes[-1].legend(fontsize=5, loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    sns.despine(fig)
    fig.tight_layout()
    save(fig, name)


def log_xticks(ax):
    ax.set_xlim(omega_edges[0], omega_edges[-1])
    ax.set_xticks([0, 1, 2, 3], ["1", "10", "100", "1000"])


# %% A: head |ω| distributions (session-normalized, averaged over sessions), all vs intersaccadic frames
fig, axes = plt.subplots(1, 2, figsize=(5, 2.2), sharey=True)
xc = (omega_edges[:-1] + omega_edges[1:]) / 2
for ax, k, t in zip(axes, ("all", "isi"), (f"{state}, all frames", f"{state}, intersaccadic")):
    for group, title, c in zip(groups, titles, GROUP_COLORS):
        ax.plot(xc, np.mean([SESS[id(R)]["hist"][k] for R in group], 0), color=c, lw=1, label=title)
    log_xticks(ax)
    ax.set_xlabel("head |ω| (deg/s)")
    ax.set_title(t, fontsize=7)
axes[0].set_ylabel("fraction of frames")
tick_ylim(axes[0], 0)
axes[-1].legend(fontsize=6, frameon=False)
sns.despine(fig)
fig.tight_layout()
save(fig, "A head speed distribution")
summary_pair(["om_all", "om_isi"], "A median head speed", ["all frames", "intersaccadic"], "median head |ω| (deg/s)", 0)


# %% B: variance of version velocity explained by head rotation
summary_pair(["r2_yaw", "r2_pitch"], "B variance explained", ["head yaw → horizontal eye", "head pitch → vertical eye"],
             "CV R² (eye on head velocity)", 0)


# %% C: version velocity vs head velocity (median per head-velocity bin, frames pooled per group); gain per animal
fig, axes = plt.subplots(1, 2, figsize=(5, 2.4), sharey=True)
centers = (vel_edges[:-1] + vel_edges[1:]) / 2
meds = []
for ax, a in zip(axes, AXES):
    xs = []
    for group, title, c in zip(groups, titles, GROUP_COLORS):
        he = [SESS[id(R)]["he"][a] for R in group if SESS[id(R)]["he"]]
        h, e = np.concatenate([x[0] for x in he]), np.concatenate([x[1] for x in he])
        b = np.digitize(h, vel_edges) - 1
        med = np.array([np.median(e[b == i]) if (b == i).sum() >= min_bin else np.nan for i in range(len(centers))])
        ax.plot(centers, med, color=c, marker="o", ms=3, mfc="w", lw=1, label=title)
        xs.append(centers[np.isfinite(med)])
        meds.append(med)
    xmax = np.abs(np.concatenate(xs)).max() + 2.5
    ax.plot([-xmax, xmax], [xmax, -xmax], ls="--", color="0.7", lw=0.8, zorder=0)   # gain 1
    ax.axhline(0, color="0.8", lw=0.5)
    xt = MaxNLocator(5, steps=[1, 2, 2.5, 5, 10], symmetric=True).tick_values(-xmax, xmax)
    ax.set_xticks(xt)
    ax.set_xlim(xt[0], xt[-1])
    ax.set_xlabel(f"head velocity, {AXES[a][0]} version axis (deg/s)")
    ax.set_title(AXES[a][0], fontsize=7)
axes[0].set_ylabel("median version velocity (deg/s)")
tick_ylim(axes[0], np.nanmin(meds), np.nanmax(meds))
axes[-1].legend(fontsize=6, frameon=False)
sns.despine(fig)
fig.tight_layout()
save(fig, "C version vs head velocity")
summary_pair(["gain_h", "gain_v"], "C compensatory gain", ["horizontal", "vertical"], "compensatory gain", 0)


# %% D: slip per animal
summary_pair(["slip_h", "slip_v"], "D slip", ["horizontal", "vertical"], "slip SD (deg/s)", 0)


# %% stats file
if SAVE_FIGS and SAVELOC is not None:
    (SAVELOC / f"suppfig stats{fig_tag}.txt").write_text("\n".join(stats_lines) + "\n")
