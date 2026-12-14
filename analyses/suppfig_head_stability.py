## Supp Fig. Head stability (supplemental)
#
# One full-page figure (17 cm wide): compensatory eye movements against head rotation, by EO group. Eye-velocity
# analyses use intersaccadic samples only (saccades masked). Version = mean of both eyes.
#
# - **A-C.** Horizontal: A 2D histograms (contours) of version velocity vs head velocity projected on the version axis,
#            youngest and oldest group; B median version velocity per head-velocity bin, all groups; C compensatory
#            gain (-slope) per session.
# - **D-F.** Vertical: as A-C.
# - **G-I.** Counter-pitch (static, not VOR): G 2D histograms of vertical version position vs head pitch, youngest and
#            oldest; H median per pitch bin, all groups; I slope per session.
# - **J.** Head axes: x = nose (roll), y = left (pitch), z = up (yaw), right-handed; + pitch = nose down.
# - **K.** Compensatory gain by |head velocity| bin, horizontal and vertical (0-30 deg/s).
# - **L.** Slip (gaze velocity SD) per session, horizontal and vertical.
# Older per-panel cells (head |ω| distributions, CV R², separate C-F figures) are commented out below.


# %% Supp figure: head stability across EO groups (one full-page figure)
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
from analyses.helper_functions import (NORMAL_IDS, EO_BINS, FS, eo_groups, unwrap_deg, eye_signal, head_signal,
                                       running_mask, set_style, save_fig)
set_style()

with open("./analyses/results.pkl", "rb") as f:
    Results = pickle.load(f)

# SETTINGS
SAVE_FIGS = True                      # figures + stats file
eo_bins = EO_BINS                     # EO groups to compare
state = "all"                         # "stationary" or "all": frames used
EXCLUDE = ((757, 2), (757, 3))        # (id, EO): LE horizontal tracking jitter, RE untracked
EXCLUDE_HEAD = ((402, 4),)            # (id, EO): head-pose flips
EXCLUDE_GEOM = ("session_2025-06-29_ferret_753_EyeCameras_P31_EO3_analyzable_output",    # bad skull reference geometry
                "session_2025-07-01_ferret_757_EyeCameras_P33_EO5_analyzable_output",    # (mirrored: 753 EO3, 757 EO5 not __2;
                "session_2025-07-11_ferret_757_EyeCamera_P43_E15__1_analyzable_output")  # neither chirality: 757 EO15)
Results = [R for R in Results if (R.id, R.eo) not in EXCLUDE + EXCLUDE_HEAD and R.session not in EXCLUDE_GEOM]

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
min_bin = 30                          # frames per session per bin (C, F curves)
min_sessions = 2                      # sessions per group for a bin to be drawn (C, E, F curves): < 2 has no SD
vel_hist = (np.arange(-60, 61, 5), np.arange(-60, 61, 5))   # deg/s, 2D histogram bins (head, eye) (C contours)
log_levels = np.arange(-4, 0.01, 0.5)    # log10 fraction of frames, contour levels (C contours, F)
gain_bins = [0, 5, 10, 15, 20, 30]    # deg/s, |head velocity| on the version axis (E); intersaccadic frames above
                                      # ~20 deg/s are rare with sacc_pad (12, 20)
min_fit = 100                         # frames for a session's gain in one |head velocity| bin (E)
pitch_hist = (np.arange(-40, 71, 5), np.arange(-10, 11, 1))   # deg, 2D histogram bins (head pitch, eye) (F)
pitch_edges = np.arange(-30, 61, 15)  # deg, head pitch bins (F medians)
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


def n_str(n_ev, unit, ids):
    """Sample hierarchy 'N events / N sessions / N animals'; ids = animal id of each session."""
    ids = list(ids)
    return f"{n_ev:.0f} {unit} / {len(ids)} sessions / {len(set(ids))} animals"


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
report(f"excluded sessions: {', '.join(f'F{i} EO{e}' for i, e in EXCLUDE)} (LE horizontal tracking jitter, RE untracked); "
       f"{', '.join(f'F{i} EO{e}' for i, e in EXCLUDE_HEAD)} (head-pose flips); "
       f"F753 EO3, F757 EO5 (P33_EO5, not __2), F757 EO15 (bad skull reference geometry)")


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
# METHODS (E): per axis, the same OLS gain on the B-D frames in each |h| bin (gain_bins), >= min_fit frames per bin.
# METHODS (F): vertical version position = mean of LE and RE vertical eye position (deg); head pitch (deg). Intersaccadic
# frames (no |ω| cap); cp_slope = OLS slope of vertical version position on head pitch (deg / deg), sessions with
# >= min_frames frames.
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
                   frac_isi=isi.sum() / max(st.sum(), 1), n_st=len(om_st), n_isi=len(om_isi), n_use=use.sum())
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
        for a in AXES:
            y, x = e[a][use], h[a][use]
            for i, (lo, hi) in enumerate(zip(gain_bins[:-1], gain_bins[1:])):
                m = (np.abs(x) >= lo) & (np.abs(x) < hi)
                row[f"n_gb_{a}_{i}"] = m.sum()
                row[f"gb_{a}_{i}"] = -np.polyfit(x[m], y[m], 1)[0] if m.sum() >= min_fit else np.nan
        ey = (eye_signal(R, "LE", "y") + eye_signal(R, "RE", "y")) / 2
        pitch = head_signal(R, "pitch")
        cp = isi & np.isfinite(ey) & np.isfinite(pitch)
        row["n_cp"] = cp.sum()
        if cp.sum() >= min_frames:
            row["cp_slope"] = np.polyfit(pitch[cp], ey[cp], 1)[0]
        rows.append(row)
        SESS[id(R)] = dict(hist=hist, he={a: (h[a][use], e[a][use]) for a in AXES} if use.sum() >= min_frames else None,
                           pe=(pitch[cp], ey[cp]) if cp.sum() >= min_frames else None)

S = pd.DataFrame(rows)

for gi, title in enumerate(titles):
    d = S[S.gi == gi]
    report(f"{title}: {n_str(d.n_st.sum(), f'{state} head-tracked frames', d.id)}; intersaccadic "
           f"{100 * d.frac_isi.mean():.1f}% of {state} time (session mean, range {100 * d.frac_isi.min():.1f}-{100 * d.frac_isi.max():.1f}%); "
           f"{d.gain_h.notna().sum()} sessions with >= {min_frames} frames for B-D")

LABELS = dict(om_all=f"median head |ω|, {state} (deg/s)", om_isi=f"median head |ω|, {state} intersaccadic (deg/s)",
              **{f"r2_{k}": f"CV R² of {AXES[a][0]} version velocity on head {k} velocity" for k, (_, a) in B_HEAD.items()},
              **{f"gain_{a}": f"{nm} compensatory gain" for a, (nm, _) in AXES.items()},
              **{f"slip_{a}": f"{nm} slip SD (deg/s)" for a, (nm, _) in AXES.items()},
              **{f"H_{a}": f"{nm} head velocity SD (deg/s)" for a, (nm, _) in AXES.items()},
              **{f"D_{a}": f"{nm} eye velocity SD not explained by head (deg/s)" for a, (nm, _) in AXES.items()},
              cp_slope="counter-pitch: vertical version vs head pitch (deg/deg)")
# events behind each per-session value, and why a session's value is NaN (dropped)
NEV = dict(om_all=("n_st", f"{state} head-tracked frames", f"no {state} head-tracked frames"),
           om_isi=("n_isi", "intersaccadic frames", "no intersaccadic frames"),
           **{c: ("n_use", "intersaccadic frames", f"< {min_frames} intersaccadic frames with head |ω| <= "
                  f"{gain_max_head} deg/s") for c in LABELS if c not in ("om_all", "om_isi", "cp_slope")},
           cp_slope=("n_cp", "intersaccadic frames", f"< {min_frames} intersaccadic frames"))

# METHODS: group effect on per-session values: linear mixed model, measure ~ C(group) with a random
# intercept per animal (sessions nested in animals); p = likelihood-ratio test vs intercept-only (ML fits, chi2,
# df = groups - 1), Holm-corrected within each family. Linear trend (measure ~ group index) reported alongside.
families = dict(head_speed=["om_all", "om_isi"], variance_explained=["r2_yaw", "r2_pitch"], gain=["gain_h", "gain_v"],
                slip=["slip_h", "slip_v"], slip_parts=["H_h", "H_v", "D_h", "D_v"], counter_pitch=["cp_slope"])


def lmm_lr(d, col, fixed, null="1"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # few animals: convergence warnings are routine
        full = smf.mixedlm(f"{col} ~ {fixed}", d, groups=d["id"]).fit(reml=False)
        null = smf.mixedlm(f"{col} ~ {null}", d, groups=d["id"]).fit(reml=False)
    return full, chi2.sf(2 * (full.llf - null.llf), len(full.fe_params) - len(null.fe_params))


def describe(col):
    """One line per group: mean ± SD over sessions, with the events / sessions / animals behind it; returns the totals."""
    n_col, unit, why = NEV[col]
    s = S[S[col].notna()]
    for gi, (group, t) in enumerate(zip(groups, titles)):
        k = len(group) - (s.gi == gi).sum()
        report(f"    {t}: {s[col][s.gi == gi].mean():.3g} ± {s[col][s.gi == gi].std():.2g}   "
               f"({n_str(s[n_col][s.gi == gi].sum(), unit, s.id[s.gi == gi])}"
               + (f"; sessions dropped: {k} ({why})" if k else "") + ")")
    return n_str(s[n_col].sum(), unit, s.id)


report("\n=== group comparisons on per-session values (LMM, animal random intercept: sessions nested in animals) ===")
for fam, cols in families.items():
    report(f"--- {fam}")
    res = []
    for col in cols:
        d = S.dropna(subset=[col])
        _, p_grp = lmm_lr(d, col, "C(gi)")
        trend, p_tr = lmm_lr(d, col, "gi")
        res.append((col, p_grp, trend.params["gi"], p_tr))
    p_grp_h = multipletests([r[1] for r in res], method="holm")[1]
    p_tr_h = multipletests([r[3] for r in res], method="holm")[1]
    for (col, _, b, _), pg, pt in zip(res, p_grp_h, p_tr_h):
        report(f"{LABELS[col]}   (mean ± SD over sessions)")
        tot = describe(col)
        report(f"    LMM on per-session values (animal random intercept), from {tot}")
        report(f"    group effect LR p={pg:.3g}; linear trend β={b:+.3g}/group, p={pt:.3g} (Holm)")

# METHODS (E): gain by |head velocity| bin: per-session gains per bin (long format), LMM gain ~ C(bin) + group (linear
# index), random intercept per animal; group p = LR test vs gain ~ C(bin) (ML, chi2 1 df), Holm over the two axes;
# group x bin (bin index as linear) tested against the additive model.
report(f"\n=== E: gain ~ |head velocity| bin + group (bins "
       + ", ".join(f"{lo}-{hi}" for lo, hi in zip(gain_bins[:-1], gain_bins[1:])) + " deg/s) ===")
res = []
for a, (nm, _) in AXES.items():
    cols = [f"gb_{a}_{i}" for i in range(len(gain_bins) - 1)]
    L = S.melt(id_vars=["id", "gi"], value_vars=cols, var_name="b", value_name="gain").dropna()
    L["b"] = L.b.str.split("_").str[-1].astype(int)
    f_add, p_g = lmm_lr(L, "gain", "C(b) + gi", "C(b)")
    _, p_x = lmm_lr(L, "gain", "C(b) + gi + gi:b", "C(b) + gi")
    tot = n_str(sum(S[f"n_{c}"][S[c].notna()].sum() for c in cols), "intersaccadic frames", S.id[S[cols].notna().any(axis=1)])
    res.append((nm, f_add.params["gi"], p_g, p_x, len(L), tot))
for (nm, b, _, p_x, nn, tot), pg in zip(res, multipletests([r[2] for r in res], method="holm")[1]):
    report(f"{nm} gain ({nn} session x bin values with >= {min_fit} frames, animal random intercept, from {tot}): "
           f"group β={b:+.3g}/group, p={pg:.3g} (Holm); group x bin p={p_x:.3g}")


# %% plotting helpers
def session_points(ax, col):
    """One open circle per session (GROUP_COLORS), black = mean ± SD over sessions."""
    for gi, c in enumerate(GROUP_COLORS):
        v = S.loc[S.gi == gi, col].dropna()
        ax.plot(np.full(len(v), gi - 0.15), v, "o", ms=2.5, mfc="w", color=c)
        ax.errorbar(gi + 0.15, v.mean(), yerr=v.std(), fmt="o", ms=4, capsize=3, color="k")
    ax.set_xticks(range(len(titles)), titles, rotation=30)
    ax.set_xlim(-0.5, len(titles) - 0.5)
    ax.set_ylabel(LABELS[col])


def summary_pair(cols, name, titles_ax, ylabel, lo=None, hi=None):
    """Per-session values by group, one panel per column, shared y."""
    fig, axes = plt.subplots(1, len(cols), figsize=(2.2 * len(cols) + 0.6, 2.4), sharey=True)
    for ax, col, t in zip(axes, cols, titles_ax):
        session_points(ax, col)
        ax.set_title(t, fontsize=7)
        ax.set_ylabel(ylabel if ax is axes[0] else "")
    tick_ylim(axes[0], lo, hi)
    sns.despine(fig)
    fig.tight_layout()
    save(fig, name)


def median_curves(ax, XY, edges, what):
    """Per session, median y per bin of x (>= min_bin frames); per group, mean ± SD over sessions (bins with
    >= min_sessions sessions). XY[g] = [(animal id, x, y) per session] of group g. Returns the drawn x and y values."""
    cen = (edges[:-1] + edges[1:]) / 2
    report(f"{what} (per-session median per bin with >= {min_bin} frames; mean ± SD over sessions; bins with >= "
           f"{min_sessions} sessions drawn):")
    xs, ys = [], []
    for xy, title, c in zip(XY, titles, GROUP_COLORS):
        M, N = [], []
        for _, x, y in xy:
            b = np.digitize(x, edges) - 1
            n_b = np.array([(b == i).sum() for i in range(len(cen))])
            M.append([np.median(y[b == i]) if n_b[i] >= min_bin else np.nan for i in range(len(cen))])
            N.append(np.where(n_b >= min_bin, n_b, 0))
        M, N = np.array(M), np.array(N)
        k = np.isfinite(M).sum(0) >= min_sessions
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # bins with no sessions stay NaN
            mu, sd = np.nanmean(M, 0), np.nanstd(M, 0, ddof=1)
        ax.plot(cen[k], mu[k], color=c, marker="o", ms=3, mfc="w", lw=1, label=title)
        ax.fill_between(cen[k], (mu - sd)[k], (mu + sd)[k], color=c, alpha=0.2, lw=0)
        report(f"    {title}: {n_str(N[:, k].sum(), 'frames', np.array([i for i, _, _ in xy])[np.isfinite(M[:, k]).any(1)])}")
        xs.append(cen[k])
        ys += [(mu - sd)[k], (mu + sd)[k]]
    return np.concatenate(xs), np.concatenate(ys)


def contour_row(axes, XY, bins, ts=titles):
    """Per group: each session's 2D histogram of (x, y) as a fraction of its frames, averaged over sessions; filled
    contours of log10 fraction (log_levels, same in every group). XY[g] = [(animal id, x, y) per session]."""
    xc, yc = (bins[0][:-1] + bins[0][1:]) / 2, (bins[1][:-1] + bins[1][1:]) / 2
    for ax, xy, title in zip(axes, XY, ts):
        H = np.mean([np.histogram2d(x, y, bins=bins)[0].T / len(x) for _, x, y in xy], 0)
        cf = ax.contourf(xc, yc, np.log10(np.where(H > 0, H, np.nan)), levels=log_levels, cmap="Greys")
        ax.set_title(title, fontsize=7)
        report(f"    {title}: {n_str(sum(len(x) for _, x, _ in xy), 'frames', [i for i, _, _ in xy])}")
    return cf


def log_xticks(ax):
    ax.set_xlim(omega_edges[0], omega_edges[-1])
    ax.set_xticks([0, 1, 2, 3], ["1", "10", "100", "1000"])


def head_axes(ax):
    """Head frame (skull_reference_geometry.json: x = nose, y = left eye, z = x × y = up; origin between the eyes),
    seen from the right side and a little above (y points into the page). Curved arrows = + (right-hand) rotation:
    + roll = right ear down, + pitch = nose down, + yaw = nose left. Dashed head = + 20 deg pitch."""
    P = np.array([[1, -0.1], [0.4, 0.3], [0, 1]])   # 3D (x, y, z) -> 2D
    prof = np.array([[14, -1], [10, 2], [5, 4], [-2, 6], [-10, 7], [-17, 5], [-21, 1], [-20, -4], [-12, -6],
                     [-4, -6], [4, -4], [10, -3], [14, -1]])   # mm, side profile (x, z) at y = 0
    for th, ls, fc in ((0, "-", "0.88"), (np.radians(20), "--", "none")):
        x, z = prof[:, 0] * np.cos(th) + prof[:, 1] * np.sin(th), -prof[:, 0] * np.sin(th) + prof[:, 1] * np.cos(th)
        ax.fill(*(np.c_[x, np.zeros(len(x)), z] @ P).T, fc=fc, ec="0.55", lw=0.6, ls=ls, zorder=0)
    ax.plot(*(np.array([0, -6, 1]) @ P), "o", ms=2.5, color="0.3")   # right eye
    E, L, r = np.eye(3), 32, 5
    arrow = dict(arrowstyle="-|>", color="k", lw=0.8, mutation_scale=6)
    labels = (("x (nose)", 6, 300, "+ roll:\nright ear down", (0, -1), dict(ha="center", va="top"), {}),
              ("y (left)", 14, 480, "+ pitch:\nnose DOWN", (1, 0), dict(ha="left", va="center"),
               dict(fontweight="bold", fontsize=7)),
              ("z (up)", 6, 420, "+ yaw:\nnose left", (-1, 0), dict(ha="right", va="center"), {}))
    for k, (name, name_off, t_end, lab, off, al, kw) in enumerate(labels):
        ax.annotate("", xy=E[k] * L @ P, xytext=(0, 0), arrowprops=arrow, annotation_clip=False)
        ax.text(*(E[k] * (L + name_off) @ P), name, ha="center", va="center", fontsize=6, color="0.3")
        u, v = E[(k + 1) % 3], E[(k + 2) % 3]   # u -> v is + rotation about axis k
        t = np.radians(np.linspace(t_end - 280, t_end, 60))   # arrowhead at t_end
        c = E[k] * 0.8 * L
        arc = (c + r * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * v)) @ P
        ax.plot(*arc[:-2].T, color="k", lw=0.8)
        ax.annotate("", xy=arc[-1], xytext=arc[-3], arrowprops=arrow, annotation_clip=False)
        ax.text(*(c @ P + (r + 4) * np.array(off)), lab, fontsize=kw.pop("fontsize", 6), **al, **kw)
    ax.set_aspect("equal")
    ax.axis("off")


# %% Supp figure, single page (17 cm wide)
# Rows 1-2 (A-C horizontal, D-F vertical): version velocity vs head velocity on the version axis, B-D frames.
# Row 3 (G-I): counter-pitch (static). Row 4: J head axes, K gain by |head velocity| bin, L slip per session.
# METHODS: contours = contour_row for the youngest and oldest group (session histograms as a fraction of frames,
# averaged over sessions); median curves = median_curves, all groups (per-session median per bin, mean ± SD over
# sessions); gain = -OLS slope of version on head velocity; slip = SD of version + head velocity (gaze velocity);
# gain by |head velocity| bin = per-session gain per bin, mean ± SD over sessions (bins with >= min_sessions drawn).
report("\n=== single-page figure ===")
YO = [0, len(groups) - 1]   # youngest and oldest group (contours)
ts_yo = [titles[i] for i in YO]
gain_cen = (np.array(gain_bins[:-1]) + np.array(gain_bins[1:])) / 2
with plt.rc_context({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6,
                     "ytick.labelsize": 6, "legend.fontsize": 6}):
    # rows 1-3 and row 4 in separate subfigures, so the contour colorbars do not set row 4's column margins
    fig = plt.figure(figsize=(17 / 2.54, 21 / 2.54), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[3, 1.1])
    ax = top.subplot_mosaic([["hy", "ho", "hm", "hg"], ["vy", "vo", "vm", "vg"], ["py", "po", "pm", "pg"]])
    ax.update(bottom.subplot_mosaic([["head", "kh", "kv", "sh", "sv"]], width_ratios=[1.3, 1, 1, 0.75, 0.75]))

    # rows 1-2: version velocity vs head velocity; dashed = gain 1 (eye = -head)
    for a, (nm, _) in AXES.items():
        XY = [[(R.id, *SESS[id(R)]["he"][a]) for R in group if SESS[id(R)]["he"]] for group in groups]
        report(f"{'A' if a == 'h' else 'D'} {nm} contours (B-D frames; session histograms averaged):")
        pair = [ax[f"{a}y"], ax[f"{a}o"]]
        cf = contour_row(pair, [XY[i] for i in YO], vel_hist, ts_yo)
        for c in pair:
            c.plot(vel_hist[1][[-1, 0]], vel_hist[1][[0, -1]], ls="--", color="0.6", lw=0.8)
            c.axhline(0, color="0.8", lw=0.5)
            c.axvline(0, color="0.8", lw=0.5)
            c.set(xlim=(vel_hist[0][0], vel_hist[0][-1]), ylim=(vel_hist[1][0], vel_hist[1][-1]),
                  xlabel=f"head velocity (deg/s)\non {nm} eye axis")
        pair[0].set_ylabel(f"{nm} version velocity (deg/s)")
        pair[1].tick_params(labelleft=False)
        top.colorbar(cf, ax=pair, label="log10 fraction of frames", shrink=0.8, aspect=15)

        m = ax[f"{a}m"]
        xs, ys = median_curves(m, XY, vel_edges,
                               f"{'B' if a == 'h' else 'E'} median {nm} version velocity per head-velocity bin")
        xmax = np.abs(xs).max() + 2.5
        m.plot([-xmax, xmax], [xmax, -xmax], ls="--", color="0.7", lw=0.8, zorder=0)
        m.axhline(0, color="0.8", lw=0.5)
        xt = MaxNLocator(5, steps=[1, 2, 2.5, 5, 10], symmetric=True).tick_values(-xmax, xmax)
        m.set_xticks(xt)
        m.set(xlim=(xt[0], xt[-1]), xlabel=f"head velocity (deg/s)\non {nm} eye axis",
              ylabel="median version velocity (deg/s)", title=f"{nm}, all groups")
        tick_ylim(m, np.nanmin(ys), np.nanmax(ys))

        g = ax[f"{a}g"]
        session_points(g, f"gain_{a}")
        g.axhline(0, color="0.8", lw=0.5)
        g.set(ylabel="compensatory gain (−slope)", title=nm)
        tick_ylim(g, 0)
    ax["hm"].legend(frameon=False)

    # row 3: counter-pitch
    XY = [[(R.id, *SESS[id(R)]["pe"]) for R in group if SESS[id(R)]["pe"] is not None] for group in groups]
    report("G counter-pitch contours (intersaccadic frames; session histograms averaged):")
    pair = [ax["py"], ax["po"]]
    cf = contour_row(pair, [XY[i] for i in YO], pitch_hist, ts_yo)
    for c in pair:
        c.axhline(0, color="0.8", lw=0.5)
        c.set(xlim=(pitch_hist[0][0], pitch_hist[0][-1]), ylim=(pitch_hist[1][0], pitch_hist[1][-1]),
              xlabel="head pitch (deg)\n+ = nose down")
    pair[0].set_ylabel("vertical version (deg), + = up")
    pair[1].tick_params(labelleft=False)
    top.colorbar(cf, ax=pair, label="log10 fraction of frames", shrink=0.8, aspect=15)
    m = ax["pm"]
    _, ys = median_curves(m, XY, pitch_edges, "H median vertical version position per head-pitch bin")
    m.axhline(0, color="0.8", lw=0.5)
    m.set(xlim=(pitch_edges[0], pitch_edges[-1]), xlabel="head pitch (deg)\n+ = nose down",
          ylabel="median vertical version (deg)", title="counter-pitch, all groups")
    tick_ylim(m, np.nanmin(ys), np.nanmax(ys))
    session_points(ax["pg"], "cp_slope")
    ax["pg"].axhline(0, color="0.8", lw=0.5)
    ax["pg"].set(ylabel="slope (deg/deg)", title="counter-pitch")
    tick_ylim(ax["pg"])

    # row 4: head axes; gain by |head velocity| bin; slip
    head_axes(ax["head"])
    vals = []
    for a, (nm, _) in AXES.items():
        report(f"K {nm} gain per |head velocity| bin (deg/s)   (figure: mean ± SD over sessions; bins with >= "
               f"{min_sessions} sessions drawn)")
        cols = [f"gb_{a}_{i}" for i in range(len(gain_cen))]
        for gi, (title, c) in enumerate(zip(titles, GROUP_COLORS)):
            d = S[S.gi == gi]
            k = (d[cols].count() >= min_sessions).to_numpy()
            mu, sd = d[cols].mean().to_numpy(), d[cols].std().to_numpy()
            ax[f"k{a}"].plot(gain_cen[k], mu[k], color=c, marker="o", ms=3, mfc="w", lw=1, label=title)
            ax[f"k{a}"].fill_between(gain_cen[k], (mu - sd)[k], (mu + sd)[k], color=c, alpha=0.2, lw=0)
            report(f"    {title}: " + (", ".join(f"{gain_bins[i]}-{gain_bins[i + 1]}: {n_str(d[f'n_{col}'][d[col].notna()].sum(), 'frames', d.id[d[col].notna()])}"
                                                for i, col in enumerate(cols) if k[i]) or "none drawn"))
            vals += [(mu - sd)[k], (mu + sd)[k]]
        ax[f"k{a}"].axhline(0, color="0.8", lw=0.5)
        ax[f"k{a}"].set(xlim=(0, gain_bins[-1]), xlabel=f"|head velocity| (deg/s)\non {nm} eye axis", title=nm)
    vals = np.concatenate(vals)
    for a in AXES:
        tick_ylim(ax[f"k{a}"], min(0, np.nanmin(vals)), np.nanmax(vals))
    ax["kh"].set_ylabel("compensatory gain")
    ax["kv"].tick_params(labelleft=False)

    for a, (nm, _) in AXES.items():
        session_points(ax[f"s{a}"], f"slip_{a}")
        ax[f"s{a}"].set(ylabel="", title=nm)
    hi = max(ax["sh"].get_ylim()[1], ax["sv"].get_ylim()[1])
    for a in AXES:
        tick_ylim(ax[f"s{a}"], 0, hi)
    ax["sh"].set_ylabel("slip SD (deg/s)")
    ax["sv"].tick_params(labelleft=False)
    for a in AXES:   # narrow panels: short group labels
        ax[f"s{a}"].set_xticks(range(len(titles)), [t.replace("EO ", "") for t in titles], rotation=0)
        ax[f"s{a}"].set_xlabel("EO (days)")

    for key, letter in zip(["hy", "hm", "hg", "vy", "vm", "vg", "py", "pm", "pg", "head", "kh", "sh"], "ABCDEFGHIJKL"):
        ax[key].annotate(letter, (0, 1), xycoords="axes fraction", xytext=(-24, 6), textcoords="offset points",
                         fontsize=9, fontweight="bold", va="bottom")
    for v in ax.values():
        sns.despine(ax=v)
    save(fig, " head stability")

    # head axes alone, for reuse in other figures
    fig, axh = plt.subplots(figsize=(4 / 2.54, 4 / 2.54))
    head_axes(axh)
    if SAVE_FIGS:
        save_fig(fig, "head axes")


# %% A: head |ω| distributions (session-normalized, averaged over sessions), all vs intersaccadic frames (old, replaced by the single-page figure)
# fig, axes = plt.subplots(1, 2, figsize=(5, 2.2), sharey=True)
# xc = (omega_edges[:-1] + omega_edges[1:]) / 2
# for ax, k, t in zip(axes, ("all", "isi"), (f"{state}, all frames", f"{state}, intersaccadic")):
#     for group, title, c in zip(groups, titles, GROUP_COLORS):
#         ax.plot(xc, np.mean([SESS[id(R)]["hist"][k] for R in group], 0), color=c, lw=1, label=title)
#     log_xticks(ax)
#     ax.set_xlabel("head |ω| (deg/s)")
#     ax.set_title(t, fontsize=7)
# axes[0].set_ylabel("fraction of frames")
# tick_ylim(axes[0], 0)
# axes[-1].legend(fontsize=6, frameon=False)
# sns.despine(fig)
# fig.tight_layout()
# save(fig, "A head speed distribution")
# summary_pair(["om_all", "om_isi"], "A median head speed", ["all frames", "intersaccadic"], "median head |ω| (deg/s)", 0)


# %% B: variance of version velocity explained by head rotation (old, replaced by the single-page figure)
# summary_pair(["r2_yaw", "r2_pitch"], "B variance explained", ["head yaw → horizontal eye", "head pitch → vertical eye"],
#              "CV R² (eye on head velocity)", 0)


# %% C: version velocity vs head velocity (per-session median per head-velocity bin, mean ± SD over sessions); gain (old, replaced by the single-page figure)
# # per session
# fig, axes = plt.subplots(1, 2, figsize=(5, 2.4), sharey=True)
# meds = []
# for ax, a in zip(axes, AXES):
#     XY = [[(R.id, *SESS[id(R)]["he"][a]) for R in group if SESS[id(R)]["he"]] for group in groups]
#     xs, ys = median_curves(ax, XY, vel_edges, f"C median {AXES[a][0]} version velocity per head-velocity bin")
#     meds.append(ys)
#     xmax = np.abs(xs).max() + 2.5
#     ax.plot([-xmax, xmax], [xmax, -xmax], ls="--", color="0.7", lw=0.8, zorder=0)   # gain 1
#     ax.axhline(0, color="0.8", lw=0.5)
#     xt = MaxNLocator(5, steps=[1, 2, 2.5, 5, 10], symmetric=True).tick_values(-xmax, xmax)
#     ax.set_xticks(xt)
#     ax.set_xlim(xt[0], xt[-1])
#     ax.set_xlabel(f"head velocity, {AXES[a][0]} version axis (deg/s)")
#     ax.set_title(AXES[a][0], fontsize=7)
# axes[0].set_ylabel("median version velocity (deg/s)")
# tick_ylim(axes[0], np.nanmin(np.concatenate(meds)), np.nanmax(np.concatenate(meds)))
# axes[-1].legend(fontsize=6, frameon=False)
# sns.despine(fig)
# fig.tight_layout()
# save(fig, "C version vs head velocity")
# summary_pair(["gain_h", "gain_v"], "C compensatory gain", ["horizontal", "vertical"], "compensatory gain", 0)

# # C contours (from vor_v2): 2D histogram of version vs head velocity on the B-D frames, per group (contour_row);
# # dashed = gain 1 (eye = -head)
# for a in AXES:
#     report(f"C contours, {AXES[a][0]} (B-D frames; session histograms averaged):")
#     XY = [[(R.id, *SESS[id(R)]["he"][a]) for R in group if SESS[id(R)]["he"]] for group in groups]
#     fig, axes = plt.subplots(1, len(groups), figsize=(2.2 * len(groups) + 0.8, 2.4), sharex=True, sharey=True,
#                              layout="constrained")
#     cf = contour_row(axes, XY, vel_hist)
#     for ax in axes:
#         ax.plot(vel_hist[1][[-1, 0]], vel_hist[1][[0, -1]], ls="--", color="0.6", lw=0.8)   # gain 1
#         ax.axhline(0, color="0.8", lw=0.5)
#         ax.axvline(0, color="0.8", lw=0.5)
#         ax.set_xlabel(f"head velocity, {AXES[a][0]} version axis (deg/s)", fontsize=6)
#     axes[0].set(xlim=(vel_hist[0][0], vel_hist[0][-1]), ylim=(vel_hist[1][0], vel_hist[1][-1]),
#                 ylabel=f"{AXES[a][0]} version velocity (deg/s)")
#     fig.colorbar(cf, ax=axes, label="log10 fraction of frames", shrink=0.8)
#     sns.despine(fig)
#     save(fig, f"C version vs head velocity contours {AXES[a][0]}")


# %% D: slip per session (old, replaced by the single-page figure)
# summary_pair(["slip_h", "slip_v"], "D slip", ["horizontal", "vertical"], "slip SD (deg/s)", 0)


# %% E: compensatory gain by |head velocity| bin, per axis (per-session gain per bin, mean ± SD over sessions) (old, replaced by the single-page figure)
# gain_cen = (np.array(gain_bins[:-1]) + np.array(gain_bins[1:])) / 2
# fig, axes = plt.subplots(1, 2, figsize=(5, 2.4), sharey=True)
# vals = []
# for ax, a in zip(axes, AXES):
#     report(f"E {AXES[a][0]} gain per |head velocity| bin (deg/s)   (figure: mean ± SD over sessions; bins with >= "
#            f"{min_sessions} sessions drawn)")
#     cols = [f"gb_{a}_{i}" for i in range(len(gain_cen))]
#     for gi, (title, c) in enumerate(zip(titles, GROUP_COLORS)):
#         d = S[S.gi == gi]
#         k = (d[cols].count() >= min_sessions).to_numpy()
#         mu, sd = d[cols].mean().to_numpy(), d[cols].std().to_numpy()
#         ax.plot(gain_cen[k], mu[k], color=c, marker="o", ms=3, mfc="w", lw=1, label=title)
#         ax.fill_between(gain_cen[k], (mu - sd)[k], (mu + sd)[k], color=c, alpha=0.2, lw=0)
#         report(f"    {title}: " + (", ".join(f"{gain_bins[i]}-{gain_bins[i + 1]}: {n_str(d[f'n_{col}'][d[col].notna()].sum(), 'frames', d.id[d[col].notna()])}"
#                                             for i, col in enumerate(cols) if k[i]) or "none drawn"))
#         vals += [(mu - sd)[k], (mu + sd)[k]]
#     ax.axhline(0, color="0.8", lw=0.5)
#     ax.set_xlim(0, gain_bins[-1])
#     ax.set_xlabel(f"|head velocity|, {AXES[a][0]} version axis (deg/s)")
#     ax.set_title(AXES[a][0], fontsize=7)
# axes[0].set_ylabel("compensatory gain")
# vals = np.concatenate(vals)
# tick_ylim(axes[0], min(0, np.nanmin(vals)), np.nanmax(vals))
# axes[-1].legend(fontsize=6, frameon=False)
# sns.despine(fig)
# fig.tight_layout()
# save(fig, "E gain by head speed")


# %% F: counter-pitch (static, from vor_v2): vertical version position vs head pitch, intersaccadic frames (old, replaced by the single-page figure)
# # Contours per group (contour_row), median per pitch bin (median_curves), per-session slope (cp_slope).
# XY = [[(R.id, *SESS[id(R)]["pe"]) for R in group if SESS[id(R)]["pe"] is not None] for group in groups]
# fig, axes = plt.subplots(1, len(groups) + 2, figsize=(2.2 * (len(groups) + 2), 2.4), layout="constrained")
# for ax in axes[1:len(groups)]:
#     ax.sharex(axes[0])
#     ax.sharey(axes[0])
#     ax.tick_params(labelleft=False)
# report("F contours (intersaccadic frames; session histograms averaged):")
# cf = contour_row(axes[:len(groups)], XY, pitch_hist)
# for ax in axes[:len(groups)]:
#     ax.axhline(0, color="0.8", lw=0.5)
#     ax.set_xlabel("head pitch (deg)")
# axes[0].set(xlim=(pitch_hist[0][0], pitch_hist[0][-1]), ylim=(pitch_hist[1][0], pitch_hist[1][-1]),
#             ylabel="vertical version position (deg)")
# fig.colorbar(cf, ax=axes[:len(groups)], label="log10 fraction of frames", shrink=0.8)
# ax = axes[-2]
# xs, ys = median_curves(ax, XY, pitch_edges, "F median vertical version position per head-pitch bin")
# ax.axhline(0, color="0.8", lw=0.5)
# ax.set_xlim(pitch_edges[0], pitch_edges[-1])
# ax.set_xlabel("head pitch (deg)")
# ax.set_ylabel("median vertical version (deg)")
# ax.set_title("median per pitch bin", fontsize=7)
# tick_ylim(ax, np.nanmin(ys), np.nanmax(ys))
# ax.legend(fontsize=6, frameon=False)
# session_points(axes[-1], "cp_slope")
# axes[-1].axhline(0, color="0.8", lw=0.5)
# axes[-1].set_ylabel("slope (deg/deg)")
# axes[-1].set_title("per session, mean ± SD", fontsize=7)
# tick_ylim(axes[-1])
# sns.despine(fig)
# save(fig, "F counter-pitch")


# %% stats file
if SAVE_FIGS and SAVELOC is not None:
    (SAVELOC / f"suppfig stats{fig_tag}.txt").write_text("\n".join(stats_lines) + "\n")
