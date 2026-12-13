# %% main script to run data loading, cleaning, and saccade extraction for a session
# main init
#
# TOTAL ANGULAR VELOCITY ANALYSIS OF HEAD? or during locomotion?
#
# Set your paths in local_config.py (copy local_config.py.example to get started): cd /Users/benjaminscholl/Documents/eyetools/
import sys
import warnings
sys.path.insert(0, "")  # ensure cwd is on path so local_config.py is found
from setup_check import local_config
sys.path.insert(0, local_config.EYETOOLS_ROOT)
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from analyses.helper_functions import (NORMAL_IDS, DELAYED_IDS, delayed_groups, FS, EO_BINS, EYE_COLOR, HEAD_COLOR,
                                       eo_groups, head_signal, eye_signal, clean_runs, run_xcorr,
                                       set_style, save_fig, plot_mean_se, unwrap_deg)
from scipy.stats import chi2
from scipy.spatial.transform import Rotation
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
set_style()

# LOAD SAVED DATA
with open("./analyses/results.pkl", "rb") as f:
    Results = pickle.load(f)

# SETTINGS
SAVE_FIGS = True
compare_delayed = False   # True: normal EO 8-20 vs. all delayed sessions
fig_tag = " delayed" if compare_delayed else ""   # appended to saved figure names
exclude_sessions = True              # True: drop EXCLUDE sessions
EXCLUDE = ((757, 2), (757, 3))       # (id, EO): LE horizontal tracking jitter, RE untracked
EXCLUDE_HEAD = ((402, 4),)           # (id, EO): head-pose flips, 3109 single-frame yaw steps > 10 deg; eye-only scripts keep it

if exclude_sessions:
    Results = [R for R in Results if (R.id, R.eo) not in EXCLUDE]
EXCLUDE_GEOM = ("session_2025-06-29_ferret_753_EyeCameras_P31_EO3_analyzable_output",    # bad skull reference geometry
                "session_2025-07-01_ferret_757_EyeCameras_P33_EO5_analyzable_output",    # (mirrored: 753 EO3, 757 EO5 not __2;
                "session_2025-07-11_ferret_757_EyeCamera_P43_E15__1_analyzable_output")  # neither chirality: 757 EO15)
Results = [R for R in Results if (R.id, R.eo) not in EXCLUDE_HEAD and R.session not in EXCLUDE_GEOM]

# OTHER SETTINGS
EYE_AXIS = {"h": {"LE": (-0.47, -0.52, 0.71), "RE": (-0.47, 0.52, 0.71)},
            "v": {"LE": (0.74, -0.68, 0.0),   "RE": (-0.73, -0.68, 0.0)}} #regression coefficients for projecting head velocity onto each eye's axis
flip_eye = "LE"          # LE horizontal is flipped to match RE, so both eyes can be pooled
gaze_pad = (12, 20)      # frames excluded before gaze-event onset / after its end (see fixation cell)
nan_margin = 36          # frames excluded around each eye's tracking gaps (NaN), per eye
min_frames = 500         # minimum fixation frames for a session's cross-correlation
max_lag = 15             # frames (125 ms), eye-head cross-correlation
min_run = 4 * max_lag    # frames, shortest fixation run worth correlating

if compare_delayed:
    groups, titles = delayed_groups(Results, normal_ids=NORMAL_IDS, delayed_ids=DELAYED_IDS)
    GROUP_COLORS = ["#222222", "#d62728"]
else:
    groups, titles = eo_groups(Results, pool_by_eo=True, eo_bins=EO_BINS, normal_ids=NORMAL_IDS)
    GROUP_COLORS = sns.color_palette("Greys", len(groups) + 1)[1:]   # AGE_COLORS has 3: zip dropped the 4th group

for group, title in zip(groups, titles):
    print(f"{title}: {len(group)} sessions, {len(set(R.id for R in group))} animals")

# find "fixation frames", periods of time outside gaze shifts: 
# per eye, frames within nan_margin of tracking gaps are also excluded
# FIX = fixation frames (per eye)

FIX = {}
for R in Results:
    gs = np.zeros(len(R.LE_vx), bool)
    for df in (R.df_LEgaze, R.df_REgaze):
        for o, p in zip(df.onset, df.peak):
            gs[max(0, o - gaze_pad[0]):p + gaze_pad[1] + 1] = True
    FIX[id(R)] = {eye: ~gs & (np.convolve(~np.isfinite(eye_signal(R, eye, "vx")), 
                                          np.ones(2 * nan_margin + 1), "same") == 0)
                  for eye in ("LE", "RE")}


# %% eye-head velocity cross-correlation, horizontal and vertical (fixation frames)
# METHODS: per session and component, cross-correlation of head velocity (reprojected onto each eye's
# horizontal / vertical axis, EYE_AXIS) and eye velocity (horizontal / vertical) over contiguous fixation NaN-free runs (>= min_run frames), z-scored per run,
# length-weighted over runs and both eyes (NaN with < min_frames frames). Top: mean +- SEM across
# sessions per group. Bottom: per group, sessions (points) and mean +- SEM (open markers) of magnitude (largest |cc|)
# and its lag (ms, + = eye lags head); o = horizontal, ^ = vertical.

lags = np.arange(-max_lag, max_lag + 1)
comps = (("horizontal", "h", "vx", "o"), ("vertical", "v", "vy", "^"))
XC = {}

for group in groups:
    for R in group:
        for comp, axis, ekey, _ in comps:
            acc, weight = np.zeros(len(lags)), 0
            for eye in ("LE", "RE"):
                h = sum(a * head_signal(R, n) for a, n in zip(EYE_AXIS[axis][eye], ("roll_v", "pitch_v", "yaw_v")))
                e = eye_signal(R, eye, ekey, flip_eye)
                for a, b in clean_runs(FIX[id(R)][eye] & np.isfinite(h) & np.isfinite(e), min_run):
                    cc = run_xcorr(h[a:b], e[a:b], max_lag)
                    if cc is not None:
                        acc += cc * (b - a)
                        weight += b - a
            XC[id(R), comp] = acc / weight if weight >= min_frames else np.full(len(lags), np.nan)

fig, axes = plt.subplots(2, 2, figsize=(6, 4.6))

for ax, (comp, axis, ekey, _) in zip(axes[0], comps):
    for group, title, c in zip(groups, titles, GROUP_COLORS):
        cc = np.array([XC[id(R), comp] for R in group if np.isfinite(XC[id(R), comp]).all()])
        plot_mean_se(ax, lags / FS * 1000, cc, c, title, min_n=2)
    ax.axvline(0, color="0.8", lw=0.5)
    ax.axhline(0, color="0.8", lw=0.5)
    ax.set(title=comp, xlabel="eye lag re head (ms)", ylabel=f"correlation (head vs eye {ekey})")
    ax.legend(fontsize=4)

rng = np.random.default_rng(0)

for k, (comp, axis, ekey, marker) in enumerate(comps):
    dx = (k - 0.5) * 0.3    # horizontal left, vertical right of each group
    for j, (group, title, c) in enumerate(zip(groups, titles, GROUP_COLORS)):
        cc = np.array([XC[id(R), comp] for R in group if np.isfinite(XC[id(R), comp]).all()])
        if len(cc) == 0:
            continue
        i = np.argmax(np.abs(cc), axis=1)
        for ax, y in zip(axes[1], (np.abs(cc[np.arange(len(cc)), i]), lags[i] / FS * 1000)):
            ax.scatter(j + dx + rng.uniform(-0.05, 0.05, len(y)), y, s=8, color=c, marker=marker, alpha=0.6)
            ax.errorbar(j + dx, y.mean(), yerr=y.std(ddof=1) / np.sqrt(len(y)) if len(y) > 1 else 0,
                        color="k", marker=marker, ms=5, mfc="w", capsize=2, label=comp if j == 0 else None)

for ax, ylabel in zip(axes[1], ("peak |correlation|", "lag of peak (ms)")):
    ax.set(xticks=range(len(groups)), xticklabels=titles, ylabel=ylabel)
    
axes[1, 0].set(ylim=(0, None))
axes[1, 1].axhline(0, color="0.8", lw=0.5)
axes[1, 0].legend(fontsize=4)
sns.despine(fig)
fig.tight_layout()

if SAVE_FIGS:
    save_fig(fig, "eye-head xcorr fixation" + fig_tag)




# %% eye-head cross-correlation during head saccades, velocity and acceleration (moved from eye_head_v2 B.4)
# Complements eye_head_v2 B / B.2 and the fixation cross-correlation above: do eye and head move together (+) or opposite (-, counter-rotation), and with what lag?
# Restricted to head saccades, so it is distinct from VOR (continuous head motion).
# METHODS: head saccades with amp_3d >= xc_min_amp deg. Head and eye-in-head velocity (deg/s, np.gradient) about each
# head saccade's own 3D axis (as eye_head_v2 B; + = with the head); acceleration = np.gradient once more. For each head saccade and eye, Pearson r between head velocity
# over [onset, peak + xc_post) and eye velocity shifted by lag L (+ = eye xc_lags head), L in +-xc_lag frames; eye
# saccade frames are kept. Per-session mean over head saccades x eyes (>= min_ev), then mean +- SEM across sessions.
# Chance: the same with the eye taken from random frames >= 10 s away (xc_n_shift circular offsets, same head axis);
# excess = real - chance. Per session: xc_pos_r / xc_pos_lag = peak positive excess r and its lag (ms), xc_neg_r /
# xc_neg_lag = most negative excess r and its lag (ms), xc_lags searched in +-xc_lag.
# METHODS: 3D head-saccade axis: head rotation from yaw-pitch-roll (ZYX, as the pipeline); axis = rotation vector of
# onset -> peak in the head frame at onset (amp_3d = its angle). Eye-in-head direction = pipeline gaze vector rotated
# into the head frame. Head saccades with a head-pose flip (yaw step > yaw_jump) in [onset - 5, peak + 5] are dropped.
# METHODS: group trend per measure: LMM measure ~ group index, random intercept per ferret, LRT vs intercept-only
# (ML), chi2 1 df, Holm-corrected over the four measures of each signal.
# RESULT (2026-12-10, head saccades >= 20 deg): velocity: + peak r ~0.19 at ~-100 ms, - peak r ~-0.27 at ~+50 ms;
# only xc_neg_lag changes with age (64 / 58 / 37 ms, p = 0.035 Holm). Acceleration: + peak ~-55 to -65 ms,
# - peak ~+20 to +35 ms; |r| rises with age: xc_pos_r 0.10 / 0.13 / 0.15 (p = 0.0009 Holm), xc_neg_r
# -0.12 / -0.15 / -0.17 (p = 0.002 Holm); lags do not change.
# INTERPRETATION: lag is peak-to-peak, not onset: the head starts first (eye_head_v2 B); a with-head eye saccade is
# launched during the head movement and peaks before head velocity peaks; the eye then counter-rotates, ~20-60 ms
# behind the head.

xc_min_amp = 20          # deg, 3D head saccade amplitude
xc_post = 12             # frames (100 ms) after head peak included in the correlated segment
xc_lag = 36              # frames (300 ms) max lag
xc_n_shift = 10          # circular eye offsets for chance
xc_signals = ("velocity", "acceleration")
yaw_jump = 10            # deg/frame: larger single-frame yaw step = head-pose flip
min_ev = 3               # head saccades x eyes for a session's curve
xc_lags = np.arange(-xc_lag, xc_lag + 1)
t_xc = xc_lags / FS * 1000


def rot_about(e0, e, axis):
    """Signed rotation (deg) taking unit vector(s) e0 to e, about axis (+ = right-handed)."""
    c = np.cross(e0, e)
    n = np.linalg.norm(c, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.arctan2(n, np.sum(e0 * e, axis=-1)) * (c @ axis) / n
    return np.degrees(np.where(n == 0, 0, out))


HEAD, ROT, EIH = {}, {}, {}
for R in Results:
    ypr = np.deg2rad(np.c_[R.yaw, R.pitch, R.roll].astype(float))
    head_ok = np.isfinite(ypr).all(1)
    head_rot = Rotation.from_euler("ZYX", np.where(head_ok[:, None], ypr, 0))
    ROT[id(R)] = (head_rot, head_ok)
    EIH[id(R)] = {}
    for eye in ("LE", "RE"):
        h = np.deg2rad(np.asarray(getattr(R, f"{eye}_gaze_horizontal_deg"), float))
        v = np.deg2rad(np.asarray(getattr(R, f"{eye}_gaze_vertical_deg"), float))
        g = np.c_[np.cos(v) * np.sin(h), (1 if eye == "LE" else -1) * np.cos(v) * np.cos(h), np.sin(v)]
        EIH[id(R)][eye] = np.where(head_ok[:, None], head_rot.inv().apply(g), np.nan)
    df = R.df_head.copy()
    on, pk = df["onset"].to_numpy().astype(int), df["peak"].to_numpy().astype(int)
    rv = (head_rot[on].inv() * head_rot[pk]).as_rotvec() if len(df) else np.zeros((0, 3))
    rv[~(head_ok[on] & head_ok[pk])] = np.nan
    df["amp_3d"] = np.degrees(np.linalg.norm(rv, axis=1))
    df[["ax0", "ax1", "ax2"]] = rv / np.linalg.norm(rv, axis=1, keepdims=True)
    jump = np.abs(np.diff(unwrap_deg(R.yaw))) > yaw_jump
    HEAD[id(R)] = df.loc[[not jump[max(o - 5, 0):p + 5].any() for o, p in zip(on, pk)]].reset_index(drop=True)


def xc_session(R, H, offsets, xc_signal):
    """Mean (over head saccades x eyes) r(head vel, eye vel shifted by lag), one row per eye offset."""
    rot, ok = ROT[id(R)]
    n, ax3 = len(R.yaw), H[["ax0", "ax1", "ax2"]].to_numpy(float)
    yaw = unwrap_deg(R.yaw)
    out = [[] for _ in offsets]
    for o, p, a3 in zip(H.onset.to_numpy(int), H.peak.to_numpy(int), ax3):
        a, b = o - xc_lag, p + xc_post + xc_lag
        if a < 0 or b > n or np.any(np.abs(np.diff(yaw[a:b])) > yaw_jump) or not np.isfinite(a3).all():
            continue
        hv = np.gradient(np.where(ok[a:b], np.degrees((rot[o].inv() * rot[a:b]).as_rotvec() @ a3), np.nan)) * FS
        if xc_signal == "acceleration":
            hv = np.gradient(hv) * FS
        h = hv[xc_lag:len(hv) - xc_lag]
        if not np.isfinite(h).all() or h.std() == 0:
            continue
        for k, off in enumerate(offsets):
            idx = (np.arange(a, b) + off) % n
            for eye in ("LE", "RE"):
                e = EIH[id(R)][eye]
                ev = np.gradient(rot_about(e[idx[xc_lag]], e[idx], a3)) * FS
                if xc_signal == "acceleration":
                    ev = np.gradient(ev) * FS
                segs = np.stack([ev[xc_lag + L:len(ev) - xc_lag + L] for L in xc_lags])
                if np.isfinite(segs).all():
                    out[k].append([np.corrcoef(h, sg)[0, 1] for sg in segs])
    return [np.nanmean(x, 0) if len(x) >= min_ev else np.full(len(xc_lags), np.nan) for x in out]


XC_HS = {}   # (xc_signal, id(R)) -> per-session measures
for xc_signal in xc_signals:
    XC_H, XC_STATS = {}, {}   # id(R) -> real / chance / excess curves; per-session measures
    rng_xc = np.random.default_rng(0)
    for R in Results:
        H = HEAD[id(R)]
        H = H[(H.amp_3d >= xc_min_amp) & (H.peak > H.onset)]
        n = len(R.yaw)
        res = xc_session(R, H, [0] + list(rng_xc.integers(int(10 * FS), n - int(10 * FS), xc_n_shift)), xc_signal)
        real, chance = res[0], np.nanmean(res[1:], 0)
        ex = real - chance
        XC_H[id(R)] = dict(real=real, chance=chance, excess=ex)
        ok_ex = np.isfinite(ex).all()
        XC_STATS[id(R)] = dict(xc_pos_r=ex.max() if ok_ex else np.nan, xc_pos_lag=t_xc[ex.argmax()] if ok_ex else np.nan,
                               xc_neg_r=ex.min() if ok_ex else np.nan, xc_neg_lag=t_xc[ex.argmin()] if ok_ex else np.nan)

    fig, axes = plt.subplots(1, 2, figsize=(5, 2), sharex=True)
    for gi, (group, title) in enumerate(zip(groups, titles)):
        for ax, k in zip(axes, ("real", "excess")):
            plot_mean_se(ax, t_xc, np.array([XC_H[id(R)][k] for R in group if np.isfinite(XC_H[id(R)][k]).all()]),
                         GROUP_COLORS[gi], title, min_n=2)
    for ax, lab in zip(axes, (f"r (head, eye {xc_signal})", "r above chance")):
        ax.axhline(0, color="0.8", lw=0.5)
        ax.axvline(0, color="0.8", lw=0.5)
        ax.set_xlabel("lag, eye after head (ms)")
        ax.set_ylabel(lab)
    axes[0].legend(fontsize=6, frameon=False)
    fig.suptitle(f"head saccades >= {xc_min_amp}°: eye-head {xc_signal} cross-correlation")
    sns.despine(fig)
    fig.tight_layout()

    if SAVE_FIGS:
        save_fig(fig, f"eye-head xcorr head saccades {xc_signal}" + fig_tag)

    xc_df = pd.DataFrame([dict(id=R.id, eo=R.eo, group=title, group_idx=gi, **XC_STATS[id(R)])
                          for gi, (group, title) in enumerate(zip(groups, titles)) for R in group])
    P = []
    for m in ("xc_pos_r", "xc_pos_lag", "xc_neg_r", "xc_neg_lag"):
        d = xc_df.dropna(subset=[m])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            full = smf.mixedlm(f"{m} ~ group_idx", d, groups=d["id"]).fit(reml=False)
            null = smf.mixedlm(f"{m} ~ 1", d, groups=d["id"]).fit(reml=False)
        P.append((m, *[d[m][d.group == t].mean() for t in titles], full.params["group_idx"], chi2.sf(2 * (full.llf - null.llf), 1)))
    print(f"head-saccade xcorr, {xc_signal}: group means " + " / ".join(titles))
    for (m, *v), p_h in zip(P, multipletests([x[-1] for x in P], method="holm")[1]):
        print(f"  {m:11s} " + " / ".join(f"{x:.3g}" for x in v[:-2]) + f"   β={v[-2]:+.3g}/group  p={v[-1]:.3g}  Holm p={p_h:.3g}")
    XC_HS.update({(xc_signal, k): v for k, v in XC_STATS.items()})
