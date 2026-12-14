## Fig 6. Locomotion: locomotor development, and the Fig 2-4 trends within state and at matched speed
#
# A standalone figure that both describes locomotor development and re-runs the key metrics within state and speed.
# Earlier Results sections point here: "trends persist when conditioned on locomotion speed and state (Fig 6)".
#
# - **A1.** Example head trajectory of a mature kit (EO 9-20), 30 s, colored by speed.
# - **A.** Distributions of locomotion speed, by group. Summary: fraction of time running, median speed.
# - **B.** Maximum speed (what kits can do) vs median running speed (what they choose to do), per session
#          (from locomotion_v2 section 3).
# - **C.** Pupil size vs locomotion speed, by group (pupil cleaning from pupil_v2). Summary: running - stationary.
# - **D.** Head |ω| vs body speed: conditional 2D histogram + median per speed bin, log-log axes, by group (from
#          locomotion_v2 section 1). Head-speed coupling = Pearson r of log|ω| and log speed (how tightly locomotion
#          drives the head), per session. Per session: coupling r and stationary |ω|.
# - **E.** Compensatory gain by head-speed bin, stationary vs running, by group (gain as suppfig_head_stability C).
# - **F.** Key metrics recomputed within state (stationary vs running), by group: saccade rate, residual slip. (Head-speed coupling is defined across speeds: D.)
# - **G.** Key metrics at matched speed (per speed bin), by group: saccade rate, slip (from locomotion_v2
#          sections 4 and 7).


# %% Figure 6: locomotion across EO groups (each panel saved as its own figure)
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
from scipy.ndimage import gaussian_filter
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.ticker import MaxNLocator
import seaborn as sns
from analyses.helper_functions import (NORMAL_IDS, FERRET_COLORS, LOCO_COLORS, EO_BINS, FS, eo_groups,
                                       unwrap_deg, eye_signal, head_signal, running_mask, set_style, save_fig)
set_style()

with open("./analyses/results.pkl", "rb") as f:
    Results = pickle.load(f)

# SETTINGS
SAVE_FIGS = True                      # figures + stats file
eo_bins = EO_BINS                     # EO groups to compare
EXCLUDE = ((757, 2), (757, 3))        # (id, EO): LE horizontal tracking jitter, RE untracked
EXCLUDE_HEAD = ((402, 4),)            # (id, EO): head-pose flips
EXCLUDE_GEOM = ("session_2025-06-29_ferret_753_EyeCameras_P31_EO3_analyzable_output",    # bad skull reference geometry
                "session_2025-07-01_ferret_757_EyeCameras_P33_EO5_analyzable_output",    # (mirrored: 753 EO3, 757 EO5 not __2;
                "session_2025-07-11_ferret_757_EyeCamera_P43_E15__1_analyzable_output")  # neither chirality: 757 EO15)
Results = [R for R in Results if (R.id, R.eo) not in EXCLUDE + EXCLUDE_HEAD and R.session not in EXCLUDE_GEOM]

flip_eye = "LE"                       # head frame: eye + = head yaw +, gaze = yaw + eye
speed_threshold, min_bout = 20, 30    # running_mask (mm/s, frames): running = >= 20 mm/s bout; stationary = tracked,
                                      # not running
example = (420, 13, 235, 30)          # A1: (id, EO, start s, duration s) of the example trajectory
example_vmax = 400                    # mm/s: top of the A1 speed color scale (EO 9-20 95th percentile 330)
yaw_jump = 10                         # deg/frame: head-pose flip; frames within 5 of one are dropped
speed_edges = np.array([0, 25, 50, 100, 150, 200, 300, 400, 600])   # mm/s, body speed bins (C, G)
stat_max = 300                        # mm/s: matched-speed tests use bins below this (every group has coverage)
log_speed_edges = np.linspace(0, 3, 31)   # log10 mm/s histogram bins (A, D 2D histogram)
d_edges = np.arange(0, 3.01, 0.25)        # log10 mm/s bins for median |ω| (D)
fit_lo, fit_hi = speed_threshold, 300   # mm/s: speed range of the coupling r (D; moving; every group has coverage)
min_col = 0.002                       # D contours: speed columns with < this fraction of frames are blank
contour_sigma = 1                     # D contours: gaussian smoothing of the 2D histogram (bins)
sustain = 60                          # frames (0.5 s): running mean of speed for maximum speed (B)
omega_edges = np.linspace(-0.5, 3, 36)    # log10 deg/s, 2D histogram (D)
eye_max = 15                          # deg: pupil NaN where |eye x| or |eye y| >= this (pupil_v2)
outlier_sd = 5                        # robust SDs from the eye's session median -> pupil NaN (pupil_v2)
sacc_pad = (6, 12)                    # frames masked before onset / after peak of every saccade and gaze shift
                                      # (supp fig uses (12, 20): that leaves ~0-400 running frames per session)
nan_margin = 6                        # frames masked around eye-tracking gaps (either eye)
gain_max_head = 180                   # deg/s: slip (F, G) uses intersaccadic frames with head |ω| <= this (supp fig)
gain_bins = [0, 10, 20, 40, 80, 160]       # deg/s, |head velocity| on the horizontal version axis (E)
min_frames = 120                      # frames (1 s) per session per bin (C, D, G slip)
min_fit = 100                         # frames for a gain fit (pooled per animal x group)
min_time = 5.0                        # s of eye-tracked time (both eyes summed) for a rate
min_animals = 3                       # animals per group for a bin to be plotted (per-animal gain / slip: E, G)
min_sessions = 2                      # sessions per group for a bin to be plotted (C, D, G rate): < 2 has no SD
# eye axes from vor_v2 (head velocity (roll_v, pitch_v, yaw_v) projected onto each eye's horizontal axis);
# version uses the mean of the two eyes' axes
EYE_AXIS_H = {"LE": (-0.47, -0.52, 0.71), "RE": (-0.47, 0.52, 0.71)}
V_AXIS = np.mean([EYE_AXIS_H["LE"], EYE_AXIS_H["RE"]], 0)
STATES = {"stat": "stationary", "run": "running"}
METRICS = dict(sacc_rate="saccade rate (Hz)", slip="slip SD (deg/s)")

groups, titles = eo_groups(Results, pool_by_eo=True, eo_bins=eo_bins, normal_ids=NORMAL_IDS)
GROUP_COLORS = sns.color_palette("Greys", len(groups) + 1)[1:]
fig_tag = f" ({len(groups)} EO groups)"
speed_cen = (speed_edges[:-1] + speed_edges[1:]) / 2
gain_cen = (np.array(gain_bins[:-1]) + np.array(gain_bins[1:])) / 2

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
        save_fig(fig, f"fig6{name}{fig_tag}")


def tick_ylim(ax, lo=None, hi=None):
    """Y limits on the first and last tick, so both ends of the axis are labeled."""
    lo0, hi0 = ax.get_ylim()
    ticks = MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]).tick_values(lo0 if lo is None else lo, hi0 if hi is None else hi)
    ax.set_yticks(ticks)
    ax.set_ylim(ticks[0], ticks[-1])


def pupil_pct(R):
    """Binocular pupil, % of each eye's session median (pupil_v2 cleaning); NaN where no eye is valid."""
    pc = []
    for eye in ("LE", "RE"):
        p = np.asarray(getattr(R, f"{eye}_pupil"), float).copy()
        p[(np.abs(eye_signal(R, eye, "x")) >= eye_max) | (np.abs(eye_signal(R, eye, "y")) >= eye_max)] = np.nan
        if np.isfinite(p).sum() >= 60 * FS:
            med = np.nanmedian(p)
            p[np.abs(p - med) > outlier_sd * 1.4826 * np.nanmedian(np.abs(p - med))] = np.nan
        pc.append(100 * p / np.nanmedian(p) if np.isfinite(p).sum() >= 60 * FS else np.full(len(p), np.nan))
    pc = np.vstack(pc)
    k = np.isfinite(pc)
    return np.where(k.any(0), np.where(k, pc, 0).sum(0) / np.maximum(k.sum(0), 1), np.nan)


report(f"Figure 6 stats. EO groups: {', '.join(titles)}")
report(f"running = body speed >= {speed_threshold} mm/s for >= {min_bout} frames (running_mask); "
       f"stationary = speed tracked and not running")
report(f"excluded sessions: {', '.join(f'F{i} EO{e}' for i, e in EXCLUDE)} (LE horizontal tracking jitter, RE untracked); "
       f"{', '.join(f'F{i} EO{e}' for i, e in EXCLUDE_HEAD)} (head-pose flips); "
       f"F753 EO3, F757 EO5 (P33_EO5, not __2), F757 EO15 (bad skull reference geometry)")


# %% per-session values
# METHODS: body speed = R.speed (mm/s, overhead tracking). running = running_mask (speed >= speed_threshold for
# >= min_bout frames); stationary = speed tracked and not running (as Figs 3, 4). Head |ω| = magnitude of head angular
# velocity (deg/s); head signals are NaN within 5 frames of a head-pose flip (unwrapped yaw step > yaw_jump).
# METHODS (A): per session, histogram of log10 speed (speed < 1 mm/s counted at 1 mm/s), as fraction of tracked
# frames, averaged over sessions. run_frac = fraction of tracked frames running; speed_med = median speed.
# METHODS (B, from locomotion_v2 3): sustained speed = 0.5 s (sustain frames) running mean of speed (NaN where > half
# the window is untracked). cap_p99 = 99th percentile of sustained speed (maximum; a spontaneous maximum, biased up by
# more running); use_run = median speed in running frames; use_over_cap = use_run / cap_p99.
# METHODS (C): binocular pupil = mean of valid eyes, each % of its session median (pupil_v2 cleaning: NaN where
# |eye x| or |eye y| >= eye_max deg, or > outlier_sd robust SDs from the session median; eyes with < 60 s valid
# dropped). pupil per speed bin = mean over valid frames (>= min_frames); pupil_dil = mean running - mean stationary.
# METHODS (D): log|ω| = log10 head |ω| (|ω| < 0.3 deg/s counted at 0.3); log speed = log10 body speed (< 1 mm/s
# counted at 1). 2D histogram of log speed x log|ω| per session (fraction of frames), averaged over sessions and
# normalized within each speed column (distribution of |ω| at each speed). Median log|ω| per session x d_edges bin
# (>= min_frames). w_r (head-speed coupling) = per-session Pearson r of log|ω| and log speed, frames with speed in
# [fit_lo, fit_hi); symmetric (neither variable treated as dependent); lower = head motion less tied to locomotion.
# w_rest = median |ω| over stationary frames (deg/s).
# METHODS (E-G): intersaccadic frames = not within sacc_pad of any eye saccade or gaze shift of either eye (onset -
# sacc_pad[0] to peak + sacc_pad[1]), both eyes tracked and >= nan_margin frames from a tracking gap, head tracked.
# e = horizontal version velocity (mean of LE and RE, head frame); h = head velocity on the version axis ((roll_v,
# pitch_v, yaw_v) . mean of the two eyes' horizontal axes, vor_v2). OLS e = c + b h; gain = -b; slip = SD of e + h
# (horizontal gaze velocity). slip per state / speed bin (F, G) uses intersaccadic frames with |ω| <= gain_max_head
# (as the supp figure); E bins frames by |h| instead (gain_bins, no |ω| cap). Intersaccadic frames are pooled over
# each animal's sessions in a group before the fit (too few per session while running); fits need >= min_fit frames.
# METHODS (F, G): saccade rate = eye-saccade onsets (df_LE + df_RE) / eye-tracked time (both eyes summed) in that
# state or speed bin (>= min_time s).
SESS, rows, SB, DW = {}, [], [], []
for gi, (group, title) in enumerate(zip(groups, titles)):
    for R in group:
        n = len(R.yaw)
        yaw = unwrap_deg(R.yaw)
        flip = np.zeros(n, bool)
        for j in np.flatnonzero(np.abs(np.diff(yaw)) > yaw_jump):
            flip[max(j - 5, 0):j + 6] = True
        omega = np.where(flip, np.nan, head_signal(R, "speed"))
        w = np.column_stack([np.where(flip, np.nan, head_signal(R, k)) for k in ("roll_v", "pitch_v", "yaw_v")])
        s = np.asarray(R.speed, float)
        ok_s = np.isfinite(s)
        run = running_mask(R, speed_threshold, min_bout)
        ST = dict(stat=ok_s & ~run, run=run)
        sb = np.digitize(s, speed_edges) - 1
        sb[~ok_s | (s >= speed_edges[-1])] = -1
        row = dict(id=R.id, eo=R.eo, group=title, gi=gi, sess=len(rows))

        # A, B: speed
        s_hist = np.histogram(np.clip(np.log10(np.maximum(s[ok_s], 1)), log_speed_edges[0], log_speed_edges[-1]),
                              log_speed_edges)[0] / ok_s.sum()
        s_sus = np.convolve(np.where(ok_s, s, 0), np.ones(sustain), "same") / np.maximum(
            np.convolve(ok_s, np.ones(sustain), "same"), 1)
        s_sus[np.convolve(~ok_s, np.ones(sustain), "same") > sustain / 2] = np.nan
        row.update(run_frac=run.sum() / ok_s.sum(), speed_med=np.median(s[ok_s]), cap_p99=np.nanpercentile(s_sus, 99),
                   use_run=np.median(s[run]))
        row["use_over_cap"] = row["use_run"] / row["cap_p99"]
        row.update(n_tr=ok_s.sum(), n_sus=np.isfinite(s_sus).sum(), n_run=run.sum())

        # C: pupil
        pu = pupil_pct(R)
        pk = np.isfinite(pu)
        row["pupil_dil"] = pu[pk & run].mean() - pu[pk & ST["stat"]].mean() if pk.sum() >= 60 * FS else np.nan
        row["n_pupil"] = (pk & (run | ST["stat"])).sum()
        bins = {i: dict(**row, bin=i, cen=speed_cen[i]) for i in range(len(speed_cen))}
        for i in bins:
            bins[i]["n_pupil"] = (pk & (sb == i)).sum()
            if (pk & (sb == i)).sum() >= min_frames:
                bins[i]["pupil"] = pu[pk & (sb == i)].mean()

        # D: head |ω| vs speed
        ok_w = np.isfinite(omega) & ok_s
        lw = np.log10(np.maximum(omega, 10 ** omega_edges[0]))
        ls = np.log10(np.maximum(s, 1))
        h2 = np.histogram2d(np.clip(ls[ok_w], log_speed_edges[0], log_speed_edges[-1]),
                            np.clip(lw[ok_w], omega_edges[0], omega_edges[-1]), [log_speed_edges, omega_edges])[0] / ok_w.sum()
        db = np.digitize(ls, d_edges) - 1
        for i in range(len(d_edges) - 1):
            if (ok_w & (db == i)).sum() >= min_frames:
                DW.append(dict(id=R.id, gi=gi, sess=row["sess"], bin=i, logw=np.median(lw[ok_w & (db == i)]),
                               n_w=(ok_w & (db == i)).sum()))
        k = ok_w & (s >= fit_lo) & (s < fit_hi)
        row.update(w_rest=np.median(omega[ok_w & ST["stat"]]), w_r=np.corrcoef(ls[k], lw[k])[0, 1])
        row.update(n_w=ok_w.sum(), n_wr=k.sum(), n_rest=(ok_w & ST["stat"]).sum())

        # E-G: intersaccadic version vs head velocity
        sacc = np.zeros(n, bool)
        for df in (R.df_LE, R.df_RE, R.df_LEgaze, R.df_REgaze):
            for o, p in zip(df["onset"].to_numpy(int), df["peak"].to_numpy(int)):
                sacc[max(o - sacc_pad[0], 0):p + sacc_pad[1] + 1] = True
        e = (eye_signal(R, "LE", "vx", flip_eye) + eye_signal(R, "RE", "vx", flip_eye)) / 2
        h = w @ V_AXIS
        gap = np.convolve(~np.isfinite(e), np.ones(2 * nan_margin + 1), "same") > 0
        isi = ~sacc & ~gap & np.isfinite(w).all(1) & np.isfinite(omega)
        use = isi & (omega <= gain_max_head)

        for k_st, m_st in ST.items():
            row[f"n_use_{k_st}"] = (use & m_st).sum()

        # F, G: saccade rate
        cnt, t_tr = {k_st: 0 for k_st in ST}, {k_st: 0 for k_st in ST}
        cnt_b, t_b = np.zeros(len(speed_cen)), np.zeros(len(speed_cen))
        for eye, df in (("LE", R.df_LE), ("RE", R.df_RE)):
            tr = np.isfinite(np.asarray(getattr(R, f"{eye}_x"), float))
            on = df["onset"].to_numpy(int)
            for k_st, m_st in ST.items():
                cnt[k_st] += (m_st & tr)[on].sum()
                t_tr[k_st] += (m_st & tr).sum() / FS
            bt = np.where(tr, sb, -1)
            ob = bt[on]
            cnt_b += np.bincount(ob[ob >= 0], minlength=len(speed_cen))
            t_b += np.bincount(bt[bt >= 0], minlength=len(speed_cen)) / FS
        for k_st, m_st in ST.items():
            row[f"sacc_rate_{k_st}"] = cnt[k_st] / t_tr[k_st] if t_tr[k_st] >= min_time else np.nan
            row[f"n_sacc_rate_{k_st}"] = cnt[k_st]
        for i in bins:
            bins[i].update(n_sacc_rate=cnt_b[i], n_use=(use & (sb == i)).sum())
            if t_b[i] >= min_time:
                bins[i]["sacc_rate"] = cnt_b[i] / t_b[i]

        rows.append(row)
        SB.extend(bins.values())
        SESS[id(R)] = dict(s_hist=s_hist, h2=h2,
                           isi=dict(h=h[isi], e=e[isi], use=use[isi], sb=sb[isi], **{k_st: m_st[isi] for k_st, m_st in ST.items()}))

S = pd.DataFrame(rows)
SB = pd.DataFrame(SB)
DW = pd.DataFrame(DW)                                                            # session x log speed bin (D)
d_cen = (d_edges[:-1] + d_edges[1:]) / 2

A = S.groupby(["id", "group", "gi"], as_index=False).mean(numeric_only=True).sort_values(["id", "gi"])
AB = SB.groupby(["id", "gi", "bin"], as_index=False).mean(numeric_only=True)    # animal x group x speed bin


def gain_slip(h, e, m):
    if m.sum() < min_fit:
        return np.nan, np.nan
    return -np.polyfit(h[m], e[m], 1)[0], np.std(e[m] + h[m])


# gain and slip: intersaccadic frames pooled over each animal's sessions in a group, then fit
AG = []   # animal x group x state x |h| bin
for gi, group in enumerate(groups):
    for fid in sorted({R.id for R in group}):
        P = {k: np.concatenate([SESS[id(R)]["isi"][k] for R in group if R.id == fid]) for k in SESS[id(group[0])]["isi"]}
        a = (A.id == fid) & (A.gi == gi)
        for k_st in STATES:
            A.loc[a, f"slip_{k_st}"] = gain_slip(P["h"], P["e"], P["use"] & P[k_st])[1]
            for i, (lo, hi) in enumerate(zip(gain_bins[:-1], gain_bins[1:])):
                m = P[k_st] & (np.abs(P["h"]) >= lo) & (np.abs(P["h"]) < hi)
                AG.append(dict(id=fid, gi=gi, state=k_st, bin=i, gain=gain_slip(P["h"], P["e"], m)[0], n=m.sum()))
        for i in range(len(speed_cen)):
            b = (AB.id == fid) & (AB.gi == gi) & (AB.bin == i)
            AB.loc[b, "slip"] = gain_slip(P["h"], P["e"], P["use"] & (P["sb"] == i))[1]
AG = pd.DataFrame(AG)

for gi, title in enumerate(titles):
    d = S[S.gi == gi]
    report(f"{title}: {n_str(d.n_tr.sum(), 'speed-tracked frames', d.id)} (A); running {100 * d.run_frac.mean():.0f}% "
           f"of tracked time (session mean, range {100 * d.run_frac.min():.0f}-{100 * d.run_frac.max():.0f}%); "
           f"intersaccadic frames for slip: stationary {d.n_use_stat.sum()} (median per session "
           f"{d.n_use_stat.median():.0f}), running {d.n_use_run.sum()} (median per session {d.n_use_run.median():.0f}); "
           f"fits pool each animal's sessions and need >= {min_fit}")

LABELS = dict(run_frac="fraction of time running", speed_med="median speed (mm/s)",
              cap_p99="maximum speed (mm/s)", use_run="median running speed (mm/s)",
              use_over_cap="median running / maximum speed", pupil_dil="pupil, running - stationary (%)",
              w_rest="median head |ω|, stationary (deg/s)", w_r="head-speed coupling (r)",
              **{f"{m}_{k}": f"{lab}, {st}" for m, lab in METRICS.items() for k, st in STATES.items()})
# events behind each per-session value, and why a session's value is NaN (dropped)
NEV = dict(run_frac=("n_tr", "speed-tracked frames", "no speed tracked"),
           speed_med=("n_tr", "speed-tracked frames", "no speed tracked"),
           cap_p99=("n_sus", "sustained-speed frames", "no sustained speed"),
           use_run=("n_run", "running frames", "no running"), use_over_cap=("n_run", "running frames", "no running"),
           pupil_dil=("n_pupil", "pupil frames", "< 60 s valid pupil, or no running or stationary pupil frames"),
           w_r=("n_wr", f"frames at {fit_lo}-{fit_hi} mm/s", "< 2 frames in range"),
           w_rest=("n_rest", "stationary frames", "no stationary frame with the head tracked"),
           **{f"sacc_rate_{k}": (f"n_sacc_rate_{k}", "saccades", f"< {min_time:g} s eye-tracked, {st}")
              for k, st in STATES.items()},
           **{f"slip_{k}": (f"n_use_{k}", "intersaccadic frames", f"no frames, or < {min_fit} pooled over the animal's sessions")
              for k in STATES})

# METHODS: group effect on per-session values (slip: per-animal fits pooling an animal's sessions in a
# group): linear mixed model, measure ~ C(group) with a random intercept per animal; p = likelihood-ratio test vs
# intercept-only (ML fits, chi2, df = groups - 1), Holm-corrected within each family. Linear trend (measure ~ group
# index) reported alongside.
families = dict(locomotion=["run_frac", "speed_med", "cap_p99", "use_run", "use_over_cap"], pupil=["pupil_dil"],
                head_vs_speed=["w_r", "w_rest"],
                **{f"within_{st}": [f"{m}_{k}" for m in METRICS] for k, st in STATES.items()})


def lmm_lr(d, col, fixed, null="1"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # few animals: convergence warnings are routine
        full = smf.mixedlm(f"{col} ~ {fixed}", d, groups=d["id"]).fit(reml=False)
        null = smf.mixedlm(f"{col} ~ {null}", d, groups=d["id"]).fit(reml=False)
    return full, chi2.sf(2 * (full.llf - null.llf), len(full.fe_params) - len(null.fe_params))


def entering(col):
    """Sessions (rows of S) behind the animal values of col; slip pools frames over an animal's sessions."""
    if col in S:
        return S[S[col].notna()]
    cells = set(zip(A.id[A[col].notna()], A.gi[A[col].notna()]))
    return S[np.array([c in cells for c in zip(S.id, S.gi)], bool) & (S[NEV[col][0]] > 0)]


def describe(col):
    """One line per group: mean ± SD over sessions (slip: over animals), with the events / sessions / animals
    behind it; returns the totals."""
    n_col, unit, why = NEV[col]
    d, s = (S if col in S else A).dropna(subset=[col]), entering(col)
    for gi, (group, t) in enumerate(zip(groups, titles)):
        k = len(group) - (s.gi == gi).sum()
        report(f"    {t}: {d[col][d.group == t].mean():.3g} ± {d[col][d.group == t].std():.2g}   "
               f"({n_str(s[n_col][s.gi == gi].sum(), unit, s.id[s.gi == gi])}"
               + (f"; sessions dropped: {k} ({why})" if k else "") + ")")
    return n_str(s[n_col].sum(), unit, s.id)


report("\n=== group comparisons on per-session values (LMM, animal random intercept: sessions nested in animals); "
       "slip on per-animal fits ===")
for fam, cols in families.items():
    report(f"--- {fam}")
    res = []
    for col in cols:
        d = (S if col in S else A).dropna(subset=[col])
        _, p_grp = lmm_lr(d, col, "C(gi)")
        trend, p_tr = lmm_lr(d, col, "gi")
        res.append((col, p_grp, trend.params["gi"], p_tr))
    p_grp_h = multipletests([r[1] for r in res], method="holm")[1]
    p_tr_h = multipletests([r[3] for r in res], method="holm")[1]
    for (col, _, b, _), pg, pt in zip(res, p_grp_h, p_tr_h):
        report(f"{LABELS[col]}   (mean ± SD over {'sessions' if col in S else 'animals'})")
        tot = describe(col)
        report(f"    LMM on per-session values (animal random intercept), from {tot}" if col in S else
               f"    LMM on {A[col].notna().sum()} animal x group values (one fit pooling the animal's sessions in a "
               f"group), from {tot}")
        report(f"    group effect LR p={pg:.3g}; linear trend β={b:+.3g}/group, p={pt:.3g} (Holm)")

# METHODS (E): gain at matched head speed, stationary vs running: per-animal gain per |h| bin and state (long format),
# LMM gain ~ running + C(bin) + group (linear index), random intercept per animal; p = LR test dropping the term (ML,
# chi2 1 df); running x group interaction tested against the additive model.
d = AG.dropna(subset=["gain"]).assign(running=lambda x: (x.state == "run").astype(int))
f_add, p_run = lmm_lr(d, "gain", "running + C(bin) + gi", "C(bin) + gi")
_, p_g = lmm_lr(d, "gain", "running + C(bin) + gi", "running + C(bin)")
_, p_rx = lmm_lr(d, "gain", "running * gi + C(bin)", "running + C(bin) + gi")
s_e = S[np.array([c in set(zip(d.id, d.gi)) for c in zip(S.id, S.gi)], bool)]
report(f"\n=== E: gain ~ running + |head velocity| bin + group ({len(d)} animal x group x state x bin values, one fit "
       f"each pooling the animal's sessions; {AG.gain.isna().sum()} fits with < {min_fit} frames dropped), from "
       f"{n_str(d.n.sum(), 'intersaccadic frames', s_e.id)} ===")
report(f"    running β={f_add.params['running']:+.3g}, LR p={p_run:.3g}; group β={f_add.params['gi']:+.3g}/group, "
       f"LR p={p_g:.3g}; running x group LR p={p_rx:.3g}")
for k, st in STATES.items():
    report(f"    {st}: " + "  ".join(f"{lo}-{hi}°/s: {d.gain[(d.state == k) & (d.bin == i)].mean():.2f} "
                                       f"({((d.state == k) & (d.bin == i)).sum()} values)"
                                       for i, (lo, hi) in enumerate(zip(gain_bins[:-1], gain_bins[1:]))))

# METHODS (F): each metric, stationary vs running: per-animal values (long format), LMM m ~ running + group (linear
# index), random intercept per animal; running and group p = LR test dropping the term; running x group interaction
# tested against the additive model (ML, chi2 1 df). Holm over the metrics, per term.
report("\n=== F: metrics within state: m ~ running + group (+ running x group) ===")
res = []
for m in METRICS:
    L = A.melt(id_vars=["id", "gi"], value_vars=[f"{m}_stat", f"{m}_run"], var_name="state", value_name="v").dropna()
    L["running"] = (L.state == f"{m}_run").astype(int)
    f_add, p_run = lmm_lr(L, "v", "running + gi", "gi")
    _, p_g = lmm_lr(L, "v", "running + gi", "running")
    _, p_rx = lmm_lr(L, "v", "running * gi", "running + gi")
    se = [entering(f"{m}_{k}") for k in STATES]
    tot = n_str(sum(x[NEV[f"{m}_{k}"][0]].sum() for x, k in zip(se, STATES)), NEV[f"{m}_stat"][1],
                pd.concat(se).drop_duplicates("sess").id)
    res.append((m, f_add.params["running"], p_run, f_add.params["gi"], p_g, p_rx, len(L), tot))
ph = [multipletests([r[j] for r in res], method="holm")[1] for j in (2, 4, 5)]
for (m, b_run, _, b_g, _, _, nl, tot), pr, pg, px in zip(res, *ph):
    report(f"{METRICS[m]} ({nl} animal x group x state values, from {tot}): running β={b_run:+.3g}, p={pr:.3g}; "
           f"group β={b_g:+.3g}/group, p={pg:.3g}; running x group p={px:.3g} (Holm)")

# METHODS (G): matched speed: per-session values per speed bin below stat_max (slip: per-animal fits pooling the
# animal's sessions) (long format), LMM m ~ group + C(bin), random intercept per animal; group p = LR test vs m ~ C(bin)
# (ML, chi2 1 df), Holm over metrics; group x speed (speed bin centre as linear) tested against the additive model.
G_METRICS = dict(sacc_rate="saccade rate (Hz)", slip="slip SD (deg/s)", pupil="pupil (% of session median)")
G_N = dict(sacc_rate=("n_sacc_rate", "saccades"), pupil=("n_pupil", "pupil frames"),
           slip=("n_use", "intersaccadic frames"),
           logw=("n_w", "head-tracked frames"))


def sb_rows(col, d):
    """Session x speed-bin rows (SB) behind the animal x group x bin values d (rows of AB); slip pools frames
    over an animal's sessions."""
    cells = set(zip(d.id, d.gi, d.bin))
    m = np.array([c in cells for c in zip(SB.id, SB.gi, SB.bin)], bool) & (SB[G_N[col][0]] > 0)
    return SB[m & SB[col].notna()] if col in SB else SB[m]


report(f"\n=== G: matched speed (bins < {stat_max} mm/s): m ~ group + speed bin ===")
res = []
for m in G_METRICS:
    T = AB if m == "slip" else SB
    d = T[T.cen < stat_max].dropna(subset=[m])
    f_add, p_g = lmm_lr(d, m, "gi + C(bin)", "C(bin)")
    _, p_x = lmm_lr(d, m, "gi * cen + C(bin)", "gi + C(bin)")
    r = sb_rows(m, d) if T is AB else d
    res.append((m, f_add.params["gi"], p_g, p_x, len(d), n_str(r[G_N[m][0]].sum(), G_N[m][1], r.drop_duplicates("sess").id),
                "animal x group" if T is AB else "session"))
for (m, b, _, p_x, nn, tot, unit), pg in zip(res, multipletests([r[2] for r in res], method="holm")[1]):
    report(f"{G_METRICS[m]} ({nn} {unit} x speed-bin values, animal random intercept, from {tot}): group β={b:+.3g}/group, "
           f"p={pg:.3g} (Holm); group x speed p={p_x:.3g}")


# %% plotting helpers
def session_points(ax, col):
    """One open circle per session (GROUP_COLORS), black = mean ± SD over sessions."""
    report(f"{LABELS[col]}   (figure: one point per session, mean ± SD over sessions)")
    for gi, c in enumerate(GROUP_COLORS):
        v = S.loc[S.gi == gi, col].dropna()
        ax.plot(np.full(len(v), gi - 0.15), v, "o", ms=2.5, mfc="w", color=c)
        ax.errorbar(gi + 0.15, v.mean(), yerr=v.std(), fmt="o", ms=4, capsize=3, color="k")
        d = S[(S.gi == gi) & S[col].notna()]
        report(f"    {titles[gi]}: {v.mean():.3g} ± {v.std():.2g}   ({n_str(d[NEV[col][0]].sum(), NEV[col][1], d.id)})")
    ax.set_xticks(range(len(titles)), titles, rotation=30)
    ax.set_xlim(-0.5, len(titles) - 0.5)
    ax.set_ylabel(LABELS[col])


def summary_fig(col, name, lo=None, hi=None, ref_line=None):
    """Per-session values by group; gray dashes at ref_line."""
    fig, ax = plt.subplots(figsize=(2.4, 2.4))
    session_points(ax, col)
    if ref_line is not None:
        ax.axhline(ref_line, ls="--", color="0.6", lw=1, zorder=0)
    tick_ylim(ax, lo, hi)
    sns.despine(fig)
    fig.tight_layout()
    save(fig, name)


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


def bin_curves(ax, L, col, cen, colors=GROUP_COLORS, ls="-", label=True, lab=None, edges=speed_edges):
    """Mean ± SD over sessions of per-session values per bin (L = session x bin rows), per group; bins with
    >= min_sessions sessions. slip (per-animal fits, L = AB): mean ± SEM over animals, >= min_animals animals."""
    per_animal = col == "slip"
    report(f"{lab or G_METRICS[col]} per speed bin (mm/s)   (figure: "
           + (f"mean ± SEM over animals; bins with >= {min_animals} animals drawn)" if per_animal else
              f"mean ± SD over sessions; bins with >= {min_sessions} sessions drawn)"))
    vals = []
    for gi, (t, c) in enumerate(zip(titles, colors)):
        g = L[L.gi == gi].dropna(subset=[col]).groupby("bin")[col]
        mu, se, nn = g.mean(), g.sem() if per_animal else g.std(), g.count()
        k = nn[nn >= (min_animals if per_animal else min_sessions)].index
        parts = []
        for i in k:
            r = L[(L.gi == gi) & (L.bin == i)].dropna(subset=[col])
            r = sb_rows(col, r) if per_animal else r
            parts.append(f"{edges[i]:.3g}-{edges[i + 1]:.3g}: "
                         f"{n_str(r[G_N[col][0]].sum(), G_N[col][1], r.drop_duplicates('sess').id)}")
        report(f"    {t}: " + (", ".join(parts) or "none drawn"))
        ax.plot(cen[k], mu[k], color=c, marker="o", ms=3, mfc="w", lw=1, ls=ls, label=t if label else None)
        ax.fill_between(cen[k], (mu - se)[k], (mu + se)[k], color=c, alpha=0.2, lw=0)
        vals += [(mu - se)[k].min(), (mu + se)[k].max()]
    return np.nanmin(vals), np.nanmax(vals)


def log_ticks(axis, lo, hi):
    """Ticks on a log10-valued axis: labeled at decades (or 1-2-5 if < 1.5 decades shown), minor at 2-9 x decade."""
    v = np.log10(np.outer(10.0 ** np.arange(-2, 5), np.arange(1, 10)).ravel())
    major = v[np.isin(np.round(10 ** v / 10 ** np.floor(v)), [1] if hi - lo > 1.5 else [1, 2, 5])]
    major = major[(major >= lo - 1e-9) & (major <= hi + 1e-9)]
    axis.set_ticks(major, [f"{10 ** t:g}" for t in major])
    axis.set_ticks(v[(v >= lo) & (v <= hi)], minor=True)


def log_xticks(ax, lo=log_speed_edges[0], hi=log_speed_edges[-1], label="body speed (mm/s)"):
    ax.set_xlim(lo, hi)
    log_ticks(ax.xaxis, lo, hi)
    ax.set_xlabel(label)


def log_yticks(ax, lo=omega_edges[0], hi=omega_edges[-1]):
    ax.set_ylim(lo, hi)
    log_ticks(ax.yaxis, lo, hi)


# %% A1: example head trajectory (mature), colored by speed
# METHODS (A1): head position (R.position_x, R.position_y; mm, overhead tracking) over the example window, each segment
# colored by speed (R.speed, linear, clipped at example_vmax). Window: the EO 9-20 session window closest to the group's
# pooled running fraction (0.76) and median speed (92 mm/s). Bar = 200 mm; open circle = start.
report("\n=== figure panels: what is drawn (A speed distributions: speed-tracked frames above) ===")
R = next(R for R in groups[-1] if (R.id, R.eo) == example[:2])
k = np.arange(int(example[2] * FS), int((example[2] + example[3]) * FS))
px, py, s = (np.asarray(getattr(R, c), float)[k] for c in ("position_x", "position_y", "speed"))
pts = np.c_[px, py][:, None]
lc = LineCollection(np.concatenate([pts[:-1], pts[1:]], 1), cmap="viridis", norm=plt.Normalize(0, example_vmax), lw=1,
                    capstyle="round")
lc.set_array(s[:-1])
fig, ax = plt.subplots(figsize=(2.6, 2.2))
ax.add_collection(lc)
ax.plot(px[0], py[0], "o", color="k", ms=3, mfc="w", zorder=3)
ax.plot([px.min(), px.min() + 200], [py.min() - 20] * 2, color="k", lw=1.5)
ax.set_aspect("equal")
ax.autoscale_view()
ax.axis("off")
ax.set_title(f"F{R.id} EO{R.eo}, {example[3]} s (bar = 200 mm)", fontsize=7)
fig.colorbar(lc, ax=ax, label="speed (mm/s)", shrink=0.8)
save(fig, "A1 example trajectory")
report(f"A1 example trajectory: F{R.id} EO{R.eo}, {example[2]}-{example[2] + example[3]} s "
       f"({n_str(len(k), 'frames', [R.id])}): running {100 * running_mask(R, speed_threshold, min_bout)[k].mean():.0f}% "
       f"of frames, median speed {np.median(s):.0f} mm/s, path {np.hypot(np.diff(px), np.diff(py)).sum() / 1000:.1f} m")


# %% A: speed distributions (session-normalized, averaged over sessions); per-session running fraction, median speed
fig, ax = plt.subplots(figsize=(2.8, 2.2))
xc = (log_speed_edges[:-1] + log_speed_edges[1:]) / 2
for group, title, c in zip(groups, titles, GROUP_COLORS):
    ax.plot(xc, np.mean([SESS[id(R)]["s_hist"] for R in group], 0), color=c, lw=1, label=title)
ax.axvline(np.log10(speed_threshold), ls=":", color="0.6", lw=0.8)
log_xticks(ax)
ax.set_xlabel("body speed (mm/s)")
ax.set_ylabel("fraction of frames")
tick_ylim(ax, 0)
ax.legend(fontsize=6, frameon=False)
sns.despine(fig)
fig.tight_layout()
save(fig, "A speed distribution")
summary_fig("run_frac", "A running fraction", 0, 1)
summary_fig("speed_med", "A median speed", 0)


# %% B: maximum vs median running speed
summary_pair(["cap_p99", "use_run"], "B maximum vs median speed", ["maximum (99th pct, 0.5 s mean)",
             "median while running"], "speed (mm/s)", 0)
summary_fig("use_over_cap", "B median over maximum speed", 0)


# %% C: pupil vs speed
fig, ax = plt.subplots(figsize=(2.8, 2.4))
lo, hi = bin_curves(ax, SB, "pupil", np.log10(speed_cen))
ax.axhline(100, color="0.8", lw=0.5)
log_xticks(ax, 1, np.log10(speed_edges[-1]))
ax.set_ylabel("pupil (% of session median)")
tick_ylim(ax, lo, hi)
ax.legend(fontsize=6, frameon=False)
sns.despine(fig)
fig.tight_layout()
save(fig, "C pupil vs speed")
summary_fig("pupil_dil", "C pupil running minus stationary", ref_line=0)


# %% D: head |ω| vs speed: contours of the conditional 2D histogram per group + median per speed bin + per-session
# coupling r
# METHODS (D contours): log-log bins (log_speed_edges x omega_edges), each session's histogram a fraction of its
# speed- and head-tracked frames; averaged over sessions, columns (speed bins) with < min_col of frames blanked, each
# column normalized to sum 1, smoothed (gaussian, contour_sigma bins); filled contours at 10-90% of the largest value
# over all groups (same levels in every panel). Median panel: per-session median log|ω| per d_edges bin, mean ± SD over
# sessions. Last panel: w_r per session, mean ± SD over sessions.
HC = []
for group in groups:
    H = np.mean([SESS[id(R)]["h2"] for R in group], 0)
    col = H.sum(1, keepdims=True)
    H = gaussian_filter(H / np.maximum(col, 1e-12), contour_sigma)
    H[col[:, 0] < min_col] = np.nan
    HC.append(H)
levels = np.linspace(0.1, 0.9, 5) * np.nanmax(HC)
report("D contours (speed- and head-tracked frames; session histograms averaged):")
for gi, title in enumerate(titles):
    report(f"    {title}: {n_str(S.n_w[S.gi == gi].sum(), 'head-tracked frames', S.id[S.gi == gi])}")
xc_s, yc_w = (log_speed_edges[:-1] + log_speed_edges[1:]) / 2, (omega_edges[:-1] + omega_edges[1:]) / 2
fig, axes = plt.subplots(1, len(groups) + 2, figsize=(2.2 * (len(groups) + 2), 2.4), layout="constrained")
for ax in axes[1:len(groups)]:
    ax.sharey(axes[0])
    ax.tick_params(labelleft=False)
for gi, (ax, H, title) in enumerate(zip(axes, HC, titles)):
    cf = ax.contourf(xc_s, yc_w, H.T, levels=np.r_[levels, np.nanmax(HC)], cmap="Greys")
    ax.contour(xc_s, yc_w, H.T, levels=levels, colors="k", linewidths=0.5)
    ax.set_title(title, fontsize=7)
fig.colorbar(cf, ax=axes[:len(groups)], label="fraction of frames per |ω| bin", format="%.2f", shrink=0.8)
lo, hi = bin_curves(axes[-2], DW, "logw", d_cen, lab="median head |ω| (log10 deg/s)", edges=10 ** d_edges)
axes[-2].set_title("median per speed bin", fontsize=7)
axes[-2].legend(fontsize=6, frameon=False)
for ax in axes[:-1]:
    log_xticks(ax)
log_yticks(axes[0])
pad = 0.05 * (hi - lo)
log_yticks(axes[-2], lo - pad, hi + pad)
ax = axes[-1]
for gi, c in enumerate(GROUP_COLORS):
    v = S.loc[S.gi == gi, "w_r"].dropna()
    ax.plot(np.full(len(v), gi - 0.15), v, "o", ms=2.5, mfc="w", color=c)
    ax.errorbar(gi + 0.15, v.mean(), yerr=v.std(), fmt="o", ms=4, capsize=3, color="k")
ax.set_xticks(range(len(titles)), titles, rotation=30)
ax.set_xlim(-0.5, len(titles) - 0.5)
ax.set_ylabel("r (log |ω|, log speed)")
ax.set_title("per session, mean ± SD", fontsize=7)
tick_ylim(ax)
axes[0].set_ylabel("head |ω| (deg/s)")
sns.despine(fig)
save(fig, "D head speed vs body speed")
summary_fig("w_r", "D head-speed coupling", 0)
summary_fig("w_rest", "D head speed at rest", 0)


# %% E: gain by head-speed bin, stationary vs running, per group
fig, axes = plt.subplots(1, len(groups), figsize=(2.2 * len(groups), 2.4), sharey=True)
vals = []
report(f"E gain per |head velocity| bin (deg/s)   (figure: mean ± SEM over animals; one fit per animal pooling its "
       f"sessions; bins with >= {min_animals} animals drawn)")
for gi, (ax, title) in enumerate(zip(axes, titles)):
    for k, st in STATES.items():
        g = AG[(AG.gi == gi) & (AG.state == k)].dropna(subset=["gain"]).groupby("bin")["gain"]
        mu, se, nn = g.mean(), g.sem(), g.count()
        kk = nn[nn >= min_animals].index
        parts = []
        for i in kk:
            a = AG[(AG.gi == gi) & (AG.state == k) & (AG.bin == i)].dropna(subset=["gain"])
            parts.append(f"{gain_bins[i]}-{gain_bins[i + 1]}: "
                         f"{n_str(a.n.sum(), 'intersaccadic frames', S.id[(S.gi == gi) & S.id.isin(a.id)])}")
        report(f"    {title}, {st}: " + (", ".join(parts) or "none drawn"))
        ax.plot(np.log10(gain_cen[kk]), mu[kk], color=LOCO_COLORS[st], marker="o", ms=3, mfc="w", lw=1, label=st)
        ax.fill_between(np.log10(gain_cen[kk]), (mu - se)[kk], (mu + se)[kk], color=LOCO_COLORS[st], alpha=0.2, lw=0)
        vals += [(mu - se)[kk].min(), (mu + se)[kk].max()]
    ax.set_title(title, fontsize=7)
    log_xticks(ax, 0, np.log10(gain_bins[-1]), "|head velocity| (deg/s)")
axes[0].set_ylabel("compensatory gain")
tick_ylim(axes[0], min(0, np.nanmin(vals)), np.nanmax(vals))
axes[0].legend(fontsize=6, frameon=False)
sns.despine(fig)
fig.tight_layout()
save(fig, "E gain by head speed and state")


# %% F: key metrics within state (stationary vs running): per-animal lines per state + mean ± SEM over animals
fig, axes = plt.subplots(1, len(METRICS), figsize=(2.2 * len(METRICS), 2.4))
for ax, (m, lab) in zip(axes, METRICS.items()):
    vals = []
    for j, (k, st) in enumerate(STATES.items()):
        col = f"{m}_{k}"
        for fid, g in A.dropna(subset=[col]).groupby("id"):
            ax.plot(g.gi, g[col], lw=0.5, color=LOCO_COLORS[st], alpha=0.3)
        d = A.dropna(subset=[col]).groupby("gi")[col]
        ax.errorbar(d.mean().index + 0.1 * (2 * j - 1), d.mean(), yerr=d.sem(), fmt="o-", ms=4, capsize=3, lw=1,
                    color=LOCO_COLORS[st], label=st)
        vals += [A[col].min(), A[col].max()]
    ax.set_xticks(range(len(titles)), titles, rotation=30)
    ax.set_xlim(-0.5, len(titles) - 0.5)
    ax.set_ylabel(lab)
    tick_ylim(ax, 0, np.nanmax(vals))
axes[0].legend(fontsize=6, frameon=False)
sns.despine(fig)
fig.tight_layout()
save(fig, "F metrics within state")


# %% G: key metrics at matched speed
fig, axes = plt.subplots(1, 2, figsize=(4.8, 2.4))
for ax, m in zip(axes, ("sacc_rate", "slip")):
    lo, hi = bin_curves(ax, AB if m == "slip" else SB, m, np.log10(speed_cen))
    ax.axvline(np.log10(stat_max), ls=":", color="0.6", lw=0.8)
    log_xticks(ax, 1, np.log10(speed_edges[-1]))
    ax.set_ylabel(G_METRICS[m])
    tick_ylim(ax, 0, hi)
axes[0].legend(fontsize=6, frameon=False)
sns.despine(fig)
fig.tight_layout()
save(fig, "G metrics at matched speed")


# %% stats file
if SAVE_FIGS and SAVELOC is not None:
    (SAVELOC / f"fig6 stats{fig_tag}.txt").write_text("\n".join(stats_lines) + "\n")
