## Fig 6. Locomotion: locomotor development, and the Fig 2-4 trends within state and at matched speed
#
# A standalone figure that both describes locomotor development and re-runs the key metrics within state and speed.
# Earlier Results sections point here: "trends persist when conditioned on locomotion speed and state (Fig 6)".
#
# - **A.** Distributions of locomotion speed, by group. Summary: fraction of time running, median speed.
# - **B.** Maximum speed (what kits can do) vs median running speed (what they choose to do), per animal
#          (from locomotion_v2 section 3).
# - **C.** Pupil size vs locomotion speed, by group (pupil cleaning from pupil_v2). Summary: running - stationary.
# - **D.** Head |ω| vs body speed: conditional 2D histogram + median per speed bin, by group (from locomotion_v2
#          section 1), log-log axes. Head-stability index = slope of log|ω| on log speed (how much locomotion drives
#          the head); examples per session. Per animal: slope and stationary |ω|. LMM log|ω| ~ log speed x group +
#          (1|animal).
# - **E.** Compensatory gain by head-speed bin, stationary vs running, by group (gain as suppfig_head_stability C).
# - **F.** Key metrics recomputed within state (stationary vs running), by group: saccade rate, compensatory gain,
#          residual slip. (Head-stability index is defined across speeds: D.)
# - **G.** Key metrics at matched speed (per speed bin), by group: saccade rate, slip, gain (from locomotion_v2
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
Results = [R for R in Results if (R.id, R.eo) not in EXCLUDE + EXCLUDE_HEAD]

flip_eye = "LE"                       # head frame: eye + = head yaw +, gaze = yaw + eye
speed_threshold, min_bout = 20, 30    # running_mask (mm/s, frames): running = >= 20 mm/s bout; stationary = tracked,
                                      # not running
yaw_jump = 10                         # deg/frame: head-pose flip; frames within 5 of one are dropped
speed_edges = np.array([0, 25, 50, 100, 150, 200, 300, 400, 600])   # mm/s, body speed bins (C, D, G)
stat_max = 300                        # mm/s: matched-speed tests use bins below this (every group has coverage)
log_speed_edges = np.linspace(0, 3, 31)   # log10 mm/s histogram bins (A, D 2D histogram)
d_edges = np.arange(0, 3.01, 0.25)        # log10 mm/s bins for median |ω| (D)
fit_lo, fit_hi = 10, 300              # mm/s: speed range of the log-log fit (D; every group has coverage)
min_col = 0.002                       # D contours: speed columns with < this fraction of frames are blank
contour_sigma = 1                     # D contours: gaussian smoothing of the 2D histogram (bins)
sustain = 60                          # frames (0.5 s): running mean of speed for maximum speed (B)
omega_edges = np.linspace(-0.5, 3, 36)    # log10 deg/s, 2D histogram (D)
eye_max = 15                          # deg: pupil NaN where |eye x| or |eye y| >= this (pupil_v2)
outlier_sd = 5                        # robust SDs from the eye's session median -> pupil NaN (pupil_v2)
sacc_pad = (6, 12)                    # frames masked before onset / after peak of every saccade and gaze shift
                                      # (supp fig uses (12, 20): that leaves ~0-400 running frames per session)
nan_margin = 6                        # frames masked around eye-tracking gaps (either eye)
gain_max_head = 180                   # deg/s: gain / slip use intersaccadic frames with head |ω| <= this (supp fig)
gain_bins = [0, 10, 20, 40, 80, 160]       # deg/s, |head velocity| on the horizontal version axis (E)
min_frames = 120                      # frames (1 s) per session per bin (C, D, G slip)
min_fit = 100                         # frames for a gain fit (pooled per animal x group)
min_time = 5.0                        # s of eye-tracked time (both eyes summed) for a rate
min_animals = 3                       # animals per group for a bin to be plotted
example_id = 420                      # D examples: this animal's session with the most frames in each group
# eye axes from vor_v2 (head velocity (roll_v, pitch_v, yaw_v) projected onto each eye's horizontal axis);
# version uses the mean of the two eyes' axes
EYE_AXIS_H = {"LE": (-0.47, -0.52, 0.71), "RE": (-0.47, 0.52, 0.71)}
V_AXIS = np.mean([EYE_AXIS_H["LE"], EYE_AXIS_H["RE"]], 0)
STATES = {"stat": "stationary", "run": "running"}
METRICS = dict(sacc_rate="saccade rate (Hz)", gain="compensatory gain", slip="slip SD (deg/s)")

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
# (>= min_frames). w_slope (head-stability index) = per-session OLS slope of log|ω| on log speed, frames with speed in
# [fit_lo, fit_hi): |ω| ~ speed^slope (1 = |ω| proportional to speed; lower = more stable head while moving).
# w_rest = median |ω| over stationary frames (deg/s).
# METHODS (E-G): intersaccadic frames = not within sacc_pad of any eye saccade or gaze shift of either eye (onset -
# sacc_pad[0] to peak + sacc_pad[1]), both eyes tracked and >= nan_margin frames from a tracking gap, head tracked.
# e = horizontal version velocity (mean of LE and RE, head frame); h = head velocity on the version axis ((roll_v,
# pitch_v, yaw_v) . mean of the two eyes' horizontal axes, vor_v2). OLS e = c + b h; gain = -b; slip = SD of e + h
# (horizontal gaze velocity). gain and slip per state / speed bin use intersaccadic frames with |ω| <= gain_max_head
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
        row = dict(id=R.id, eo=R.eo, group=title, gi=gi)

        # A, B: speed
        s_hist = np.histogram(np.clip(np.log10(np.maximum(s[ok_s], 1)), log_speed_edges[0], log_speed_edges[-1]),
                              log_speed_edges)[0] / ok_s.sum()
        s_sus = np.convolve(np.where(ok_s, s, 0), np.ones(sustain), "same") / np.maximum(
            np.convolve(ok_s, np.ones(sustain), "same"), 1)
        s_sus[np.convolve(~ok_s, np.ones(sustain), "same") > sustain / 2] = np.nan
        row.update(run_frac=run.sum() / ok_s.sum(), speed_med=np.median(s[ok_s]), cap_p99=np.nanpercentile(s_sus, 99),
                   use_run=np.median(s[run]))
        row["use_over_cap"] = row["use_run"] / row["cap_p99"]

        # C: pupil
        pu = pupil_pct(R)
        pk = np.isfinite(pu)
        row["pupil_dil"] = pu[pk & run].mean() - pu[pk & ST["stat"]].mean() if pk.sum() >= 60 * FS else np.nan
        bins = {i: dict(**row, bin=i, cen=speed_cen[i]) for i in range(len(speed_cen))}
        for i in bins:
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
                DW.append(dict(id=R.id, gi=gi, bin=i, logw=np.median(lw[ok_w & (db == i)])))
        k = ok_w & (s >= fit_lo) & (s < fit_hi)
        b_w, c_w = np.polyfit(ls[k], lw[k], 1)
        row.update(w_rest=np.median(omega[ok_w & ST["stat"]]), w_slope=b_w)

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
        for i in bins:
            if t_b[i] >= min_time:
                bins[i]["sacc_rate"] = cnt_b[i] / t_b[i]

        rows.append(row)
        SB.extend(bins.values())
        SESS[id(R)] = dict(s_hist=s_hist, h2=h2, ls=ls[ok_w], lw=lw[ok_w], fit=(b_w, c_w), n=ok_w.sum(),
                           isi=dict(h=h[isi], e=e[isi], use=use[isi], sb=sb[isi], **{k_st: m_st[isi] for k_st, m_st in ST.items()}))

S = pd.DataFrame(rows)
SB = pd.DataFrame(SB)

A = S.groupby(["id", "group", "gi"], as_index=False).mean(numeric_only=True).sort_values(["id", "gi"])
AB = SB.groupby(["id", "gi", "bin"], as_index=False).mean(numeric_only=True)    # animal x group x speed bin
AD = pd.DataFrame(DW).groupby(["id", "gi", "bin"], as_index=False).mean()        # animal x group x log speed bin (D)
d_cen = (d_edges[:-1] + d_edges[1:]) / 2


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
            A.loc[a, [f"gain_{k_st}", f"slip_{k_st}"]] = gain_slip(P["h"], P["e"], P["use"] & P[k_st])
            for i, (lo, hi) in enumerate(zip(gain_bins[:-1], gain_bins[1:])):
                m = P[k_st] & (np.abs(P["h"]) >= lo) & (np.abs(P["h"]) < hi)
                AG.append(dict(id=fid, gi=gi, state=k_st, bin=i, gain=gain_slip(P["h"], P["e"], m)[0]))
        for i in range(len(speed_cen)):
            b = (AB.id == fid) & (AB.gi == gi) & (AB.bin == i)
            AB.loc[b, ["gain", "slip"]] = gain_slip(P["h"], P["e"], P["use"] & (P["sb"] == i))
AG = pd.DataFrame(AG)

for gi, title in enumerate(titles):
    d = S[S.gi == gi]
    report(f"{title}: {len(d)} sessions, {d.id.nunique()} animals; running {100 * d.run_frac.mean():.0f}% of tracked "
           f"time (session mean, range {100 * d.run_frac.min():.0f}-{100 * d.run_frac.max():.0f}%); intersaccadic "
           f"frames for gain / slip, median per session: stationary {d.n_use_stat.median():.0f}, running "
           f"{d.n_use_run.median():.0f} (fits need >= {min_fit})")

LABELS = dict(run_frac="fraction of time running", speed_med="median speed (mm/s)",
              cap_p99="maximum speed (mm/s)", use_run="median running speed (mm/s)",
              use_over_cap="median running / maximum speed", pupil_dil="pupil, running - stationary (%)",
              w_rest="median head |ω|, stationary (deg/s)", w_slope="head-stability index (log-log slope)",
              **{f"{m}_{k}": f"{lab}, {st}" for m, lab in METRICS.items() for k, st in STATES.items()})

# METHODS: group effect on per-animal values: linear mixed model, measure ~ C(group) with a random
# intercept per animal; p = likelihood-ratio test vs intercept-only (ML fits, chi2, df = groups - 1),
# Holm-corrected within each family. Linear trend (measure ~ group index) reported alongside.
families = dict(locomotion=["run_frac", "speed_med", "cap_p99", "use_run", "use_over_cap"], pupil=["pupil_dil"],
                head_vs_speed=["w_slope", "w_rest"],
                **{f"within_{st}": [f"{m}_{k}" for m in METRICS] for k, st in STATES.items()})


def lmm_lr(d, col, fixed, null="1"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # few animals: convergence warnings are routine
        full = smf.mixedlm(f"{col} ~ {fixed}", d, groups=d["id"]).fit(reml=False)
        null = smf.mixedlm(f"{col} ~ {null}", d, groups=d["id"]).fit(reml=False)
    return full, chi2.sf(2 * (full.llf - null.llf), len(full.fe_params) - len(null.fe_params))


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

# METHODS (D): log|ω| ~ log speed x group + (1|animal), on per-animal median log|ω| per log speed bin (bin centres in
# [fit_lo, fit_hi), log speed centred at 100 mm/s (sp = log10 speed - 2), group as linear index). group β = shift of
# log|ω| at 100 mm/s per group step; log speed x group = change in the log-log slope per group step. p per term = LR
# test dropping it (ML, chi2 1 df).
d = AD.assign(sp=lambda x: d_cen[x.bin] - 2)
d = d[(d.sp + 2 >= np.log10(fit_lo)) & (d.sp + 2 < np.log10(fit_hi))]
f_int, p_int = lmm_lr(d, "logw", "sp * gi", "sp + gi")
f_add, p_gi = lmm_lr(d, "logw", "sp + gi", "sp")
report(f"\n=== D: log10|ω| ~ log10 speed x group + (1|animal) ({len(d)} animal x group x speed-bin values, "
       f"{fit_lo}-{fit_hi} mm/s) ===")
report(f"    intercept (100 mm/s) {f_int.params['Intercept']:+.3g}; log speed β={f_int.params['sp']:+.3g}; "
       f"group β={f_int.params['gi']:+.3g}/group; speed x group β={f_int.params['sp:gi']:+.3g}")
report(f"    group (additive model) LR p={p_gi:.3g}; speed x group LR p={p_int:.3g}")

# METHODS (E): gain at matched head speed, stationary vs running: per-animal gain per |h| bin and state (long format),
# LMM gain ~ running + C(bin) + group (linear index), random intercept per animal; p = LR test dropping the term (ML,
# chi2 1 df); running x group interaction tested against the additive model.
d = AG.dropna(subset=["gain"]).assign(running=lambda x: (x.state == "run").astype(int))
f_add, p_run = lmm_lr(d, "gain", "running + C(bin) + gi", "C(bin) + gi")
_, p_g = lmm_lr(d, "gain", "running + C(bin) + gi", "running + C(bin)")
_, p_rx = lmm_lr(d, "gain", "running * gi + C(bin)", "running + C(bin) + gi")
report(f"\n=== E: gain ~ running + |head velocity| bin + group ({len(d)} animal x group x state x bin values) ===")
report(f"    running β={f_add.params['running']:+.3g}, LR p={p_run:.3g}; group β={f_add.params['gi']:+.3g}/group, "
       f"LR p={p_g:.3g}; running x group LR p={p_rx:.3g}")
for k, st in STATES.items():
    report(f"    {st}: " + "  ".join(f"{lo}-{hi}°/s: {d.gain[(d.state == k) & (d.bin == i)].mean():.2f}"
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
    res.append((m, f_add.params["running"], p_run, f_add.params["gi"], p_g, p_rx))
ph = [multipletests([r[j] for r in res], method="holm")[1] for j in (2, 4, 5)]
for (m, b_run, _, b_g, _, _), pr, pg, px in zip(res, *ph):
    report(f"{METRICS[m]}: running β={b_run:+.3g}, p={pr:.3g}; group β={b_g:+.3g}/group, p={pg:.3g}; "
           f"running x group p={px:.3g} (Holm)")

# METHODS (G): matched speed: per-animal values per speed bin below stat_max (long format), LMM m ~ group + C(bin),
# random intercept per animal; group p = LR test vs m ~ C(bin) (ML, chi2 1 df), Holm over metrics; group x speed
# (speed bin centre as linear) tested against the additive model.
G_METRICS = dict(sacc_rate="saccade rate (Hz)", slip="slip SD (deg/s)", gain="compensatory gain",
                 pupil="pupil (% of session median)")
report(f"\n=== G: matched speed (bins < {stat_max} mm/s): m ~ group + speed bin ===")
res = []
for m in G_METRICS:
    d = AB[AB.cen < stat_max].dropna(subset=[m])
    f_add, p_g = lmm_lr(d, m, "gi + C(bin)", "C(bin)")
    _, p_x = lmm_lr(d, m, "gi * cen + C(bin)", "gi + C(bin)")
    res.append((m, f_add.params["gi"], p_g, p_x, len(d)))
for (m, b, _, p_x, nn), pg in zip(res, multipletests([r[2] for r in res], method="holm")[1]):
    report(f"{G_METRICS[m]} ({nn} values): group β={b:+.3g}/group, p={pg:.3g} (Holm); group x speed p={p_x:.3g}")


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


def summary_fig(col, name, lo=None, hi=None, ref_line=None):
    """Per-animal values by group; gray dashes at ref_line."""
    fig, ax = plt.subplots(figsize=(2.4, 2.4))
    animal_lines(ax, col)
    if ref_line is not None:
        ax.axhline(ref_line, ls="--", color="0.6", lw=1, zorder=0)
    tick_ylim(ax, lo, hi)
    ax.legend(fontsize=5, loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    sns.despine(fig)
    fig.tight_layout()
    save(fig, name)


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


def bin_curves(ax, L, col, cen, colors=GROUP_COLORS, ls="-", label=True):
    """Mean ± SEM over animals of per-animal values per bin, per group; bins with >= min_animals animals."""
    vals = []
    for gi, (t, c) in enumerate(zip(titles, colors)):
        g = L[L.gi == gi].dropna(subset=[col]).groupby("bin")[col]
        mu, se, nn = g.mean(), g.sem(), g.count()
        k = nn[nn >= min_animals].index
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


def log_xticks(ax):
    ax.set_xlim(log_speed_edges[0], log_speed_edges[-1])
    log_ticks(ax.xaxis, log_speed_edges[0], log_speed_edges[-1])
    ax.set_xlabel("body speed (mm/s)")


def log_yticks(ax, lo=omega_edges[0], hi=omega_edges[-1]):
    ax.set_ylim(lo, hi)
    log_ticks(ax.yaxis, lo, hi)


# %% A: speed distributions (session-normalized, averaged over sessions); per-animal running fraction, median speed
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
lo, hi = bin_curves(ax, AB, "pupil", speed_cen)
ax.axhline(100, color="0.8", lw=0.5)
ax.set_xlim(0, speed_edges[-1])
ax.set_xlabel("body speed (mm/s)")
ax.set_ylabel("pupil (% of session median)")
tick_ylim(ax, lo, hi)
ax.legend(fontsize=6, frameon=False)
sns.despine(fig)
fig.tight_layout()
save(fig, "C pupil vs speed")
summary_fig("pupil_dil", "C pupil running minus stationary", ref_line=0)


# %% D: head |ω| vs speed: contours of the conditional 2D histogram per group + median per speed bin
# METHODS (D contours): session histograms averaged over sessions, columns (speed bins) with < min_col of frames
# blanked, each column normalized to sum 1, smoothed (gaussian, contour_sigma bins); filled contours at 10-90% of the
# largest value over all groups (same levels in every panel).
HC = []
for group in groups:
    H = np.mean([SESS[id(R)]["h2"] for R in group], 0)
    col = H.sum(1, keepdims=True)
    H = gaussian_filter(H / np.maximum(col, 1e-12), contour_sigma)
    H[col[:, 0] < min_col] = np.nan
    HC.append(H)
levels = np.linspace(0.1, 0.9, 5) * np.nanmax(HC)
xc_s, yc_w = (log_speed_edges[:-1] + log_speed_edges[1:]) / 2, (omega_edges[:-1] + omega_edges[1:]) / 2
fig, axes = plt.subplots(1, len(groups) + 1, figsize=(2.2 * (len(groups) + 1), 2.4))
for ax in axes[1:-1]:
    ax.sharey(axes[0])
    ax.tick_params(labelleft=False)
for gi, (ax, H, title) in enumerate(zip(axes, HC, titles)):
    cf = ax.contourf(xc_s, yc_w, H.T, levels=np.r_[levels, np.nanmax(HC)], cmap="Greys")
    ax.contour(xc_s, yc_w, H.T, levels=levels, colors="k", linewidths=0.5)
    ax.set_title(title, fontsize=7)
fig.colorbar(cf, ax=axes[-2], label="fraction of frames per |ω| bin", format="%.2f", shrink=0.8)
lo, hi = bin_curves(axes[-1], AD, "logw", d_cen)
axes[-1].set_title("median per speed bin", fontsize=7)
axes[-1].legend(fontsize=6, frameon=False)
for ax in axes:
    log_xticks(ax)
log_yticks(axes[0])
pad = 0.05 * (hi - lo)
log_yticks(axes[-1], lo - pad, hi + pad)
axes[0].set_ylabel("head |ω| (deg/s)")
sns.despine(fig)
fig.tight_layout()
save(fig, "D head speed vs body speed")
summary_fig("w_slope", "D head-stability index", 0)
summary_fig("w_rest", "D head speed at rest", 0)

# D examples: head-stability index = slope of the fit line. Frames (subsampled) of one animal's session per group with
# median per speed bin and the log-log OLS fit (solid over the fitted range, dotted outside); last panel = every
# session's fit line over the fitted range
fig, axes = plt.subplots(1, len(groups) + 1, figsize=(2.2 * (len(groups) + 1), 2.4), sharey=True)
xs = np.log10([fit_lo, fit_hi])
xa = log_speed_edges[[0, -1]]
rng = np.random.default_rng(0)
for gi, (ax, group, title, c) in enumerate(zip(axes, groups, titles, GROUP_COLORS)):
    for R in group:
        b_w, c_w = SESS[id(R)]["fit"]
        axes[-1].plot(xs, c_w + b_w * xs, color=c, lw=0.8, label=title if R is group[0] else None)
    ex = [R for R in group if R.id == example_id]
    if not ex:
        continue
    R = max(ex, key=lambda R: SESS[id(R)]["n"])
    d = SESS[id(R)]
    k = rng.choice(len(d["ls"]), min(3000, len(d["ls"])), replace=False)
    ax.scatter(d["ls"][k], d["lw"][k], s=1, color="0.75", lw=0, rasterized=True)
    db = np.digitize(d["ls"], d_edges) - 1
    med = [np.median(d["lw"][db == i]) if (db == i).sum() >= min_frames else np.nan for i in range(len(d_cen))]
    ax.plot(d_cen, med, color="k", marker="o", ms=3, mfc="w", lw=1)
    b_w, c_w = d["fit"]
    ax.plot(xa, c_w + b_w * xa, color="C3", lw=1, ls=":")
    ax.plot(xs, c_w + b_w * xs, color="C3", lw=1.2)
    ax.set_title(f"F{R.id} EO {R.eo}: slope {b_w:.2f}", fontsize=7)
axes[-1].set_title("all sessions: fit lines", fontsize=7)
axes[-1].legend(fontsize=6, frameon=False)
for ax in axes:
    log_xticks(ax)
log_yticks(axes[0])
axes[0].set_ylabel("head |ω| (deg/s)")
sns.despine(fig)
fig.tight_layout()
save(fig, "D head-stability index examples")


# %% E: gain by head-speed bin, stationary vs running, per group
fig, axes = plt.subplots(1, len(groups), figsize=(2.2 * len(groups), 2.4), sharey=True)
vals = []
for gi, (ax, title) in enumerate(zip(axes, titles)):
    for k, st in STATES.items():
        g = AG[(AG.gi == gi) & (AG.state == k)].dropna(subset=["gain"]).groupby("bin")["gain"]
        mu, se, nn = g.mean(), g.sem(), g.count()
        kk = nn[nn >= min_animals].index
        ax.plot(gain_cen[kk], mu[kk], color=LOCO_COLORS[st], marker="o", ms=3, mfc="w", lw=1, label=st)
        ax.fill_between(gain_cen[kk], (mu - se)[kk], (mu + se)[kk], color=LOCO_COLORS[st], alpha=0.2, lw=0)
        vals += [(mu - se)[kk].min(), (mu + se)[kk].max()]
    ax.set_title(title, fontsize=7)
    ax.set_xlabel("|head velocity| (deg/s)")
    ax.set_xlim(0, gain_bins[-1])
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
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
for ax, m in zip(axes, ("sacc_rate", "slip", "gain")):
    lo, hi = bin_curves(ax, AB, m, speed_cen)
    ax.axvline(stat_max, ls=":", color="0.6", lw=0.8)
    ax.set_xlim(0, speed_edges[-1])
    ax.set_xlabel("body speed (mm/s)")
    ax.set_ylabel(G_METRICS[m])
    tick_ylim(ax, 0, hi)
axes[0].legend(fontsize=6, frameon=False)
sns.despine(fig)
fig.tight_layout()
save(fig, "G metrics at matched speed")


# %% stats file
if SAVE_FIGS and SAVELOC is not None:
    (SAVELOC / f"fig6 stats{fig_tag}.txt").write_text("\n".join(stats_lines) + "\n")
