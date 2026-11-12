# %% main script to run data loading, cleaning, and saccade extraction for a session
# main init
# Set your paths in local_config.py (copy local_config.py.example to get started): cd /Users/benjaminscholl/Documents/eyetools/
import sys
sys.path.insert(0, "")  # ensure cwd is on path so local_config.py is found
import local_config  # type: ignore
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
from utils import non_saccade_mask
from analyses.helper_functions import (NORMAL_IDS, DELAYED_IDS, delayed_groups, FS, EO_BINS, AGE_COLORS, EYE_COLOR,
                                       LOCO_COLORS, eo_groups, head_signal, eye_signal, running_mask, clean_runs, run_xcorr,
                                       paired_saccades, set_style, save_fig, plot_mean_se, plot_vs_eo)
set_style()

# LOAD SAVED DATA
with open("./analyses/results.pkl", "rb") as f:
    Results = pickle.load(f)

# SETTINGS
SAVE_FIGS = False
min_both = 0.8            # fraction of frames with both eyes tracked; sessions below are dropped
scatter_loco = "all"      # LE vs RE density cells: "all" | "stationary" | "running" (frames; saccades by start frame)
compare_delayed = False   # True: normal EO 8-20 vs. all delayed sessions
fig_tag = " delayed" if compare_delayed else ""   # appended to saved figure names

# OTHER SETTINGS
# Frame: flip_eye = "RE" is the CONJUGATE frame (both eyes + = same direction of rotation), so
# version = (LE + RE) / 2 and vergence = LE - RE = convergence + (= LE nasal + RE nasal).
# Conjugate + = LE nasal = rightward; yaw+ = leftward (RE_x points along yaw). In a rightward saccade the
# LE adducts and the RE abducts.
# Absolute vergence is NOT calibrated: each eye's 0 is its own 3D-model neutral, and the session median
# vergence is ~0 in every well-tracked session. Only within-session vergence changes are interpreted.
flip_eye = "RE"
sacc_pad = (12, 20)      # frames excluded before eye-saccade onset / after its end (as vor_v2)
nan_margin = 36          # frames excluded around tracking gaps (NaN) of either eye (as vor_v2)
speed_threshold = 50     # mm/s, running_mask: stationary = not in a running bout
min_bout = 60            # frames, shortest run of frames counted as running
pair_window = 12         # frames (100 ms), LE-RE onset separation counted as one saccade
min_pairs = 20           # minimum paired saccades for a session's saccade measures
min_amp = 2              # deg, paired saccades smaller than this (mean of both eyes) are not used
mono_speed = 40          # deg/s, unpaired LE saccade is monocular if the tracked RE stays below this
head_still = 20          # deg/s, head angular speed at LE onset: below = head still, above = head moving
min_frames = 500         # minimum frames for a session's frame-based measures
head_bins = np.array([0, 20, 50, 100, 1000])   # deg/s, head angular speed bins
min_bin = 50             # minimum frames for a session's value within one head-speed bin
max_lag = 15             # frames (125 ms), LE-RE velocity cross-correlation
min_run = 4 * max_lag    # frames, shortest saccade-free run worth correlating
amp_edges = np.array([2, 4, 8, 12, 20, 40])    # deg, horizontal saccade amplitude bins (disconjugacy vs amplitude)
min_bin_sacc = 5         # minimum saccades for a session's value within one amplitude bin
yaw_min = 30             # deg/s, |head yaw velocity| for the yaw+ / yaw- vergence comparison
tilt_max = 20            # deg, |pitch| and |roll| ceiling (head roughly level) for that comparison
trig_pre, trig_post = 12, 48   # frames: -100 to +400 ms around paired LE saccade onset (vergence traces)
toy_speed_max = 1000     # mm/s, toy frames faster than this are tracking jumps
dist_edges = np.array([50, 100, 150, 225, 350, 500, 800])   # mm, head-to-toy distance bins
pupil_lag = 120          # frames (1 s), LE-RE pupil cross-correlation
pupil_min_run = 4 * pupil_lag   # frames, shortest binocular pupil run worth correlating

if compare_delayed:
    groups, titles = delayed_groups(Results, normal_ids=NORMAL_IDS, delayed_ids=DELAYED_IDS)
    GROUP_COLORS = ["#222222", "#d62728"]
else:
    groups, titles = eo_groups(Results, pool_by_eo=True, eo_bins=EO_BINS, normal_ids=NORMAL_IDS)
    GROUP_COLORS = AGE_COLORS

for group, title in zip(groups, titles):
    print(f"{title}: {len(group)} sessions, {len(set(R.id for R in group))} animals")


# %% binocular frames and saccade pairing
# METHODS: binocular frames (BOTH) = both eyes' x, y, vx, vy tracked. Sessions with BOTH in < min_both of
# frames are dropped (one eye untracked for most of the session).
# METHODS: saccade-free frames (FREE) = outside every detected eye saccade of either eye, padded
# sacc_pad[0] frames before onset and sacc_pad[1] after the end (as vor_v2). running = body speed >
# speed_threshold for >= min_bout frames; stationary = body speed tracked and not running.
# METHODS: FREE also excludes frames within nan_margin frames (300 ms) of a tracking gap of either eye:
# saccades with NaN near onset / end are never labeled by extraction, and gap edges carry transients
# (measured in vor_v2).
# METHODS: LE and RE saccades are detected independently and paired by onset (paired_saccades: greedy
# nearest onset within pair_window frames, each RE saccade used once). Displacement = position at the
# position peak minus position at onset, per eye (registration-free). The pairing depends only on onsets,
# so the horizontal (PH, conjugate frame) and vertical (PV) tables have the same rows. Unpaired saccades are mostly tracking dropout of the other eye (unpaired_nan).
BOTH, FREE, RUN, STAT, VERG, VVERG, PH, PV = {}, {}, {}, {}, {}, {}, {}, {}
rows = []
for R in Results:
    both = np.ones(len(R.LE_vx), bool)
    for eye in ("LE", "RE"):
        for key in ("x", "y", "vx", "vy"):
            both &= np.isfinite(eye_signal(R, eye, key))
    BOTH[id(R)] = both
    gap = ~np.isfinite(eye_signal(R, "LE", "vx")) | ~np.isfinite(eye_signal(R, "RE", "vx"))
    FREE[id(R)] = (non_saccade_mask(R, pad_pre=sacc_pad[0], pad_post=sacc_pad[1])
                   & (np.convolve(gap, np.ones(2 * nan_margin + 1), "same") == 0))
    RUN[id(R)] = running_mask(R, speed_threshold, min_bout)
    STAT[id(R)] = np.isfinite(np.asarray(R.speed, float)) & ~RUN[id(R)]
    VERG[id(R)] = eye_signal(R, "LE", "x", flip_eye) - eye_signal(R, "RE", "x", flip_eye)
    VVERG[id(R)] = eye_signal(R, "LE", "vx", flip_eye) - eye_signal(R, "RE", "vx", flip_eye)
    PH[id(R)] = paired_saccades(R, pair_window, flip_eye, "horizontal")
    PV[id(R)] = paired_saccades(R, pair_window, flip_eye, "vertical")
    P = PH[id(R)]
    rows.append(dict(id=R.id, eo=R.eo, both_pct=100 * both.mean(), free_both_pct=100 * (both & FREE[id(R)]).mean(),
                     n_LE=len(R.df_LE), n_RE=len(R.df_RE), paired_frac=P.paired.mean(),
                     unpaired_nan=P.other_nan[~P.paired].mean(), kept=both.mean() >= min_both))
print(pd.DataFrame(rows).round(2).to_string(index=False))

dropped = {id(R) for R in Results if BOTH[id(R)].mean() < min_both}
groups = [[R for R in group if id(R) not in dropped] for group in groups]
print(f"dropped (both eyes tracked < {min_both:.0%} of frames): "
      + ", ".join(f"F{R.id} EO{R.eo}" for R in Results if id(R) in dropped))
for group, title in zip(groups, titles):
    print(f"{title}: {len(group)} sessions kept, {len(set(R.id for R in group))} animals")


# %% per-session table + trends vs EO (sessions are the unit; one line per ferret)
# METHODS: saccade measures use paired saccades with both eyes' horizontal and vertical displacement finite
# and 2D amplitude (of the two-eye mean) >= min_amp; NaN with < min_pairs. version = mean of the two eyes'
# horizontal displacement (conjugate frame), vertical = mean of the two eyes' vertical displacement.
# "Horizontal" saccades = |version| > |vertical| (within 45 deg of horizontal, as main_sequence frac_horiz).
# CROSS-TALK: each eye's vertical displacement contains +-0.2-0.4 x the horizontal version, with opposite
# sign in the two eyes (mirror image; checked per session), and the horizontal vergence change contains
# ~ -1.6 x the vertical displacement. Frame artifact (eye frames rolled in mirror image) and real
# elevation-linked vergence cannot be separated here. So: horizontal measures use horizontal saccades only,
# vertical conjugacy is a partial r with the horizontal version removed, and both couplings are reported:
# xtalk = (LE - RE slope of vertical displacement on version) / 2; verg_vert = slope of the vergence change
# on the vertical displacement (OLS with version as a second regressor).
# METHODS: r_disp_x = Pearson r of LE vs RE horizontal displacement (horizontal saccades; 1 = conjugate).
# r_disp_y = partial r of LE vs RE vertical displacement, each eye's vertical regressed on the version (all
# saccades). disconj_x = median |LE - RE| / mean(|LE|, |RE|) of horizontal displacement (horizontal
# saccades; 0 = conjugate, 2 = equal and opposite). lag_sd = SD of the RE - LE onset lag (ms, all saccades).
# METHODS: slow measures use saccade-free binocular frames (NaN with < min_frames): r_vel_x = Pearson r of
# LE vs RE horizontal velocity; r_vel_y = partial r of LE vs RE vertical velocity, horizontal version
# velocity removed (as r_disp_y); verg_vel = median |vergence velocity| (deg/s) in stationary frames;
# verg_iqr = interquartile range of the vergence angle (deg; within-session spread, offset-free).
# METHODS: xc = cross-correlation of LE and RE horizontal velocity over contiguous saccade-free binocular
# runs (>= min_run frames), z-scored per run, length-weighted over runs (as vor_v2). xc_lag = lag of the
# peak (ms, + = RE lags LE).
# METHODS (disconj family): horizontal saccades in which both eyes move the same way (conjugate frame).
# Abducting eye = RE in rightward saccades, LE in leftward. asym = (|abd| - |add|) / mean(|abd|, |add|) per
# saccade. Per direction, abd_asym = intercept of OLS asym ~ vertical (asymmetry at zero vertical component,
# removing the vertical leak), averaged over the two directions so that an LE/RE amplitude scale difference
# (eye_ratio, which flips the sign of asym between directions) cancels; > 0 = abducting eye larger.
# eye_ratio = median log2(|LE| / |RE|) of the same saccades (data family; 0 = equal scale).
# verg_post = vergence change from saccade onset to onset + trig_post frames (deg, + = converging), median
# per direction, averaged over the two directions (abducting > adducting gives divergence in both).
# METHODS (toy family): dist = head (skull position) to toy distance (mm). Toy frames are used when the toy
# position is finite and its speed (np.gradient * FS) < toy_speed_max (larger = tracking jumps). Frames =
# saccade-free binocular toy frames (all locomotor states); NaN with < min_frames. r_verg_toy = Pearson r of
# vergence vs log10 dist (< 0 = converging as the toy gets closer); slope_verg_toy = OLS slope (deg per
# log10 mm). r_verg_toy_v = the same after regressing vergence on the mean vertical eye position (the
# vertical-vergence coupling, see cross-talk); the toy is often below the eyes when close, so both are kept.
# METHODS (pupil family): frames with both pupils and both eyes tracked. Apparent pupil size depends on eye
# position (foreshortening in the eye camera), so each eye's pupil is also regressed on its own x and y
# (OLS per session; "_c" = corrected). r_pupil / r_pupil_c = Pearson r of LE vs RE pupil (raw / corrected).
# pxc = cross-correlation of the corrected pupils over runs of >= pupil_min_run frames, z-scored per run,
# length-weighted; pupil_lag = lag of the peak (ms, + = RE lags LE). r_pupil_verg / r_pupil_verg_c = Pearson
# r of the mean of the two z-scored pupils vs vergence in saccade-free stationary frames (stationary limits
# the locomotion/arousal confound); the corrected version is conservative, since vergence is made of the
# same x positions that are regressed out.
# METHODS (mono family): LE saccades (all, from paired_saccades, so LE-anchored) whose RE was tracked
# throughout LE onset-peak (other_nan False; dropout is not counted as monocular). Monocular = no RE saccade
# within pair_window AND RE speed < mono_speed throughout. mono_frac = monocular / tracked; mono_still /
# mono_moving = the same with head angular speed at LE onset < / >= head_still. NaN with < min_pairs.
# CAVEAT: eye kinematics are 6 Hz low-passed upstream; displacements are usable, saccade timing is coarse
# (lag quantized at 8.3 ms) and the shape of intra-saccadic vergence transients is filter-limited.
def partial_r(a, b, c):
    """Pearson r of a and b after regressing each on c (OLS with intercept)."""
    ra = a - np.polyval(np.polyfit(c, a, 1), c)
    rb = b - np.polyval(np.polyfit(c, b, 1), c)
    return pearsonr(ra, rb)[0]


lags = np.arange(-max_lag, max_lag + 1)
plags = np.arange(-pupil_lag, pupil_lag + 1)
rows, SACC, XC, TOY, PXC = [], {}, {}, {}, {}
for gi, (group, title) in enumerate(zip(groups, titles)):
    for R in group:
        both, free, stat = BOTH[id(R)], FREE[id(R)], STAT[id(R)]
        row = dict(id=R.id, eo=R.eo, group=title, gi=gi, both_pct=100 * both.mean(),
                   paired_frac=PH[id(R)].paired.mean())

        H, V = PH[id(R)], PV[id(R)]
        k = H.paired & np.isfinite(H.LE_disp) & np.isfinite(H.RE_disp) & np.isfinite(V.LE_disp) & np.isfinite(V.RE_disp)
        lx, rx, ly, ry = (np.asarray(c[k], float) for c in (H.LE_disp, H.RE_disp, V.LE_disp, V.RE_disp))
        version, vertical = (lx + rx) / 2, (ly + ry) / 2
        big = np.hypot(version, vertical) >= min_amp
        hz = big & (np.abs(version) > np.abs(vertical))
        lx, rx, ly, ry, version, vertical, lag, on = (a[big] for a in (lx, rx, ly, ry, version, vertical,
                                                                      H.lag_ms[k].to_numpy(), H.LE_onset[k].to_numpy()))
        hz = hz[big]
        SACC[id(R)] = dict(lx=lx, rx=rx, ly=ly, ry=ry, version=version, vertical=vertical, hz=hz, on=on, lag=lag)
        row["n_pairs"], row["n_horiz"] = big.sum(), hz.sum()
        ok, ok_h = big.sum() >= min_pairs, hz.sum() >= min_pairs
        row["r_disp_x"] = pearsonr(lx[hz], rx[hz])[0] if ok_h else np.nan
        row["r_disp_y"] = partial_r(ly, ry, version) if ok else np.nan
        row["disconj_x"] = np.median(np.abs(lx - rx)[hz] / np.abs((np.abs(lx) + np.abs(rx)) / 2)[hz]) if ok_h else np.nan
        row["lag_sd"] = np.std(lag, ddof=1) if ok else np.nan
        row["xtalk"] = (np.polyfit(version, ly, 1)[0] - np.polyfit(version, ry, 1)[0]) / 2 if ok else np.nan
        X = np.c_[version, vertical, np.ones(len(version))]
        row["verg_vert"] = np.linalg.lstsq(X, lx - rx, rcond=None)[0][1] if ok else np.nan

        tracked = ~H.other_nan.astype(bool).to_numpy()
        mono = ~H.paired.astype(bool).to_numpy() & tracked & (H.other_max_speed.to_numpy(float) < mono_speed)
        hs = head_signal(R, "speed")[H.LE_onset.to_numpy(int)]
        for col, sel in (("mono_frac", tracked), ("mono_still", tracked & (hs < head_still)),
                         ("mono_moving", tracked & (hs >= head_still))):
            row[col] = mono[sel].mean() if sel.sum() >= min_pairs else np.nan

        conj = hz & (np.sign(lx) == np.sign(rx))
        row["conj_frac"] = conj.sum() / max(hz.sum(), 1)
        right = version[conj] > 0
        abd = np.where(right, np.abs(rx[conj]), np.abs(lx[conj]))
        add = np.where(right, np.abs(lx[conj]), np.abs(rx[conj]))
        asym = (abd - add) / ((abd + add) / 2)
        vc = vertical[conj]
        icpt = [np.polyfit(vc[sel], asym[sel], 1)[1] if sel.sum() >= min_bin_sacc else np.nan for sel in (right, ~right)]
        row["abd_asym"] = np.mean(icpt) if conj.sum() >= min_pairs else np.nan
        row["eye_ratio"] = np.median(np.log2(np.abs(lx[conj]) / np.abs(rx[conj]))) if conj.sum() >= min_pairs else np.nan
        verg = VERG[id(R)]
        post = np.minimum(on + trig_post, len(verg) - 1)
        dv = verg[post] - verg[on]
        meds = [np.nanmedian(dv[hz & sel]) if np.isfinite(dv[hz & sel]).sum() >= min_bin_sacc else np.nan
                for sel in (version > 0, version < 0)]
        row["verg_post"] = np.mean(meds) if ok_h else np.nan

        tx, ty = np.asarray(R.toy_x, float), np.asarray(R.toy_y, float)
        dist = np.hypot(tx - np.asarray(R.position_x, float), ty - np.asarray(R.position_y, float))
        toy_ok = np.isfinite(dist) & (np.hypot(np.gradient(tx), np.gradient(ty)) * FS < toy_speed_max)
        k = free & both & toy_ok
        vert_pos = (eye_signal(R, "LE", "y") + eye_signal(R, "RE", "y")) / 2
        TOY[id(R)] = (k, np.log10(dist), vert_pos)
        row["toy_pct"] = 100 * toy_ok.mean()
        if k.sum() >= min_frames:
            ld, vg, vp = np.log10(dist[k]), VERG[id(R)][k], vert_pos[k]
            row["r_verg_toy"] = pearsonr(ld, vg)[0]
            row["slope_verg_toy"] = np.polyfit(ld, vg, 1)[0]
            row["r_verg_toy_v"] = pearsonr(ld, vg - np.polyval(np.polyfit(vp, vg, 1), vp))[0]
        else:
            row["r_verg_toy"] = row["slope_verg_toy"] = row["r_verg_toy_v"] = np.nan

        pup, pup_c = {}, {}
        kp = both & np.isfinite(np.asarray(R.LE_pupil, float)) & np.isfinite(np.asarray(R.RE_pupil, float))
        for eye in ("LE", "RE"):
            pp = np.asarray(getattr(R, f"{eye}_pupil"), float)
            X = np.c_[eye_signal(R, eye, "x"), eye_signal(R, eye, "y"), np.ones(len(pp))]
            res = np.full(len(pp), np.nan)
            if kp.sum() >= min_frames:
                res[kp] = pp[kp] - X[kp] @ np.linalg.lstsq(X[kp], pp[kp], rcond=None)[0]
            pup[eye], pup_c[eye] = pp, res
        enough = kp.sum() >= min_frames
        row["r_pupil"] = pearsonr(pup["LE"][kp], pup["RE"][kp])[0] if enough else np.nan
        row["r_pupil_c"] = pearsonr(pup_c["LE"][kp], pup_c["RE"][kp])[0] if enough else np.nan
        acc, weight = np.zeros(len(plags)), 0
        for a, b in clean_runs(kp, pupil_min_run):
            cc = run_xcorr(pup_c["LE"][a:b], pup_c["RE"][a:b], pupil_lag)
            if cc is not None:
                acc += cc * (b - a)
                weight += b - a
        PXC[id(R)] = acc / weight if weight >= min_frames else np.full(len(plags), np.nan)
        row["pupil_lag"] = plags[np.argmax(PXC[id(R)])] / FS * 1000 if weight >= min_frames else np.nan
        k = kp & free & stat
        for col, P_ in (("r_pupil_verg", pup), ("r_pupil_verg_c", pup_c)):
            if k.sum() >= min_frames:
                z = sum((P_[e][k] - P_[e][k].mean()) / P_[e][k].std() for e in ("LE", "RE")) / 2
                row[col] = pearsonr(z, VERG[id(R)][k])[0]
            else:
                row[col] = np.nan

        m = free & both
        lv, rv = eye_signal(R, "LE", "vx", flip_eye)[m], eye_signal(R, "RE", "vx", flip_eye)[m]
        enough = m.sum() >= min_frames
        row["r_vel_x"] = pearsonr(lv, rv)[0] if enough else np.nan
        row["r_vel_y"] = partial_r(eye_signal(R, "LE", "vy", flip_eye)[m], eye_signal(R, "RE", "vy", flip_eye)[m],
                                   (lv + rv) / 2) if enough else np.nan
        k = m & stat
        row["verg_vel"] = np.median(np.abs(VVERG[id(R)][k])) if k.sum() >= min_frames else np.nan
        row["verg_iqr"] = np.subtract(*np.percentile(VERG[id(R)][m], [75, 25])) if enough else np.nan

        l, r = eye_signal(R, "LE", "vx", flip_eye), eye_signal(R, "RE", "vx", flip_eye)
        acc, weight = np.zeros(len(lags)), 0
        for a, b in clean_runs(m, min_run):
            cc = run_xcorr(l[a:b], r[a:b], max_lag)
            if cc is not None:
                acc += cc * (b - a)
                weight += b - a
        XC[id(R)] = acc / weight if weight >= min_frames else np.full(len(lags), np.nan)
        row["xc_lag"] = lags[np.argmax(XC[id(R)])] / FS * 1000 if weight >= min_frames else np.nan
        rows.append(row)
S = pd.DataFrame(rows)
families = dict(data=["both_pct", "paired_frac", "xtalk", "verg_vert", "eye_ratio"],
                saccade=["r_disp_x", "r_disp_y", "disconj_x", "lag_sd"],
                slow=["r_vel_x", "r_vel_y", "verg_vel", "verg_iqr", "xc_lag"],
                disconj=["abd_asym", "verg_post"],
                toy=["r_verg_toy", "slope_verg_toy", "r_verg_toy_v"],
                pupil=["r_pupil", "r_pupil_c", "pupil_lag", "r_pupil_verg", "r_pupil_verg_c"],
                mono=["mono_frac", "mono_still", "mono_moving"])
print(S[["id", "eo", "n_pairs", "n_horiz", "conj_frac", "toy_pct"] + [c for cols in families.values() for c in cols]].round(3).to_string(index=False))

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
            lo = 0 if col in ("both_pct", "paired_frac", "disconj_x", "lag_sd", "verg_vel", "verg_iqr",
                                  "mono_frac", "mono_still", "mono_moving") else d[col].min()   # y limits on whole tick steps
            step = np.diff(MaxNLocator(5, steps=[1, 2, 5, 10]).tick_values(lo, d[col].max())[:2])[0]
            lo, hi = np.floor(lo / step) * step, np.ceil(d[col].max() / step) * step
            ax.set_yticks(np.linspace(lo, hi, round((hi - lo) / step) + 1))
            ax.set_ylim(lo, hi)
            up = pearsonr(d.eo, d[col])[0] > 0
            fr = {fid: pearsonr(g.eo, g[col]) for fid, g in d.groupby("id") if len(g) >= 3}
            same = [fid for fid, (r, p) in fr.items() if (r > 0) == up]
            ax.set_title(f"{col}\n{len(same)}/{len(fr)} ferrets {'↑' if up else '↓'} "
                         f"({sum(fr[fid][1] < 0.05 for fid in same)} with p<0.05)", fontsize=6)
            print(f"{col:15s} " + "  ".join(f"F{fid} r={r:+.2f} p={p:.2g}" for fid, (r, p) in fr.items()))
        axes[0, 0].legend(fontsize=4)
        sns.despine(fig)
        fig.subplots_adjust(left=0.07, right=0.98, bottom=0.2, top=0.8, wspace=0.5)

        if SAVE_FIGS:
            save_fig(fig, f"per-session binocular {fam} vs EO" + fig_tag)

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
        print(f"{col:15s} {desc}  (mean ± SD over sessions)  {group_stat[col]}")
    if compare_delayed:   # per-ferret means (delayed ferrets have one session each)
        print(S.groupby(["group", "id"])[cols].mean().join(S.groupby(["group", "id"]).size().rename("n")).round(3).to_string())


# %% per-session conjugacy by EO group (sessions are the unit)
# Top of each pair: dots = sessions (jittered), marker = mean +- SEM over sessions. Bottom: ECDF of the
# session values per group. Title = LMM group trend from the per-session cell.
summary_cols = ["r_disp_x", "disconj_x", "r_disp_y", "lag_sd", "r_vel_x",
                "r_vel_y", "verg_vel", "mono_frac", "mono_still", "mono_moving"]
ncol = 5
rng = np.random.default_rng(0)
fig, axes = plt.subplots(2 * int(np.ceil(len(summary_cols) / ncol)), ncol, figsize=(2.2 * ncol, 7.5))
for n, col in enumerate(summary_cols):
    ax, ax_c = axes[2 * (n // ncol), n % ncol], axes[2 * (n // ncol) + 1, n % ncol]
    for i, (title, c) in enumerate(zip(titles, GROUP_COLORS)):
        v = S[col][S.group == title].dropna().to_numpy()
        if not len(v):
            continue
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=6, color=c, alpha=0.6, lw=0)
        ax.errorbar(i + 0.3, v.mean(), v.std(ddof=1) / np.sqrt(len(v)), fmt="o", ms=4, capsize=2, color=c)
        ax_c.step(np.sort(v), np.arange(1, len(v) + 1) / len(v), where="post", color=c, lw=1, label=title)
    ax.set_xticks(range(len(titles)), titles, fontsize=5)
    ax.set_xlim(-0.5, len(titles) - 0.2)
    ax.set_ylabel(col)
    ax.set_title(group_stat[col], fontsize=5)
    ax_c.set_xlabel(col)
    ax_c.set_ylabel("fraction of sessions")
axes[1, 0].legend(fontsize=4)
sns.despine(fig)
fig.tight_layout()
if SAVE_FIGS:
    save_fig(fig, "per-session conjugacy by EO group" + fig_tag)


# %% per-saccade distributions (descriptive; stats are per session above)
# METHODS: paired saccades >= min_amp pooled over each group's sessions (as SACC). gain = log2(|RE| / |LE|)
# horizontal displacement and disconjugacy = |LE - RE| / mean(|LE|, |RE|), horizontal saccades; onset lag
# (RE - LE, ms, + = RE later), all saccades, bins centred on the 8.3 ms frame steps. Disconjugacy = 2 exactly
# when the eyes move in opposite directions (the 1 - conj_frac saccades), hence the last-bin spike.
dist_specs = (("gain", "log2(|RE| / |LE|) horizontal", np.arange(-2, 2.01, 0.1)),
              ("lag", "onset lag RE - LE (ms)", (np.arange(-pair_window, pair_window + 2) - 0.5) * 1000 / FS),
              ("disconj", "disconjugacy |LE - RE| / amp", np.arange(0, 2.01, 0.05)))
fig, axes = plt.subplots(1, len(dist_specs), figsize=(2.6 * len(dist_specs), 2.2))
for group, title, c in zip(groups, titles, GROUP_COLORS):
    if not group:
        continue
    lx = np.concatenate([SACC[id(R)]["lx"] for R in group])
    rx = np.concatenate([SACC[id(R)]["rx"] for R in group])
    hz = np.concatenate([SACC[id(R)]["hz"] for R in group])
    vals = dict(gain=np.log2(np.abs(rx[hz]) / np.abs(lx[hz])),
                lag=np.concatenate([SACC[id(R)]["lag"] for R in group]),
                disconj=np.abs(lx - rx)[hz] / ((np.abs(lx) + np.abs(rx)) / 2)[hz])
    for ax, (key, lab, bins) in zip(axes, dist_specs):
        v = vals[key][np.isfinite(vals[key])]
        ax.hist(v, bins=bins, density=True, histtype="step", color=c, lw=1, label=f"{title} (n={len(v)})")
        ax.set_xlabel(lab)
        print(f"{title:8s} {key:8s} median={np.median(v):+.3f}  n={len(v)} saccades")
for ax in axes:
    ax.axvline(0, color="0.8", lw=0.5)
    ax.set_ylabel("density")
    ax.legend(fontsize=4)
sns.despine(fig)
fig.tight_layout()
if SAVE_FIGS:
    save_fig(fig, "per-saccade conjugacy distributions" + fig_tag)


# %% LE vs RE density: all frames, saccade frames, saccade-free frames
# METHODS: binocular frames (BOTH) pooled over each group's sessions, no other selection. Saccade frames =
# onset to peak of any LE or RE saccade (no padding); saccade-free = every other binocular frame, so the two
# rows split the all-frames row exactly. Positions are minus each eye's median over the session's BOTH frames
# (absolute registration is uncalibrated; one offset per session for all three rows). Horizontal position
# r ~ 0 is expected from pitch-driven vergence and per-session offsets. Raw vertical carries the mirror H-V
# cross-talk (see the per-session cell). Density = log10 fraction of frames per 2D bin (bins with >= 3
# frames), contours as vor_v2. Title r = median [min, max] of per-session Pearson r (>= min_frames frames).
# scatter_loco (settings) restricts frames to stationary / running (STAT / RUN) in this cell and the next.
dens_lvls = np.arange(-5, -0.9, 0.5)   # log10 fraction, contour levels
frame_subsets = ("all frames", "saccade frames", "saccade-free frames")
sig_specs = (("x", "horizontal position re median (deg)", [np.arange(-30, 31, 1)] * 3),
             ("vx", "horizontal velocity (deg/s)", [np.arange(-400, 401, 10)] * 2 + [np.arange(-100, 101, 4)]),
             ("y", "vertical position re median (deg)", [np.arange(-20, 21, 1)] * 3),
             ("vy", "vertical velocity (deg/s)", [np.arange(-300, 301, 10)] * 2 + [np.arange(-100, 101, 4)]))
SACF = {id(R): ~non_saccade_mask(R, pad_pre=0, pad_post=0) for group in groups for R in group}
LOCO = {id(R): {"all": np.ones(len(R.LE_vx), bool), "stationary": STAT[id(R)], "running": RUN[id(R)]}[scatter_loco]
        for group in groups for R in group}
for key, lab, edge_list in sig_specs:
    fig, axes = plt.subplots(len(frame_subsets), len(groups), figsize=(2.6 * len(groups), 7.2), squeeze=False,
                             layout="constrained")
    for i, (sub, edges) in enumerate(zip(frame_subsets, edge_list)):
        for j, (group, title) in enumerate(zip(groups, titles)):
            xs, ys, rs = [], [], []
            for R in group:
                both = BOTH[id(R)]
                l, r = eye_signal(R, "LE", key, flip_eye), eye_signal(R, "RE", key, flip_eye)
                if key in ("x", "y"):
                    l, r = l - np.median(l[both]), r - np.median(r[both])
                m = both & LOCO[id(R)] & {"all frames": both, "saccade frames": SACF[id(R)],
                                          "saccade-free frames": ~SACF[id(R)]}[sub]
                if m.sum() >= min_frames:
                    rs.append(pearsonr(l[m], r[m])[0])
                xs.append(l[m])
                ys.append(r[m])
            ax = axes[i, j]
            x, y = np.concatenate(xs), np.concatenate(ys)
            H = np.histogram2d(x, y, bins=(edges, edges))[0].T
            c = (edges[:-1] + edges[1:]) / 2
            cs = ax.contourf(c, c, np.log10(np.where(H >= 3, H / H.sum(), np.nan)), levels=dens_lvls,
                             extend="both", cmap="Greens")
            ax.axline((0, 0), slope=1, color="0.5", lw=0.5)
            ax.set_aspect("equal")
            ax.set_title(f"{title}  {sub}, {scatter_loco}  r={np.median(rs):.2f} [{np.min(rs):.2f}, {np.max(rs):.2f}]\n"
                         f"{len(rs)} sessions, {len(x)} frames", fontsize=5)
            ax.set_xlabel(f"LE {lab}", fontsize=5)
            ax.set_ylabel(f"RE {lab}", fontsize=5)
            print(f"{title:8s} {key:2s} {sub:19s} per-session r median={np.median(rs):+.3f} "
                  f"[{np.min(rs):+.2f}, {np.max(rs):+.2f}]  sessions={len(rs)}  frames={len(x)}")
    fig.colorbar(cs, ax=axes, shrink=0.3, label="log10 fraction of frames")
    if SAVE_FIGS:
        save_fig(fig, f"binocular frame density {key} {scatter_loco}" + fig_tag)


# %% LE vs RE per saccade: ALL detected saccades (illustration; stats are per session above)
# METHODS: every detected saccade of either eye, once. Paired LE-RE saccades (paired_saccades) are one event
# with window = earliest onset to latest peak of the two eyes; unpaired LE saccades and RE saccades left over
# by the pairing are events with that eye's own onset-peak window. Both eyes are measured over the same
# window: displacement = position[end] - position[start] (registration-free), peak speed = max 2D speed in
# the window. So a monocular saccade lands near the other eye's 0 axis. Events need both eyes' positions
# finite at start and end (dropout cannot be plotted). No amplitude or direction selection; raw vertical
# (with the H-V cross-talk). Title r = median per-session Pearson r (sessions with >= min_pairs events).
sacc_specs = (("dx", "horizontal displacement (deg)", np.arange(-30, 31, 1)),
              ("dy", "vertical displacement (deg)", np.arange(-15, 16, 1)),
              ("pk", "peak speed (deg/s)", np.arange(0, 601, 20)))
fig, axes = plt.subplots(len(sacc_specs), len(groups), figsize=(2.6 * len(groups), 7.2), squeeze=False,
                         layout="constrained")
for j, (group, title) in enumerate(zip(groups, titles)):
    ev = {k: ([], []) for k, _, _ in sacc_specs}
    rs = {k: [] for k, _, _ in sacc_specs}
    n_type = np.zeros(3, int)   # paired, LE only, RE only
    for R in group:
        a, b, P = R.df_LE, R.df_RE, PH[id(R)]
        b_on, b_pk = b["onset"].to_numpy().astype(int), b["peak"].to_numpy().astype(int)
        b_idx = {o: k for k, o in enumerate(b_on)}
        win, kind, used = [], [], set()
        for lo, lp, pr, ro in zip(a["onset"].to_numpy().astype(int), a["peak"].to_numpy().astype(int),
                                  P.paired.astype(bool), P.RE_onset):
            if pr:
                k = b_idx[int(ro)]
                used.add(k)
                win.append((min(lo, b_on[k]), max(lp, b_pk[k])))
                kind.append(0)
            else:
                win.append((lo, lp))
                kind.append(1)
        for k in range(len(b_on)):
            if k not in used:
                win.append((b_on[k], b_pk[k]))
                kind.append(2)
        if not win:
            continue
        st, en = np.array(win).T
        sig = {eye: (eye_signal(R, eye, "x", flip_eye), eye_signal(R, eye, "y", flip_eye), eye_signal(R, eye, "speed"))
               for eye in ("LE", "RE")}
        val = {eye: dict(dx=sig[eye][0][en] - sig[eye][0][st], dy=sig[eye][1][en] - sig[eye][1][st],
                         pk=np.array([np.nanmax(sig[eye][2][s:e + 1]) if np.isfinite(sig[eye][2][s:e + 1]).any()
                                      else np.nan for s, e in zip(st, en)]))
               for eye in ("LE", "RE")}
        ok = LOCO[id(R)][st].copy()
        for eye in ("LE", "RE"):
            for k in ("dx", "dy", "pk"):
                ok &= np.isfinite(val[eye][k])
        n_type += np.bincount(np.array(kind)[ok], minlength=3)
        for k, _, _ in sacc_specs:
            ev[k][0].append(val["LE"][k][ok])
            ev[k][1].append(val["RE"][k][ok])
            if ok.sum() >= min_pairs:
                rs[k].append(pearsonr(val["LE"][k][ok], val["RE"][k][ok])[0])
    print(f"{title:8s} saccade events: paired {n_type[0]}, LE only {n_type[1]}, RE only {n_type[2]}")
    for i, (k, lab, edges) in enumerate(sacc_specs):
        ax = axes[i, j]
        x, y = np.concatenate(ev[k][0]), np.concatenate(ev[k][1])
        H = np.histogram2d(x, y, bins=(edges, edges))[0].T
        c = (edges[:-1] + edges[1:]) / 2
        cs = ax.contourf(c, c, np.log10(np.where(H >= 3, H / H.sum(), np.nan)), levels=dens_lvls, extend="both",
                         cmap="Greens")
        ax.axline((0, 0), slope=1, color="0.5", lw=0.5)
        ax.set_aspect("equal")
        ax.set_title(f"{title}  {scatter_loco}  r={np.median(rs[k]):.2f} [{np.min(rs[k]):.2f}, {np.max(rs[k]):.2f}]\n"
                     f"{len(rs[k])} sessions, {len(x)} saccades", fontsize=5)
        ax.set_xlabel(f"LE {lab}", fontsize=5)
        ax.set_ylabel(f"RE {lab}", fontsize=5)
        print(f"{title:8s} {k:2s} per-session r median={np.median(rs[k]):+.3f}  saccades={len(x)}")
fig.colorbar(cs, ax=axes, shrink=0.3, label="log10 fraction of saccades")
if SAVE_FIGS:
    save_fig(fig, f"binocular saccade density all saccades {scatter_loco}" + fig_tag)


# %% disconjugacy vs saccade amplitude
# METHODS: per session, median |LE - RE| / mean(|LE|, |RE|) of horizontal saccades in bins of the mean
# horizontal amplitude of the two eyes (NaN with < min_bin_sacc). Binning on the mean of both eyes (not one
# eye) and a ratio (not an OLS slope of one eye on the other) keeps the measure symmetric and free of
# regression dilution. Lines = mean +- SEM across sessions, bins with >= 2 sessions.
centers = (amp_edges[:-1] + amp_edges[1:]) / 2
fig, ax = plt.subplots(figsize=(3, 2.2))
for group, title, c in zip(groups, titles, GROUP_COLORS):
    G = np.full((len(group), len(centers)), np.nan)
    for si, R in enumerate(group):
        d = SACC[id(R)]
        amp = ((np.abs(d["lx"]) + np.abs(d["rx"])) / 2)[d["hz"]]
        dis = np.abs(d["lx"] - d["rx"])[d["hz"]] / amp
        for bi, (lo, hi) in enumerate(zip(amp_edges[:-1], amp_edges[1:])):
            k = (amp >= lo) & (amp < hi)
            if k.sum() >= min_bin_sacc:
                G[si, bi] = np.median(dis[k])
    n = np.isfinite(G).sum(0)
    ok = n >= 2
    mu = np.array([np.nanmean(g) if o else np.nan for g, o in zip(G.T, ok)])
    se = np.array([np.nanstd(g) / np.sqrt(k) if o else np.nan for g, o, k in zip(G.T, ok, n)])
    ax.errorbar(centers[ok], mu[ok], se[ok], marker="o", ms=3, lw=1, capsize=0, color=c, label=title)
ax.set_ylim(0, None)
ax.set_xlabel("horizontal saccade amplitude (deg, mean of eyes)")
ax.set_ylabel("disconjugacy |LE - RE| / amp")
ax.set_title(f"disconj_x: {group_stat['disconj_x']}", fontsize=6)
ax.legend(fontsize=5)
sns.despine(fig)
fig.tight_layout()
if SAVE_FIGS:
    save_fig(fig, "disconjugacy vs amplitude" + fig_tag)


# %% slow (saccade-free) conjugacy vs head speed and locomotor state; LE-RE velocity xcorr
# METHODS: per session, head-speed bin and locomotor state: r_vel_x and verg_vel on saccade-free binocular
# frames in that bin (NaN with < min_bin frames). Lines = mean +- SEM across sessions, bins with >= 2
# sessions; colour = group, solid = stationary, dashed = running.
# METHODS: yaw+ / yaw- = saccade-free binocular frames with head yaw velocity > yaw_min / < -yaw_min and
# the head roughly level (|pitch|, |roll| < tilt_max). yaw+ = leftward (RE_x points along yaw). Per session
# median signed vergence velocity (deg/s, + = converging); mean +- SEM across sessions.
centers = np.sqrt(head_bins[:-1] * head_bins[1:])   # geometric centres for the log axis
centers[0] = head_bins[1] / 2
fig, axes = plt.subplots(1, 4, figsize=(11, 2.4))
for group, title, c in zip(groups, titles, GROUP_COLORS):
    for state, ls, M in (("stationary", "-", STAT), ("running", "--", RUN)):
        G = np.full((2, len(group), len(centers)), np.nan)
        for si, R in enumerate(group):
            hs = head_signal(R, "speed")
            l, r = eye_signal(R, "LE", "vx", flip_eye), eye_signal(R, "RE", "vx", flip_eye)
            for bi, (lo, hi) in enumerate(zip(head_bins[:-1], head_bins[1:])):
                k = FREE[id(R)] & BOTH[id(R)] & M[id(R)] & (hs >= lo) & (hs < hi)
                if k.sum() >= min_bin:
                    G[0, si, bi] = pearsonr(l[k], r[k])[0]
                    G[1, si, bi] = np.median(np.abs(VVERG[id(R)][k]))
        for ax, g in zip(axes[:2], G):
            n = np.isfinite(g).sum(0)
            ok = n >= 2
            mu = np.array([np.nanmean(x) if o else np.nan for x, o in zip(g.T, ok)])
            se = np.array([np.nanstd(x) / np.sqrt(k) if o else np.nan for x, o, k in zip(g.T, ok, n)])
            ax.errorbar(centers[ok], mu[ok], se[ok], marker="o", ms=3, lw=1, ls=ls, capsize=0, color=c,
                        label=f"{title} {state}")
for ax, yl in zip(axes[:2], ("LE-RE velocity r (r_vel_x)", "|vergence velocity| (deg/s)")):
    ax.set_xscale("log")
    ax.set_xlabel("head angular speed (deg/s)")
    ax.set_ylabel(yl)
axes[0].axhline(0, color="0.8", lw=0.5)
axes[0].legend(fontsize=4)

ax = axes[2]
for gi_, (group, title, c) in enumerate(zip(groups, titles, GROUP_COLORS)):
    vals = np.full((len(group), 2), np.nan)
    for si, R in enumerate(group):
        yv = head_signal(R, "yaw_v")
        level = (np.abs(head_signal(R, "pitch")) < tilt_max) & (np.abs(head_signal(R, "roll")) < tilt_max)
        for di, sel in enumerate((yv > yaw_min, yv < -yaw_min)):
            k = FREE[id(R)] & BOTH[id(R)] & level & sel
            if k.sum() >= min_bin:
                vals[si, di] = np.median(VVERG[id(R)][k])
    n = np.isfinite(vals).sum(0)
    mu, se = np.nanmean(vals, 0), np.nanstd(vals, 0) / np.sqrt(np.maximum(n, 1))
    ax.errorbar(np.array([0, 1]) + 0.1 * gi_, mu, se, marker="o", ms=3, lw=1, capsize=0, color=c,
                label=f"{title} (n={n.min()})")
    print(f"{title}  vergence velocity yaw+ {mu[0]:+.2f}  yaw- {mu[1]:+.2f} deg/s  (mean of {n.tolist()} sessions)")
ax.axhline(0, color="0.8", lw=0.5)
ax.set_xticks([0.1, 1.1], ["yaw+ (left)", "yaw- (right)"])
ax.set_xlim(-0.5, 1.7)
ax.set_ylabel("vergence velocity (deg/s, + conv)")
ax.legend(fontsize=4)

ax = axes[3]
for group, title, c in zip(groups, titles, GROUP_COLORS):
    cc = np.array([XC[id(R)] for R in group if np.isfinite(XC[id(R)]).all()])
    plot_mean_se(ax, lags / FS * 1000, cc, c, title, min_n=2)
ax.axvline(0, color="0.8", lw=0.5)
ax.axhline(0, color="0.8", lw=0.5)
ax.set_xlabel("RE lag re LE (ms)")
ax.set_ylabel("LE-RE velocity correlation")
ax.set_title(f"xc_lag: {group_stat['xc_lag']}", fontsize=6)
ax.legend(fontsize=4)
sns.despine(fig)
fig.tight_layout()
if SAVE_FIGS:
    save_fig(fig, "slow conjugacy vs head speed" + fig_tag)


# %% saccade-triggered vergence (abducting vs adducting eye)
# METHODS: vergence (LE - RE, conjugate frame, + = converging) around the LE onset of paired horizontal
# saccades, minus its value at onset. Per session mean per direction (>= min_bin_sacc saccades with a full
# NaN-free window); lines = mean +- SEM across sessions. Abducting > adducting shows as divergence (< 0)
# in both directions.
t = np.arange(-trig_pre, trig_post) / FS * 1000
fig, axes = plt.subplots(1, len(groups), figsize=(2.6 * len(groups), 2.2), squeeze=False, sharey=True)
for ax, group, title in zip(axes[0], groups, titles):
    for name, sign, c in (("rightward", 1, "k"), ("leftward", -1, "0.5")):
        tr = []
        for R in group:
            d, verg = SACC[id(R)], VERG[id(R)]
            on = d["on"][d["hz"] & (np.sign(d["version"]) == sign)]
            on = on[(on >= trig_pre) & (on + trig_post <= len(verg))]
            w = np.array([verg[o - trig_pre:o + trig_post] - verg[o] for o in on]).reshape(-1, len(t))
            w = w[np.isfinite(w).all(1)]
            if len(w) >= min_bin_sacc:
                tr.append(w.mean(0))
        plot_mean_se(ax, t, tr, c, name, min_n=2)
    ax.axvline(0, color="0.8", lw=0.5)
    ax.axhline(0, color="0.8", lw=0.5)
    ax.set_title(f"{title}\nabd_asym: {group_stat['abd_asym']}\nverg_post: {group_stat['verg_post']}", fontsize=5)
    ax.set_xlabel("time from LE onset (ms)")
    ax.legend(fontsize=4)
axes[0, 0].set_ylabel("vergence change (deg, + conv)")
sns.despine(fig)
fig.tight_layout()
if SAVE_FIGS:
    save_fig(fig, "saccade-triggered vergence" + fig_tag)


# %% vergence vs head-to-toy distance
# METHODS: per session, mean vergence (re the session median of the same frames, offset-free), vertical-
# partialled vergence, and mean vertical eye position in each distance bin (toy frames as in the table;
# NaN with < min_bin frames). Lines = mean +- SEM across sessions, bins with >= 2 sessions.
centers = np.sqrt(dist_edges[:-1] * dist_edges[1:])
fig, axes = plt.subplots(1, 3, figsize=(8.5, 2.4))
for group, title, c in zip(groups, titles, GROUP_COLORS):
    G = np.full((3, len(group), len(centers)), np.nan)
    for si, R in enumerate(group):
        k, ld, vp = TOY[id(R)]
        if k.sum() < min_frames:
            continue
        vg = VERG[id(R)]
        fit = np.polyfit(vp[k], vg[k], 1)
        sig = (vg - np.median(vg[k]), vg - np.polyval(fit, vp), vp - np.median(vp[k]))
        for bi, (lo, hi) in enumerate(zip(np.log10(dist_edges[:-1]), np.log10(dist_edges[1:]))):
            kb = k & (ld >= lo) & (ld < hi)
            if kb.sum() >= min_bin:
                for i, x in enumerate(sig):
                    G[i, si, bi] = x[kb].mean()
    for ax, g in zip(axes, G):
        n = np.isfinite(g).sum(0)
        ok = n >= 2
        mu = np.array([np.nanmean(x) if o else np.nan for x, o in zip(g.T, ok)])
        se = np.array([np.nanstd(x) / np.sqrt(m) if o else np.nan for x, o, m in zip(g.T, ok, n)])
        ax.errorbar(centers[ok], mu[ok], se[ok], marker="o", ms=3, lw=1, capsize=0, color=c, label=title)
for ax, col, yl in zip(axes, ("r_verg_toy", "r_verg_toy_v", None),
                       ("vergence re median (deg, + conv)", "vergence, vertical removed (deg)", "vertical eye position re median (deg)")):
    ax.set_xscale("log")
    ax.axhline(0, color="0.8", lw=0.5)
    ax.set_xlabel("head-to-toy distance (mm)")
    ax.set_ylabel(yl)
    if col:
        ax.set_title(f"{col}: {group_stat[col]}", fontsize=5)
axes[0].legend(fontsize=5)
sns.despine(fig)
fig.tight_layout()
if SAVE_FIGS:
    save_fig(fig, "vergence vs toy distance" + fig_tag)


# %% binocular pupil coupling
# Left: LE-RE cross-correlation of the position-corrected pupils (session curves from the table cell),
# mean +- SEM across sessions. Right: per-session pupil-vergence r, raw vs position-corrected (one point per
# session, colour = group).
fig, axes = plt.subplots(1, 2, figsize=(6, 2.4))
ax = axes[0]
for group, title, c in zip(groups, titles, GROUP_COLORS):
    cc = np.array([PXC[id(R)] for R in group if np.isfinite(PXC[id(R)]).all()])
    plot_mean_se(ax, plags / FS * 1000, cc, c, title, min_n=2)
ax.axvline(0, color="0.8", lw=0.5)
ax.axhline(0, color="0.8", lw=0.5)
ax.set_xlabel("RE lag re LE (ms)")
ax.set_ylabel("LE-RE pupil correlation (corrected)")
ax.set_title(f"r_pupil_c: {group_stat['r_pupil_c']}\npupil_lag: {group_stat['pupil_lag']}", fontsize=5)
ax.legend(fontsize=4)

ax = axes[1]
for title, c in zip(titles, GROUP_COLORS):
    d = S[S.group == title]
    ax.scatter(d.r_pupil_verg, d.r_pupil_verg_c, s=10, facecolor="w", edgecolor=c, lw=0.8, label=title)
ax.axline((0, 0), slope=1, color="0.7", lw=0.5)
ax.axhline(0, color="0.8", lw=0.5)
ax.axvline(0, color="0.8", lw=0.5)
ax.set_xlabel("pupil-vergence r (raw)")
ax.set_ylabel("pupil-vergence r (position-corrected)")
ax.set_title(f"r_pupil_verg_c: {group_stat['r_pupil_verg_c']}", fontsize=5)
ax.legend(fontsize=4)
sns.despine(fig)
fig.tight_layout()
if SAVE_FIGS:
    save_fig(fig, "binocular pupil coupling" + fig_tag)
