## Fig 3. Eye–head coupling: what triggers saccades and how gaze shifts are built
#
# Introduces head and gaze. Main panels use the stationary/exploration state; all states go to the supplement, because during pursuit turns ferrets are head-led like mice (Wallace et al. 2025).
#
# - **A.** Head angular velocity |ω| and head position aligned to saccade onset, per group, against a shuffled-onset baseline. Summary: peak/baseline by group. This should be similar to the existing plot of eye and head, triggered on head saccade events in eye_head_v2.
# - **B.** Saccade rate vs head rotational velocity: saccades per second of time spent in each |ω| bin, per group. Normalize by time in bin, not raw counts, because time at each head speed changes with age (NEW ANALYSIS)
# - **C.** Gaze-shift amplitude and peak velocity distributions by group (Similar to plots in fig2_eye_dynamics, as based off eye_head_v2).
# - **D.** Fraction of saccades with the head still (|ω| below threshold over ±100 ms), by group. Threshold from a stationary noise floor, with a sweep (10/15/20/30°/s) in the supplement. (NEW ANALYSIS)
# - **E.** Gaze-shift classes: example traces of eye-only, eye+head and head-only shifts. QUESTION: does head-only occur?
# - **F.** Fraction and rate (per s) of each class by group.
# - **G.** Head contribution vs gaze amplitude (head amplitude / gaze amplitude, binned by gaze amplitude), per group. Tests whether small shifts become eye-only with age. (see eye_head_contribution.py script)
# - **H.** Gaze-shift dynamics: eye–head latency and the three-phase structure (counter-rotation, saccade, compensation) by group. (NEW ANALYSIS- needs discussion)


# %% Figure 3: eye-head coupling and gaze shifts across EO groups (each panel saved as its own figure)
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
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import seaborn as sns
from analyses.helper_functions import (NORMAL_IDS, FERRET_COLORS, EO_BINS, FS, EYE_COLOR, HEAD_COLOR, eo_groups,
                                       unwrap_deg, eye_signal, head_signal, running_mask, pooled_intervals, set_style,
                                       save_fig)
set_style()

with open("./analyses/results.pkl", "rb") as f:
    Results = pickle.load(f)

# SETTINGS
SAVE_FIGS = True                     # figures + stats file; off until the EO groups are settled
eo_bins = EO_BINS                     # EO groups to compare
state = "stationary"                  # "stationary" (main panels) or "all" (supplement): state at event onset
EXCLUDE = ((757, 2), (757, 3))        # (id, EO): LE horizontal tracking jitter, RE untracked
EXCLUDE_HEAD = ((402, 4),)            # (id, EO): head-pose flips
Results = [R for R in Results if (R.id, R.eo) not in EXCLUDE + EXCLUDE_HEAD]

flip_eye = "LE"                       # head frame: eye + = head yaw +, gaze = yaw + eye
speed_threshold, min_bout = 20, 30    # running_mask (mm/s, frames): stationary = not in a running bout
yaw_jump = 10                         # deg/frame: head-pose flip; frames within 5 of one are dropped
min_n = 10                            # min events per session (traces, medians)
min_exposure = 2.0                    # s: min time in a head-speed bin for a session's rate (B)
pre, post = 24, 48                    # frames: -200 to +400 ms from onset (A, E, H)
peak_win = (-100, 200)                # ms around saccade onset searched for the |ω| peak (A)
omega_bins = [0, 5, 10, 20, 40, 80, 160, 320, 640]   # head |ω| bins, deg/s (B)
rate_split = [(0, 20), (20, 160)]   # deg/s: low / high head |ω| ranges compared across groups (B summary)
# HEAD STILL (reported as a frequency only; no panel): head |ω| below the still_pct percentile of that session's
# stationary |ω| on EVERY frame from event onset - still_win to event peak + still_win.
still_pct = 5                         # percentile of the session's stationary |ω|
still_win = 12                        # frames (100 ms) before onset and after peak
still_sweep = (2.5, 5, 10, 25)        # percentiles, reported alongside
n_shuffle = 20                        # shuffled onsets per saccade (chance)
win_sec, min_tracked = 10, 0.8       # gaze rate windows (s), min fraction of in-state tracked-gaze frames
rate_bins = np.arange(0, 8.01, 0.5)
eye_tol = 3                           # frames an eye-saccade onset may precede gaze onset and count as in the shift
gaze_pkv_bin = (10, 20)               # fixed gaze amplitude range (deg) for gaze peak velocity (C, stats only)
gaze_amp_bins = [0, 10, 20, 40, 360]  # gaze amplitude bins, deg (G)
head_bins = [(0, 20), (20, 360)]      # deg: head movement with each gaze shift = max |head yaw - yaw at gaze onset|
                                      # from onset to +400 ms; one A + H row and one set of stats per bin

HEAD_SHARE_RULE = ("head share of a gaze shift = (d_head . d_gaze) / |d_gaze|^2, where d_gaze = gaze direction (3D unit "
                   "vector) at gaze peak - at gaze onset, and d_head = where the onset gaze direction would point at the peak if "
                   "the eye stayed fixed in the head and only the head rotated (head rotation onset -> peak, yaw-pitch-roll) - "
                   "onset gaze direction. 0 = all eye, 1 = all head; < 0 = head moved against gaze; > 1 = eye moved against the "
                   "head (counter-rotation)")
STILL_RULE = (f"head still = head |ω| < {still_pct}th percentile of the session's stationary |ω| on every frame "
              f"from event onset - {still_win / FS * 1000:.0f} ms to event peak + {still_win / FS * 1000:.0f} ms")
groups, titles = eo_groups(Results, pool_by_eo=True, eo_bins=eo_bins, normal_ids=NORMAL_IDS)
GROUP_COLORS = sns.color_palette("Greys", len(groups) + 1)[1:]
SIGNALS = (("eye", EYE_COLOR), ("head", HEAD_COLOR), ("gaze", "k"))
fig_tag = f" {state} ({len(groups)} EO groups)"
rng = np.random.default_rng(0)

stats_lines = []


def report(s=""):
    """Print a stats line and keep it for the stats text file."""
    print(s)
    stats_lines.append(s)


def save(fig, name):
    if SAVE_FIGS:
        save_fig(fig, f"fig3{name}{fig_tag}")


def tick_ylim(ax, lo=None, hi=None):
    """Y limits on the first and last tick, so both ends of the axis are labeled."""
    lo0, hi0 = ax.get_ylim()
    ticks = MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]).tick_values(lo0 if lo is None else lo, hi0 if hi is None else hi)
    ax.set_yticks(ticks)
    ax.set_ylim(ticks[0], ticks[-1])


def windows(x, idx):
    """Rows x[i - pre : i + post] for each index i; NaN where the window leaves the recording."""
    k = np.asarray(idx, int)[:, None] + np.arange(-pre, post)
    return np.where((k >= 0) & (k < len(x)), x[np.clip(k, 0, len(x) - 1)], np.nan)


report(f"Figure 3 stats. State: {state}. EO groups: {', '.join(titles)}")


# %% per-session event tables
# METHODS: head |ω| = magnitude of head angular velocity (deg/s). Head-pose flips (single-frame unwrapped yaw step
# > yaw_jump deg) are tracking artifacts: head signals are NaN within 5 frames of one, and windows / events touching
# them are dropped. stationary = body speed tracked and not in a running bout (running_mask). Events are kept when
# their onset frame is in `state`.
# METHODS: head still = |ω| below the session's still_pct percentile of stationary |ω| on every frame from event
# onset - still_win to event peak + still_win (NaN-free). Chance = the same test with each saccade moved to a random
# in-state onset (n_shuffle per saccade, duration kept).
# METHODS: gaze shifts = R.df_LEgaze / R.df_REgaze, LE and RE pooled. Amplitude from unwrapped horizontal and
# vertical gaze, onset -> peak, head frame (LE pipeline gaze flipped). with eye saccade = an eye-saccade onset (same
# eye) in [gaze onset - eye_tol, gaze peak]. Classes (shifts with an eye saccade): eye only = head still;
# eye + head = head moving. Shifts without an eye saccade are not classified.
# METHODS: head share (G), per gaze shift, in 3D (as eye_head_contribution.py, "total"); see HEAD_SHARE_RULE.
# Gaze vectors from pipeline azimuth / elevation; head rotation from yaw-pitch-roll (ZYX, as the pipeline).
# METHODS (A + H): eye + head gaze shifts, split by head movement (max |head yaw - yaw at gaze onset| from onset to
# +400 ms) into head_bins. Traces: horizontal gaze, head yaw and eye-in-head, head frame, zeroed at gaze onset and
# signed so gaze moves +. Head velocity = yaw velocity, eye velocity = horizontal eye velocity, both savgol(11, 3).
# METHODS: gaze rate = in-state gaze shifts (flips dropped) / in-state tracked-gaze time, per eye; gaze ISI = gap
# from one shift's peak to the next onset, both in state, NaN-free gaps (pooled_intervals). Window rate = gaze
# shifts / in-state tracked-gaze time in 10 s windows with >= 80% such frames, per eye; gaze_rate = median window rate.
nb = len(omega_bins) - 1
centers = np.array([np.sqrt(lo * hi) if lo else hi / 2 for lo, hi in zip(omega_bins[:-1], omega_bins[1:])])
t_ms = np.arange(-pre, post) / FS * 1000
pk_w = (t_ms >= peak_win[0]) & (t_ms <= peak_win[1])
SESS = {}
for R in (R for group in groups for R in group):
    n = len(R.yaw)
    yaw = unwrap_deg(R.yaw)
    flip = np.zeros(n, bool)
    for j in np.flatnonzero(np.abs(np.diff(yaw)) > yaw_jump):
        flip[max(j - 5, 0):j + 6] = True
    omega = np.where(flip, np.nan, head_signal(R, "speed"))
    yaw[flip] = np.nan
    yv = np.where(flip, np.nan, np.rad2deg(savgol_filter(np.asarray(R.yaw_v, float), 11, 3)))
    stat = np.isfinite(np.asarray(R.speed, float)) & ~running_mask(R, speed_threshold, min_bout)
    st = np.ones(n, bool) if state == "all" else stat
    thr = {p: np.nanpercentile(omega[stat], p) for p in still_sweep}
    ypr = np.deg2rad(np.c_[R.yaw, R.pitch, R.roll].astype(float))
    head_ok = np.isfinite(ypr).all(1) & ~flip
    head_rot = Rotation.from_euler("ZYX", np.where(head_ok[:, None], ypr, 0))   # pipeline's yaw-pitch-roll
    in_st = np.flatnonzero(st)

    def head_max(on, pk):
        """Max |ω| from onset - still_win to peak + still_win; NaN if the span leaves the recording or has NaN."""
        return np.array([omega[o - still_win:p + still_win + 1].max() if o >= still_win and p + still_win < n
                         else np.nan for o, p in zip(on, pk)])

    def gaze_hv(eye):
        gh = unwrap_deg(getattr(R, f"{eye}_gaze_horizontal_deg")) * (-1 if eye == "LE" else 1)   # head frame sign
        return gh, np.asarray(getattr(R, f"{eye}_gaze_vertical_deg"), float)

    # eye saccades (both eyes) in state
    om_tr, sacc_max, shuf_max, rates, rates_split = [], [], [], [], []
    for eye, df in (("LE", R.df_LE), ("RE", R.df_RE)):
        on_all = df["onset"].to_numpy().astype(int)
        on, pk = on_all[st[on_all]], df["peak"].to_numpy().astype(int)[st[on_all]]
        if len(on):
            om_tr.append(windows(omega, on))
            sacc_max.append(head_max(on, pk))
            s_on = rng.choice(in_st, (n_shuffle, len(on)))
            shuf_max.append(head_max(s_on.ravel(), (s_on + (pk - on)).ravel()))
        # B: rate per |ω| bin = onsets in bin / time in bin (frames in state with this eye tracked)
        m = st & np.isfinite(omega) & np.isfinite(np.asarray(getattr(R, f"{eye}_x"), float))
        b = np.clip(np.digitize(np.nan_to_num(omega), omega_bins) - 1, 0, nb)
        m &= b < nb
        t_bin = np.bincount(b[m], minlength=nb)[:nb] / FS
        c_bin = np.bincount(b[on_all[m[on_all]]], minlength=nb)[:nb]
        rates.append(np.where(t_bin >= min_exposure, c_bin / np.maximum(t_bin, 1e-9), np.nan))
        rs = []
        for lo, hi in rate_split:
            mr = m & (omega >= lo) & (omega < hi)
            t_r = mr.sum() / FS
            rs.append(mr[on_all].sum() / t_r if t_r >= min_exposure else np.nan)
        rates_split.append(rs)
    om_tr = np.vstack(om_tr)
    om_tr = om_tr[np.isfinite(om_tr).all(1)]
    base = windows(omega, in_st)   # shuffled-onset baseline: every in-state frame as an onset
    base = base[np.isfinite(base).all(1)].mean(0)
    sacc_max, shuf_max = np.concatenate(sacc_max), np.concatenate(shuf_max)

    # gaze shifts (LE and RE pooled) in state
    gz, tr, exposure, wr = [], [], 0.0, []
    for eye, df in (("LE", R.df_LEgaze), ("RE", R.df_REgaze)):
        gh, gv = gaze_hv(eye)
        exposure += (st & np.isfinite(gh)).sum() / FS
        on, pk = df["onset"].to_numpy().astype(int), df["peak"].to_numpy().astype(int)
        keep = st[on] & np.array([not flip[o:p + 1].any() for o, p in zip(on, pk)], bool)
        on, pk = on[keep], pk[keep]
        trk = st & np.isfinite(gh)
        ons = np.zeros(n, bool)
        ons[on] = True
        w = int(win_sec * FS)
        for k0 in range(0, n - w + 1, w):
            n_tr = trk[k0:k0 + w].sum()
            if n_tr >= min_tracked * w:
                wr.append(ons[k0:k0 + w].sum() / (n_tr / FS))
        if not len(on):
            continue
        h, v = np.deg2rad(np.asarray(getattr(R, f"{eye}_gaze_horizontal_deg"), float)), np.deg2rad(gv)
        gvec = np.c_[np.cos(v) * np.sin(h), (1 if eye == "LE" else -1) * np.cos(v) * np.cos(h), np.sin(v)]
        d_gaze = gvec[pk] - gvec[on]
        d_head = head_rot[pk].apply(head_rot[on].inv().apply(gvec[on])) - gvec[on]
        n2 = np.sum(d_gaze ** 2, 1)
        ok3 = head_ok[on] & head_ok[pk] & (n2 > 0)
        e_df = (R.df_LE if eye == "LE" else R.df_RE).sort_values("onset")
        e_on, e_pk = e_df["onset"].to_numpy().astype(int), e_df["peak"].to_numpy().astype(int)
        i = np.searchsorted(e_on, on - eye_tol)
        has = i < len(e_on)
        has[has] = e_on[i[has]] <= pk[has]
        sign = np.sign(gh[pk] - gh[on])
        hmax = head_max(on, pk)
        g = pd.DataFrame(dict(eye=eye, onset=on, peak=pk, amplitude_deg=np.hypot(gh[pk] - gh[on], gv[pk] - gv[on]),
                              pkv=df["peak_velocity_deg_s"].to_numpy(float)[keep],
                              head_share=np.where(ok3, np.sum(d_head * d_gaze, 1) / np.where(ok3, n2, 1), np.nan),
                              eye_sacc=has, still=hmax < thr[still_pct], still_ok=np.isfinite(hmax)))
        x = eye_signal(R, eye, "x", flip_eye)
        gz.append(g)
        tr.append({k: (windows(sig, on) - sig[on, None]) * sign[:, None] for k, sig in (("gaze", gh), ("head", yaw), ("eye", x))})
        tr[-1]["eye_v"] = windows(savgol_filter(eye_signal(R, eye, "vx", flip_eye), 11, 3), on) * sign[:, None]
        tr[-1]["head_v"] = windows(yv, on) * sign[:, None]
    g = pd.concat(gz, ignore_index=True)
    g["cls"] = pd.Series(np.where(g.still, "eye only", "eye + head")).where(g.eye_sacc & g.still_ok)
    T = {k: np.vstack([t[k] for t in tr]) for k in tr[0]}
    g["head_amp"] = np.abs(T["head"][:, t_ms >= 0]).max(1)   # NaN if the head trace has NaN
    SESS[id(R)] = dict(om_tr=om_tr, base=base, sacc_max=sacc_max, shuf_max=shuf_max, thr=thr,
                       rates=rates, rates_split=rates_split, g=g, T=T, exposure=exposure, wr=np.array(wr),
                       isi=pooled_intervals([R], "gaze", state, speed_threshold, min_bout))

hb_lab = [f"head {lo}-{hi}°" if hi < 360 else f"head >{lo}°" for lo, hi in head_bins]

for group, title in zip(groups, titles):
    d = [SESS[id(R)] for R in group]
    g = pd.concat([s["g"] for s in d])
    report(f"{title}: {len(group)} sessions, {len(set(R.id for R in group))} animals, "
           f"{sum(len(s['sacc_max']) for s in d)} eye saccades, {len(g)} gaze shifts "
           f"({(~g.eye_sacc).sum()} without an eye saccade); eye + head shifts by head movement: "
           + ", ".join(f"{l}: {((g.cls == 'eye + head') & (g.head_amp >= lo) & (g.head_amp < hi)).sum()}"
                       for l, (lo, hi) in zip(hb_lab, head_bins)))


# %% per-session table, then per-animal table (sessions of one animal in one group averaged)
# METHODS: per session: omega_peak = peak of the mean |ω| trace in
# peak_win around saccade onset, omega_base = mean of the shuffled-onset baseline (every in-state frame as an onset);
# rsplit_k = saccade rate (onsets / time) with head |ω| in rate_split[k] (>= min_exposure s; eyes averaged); gaze_amp = median gaze amplitude; gaze_rate = median 10 s window rate, gaze_isi = median ISI; gaze_pkv =
# median gaze peak velocity within gaze_pkv_bin (control); share_k = median head share within gaze amplitude bin k.
# METHODS (A + H, session-mean traces of eye + head shifts in head bin b, t >= 0): eye_peak_b = peak eye displacement
# (with gaze) after gaze onset; lag_b = time of peak head yaw velocity - time of peak eye velocity (both with gaze).
# + lag = head velocity peaks AFTER the eye's.
rows = []
for gi, (group, title) in enumerate(zip(groups, titles)):
    for R in group:
        s, g = SESS[id(R)], SESS[id(R)]["g"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # bins without exposure in either eye stay NaN
            rate = np.nanmean(s["rates"], 0)
            rsplit = np.nanmean(s["rates_split"], 0)
        row = dict(id=R.id, eo=R.eo, group=title, gi=gi,
                   omega_peak=s["om_tr"].mean(0)[pk_w].max() if len(s["om_tr"]) >= min_n else np.nan, omega_base=s["base"].mean(),
                   gaze_amp=g.amplitude_deg.median(), gaze_rate=np.median(s["wr"]) if len(s["wr"]) else np.nan,
                   gaze_isi=np.median(s["isi"]) if len(s["isi"]) >= min_n else np.nan)
        row.update({f"rate_{k}": r for k, r in enumerate(rate)})
        row.update({f"rsplit_{k}": r for k, r in enumerate(rsplit)})
        sm, hm = s["sacc_max"][np.isfinite(s["sacc_max"])], s["shuf_max"][np.isfinite(s["shuf_max"])]
        for p in still_sweep:
            row[f"still_{p}"] = np.mean(sm < s["thr"][p]) if len(sm) >= min_n else np.nan
            row[f"chance_{p}"] = np.mean(hm < s["thr"][p])
            row[f"thr_{p}"] = s["thr"][p]
        row["n_sacc"], row["n_sacc_still"] = len(sm), np.sum(sm < s["thr"][still_pct])
        v = g.pkv[(g.amplitude_deg >= gaze_pkv_bin[0]) & (g.amplitude_deg < gaze_pkv_bin[1])]
        row["gaze_pkv"] = v.median() if len(v) >= min_n else np.nan
        row["n_cls"], row["n_eye_only"] = g.cls.notna().sum(), (g.cls == "eye only").sum()
        row["exposure"] = s["exposure"]
        for k, (lo, hi) in enumerate(zip(gaze_amp_bins[:-1], gaze_amp_bins[1:])):
            hs = g.head_share[(g.amplitude_deg >= lo) & (g.amplitude_deg < hi)].dropna()
            row[f"share_{k}"] = hs.median() if len(hs) >= min_n else np.nan
        post0 = t_ms >= 0
        T = s["T"]
        clean = np.all([np.isfinite(T[k]).all(1) for k in T], 0)
        s["h_mean"] = []
        for b, (lo, hi) in enumerate(head_bins):
            sel = ((g.cls == "eye + head") & (g.head_amp >= lo) & (g.head_amp < hi)).to_numpy() & clean
            hm = {k: T[k][sel].mean(0) for k in T} if sel.sum() >= min_n else None
            s["h_mean"].append(hm)
            if hm:
                row[f"eye_peak_{b}"] = hm["eye"][post0].max()
                row[f"lag_{b}"] = t_ms[post0][np.argmax(hm["head_v"][post0])] - t_ms[post0][np.argmax(hm["eye_v"][post0])]
        rows.append(row)
S = pd.DataFrame(rows)
A = S.groupby(["id", "group", "gi"], as_index=False).mean(numeric_only=True).sort_values(["id", "gi"])

amp_labels = [f"{lo}-{hi}°" if hi < 360 else f"≥{lo}°" for lo, hi in zip(gaze_amp_bins[:-1], gaze_amp_bins[1:])]
LABELS = dict(omega_peak="peak head |ω| after saccade (deg/s)", omega_base="baseline head |ω| (deg/s)",
              **{f"rsplit_{k}": f"saccade rate (Hz), head |ω| {lo}-{hi}°/s" for k, (lo, hi) in enumerate(rate_split)},
              gaze_amp="median gaze amplitude (deg)",
              gaze_rate="gaze shift rate (Hz)", gaze_isi="median gaze ISI (ms)",
              gaze_pkv=f"gaze peak velocity, {gaze_pkv_bin[0]}-{gaze_pkv_bin[1]}° (deg/s)",
              **{f"eye_peak_{b}": f"peak eye displacement (deg), {l}" for b, l in enumerate(hb_lab)},
              **{f"lag_{b}": f"head - eye velocity-peak lag (ms), {l}" for b, l in enumerate(hb_lab)},
              **{f"share_{k}": f"head share, gaze {a}" for k, a in enumerate(amp_labels)})

# METHODS: group effect on per-animal values: linear mixed model, measure ~ C(group) with a random
# intercept per animal; p = likelihood-ratio test vs intercept-only (ML fits, chi2, df = groups - 1),
# Holm-corrected within each family. Linear trend (measure ~ group index) reported alongside.
families = dict(coupling=["omega_peak"], rate_vs_head=[f"rsplit_{k}" for k in range(len(rate_split))], gaze=["gaze_amp", "gaze_rate", "gaze_isi"],
                gaze_control=["gaze_pkv"], head_share=[f"share_{k}" for k in range(len(amp_labels))],
                gaze_dynamics=[f"{c}_{b}" for b in range(len(head_bins)) for c in ("eye_peak", "lag")])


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

# METHODS: head share vs gaze amplitude and age: per-animal values in each gaze-amplitude bin (long format), LMM
# share ~ amp_bin + group (both as linear indices), random intercept per animal. p per term = LR test dropping it
# (ML, chi2 1 df); the amp_bin x group interaction is tested against the additive model the same way.
L = A.melt(id_vars=["id", "gi"], value_vars=[f"share_{k}" for k in range(len(amp_labels))], var_name="amp_bin",
           value_name="share").dropna()
L["amp_bin"] = L.amp_bin.str[6:].astype(int)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    fits = {f: smf.mixedlm(f"share ~ {f}", L, groups=L["id"]).fit(reml=False)
            for f in ("amp_bin + gi", "gi", "amp_bin", "amp_bin * gi")}
full = fits["amp_bin + gi"]
report("\n=== head share of gaze shifts ===")
report(HEAD_SHARE_RULE)
report(f"LMM share ~ gaze amplitude bin + group ({len(L)} animal x group x bin values, bins {', '.join(amp_labels)}):")
report(f"    gaze amplitude: β={full.params['amp_bin']:+.3g}/bin, LR p={chi2.sf(2 * (full.llf - fits['gi'].llf), 1):.3g}")
report(f"    group (age): β={full.params['gi']:+.3g}/group, LR p={chi2.sf(2 * (full.llf - fits['amp_bin'].llf), 1):.3g}")
report(f"    amplitude x group interaction: LR p={chi2.sf(2 * (fits['amp_bin * gi'].llf - full.llf), 1):.3g}")

# METHODS: saccade rate, low vs high head |ω| (rate_split) across age: per-animal rates (long format), LMM
# rate ~ high + group + high x group (high = 0/1 for the head-speed range, group as linear index), random intercept per
# animal. p per term = LR test (ML, chi2 1 df): high vs low, and the interaction (does the high - low difference change
# with age).
Lr = A.melt(id_vars=["id", "gi"], value_vars=["rsplit_0", "rsplit_1"], var_name="w", value_name="rate").dropna()
Lr["high"] = (Lr.w == "rsplit_1").astype(int)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    rf = {f: smf.mixedlm(f"rate ~ {f}", Lr, groups=Lr["id"]).fit(reml=False) for f in ("high + gi", "gi", "high * gi")}
sp = [f"{lo}-{hi}°/s" for lo, hi in rate_split]
report(f"\n=== saccade rate, head |ω| {sp[0]} vs {sp[1]} ===")
report(f"LMM rate ~ head-speed range x group ({len(Lr)} animal x group x range values):")
report(f"    {sp[1]} vs {sp[0]}: β={rf['high + gi'].params['high']:+.3g} Hz, "
       f"LR p={chi2.sf(2 * (rf['high + gi'].llf - rf['gi'].llf), 1):.3g}")
report(f"    difference change with age (interaction): β={rf['high * gi'].params['high:gi']:+.3g} Hz/group, "
       f"LR p={chi2.sf(2 * (rf['high * gi'].llf - rf['high + gi'].llf), 1):.3g}")

report("\n=== descriptive (not tested) ===")
report(f"baseline head |ω| (deg/s):  {describe('omega_base')}")
for k, (lo, hi) in enumerate(zip(omega_bins[:-1], omega_bins[1:])):
    report(f"saccade rate (Hz), |ω| {lo}-{hi}°/s:  "
           + "  ".join(f"{t}: {A[f'rate_{k}'][A.group == t].mean():.2f}" for t in titles))

# METHODS: frequency of head-still events, counted over all sessions (no test): saccades with the head still, the
# same test at shuffled onsets (chance), and eye-only gaze shifts (head still) among gaze shifts with an eye saccade.
report(f"\n=== frequency of head-still events ({state}) ===")
report(STILL_RULE)
for t in titles + ["all groups"]:
    d = S if t == "all groups" else S[S.group == t]
    report(f"{t}: threshold {d[f'thr_{still_pct}'].mean():.1f} deg/s (mean of sessions, range "
           f"{d[f'thr_{still_pct}'].min():.1f}-{d[f'thr_{still_pct}'].max():.1f}); saccades with head still "
           f"{d.n_sacc_still.sum():.0f} / {d.n_sacc.sum():.0f} ({100 * d.n_sacc_still.sum() / d.n_sacc.sum():.2f}%, chance "
           f"{100 * np.average(d[f'chance_{still_pct}'], weights=d.n_sacc):.2f}%); eye-only gaze shifts "
           f"{d.n_eye_only.sum():.0f} / {d.n_cls.sum():.0f} ({100 * d.n_eye_only.sum() / d.n_cls.sum():.2f}%, "
           f"{d.n_eye_only.sum() / d.exposure.sum() * 60:.2f} per min)")
report("sweep, saccades with head still % (chance %):")
for p in still_sweep:
    report(f"    < {p:g}th pct ({S[f'thr_{p}'].mean():.1f} deg/s):  "
           + "  ".join(f"{t}: {100 * np.average(S[f'still_{p}'][S.group == t], weights=S.n_sacc[S.group == t]):.2f} "
                       f"({100 * np.average(S[f'chance_{p}'][S.group == t], weights=S.n_sacc[S.group == t]):.2f})"
                       for t in titles))


def animal_lines(ax, col):
    """One line per animal across groups (FERRET_COLORS), black = mean ± SEM over animals."""
    for fid, g in A.dropna(subset=[col]).groupby("id"):
        ax.plot(g.gi, g[col], marker="o", mfc="w", ms=3, lw=0.8, color=FERRET_COLORS[fid], label=f"F{fid}")
    d = A.dropna(subset=[col]).groupby("gi")[col]
    ax.errorbar(d.mean().index + 0.15, d.mean(), yerr=d.sem(), fmt="o", ms=4, capsize=3, color="k")
    ax.set_xticks(range(len(titles)), titles, rotation=30)
    ax.set_xlim(-0.5, len(titles) - 0.5)
    ax.set_ylabel(LABELS[col])


def summary_fig(col, name, lo=None, hi=None, chance=None):
    """Per-animal values by group; gray dashes = group mean of a chance / baseline column."""
    fig, ax = plt.subplots(figsize=(2.4, 2.4))
    animal_lines(ax, col)
    if chance:
        d = A.groupby("gi")[chance].mean()
        ax.plot(d.index, d, ls="--", color="0.6", lw=1, zorder=0)
    tick_ylim(ax, lo, hi)
    ax.legend(fontsize=5, loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    sns.despine(fig)
    fig.tight_layout()
    save(fig, name)


def group_trace(ax, arr, c, label, ls="-"):
    """Mean ± SEM across rows (sessions or events)."""
    arr = np.asarray(arr, float)
    if len(arr) < 2:
        return
    m, se = arr.mean(0), arr.std(0, ddof=1) / np.sqrt(len(arr))
    ax.plot(t_ms, m, color=c, lw=1, ls=ls, label=label)
    ax.fill_between(t_ms, m - se, m + se, color=c, alpha=0.25, lw=0)


def nice(x):
    """Largest 1, 2 or 5 x 10^k at or below x."""
    e = 10 ** np.floor(np.log10(x))
    return max(m for m in (1, 2, 5) if m * e <= x) * e


# %% A: peak head |ω| after eye-saccade onset, per animal; dashed = shuffled-onset baseline (every in-state frame as
# an onset: the |ω| expected if saccade timing ignored the head)
summary_fig("omega_peak", "A peak head speed", chance="omega_base")


# %% A + H: eye, head and gaze around gaze-shift onset (eye + head shifts, signed horizontal, gaze +), one row per head
# movement bin. Each signal has its own scale, shared across groups within a row; scale bars in the last panel of
# each row. Session mean first (>= min_n shifts), band = mean ± SEM across sessions.
trace_rows = [[{k: [SESS[id(R)]["h_mean"][b][k] for R in group if SESS[id(R)]["h_mean"][b]] for k, _ in SIGNALS}
               for group in groups] for b in range(len(head_bins))]

fig, axes = plt.subplots(len(head_bins), len(groups), figsize=(2 * len(groups) + 0.6, 2 * len(head_bins)), squeeze=False,
                         sharey="row")
for ri, traces in enumerate(trace_rows):
    bars = {k: nice(max(np.abs(np.mean(t[k], 0)).max() for t in traces if len(t[k])) / 2) for k, _ in SIGNALS}
    for ax, t, title in zip(axes[ri], traces, titles):
        for k, c in SIGNALS:
            group_trace(ax, np.array(t[k]) / bars[k], c, k)
        ax.axhline(0, color="0.8", lw=0.5)
        ax.axvline(0, color="0.8", lw=0.5)
        ax.set_title(f"{title} (n={len(t['gaze'])} sessions)", fontsize=7)
        ax.set_xlim(t_ms[0], t_ms[-1])
        ax.set_xlabel("time from gaze onset (ms)")
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.tick_params(axis="y", left=False, labelleft=False)
    axes[ri, 0].set_ylabel(f"eye + head shifts, {hb_lab[ri]}", fontsize=7)
    ax = axes[ri, -1]
    for j, (k, c) in enumerate(SIGNALS):   # one bar per signal, 1 unit = its own scale
        x0 = t_ms[-1] + 40 + 90 * j
        ax.plot([x0, x0], [0, 1], color=c, lw=2, clip_on=False)
        ax.text(x0 + 10, 0.5, f"{bars[k]:g}°", color=c, fontsize=6, va="center", ha="left")
axes[0, -1].legend(fontsize=6, loc="upper left", bbox_to_anchor=(1.5, 1), frameon=False)
fig.tight_layout()
save(fig, "A+H eye head gaze dynamics")


# %% B: saccade rate vs head |ω| (per second spent in each bin); mean ± SEM over animals
fig, ax = plt.subplots(figsize=(2.8, 2.2))
used = np.zeros(nb, bool)
for gi, (title, c) in enumerate(zip(titles, GROUP_COLORS)):
    d = A[A.gi == gi][[f"rate_{k}" for k in range(nb)]]
    ok = (d.count() >= 2).to_numpy()   # bins with < 2 animals have no SD: dropped
    used |= ok
    ax.errorbar(centers[ok], d.mean()[ok], yerr=d.sem()[ok], fmt="o-", ms=3, lw=1, capsize=2, color=c, label=title)
ax.set_xscale("log")
ax.minorticks_off()
x_lo, x_hi = max(omega_bins[np.argmax(used)], 1), omega_bins[nb - np.argmax(used[::-1])]
ax.set_xlim(x_lo, x_hi)
x_ticks = sorted({x_lo, x_hi} | {t for t in (1, 10, 100) if x_lo <= t <= x_hi})
ax.set_xticks(x_ticks, [f"{t:g}" for t in x_ticks])
ax.set_xlabel("head |ω| (deg/s)")
ax.set_ylabel("saccade rate (Hz)")
tick_ylim(ax, 0)
ax.legend(fontsize=6, frameon=False)
sns.despine(fig)
fig.tight_layout()
save(fig, "B rate vs head speed")

# B summary: per-animal saccade rate in the low and high head |ω| ranges (rate_split), shared y
fig, axes = plt.subplots(1, len(rate_split), figsize=(1.1 * len(rate_split) + 0.3, 2.4), sharey=True)
for k, ax in enumerate(axes):
    animal_lines(ax, f"rsplit_{k}")
    ax.set_title(f"head |ω| {rate_split[k][0]}-{rate_split[k][1]}°/s", fontsize=7)
    ax.set_ylabel("saccade rate (Hz)" if k == 0 else "")
tick_ylim(axes[0], 0)
axes[-1].legend(fontsize=5, loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
sns.despine(fig)
fig.tight_layout()
save(fig, "B rate low vs high head speed")


# %% C: gaze-shift amplitude, peak velocity and ISI distributions (pooled shifts); per-animal amplitude, rate, ISI
# ISIs are whole frames; log-spaced bins 50 ms - 5 s with edges on half frames (as fig2).
isi_bins = (np.unique(np.round(np.logspace(np.log10(50), np.log10(5000), 20) * FS / 1000)) - 0.5) * 1000 / FS
figs = {k: plt.subplots(figsize=(3, 2.2)) for k in ("amp", "pkv", "isi", "rate")}
pool = {"amp": [], "pkv": []}
for group, title, c in zip(groups, titles, GROUP_COLORS):
    g = pd.concat([SESS[id(R)]["g"] for R in group])
    g = g[(g.amplitude_deg > 0) & (g.pkv > 0)]
    for k, x in (("amp", g.amplitude_deg.to_numpy()), ("pkv", g.pkv.to_numpy())):
        pool[k].append(x)
        sns.histplot(ax=figs[k][1], x=x, log_scale=True, bins=80, element="step", fill=False, stat="density", color=c, label=title)
    sns.histplot(ax=figs["isi"][1], x=np.concatenate([SESS[id(R)]["isi"] for R in group]), bins=isi_bins,
                 element="step", fill=False, stat="probability", color=c, label=title)
    sns.histplot(ax=figs["rate"][1], x=np.concatenate([SESS[id(R)]["wr"] for R in group]), bins=rate_bins,
                 element="step", fill=False, stat="probability", color=c, label=title)
for k, xlab in (("amp", "gaze amplitude (deg)"), ("pkv", "gaze peak velocity (deg/s)"),
                ("isi", "inter-gaze-shift interval (ms)"), ("rate", f"gaze shift rate (Hz, {win_sec} s windows)")):
    fig, ax = figs[k]
    if k in pool:
        ax.set_xlim(np.percentile(np.concatenate(pool[k]), [0.1, 99.5]))
    elif k == "isi":
        ax.set_xscale("log")
    ax.set_xlabel(xlab)
    tick_ylim(ax, 0)
    ax.legend(fontsize=6, frameon=False)
    sns.despine(fig)
    fig.tight_layout()
    save(fig, f"C gaze {k} distribution")
for col in ("gaze_amp", "gaze_rate", "gaze_isi"):
    summary_fig(col, f"C {col}")


# %% G: head share of the gaze shift by gaze amplitude, per group; mean ± SEM over animals
fig, ax = plt.subplots(figsize=(2.8, 2.2))
for gi, (title, c) in enumerate(zip(titles, GROUP_COLORS)):
    d = A[A.gi == gi][[f"share_{k}" for k in range(len(amp_labels))]]
    ax.errorbar(np.arange(len(amp_labels)) + 0.06 * (gi - (len(groups) - 1) / 2), d.mean(), yerr=d.sem(),
                fmt="o-", ms=3, lw=1, capsize=2, color=c, label=title)
ax.set_xticks(range(len(amp_labels)), amp_labels)
ax.set_xlabel("gaze amplitude")
ax.set_ylabel("head share of gaze shift")
tick_ylim(ax, 0, 1)
ax.legend(fontsize=6, frameon=False)
sns.despine(fig)
fig.tight_layout()
save(fig, "G head share by gaze amplitude")


# %% A + H summaries: peak eye displacement and head - eye velocity-peak lag, per animal and head bin
for b, l in enumerate(hb_lab):
    summary_fig(f"eye_peak_{b}", f"H eye peak, {l.replace('>', 'over ')}")
    summary_fig(f"lag_{b}", f"H head-eye lag, {l.replace('>', 'over ')}")


# %% stats file
if SAVE_FIGS and SAVELOC is not None:
    (SAVELOC / f"fig3 stats{fig_tag}.txt").write_text("\n".join(stats_lines) + "\n")
