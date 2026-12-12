## Fig 4. Gaze strategy during turns develops
#
# Builds on Fig 4: stabilization in the specific case of locomotor turns, following Wallace et al. 2025 (pursuit turns in P56+ ferrets).
#
# - **A.** Turn detection: definition (e.g., head yaw velocity above X°/s for over Y ms, or heading change from the overhead track) with example turns. Report counts per group.
# - **B, C.** Eye and head position (B) and velocity (C) around eye saccades in turns, by eye amplitude class and group
#   (ported from eye_head_v2, Wallace Fig 4A / 4C).
# - **D.** Peak head velocity vs peak counter-rotation (PSCR) eye velocity, and vs peak saccadic eye velocity, by group
#   (ported from eye_head_v2, Wallace Fig 4D).
# - **E.** Forward saccade amplitude vs PSCR amplitude, by group.
# - **F.** Gaze stability between saccades within turns (slip during PSCR), by group.
#
# NOTE: eye data are 6 Hz filtered upstream, so every saccade rings into a negative after-lobe that looks like a
# small PSCR. Head-still saccades outside turns measure that ringing (dashed lines / "ring_" columns): only PSCR
# beyond it, and its scaling with head velocity, is counter-rotation.


# %% Figure 4: gaze strategy during turns across EO groups (each panel saved as its own figure)
# Set your paths in local_config.py (copy local_config.py.example to get started).
import sys
sys.path.insert(0, "")  # ensure cwd is on path so local_config.py is found
from setup_check import local_config
sys.path.insert(0, local_config.EYETOOLS_ROOT)
from utils.config import SAVELOC
from utils.find_arcs import find_arcs
import pickle
import warnings
import numpy as np
import pandas as pd
from scipy.stats import chi2, spearmanr
from scipy.signal import savgol_filter
from scipy.ndimage import gaussian_filter1d
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import seaborn as sns
from analyses.helper_functions import (NORMAL_IDS, FERRET_COLORS, EO_BINS, FS, EYE_COLOR, HEAD_COLOR, LE_COLOR,
                                       RE_COLOR, eo_groups, unwrap_deg, eye_signal, running_mask, head_eye_windows,
                                       plot_mean_se, set_style, save_fig)
set_style()

with open("./analyses/results.pkl", "rb") as f:
    Results = pickle.load(f)

# SETTINGS
SAVE_FIGS = True                     # figures + stats file
eo_bins = EO_BINS                     # EO groups to compare
EXCLUDE = ((757, 2), (757, 3))        # (id, EO): LE horizontal tracking jitter, RE untracked
EXCLUDE_HEAD = ((402, 4),)            # (id, EO): head-pose flips
Results = [R for R in Results if (R.id, R.eo) not in EXCLUDE + EXCLUDE_HEAD]

TURN_DEF = "path"                     # "head": head yaw velocity (IMU); "path": arcs in the overhead body path (find_arcs)
state = "all"                     # "running" (locomotor turns, main) or "all": state at turn onset
flip_eye = "LE"                       # head frame: eye + = head yaw +, gaze = yaw + eye
speed_threshold, min_bout = 20, 30    # running_mask (mm/s, frames)
yaw_jump = 10                         # deg/frame: head-pose flip; frames within 5 of one are dropped
# HEAD TURN: a run of same-sign head yaw velocity > turn_lo deg/s that holds > turn_hi deg/s for >= turn_min frames
# and turns the head >= turn_deg. Onset / end = the turn_lo crossings.
turn_lo, turn_hi = 20, 60             # deg/s
turn_min = 18                         # frames (150 ms)
turn_deg = 30                         # deg
# B-D (as eye_head_v2)
pair_window = 30                      # frames (250 ms) an eye saccade may lead its head saccade
pre, post = 24, 72                    # frames: -200 to +600 ms from eye-saccade onset
pscr_win = 24                         # frames (200 ms) after the eye saccade ends: counter-rotation window (also E, F)
amp_classes = [(5, 10), (10, 15), (15, np.inf)]   # Wallace Fig 4A/4C classes, horizontal deg
min_ev = 3                            # min saccades for a session trace / bin / PSCR measure
bars = {"pos": (20, 40, "deg"), "vel": (100, 100, "deg/s")}   # scale bar sizes: eye, head, unit
bar_ms = 250
head_vel_bins = np.arange(0, 650, 100)   # deg/s, 4D bins
min_bin_sess = 3                      # min sessions for a 4D binned mean to be drawn
min_fit = 10                          # min saccades for a session's eye-vs-head velocity slope
# E, F
# PSCR: after a forward saccade ends (position peak), the run of eye velocity against the saccade that starts
# within pscr_start frames; ends when eye velocity turns back, at the next saccade onset (same eye) or at pscr_max.
pscr_start = 3                        # frames
pscr_max = 60                         # frames (500 ms)
still_vel = 20                        # deg/s: head-still saccade (ringing reference) = |head yaw v| below this
                                      # from onset - 12 frames to saccade end + pscr_win, outside turns
min_n = 10                            # min saccades per session (medians)
min_bin = 5                           # min saccades per session in a bin (E, F)
head_v_bins = [0, 50, 100, 150, 200, 300]   # deg/s, mean head yaw velocity after the saccade (F)
hv_range = (50, 150)                  # deg/s: fixed head-velocity range for per-animal slip fraction (F)
amp_bins = [0, 5, 10, 15, 20, 40]     # deg, forward saccade horizontal amplitude (E)
n_examples = 5                        # s of recording per example (A)
example_pick = (5, 3)                 # candidate # shown in A for the first / last group (see A candidate figures)
n_candidates = 10                     # candidate examples drawn per group (A)

TURN_RULE = (f"head turn = same-sign head yaw velocity > {turn_lo} deg/s that holds > {turn_hi} deg/s for >= "
             f"{turn_min / FS * 1000:.0f} ms and turns the head >= {turn_deg} deg; onset / end at the {turn_lo} deg/s "
             f"crossings" if TURN_DEF == "head" else
             "path turn = arc in the overhead body path (find_arcs: same-direction curvature while moving > 50 mm/s, "
             ">= 0.5 s, heading change >= 30 deg); direction from the head yaw change over the arc")
PSCR_RULE = (f"PSCR = run of eye-in-head velocity against the saccade starting within {pscr_start / FS * 1000:.0f} ms "
             f"of saccade end, ended by eye velocity turning back, the next saccade onset or {pscr_max / FS * 1000:.0f} "
             f"ms; amplitude = eye displacement over the run (+ = against the saccade), duration = run length")
groups, titles = eo_groups(Results, pool_by_eo=True, eo_bins=eo_bins, normal_ids=NORMAL_IDS)
GROUP_COLORS = sns.color_palette("Greys", len(groups) + 1)[1:]
fig_tag = f" {TURN_DEF} turns {state} ({len(groups)} EO groups)"

stats_lines = []


def report(s=""):
    """Print a stats line and keep it for the stats text file."""
    print(s)
    stats_lines.append(s)


def save(fig, name):
    if SAVE_FIGS:
        save_fig(fig, f"fig4{name}{fig_tag}")


def tick_ylim(ax, lo=None, hi=None):
    """Y limits on the first and last tick, so both ends of the axis are labeled."""
    lo0, hi0 = ax.get_ylim()
    ticks = MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]).tick_values(lo0 if lo is None else lo, hi0 if hi is None else hi)
    ax.set_yticks(ticks)
    ax.set_ylim(ticks[0], ticks[-1])


def runs(m):
    """Start / stop (exclusive) of each True run."""
    d = np.diff(np.concatenate(([0], m.astype(int), [0])))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def head_turns(yaw, yv):
    """Head turns (TURN_RULE): onset, end (exclusive), sign (+ = yaw +), turn (deg)."""
    out = []
    for s in (1, -1):
        for a, b in zip(*runs(s * yv > turn_lo)):
            fa, fb = runs(s * yv[a:b] > turn_hi)
            if len(fa) and (fb - fa).max() >= turn_min and s * (yaw[b - 1] - yaw[a]) >= turn_deg:
                out.append((a, b, s))
    return pd.DataFrame(sorted(out), columns=["onset", "end", "sign"])


def path_turns(R, yaw):
    """find_arcs turns, signed by the head yaw change over the arc; arcs with untracked yaw at either end dropped."""
    arcs = find_arcs(R)
    T = pd.DataFrame(dict(onset=arcs.onset, end=arcs.end, sign=np.sign(yaw[arcs.end - 1] - yaw[arcs.onset])))
    return T[T.sign.notna() & (T.sign != 0)].reset_index(drop=True)


def pscr(x, v, yv, o, p, nxt, s):
    """PSCR of one saccade (PSCR_RULE), signed so the saccade is +: amplitude (deg), duration (ms), head yaw v over
    pscr_win after saccade end (deg/s), slip = mean gaze (head + eye) velocity over the PSCR (deg/s), slip fraction =
    slip / mean head yaw v over the PSCR (head > 30 deg/s). NaN if any signal is NaN over [onset, PSCR end] or the
    head window."""
    stop = min(nxt, p + pscr_max, len(x) - 1)
    if p + pscr_win >= len(x) or not np.isfinite(yv[p + 1:p + 1 + pscr_win]).all():
        return np.nan, np.nan, np.nan, np.nan, np.nan
    head_v = s * yv[p + 1:p + 1 + pscr_win].mean()
    neg = np.flatnonzero(s * v[p:p + pscr_start + 1] < 0)
    if not len(neg):
        return 0.0, 0.0, head_v, np.nan, np.nan
    a = b = p + neg[0]
    while b < stop and s * v[b] < 0:
        b += 1
    if not (np.isfinite(x[o:b + 1]).all() and np.isfinite(v[o:b + 1]).all() and np.isfinite(yv[o:b + 1]).all()):
        return np.nan, np.nan, np.nan, np.nan, np.nan
    h = s * yv[a:b].mean()
    slip = h + s * v[a:b].mean()
    return s * (x[a] - x[b]), (b - a) / FS * 1000, head_v, slip, slip / h if h > 30 else np.nan


report(f"Figure 4 stats. Turns: {TURN_DEF}, state: {state}. EO groups: {', '.join(titles)}")
report(TURN_RULE)
report(PSCR_RULE)


# %% per-session tables: turns, eye saccades with head context (B-D), forward saccades with their PSCR (E, F),
# head-still saccades
# METHODS: head yaw velocity = R.yaw_v, savgol(11, 3), deg/s. Head-pose flips (single-frame unwrapped yaw step >
# yaw_jump deg) are tracking artifacts: head signals are NaN within 5 frames of one. Turns (TURN_RULE) are kept
# when their onset frame is in `state` (running = in a running bout, running_mask) and the head is tracked over
# the turn. Turn rate = turns / in-state tracked-yaw time.
# METHODS: eye-in-head = horizontal eye position / velocity (velocity savgol(11, 3)), head frame (+ = head yaw +);
# gaze = head yaw + eye-in-head. LE and RE are treated as separate eyes and pooled.
# METHODS (B-D, as eye_head_v2): head saccades = R.df_head without a head-pose flip in [onset - 5, peak + 5]. One row
# per eye saccade (E) with onset-aligned traces (W) from head_eye_windows (helper_functions): head yaw and horizontal
# eye, zeroed at eye onset and signed so the head turns + (paired head saccade's direction, else the dominant head
# velocity in the window); velocities savgol(11, 3). in_turn = eye onset inside an in-state turn (TURN_RULE; in
# eye_head_v2: find_arcs turns, any state). with_head = eye displacement has the head's sign. clean = NaN-free window.
# METHODS (E, F): forward saccades = eye saccades with onset inside an in-state turn whose horizontal displacement
# (onset -> position peak) has the turn's sign; PSCR per saccade (PSCR_RULE, pscr()). Head yaw velocity = mean over
# pscr_win frames after saccade end, signed with the saccade. Slip = mean gaze velocity over the PSCR (0 = gaze held
# still; + = gaze carried with the head); slip fraction = slip / mean head yaw velocity over the PSCR (= 1 - gain),
# PSCRs with head > 30 deg/s.
# METHODS (ringing reference): head-still saccades = eye saccades outside turns (any state) with |head yaw v| <
# still_vel from onset - 12 frames to saccade end + pscr_win; same PSCR measure, signed with the saccade. Their PSCR
# is the 6 Hz filter's after-lobe plus any post-saccadic drift, with no head movement to counter.
t_ms = np.arange(-pre, post) / FS * 1000
SESS = {}
for R in (R for group in groups for R in group):
    n = len(R.yaw)
    yaw = unwrap_deg(R.yaw)
    jump = np.abs(np.diff(yaw)) > yaw_jump   # head-pose flips
    flip = np.zeros(n, bool)
    for j in np.flatnonzero(jump):
        flip[max(j - 5, 0):j + 6] = True
    yaw[flip] = np.nan
    yv = np.where(flip, np.nan, np.rad2deg(savgol_filter(np.asarray(R.yaw_v, float), 11, 3)))
    run = np.isfinite(np.asarray(R.speed, float)) & running_mask(R, speed_threshold, min_bout)
    st = np.ones(n, bool) if state == "all" else run

    T_head, T_path = head_turns(yaw, yv), path_turns(R, yaw)
    T_all, other = (T_head, T_path) if TURN_DEF == "head" else (T_path, T_head)
    in_other = np.zeros(n, bool)
    for a, b in zip(other.onset, other.end):
        in_other[a:b] = True
    sign = np.zeros(n)                  # turn sign on frames inside a turn (any state), 0 outside
    for a, b, s in zip(T_all.onset, T_all.end, T_all.sign):
        sign[a:b] = s
    T = T_all[st[T_all.onset] & np.array([np.isfinite(yaw[a:b]).all() for a, b in zip(T_all.onset, T_all.end)], bool)]
    T = T.reset_index(drop=True)
    T["dur_ms"] = (T.end - T.onset) / FS * 1000
    T["turn_deg"] = T.sign * np.array([yaw[b - 1] - yaw[a] for a, b in zip(T.onset, T.end)])
    T["overlap"] = [in_other[a:b].any() for a, b in zip(T.onset, T.end)]
    in_st_turn = np.zeros(n, bool)
    for a, b in zip(T.onset, T.end):
        in_st_turn[a:b] = True

    # B-D: eye saccades with their head context (eye_head_v2 event tables + 4D saccade-lobe cell)
    H = R.df_head
    H = H.loc[[not jump[max(o - 5, 0):p + 5].any() for o, p in zip(H["onset"].astype(int), H["peak"].astype(int))]]
    e, W = head_eye_windows(R, H.reset_index(drop=True), flip_eye, pre, post, pair_window, pscr_win, yaw_jump)
    e["in_turn"] = in_st_turn[e["onset"].to_numpy()]
    e["with_head"] = np.sign(e["eye_disp"]) == e["head_sign"]   # eye moved the way the head turned (paired or not)
    end = np.clip((e.peak - e.onset).to_numpy(int) + pre, pre, pre + post - 1)
    e["eye_sacc_vel"] = [W["eye_vel"][i, pre:j + 1].max() for i, j in enumerate(end)]

    # E, F: forward saccades with their PSCR; head-still saccades
    P, ring = [], []
    for eye, df in (("LE", R.df_LE), ("RE", R.df_RE)):
        x = eye_signal(R, eye, "x", flip_eye)
        v = savgol_filter(eye_signal(R, eye, "vx", flip_eye), 11, 3)
        df = df.sort_values("onset")
        on, pk = df["onset"].to_numpy().astype(int), df["peak"].to_numpy().astype(int)
        disp = x[pk] - x[on]
        nxt = np.r_[on[1:], n]
        for o, p, d, nx in zip(on, pk, disp, nxt):
            if not np.isfinite(d) or d == 0:
                continue
            s = np.sign(d)
            if in_st_turn[o] and s == sign[o]:
                P.append((eye, o, s * d, *pscr(x, v, yv, o, p, nx, s)))
            elif sign[o] == 0 and o >= 12 and p + pscr_win < n and np.all(np.abs(yv[o - 12:p + pscr_win + 1]) < still_vel):
                ring.append((eye, o, s * d, *pscr(x, v, yv, o, p, nx, s)))
    cols = ["eye", "onset", "amp", "pscr_amp", "pscr_dur", "head_v", "slip", "slip_frac"]
    P = pd.DataFrame(P, columns=cols).dropna(subset=["pscr_amp"])
    ring = pd.DataFrame(ring, columns=cols).dropna(subset=["pscr_amp"])
    SESS[id(R)] = dict(T=T, E=e, W=W, P=P, ring=ring,
                       exposure=(st & np.isfinite(yaw)).sum() / FS / 60,
                       yaw=yaw, yv=yv)

for group, title in zip(groups, titles):
    d = [SESS[id(R)] for R in group]
    T = pd.concat([s["T"] for s in d])
    report(f"{title}: {len(group)} sessions, {len(set(R.id for R in group))} animals, {len(T)} turns "
           f"({100 * T.overlap.mean():.0f}% overlap a {'path' if TURN_DEF == 'head' else 'head'} turn; median "
           f"{T.dur_ms.median():.0f} ms, {T.turn_deg.median():.0f} deg), "
           f"{sum((s['E'].in_turn & s['E'].clean & s['E'].with_head).sum() for s in d)} clean with-head eye saccades "
           f"in turns (B-D), {sum(len(s['P']) for s in d)} forward saccades in turns (E, F), "
           f"{sum(len(s['ring']) for s in d)} head-still saccades (ringing reference)")


# %% per-session table, then per-animal table (sessions of one animal in one group averaged)
# METHODS: per session: turn_rate = in-state turns per min of in-state tracked-yaw time.
# METHODS (B-D, as eye_head_v2's per-session cell): eye saccades in turns, clean, with the head (>= min_ev, else NaN).
# cr_peak_vel = median most-negative eye velocity in the pscr_win frames after the saccade (counter-rotation);
# pscr_gain = median of mean eye / mean head velocity over that window (head > 30 deg/s), -1 = full compensation;
# pct_eye_in_turn = % of eye saccades in turns; sacc_vel_slope / cr_vel_slope = OLS slope of peak saccadic / peak
# counter-rotation eye velocity on peak head velocity (>= min_fit saccades).
# METHODS (E, F): pscr_ratio / ring_ratio = median PSCR amplitude / saccade amplitude (forward / head-still
# saccades, >= min_n); slip / slip_frac = median slip (deg/s) / slip fraction over forward saccades with head yaw v
# in hv_range (>= min_n). Binned values:
# session median per bin (>= min_bin saccades).
nh, na = len(head_v_bins) - 1, len(amp_bins) - 1


def binned(d, col, by, edges):
    """Median of col in each bin of by (NaN with < min_bin)."""
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        x = d[col][(d[by] >= lo) & (d[by] < hi)].dropna()
        out.append(x.median() if len(x) >= min_bin else np.nan)
    return out


rows = []
for gi, (group, title) in enumerate(zip(groups, titles)):
    for R in group:
        s = SESS[id(R)]
        T, e, P, rg = s["T"], s["E"], s["P"], s["ring"]
        pscr_sacc = e[e.in_turn & e.clean & e.with_head]
        enough_pscr = len(pscr_sacc) >= min_ev
        h = P[(P.head_v >= hv_range[0]) & (P.head_v < hv_range[1])]
        row = dict(id=R.id, eo=R.eo, group=title, gi=gi, n_turns=len(T),
                   turn_rate=len(T) / s["exposure"],
                   pscr_gain=pscr_sacc.pscr_gain.median() if enough_pscr else np.nan,
                   cr_peak_vel=pscr_sacc.eye_cr_vel.median() if enough_pscr else np.nan,
                   pct_eye_in_turn=100 * e.in_turn.mean(),
                   slip=h.slip.median() if h.slip.notna().sum() >= min_n else np.nan,
                   slip_frac=h.slip_frac.median() if h.slip_frac.notna().sum() >= min_n else np.nan,
                   pscr_ratio=(P.pscr_amp / P.amp).median() if len(P) >= min_n else np.nan,
                   ring_ratio=(rg.pscr_amp / rg.amp).median() if len(rg) >= min_n else np.nan)
        for name, yc in (("sacc_vel_slope", "eye_sacc_vel"), ("cr_vel_slope", "eye_cr_vel")):
            d = pscr_sacc.dropna(subset=["head_peak_vel", yc])
            row[name] = np.polyfit(d.head_peak_vel, d[yc], 1)[0] if len(d) >= min_fit else np.nan
        for name, col, d, by, edges in (("hslip", "slip", P, "head_v", head_v_bins), ("aamp", "pscr_amp", P, "amp", amp_bins),
                                        ("aring", "pscr_amp", rg, "amp", amp_bins)):
            row.update({f"{name}_{j}": m for j, m in enumerate(binned(d, col, by, edges))})
        rows.append(row)
S = pd.DataFrame(rows)
A = S.groupby(["id", "group", "gi"], as_index=False).mean(numeric_only=True).sort_values(["id", "gi"])

LABELS = dict(turn_rate="turns per min", pct_eye_in_turn="eye saccades in turns (%)",
              pscr_gain="PSCR gain (eye / head velocity)", cr_peak_vel="counter-rotation peak velocity (deg/s)",
              sacc_vel_slope="saccade lobe vs head velocity (slope)", cr_vel_slope="counter-rotation vs head velocity (slope)",
              pscr_ratio="PSCR / saccade amplitude", ring_ratio="head-still PSCR / saccade amplitude",
              slip=f"gaze slip during PSCR (deg/s), head {hv_range[0]}-{hv_range[1]}°/s",
              slip_frac=f"slip / head velocity, head {hv_range[0]}-{hv_range[1]}°/s")

# METHODS: group effect on per-animal values: linear mixed model, measure ~ C(group) with a random
# intercept per animal; p = likelihood-ratio test vs intercept-only (ML fits, chi2, df = groups - 1),
# Holm-corrected within each family. Linear trend (measure ~ group index) reported alongside.
families = dict(turns=["turn_rate", "pct_eye_in_turn"],
                pscr=["pscr_gain", "cr_peak_vel", "sacc_vel_slope", "cr_vel_slope"],
                pscr_vs_saccade=["pscr_ratio"], slip=["slip", "slip_frac"], ringing_control=["ring_ratio"])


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

# METHODS: PSCR above ringing: per-animal pscr_ratio - ring_ratio, LMM intercept (random intercept per animal, ML),
# Wald z-test; does the PSCR exceed the filter after-lobe for the same saccade size?
d = A.dropna(subset=["pscr_ratio", "ring_ratio"]).assign(diff=lambda x: x.pscr_ratio - x.ring_ratio)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    fit = smf.mixedlm("diff ~ 1", d, groups=d["id"]).fit(reml=False)
report(f"\n=== PSCR vs ringing reference ===")
report(f"PSCR / saccade amplitude minus head-still value: {fit.params['Intercept']:+.3g} (SE {fit.bse['Intercept']:.2g}), "
       f"z-test p={fit.pvalues['Intercept']:.3g}, {len(d)} animal x group values")

# METHODS: slip vs head velocity (F): per-animal bin medians (long format), LMM y ~ head bin + group (both
# linear indices), random intercept per animal. p per term = LR test dropping it (ML, chi2 1 df); head bin x group
# interaction (does the scaling change with age) tested against the additive model the same way.
hv_labels = [f"{lo}-{hi}" for lo, hi in zip(head_v_bins[:-1], head_v_bins[1:])]
report("\n=== scaling with head yaw velocity (bins " + ", ".join(hv_labels) + " deg/s) ===")
for name, lab in (("hslip", "slip"),):
    L = A.melt(id_vars=["id", "gi"], value_vars=[f"{name}_{k}" for k in range(nh)], var_name="b", value_name="y").dropna()
    L["b"] = L.b.str.split("_").str[1].astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fits = {f: smf.mixedlm(f"y ~ {f}", L, groups=L["id"]).fit(reml=False) for f in ("b + gi", "gi", "b", "b * gi")}
    full = fits["b + gi"]
    report(f"{lab} ({len(L)} animal x group x bin values):")
    report(f"    head velocity: β={full.params['b']:+.3g}/bin, LR p={chi2.sf(2 * (full.llf - fits['gi'].llf), 1):.3g}")
    report(f"    group (age): β={full.params['gi']:+.3g}/group, LR p={chi2.sf(2 * (full.llf - fits['b'].llf), 1):.3g}")
    report(f"    head velocity x group: LR p={chi2.sf(2 * (fits['b * gi'].llf - full.llf), 1):.3g}")

report("\n=== descriptive (not tested) ===")
for group, t in zip(groups, titles):
    T = pd.concat([SESS[id(R)]["T"] for R in group])
    report(f"{t}: turn duration {T.dur_ms.median():.0f} ms (IQR {T.dur_ms.quantile(0.25):.0f}-{T.dur_ms.quantile(0.75):.0f}), "
           f"turn {T.turn_deg.median():.0f} deg (IQR {T.turn_deg.quantile(0.25):.0f}-{T.turn_deg.quantile(0.75):.0f})")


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
    """Per-animal values by group; gray dashes = group mean of a chance / reference column."""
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


def binned_fig(ax, name, edges, xlab, ylab, ref=None):
    """Per-animal bin medians, mean ± SEM over animals per group; dashed = ref columns (same bins)."""
    x = (np.array(edges[:-1]) + np.array(edges[1:])) / 2
    for gi, (title, c) in enumerate(zip(titles, GROUP_COLORS)):
        d = A[A.gi == gi][[f"{name}_{k}" for k in range(len(x))]]
        ax.errorbar(x + 1.5 * (gi - (len(groups) - 1) / 2), d.mean(), yerr=d.sem(), fmt="o-", ms=3, lw=1, capsize=2,
                    color=c, label=title)
        if ref:
            ax.plot(x, A[A.gi == gi][[f"{ref}_{k}" for k in range(len(x))]].mean(), ls="--", lw=0.8, color=c)
    ax.set_xlim(edges[0], edges[-1])
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)


# %% A: turn detection: example turns (first and last group), turns per minute per animal
# Candidates = n_examples-s stretches (starting 0.5 s before a turn, any session of the group) with head and
# position fully tracked that hold 1-2 turns, all fully inside; ranked by the path heading change of their weakest
# turn, non-overlapping within a session. All n_candidates are drawn per group (A candidates); example_pick picks
# the one shown. Shows the data turns are detected from (path turns: find_arcs on the overhead path). Top: overhead
# path, turns thick. Middle: path speed (find_arcs speed_min dashed). Bottom: path heading change accumulated while
# speed > 50 mm/s, zeroed at the start (+ = left). Turns shaded. Path smoothed as find_arcs' fine scale (80 ms).
w = int(n_examples * FS)


def path_kin(px, py, k):
    """Smoothed path, speed (mm/s) and heading change accumulated while speed > 50 mm/s (deg) over frames k."""
    x, y = gaussian_filter1d(px[k], 0.08 * FS), gaussian_filter1d(py[k], 0.08 * FS)
    dx, dy = np.gradient(x) * FS, np.gradient(y) * FS
    speed = np.hypot(dx, dy)
    dth = np.diff(np.unwrap(np.arctan2(dy, dx)), prepend=np.arctan2(dy[0], dx[0]))
    return x, y, speed, np.rad2deg(np.cumsum(np.where(speed > 50, dth, 0)))


def min_ticks(ax, lo=None):
    """Y ticks at the ends and 0 only (0 dropped when within 25% of the range of an end)."""
    tick_ylim(ax, lo)
    t = ax.get_yticks()
    near = min(abs(t[0]), abs(t[-1])) < 0.25 * (t[-1] - t[0])
    ax.set_yticks(sorted({t[0], t[-1]} | ({0} if t[0] <= 0 <= t[-1] and (not near or 0 in (t[0], t[-1])) else set())))


def candidates(group):
    """Top n_candidates example stretches of a group: (score, R, start frame), best first."""
    out = []
    for R in group:
        T, yaw = SESS[id(R)]["T"], SESS[id(R)]["yaw"]
        px, py = np.asarray(R.position_x, float), np.asarray(R.position_y, float)
        for o in np.maximum(T.onset.to_numpy() - int(FS / 2), 0):
            k = np.arange(o, min(o + w, len(yaw)))
            inside = (T.onset >= o) & (T.end <= o + w)
            touch = (T.end > o) & (T.onset < o + w)
            if not (1 <= inside.sum() <= 2 and touch.sum() == inside.sum()):
                continue
            if not (np.isfinite(yaw[k]).all() and np.isfinite(px[k]).all() and np.isfinite(py[k]).all()):
                continue
            h = path_kin(px, py, k)[3]
            out.append((min(abs(h[b - o - 1] - h[a - o]) for a, b in zip(T.onset[inside], T.end[inside])), R, o))
    picked = []
    for c in sorted(out, key=lambda c: -c[0]):
        if all(c[1] is not R or abs(c[2] - o) >= w for _, R, o in picked):
            picked.append(c)
        if len(picked) == n_candidates:
            break
    return picked


def draw_example(axes, R, t0, title, fs=7):
    """Path, speed and heading panels of one example; returns its caption line."""
    T = SESS[id(R)]["T"]
    px, py = np.asarray(R.position_x, float), np.asarray(R.position_y, float)
    k = np.arange(t0, min(t0 + w, len(px)))
    t = (k - t0) / FS
    x, y, speed, heading = path_kin(px, py, k)
    in_turn = np.zeros(len(k), bool)
    shown = []
    for a, b in zip(T.onset, T.end):
        if b > t0 and a < t0 + w:
            in_turn[max(a - t0, 0):b - t0] = True
            shown.append(f"{(b - a) / FS * 1000:.0f} ms, {heading[b - t0 - 1] - heading[a - t0]:+.0f} deg")
            for ax in axes[1:]:
                ax.axvspan((a - t0) / FS, (b - t0) / FS, color="0.9", lw=0)
    ax = axes[0]
    ax.plot(x - x[0], y - y[0], color="0.6", lw=0.8)
    ax.plot(np.where(in_turn, x - x[0], np.nan), np.where(in_turn, y - y[0], np.nan), color="k", lw=2)
    ax.plot(0, 0, "o", color="k", ms=3)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(title, fontsize=fs)
    axes[1].plot(t, speed, color="k", lw=0.8)
    axes[1].axhline(50, color="0.5", ls="--", lw=0.5)
    axes[1].set_ylabel("speed\n(mm/s)")
    axes[2].plot(t, heading, color="k", lw=0.8)
    axes[2].set_ylabel("heading\n(deg)")
    axes[2].set_xlabel("time (s)")
    for ax in axes[1:]:
        ax.set_xlim(0, n_examples)
    axes[1].tick_params(labelbottom=False)
    min_ticks(axes[1], 0)
    min_ticks(axes[2])
    return f"F{R.id} EO{R.eo}, frames {t0}-{t0 + w}: {len(shown)} turn(s) ({'; '.join(shown)})"


ratios = dict(height_ratios=[1.6, 0.4, 0.5])
fig, axes = plt.subplots(3, 2, figsize=(6.5, 3.4), gridspec_kw=ratios, layout="constrained")
caption = []
for col, (group, title) in enumerate(((groups[0], titles[0]), (groups[-1], titles[-1]))):
    cands = candidates(group)
    # candidates: 2 rows of 5, numbered as example_pick
    cf = plt.figure(figsize=(13, 7), layout="constrained")
    for i, (sub, (_, R, o)) in enumerate(zip(cf.subfigures(2, 5).ravel(), cands)):
        draw_example(sub.subplots(3, 1, gridspec_kw=ratios), R, o, f"#{i}: F{R.id} EO{R.eo}", fs=8)
    cf.suptitle(f"{title}: candidate examples (example_pick index)")
    sns.despine(cf)
    save(cf, f"A example candidates {title}")
    _, R, o = cands[example_pick[col]]
    caption.append(f"{title} example (#{example_pick[col]}) "
                   + draw_example(axes[:, col], R, o, f"{title} (F{R.id} EO{R.eo})"))
sns.despine(fig)
save(fig, "A example turns")
summary_fig("turn_rate", "A turn rate", lo=0)
summary_fig("pct_eye_in_turn", "A eye saccades in turns", lo=0)
report("\n=== Fig 4A caption (draft) ===")
report(f"Turn detection. Turns are arcs in the overhead path of the head: same-direction curvature while moving "
       f"> 50 mm/s, lasting >= 0.5 s and changing heading >= 30 deg (find_arcs, path smoothed at 80 ms and 240 ms to "
       f"catch tight and wide arcs). Examples from the youngest ({titles[0]}) and oldest ({titles[-1]}) groups, "
       f"{n_examples} s each. Top: overhead path (dot = start), detected turns thick. Middle: path speed, dashed = "
       f"50 mm/s. Bottom: heading change accumulated while moving > 50 mm/s (+ = left). Gray = detected turns.")
for c in caption:
    report(f"    {c}")
for gi, (group, title) in enumerate(zip(groups, titles)):
    T = pd.concat([SESS[id(R)]["T"] for R in group])
    d = A[A.gi == gi].turn_rate
    report(f"    {title}: {len(T)} turns, {d.mean():.1f} ± {d.sem():.1f} turns per min (mean ± SEM, {d.count()} "
           f"animals), median duration {T.dur_ms.median():.0f} ms")


# %% B, C (Wallace Fig 4A / 4C, ported from eye_head_v2): eye and head position / velocity around eye saccades in turns
# Eye-head dynamics, replicating Wallace, Voit, Martin Machado et al., Kerr lab, Current Biology 35:761-775 (Feb 2025),
# Fig 4, across development. PSCR = post-saccadic counter-rotation: the negative eye-velocity lobe after the saccade.
# One panel per group; eye amplitude classes (amp_classes: HORIZONTAL eye displacement, onset -> peak) side by side,
# each in its own -200..600 ms window, with scale bars instead of axes. Every trace is horizontal, zeroed at eye onset,
# and flipped so the head turns positive (head frame: eye + = head +). Head = yaw, eye = horizontal eye; velocities
# get the same savgol(11, 3).
# METHODS: all eye saccades whose onset is inside a turn (paired with a head saccade or not) with a NaN-free window,
# that moved with the head (with_head; against-head saccades would cancel in the mean). Each session's mean trace
# first (>= min_ev saccades for that eye / class), then mean +- SEM across sessions.
seg_ms = t_ms[-1] - t_ms[0] + 200   # each amplitude class shifted by one window + 200 ms gap

for panel, kind in (("B", "pos"), ("C", "vel")):
    fig, axes = plt.subplots(1, len(groups), figsize=(2 * len(groups), 2), squeeze=False)
    panels = []
    for ax, group, title in zip(axes[0], groups, titles):
        ax_h = ax.twinx()   # eye on the left axis, head on the right
        ns = []
        for ci, (lo, hi) in enumerate(amp_classes):
            m = {"LE": [], "RE": [], "head": []}   # session-mean traces
            for R in group:
                e, w = SESS[id(R)]["E"], SESS[id(R)]["W"]
                sel = (e.in_turn & e.clean & e.with_head & (e.amp_h >= lo) & (e.amp_h < hi)).to_numpy()
                for eye in ("LE", "RE"):
                    k = sel & (e.eye == eye).to_numpy()
                    if k.sum() >= min_ev:
                        m[eye].append(w[f"eye_{kind}"][k].mean(0))
                if sel.sum() >= min_ev:
                    m["head"].append(w[f"head_{kind}"][sel].mean(0))
            t = t_ms + ci * seg_ms
            plot_mean_se(ax, t, np.array(m["LE"]), LE_COLOR, "_LE", min_n=2)
            plot_mean_se(ax, t, np.array(m["RE"]), RE_COLOR, "_RE", min_n=2)
            plot_mean_se(ax_h, t, np.array(m["head"]), HEAD_COLOR, "_head", min_n=2)
            ax.axvline(ci * seg_ms, color="0.8", lw=0.5)
            ax.plot([t[0], t[-1]], [0, 0], color="0.8", lw=0.5)
            ns.append((ci * seg_ms, f"{lo}-{hi}°" if np.isfinite(hi) else f"≥{lo}°"))
            if kind == "pos":
                report(f"{panel} {title} {ns[-1][1]}: n sessions LE / RE / head = "
                       f"{len(m['LE'])} / {len(m['RE'])} / {len(m['head'])}")
        panels.append((ax, ax_h, ns, title))

    # shared y limits across groups, head axis scaled by hb / eb: zeros aligned and one bar serves both
    eb, hb, u = bars[kind]
    ylim = [min(min(p[0].get_ylim()[0], p[1].get_ylim()[0] * eb / hb) for p in panels),
            max(max(p[0].get_ylim()[1], p[1].get_ylim()[1] * eb / hb) for p in panels)]
    x0 = t_ms[0] - 120   # scale bars left of the first window
    for ax, ax_h, ns, title in panels:
        ax.set_ylim(ylim)
        ax_h.set_ylim([v * hb / eb for v in ylim])
        ax.plot([x0, x0, x0 + bar_ms], [ylim[0] + eb, ylim[0], ylim[0]], color="k", lw=1.5, clip_on=False)
        # labels stand on the bar's base (va="bottom") so they cannot run into the time label below it;
        # offsets in points, so the two labels stay apart at any figure width
        ax.annotate(f"eye {eb} {u}", (x0, ylim[0]), xytext=(-2, 0), textcoords="offset points",
                    fontsize=5, ha="right", va="bottom", rotation=90, annotation_clip=False)
        ax.annotate(f"head {hb} {u}", (x0, ylim[0]), xytext=(-9, 0), textcoords="offset points",
                    fontsize=5, color=HEAD_COLOR, ha="right", va="bottom", rotation=90, annotation_clip=False)
        ax.text(x0 + bar_ms / 2, ylim[0], f"{bar_ms} ms", fontsize=5, ha="center", va="top")
        for x, txt in ns:
            ax.text(x, ylim[1], txt, fontsize=6, ha="center", va="bottom")
        ax.axis("off")
        ax_h.axis("off")
        ax.set_title(title, pad=12, fontsize=7)
    axes[0, -1].legend(handles=[plt.Line2D([], [], color=col, label=lab) for col, lab in
                                ((LE_COLOR, "LE"), (RE_COLOR, "RE"), (HEAD_COLOR, "head"))],
                       fontsize=6, loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    fig.tight_layout()
    save(fig, f"{panel} eye head {'position' if kind == 'pos' else 'velocity'} in turns")


# %% D (Wallace Fig 4D, ported from eye_head_v2): peak head velocity vs peak counter-rotation eye velocity, and vs
# peak saccadic eye velocity, per group
# One point per eye saccade in a turn that moved WITH the head (LE and RE pooled), horizontal only, in the same flipped
# frame as B / C (head turns positive):
#   x = peak (positive) head velocity in the pscr_win frames after the eye saccade ends
#   y = peak negative eye velocity in the pscr_win frames after the eye saccade ends (the counter-rotation), or
#       peak positive eye velocity from eye onset to the eye saccade end (the saccade lobe)
# x is the same for both, so for the saccade lobe it is the head velocity still to come. Eye data are 6 Hz filtered
# upstream, so every saccade rings into a negative after-lobe: a counter-rotation scaling that just follows the
# saccade lobe may be filter ringing.
# METHODS: black = per-session mean y in 100 deg/s bins of x (head_vel_bins; bins with >= min_ev saccades), then
# mean +- SEM across sessions (bins with >= min_bin_sess sessions). Population stats over pooled saccades (panel: n,
# Spearman rho, OLS slope; stats file also Pearson r) are effect sizes only (tests use per-animal slopes). Saccade-lobe y limits = 0.5-99.5th percentile of all groups' saccades.
centers = (head_vel_bins[:-1] + head_vel_bins[1:]) / 2
for name, yc, ylab in (("counter-rotation", "eye_cr_vel", "peak negative eye velocity (deg/s)"),
                       ("saccade lobe", "eye_sacc_vel", "peak saccadic eye velocity (deg/s)")):
    report(f"\n=== D: peak head velocity vs {ylab} (eye saccades in turns, with head) ===")
    fig, axes = plt.subplots(1, len(groups), figsize=(2.6 * len(groups), 2.4), squeeze=False, sharex=True, sharey=True)
    all_y = []
    for ax, group, title in zip(axes[0], groups, titles):
        xs, ys, bm = [], [], []
        for R in group:
            e = SESS[id(R)]["E"]
            p = e[e.in_turn & e.clean & e.with_head].dropna(subset=["head_peak_vel", yc])
            x, y = p.head_peak_vel.to_numpy(), p[yc].to_numpy()
            xs.append(x)
            ys.append(y)
            bm.append([y[(x >= lo) & (x < hi)].mean() if ((x >= lo) & (x < hi)).sum() >= min_ev else np.nan
                       for lo, hi in zip(head_vel_bins[:-1], head_vel_bins[1:])])
        x, y, bm = np.concatenate(xs), np.concatenate(ys), np.array(bm)
        all_y.append(y)
        n = np.isfinite(bm).sum(0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # bins with no sessions stay NaN
            mb, se = np.nanmean(bm, 0), np.nanstd(bm, 0) / np.sqrt(n)
        mb[n < min_bin_sess] = np.nan   # bins backed by too few sessions are not drawn
        ax.scatter(x, y, s=1, alpha=0.2, facecolor="white", edgecolor="k")
        ax.errorbar(centers, mb, yerr=se, fmt="o-", ms=3, lw=1, capsize=2, color="k")
        r = np.corrcoef(x, y)[0, 1]
        rho, p_rho = spearmanr(x, y)
        b = np.polyfit(x, y, 1)[0]
        ax.text(0.97, 0.97, f"n={len(x)}\nρ={rho:.2f}\nslope={b:.2f}", transform=ax.transAxes, ha="right", va="top",
                fontsize=6)
        report(f"{title:10s} n={len(x):5d}  Spearman rho={rho:+.3f} (p={p_rho:.2g})  Pearson r={r:+.3f}  "
               f"slope={b:+.3f}  binned means: "
               + "  ".join(f"{cc:.0f}:{mm:.0f} (n={k})" for cc, mm, k in zip(centers, mb, n)))
        ax.set_title(title, fontsize=7)
        ax.set_xlabel("peak head velocity (deg/s)")
        ax.axhline(0, color="0.8", lw=0.5)
        ax.set_xlim([0, 600])
    axes[0, 0].set_ylabel(ylab)
    if yc == "eye_cr_vel":
        tick_ylim(axes[0, 0], -300, 0)
    else:
        y_lo, y_hi = np.percentile(np.concatenate(all_y), [0.5, 99.5])
        tick_ylim(axes[0, 0], min(y_lo, 0), y_hi)
    sns.despine(fig)
    fig.tight_layout()
    save(fig, f"D {name} vs head velocity")

for col in ("cr_peak_vel", "pscr_gain", "cr_vel_slope", "sacc_vel_slope"):
    summary_fig(col, f"D {col}")


# %% E: PSCR amplitude vs forward saccade amplitude, per group (dashed = head-still saccades, same bins)
fig, ax = plt.subplots(figsize=(2.8, 2.2))
binned_fig(ax, "aamp", amp_bins, "forward saccade amplitude (deg)", "PSCR amplitude (deg)", ref="aring")
tick_ylim(ax, 0)
ax.legend(fontsize=6, frameon=False)
sns.despine(fig)
fig.tight_layout()
save(fig, "E PSCR vs saccade amplitude")
summary_fig("pscr_ratio", "E PSCR ratio", lo=0, chance="ring_ratio")


# %% F: gaze slip during PSCR vs head yaw velocity (dotted = no stabilization, slip = head velocity)
fig, ax = plt.subplots(figsize=(2.8, 2.2))
binned_fig(ax, "hslip", head_v_bins, "head yaw velocity (deg/s)", "gaze slip during PSCR (deg/s)")
ax.plot(head_v_bins, head_v_bins, ls=":", color="0.6", lw=1, zorder=0)
tick_ylim(ax, 0)
ax.legend(fontsize=6, frameon=False)
sns.despine(fig)
fig.tight_layout()
save(fig, "F slip vs head velocity")
summary_fig("slip", "F slip", lo=0)
summary_fig("slip_frac", "F slip fraction", lo=0, hi=1)


# %% per-animal metrics across EO groups, all in one row (same values and tests as the stats file; one line per
# animal, black = mean ± SEM over animals; dashed on PSCR / saccade amplitude = head-still saccades)
summary_cols = [c for cols in families.values() for c in cols]
fig, axes = plt.subplots(1, len(summary_cols), figsize=(2 * len(summary_cols), 2.6))
for ax, col in zip(axes, summary_cols):
    animal_lines(ax, col)
    if col == "pscr_ratio":
        d = A.groupby("gi")["ring_ratio"].mean()
        ax.plot(d.index, d, ls="--", color="0.6", lw=1, zorder=0)
    tick_ylim(ax, 0 if A[col].min() >= 0 else None, 0 if A[col].max() <= 0 else None)
    ax.yaxis.label.set_fontsize(6)
axes[-1].legend(fontsize=5, loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
sns.despine(fig)
fig.tight_layout()
save(fig, "summary per-animal metrics")


# %% stats file
if SAVE_FIGS and SAVELOC is not None:
    (SAVELOC / f"fig4 stats{fig_tag}.txt").write_text("\n".join(stats_lines) + "\n")
