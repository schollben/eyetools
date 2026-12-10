# %% main script to run data loading, cleaning, and saccade extraction for a session
#
# eye + head "main sequence" analysis
# Analyzes the relationship between eye and head movements (positive amplitude/velocity), including saccades and turns.
#
# NOTE (data quality): 407 EO11 and 757 EO15 have many head-pose flips (978 and 2360 single-frame yaw
# steps > 10 deg; all other sessions <= 805). They are INCLUDED for now; review before final figures.
# (402 EO4 is excluded from head analyses: EXCLUDE_HEAD.)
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
from scipy.spatial.transform import Rotation
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import seaborn as sns
from utils.find_arcs import find_arcs
from analyses.helper_functions import (NORMAL_IDS, DELAYED_IDS, delayed_groups, FS, EO_BINS, EYE_COLOR, AGE_COLORS, HEAD_COLOR,
                                       LE_COLOR, RE_COLOR, eo_groups, unwrap_deg, set_style, save_fig, head_eye_windows,
                                       running_mask, eye_signal, session_rate,
                                       pooled_intervals, plot_mean_se, plot_vs_eo, FERRET_COLORS)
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
exclude_gaze_mismatch = False        # True: drop sessions from gaze analyses when gaze != yaw + eye (match_r)
gaze_match_min = 0.5                 # min per-eye r of gaze vs head + eye displacement (both eyes must pass)

if exclude_sessions:
    Results = [R for R in Results if (R.id, R.eo) not in EXCLUDE]
Results = [R for R in Results if (R.id, R.eo) not in EXCLUDE_HEAD]

# OTHER SETTINGS
# Frame: flip_eye = "LE" is the HEAD frame — eye + = head yaw +, and world gaze = yaw + eye
# (checked against the pipeline's gaze). With "RE" the eye axis points the other way and a
# counter-rotation would read as positive.
flip_eye = "LE"
pair_window = 30         # frames (250 ms) an eye saccade may lead its head saccade
pre, post = 24, 72       # frames: -200 to +600 ms from eye-saccade onset
pscr_win = 24            # frames (200 ms) after the eye saccade ends: counter-rotation window
head_pre, head_post = 24, 144   # frames: -200 to +1200 ms from head onset (panel B)
amp_classes = [(5, 10), (10, 15), (15, np.inf)]   # Wallace Fig 4A/4C classes, horizontal deg
speed_threshold = 20     # mm/s, running_mask: stationary = not in a running bout
min_bout = 30            # frames
min_n = 3                # minimum saccades for a session's per-session PSCR measures
min_ev = 3               # minimum events for a session to contribute a trace (mean +- SEM across sessions)
states = ("all", "outside turns", "stationary")   # head saccades split by state at head onset (D)
gaze_state = "all"       # "all" or "stationary": gaze shifts by state at gaze onset (rate / ISI time too)
gaze_amp_bins = [0, 10, 20, 40, 360]   # deg, gaze shift amplitude (unwrapped)
head_still_deg = 2       # |head yaw, pitch and roll displacement| all below this = eye-only gaze shift
yaw_jump = 10            # deg/frame: a larger single-frame yaw step is a head-pose flip (event excluded)

if compare_delayed:
    groups, titles = delayed_groups(Results, normal_ids=NORMAL_IDS, delayed_ids=DELAYED_IDS)
    GROUP_COLORS = ["#222222", "#d62728"]
else:
    groups, titles = eo_groups(Results, pool_by_eo=True, eo_bins=EO_BINS, normal_ids=NORMAL_IDS)
    GROUP_COLORS = AGE_COLORS

ARCS = {id(R): find_arcs(R) for R in Results}   # turns (see event tables cell)
for group, title in zip(groups, titles):
    print(f"{title}: {len(group)} sessions, {len(set(R.id for R in group))} animals, "
          f"{sum(len(R.df_LE) + len(R.df_RE) for R in group)} eye / {sum(len(R.df_head) for R in group)} head saccades, "
          f"{sum(len(ARCS[id(R)]) for R in group)} turns")


# %% event tables: head saccades, turns, eye saccades with their head / turn context
# Head saccades are R.df_head as extracted by process_session. Two columns are recomputed:
# peak velocity (stored in rad/s) and amplitude, taken from UNWRAPPED yaw at the same
# onset/peak frames — raw yaw jumps by 360 deg at the +-180 seam.
# METHODS: turns = arcs in the 2D body path (utils/find_arcs.find_arcs, default fine + coarse scales,
# tuned on synthetic paths in test_findarcs.py): sustained same-direction path curvature while moving
# > 50 mm/s, >= 0.3 s long, turning the heading >= 30 deg. A frame is in a turn from arc onset to end.
# METHODS: stationary = body speed tracked and not in a running bout (running_mask: speed >
# speed_threshold for >= min_bout frames).
# Gaze shifts are R.df_LEgaze / R.df_REgaze as extracted by process_session. Amplitude is recomputed
# from UNWRAPPED gaze (horizontal gaze wraps at +-180). Displacements are horizontal, onset -> peak, in
# the head frame (gaze = yaw + eye). LE pipeline gaze has the opposite horizontal sign to yaw + eye
# (checked: r = -0.97 vs +0.97 for RE), so it is flipped here.
# METHODS: head-pose flips (single-frame unwrapped yaw step > yaw_jump deg, with roll flipping by ~180
# deg) are tracking artifacts. Head saccades and gaze shifts with a flip in [onset - 5, peak + 5] frames
# are dropped; eye-saccade and head-triggered windows containing a flip are not clean (helpers).
# METHODS (B, B.2, B.3): 3D head-saccade axis. Head rotation from yaw-pitch-roll (ZYX, as the pipeline);
# a head saccade's axis = rotation vector of onset -> peak in the head frame at onset (amp_3d = its angle).
# Eye-in-head direction = pipeline gaze vector rotated into the head frame (checked: matches eye position,
# r 0.998 horizontal, 0.992 vertical). Head and eye movements are the rotation about that axis, deg,
# + = with the head; pure yaw gives back head yaw and horizontal eye-in-head.


def gaze_vectors(R, eye):
    """Unit gaze vectors (n x 3, pipeline world frame) from pipeline azimuth / elevation."""
    h = np.deg2rad(np.asarray(getattr(R, f"{eye}_gaze_horizontal_deg"), float))
    v = np.deg2rad(np.asarray(getattr(R, f"{eye}_gaze_vertical_deg"), float))
    return np.c_[np.cos(v) * np.sin(h), (1 if eye == "LE" else -1) * np.cos(v) * np.cos(h), np.sin(v)]


def rot_about(e0, e, axis):
    """Signed rotation (deg) taking unit vector(s) e0 to e, about axis (+ = right-handed)."""
    c = np.cross(e0, e)
    n = np.linalg.norm(c, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.arctan2(n, np.sum(e0 * e, axis=-1)) * (c @ axis) / n
    return np.degrees(np.where(n == 0, 0, out))


HEAD, STATE, E, W, G, GAZE_R, ROT, EIH = {}, {}, {}, {}, {}, {}, {}, {}
for R in Results:
    df = R.df_head.copy()
    yaw, pitch, roll = unwrap_deg(R.yaw), np.asarray(R.pitch, float), unwrap_deg(R.roll)
    on, pk = df["onset"].to_numpy().astype(int), df["peak"].to_numpy().astype(int)
    df["yaw_disp"] = yaw[pk] - yaw[on]
    ypr = np.deg2rad(np.c_[R.yaw, R.pitch, R.roll].astype(float))
    head_ok = np.isfinite(ypr).all(1)
    head_rot = Rotation.from_euler("ZYX", np.where(head_ok[:, None], ypr, 0))   # pipeline's yaw-pitch-roll convention
    ROT[id(R)] = (head_rot, head_ok)
    EIH[id(R)] = {eye: np.where(head_ok[:, None], head_rot.inv().apply(gaze_vectors(R, eye)), np.nan)
                  for eye in ("LE", "RE")}
    rv = (head_rot[on].inv() * head_rot[pk]).as_rotvec() if len(df) else np.zeros((0, 3))
    rv[~(head_ok[on] & head_ok[pk])] = np.nan
    df["amp_3d"] = np.degrees(np.linalg.norm(rv, axis=1))
    df[["ax0", "ax1", "ax2"]] = rv / np.linalg.norm(rv, axis=1, keepdims=True)
    df["amplitude_deg"] = np.hypot(df["yaw_disp"], pitch[pk] - pitch[on])
    df["peak_velocity_deg_s"] = np.rad2deg(df["peak_velocity_deg_s"].astype(float))
    jump = np.abs(np.diff(yaw)) > yaw_jump   # head-pose flips
    HEAD[id(R)] = df.loc[[not jump[max(o - 5, 0):p + 5].any() for o, p in zip(on, pk)]].reset_index(drop=True)

    turn = np.zeros(len(R.yaw), bool)
    for s, e in zip(ARCS[id(R)]["onset"], ARCS[id(R)]["end"]):
        turn[s:e] = True
    STATE[id(R)] = {"all": np.ones(len(turn), bool), "outside turns": ~turn,
                    "stationary": np.isfinite(np.asarray(R.speed, float)) & ~running_mask(R, speed_threshold, min_bout),
                    "running": np.isfinite(np.asarray(R.speed, float)) & running_mask(R, speed_threshold, min_bout)}

    # one row per eye saccade (E) and its onset-aligned traces (W, same row order)
    e, W[id(R)] = head_eye_windows(R, HEAD[id(R)], flip_eye, pre, post, pair_window, pscr_win, yaw_jump)
    e["in_turn"] = turn[e["onset"].to_numpy()]
    e["with_head"] = np.sign(e["eye_disp"]) == e["head_sign"]   # eye moved the way the head turned (paired or not)
    E[id(R)] = e

    # one row per gaze shift (G), LE and RE pooled
    gaze_rows = []
    for eye, df in (("LE", R.df_LEgaze), ("RE", R.df_REgaze)):
        g_on, g_pk = df["onset"].to_numpy().astype(int), df["peak"].to_numpy().astype(int)
        gaze_h = unwrap_deg(getattr(R, f"{eye}_gaze_horizontal_deg")) * (-1 if eye == "LE" else 1)
        gaze_v = np.asarray(getattr(R, f"{eye}_gaze_vertical_deg"), float)
        eye_x = eye_signal(R, eye, "x", flip_eye)
        g = pd.DataFrame(dict(onset=g_on, peak=g_pk, eye=eye, gaze_disp=gaze_h[g_pk] - gaze_h[g_on],
                              head_disp=yaw[g_pk] - yaw[g_on], eye_disp=eye_x[g_pk] - eye_x[g_on],
                              peak_velocity_deg_s=df["peak_velocity_deg_s"].to_numpy(float)))
        g["amplitude_deg"] = np.hypot(g.gaze_disp, gaze_v[g_pk] - gaze_v[g_on])
        gaze_rows.append(g)
    g = pd.concat(gaze_rows, ignore_index=True)
    g = g.loc[[not jump[max(o - 5, 0):p + 5].any() for o, p in zip(g.onset, g.peak)]].reset_index(drop=True)
    g["in_turn"] = turn[g.onset.to_numpy()]
    g["stationary"] = STATE[id(R)]["stationary"][g.onset.to_numpy()]
    on, pk = g.onset.to_numpy(), g.peak.to_numpy()
    head_3ax = np.abs(np.stack([yaw[pk] - yaw[on], pitch[pk] - pitch[on], roll[pk] - roll[on]]))
    g["kind"] = pd.Series(np.select([(head_3ax < head_still_deg).all(0), (g.head_disp / g.gaze_disp).between(0, 1)],
                                    ["eye only", "eye + head"], "eye vs head")).where(np.isfinite(head_3ax).all(0))
    G[id(R)] = g
    GAZE_R[id(R)] = {eye: d.gaze_disp.corr(d.head_disp + d.eye_disp) for eye, d in g.groupby("eye")}

# METHODS: match_r = per-eye Pearson r, across a session's gaze shifts, of pipeline gaze displacement vs
# head yaw + eye displacement (onset -> peak). Gaze should equal yaw + eye, so a low r means the pipeline
# gaze disagrees with the head / eye data. exclude_gaze_mismatch drops a session from the gaze analyses
# (gaze distributions, C, gaze measures) when either eye's r < gaze_match_min.
GAZE_OK = {k: not exclude_gaze_mismatch or min(r.values(), default=np.nan) >= gaze_match_min for k, r in GAZE_R.items()}
gaze_groups = [[R for R in group if GAZE_OK[id(R)]] for group in groups]

for group, title in zip(groups, titles):
    print(f"{title}: yaw jump > {yaw_jump} deg/frame removed "
          f"{sum(len(R.df_head) - len(HEAD[id(R)]) for R in group)} head saccades, "
          f"{sum(len(R.df_LEgaze) + len(R.df_REgaze) - len(G[id(R)]) for R in group)} gaze shifts; "
          f"gaze analyses drop {sum(not GAZE_OK[id(R)] for R in group)} sessions "
          + str([(R.id, R.eo) for R in group if not GAZE_OK[id(R)]]))


# %% B. head-onset-triggered average: head and eye-in-head (head frame)
# Head and eye rotation about each head saccade's own 3D axis, so every head saccade turns positive. An eye
# trace moving negative while the head keeps turning is the eye counter-rotating ("saccade and fixate").
# METHODS: head saccades with amp_3d >= b_min_amp deg. Traces = rotation since head onset about the head saccade's axis (event tables
# cell); NaN windows as head_triggered_windows (off the recording or a head-pose flip). Each session's mean
# trace first (sessions with >= min_ev NaN-free windows; eye = LE and RE windows pooled), then mean +- SEM
# across sessions.


def axis_windows(R, H, pre, post):
    """head_triggered_windows in 3D: head_pos, LE_pos, RE_pos (n_head x pre+post), deg about each head axis."""
    yaw, (rot, ok) = unwrap_deg(R.yaw), ROT[id(R)]
    ax3 = H[["ax0", "ax1", "ax2"]].to_numpy(float)
    out = {k: np.full((len(H), pre + post), np.nan) for k in ("head_pos", "LE_pos", "RE_pos")}
    for i, o in enumerate(H["onset"].to_numpy().astype(int)):
        a, b = o - pre, o + post
        if a < 0 or b > len(yaw) or np.any(np.abs(np.diff(yaw[a:b])) > yaw_jump) or not np.isfinite(ax3[i]).all():
            continue
        out["head_pos"][i] = np.where(ok[a:b], np.degrees((rot[o].inv() * rot[a:b]).as_rotvec() @ ax3[i]), np.nan)
        for eye in ("LE", "RE"):
            out[f"{eye}_pos"][i] = rot_about(EIH[id(R)][eye][o], EIH[id(R)][eye][a:b], ax3[i])
    return out


b_min_amp = 10           # deg, minimum 3D head saccade amplitude (B)
t_h = np.arange(-head_pre, head_post) / FS * 1000
fig, axes = plt.subplots(1, len(groups), figsize=(2.5 * len(groups), 2), squeeze=False)
twins = []

for ax, group, title in zip(axes[0], groups, titles):
    if not group:
        continue
    head, eye = [], []
    for R in group:
        T = axis_windows(R, HEAD[id(R)], head_pre, head_post)
        hk = (HEAD[id(R)].amp_3d >= b_min_amp).to_numpy() & np.all(np.isfinite(T["head_pos"]), axis=1)
        if hk.sum() >= min_ev:
            head.append(T["head_pos"][hk].mean(0))
        ev = np.vstack([T[k][hk & np.all(np.isfinite(T[k]), axis=1)] for k in ("LE_pos", "RE_pos")])
        if len(ev) >= min_ev:
            eye.append(ev.mean(0))
    # eye on the left axis, head on the right, as in
    # saccade_andHead_triggered_average
    ax_h = ax.twinx()
    twins.append((ax, ax_h))
    plot_mean_se(ax, t_h, np.array(eye), EYE_COLOR, "eye, sessions", min_n=2)
    plot_mean_se(ax_h, t_h, np.array(head), HEAD_COLOR, "head, sessions", min_n=2)

    ax.axhline(0, color="0.8", lw=0.25)
    ax.axvline(0, color="0.8", lw=0.25)

    ax.set_title(title)
    ax.set_xlabel("time from head onset (ms)")
    ax.set_ylabel("eye rotation (deg)", color=EYE_COLOR)
    ax.tick_params(axis="y", colors=EYE_COLOR)
    ax_h.set_ylabel("head rotation (deg)", color=HEAD_COLOR)
    ax_h.tick_params(axis="y", colors=HEAD_COLOR)
    ax.spines["top"].set_visible(False)
    ax_h.spines["top"].set_visible(False)

# shared limits across groups: eye axes together, head axes together
for i in (0, 1):
    lims = [a[i].get_ylim() for a in twins]
    for a in twins:
        a[i].set_ylim(min(l[0] for l in lims), max(l[1] for l in lims))
lines = twins[0][0].get_legend_handles_labels()
lines_h = twins[0][1].get_legend_handles_labels()
twins[0][0].legend(lines[0] + lines_h[0], lines[1] + lines_h[1], fontsize=6, frameon=False, loc="upper left")
fig.tight_layout()

if SAVE_FIGS:
    fig.tight_layout()
    save_fig(fig, "eye_head_B_head_triggered" + fig_tag)


# %% B.2 head-onset-triggered averages by head saccade amplitude
# One line per head-amplitude bin (like movement_stats "mean kinematic traces"). Does the eye
# contribute more as head movements get larger? State and eye direction are chosen below.
# METHODS: head saccades in b2_state at head onset, binned by 3D amplitude (amp_3d); traces as B. b2_dir
# splits them by the direction of their first paired eye saccade after head onset (earliest eye onset, either
# eye, within [head onset, head peak]; with head = eye-in-head rotation onset -> peak about the head saccade's
# axis > 0); "all" keeps every
# head saccade, with or without an eye saccade. Session mean per bin (>= min_ev windows), then
# mean +- SEM across sessions.
# METHODS: eye_peak_slope = per-session OLS of peak eye rotation (max of the LE / RE mean eye trace, head onset
# -> +b2_peak_ms) on head amp_3d, same head saccades as the figure (>= b2_min_fit); eye_peak_40 = the fit at 40 deg.
# Slope != 0: LMM slope ~ 1, random intercept per ferret (ML), Wald z-test of the intercept.

b2_peak_ms = 800         # ms after head onset searched for the peak eye rotation
b2_min_fit = 10          # head saccades for a session's eye_peak_slope
EYE_PEAK = {}            # id(R) -> eye_peak_slope, eye_peak_40
b2_state = "all"         # "all" or "stationary" (state at head onset)
b2_dir = "with head"     # "with head", "against head" or "all"
head_amp_bins = [0, 40, 60, 80, 360]   # deg, head saccade amplitude (unwrapped)
amp_colors = plt.cm.viridis(np.linspace(0.1, 0.85, len(head_amp_bins) - 1))
head_dirs = {"with head": 1.0, "against head": 0.0}   # same_direction of the first eye saccade after head onset

traces = {}   # (group index, amp bin index) -> dict of head / eye session-mean traces
for gi, group in enumerate(groups):
    for R in group:
        H, e = HEAD[id(R)], E[id(R)]
        T = axis_windows(R, H, head_pre, head_post)
        amp = H["amp_3d"].to_numpy(float)
        keep = np.all(np.isfinite(T["head_pos"]), axis=1) & STATE[id(R)][b2_state][H["onset"].to_numpy().astype(int)]
        if b2_dir != "all":
            p = e[e.paired & (e.lag_ms >= 0)].copy()
            ax3 = H[["ax0", "ax1", "ax2"]].to_numpy(float)[p.head_idx.to_numpy(int)]
            eih = np.stack([EIH[id(R)][eye][[o, k]] for eye, o, k in zip(p.eye, p.onset, p.peak)]) if len(p) else np.zeros((0, 2, 3))
            rot_e = np.array([rot_about(v[0], v[1], a) for v, a in zip(eih, ax3)])
            p["same_direction"] = np.where(np.isfinite(rot_e) & (rot_e != 0), (rot_e > 0).astype(float), np.nan)
            first = p.sort_values("onset").groupby("head_idx")["same_direction"].first()
            hdir = np.full(len(H), np.nan)
            hdir[first.index.to_numpy(int)] = first.to_numpy(float)
            keep &= hdir == head_dirs[b2_dir]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # one eye NaN / all-NaN rows
            eye_pk = np.nanmax(np.nanmean([T["LE_pos"], T["RE_pos"]], 0)[:, head_pre:head_pre + round(b2_peak_ms * FS / 1000)], 1)
        fit = keep & np.isfinite(eye_pk) & np.isfinite(amp)
        b, a = np.polyfit(amp[fit], eye_pk[fit], 1) if fit.sum() >= b2_min_fit else (np.nan, np.nan)
        EYE_PEAK[id(R)] = dict(eye_peak_slope=b, eye_peak_40=a + 40 * b)
        for bi, (lo, hi) in enumerate(zip(head_amp_bins[:-1], head_amp_bins[1:])):
            d = traces.setdefault((gi, bi), {"head": [], "eye": []})
            sel = keep & (amp >= lo) & (amp < hi)
            if sel.sum() >= min_ev:
                d["head"].append(T["head_pos"][sel].mean(0))
            ev = np.vstack([T[k][sel & np.all(np.isfinite(T[k]), axis=1)] for k in ("LE_pos", "RE_pos")])
            if len(ev) >= min_ev:
                d["eye"].append(ev.mean(0))

fig, axes = plt.subplots(2, len(groups), figsize=(2.5 * len(groups), 3.6), squeeze=False,
                         sharex=True, sharey="row")
for ri, sig in enumerate(("head", "eye")):
    for gi, title in enumerate(titles):
        ax = axes[ri, gi]
        for bi, (lo, hi) in enumerate(zip(head_amp_bins[:-1], head_amp_bins[1:])):
            plot_mean_se(ax, t_h, np.array(traces.get((gi, bi), {}).get(sig, [])), amp_colors[bi],
                         f"{lo}-{hi}" if np.isfinite(hi) and hi < 360 else f"≥{lo}", min_n=2)
        ax.axhline(0, color="0.8", lw=0.5)
        ax.axvline(0, color="0.8", lw=0.5)
        ax.set_title(title)
        ax.set_ylabel(f"{sig} rotation (deg)")
axes[0, 0].legend(fontsize=6, title="head amp, 3D (deg)", title_fontsize=6, frameon=False)
for ax in axes[-1]:
    ax.set_xlabel("time from head onset (ms)")
fig.suptitle(f"head saccades: {b2_state}, first eye saccade: {b2_dir}")
sns.despine(fig)
fig.tight_layout()

if SAVE_FIGS:
    save_fig(fig, f"eye_head_B2_by_head_amp_{b2_state}_{b2_dir.replace(' ', '_')}" + fig_tag)


# %% Wallace Fig 4A / 4C — eye and head position / velocity around eye saccades in turns
# Eye-head dynamics, replicating Wallace, Voit, Martin Machado et al., Kerr lab, Current Biology
# 35:761-775 (Feb 2025), Fig 4, across development. Their term for the return phase is PSCR —
# post-saccadic counter-rotation: the negative eye-velocity lobe after the saccade.
# One panel per group; eye amplitude classes (amp_classes: HORIZONTAL eye displacement, onset -> peak)
# side by side, each in its own -200..600 ms window, with scale bars instead of axes. Every trace is horizontal, zeroed at eye onset, and flipped so the head turns positive
# (head frame: eye + = head +). Head = yaw, eye = horizontal eye; velocities get the same savgol(11, 3).
# METHODS: all eye saccades whose onset is inside a turn (paired with a head saccade or not) with a
# NaN-free window, that moved with the head (with_head; against-head saccades would cancel in the
# mean). Each session's mean trace first (>= min_ev saccades for that eye / class), then mean +- SEM
# across sessions.

t_ms = np.arange(-pre, post) / FS * 1000

seg_ms = t_ms[-1] - t_ms[0] + 200   # each amplitude class shifted by one window + 200 ms gap
bars = {"pos": (20, 40, "deg"), "vel": (100, 100, "deg/s")}   # scale bar sizes: eye, head, unit (vel 1:1, gain readable)
bar_ms = 250

for kind, unit in (("pos", "rotation (deg)"), ("vel", "velocity (deg/s)")):
    
    fig, axes = plt.subplots(1, len(groups), figsize=(2 * len(groups), 2), squeeze=False)
    panels = []
    
    for ax, group, title, c in zip(axes[0], groups, titles, GROUP_COLORS):
        ax_h = ax.twinx()   # eye on the left axis, head on the right
        ns = []
        for ci, (lo, hi) in enumerate(amp_classes):
            m = {"LE": [], "RE": [], "head": []}   # session-mean traces
            for R in group:
                e, w = E[id(R)], W[id(R)]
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
                print(f"4A {title} {ns[-1][1]}: n sessions LE / RE / head = "
                      f"{len(m['LE'])} / {len(m['RE'])} / {len(m['head'])}")

        panels.append((ax, ax_h, ns, title, c))

    # shared y limits across groups, head axis scaled by hb / eb: zeros aligned and one bar serves both
    eb, hb, u = bars[kind]
    ylim = [min(min(p[0].get_ylim()[0], p[1].get_ylim()[0] * eb / hb) for p in panels),
            max(max(p[0].get_ylim()[1], p[1].get_ylim()[1] * eb / hb) for p in panels)]
    x0 = t_ms[0] - 120   # scale bars left of the first window
    
    for ax, ax_h, ns, title, c in panels:
        ax.set_ylim(ylim)
        ax_h.set_ylim([v * hb / eb for v in ylim])
        ax.plot([x0, x0, x0 + bar_ms], [ylim[0] + eb, ylim[0], ylim[0]], color="k", lw=1.5, clip_on=False)
        # labels stand on the bar's base (va="bottom") so they cannot run into the time label below it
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
        ax.set_title(title, pad=12)
    axes[0, -1].legend(handles=[plt.Line2D([], [], color=col, label=lab) for col, lab in
                                ((LE_COLOR, "LE"), (RE_COLOR, "RE"), (HEAD_COLOR, "head"))],
                       fontsize=6, loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False)
    fig.suptitle("eye saccades in turns, with head")
    fig.tight_layout()

    if SAVE_FIGS:
        save_fig(fig, f"eye_head_4{'A' if kind == 'pos' else 'C'}_{kind}_in_turns_with_head" + fig_tag)


# %% Wallace Fig 4D — peak head velocity vs peak counter-rotation eye velocity, per group
# One point per eye saccade in a turn that moved WITH the head (LE and RE pooled), horizontal only,
# in the same flipped frame as 4A/4C (head turns positive):
#   x = peak (positive) head velocity in the pscr_win frames after the eye saccade ends
#   y = peak negative eye velocity in the pscr_win frames after the eye saccade ends
#       (the counter-rotation, not the saccade itself)
# METHODS: black = per-session mean y in 100 deg/s bins of x (head_vel_bins; bins with >= min_n
# saccades), then mean +- SEM across sessions. r over pooled saccades is an effect size only.

fig, axes = plt.subplots(1, len(groups), figsize=(2.6 * len(groups), 2.4), squeeze=False,
                         sharex=True, sharey=True)

head_vel_bins = np.arange(0, 650, 100)
min_bin_sess = 3   # minimum sessions for a binned mean to be drawn
centers = (head_vel_bins[:-1] + head_vel_bins[1:]) / 2

for ax, group, title, c in zip(axes[0], groups, titles, GROUP_COLORS):
    xs, ys, bm = [], [], []
    for R in group:
        e = E[id(R)]
        p = e[e.in_turn & e.clean & e.with_head].dropna(subset=["head_peak_vel", "eye_cr_vel"])
        x, y = p.head_peak_vel.to_numpy(), p.eye_cr_vel.to_numpy()
        xs.append(x)
        ys.append(y)
        bm.append([y[(x >= lo) & (x < hi)].mean() if ((x >= lo) & (x < hi)).sum() >= min_n else np.nan
                   for lo, hi in zip(head_vel_bins[:-1], head_vel_bins[1:])])
    x, y, bm = np.concatenate(xs), np.concatenate(ys), np.array(bm)
    n = np.isfinite(bm).sum(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # bins with no sessions stay NaN
        mb, se = np.nanmean(bm, 0), np.nanstd(bm, 0) / np.sqrt(n)
    mb[n < min_bin_sess] = np.nan   # bins backed by too few sessions are not drawn
    ax.scatter(x, y, s=1, alpha=0.2, facecolor="white", edgecolor="k")
    ax.errorbar(centers, mb, yerr=se, fmt="o-", ms=3, lw=1, capsize=2, color="k")

    r = np.corrcoef(x, y)[0, 1]
    print(f"{title:15s} n={len(x):5d}  r={r:+.3f}  "
          + "  ".join(f"{cc:.0f}:{mm:.0f} (n={k})" for cc, mm, k in zip(centers, mb, n)))

    ax.set_title(f"{title}  n={len(x)}  r={r:+.2f}  (in turns)")
    ax.set_xlabel("peak head velocity (deg/s)")
    ax.axhline(0, color="0.8", lw=0.5)
    ax.set_ylabel("peak negative eye velocity (deg/s)")
    ax.set_xlim([0, 600])
    ax.set_ylim([-300, 0])

sns.despine(fig)
fig.tight_layout()

if SAVE_FIGS:
    save_fig(fig, "eye_head_4D_counter_rotation_in_turns" + fig_tag)


# %% Wallace Fig 4D, saccade lobe — peak head velocity vs peak saccadic eye velocity, per group
# As 4D, with y = the positive eye-velocity lobe (the saccade) that comes before the counter-rotation.
# x is the same head value as 4D (peak head velocity in the pscr_win frames after the saccade ends), so for
# the saccade it is the head velocity still to come.
#   y = peak positive eye velocity from eye onset to eye saccade end
# Eye data are 6 Hz filtered upstream, so every saccade rings into a negative after-lobe: a 4D scaling
# that just follows this one may be filter ringing.
# METHODS: as 4D; y from the 4A/4C eye velocity window (savgol(11, 3), head turns positive), eye onset to the
# extracted saccade end (peak frame). y limits = 0.5-99.5th percentile of all groups' saccades.
# sacc_vel_slope / cr_vel_slope = per-session OLS slope of this lobe / the 4D lobe on x (>= min_fit
# saccades), tested vs EO in the per-session cell.

min_fit = 10      # minimum saccades for a session's eye-vs-head velocity slope
lobe_slope = {}   # id(R) -> per-session slopes: saccade lobe and counter-rotation lobe
for R in Results:
    e, w = E[id(R)], W[id(R)]
    end = np.clip((e.peak - e.onset).to_numpy(int) + pre, pre, pre + post - 1)
    e["eye_sacc_vel"] = [w["eye_vel"][i, pre:j + 1].max() for i, j in enumerate(end)]
    p = e[e.in_turn & e.clean & e.with_head]
    lobe_slope[id(R)] = {}
    for name, yc in (("sacc_vel_slope", "eye_sacc_vel"), ("cr_vel_slope", "eye_cr_vel")):
        d = p.dropna(subset=["head_peak_vel", yc])
        lobe_slope[id(R)][name] = np.polyfit(d.head_peak_vel, d[yc], 1)[0] if len(d) >= min_fit else np.nan

fig, axes = plt.subplots(1, len(groups), figsize=(2.6 * len(groups), 2.4), squeeze=False,
                         sharex=True, sharey=True)
all_y = []
for ax, group, title, c in zip(axes[0], groups, titles, GROUP_COLORS):
    xs, ys, bm = [], [], []
    for R in group:
        e = E[id(R)]
        p = e[e.in_turn & e.clean & e.with_head].dropna(subset=["head_peak_vel", "eye_sacc_vel"])
        x, y = p.head_peak_vel.to_numpy(), p.eye_sacc_vel.to_numpy()
        xs.append(x)
        ys.append(y)
        bm.append([y[(x >= lo) & (x < hi)].mean() if ((x >= lo) & (x < hi)).sum() >= min_n else np.nan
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
    slopes = pd.DataFrame([lobe_slope[id(R)] for R in group])
    print(f"{title:15s} n={len(x):5d}  r={r:+.3f}  session slope (median): saccade {slopes.sacc_vel_slope.median():+.3f}"
          f"  counter-rotation {slopes.cr_vel_slope.median():+.3f}")

    ax.set_title(f"{title}  n={len(x)}  r={r:+.2f}  (in turns)")
    ax.set_xlabel("peak head velocity (deg/s)")
    ax.axhline(0, color="0.8", lw=0.5)
    ax.set_ylabel("peak saccadic eye velocity (deg/s)")
    ax.set_xlim([0, 600])
y_lo, y_hi = np.percentile(np.concatenate(all_y), [0.5, 99.5])
axes[0, 0].set_ylim(min(y_lo, 0), y_hi)

sns.despine(fig)
fig.tight_layout()

if SAVE_FIGS:
    save_fig(fig, "eye_head_4D_saccade_lobe_in_turns" + fig_tag)





# %% gaze distributions: amplitude/speed, frequency/ISI (like in saccade rate/ISI)
# basic properites before looking at triggered average stats.
# Figures as in main_sequence_eye_kinematics_v2.py; tests are on session values in the per-session cell.
# METHODS: gaze shifts with onset in gaze_state, LE and RE pooled, sessions passing GAZE_OK (event tables
# cell; amplitude from unwrapped gaze, head frame). Distributions pool shifts within a group (descriptive).
# Main sequence: per-session OLS of log10 peak velocity on log10 amplitude (>= min_n shifts), one line
# per session. ISI = position peak of one shift -> onset of the next, NaN-free gaps (pooled_intervals);
# rate = session_rate, mean +- SD over sessions. Eye / head contribution: eye_head_contribution.py.
# METHODS: gaze shift kind (event tables cell): "eye only" = head yaw, pitch and roll each move < head_still_deg
# (onset -> peak); otherwise "eye + head" when head yaw / horizontal gaze displacement is in [0, 1] (eye and
# head move the same way), else "eye vs head" (eye and head move in opposite directions). Shifts with
# untracked head are unclassified.

gaze_in_state = {id(R): G[id(R)][STATE[id(R)][gaze_state][G[id(R)].onset.to_numpy()]] for R in Results}
group_gaze = [pd.concat([gaze_in_state[id(R)] for R in group]) for group in gaze_groups]

# amplitude & peak velocity distributions
fig, axes = plt.subplots(1, 2, figsize=(6, 2))
log_amp, log_vel = [], []
for g, title, c in zip(group_gaze, titles, GROUP_COLORS):
    g = g[(g.amplitude_deg > 0) & (g.peak_velocity_deg_s > 0)]
    log_amp.append(np.log10(g.amplitude_deg))
    log_vel.append(np.log10(g.peak_velocity_deg_s))
    sns.histplot(ax=axes[0], x=log_amp[-1], bins=80, element="step", fill=False,
                 stat="density", color=c, label=title)
    sns.histplot(ax=axes[1], x=log_vel[-1], bins=80, element="step", fill=False,
                 stat="density", color=c, label=title)
axes[0].set_xlabel("log10 gaze amplitude (deg)")
axes[1].set_xlabel("log10 gaze peak velocity (deg/s)")
axes[0].set_xlim(np.percentile(np.concatenate(log_amp), [0.5, 99.5]))
axes[1].set_xlim(np.percentile(np.concatenate(log_vel), [0.5, 99.5]))
axes[1].legend(fontsize=6, loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
fig.suptitle(f"gaze shifts: {gaze_state}")
sns.despine(fig)
fig.tight_layout()

if SAVE_FIGS:
    save_fig(fig, f"eye_head gaze distributions amplitude and velocity {gaze_state}" + fig_tag)

# what makes up the distribution: share of each kind and its amplitude, pooled shifts per group
kinds = ["eye only", "eye vs head", "eye + head"]
kind_rows = []
for g, title in zip(group_gaze, titles):
    for k in kinds:
        a = g.amplitude_deg[g.kind == k]
        kind_rows.append(dict(group=title, kind=k, n=len(a), pct=100 * len(a) / g.kind.notna().sum(),
                              amp_median=a.median(), amp_q25=a.quantile(0.25), amp_q75=a.quantile(0.75),
                              pkv_median=g.peak_velocity_deg_s[g.kind == k].median()))
print(f"gaze shift kinds ({gaze_state}), pooled over sessions:")
print(pd.DataFrame(kind_rows).round(1).to_string(index=False))

fig, axes = plt.subplots(1, len(groups), figsize=(2.5 * len(groups), 2), squeeze=False, sharex=True)
amp_edges = np.linspace(*np.percentile(np.concatenate(log_amp), [0.5, 99.5]), 40)
for ax, g, title in zip(axes[0], group_gaze, titles):
    g = g[g.amplitude_deg > 0]
    ax.hist(np.log10(g.amplitude_deg), amp_edges, histtype="step", color="k", label="all")
    for k in kinds:
        ax.hist(np.log10(g.amplitude_deg[g.kind == k]), amp_edges, histtype="step", label=k)
    ax.set_title(title)
    ax.set_xlabel("log10 gaze amplitude (deg)")
axes[0, 0].set_ylabel("gaze shifts")
axes[0, -1].legend(fontsize=6, frameon=False)
fig.suptitle(f"gaze shifts: {gaze_state}")
sns.despine(fig)
fig.tight_layout()

if SAVE_FIGS:
    save_fig(fig, f"eye_head gaze amplitude by kind {gaze_state}" + fig_tag)

# inter-shift interval (ISI) distribution and rate per group
# 50 ms - 5 s, log-spaced, edges on half frames so no bin splits a frame value (as main_sequence_v2)
isi_bins = (np.unique(np.round(np.logspace(np.log10(50), np.log10(5000), 20) * FS / 1000)) - 0.5) * 1000 / FS
rng_dots = np.random.default_rng(0)   # horizontal jitter of session points
fig, (ax, ax_r) = plt.subplots(1, 2, figsize=(6, 2))
for i, (group, title, c) in enumerate(zip(gaze_groups, titles, GROUP_COLORS)):
    sns.histplot(ax=ax, x=pooled_intervals(group, "gaze", gaze_state, speed_threshold, min_bout),
                 bins=isi_bins, element="step", fill=False, stat="probability", color=c, label=title)
    rate = np.array([session_rate(R, "gaze", gaze_state, speed_threshold, min_bout) for R in group])
    ax_r.scatter(i - 0.1 + rng_dots.uniform(-0.07, 0.07, len(rate)), rate, s=9, facecolor="w",
                 edgecolor=[FERRET_COLORS[R.id] for R in group], lw=0.8, zorder=2)
    ax_r.errorbar(i + 0.15, np.nanmean(rate), yerr=np.nanstd(rate), fmt="o", ms=5, capsize=3, color=c)
ax.set_xscale("log")
ax.set_xlabel("inter-gaze-shift interval (ms)")
ax.legend(fontsize=6, frameon=False)
ax_r.set_xticks(range(len(titles)), titles)
ax_r.set_xlim(-0.5, len(titles) - 0.5)
ax_r.set_ylabel("gaze shift rate (Hz)")
fig.suptitle(f"gaze shifts: {gaze_state}")
sns.despine(fig)
fig.tight_layout()

if SAVE_FIGS:
    save_fig(fig, f"eye_head gaze intervals and rate {gaze_state}" + fig_tag)

# main sequence fits (one line per session, coloured by ferret), log-log frame as main_sequence_v2
gaze_amp_ticks, gaze_vel_ticks = [1, 2, 5, 10, 20, 50, 100], [50, 100, 200, 500, 1000]
fig, axes = plt.subplots(1, len(groups), figsize=(2.5 * len(groups), 2.2), squeeze=False, sharex=True, sharey=True)
for ax, group, title in zip(axes[0], gaze_groups, titles):
    for R in group:
        g = gaze_in_state[id(R)]
        g = g[(g.amplitude_deg > 0) & (g.peak_velocity_deg_s > 0)]
        if len(g) < min_n:
            continue
        x, y = np.log10(g.amplitude_deg), np.log10(g.peak_velocity_deg_s)
        slope, intercept = np.polyfit(x, y, 1)
        xl = np.percentile(x, [1, 99.5])   # session's own amplitude range
        ax.plot(10 ** xl, 10 ** (slope * xl + intercept), lw=0.6, alpha=0.6, color=FERRET_COLORS[R.id])
    ax.set_title(title)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.minorticks_off()
    ax.set_xticks(gaze_amp_ticks, [str(t) for t in gaze_amp_ticks])
    ax.set_yticks(gaze_vel_ticks, [str(t) for t in gaze_vel_ticks])
    ax.set_xlim(10 ** np.percentile(np.concatenate(log_amp), 1), 10 ** np.percentile(np.concatenate(log_amp), 99.5))
    ax.set_ylim(30, 10 ** np.percentile(np.concatenate(log_vel), 99.5))
    ax.set_xlabel("gaze amplitude (deg)")
    ax.set_ylabel("gaze peak velocity (deg/s)")
axes[0, 0].legend(handles=[plt.Line2D([], [], color=FERRET_COLORS[i], label=f"F{i}")
                           for i in sorted({R.id for group in gaze_groups for R in group})], fontsize=6, frameon=False)
fig.suptitle(f"gaze shifts: {gaze_state}")
sns.despine(fig)
fig.tight_layout()

if SAVE_FIGS:
    save_fig(fig, f"eye_head gaze main sequence fits {gaze_state}" + fig_tag)

# %% C. gaze-shift-triggered averages by gaze amplitude: gaze, head and eye (head frame)
# Does the head carry more of larger gaze shifts? One line per gaze-amplitude bin, as in B.2.
# METHODS: gaze shifts with onset in gaze_state, LE and RE pooled, with a NaN-free window [onset - pre,
# onset + post); traces zeroed at gaze onset and sign-aligned so gaze moves positive (gaze = yaw + eye,
# head frame). Session mean per gaze_amp_bins bin (>= min_ev shifts), then mean +- SEM across sessions.

t_g = np.arange(-pre, post) / FS * 1000
gaze_amp_colors = plt.cm.viridis(np.linspace(0.1, 0.85, len(gaze_amp_bins) - 1))
gaze_traces = {}   # (group index, amp bin index) -> dict of gaze / head / eye session-mean traces
for gi, group in enumerate(gaze_groups):
    for R in group:
        g = G[id(R)]
        yaw = unwrap_deg(R.yaw)
        onset = g.onset.to_numpy()
        win = {k: np.full((len(g), pre + post), np.nan) for k in ("gaze", "head", "eye")}
        for eye in ("LE", "RE"):
            rows = np.flatnonzero((g.eye == eye).to_numpy() & (onset >= pre) & (onset + post <= len(yaw)))
            idx = onset[rows, None] + np.arange(-pre, post)
            gaze_h = unwrap_deg(getattr(R, f"{eye}_gaze_horizontal_deg")) * (-1 if eye == "LE" else 1)
            for k, x in (("gaze", gaze_h), ("head", yaw), ("eye", eye_signal(R, eye, "x", flip_eye))):
                win[k][rows] = x[idx] - x[onset[rows], None]
        sign = np.sign(g.gaze_disp.to_numpy())
        for k in win:
            win[k] *= sign[:, None]
        amp = g.amplitude_deg.to_numpy()
        in_state = STATE[id(R)][gaze_state][onset]
        clean = in_state & np.all([np.all(np.isfinite(w), axis=1) for w in win.values()], axis=0)

        for bi, (lo, hi) in enumerate(zip(gaze_amp_bins[:-1], gaze_amp_bins[1:])):
            in_bin = (amp >= lo) & (amp < hi)
            d = gaze_traces.setdefault((gi, bi), {"gaze": [], "head": [], "eye": []})
            if (clean & in_bin).sum() >= min_ev:
                for k in win:
                    d[k].append(win[k][clean & in_bin].mean(0))

fig, axes = plt.subplots(3, len(groups), figsize=(2.5 * len(groups), 5), squeeze=False,
                         sharex=True, sharey="row")
for ri, sig in enumerate(("gaze", "head", "eye")):
    for gi, title in enumerate(titles):
        ax = axes[ri, gi]
        for bi, (lo, hi) in enumerate(zip(gaze_amp_bins[:-1], gaze_amp_bins[1:])):
            plot_mean_se(ax, t_g, np.array(gaze_traces.get((gi, bi), {}).get(sig, [])), gaze_amp_colors[bi],
                         f"{lo}-{hi}" if hi < 360 else f"≥{lo}", min_n=2)
        ax.axhline(0, color="0.8", lw=0.5)
        ax.axvline(0, color="0.8", lw=0.5)
        ax.set_title(title)
        ax.set_ylabel(f"{sig} rotation (deg)")
axes[0, 0].legend(fontsize=6, title="gaze amp (deg)", title_fontsize=6, frameon=False)
axes[0, 0].set_ylim(-20, 80)   # gaze row clipped: the largest bin keeps climbing in a few sessions
for ax in axes[-1]:
    ax.set_xlabel("time from gaze onset (ms)")
fig.suptitle(f"gaze shifts: {gaze_state}")
sns.despine(fig)
fig.tight_layout()

if SAVE_FIGS:
    save_fig(fig, f"eye_head_C_gaze_triggered_by_amp_{gaze_state}" + fig_tag)


# %% per-session table + trends vs EO (sessions are the unit; one line per ferret)
# METHODS: head_rate = head saccades / tracked-yaw time (Hz); head_amp / head_pkv = session medians
# (amplitude from unwrapped yaw + pitch).
# METHODS: PSCR measures use eye saccades whose onset is inside a turn, with a NaN-free window, that
# moved with the head (sign of horizontal eye displacement = sign of head yaw movement). cr_peak_vel =
# median most-negative eye velocity in the pscr_win frames after the saccade (counter-rotation);
# pscr_gain = median of mean eye / mean head velocity over that window (head > 30 deg/s), -1 = full
# compensation. Sessions with < min_n such saccades are NaN. pct_eye_in_turn = % of eye saccades in turns.
# sacc_vel_slope / cr_vel_slope: see the 4D saccade-lobe cell.
# METHODS: gaze shifts with onset in gaze_state, LE and RE pooled (event tables cell). gaze_rate = shifts /
# tracked-gaze time in gaze_state (Hz), averaged over eyes (session_rate). gaze_isi = median gap from one
# shift's position peak to the next onset (ms), NaN-free gaps only (pooled_intervals). gaze_amp / gaze_pkv =
# session medians; gaze_slope / gaze_pkv10 = OLS of log10 peak velocity on log10 amplitude, pkv10 = fitted
# peak velocity at 10 deg (sessions with >= min_n shifts). Eye data are 6 Hz filtered upstream, so pkv and
# slope are less reliable than amplitude, rate and ISI.
# METHODS: match_r_LE / match_r_RE = per-eye Pearson r of gaze displacement vs head + eye displacement (gaze
# should = yaw + eye). A low r flags a session whose pipeline gaze disagrees with its head and eye data; such
# sessions are kept, only flagged (printed below).

session_rows = []
for group_idx, (group, title) in enumerate(zip(groups, titles)):
    for R in group:
        head_sacc, eye_sacc = HEAD[id(R)], E[id(R)]
        pscr_sacc = eye_sacc[eye_sacc.in_turn & eye_sacc.clean & eye_sacc.with_head]
        enough_pscr = len(pscr_sacc) >= min_n
        gaze_shift = G[id(R)][STATE[id(R)][gaze_state][G[id(R)].onset.to_numpy()]]
        gaze_fit = gaze_shift[(gaze_shift.amplitude_deg > 0) & (gaze_shift.peak_velocity_deg_s > 0)]
        ms_slope, ms_icpt = (np.polyfit(np.log10(gaze_fit.amplitude_deg), np.log10(gaze_fit.peak_velocity_deg_s), 1)
                             if len(gaze_fit) >= min_n else (np.nan, np.nan))
        gaze_isi_ms = pooled_intervals([R], "gaze", gaze_state, speed_threshold, min_bout)
        session_rows.append(dict(id=R.id, eo=R.eo, group=title, group_idx=group_idx, n_pscr=len(pscr_sacc),
                                 n_gaze=len(gaze_shift),
                                 head_rate=len(head_sacc) / (np.isfinite(R.yaw).sum() / FS),
                                 head_amp=head_sacc.amplitude_deg.median(),
                                 head_pkv=head_sacc.peak_velocity_deg_s.median(),
                                 pscr_gain=pscr_sacc.pscr_gain.median() if enough_pscr else np.nan,
                                 cr_peak_vel=pscr_sacc.eye_cr_vel.median() if enough_pscr else np.nan,
                                 pct_eye_in_turn=100 * eye_sacc.in_turn.mean(), **lobe_slope[id(R)],
                                 **EYE_PEAK.get(id(R), dict(eye_peak_slope=np.nan, eye_peak_40=np.nan)),
                                 gaze_rate=session_rate(R, "gaze", gaze_state, speed_threshold, min_bout),
                                 gaze_isi=np.median(gaze_isi_ms) if len(gaze_isi_ms) else np.nan,
                                 gaze_amp=gaze_shift.amplitude_deg.median(),
                                 gaze_pkv=gaze_shift.peak_velocity_deg_s.median(),
                                 gaze_slope=ms_slope, gaze_pkv10=10 ** (ms_slope + ms_icpt),
                                 **{f"pct_{k.replace(' + ', '_').replace(' ', '_')}":
                                    100 * (gaze_shift.kind == k).sum() / gaze_shift.kind.notna().sum()
                                    for k in ("eye only", "eye vs head", "eye + head")},
                                 eye_only_rate=session_rate(R, "gaze", gaze_state, speed_threshold, min_bout)
                                 * (gaze_shift.kind == "eye only").sum() / gaze_shift.kind.notna().sum(),
                                 eye_only_amp=gaze_shift.amplitude_deg[gaze_shift.kind == "eye only"].median(),
                                 gaze_ok=GAZE_OK[id(R)],
                                 **{f"match_r_{eye}": GAZE_R[id(R)].get(eye, np.nan) for eye in ("LE", "RE")}))
session_df = pd.DataFrame(session_rows)
print(f"sessions with gaze vs head + eye r < 0.8, gaze_state = {gaze_state} "
      f"(gaze_ok False = dropped from gaze analyses):")
print(session_df[(session_df.match_r_LE < 0.8) | (session_df.match_r_RE < 0.8)]
      [["id", "eo", "n_gaze", "match_r_LE", "match_r_RE", "gaze_ok"]].round(2).to_string(index=False))
measure_families = dict(head=["head_rate", "head_amp", "head_pkv"],
                        pscr=["pscr_gain", "cr_peak_vel", "pct_eye_in_turn", "sacc_vel_slope", "cr_vel_slope"],
                        head_eye=["eye_peak_slope", "eye_peak_40"],
                        gaze=["gaze_rate", "gaze_isi", "gaze_amp", "gaze_pkv", "gaze_slope", "gaze_pkv10"],
                        gaze_kind=["pct_eye_only", "eye_only_rate", "eye_only_amp", "pct_eye_vs_head", "pct_eye_head"],
)
session_df.loc[~session_df.gaze_ok, measure_families["gaze"] + measure_families["gaze_kind"]] = np.nan
# METHODS: EO trend per ferret: Pearson r of session value vs EO, sessions treated as independent
# (ferrets with >= 3 sessions). Reported as the number of ferrets whose r has the sign of the global
# trend (r over all sessions pooled), and how many of those reach p < 0.05. Normal cohort only; in
# compare_delayed mode the only comparison is delayed vs oldest normal sessions (group model below).
# METHODS: global trend across EO groups: linear mixed model (LMM), measure ~ group index (EO bin
# 0, 1, 2; or oldest normal = 0, delayed = 1) as a linear fixed effect, random intercept per ferret.
# β = change per group step. p = likelihood-ratio test against the intercept-only model (both fit
# by ML), chi2 with 1 df, Holm-corrected within each family of measures (head, pscr, gaze,
# head_eye).
LABELS = dict(head_rate="head saccade rate (Hz)", head_amp="median head amplitude (deg)",
              head_pkv="median head peak velocity (deg/s)", pscr_gain="PSCR gain (eye / head velocity)",
              cr_peak_vel="counter-rotation peak velocity (deg/s)", pct_eye_in_turn="eye saccades in turns (%)",
              sacc_vel_slope="saccade lobe vs head velocity (slope)",
              cr_vel_slope="counter-rotation vs head velocity (slope)", gaze_rate="gaze shift rate (Hz)",
              gaze_isi="median gaze ISI (ms)", gaze_amp="median gaze amplitude (deg)",
              gaze_pkv="median gaze peak velocity (deg/s)", gaze_slope="gaze main sequence slope",
              gaze_pkv10="gaze peak velocity at 10° (deg/s)",
              pct_eye_only="eye-only gaze shifts (%)", eye_only_rate="eye-only gaze shift rate (Hz)",
              eye_only_amp="median eye-only amplitude (deg)", pct_eye_vs_head="eye vs head gaze shifts (%)",
              pct_eye_head="eye + head gaze shifts (%)",
              eye_peak_slope="peak eye vs head amplitude (deg/deg)", eye_peak_40="peak eye at 40° head (deg)")
stats_rows = []
for family, measures in measure_families.items():
    # group-trend LMM first, so its result can go in the figure titles
    lrt_p, lmm_beta = [], []
    for measure in measures:
        valid = session_df.dropna(subset=[measure])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # few ferrets: convergence warnings are routine
            lmm_full = smf.mixedlm(f"{measure} ~ group_idx", valid, groups=valid["id"]).fit(reml=False)
            lmm_null = smf.mixedlm(f"{measure} ~ 1", valid, groups=valid["id"]).fit(reml=False)
        lrt_p.append(chi2.sf(2 * (lmm_full.llf - lmm_null.llf), 1))
        lmm_beta.append(lmm_full.params["group_idx"])
    lmm_p = multipletests(lrt_p, method="holm")[1]

    ferret_trend = {}   # measure -> per-ferret trend columns of stats_df
    if not compare_delayed:
        fig, axes = plt.subplots(1, len(measures), figsize=(2.2 * len(measures), 2.4), squeeze=False)
        for ax, measure, b, p in zip(axes[0], measures, lmm_beta, lmm_p):
            plot_vs_eo(ax, session_df, measure, color=None)
            ax.set_ylabel(LABELS[measure])
            valid = session_df.dropna(subset=[measure])
            y_lo = (0 if measure in ("head_rate", "pct_eye_in_turn", "gaze_rate", "gaze_isi")
                    else valid[measure].min())   # y limits on whole tick steps
            y_step = np.diff(MaxNLocator(5, steps=[1, 2, 5, 10]).tick_values(y_lo, valid[measure].max())[:2])[0]
            y_lo, y_hi = np.floor(y_lo / y_step) * y_step, np.ceil(valid[measure].max() / y_step) * y_step
            ax.set_yticks(np.linspace(y_lo, y_hi, round((y_hi - y_lo) / y_step) + 1))
            ax.set_ylim(y_lo, y_hi)
            pooled_r = pearsonr(valid.eo, valid[measure])[0]
            pooled_up = pooled_r > 0
            ferret_r = {fid: pearsonr(g.eo, g[measure]) for fid, g in valid.groupby("id") if len(g) >= 3}
            ferrets_same_sign = [fid for fid, (r, p_) in ferret_r.items() if (r > 0) == pooled_up]
            ferrets_p05 = sum(ferret_r[fid][1] < 0.05 for fid in ferrets_same_sign)
            ferret_trend[measure] = dict(pooled_r=pooled_r, ferrets_same_sign=
                                         f"{len(ferrets_same_sign)}/{len(ferret_r)} {'↑' if pooled_up else '↓'}",
                                         ferrets_p05=ferrets_p05)
            ax.set_title(f"{len(ferrets_same_sign)}/{len(ferret_r)} ferrets {'↑' if pooled_up else '↓'} "
                         f"({ferrets_p05} with p<0.05)\ngroup trend β={b:+.2g}/group, LMM p={p:.2g} (Holm)", fontsize=6)
        axes[0, 0].legend(fontsize=6, frameon=False)
        if family.startswith("gaze"):
            fig.suptitle(f"gaze shifts: {gaze_state}")
        sns.despine(fig)
        fig.tight_layout()

        if SAVE_FIGS:
            save_fig(fig, f"eye_head per-session {family} vs EO" + (f" {gaze_state}" if family.startswith("gaze") else "") + fig_tag)

    for measure, b, p in zip(measures, lmm_beta, lmm_p):
        valid = session_df.dropna(subset=[measure])
        stats_rows.append(dict(family=family, measure=measure,
                               **{t: f"{valid[measure][valid.group == t].mean():.3g} ± "
                                     f"{valid[measure][valid.group == t].std():.2g}" for t in titles},
                               n_sessions=len(valid), **ferret_trend.get(measure, {}),
                               lmm_beta=b, lmm_p_holm=p))

# one printout: group mean ± SD over sessions, per-ferret EO trend (normal cohort), group-trend LMM
stats_df = pd.DataFrame(stats_rows)
print(stats_df.to_string(index=False, na_rep="", float_format=lambda v: f"{v:.3g}"))
if compare_delayed:   # per-ferret means (delayed ferrets have one session each)
    all_measures = [m for measures in measure_families.values() for m in measures]
    print(session_df.groupby(["group", "id"])[all_measures].mean()
          .join(session_df.groupby(["group", "id"]).size().rename("n")).round(3).to_string())

# RESULT (B.2, for the paper): peak eye rotation (with the head, within b2_peak_ms of head onset) scales with head
# amplitude. eye_peak_slope = deg of eye per deg of 3D head amplitude, per session; printed below as the pooled
# LMM mean (slope != 0, Wald z) and, in stats_df above (head_eye family), its group trend (LMM, Holm).
# Run 2026-12-10 (b2_dir = "with head"): slope 0.032 ± 0.007 deg/deg, p = 1e-6, 46 sessions, 6 ferrets, positive in
# 6/6 ferrets; grows with age, EO 0-3 / 4-7 / 8-20 = 0.023 / 0.035 / 0.046 (group trend p = 0.003, Holm);
# eye_peak_40 = 5.1 / 5.5 / 7.0 deg (p = 0.0004, Holm).
valid = session_df.dropna(subset=["eye_peak_slope"])
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    fit1 = smf.mixedlm("eye_peak_slope ~ 1", valid, groups=valid["id"]).fit(reml=False)
print(f"eye_peak_slope: {fit1.params['Intercept']:.3f} deg/deg (SE {fit1.bse['Intercept']:.3f}), "
      f"z-test p = {fit1.pvalues['Intercept']:.2g}, {len(valid)} sessions, {valid.id.nunique()} ferrets")
print(stats_df[stats_df.family == "head_eye"].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
