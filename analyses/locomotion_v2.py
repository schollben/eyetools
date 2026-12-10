# %% main script to run data loading, cleaning, and saccade extraction for a session
# main init
#
# LOCOMOTION: does gaze-stabilization maturity gate running speed, or does running drive gaze maturation?
# Speed rises with EO, so comparisons are made at matched speed.
#
# NOTE (data quality): 407 EO11 and 757 EO15 have many head-pose flips (978 and 2360 single-frame yaw
# steps > 10 deg; all other sessions <= 805). They are INCLUDED for now; review before final figures.
# (402 EO4 is excluded from head analyses: EXCLUDE_HEAD.)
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
from analyses.helper_functions import (NORMAL_IDS, DELAYED_IDS, delayed_groups, FS, EO_BINS, AGE_COLORS,
                                       eo_groups, head_signal, eye_signal, running_mask, unwrap_deg,
                                       set_style, save_fig, plot_vs_eo, plot_mean_se)
from utils.find_arcs import find_arcs
from scipy.stats import chi2, pearsonr
from scipy.spatial.transform import Rotation
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from matplotlib.ticker import MaxNLocator
set_style()

# LOAD SAVED DATA
with open("./analyses/results.pkl", "rb") as f:
    Results = pickle.load(f)

# SETTINGS
SAVE_FIGS = False
compare_delayed = False   # True: normal EO 8-20 vs. all delayed sessions
fig_tag = " delayed" if compare_delayed else ""   # appended to saved figure names
exclude_sessions = True              # True: drop EXCLUDE sessions
EXCLUDE = ((757, 2), (757, 3))       # (id, EO): LE horizontal tracking jitter, RE untracked

if exclude_sessions:
    Results = [R for R in Results if (R.id, R.eo) not in EXCLUDE]

# OTHER SETTINGS
EXCLUDE_HEAD = ((402, 4),)              # (id, EO): head-pose flips, 3109 single-frame yaw steps > 10 deg
flip_eye = "LE"          # LE horizontal is flipped to match RE, so both eyes can be pooled
gaze_pad = (12, 20)      # frames excluded before gaze-event onset / after its end (FIX)
nan_margin = 36          # frames excluded around each eye's tracking gaps (NaN), per eye
min_frames = 120         # frames (1 s) per session per speed bin
yaw_jump = 10            # deg/frame, unwrapped yaw step counted as a head pose flip
art_omega = 600          # deg/s, head angular speed counted as artifact
art_pad = 5              # frames padded around artifact frames
speed_threshold = 50     # mm/s, running_mask: stationary = not in a running bout
min_bout = 60            # frames, shortest run of frames counted as running
SPEED_EDGES = np.array([0, 25, 50, 100, 150, 200, 250, 300, 400, 500, 600])   # mm/s, head linear speed bins
SPEED_CEN = (SPEED_EDGES[:-1] + SPEED_EDGES[1:]) / 2
STAT_MAX = 300           # mm/s, matched-speed LMMs use bins below this (every group has coverage)

Results = [R for R in Results if (R.id, R.eo) not in EXCLUDE_HEAD]
if compare_delayed:
    groups, titles = delayed_groups(Results, normal_ids=NORMAL_IDS, delayed_ids=DELAYED_IDS)
    GROUP_COLORS = ["#222222", "#d62728"]
else:
    groups, titles = eo_groups(Results, pool_by_eo=True, eo_bins=EO_BINS, normal_ids=NORMAL_IDS)
    GROUP_COLORS = AGE_COLORS

for group, title in zip(groups, titles):
    print(f"{title}: {len(group)} sessions, {len(set(R.id for R in group))} animals")

# per-session frame masks
# ART = head artifact frames (yaw step > yaw_jump or |ω| > art_omega, ± art_pad)
# TURN = inside a find_arcs arc; STRAIGHT = outside arcs and outside head saccades (df_head onset -> peak)
# FIX = fixation frames (per eye): outside gaze shifts and away from tracking gaps
# RUN = running frames (body speed > speed_threshold for >= min_bout frames)
# STAT = stationary frames (body speed tracked and not running)
ART, ARCS, TURN, STRAIGHT, FIX, RUN, STAT = {}, {}, {}, {}, {}, {}, {}
for R in Results:
    n = len(R.yaw)
    art = (np.abs(np.diff(unwrap_deg(R.yaw), prepend=np.nan)) > yaw_jump) | (head_signal(R, "speed") > art_omega)
    ART[id(R)] = np.convolve(art, np.ones(2 * art_pad + 1), "same") > 0
    ARCS[id(R)] = find_arcs(R)
    turn, steer = np.zeros(n, bool), np.zeros(n, bool)
    for a, e in zip(ARCS[id(R)].onset, ARCS[id(R)].end):
        turn[a:e] = steer[a:e] = True
    for o, p in zip(R.df_head.onset, R.df_head.peak):
        steer[int(o):int(p) + 1] = True
    TURN[id(R)], STRAIGHT[id(R)] = turn, ~steer
    gs = np.zeros(len(R.LE_vx), bool)
    for df in (R.df_LEgaze, R.df_REgaze):
        for o, p in zip(df.onset, df.peak):
            gs[max(0, o - gaze_pad[0]):p + gaze_pad[1] + 1] = True
    FIX[id(R)] = {eye: ~gs & (np.convolve(~np.isfinite(eye_signal(R, eye, "vx")),
                                          np.ones(2 * nan_margin + 1), "same") == 0)
                  for eye in ("LE", "RE")}
    RUN[id(R)] = running_mask(R, speed_threshold, min_bout)
    STAT[id(R)] = np.isfinite(np.asarray(R.speed, float)) & ~RUN[id(R)]

session_rows = {id(R): dict(id=R.id, eo=R.eo, group=title, group_idx=gi)
                for gi, (group, title) in enumerate(zip(groups, titles)) for R in group}   # per-session table, filled by each section
measure_families = {}


def speed_bin(R, mask):
    """SPEED_EDGES bin index per frame; -1 outside mask / untracked / >= last edge."""
    s = np.asarray(R.speed, float)
    b = np.digitize(s, SPEED_EDGES) - 1
    b[~np.isfinite(s) | (s >= SPEED_EDGES[-1]) | ~mask] = -1
    return b


def plot_bin_curves(ax, B, m, cen, label):
    """Mean ± SEM over sessions of per-(session × bin) measure m, per group; bins with >= 3 sessions."""
    for t, c in zip(titles, GROUP_COLORS):
        g = B[B.group == t].groupby("bin")[m]
        mu, se, nn = g.mean(), g.sem(), g.count()
        k = nn[nn >= 3].index
        ax.plot(cen[k], mu[k], color=c, marker="o", ms=3, mfc="w", lw=1, label=t)
        ax.fill_between(cen[k], (mu - se)[k], (mu + se)[k], color=c, alpha=0.2)
    ax.set_ylabel(label)


# %% 1. head rotation vs running speed
# Does a given speed produce less head rotation as animals mature?
# METHODS: head total angular speed |ω| (head_signal "speed"), artifact-free frames (ART). Per session ×
# SPEED_EDGES bin median (>= min_frames frames), then mean ± SEM over sessions per group (bins with >= 3
# sessions). Frame sets: all; straight (STRAIGHT: no find_arcs turns, no head saccades onset -> peak); turns (TURN).
# METHODS: per-session (straight frames): rot_rest = median |ω| < 25 mm/s; rot_fast = median |ω| at 200-300
# mm/s; rot_slope = OLS of |ω| on speed, frames < 300 mm/s (deg/s per 100 mm/s).
FSETS = dict(all="all frames", straight="straight (no turns / head saccades)", turn="turns only (find_arcs)")
rot_rows = []
for R in (R for group in groups for R in group):
    w = head_signal(R, "speed")
    s = np.asarray(R.speed, float)
    ok = ~ART[id(R)] & np.isfinite(w)
    for fset, mask in (("all", ok), ("straight", ok & STRAIGHT[id(R)]), ("turn", ok & TURN[id(R)])):
        b = speed_bin(R, mask)
        for i in range(len(SPEED_CEN)):
            if (b == i).sum() >= min_frames:
                rot_rows.append(dict(**session_rows[id(R)], fset=fset, bin=i, rot=np.median(w[b == i])))
    k = ok & STRAIGHT[id(R)] & np.isfinite(s)
    session_rows[id(R)].update(rot_rest=np.median(w[k & (s < 25)]),
                               rot_fast=np.median(w[k & (s >= 200) & (s < 300)]),
                               rot_slope=np.polyfit(s[k & (s < 300)] / 100, w[k & (s < 300)], 1)[0])
rot_bins = pd.DataFrame(rot_rows)
measure_families["head_rot"] = ["rot_rest", "rot_fast", "rot_slope"]

fig, axes = plt.subplots(3, 1, figsize=(3, 7.6), sharex=True)
for ax, (fset, name) in zip(axes, FSETS.items()):
    v = rot_bins[rot_bins.fset == fset]
    plot_bin_curves(ax, v, "rot", SPEED_CEN, "median head |ω| (deg/s)")
    ax.set(title=name, ylim=(0, None), xlim=(0, SPEED_EDGES[-1]))
    print(fset, {t: v[v.group == t].groupby("bin").size().to_dict() for t in titles})
axes[0].legend(fontsize=5)
axes[-1].set_xlabel("head linear speed (mm/s)")
sns.despine(fig)
fig.tight_layout()

if SAVE_FIGS:
    save_fig(fig, "locomotion head rotation vs speed" + fig_tag)


# %% 3. speed distributions: capacity vs use
# Are young animals capacity-limited, or do they choose to run slower?
# METHODS: sustained speed = 0.5 s (sustain frames) running mean of R.speed (NaN where > half the window is
# untracked). Running = RUN. cap_p99 = 99th percentile of sustained speed (capacity; a spontaneous maximum,
# biased up by more running); bout_peak_med = median over running bouts of each bout's peak sustained speed.
# Chase = toy moving at toy_moving-1000 mm/s and head velocity toward the toy > approach mm/s.
# use_run = median speed in running, non-chase frames; chase_run = median speed in running chase frames
# (NaN if < min_frames); use_over_cap, chase_over_use = ratios; chase_frac, run_frac = fraction of frames.
# CAP = cap_p99 per session, reused in section 6.
sustain = 60       # frames (0.5 s)
toy_moving = 100   # mm/s
approach = 50      # mm/s
CAP, speed_dists = {}, []
for R in (R for group in groups for R in group):
    s = np.asarray(R.speed, float)
    ok = np.isfinite(s)
    run = RUN[id(R)]
    s_sus = np.convolve(np.where(ok, s, 0), np.ones(sustain), "same") / np.maximum(np.convolve(ok, np.ones(sustain), "same"), 1)
    s_sus[np.convolve(~ok, np.ones(sustain), "same") > sustain / 2] = np.nan
    tx, ty = np.asarray(R.toy_x, float), np.asarray(R.toy_y, float)
    toy_speed = np.hypot(np.gradient(tx), np.gradient(ty)) * FS
    d = np.hypot(tx - R.position_x, ty - R.position_y)
    closing = (R.linearVel_x * (tx - R.position_x) + R.linearVel_y * (ty - R.position_y)) / np.maximum(d, 1)
    chase = (toy_speed > toy_moving) & (toy_speed < 1000) & (closing > approach)
    e = np.diff(np.concatenate(([0], run.astype(int), [0])))
    peaks = np.array([np.nanmax(s_sus[a:b]) for a, b in zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1))
                      if np.isfinite(s_sus[a:b]).any()])
    CAP[id(R)] = np.nanpercentile(s_sus, 99)
    use_run = np.nanmedian(s[run & ~chase])
    chase_run = np.nanmedian(s[run & chase]) if (run & chase).sum() >= min_frames else np.nan
    session_rows[id(R)].update(cap_p99=CAP[id(R)], bout_peak_med=np.median(peaks) if len(peaks) else np.nan,
                               use_run=use_run, use_over_cap=use_run / CAP[id(R)],
                               chase_run=chase_run, chase_over_use=chase_run / use_run,
                               chase_frac=chase.mean(), run_frac=run.mean())
    speed_dists.append(dict(group=session_rows[id(R)]["group"], use=s[run & ~chase & ok], chase=s[run & chase & ok]))
measure_families["speed"] = ["cap_p99", "bout_peak_med", "use_run", "use_over_cap",
                             "chase_run", "chase_over_use", "chase_frac", "run_frac"]

fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.4), sharey=True)
for ax, k, name in zip(axes, ("use", "chase"), ("running, not chasing toy", "running, chasing toy")):
    for t, c in zip(titles, GROUP_COLORS):
        v = np.concatenate([d[k] for d in speed_dists if d["group"] == t])
        ax.hist(v, bins=np.arange(50, 800, 20), density=True, histtype="step", color=c, label=t)
    ax.set(title=name, xlabel="head linear speed (mm/s)", yscale="log")
axes[0].set_ylabel("density")
axes[0].legend(fontsize=5)
sns.despine(fig)
fig.tight_layout()

if SAVE_FIGS:
    save_fig(fig, "locomotion speed distributions" + fig_tag)


# %% 4. oculomotor policy at matched locomotor demand
# Does gaze deployment change with age once body movement is matched, or only follow from the body moving more?
# METHODS: frames binned by head linear speed (SPEED_EDGES) and, separately, head |ω| (OMEGA_EDGES), ART
# frames excluded. Exposure = eye-tracked frames (eye vx finite) per eye, summed over both eyes; a session
# counts in a bin with >= min_exp exposure frames. Events are binned by their onset frame: gaze shifts
# (df_LEgaze, df_REgaze), eye saccades (df_LE, df_RE), head saccades (df_head). gs_rate / sac_rate =
# count / exposure (Hz); gs_amp = median |amplitude| (>= 10 shifts); head_rate = head saccades / non-ART time.
# METHODS: matched test on (session × bin) rows, ferret random intercept: m ~ group_idx + C(bin), LRT vs
# m ~ C(bin) (1 df); age × demand: m ~ group_idx * cen + C(bin), LRT vs the first. Speed rows below
# STAT_MAX. Holm over the 8 age tests (4 measures × 2 demand variables).
# METHODS: per-session: {m}_rest = speed bin < 25 mm/s; {m}_run = mean over the 50-200 mm/s bins.
OMEGA_EDGES = np.array([0, 10, 20, 40, 80, 160, 320])   # deg/s
min_exp = 600   # frames (5 s, both eyes summed)
POLICY = dict(gs_rate="gaze shifts / s", sac_rate="eye saccades / s", gs_amp="median gaze-shift amplitude (deg)",
              head_rate="head saccades / s")
DEMAND = dict(speed=(SPEED_EDGES, "head linear speed (mm/s)"), omega=(OMEGA_EDGES, "head angular speed |ω| (deg/s)"))
policy_rows = []
for R in (R for group in groups for R in group):
    X = dict(speed=np.asarray(R.speed, float), omega=head_signal(R, "speed"))
    for xname, (edges, _) in DEMAND.items():
        x = X[xname]
        b = np.digitize(x, edges) - 1
        b[~np.isfinite(x) | ART[id(R)] | (x >= edges[-1])] = -1
        nb = len(edges) - 1
        exposure, n_gs, n_sac, amp = np.zeros(nb), np.zeros(nb), np.zeros(nb), [[] for _ in range(nb)]
        for eye, df_sacc, df_gaze in (("LE", R.df_LE, R.df_LEgaze), ("RE", R.df_RE, R.df_REgaze)):
            bt = np.where(np.isfinite(eye_signal(R, eye, "vx", flip_eye)), b, -1)
            exposure += np.bincount(bt[bt >= 0], minlength=nb)
            ob = bt[df_gaze.onset.astype(int)]
            n_gs += np.bincount(ob[ob >= 0], minlength=nb)
            for i, a in zip(ob, np.abs(df_gaze.amplitude_deg)):
                if i >= 0:
                    amp[i].append(a)
            ob = bt[df_sacc.onset.astype(int)]
            n_sac += np.bincount(ob[ob >= 0], minlength=nb)
        head_exposure = np.bincount(b[b >= 0], minlength=nb)
        ob = b[R.df_head.onset.astype(int)]
        n_head = np.bincount(ob[ob >= 0], minlength=nb)
        for i in range(nb):
            if exposure[i] >= min_exp:
                policy_rows.append(dict(**session_rows[id(R)], x=xname, bin=i, cen=(edges[i] + edges[i + 1]) / 2,
                                        gs_rate=n_gs[i] / exposure[i] * FS, sac_rate=n_sac[i] / exposure[i] * FS,
                                        gs_amp=np.median(amp[i]) if len(amp[i]) >= 10 else np.nan,
                                        head_rate=n_head[i] / head_exposure[i] * FS))
policy_bins = pd.DataFrame(policy_rows)
for (i, eo), g in policy_bins[policy_bins.x == "speed"].groupby(["id", "eo"]):
    R = next(R for group in groups for R in group if (R.id, R.eo) == (i, eo))
    for m in POLICY:
        session_rows[id(R)][f"{m}_rest"] = g[m][g.bin == 0].mean()
        session_rows[id(R)][f"{m}_run"] = g[m][g.bin.isin([2, 3, 4])].mean()
measure_families["policy"] = [f"{m}_{st}" for m in POLICY for st in ("rest", "run")]

fig, axes = plt.subplots(2, 4, figsize=(10, 4.8))
for r, (xname, (edges, xlab)) in enumerate(DEMAND.items()):
    v = policy_bins[policy_bins.x == xname]
    print(xname, {t: v[v.group == t].groupby("bin").size().to_dict() for t in titles})
    for ax, (m, lab) in zip(axes[r], POLICY.items()):
        plot_bin_curves(ax, v, m, (edges[:-1] + edges[1:]) / 2, lab)
        ax.set(xlabel=xlab, ylim=(0, None))
axes[0, 0].legend(fontsize=5)
sns.despine(fig)
fig.tight_layout()

if SAVE_FIGS:
    save_fig(fig, "locomotion oculomotor policy vs demand" + fig_tag)

policy_tests = []
for xname in DEMAND:
    for m in POLICY:
        v = policy_bins[(policy_bins.x == xname) & ((xname != "speed") | (policy_bins.cen < STAT_MAX))].dropna(subset=[m])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            full = smf.mixedlm(f"{m} ~ group_idx + C(bin)", v, groups=v["id"]).fit(reml=False)
            null = smf.mixedlm(f"{m} ~ C(bin)", v, groups=v["id"]).fit(reml=False)
            intr = smf.mixedlm(f"{m} ~ group_idx * cen + C(bin)", v, groups=v["id"]).fit(reml=False)
        policy_tests.append(dict(x=xname, measure=m, age_beta=full.params["group_idx"],
                                 age_p=chi2.sf(2 * (full.llf - null.llf), 1),
                                 age_x_demand_beta=intr.params["group_idx:cen"],
                                 age_x_demand_p=chi2.sf(2 * (intr.llf - full.llf), 1)))
policy_tests = pd.DataFrame(policy_tests)
policy_tests.insert(4, "age_p_holm", multipletests(policy_tests.age_p, method="holm")[1])
print("matched-demand LMM (age effect per group step, controlling for bin):")
print(policy_tests.to_string(index=False, float_format=lambda v: f"{v:.3g}"))


# %% 6. head rotation vs speed relative to capacity
# Is younger animals' extra head rotation at high speed explained by running closer to their own limit?
# METHODS: rel = R.speed / CAP (section 3), binned at REL_EDGES; ART frames excluded; all and straight
# frame sets as in section 1. Per session × bin median (>= min_frames), then mean ± SEM over sessions.
# METHODS: per-session (straight frames), for total |ω| (speed_*) and |yaw velocity| (yaw_v_*): *_rel60_90 =
# median at 0.6-0.9 of capacity (>= min_frames); *_relslope = OLS on rel, rel < 1 (deg/s per 0.1 capacity).
REL_EDGES = np.array([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5])
REL_CEN = (REL_EDGES[:-1] + REL_EDGES[1:]) / 2
ROT = dict(speed="total |ω|", yaw_v="|yaw velocity|")
rel_rows = []
for R in (R for group in groups for R in group):
    rel = np.asarray(R.speed, float) / CAP[id(R)]
    b = np.digitize(rel, REL_EDGES) - 1
    b[~np.isfinite(rel) | (rel >= REL_EDGES[-1])] = -1
    for c in ROT:
        v = np.abs(head_signal(R, c))
        ok = ~ART[id(R)] & np.isfinite(v)
        for fset, mask in (("all", ok), ("straight", ok & STRAIGHT[id(R)])):
            for i in range(len(REL_CEN)):
                if (mask & (b == i)).sum() >= min_frames:
                    rel_rows.append(dict(**session_rows[id(R)], ch=c, fset=fset, bin=i, rot=np.median(v[mask & (b == i)])))
        k = ok & STRAIGHT[id(R)] & np.isfinite(rel)
        in_60_90 = k & (rel >= 0.6) & (rel < 0.9)
        session_rows[id(R)].update({f"{c}_rel60_90": np.median(v[in_60_90]) if in_60_90.sum() >= min_frames else np.nan,
                                    f"{c}_relslope": np.polyfit(rel[k & (rel < 1)], v[k & (rel < 1)], 1)[0] / 10})
rel_bins = pd.DataFrame(rel_rows)
measure_families["rel_speed"] = [f"{c}_{k}" for k in ("rel60_90", "relslope") for c in ROT]

fig, axes = plt.subplots(2, 2, figsize=(5.5, 4.6))
for r, fset in enumerate(("all", "straight")):
    for ax, (c, name) in zip(axes[r], ROT.items()):
        v = rel_bins[(rel_bins.fset == fset) & (rel_bins.ch == c)]
        plot_bin_curves(ax, v, "rot", REL_CEN, f"median {name} (deg/s)")
        ax.set(ylim=(0, None), xlabel="speed / session capacity (cap_p99)", title=f"{fset} frames")
        if (fset, c) == ("straight", "speed"):
            print("straight", {t: v[v.group == t].groupby("bin").size().to_dict() for t in titles})
axes[0, 0].legend(fontsize=5)
sns.despine(fig)
fig.tight_layout()

if SAVE_FIGS:
    save_fig(fig, "locomotion head rotation vs relative speed" + fig_tag)


# %% 7. gaze stability while running
# Do older animals keep gaze steadier while running?
# METHODS: horizontal world-gaze velocity = head yaw velocity + horizontal eye velocity (flip_eye head frame,
# gaze = yaw + eye, as eye_head_v2), every frame where the eye is tracked and the head is not ART. No saccade /
# gaze-shift mask (conservative: older animals make more gaze shifts, section 4). Both eyes pooled. The
# pipeline's *_ang_vel_local_x_deg_s is not used: its sign differs between eyes. Eye data are 6 Hz filtered
# upstream and head data are not, so fast head motion shows up as gaze motion (same at every age).
# METHODS: per session × SPEED_EDGES bin median |gaze velocity| (>= min_frames, both eyes summed), then mean ±
# SEM over sessions. Matched-speed LMM on (session × bin) rows below STAT_MAX, ferret random intercept:
# gz ~ group_idx + C(bin), LRT vs gz ~ C(bin); age × speed: gz ~ group_idx * cen + C(bin), LRT vs the first.
# METHODS: per-session: gz_rest = median < 25 mm/s; gz_fast = median at 200-300 mm/s; gz_slope = OLS of
# |gaze velocity| on speed, frames < 300 mm/s (deg/s per 100 mm/s).
# Lower gaze velocity combines less head rotation at a given speed (section 1) and better compensation.
gaze_rows = []
for R in (R for group in groups for R in group):
    s = np.asarray(R.speed, float)
    b = speed_bin(R, ~ART[id(R)])
    gz = [np.abs(head_signal(R, "yaw_v") + eye_signal(R, eye, "vx", flip_eye)) for eye in ("LE", "RE")]
    pooled = lambda k: np.concatenate([g[k & np.isfinite(g)] for g in gz])
    for i in range(len(SPEED_CEN)):
        v = pooled(b == i)
        if len(v) >= min_frames:
            gaze_rows.append(dict(**session_rows[id(R)], bin=i, cen=SPEED_CEN[i], gz=np.median(v)))
    k = (b >= 0) & (s < 300)
    x = np.concatenate([s[k & np.isfinite(g)] for g in gz])
    session_rows[id(R)].update(gz_rest=np.median(pooled(b == 0)), gz_fast=np.median(pooled((s >= 200) & (s < 300) & (b >= 0))),
                               gz_slope=np.polyfit(x / 100, pooled(k), 1)[0])
gaze_bins = pd.DataFrame(gaze_rows)
measure_families["gaze_stab"] = ["gz_rest", "gz_fast", "gz_slope"]
print({t: gaze_bins[gaze_bins.group == t].groupby("bin").size().to_dict() for t in titles})

fig, ax = plt.subplots(figsize=(3, 2.4))
plot_bin_curves(ax, gaze_bins, "gz", SPEED_CEN, "median |horizontal gaze velocity| (deg/s)\n(all tracked frames)")
ax.set(xlabel="head linear speed (mm/s)", ylim=(0, None))
ax.legend(fontsize=5)
sns.despine(fig)
fig.tight_layout()

if SAVE_FIGS:
    save_fig(fig, "locomotion gaze velocity vs speed" + fig_tag)

v = gaze_bins[gaze_bins.cen < STAT_MAX]
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    full = smf.mixedlm("gz ~ group_idx + C(bin)", v, groups=v["id"]).fit(reml=False)
    null = smf.mixedlm("gz ~ C(bin)", v, groups=v["id"]).fit(reml=False)
    intr = smf.mixedlm("gz ~ group_idx * cen + C(bin)", v, groups=v["id"]).fit(reml=False)
print(f"gaze velocity, matched speed (< {STAT_MAX} mm/s): age β = {full.params['group_idx']:+.2f} deg/s per group, "
      f"p = {chi2.sf(2 * (full.llf - null.llf), 1):.3g}; age × speed β = {intr.params['group_idx:cen']:+.3f}, "
      f"p = {chi2.sf(2 * (intr.llf - full.llf), 1):.3g}")


# %% 8. eye-saccade timing around head saccades, stationary vs running (moved from eye_head_v2 B.3)
# When do eye saccades occur relative to a head movement? With-head saccades are the gaze shift; against-head
# saccades are mostly the returns of back-and-forth chains. The first-saccade lag (lag_ms) is not used:
# it shortens whenever the saccade rate rises, even at chance.
# Eye and head are both timed at their peak velocity. Eye data are 6 Hz filtered upstream, which puts the
# detected eye onsets ~70 ms early (simulated); the velocity-peak frame is not shifted (zero-phase filter).
# df_head onset is not used either: at that frame the head is often already moving, or starts 0-175 ms later.
# METHODS: head saccades with 3D amplitude (amp_3d) >= b3_min_amp deg, timed at the frame of peak head velocity
# about the head saccade's axis (onset -> peak), split by state at head onset (stationary / running, b3_states).
# Eye saccades of both eyes with eye-in-head rotation onset -> peak >= b3_min_eye deg (3D angle), timed at the
# frame of peak eye-in-head angular speed (onset -> peak); with-head (per head-eye pair) = eye rotation about
# that head saccade's axis > 0. Rate = eye saccades per
# b3_bw bin around the head peak, per head saccade per eye (s^-1). Chance = the same rate with the eye times
# circularly shifted against the head by random offsets >= 10 s (mean of b3_n_shift shifts, as in
# eye_head_coupling); excess = rate - chance. Sessions with >= b3_min_head head saccades in that state.
# with_ms / against_ms = centre of mass of the positive excess in [-300, 300) ms; burst_with / burst_against =
# excess saccades per head saccade per eye in [-300, 0) / [0, 300) ms. Suffix _stat / _run = state.
# METHODS: state = STAT / RUN of this script (speed_threshold, min_bout) at head onset.
# METHODS: 3D head-saccade axis (as eye_head_v2 B): head rotation from yaw-pitch-roll (ZYX, as the pipeline); axis =
# rotation vector of onset -> peak in the head frame at onset (amp_3d = its angle). Eye-in-head direction = pipeline
# gaze vector rotated into the head frame. Head saccades with a head-pose flip in [onset - 5, peak + 5] are dropped.
# METHODS: stationary vs running: LMM measure ~ state (running = 1), random intercept per ferret, sessions
# with both states, ML fits, LRT chi2 1 df (unadjusted).

b3_min_amp = 20          # deg, 3D head saccade amplitude
b3_min_eye = 2           # deg, 3D eye-in-head rotation of an eye saccade
b3_win = (-60, 120)      # frames: -500 to +1000 ms from head peak velocity
b3_bw = 6                # frames (50 ms) per rate bin
b3_n_shift = 20          # circular shifts (>= 10 s) of the eye onsets for the chance rate
b3_min_head = 10         # minimum head saccades for a session's rate (per state)
b3_states = {"stationary": "stat", "running": "run"}   # state at head onset -> measure suffix
B3_STATE = {"stationary": STAT, "running": RUN}

HEAD, ROT, EIH, E = {}, {}, {}, {}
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
    E[id(R)] = pd.concat([pd.DataFrame(dict(onset=d["onset"].to_numpy().astype(int), peak=d["peak"].to_numpy().astype(int),
                                            eye=eye)) for eye, d in (("LE", R.df_LE), ("RE", R.df_RE))], ignore_index=True)

b3_edges = np.arange(b3_win[0], b3_win[1] + 1, b3_bw)
t_b3 = (b3_edges[:-1] + b3_edges[1:]) / 2 / FS * 1000
b3_names = ["with_ms", "against_ms", "burst_with", "burst_against"]
b3_measures = [f"{m}_{tag}" for tag in b3_states.values() for m in b3_names]
B3 = {}   # id(R) -> excess rate traces (state, "with" / "against") and the session measures
rng = np.random.default_rng(0)
for R in Results:
    H, e = HEAD[id(R)], E[id(R)]
    rot, ok = ROT[id(R)]
    H = H[(H.amp_3d >= b3_min_amp) & (H.peak > H.onset)]
    eih = {eye: EIH[id(R)][eye] for eye in ("LE", "RE")}
    e_rv = np.array([np.cross(eih[eye][o], eih[eye][p]) for eye, o, p in zip(e.eye, e.onset, e.peak)]).reshape(-1, 3)
    e_ang = np.array([np.degrees(np.arccos(np.clip(eih[eye][o] @ eih[eye][p], -1, 1)))
                      for eye, o, p in zip(e.eye, e.onset, e.peak)])
    keep_e = e_ang >= b3_min_eye   # NaN (untracked) fails
    e, e_rv = e[keep_e], e_rv[keep_e]
    if not len(e):
        continue
    h_on, h_pk, h_ax = H.onset.to_numpy(int), H.peak.to_numpy(int), H[["ax0", "ax1", "ax2"]].to_numpy(float)
    h_t = np.array([o + np.nanargmax(np.gradient(np.degrees((rot[o].inv() * rot[o:p + 1]).as_rotvec() @ a)))
                    for o, p, a in zip(h_on, h_pk, h_ax)], int)
    ev = {eye: np.r_[np.degrees(np.arccos(np.clip(np.sum(x[1:] * x[:-1], 1), -1, 1))), np.nan] for eye, x in eih.items()}
    e_t = np.array([o + np.nanargmax(ev[eye][o:p + 1]) if np.isfinite(ev[eye][o:p + 1]).any() else o
                    for o, p, eye in zip(e.onset.to_numpy(int), e.peak.to_numpy(int), e.eye)], int)
    n, n_eyes = len(R.LE_vx), e.eye.nunique()
    B3[id(R)] = {}
    for state, tag in b3_states.items():
        k = B3_STATE[state][id(R)][h_on]
        if k.sum() < b3_min_head:
            continue
        e_with = (h_ax[k] @ e_rv.T) > 0   # head x eye: eye rotated about that head saccade's axis, with the head

        def b3_rate(times):
            lag = times[None, :] - h_t[k][:, None]   # head x eye, frames
            return {d: np.histogram(lag[e_with == (d == "with")], b3_edges)[0] / k.sum() / n_eyes / (b3_bw / FS)
                    for d in ("with", "against")}

        real = b3_rate(e_t)
        chance = [b3_rate((e_t + s) % n) for s in rng.integers(int(10 * FS), n - int(10 * FS), b3_n_shift)]
        ex = {d: real[d] - np.mean([c[d] for c in chance], axis=0) for d in real}

        def centre(x, lo, hi):
            w = np.clip(x[(t_b3 >= lo) & (t_b3 < hi)], 0, None)
            return (t_b3[(t_b3 >= lo) & (t_b3 < hi)] * w).sum() / w.sum() if w.sum() > 0 else np.nan

        B3[id(R)].update({(state, d): ex[d] for d in ex})
        B3[id(R)].update({f"with_ms_{tag}": centre(ex["with"], -300, 300),
                          f"against_ms_{tag}": centre(ex["against"], -300, 300),
                          f"burst_with_{tag}": ex["with"][(t_b3 >= -300) & (t_b3 < 0)].sum() * b3_bw / FS,
                          f"burst_against_{tag}": ex["against"][(t_b3 >= 0) & (t_b3 < 300)].sum() * b3_bw / FS})

both = pd.DataFrame([dict(id=R.id, running=int(state == "running"), **{m: B3[id(R)][f"{m}_{tag}"] for m in b3_names})
                     for group in groups for R in group
                     if all(f"with_ms_{t}" in B3.get(id(R), {}) for t in b3_states.values())
                     for state, tag in b3_states.items()])
print(f"B.3 stationary vs running ({len(both) // 2} sessions with both):")
for m in b3_names:
    valid = both.dropna(subset=[m])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit1 = smf.mixedlm(f"{m} ~ running", valid, groups=valid["id"]).fit(reml=False)
        fit0 = smf.mixedlm(f"{m} ~ 1", valid, groups=valid["id"]).fit(reml=False)
    print(f"  {m:14s} stationary {valid[m][valid.running == 0].mean():7.3g}  running {valid[m][valid.running == 1].mean():7.3g}"
          f"  p = {chi2.sf(2 * (fit1.llf - fit0.llf), 1):.2g}")

fig, axes = plt.subplots(2, 2, figsize=(5, 3.6), sharex=True, sharey="row")
for ri, d in enumerate(("with", "against")):
    for ci, state in enumerate(b3_states):
        ax = axes[ri, ci]
        for gi, (group, title) in enumerate(zip(groups, titles)):
            plot_mean_se(ax, t_b3, np.array([B3[id(R)][(state, d)] for R in group if (state, d) in B3.get(id(R), {})]),
                         GROUP_COLORS[gi], title, min_n=2)
        ax.axhline(0, color="0.8", lw=0.5)
        ax.axvline(0, color="0.8", lw=0.5)
        ax.set_title(f"{d}-head eye saccades, {state}")
    axes[ri, 0].set_ylabel("rate above chance\n(/s per eye per head saccade)")
for ax in axes[1]:
    ax.set_xlabel("eye peak velocity - head peak velocity (ms)")
axes[0, 0].legend(fontsize=6, frameon=False)
sns.despine(fig)
fig.tight_layout()

if SAVE_FIGS:
    save_fig(fig, "locomotion eye saccade rate around head saccades" + fig_tag)

for R in (R for group in groups for R in group):
    session_rows[id(R)].update({m: B3.get(id(R), {}).get(m, np.nan) for m in b3_measures})
measure_families["timing_stat"] = [m for m in b3_measures if m.endswith("_stat")]
measure_families["timing_run"] = [m for m in b3_measures if m.endswith("_run")]


# %% per-session table + trends vs EO (sessions are the unit; one line per ferret)
# METHODS: measures per section above. EO trend per ferret: Pearson r of session value vs EO, sessions treated
# as independent (ferrets with >= 3 sessions). Reported as the number of ferrets whose r has the sign of the
# global trend (r over all sessions pooled), and how many of those reach p < 0.05. Normal cohort only; in
# compare_delayed mode the only comparison is delayed vs oldest normal sessions (group model below).
# METHODS: global trend across EO groups: linear mixed model (LMM), measure ~ group index (EO bin 0, 1, 2; or
# oldest normal = 0, delayed = 1) as a linear fixed effect, random intercept per ferret. β = change per group
# step. p = likelihood-ratio test against the intercept-only model (both fit by ML), chi2 with 1 df,
# Holm-corrected within each family of measures (head_rot, speed, policy, rel_speed, gaze_stab,
# timing_stat, timing_run).
session_df = pd.DataFrame(session_rows.values())
stats_rows = []
ncol = max(len(m) for m in measure_families.values())   # same panel size in every family figure
for family, measures in measure_families.items():
    ferret_trend = {}   # measure -> per-ferret trend columns of stats_df

    if not compare_delayed:
        fig, axes = plt.subplots(1, ncol, figsize=(2.2 * ncol, 2.4), squeeze=False)
        for ax in axes[0, len(measures):]:
            ax.axis("off")
        for ax, measure in zip(axes[0], measures):
            plot_vs_eo(ax, session_df, measure, color=None)
            valid = session_df.dropna(subset=[measure])
            y_lo = 0 if family in ("policy", "head_rot", "gaze_stab") or measure.endswith("_frac") else valid[measure].min()
            y_step = np.diff(MaxNLocator(5, steps=[1, 2, 5, 10]).tick_values(y_lo, valid[measure].max())[:2])[0]
            y_lo, y_hi = np.floor(y_lo / y_step) * y_step, np.ceil(valid[measure].max() / y_step) * y_step
            ax.set_yticks(np.linspace(y_lo, y_hi, round((y_hi - y_lo) / y_step) + 1))
            ax.set_ylim(y_lo, y_hi)
            pooled_r = pearsonr(valid.eo, valid[measure])[0]
            pooled_up = pooled_r > 0
            ferret_r = {fid: pearsonr(g.eo, g[measure]) for fid, g in valid.groupby("id") if len(g) >= 3}
            ferrets_same_sign = [fid for fid, (r, p) in ferret_r.items() if (r > 0) == pooled_up]
            ferrets_p05 = sum(ferret_r[fid][1] < 0.05 for fid in ferrets_same_sign)
            ferret_trend[measure] = dict(pooled_r=pooled_r, ferrets_same_sign=
                                         f"{len(ferrets_same_sign)}/{len(ferret_r)} {'↑' if pooled_up else '↓'}",
                                         ferrets_p05=ferrets_p05)
            ax.set_title(f"{measure}\n{len(ferrets_same_sign)}/{len(ferret_r)} ferrets {'↑' if pooled_up else '↓'} "
                         f"({ferrets_p05} with p<0.05)", fontsize=6)
        axes[0, 0].legend(fontsize=4)
        sns.despine(fig)
        fig.subplots_adjust(left=0.07, right=0.98, bottom=0.2, top=0.8, wspace=0.5)

        if SAVE_FIGS:
            save_fig(fig, f"locomotion per-session {family} vs EO" + fig_tag)

    lrt_p, lmm_beta = [], []
    for measure in measures:
        valid = session_df.dropna(subset=[measure])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")   # few ferrets: convergence warnings are routine
            lmm_full = smf.mixedlm(f"{measure} ~ group_idx", valid, groups=valid["id"]).fit(reml=False)
            lmm_null = smf.mixedlm(f"{measure} ~ 1", valid, groups=valid["id"]).fit(reml=False)
        lrt_p.append(chi2.sf(2 * (lmm_full.llf - lmm_null.llf), 1))
        lmm_beta.append(lmm_full.params["group_idx"])
    for measure, b, p in zip(measures, lmm_beta, multipletests(lrt_p, method="holm")[1]):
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
