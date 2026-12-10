# %% main script to run data loading, cleaning, and saccade extraction for a session
# main init
# Set your paths in local_config.py (copy local_config.py.example to get started)
%load_ext autoreload
%autoreload 2
import sys
sys.path.insert(0, "")  # ensure cwd is on path so local_config.py is found
from setup_check import local_config
sys.path.insert(0, local_config.EYETOOLS_ROOT)
from utils import create_subplot_grid
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import kruskal, mannwhitneyu as mwu
from analyses.helper_functions import (NORMAL_IDS, DELAYED_IDS, delayed_groups, load_results, set_style, EO_BINS,FS, EYE_COLORS, eo_groups, fit_line, clean_runs,
                                       eye_signal, drift_frames, drift_by_position)
import pickle
set_style()

# LOAD SAVED DATA
with open("./analyses/results.pkl", "rb") as f:
    Results = pickle.load(f)

exclude_sessions = True              # True: drop EXCLUDE sessions
EXCLUDE = ((757, 2), (757, 3))       # (id, EO): LE horizontal tracking jitter, RE untracked
EXCLUDE_HEAD = ((402, 4),)           # (id, EO): head-pose flips, 3109 single-frame yaw steps > 10 deg; eye-only scripts keep it

if exclude_sessions:
    Results = [R for R in Results if (R.id, R.eo) not in EXCLUDE]
Results = [R for R in Results if (R.id, R.eo) not in EXCLUDE_HEAD]

# %% settings for every plot below
# The integrator holds the eye at an eccentric position. A LEAKY integrator lets the eye
# drift back toward center, so drift velocity should be negative when position is positive.
# Slope of velocity vs position is -1/tau.
#
# TODO — CLEANER FRAME SELECTION (not yet implemented)
# The first-pass results that motivated this list (no centripetal bias, unstable tau) used
# the stored vx, which is VERTICAL velocity (fixed in eye_signal). Re-run cells 2-5 before
# deciding which filters are still needed.
# Candidate filters, roughly in order of expected payoff:
#
# 1. [DONE: head_rot / head_trans] Head-velocity gate. Every frame here still includes head motion, so VOR-driven eye
#    velocity is being counted as integrator drift. Gate on R.angVelocities (rad/s in the
#    csv — convert) below some ceiling to isolate true fixation. Biggest likely confound.
# 2. Position stability within the window. A run spanning a slow drift PLUS a small
#    unlabeled saccade is currently fit as one thing. Require low position variance across
#    the window, or reject runs whose endpoints differ by more than a few degrees.
# 3. Blink / tracking-artifact residue. removeBadData masks on eye quality but fast junk
#    still gets through — that is what vel_ceiling is patching.
# 4. Minimum hold duration. Any contiguous run currently contributes to the binned estimate;
#    requiring ~0.5 s of continuous clean fixation first would bias toward genuine holds.
#
# Each would go in as a flag in this cell.

pool_by_eo = True
eo_bins = EO_BINS

# Each eye's _x is its own adduction angle, i.e. NASAL/TEMPORAL coordinates. Drift is
# toward each eye's own orbital center, so no flip is applied here. (vor.py flips one eye
# to put both in a common conjugate frame — that is the right choice there, not here.)
flip_eye = None

# Position 0 = neutral from the 3D model fit; no per-session re-centering.
axis = "y"           # "x" horizontal (nasal + / temporal -) | "y" vertical
POS_LABEL = "eye position (deg, nasal + / temporal -)" if axis == "x" else "eye position (deg, up + / down -)"
SIDES = ("nasal", "temporal") if axis == "x" else ("up", "down")

pad_pre = 3          # frames before saccade onset excluded
pad_post = 30        # frames after saccade peak excluded (non_saccade_mask default is 12)
vel_ceiling = 20     # deg/s; drop residual fast frames the saccade detector missed
head_rot = 20        # deg/s, head angular speed ceiling (None = off)
head_trans = 20      # mm/s, head translation speed ceiling (None = off)
min_run = 30         # frames, shortest contiguous clean stretch (cell 4)
pos_bins = np.arange(-10, 12, 2)   # signed, never folded to |x|
EYES = ("LE", "RE")

compare_delayed = False  # True: normal EO 8-20 vs. all delayed sessions
if compare_delayed:
    groups, titles = delayed_groups(Results, normal_ids=NORMAL_IDS, delayed_ids=DELAYED_IDS)
else:
    groups, titles = eo_groups(Results, pool_by_eo, eo_bins, NORMAL_IDS)

for R in Results:
    n = len(R.LE_vx)
    counts = [len(drift_frames(R, eye, pad_post, pad_pre, vel_ceiling, flip_eye, head_rot, head_trans, axis)[0])
              for eye in EYES]


# %% 1. eye position vs velocity (phase plane), one figure per eye
# The pooled slope here is a WEAK estimator — single-frame velocity is noisy.
# Cell 2 (binned drift) is the real measure.

for eye in EYES:

    fig, axes = create_subplot_grid(len(groups))

    for ax, group, title in zip(axes, groups, titles):

        if not group:
            ax.set_title(title)
            continue

        xs, vs = [], []
        for R in group:
            x, v, _ = drift_frames(R, eye, pad_post, pad_pre, vel_ceiling, flip_eye, head_rot, head_trans, axis)
            xs.append(x)
            vs.append(v)
        x = np.concatenate(xs)
        v = np.concatenate(vs)

        sns.scatterplot(ax=ax, x=x, y=v, s=2, alpha=0.15, color=EYE_COLORS[eye])
        slope, _ = fit_line(ax, x, v, color="k")
        tau = -1 / slope if slope < 0 else np.nan

        ax.set_title(f"{eye} {title}  slope={slope:+.3f}  tau={tau:.1f}s")
        ax.set_xlabel(POS_LABEL)
        ax.set_ylabel("eye velocity (deg/s)")

    fig.suptitle(f"{eye} phase plane", y=1.02)


# %% 2. drift velocity vs eye position (PRIMARY MEASURE)
# Averaging many frames per position bin removes the single-frame noise that swamps cell 1.

fig, ax = plt.subplots(figsize=(3.5, 2.5))

for group, title in zip(groups, titles):

    if not group:
        continue

    centers, means, sems, counts = drift_by_position(
        group, EYES, pos_bins, pad_post, pad_pre, vel_ceiling, flip_eye, head_rot_thresh=head_rot, head_trans_thresh=head_trans, axis=axis)

    ok = np.isfinite(means)
    ax.errorbar(centers[ok], means[ok], yerr=sems[ok], marker="o", ms=3, lw=1,
                capsize=2, label=title)

    slope, _ = np.polyfit(centers[ok], means[ok], 1, w=np.sqrt(counts[ok]))
    tau = -1 / slope if slope < 0 else np.nan
    print(f"\n{title}  slope={slope:+.4f}/s  tau={tau:.1f}s")
    for c, m, s, n in zip(centers, means, sems, counts):
        print(f"   pos {c:+6.1f} deg  n={n:7d}  mean={m:+7.3f}  sem={s:6.3f}")

ax.axhline(0, color="0.8", lw=0.5)
ax.axvline(0, color="0.8", lw=0.5)
ax.set_xlabel(POS_LABEL)
ax.set_ylabel("drift velocity (deg/s)")
ax.legend(fontsize=5)
sns.despine(fig)


# %% 3. centripetal vs centrifugal drift
# Centripetal = moving toward center (sign of velocity opposite sign of position).
# A leaky integrator is centripetally biased; a perfect one sits at 0.5.

fig, ax = plt.subplots(figsize=(3, 2))
fracs, labels = [], []

for group, title in zip(groups, titles):

    if not group:
        continue

    xs, vs = [], []
    for R in group:
        for eye in EYES:
            x, v, _ = drift_frames(R, eye, pad_post, pad_pre, vel_ceiling, flip_eye, head_rot, head_trans, axis)
            xs.append(x)
            vs.append(v)
    x = np.concatenate(xs)
    v = np.concatenate(vs)

    ecc = np.abs(x) > 1.0                      # ignore frames near center, sign is noise
    centripetal = np.sign(v) != np.sign(x)
    frac = centripetal[ecc].mean()
    fracs.append(frac)
    labels.append(title)

    toward = np.abs(v[ecc & centripetal]).mean()
    away = np.abs(v[ecc & ~centripetal]).mean()
    print(f"{title:10s} centripetal={frac:.3f}  |v| toward={toward:.2f}  away={away:.2f}"
          f"  n={ecc.sum()}")

sns.barplot(ax=ax, x=labels, y=fracs)
ax.axhline(0.5, color="k", ls="--", lw=0.5)
ax.set_ylabel("fraction centripetal")
ax.set_ylim(0.4, 0.65)
ax.tick_params(axis="x", rotation=45)
sns.despine(fig)
fig.tight_layout()


# %% 4. per-run slope distribution (SECONDARY)
# Velocity vs position fit WITHIN each saccade-free run. Kept to show run-to-run
# variability, NOT to estimate tau. Cell 2 is the measure to trust.

fig, ax = plt.subplots(figsize=(3.5, 2.5))

for group, title in zip(groups, titles):

    if not group:
        continue

    slopes = []
    for R in group:
        for eye in EYES:
            x, v, m = drift_frames(R, eye, pad_post, pad_pre, vel_ceiling, flip_eye, head_rot, head_trans, axis)
            xf = eye_signal(R, eye, axis, flip_eye)
            vf = eye_signal(R, eye, "v" + axis, flip_eye)
            for a, b in clean_runs(m, min_run):
                xx, vv = xf[a:b], vf[a:b]
                if xx.std() < 0.1:
                    continue
                slopes.append(np.polyfit(xx, vv, 1)[0])

    slopes = np.array(slopes)
    if len(slopes) < 10:
        print(f"{title:10s} only {len(slopes)} runs, skipped")
        continue

    sns.histplot(ax=ax, x=np.clip(slopes, -5, 5), bins=50, element="step",
                 fill=False, stat="density", label=title)
    print(f"{title:10s} n_runs={len(slopes):5d}  median={np.median(slopes):+.3f}  "
          f"{100*(slopes < 0).mean():.0f}% negative")

ax.axvline(0, color="k", ls="--", lw=0.5)
ax.set_xlabel("per-run slope (1/s)")
ax.legend(fontsize=5)
sns.despine(fig)


# %% 5. per-run net drift, compared across EO bins, each side of neutral fit separately
# Net position change across each clean run averages out frame-to-frame velocity noise.
# One point per session x eye; EO bins are compared, not a continuous EO trend.
# Rows: runs on the + side (nasal / up) and the - side (temporal / down) of neutral. A leak can differ
# between them; on either side, drift toward neutral gives a negative slope.

run_len = 30     # frames, shortest run used here (gated runs are short: median ~8 frames)
min_runs = 10    # runs per session x eye x side
min_ecc = 1.0    # deg, runs closer to neutral than this are dropped

cols = ("slope", "centripetal", "abs_drift")
fig, axes = plt.subplots(len(SIDES), 3, figsize=(7.5, 2 * len(SIDES)), squeeze=False)
vals = {(side, c): [[] for _ in groups] for side in SIDES for c in cols}

for i, (group, title) in enumerate(zip(groups, titles)):

    n_runs = {side: 0 for side in SIDES}

    for R in group:
        for eye in EYES:
            x, _, m = drift_frames(R, eye, pad_post, pad_pre, vel_ceiling, flip_eye, head_rot, head_trans, axis)
            if not len(x):
                continue
            xf = eye_signal(R, eye, axis, flip_eye)

            xm, vn = [], []
            for a, b in clean_runs(m, run_len):
                xm.append(xf[a:b].mean())
                vn.append((xf[b - 1] - xf[a]) / ((b - a - 1) / FS))
            xm, vn = np.array(xm), np.array(vn)

            for r, side in enumerate(SIDES):
                keep = xm > min_ecc if r == 0 else xm < -min_ecc
                if keep.sum() < min_runs:
                    continue
                n_runs[side] += keep.sum()

                s = dict(slope=np.polyfit(xm[keep], vn[keep], 1)[0],
                         centripetal=(np.sign(vn[keep]) != np.sign(xm[keep])).mean(),
                         abs_drift=np.median(np.abs(vn[keep])))
                for ax, c in zip(axes[r], cols):
                    vals[side, c][i].append(s[c])
                    ax.plot(i + (-0.1 if eye == "LE" else 0.1), s[c], "o", ms=3, alpha=0.6,
                            color=EYE_COLORS[eye])

    for r, side in enumerate(SIDES):
        for ax, c in zip(axes[r], cols):
            if vals[side, c][i]:
                ax.plot(i, np.median(vals[side, c][i]), "_", ms=14, mew=2, color="k")
        print(f"{title:10s} {side:9s} n_sesh_eye={len(vals[side, 'slope'][i]):3d}  n_runs={n_runs[side]:6d}  "
              + "  ".join(f"{c}={np.median(vals[side, c][i]):+.3f}" for c in cols if vals[side, c][i]))

for r, side in enumerate(SIDES):
    for ax, lbl in zip(axes[r], ("slope (1/s)", "fraction centripetal", "median |net drift| (deg/s)")):
        ax.set_xticks(range(len(titles)), titles)
        ax.set_ylabel(f"{side}: {lbl}")
    axes[r, 0].axhline(0, color="k", ls="--", lw=0.5)
    axes[r, 1].axhline(0.5, color="k", ls="--", lw=0.5)
sns.despine(fig)
fig.tight_layout()

for side in SIDES:
    for c in cols:
        v = [np.array(g) for g in vals[side, c] if len(g)]
        if len(v) > 2:
            print(f"{side:9s} {c:12s} Kruskal p={kruskal(*v)[1]:.3g}  "
                  f"youngest-vs-oldest MWU p={mwu(v[0], v[-1])[1]:.3g}")
