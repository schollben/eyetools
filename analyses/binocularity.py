# %% main script to run data loading, cleaning, and saccade extraction for a session
#
# binocularity: LE vs RE horizontal position and velocity, inside vs outside eye saccades
#
# main init
# Set your paths in local_config.py (copy local_config.py.example to get started): cd /Users/benjaminscholl/Documents/eyetools/
import sys
sys.path.insert(0, "")  # ensure cwd is on path so local_config.py is found
import local_config  # type: ignore
sys.path.insert(0, local_config.EYETOOLS_ROOT)
import pickle

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from analyses.helper_functions import (NORMAL_IDS, DELAYED_IDS, delayed_groups, EO_BINS, AGE_COLORS,
                                       eo_groups, conjugate_samples, eye_signal, set_style, save_fig)
set_style()

# LOAD SAVED DATA
with open("./analyses/results.pkl", "rb") as f:
    Results = pickle.load(f)

# SETTINGS
SAVE_FIGS = False                    # True: save figures to ./figures/
compare_delayed = False              # True: normal EO 8-20 vs. all delayed sessions
fig_tag = " delayed" if compare_delayed else ""   # appended to saved figure names
exclude_sessions = True              # True: drop EXCLUDE sessions
EXCLUDE = ((757, 2), (757, 3))       # (id, EO): LE horizontal tracking jitter, RE untracked

if exclude_sessions:
    Results = [R for R in Results if (R.id, R.eo) not in EXCLUDE]

# OTHER SETTINGS
flip_eye = "RE"          # common conjugate frame (only sets a global sign for LE vs RE)
peak_only = False         # True: saccade panels use one frame per saccade (its peak), both eyes' events
max_pts = 20000          # frames drawn per panel (random subset; r uses all frames)
lims = dict(position=30, velocity=300)   # deg, deg/s: symmetric axis limits

if compare_delayed:
    groups, titles = delayed_groups(Results, normal_ids=NORMAL_IDS, delayed_ids=DELAYED_IDS)
    GROUP_COLORS = ["#222222", "#d62728"]
else:
    groups, titles = eo_groups(Results, pool_by_eo=True, eo_bins=EO_BINS, normal_ids=NORMAL_IDS)
    GROUP_COLORS = AGE_COLORS

for group, title in zip(groups, titles):
    print(f"{title}: {len(group)} sessions, {len(set(R.id for R in group))} animals")


# %% LE vs RE scatter: position / velocity x saccade / outside-saccade frames, one row per group
# METHODS: per frame, horizontal LE vs RE (flip_eye frame), pooled over a group's sessions.
# Saccade frames = [onset, peak] of any eye saccade in either eye (saccade_frames); outside =
# non_saccade_mask. peak_only: saccade panels instead take LE and RE at each saccade's peak
# frame (events from either eye; a saccade seen in both eyes contributes twice). r = Pearson over all pooled frames (descriptive only, frames not independent).

rng = np.random.default_rng(0)
for signal in ("position", "velocity"):
    for sacc in ("saccade", "non_saccade"):
        fig, axes = plt.subplots(1, len(groups), figsize=(2.2 * len(groups), 2.4), squeeze=False)
        for ax, group, title, c in zip(axes[0], groups, titles, GROUP_COLORS):
            if sacc == "saccade" and peak_only:
                key = "x" if signal == "position" else "vx"
                xs, ys = [], []
                for R in group:
                    pk = np.concatenate([R.df_LE["peak"].to_numpy(), R.df_RE["peak"].to_numpy()]).astype(int)
                    xs.append(eye_signal(R, "LE", key, flip_eye)[pk])
                    ys.append(eye_signal(R, "RE", key, flip_eye)[pk])
                x, y = np.concatenate(xs), np.concatenate(ys)
                ok = np.isfinite(x) & np.isfinite(y)
                x, y = x[ok], y[ok]
            else:
                x, y = conjugate_samples(group, data_mode="continuous", signal=signal, flip_eye=flip_eye,
                                         frame_sacc=sacc)
            if len(x) < 2:
                ax.set_title(title, fontsize=6, color=c)
                continue
            r = np.corrcoef(x, y)[0, 1]
            i = rng.choice(len(x), min(max_pts, len(x)), replace=False)
            ax.scatter(x[i], y[i], s=1, alpha=0.2, facecolor="white", edgecolor=c)

            lim = lims[signal]
            ax.plot([-lim, lim], [-lim, lim], color="0.8", lw=0.5)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_aspect("equal")
            unit = "deg" if signal == "position" else "deg/s"
            ax.set_xlabel(f"LE {signal} ({unit})")
            ax.set_ylabel(f"RE {signal} ({unit})")
            ax.set_title(f"{title}  n={len(x)}  r={r:+.2f}", fontsize=6, color=c)
            print(f"{signal:8s} {sacc:11s} {title:15s} n={len(x):7d}  r={r:+.3f}")

        fig.suptitle(f"LE vs RE {signal}, {'saccade' if sacc == 'saccade' else 'outside saccade'} frames", fontsize=7)
        sns.despine(fig)
        fig.tight_layout()

        if SAVE_FIGS:
            save_fig(fig, f"binocularity LE vs RE {signal} {sacc}" + fig_tag)
