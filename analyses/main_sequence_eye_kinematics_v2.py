# %% main script to run data loading, cleaning, and saccade extraction for a session
#
# main init
# Set your paths in local_config.py (copy local_config.py.example to get started).
import sys
sys.path.insert(0, "")  # ensure cwd is on path so local_config.py is found
from setup_check import local_config
sys.path.insert(0, local_config.EYETOOLS_ROOT)
from utils import create_subplot_grid
import pickle
import warnings
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu as mwu, pearsonr, chi2
from scipy.ndimage import gaussian_filter
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import seaborn as sns
from analyses.helper_functions import (NORMAL_IDS, DELAYED_IDS, delayed_groups, EYE_COLOR, AGE_COLORS, FERRET_COLORS, EO_BINS, FS,
                                       eo_groups, logamp_logvel, pooled_intervals, session_rate, event_traces, eye_signal,
                                       set_style, plot_vs_eo, save_fig)
set_style()

# LOAD SAVED DATA
with open("./analyses/results.pkl", "rb") as f:
    Results = pickle.load(f)

# SETTINGS
SAVE_FIGS = True
compare_delayed = False               # True: normal EO 8-20 vs. all delayed sessions
fig_tag = " delayed" if compare_delayed else ""   # appended to saved figure names
exclude_sessions = True              # True: drop EXCLUDE sessions
EXCLUDE = ((757, 2), (757, 3))       # (id, EO): LE horizontal tracking jitter, RE untracked

if exclude_sessions:
    Results = [R for R in Results if (R.id, R.eo) not in EXCLUDE]

# OTHER SETTINGS 
min_n = 5                             # minimum number of saccades a session must have before it gets fitted
pre, post = 12, 49                    # frames: -100 to +400 ms from onset (saccade-onset traces)
amp_bins = [0, 4, 8, 12, 20, 45]      # amplitude bins (deg) for the saccade-onset traces
min_sess = 5                          # minimum sessions per amplitude bin for an onset-trace line

if compare_delayed:
    groups, titles = delayed_groups(Results, normal_ids=NORMAL_IDS, delayed_ids=DELAYED_IDS)
    GROUP_COLORS = ["#222222", "#d62728"]
else:
    groups, titles = eo_groups(Results, pool_by_eo=True, eo_bins=EO_BINS, normal_ids=NORMAL_IDS)
    GROUP_COLORS = AGE_COLORS

for group, title in zip(groups, titles):
    n_pts = sum(len(R.df_LE) + len(R.df_RE) for R in group)
    print(f"{title}: {len(group)} sessions, {len(set(R.id for R in group))} animals, {n_pts} saccades")


# %% per-session table + trends vs EO (sessions are the unit; one line per ferret)
# METHODS: per session, OLS fit of log10 peak velocity on log10 amplitude (both eyes pooled;
# sessions with >= min_n saccades). pkv10 = fitted peak velocity at 10 deg, an amplitude-matched
# velocity measure. med_amp / med_pkv = session medians.
# METHODS: rate = saccades / tracked-eye time (Hz), averaged over eyes (session_rate). med_isi =
# median gap from one saccade's position peak to the next onset (ms), NaN-free gaps only. All
# detected events are kept (extraction drop_close=False); velocity peaks < 8 frames apart merge.

rows = []
for gi, (group, title) in enumerate(zip(groups, titles)):
    for R in group:
        x, y = logamp_logvel([R])
        if len(x) < min_n:
            continue
        s_, b_ = np.polyfit(x, y, 1)

        isi = pooled_intervals([R], "eye")

        rows.append(dict(id=R.id, eo=R.eo, group=title, gi=gi, n=len(x), slope=s_, icpt=b_,
                         med_amp=np.median(10 ** x), med_pkv=np.median(10 ** y), pkv10=10 ** (s_ + b_),
                         rate=session_rate(R, "eye"),
                         med_isi=np.median(isi) if len(isi) else np.nan))
S = pd.DataFrame(rows)
families = dict(kinematics=["slope", "med_amp", "med_pkv", "pkv10"],
                timing=["rate", "med_isi"])
LABELS = dict(slope="main sequence slope", med_amp="median amplitude (deg)", med_pkv="median peak velocity (deg/s)",
              pkv10="peak velocity at 10° (deg/s)", rate="saccade rate (Hz)", med_isi="median ISI (ms)")

# METHODS: EO trend per ferret: Pearson r of session value vs EO, sessions treated as independent
# (ferrets with >= 3 sessions). Reported as the number of ferrets whose r has the sign of the global
# trend (r over all sessions pooled), and how many of those reach p < 0.05. Normal cohort only; in
# compare_delayed mode the only comparison is delayed vs oldest normal sessions (group model below).
# METHODS: global trend across EO groups: linear mixed model (LMM), measure ~ group index (EO bin
# 0, 1, 2; or oldest normal = 0, delayed = 1) as a linear fixed effect, random intercept per ferret.
# β = change per group step. p = likelihood-ratio test against the intercept-only model (both fit
# by ML), chi2 with 1 df, Holm-corrected within each family of measures (kinematics, timing).
group_stat = {}
for fam, cols in families.items():
    print(f"--- {fam}")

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
        print(f"{col:10s} {desc}  (mean ± SD over sessions)  {group_stat[col]}")
    if compare_delayed:   # per-ferret means (delayed ferrets have 2-3 sessions each)
        print(S.groupby(["group", "id"])[cols].mean().join(S.groupby(["group", "id"]).size().rename("n")).round(3).to_string())

    if not compare_delayed:
        fig, axes = plt.subplots(1, len(cols), figsize=(2.2 * len(cols), 2.4), squeeze=False)
        for ax, col in zip(axes[0], cols):
            plot_vs_eo(ax, S, col, color=None)
            ax.set_ylabel(LABELS[col])
            d = S.dropna(subset=[col])
            lo = 0 if col in ("rate", "med_isi") else d[col].min()   # y limits on whole tick steps
            step = np.diff(MaxNLocator(5, steps=[1, 2, 5, 10]).tick_values(lo, d[col].max())[:2])[0]
            lo, hi = np.floor(lo / step) * step, np.ceil(d[col].max() / step) * step
            ax.set_yticks(np.linspace(lo, hi, round((hi - lo) / step) + 1))
            ax.set_ylim(lo, hi)
            up = pearsonr(d.eo, d[col])[0] > 0
            fr = {fid: pearsonr(g.eo, g[col]) for fid, g in d.groupby("id") if len(g) >= 3}
            same = [fid for fid, (r, p) in fr.items() if (r > 0) == up]
            ax.set_title(f"{len(same)}/{len(fr)} ferrets {'↑' if up else '↓'} "
                         f"({sum(fr[fid][1] < 0.05 for fid in same)} with p<0.05)\n{group_stat[col]}", fontsize=6)
            print(f"{col:10s} " + "  ".join(f"F{fid} r={r:+.2f} p={p:.2g}" for fid, (r, p) in fr.items()))
        axes[0, 0].legend(fontsize=4)
        sns.despine(fig)
        fig.subplots_adjust(left=0.07, right=0.98, bottom=0.2, top=0.8, wspace=0.6)

        if SAVE_FIGS:
            save_fig(fig, f"per-session {fam} vs EO" + fig_tag)


# %% density plots: amplitude vs peak velocity (log-log) and amplitude vs onset-to-peak time
# METHODS: 2D histograms of pooled saccades (both eyes), smoothed with a 1-bin Gaussian
# (gaussian_filter, sigma 1). Contours = density relative to the group's peak bin (peak = 1), levels 0.1-1 in steps of 0.1. The lower
# edge of the velocity distribution is the detection threshold. Black line = group main sequence,
# the median slope and intercept of the per-session log-log fits. All panels share axes.

def density_contours(fig, ax, panels):
    """Filled contours of density relative to each group's peak bin (peak = 1)."""
    levels = np.arange(0.1, 1.01, 0.1)
    levels[-1] = 1 + 1e-9   # include the peak bin itself
    for ax_, xc_, yc_, H in panels:
        cs = ax_.contourf(xc_, yc_, H, levels=levels, cmap="Greens")
    cb = fig.colorbar(cs, cax=ax.inset_axes([1.05, 0, 0.05, 1]), label="relative density (peak = 1)")
    cb.set_ticks([0.2, 0.4, 0.6, 0.8, 1.0])


# shared log-log frame for the amplitude vs velocity figures (here and the per-session fits below)
lx_all, ly_all = logamp_logvel([R for group in groups for R in group])
amp_lim = (10 ** np.percentile(lx_all, 1), 10 ** np.percentile(lx_all, 99.5))
vel_lim = (30, 10 ** np.percentile(ly_all, 99.5))
amp_ticks, vel_ticks = [1, 2, 5, 10, 20], [50, 100, 200, 500]


def loglog_axes(ax):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.minorticks_off()
    ax.set_xticks([t for t in amp_ticks if amp_lim[0] <= t <= amp_lim[1]],
                  [str(t) for t in amp_ticks if amp_lim[0] <= t <= amp_lim[1]])
    ax.set_yticks([t for t in vel_ticks if vel_lim[0] <= t <= vel_lim[1]],
                  [str(t) for t in vel_ticks if vel_lim[0] <= t <= vel_lim[1]])
    ax.set_xlim(amp_lim)
    ax.set_ylim(vel_lim)
    ax.set_xlabel("amplitude (deg)")
    ax.set_ylabel("peak velocity (deg/s)")


xy_bins = (np.arange(-0.5, 2.01, 0.05), np.arange(1.0, 3.51, 0.05))   # log10 deg, log10 deg/s

fig, axes = create_subplot_grid(len(groups))
panels = []
for i, (ax, group, title) in enumerate(zip(axes, groups, titles)):

    if not group:
        ax.set_title(title)
        continue

    x, y = logamp_logvel(group)
    H = gaussian_filter(np.histogram2d(x, y, bins=xy_bins)[0].T, 1)
    H /= H.max()
    panels.append((ax, 10 ** ((xy_bins[0][:-1] + xy_bins[0][1:]) / 2), 10 ** ((xy_bins[1][:-1] + xy_bins[1][1:]) / 2), H))

    d = S[S.group == title]
    xl = np.log10(amp_lim)
    ax.plot(10 ** xl, 10 ** (d.slope.median() * xl + d.icpt.median()), color="k", lw=0.8)

    ax.set_title(f"{title}\nslope {d.slope.median():.2f}", color=GROUP_COLORS[i])
    loglog_axes(ax)

density_contours(fig, ax, panels)

if SAVE_FIGS:
    fig.tight_layout()
    save_fig(fig, "amplitude vs peak velocity" + fig_tag)

# amplitude vs onset-to-peak time (ms), eyes combined; 1-frame duration bins centred on frame counts
amp_all, dur_all = [], []
for group in groups:
    amp_all.append(np.concatenate([np.concatenate([R.df_LE["amplitude_deg"].to_numpy(),
                                                   R.df_RE["amplitude_deg"].to_numpy()]) for R in group]).astype(float)
                   if group else np.array([]))
    dur_all.append(np.concatenate([np.concatenate([(R.df_LE["peak"] - R.df_LE["onset"]).to_numpy(),
                                                   (R.df_RE["peak"] - R.df_RE["onset"]).to_numpy()]) for R in group]).astype(float) / FS * 1000
                   if group else np.array([]))
a_pool, d_pool = np.abs(np.concatenate(amp_all)), np.concatenate(dur_all)
ok = np.isfinite(a_pool) & np.isfinite(d_pool)
amp_max = np.ceil(np.percentile(a_pool[ok], 99.5) / 5) * 5
dur_max = np.ceil(np.percentile(d_pool[ok], 99.5) / 50) * 50
dur_bins = (np.arange(0, amp_max + 1, 1), (np.arange(0, dur_max * FS / 1000 + 2) - 0.5) * 1000 / FS)   # deg; ms

fig, axes = create_subplot_grid(len(groups))
panels = []
for i, (ax, group, title, amp, dur_ms) in enumerate(zip(axes, groups, titles, amp_all, dur_all)):

    if not group:
        ax.set_title(title)
        continue

    inds = np.isfinite(amp) & np.isfinite(dur_ms)
    H = gaussian_filter(np.histogram2d(np.abs(amp[inds]), dur_ms[inds], bins=dur_bins)[0].T, 1)
    H /= H.max()
    panels.append((ax, (dur_bins[0][:-1] + dur_bins[0][1:]) / 2, (dur_bins[1][:-1] + dur_bins[1][1:]) / 2, H))

    ax.set_title(title, color=GROUP_COLORS[i])
    ax.axis([0, amp_max, 0, dur_max])
    ax.set_xlabel("amplitude (deg)")
    ax.set_ylabel("onset to peak (ms)")
density_contours(fig, ax, panels)

if SAVE_FIGS:
    fig.tight_layout()
    save_fig(fig, "amplitude vs duration" + fig_tag)


# %% main sequence fits per EO bin (one line per session, coloured by ferret; same log-log frame as above)

fig, axes = create_subplot_grid(len(groups))
for ax, group, title in zip(axes, groups, titles):

    for R in group:
        x, y = logamp_logvel([R])
        if len(x) < min_n:
            continue
        slope, intercept = np.polyfit(x, y, 1)
        xl = np.log10(np.clip(np.percentile(10 ** x, [1, 99.5]), *amp_lim))   # session's own amplitude range
        ax.plot(10 ** xl, 10 ** (slope * xl + intercept), lw=0.6, alpha=0.6, color=FERRET_COLORS[R.id])

    ax.set_title(title)
    loglog_axes(ax)

axes[0].legend(handles=[plt.Line2D([], [], color=FERRET_COLORS[i], label=f"F{i}") for i in sorted(S.id.unique())],
               fontsize=4)
sns.despine(fig)

if SAVE_FIGS:
    fig.tight_layout()
    save_fig(fig, "amplitude vs velocity with fits" + fig_tag)

# slope summary: sessions (white-faced, ferret colour) + mean ± SD over sessions (descriptive);
# inference = mixed model in the per-session cell
rng = np.random.default_rng(0)   # horizontal jitter of session points


def session_dots(ax, col):
    for i, title in enumerate(titles):
        d = S[S.group == title].dropna(subset=[col])
        if not len(d):
            continue
        ax.scatter(i - 0.1 + rng.uniform(-0.07, 0.07, len(d)), d[col], s=9, facecolor="w",
                   edgecolor=[FERRET_COLORS[f] for f in d.id], lw=0.8, zorder=2)
        ax.errorbar(i + 0.15, d[col].mean(), yerr=d[col].std(), fmt="o", ms=5, capsize=3, color=GROUP_COLORS[i])
    ax.set_xticks(range(len(titles)), titles)
    ax.set_xlim(-0.5, len(titles) - 0.5)
    ax.set_ylabel(LABELS[col])
    ax.set_title(group_stat[col], fontsize=6)


fig, ax = plt.subplots(figsize=(3, 2))
session_dots(ax, "slope")
for title in titles:
    sl = S.slope[S.group == title]
    print(f"{title:16s} slope {sl.mean():.3f} ± {sl.std():.3f} (mean ± SD)  "
          f"n={len(sl)} sessions, {S.id[S.group == title].nunique()} ferrets")
ax.set(ylim=[0.7, 1.1])
sns.despine(fig)

if SAVE_FIGS:
    fig.tight_layout()
    save_fig(fig, "main sequence slopes" + fig_tag)

# same summary for amplitude, ISI, peak velocity, peak velocity at 10 deg
fig, axes = plt.subplots(1, 4, figsize=(12, 2))
for ax, col in zip(axes, ["med_amp", "med_isi", "med_pkv", "pkv10"]):
    session_dots(ax, col)
sns.despine(fig)

if SAVE_FIGS:
    fig.tight_layout()
    save_fig(fig, "session summaries" + fig_tag)


# %% marginal amplitude & velocity distributions per EO bin

fig, axes = plt.subplots(1, 2, figsize=(6, 2))
group_amp = []
group_vel = []
names = []
for i, (group, title) in enumerate(zip(groups, titles)):

    if not group:
        continue

    v1, v2 = logamp_logvel(group)
    group_amp.append(v1)
    group_vel.append(v2)
    names.append(title)

    sns.histplot(ax=axes[0], x=v1, bins=80, element="step", fill=False, stat="density",
                 label=title,
                 color=GROUP_COLORS[i])

    sns.histplot(ax=axes[1], x=v2, bins=80, element="step", fill=False, stat="density",
                 label=title,
                 color=GROUP_COLORS[i])

axes[0].set_xlabel("log10 amplitude (deg)")
axes[1].set_xlabel("log10 peak velocity (deg/s)")
axes[0].set_title(f"session medians\n{group_stat['med_amp']}", fontsize=6)
axes[1].set_title(f"session medians\n{group_stat['med_pkv']}", fontsize=6)
axes[0].set_xlim(np.percentile(np.concatenate(group_amp), [0.5, 99.5]))
axes[1].set_xlim(np.percentile(np.concatenate(group_vel), [0.5, 99.5]))
axes[1].legend(fontsize=6, loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
sns.despine(fig)

if SAVE_FIGS:
    fig.tight_layout()
    save_fig(fig, "distributions__amplitude and velocity" + fig_tag)

# METHODS: amplitude / peak velocity differences between groups are tested on session medians
# (med_amp, med_pkv) with the group mixed model in the per-session cell (ferret random intercept,
# LR test). Pooled-saccade tests are not used because saccades are not independent; rank-biserial
# r on pooled saccades is given as an effect size only (positive = later group larger).
for name, vals in [("amp", group_amp), ("vel", group_vel)]:
    for i in range(len(vals)):
        for j in range(i + 1, len(vals)):
            r = 1 - 2 * mwu(vals[i], vals[j]).statistic / (len(vals[i]) * len(vals[j]))
            print(f"{name}  {names[i]} vs {names[j]}  "
                  f"median {np.median(vals[i]):.3f} vs {np.median(vals[j]):.3f} log10  r={r:+.3f}")


# %% saccade rate and inter-saccade interval (ISI) distributions per group
# ISI = position peak of one saccade -> onset of the next, NaN-free gaps only (pooled_intervals).
# Test: session rate and session medians (med_isi) in the group-trend LMM, per-session cell.
# METHODS: ISIs are whole frames (8.3 ms at 120 Hz), so session medians fall on 8.3 ms steps.
# Histogram bins run 50 ms - 5 s, log-spaced, with edges on half frames so no bin splits a frame value.

win_sec, min_tracked = 10, 0.8   # rate windows: non-overlapping 10 s, eye tracked >= 80% of frames
# NOTE: window rates are shown as a distribution only; per-session/group plots keep S.rate (session median of
# window rates ~ S.rate). Possible new per-session measure: within-session rate variability (SD or CV over windows).


def window_rates(group):
    """Saccade rate (Hz) in non-overlapping windows, per eye, pooled over sessions.
    Rate = onsets on tracked frames / tracked time in the window."""
    out, w = [], int(win_sec * FS)
    for R in group:
        for eye, df in zip(("LE", "RE"), (R.df_LE, R.df_RE)):
            tracked = np.isfinite(np.asarray(getattr(R, f"{eye}_x"), float))
            ons = np.zeros(len(tracked), bool)
            ons[df["onset"].to_numpy().astype(int)] = True
            ons &= tracked
            for k in range(0, len(tracked) - w + 1, w):
                n_tr = tracked[k:k + w].sum()
                if n_tr >= min_tracked * w:
                    out.append(ons[k:k + w].sum() / (n_tr / FS))
    return np.array(out)


isi_bins = (np.unique(np.round(np.logspace(np.log10(50), np.log10(5000), 20) * FS / 1000)) - 0.5) * 1000 / FS

fig, (ax, ax_w, ax_r) = plt.subplots(1, 3, figsize=(9, 2))
rate_bins = np.arange(0, 8.01, 0.5)
for i, (group, title) in enumerate(zip(groups, titles)):

    if not group:
        continue

    isi = pooled_intervals(group, "eye")
    sns.histplot(ax=ax, x=isi, bins=isi_bins, element="step", fill=False, stat="probability",
                 color=GROUP_COLORS[i], label=title)
    wr = window_rates(group)
    sns.histplot(ax=ax_w, x=wr, bins=rate_bins, element="step", fill=False, stat="probability",
                 color=GROUP_COLORS[i])
    print(f"{title:16s} window rate median {np.median(wr):.2f} Hz, n={len(wr)} windows")

    m = S.med_isi[S.group == title]
    rt = S.rate[S.group == title]
    print(f"{title:16s} med_isi {m.mean():.0f} ± {m.std():.0f} ms (mean ± SD of session medians)  "
          f"rate {rt.mean():.2f} ± {rt.std():.2f} Hz (mean ± SD)  n={m.notna().sum()} sessions")

ax.set_xscale("log")
ax.set_xlabel("inter-saccade interval (ms)")
ax.set_title(f"session medians\n{group_stat['med_isi']}", fontsize=6)
ax.legend(fontsize=6)
ax_w.set_xlabel(f"saccade rate (Hz, {win_sec} s windows)")
session_dots(ax_r, "rate")
sns.despine(fig)

if SAVE_FIGS:
    fig.tight_layout()
    save_fig(fig, "inter-saccade intervals" + fig_tag)


# %% mean speed / displacement around saccade onset (panel per group, line per amplitude bin)
# METHODS: onset-aligned eye speed (sqrt(vx^2 + vy^2); shown -50 to +200 ms) and displacement from the
# onset position (shown -100 to +400 ms); saccades whose window
# contains NaN are dropped. Traces are averaged within each session first (sessions with >= min_n
# saccades in the bin; lines need >= min_sess sessions); band = mean ± SEM across sessions.
# n = total saccades in the line. All saccades are kept: the eye is often already moving before onset
# (eye counter-rotation during head movement and chained back-and-forth saccades), which sets the
# ~50 deg/s pre-onset baseline.

t_ms = np.arange(-pre, post) / FS * 1000
bin_colors = sns.color_palette("viridis", len(amp_bins) - 1)

for kind in ("speed", "displacement"):

    fig, axes = create_subplot_grid(len(groups))
    for ax, group, title in zip(axes, groups, titles):

        w = (t_ms >= -50) & (t_ms <= 200) if kind == "speed" else np.ones(len(t_ms), bool)
        for lo, hi, c in zip(amp_bins[:-1], amp_bins[1:], bin_colors):
            sess, n_sacc = [], 0
            for R in group:
                traces, _ = event_traces(R, "eye", kind, lo, hi, "amplitude_deg", "all", pre, post)
                if len(traces) >= min_n:
                    sess.append(np.mean(traces, axis=0))
                    n_sacc += len(traces)
            if len(sess) < min_sess:
                continue
            arr = np.array(sess)
            m = arr.mean(axis=0)
            se = arr.std(axis=0, ddof=1) / np.sqrt(len(arr))
            ax.plot(t_ms[w], m[w], lw=1, color=c, label=f"{lo}-{hi}° (n={n_sacc})")
            ax.fill_between(t_ms[w], (m - se)[w], (m + se)[w], alpha=0.25, color=c, lw=0)

        ax.set_title(title)
        ax.set_xlabel("time from onset (ms)")
        ax.set_ylabel("speed (deg/s)" if kind == "speed" else "displacement (deg)")
        ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.4), frameon=False)
    ymax = max(ax.get_ylim()[1] for ax in axes[:len(groups)])
    for ax in axes[:len(groups)]:
        ax.set_xlim((-50, 200) if kind == "speed" else (t_ms[0], t_ms[-1]))
        ax.set_ylim(0, ymax)
    sns.despine(fig)

    if SAVE_FIGS:   # no tight_layout: it shrinks the axes to fit the legends below them
        save_fig(fig, f"saccade-onset {kind}" + fig_tag)
