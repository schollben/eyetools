# %% Figure 2: saccade dynamics across EO groups (panels A-G, each saved as its own figure)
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
from analyses.helper_functions import (NORMAL_IDS, FERRET_COLORS, EO_BINS, FS, eo_groups, logamp_logvel,
                                       pooled_intervals, event_traces, set_style, save_fig)
set_style()

with open("./analyses/results.pkl", "rb") as f:
    Results = pickle.load(f)

# SETTINGS
SAVE_FIGS = True                     # figures + stats file; off until the EO groups are settled
eo_bins = EO_BINS                     # EO groups to compare, e.g. [(0, 2), (3, 4), (5, 8), (9, 20)]
EXCLUDE = ((757, 2), (757, 3))        # (id, EO): LE horizontal tracking jitter, RE untracked
Results = [R for R in Results if (R.id, R.eo) not in EXCLUDE]

min_n = 5                             # min saccades per session (fits, bin medians, traces)
min_sess = 5                          # min sessions per amplitude bin for a trace line
pre, post = 12, 49                    # frames: -100 to +400 ms from onset
amp_bins = [0, 4, 8, 12, 20, 45]      # amplitude bins (deg) for the onset traces (A, B)
pkv_bin = (8, 12)                     # fixed amplitude range (deg) for peak velocity (D)

# METHODS: window rate = saccade onsets on tracked frames / tracked time, in non-overlapping 10 s windows with
# the eye tracked >= 80% of frames; per eye, pooled over sessions.
win_sec, min_tracked = 10, 0.8
rate_bins = np.arange(0, 8.01, 0.5)


def window_rates(R):
    out, w = [], int(win_sec * FS)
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


WR = {id(R): window_rates(R) for R in Results}   # window rates per session (both eyes), keyed by object id

groups, titles = eo_groups(Results, pool_by_eo=True, eo_bins=eo_bins, normal_ids=NORMAL_IDS)
GROUP_COLORS = sns.color_palette("Greys", len(groups) + 1)[1:]   # works for any number of groups
fig_tag = f" ({len(groups)} EO groups)"

stats_lines = []


def report(s=""):
    """Print a stats line and keep it for the stats text file."""
    print(s)
    stats_lines.append(s)


def save(fig, name):
    if SAVE_FIGS:
        save_fig(fig, f"fig2{name}{fig_tag}")


def tick_ylim(ax, lo=None, hi=None):
    """Y limits on the first and last tick, so both ends of the axis are labeled."""
    lo0, hi0 = ax.get_ylim()
    ticks = MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]).tick_values(lo0 if lo is None else lo, hi0 if hi is None else hi)
    ax.set_yticks(ticks)
    ax.set_ylim(ticks[0], ticks[-1])


report(f"Figure 2 stats. EO groups: {', '.join(titles)}")
for group, title in zip(groups, titles):
    n_sacc = sum(len(R.df_LE) + len(R.df_RE) for R in group)
    report(f"{title}: {len(group)} sessions, {len(set(R.id for R in group))} animals, {n_sacc} saccades")


# %% per-session table, then per-animal table (sessions of one animal in one group averaged)
# METHODS: per session: median amplitude, saccade rate (median of 10 s window rates), median ISI (peak -> next onset,
# NaN-free gaps), main-sequence OLS slope (log10 pkv on log10 amp), and median peak velocity within
# the fixed amplitude range (sessions with >= min_n saccades in the bin). Both eyes pooled.
rows = []
for gi, (group, title) in enumerate(zip(groups, titles)):
    for R in group:
        x, y = logamp_logvel([R])
        if len(x) < min_n:
            continue
        isi = pooled_intervals([R], "eye")
        wr = WR[id(R)]
        row = dict(id=R.id, eo=R.eo, group=title, gi=gi, slope=np.polyfit(x, y, 1)[0],
                   med_amp=np.median(10 ** x), rate=np.median(wr) if len(wr) else np.nan,
                   med_isi=np.median(isi) if len(isi) else np.nan)
        v = 10 ** y[(10 ** x >= pkv_bin[0]) & (10 ** x < pkv_bin[1])]
        row["pkv"] = np.median(v) if len(v) >= min_n else np.nan
        rows.append(row)
S = pd.DataFrame(rows)
A = S.groupby(["id", "group", "gi"], as_index=False).mean(numeric_only=True).sort_values(["id", "gi"])

LABELS = dict(med_amp="median amplitude (deg)", rate="saccade rate (Hz)", med_isi="median ISI (ms)",
              slope="main sequence slope", pkv=f"peak velocity, {pkv_bin[0]}-{pkv_bin[1]}° (deg/s)")

# METHODS: group effect on per-animal values: linear mixed model, measure ~ C(group) with a random
# intercept per animal; p = likelihood-ratio test vs intercept-only (ML fits, chi2, df = groups - 1),
# Holm-corrected within each family. Linear trend (measure ~ group index) reported alongside.
families = dict(kinematics=["pkv", "slope"], summaries=["med_amp", "rate", "med_isi"])


def lmm_lr(d, col, fixed):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # few animals: convergence warnings are routine
        full = smf.mixedlm(f"{col} ~ {fixed}", d, groups=d["id"]).fit(reml=False)
        null = smf.mixedlm(f"{col} ~ 1", d, groups=d["id"]).fit(reml=False)
    return full, chi2.sf(2 * (full.llf - null.llf), len(full.fe_params) - 1)


report("\n=== group comparisons on per-animal values (LMM, animal random intercept) ===")
for fam, cols in families.items():
    report(f"--- {fam}")
    res = []
    for col in cols:
        d = A.dropna(subset=[col])
        _, p_grp = lmm_lr(d, col, "C(gi)")
        trend, p_tr = lmm_lr(d, col, "gi")
        res.append((col, d, p_grp, trend.params["gi"], p_tr))
    p_grp_h = multipletests([r[2] for r in res], method="holm")[1]
    p_tr_h = multipletests([r[4] for r in res], method="holm")[1]
    for (col, d, _, b, _), pg, pt in zip(res, p_grp_h, p_tr_h):
        desc = "  ".join(f"{t}: {d[col][d.group == t].mean():.3g} ± {d[col][d.group == t].std():.2g} "
                         f"(n={d[col][d.group == t].notna().sum()})" for t in titles)
        report(f"{LABELS[col]}")
        report(f"    {desc}   (mean ± SD over animals)")
        report(f"    group effect LR p={pg:.3g}; linear trend β={b:+.3g}/group, p={pt:.3g} (Holm)")


# %% A, B: onset-aligned displacement and speed per amplitude bin, per group
# METHODS: eye-in-head saccades, all onsets.
# Traces averaged within session first (>= min_n saccades in the bin), lines need >= min_sess sessions;
# band = mean ± SEM across sessions. n = total saccades.
t_ms = np.arange(-pre, post) / FS * 1000
bin_colors = sns.color_palette("viridis", len(amp_bins) - 1)

for panel, kind in (("A", "displacement"), ("B", "speed")):
    w = (t_ms >= -50) & (t_ms <= 200) if kind == "speed" else np.ones(len(t_ms), bool)
    fig, axes = plt.subplots(1, len(groups), figsize=(2 * len(groups), 2), squeeze=False)
    axes = axes.flatten()
    for ax, group, title in zip(axes, groups, titles):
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
            m, se = arr.mean(axis=0), arr.std(axis=0, ddof=1) / np.sqrt(len(arr))
            ax.plot(t_ms[w], m[w], lw=1, color=c, label=f"{lo}-{hi}° (n={n_sacc})")
            ax.fill_between(t_ms[w], (m - se)[w], (m + se)[w], alpha=0.25, color=c, lw=0)
        ax.set_title(title)
        ax.set_xlabel("time from onset (ms)")
        ax.set_ylabel("speed (deg/s)" if kind == "speed" else "displacement (deg)")
        ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.4), frameon=False)
    ymax = max(ax.get_ylim()[1] for ax in axes[:len(groups)])
    for ax in axes[:len(groups)]:
        ax.set_xlim((-50, 200) if kind == "speed" else (t_ms[0], t_ms[-1]))
        tick_ylim(ax, 0, ymax)
    sns.despine(fig)
    save(fig, f"{panel} {kind}")


# %% C: main-sequence density (log-log), per group; title = median per-session slope
lx_all, ly_all = logamp_logvel([R for group in groups for R in group])
amp_lim = (10 ** np.percentile(lx_all, 0.1), 10 ** np.percentile(lx_all, 99.5))
vel_ticks = [20, 50, 100, 200, 500, 1000]
vel_lim = (20, min(t for t in vel_ticks if t >= 10 ** np.percentile(ly_all, 99.5)))   # ends on labeled ticks
xy_bins = (np.arange(-1.0, 2.01, 0.05), np.arange(1.0, 3.51, 0.05))   # log10 deg, log10 deg/s
levels = np.arange(0.1, 1.01, 0.1)
levels[-1] = 1 + 1e-9   # include the peak bin itself

fig, axes = plt.subplots(1, len(groups), figsize=(2 * len(groups), 2), squeeze=False)
axes = axes.flatten()
for i, (ax, group, title) in enumerate(zip(axes, groups, titles)):
    x, y = logamp_logvel(group)
    H = gaussian_filter(np.histogram2d(x, y, bins=xy_bins)[0].T, 1)
    H /= H.max()
    cs = ax.contourf(10 ** ((xy_bins[0][:-1] + xy_bins[0][1:]) / 2), 10 ** ((xy_bins[1][:-1] + xy_bins[1][1:]) / 2),
                     H, levels=levels, cmap="Greens")
    s_med = S.slope[S.group == title].median()
    ax.set_title(f"{title}\nslope {s_med:.2f}", color=GROUP_COLORS[i])
    ax.set(xscale="log", yscale="log", xlim=amp_lim, ylim=vel_lim, xlabel="amplitude (deg)", ylabel="peak velocity (deg/s)")
    ax.minorticks_off()
    ax.set_xticks([t for t in [0.2, 0.5, 1, 2, 5, 10, 20] if amp_lim[0] <= t <= amp_lim[1]],
                  [str(t) for t in [0.2, 0.5, 1, 2, 5, 10, 20] if amp_lim[0] <= t <= amp_lim[1]])
fig.colorbar(cs, cax=ax.inset_axes([1.05, 0, 0.05, 1]), label="relative density (peak = 1)")
sns.despine(fig)
fig.tight_layout()
save(fig, "C main sequence density")


# %% D, G: per-animal values by group; one line per animal across groups, black = mean ± SEM over animals

YLIMS = dict(slope=(0.7, 1.0))   # fixed y limits; other measures snap to the data range


def animal_lines(ax, col):
    for fid, g in A.dropna(subset=[col]).groupby("id"):
        ax.plot(g.gi, g[col], marker="o", mfc="w", ms=3, lw=0.8, color=FERRET_COLORS[fid], label=f"F{fid}")
    d = A.dropna(subset=[col]).groupby("gi")[col]
    ax.errorbar(d.mean().index + 0.15, d.mean(), yerr=d.sem(), fmt="o", ms=4, capsize=3, color="k")
    ax.set_xticks(range(len(titles)), titles, rotation=30)
    ax.set_xlim(-0.5, len(titles) - 0.5)
    ax.set_ylabel(LABELS[col])
    tick_ylim(ax, *YLIMS.get(col, (None, None)))


for panel, col in (("D", "pkv"), ("D", "slope"), ("G", "med_amp"), ("G", "rate"), ("G", "med_isi")):
    fig, ax = plt.subplots(figsize=(2.4, 2.4))
    animal_lines(ax, col)
    ax.legend(fontsize=5, loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    sns.despine(fig)
    fig.tight_layout()
    save(fig, f"{panel} {col}")


# %% E, F: amplitude and ISI distributions (pooled saccades, both eyes); tests are on animal values (G)
# METHODS: ISIs are whole frames; log-spaced bins 50 ms - 5 s with edges on half frames.
isi_bins = (np.unique(np.round(np.logspace(np.log10(50), np.log10(5000), 20) * FS / 1000)) - 0.5) * 1000 / FS

fig_e, ax_e = plt.subplots(figsize=(3, 2.2))
fig_f, ax_f = plt.subplots(figsize=(3, 2.2))
fig_r, ax_r = plt.subplots(figsize=(3, 2.2))
amp_pool = []
for i, (group, title) in enumerate(zip(groups, titles)):
    x, _ = logamp_logvel(group)
    amp_pool.append(x)
    sns.histplot(ax=ax_e, x=10 ** x, log_scale=True, bins=80, element="step", fill=False, stat="density", color=GROUP_COLORS[i], label=title)
    sns.histplot(ax=ax_f, x=pooled_intervals(group, "eye"), bins=isi_bins, element="step", fill=False,
                 stat="probability", color=GROUP_COLORS[i], label=title)
    sns.histplot(ax=ax_r, x=np.concatenate([WR[id(R)] for R in group]), bins=rate_bins, element="step", fill=False,
                 stat="probability", color=GROUP_COLORS[i], label=title)
ax_e.set_xlim(10 ** np.percentile(np.concatenate(amp_pool), [0.1, 99.5]))
ax_e.set_xlabel("amplitude (deg)")
ax_f.set_xscale("log")
ax_f.set_xlabel("inter-saccade interval (ms)")
ax_r.set_xlabel(f"saccade rate (Hz, {win_sec} s windows)")
for fig, ax, name in ((fig_e, ax_e, "E amplitude distribution"), (fig_f, ax_f, "F ISI distribution"),
                      (fig_r, ax_r, "F rate distribution")):
    ax.legend(fontsize=6, frameon=False)
    tick_ylim(ax, 0)
    sns.despine(fig)
    fig.tight_layout()
    save(fig, name)


# %% stats file
if SAVE_FIGS and SAVELOC is not None:
    (SAVELOC / f"fig2 stats{fig_tag}.txt").write_text("\n".join(stats_lines) + "\n")
