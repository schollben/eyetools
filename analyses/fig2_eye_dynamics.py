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
from matplotlib.ticker import MaxNLocator, LogLocator, NullFormatter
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


def n_str(n_ev, unit, ids):
    """Sample hierarchy 'N events / N sessions / N animals'; ids = animal id of each session."""
    ids = list(ids)
    return f"{n_ev:.0f} {unit} / {len(ids)} sessions / {len(set(ids))} animals"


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
report(f"excluded sessions: {', '.join(f'F{i} EO{e}' for i, e in EXCLUDE)} (LE horizontal tracking jitter, RE untracked)")
for group, title in zip(groups, titles):
    n_sacc = sum(len(R.df_LE) + len(R.df_RE) for R in group)
    n_win_all = sum(len(getattr(R, f"{eye}_x")) // int(win_sec * FS) for R in group for eye in ("LE", "RE"))
    report(f"{title}: {n_str(n_sacc, 'saccades', [R.id for R in group])}; {sum(len(WR[id(R)]) for R in group)} of "
           f"{n_win_all} {win_sec} s eye windows used (rest < {100 * min_tracked:.0f}% tracked)")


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
                   med_isi=np.median(isi) if len(isi) else np.nan, n_sacc=len(x), n_win=len(wr), n_isi=len(isi))
        v = 10 ** y[(10 ** x >= pkv_bin[0]) & (10 ** x < pkv_bin[1])]
        row["pkv"] = np.median(v) if len(v) >= min_n else np.nan
        row["n_pkv"] = len(v)
        rows.append(row)
S = pd.DataFrame(rows)
A = S.groupby(["id", "group", "gi"], as_index=False).mean(numeric_only=True).sort_values(["id", "gi"])
for gi, (group, title) in enumerate(zip(groups, titles)):
    if len(group) > (S.gi == gi).sum():
        report(f"{title}: sessions dropped from per-session values: {len(group) - (S.gi == gi).sum()} (< {min_n} saccades)")

LABELS = dict(med_amp="median amplitude (deg)", rate="saccade rate (Hz)", med_isi="median ISI (ms)",
              slope="main sequence slope", pkv=f"peak velocity, {pkv_bin[0]}-{pkv_bin[1]}° (deg/s)")
# events behind each per-session value, and why a session's value is NaN (dropped)
NEV = dict(pkv=("n_pkv", "saccades", f"< {min_n} saccades in {pkv_bin[0]}-{pkv_bin[1]}°"),
           slope=("n_sacc", "saccades", ""), med_amp=("n_sacc", "saccades", ""),
           rate=("n_win", f"{win_sec} s windows", f"no {win_sec} s window >= {100 * min_tracked:.0f}% tracked"),
           med_isi=("n_isi", "ISIs", "no NaN-free ISI"))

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
        n_col, unit, why = NEV[col]
        s = S[S[col].notna()]
        report(f"{LABELS[col]}   (mean ± SD over animals)")
        for gi, t in enumerate(titles):
            k = ((S.gi == gi) & S[col].isna()).sum()
            report(f"    {t}: {d[col][d.group == t].mean():.3g} ± {d[col][d.group == t].std():.2g}   "
                   f"({n_str(s[n_col][s.gi == gi].sum(), unit, s.id[s.gi == gi])}"
                   + (f"; sessions dropped: {k} ({why})" if k else "") + ")")
        report(f"    LMM on {len(d)} animal x group values (mean of each animal's sessions in a group), "
               f"from {n_str(s[n_col].sum(), unit, s.id)}")
        report(f"    group effect LR p={pg:.3g}; linear trend β={b:+.3g}/group, p={pt:.3g} (Holm)")


# %% A, B (old layout, replaced by the row-of-4 build below)
# # METHODS: eye-in-head saccades, all onsets.
# # Traces averaged within session first (>= min_n saccades in the bin), lines need >= min_sess sessions;
# # band = mean ± SEM across sessions. n = total saccades.
# t_ms = np.arange(-pre, post) / FS * 1000
# bin_colors = sns.color_palette("viridis", len(amp_bins) - 1)
# report(f"\n=== A, B: onset-aligned traces (NaN-free windows; sessions with >= {min_n} saccades in the bin; lines need "
#        f">= {min_sess} sessions) ===")

# for panel, kind in (("A", "displacement"), ("B", "speed")):
#     w = (t_ms >= -50) & (t_ms <= 200) if kind == "speed" else np.ones(len(t_ms), bool)
#     fig, axes = plt.subplots(1, len(groups), figsize=(2 * len(groups), 2), squeeze=False)
#     axes = axes.flatten()
#     for ax, group, title in zip(axes, groups, titles):
#         rep = []
#         for lo, hi, c in zip(amp_bins[:-1], amp_bins[1:], bin_colors):
#             sess, n_sacc, ids = [], 0, []
#             for R in group:
#                 traces, _ = event_traces(R, "eye", kind, lo, hi, "amplitude_deg", "all", pre, post)
#                 if len(traces) >= min_n:
#                     sess.append(np.mean(traces, axis=0))
#                     n_sacc += len(traces)
#                     ids.append(R.id)
#             rep.append(f"{lo}-{hi}°: {n_str(n_sacc, 'saccades', ids)}"
#                        + (f", sessions dropped: {len(group) - len(sess)} (< {min_n} saccades)" if len(group) > len(sess) else "")
#                        + (" (not drawn)" if len(sess) < min_sess else ""))
#             if len(sess) < min_sess:
#                 continue
#             arr = np.array(sess)
#             m, se = arr.mean(axis=0), arr.std(axis=0, ddof=1) / np.sqrt(len(arr))
#             ax.plot(t_ms[w], m[w], lw=1, color=c, label=f"{lo}-{hi}°: {n_sacc} / {len(ids)} / {len(set(ids))}")
#             ax.fill_between(t_ms[w], (m - se)[w], (m + se)[w], alpha=0.25, color=c, lw=0)
#         ax.set_title(title)
#         ax.set_xlabel("time from onset (ms)")
#         ax.set_ylabel("speed (deg/s)" if kind == "speed" else "displacement (deg)")
#         ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.4), frameon=False,
#                   title="saccades / sessions / animals", title_fontsize=6)
#         report(f"{panel} {kind}, {title}: " + "; ".join(rep))
#     ymax = max(ax.get_ylim()[1] for ax in axes[:len(groups)])
#     for ax in axes[:len(groups)]:
#         ax.set_xlim((-50, 200) if kind == "speed" else (t_ms[0], t_ms[-1]))
#         tick_ylim(ax, 0, ymax)
#     sns.despine(fig)
#     save(fig, f"{panel} {kind}")


# %% C (old layout, replaced by the 3-panel build below)
# lx_all, ly_all = logamp_logvel([R for group in groups for R in group])
# amp_lim = (10 ** np.percentile(lx_all, 0.1), 10 ** np.percentile(lx_all, 99.5))
# vel_ticks = [20, 50, 100, 200, 500, 1000]
# vel_lim = (20, min(t for t in vel_ticks if t >= 10 ** np.percentile(ly_all, 99.5)))   # ends on labeled ticks
# xy_bins = (np.arange(-1.0, 2.01, 0.05), np.arange(1.0, 3.51, 0.05))   # log10 deg, log10 deg/s
# levels = np.arange(0.1, 1.01, 0.1)
# levels[-1] = 1 + 1e-9   # include the peak bin itself

# fig, axes = plt.subplots(1, len(groups), figsize=(2 * len(groups), 2), squeeze=False)
# axes = axes.flatten()
# report("\n=== C: main-sequence density (pooled saccades, both eyes); title = median per-session slope ===")
# for i, (ax, group, title) in enumerate(zip(axes, groups, titles)):
#     x, y = logamp_logvel(group)
#     H = gaussian_filter(np.histogram2d(x, y, bins=xy_bins)[0].T, 1)
#     H /= H.max()
#     cs = ax.contourf(10 ** ((xy_bins[0][:-1] + xy_bins[0][1:]) / 2), 10 ** ((xy_bins[1][:-1] + xy_bins[1][1:]) / 2),
#                      H, levels=levels, cmap="Greens")
#     s_med = S.slope[S.group == title].median()
#     ax.set_title(f"{title}\nslope {s_med:.2f}", color=GROUP_COLORS[i])
#     n_c = n_str(len(x), "saccades", [R.id for R in group if len(logamp_logvel([R])[0])])
#     ax.text(0.97, 0.03, n_c, transform=ax.transAxes, ha="right", va="bottom", fontsize=5)
#     report(f"{title}: {n_c} ({sum(len(R.df_LE) + len(R.df_RE) for R in group) - len(x)} saccades with non-finite log "
#            f"amplitude / peak velocity dropped); slope = median over {(S.group == title).sum()} sessions / "
#            f"{S.id[S.group == title].nunique()} animals")
#     ax.set(xscale="log", yscale="log", xlim=amp_lim, ylim=vel_lim, xlabel="amplitude (deg)", ylabel="peak velocity (deg/s)")
#     ax.minorticks_off()
#     ax.set_xticks([t for t in [0.2, 0.5, 1, 2, 5, 10, 20] if amp_lim[0] <= t <= amp_lim[1]],
#                   [str(t) for t in [0.2, 0.5, 1, 2, 5, 10, 20] if amp_lim[0] <= t <= amp_lim[1]])
# fig.colorbar(cs, cax=ax.inset_axes([1.05, 0, 0.05, 1]), label="relative density (peak = 1)")
# sns.despine(fig)
# fig.tight_layout()
# save(fig, "C main sequence density")


# %% D, G: per-session values by group; open circles = sessions, black = mean ± SD over sessions

YLIMS = dict(slope=(0.7, 1.0))   # fixed y limits; other measures snap to the data range


def session_points(ax, col):
    for gi, c in enumerate(GROUP_COLORS):
        v = S.loc[S.gi == gi, col].dropna()
        ax.plot(np.full(len(v), gi - 0.15), v, "o", ms=2.5, mfc="w", color=c)
        ax.errorbar(gi + 0.15, v.mean(), yerr=v.std(), fmt="o", ms=4, capsize=3, color="k")
    ax.set_xticks(range(len(titles)), titles, rotation=30)
    ax.set_xlim(-0.5, len(titles) - 0.5)
    ax.set_ylabel(LABELS[col])
    tick_ylim(ax, *YLIMS.get(col, (None, None)))


for panel, col in (("D", "pkv"), ("G", "med_amp"), ("G", "rate"), ("G", "med_isi")):   # ("D", "slope"): in the 3-panel build
    fig, ax = plt.subplots(figsize=(2.4, 2.4))
    session_points(ax, col)
    sns.despine(fig)
    fig.tight_layout()
    save(fig, f"{panel} {col}")


# %% A, B (row of 4): displacement, then speed, per amplitude bin; first and last EO group
# METHODS: eye-in-head saccades, all onsets.
# Traces averaged within session first (>= min_n saccades in the bin), lines need >= min_sess sessions;
# band = mean ± SEM across sessions. n = total saccades.
t_ms = np.arange(-pre, post) / FS * 1000
bin_colors = sns.color_palette("viridis", len(amp_bins) - 1)
ends = [0, len(groups) - 1]
report(f"\n=== A, B: onset-aligned traces, {titles[0]} and {titles[-1]} (NaN-free windows; sessions with >= {min_n} "
       f"saccades in the bin; lines need >= {min_sess} sessions) ===")
fig, axes = plt.subplots(1, 4, figsize=(8, 3.2), layout="constrained")
for ax, (kind, gi) in zip(axes, [(k, gi) for k in ("displacement", "speed") for gi in ends]):
    w = (t_ms >= -50) & (t_ms <= 200) if kind == "speed" else np.ones(len(t_ms), bool)
    rep = []
    for lo, hi, c in zip(amp_bins[:-1], amp_bins[1:], bin_colors):
        sess, n_sacc, ids = [], 0, []
        for R in groups[gi]:
            traces, _ = event_traces(R, "eye", kind, lo, hi, "amplitude_deg", "all", pre, post)
            if len(traces) >= min_n:
                sess.append(np.mean(traces, axis=0))
                n_sacc += len(traces)
                ids.append(R.id)
        rep.append(f"{lo}-{hi}°: {n_str(n_sacc, 'saccades', ids)}"
                   + (f", sessions dropped: {len(groups[gi]) - len(sess)} (< {min_n} saccades)" if len(groups[gi]) > len(sess) else "")
                   + (" (not drawn)" if len(sess) < min_sess else ""))
        if len(sess) < min_sess:
            continue
        arr = np.array(sess)
        m, se = arr.mean(axis=0), arr.std(axis=0, ddof=1) / np.sqrt(len(arr))
        ax.plot(t_ms[w], m[w], lw=1, color=c, label=f"{lo}-{hi}°: {n_sacc} / {len(ids)} / {len(set(ids))}")
        ax.fill_between(t_ms[w], (m - se)[w], (m + se)[w], alpha=0.25, color=c, lw=0)
    ax.set_title(titles[gi])
    ax.set_xlabel("time from onset (ms)")
    ax.set_ylabel("speed (deg/s)" if kind == "speed" else "displacement (deg)")
    ax.set_xlim((-50, 200) if kind == "speed" else (t_ms[0], t_ms[-1]))
    ax.legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.4), frameon=False,
              title="saccades / sessions / animals", title_fontsize=6)
    report(f"{kind}, {titles[gi]}: " + "; ".join(rep))
for rows in (axes[:2], axes[2:]):
    ymax = max(ax.get_ylim()[1] for ax in rows)
    for ax in rows:
        tick_ylim(ax, 0, ymax)
sns.despine(fig)
save(fig, "AB traces")


# %% C (3 panels): main-sequence density (log-log), first and last EO group; per-session slopes, all groups
lx_all, ly_all = logamp_logvel([R for group in groups for R in group])
amp_lim = (10 ** np.percentile(lx_all, 0.1), 10 ** np.percentile(lx_all, 99.5))
vel_ticks = [20, 50, 100, 200, 500, 1000]
vel_lim = (20, min(t for t in vel_ticks if t >= 10 ** np.percentile(ly_all, 99.5)))   # ends on labeled ticks
xy_bins = (np.arange(-1.0, 2.01, 0.05), np.arange(1.0, 3.51, 0.05))   # log10 deg, log10 deg/s
levels = np.arange(0.1, 1.01, 0.1)
levels[-1] = 1 + 1e-9   # include the peak bin itself

fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.4), layout="constrained")
report(f"\n=== C: main-sequence density, {titles[0]} and {titles[-1]} (pooled saccades, both eyes) ===")
for ax, gi in zip(axes, ends):
    x, y = logamp_logvel(groups[gi])
    H = gaussian_filter(np.histogram2d(x, y, bins=xy_bins)[0].T, 1)
    H /= H.max()
    cs = ax.contourf(10 ** ((xy_bins[0][:-1] + xy_bins[0][1:]) / 2), 10 ** ((xy_bins[1][:-1] + xy_bins[1][1:]) / 2),
                     H, levels=levels, cmap="Greens")
    ax.set_title(titles[gi], color=GROUP_COLORS[gi])
    n_c = n_str(len(x), "saccades", [R.id for R in groups[gi] if len(logamp_logvel([R])[0])])
    ax.text(0.97, 0.03, n_c, transform=ax.transAxes, ha="right", va="bottom", fontsize=5)
    report(f"{titles[gi]}: {n_c} ({sum(len(R.df_LE) + len(R.df_RE) for R in groups[gi]) - len(x)} saccades with non-finite "
           f"log amplitude / peak velocity dropped)")
    ax.set(xscale="log", yscale="log", xlim=amp_lim, ylim=vel_lim, xlabel="amplitude (deg)")
    for axis in (ax.xaxis, ax.yaxis):   # labeled decades, unlabeled minor ticks at 2-9 x decade
        axis.set_major_locator(LogLocator(10))
        axis.set_minor_locator(LogLocator(10, subs=np.arange(2, 10)))
        axis.set_minor_formatter(NullFormatter())
axes[0].set_ylabel("peak velocity (deg/s)")
fig.colorbar(cs, ax=axes[:2], label="relative density (peak = 1)")
session_points(axes[2], "slope")
sns.despine(fig)
save(fig, "C main sequence + slope")


# %% E, F: amplitude and ISI distributions (pooled saccades, both eyes); tests are on animal values (G)
# METHODS: ISIs are whole frames; log-spaced bins 50 ms - 5 s with edges on half frames.
isi_bins = (np.unique(np.round(np.logspace(np.log10(50), np.log10(5000), 20) * FS / 1000)) - 0.5) * 1000 / FS

fig_e, ax_e = plt.subplots(figsize=(3, 2.2))
fig_f, ax_f = plt.subplots(figsize=(3, 2.2))
fig_r, ax_r = plt.subplots(figsize=(3, 2.2))
amp_pool = []
report("\n=== E, F: pooled distributions (both eyes; tests are on animal values) ===")
for i, (group, title) in enumerate(zip(groups, titles)):
    x, _ = logamp_logvel(group)
    amp_pool.append(x)
    n_amp = [len(logamp_logvel([R])[0]) for R in group]
    n_isi = [len(pooled_intervals([R], "eye")) for R in group]
    n_win = [len(WR[id(R)]) for R in group]
    n_pairs = sum(max(len(df) - 1, 0) for R in group for df in (R.df_LE, R.df_RE))
    report(f"{title}: amplitude {n_str(sum(n_amp), 'saccades', [R.id for R, k in zip(group, n_amp) if k])}; ISI "
           f"{n_str(sum(n_isi), 'ISIs', [R.id for R, k in zip(group, n_isi) if k])} (of {n_pairs} consecutive saccade "
           f"pairs; rest overlap or span a tracking gap); rate "
           f"{n_str(sum(n_win), f'{win_sec} s windows', [R.id for R, k in zip(group, n_win) if k])}")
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
