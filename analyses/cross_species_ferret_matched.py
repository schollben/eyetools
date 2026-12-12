"""Ferret eye-head metrics matched to the mouse reanalysis (Michaiel et al. 2020, ~/Documents/data/mouse_michaiel2020/mouse_analysis.py).
Per EO group (+ pooled), stationary and all epochs. Main detector = mouse threshold detector at 60 Hz; native 120 Hz
pipeline saccades are run through the same metrics for comparison.
Usage (from the eyetools root): python analyses/cross_species_ferret_matched.py [out_dir]
"""
import sys, os, json
sys.path.insert(0, "")
from setup_check import local_config
sys.path.insert(0, local_config.EYETOOLS_ROOT)
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from analyses.helper_functions import NORMAL_IDS, EO_BINS, eo_groups, unwrap_deg, eye_signal, running_mask

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/Documents/data/ferret_matched")
os.makedirs(OUT, exist_ok=True)
THR, STILL = 180., 15.
BINS = np.r_[0, 5, 10, 20, 40, 80, 160, 320, 640, np.inf]
STILL_T = (10, 15, 20, 30, 60)
N_SHUF = 200
C1, C2, GRAY, TXT = '#257de0', '#f47230', '#9a9a9a', '#191919'
EXCLUDE = ((757, 2), (757, 3), (402, 4))   # as fig3: LE tracking jitter / RE untracked, head-pose flips
speed_threshold, min_bout = 20, 30         # running_mask (mm/s, 120 Hz frames): stationary = not in a running bout
yaw_jump = 10                              # deg/frame: head-pose flip; head velocity NaN within 5 frames of one
STATES = ("stationary", "all")

with open("./analyses/results.pkl", "rb") as f:
    Results = pickle.load(f)
Results = [R for R in Results if (R.id, R.eo) not in EXCLUDE]
groups, titles = eo_groups(Results, pool_by_eo=True, eo_bins=EO_BINS, normal_ids=NORMAL_IDS)
groups, titles = groups + [[R for g in groups for R in g]], titles + ["pooled"]


def ds(x):
    """Block-average 120 Hz pairs -> 60 Hz (NaN if either frame is NaN)."""
    x = np.asarray(x, float)[:2 * (len(x) // 2)]
    return x.reshape(-1, 2).mean(1)


def detect(v, thr=THR, merge=2):
    """Mouse detector: onset = first frame of |v| > thr; runs starting <= merge frames after the last run's end are merged."""
    s = np.abs(np.nan_to_num(v)) > thr
    on = np.flatnonzero(s & ~np.r_[False, s[:-1]])
    off = np.flatnonzero(s & ~np.r_[s[1:], False])
    keep, last = [], -99
    for o in on:
        if o - last > merge:
            keep.append(o)
        last = off[off >= o][0]
    return np.array(keep, int)


def union_onsets(*dfs, merge=2):
    """Native onsets of both eyes, one event per binocular saccade (onsets within merge frames merged)."""
    on = np.sort(np.concatenate([df["onset"].to_numpy().astype(int) for df in dfs]))
    keep = []
    for o in on:
        if not keep or o - keep[-1] > merge:
            keep.append(o)
    return np.array(keep, int)


# ---- per-session signals at 120 Hz (head frame: eye + = head yaw +, LE flipped)
SESS = {}
for R in groups[-1]:
    yaw = unwrap_deg(R.yaw)
    flip = np.zeros(len(yaw), bool)
    for j in np.flatnonzero(np.abs(np.diff(yaw)) > yaw_jump):
        flip[max(j - 5, 0):j + 6] = True
    SESS[id(R)] = dict(an=R.id,
                       g=np.where(flip[:, None], np.nan, np.rad2deg(np.c_[R.roll_v, R.pitch_v, R.yaw_v].astype(float))),
                       st=np.isfinite(np.asarray(R.speed, float)) & ~running_mask(R, speed_threshold, min_bout),
                       eL=eye_signal(R, "LE", "vx", "LE"), eR=eye_signal(R, "RE", "vx", "LE"),
                       thL=eye_signal(R, "LE", "x", "LE"), thR=eye_signal(R, "RE", "x", "LE"),
                       dt=np.nanmedian(np.diff(np.asarray(R.skull_timestamps, float))),
                       nat=union_onsets(R.df_LE, R.df_RE), nat_g=union_onsets(R.df_LEgaze, R.df_REgaze))

# gyro bias: per animal, median of each axis over all its sessions (no stationary IMU recording for ferrets)
animals = sorted(set(s["an"] for s in SESS.values()))
bias = {an: np.nanmedian(np.vstack([s["g"] for s in SESS.values() if s["an"] == an]), 0) for an in animals}
pd.DataFrame([dict(animal=an, roll_dps=b[0], pitch_dps=b[1], yaw_dps=b[2]) for an, b in bias.items()]).round(4) \
    .to_csv(f"{OUT}/ferret_gyro_bias.csv", index=False)
print("gyro bias (deg/s, roll pitch yaw):", {an: np.round(b, 3).tolist() for an, b in bias.items()})


def make_clip(s, k):
    """k=2: 60 Hz, mouse detector. k=1: native 120 Hz, pipeline onsets."""
    f = ds if k == 2 else (lambda x: np.asarray(x, float))
    g = np.c_[[f(s["g"][:, i] - bias[s["an"]][i]) for i in range(3)]].T
    eL, eR = f(s["eL"]), f(s["eR"])
    e = np.nanmean(np.c_[eL, eR], 1)
    c = dict(an=s["an"], yaw=g[:, 2], w=np.sqrt((g ** 2).sum(1)), eL=eL, eR=eR, e=e, thL=f(s["thL"]), thR=f(s["thR"]),
             st=f(s["st"]) == 1, dt=s["dt"] * k, fs=120 // k)
    c["sac"], c["gsac"] = (detect(e), detect(c["yaw"] + e)) if k == 2 else (s["nat"], s["nat_g"])
    return c


CLIPS = {k: [[make_clip(SESS[id(R)], k) for R in group] for group in groups] for k in (2, 1)}
rng = np.random.default_rng(0)


def metrics(clips, state):
    """Mouse summary keys + rate table, for clips restricted to `state` (saccades kept when their onset is in state)."""
    fs = clips[0]["fs"]
    win, lags = round(.1 * fs), np.arange(-round(.5 * fs), round(.5 * fs) + 1)
    for c in clips:
        c["m"] = c["st"] if state == "stationary" else np.ones(len(c["w"]), bool)
        c["s"] = c["sac"][c["m"][c["sac"]]]
    res = {}
    T = sum((np.isfinite(c["w"]) & c["m"]).sum() * c["dt"] for c in clips)
    res["total_time_min"] = T / 60
    res["n_sacc"] = int(sum(len(c["s"]) for c in clips))
    res["n_gaze_shifts"] = int(sum(c["m"][c["gsac"]].sum() for c in clips))
    # head-still: max |w| over +-100 ms around onset
    wmax = np.concatenate([[np.nanmax(np.r_[np.full(win, np.nan), c["w"], np.full(win, np.nan)][o:o + 2 * win + 1])
                            for o in c["s"]] for c in clips])
    fin = np.isfinite(wmax)
    wall = np.concatenate([c["w"][c["m"]] for c in clips])
    wall = wall[np.isfinite(wall)]
    res["head_still"] = {str(t): dict(frac_sacc=float(np.mean(wmax[fin] < t)), n_sacc=int(np.sum(wmax[fin] < t)),
                                      frac_time_w_below=float(np.mean(wall < t))) for t in STILL_T}

    # saccade-triggered |w| vs shuffled in-state onsets
    def sta(ons_by_clip):
        seg = [c["w"][o + lags] for c, ons in zip(clips, ons_by_clip) for o in ons
               if o + lags[0] >= 0 and o + lags[-1] < len(c["w"])]
        return np.nanmean(seg, 0)
    S = sta([c["s"] for c in clips])
    shuf = np.mean([sta([rng.choice(np.flatnonzero(c["m"]), len(c["s"])) if len(c["s"]) else [] for c in clips])
                    for _ in range(N_SHUF)], 0)
    res["sta_peak_dps"] = float(np.nanmax(S))
    res["sta_baseline_dps"] = float(np.nanmean(shuf))
    res["sta_peak_over_base"] = res["sta_peak_dps"] / res["sta_baseline_dps"]
    # interocular conjugacy
    eL = np.concatenate([c["eL"][c["m"]] for c in clips])
    eR = np.concatenate([c["eR"][c["m"]] for c in clips])
    m = np.isfinite(eL) & np.isfinite(eR)
    insac = m & (np.abs(eL) < THR) & (np.abs(eR) < THR)
    res["interocular_r_vel_all"] = float(np.corrcoef(eL[m], eR[m])[0, 1])
    res["interocular_r_vel_intersacc"] = float(np.corrcoef(eL[insac], eR[insac])[0, 1])
    pr = []
    for c in clips:
        mm = np.isfinite(c["thL"]) & np.isfinite(c["thR"]) & c["m"]
        if mm.sum() > 5 * fs:   # mouse: > 300 frames at 60 Hz
            pr.append(np.corrcoef(c["thL"][mm], c["thR"][mm])[0, 1])
    res["interocular_r_pos_median_clip"] = float(np.median(pr))
    bil, cn = [], []
    for c in clips:
        for o in c["s"]:
            a, b = c["eL"][max(0, o - 1):o + 2], c["eR"][max(0, o - 1):o + 2]
            if np.all(np.isnan(a)) or np.all(np.isnan(b)):
                continue
            ia, ib = np.nanargmax(np.abs(a)), np.nanargmax(np.abs(b))
            bil.append(abs(a[ia]) > THR / 2 and abs(b[ib]) > THR / 2)
            cn.append(np.sign(a[ia]) == np.sign(b[ib]))
    bil, cn = np.array(bil), np.array(cn)
    res["frac_sacc_bilateral_gt90dps_pm1frame"] = float(bil.mean())
    res["frac_bilateral_same_direction"] = float(cn[bil].mean())
    # intersaccadic eye-on-yaw slope
    y = np.concatenate([c["yaw"][c["m"]] for c in clips])
    e = np.concatenate([c["e"][c["m"]] for c in clips])
    mm = np.isfinite(y) & np.isfinite(e) & (np.abs(e) < THR) & (np.abs(y) < THR)
    res["intersacc_eye_on_yaw_slope"] = float(np.polyfit(y[mm], e[mm], 1)[0])
    res["per_clip_s_median"] = float(np.median([c["m"].sum() * c["dt"] for c in clips]))

    # rate vs |w| at onset, pooled and per animal (time > 2 s per bin, as mouse)
    def rate_table(cl):
        ns, tb = np.zeros(len(BINS) - 1), np.zeros(len(BINS) - 1)
        for c in cl:
            ok = np.isfinite(c["w"]) & np.isfinite(c["e"]) & c["m"]
            tb += np.histogram(c["w"][ok], BINS)[0] * c["dt"]
            ns += np.histogram(c["w"][c["s"][ok[c["s"]]]], BINS)[0]
        return ns, tb
    ns, tb = rate_table(clips)
    rows = pd.DataFrame(dict(bin_lo=BINS[:-1], bin_hi=BINS[1:], time_s=tb.round(1), n_sacc=ns.astype(int),
                             rate_hz=(ns / tb).round(3)))
    for an in animals:
        n_a, t_a = rate_table([c for c in clips if c["an"] == an])
        rows[f"rate_{an}"] = np.where(t_a > 2, n_a / np.maximum(t_a, 1e-9), np.nan).round(3)
    return res, rows


SUMMARY, RATES = {}, {}
for k, tag in ((2, ""), (1, "_native120")):
    summ, rates = {}, []
    for clips, title in zip(CLIPS[k], titles):
        summ[title] = {}
        for state in STATES:
            res, rows = metrics(clips, state)
            summ[title][state] = res
            rates.append(rows.assign(group=title, state=state))
    rates = pd.concat(rates)
    rates = rates[["group", "state"] + [c for c in rates.columns if c not in ("group", "state")]]
    rates.to_csv(f"{OUT}/ferret_sacc_rate_vs_headspeed{tag}.csv", index=False)
    json.dump(summ, open(f"{OUT}/ferret_summary{tag}.json", "w"), indent=1)
    SUMMARY[tag], RATES[tag] = summ, rates

# ---- scatter panels (60 Hz, mouse detector)
plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#888',
                     'text.color': TXT, 'axes.labelcolor': TXT})
for state in STATES:
    for xkind in ("yaw", "omega"):
        fig, axs = plt.subplots(1, len(groups), figsize=(3.2 * len(groups), 3.6), sharex=True, sharey=True)
        for ax, clips, title in zip(axs, CLIPS[2], titles):
            m = [c["st"] if state == "stationary" else np.ones(len(c["w"]), bool) for c in clips]
            sac = np.concatenate([np.isin(np.arange(len(c["w"])), c["sac"]) for c in clips])
            mm = np.concatenate(m)
            x = np.concatenate([c["yaw" if xkind == "yaw" else "w"] for c in clips])
            e = np.concatenate([c["e"] for c in clips])
            k = np.isfinite(x) & np.isfinite(e) & mm
            sub = rng.random(len(e)) < .15
            ax.scatter(x[k & sub & ~sac], e[k & sub & ~sac], s=1, c=GRAY, alpha=.15, lw=0, rasterized=True,
                       label='all frames (15%)')
            ax.scatter(x[k & sac], e[k & sac], s=3, c=C2, alpha=.5, lw=0, rasterized=True, label='saccade onsets')
            ax.axhline(THR, c='#bbb', lw=.6)
            ax.axhline(-THR, c='#bbb', lw=.6)
            if xkind == "yaw":
                ax.plot([-600, 600], [600, -600], '--', c='#555', lw=.8)
                ax.axvspan(-STILL, STILL, color=C1, alpha=.12, lw=0)
            else:
                ax.axvspan(1, STILL, color=C1, alpha=.12, lw=0)
            ax.set_title(f"{title}  (n={(k & sac).sum()} sacc.)")
            ax.set_xlabel('head yaw velocity (°/s)' if xkind == "yaw" else 'head |ω| (°/s)')
        if xkind == "yaw":
            axs[0].set(xlim=(-600, 600), ylim=(-900, 900))
        else:
            axs[0].set_xscale('log')
            axs[0].set(xlim=(1, 1000), ylim=(-900, 900))
        axs[0].set_ylabel('horizontal eye velocity (°/s, mean of eyes)')
        axs[0].legend(frameon=False, fontsize=6, loc='upper right', markerscale=4)
        fig.suptitle(f"Ferret eye vs head {'yaw' if xkind == 'yaw' else '|ω|'}, {state} (60 Hz, |eye| > 180°/s detector)",
                     fontsize=10, x=.02, ha='left')
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(f"{OUT}/ferret_eye_vs_{xkind}_{state}.{ext}", dpi=200, bbox_inches='tight')
        plt.close(fig)

# ---- console summary
for tag, name in (("", "60 Hz threshold detector"), ("_native120", "native 120 Hz detector")):
    print(f"\n=== {name} ===")
    print(pd.DataFrame({(g, s): {"min": r["total_time_min"], "n_sacc": r["n_sacc"],
                                 "rate_hz": r["n_sacc"] / r["total_time_min"] / 60,
                                 "still15_%sacc": 100 * r["head_still"]["15"]["frac_sacc"],
                                 "still15_%time": 100 * r["head_still"]["15"]["frac_time_w_below"],
                                 "sta_pk/base": r["sta_peak_over_base"], "slope": r["intersacc_eye_on_yaw_slope"],
                                 "r_vel_all": r["interocular_r_vel_all"], "r_vel_isac": r["interocular_r_vel_intersacc"],
                                 "bilat_%": 100 * r["frac_sacc_bilateral_gt90dps_pm1frame"],
                                 "same_dir_%": 100 * r["frac_bilateral_same_direction"]}
                        for g, d in SUMMARY[tag].items() for s, r in d.items()}).round(2).to_string())
