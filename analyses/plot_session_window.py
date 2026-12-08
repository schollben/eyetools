# %% plot all signals for one session over a time window; saves PNG + SVG as "F<id>_EO<eo>_t<start>s"
import sys
sys.path.insert(0, "")
from setup_check import local_config
sys.path.insert(0, local_config.EYETOOLS_ROOT)
import pickle
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from analyses.helper_functions import set_style, save_fig, LE_COLOR, RE_COLOR, HEAD_COLOR, LOCO_COLORS
set_style()

with open("./analyses/results.pkl", "rb") as f:
    Results = pickle.load(f)

# SETTINGS
FERRET_ID = 407
EO = 14
T_START = 97.0     # s from session start
DURATION = 8.0    # s

R = next(r for r in Results if r.id == FERRET_ID and r.eo == EO)
t0 = R.LE_timestamps[0]


def win(ts):
    m = (ts >= t0 + T_START) & (ts < t0 + T_START + DURATION)
    return ts[m] - t0, m


te, me = win(R.LE_timestamps)
ts, ms = win(R.skull_timestamps)
tlg, mlg = win(R.LE_gaze_timestamps)
trg, mrg = win(R.RE_gaze_timestamps)
speed = np.sqrt(R.linearVel_x ** 2 + R.linearVel_y ** 2)

rows = [
    ("head",       [HEAD_COLOR, "#D08C8C", "#5E7F8C"], [(ts, R.yaw[ms], "yaw"), (ts, R.pitch[ms], "pitch"), (ts, R.roll[ms], "roll")]),
    ("left eye",   LE_COLOR, [(te, -R.LE_x[me], "horiz"), (te, R.LE_y[me], "vert")]),
    ("right eye",  RE_COLOR, [(te, R.RE_x[me], "horiz"), (te, R.RE_y[me], "vert")]),
    ("left gaze",  LE_COLOR, [(tlg, -R.LE_gaze_horizontal_deg[mlg], "horiz"), (tlg, R.LE_gaze_vertical_deg[mlg], "vert")]),
    ("right gaze", RE_COLOR, [(trg, R.RE_gaze_horizontal_deg[mrg], "horiz"), (trg, R.RE_gaze_vertical_deg[mrg], "vert")]),
    ("speed",      LOCO_COLORS["all"], [(ts, speed[ms], "speed")]),
]

fig, axes = plt.subplots(len(rows), 1, sharex=True, figsize=(7, 1.3 * len(rows)))
for ax, (ylabel, color, traces) in zip(axes, rows):
    if isinstance(color, str):   # horiz = color, vert = 50% lighter tint
        color = [color, 0.5 * np.array(to_rgb(color)) + 0.5]
    for (t, y, label), c in zip(traces, color):
        ax.plot(t, y, color=c, lw=0.8, label=label)
    ax.legend(fontsize=5, loc="upper right", frameon=False)
for i in (1, 2):
    axes[i].set_ylim(-20, 20)
# gaze: same y-span for left and right, each centered on its own data
lo = [min(np.nanmin(y) for _, y, _ in rows[i][2]) for i in (3, 4)]
hi = [max(np.nanmax(y) for _, y, _ in rows[i][2]) for i in (3, 4)]
span = max(h - l for l, h in zip(lo, hi)) * 1.05
for i, l, h in zip((3, 4), lo, hi):
    axes[i].set_ylim((l + h - span) / 2, (l + h + span) / 2)
# no boxes/axes; y scale bar per panel, 1 s time bar under speed
x0 = T_START - 0.02 * DURATION
for ax, (name, _, _), (size, unit) in zip(axes, rows, [(25, "°"), (10, "°"), (10, "°"), (50, "°"), (50, "°"), (50, " mm/s")]):
    ax.axis("off")
    y0 = ax.get_ylim()[0]
    ax.plot([x0, x0], [y0, y0 + size], color="k", lw=1, clip_on=False)
    ax.text(x0 - 0.01 * DURATION, y0 + size / 2, f"{size}{unit}", ha="right", va="center", fontsize=6)
    ax.text(-0.1, 0.5, name, transform=ax.transAxes, rotation=90, ha="center", va="center")
y0 = axes[-1].get_ylim()[0]
axes[-1].plot([T_START, T_START + 1], [y0, y0], color="k", lw=1, clip_on=False)
axes[-1].text(T_START + 0.5, y0, "1 s", ha="center", va="top", fontsize=6)
axes[0].set_title(f"F{FERRET_ID} EO{EO}")
fig.tight_layout()

save_fig(fig, f"F{FERRET_ID}_EO{EO}_t{T_START:g}s")
plt.show()
