# NOTE: this is a scratch script to check the data and parameters for saccade detection.
# It is not meant to be run as a whole, but rather to be run in parts to check the data and parameters.
# must run the main script to load the data before running this script and import functions from the main script
# PARAMETERS FOR NEW DATA (no 6 Hz LP):
# eye:  velocity_threshold=130, min_duration=8, min_inter_event=8, drop_close=False
# gaze: velocity_threshold=150, min_duration=8, min_inter_event=8, drop_close=False
# head: velocity_threshold=1 (rad/s), min_duration=60, max_duration=600, min_inter_event=60 (unchanged)
 
 
 
# Parameters
 
# threshold min_duration    other
# Eye   130 °/s (was 40)    8   min_inter_event 8, drop_close=False
# Gaze  150 °/s (was 40)    8   min_inter_event 8, drop_close=False
# Head  1 rad/s (unchanged) 60  max_duration 600, min_inter_event 60
# How I chose them
 
# Peak-speed histogram: within most sessions, eye and gaze peak speeds form two groups, one low (noise and VOR) and one high (saccades). The dip between them sits at a median of about 85–95 °/s for eye and 135–155 °/s for gaze.
# Left–right eye agreement: real saccades happen in both eyes at the same time. After correcting for chance coincidences, agreement rises with threshold and levels off from 130 °/s for eye and 150 °/s for gaze. Raising the threshold further gains nothing.
# Head: the 1 s smoothing in extract_saccades hides the filter change. Old and new head speed correlate at r = 0.98, event counts are unchanged, and 89% of old head events are found again. There is no dip to pick a threshold from, so I kept the old value.
# Onset rule: the current rule still gives sensible durations (median 8 frames), so I left the detector itself unchanged.
# Things to know
 
# No threshold separates saccades from noise cleanly. Each ±20% step in threshold changes the event rate by about ±15–18%, so absolute saccade rates depend on the threshold you pick.
# Some sessions have tracking artifacts that pass the quality mask. F407 E11 shows 20° eye jumps that don't appear in the other eye and a 10,000 °/s head pitch spike. These sessions show up as low left–right agreement with inflated rates: F405 EO0/EO1, F416 E1/E6, F407 E8/E11, F420 EO13, F753 EO2/EO3.
# Some sessions' head data changed between versions in a way filtering doesn't explain: F402 E04/E07 (raw yaw r ≈ 0.01) and several early F753/F757 sessions. That looks like reprocessing, so worth checking with whoever runs the upstream pipeline.
 
# %% init
 
from utils.extract_saccades import extract_saccades
from utils import load_session_data, removeBadData
import numpy as np
import plotly.graph_objects as go
from data_viewer import launch_viewer
# launch_viewer(Results[n])
 
# %% load new-data sessions (0 = young, 1 = old; both have good LE/RE agreement)
Results = []
for s in ('session_2026-03-01_ferret_407_EO1_analyzable_output',
          'session_2025-07-11_ferret_757_EyeCamera_P43_E15__1_analyzable_output'):
    R = load_session_data(s)
    removeBadData(R)
    Results.append(R)
 
# %% CHECK eye saccades or gaze shifts
# do the threshold parameters make sense for this animal and/or session?
 
n = 1
df = extract_saccades(Results[n],
                      'gaze',
                      eye='LE',
                      velocity_threshold=150,   # 130 for 'eye'
                      min_duration=8,
                      min_inter_event=8,
                      drop_close=False)
 
# y1 = Results[n].LE_x
y1 = Results[n].LE_gaze_horizontal_deg
 
y2 = np.full(len(y1), np.nan)
y3 = np.full(len(y1), np.nan)
 
for j in range(len(df)):
        y2[df['onset'][j]] = y1[df['onset'][j]]
        y3[df['peak'][j]] = y1[df['peak'][j]]
 
win = np.arange(0 * 1e3, 10 * 1e3).astype(int)
y1 = y1[win]
y2 = y2[win]
y3 = y3[win]
 
fig = go.Figure()
fig.add_trace(go.Scatter(x=win , y=y1))
fig.add_trace(go.Scatter(x=win , y=y2, mode='markers', marker=dict(color='orange', size=6)))
fig.add_trace(go.Scatter(x=win , y=y3, mode='markers', marker=dict(color='red', size=6)))
 
 
 
# %% check head saccades
 
n = 0
df = extract_saccades(Results[n],
                      'skull',
                      velocity_threshold=1,
                      min_duration=60,
                      max_duration=600,
                      min_inter_event=60)
 
 
y1 = np.unwrap(Results[n].yaw)
y2 = np.full(len(y1), np.nan)
y3 = np.full(len(y1), np.nan)
 
for j in range(len(df)):
        y2[df['onset'][j]] = y1[df['onset'][j]]
        y3[df['peak'][j]] = y1[df['peak'][j]]
 
win = np.arange(0 * 1e3, 11 * 1e3).astype(int)
y1 = y1[win]
y2 = y2[win]
y3 = y3[win]
 
fig = go.Figure()
fig.add_trace(go.Scatter(x=win , y=y1))
fig.add_trace(go.Scatter(x=win , y=y2, mode='markers', marker=dict(color='orange', size=6)))
fig.add_trace(go.Scatter(x=win , y=y3, mode='markers', marker=dict(color='red', size=6)))