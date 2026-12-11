# Ferret active vision development: figure outline

Dec 11, 2026 · @ben

## Headline and conventions

Active vision is not mature at eye opening (EO). Saccade kinematics are near-mature at EO, but saccade use, eye–head coupling, head stability and stabilization during turns mature across the critical period (CP). So the self-generated input that cortex depends on changes within the window.

- **Structure:** observation-led, adding one effector per figure (eye, then head, then body). Capacity/policy/coordination is an interpretive lens for the Discussion, not the figure headings.
- **Groups:** 3–4 developmental groups (currently EO 0–3, 4–7, 8–20). Bin edges are justified once in Methods; results are checked with shifted edges.
- **Plotting:** one point per animal per group (sessions averaged within animal first), with thin lines joining the same animal across groups.
- **Stats:** mixed model with group as a fixed effect and animal as a random effect, plus a continuous-age model as a bin-independence check. Report effect sizes with CIs.
- **Supplement:** session-by-session trajectories for every main-figure metric, one supplementary figure per main figure in the same layout.
- **Vocabulary:** say "P56" or "visually experienced", not "adult" or "mature". Say "compensatory gain (which includes the VOR)".

## Fig 1. Longitudinal freely moving eye and head tracking from EO

Purpose: the preparation, and what the raw data look like.

- **A.** Design timeline: EO (\~P30–35) to P56, with recording days per animal and the group bins marked. Label the endpoint "P56", not "Maturity".
- **B.** Arena with overhead tracking and fictive prey.
- **C.** Headset: binocular 120 Hz eye cameras plus 3D head rotations
Give \~13 g as a % of body mass at each age in the legend.
- **D.** Example traces: head yaw/pitch/roll, L/R eye horizontal/vertical, L/R gaze, body speed. Pick one EO 0–3 and one oldest-group example if space allows, so the developmental difference is visible in raw data.
- **TEXT** Recording summary: sessions per animal × age, total hours, n animals.

Legend or Methods: behavioral state definitions, habituation before EO, calibration across eye growth.

## Fig 2. Saccade kinematics are near-mature at EO; saccades get larger and more frequent

This merges current Figs 2 and 3. Eye-in-head saccades only; head state comes in Fig 3.

- **A.** Mean displacement waveforms by amplitude bin, per group. Use head-still saccades, or show gaze alongside, because large eye-in-head saccades are distorted by counter-rotation during head turns.
- **B.** Velocity profiles by amplitude bin, per group.
- **C.** Main-sequence density (peak velocity vs amplitude, log-log), per group.
- **D.** Peak velocity within fixed amplitude bins (e.g., 4–8°, 8–12°) by group. This is the direct test of "kinematics mature at EO" and replaces the main-sequence slope, which depends on the amplitude range sampled.
- **E.** Amplitude distributions by group.
- **F.** ISI distributions by group.
- **G.** Per-animal summaries by group: median amplitude, saccade rate, median ISI.NOTE: average session data from the same animals for each group. plot a line colored line to compare animals across groups/time.

Drop median peak velocity as a standalone metric: it mostly tracks amplitude.

Supplement: session-by-session trajectories; main-sequence slope per session; detection-threshold and minimum-ISI sensitivity (the ISI histogram floor near 65–70 ms); a note on 120 Hz sampling (about 4 samples per 30 ms saccade, so peak velocity is underestimated for small saccades, equally across ages).

NOTE: ALL stats should be reported in a plain text file and printed out for the user to read. Except for simple metrics (e.g. main sequence slope), all statistics should not be in the figure titles.

## Fig 3. Eye–head coupling: what triggers saccades and how gaze shifts are built

Introduces head and gaze. Main panels use the stationary/exploration state; all states go to the supplement, because during pursuit turns ferrets are head-led like mice (Wallace et al. 2025).

- **A.** Head angular velocity |ω| and head position aligned to saccade onset, per group, against a shuffled-onset baseline. Summary: peak/baseline by group. This should be similar to the existing plot of eye and head, triggered on head saccade events in eye_head_v2.
- **B.** Saccade rate vs head rotational velocity: saccades per second of time spent in each |ω| bin, per group. Normalize by time in bin, not raw counts, because time at each head speed changes with age (NEW ANALYSIS)
- **C.** Gaze-shift amplitude and peak velocity distributions by group (Similar to plots in fig2_eye_dynamics, as based off eye_head_v2).
- **D.** Fraction of saccades with the head still (|ω| below threshold over ±100 ms), by group. Threshold from a stationary noise floor, with a sweep (10/15/20/30°/s) in the supplement. (NEW ANALYSIS)
- **E.** Gaze-shift classes: example traces of eye-only, eye+head and head-only shifts. QUESTION: does head-only occur? 
- **F.** Fraction and rate (per s) of each class by group.
- **G.** Head contribution vs gaze amplitude (head amplitude / gaze amplitude, binned by gaze amplitude), per group. Tests whether small shifts become eye-only with age. (see eye_head_contribution.py script)
- **H.** Gaze-shift dynamics: eye–head latency and the three-phase structure (counter-rotation, saccade, compensation) by group. (NEW ANALYSIS- needs discussion)

Mouse benchmarks (Meyer et al. 2020; Michaiel et al. 2020) go in as reference lines or text, not a separate figure.

Supplement: the same panels by state; saccade rate vs total head rotation per window (main text only if it diverges from B).

## Fig 4. Head stability improves while compensatory gain changes modestly

Candidate message: stabilization improves through the head more than the eye. Panel H tests this directly. All eye-velocity analyses use intersaccadic samples only (saccades masked); yaw and pitch only.

- **A.** Distribution of total head angular speed |ω| = √(ωx²+ωy²+ωz²) from the gyro (log scale), by group.
- **B.** % time head-still and still-bout duration by group.
- **C.** |ω| vs body speed (2D histogram plus median per speed bin), by group. Fit log|ω| \~ speed × group + (1|animal): the intercept is head stability at rest, the slope is how much locomotion drives the head. The speed-residual |ω| is the head-stability index.
- **D.** Share of eye-in-head variance explained by head rotation: cross-validated R² of eye version on head ω and pitch, intersaccadic, by axis and group.
- **E.** Compensatory gain (which includes the VOR) per axis: eye velocity vs −head velocity, using version (mean of both eyes), by group.
- **F.** Frequency-resolved gain and phase (cross-spectral transfer function, about 0.5–10 Hz), by group. A modest broadband change may be clearer in phase or at high frequency.
- **G.** Gain by head-speed bin and by state (stationary vs running). Marmosets raise compensatory gain during locomotion (Singh et al. 2025).
- **H.** Residual gaze velocity (slip) during intersaccadic intervals by group, plus the decomposition slip ≈ head ω × (1 − gain): apply early-group gain to late-group head motion and vice versa to apportion the slip change between gain and head stability.

Supplement: saccade-mask margin sensitivity (e.g., −50 to +150 ms, excluding PSCR and post-saccadic drift); gain across saccade-detection thresholds, since missed small saccades bias gain down; per-eye gain.

## Fig 5. Gaze strategy during turns develops

Builds on Fig 4: stabilization in the specific case of locomotor turns, following Wallace et al. 2025 (pursuit turns in P56+ ferrets).

- **A.** Turn detection: definition (e.g., head yaw velocity above X°/s for over Y ms, or heading change from the overhead track) with example turns. Report counts per group.
- **B.** Turn-triggered averages of head yaw, eye-in-head and gaze, by group.
- **C.** Timing of the forward (anticipatory) saccade relative to turn onset, by group.
- **D.** Post-saccadic counter-rotation (PSCR) amplitude and duration vs head yaw velocity, by group (the scaling).
- **E.** Forward saccade amplitude vs PSCR amplitude, by group.
- **F.** Gaze stability between saccades within turns (slip during PSCR), by group.

Caveat for the text: Wallace et al. 2025 describe the same turn pattern in tree shrews, rats and mice, so the novelty here is its development, not its existence.

## Fig 6. Locomotion and behavioral state

A standalone figure that both describes locomotor development and re-runs the key metrics within state and speed. Earlier Results sections point here: "trends persist when conditioned on locomotion speed and state (Fig 6)".

- **A.** Time in each state (running, exploration, approach, chase, stationary) by group.
- **B.** Speed distributions by group: maximum speed (what kits can do) vs median speed (what they choose to do).
- **C.** Key metrics recomputed within state and at matched speed, by group: saccade rate, head-still saccade fraction, head-stability index, compensatory gain, residual slip. The point is that the Fig 2–4 trends hold.
- **D (if there is a result).** State differences by group, e.g., chase vs exploration in gain or saccade rate.

Keep mechanistic claims about locomotion × arousal out of the Results; at most a Discussion sentence.

## Fig 7. Summary: active vision matures across the critical period

The message is that the metrics change during the CP window, not that they separate into stages.

- **A.** Maturation timeline: each key metric normalized to its oldest-group value (0 = earliest group, 1 = oldest), plotted against postnatal age, one row per metric. Overlay the ferret ocular-dominance critical period (onset \~P35, peak \~P42; Issa et al. 1999) and the window for direction-selectivity emergence.
- **B.** Schematic: early kit vs P56 kit, showing head stability, head-still saccades, eye–head coupling and residual slip, plus the consequence for retinal input.

Capacity/policy/coordination labels can appear as a color code in A only if they help; otherwise leave them to the Discussion.

## Open questions

- [ ] Final group bins (3 or 4) and their justification; does the oldest group reach P56 for every animal?
- [ ] Is the Fig 2 rise in main-sequence slope still there in fixed amplitude bins?
- [ ] Check the pre-onset velocity bump in the EO 0–3 velocity traces (detection or alignment artifact?).
- [ ] Head-still threshold from a stationary-IMU recording.
- [ ] Turn definition for Fig 5 (IMU yaw vs overhead heading).
- [ ] Eye calibration across eye growth: direct measurement planned.
- [ ] Verify the "fastest freely moving eye tracking" claim for 120 Hz before using it.
- [ ] Within-session trend check as the habituation control.
- [ ] Whether to reanalyze public mouse/marmoset data with this pipeline for the Fig 3–4 benchmarks (see cross\_species/ferret\_vs\_mouse\_metrics.md).

Out of scope (paper 2): binocular conjugacy and hunting.
