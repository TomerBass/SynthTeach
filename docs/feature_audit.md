# Feature audit: does each audio feature measure what its words say? (2026-11-29)

Each of the 31 features in `src/synthteach/features.py` is linked to words twice: the **description** the writer LLM
sees (`features._WORDS`, e.g. "more noise between the harmonics") and the **request check** (`decompose.CHANGES`,
e.g. "noisier" -> noisiness up). A feature is only as good as (1) whether its computation matches those words, and
(2) whether it moves for the edits that should move it, and not for others.

**Evidence used**
- *Code reading*: what each feature actually computes.
- *Data*: all 3,634 single-knob edits in every run (labelled or not, raw detector output before the 2026-11-29 guard):
  which knobs move each feature past its audibility threshold, and which feature is the **main effect** (the one the
  request is written about). Output saved in `data/eda/feature_knobs_2026-11-29.txt`.
- *Pilot*: Tomer's spoken A/B pilot (3 of 10 effects measured as something not heard), and a direct test of the
  vibrato detector on the pilot vibrato pair.
- *Literature* (light): brightness ~ spectral centroid and log attack time are the most robust timbre correlates
  (McAdams et al. 1995); spectral descriptors are highly redundant, about ten independent classes
  (Peeters et al. 2011, Timbre Toolbox, JASA 130:2902); timbre semantics have three main dimensions, luminance /
  texture / mass, with texture tied to how energy is spread over the harmonics (Zacharakis, Pastiadis & Reiss 2014);
  sharpness and roughness are standard psychoacoustic measures (Zwicker & Fastl; MoSQITo implementation).

**Verdicts**: ✓ keep · ~ keep with a caveat · ✗ fix before the final dataset · ⊘ redundant (don't describe it).

## Spectrum

| Feature | Computes | Words | Evidence | Verdict |
|---|---|---|---|---|
| loudness | mean-square level, dB | louder / quieter | Not used as a main effect; the human test is loudness-matched | ✓ (filter only) |
| brightness | log2 spectral centroid | brighter / darker | Strongest literature support; driven by cutoff / resonance in the right direction (+ → +, − → −) | ✓ |
| tilt | dB/oct slope of 1/3-oct levels | "tilted toward the highs" | Same drivers as brightness; no request id checks it; main effect in 14 edits | ⊘ |
| rolloff | 95 % energy frequency | "high frequencies reach higher" | Same drivers as brightness; no request id; main in 50 | ⊘ |
| harmslope | dB/oct over harmonic number | "upper harmonics fall off more gently" | 23 % cutoff; no request id; main in 11 | ⊘ |
| richness | log2 count of harmonics within 60 dB | more / fewer audible harmonics | Driven like brightness (cutoff, drive); "rich" to people means fuller (detune + harmonics), not this count | ⊘ / ~ |
| sub, bass, lowmid, mid, uppermid, presence, air | band share of total, dB, common shift removed | more / less sub, bass, … , air | They measure **balance**, not added energy: closing a low-pass raises "sub" (cutoff↓ → sub↑ in 29 edits) and opening it lowers "bass" (54). Fits balance words ("thin", "muddy"), not "add sub" | ✗ (check absolute level too) |
| resonance | how far one harmonic sticks out above its neighbours | stronger / weaker resonant peak | The resonance knob causes only ~1 in 9 of its moves; waveshaper type, osc level and chorus trigger it too; main in 24 | ✗ (low priority) |

## Harmonics

| Feature | Computes | Words | Evidence | Verdict |
|---|---|---|---|---|
| fundamental | share of energy in harmonic 1 | stronger / weaker fundamental | Moves with filter cutoff / resonance as physics predicts; rarely main (33) | ~ |
| oddeven | odd vs even harmonics, dB | "square-like" / "saw-like" (the LLM maps "hollow" here) | Fits the texture dimension of timbre semantics; also moved by filtering, not only waveform | ~ |
| spread | smear of each harmonic, cents | detuned copies / tighter pitch | Top driver: unison detune and voices, in the right direction (54) | ✓ |
| noisiness | energy between vs on the harmonics, dB | noisier ("gritty, breathy") / cleaner | **Main effect in 320 single-knob edits (12 % of all main effects), and its top drivers are unison detune / voices and LFO rate (vibrato)**: it reads detune and pitch wobble as noise, which people hear as thicker / chorused / warbly, not noisy. Drive changes it in both directions | ✗ **high priority** |

## Envelope

| Feature | Computes | Words | Evidence | Verdict |
|---|---|---|---|---|
| attack | RMS 10→90 % rise time, log2 s | slower, softer start / faster, sharper | Log attack time is a top timbre dimension; amp attack drives it (+ → +, 79) | ✓ |
| decay | time to half the fall to the held level | falls from its peak more / less slowly | The decay knob causes only 12 % of its moves, sometimes in the wrong direction; undefined when the sound barely decays | ~ (weak) |
| sustain | held level vs peak, dB | holds its level / fades while held | Amp sustain drives it; artifact: a slower attack removes the peak and reads as "holds its level more" (33) | ~ |
| release | time to −40 dB after key-up | (described only; no request id) | Right knobs (release, sustain); limited by the 0.5–1 s render tail | ~ |
| tail | energy in 0.5 s after key-up | rings on longer / stops sooner | Release, sustain, sends in the right directions | ✓ |
| echo | a clear step in the level after key-up | distinct repeats after each note | Steps also come from release cuts, LFOs, unison and drive; now guarded (only delay / reverb / send / amp-envelope edits count). A real fix would look for repeated copies (autocorrelation at the delay time) | ✗ (guarded for now) |

## Evolution and modulation

| Feature | Computes | Words | Evidence | Verdict |
|---|---|---|---|---|
| onset_bright | centroid at the onset vs the held part, oct | brighter burst at the start (pluck, bite) | Top driver: filter env amount, both directions as expected | ✓ |
| sweep_time | how long that brightness burst lasts | the burst lasts longer / shorter | **Main effect in 257 single-knob edits (9 %), driven by unrelated knobs (osc drift, unison, amp attack, LFO amount).** Cause in the code: below onset_bright 0.2 oct it is set to a floor value, so a small change that crosses that gate makes a huge jump | ✗ **high priority** |
| movement | std of brightness over the held note | tone colour changes more (sweeps, wah) | Top driver as main effect: unison voices (detune beating wiggles the centroid), not sweeps | ~ (discount when spread rises) |
| tremolo | level pulsing > 2.5 Hz, dB | volume pulses (tremolo) | Rarely main (24); unison beating also triggers it | ~ |
| beating | pulsing inside the harmonics | beating / shimmer (detuned layers) | Driven by unison, as intended | ✓ |
| vibrato | coherent pitch wobble of the top 3 harmonics, cents | the pitch wobbles | **Returns nothing (NaN) unless the pitch is very clear**: on the pilot vibrato pair (1.1 st at 5.7 Hz) it is NaN before and after. It moved in only 57 single-knob edits, so real vibrato falls through to "noisiness" | ✗ **high priority** |

## Stereo

| Feature | Computes | Words | Evidence | Verdict |
|---|---|---|---|---|
| width | side / mid energy, dB | wider / narrower | Sends (reverb, delay) and unison drive it, as expected | ✓ |
| correlation | L–R correlation | more mono / more diffuse | Same drivers, opposite sign; a second view of width with its own words | ✓ |

## Research features (published models)

`ac_warmth`, `ac_hardness`, `ac_depth`, `ac_boominess`, `ac_reverb` (Audio Commons timbral models) and
`mq_roughness_asper`, `mq_sharpness_acum` (MoSQITo, Zwicker-style psychoacoustics) carry their own published
validation. Our check on 2026-11-23 agreed with them for spectral words and was weak for hardness and reverb.
Roughness is the closest thing we have to "grit"; there is no measure of distortion as such. ✓ / ~ as they are.

## Summary

- **Solid (keep):** brightness, attack, spread, tail, onset_bright, beating, width, correlation.
- **High priority fixes**, because they are frequent main effects or miss what they claim:
  1. **noisiness** reads unison detune and vibrato as noise (12 % of main effects).
  2. **sweep_time** jumps when onset_bright crosses its 0.2-oct gate (9 % of main effects).
  3. **vibrato** is NaN on most synth sounds, so real vibrato goes unmeasured.
- **Medium:** bands measure balance, not added energy; echo needs a real repeat detector (guarded for now);
  movement and tremolo pick up unison beating.
- **Redundant, stop describing them to the writer:** tilt, rolloff, harmslope, and richness. They repeat
  brightness (as the Timbre Toolbox found for such descriptors) and none of them has a request id.
- **Missing words:** grit / distortion, phaser / flanger sweep, "distant" (reverb vs width), body / fullness.

Together, noisiness and sweep_time are the main effect of about **21 % of single-knob edits**, so a sizeable share
of requests may be written about a reading people don't hear. Fixing them changes the measurements of every run
(full re-measure plus re-check), so it belongs in one pass before the final dataset, with the pilot pairs and the
listening-calibration series (`listening_test.py`) as regression tests.

## Fixes (2026-11-30)

The three high-priority features were rebuilt; all runs re-measured the same day (commit c70c980; published-model
readings kept, our features re-computed; old measurements in `data/runs_snapshot_2026-11-30/`).

| Feature | Was | Now | Checks |
|---|---|---|---|
| sweep_time | floor value when onset_bright < 0.2 oct, so crossing the gate made huge jumps | not measured (NaN -> no change) unless the onset burst is above its threshold | pilot pairs: the two false jumps (+3.3, +11.1 x threshold) are gone |
| noisiness | per-frame harmonic grid: blind to added noise (saw + white noise 20 dB down moved -22.4 -> -21.3 dB), read unison and vibrato as noise | noise floor (20th percentile) in the middle of the gaps between harmonics 1-5 vs the harmonics, Blackman-Harris long-term spectrum; the frequency-domain HNR idea of de Krom (1993, JSHR 36:254-266). Threshold 3 dB (first guess); ignored when both sounds are under -50 dB | synthetic: clean saw -100, + noise 40/30/20 dB down -57/-47/-36, unison 7 voices up to +-60 cents unchanged, vibrato +-55 cents -87, drive unchanged. Real Surge patches: wide unison still fills the gaps (sometimes > 20 dB, dry), so `knobs.guard_artifacts` zeroes a noisiness change in the direction of a unison voices / detune change (rule 4); pitch-mod and drive rules kept |
| vibrato | NaN whenever the long-term spectrum's pitch clarity was < 0.5, which vibrato itself causes (pilot pair NaN before and after); a correlation multiplier zeroed vibrato under unison | gated on time-domain periodicity (autocorrelation, as in Boersma 1993 / Praat); the coherent part of the 3 harmonic tracks by variance subtraction; sweep discount on the level pulsing the harmonics share | synthetic: 10 / 30 / 110 cents p-p read 7.5 / 22.5 / 86; +-55 cents under 7-voice unison 80 (was 1); unison alone 0; resonant sweeps Q 4-12 at 1-6 Hz <= 6 (threshold 8). Pilot vibrato pair: +3.9 x threshold (was 0) |

**Hearing check (2026-11-30, Tomer, 16 level-matched A/B pairs, one listener; results in
`data/listening/feature_check_2026-11-30.json`).** Question per pair: which is noisier / grittier, or whose pitch
wobbles more. Ratios below are change / base threshold, as measured when the page was built.

| Feature | Above threshold (>= 1.5x) | Near or below (< 1.5x) |
|---|---|---|
| vibrato (8 cents) | 4 / 4 heard, all in the measured direction (1.9x to 8.4x) | 3 / 3 "same" (0.55x to 0.99x) |
| noisiness (3 dB) | 4 / 5 heard in the measured direction (2.4x to 13.5x); the miss (Koto, 1.7x) is render randomness | 4 / 4 heard *something* (0.35x to 0.97x), each with a bigger change elsewhere (brightness up to 3.7x) |

Repeat renders explain the noise miss: some patches are random in Surge, and their noisiness moves between
renders of the *same* patch (Koto +-3.5 dB, Melodic Line 2 16 dB). The pipeline already handles this with
per-patch thresholds (3 x the change over 3 repeat renders). With those thresholds, the noisiness readings of the
mismatched pairs drop to 0.0x to 0.5x of their threshold, so they are not counted. The new noisiness is
steadier than the old one: its per-patch threshold is over 2x the base in 14 % of patches, against 34 % for the old
noisiness. Vibrato is a bit less steady than before (9 % against 1 %), because it no longer zeroes random pitch drift.

Decision: keep both thresholds (3 dB, 8 cents). One listener and a few pairs per feature, so this is a sanity
check, not a calibration. A side finding: a brighter sound can be heard as "grittier" (Mollusk, brightness 3.7x).
This matters for how the checker reads "gritty" requests, not for the feature.

Still open: echo still needs a real repeat detector; bands measure balance, not added energy.

## Outside check: NSynth labels (2026-11-30)

`src/synthteach/nsynth_check.py` measures our features on the 4,096 notes of the NSynth test split (Engel et al.
2017; 10 quality labels, set by people plus rules; Tomer listened to ~40 labelled notes and found all of them fit;
a missing label only means "not marked"). Per label: AUC of each feature, labelled vs unlabelled notes, computed
within instrument family and octave (0.5 = no separation, 1 = perfect). Full table: `data/nsynth_check/report.md`.

| Label | Our feature | AUC (all / synth) | Reading |
|---|---|---|---|
| bright vs dark | brightness | 0.98 / 0.98 | works |
| bright | brightness | 0.91 / 0.94 | works |
| dark | brightness down | 0.71 / 0.68 | fair; upper-mid level separates better (0.83) |
| long release | release, tail | 0.96 / 0.97 | works |
| fast decay | sustain down | 0.96 / 0.97 | works; our `decay` alone is weak (0.66) |
| reverb | tail | 0.61 / 0.88 | works on synth notes; weak on acoustic recordings |
| percussive | onset_bright | 0.40 / 0.38 | **fails**: best separators are low sustain / short release (0.85) |
| distortion | noisiness | 0.46 / 0.53 | **fails**: best separators are more upper harmonics (presence, tilt, harmslope 0.75) |
| nonlinear env | tremolo | 0.39 / 0.26 | fails (label is vague: any non-plain envelope) |

What it means for us:
- Brightness, release / tail and sustain hold up against outside labels; these carry many of our requests.
- "Plucky / percussive" in NSynth's sense is a short, non-sustaining note, which our sustain and release catch;
  `onset_bright` measures something else (a bright burst over a held note) and should not be read as "percussive".
- "Distorted / gritty" is mostly *more upper harmonics*, not noise between the harmonics. Our new noisiness is right
  for hiss, but grit and distortion requests should map to harmonic richness / brightness. This matches the hearing
  check, where a brighter sound was heard as grittier. Open item: the checker's mapping for grit / distortion words.
