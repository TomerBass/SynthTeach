"""One HTML page explaining every audio feature, with a before/after picture and a real example from a run.

    PYTHONPATH=src .venv/bin/python -m synthteach.feature_report data/runs/pilot_v2

Writes <run>/audio_features.html (pictures embedded; audio players point to <run>/audio/, so open the page
from the run folder). For each feature the example is the edit in the run that moved it most
(relative to its audibility threshold), among edits that have audio.
"""
from __future__ import annotations

import base64
import html
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf

from . import features as F
from .knobs import KNOBS
from .render import RenderConfig
from . import textbook as TB

# palette (dataviz reference palette, light mode): slot 1 = before, slot 2 = after
C_BEFORE, C_AFTER = "#2a78d6", "#eb6834"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"

GROUPS = [
    ("Level and spectral shape", ["loudness", "brightness", "tilt", "rolloff", "sub", "bass", "lowmid", "mid",
                                  "uppermid", "presence", "air", "resonance"]),
    ("Harmonic structure", ["fundamental", "oddeven", "harmslope", "richness", "spread", "noisiness"]),
    ("Amplitude envelope and space", ["attack", "decay", "sustain", "release", "tail", "echo"]),
    ("Change within a note (brightness, level and pitch)", ["onset_bright", "sweep_time", "movement", "tremolo",
                                                            "beating", "vibrato"]),
    ("Stereo", ["width", "correlation"]),
]

BAND_TXT = {b: f"{lo}–{hi if hi < 20000 else '20k'} Hz" for b, (lo, hi) in F.BANDS.items()}

# How a musician would generally describe the change when the feature goes up / down. Everyday words, not a
# definition: they overlap between features and depend on context (shown big on each feature's card).
SAY = {
    "loudness": ("louder", "quieter"),
    "brightness": ("brighter", "darker"),
    "tilt": ("brighter, crisper, thinner", "warmer, mellower, rounder"),
    "rolloff": ("more open, airy", "duller, muffled"),
    "sub": ("deeper, more sub", "lighter, less sub"),
    "bass": ("fuller, heavier, bassier", "thinner, lighter"),
    "lowmid": ("warmer, muddier, boxy", "cleaner, clearer"),
    "mid": ("more forward, honky, nasal", "scooped, hollow"),
    "uppermid": ("more bite, edgier, harsher", "smoother, softer"),
    "presence": ("more present, crisper", "more distant, softer"),
    "air": ("airier, sparkly, sizzly", "duller, less sparkle"),
    "resonance": ("squelchy, resonant, whistly", "smoother, less peaky"),
    "fundamental": ("fuller, more body", "thinner, hollower"),
    "oddeven": ("hollow, square-ish, woody", "fuller, buzzy, saw-ish"),
    "harmslope": ("buzzier, brighter, harsher", "mellower, rounder"),
    "richness": ("richer, more complex", "simpler, purer"),
    "spread": ("thicker, fatter, detuned", "tighter, more focused"),
    "noisiness": ("noisier, grittier, breathy", "cleaner, purer"),
    "attack": ("softer start, swelling", "punchier, snappier"),
    "decay": ("longer decay, less plucky", "shorter, more plucky"),
    "sustain": ("held, sustained", "plucky, fading"),
    "release": ("lingering, longer release", "tighter, cut off"),
    "tail": ("longer tail, more space", "drier, tighter"),
    "echo": ("echoey, more delay", "drier, fewer echoes"),
    "onset_bright": ("more pluck / zap at the start", "softer start, less zap"),
    "sweep_time": ("slower sweep, longer 'wow'", "snappier pluck"),
    "movement": ("more alive, wobbly, evolving", "static, steady"),
    "tremolo": ("pulsing, throbbing, choppy", "steady level"),
    "beating": ("shimmery, chorusy", "cleaner, still"),
    "vibrato": ("wavering pitch, vibrato", "steadier pitch"),
    "width": ("wider, bigger", "narrower, centred"),
    "correlation": ("more mono, focused", "more spacious, diffuse"),
}


def say_html(k: str, big: bool = True) -> str:
    up, down = SAY[k]
    e = html.escape
    if not big:
        return f"▲ {e(up)} · ▼ {e(down)}"
    return (f'<div class="say"><span class="say-lbl">You\'d say</span>'
            f'<span class="say-w">▲ {e(up)}</span><span class="say-w">▼ {e(down)}</span></div>')

# name, unit, purpose, pseudo-math, math, caveat
DOC = {
    "loudness": ("Loudness", "dB",
                 "How loud the held note is. Used mainly to recognise edits that only change the level (those are dropped).",
                 "average power of the note while the key is held, in dB",
                 "L = 10·log10( mean_t x(t)² )  over the held part, mono",
                 "Not loudness in the perceptual (LUFS) sense: no ear weighting yet."),
    "brightness": ("Brightness (spectral centroid)", "octaves",
                   "Where the 'balance point' of the spectrum sits: the classic bright/dark measure.",
                   "the average frequency of the sound, each frequency weighted by how much energy it has",
                   "c = Σ_f,t f·S(f,t) / Σ_f,t S(f,t);   B = log2(c + 1)",
                   "Moves with almost any change (level of a layer, envelope, noise), so tilt and the bands are often a cleaner reading."),
    "tilt": ("Spectral tilt", "dB per octave",
             "Overall slope of the spectrum: does energy fall off quickly (dark, mellow) or slowly (bright, edgy) toward the highs?",
             "draw the spectrum in 1/3-octave bands on a log-frequency axis and fit a straight line; tilt is its slope",
             "L_k = 10·log10 Σ_band k P(f);  tilt = slope of the least-squares line L_k ≈ a·log2(f_k) + b,  bands from 0.7·f0 to 12 kHz, levels floored at max−60 dB",
             "Steadier than the centroid, but one number cannot describe a spectrum with a bump in the middle."),
    "rolloff": ("Roll-off (95 %)", "octaves",
                "How high the sound's content reaches: 'dull, muffled' vs 'extended, airy'.",
                "the frequency below which 95 % of the energy lies",
                "f95 = min{ f : Σ_{f'≤f} P(f') ≥ 0.95·Σ P };   R = log2(f95 + 1)",
                "Sensitive to a little noise or a resonant peak near the top."),
    "resonance": ("Resonant peak", "dB",
                  "Whether one region sticks out above its neighbours: resonance, whistle, squelch, nasal peaks.",
                  "for each harmonic, how far its level sticks out above the median level of the harmonics within ½ octave around it; take the largest",
                  "env_h = 10·log10 A_h (upper envelope of neighbouring harmonics);  res = max_h≥2 [ env_h − median_{|log2 h' − log2 h| ≤ ½} env_h' ]",
                  "Needs a clear pitch and ≥ 6 harmonics; a peak between harmonics is invisible to it."),
    "fundamental": ("Fundamental strength", "dB",
                    "How much of the sound sits in the note's own pitch: body and weight vs thin and hollow.",
                    "energy of the first harmonic as a share of all harmonic energy",
                    "fund = 10·log10( A_1 / Σ_h A_h ),  A_h = energy in the band h·f0 ± f0/2 (32k-point spectrum)",
                    "f0 comes from the MIDI note (octave checked against the spectrum); if the octave detected differs between before and after, harmonic changes are ignored."),
    "oddeven": ("Odd vs even harmonics", "dB",
                "Square-wave-like hollowness (odd harmonics dominate) vs saw-like fullness (all harmonics).",
                "energy of odd harmonics (3, 5, …, 21) compared with even ones (2, 4, …, 20)",
                "oe = 10·log10( (Σ_odd A_h + ε) / (Σ_even A_h + ε) ),  ε = 10⁻⁴·Σ A,  clipped to ±40 dB",
                "A pure square has no even harmonics; the ε floor keeps the number finite."),
    "harmslope": ("Harmonic slope", "dB per octave of harmonic number",
                  "How fast the harmonics fade with harmonic number: mellow vs buzzy. A cleaner version of tilt for pitched sounds.",
                  "fit a straight line through the harmonic levels against log2(harmonic number); its slope",
                  "slope of  10·log10 A_h ≈ a·log2 h + b  over harmonics within 80 dB of the strongest",
                  "A saw falls at about −6 dB per octave of harmonic number; a low-pass filter makes it steeper."),
    "richness": ("Richness (harmonic count)", "log2 count",
                 "How many harmonics are audible: rich/complex vs simple/pure.",
                 "count the harmonics (up to 12 kHz) that are within 60 dB of the strongest one",
                 "rich = log2 #{ h : 10·log10 A_h > max_h' 10·log10 A_h' − 60 }",
                 "Shown as a ratio in the facts (×1.25 = threshold)."),
    "spread": ("Harmonic spread (detune smear)", "log2 cents",
               "How smeared each harmonic is in frequency: detuned copies (unison, chorus, drift) make every harmonic wider.",
               "for each strong harmonic, the energy-weighted width of its peak in cents; take the median",
               "for harmonics with 300 Hz ≤ h·f0 ≤ 5 kHz within 25 dB of the strongest: σ_h = energy-weighted std of f within h·f0 ± 0.3·f0 (bins within 20 dB of the peak), in cents;  spread = log2(1 + median σ_h)",
               "Resolution is ~1.5 Hz (32k FFT), so very small detunes of low harmonics are below what it can see."),
    "noisiness": ("Noisiness (between-harmonic energy)", "dB",
                  "Noise, inharmonic partials and heavy detune: energy that is not on the note's harmonic grid.",
                  "average energy per frequency bin between the harmonics, compared with on the harmonics",
                  "grid g = f0/2;  on = bins within max(1.5 bins, 2.5 %·f) of a multiple of g;  noisiness = 10·log10( mean_off P / mean_on P ),  100 ms after onset skipped",
                  "The 2.5 % tolerance (~43 cents) keeps normal unison 'harmonic'. Fast tremolo adds sidebands that count as noise."),
    "attack": ("Attack time", "log2 seconds",
               "How quickly each note starts: soft/swelling vs snappy.",
               "time for the level to rise from 10 % to 90 % of its peak",
               "attack = log2( (t90 − t10) + 0.002 s ),  on the RMS envelope (2048/512 frames)",
               "A ratio of ×1.4 is the audibility threshold."),
    "decay": ("Decay time", "log2 seconds",
              "How quickly the note falls from its initial peak toward the level it holds.",
              "time from the peak until half of the fall (in dB) to the held level is done",
              "drop = peak − held (smoothed 0.2 s);  if drop ≥ 3 dB: decay = log2( t(level ≤ peak − drop/2) − t_peak + 0.01 )",
              "Undefined (no change counted) when the note barely falls (< 3 dB)."),
    "sustain": ("Sustain level", "dB",
                "How much of its level the note keeps while the key is held: plucky vs held.",
                "level at the end of the held part compared with the peak, on a smoothed envelope",
                "sustain = median(last 0.25 s of smoothed RMS dB) − max(smoothed RMS dB),  clipped to [−60, 0]",
                "Smoothing (0.2 s) keeps tremolo from looking like a lower sustain."),
    "release": ("Release time", "log2 seconds",
                "How long the sound takes to die away after key-up.",
                "time after key-up until the level is 40 dB below where it was at key-up",
                "release = log2( t(level ≤ level_off − 40 dB) + 0.01 )",
                "Capped by the gap after each note (0.5 s after note 1, 1 s after note 2): very long releases look the same."),
    "tail": ("Tail energy", "dB",
             "How much sound remains after key-up (release, reverb).",
             "energy in the 0.5 s after key-up compared with the energy of the held note",
             "tail = 10·log10( mean x²_after ) − 10·log10( mean x²_held ),  clipped to [−60, 20]", ""),
    "echo": ("Echo (delay repeats)", "dB",
             "Whether the sound repeats after key-up, as with a delay effect: echo, slapback, dub.",
             "after key-up, look for a sharp step down in level (a repeat ending); if there is one, report how loud the repeat was compared with the held note",
             "d(t) = L(t) − L(t + 21 ms) after key-up (from +50 ms);  if max d − median d ≥ 3 dB at t*:  echo = clip(L(t*) − L_held + 40, 0, 40), else 0",
             "Only the gap after each note is seen (0.5 s / 1 s), so delays longer than ~0.9 s are missed; a "
             "fast tremolo continuing after key-up can also look like steps."),
    "vibrato": ("Vibrato (pitch wobble)", "cents peak-to-peak",
                "Periodic pitch movement, e.g. an LFO on pitch.",
                "follow the exact frequency of the three strongest harmonics; keep only the part that moves all "
                "three together, and measure how far it swings",
                "for the 3 strongest harmonics (200 Hz–3 kHz): energy-weighted centre frequency per 5 ms frame → cents, minus a 0.4 s running median;  vibrato = 2√2·std(mean of the three) × mean pairwise correlation × filter-sweep discount",
                "Filter discount: a sweeping filter also nudges harmonic frequencies but swings their levels by "
                "10+ dB; when the harmonics' levels pulse by more than ~6 dB the reading is scaled toward 0."),
    "onset_bright": ("Onset brightness", "octaves",
                     "A bright burst at the start of each note that then closes: the filter-envelope 'pluck', 'wow', 'quack'.",
                     "brightness in the first 100 ms minus brightness in the second half of the note",
                     "onset = B(t < 0.1 s, frames within 40 dB of peak) − B(second half, loud frames)", ""),
    "sweep_time": ("Sweep time", "log2 seconds",
                   "How long that bright burst lasts: snappy vs slow sweep.",
                   "the 'centre of mass in time' of the brightness that sits above the note's final brightness",
                   "e(t) = max(B̃(t) − B_end − 0.05, 0) on a 50 ms-smoothed centroid track;  sweep = log2( Σ t·e(t) / Σ e(t) + 0.02 ),  only if onset ≥ 0.2 oct",
                   "Fragile: strong unison beating can look like a sweep."),
    "movement": ("Movement", "octaves (std)",
                 "How much the brightness moves over time while held: wobble, sweep, drift, animation.",
                 "the standard deviation of brightness over the held part (after the attack)",
                 "movement = std_t log2(c(t) + 1)  over loud frames after t90", ""),
    "tremolo": ("Tremolo", "dB peak-to-peak",
                "Periodic level pulsing (LFO on amplitude, gating).",
                "remove the slow envelope from the level curve, then measure how much the rest pulses",
                "r(t) = L(t) − median_0.4s L(t);  tremolo = 2√2 · std r(t)   (pulsing faster than ~2.5 Hz), once the note is within 6 dB of its peak",
                "Too-short notes (< 0.6 s at near-full level) give 'unmeasurable', not 0."),
    "beating": ("Beating", "dB peak-to-peak",
                "Pulsing inside the harmonics from detuned copies (unison, chorus, detuned oscillators), with whole-sound pulsing removed.",
                "for the 6 strongest harmonics, follow each one's level minus the total level over time, and measure its pulsing",
                "for each harmonic: r_h(t) = (L_h(t) − L_total(t)) − median_0.4s(·);  beating = mean_h 2√2·std r_h  (4096-pt STFT)",
                "Fast beats (> ~10 Hz, wide detunes of high harmonics) are smoothed out by the analysis window; spread catches "
                "those. Confound: a filter LFO (wah) also makes harmonics pulse against each other, so beating rises "
                "without any detuning (+22 dB in the wah example)."),
    "width": ("Stereo width", "dB",
              "How wide the stereo image is.",
              "energy of the side signal (L−R) compared with the mid signal (L+R)",
              "width = 10·log10( mean S² / mean M² ),  M = (L+R)/2, S = (L−R)/2,  floored at −40 dB (= mono)", ""),
    "correlation": ("L/R correlation", "−1 … 1",
                    "How alike the two channels are: focused/mono (1) vs diffuse/spacious (lower).",
                    "correlation between the left and right waveforms",
                    "ρ = corr(L, R) over the held note", ""),
}
for b, rng_txt in BAND_TXT.items():
    DOC[b] = (f"Band: {b} ({rng_txt})", "dB",
              f"How much energy sits in {rng_txt}, relative to the whole sound.",
              f"share of the sound's energy in {rng_txt}, in dB; when comparing two sounds, the common shift across "
              "all bands is removed, so a pure volume change moves no band",
              f"E_b = 10·log10( Σ_b P / Σ P );  Δ_b = (E_b,after − E_b,before) − median over non-empty bands of the same difference",
              "A band quieter than −30 dB of the total in both sounds (−20 dB for sub) is treated as masked and ignored.")

# Why each feature measures what we say it does: (status, physics/reasoning, evidence, our own check)
STD, OURS, PROXY = "Standard descriptor", "Our construction", "Rough proxy"
_BAND_WHY = (STD,
    "Producers name tone by frequency region (boomy, muddy, boxy, harsh, airy) because EQ works that way: boosting a "
    "region makes that region's character stronger. Measuring the energy share per region checks those words directly. "
    "Two corrections make it match hearing: the shift common to all bands is removed (turning the whole sound up or "
    "tilting it slightly is not 'more bass'), and a band more than 30 dB below the total is ignored because louder "
    "regions mask it; below 60 Hz the ear is much less sensitive (equal-loudness contours, ISO 226), so the sub band "
    "must reach −20 dB to count.",
    "Crowdsourced EQ studies map everyday words to boosts/cuts in specific regions (Cartwright & Pardo 2013, Social-EQ); "
    "band energies are standard in timbre toolkits (Peeters et al. 2011).",
    "")
WHY = {
    "echo": (OURS,
        "A delay feeds back a copy of the note, so after key-up the level holds while a repeat plays and drops when "
        "it ends: a staircase. A release or a reverb fades smoothly. The biggest step beyond the typical fade "
        "separates the two.",
        "Echo detection from the energy envelope; no standard descriptor with this exact definition.",
        "First version (step size only) could not tell a quiet echo from a loud one (same reading for any delay mix); "
        "now the repeat's level is reported. A long release and a reverb have no clear step and read 0."),
    "vibrato": (OURS,
        "A vibrato changes the pitch of the whole note, so every harmonic moves by the same number of cents at the "
        "same time. Detuned copies (unison, chorus) make each harmonic's measured frequency wander on its own, and a "
        "sweeping filter swings harmonic levels; requiring agreement across harmonics and steady levels keeps only "
        "true pitch modulation.",
        "Pitch-modulation (vibrato rate/extent) measures are standard in voice and instrument analysis; the agreement "
        "and filter checks are our additions.",
        "LFO → pitch ±0.3 st: 49 cents; unison 7 voices, chorus, a filter wah and a tremolo all read 0."),
    "loudness": (PROXY,
        "Perceived loudness grows with signal power, so RMS level in dB tracks it to first order. It ignores the ear's "
        "frequency sensitivity, so two sounds with equal RMS can differ in loudness.",
        "Proper loudness models (ISO 226 contours, Zwicker loudness) weight frequencies; we only need to recognise "
        "level-only edits, for which RMS is enough.",
        "A pure −6 dB gain read −6.0 dB, and no other feature moved."),
    "brightness": (STD,
        "A sound is heard as brighter when more of its energy sits in high harmonics. The centroid is the energy-weighted "
        "mean frequency, so it rises exactly when energy moves up. Log scale, because equal frequency ratios sound like "
        "equal steps.",
        "The centroid is the best-known correlate of the brightness dimension in timbre-space experiments (Grey 1977; "
        "McAdams et al. 1995), and brightness ratings scale with it (Schubert & Wolfe 2006).",
        "Low-pass 3 kHz → 800 Hz: −0.55 oct. A narrow peak at 1.5 kHz also moved it (+0.82 oct): it reacts to any "
        "shift of energy, not only to filtering."),
    "tilt": (STD,
        "Filters, waveform choice and drive mostly change the overall slope of the spectrum. A straight-line fit on "
        "log axes summarises that slope and, unlike the centroid, is hardly moved by one strong peak.",
        "Spectral slope is a standard descriptor (Peeters et al. 2011); semantic studies find a 'luminance' (bright vs "
        "dull/warm) dimension tied to how energy is spread up the spectrum (Zacharakis et al. 2014).",
        "Low-pass 3 kHz → 800 Hz: −3.9 dB/oct."),
    "rolloff": (STD,
        "How far up the content reaches is what a low-pass filter changes most directly, and it decides whether the top "
        "sounds 'closed/muffled' or 'open/airy'.",
        "Spectral roll-off is a standard descriptor (Peeters et al. 2011).",
        "Low-pass 3 kHz → 800 Hz: −0.99 oct."),
    "resonance": (OURS,
        "A resonant filter boosts a narrow region around its cutoff, so a few harmonics stand out above the smooth "
        "spectral envelope; that local bump is what is heard as whistle, squelch or nasal peak. Comparing each harmonic "
        "with the median of its neighbours ignores the overall slope and catches only local bumps.",
        "No standard descriptor; it follows the idea of a peak above a smoothed envelope.",
        "A ×7 boost at 1.5 kHz read +6.6 dB; a square wave (empty even harmonics) gives no false peak."),
    "fundamental": (STD,
        "The first harmonic carries the 'weight' of a pitched note. A high-pass filter or thin waveform takes it away; a "
        "low-pass or sine-like tone gives it a larger share.",
        "Same idea as the first tristimulus value (Pollard & Jansson 1982).",
        "Real data: lowering a high-pass cutoff 190 → 90 Hz (Boing 1) read +3.1 dB."),
    "oddeven": (STD,
        "Physics: a square wave (and a clarinet, a closed pipe) has mainly odd harmonics, which gives the hollow, woody "
        "sound; a saw has all harmonics. The ratio of odd to even energy measures exactly that difference.",
        "Odd-to-even ratio is a standard descriptor (Peeters et al. 2011).",
        "Saw → square: +35 dB (from clipped)."),
    "harmslope": (STD,
        "For a pitched sound, how fast harmonic levels fall with harmonic number separates mellow (fast fall) from buzzy "
        "or edgy (slow fall). A saw falls about 6 dB per octave of harmonic number; a low-pass makes it steeper. Using "
        "harmonic number makes it independent of the note played.",
        "Same family as spectral slope and harmonic roll-off descriptors (Peeters et al. 2011).",
        "Real data: opening the cutoff 1.1 → 2.3 kHz (Boing 1) read +3.7 dB/oct."),
    "richness": (STD,
        "More audible partials sound richer and more complex; drive, FM and opening a filter add partials. Partials "
        "more than 60 dB below the strongest contribute little and are largely masked.",
        "Harmonic counts and related 'number of partials' measures are common in timbre analysis (Peeters et al. 2011).",
        "Low-pass 3 kHz → 800 Hz: ×0.33 count; saw → square: ×0.5 (half the harmonics removed)."),
    "spread": (OURS,
        "Detuned copies (unison, chorus, oscillator drift) place several partials a few cents apart around every "
        "harmonic; averaged over time, each harmonic appears as a wider peak. The width in cents is the same for every "
        "harmonic of a given detune, so it does not depend on the note.",
        "Physics of summed detuned tones; no standard descriptor with this exact definition.",
        "7 voices ±20 cents: ×6.6; real data: unison detune 4 → 44 cents (Stories In One Voice) ×2.6."),
    "noisiness": (STD,
        "A periodic sound has energy only on its harmonic grid. Energy between the harmonics must come from noise, "
        "inharmonic partials (FM, ring mod), aliasing or heavy detune, which is what is heard as breathy, gritty or "
        "dirty.",
        "Same principle as the harmonics-to-noise ratio used for breathiness and hoarseness of voices (Yumoto et al. 1982).",
        "Raised by unison detune 0 → 50 cents (+6.2 dB, real data). Confound: fast tremolo adds sidebands between "
        "harmonics (+3.5 dB on a ±3 dB, 5 Hz tremolo)."),
    "attack": (STD,
        "How fast a note reaches full level decides whether it sounds struck or bowed. The 10 % → 90 % window ignores the "
        "noisy very start and the slow approach to the peak; the log scale reflects that doubling an attack sounds like a "
        "similar step whether it is short or long.",
        "Log attack time is one of the three main dimensions found in timbre-space studies (McAdams et al. 1995).",
        "5 ms → 300 ms linear attack: ×10.6 (the 10.7 ms analysis frame limits very short attacks)."),
    "decay": (OURS,
        "The speed of the initial fall decides how plucky vs held a note sounds. Measuring the time to half of the fall "
        "(in dB) gives a speed that does not depend on how deep the fall is.",
        "A half-life style envelope measure; no single standard definition.",
        "Real data: amp decay 2.9 → 10.3 s (Not Another String Machine) read slower."),
    "sustain": (STD,
        "The level kept while the key is held is the ADSR sustain stage as heard. Measuring it against the peak on a "
        "0.2 s-smoothed envelope separates it from tremolo.",
        "Direct reading of the amplitude envelope.",
        "A ±3 dB tremolo no longer lowers it; real data: amp sustain 0 → 15 % (Boing 1) read +48 dB."),
    "release": (STD,
        "Time to fall 40 dB after key-up is how long the sound lingers; it is the same idea as reverberation time (T60, "
        "time to fall 60 dB), shortened because only 0.5 s follows note 1.",
        "Decay-time measures (T60/EDT) are standard in room acoustics (ISO 3382-1).",
        "Real data: amp release 31 ms → 2.83 s (Vocal Saw): ×13.7 (capped by the window)."),
    "tail": (STD,
        "How much energy remains after key-up is what is heard as ring-out or wash; it complements release time (amount "
        "vs duration).",
        "Energy-ratio measures after an offset are the basis of room-acoustics clarity measures (ISO 3382-1).",
        "Real data: release edits read +12 to +18 dB."),
    "onset_bright": (OURS,
        "A filter envelope opens the filter at note start and then closes it, so the first ~100 ms are brighter than the "
        "rest: the 'pluck', 'wow' or 'quack'. Comparing brightness at the start with the end of the note isolates that.",
        "Related to spectral-flux and attack-brightness descriptors (McAdams et al. 1995; Peeters et al. 2011).",
        "A decaying bright layer added at onset read up; real data: filter env amount 0 → +19 st (Vocal Saw) +0.67 oct."),
    "sweep_time": (OURS,
        "How long the brightness stays above its final value is the speed of the filter sweep (filter envelope decay).",
        "Own construction.",
        "Real data: filter-envelope edits move it; known to be fragile with strong unison beating."),
    "movement": (STD,
        "An LFO on the cutoff, wavetable motion or drift make the spectral balance change over time; the standard "
        "deviation of brightness captures how much it moves.",
        "Spectral variation over time (spectral flux) is one of the main timbre dimensions (McAdams et al. 1995).",
        "Real data: LFO and drift edits move it. Does not tell slow from fast movement."),
    "tremolo": (STD,
        "Periodic amplitude change is heard as tremolo or pulsing. Removing a 0.4 s running median keeps fluctuations "
        "faster than about 2.5 Hz and follows decays, so a pluck's fall is not counted.",
        "Amplitude fluctuations are perceived most strongly around 4 Hz (fluctuation strength, Zwicker & Fastl).",
        "±3 dB at 5 Hz (6 dB peak-to-peak) read 5.7 dB."),
    "beating": (OURS,
        "Two partials a few cents apart add up to a tone whose level pulses at their difference frequency (beats). "
        "Unison and chorus create many such pairs inside every harmonic: shimmer, thickness. Subtracting the total level "
        "removes whole-sound tremolo, so only pulsing inside harmonics remains.",
        "Physics of beats; no standard descriptor with this definition.",
        "7-voice unison ±20 cents: +9 dB; a pure tremolo did not raise it."),
    "width": (STD,
        "The side signal (L − R) is non-zero only where the channels differ; its energy relative to the mid signal is the "
        "usual mid/side measure of stereo width shown on mixing meters.",
        "Mid/side analysis is standard in stereo recording and metering.",
        "A mono sound vs a partly decorrelated copy: from −40 dB (mono) to −7 dB."),
    "correlation": (STD,
        "Identical channels sound narrow and centred; the less alike they are, the more diffuse and spacious. Their "
        "correlation measures that directly.",
        "Inter-aural cross-correlation (IACC) is the standard objective correlate of apparent source width (ISO 3382-1).",
        "Partly decorrelated copy: −0.23."),
}
for _b in ("sub", "bass", "lowmid", "mid", "uppermid", "presence", "air"):
    WHY[_b] = _BAND_WHY
WHY["sub"] = (STD, _BAND_WHY[1], _BAND_WHY[2], "Adding a sub oscillator: +24 dB (and bass +5 dB); a −6 dB gain moved no band.")
WHY["uppermid"] = (STD, _BAND_WHY[1], _BAND_WHY[2], "Low-pass 3 kHz → 800 Hz: −35 dB.")
WHY["presence"] = (STD, _BAND_WHY[1], _BAND_WHY[2], "Low-pass 3 kHz → 800 Hz: −23 dB; real data: cutoff opened 1.1 → 2.3 kHz +7 dB.")
WHY["bass"] = (STD, _BAND_WHY[1], _BAND_WHY[2], "Adding a sub oscillator: +5 dB; real data: lowering a high-pass cutoff +3 dB.")
WHY["mid"] = (STD, _BAND_WHY[1], _BAND_WHY[2], "A resonant peak at 1.5 kHz: +4.5 dB.")
WHY["lowmid"] = (STD, _BAND_WHY[1], _BAND_WHY[2], "Earlier pilot run: turning a bright oscillator layer down 18 dB (Station) raised the low-mid share by 6 dB.")
WHY["air"] = (STD, _BAND_WHY[1], _BAND_WHY[2], "No clean check yet: in our synthetic tests and pilot sounds the air band stayed below the −30 dB masking floor, so its changes were ignored.")

RESEARCH_MODELS = [  # key, label, what it rates, where it comes from
    ("ac_brightness", "Brightness", "how bright the sound is", "Audio Commons timbral model (regression on listener ratings)"),
    ("ac_warmth", "Warmth", "how warm the sound is", "Audio Commons timbral model (regression on listener ratings)"),
    ("ac_depth", "Depth", "how deep the sound is", "Audio Commons timbral model (regression on listener ratings)"),
    ("ac_boominess", "Boominess", "how boomy the sound is", "Audio Commons timbral model (regression on listener ratings)"),
    ("ac_hardness", "Hardness", "how hard/forceful the attacks are", "Audio Commons timbral model (regression on listener ratings)"),
    ("ac_sharpness", "Sharpness", "how sharp the sound is", "Audio Commons timbral model (regression on listener ratings)"),
    ("ac_roughness", "Roughness", "how rough the sound is", "Audio Commons timbral model (regression on listener ratings)"),
    ("ac_reverb", "Reverb", "whether the sound is reverberant (0..1)", "Audio Commons classifier"),
    ("mq_loudness_sone", "Loudness (sone)", "perceived loudness", "MOSQITO: Zwicker model, ISO 532-1 (standard)"),
    ("mq_sharpness_acum", "Sharpness (acum)", "perceived sharpness", "MOSQITO: DIN 45692 (standard)"),
    ("mq_roughness_asper", "Roughness (asper)", "fast (15-300 Hz) amplitude fluctuation heard as roughness",
     "MOSQITO: Daniel & Weber model"),
]
# Expectations written before running the check (example key -> research model -> expected sign)
EXPECT = {
    "filter_down": {"ac_brightness": -1, "ac_sharpness": -1, "mq_sharpness_acum": -1, "ac_warmth": +1},
    "filter_up": {"ac_brightness": +1, "ac_sharpness": +1, "mq_sharpness_acum": +1, "ac_warmth": -1},
    "sub": {"ac_depth": +1, "ac_boominess": +1}, "hp": {"ac_depth": -1, "ac_boominess": -1, "ac_warmth": -1},
    "noise": {"ac_sharpness": +1, "mq_sharpness_acum": +1, "ac_brightness": +1},
    "drive": {"ac_roughness": +1, "mq_roughness_asper": +1, "ac_brightness": +1},
    "attack": {"ac_hardness": -1}, "sustain": {"ac_hardness": +1}, "reverb": {"ac_reverb": +1},
    "level": {"mq_loudness_sone": -1}, "unison": {"ac_roughness": +1}, "tremolo": {"mq_roughness_asper": +1},
}
AGREE = [("ac_brightness", "brightness"), ("ac_sharpness", "brightness"), ("mq_sharpness_acum", "brightness"),
         ("ac_brightness", "tilt"), ("ac_warmth", "tilt"), ("ac_warmth", "lowmid"), ("ac_depth", "fundamental"),
         ("ac_depth", "bass"), ("ac_boominess", "bass"), ("ac_hardness", "attack"), ("ac_reverb", "release"),
         ("ac_reverb", "tail"), ("mq_loudness_sone", "loudness"), ("ac_roughness", "richness"),
         ("mq_roughness_asper", "beating"), ("mq_roughness_asper", "noisiness")]


def research_section(tb: dict, recs: list[dict], path: Path = Path("data/eda/research_features_check.json")) -> str:
    """Published-model ratings: what they are, and how they behaved on our clear examples and pilot edits."""
    import html as _h
    from scipy.stats import spearmanr
    e = _h.escape
    rows = "".join(f"<tr><td>{e(lab)}</td><td>{e(what)}</td><td>{e(src)}</td></tr>" for _, lab, what, src in RESEARCH_MODELS)
    intro = f"""<h2 id="research">Research-backed perceptual ratings</h2>
<p>Besides our own measurements, every audible edit is now also rated with two published toolboxes, so that the
words they rate come with perceptual evidence rather than our own definitions:
<b>Audio Commons timbral models</b> (Pearce, Brookes &amp; Mason, University of Surrey; models fitted to listener
ratings of each word, on general sound effects — not synth edits) and <b>MOSQITO</b> (standardised psychoacoustic
metrics). Their changes are given to the LLM as a separate line ("perceptual ratings"), and the request check uses
them for the words they cover (warm, hard, deep, boomy, rough, sharp, reverberant).</p>
<div class="tablewrap"><table><tr><th>Rating</th><th>What it rates</th><th>Source</th></tr>{rows}</table></div>"""
    if not path.exists():
        return intro
    D = json.loads(path.read_text())
    dl = lambda x: {k: x["after"][k] - x["before"][k] for k in x["before"]}
    exp_rows, ok, tot = [], 0, 0
    for key, exp in EXPECT.items():
        if key not in D["textbook"]:
            continue
        dd = dl(D["textbook"][key])
        cells = []
        for f, sgn in exp.items():
            good = bool(np.sign(dd[f]) == sgn and abs(dd[f]) > 1e-9)
            ok, tot = ok + good, tot + 1
            cells.append(f"{e(f)} {dd[f]:+.2f} {'✓' if good else '✗'}")
        exp_rows.append(f"<tr><td>{e(key)}</td><td>{' · '.join(cells)}</td></tr>")
    ours = {("textbook", k): m["delta"] for k, m in tb.items()}
    ours.update({("pilot", r["id"]): r["delta"] for r in recs})
    agree_rows = []
    for rf, of in AGREE:
        xs, ys = [], []
        for (src, key), od in ours.items():
            x = D.get(src, {}).get(key)
            if x is not None and of in od:
                xs.append(dl(x)[rf]); ys.append(od[of])
        rho = spearmanr(xs, ys).statistic if len(xs) > 5 else float("nan")
        agree_rows.append(f"<tr><td>{e(rf)}</td><td>{e(of)}</td><td>{rho:+.2f}</td><td>{len(xs)}</td></tr>")
    return intro + f"""
<h3>Check 1 — do the ratings move as their words say, on our clear examples?</h3>
<p>Expected directions were written down before running the models. Result: <b>{ok}/{tot}</b> as expected.
The one miss is our expectation, not the model: unison beating is slow (below ~10 Hz), while psychoacoustic
roughness is about faster fluctuation (15–300 Hz), so unison is not 'rough' in that sense. A −8 dB volume change
left every timbre rating unchanged.</p>
<div class="tablewrap"><table><tr><th>Clear example</th><th>Rating change (✓ = as expected)</th></tr>{''.join(exp_rows)}</table></div>
<h3>Check 2 — do they agree with our own measurements?</h3>
<p>Spearman correlation of the changes over the clear examples and the pilot edits. Spectral words agree well
(brightness, sharpness, warmth vs tilt, depth, boominess, loudness). Hardness vs our attack time and reverb vs our
tail are weak (different constructs; and our 0.5–1 s after key-up is short for reverb). Psychoacoustic roughness
does not match our beating or noisiness — so 'rough' is checked with the research model, not ours.
Caveat: the Audio Commons reverb rating behaves like a yes/no classifier and sometimes flips on synth sounds.</p>
<div class="tablewrap"><table><tr><th>Research rating</th><th>Our feature</th><th>ρ</th><th>n</th></tr>{''.join(agree_rows)}</table></div>"""


REFS = [
    "Cartwright, M. & Pardo, B. (2013). Social-EQ: crowdsourcing an equalization descriptor map. ISMIR.",
    "Daniel, P. & Weber, R. (1997). Psychoacoustical roughness: implementation of an optimized model. Acustica 83.",
    "DIN 45692: Measurement technique for the simulation of the auditory sensation of sharpness.",
    "ISO 532-1: Acoustics — Methods for calculating loudness — Zwicker method.",
    "MOSQITO — Modular Sound Quality Integrated Toolbox (Green Forge Coop), python package mosqito.",
    "Pearce, A., Brookes, T. & Mason, R. Audio Commons timbral models (University of Surrey, Audio Commons project, "
    "2017–2019), python package timbral_models.",
    "Grey, J. M. (1977). Multidimensional perceptual scaling of musical timbres. JASA 61(5).",
    "ISO 226: Acoustics — Normal equal-loudness-level contours.",
    "ISO 3382-1: Acoustics — Measurement of room acoustic parameters (T60, EDT, clarity, IACC).",
    "McAdams, S., Winsberg, S., Donnadieu, S., De Soete, G. & Krimphoff, J. (1995). Perceptual scaling of synthesized "
    "musical timbres: common dimensions, specificities, and latent subject classes. Psychological Research 58.",
    "Peeters, G., Giordano, B., Susini, P., Misdariis, N. & McAdams, S. (2011). The Timbre Toolbox: extracting audio "
    "descriptors from musical signals. JASA 130(5).",
    "Pollard, H. F. & Jansson, E. V. (1982). A tristimulus method for the specification of musical timbre. Acustica 51.",
    "Schubert, E. & Wolfe, J. (2006). Does timbral brightness scale with frequency and spectral centroid? Acta Acustica "
    "united with Acustica 92.",
    "Yumoto, E., Gould, W. J. & Baer, T. (1982). Harmonics-to-noise ratio as an index of the degree of hoarseness. JASA 71.",
    "Zacharakis, A., Pastiadis, K. & Reiss, J. D. (2014). An interlanguage study of musical timbre semantic dimensions "
    "and their acoustic correlates. Music Perception 31(4).",
    "Zwicker, E. & Fastl, H. Psychoacoustics: Facts and Models. Springer.",
]


def _knobs_for(feature: str) -> list[str]:
    labels = []
    for k in KNOBS.values():
        if k.editable and feature in k.targets:
            lab = re.sub(r"\s+\d+\b", "", k.label).replace("Osc ", "Oscillator ")
            if lab not in labels:
                labels.append(lab)
    return labels


# ------------------------------------------------------------------ signals for the pictures
def _load(path: Path) -> np.ndarray:
    y, _ = sf.read(path, always_2d=True)
    return y.T


def _seg(x: np.ndarray, sr: int, cfg: RenderConfig, note: int = 0):
    s, o, e = (int(t * sr) for t in cfg.segments()[note])
    return x[:, s:o], x[:, o:e]


def _style(ax, xlabel="", ylabel=""):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, color=INK2, fontsize=8.5)
    ax.set_ylabel(ylabel, color=INK2, fontsize=8.5)


def _legend(ax):
    leg = ax.legend(fontsize=8, frameon=False, loc="best")
    for t in leg.get_texts():
        t.set_color(INK)


def _rms_db(mono: np.ndarray) -> np.ndarray:
    return F._frames_db(mono)


def _pic(feature: str, b: np.ndarray, a: np.ndarray, sr: int, cfg: RenderConfig, rec: dict) -> str:
    import librosa
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 2.7), dpi=110)
    fig.patch.set_facecolor(SURFACE)
    fps = sr / F.HOP
    note = cfg.events[0].note
    f0n = 440 * 2 ** ((note - 69) / 12)
    hb, ha = _seg(b, sr, cfg)[0].mean(0), _seg(a, sr, cfg)[0].mean(0)
    title = ""

    group = next(g for g, fs in GROUPS if feature in fs)
    if feature in ("loudness", "attack", "decay", "sustain", "release", "tail", "tremolo"):
        t = np.arange(len(_rms_db(b.mean(0)))) / fps
        for x, c, lab in ((b, C_BEFORE, "before"), (a, C_AFTER, "after")):
            ax.plot(t, _rms_db(x.mean(0)), color=c, lw=1.6, label=lab)
        for ev in cfg.events:
            ax.axvline(ev.start_s, color=GRID, lw=1); ax.axvline(ev.end_s, color=INK2, lw=0.8, ls=":")
        ax.set_ylim(max(min(_rms_db(b.mean(0)).max(), _rms_db(a.mean(0)).max()) - 70, -120), None)
        _style(ax, "time (s)   (grey: key down · dotted: key up)", "level (dB RMS)")
        if feature == "tremolo":
            ax.set_xlim(cfg.events[0].start_s, cfg.events[0].end_s + 0.3)
        title = "Level over time (both notes)"
    elif feature in ("onset_bright", "sweep_time", "movement"):
        for x, c, lab in ((b, C_BEFORE, "before"), (a, C_AFTER, "after")):
            m = x.mean(0)
            S = np.abs(librosa.stft(m, n_fft=F.N_FFT, hop_length=F.HOP)) ** 2
            fr = librosa.fft_frequencies(sr=sr, n_fft=F.N_FFT)
            cen = (fr[:, None] * S).sum(0) / (S.sum(0) + 1e-12)
            db = _rms_db(m)[: len(cen)]
            cen = np.where(db > db.max() - 30, cen, np.nan)
            ax.plot(np.arange(len(cen)) / fps, cen, color=c, lw=1.5, label=lab)
        for ev in cfg.events:
            ax.axvline(ev.start_s, color=GRID, lw=1); ax.axvline(ev.end_s, color=INK2, lw=0.8, ls=":")
        ax.set_yscale("log")
        _style(ax, "time (s)", "centroid (Hz)")
        title = "Brightness (spectral centroid) over time, loud parts only"
    elif feature in ("width", "correlation"):
        win = int(0.05 * sr)
        for x, c, lab in ((b, C_BEFORE, "before"), (a, C_AFTER, "after")):
            n = x.shape[1] // win
            L, R = x[0, : n * win].reshape(n, win), x[1, : n * win].reshape(n, win)
            if feature == "width":
                M, S = (L + R) / 2, (L - R) / 2
                v = np.maximum(10 * np.log10((S ** 2).mean(1) + 1e-12) - 10 * np.log10((M ** 2).mean(1) + 1e-12), -40)
                ylab = "side vs mid (dB)"
            else:
                Lc, Rc = L - L.mean(1, keepdims=True), R - R.mean(1, keepdims=True)
                v = (Lc * Rc).sum(1) / (np.sqrt((Lc ** 2).sum(1) * (Rc ** 2).sum(1)) + 1e-12)
                ylab = "L/R correlation"
            loud = (L ** 2 + R ** 2).mean(1) > 1e-7
            ax.plot(np.arange(n) * 0.05, np.where(loud, v, np.nan), color=c, lw=1.5, label=lab)
        _style(ax, "time (s)", ylab)
        title = "Per 50 ms window"
    elif feature == "spread":
        for x, c, lab in ((hb, C_BEFORE, "before"), (ha, C_AFTER, "after")):
            P = F._ltas(x, 32768); fr = librosa.fft_frequencies(sr=sr, n_fft=32768)
            f0, _ = F._pick_f0(P, fr, note)
            h = max(1, int(np.ceil(600 / f0)))  # a harmonic around 600 Hz-1 kHz
            sel = np.abs(fr - h * f0) <= 0.3 * f0
            cents = 1200 * np.log2(fr[sel] / (h * f0))
            ax.plot(cents, 10 * np.log10(P[sel] + 1e-14), color=c, lw=1.5, label=f"{lab} (harmonic {h})")
        _style(ax, "cents from the harmonic", "level (dB)")
        title = "Zoom on one harmonic: detuned copies widen the peak"
    elif feature in ("fundamental", "oddeven", "harmslope", "richness", "resonance"):
        hs_all = []
        for x in (hb, ha):
            P = F._ltas(x, 32768); fr = librosa.fft_frequencies(sr=sr, n_fft=32768)
            f0, _ = F._pick_f0(P, fr, note)
            H = int(min(12000, fr[-1] - f0) // f0)
            A = np.array([P[np.abs(fr - h * f0) < 0.5 * f0].sum() for h in range(1, H + 1)]) + 1e-14
            hs_all.append(10 * np.log10(A))
        ref = hs_all[0].max()
        n = min(40, len(hs_all[0]), len(hs_all[1]))
        hh = np.arange(1, n + 1)
        ax.bar(hh - 0.2, hs_all[0][:n] - ref, width=0.38, color=C_BEFORE, label="before", bottom=0)
        ax.bar(hh + 0.2, hs_all[1][:n] - ref, width=0.38, color=C_AFTER, label="after", bottom=0)
        ax.set_ylim(-80, 5)
        _style(ax, "harmonic number", "level (dB, before's max = 0)")
        title = "Energy per harmonic (note 1)"
    else:  # spectrum views: brightness, tilt, rolloff, bands, noisiness
        zoom = feature == "noisiness"
        for x, c, lab in ((hb, C_BEFORE, "before"), (ha, C_AFTER, "after")):
            P = F._ltas(x, 8192); fr = librosa.fft_frequencies(sr=sr, n_fft=8192)
            if not zoom:  # 1/12-octave smoothing: shows the spectral envelope instead of the harmonic comb
                cs = np.concatenate([[0], np.cumsum(P)])
                lo = np.searchsorted(fr, fr * 2 ** (-1 / 24)); hi = np.searchsorted(fr, fr * 2 ** (1 / 24), side="right")
                P = (cs[hi] - cs[lo]) / np.maximum(hi - lo, 1)
            ax.plot(fr[1:], 10 * np.log10(P[1:] + 1e-14), color=c, lw=1.6 if not zoom else 1.2, label=lab)
        if zoom:
            ax.set_xlim(0.4 * f0n, 12.5 * f0n)
            for k in range(1, 13):
                ax.axvline(k * f0n, color=GRID, lw=0.8, zorder=0)
            _style(ax, "frequency (Hz) — grey lines: harmonics of the note", "level (dB)")
            title = "Spectrum zoom: energy between the harmonic lines is 'noise'"
        else:
            ax.set_xscale("log"); ax.set_xlim(30, 20000)
            if feature in F.BANDS:
                lo, hi = F.BANDS[feature]
                ax.axvspan(max(lo, 30), hi, color="#eeede9", zorder=0)
            if feature in ("brightness", "rolloff"):
                for fb, c in ((rec["features_before"][feature], C_BEFORE), (rec["features_after"][feature], C_AFTER)):
                    ax.axvline(2 ** fb - 1, color=c, lw=1.2, ls="--")
            _style(ax, "frequency (Hz)" + ("  — shaded: this band" if feature in F.BANDS else
                                          "  — dashed: the measured value" if feature in ("brightness", "rolloff") else ""),
                   "level (dB)")
            title = "Average spectrum of note 1 (1/12-octave smoothed)"
        lo_y = max(ax.get_ylim()[1] - 90, ax.get_ylim()[0])
        ax.set_ylim(lo_y, None)
    _legend(ax)
    ax.set_title(title, fontsize=9, color=INK2, loc="left")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=SURFACE)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _overview_chart(counts: list[tuple[str, int]], n: int) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 6.2), dpi=110)
    fig.patch.set_facecolor(SURFACE)
    names = [k for k, _ in counts][::-1]
    vals = [v for _, v in counts][::-1]
    ax.barh(names, vals, color=C_BEFORE, height=0.62)
    for i, v in enumerate(vals):
        ax.text(v + 0.2, i, str(v), va="center", fontsize=7.5, color=INK2)
    _style(ax, f"edits where the feature changed audibly (of {n})", "")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=8, colors=INK)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=SURFACE)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


# ------------------------------------------------------------------ page
def build(run: Path) -> Path:
    recs = [json.loads(l) for l in (run / "examples.jsonl").open()]
    recs = [r for r in recs if r.get("audio", True) and (run / "audio" / f"{r['id']}_after.wav").exists()]
    cfg = RenderConfig()
    sr = cfg.sample_rate
    n = len(recs)
    thr = lambda r: r.get("thresholds") or F.noise_thresholds(r["noise"])
    ratio = lambda r, k: abs(r["delta"].get(k, 0.0)) / thr(r).get(k, F.THRESHOLDS[k])  # older runs lack newer features
    heard = {k: sum(k in r["audible"] for r in recs) for k in F.FEATURES}
    counts = sorted(heard.items(), key=lambda kv: -kv[1])
    e = html.escape

    # clear single-change examples on Init Saw (rendered now, audio written next to the run's audio)
    from .pipeline import _wav
    from .render import SurgeRenderer
    renderer = SurgeRenderer()
    tb, tb_ex = {}, {ex.key: ex for ex in TB.EXAMPLES}
    for ex in TB.EXAMPLES:
        m = TB.render(ex, renderer)
        tb[ex.key] = m
        _wav(run / "audio" / f"tb_{ex.key}_before.wav", m["before"], sr)
        _wav(run / "audio" / f"tb_{ex.key}_after.wav", m["after"], sr)
        gap = np.zeros((2, int(0.6 * sr)))
        _wav(run / "audio" / f"tb_{ex.key}_ab.wav", np.concatenate([m["before"], gap, m["after"]], axis=1), sr)
    tb_pick = TB.pick(tb)
    print(f"  clear examples rendered: {len(tb)}; features with one: {len(tb_pick)}/{len(F.FEATURES)}")

    toc, sections, rows = [], [], []
    for group, feats in GROUPS:
        toc.append(f"<li><b>{e(group)}</b>: " + ", ".join(f'<a href="#{k}">{e(DOC[k][0])}</a>' for k in feats) + "</li>")
        body = []
        for k in feats:
            name, unit, purpose, pseudo, math, caveat = DOC[k]
            up, down, _ = F._WORDS[k]
            knobs = _knobs_for(k)
            rows.append(f"<tr><td><a href='#{k}'>{e(name)}</a></td><td>{say_html(k, big=False)}</td>"
                        f"<td>{e(group.split(' ')[0])}</td><td>{e(unit)}</td>"
                        f"<td>{F.THRESHOLDS[k]:g}</td><td>{e(up)} / {e(down)}</td><td>{heard[k]}</td></tr>")
            targeted = [r for r in recs if k in r["audible"][:3]
                        and any(k in KNOBS[c["param"]].targets for c in r["changes"])]
            side = [r for r in recs if k in r["audible"]]
            pool, how = ((targeted, "targets") if targeted else (side, "side") if side else (recs, "none"))
            best = max(pool, key=lambda r: ratio(r, k))
            rb = ratio(best, k)
            how_txt = {"targets": "The edit changed a knob meant to move this feature, and it is one of the edit's 3 biggest effects.",
                       "side": "Side effect: no pilot edit targeted this feature as a main effect; this edit moved it along the way.",
                       "none": "No pilot edit moved this feature audibly."}[how]
            # clear example
            tkey = tb_pick.get(k)
            if tkey:
                tm, tex = tb[tkey], tb_ex[tkey]
                tr = abs(tm["delta"][k]) / tm["thresholds"][k]
                td = tm["delta"][k]
                tshown = f"×{2 ** td:.2f}" if k in F._LOG2 else f"{td:+.2f} {unit}"
                tpng = _pic(k, tm["before"], tm["after"], sr, cfg, dict(features_before=tm["f0"], features_after=tm["f1"]))
                others = [x for x in tm["audible"] if x != k][:3]
                clear = f"""<div class="example clear"><span class="lbl">Clear example — one change on a plain saw (Surge “Init Saw”)</span>
<b>{e(tex.change)}</b><br>Measured: {tshown} = {tr:.1f}× its threshold{(' · also moved: ' + e(', '.join(others))) if others else ' · nothing else moved audibly'}.
<img src="data:image/png;base64,{tpng}" alt="{e(name)}: clear example">
<div class="players"><span>before</span><audio controls preload="none" src="audio/tb_{tkey}_before.wav"></audio>
<span>after</span><audio controls preload="none" src="audio/tb_{tkey}_after.wav"></audio>
<span>A→B</span><audio controls preload="none" src="audio/tb_{tkey}_ab.wav"></audio></div></div>"""
            else:
                clear = f"""<div class="example clear"><span class="lbl">Clear example</span>{e(TB.NO_CLEAN.get(k, 'No clean single-change example yet.'))}</div>"""
            b = _load(run / "audio" / f"{best['patch_id']}_before.wav")
            a = _load(run / "audio" / f"{best['id']}_after.wav")
            png = _pic(k, b, a, sr, cfg, best)
            d = best["delta"].get(k, 0.0)
            shown = f"×{2 ** d:.2f}" if k in F._LOG2 else f"{d:+.2f} {unit}"
            word = (up if d > 0 else down)
            status = (f"<b>{'much' if rb >= 5 else 'noticeably' if rb >= 2 else 'slightly'} {e(word)}</b>"
                      if rb >= 1 else "<b>below the audibility threshold</b> (no pilot edit moved this feature audibly)")
            body.append(f"""
<section id="{k}">
<h3>{e(name)} <span class="unit">{e(unit)}</span></h3>
{say_html(k)}
<p class="purpose">{e(purpose)}</p>
<div class="why"><div class="whyhead">Why it measures this <span class="tag {'tag-ours' if WHY[k][0] == OURS else 'tag-proxy' if WHY[k][0] == PROXY else ''}">{e(WHY[k][0])}</span></div>
<p>{e(WHY[k][1])}</p>
<div><span class="lbl">Evidence</span>{e(WHY[k][2])}</div>
<div><span class="lbl">Our check</span>{e(WHY[k][3])}</div></div>
<div class="how"><div><span class="lbl">In words</span>{e(pseudo)}</div>
<div><span class="lbl">Exactly</span><code>{e(math)}</code></div>
<div><span class="lbl">Audible if it changes by</span>{F.THRESHOLDS[k]:g} {e(unit)}{' (as a ratio: ×' + format(2 ** F.THRESHOLDS[k], '.2f') + ')' if k in F._LOG2 else ''}
 — raised per patch to 3× the change between repeated renders of the unchanged patch</div>
<div><span class="lbl">Fact given to the LLM</span>“{e(up)}” / “{e(down)}”</div>
<div><span class="lbl">Knobs we edit that move it</span>{e(', '.join(knobs)) if knobs else '<i>none yet: no edit type targets it</i>'}</div>
{f'<div><span class="lbl">Watch out</span>{e(caveat)}</div>' if caveat else ''}</div>
{clear}
<div class="example"><span class="lbl">From our data</span>
<img src="data:image/png;base64,{png}" alt="{e(name)}: before vs after (pilot data)">
<i>{e(how_txt)}</i><br>
<b>{e(best['patch'])}</b> ({e(best['category'])}): <code>{e(best['edit_human'].replace(chr(10), ' | '))}</code><br>
Measured: {shown} = {rb:.1f}× its threshold → {status}.
<div class="players"><span>before</span><audio controls preload="none" src="audio/{best['patch_id']}_before.wav"></audio>
<span>after</span><audio controls preload="none" src="audio/{best['id']}_after.wav"></audio>
<span>A→B</span><audio controls preload="none" src="audio/{best['id']}_ab.wav"></audio></div>
<small>All facts for this edit: {e(best['effect'])}</small></div>
</section>""")
        sections.append(f"<h2>{e(group)}</h2>" + "".join(body))
        print(f"  {group}: done")

    page = run / "audio_features.html"
    page.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Audio Features</title>
<style>
:root {{ color-scheme: light; --surface:{SURFACE}; --ink:{INK}; --ink2:{INK2}; --line:{GRID}; --soft:#f3f2ee; }}
body {{ background: var(--surface); color: var(--ink); font: 15px/1.55 -apple-system, system-ui, sans-serif;
       margin: 0 auto; max-width: 900px; padding: 24px 16px 80px; }}
h1 {{ font-size: 26px; margin: 0 0 4px; }} h2 {{ margin-top: 48px; border-bottom: 1px solid var(--line); padding-bottom: 6px; }}
h3 {{ margin: 0 0 4px; font-size: 18px; }} .unit {{ font-weight: 400; color: var(--ink2); font-size: 13px; }}
section {{ border: 1px solid var(--line); border-radius: 10px; padding: 16px; margin: 18px 0; }}
.purpose {{ margin: 0 0 10px; }}
.say {{ display: flex; flex-wrap: wrap; align-items: baseline; gap: 6px 10px; margin: 8px 0 12px; }}
.say-lbl {{ color: var(--ink2); font-size: 12px; text-transform: uppercase; letter-spacing: .03em; }}
.say-w {{ font-size: 21px; font-weight: 650; line-height: 1.25; background: var(--soft); border: 1px solid var(--line);
          border-radius: 8px; padding: 3px 12px; }}
.why {{ border-left: 3px solid {C_BEFORE}; padding: 4px 0 4px 12px; margin: 0 0 12px; font-size: 14px; }}
.why p {{ margin: 4px 0 6px; }} .whyhead {{ font-weight: 600; }}
.tag {{ font-size: 11px; font-weight: 600; padding: 1px 7px; border-radius: 9px; background: #e3eefb; color: #1f5fae; margin-left: 6px; }}
.tag-ours {{ background: #fde9e0; color: #a4431b; }} .tag-proxy {{ background: #eeede9; color: {INK2}; }} .how div {{ margin: 3px 0; font-size: 14px; }}
.lbl {{ display: inline-block; min-width: 190px; color: var(--ink2); font-size: 12px; text-transform: uppercase;
        letter-spacing: .03em; margin-right: 6px; }}
code {{ font-size: 12.5px; background: var(--soft); padding: 1px 4px; border-radius: 4px; }}
img {{ width: 100%; height: auto; margin: 12px 0 6px; }}
.example {{ background: var(--soft); border-radius: 8px; padding: 10px 12px; font-size: 14px; margin-top: 10px; }}
.example.clear {{ background: #eef4fc; }}
.players {{ display: flex; flex-wrap: wrap; gap: 6px 10px; align-items: center; margin: 8px 0 4px; }}
.players span {{ font-size: 12px; color: var(--ink2); }} audio {{ height: 30px; width: 220px; max-width: 100%; }}
table {{ border-collapse: collapse; width: 100%; font-size: 13px; }} td, th {{ border-bottom: 1px solid var(--line);
        padding: 5px 6px; text-align: left; vertical-align: top; }} th {{ color: var(--ink2); font-weight: 600; }}
.tablewrap {{ overflow-x: auto; }} small {{ color: var(--ink2); }} a {{ color: {C_BEFORE}; }}
</style>
<h1>Audio Features</h1>
<p>The {len(F.FEATURES)} measurements we take on every rendered edit, what each one means, how it is computed, and a
real example from <code>{e(str(run))}</code> ({n} edits on {len({r['patch_id'] for r in recs})} patches).</p>
<p><b>How they are used.</b> Each patch is rendered before and after the edit (C3 held 2 s, C4 held 1.5 s). Every
feature is computed per note and averaged; the <i>change</i> (after − before) is what matters. A change counts as
<b>audible</b> when it exceeds the feature's threshold (raised per patch to 3× Surge's render-to-render randomness);
an edit is kept only if its biggest non-volume change is at least 3× its threshold. Audible changes become plain
facts for the LLM (biggest first, at most 6), and the LLM's request is later checked against them.</p>
<p><b>Status tags.</b> <span class="tag">Standard descriptor</span> = an established measure from timbre /
acoustics research, used with its usual meaning. <span class="tag tag-ours">Our construction</span> = defined here
for a specific synth behaviour; checked only on synthetic signals and our pilot data.
<span class="tag tag-proxy">Rough proxy</span> = a simplified stand-in for a perceptual quantity.</p>
<p><b>You'd say.</b> In big at the top of each feature: the everyday words a musician would generally use when
it goes up (▲) or down (▼). They are rough: they overlap between features and depend on the sound. The LLM is not
given these but the plain fact (the “Fact given to the LLM” line).</p>
<p><b>Two examples per feature.</b> <i>Clear example</i>: one deliberate change on a plain saw, so the
feature is the only (or main) thing that moves — use it to learn what the feature sounds like. <i>From our data</i>:
a real pilot edit, chosen among edits that were meant to move the feature; these are smaller and mixed with other
changes, like the training data.</p>
<p><small>Pictures: <span style="color:{C_BEFORE}">■ before</span> · <span style="color:{C_AFTER}">■ after</span>.
Each example is the edit that moved that feature most, so some show other changes too. Open this page from the run
folder so the audio players find their files.</small></p>
<ul>{''.join(toc)}<li><a href="#research"><b>Research-backed perceptual ratings</b></a></li></ul>
{research_section(tb, recs)}
<h2>Overview</h2>
<img src="data:image/png;base64,{_overview_chart(counts, n)}" alt="How often each feature changed audibly">
<div class="tablewrap"><table><tr><th>Feature</th><th>You'd say (up · down)</th><th>Group</th><th>Unit</th><th>Audible if Δ ≥</th>
<th>Fact (up / down)</th><th>Edits where audible (of {n})</th></tr>{''.join(rows)}</table></div>
{''.join(sections)}
<h2>References</h2>
<p><small>Cited from memory for orientation; check the exact details before citing in the report.</small></p>
<ul>{''.join(f"<li><small>{e(r)}</small></li>" for r in REFS)}</ul>
</html>""")
    return page


if __name__ == "__main__":
    print(build(Path(sys.argv[1] if len(sys.argv) > 1 else "data/runs/pilot_v2")))
