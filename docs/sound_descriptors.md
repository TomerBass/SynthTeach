# Sound changes and how to measure them

Goal: free vocabulary in the requests ("fatter", "hollow", "more 80s", "glassy") that is still backed by
measured facts. The LLM chooses the words; the measurements decide what is true and veto contradictions.

- **Part A** – procedures (what you can do to a synth sound) → what you hear → typical words → how to measure.
- **Part B** – measurements → what they capture in the audio → which procedures move them → words.
- **Part C** – extra renders needed, priorities, reliability, how the LLM uses it.

Measurement ids (S3, H9, M2, …) refer to Part B.
"In catalogue": ✓ = our edit generator can already make this change (`knobs.py`), ✗ = needs new knobs/edit types.

---

## Part A — procedures → measurements

### A1. Pitch and tuning
| Procedure (Surge) | What you hear | Typical words | Measure | In catalogue |
|---|---|---|---|---|
| Fine-detune one oscillator against another (osc pitch, a few cents) | slow beating between layers, thicker | fat, thick, chorused, detuned, sour (if large) | M5, H9 | ✗ |
| Oscillator drift | slow random pitch wander, slightly unstable | analog, vintage, alive, warbly, unstable | P2, M4 (random) | ✓ |
| Vibrato (LFO → pitch) | periodic pitch wobble | vibrato, wavering, singing, seasick (if deep) | P3 | partly (LFO rate/amount if routed) |
| Pitch envelope (env → pitch, fast decay) | pitch drop or rise at the onset | zap, laser, pew, punchy, kick-like, chirp | P4 | ✗ |
| Glide / portamento | pitch slides between notes | glide, slide, swoopy, legato | P5 (needs legato render) | ✗ |
| Layer an oscillator an octave down / sub | more weight under the note | deeper, bigger, heavier, more bottom | H6, H1, S5-sub | ✗ (octave) / ✓ (its level) |
| Layer an octave or fifth up | more upper harmonic emphasis, organ-like | brighter, hollow-ish (fifth), organ, bigger | H2, H5, S5 | ✗ |

### A2. Oscillator and harmonic content
| Procedure | What you hear | Typical words | Measure | In catalogue |
|---|---|---|---|---|
| Saw → square | odd harmonics only | hollow, woody, square, clarinet-like, nasal | H3 | ✗ (osc type/shape) |
| Saw/square → triangle/sine | fewer, weaker upper harmonics | soft, round, pure, flute-like, gentle, mellow | H4, H5, S3 | ✗ |
| Narrower pulse width | thinner, more nasal | thin, reedy, nasal, buzzy | H3, H4, S5-mid | ✗ |
| Pulse-width modulation | chorus-like movement inside one oscillator | shimmering, chorusy, moving, lush | M5, M2 | ✗ |
| Hard sync (raise sync ratio) | strong resonant formant-like peak, tearing when swept | aggressive, tearing, vocal, screaming lead | S6, S1, E3 | ✗ |
| FM amount up (integer ratio) | more harmonics, brighter, edgier | edgy, glassy, electric, brassy | H5, H4, S1 | ✗ |
| FM with non-integer ratio / ring mod | partials off the harmonic series | metallic, bell, clangy, robotic, inharmonic | H7, H8 | ✗ |
| Wavetable position / morph | spectral shape and formants change | vocal, glassy, digital, hollow, growly | S5, S9, H2 | ✗ |
| Noise level up | hiss on top of the tone | breathy, airy, hissy, noisy, windy | H8, S5-air, S8 | ✓ |
| Noise colour (filter the noise) | hiss vs rumble | hissy vs rumbly, sandy | residual tilt (H8 + S3 on residual) | ✗ |
| More unison voices | denser, bigger, wider | thicker, fatter, bigger, supersaw, wall of sound | H9, M5, W1 | ✓ |
| More unison detune | stronger beating, eventually out of tune | chorused, detuned, lush → sour, messy | H9, M5, H8 | ✓ |
| Change balance between oscillators | layer A vs layer B dominates | fuller, richer, layered, thinner | depends on layers (H, S5) | ✓ (osc levels) |
| Oscillator phase retrigger on/off | consistent vs varying onset/click per note | consistent punch vs organic, varied | L3, K5 | ✗ |
| Surge "Character" (warm/neutral/bright) | gentle tilt of the oscillator spectrum | warm vs bright, polished | S3, S1 | ✗ |

### A3. Filter and spectral shape
| Procedure | What you hear | Typical words | Measure | In catalogue |
|---|---|---|---|---|
| Low-pass cutoff up/down | top end opens/closes | brighter/darker, open/closed, muffled, dull, warm, airy | S1, S3, S4, S5 | ✓ |
| Filter slope 12 → 24 dB | steeper top-end cut | smoother/rounder vs sharper/more synthetic | S4, S3 | ✗ (filter type) |
| High-pass cutoff up | low end removed | thinner, lighter, cleaner low end, less boomy, small | S5-sub/bass, H1 | ✓ if filter is HP; type ✗ |
| Band-pass | only a band remains | telephone, radio, nasal, small, lo-fi | S2, S5 | ✗ |
| Notch / comb filter | holes in the spectrum, comb pattern | phasey, hollow, flangey, metallic | S6 (dips), S7 | ✗ |
| Resonance up | peak at the cutoff | resonant, whistling, squelchy, peaky, acid | S6 | ✓ |
| Filter envelope amount | brightness rises then falls on each note | pluck, wow, quack, squelch, zappy | E1, E2 | ✓ |
| Filter envelope decay | how fast that sweep closes | snappy vs slow sweep, bloom | E2 | ✓ (env2 decay) |
| Filter key tracking | high notes brighter or duller than low notes | balanced across keys, shrill highs, dull highs | K2 | ✗ (not editable yet) |
| Filter feedback / drive | saturation inside the filter, can self-oscillate | gritty, screaming, howling, unstable | D1, S6 | ✗ (`a_feedback`) |
| Formant-like filtering (Resonator FX, band-pass pairs) | vowel colour | vocal, talking, ooh/aah, choir-ish | S9 | ✗ |
| EQ: low shelf / low-mid / mid / presence / air | one band louder or quieter | bassy/boomy, muddy, boxy/honky, present/forward, harsh, sparkly/airy | S5 | ✗ (EQ FX) |
| Exciter FX | added upper harmonics | sparkle, presence, crisp | S5-presence/air, H5 | ✗ |

### A4. Amplitude envelope and dynamics
| Procedure | What you hear | Typical words | Measure | In catalogue |
|---|---|---|---|---|
| Attack time | fade-in vs instant start | soft, swelling, bowed, pad-like vs snappy, immediate, percussive | T1, L3 | ✓ |
| Decay time | length of the pluck | short, tight, clicky vs long, ringing | T3 | ✓ |
| Sustain level | held level vs pluck | plucky, percussive vs sustained, organ-like | T4 | ✓ |
| Release time | stops vs lingers after key-up | abrupt, tight, staccato vs ringing, lingering, smooth | T5, R2 | ✓ |
| Envelope curve shape | how the fade bends | snappier vs smoother contour | T2 | ✗ |
| Velocity → amplitude/filter | harder playing louder/brighter | dynamic, expressive, responsive vs flat | K1 | ✗ |
| Limiter / Conditioner FX | peaks squashed, denser | squashed, loud, dense, punchy (mild) | L2 | ✗ |
| Volume | level only | louder/quieter | L1 | ✓ (dropped as level-only) |

### A5. Modulation and movement
| Procedure | What you hear | Typical words | Measure | In catalogue |
|---|---|---|---|---|
| LFO → cutoff | brightness moves periodically | wah, wobble, sweeping, breathing, dubstep wobble | M2 | ✓ (rate/amount if routed) |
| LFO → amplitude | level pulses | tremolo, throbbing, pulsing; choppy/gated if fast & square | M1 | ✓ (if routed) |
| LFO → pan | sound moves left/right | autopan, swirling, moving around | M3 | ✗ |
| LFO rate | slow sweep vs fast flutter | slow, lazy vs fast, fluttery, trilling | M1/M2/P3 rate | ✓ |
| LFO shape sine → square → S&H | smooth vs stepped vs random motion | smooth vs choppy vs random, bubbly, computer-like | M4, M1/M2 shape | ✗ |
| Envelope → other targets (e.g. FM amount) | a timbre change that unfolds on each note | evolving, blooming, animated | E3, E1 | ✗ |

### A6. Distortion, saturation, digital
| Procedure | What you hear | Typical words | Measure | In catalogue |
|---|---|---|---|---|
| Waveshaper drive up | more harmonics, louder top, flattened peaks | driven, saturated, crunchy, fuzzy, aggressive, dirty | D1 (H5 + L2), S1 | ✓ |
| Waveshaper type: soft / asymmetric / hard / fold | warm vs harsh vs metallic distortion | warm/tube vs harsh/fuzz vs folded/metallic | D2 (even harmonics), H5, H7 | ✗ |
| Distortion on chords | intermodulation between notes | dirty, gritty, messy chords | D3 (needs chord render) | ✓ drive / ✗ render |
| Bitcrush (bit depth) | noise that follows the signal | lo-fi, crunchy, 8-bit, gritty | D5 | ✗ |
| Sample-rate reduction | mirrored partials (aliasing) | aliasy, metallic, retro digital | D6, H7 | ✗ |
| Wavefolding | complex, shifting upper harmonics | buchla-like, metallic, complex | H5, H7 | ✗ |

### A7. Stereo and space
| Procedure | What you hear | Typical words | Measure | In catalogue |
|---|---|---|---|---|
| Unison spread / oscillator pan | wider image | wide, spacious, big, stereo | W1, W2 | ✗ |
| Pan | image moves to one side | left, right, off-centre | W3 | ✗ |
| Chorus | detuned copies, wider | lush, chorused, thick, 80s, shimmering | M5, W2, H9 | ✗ |
| Ensemble | dense multi-voice chorus | string-machine, lush, vintage | M5, W2 | ✗ |
| Phaser | moving notches | swooshy, phasey, jet, swirling | M2 + moving dips (S6/S7 over time) | ✗ |
| Flanger | sweeping comb | jet plane, metallic swoosh | moving comb (S7 over time), M2 | ✗ |
| Delay time/feedback/mix | repeats after the note | echo, slapback, dub, spacey, bouncing | R3 | ✗ |
| Reverb size/decay | longer, diffuse tail | roomy, big hall, cavernous, washed out | R1, R6 | ✗ |
| Reverb mix | more space vs upfront | distant, wet, ambient vs dry, close, upfront | R2 | ✗ |
| Reverb damping | dark vs bright tail | dark reverb vs bright, shimmery | R4 | ✗ |
| Mid-side / width tool | wider or narrower | wider/narrower, mono | W1, W4 | ✗ |

### A8. Voice and playing behaviour
| Procedure | What you hear | Typical words | Measure | In catalogue |
|---|---|---|---|---|
| Mono / legato vs poly | overlapping notes cut each other, no retrigger | mono, legato lead, smooth lines | K3 (legato render) | ✗ |
| Glide (see A1) | slides | glide, slide | P5 | ✗ |
| Key-tracked anything (filter, level) | sound changes across the keyboard | thin high notes, boomy low notes, balanced | K2 | ✗ |

---

## Part B — measurements → what they mean

Thresholds are **first guesses** for "audible" (to calibrate by ear and against per-patch render noise,
like the current 9 features). f0 is known from the MIDI note and the patch's octave/pitch settings, so
harmonic measures don't need a pitch tracker (a tracker is still useful to check).

### B-L. Level and dynamics
| Id | Measure | What it captures | Moved by | Words | Audible if Δ ≥ |
|---|---|---|---|---|---|
| L1 | Loudness (K-weighted RMS) | overall level | volume, drive, filter, osc levels | louder/quieter | 1 dB |
| L2 | Crest factor (peak / RMS) | peakiness; drops when clipped/limited | drive, limiter, unison (lower) | punchy, dynamic vs squashed, dense | 1.5 dB |
| L3 | Transient ratio (energy first 30 ms vs next 200 ms) | click/punch at the onset | attack, filter env, retrigger, pitch env | punchy, snappy, clicky vs soft | 2 dB |

### B-S. Spectral shape (time-averaged over the held note)
| Id | Measure | What it captures | Moved by | Words | Audible if Δ ≥ |
|---|---|---|---|---|---|
| S1 | Spectral centroid (octaves) | balance point of the spectrum | cutoff, waveform, drive, FM | bright/dark | 0.10 oct |
| S2 | Spectral spread | how wide the energy is spread | band-pass, resonance, layers | full vs narrow, focused | 15 % |
| S3 | Spectral tilt (dB per octave, regression) | overall slope; steadier than centroid | cutoff, waveform, Character, EQ | warm, mellow vs bright, harsh | 1 dB/oct |
| S4 | Roll-off (frequency below which 95 % of energy is) | how far up the content reaches | cutoff, slope, noise | dull, muffled vs airy, extended | 0.25 oct |
| S5 | Band energies, 7 bands: sub <60, bass 60–250, low-mid 250–500, mid 500–2k, upper-mid 2–4k, presence 4–8k, air >8k (share, dB) | where the energy is | EQ, cutoff, HP, sub osc, waveform | sub: deep, rumbling · bass: boomy, heavy · low-mid: muddy, warm · mid: boxy, honky, nasal · upper-mid: harsh, biting · presence: present, forward, edgy · air: airy, sparkly, sizzly | 2 dB per band |
| S6 | Resonant peak: strongest narrow peak of the smoothed spectrum above its baseline (freq, height dB, Q) | resonance, formant-like peaks; dips for notch/comb | resonance, sync, notch, comb | resonant, whistling, squelchy, nasal, peaky | 3 dB height or 1/6 oct move |
| S7 | Spectral contrast (peak vs valley per band) | defined partials vs smeared/noisy | noise, unison, comb, reverb | clear, defined vs smeared, washy | 2 dB |
| S8 | Spectral flatness | tone-like vs noise-like (auxiliary only; confounded by empty top end) | noise, bitcrush | noisy vs tonal | — (aux) |
| S9 | Formants F1/F2 (LPC peaks) | vowel colour | wavetable, formant filters, sync | vocal, ooh/aah, talking | 1/4 oct |
| S10 | Sharpness (Zwicker/DIN 45692, acum) | perceived sharpness; psychoacoustic brightness | cutoff, presence/air, drive | sharp, harsh, piercing vs soft | 0.1 acum |
| S11 | MFCC distance (before vs after) | overall "how different" (no single word) | anything | — (size of change) | calibrate |

### B-H. Harmonic structure (needs f0 → known from the note)
| Id | Measure | What it captures | Moved by | Words | Audible if Δ ≥ |
|---|---|---|---|---|---|
| H1 | Fundamental share (h1 / all harmonics) | body, weight of the note itself | HP, sub, waveform, cutoff | round, solid, weighty vs thin, hollow | 2 dB |
| H2 | Tristimulus T1/T2/T3 (h1 / h2–4 / h5+) | fundamental vs mid vs high harmonics | waveform, cutoff, FM | rounded vs full vs buzzy, brassy | 0.05 |
| H3 | Odd/even harmonic ratio | square-like hollowness vs saw-like fullness | waveform, PW, asymmetric drive | hollow, woody, square, clarinet vs full, saw-like | 3 dB |
| H4 | Harmonic roll-off slope (dB per octave of harmonic number) | how fast harmonics fade | waveform, cutoff, drive | mellow, soft vs buzzy, edgy | 2 dB/oct |
| H5 | Harmonic count above −60 dB of h1 | richness | drive, FM, cutoff, waveform | rich, complex vs simple, pure | 25 % |
| H6 | Sub-harmonic energy (f0/2, f0/4) | sub-octave layer | sub osc, octave layer | sub, deep, bigger bottom | 3 dB |
| H7 | Inharmonicity (energy of partials off the harmonic grid, peak-picked) | bell/metal partials | FM non-integer, ring mod, sync, folding, aliasing | metallic, bell, clangy, glassy | 2 dB |
| H8 | Noisiness / harmonic-to-noise (current feature) | noise between harmonics | noise osc, heavy detune, bitcrush | noisy, breathy, gritty vs clean, pure | 1.5 dB |
| H9 | Partial line width (−6 dB width of harmonic peaks) | detune spread inside each harmonic | unison voices/detune, chorus, drift | thick, fat, chorused, smeared | 30 % |

### B-P. Pitch (f0 track, pYIN)
| Id | Measure | What it captures | Moved by | Words | Audible if Δ ≥ |
|---|---|---|---|---|---|
| P1 | Mean pitch vs expected (cents) | tuning / octave | octave, pitch, detune | higher/lower, out of tune | 5 cents |
| P2 | Slow drift (std of f0 below 2 Hz, cents) | random wander | drift, slow random LFO | analog, unstable, warbly, drifting | 3 cents |
| P3 | Vibrato rate & depth (f0 modulation 3–9 Hz) | periodic pitch wobble | LFO → pitch | vibrato, wavering, seasick | 5 cents depth |
| P4 | Onset pitch glide (f0 in first 150 ms vs steady) | pitch drop/rise at attack | pitch envelope | zap, laser, pew, chirp | 30 cents |
| P5 | Portamento time between notes | slide | glide | glide, slide | 20 ms (needs legato render) |
| P6 | Pitch clarity (periodicity strength) | clear pitch vs atonal | noise, FM, ring mod | tonal vs atonal, noisy | 0.1 |

### B-T. Amplitude envelope
| Id | Measure | What it captures | Moved by | Words | Audible if Δ ≥ |
|---|---|---|---|---|---|
| T1 | Attack time (10 → 90 % RMS) | how fast the note starts | amp attack | soft, swelling vs snappy, immediate | ×1.4 |
| T2 | Attack curvature | shape of the rise | envelope shape | bloom vs snap | calibrate |
| T3 | Decay time (peak → −10 dB or to sustain) | pluck length | amp decay | short, tight vs long, ringing | ×1.25 |
| T4 | Sustain level (held vs peak) | held vs plucked | sustain, decay | plucky vs sustained, organ-like | 2 dB |
| T5 | Release time (to −40 dB after note-off) | how long it lingers | release, reverb, delay | abrupt, tight vs lingering | ×1.25 |
| T6 | Temporal centroid | front-loaded vs late-blooming | attack/decay, swells | percussive vs evolving | 20 % |
| T7 | Gap energy between notes | separation | release, legato | staccato vs legato, smeared | 3 dB |

### B-E. Spectral evolution within a note
| Id | Measure | What it captures | Moved by | Words | Audible if Δ ≥ |
|---|---|---|---|---|---|
| E1 | Brightness at onset vs sustain (centroid, first 50 ms vs held) | filter-envelope "pluck" or opening | filter env amount | pluck, wow, quack, zappy | 0.2 oct |
| E2 | Brightness decay time (time for centroid to fall halfway) | sweep speed | filter env decay | snappy vs slow sweep | ×1.3 |
| E3 | Spectral flux (excluding onset) | constant timbre change | modulation, sync sweeps, wavetable motion | evolving, animated vs static | 20 % |

### B-M. Modulation (modulation spectra of envelopes)
| Id | Measure | What it captures | Moved by | Words | Audible if Δ ≥ |
|---|---|---|---|---|---|
| M1 | Amplitude modulation rate & depth (RMS envelope, 0.5–20 Hz) | tremolo, gating | LFO → amp | tremolo, throbbing, choppy, gated | 1 dB depth |
| M2 | Brightness modulation rate & depth (centroid track) | wah, wobble | LFO → cutoff, phaser | wah, wobble, sweeping | 0.1 oct depth |
| M3 | Pan modulation (L/R balance over time) | autopan | LFO → pan, rotary | autopan, swirling | 1 dB |
| M4 | Periodicity of modulation (autocorrelation peak) | regular vs random motion | LFO shape, S&H, drift | rhythmic, regular vs random, bubbly, organic | 0.2 |
| M5 | Beating (AM of individual harmonics, 0.3–10 Hz) | detune shimmer | detune, unison, chorus, PWM | shimmering, chorused, lush, phasey | 1 dB depth |

### B-W. Stereo
| Id | Measure | What it captures | Moved by | Words | Audible if Δ ≥ |
|---|---|---|---|---|---|
| W1 | Side/mid energy (current "width") | image width | unison spread, chorus, width tool | wide, spacious vs narrow, mono | 3 dB |
| W2 | Inter-channel correlation | decorrelation, phasiness | chorus, reverb, spread | diffuse, enveloping vs focused, centred | 0.1 |
| W3 | L/R balance | panning | pan | left, right, off-centre | 1.5 dB |
| W4 | Width per band (low vs high) | mono bass / wide top | spread, width tool, chorus | tight low end, wide top | 3 dB |

### B-R. Space and time effects (mostly after note-off)
| Id | Measure | What it captures | Moved by | Words | Audible if Δ ≥ |
|---|---|---|---|---|---|
| R1 | Tail decay rate (T60 / early decay time after note-off) | reverb size/length | reverb decay, release | roomy, big, cavernous vs dry, small | ×1.2 |
| R2 | Tail-to-note energy (current "tail") | how much sound remains after the note | release, reverb/delay mix | lingering, wet vs dry, tight | 3 dB |
| R3 | Echo detection (envelope autocorrelation after note-off: delay time, ratio of successive peaks = feedback) | discrete repeats | delay | echo, slapback, dub, bouncing | peak 0.2 |
| R4 | Tail brightness (centroid of tail vs note) | dark vs bright space | reverb damping, delay filters | dark reverb vs shimmery | 0.2 oct |
| R5 | Tail decorrelation (W2 on the tail) | spaciousness of the tail | stereo reverb, ping-pong | spacious, wide tail | 0.1 |

### B-D. Distortion and digital artefacts
| Id | Measure | What it captures | Moved by | Words | Audible if Δ ≥ |
|---|---|---|---|---|---|
| D1 | Saturation index = H5 up + L2 down + S1 up together | overall "driven" | drive, feedback, filter drive | driven, saturated, crunchy | combo |
| D2 | Even-harmonic increase (H3 down) | asymmetric, tube-like distortion | asymmetric shaper | warm saturation, tube-like | 3 dB |
| D3 | Intermodulation (energy at sum/difference frequencies in a chord) | distortion between notes | drive on chords | dirty, messy chords | 3 dB (chord render) |
| D4 | Aliasing (inharmonic energy that grows with note pitch) | digital foldover | sample-rate reduction, alias osc, high FM | aliasy, harsh, digital | 3 dB (high-note render) |
| D5 | Signal-following noise floor (noise level tracks note level) | bit-depth reduction | bitcrusher | lo-fi, crunchy, 8-bit | 3 dB |
| D6 | Roughness (Vassilakis/Sethares, from partial pairs) | sensory roughness | detune, FM, distortion | rough, gritty, buzzy, dissonant | 15 % |

### B-K. Playing response (extra renders)
| Id | Measure | What it captures | Moved by | Words | Audible if Δ ≥ |
|---|---|---|---|---|---|
| K1 | Velocity sensitivity: L1 and S1 at velocity 40 vs 120 | dynamics | velocity routings | expressive, responsive vs flat | 2 dB / 0.1 oct |
| K2 | Key tracking: S1, L1 at low vs high note | balance across the keyboard | filter keytrack, level keytrack | shrill highs, thin highs, boomy lows | 0.15 oct |
| K3 | Legato behaviour (retrigger yes/no, overlap) | mono/legato | play mode | mono, legato, smooth lines | binary |
| K4 | Chord behaviour (S5-low-mid and beating in a chord vs single note) | how it sits in chords | detune, drive, low-mid content | muddy chords, clean chords | 2 dB |
| K5 | Note-to-note variation (repeat renders) | organic variation | drift, free-running phase, S&H | alive, organic vs static, sampled | calibrate |

---

## Part C — practical

### C1. Renders
- **Current:** C3 held 2 s, C4 held 1.5 s, 5 s total. Covers L, S, H, P1–P4, P6, T, E, M, W, R.
- **Add later (one short render each, ~0.2 s CPU):**
  - legato pair (overlapping notes) → P5, K3;
  - chord C-E-G → D3, K4;
  - velocity 40 → K1;
  - high note (C6) → K2, D4.
- Delay/reverb need a longer silence after the last note (≥ 2–3 s) for R1/R3.

### C2. Priorities
1. **Tier 1 — cheap, robust, matches edits we already make:** S3–S6, H1–H5, H9, T1–T5, E1–E2, M1–M2, M5, W2.
   Mostly numpy on the existing STFT plus the known f0.
2. **Tier 2 — more work or less reliable:** P2–P4 (pYIN), S9 formants, S10 sharpness, D6 roughness,
   H7 inharmonicity, M3–M4, R1, R3–R5.
3. **Tier 3 — new renders:** K1–K4, P5, D3, D4.
4. **The edit catalogue must grow with it.** Most rows in Part A are ✗. A measure only gets a word if some
   edit moves it. Order to add:
   - FX: reverb, delay, chorus, EQ, phaser;
   - oscillator type/shape (saw → square → sine);
   - pulse width, FM amount, sync;
   - pan / unison spread;
   - glide;
   - LFO shape;
   - filter type / slope;
   - waveshaper type;
   - feedback.

### C3. Reliability notes
- **Confounds:**
  - centroid moves with almost everything, so prefer tilt (S3) and band energies (S5) for "bright/dark";
  - flatness mostly measures an empty top end, so it's auxiliary only;
  - release changes put energy into a silent region, so normalize R and T5 by the note level.
- **Drift patches:** thresholds stay per patch (3 × repeat-render noise), as now.
- **Pitch tracking fails on noisy or inharmonic sounds.** When P6 (clarity) is low, skip P2–P5 and H.
- Each threshold gets checked by ear on ~10 edits before it is trusted.

### C4. How the LLM uses it (free vocabulary)
- **Facts, not adjectives.** Each audible measure becomes a plain physical fact with a size word, for example:
  - "energy above 8 kHz: much more";
  - "harmonics: odd harmonics stronger than even (more square-like)";
  - "pitch: slow random wander added, noticeable";
  - "after release: echoes every ~350 ms, 3 repeats".
- **Free words.** The writer LLM sees the facts, the knob change and the patch, and writes the request in any
  words it likes (fat, hollow, glassy, 80s, …).
- **Justification.** It must list, for each sound word it used, the fact(s) behind it. A word with no fact is
  marked *unchecked*.
- **Check.** The judge gets the facts, not the writer's words, and checks every claim for contradictions.
  This removes the current circularity, where the judge sees the same words the writer saw.
- **Measuring the vocabulary.** Keep per-example tags (which facts, which words, checked or unchecked), so EDA
  can show vocabulary spread and the human test can check the unchecked words.
