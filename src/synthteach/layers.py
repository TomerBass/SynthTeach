"""Delayed-layer and voice-mode edits (2026-12-06, from Tomer's tests of the trained model in the Surge panel):
two things musicians ask for that no other edit source makes and the usual features can't check.

layer  a second note joins after a delay: oscillator 2 or 3 (silent in the patch) is set to an interval above or
       below osc 1 (+3, +4, +5, +7, +12 or -12 st) at level 0, and an unused voice LFO, set to the Envelope shape,
       unipolar, with that delay and a short attack, raises its level. Before the delay only the original sounds.
       Check: the energy at the new note's partials does not rise before the delay and rises clearly after it.
voice  voice mode Poly <-> Mono. The usual renders play their two notes one after the other, where mono and poly
       sound the same, so these edits are rendered on a two-note chord (C3 held, G3 added at 0.5 s; CHORD).
       Check: C3's own partials (those G3 doesn't share) while G3 plays are >= 10 dB louder with Poly than with Mono.

Both are made by the pipeline (--mix layer) and labelled like recipe steps: the request is written from the edit's
intent (`expect_text`), and this audio check stands in for the feature check, which has no "a note joins later" or
"two notes at once". The intent's numbers (interval, delay) are stored with the record.
"""
from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field

import numpy as np

from .edits import Change, Edit, clean_free_lfos
from .fxp import SurgePatch
from .knobs import PatchState, mod_knob
from .render import NoteEvent, RenderConfig

C3 = 440.0 * 2 ** ((48 - 69) / 12)  # the first note of the usual renders (C3, 0-2 s) and of CHORD
CHORD = RenderConfig(events=(NoteEvent(48, 0.0, 2.0), NoteEvent(55, 0.5, 2.0)), duration_s=3.0)

INTERVALS = {7: ("a fifth above", 3), 12: ("an octave above", 3), -12: ("an octave below", 2),
             5: ("a fourth above", 1), 4: ("a major third above", 1), 3: ("a minor third above", 1)}
DELAYS = (0.25, 0.4, 0.6, 0.8, 1.0)  # s; the usual renders' notes last 2 s and 1.5 s
ATTACKS = {0.01: "comes in at once", 0.15: "fades in quickly", 0.4: "swells in gently"}  # s
MONO_MODES = (1, 2)  # Mono, Mono (Single Trigger): what a Poly patch is switched to


@dataclass
class IntentEdit:
    edit: Edit
    goal: str          # what the change does, in plain words (shown to the request writer)
    expect_text: str   # what the request must ask for
    kind: str          # layer | voice
    info: dict         # the intent's numbers: interval / delay / attack, or the voice modes
    chord: bool = False  # rendered on CHORD instead of the usual two notes
    check: dict = field(default_factory=dict)  # set by check_audio

    def check_audio(self, before: np.ndarray, after: np.ndarray, sr: int, noise_db: float = -200.0) -> dict:
        fn = layer_check if self.kind == "layer" else voice_check
        self.check = fn(self.info, before, after, sr, noise_db)
        return self.check

    def gate_ok(self, d: dict, thr: dict) -> bool:  # same call as recipes.RecipeEdit; the features play no part
        return bool(self.check.get("ok"))


# ---------------------------------------------------------------- edits
def base_st(st: PatchState) -> float:
    """Where osc 1 sounds, in semitones from the played note: scene octave / pitch plus osc 1 octave / pitch."""
    return 12 * st.v("a_octave") + st.v("a_pitch") + 12 * st.v("a_osc1_octave") + st.v("a_osc1_pitch")


def _tempo_synced(canon: SurgePatch, param: str) -> bool:
    return re.search(rf'<{re.escape(param)}\s[^>]*?temposync="1"', canon.xml) is not None


def layer_edit(st: PatchState, canon: SurgePatch, rng: random.Random) -> IntentEdit | None:
    silent = [k for k in (2, 3) if not st.osc_on(k)]
    free = [i for i in clean_free_lfos(st)  # delay / attack in seconds, not in beats
            if not any(_tempo_synced(canon, f"a_lfo{i}_{p}") for p in ("delay", "attack"))]
    if not silent or not free:
        return None
    k, i = rng.choice(silent), free[0]
    s = rng.choices(list(INTERVALS), [w for _, w in INTERVALS.values()])[0]
    total = 12 * st.v("a_osc1_octave") + st.v("a_osc1_pitch") + s
    octave = max(-3, min(3, round(total / 12)))
    pitch = total - 12 * octave
    if abs(pitch) > 7 or not 40 <= C3 * 2 ** ((base_st(st) + s) / 12) <= 2000:  # an audible pitch, both notes
        return None
    delay, attack = rng.choice(DELAYS), rng.choice(list(ATTACKS))
    depth = round(rng.uniform(0.85, 1.0), 3)  # levels are cubed (0.85 = -4 dB): a layer you clearly hear
    ch = [Change(mod_knob(17 + i, f"a_level_o{k}"), 0.0, depth)]  # the main change: the layer's level

    def setv(p: str, new: float) -> None:
        if abs(st.v(p) - new) > 1e-6:
            ch.append(Change(p, st.v(p), new))
    setv(f"a_mute_o{k}", 0.0)
    setv(f"a_level_o{k}", 0.0)
    setv(f"a_osc{k}_octave", float(octave))
    setv(f"a_osc{k}_pitch", float(pitch))
    setv(f"a_lfo{i}_shape", 6.0)  # Envelope
    setv(f"a_lfo{i}_unipolar", 1.0)
    setv(f"a_lfo{i}_magnitude", 1.0)
    setv(f"a_lfo{i}_delay", round(math.log2(delay), 3))
    setv(f"a_lfo{i}_attack", round(math.log2(attack), 3))
    name = INTERVALS[s][0]
    goal = (f"a second note, {name}, joins {delay:g} s after each note starts and {ATTACKS[attack]}; "
            "before that only the original note sounds")
    expect = f"a second note {name} that joins about {delay:g} s into each note"
    return IntentEdit(Edit(tuple(ch), "layer", "oscillator", "add", module="layer"), goal, expect, "layer",
                      dict(interval=s, delay=delay, attack=attack, osc=k, lfo=i + 1, base_st=base_st(st)))


def voice_edit(st: PatchState, rng: random.Random) -> IntentEdit:
    old = int(st.v("a_polymode"))
    if old == 0:
        new = rng.choice(MONO_MODES)
        goal = "only one note sounds at a time (monophonic): pressing a new key cuts off the note that was held"
        expect = "only one note at a time, so a new note replaces the held one"
    else:
        new = 0
        goal = ("several notes can sound together (polyphonic): a held note keeps sounding when another key is "
                "pressed, so chords can be played")
        expect = "notes that can sound together, so chords can be played"
    return IntentEdit(Edit((Change("a_polymode", float(old), float(new)),), "voice", "oscillator", "switch",
                           module="voice"), goal, expect, "voice", dict(old=old, new=new, base_st=base_st(st)),
                        chord=True)


def intent_edits(st: PatchState, canon: SurgePatch, rng: random.Random, n: int) -> list[IntentEdit]:
    """Up to `n` edits for one patch: a layer edit first (if the patch has a silent osc and a free LFO), then the
    voice-mode switch; never two layers (each would use the same free LFO)."""
    out = [e for e in (layer_edit(st, canon, rng), voice_edit(st, rng)) if e is not None]
    return out[:n]


# ---------------------------------------------------------------- audio checks
def _mono(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x.mean(axis=0) if x.ndim == 2 and x.shape[0] == 2 else x.mean(axis=1) if x.ndim == 2 else x


def _rms_db(x: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(x ** 2) + 1e-20)) if len(x) else -200.0


def _partials_db(x: np.ndarray, sr: int, freqs: list[float], tol: float = 0.015) -> float:
    """Energy (dB) within +-tol of the given frequencies (Hann-windowed spectrum of the whole segment)."""
    if len(x) < 2048 or not freqs:
        return -200.0
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / sr)
    e = sum(spec[(f > fr * (1 - tol)) & (f < fr * (1 + tol))].sum() for fr in freqs)
    return float(10 * np.log10(e + 1e-20))


def _below_db(x: np.ndarray, sr: int, hi: float = 8000.0) -> float:
    """Energy (dB) of the same spectrum below `hi`, on the scale of _partials_db."""
    if len(x) < 2048:
        return -200.0
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    return float(10 * np.log10(spec[np.fft.rfftfreq(len(x), 1 / sr) < hi].sum() + 1e-20))


def layer_check(info: dict, before, after, sr: int, noise_db: float = -200.0) -> dict:
    """On the first note (C3, 0-2 s, where osc 1 sounds it), the energy at the new note's partials, edited render minus original: no rise
    before the delay (<= 2 dB), a clear rise after delay + attack (>= 6 dB; >= 3 dB for an octave above, whose
    partials are all C3's even ones). Partials not shared with C3 are used when there are any. Energies, not
    waveform differences: osc drift makes two renders of the same patch differ by up to ~-20 dB (seen 2026-12-07)."""
    b, a = _mono(before), _mono(after)
    T, A = info["delay"], info["attack"]
    seg = lambda x, t0, t1: x[int(t0 * sr):int(t1 * sr)]
    f0 = C3 * 2 ** (info["base_st"] / 12)  # where osc 1 sounds the first note
    fl = f0 * 2 ** (info["interval"] / 12)
    layer = [fl * n for n in range(1, 17) if fl * n < 6000]
    own = [f for f in layer if all(abs(f / (f0 * m) - 1) > 0.03 for m in range(1, 80))]
    parts, need = (own, 6.0) if own else (layer, 3.0)
    rise = lambda t0, t1: _partials_db(seg(a, t0, t1), sr, parts) - _partials_db(seg(b, t0, t1), sr, parts)
    pre, post = rise(0.03, T - 0.03), rise(T + A + 0.1, 1.95)
    ok = pre <= 2.0 and post >= need
    return dict(ok=bool(ok), rise_before_db=round(pre, 1), rise_after_db=round(post, 1), own_partials=bool(own))


def voice_check(info: dict, before, after, sr: int, noise_db: float = -200.0) -> dict:
    """On CHORD renders, 0.6-1.4 s (G3 entered at 0.5 s): the energy at C3's own partials (those G3 doesn't share,
    at osc 1's octave) must rise by >= 10 dB for Mono -> Poly, fall by >= 10 dB for Poly -> Mono, and in the Poly
    render be no more than 30 dB below the whole sound there (a decayed pluck leaves nothing to hear)."""
    b, a = _mono(before), _mono(after)
    w = slice(int(0.6 * sr), int(1.4 * sr))
    fc = C3 * 2 ** (info["base_st"] / 12)  # where osc 1 sounds C3; G3 sounds a fifth above
    own = [fc * n for n in range(1, 17) if fc * n < 6000 and all(abs(fc * n / (fc * 1.4983 * m) - 1) > 0.03
                                                                   for m in range(1, 17))]
    eb, ea = _partials_db(b[w], sr, own), _partials_db(a[w], sr, own)
    poly = a if info["new"] == 0 else b
    diff = ea - eb
    present = (ea if info["new"] == 0 else eb) - _below_db(poly[w], sr)
    ok = (diff >= 10 if info["new"] == 0 else diff <= -10) and present > -30
    return dict(ok=bool(ok), c3_change_db=round(diff, 1), c3_vs_all_db=round(present, 1))
