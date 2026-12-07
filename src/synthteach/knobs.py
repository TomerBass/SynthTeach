"""The knob catalogue: which Surge parameters we look at, their ranges/units, and when they are active.

Only scene A is modelled for now (patches using scene B are flagged by `PatchState.uses_scene_b`).
All values are in Surge's XML units (the units the patch file stores), e.g.
    filter cutoff: semitones relative to 440 Hz, envelope times: log2(seconds), drive: dB.
Enum names come from the Surge XT 1.3.4 plugin itself.
"""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

from .fxp import SurgePatch

# 2026-12-07 (Tomer: "Yes, macros next"): the 8 macros become knobs (macro1..macro8: the macro's position, which
# moves its routed targets by the depths the patch designer set; ~1/3 of patches route at least one, mostly named,
# e.g. "Cutoff", "Reverb", "Vibrato"). Same day: the ring-mod level knobs never matched the XML names
# (a_level_ring12, no underscore), so ring mod was never shown or edited. Macro knobs are always parsed and active
# where routed (so macro edits can be rendered now); the patch text shows macros and ring mod, and ring-mod knobs
# become active, only with this switch on: off until learning test 5 (2026-12-08) is exported, so that export and
# the panel's adapter see the same patch text as before.
MACROS = False

# ---------------------------------------------------------------- enums (Surge XT 1.3.4)
OSC_TYPES = ["Classic", "Sine", "Wavetable", "S&H Noise", "Audio In", "FM3", "FM2", "Window",
             "Modern", "String", "Twist", "Alias"]
UNISON_OSC_TYPES = {0, 1, 2, 7, 8}  # types where param5 = unison detune, param6 = unison voices
FILTER_TYPES = ["Off", "LP 12 dB", "LP 24 dB", "LP Legacy Ladder", "HP 12 dB", "HP 24 dB", "BP 12 dB",
                "N 12 dB", "FX Comb +", "FX Sample & Hold", "LP Vintage Ladder", "LP OB-Xd 12 dB",
                "LP OB-Xd 24 dB", "LP K35", "HP K35", "LP Diode Ladder", "LP Cutoff Warp", "HP Cutoff Warp",
                "N Cutoff Warp", "BP Cutoff Warp", "HP OB-Xd 12 dB", "N OB-Xd 12 dB", "BP OB-Xd 12 dB",
                "BP 24 dB", "N 24 dB", "FX Comb -", "FX Allpass", "FX Cutoff Warp AP", "LP Res Warp",
                "HP Res Warp", "N Res Warp", "BP Res Warp", "FX Res Warp AP", "MULTI Tri-pole"]
WS_TYPES = ["Off", "Soft", "Hard", "Asymmetric", "Sine", "Digital", "Soft Harmonic 2", "Soft Harmonic 3",
            "Soft Harmonic 4", "Soft Harmonic 5", "Full Wave", "Half Wave Positive", "Half Wave Negative",
            "Soft Rectifier", "Single Fold", "Double Fold", "West Coast Fold", "Additive 1+2", "Additive 1+3",
            "Additive 1+4", "Additive 1+5", "Additive 12345", "Additive Saw 3", "Additive Square 3", "Fuzz",
            "Fuzz Soft Clip", "Heavy Fuzz", "Fuzz Center", "Fuzz Soft Edge", "Sin+x", "Sin 2x + x",
            "Sin 3x + x", "Sin 7x + x", "Sin 10x + x", "2 Cycle", "7 Cycle", "10 Cycle", "2 Cycle Bound",
            "7 Cycle Bound", "10 Cycle Bound", "Medium", "OJD", "Soft Single Fold"]
LFO_SHAPES = ["Sine", "Triangle", "Square", "Sawtooth", "Noise", "Sample & Hold", "Envelope",
              "Step Sequencer", "MSEG", "Formula"]
PLAY_MODES = ["Poly", "Mono", "Mono (Single Trigger)", "Mono (Fingered Portamento)",
              "Mono (Single Trigger & Fingered Portamento)", "Latch (Monophonic)"]
# Modulation source ids as stored in the XML (Surge XT 1.3 modsources enum).
MOD_SOURCES = {1: "velocity", 2: "keytrack", 3: "poly aftertouch", 4: "aftertouch", 5: "pitch bend",
               6: "mod wheel", **{7 + i: f"macro {i + 1}" for i in range(8)}, 15: "amp env",
               16: "filter env", **{17 + i: f"LFO {i + 1}" for i in range(6)},
               **{23 + i: f"scene LFO {i + 1}" for i in range(6)}, 29: "timbre", 30: "release velocity",
               31: "random bipolar", 32: "random unipolar", 33: "alternate bipolar",
               34: "alternate unipolar", 35: "breath", 36: "expression", 37: "sustain pedal",
               38: "lowest key", 39: "highest key", 40: "latest key"}
LFO_SOURCE_IDS = {17 + i: i for i in range(12)}  # source id -> LFO index (a_lfo{i}_*): voice 0-5, scene 6-11


# ---------------------------------------------------------------- display helpers
def _hz(st: float) -> str:
    hz = 440 * 2 ** (st / 12)
    return f"{hz / 1000:.2f} kHz" if hz >= 1000 else f"{hz:.0f} Hz"


def _time(log2s: float) -> str:
    if log2s <= -8:  # Surge shows its minimum envelope time as 0 ms
        return "0 ms"
    s = 2 ** log2s
    return f"{s * 1000:.0f} ms" if s < 1 else f"{s:.2f} s"


def _db_amp(a: float) -> str:
    """Surge 'amplitude' params (0..1) are cubic: dB = 18 * log2(a)."""
    return "-inf dB" if a <= 0 else f"{18 * math.log2(a):+.1f} dB"


def _pick(names: list[str], v: float) -> str:
    return names[int(v)] if 0 <= int(v) < len(names) else str(int(v))


FM_ROUTINGS = ["off", "2 > 1", "3 > 2 > 1", "2 > 1 < 3"]   # names from the plugin
CHARACTERS = ["Warm", "Neutral", "Bright"]
FILTER_CONFIGS = ["Serial 1", "Serial 2", "Serial 3", "Dual 1", "Dual 2", "Stereo", "Ring", "Wide"]

FMT = {
    "st": lambda v: f"{v:+.1f} st",
    "cutoff": lambda v: f"{v:+.1f} st ({_hz(v)})",
    "pct": lambda v: f"{v * 100:.0f}%",
    "macro": lambda v: f"{v * 100:.0f}%",  # a macro's position (bipolar macros go down to -100%)
    "pct_bi": lambda v: f"{v * 100:+.0f}%",
    "db": lambda v: f"{v:+.1f} dB",
    "amp": _db_amp,
    "time": _time,
    "hz_log2": lambda v: f"{2 ** v:.2f} Hz",
    "cents": lambda v: f"{v * 100:.0f} cents",
    "voices": lambda v: f"{int(v)} voice" + ("s" if int(v) != 1 else ""),
    "int": lambda v: f"{int(v)}",
    "lfo_shape": lambda v: LFO_SHAPES[int(v)] if 0 <= int(v) < len(LFO_SHAPES) else f"shape {int(v)}",
    "ws_type": lambda v: WS_TYPES[int(v)] if 0 <= int(v) < len(WS_TYPES) else f"type {int(v)}",
    "fm_routing": lambda v: _pick(FM_ROUTINGS, v),
    "character": lambda v: _pick(CHARACTERS, v),
    "attack_shape": lambda v: _pick(["convex", "linear", "concave"], v),
    "seg_shape": lambda v: _pick(["linear", "quadratic", "cubic"], v),
    "env_mode": lambda v: _pick(["digital", "analog"], v),
    "onoff": lambda v: "on" if v >= 0.5 else "off",
    "st_depth": lambda v: f"{v:+.1f} st",
    "amp_depth": lambda v: f"{v * 100:+.0f}%",
    "db_depth": lambda v: f"{v:+.1f} dB",
    "eq_gain": lambda v: f"{v:+.1f} dB",
    "osc_type": lambda v: _pick(OSC_TYPES, v),
    "mute": lambda v: "muted" if v >= 0.5 else "on",
    "play_mode": lambda v: PLAY_MODES[int(v)] if 0 <= int(v) < len(PLAY_MODES) else f"mode {int(v)}",
    "fx_type": lambda v: FX_TYPES.get(int(round(v)), "empty" if round(v) == 0 else f"type {int(round(v))}"),
    "filter_type": lambda v: _pick(FILTER_TYPES, v),
}

# ---------------------------------------------------------------- effects (scene A's view)
# Surge XT FX type ids (from the plugin) and the parameters we edit: (name, p indices, label, unit, lo, hi, targets).
# p indices follow the plugin's parameter order per type; ranges are the min..max seen in real patches
# (EQ gains: about the 5-95 % range, ±18 dB; the full ±48 dB gave unrealistic edits).
FX_TYPES = {1: "Delay", 2: "Reverb 1", 3: "Phaser", 5: "Distortion", 6: "EQ", 9: "Chorus", 11: "Reverb 2",
            12: "Flanger"}
FX_KEY = {1: "delay", 2: "reverb1", 3: "phaser", 5: "distortion", 6: "eq", 9: "chorus", 11: "reverb2", 12: "flanger"}
_SPACE = ("tail", "release", "correlation", "width", "echo")
_MOTION = ("beating", "spread", "width", "correlation", "movement")
_BANDS = ("sub", "bass", "lowmid", "mid", "uppermid", "presence", "air", "brightness", "tilt")
FX_PARAMS: dict[int, list[tuple]] = {
    1: [("time", (0, 1), "delay time", "time", -8, 3, ("echo", "tail")),
        ("feedback", (2,), "feedback", "pct", 0, 1, ("echo", "tail", "release")),
        ("mix", (10,), "mix", "pct", 0, 1, ("echo", "tail", "release"))],
    2: [("size", (2,), "size", "pct", 0, 1, _SPACE), ("decay", (3,), "decay time", "time", -4, 6, _SPACE),
        ("damping", (4,), "high damping", "pct", 0, 1, ("tail", "brightness")),
        ("mix", (9,), "mix", "pct", 0, 1, _SPACE)],
    11: [("size", (1,), "room size", "pct_bi", -1, 1, _SPACE), ("decay", (2,), "decay time", "time", -4, 6, _SPACE),
         ("damping", (7,), "high damping", "pct", 0, 1, ("tail", "brightness")),
         ("mix", (9,), "mix", "pct", 0, 1, _SPACE)],
    9: [("rate", (1,), "rate", "hz_log2", -7, 9, _MOTION), ("depth", (2,), "depth", "pct", 0, 1, _MOTION),
        ("mix", (6,), "mix", "pct", 0, 1, _MOTION)],
    6: [("gain1", (0,), "band 1 gain", "eq_gain", -18, 18, _BANDS),
        ("gain2", (3,), "band 2 gain", "eq_gain", -18, 18, _BANDS),
        ("gain3", (6,), "band 3 gain", "eq_gain", -18, 18, _BANDS)],
    3: [("feedback", (1,), "feedback", "pct_bi", -1, 1, ("resonance", "movement")),
        ("rate", (3,), "rate", "hz_log2", -7, 7, ("movement", "beating")),
        ("depth", (4,), "depth", "pct", 0, 1, ("movement", "beating")), ("mix", (6,), "mix", "pct", 0, 1, ("movement", "beating"))],
    12: [("rate", (2,), "rate", "hz_log2", -7, 7, ("movement", "beating")),
         ("depth", (3,), "depth", "pct", 0, 1, ("movement", "beating")),
         ("feedback", (7,), "feedback", "pct", 0, 1, ("resonance", "movement")),
         ("mix", (10,), "mix", "pct_bi", -1, 1, ("movement", "beating"))],
    5: [("drive", (4,), "drive", "db", -24, 24, ("richness", "harmslope", "noisiness", "loudness"))],
}
# slot code -> XML slot number; scene A hears its inserts, the sends (if its send level > 0) and the globals
FX_SLOTS = {"a1": 1, "a2": 2, "a3": 9, "a4": 10, "s1": 5, "s2": 6, "s3": 13, "s4": 14, "g1": 7, "g2": 8, "g3": 15, "g4": 16}
SLOT_LABEL = {"a": "insert", "s": "send", "g": "global"}
SEND_LEVEL = {"s1": "a_send_fx_1", "s2": "a_send_fx_2", "s3": "a_send_fx_3", "s4": "a_send_fx_4"}

# ---------------------------------------------------------------- LFO modulation depths
LFO_SOURCES = {**{17 + i: (f"lfo{i + 1}", f"LFO {i + 1}") for i in range(6)},
               **{23 + i: (f"slfo{i + 1}", f"Scene LFO {i + 1}") for i in range(6)}}
# target param -> (label, depth unit, lo, hi, features). Depths are in the target's own unit.
MOD_TARGETS = {
    "a_filter1_cutoff": ("Filter 1 cutoff", "st_depth", -60, 60, ("movement", "brightness", "beating")),
    "a_filter2_cutoff": ("Filter 2 cutoff", "st_depth", -60, 60, ("movement", "brightness", "beating")),
    "a_pitch": ("pitch", "st_depth", -12, 12, ("vibrato", "movement", "spread")),
    "a_osc1_pitch": ("Osc 1 pitch", "st_depth", -12, 12, ("vibrato", "spread", "beating")),
    "a_osc2_pitch": ("Osc 2 pitch", "st_depth", -12, 12, ("vibrato", "spread", "beating")),
    "a_osc3_pitch": ("Osc 3 pitch", "st_depth", -12, 12, ("vibrato", "spread", "beating")),
    "a_level_o1": ("Osc 1 level", "amp_depth", -1, 1, ("tremolo", "movement")),
    "a_level_o2": ("Osc 2 level", "amp_depth", -1, 1, ("tremolo", "movement")),
    "a_level_o3": ("Osc 3 level", "amp_depth", -1, 1, ("tremolo", "movement")),
    "a_vca_level": ("amp level", "db_depth", -24, 24, ("tremolo",)),
}


def mod_knob(source: int, target: str) -> str:
    return f"mod_{LFO_SOURCES[source][0]}_{target[2:]}"


# The XML numbers LFO settings from 0 (a_lfo0_rate = LFO 1; a_lfo6_rate = Scene LFO 1), while the patch text and the
# routing knobs number them from 1 (mod_lfo1_... = LFO 1). Text the model reads and writes uses lfo1_rate /
# slfo1_rate, the same numbers it sees (2026-12-06: with a_lfo0_* names the trained model edited the LFO next to
# the routed one in 25 of 32 val answers). These map between the two.
_XML_LFO = re.compile(r"^a_lfo(\d+)_(\w+)$")
_MODEL_LFO = re.compile(r"^(s?)lfo(\d+)_(\w+)$")


def model_name(p: str) -> str:
    m = _XML_LFO.match(p)
    if not m:
        return p
    i = int(m.group(1))
    return f"lfo{i + 1}_{m.group(2)}" if i < 6 else f"slfo{i - 5}_{m.group(2)}"


def internal_name(name: str) -> str:
    m = _MODEL_LFO.match(name)
    if not m:
        return name
    i = int(m.group(2)) - 1 + (6 if m.group(1) else 0)
    return f"a_lfo{i}_{m.group(3)}"


# ---------------------------------------------------------------- knob spec
@dataclass(frozen=True)
class Knob:
    param: str          # XML name, e.g. a_filter1_cutoff
    label: str          # human label, e.g. "Filter 1 cutoff"
    family: str         # oscillator | filter | envelope | modulation | drive | level
    lo: float
    hi: float
    unit: str           # key into FMT
    is_int: bool = False
    editable: bool = True
    targets: tuple[str, ...] = ()  # audio features this knob is expected to move
    xml: tuple[str, ...] = ()      # XML params actually set (default: param itself); effect knobs map here
    route: tuple[int, str] | None = None  # modulation-depth knob: (source id, target param)
    extra: bool = False  # added 2026-11-23 (v3 edit mix): used by random/pair/transplant edits only when asked
    weight: float = 1.0  # relative chance in random edits (fine-detail knobs lower)
    valid_hi: float | None = None  # an edit may set up to this (> hi); random edits stay within lo..hi

    @property
    def max_valid(self) -> float:
        return self.hi if self.valid_hi is None else self.valid_hi

    @property
    def xml_params(self) -> tuple[str, ...]:
        return self.xml or (self.param,)

    def fmt(self, v: float) -> str:
        return FMT[self.unit](v)

    def norm(self, v: float) -> float:
        return (v - self.lo) / (self.hi - self.lo)


def _build_knobs() -> dict[str, Knob]:
    k: list[Knob] = []
    for i in (1, 2, 3):
        k += [
            Knob(f"a_level_o{i}", f"Osc {i} level", "level", 0, 1, "amp", targets=("loudness", "brightness")),
            Knob(f"a_osc{i}_octave", f"Osc {i} octave", "oscillator", -3, 3, "int", is_int=True, editable=False),
            Knob(f"a_osc{i}_pitch", f"Osc {i} pitch", "oscillator", -7, 7, "st", editable=False),
            Knob(f"a_osc{i}_param6", f"Osc {i} unison voices", "oscillator", 1, 16, "voices", is_int=True,
                 targets=("spread", "beating", "width", "movement")),
            Knob(f"a_osc{i}_param5", f"Osc {i} unison detune", "oscillator", 0, 1, "cents",
                 targets=("spread", "beating", "width", "movement")),
        ]
    k += [
        Knob("a_level_noise", "Noise level", "level", 0, 1, "amp", targets=("noisiness", "air", "brightness")),
        Knob("a_drift", "Osc drift", "oscillator", 0, 1, "pct", targets=("movement", "spread", "beating")),
    ]
    for f in (1, 2):
        k += [
            Knob(f"a_filter{f}_cutoff", f"Filter {f} cutoff", "filter", -60, 70, "cutoff",
                 targets=("brightness", "tilt", "rolloff", "richness", "uppermid", "presence", "air", "lowmid")),
            Knob(f"a_filter{f}_resonance", f"Filter {f} resonance", "filter", 0, 1, "pct",
                 targets=("resonance", "brightness", "noisiness")),
            Knob(f"a_filter{f}_envmod", f"Filter {f} env amount", "filter", -96, 96, "st",
                 targets=("onset_bright", "sweep_time", "brightness", "movement")),
            Knob(f"a_filter{f}_keytrack", f"Filter {f} keytrack", "filter", -1, 1, "pct_bi", editable=False),
        ]
    k += [Knob("a_ws_drive", "Waveshaper drive", "drive", -24, 24, "db", targets=("richness", "harmslope", "brightness", "loudness", "noisiness"))]
    # Type (Off = no drive stage). Not editable: random / pair / co-change code never picks it (a random type is
    # not musical) and it stays out of the neighbour vectors; only the drive transplant copies a real preset's type.
    k += [Knob("a_ws_type", "Waveshaper type", "drive", 0, len(WS_TYPES) - 1, "ws_type", is_int=True, editable=False,
               targets=("richness", "harmslope", "noisiness", "brightness", "loudness"))]
    for e, name, fam, tgt in ((1, "Amp env", "envelope", None), (2, "Filter env", "envelope", ("onset_bright", "sweep_time", "brightness", "movement"))):
        k += [
            Knob(f"a_env{e}_attack", f"{name} attack", fam, -8, 5, "time", targets=tgt or ("attack",)),
            Knob(f"a_env{e}_decay", f"{name} decay", fam, -8, 5, "time", targets=tgt or ("decay", "sustain")),
            Knob(f"a_env{e}_sustain", f"{name} sustain", fam, 0, 1, "pct", targets=tgt or ("sustain",)),
            Knob(f"a_env{e}_release", f"{name} release", fam, -8, 5, "time", targets=tgt or ("release", "tail")),
        ]
    for i in range(6):
        k += [
            Knob(f"a_lfo{i}_rate", f"LFO {i + 1} rate", "modulation", -7, 9, "hz_log2", targets=("movement", "tremolo", "beating", "mod_rate")),
            Knob(f"a_lfo{i}_magnitude", f"LFO {i + 1} amount", "modulation", 0, 1, "pct", targets=("movement", "tremolo", "beating")),
        ]
    k += [Knob("a_vca_level", "Amp level", "level", -48, 48, "db", editable=False)]
    for i in range(6):  # shape of LFOs that are routed somewhere (Sine .. Sample & Hold; Envelope: layers.py)
        k.append(Knob(f"a_lfo{i}_shape", f"LFO {i + 1} shape", "modulation", 0, 5, "lfo_shape", is_int=True,
                      targets=("movement", "tremolo", "vibrato"), valid_hi=6))
    for src, (key, lab) in LFO_SOURCES.items():
        for tgt, (tlab, unit, lo, hi, feats) in MOD_TARGETS.items():
            k.append(Knob(mod_knob(src, tgt), f"{lab} → {tlab} depth", "modulation", lo, hi, unit,
                          targets=feats, route=(src, tgt)))
    for slot, n in FX_SLOTS.items():
        where = f"{SLOT_LABEL[slot[0]]} {slot[1]}"
        for t, plist in FX_PARAMS.items():
            for name, idx, lab, unit, lo, hi, feats in plist:
                k.append(Knob(f"fx_{slot}_{FX_KEY[t]}_{name}", f"{FX_TYPES[t]} ({where}) {lab}", "effects", lo, hi,
                              unit, targets=feats, xml=tuple(f"fx{n}_p{i}" for i in idx)))
    for slot, sp in SEND_LEVEL.items():
        k.append(Knob(sp, f"Send {slot[1]} level", "effects", 0, 1.6, "pct", targets=_SPACE))
    return {x.param: x for x in k}


# ---------------------------------------------------------------- v3 extras (2026-11-23)
# Oscillator settings param0..param4 mean different things per oscillator type (names read from the plugin,
# which renames them with the type; ranges from real presets). Like effect knobs, each type gets its own knobs,
# active only while that oscillator has that type. Left out: discrete selectors (Sine/Alias shape, String
# exciter, Twist engine), FM ratios, cut filters, Twist (its names don't line up with the XML params),
# Audio In; Sine feedback (stored as an int in some patches).
OSC_KEY = {0: "classic", 2: "wavetable", 3: "shnoise", 5: "fm3", 6: "fm2", 7: "window", 8: "modern", 9: "string",
           11: "alias"}
_SHAPE = ("oddeven", "harmslope", "brightness", "richness")
_FM = ("richness", "harmslope", "noisiness", "brightness")
OSC_PARAMS = {  # type -> [(key, param index, label, unit, lo, hi, targets)]
    0: [("shape", 0, "shape", "pct_bi", -1, 1, _SHAPE), ("width1", 1, "width 1", "pct", 0, 1, _SHAPE),
        ("width2", 2, "width 2", "pct", 0, 1, _SHAPE),
        ("sub", 3, "sub mix", "pct", 0, 1, ("fundamental", "bass", "sub", "oddeven")),
        ("sync", 4, "sync", "st", 0, 36, ("harmslope", "richness", "brightness", "resonance"))],
    2: [("morph", 0, "morph", "pct", 0, 1, _SHAPE), ("skew_v", 1, "skew vertical", "pct_bi", -1, 1, _SHAPE),
        ("saturate", 2, "saturate", "pct", 0, 1, ("richness", "harmslope", "noisiness")),
        ("formant", 3, "formant", "st", 0, 36, ("brightness", "mid", "uppermid", "resonance")),
        ("skew_h", 4, "skew horizontal", "pct_bi", -1, 1, _SHAPE)],
    3: [("correlation", 0, "correlation", "pct_bi", -1, 1, ("noisiness", "brightness", "harmslope")),
        ("width", 1, "width", "pct", 0, 1, ("noisiness", "brightness"))],
    5: [("m1", 0, "modulator 1 amount", "pct", 0, 1, _FM), ("m2", 2, "modulator 2 amount", "pct", 0, 1, _FM),
        ("m3", 4, "modulator 3 amount", "pct", 0, 1, _FM)],
    6: [("m1", 0, "modulator 1 amount", "pct", 0, 1, _FM), ("m2", 2, "modulator 2 amount", "pct", 0, 1, _FM)],
    7: [("morph", 0, "morph", "pct", 0, 1, _SHAPE),
        ("formant", 1, "formant", "st", -36, 36, ("brightness", "mid", "uppermid", "resonance"))],
    8: [("saw", 0, "sawtooth", "pct_bi", -1, 1, _SHAPE), ("pulse", 1, "pulse", "pct_bi", -1, 1, _SHAPE),
        ("triangle", 2, "triangle", "pct_bi", -1, 1, _SHAPE), ("width", 3, "width", "pct", 0, 1, _SHAPE)],
    9: [("exciter", 1, "exciter level", "pct", 0, 1, ("noisiness", "brightness", "onset_bright")),
        ("decay1", 2, "string 1 decay", "pct", 0, 1, ("decay", "sustain", "tail")),
        ("decay2", 3, "string 2 decay", "pct", 0, 1, ("decay", "sustain", "tail")),
        ("detune2", 4, "string 2 detune", "pct_bi", -1, 1, ("beating", "spread"))],
    11: [("wrap", 1, "wrap", "pct", 0, 1, ("harmslope", "noisiness", "brightness")),
         ("mask", 2, "mask", "pct", 0, 1, ("harmslope", "noisiness", "brightness")),
         ("threshold", 3, "threshold", "pct", 0, 1, ("harmslope", "noisiness", "brightness"))],
}
LFO_ENV = ("delay", "attack", "hold", "decay", "sustain", "release")


def osc_knob(i: int, t: int, key: str) -> str:
    return f"a_osc{i}_{OSC_KEY[t]}_{key}"


def lfo_label(i: int) -> str:
    return f"LFO {i + 1}" if i < 6 else f"Scene LFO {i - 5}"


def _extra_knobs() -> list[Knob]:
    k: list[Knob] = []
    for i in (1, 2, 3):
        for t, plist in OSC_PARAMS.items():
            for key, idx, lab, unit, lo, hi, feats in plist:
                k.append(Knob(osc_knob(i, t, key), f"Osc {i} {lab}", "oscillator", lo, hi, unit, targets=feats,
                              xml=(f"a_osc{i}_param{idx}",), extra=True))
    k += [
        Knob("a_fm_switch", "FM routing", "oscillator", 0, 3, "fm_routing", is_int=True, extra=True, targets=_FM),
        Knob("a_fm_depth", "FM depth", "oscillator", -48, 24, "db", extra=True, targets=_FM),
        Knob("a_level_ring_12", "Ring mod 1x2 level", "oscillator", 0, 1, "amp", extra=True,
             targets=("richness", "noisiness", "harmslope", "fundamental"), xml=("a_level_ring12",)),
        Knob("a_level_ring_23", "Ring mod 2x3 level", "oscillator", 0, 1, "amp", extra=True,
             targets=("richness", "noisiness", "harmslope", "fundamental"), xml=("a_level_ring23",)),
        Knob("a_noisecol", "Noise color", "oscillator", -1, 1, "pct_bi", extra=True, targets=("brightness", "air", "noisiness")),
        Knob("character", "Character", "oscillator", 0, 2, "character", is_int=True, extra=True,
             targets=("brightness", "tilt", "harmslope")),
        Knob("a_lowcut", "Low cut", "filter", -72, 15, "cutoff", extra=True,
             targets=("bass", "sub", "lowmid", "fundamental", "loudness")),
        Knob("a_feedback", "Filter feedback", "filter", -1, 1, "pct_bi", extra=True,
             targets=("resonance", "richness", "noisiness", "brightness")),
        Knob("a_f_balance", "Filter balance", "filter", -1, 1, "pct_bi", extra=True, targets=("brightness", "resonance", "tilt")),
        Knob("a_level_pfg", "Pre-filter gain", "drive", -24, 24, "db", extra=True,
             targets=("richness", "harmslope", "noisiness", "loudness")),
        # XML a_pan2 is the scene's stereo width (the plugin calls it "Width"). Pan itself is left out: a panned
        # mono note reads as "wider" in our width measure, so its edits would be mislabelled.
        Knob("a_pan2", "Stereo width", "level", -1, 1, "pct_bi", extra=True, targets=("width", "correlation")),
    ]
    for e, name in ((1, "Amp env"), (2, "Filter env")):
        k += [
            Knob(f"a_env{e}_attack_shape", f"{name} attack curve", "envelope", 0, 2, "attack_shape", is_int=True,
                 extra=True, weight=0.5, targets=("attack", "onset_bright")),
            Knob(f"a_env{e}_decay_shape", f"{name} decay curve", "envelope", 0, 2, "seg_shape", is_int=True,
                 extra=True, weight=0.5, targets=("decay", "sustain")),
            Knob(f"a_env{e}_release_shape", f"{name} release curve", "envelope", 0, 2, "seg_shape", is_int=True,
                 extra=True, weight=0.5, targets=("release", "tail")),
            Knob(f"a_env{e}_mode", f"{name} mode", "envelope", 0, 1, "env_mode", is_int=True, extra=True, weight=0.5,
                 targets=("attack", "decay", "release")),
        ]
    mov = ("movement", "tremolo", "vibrato")
    for i in range(12):
        lab = lfo_label(i)
        if i >= 6:  # scene LFOs: the voice LFOs' rate / amount / shape knobs exist already
            k += [Knob(f"a_lfo{i}_rate", f"{lab} rate", "modulation", -7, 9, "hz_log2", extra=True, targets=mov + ("mod_rate",)),
                  Knob(f"a_lfo{i}_magnitude", f"{lab} amount", "modulation", 0, 1, "pct", extra=True, targets=mov),
                  Knob(f"a_lfo{i}_shape", f"{lab} shape", "modulation", 0, 5, "lfo_shape", is_int=True, extra=True,
                       targets=mov)]
        for p in LFO_ENV:
            unit, lo, hi = ("pct", 0, 1) if p == "sustain" else ("time", -8, 5)
            k.append(Knob(f"a_lfo{i}_{p}", f"{lab} envelope {p}", "modulation", lo, hi, unit, extra=True,
                          weight=0.3, targets=mov))
        k += [Knob(f"a_lfo{i}_deform", f"{lab} deform", "modulation", -1, 1, "pct_bi", extra=True, weight=0.3, targets=mov),
              Knob(f"a_lfo{i}_phase", f"{lab} phase", "modulation", 0, 1, "pct", extra=True, weight=0.3, targets=mov),
              Knob(f"a_lfo{i}_unipolar", f"{lab} unipolar", "modulation", 0, 1, "onoff", is_int=True, extra=True,
                   weight=0.3, targets=mov)]
    return k


# ---------------------------------------------------------------- type switches (2026-11-26: "types" and v4 mixes)
# An oscillator can be switched to Classic, Sine or Modern: the types whose settings Surge's own init templates
# (patches_factory/Templates: Init Saw, Init Sine, Init Modern) give in full. A switch works like choosing the
# type in Surge: the new type's settings start at these defaults, stored the way that type stores them (int or
# float, extra attributes), then the edit's own changes for that type apply. Unison (param5, param6) is kept when
# both types have it. Wavetable / Window are not targets (they need wavetable data the patch may not have).
OSC_DEFAULT_TAGS: dict[int, tuple[str, ...]] = {  # type -> attributes of a_osc{i}_param0..6
    0: ('type="2" value="0.00000000000000"', 'type="2" value="0.50000000000000" extend_range="1"',
        'type="2" value="0.50000000000000"', 'type="2" value="0.00000000000000"',
        'type="2" value="0.00000000000000"', 'type="2" value="0.10000000149012" extend_range="0"',
        'type="0" value="1"'),
    1: ('type="0" value="0"', 'type="2" value="0.00000000000000" extend_range="1" deform_type="0"',
        'type="0" value="1"', 'type="2" value="-60.00000000000000" deactivated="1"',
        'type="2" value="70.00000000000000" deactivated="1"',
        'type="2" value="0.10000000149012" extend_range="0"', 'type="0" value="1"'),
    8: ('type="2" value="1.00000000000000"', 'type="2" value="0.00000000000000" extend_range="1"',
        'type="2" value="0.00000000000000" deform_type="0"', 'type="2" value="0.50000000000000"',
        'type="2" value="0.00000000000000"', 'type="2" value="0.10000000149012" extend_range="0"',
        'type="0" value="1"'),
}


# ---------------------------------------------------------------- effects added to an empty slot (2026-12-02)
# Recipe edits (recipes.py) may add an effect the patch lacks into a free scene-A insert slot. An empty slot has no
# tags in the XML; the new effect starts from typical real settings: per type, the train-split preset slot closest to
# the median of all train slots holding that type (named below). The edit's own changes (e.g. its mix) then apply.
FX_ADD_SLOTS = ("a1", "a2", "a3", "a4")
FX_DEFAULT_TAGS: dict[int, tuple[str, ...]] = {  # type -> attributes of fx{n}_p0..p11
    9: (  # Harmonicscape
        'type="2" value="-7.025090"', 'type="2" value="-3.080368"', 'type="2" value="0.384977"',
        'type="2" value="0.157444"', 'type="2" value="-22.254700" deactivated="0"', 'type="2" value="56.212502" deactivated="0"',
        'type="2" value="0.250000"', 'type="2" value="8.636940"', 'type="0" value="0"',
        'type="0" value="0"', 'type="0" value="0"', 'type="0" value="0"'),
    3: (  # Smoothy Hollow
        'type="2" value="0.000000"', 'type="2" value="-0.625000"', 'type="2" value="0.283929"',
        'type="2" value="-1.352413" deactivated="0"', 'type="2" value="0.817857"', 'type="2" value="0.747321"',
        'type="2" value="0.418750"', 'type="2" value="0.000000"', 'type="0" value="4"',
        'type="2" value="0.000000"', 'type="0" value="1"', 'type="2" value="0.000000" deactivated="1"'),
    12: (  # Bright String Glide
        'type="0" value="2"', 'type="0" value="1"', 'type="2" value="-1.972141"',
        'type="2" value="0.000000"', 'type="2" value="4.000000"', 'type="2" value="60.000000"',
        'type="2" value="7.020000"', 'type="2" value="0.333330"', 'type="2" value="0.000000"',
        'type="2" value="12.000000"', 'type="2" value="-1.000000"', 'type="0" value="0"'),
    1: (  # Flawed Science
        'type="2" value="-1.000000" temposync="1"', 'type="2" value="-0.415038" temposync="1" deactivated="0"', 'type="2" value="0.484821" extend_range="0" deform_type="1"',
        'type="2" value="0.334821" extend_range="0"', 'type="2" value="-14.105346" deactivated="0"', 'type="2" value="43.901775" deactivated="0"',
        'type="2" value="-1.179463"', 'type="2" value="0.091071" extend_range="0"', 'type="2" value="0.000000"',
        'type="0" value="0"', 'type="2" value="1.000000"', 'type="2" value="0.000000"'),
    2: (  # Buggy Brass
        'type="2" value="-5.188394"', 'type="0" value="3"', 'type="2" value="0.540177"',
        'type="2" value="0.888391"', 'type="2" value="0.479464"', 'type="2" value="-11.400028" deactivated="0"',
        'type="2" value="14.850006"', 'type="2" value="-4.371426"', 'type="2" value="39.337486" deactivated="0"',
        'type="2" value="1.000000"', 'type="2" value="0.000000"', 'type="0" value="0"'),
}


def add_fx_slot(patch: SurgePatch, n: int, t: int) -> SurgePatch:
    """Put effect type t, at its default settings, into empty FX slot n (XML numbering, see FX_SLOTS)."""
    if f"<fx{n}_type " in patch.xml:
        raise ValueError(f"FX slot {n} is not empty in {patch.name!r}")
    tags = f'<fx{n}_type type="0" value="{t}" />' + "".join(
        f"<fx{n}_p{i} {a} />" for i, a in enumerate(FX_DEFAULT_TAGS[t]))
    return patch._replace(xml=patch.xml.replace("</parameters>", tags + "</parameters>", 1))


def osc_default(t: int, idx: int) -> float:
    """Surge's default for setting param{idx} of oscillator type t (a switch target)."""
    return float(re.search(r'value="([^"]*)"', OSC_DEFAULT_TAGS[t][idx]).group(1))


def switch_osc_type(patch: SurgePatch, i: int, t: int) -> SurgePatch:
    """Oscillator i of scene A becomes type t, its settings at t's defaults (unison kept if both types have it)."""
    old = int(patch.get(f"a_osc{i}_type"))
    if t == old:
        return patch
    if t not in OSC_DEFAULT_TAGS:
        raise ValueError(f"can't switch an oscillator to {OSC_TYPES[t] if 0 <= t < len(OSC_TYPES) else t}")
    keep_unison = old in UNISON_OSC_TYPES and t in UNISON_OSC_TYPES
    for idx, attrs in enumerate(OSC_DEFAULT_TAGS[t]):
        if not (keep_unison and idx in (5, 6)):
            patch = patch.set_tag(f"a_osc{i}_param{idx}", attrs)
    return patch.set(f"a_osc{i}_type", t)


def _type_knobs() -> list[Knob]:
    """Oscillator and filter types. Not editable: random / pair / move edits never pick them (a random type is not
    musical) and neighbour search ignores them; only the type transplants (edits.TYPE_KINDS) copy a real preset's
    type. Never active either, so the patch texts of earlier runs stay as they were (the structured text already
    names each oscillator's and filter's type)."""
    osc_t = ("harmslope", "oddeven", "brightness", "richness", "fundamental")
    flt_t = ("brightness", "tilt", "rolloff", "bass", "lowmid", "mid", "presence", "air", "resonance")
    k = [Knob(f"a_osc{i}_type", f"Osc {i} type", "oscillator", 0, len(OSC_TYPES) - 1, "osc_type", is_int=True,
              editable=False, targets=osc_t) for i in (1, 2, 3)]
    for f in (1, 2):
        k += [Knob(f"a_filter{f}_type", f"Filter {f} type", "filter", 0, len(FILTER_TYPES) - 1, "filter_type",
                   is_int=True, editable=False, targets=flt_t),
              Knob(f"a_filter{f}_subtype", f"Filter {f} subtype", "filter", 0, 11, "int", is_int=True,
                   editable=False, targets=flt_t)]
    return k


def _foundation_knobs() -> list[Knob]:
    """Switches that recipe edits (recipes.py) flip when a patch lacks what a recipe step needs: unmute oscillator
    2 / 3 or the noise, or put an effect into an empty insert slot; and the voice mode (Poly / Mono), which voice
    edits switch (layers.py). Never active and not editable, like the types: other edit sources never pick them and
    the patch texts of earlier runs stay as they were."""
    k = [Knob(f"a_mute_o{i}", f"Osc {i}", "oscillator", 0, 1, "mute", is_int=True, editable=False,
              targets=("loudness", "richness", "beating", "spread")) for i in (2, 3)]
    k.append(Knob("a_mute_noise", "Noise", "level", 0, 1, "mute", is_int=True, editable=False,
                  targets=("noisiness", "air", "brightness")))
    k.append(Knob("a_polymode", "Voice mode", "oscillator", 0, len(PLAY_MODES) - 1, "play_mode", is_int=True,
                  editable=False))
    for slot in FX_ADD_SLOTS:
        k.append(Knob(f"fx_{slot}_type", f"Insert {slot[1]} effect", "effects", 0, max(FX_TYPES), "fx_type",
                      is_int=True, editable=False, targets=_SPACE + _MOTION, xml=(f"fx{FX_SLOTS[slot]}_type",)))
    return k


MACRO_SOURCE = {7 + i: i + 1 for i in range(8)}  # modulation source id -> macro number


def _macro_knobs() -> list[Knob]:
    """The 8 macros (see MACROS). The value is the macro's position: 0..1, or -1..1 for a bipolar macro. Not
    editable (only macro edits, edits.macro_edit, pick them); active where the macro is routed to something."""
    return [Knob(f"macro{i}", f"Macro {i}", "macro", -1, 1, "macro", editable=False) for i in range(1, 9)]


KNOBS: dict[str, Knob] = _build_knobs()
KNOBS.update({x.param: x for x in _extra_knobs()})
KNOBS.update({x.param: x for x in _type_knobs()})
KNOBS.update({x.param: x for x in _foundation_knobs()})
KNOBS.update({x.param: x for x in _macro_knobs()})
# type-specific oscillator knob -> (oscillator, type), e.g. a_osc1_classic_shape -> (1, 0)
OSC_KNOB_TYPE = {osc_knob(i, t, key): (i, t) for i in (1, 2, 3) for t, plist in OSC_PARAMS.items()
                 for key, *_ in plist}


# ---------------------------------------------------------------- parsed patch state
@dataclass(frozen=True)
class ModRoute:
    source: int
    target: str     # param name
    depth: float

    @property
    def source_name(self) -> str:
        return MOD_SOURCES.get(self.source, f"source {self.source}")


@dataclass
class PatchState:
    """What we know about one (canonical) patch: values, enums, routings and which knobs are active."""

    name: str
    category: str
    values: dict[str, float]                     # every plain numeric param in the XML
    mods: list[ModRoute]
    active: dict[str, bool] = field(default_factory=dict)  # per KNOBS entry
    macros: dict[int, tuple[str, bool]] = field(default_factory=dict)  # macro number -> (name, bipolar)

    # convenience accessors
    def v(self, p: str, default: float = 0.0) -> float:
        return self.values.get(p, default)

    def osc_on(self, i: int) -> bool:
        return self.v(f"a_mute_o{i}") == 0 and self.v(f"a_level_o{i}") > 0

    def osc_type(self, i: int) -> int:
        return int(self.v(f"a_osc{i}_type"))

    def filter_on(self, f: int) -> bool:
        return int(self.v(f"a_filter{f}_type")) != 0

    @property
    def uses_scene_b(self) -> bool:
        return self.v("scenemode") != 0 or self.v("scene_active") != 0

    def lfo_routes(self, i: int) -> list[ModRoute]:
        return [m for m in self.mods if LFO_SOURCE_IDS.get(m.source) == i]


def _valid_char(ref: str) -> bool:
    c = int(ref[1:], 16) if ref[0] in "xX" else int(ref)
    return c in (0x9, 0xA, 0xD) or 0x20 <= c <= 0xD7FF or 0xE000 <= c <= 0xFFFD or 0x10000 <= c <= 0x10FFFF


def parse_patch(patch: SurgePatch, category: str = "") -> PatchState:
    """Parse a *canonical* patch (see SurgeRenderer.canonicalize)."""
    # Some patches contain character references XML doesn't allow (e.g. &#1;); drop them.
    xml = re.sub(r"&#(x[0-9a-fA-F]+|\d+);",
                 lambda m: m.group(0) if _valid_char(m.group(1)) else "", patch.xml)
    root = ET.fromstring(xml)
    params = root.find("parameters")
    values: dict[str, float] = {}
    mods: list[ModRoute] = []
    for el in params:
        try:
            values[el.tag] = float(el.get("value"))
        except (TypeError, ValueError):
            continue
        if el.get("deactivated") == "1":  # e.g. low cut / LFO delay switched off
            values[el.tag + ".off"] = 1.0
        if el.tag.startswith("b_"):  # scene B's routings (we model scene A only)
            continue
        for m in el.findall("modrouting"):
            if m.get("muted", "0") == "0" and float(m.get("depth", 0)) != 0:
                mods.append(ModRoute(int(m.get("source")), el.tag, float(m.get("depth"))))
    # effect knobs read their slot's XML param (only when the slot holds that effect type)
    for slot, n in FX_SLOTS.items():
        t = int(values.get(f"fx{n}_type", 0))
        values[f"fx_{slot}_type"] = float(t)
        for name, idx, *_ in FX_PARAMS.get(t, []):
            values[f"fx_{slot}_{FX_KEY[t]}_{name}"] = values.get(f"fx{n}_p{idx[0]}", 0.0)
    for m in mods:  # routing-depth knobs
        if m.source in LFO_SOURCES and m.target in MOD_TARGETS:
            values[mod_knob(m.source, m.target)] = m.depth
    for i in (1, 2, 3):  # oscillator settings of the osc's current type
        t = int(values.get(f"a_osc{i}_type", 0))
        for key, idx, *_ in OSC_PARAMS.get(t, []):
            values[osc_knob(i, t, key)] = values.get(f"a_osc{i}_param{idx}", 0.0)
    macros = {}
    cc = root.find("customcontroller")
    for e in (cc if cc is not None else []):
        i = int(e.get("i", -1)) + 1
        if 1 <= i <= 8:
            values[f"macro{i}"] = float(e.get("v", 0))
            label = (e.get("label") or "").strip()
            macros[i] = ("" if label in ("-", f"Macro {i}") else label, e.get("bipolar") == "1")
    if MACROS:  # the ring-mod knobs' names (a_level_ring_12) differ from the XML's (a_level_ring12)
        for r in ("12", "23"):
            for p in ("level", "mute"):
                if f"a_{p}_ring{r}" in values:
                    values[f"a_{p}_ring_{r}"] = values[f"a_{p}_ring{r}"]
    meta = root.find("meta")
    st = PatchState(name=(meta.get("name") if meta is not None else None) or patch.name,
                    category=category or (meta.get("category", "") if meta is not None else ""),
                    values=values, mods=mods, macros=macros)
    st.active = compute_active(st)
    return st


def compute_active(st: PatchState) -> dict[str, bool]:
    """The 'active table': a knob is active if changing it can change the sound."""
    act: dict[str, bool] = {}
    any_osc = any(st.osc_on(i) for i in (1, 2, 3))
    for i in (1, 2, 3):
        on = st.osc_on(i)
        unison_type = st.osc_type(i) in UNISON_OSC_TYPES
        act[f"a_level_o{i}"] = on
        act[f"a_osc{i}_octave"] = on
        act[f"a_osc{i}_pitch"] = on
        act[f"a_osc{i}_param6"] = on and unison_type
        act[f"a_osc{i}_param5"] = on and unison_type and st.v(f"a_osc{i}_param6") > 1
    act["a_level_noise"] = st.v("a_mute_noise") == 0 and st.v("a_level_noise") > 0
    act["a_drift"] = any_osc
    filter_env_used = False
    for f in (1, 2):
        on = st.filter_on(f)
        for p in ("cutoff", "resonance", "envmod", "keytrack"):
            act[f"a_filter{f}_{p}"] = on
        filter_env_used |= on and st.v(f"a_filter{f}_envmod") != 0
    filter_env_used |= any(m.source == 16 for m in st.mods)
    act["a_ws_drive"] = int(st.v("a_ws_type")) != 0
    # Same as the drive: the patch text shows the waveshaper only when it is on (an edit may still turn it on,
    # like a new LFO routing sets an inactive depth).
    act["a_ws_type"] = act["a_ws_drive"]
    for p in ("attack", "decay", "sustain", "release"):
        act[f"a_env1_{p}"] = True
        act[f"a_env2_{p}"] = filter_env_used
    for i in range(6):
        routed = bool(st.lfo_routes(i))
        act[f"a_lfo{i}_rate"] = routed
        act[f"a_lfo{i}_magnitude"] = routed
        act[f"a_lfo{i}_shape"] = routed and 0 <= st.v(f"a_lfo{i}_shape") <= 5
    act["a_vca_level"] = True
    # v3 extras
    for i in (1, 2, 3):
        for key, *_ in OSC_PARAMS.get(st.osc_type(i), []):
            act[osc_knob(i, st.osc_type(i), key)] = st.osc_on(i)
    act["a_fm_switch"] = st.osc_on(1)  # osc 2/3 modulate osc 1 (2 > 1 ...) even at level 0
    act["a_fm_depth"] = st.osc_on(1) and int(st.v("a_fm_switch")) != 0
    for r in ("12", "23"):  # before MACROS: never active (the old name was never found in the XML)
        act[f"a_level_ring_{r}"] = MACROS and any_osc and f"a_mute_ring{r}" in st.values \
            and not st.v(f"a_mute_ring{r}")
    routed = {MACRO_SOURCE[m.source] for m in st.mods if m.source in MACRO_SOURCE}
    for i in range(1, 9):
        act[f"macro{i}"] = i in routed
    act["a_noisecol"] = act["a_level_noise"]
    act["character"] = any_osc
    act["a_lowcut"] = any_osc and not st.v("a_lowcut.off")
    act["a_feedback"] = st.filter_on(1) or st.filter_on(2)
    act["a_f_balance"] = st.filter_on(1) and st.filter_on(2)
    act["a_level_pfg"] = any_osc
    act["a_pan2"] = any_osc
    for e in (1, 2):
        for p in ("attack_shape", "decay_shape", "release_shape", "mode"):
            act[f"a_env{e}_{p}"] = act[f"a_env{e}_attack"]
    for i in range(12):
        routed = bool(st.lfo_routes(i))
        if i >= 6:
            act[f"a_lfo{i}_rate"] = act[f"a_lfo{i}_magnitude"] = routed
            act[f"a_lfo{i}_shape"] = routed and 0 <= st.v(f"a_lfo{i}_shape") <= 5
        for p in LFO_ENV + ("deform", "phase", "unipolar"):
            act[f"a_lfo{i}_{p}"] = routed
        act[f"a_lfo{i}_delay"] = routed and not st.v(f"a_lfo{i}_delay.off")
    # routing depths: active where the routing exists
    for m in st.mods:
        if m.source in LFO_SOURCES and m.target in MOD_TARGETS:
            src_lfo = (m.source - 17) if m.source < 23 else None
            act[mod_knob(m.source, m.target)] = src_lfo is None or st.v(f"a_lfo{src_lfo}_magnitude") != 0
    # effects: the slot holds that type, is not disabled, the chain is not bypassed; sends need a send level
    disabled = int(st.v("fx_disable"))
    chain_on = st.v("fx_bypass") == 0
    for slot, n in FX_SLOTS.items():
        t = int(st.v(f"fx{n}_type"))
        on = chain_on and t in FX_PARAMS and not (disabled >> (n - 1)) & 1
        if slot in SEND_LEVEL:
            act[SEND_LEVEL[slot]] = on
            on = on and st.v(SEND_LEVEL[slot]) > 0
        for name, *_ in FX_PARAMS.get(t, []):
            act[f"fx_{slot}_{FX_KEY[t]}_{name}"] = on
    # v3 knobs: only where the patch stores the setting (older presets lack e.g. the ring-mod levels)
    for p, k in KNOBS.items():
        if k.extra and act.get(p) and not all(x in st.values for x in k.xml_params):
            act[p] = False
    return {p: act.get(p, False) for p in KNOBS}


def knob_vector(st: PatchState, params: list[str] | None = None) -> tuple[list[float], list[bool]]:
    """Normalized (0..1) values + active flags, for nearest-neighbour search and EDA."""
    params = params or [p for p, k in KNOBS.items() if k.editable and not k.extra]
    vals = [min(max(KNOBS[p].norm(st.v(p)), 0.0), 1.0) for p in params]
    return vals, [st.active[p] for p in params]


def _space_param(p: str) -> bool:
    return p.startswith("fx_") and ("_delay_" in p or "_reverb" in p)


def has_space_fx(st: PatchState, changes=()) -> bool:
    """A delay or reverb in the patch, or one the edit touches: the only source of repeats after key-up. Without
    one, the 'echo' feature reads a fast release as a step (2026-11-24: 17 of 81 audible echo changes were in
    patches with neither), so pipeline and scorer zero it (`no_echo_without_space`)."""
    return any(_space_param(p) for p in st.values) or any(
        _space_param(c["param"] if isinstance(c, dict) else c.param) for c in changes)


def no_echo_without_space(d: dict[str, float], st: PatchState, changes=()) -> dict[str, float]:
    """Feature changes d with 'echo' zeroed when the patch has no delay or reverb (see has_space_fx)."""
    if d.get("echo") and not has_space_fx(st, changes):
        d = {**d, "echo": 0.0}
    return d


def _p(c) -> str:
    return c["param"] if isinstance(c, dict) else c.param


def _dir(c) -> int:
    """+1 / -1: the change makes the knob's effect stronger / weaker (|value| for modulation depths)."""
    old, new = (c["old"], c["new"]) if isinstance(c, dict) else (c.old, c.new)
    if _p(c).startswith("mod_"):
        old, new = abs(old), abs(new)
    return (new > old) - (new < old)


_ECHO_SOURCE = re.compile(r"^(fx_.*_(delay|reverb)|a_send_fx_|a_env1_)")
_PITCH_MOD = re.compile(r"^mod_\w*pitch$")
_DRIVE = re.compile(r"^(a_ws_drive|a_ws_type|a_level_pfg|fx_\w+_distortion_drive)$")
_UNISON = re.compile(r"^a_osc\d_(param[56]|string_detune2)$")  # unison voices / detune


def guard_artifacts(d: dict[str, float], st: PatchState, changes=()) -> dict[str, float]:
    """Feature changes d without readings our detectors are known to get wrong (2026-11-29, Tomer's spoken A/B pilot:
    3 of 10 edits were measured as something he did not hear). Applied wherever an edit is measured.
      1. echo: zeroed without a delay/reverb in the patch (no_echo_without_space), and also when the edit touches
         no delay/reverb, send level or amp envelope knob: other edits (e.g. a sample & hold LFO on the cutoff)
         make steps after key-up that the echo detector reads as repeats (heard: movement).
      2. vibrato: when the edit adds or deepens pitch modulation, a rise in 'noisiness' (noise between the
         harmonics) is the pitch wobble smearing the harmonics (heard: detuning), so it is zeroed (and a fall when
         the modulation is reduced).
      3. drive: more drive (waveshaper / pre-filter gain / distortion) adds harmonics, so 'noisiness' falls,
         although it sounds grittier, not cleaner; the noisiness change against the drive direction is zeroed.
      4. unison (2026-11-30, with the new noisiness detector): many voices with wide detune fill the gaps between
         the harmonics on real Surge patches, so 'noisiness' rises; people hear thicker / chorused (measured by
         spread and beating), not noisier. A noisiness change in the direction of a unison voices / detune change
         is zeroed."""
    d = no_echo_without_space(d, st, changes)
    ps = [_p(c) for c in changes]
    if d.get("echo") and changes and not any(_ECHO_SOURCE.match(p) for p in ps):
        d = {**d, "echo": 0.0}
    n = d.get("noisiness", 0.0)
    if n:
        for c in changes:
            p, s = _p(c), _dir(c)
            if _PITCH_MOD.match(p) and s and n * s > 0:      # vibrato up -> noisiness up is the wobble
                d = {**d, "noisiness": 0.0}
                break
            if _DRIVE.match(p) and s and n * s < 0:          # drive up -> noisiness down is the added harmonics
                d = {**d, "noisiness": 0.0}
                break
            if _UNISON.match(p) and s and n * s > 0:         # more voices / detune -> noisiness up is the detune
                d = {**d, "noisiness": 0.0}
                break
    return d
