"""Clear, deliberate single-change examples for each audio feature (for the feature explainer page).

Each example: a suitable base patch, an optional common setup, and one change, rendered before/after with the
pipeline's renderer and measured with the pipeline's features. Unlike the dataset edits, these may touch any
Surge parameter (also oscillator shape, sub oscillator, LFO routings), because their only job is to show a
feature cleanly.

    PYTHONPATH=src .venv/bin/python -m synthteach.textbook          # render + print what each one moves
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .features import FEATURES, THRESHOLDS, audible, delta, describe, features, noise_thresholds
from .fxp import SurgePatch

INIT_SAW = Path("/Library/Application Support/Surge XT/patches_factory/Templates/Init Saw.fxp")
# One plain Classic saw, filter off, noise muted, instant envelope: every change below is the only thing that moves.


@dataclass
class Example:
    key: str
    change: str                                   # plain description of the one change
    after: dict[str, float]                       # params set only in "after"
    setup: dict[str, float] = field(default_factory=dict)   # params set in both (to make the effect clear)
    route: tuple[str, int, float] | None = None   # (target param, source id, depth) added in "after"
    fx: tuple | None = None                       # (slot, preset folder, preset, overrides) inserted in both
    meant_for: tuple[str, ...] = ()               # features it is designed to show (others may move too)


def add_route(p: SurgePatch, target: str, source: int, depth: float) -> SurgePatch:
    """Add a modulation routing (e.g. LFO 1 = source 17) to a parameter."""
    route = f'<modrouting source="{source}" depth="{depth:.6f}" muted="0" source_index="0" />'
    m = re.search(rf'<{target} (type="\d+" value="[^"]*"[^>]*?)\s*/>', p.xml)  # may carry extra attributes
    if m is not None:  # plain element: open it up
        new = f'<{target} {m.group(1)}>{route}</{target}>'
        return p._replace(xml=p.xml[:m.start()] + new + p.xml[m.end():])
    close = p.xml.find(f"</{target}>")  # already has routings: add one more
    if close < 0:
        raise KeyError(f"{target} not found")
    return p._replace(xml=p.xml[:close] + route + p.xml[close:])


FX_PRESETS = Path("/Library/Application Support/Surge XT/fx_presets")


_FX_TYPES_CACHE: dict[int, dict[int, int]] = {}


def fx_param_types(fx_type: int) -> dict[int, int]:
    """p index -> XML type flag (0 int, 2 float), read from real patches that use this effect."""
    if fx_type not in _FX_TYPES_CACHE:
        from collections import Counter
        from .catalog import list_patches
        from .patch_table import CACHE, canonical_patch
        seen: dict[int, Counter] = {}
        for e in list_patches():
            if not (CACHE / f"{e.id}.fxp").exists():
                continue
            x = canonical_patch(e).xml
            for n in re.findall(rf'<fx(\d+)_type type="0" value="{fx_type}"', x):
                for i, ty in re.findall(rf'<fx{n}_p(\d+) type="(\d+)"', x):
                    seen.setdefault(int(i), Counter())[int(ty)] += 1
            if seen and sum(seen[0].values()) >= 20:
                break
        _FX_TYPES_CACHE[fx_type] = {i: c.most_common(1)[0][0] for i, c in seen.items()}
    return _FX_TYPES_CACHE[fx_type]


def insert_fx(p: SurgePatch, slot: int, folder: str, preset: str, overrides: dict[int, float] | None = None) -> SurgePatch:
    """Put an effect (from one of Surge's own .srgfx presets) into an empty XML slot (1 = scene A insert 1)."""
    snap = re.search(r"<snapshot ([^>]*)/>", (FX_PRESETS / folder / f"{preset}.srgfx").read_text()).group(1)
    attrs = dict(re.findall(r'(\w+)="([^"]*)"', snap))
    vals = {i: attrs.get(f"p{i}", "0") for i in range(12)}
    for i, v in (overrides or {}).items():
        vals[i] = f"{v:.6f}"
    types = fx_param_types(int(attrs["type"]))  # Surge reads a value by its type flag: it must be the real one
    els = f'<fx{slot}_type type="0" value="{attrs["type"]}" />' + "".join(
        f'<fx{slot}_p{i} type="{types.get(i, 2)}" value="{int(float(v)) if types.get(i, 2) == 0 else float(v):g}" />'
        for i, v in vals.items())
    anchor = re.search(r'<fx_disable type="0" value="\d+" />', p.xml)
    return p._replace(xml=p.xml[:anchor.end()] + els + p.xml[anchor.end():])


T = np.log2  # envelope times are stored as log2 seconds
LP24 = {"a_filter1_type": 2}
EXAMPLES = [
    Example("filter_down", "Low-pass cutoff 6 kHz → 740 Hz", after={"a_filter1_cutoff": 9.0},
            setup={**LP24, "a_filter1_cutoff": 45.0},
            meant_for=("brightness", "tilt", "rolloff", "uppermid", "presence", "harmslope", "richness")),
    Example("filter_up", "Low-pass cutoff 1.4 kHz → 17 kHz", after={"a_filter1_cutoff": 64.0},
            setup={**LP24, "a_filter1_cutoff": 20.0}, meant_for=("air", "presence", "brightness")),
    Example("resonance", "Filter resonance 0 % → 85 % (low-pass at 1.4 kHz)", after={"a_filter1_resonance": 0.85},
            setup={**LP24, "a_filter1_cutoff": 20.0, "a_filter1_resonance": 0.0}, meant_for=("resonance", "mid")),
    Example("sub", "Sub-oscillator mix 0 → 100 % (square one octave down)", after={"a_osc1_param3": 1.0},
            meant_for=("bass", "lowmid")),
    Example("square_neg", "Oscillator shape: saw → square (shape −100 %)", after={"a_osc1_param0": -1.0},
            meant_for=("oddeven",)),
    Example("unison", "Unison 1 → 7 voices (detune 30 cents)", after={"a_osc1_param6": 7},
            setup={"a_osc1_param5": 0.30}, meant_for=("spread", "beating", "width", "correlation")),
    Example("noise", "Noise oscillator on (level 70 %)", after={"a_mute_noise": 0},
            setup={"a_level_noise": 0.7, "a_mute_noise": 1}, meant_for=("noisiness",)),
    Example("drive", "Waveshaper 'Asymmetric' drive 0 → +18 dB (low-pass at 1.4 kHz before it)",
            after={"a_ws_drive": 18.0}, setup={**LP24, "a_filter1_cutoff": 20.0, "a_ws_type": 3, "a_ws_drive": 0.0},
            meant_for=("richness", "harmslope", "oddeven")),
    Example("attack", "Amp attack 0 ms → 400 ms", after={"a_env1_attack": T(0.4)}, meant_for=("attack",)),
    Example("decay", "Amp decay 80 ms → 800 ms (sustain 20 %)", after={"a_env1_decay": T(0.8)},
            setup={"a_env1_decay": T(0.08), "a_env1_sustain": 0.2}, meant_for=("decay",)),
    Example("sustain", "Amp sustain 100 % → 10 % (decay 300 ms)", after={"a_env1_sustain": 0.1},
            setup={"a_env1_decay": T(0.3)}, meant_for=("sustain",)),
    Example("release", "Amp release 30 ms → 1.5 s", after={"a_env1_release": T(1.5)},
            setup={"a_env1_release": T(0.03)}, meant_for=("release", "tail")),
    Example("pluck", "Filter envelope amount 0 → +48 st (cutoff 440 Hz, filter env decay 250 ms, sustain 0)",
            after={"a_filter1_envmod": 48.0},
            setup={**LP24, "a_filter1_cutoff": 0.0, "a_env2_attack": -8.0, "a_env2_decay": T(0.25), "a_env2_sustain": 0.0},
            meant_for=("onset_bright",)),
    Example("sweep", "Filter envelope decay 80 ms → 800 ms (amount +48 st, cutoff 440 Hz)", after={"a_env2_decay": T(0.8)},
            setup={**LP24, "a_filter1_cutoff": 0.0, "a_filter1_envmod": 48.0, "a_env2_attack": -8.0,
                   "a_env2_decay": T(0.08), "a_env2_sustain": 0.0}, meant_for=("sweep_time",)),
    Example("wah", "LFO 1 (sine, 3 Hz) → low-pass cutoff (at 1.4 kHz)", after={},
            setup={**LP24, "a_filter1_cutoff": 20.0, "a_lfo0_rate": T(3.0), "a_lfo0_shape": 0, "a_lfo0_magnitude": 1.0},
            route=("a_filter1_cutoff", 17, 24.0), meant_for=("movement",)),  # depth in the parameter's unit (semitones)
    Example("tremolo", "LFO 1 (sine, 5 Hz) → oscillator level", after={},
            setup={"a_lfo0_rate": T(5.0), "a_lfo0_shape": 0, "a_lfo0_magnitude": 1.0},
            route=("a_level_o1", 17, -0.15), meant_for=("tremolo",)),
    Example("level", "Amp level −8 dB", after={"a_vca_level": -8.0}, meant_for=("loudness",)),
    Example("delay", "Delay effect (Surge preset 'Basic 1-8') mix 0 % → 50 %", after={"fx1_p10": 0.5},
            fx=(1, "Delay", "Basic 1-8", {10: 0.0}), meant_for=("echo", "tail")),
    Example("reverb", "Reverb 1 effect (Surge preset 'Cathedral 1') mix 0 % → 50 %", after={"fx1_p9": 0.5},
            fx=(1, "Reverb 1", "Cathedral 1", {9: 0.0}), meant_for=("tail", "release", "correlation")),
    Example("chorus", "Chorus effect (Surge preset 'Fat') mix 0 % → 100 %", after={"fx1_p6": 1.0},
            fx=(1, "Chorus", "Fat", {6: 0.0}), meant_for=("beating", "width", "correlation", "spread")),
    Example("vibrato", "LFO 1 (sine, 5.5 Hz) → pitch, depth 0.3 st", after={},
            setup={"a_lfo0_rate": T(5.5), "a_lfo0_shape": 0, "a_lfo0_magnitude": 1.0},
            route=("a_pitch", 17, 0.3), meant_for=("vibrato",)),
    Example("hp", "High-pass cutoff 50 Hz → 400 Hz (removes the fundamental)", after={"a_filter1_cutoff": -1.9},
            setup={"a_filter1_type": 5, "a_filter1_cutoff": -38.0}, meant_for=("fundamental", "bass", "lowmid")),
]


_BASE: SurgePatch | None = None


NO_CLEAN = {  # features without a clean single-change example at our test notes (C3, C4)
    "sub": "Our test notes are C3 and C4, so even a sub-oscillator lands at 65 Hz, in the bass band; the sub band "
           "(< 60 Hz) only moves for low bass notes. It will matter once bass patches are rendered lower.",
}


def pick(results: dict[str, dict], min_ratio: float = 3.0) -> dict[str, str]:
    """feature -> example key: the example designed for it that moves it most, else any example moving it >= min_ratio."""
    out = {}
    for f in FEATURES:
        if f in NO_CLEAN:
            continue
        r = lambda key: abs(results[key]["delta"][f]) / results[key]["thresholds"][f]
        meant = [ex.key for ex in EXAMPLES if f in ex.meant_for and ex.key in results]
        cands = [k for k in meant if r(k) >= 1] or [k for k in results if r(k) >= min_ratio]
        if cands:
            out[f] = max(cands, key=r)
    return out


def base_patch(renderer) -> SurgePatch:
    global _BASE
    if _BASE is None:
        _BASE = renderer.canonicalize(INIT_SAW)
    return _BASE


def build(ex: Example, renderer) -> tuple[SurgePatch, SurgePatch]:
    b = base_patch(renderer)
    if ex.fx:
        b = insert_fx(b, *ex.fx)
    for k, v in ex.setup.items():
        b = b.set(k, v)
    a = b
    for k, v in ex.after.items():
        a = a.set(k, v)
    if ex.route:
        a = a.set_route(ex.route[0], ex.route[1], ex.route[2])
    return b, a


def render(ex: Example, renderer) -> dict:
    """Render before/after (+3 repeats of before for render noise); returns audio and the measured change."""
    before_p, after_p = build(ex, renderer)
    cfg = renderer.config
    before, after = renderer.render(before_p), renderer.render(after_p)
    f0, f1 = features(before, cfg), features(after, cfg)
    noise = {k: max(abs(delta(f0, features(renderer.render(before_p), cfg))[k]) for _ in range(1)) for k in FEATURES}
    thr = noise_thresholds(noise)
    d = delta(f0, f1)
    return dict(before=before, after=after, f0=f0, f1=f1, delta=d, thresholds=thr, audible=audible(d, thr),
                effect=describe(d, thr))


if __name__ == "__main__":
    from .render import SurgeRenderer
    r = SurgeRenderer()
    for ex in EXAMPLES:
        try:
            m = render(ex, r)
        except Exception as e:
            print(f"{ex.key:12} FAILED: {e}")
            continue
        tgt = ", ".join(f"{f} {abs(m['delta'][f]) / m['thresholds'][f]:.1f}x" for f in ex.meant_for)
        print(f"{ex.key:12} [{tgt}]\n             top: {'; '.join(m['effect'].split('; ')[:4])}")
