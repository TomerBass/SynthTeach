"""Patch -> text (what the language model reads), and edit <-> text (what it writes).

Formats (see CLAUDE.md §3):
    "flat"        B: one line per active knob, raw XML name and value   (a_filter1_cutoff = -30.000)
    "structured"  C: grouped, human units, active parts only            (Filter 1: LP 12 dB, cutoff ...)
                  off=True adds one last line naming the parts that are off but an edit can turn on (off_text)

Edits are always written in the flat form so they can be parsed back exactly:
    a_filter1_cutoff: -30.000 -> -6.000
"""
from __future__ import annotations

import re

from . import knobs as _knobs  # _knobs.MACROS read at call time
from .knobs import (FILTER_CONFIGS, FILTER_TYPES, FX_KEY, FX_PARAMS, FX_SLOTS, FX_TYPES, KNOBS, LFO_SHAPES,
                    LFO_SOURCES, MACRO_SOURCE, MOD_TARGETS, OSC_PARAMS, OSC_TYPES, PLAY_MODES, SEND_LEVEL,
                    SLOT_LABEL, UNISON_OSC_TYPES, WS_TYPES, PatchState, _hz, lfo_label, mod_knob, osc_knob)


def _enum(names: list[str], v: float) -> str:
    i = int(v)
    return names[i] if 0 <= i < len(names) else f"type {i}"


def _k(st: PatchState, p: str) -> str:
    return KNOBS[p].fmt(st.v(p))


def patch_to_text(st: PatchState, fmt: str = "structured", with_name: bool = False, off: bool = False) -> str:
    if fmt == "flat":
        return patch_to_flat(st)
    if fmt == "structured":
        return patch_to_structured(st, with_name, off)
    raise ValueError(f"unknown format {fmt!r}")


def patch_to_flat(st: PatchState) -> str:
    lines = []
    for p, k in KNOBS.items():
        if st.active.get(p) and (_knobs.MACROS or k.unit != "macro"):
            v = st.v(p)
            lines.append(f"{p} = {int(v)}" if k.is_int else f"{p} = {v:.3f}")
    return "\n".join(lines)


def patch_to_structured(st: PatchState, with_name: bool = False, off: bool = False) -> str:
    """Patch names are left out by default: names like "Dark Pad" leak hints, and many are just noise."""
    L: list[str] = []
    if with_name:
        L.append(f"Patch: {st.name}")
    if st.category:
        L.append(f"Category: {st.category}")
    L.append(f"Voice mode: {_enum(PLAY_MODES, st.v('a_polymode'))}; osc drift {_k(st, 'a_drift')}; "
             f"character {_k(st, 'character')}")

    for i in (1, 2, 3):
        if not st.osc_on(i):
            continue
        t = st.osc_type(i)
        parts = [_enum(OSC_TYPES, t), f"level {_k(st, f'a_level_o{i}')}"]
        if st.v(f"a_osc{i}_octave"):
            parts.append(f"octave {int(st.v(f'a_osc{i}_octave')):+d}")
        if st.v(f"a_osc{i}_pitch"):
            parts.append(f"pitch {_k(st, f'a_osc{i}_pitch')}")
        if t in UNISON_OSC_TYPES:
            parts.append(f"unison {_k(st, f'a_osc{i}_param6')}")
            if st.active[f"a_osc{i}_param5"]:
                parts.append(f"detune {_k(st, f'a_osc{i}_param5')}")
        for key, _, lab, *_ in OSC_PARAMS.get(t, []):  # the type's shape settings
            parts.append(f"{lab} {_k(st, osc_knob(i, t, key))}")
        L.append(f"Osc {i}: " + ", ".join(parts))
    if st.active["a_fm_depth"]:
        L.append(f"FM: {_k(st, 'a_fm_switch')}, depth {_k(st, 'a_fm_depth')}")
    rings = [f"{lab} level {_k(st, p)}" for p, lab in (("a_level_ring_12", "1x2"), ("a_level_ring_23", "2x3"))
             if st.v(p) > 0 and not st.v(p.replace("level", "mute"))]
    if rings:
        L.append("Ring mod: " + ", ".join(rings))
    if st.active["a_level_noise"]:
        L.append(f"Noise: level {_k(st, 'a_level_noise')}, color {_k(st, 'a_noisecol')}")

    for f in (1, 2):
        if not st.filter_on(f):
            continue
        L.append(f"Filter {f}: {_enum(FILTER_TYPES, st.v(f'a_filter{f}_type'))}, "
                 f"cutoff {_k(st, f'a_filter{f}_cutoff')}, resonance {_k(st, f'a_filter{f}_resonance')}, "
                 f"env amount {_k(st, f'a_filter{f}_envmod')}, keytrack {_k(st, f'a_filter{f}_keytrack')}")
    sect = [_enum(FILTER_CONFIGS, st.v("a_fb_config")),
            f"low cut {_k(st, 'a_lowcut') if st.active['a_lowcut'] else 'off'}"]
    if st.active["a_feedback"]:
        sect.append(f"feedback {_k(st, 'a_feedback')}")
    if st.active["a_f_balance"]:
        sect.append(f"balance {_k(st, 'a_f_balance')}")
    sect.append(f"pre-filter gain {_k(st, 'a_level_pfg')}")
    L.append("Filter section: " + ", ".join(sect))
    if st.active["a_ws_drive"]:
        L.append(f"Waveshaper: {_enum(WS_TYPES, st.v('a_ws_type'))}, drive {_k(st, 'a_ws_drive')}")

    env_default = {"attack_shape": 1, "decay_shape": 1, "release_shape": 2, "mode": 0}  # the usual settings

    def env(e: int, name: str) -> str:
        curves = [f"{KNOBS[f'a_env{e}_{p}'].label.split(' ', 2)[-1]} {_k(st, f'a_env{e}_{p}')}"
                  for p, d in env_default.items() if int(st.v(f"a_env{e}_{p}", d)) != d]
        return (f"{name}: attack {_k(st, f'a_env{e}_attack')}, decay {_k(st, f'a_env{e}_decay')}, "
                f"sustain {_k(st, f'a_env{e}_sustain')}, release {_k(st, f'a_env{e}_release')}"
                + ("; " + ", ".join(curves) if curves else ""))
    L.append(env(1, "Amp envelope"))
    if st.active["a_env2_attack"]:
        L.append(env(2, "Filter envelope"))

    for i in range(12):  # voice LFOs 1-6, scene LFOs 1-6
        routes = st.lfo_routes(i)
        if not routes:
            continue
        targets = ", ".join(_route_text(m) for m in routes)
        L.append(f"{lfo_label(i)}: {_enum(LFO_SHAPES, st.v(f'a_lfo{i}_shape'))}, rate {_k(st, f'a_lfo{i}_rate')}, "
                 f"amount {_k(st, f'a_lfo{i}_magnitude')}{_lfo_extras(st, i)} -> {targets}")
    if _knobs.MACROS:  # each routed macro: its name, position and what it moves
        for i in range(1, 9):
            routes = [m for m in st.mods if MACRO_SOURCE.get(m.source) == i]
            if routes:
                name = st.macros.get(i, ("", False))[0]
                L.append(f"Macro {i}{f' {name!r}' if name else ''}: {_k(st, f'macro{i}')} -> "
                         + ", ".join(f"{_fx_label(m.target, st) or _param_label(m.target)} ({m.depth:+.2f})"
                                     for m in routes))
    other = [m for m in st.mods if m.source not in range(17, 29) and m.target in KNOBS
             and not (_knobs.MACROS and m.source in MACRO_SOURCE)]
    if other:
        L.append("Other modulation: " + ", ".join(
            f"{m.source_name} -> {_param_label(m.target)} ({m.depth:+.2f})" for m in other))
    L.append(f"Amp level: {_k(st, 'a_vca_level')}, stereo width {_k(st, 'a_pan2')}")
    L += effects_text(st)
    if off and (line := off_text(st)):
        L.append(line)
    return "\n".join(L)


def _runs(nums: list[int]) -> str:
    """[1, 3, 4, 5, 6] -> "1, 3-6"."""
    out, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(f"{nums[i]}-{nums[j]}" if j > i + 1 else ", ".join(map(str, nums[i:j + 1])))
        i = j + 1
    return ", ".join(out)


def off_text(st: PatchState) -> str:
    """The parts the structured text leaves out because they are off, but an edit can turn on with a knob the
    model may write (evaluate.validate): Surge's layout is the same in every patch, so with this line the model sees
    the whole map, not just what is on. Left out: parts no knob can turn on (a muted osc 1: no mute knob; low cut,
    already shown as "low cut off"; ring mod), scene LFOs (rarely used), and parts that are on but set to do nothing
    (e.g. 1 unison voice), which the active lines already show.
    "" when nothing is off."""
    parts = []
    for i in (1, 2, 3):  # its type is what will sound once it is on
        muted = st.v(f"a_mute_o{i}") != 0
        if not st.osc_on(i) and (not muted or f"a_mute_o{i}" in KNOBS):  # osc 1 has no mute knob
            parts.append(f"Osc {i} ({_enum(OSC_TYPES, st.osc_type(i))}, {'muted' if muted else 'level 0'})")
    if not st.active["a_level_noise"]:
        parts.append("Noise")
    if st.osc_on(1) and int(st.v("a_fm_switch")) == 0:
        parts.append("FM")
    parts += [f"Filter {f}" for f in (1, 2) if not st.filter_on(f)]
    if int(st.v("a_ws_type")) == 0:
        parts.append("Waveshaper")
    if not st.active["a_env2_attack"] and (st.filter_on(1) or st.filter_on(2)):
        parts.append("Filter envelope (env amount 0)")
    free = [i + 1 for i in range(6) if not st.lfo_routes(i)]
    if free:
        parts.append(f"LFO {_runs(free)} (not routed)")
    empty = [j for j in (1, 2, 3, 4) if int(st.v(f"fx_a{j}_type")) == 0]
    if empty:
        parts.append(f"Insert FX {_runs(empty)} (empty)")
    return ("Off: " + ", ".join(parts)) if parts else ""


def _lfo_extras(st: PatchState, i: int) -> str:
    """An LFO's non-default deform / phase / polarity and its own envelope (when it shapes the movement)."""
    out = []
    if abs(st.v(f"a_lfo{i}_deform")) >= 0.005:
        out.append(f"deform {_k(st, f'a_lfo{i}_deform')}")
    if abs(st.v(f"a_lfo{i}_phase")) >= 0.005:
        out.append(f"phase {_k(st, f'a_lfo{i}_phase')}")
    if st.v(f"a_lfo{i}_unipolar"):
        out.append("unipolar")
    delay_on = st.active.get(f"a_lfo{i}_delay") and st.v(f"a_lfo{i}_delay", -8) > -8
    if delay_on or st.v(f"a_lfo{i}_attack", -8) > -8 or st.v(f"a_lfo{i}_hold", -8) > -8 \
            or st.v(f"a_lfo{i}_sustain", 1) < 1 or st.v(f"a_lfo{i}_release", 5) < 5:
        segs = [p for p in ("delay", "attack", "hold", "decay", "sustain", "release") if p != "delay" or delay_on]
        out.append("envelope " + " ".join(f"{p} {_k(st, f'a_lfo{i}_{p}')}" for p in segs))
    return (", " + ", ".join(out)) if out else ""


def _route_text(m) -> str:
    if m.source in LFO_SOURCES and m.target in MOD_TARGETS:
        return f"{_param_label(m.target)} ({KNOBS[mod_knob(m.source, m.target)].fmt(m.depth)})"
    return f"{_param_label(m.target)} ({m.depth:+.2f})"


def effects_text(st: PatchState) -> list[str]:
    """One line per active effect that scene A hears, with its editable settings."""
    out = []
    for slot, n in FX_SLOTS.items():
        t = int(st.v(f"fx{n}_type"))
        keys = [(f"fx_{slot}_{FX_KEY[t]}_{name}", lab, idx) for name, idx, lab, *_ in FX_PARAMS.get(t, [])]
        if not keys or not st.active.get(keys[0][0]):
            continue
        parts = []
        for k, lab, idx in keys:
            if t == 6:  # EQ: show each band's frequency with its gain
                parts.append(f"{lab.replace(' gain', '')} at {_hz(st.v(f'fx{n}_p{idx[0] + 1}'))} {KNOBS[k].fmt(st.v(k))}")
            else:
                parts.append(f"{lab} {KNOBS[k].fmt(st.v(k))}")
        if slot in SEND_LEVEL:
            parts.append(f"send level {KNOBS[SEND_LEVEL[slot]].fmt(st.v(SEND_LEVEL[slot]))}")
        out.append(f"Effect ({SLOT_LABEL[slot[0]]} {slot[1]}): {FX_TYPES[t]}, " + ", ".join(parts))
    return out


def _fx_label(p: str, st: PatchState) -> str | None:
    """An effect setting as the XML names it (fx7_p10) -> e.g. "global 1 Distortion high cut" (with MACROS)."""
    m = re.fullmatch(r"fx(\d+)_p(\d+)", p)
    if not m:
        return None
    n, i = int(m.group(1)), int(m.group(2))
    slot = next((s for s, x in FX_SLOTS.items() if x == n), None)
    t = int(st.v(f"fx{n}_type"))
    name = next((lab for _, idx, lab, *_ in FX_PARAMS.get(t, []) if idx[0] == i), f"setting {i}")
    return f"{f'{SLOT_LABEL[slot[0]]} {slot[1]}' if slot else f'slot {n}'} {FX_TYPES.get(t, 'effect')} {name}"


def _param_label(p: str) -> str:
    if p in KNOBS:
        return KNOBS[p].label
    return {"a_pitch": "pitch", "a_pan": "pan", "a_volume": "volume"}.get(p, p)


# ---------------------------------------------------------------- edits
EDIT_LINE = re.compile(r"^\s*(\w+)\s*:\s*(-?[\d.]+)\s*->\s*(-?[\d.]+)\s*$")


def edit_to_text(changes: list[tuple[str, float, float]]) -> str:
    return "\n".join(f"{p}: {_num(p, a)} -> {_num(p, b)}" for p, a, b in changes)


def edit_to_human(changes: list[tuple[str, float, float]]) -> str:
    return "\n".join(f"{KNOBS[p].label}: {KNOBS[p].fmt(a)} -> {KNOBS[p].fmt(b)}" for p, a, b in changes)


def parse_edit(text: str) -> list[tuple[str, float, float]]:
    out = []
    for line in text.splitlines():
        m = EDIT_LINE.match(line)
        if m:
            out.append((m.group(1), float(m.group(2)), float(m.group(3))))
    return out


def _num(p: str, v: float) -> str:
    return str(int(round(v))) if KNOBS.get(p) and KNOBS[p].is_int else f"{v:.3f}"
