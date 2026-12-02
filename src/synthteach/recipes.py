"""Recipe edits (2026-12-02): sound-design steps from tutorials, as edits on our patches.

Source: Attack Magazine's "Synth Secrets" (117 non-drum articles). Claude read each article and wrote its steps as
Surge "moves" in recipe_moves.json: the step's goal and expected result in the article's terms (`goal`,
`expect_text`, `style`), the knob steps, and where the step applies. The request for a recipe edit is written from
these words (the recipe's meaning), not only from what our features measure: style words like "more 80s" have no
feature. Recipe edits are for training only (pipeline refuses --split test).

A move:
    steps  set / add / atleast / atmost on a knob `p`; {"fx": kind, "p": ..} on the patch's effect of that kind
           (delay, reverb, chorus, phaser, flanger); {"lfo": target, depth, rate, shape[, attack]} routes a free
           voice LFO. The first step is the main one: it must move its knob by >= 12% of the range (types, pitches
           and routing depths excepted), else the patch already has it and the move does not fit.
    when   conditions on the patch: lp, ws_on, osc2_on, osc3_on, osc1_unison, osc1_classic, free_lfo, cat=A|B,
           "<knob><=x" / "<knob>>=x".
    base   knob steps that give the patch the style's foundation (e.g. a lone saw for a supersaw).
    expect features the step should move; with "gate": true (unison) or a reverb/delay main step the edit is kept
           only if they move (Tomer's ear tests: a reverb mix raise on a send was not heard, unison on a dark
           layered patch was no supersaw; our tail/echo/spread features do hear these).
    hold   left out (with the reason).
Foundations (Tomer 2026-12-02: a style step on a patch without its foundation sounds wrong; keep the real preset
as "before" and put the foundation in the same edit): where the patch lacks what a step needs, the edit adds it
first, then the step works from that state. At most 3 per edit. Ear test 4/4 "does it, same patch":
    filter   `lp` and filter 1 Off -> LP 24 dB fully open, no resonance / env / keytrack (HP or BP: no fit,
             switching would change the sound by itself)
    ws       `ws_on` and no waveshaper -> Soft at 0 dB
    osc      `osc2_on`/`osc3_on` for a step that tunes that oscillator, which is off -> a copy of osc 1 (Classic,
             Sine or Modern), both 6 dB lower so the in-tune pair is as loud as osc 1 was
    noise    a step raising the noise, which is muted -> on at level 0
    fx       a step raising an effect the patch lacks -> that effect in a free insert slot (knobs.FX_DEFAULT_TAGS),
             mix 0 so the step's own mix brings it in
The edit records every knob as old (the real preset) -> new, so Edit.apply rebuilds it from the preset alone.
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

from .edits import Change, Edit, clean_free_lfos
from .fxp import SurgePatch
from .knobs import (FILTER_TYPES, FX_ADD_SLOTS, FX_KEY, FX_SLOTS, KNOBS, OSC_PARAMS, PatchState, mod_knob, osc_knob,
                    parse_patch)

MOVES_FILE = Path(__file__).with_name("recipe_moves.json")
MIN_STEP = 0.12      # the main step moves its knob by at least 12% of the range
BASE_MAX = 3         # foundations per edit
FX_ADD = {"chorus": 9, "phaser": 3, "flanger": 12, "delay": 1, "reverb": 2}  # Reverb 1: 892 train slots, Reverb 2: 359
OSC_COPY_TYPES = {0, 1, 8}  # their settings are knobs; a wavetable would need its table data copied
LP24 = FILTER_TYPES.index("LP 24 dB")
RAISES = lambda s: "atleast" in s or "set" in s or s.get("add", 0) > 0


def load_moves(with_held: bool = False) -> list[dict]:
    return [m for m in json.load(open(MOVES_FILE)) if with_held or "hold" not in m]


def cond(st: PatchState, c: str) -> bool:
    if c == "lp":
        return st.filter_on(1) and FILTER_TYPES[int(st.v("a_filter1_type"))].startswith("LP")
    if c == "ws_on":
        return st.v("a_ws_type") != 0
    if c in ("osc2_on", "osc3_on"):
        return st.osc_on(int(c[3]))
    if c == "osc1_unison":
        return st.osc_on(1) and st.osc_type(1) in (0, 2, 7, 8)
    if c == "osc1_classic":
        return st.osc_on(1) and st.osc_type(1) == 0
    if c.startswith("cat="):
        return st.category in c[4:].split("|")
    if c == "free_lfo":
        return bool(clean_free_lfos(st))
    m = re.fullmatch(r"(\w+)(<=|>=)(-?[\d.]+)", c)
    if not m:
        raise ValueError(f"unknown recipe condition {c!r}")
    v = st.v(m[1])
    return v <= float(m[3]) if m[2] == "<=" else v >= float(m[3])


def fx_param(st: PatchState, kind: str, p: str) -> str | None:
    """The knob for setting `p` of the patch's (active) effect of this kind, e.g. fx_a2_chorus_mix."""
    for slot, n in FX_SLOTS.items():
        key = FX_KEY.get(int(st.v(f"fx{n}_type")), "")
        name = f"fx_{slot}_{key}_{p}"
        if key.startswith(kind) and name in KNOBS and st.active.get(name):
            return name
    return None


def step_changes(st: PatchState, s: dict) -> list[Change] | None:
    """The changes one step makes on this state ([] = already there, None = impossible here)."""
    if "lfo" in s:
        free = clean_free_lfos(st)
        if not free:
            return None
        i = free[0]
        out = [Change(mod_knob(17 + i, s["lfo"]), 0.0, float(s["depth"]))]
        for k, v in (("rate", s["rate"]), ("shape", s.get("shape", 0)), ("magnitude", 1.0), ("attack", s.get("attack"))):
            if v is not None and abs(st.v(f"a_lfo{i}_{k}") - v) > 1e-3:
                out.append(Change(f"a_lfo{i}_{k}", st.v(f"a_lfo{i}_{k}"), float(v)))
        return out
    p = fx_param(st, s["fx"], s["p"]) if "fx" in s else s["p"]
    if p is None or not st.active.get(p, True):  # inactive knob: changing it does nothing
        return None
    k, old = KNOBS[p], st.v(p)
    new = (s["set"] if "set" in s else old + s["add"] if "add" in s else
           max(old, s["atleast"]) if "atleast" in s else min(old, s["atmost"]))
    new = min(max(new, k.lo), k.hi)
    new = float(round(new)) if k.is_int else round(float(new), 4)
    return [Change(p, old, new)] if abs(new - old) > s.get("tol", 1e-3) else []


def foundations(st: PatchState, mv: dict) -> list[tuple[str, object]] | None:
    """What the move needs and the patch lacks: [(kind, arg)], or None if something it needs can't be added."""
    when, steps, need = mv.get("when", []), mv["steps"], []
    if "lp" in when and not cond(st, "lp"):
        if st.filter_on(1) or st.v("a_filter1_type.off"):
            return None  # HP / BP / notch / comb (or a bypassed filter): switching to LP changes the sound by itself
        need.append(("filter", 1))
    if "ws_on" in when and not cond(st, "ws_on"):
        if st.v("a_ws_type.off"):
            return None
        need.append(("ws", 1))
    for i in (2, 3):
        if f"osc{i}_on" in when and not st.osc_on(i) and any(s.get("p", "").startswith(f"a_osc{i}_") for s in steps):
            if (not st.osc_on(1) or st.osc_type(1) not in OSC_COPY_TYPES or st.v("a_fm_switch") != 0
                    or any(st.v(f"a_mute_ring{r}") == 0 and st.v(f"a_level_ring_{r}") > 0 for r in (12, 23))):
                return None  # a muted osc 2/3 still feeds FM / ring mod: replacing it changes the sound
            need.append(("osc", i))
    if any(s.get("p") == "a_level_noise" and RAISES(s) for s in steps) and not st.active["a_level_noise"]:
        need.append(("noise", 0))
    for s in steps:
        if "fx" in s and RAISES(s) and ("fx", s["fx"]) not in need:
            have = [FX_KEY.get(int(st.v(f"fx{n}_type")), "") for n in FX_SLOTS.values()]
            if not any(k.startswith(s["fx"]) for k in have):  # present but silent: not added again
                need.append(("fx", s["fx"]))
    return need


def foundation_changes(st: PatchState, mv: dict, kind: str, arg, taken: set[str]) -> tuple[list[Change], str] | None:
    """Knob changes that add one foundation, and its description."""
    def ch(p, new):
        return [Change(p, st.v(p), float(new))] if p in st.values and abs(st.v(p) - new) > 1e-6 else []
    if kind == "filter":
        out = [Change("a_filter1_type", st.v("a_filter1_type"), float(LP24))] + ch("a_filter1_subtype", 0)
        for k, v in (("cutoff", 70.0), ("resonance", 0.0), ("envmod", 0.0), ("keytrack", 0.0)):
            out += ch(f"a_filter1_{k}", v)
        if not st.filter_on(2):  # filter feedback starts working once a filter is on
            out += ch("a_feedback", 0.0)
        return out, "Filter 1: Off -> LP 24 dB, fully open"
    if kind == "ws":
        return [Change("a_ws_type", st.v("a_ws_type"), 1.0)] + ch("a_ws_drive", 0.0), "Waveshaper: Off -> Soft at 0 dB"
    if kind == "osc":
        i, t = arg, st.osc_type(1)
        lv = round(st.v("a_level_o1") * 0.5 ** (1 / 3), 4)  # Surge level is cubic: -6 dB each
        out = ch(f"a_mute_o{i}", 0) + ch("a_level_o1", lv) + ch(f"a_level_o{i}", lv)
        switch = st.osc_type(i) != t
        if switch:
            out.append(Change(f"a_osc{i}_type", float(st.osc_type(i)), float(t)))
        copy = [f"param{j}" for j in (5, 6)] + ["octave", "pitch"]
        pairs = [(f"a_osc{i}_{x}", f"a_osc1_{x}") for x in copy]
        pairs += [(osc_knob(i, t, key), osc_knob(1, t, key)) for key, *_ in OSC_PARAMS.get(t, [])]
        for dst, src in pairs:
            v = st.v(src)
            if switch or abs(st.v(dst) - v) > 1e-6:  # after a switch the new type starts at defaults: set all
                out.append(Change(dst, st.v(dst), v))
        return out, f"Osc {i}: off -> a copy of Osc 1 (both 6 dB lower)"
    if kind == "noise":
        return ch("a_mute_noise", 0) + [Change("a_level_noise", st.v("a_level_noise"), 0.0)], "Noise: muted -> on"
    if kind == "fx":
        if st.v("fx_bypass") != 0:
            return None
        dis = int(st.v("fx_disable"))
        free = [s for s in FX_ADD_SLOTS if st.v(f"fx{FX_SLOTS[s]}_type") == 0 and s not in taken
                and not (dis >> (FX_SLOTS[s] - 1)) & 1]
        if not free:
            return None
        slot, t = free[0], FX_ADD[arg]
        taken.add(slot)
        has_mix = any(s.get("fx") == arg and s["p"] == "mix" for s in mv["steps"])
        mix = 0.0 if has_mix else 0.3
        out = [Change(f"fx_{slot}_type", 0.0, float(t)), Change(f"fx_{slot}_{FX_KEY[t]}_mix", 0.0, mix)]
        return out, f"Insert {slot[1]}: empty -> {FX_KEY[t].rstrip('12')} (typical settings)"
    raise ValueError(kind)


@dataclass
class RecipeEdit:
    edit: Edit
    move: dict
    foundation: list[str]     # foundations added, in words
    gate: bool                # kept only if the expected features move

    def gate_ok(self, d: dict, thr: dict) -> bool:
        return expected_moved(self.move, d, thr) if self.gate else True


def needs_gate(mv: dict) -> bool:
    return bool(mv.get("gate")) or mv["steps"][0].get("fx", "").startswith(("reverb", "delay"))


def expected_moved(mv: dict, d: dict, thr: dict) -> bool:
    return all((d[f] > thr[f]) if sg == "+" else (d[f] < -thr[f]) for f, sg in (mv.get("expect") or {}).items())


def recipe_edit(st: PatchState, canon: SurgePatch, mv: dict) -> RecipeEdit | None:
    """The edit for move `mv` on this patch, or None if the move does not fit it."""
    need = foundations(st, mv)
    if need is None:
        return None
    steps_base = [c for s in mv.get("base", []) for c in (step_changes(st, s) or [])]
    if len(need) + len(steps_base) > BASE_MAX:
        return None  # too far from the style's foundation: the edit would replace the sound
    found, words, taken = [], [], set()
    for kind, arg in need:
        r = foundation_changes(st, mv, kind, arg, taken)
        if r is None:
            return None
        found += r[0]
        words.append(r[1])
    found += steps_base
    words += [f"{KNOBS[c.param].label}: {KNOBS[c.param].fmt(c.old)} -> {KNOBS[c.param].fmt(c.new)}" for c in steps_base]
    st2 = st
    if found:
        st2 = parse_patch(Edit(tuple(found), "recipe", "", "recipe").apply(canon), st.category)
        if ("noise", 0) in need:
            st2.active["a_level_noise"] = True  # on at level 0: the step raises it
    if not all(cond(st2, c) for c in mv.get("when", [])):
        return None
    out: list[Change] = []
    for j, s in enumerate(mv["steps"]):
        c = step_changes(st2, s)
        if j == 0:
            if not c:
                return None  # impossible here, or already there
            k = KNOBS[c[0].param]
            if (not c[0].param.startswith("mod_") and not c[0].param.endswith(("_type", "_subtype", "_pitch"))
                    and abs(c[0].new - c[0].old) < MIN_STEP * (k.hi - k.lo)):
                return None  # too small to matter
        out += c or []
    # one change per knob, old = the real preset; the main step first (it names the edit's family)
    moved = {c.param for c in out}
    changes = [Change(c.param, st.v(c.param), c.new) for c in out]
    changes += [c for c in found if c.param not in moved]
    changes = [c for c in changes if abs(c.new - c.old) > 1e-9 or KNOBS[c.param].unit == "fx_type"]
    fam = KNOBS[changes[0].param].family
    edit = Edit(tuple(changes), "recipe", fam, "recipe", module="+".join(k for k, _ in need), recipe=mv["id"])
    return RecipeEdit(edit, mv, words, needs_gate(mv))


def fit_counts(moves: list[dict], states: list[tuple[PatchState, SurgePatch]]) -> dict[str, int]:
    """How many of these patches each move fits (for balancing: a move that fits everything is not picked more)."""
    return {mv["id"]: sum(1 for st, canon in states if recipe_edit(st, canon, mv)) for mv in moves}


def recipe_edits(st: PatchState, canon: SurgePatch, moves: list[dict], counts: dict[str, int],
                 rng: random.Random, n: int) -> list[RecipeEdit]:
    """Up to `n` recipe edits for one patch: distinct moves that fit it, each picked with weight 1 / (how many
    patches it fits), so moves that fit almost every patch (a reverb raise) don't crowd out rare ones."""
    fits = [x for mv in moves if (x := recipe_edit(st, canon, mv))]
    out, seen = [], set()
    while fits and len(out) < n:
        x = rng.choices(fits, [1 / max(counts.get(f.move["id"], 1), 1) for f in fits])[0]
        fits.remove(x)
        key = tuple((c.param, round(c.new, 4)) for c in x.edit.changes)
        if key not in seen:
            seen.add(key)
            out.append(x)
    return out
