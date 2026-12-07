"""Edit generation (CLAUDE.md §7). An edit = 1-3 knob changes on *active* knobs of one patch.

Sources:
    random  one active knob, up or down by small/medium/large (10/25/50% of its range); includes effect
            parameters (reverb/delay/chorus/EQ/...), send levels, LFO shapes and LFO routing depths
    lfo     a new LFO routing on an unused LFO: wobble (-> filter cutoff), tremolo (-> amp level) or
            vibrato (-> pitch), with a fitting shape and rate
    pair    copy the 1-3 knobs where a near similar preset differs most (small, real, musical)
    move    2-4 knobs together along a PCA "move" from real preset differences (see cochange.py),
            sized 0.5/1/2 x how far similar presets typically differ along that move
    transplant  copy one whole functional block from a similar preset: its filter section, amp envelope,
            unison block, an LFO with its routings, or an effect's settings. A designer set those knobs
            together, so the edit is several coordinated knobs with real values (not one knob, not a guess).
            The "drive" mix adds the waveshaper (Surge's drive stage: type + drive), on, off or another type.
    recipe  a sound-design step from a tutorial (recipes.py, --mix recipe; made by the pipeline, not make_edits)
    cover   one knob that is common in presets but that no train example had changed by 2026-12-06 (COVER_KNOBS)
    unroute remove modulation: the amount of every routed LFO (or of one) to 0 (--mix cover)
    volume  amp level up or down 3 / 6 / 9 dB: a plain volume change, kept on loudness alone (--mix cover)
    layer / voice  a note joining after a delay, or Poly <-> Mono (layers.py, --mix layer; made by the pipeline)
    macro   one routed macro (the patch designer's own control) moved up or down (--mix macro)
v3 (default for new runs, 2026-11-23) adds ~235 knobs (Knob.extra): each oscillator type's shape settings, FM and
ring mod, low cut / filter feedback / balance / pre-filter gain, noise color, character, stereo width, envelope
curves and modes, LFO envelopes / deform / phase / polarity and the scene LFOs; and blocks osc, fm, filter_extra,
drive. Older mixes never touch them (checked: v2 gives identical edits), and neighbour search ignores them.
types / v4 (2026-11-26) add type switches as transplant blocks: osc_type (B's oscillator type, Classic / Sine /
Modern, with B's settings of it) and filter_type (B's filter type: LP / HP / BP / notch, on or off). v3 and older
mixes never make them (checked: identical edits before and after).
Both directions are generated so inverse edits exist.
"""
from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, replace

from .fxp import SurgePatch
from .knobs import (FILTER_TYPES, FX_KEY, FX_PARAMS, FX_SLOTS, KNOBS, LFO_SOURCES, MOD_TARGETS, OSC_DEFAULT_TAGS,
                    SEND_LEVEL, LFO_ENV, OSC_PARAMS, UNISON_OSC_TYPES, WS_TYPES, PatchState, knob_vector, mod_knob,
                    add_fx_slot, osc_default, osc_knob, switch_osc_type)

AMOUNTS = {"small": 0.10, "medium": 0.25, "large": 0.50}
MOVE_SCALES = {"small": 0.5, "medium": 1.0, "large": 2.0}
FAMILY_WEIGHTS = {"filter": 3, "envelope": 2, "drive": 2, "oscillator": 2, "modulation": 2, "level": 1, "effects": 3}


@dataclass(frozen=True)
class Change:
    param: str
    old: float
    new: float

    @property
    def direction(self) -> str:
        return "up" if self.new > self.old else "down"


@dataclass(frozen=True)
class Edit:
    changes: tuple[Change, ...]
    source: str            # random | pair
    family: str            # family of the first (main) change
    amount: str            # small | medium | large | pair
    partner: str = ""      # for pair / transplant edits: the other preset's name
    move: int = -1         # for move edits: PCA move index (0-based)
    scale: float = 1.0     # >1 when the pipeline enlarged a too-weak edit (see `scaled`)
    module: str = ""       # for transplant edits: which block was copied (filter, amp_env, unison, lfo, fx_<type>)
    recipe: str = ""       # for recipe edits: the recipe step's id (recipes.py)

    def apply(self, patch: SurgePatch) -> SurgePatch:
        # An effect added to an empty insert slot first (knobs.add_fx_slot: its default settings), then oscillator
        # type switches: they reset that oscillator's settings to the new type's defaults (knobs.switch_osc_type),
        # which the edit's own changes then set. Stable sort: edits without these apply in their own order, as before.
        unit = lambda c: KNOBS[c.param].unit if c.param in KNOBS else ""
        for c in sorted(self.changes, key=lambda c: {"fx_type": 0, "osc_type": 1}.get(unit(c), 2)):
            k = KNOBS.get(c.param)
            if unit(c) == "fx_type":
                patch = add_fx_slot(patch, int(k.xml_params[0][2:-5]), int(round(c.new)))
            elif unit(c) == "osc_type":
                patch = switch_osc_type(patch, int(c.param[5]), int(round(c.new)))
            elif k is not None and k.route:  # modulation depth
                patch = patch.set_route(k.route[1], k.route[0], c.new)
            elif unit(c) == "macro":
                patch = patch.set_macro(int(c.param[5:]), c.new)
            else:  # effect knobs may set several XML params (e.g. delay time left + right)
                for x in (k.xml_params if k else (c.param,)):
                    patch = patch.set(x, c.new)
        return patch

    def scaled(self, factor: float, ranges: dict[str, tuple[float, float]] | None = None) -> "Edit":
        """Same knobs and directions, each step x `factor`, kept inside real presets' 5-95% range
        (or the current/target value if already outside it), so enlarging never gives extreme settings.
        Transplants are never enlarged: their values are another preset's real settings, and going past them
        is no longer a designed sound (the pipeline then drops a too-weak transplant)."""
        if self.source == "transplant":
            return self
        changes = []
        for j, c in enumerate(self.changes):
            if self.source == "lfo" and j > 0:  # new LFO routing: grow only its depth, keep the rate and shape
                changes.append(c)
                continue
            k = KNOBS[c.param]
            lo, hi = (ranges or {}).get(c.param, (k.lo, k.hi))
            lo, hi = min(lo, c.old, c.new), max(hi, c.old, c.new)
            new = min(max(c.old + factor * (c.new - c.old), lo), hi)
            changes.append(Change(c.param, c.old, float(round(new)) if k.is_int else new))
        return replace(self, changes=tuple(changes), scale=self.scale * factor)

    def as_tuples(self) -> list[tuple[str, float, float]]:
        return [(c.param, c.old, c.new) for c in self.changes]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["changes"] = [asdict(c) | {"direction": c.direction} for c in self.changes]
        return d


def editable_knobs(st: PatchState, extra: bool = False) -> list[str]:
    """Active knobs edits may change; the v3 knobs (Knob.extra) only when `extra`."""
    return [p for p, k in KNOBS.items() if k.editable and (extra or not k.extra) and st.active.get(p)]


def random_edit(st: PatchState, rng: random.Random, amount: str | None = None,
                direction: str | None = None, extra: bool = False, only: list[str] | None = None) -> Edit | None:
    """One knob, moved by a fraction of its range. Returns None if nothing is editable.
    `only`: pick among these knobs (the active ones, equally likely) instead of the editable ones."""
    params = [p for p in only if st.active.get(p)] if only is not None else editable_knobs(st, extra)
    if not params:
        return None
    weights = ([1.0] * len(params) if only is not None
               else [FAMILY_WEIGHTS[KNOBS[p].family] * KNOBS[p].weight for p in params])
    for _ in range(20):
        p = rng.choices(params, weights)[0]
        k = KNOBS[p]
        amt = amount or rng.choice(list(AMOUNTS))
        sign = {"up": 1, "down": -1}.get(direction or "", rng.choice((1, -1)))
        old = st.v(p)
        step = AMOUNTS[amt] * (k.hi - k.lo)
        new = old + sign * step
        if not (k.lo <= new <= k.hi):          # would leave the range: go the other way
            new = old - sign * step
        new = min(max(new, k.lo), k.hi)
        if k.is_int:
            new = float(round(new))
        if abs(new - old) >= 0.5 * step and (not k.is_int or new != old):
            return Edit((Change(p, old, new),), "random", k.family, amt)
    return None


def ranked_partners(st: PatchState, pool: list[PatchState]) -> list[PatchState]:
    """Presets in `pool` from nearest to farthest (RMS distance over knobs active in both, normalized 0..1).
    Over the original knobs only, so every edit mix finds the same neighbours."""
    params = [p for p, k in KNOBS.items() if k.editable and not k.extra]
    a_vals, a_act = knob_vector(st, params)
    scored = []
    for other in pool:
        if other.name == st.name:
            continue
        b_vals, b_act = knob_vector(other, params)
        both = [i for i in range(len(params)) if a_act[i] and b_act[i]]
        if len(both) < 5:
            continue
        d = math.sqrt(sum((a_vals[i] - b_vals[i]) ** 2 for i in both) / len(both))
        if d > 0:
            scored.append((d, other.name, other))
    return [t[2] for t in sorted(scored, key=lambda t: t[:2])]


def pair_edit(st: PatchState, pool: list[PatchState], rng: random.Random, max_knobs: int = 3,
              k_nearest: int = 3, extra: bool = False) -> Edit | None:
    """Copy the knobs where a near preset in `pool` differs most. Both patches must have them active."""
    params = [p for p, k in KNOBS.items() if k.editable and (extra or not k.extra)]
    a_vals, a_act = knob_vector(st, params)
    ranked = ranked_partners(st, pool)
    if not ranked:
        return None
    # A random one of the k nearest, so repeated calls give different partners (less near-duplicates).
    best = rng.choice(ranked[:k_nearest])
    b_vals, b_act = knob_vector(best, params)
    diffs = sorted(((abs(a_vals[i] - b_vals[i]), params[i]) for i in range(len(params))
                    if a_act[i] and b_act[i] and abs(a_vals[i] - b_vals[i]) > 0.05), reverse=True)
    if not diffs:
        return None
    n = rng.randint(1, min(max_knobs, len(diffs)))
    changes = tuple(Change(p, st.v(p), best.v(p)) for _, p in diffs[:n])
    return Edit(changes, "pair", KNOBS[changes[0].param].family, "pair", partner=best.name)


def move_edit(st: PatchState, moves: list[dict], ranges: dict[str, tuple[float, float]], rng: random.Random,
              amount: str | None = None, max_knobs: int = 4, min_knobs: int = 2) -> Edit | None:
    """Move 2-4 active knobs together along one PCA move, staying inside real-preset ranges (5-95%)."""
    if not moves:
        return None
    for _ in range(20):
        m = rng.choices(moves, [mv["explained"] for mv in moves])[0]
        amt = amount or rng.choice(list(MOVE_SCALES))
        sign = rng.choice((1, -1))
        load = m["loadings"]
        top = max(abs(v) for v in load.values())
        knobs = [p for p, v in sorted(load.items(), key=lambda kv: -abs(kv[1]))
                 if abs(v) >= 0.25 * top and st.active.get(p) and KNOBS[p].editable and not KNOBS[p].extra][:max_knobs]
        changes = []
        for p in knobs:
            k = KNOBS[p]
            # typical normalized change of this knob along the move, scaled by amount and direction
            dn = sign * MOVE_SCALES[amt] * m["proj_std"] * load[p] * m["knob_std"][p]
            old = st.v(p)
            lo, hi = ranges.get(p, (k.lo, k.hi))
            new = old + dn * (k.hi - k.lo)
            new = min(max(new, min(lo, old)), max(hi, old))  # inside real presets' range (never push outliers further)
            if k.is_int:
                new = float(round(new))
            if abs(k.norm(new) - k.norm(old)) >= 0.02:
                changes.append(Change(p, old, new))
        if len(changes) >= min_knobs:
            return Edit(tuple(changes), "move", KNOBS[changes[0].param].family, amt, move=m["index"])
    return None


LFO_GOALS = {  # target: (depth sampler, rate range in Hz, shapes)  shapes: 0 sine 1 tri 2 square 3 saw 5 S&H
    "a_filter1_cutoff": (lambda r: r.choice((-1, 1)) * r.uniform(12, 36), (0.25, 6.0), (0, 1, 2, 3, 5)),
    "a_vca_level": (lambda r: -r.uniform(4, 12), (2.0, 8.0), (0, 1, 2)),
    "a_pitch": (lambda r: r.uniform(0.1, 0.5), (4.0, 7.0), (0, 1)),
}


def clean_free_lfos(st: PatchState) -> list[int]:
    """Unused voice LFOs at plain settings (an oscillating shape, bipolar, no deform, no delay or attack, full
    sustain): routing one of them gives a steady movement. Some presets leave unused LFOs as an MSEG, an
    envelope or with a 1 s delay / zero sustain; their LFO settings aren't knobs, so those are not used."""
    def clean(i: int) -> bool:
        v = lambda k: st.v(f"a_lfo{i}_{k}")
        return (0 <= v("shape") <= 5 and v("unipolar") == 0 and v("deform") == 0 and v("delay") <= -7.9
                and v("attack") <= -7.9 and v("sustain") >= 0.99)
    return [i for i in range(6) if not st.lfo_routes(i) and clean(i)]


def lfo_edit(st: PatchState, rng: random.Random) -> Edit | None:
    """Route an unused voice LFO to filter cutoff (wobble), amp level (tremolo) or pitch (vibrato)."""
    free = clean_free_lfos(st)
    if not free:
        return None
    i = free[0]
    goals = [t for t in LFO_GOALS if t != "a_filter1_cutoff" or st.filter_on(1)]
    tgt = rng.choice(goals)
    depth_fn, (r_lo, r_hi), shapes = LFO_GOALS[tgt]
    rate = math.log2(math.exp(rng.uniform(math.log(r_lo), math.log(r_hi))))
    changes = [Change(f"a_lfo{i}_rate", st.v(f"a_lfo{i}_rate"), round(rate, 3))]
    shape = float(rng.choice(shapes))
    if st.v(f"a_lfo{i}_shape") != shape:
        changes.append(Change(f"a_lfo{i}_shape", st.v(f"a_lfo{i}_shape"), shape))
    if st.v(f"a_lfo{i}_magnitude") != 1.0:
        changes.append(Change(f"a_lfo{i}_magnitude", st.v(f"a_lfo{i}_magnitude"), 1.0))
    changes.append(Change(mod_knob(17 + i, tgt), 0.0, round(depth_fn(rng), 3)))
    # the routing depth is the main change: list it first
    return Edit(tuple(changes[-1:] + changes[:-1]), "lfo", "modulation", "add")


# ---------------------------------------------------------------- coverage (2026-12-06, --mix cover)
# Knobs active in >= 10% of 400 sampled presets that no train example of learning test 5 changes (Tomer's panel tests
# found the gaps): every voice LFO's envelope / deform / phase (LFO 2, 3, 4 and 6 had none; the numbers are
# arbitrary, so all six), filter keytrack, osc 2 / 3 octave, noise color, osc 3's Classic width / sync and the global
# EQ's first band. Left out: amp level (plain volume) and osc 1 pitch (a transposition: layer edits change pitch).
COVER_KNOBS = ([f"a_lfo{i}_{p}" for i in range(6) for p in LFO_ENV + ("deform", "phase")]
               + ["a_filter1_keytrack", "a_filter2_keytrack", "a_osc2_octave", "a_osc3_octave", "a_noisecol",
                  "a_osc3_classic_width2", "a_osc3_classic_sync", "fx_g2_eq_gain1"])


def cover_edit(st: PatchState, rng: random.Random) -> Edit | None:
    e = random_edit(st, rng, only=COVER_KNOBS)
    return replace(e, source="cover") if e else None


def unroute_edit(st: PatchState, rng: random.Random) -> Edit | None:
    """Remove modulation ("make the LFOs disappear"): the amount of every routed LFO to 0, or of one of them.
    The other way (adding an LFO) is lfo_edit."""
    used = [i for i in range(12) if st.lfo_routes(i) and st.v(f"a_lfo{i}_magnitude") > 0.05]
    if not used:
        return None
    pick = used if len(used) == 1 or rng.random() < 0.5 else [rng.choice(used)]
    changes = tuple(Change(f"a_lfo{i}_magnitude", st.v(f"a_lfo{i}_magnitude"), 0.0) for i in pick)
    return Edit(changes, "unroute", "modulation", "remove")


def volume_edit(st: PatchState, rng: random.Random) -> Edit:
    """Louder or quieter (2026-12-07: "make it louder" had no plain volume edit to learn from; level-only edits
    are dropped elsewhere). At most +6 dB on the amp, so louder never means clipping."""
    old = st.v("a_vca_level")
    step = rng.choice((3.0, 6.0, 9.0))
    new = old + step * rng.choice((1, -1))
    if new > 6.0:
        new = old - step
    return Edit((Change("a_vca_level", old, new),), "volume", "level", {3.0: "small", 6.0: "medium"}.get(step, "large"))


MACRO_KNOBS = [f"macro{i}" for i in range(1, 9)]


def macro_edit(st: PatchState, rng: random.Random) -> Edit | None:
    """One routed macro moved by small / medium / large (10 / 25 / 50% of its range: 0..1, or -1..1 if bipolar),
    up or down (2026-12-07, Tomer: "Yes, macros next"). A macro moves what the patch designer routed to it, by the
    depths they chose: often several knobs together, and its name (shown with knobs.MACROS) often says what it does."""
    active = [p for p in MACRO_KNOBS if st.active.get(p)]
    if not active:
        return None
    for _ in range(20):
        p = rng.choice(active)
        bipolar = st.macros.get(int(p[5:]), ("", False))[1]
        lo, hi = (-1.0, 1.0) if bipolar else (0.0, 1.0)
        amt = rng.choice(list(AMOUNTS))
        step, sign, old = AMOUNTS[amt] * (hi - lo), rng.choice((1, -1)), st.v(p)
        new = old + sign * step
        if not lo <= new <= hi:  # would leave the range: go the other way
            new = old - sign * step
        new = min(max(new, lo), hi)
        if abs(new - old) >= 0.5 * step:
            return Edit((Change(p, old, new),), "macro", "macro", amt)
    return None


# ---------------------------------------------------------------- module transplant
MIN_STEP = 0.02  # normalized (0..1 of the knob's range) change below which a copied knob counts as unchanged
MODULE_WEIGHTS = {"filter": 3, "amp_env": 2, "unison": 2, "lfo": 3, "fx": 3, "drive": 3,
                  "osc": 3, "fm": 2, "filter_extra": 2,
                  # osc_type x2: fewer patches offer it than filter_type (2 filters, often off), and at 3 / 3 it
                  # came out at 23% of type edits (200 train patches, 2026-11-26)
                  "osc_type": 6, "filter_type": 3}
MODULE_FAMILY = {"filter": "filter", "amp_env": "envelope", "unison": "oscillator", "lfo": "modulation",
                 "fx": "effects", "drive": "drive", "osc": "oscillator", "fm": "oscillator", "filter_extra": "filter",
                 "osc_type": "oscillator", "filter_type": "filter"}
# Blocks offered unless asked for: the drive block came later (2026-11-23) and is left out by default so runs
# made before it (v2) keep producing the same kinds of edits when resumed.
DEFAULT_KINDS = ("filter", "amp_env", "unison", "lfo", "fx")
ALL_KINDS = DEFAULT_KINDS + ("drive", "osc", "fm", "filter_extra")  # v3
# 2026-11-26: oscillator / filter type switches, only in the "types" and v4 mixes (v3 and older never make them).
TYPE_KINDS = ("osc_type", "filter_type")
OPT_IN_KINDS = ("drive",) + TYPE_KINDS  # transplant blocks offered only when asked for by name (`module`)
SINGLE_OK = {"drive", "osc", "fm", "filter_extra", "osc_type", "filter_type"}  # one changed knob is already a designer's move
# filter types a switch may go from / to: off, and the low-pass, high-pass, band-pass and notch types (not the
# FX types: comb, sample & hold, allpass, multi), whose cutoff / resonance mean the usual thing
FILTER_SWITCH = {t for t, n in enumerate(FILTER_TYPES) if n.split()[0] in ("Off", "LP", "HP", "BP", "N")}
ENV_EXTRA = ("attack_shape", "decay_shape", "release_shape", "mode")
LFO_EXTRA = LFO_ENV + ("deform", "phase", "unipolar")


def _copy(st: PatchState, other: PatchState, pairs) -> list[Change]:
    """Changes that set A's knob to B's value, for (A knob, B knob) pairs (or plain names) that really differ."""
    out = []
    for p in pairs:
        pa, pb = (p, p) if isinstance(p, str) else p
        k = KNOBS[pa]
        if k.extra and not all(x in st.values for x in k.xml_params):  # an older preset without that setting
            continue
        old, new = st.v(pa), other.v(pb)
        if k.is_int:
            new = float(round(new))
        if abs(k.norm(new) - k.norm(old)) >= MIN_STEP:
            out.append(Change(pa, old, new))
    return out


def _same_filter(ta: int, tb: int) -> bool:
    """Cutoff/resonance values mean the same thing: same filter class (LP, HP, BP, N); FX/multi filters: same type."""
    cls = lambda t: FILTER_TYPES[t].split()[0] if 0 <= t < len(FILTER_TYPES) else "?"
    return ta == tb or (cls(ta) == cls(tb) and cls(ta) in ("LP", "HP", "BP", "N"))


def _filter_block(st: PatchState, other: PatchState, extra: bool = False) -> list[Change]:
    """Cutoff, resonance and env amount of each filter both patches use (same filter class), plus the filter
    envelope's shape when B uses it and A will after the edit."""
    ch: list[Change] = []
    env_after = any(m.source == 16 for m in st.mods)
    for f in (1, 2):
        if not (st.filter_on(f) and other.filter_on(f)):
            continue
        if not _same_filter(int(st.v(f"a_filter{f}_type")), int(other.v(f"a_filter{f}_type"))):
            continue
        ch += _copy(st, other, [f"a_filter{f}_{p}" for p in ("cutoff", "resonance", "envmod")])
        env_after |= other.v(f"a_filter{f}_envmod") != 0
    if ch and env_after and other.active["a_env2_attack"]:
        ch += _copy(st, other, [f"a_env2_{p}" for p in ("attack", "decay", "sustain", "release")
                                + (ENV_EXTRA if extra else ())])
    return ch


def _amp_env_block(st: PatchState, other: PatchState, extra: bool = False) -> list[Change]:
    return _copy(st, other, [f"a_env1_{p}" for p in ("attack", "decay", "sustain", "release")
                             + (ENV_EXTRA if extra else ())])


def _osc_block(st: PatchState, other: PatchState) -> list[Change]:
    """The shape settings (shape, width, sub, morph, FM amounts, ...) of each oscillator both patches play with
    the same type: B's sound source on A."""
    ch: list[Change] = []
    for i in (1, 2, 3):
        t = st.osc_type(i)
        if st.osc_on(i) and other.osc_on(i) and other.osc_type(i) == t:
            ch += _copy(st, other, [osc_knob(i, t, key) for key, *_ in OSC_PARAMS.get(t, [])])
    return ch


def _fm_block(st: PatchState, other: PatchState) -> list[Change]:
    """B's oscillator FM (routing + depth) and ring modulation levels."""
    if not st.osc_on(1):
        return []
    ch = _copy(st, other, ["a_fm_switch"])
    if int(other.v("a_fm_switch")) != 0:
        ch += _copy(st, other, ["a_fm_depth"])
    return ch + _copy(st, other, ["a_level_ring_12", "a_level_ring_23"])


def _filter_extra_block(st: PatchState, other: PatchState) -> list[Change]:
    """The rest of B's filter section: low cut (when both use it), feedback, balance (two filters), pre-filter gain."""
    names = ["a_level_pfg"]
    if st.active["a_lowcut"] and other.active["a_lowcut"]:
        names.append("a_lowcut")
    if st.active["a_feedback"]:
        names.append("a_feedback")
    if st.active["a_f_balance"] and other.active["a_f_balance"]:
        names.append("a_f_balance")
    return _copy(st, other, names)


def _unison_block(st: PatchState, other: PatchState) -> list[Change]:
    """Unison voices + detune of each oscillator both patches play (unison-capable types), plus drift."""
    ch: list[Change] = []
    for i in (1, 2, 3):
        if not (st.osc_on(i) and other.osc_on(i)):
            continue
        if st.osc_type(i) not in UNISON_OSC_TYPES or other.osc_type(i) not in UNISON_OSC_TYPES:
            continue
        c = _copy(st, other, [f"a_osc{i}_param6"])
        voices = c[0].new if c else st.v(f"a_osc{i}_param6")
        if voices > 1:  # detune does nothing with one voice
            c += _copy(st, other, [f"a_osc{i}_param5"])
        ch += c
    if ch:
        ch += _copy(st, other, ["a_drift"])
    return ch


def _drive_block(st: PatchState, other: PatchState) -> list[Change]:
    """B's waveshaper (Surge's drive stage) on A: turns it on (B drives, A doesn't), off (A drives, B doesn't), or
    gives it B's type and drive amount. One knob is enough here (off, or only the amount differs): the stage is
    the unit a designer sets. Skipped when B's type is not one we can name."""
    ta, tb = int(st.v("a_ws_type")), int(other.v("a_ws_type"))
    if tb >= len(WS_TYPES) or ta == tb == 0:
        return []
    ch = [Change("a_ws_type", float(ta), float(tb))] if ta != tb else []
    if tb != 0:
        ch += _copy(st, other, ["a_ws_drive"])
    return ch


def drive_strength(st: PatchState, ch: list[Change]) -> float:
    """How much a drive block changes the drive stage (0..~1.3): switching it on/off counts the drive of the side
    where it is on; otherwise the drive difference, plus a bit for another type. Many presets run the
    waveshaper at almost no drive, so copying that is often inaudible; this lets the choice favour clear ones."""
    new = {c.param: c.new for c in ch}
    t0, d0 = st.v("a_ws_type"), st.v("a_ws_drive")
    t1, d1 = new.get("a_ws_type", t0), new.get("a_ws_drive", d0)
    if (t0 == 0) != (t1 == 0):
        return 0.1 + ((d1 if t1 else d0) + 24) / 48
    return 0.05 + abs(d1 - d0) / 48 + (0.25 if t1 != t0 else 0.0)


def _target_live(st: PatchState, target: str) -> bool:
    """Would modulating this target change A's sound (its filter / oscillator is on)?"""
    if target.startswith("a_filter"):
        return st.filter_on(int(target[8]))
    if target.startswith(("a_osc", "a_level_o")):
        return st.osc_on(int(target[5] if target.startswith("a_osc") else target[-1]))
    return True


def _lfo_blocks(st: PatchState, other: PatchState, extra: bool = False) -> list[list[Change]]:
    """Each of B's LFOs (voice or scene) as A's LFO: its routings to targets A has, its rate, shape and amount.
    It goes onto the A voice LFO that already drives one of those targets (the movement is replaced), else
    onto a free A voice LFO (the movement is added). LFO shapes beyond Sine..S&H (envelope, step sequencer,
    MSEG, formula) can't be expressed as knobs and are skipped. Not copied: tempo sync, phase, deform, the
    LFO's own envelope (A's LFO keeps its own; a new movement only goes on a clean free LFO)."""
    out = []
    free = clean_free_lfos(st)
    for src in LFO_SOURCES:
        j = src - 17  # XML index: voice LFOs a_lfo0-5, scene LFOs a_lfo6-11
        if not 0 <= other.v(f"a_lfo{j}_shape") <= 5 or other.v(f"a_lfo{j}_magnitude") == 0:
            continue
        routes = [m for m in other.mods if m.source == src and m.target in MOD_TARGETS and _target_live(st, m.target)]
        if not routes:
            continue
        targets = {m.target for m in routes}
        same = [i for i in range(6) if any(m.target in targets for m in st.lfo_routes(i))]
        if same:
            i = same[0]
        elif free:
            i = free[0]
        else:
            continue
        depths = [(mod_knob(17 + i, m.target), mod_knob(src, m.target)) for m in routes]
        ch = _copy(st, other, depths)
        if not ch:  # same depths: no audible change from the routing itself
            continue
        ch += _copy(st, other, [(f"a_lfo{i}_rate", f"a_lfo{j}_rate"), (f"a_lfo{i}_magnitude", f"a_lfo{j}_magnitude")])
        if extra:  # v3: also the LFO's own envelope, deform, phase and polarity (the delay only when both use it)
            ch += _copy(st, other, [(f"a_lfo{i}_{p}", f"a_lfo{j}_{p}") for p in LFO_EXTRA
                                    if p != "delay" or not (st.v(f"a_lfo{i}_delay.off") or other.v(f"a_lfo{j}_delay.off"))])
        if st.v(f"a_lfo{i}_shape") != other.v(f"a_lfo{j}_shape"):
            ch.append(Change(f"a_lfo{i}_shape", st.v(f"a_lfo{i}_shape"), float(other.v(f"a_lfo{j}_shape"))))
        out.append(ch)
    return out


def _osc_type_blocks(st: PatchState, other: PatchState) -> list[list[Change]]:
    """B's oscillator type on A (a switch target: Classic, Sine or Modern), with B's settings of that type where
    they differ from the type's defaults (the switch starts from those, see knobs.switch_osc_type). One block per
    oscillator both patches play with different types. Skipped when A modulates that oscillator's settings (the
    routings would land on another type's settings) or A's oscillator is Audio In."""
    out = []
    for i in (1, 2, 3):
        ta, tb = st.osc_type(i), other.osc_type(i)
        if ta == tb or tb not in OSC_DEFAULT_TAGS or ta == 4 or not (st.osc_on(i) and other.osc_on(i)):
            continue
        if any(m.target.startswith(f"a_osc{i}_param") for m in st.mods):
            continue
        ch = [Change(f"a_osc{i}_type", float(ta), float(tb))]
        for key, idx, *_ in OSC_PARAMS.get(tb, []):
            k = KNOBS[osc_knob(i, tb, key)]
            d, new = osc_default(tb, idx), other.v(k.param)
            if abs(k.norm(new) - k.norm(d)) >= MIN_STEP:
                ch.append(Change(k.param, d, new))
        out.append(ch)
    return out


def _filter_type_blocks(st: PatchState, other: PatchState) -> list[list[Change]]:
    """B's filter type on A, per filter whose type differs (both in FILTER_SWITCH): turns the filter off (B has
    none there), or gives it B's type with B's subtype, cutoff, resonance and env amount (their meaning depends on
    the type), plus B's filter envelope when the filter envelope is used after the edit (as in _filter_block).
    Turning on a filter A doesn't use is included: that is a designer's choice too."""
    out = []
    for f in (1, 2):
        ta, tb = int(st.v(f"a_filter{f}_type")), int(other.v(f"a_filter{f}_type"))
        if ta == tb or ta not in FILTER_SWITCH or tb not in FILTER_SWITCH:
            continue
        ch = [Change(f"a_filter{f}_type", float(ta), float(tb))]
        if tb != 0:
            ch += _copy(st, other, [f"a_filter{f}_subtype"])
            ch += _copy(st, other, [f"a_filter{f}_{p}" for p in ("cutoff", "resonance", "envmod")])
            env_after = any(m.source == 16 for m in st.mods) or other.v(f"a_filter{f}_envmod") != 0
            if env_after and other.active["a_env2_attack"]:
                ch += _copy(st, other, [f"a_env2_{p}" for p in ("attack", "decay", "sustain", "release")])
        out.append(ch)
    return out


def _fx_blocks(st: PatchState, other: PatchState) -> list[tuple[str, list[Change]]]:
    """For each effect A has, B's settings of the same effect type (same slot if B has it there).
    EQ is skipped: its gains without its band frequencies (not knobs) don't carry B's curve."""
    out = []
    for sa, na in FX_SLOTS.items():
        t = int(st.v(f"fx{na}_type"))
        if t not in FX_PARAMS or t == 6:
            continue
        names_a = [f"fx_{sa}_{FX_KEY[t]}_{p[0]}" for p in FX_PARAMS[t]]
        if not st.active.get(names_a[0]):
            continue
        for sb in [sa] + [s for s in FX_SLOTS if s != sa]:
            names_b = [f"fx_{sb}_{FX_KEY[t]}_{p[0]}" for p in FX_PARAMS[t]]
            if int(other.v(f"fx{FX_SLOTS[sb]}_type")) != t or not other.active.get(names_b[0]):
                continue
            ch = _copy(st, other, list(zip(names_a, names_b)))
            if sa in SEND_LEVEL and sb in SEND_LEVEL:  # how much of the sound goes to it
                ch += _copy(st, other, [(SEND_LEVEL[sa], SEND_LEVEL[sb])])
            out.append((f"fx_{FX_KEY[t]}", ch))
            break
    return out


def module_blocks(st: PatchState, other: PatchState, kinds: tuple[str, ...] = DEFAULT_KINDS,
                  extra: bool = False) -> list[tuple[str, list[Change]]]:
    """Every block of B that could be copied onto A as a multi-knob edit (at least 2 knobs change; SINGLE_OK
    blocks: at least 1). `extra` (v3): the envelope / LFO blocks also carry the v3 knobs (curves, LFO envelope)."""
    blocks = [("filter", _filter_block(st, other, extra)), ("amp_env", _amp_env_block(st, other, extra)),
              ("unison", _unison_block(st, other))]
    blocks += [("lfo", c) for c in _lfo_blocks(st, other, extra)]
    blocks += _fx_blocks(st, other)
    for k, fn in (("drive", _drive_block), ("osc", _osc_block), ("fm", _fm_block), ("filter_extra", _filter_extra_block)):
        if k in kinds:
            blocks.append((k, fn(st, other)))
    for k, fn in (("osc_type", _osc_type_blocks), ("filter_type", _filter_type_blocks)):
        if k in kinds:
            blocks += [(k, c) for c in fn(st, other)]
    kind = lambda m: "fx" if m.startswith("fx_") else m
    return [(m, c) for m, c in blocks if kind(m) in kinds and len(c) >= (1 if m in SINGLE_OK else 2)]


def block_size(changes: list[Change]) -> float:
    """How far a block moves: Euclidean length of its knob changes in normalized (0..1 of range) units."""
    return math.sqrt(sum((KNOBS[c.param].norm(c.new) - KNOBS[c.param].norm(c.old)) ** 2 for c in changes))


# Both learned from real neighbouring presets (cochange.block_stats -> data/eda/block_stats.json):
# - how many blocks one transplant copies: as often as real neighbours stand out in 1, 2 or 3+ blocks
#   (a block "stands out" when it differs more than it typically does between neighbours);
# - which blocks go together: those in which this partner stands out most from this patch.
N_BLOCKS = {1: 0.5, 2: 0.35, 3: 0.15}  # fallback only, when the stats file has no counts


def n_blocks_dist(stats: dict) -> dict[int, float]:
    s = stats.get("n_standing_out")
    if not s:
        return N_BLOCKS
    return {1: s.get("1", 0.0), 2: s.get("2", 0.0), 3: sum(v for n, v in s.items() if int(n) >= 3)}


def _compound(st: PatchState, partners: list[PatchState], rng: random.Random, n: int,
              typical: dict[str, float], k_nearest: int, kinds: tuple[str, ...] = DEFAULT_KINDS,
              extra: bool = False) -> Edit | None:
    """n blocks from one near preset: the n where it stands out most from this patch (block size divided by
    the typical size of that block between real neighbours >= 1, i.e. more different than usual), so the
    combination comes from the data (what really distinguishes this neighbour), not from a rule."""
    cands = []
    for other in partners[:4 * k_nearest]:
        scored = sorted(((block_size(ch) / typical[m], m, ch) for m, ch in module_blocks(st, other, kinds, extra)
                         if m in typical),
                        key=lambda t: -t[0])
        chosen, used = [], set()
        for z, m, ch in scored:
            if z < 1.0 or len(chosen) == n:
                break
            if used.isdisjoint(c.param for c in ch):  # two LFO blocks may want the same A LFO: keep the first
                chosen.append((m, ch))
                used |= {c.param for c in ch}
        if len(chosen) == n:
            cands.append((other, chosen))
            if len(cands) >= k_nearest:
                break
    if not cands:
        return None
    other, chosen = rng.choice(cands)
    first = "fx" if chosen[0][0].startswith("fx_") else chosen[0][0]
    return Edit(tuple(c for _, ch in chosen for c in ch), "transplant", MODULE_FAMILY[first], "transplant",
                partner=other.name, module="+".join(m for m, _ in chosen))


def transplant_edit(st: PatchState, pool: list[PatchState], rng: random.Random, k_nearest: int = 5,
                    module: str | tuple[str, ...] | None = None, stats: dict | None = None,
                    kinds: tuple[str, ...] | None = None, extra: bool = False) -> Edit | None:
    """Copy one block (filter section, amp envelope, unison, an LFO with its routings, an effect) from one of
    the nearest presets that has a different version of it. The block kind is drawn by MODULE_WEIGHTS among
    the kinds available for this patch; the partner is a random one of the k nearest offering that kind.
    With `stats` (block_stats.json), the number of blocks is drawn as often as real neighbours stand out in
    1/2/3+ blocks, and 2-3 blocks are copied together from one partner (see _compound); if no near partner
    stands out in that many, fewer are copied. `module`: only these kinds or exact blocks (e.g. ("drive",
    "fx_distortion")); asking for "drive" is what makes the drive block available."""
    wanted = (module,) if isinstance(module, str) else module
    kinds = kinds or DEFAULT_KINDS + tuple(k for k in OPT_IN_KINDS if wanted and k in wanted)
    if stats and module is None:
        dist = n_blocks_dist(stats)
        n = rng.choices(list(dist), list(dist.values()))[0]
        partners = ranked_partners(st, pool)
        for m in range(n, 1, -1):
            e = _compound(st, partners, rng, m, stats["typical"], k_nearest, kinds, extra)
            if e:
                return e
    by_kind: dict[str, list[tuple[PatchState, str, list[Change]]]] = {}
    for other in ranked_partners(st, pool)[:4 * k_nearest]:  # nearest first, a bit beyond the k nearest
        for m, ch in module_blocks(st, other, kinds, extra):
            kind = "fx" if m.startswith("fx_") else m
            if (wanted is None or kind in wanted or m in wanted) and len(by_kind.setdefault(kind, [])) < k_nearest:
                by_kind[kind].append((other, m, ch))
    by_kind = {k: v for k, v in by_kind.items() if v}
    if not by_kind:
        return None
    kinds = sorted(by_kind)
    kind = rng.choices(kinds, [MODULE_WEIGHTS[k] for k in kinds])[0]
    cands = by_kind[kind]
    if kind == "drive":  # favour partners whose drive stage differs clearly (see drive_strength)
        other, m, ch = rng.choices(cands, [drive_strength(st, c) ** 2 for _, _, c in cands])[0]
    else:
        other, m, ch = rng.choice(cands)
    return Edit(tuple(ch), "transplant", MODULE_FAMILY[kind], "transplant", partner=other.name, module=m)


# Edit mixes: share of each source; the rest are random single-knob edits. A run keeps its mix when resumed.
MIXES: dict[str, dict[str, float]] = {
    "v1": {"pair": 0.35, "move": 0.2, "lfo": 0.1},          # mostly single knobs + PCA moves (pilot..train_v1)
    "v2": {"transplant": 0.65, "pair": 0.1, "lfo": 0.05},   # mostly multi-knob blocks from similar presets
    "transplant": {"transplant": 1.0},                       # transplants only (previews)
    "drive": {"drive": 0.85},  # fills the drive gap of v2: waveshaper / Distortion-effect transplants (+15% random)
    "v3": {"transplant": 0.65, "pair": 0.1, "lfo": 0.05},   # v2 + the v3 knobs and blocks (MIX_OPTIONS)
    # 2026-11-26: oscillator type (to Classic / Sine / Modern) and filter type switches, as transplants (+15% random)
    "types": {"types": 0.85},
    "v4": {"transplant": 0.65, "pair": 0.1, "lfo": 0.05},   # v3 + the type switches among the transplant blocks
    # 2026-12-06: knobs no train example had changed, and removing modulation (Tomer's panel tests)
    "cover": {"cover": 0.5, "unroute": 0.2, "volume": 0.1},
    # 2026-12-07: moving a routed macro (the pipeline skips patches without one)
    "macro": {"macro": 1.0},
}
# Per-mix options: `extra` lets random / pair / transplant edits use the v3 knobs; `kinds` = transplant blocks.
MIX_OPTIONS: dict[str, dict] = {"v3": {"extra": True, "kinds": ALL_KINDS}, "cover": {"extra": True},
                                "v4": {"extra": True, "kinds": ALL_KINDS + TYPE_KINDS}}


def make_edits(st: PatchState, pool: list[PatchState], rng: random.Random, n: int,
               moves: list[dict] | None = None, ranges: dict | None = None, mix: str = "v1",
               block_stats: dict | None = None) -> list[Edit]:
    """`n` distinct edits for one patch, drawn by the shares in MIXES[mix]; the rest (and any source that can't
    produce an edit for this patch) are random single-knob edits. `block_stats` enables multi-block transplants."""
    opts = MIX_OPTIONS.get(mix, {})
    extra, kinds = opts.get("extra", False), opts.get("kinds")
    makers = {"pair": (lambda: bool(pool), lambda: pair_edit(st, pool, rng, extra=extra)),
              "move": (lambda: bool(moves), lambda: move_edit(st, moves, ranges or {}, rng)),
              "lfo": (lambda: True, lambda: lfo_edit(st, rng)),
              "transplant": (lambda: bool(pool), lambda: transplant_edit(st, pool, rng, stats=block_stats,
                                                                         kinds=kinds, extra=extra)),
              "drive": (lambda: bool(pool), lambda: transplant_edit(st, pool, rng, module=("drive", "fx_distortion"))),
              "types": (lambda: bool(pool), lambda: transplant_edit(st, pool, rng, module=TYPE_KINDS)),
              "cover": (lambda: True, lambda: cover_edit(st, rng)),
              "unroute": (lambda: True, lambda: unroute_edit(st, rng)),
              "volume": (lambda: True, lambda: volume_edit(st, rng)),
              "macro": (lambda: True, lambda: macro_edit(st, rng))}
    edits: list[Edit] = []
    seen: set[tuple] = set()
    for _ in range(n * 10):
        if len(edits) >= n:
            break
        u = rng.random()
        e = None
        acc = 0.0
        for src, share in MIXES[mix].items():  # same draw order as the original if/elif chain
            acc += share
            available, make = makers[src]
            if u < acc and available():
                e = make()
                break
        e = e or random_edit(st, rng, extra=extra)
        if e is None:
            break
        key = tuple((c.param, round(c.new, 4)) for c in e.changes)
        if key not in seen:
            seen.add(key)
            edits.append(e)
    return edits
