"""Break a free sound description into measurable changes, then check them against an edit's measurements.

    PYTHONPATH=src .venv/bin/python -m synthteach.decompose "80s vibe" "fatter" "glassy"   # breakdowns
    PYTHONPATH=src .venv/bin/python -m synthteach.decompose --rank "80s vibe" --run data/runs/pilot
    PYTHONPATH=src .venv/bin/python -m synthteach.decompose --check-requests --run data/runs/pilot

1. LLM: phrase -> list of (measurable change id, main|likely) from a fixed list + what it can't express
   ("uncovered"). The LLM only translates words; it never sees the audio or the edit.
2. Code: each part vs the measured feature change of an edit:
      yes       moved audibly in the asked direction
      opposite  moved audibly the other way
      no        no audible change
   verdict, rule "main_ask" (data filtering since 2026-11-30, DATA_RULE): the main ask happened and nothing
   asked moved the other way.
            match   = among the measurable main parts, at least one yes and none opposite; when no main part is
                      measurable, the "likely" parts take their place. A main part that did not move ("no") no
                      longer blocks: the checker LLM often adds musts the request did not clearly ask for.
            partly  = at least one part yes, no main part opposite (but not a match)
            no      = otherwise
   (before: match = every main part yes. Tomer judged 19 of 30 such dropped requests fair by ear,
    data/listening/dropped_check_results_2026-11-30.json; he prefers keeping unusual wording over strictness.)
   Unmeasurable (main_ask only): a band level masked in both sounds (features.BAND_FLOOR -> delta exactly 0) or
   a saturated published rating (ac_*) reading exactly 0 says nothing, so it does not count.
   Rule "all_main" (default) = the old rule, kept for scoring model predictions (learn_test, evaluate), so
   learning-test results stay comparable with the tests before 2026-11-30.
   Reverb parts (more_reverb / less_reverb) are checked against wet.py (reverb switched off vs on), measured on
   demand by the caller (delta["wet"]); before 2026-11-30 against ac_reverb, which is stuck at 1 for most patches.
The measurable list grows with the features (docs/sound_descriptors.md).
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path

from .features import FEATURES, noise_thresholds

# id -> (feature, direction, plain meaning for the LLM). Ids are self-explanatory words: "attack+" was
# read by the LLM as "more attack" (= sharper), the opposite of what the feature means.
CHANGES = {
    "louder": ("loudness", +1, "louder overall"),
    "quieter": ("loudness", -1, "quieter overall"),
    "brighter": ("brightness", +1, "more high-frequency energy"),
    "darker": ("brightness", -1, "less high-frequency energy"),
    "more_sub": ("sub", +1, "more energy below 60 Hz"),
    "less_sub": ("sub", -1, "less energy below 60 Hz"),
    "more_bass": ("bass", +1, "more energy at 60-250 Hz"),
    "less_bass": ("bass", -1, "less energy at 60-250 Hz"),
    "more_lowmid": ("lowmid", +1, "more energy at 250-500 Hz"),
    "less_lowmid": ("lowmid", -1, "less energy at 250-500 Hz"),
    "more_mids": ("mid", +1, "more energy at 500 Hz-2 kHz"),
    "fewer_mids": ("mid", -1, "less energy at 500 Hz-2 kHz"),
    "more_uppermids": ("uppermid", +1, "more energy at 2-4 kHz"),
    "fewer_uppermids": ("uppermid", -1, "less energy at 2-4 kHz"),
    "more_presence": ("presence", +1, "more energy at 4-8 kHz"),
    "less_presence": ("presence", -1, "less energy at 4-8 kHz"),
    "more_air": ("air", +1, "more energy above 8 kHz"),
    "less_air": ("air", -1, "less energy above 8 kHz"),
    "more_resonant": ("resonance", +1, "a stronger resonant peak somewhere in the spectrum"),
    "less_resonant": ("resonance", -1, "a weaker resonant peak"),
    "stronger_fundamental": ("fundamental", +1, "more energy in the fundamental (the note's own pitch)"),
    "weaker_fundamental": ("fundamental", -1, "less energy in the fundamental"),
    "more_square_like": ("oddeven", +1, "odd harmonics stronger than even ones (square-wave-like)"),
    "more_saw_like": ("oddeven", -1, "even harmonics stronger relative to odd ones (saw-wave-like)"),
    "more_harmonics": ("richness", +1, "more audible harmonics"),
    "fewer_harmonics": ("richness", -1, "fewer audible harmonics"),
    "more_detuned_copies": ("spread", +1, "each harmonic smeared by detuned copies of the sound (unison, chorus)"),
    "tighter_pitch": ("spread", -1, "harmonics tighter, a single focused pitch"),
    "more_tremolo": ("tremolo", +1, "the VOLUME pulses periodically (tremolo, throbbing, pumping level; not pitch)"),
    "less_tremolo": ("tremolo", -1, "less periodic volume pulsing"),
    "more_beating": ("beating", +1, "more beating / shimmer inside the harmonics (detuned layers)"),
    "less_beating": ("beating", -1, "less beating inside the harmonics"),
    "longer_decay": ("decay", +1, "notes fall from their initial peak more slowly"),
    "shorter_decay": ("decay", -1, "notes fall from their initial peak faster"),
    "stronger_pluck_sweep": ("onset_bright", +1, "a brighter burst at the start of each note than the held part"),
    "weaker_pluck_sweep": ("onset_bright", -1, "less of a bright burst at the start of each note"),
    # words with a published perceptual model (Audio Commons timbral models / MOSQITO psychoacoustics)
    "warmer": ("ac_warmth", +1, "warmer (as rated by a published 'warmth' model)"),
    "less_warm": ("ac_warmth", -1, "less warm / colder (published 'warmth' model)"),
    "harder": ("ac_hardness", +1, "harder, more forceful hit (published 'hardness' model)"),
    "softer_hit": ("ac_hardness", -1, "softer, gentler hit (published 'hardness' model)"),
    "deeper": ("ac_depth", +1, "deeper (published 'depth' model)"),
    "less_deep": ("ac_depth", -1, "less deep, lighter (published 'depth' model)"),
    "boomier": ("ac_boominess", +1, "boomier (published 'boominess' model)"),
    "less_boomy": ("ac_boominess", -1, "less boomy (published 'boominess' model)"),
    "rougher": ("mq_roughness_asper", +1, "rougher, harsher texture (psychoacoustic roughness)"),
    "less_rough": ("mq_roughness_asper", -1, "smoother, less rough (psychoacoustic roughness)"),
    "sharper": ("mq_sharpness_acum", +1, "sharper, more cutting (psychoacoustic sharpness)"),
    "less_sharp": ("mq_sharpness_acum", -1, "less sharp, softer top (psychoacoustic sharpness)"),
    # feature "wet" since 2026-11-30 (wet.py); the meaning text is unchanged so cached LLM breakdowns stay valid
    "more_reverb": ("wet", +1, "more reverberant, more room (published 'reverb' model)"),
    "less_reverb": ("wet", -1, "less reverberant, drier (published 'reverb' model)"),
    "more_echo": ("echo", +1, "distinct repeats (echoes) after each note"),
    "less_echo": ("echo", -1, "fewer or weaker echoes after each note"),
    "more_vibrato": ("vibrato", +1, "the PITCH wobbles (vibrato; unstable, warbly, seasick or wavering pitch)"),
    "less_vibrato": ("vibrato", -1, "the pitch is steadier, less pitch wobble"),
    "longer_pluck_sweep": ("sweep_time", +1, "the bright burst at the start of each note lasts longer (slower sweep)"),
    "shorter_pluck_sweep": ("sweep_time", -1, "the bright burst at the start of each note is shorter (snappier sweep)"),
    "more_diffuse": ("correlation", -1, "left and right channels less alike (diffuse, spacious)"),
    "more_mono": ("correlation", +1, "left and right channels more alike (focused, mono)"),
    "slower_attack": ("attack", +1, "each note starts more slowly and softly (fades in)"),
    "sharper_attack": ("attack", -1, "each note starts faster and sharper"),
    "more_sustained": ("sustain", +1, "holds its level while the key is held (less plucky)"),
    "more_plucky": ("sustain", -1, "fades while the key is held (more plucky / percussive)"),
    "longer_tail": ("tail", +1, "rings on longer after the key is released"),
    "shorter_tail": ("tail", -1, "stops sooner after the key is released"),
    "wider": ("width", +1, "wider stereo image"),
    "narrower": ("width", -1, "narrower stereo image, more mono"),
    "more_movement": ("movement", +1, "the TONE COLOUR (brightness) changes more over time while held: filter sweeps, wah, wobble of the timbre (not pitch, not volume)"),
    "steadier": ("movement", -1, "the tone colour (brightness) is steadier, more static over time"),
    "noisier": ("noisiness", +1, "more noise / inharmonic energy between the harmonics (gritty, breathy, very detuned)"),
    "cleaner": ("noisiness", -1, "cleaner, purer tone, less noise between the harmonics"),
}
_ID = {(f, d): k for k, (f, d, _) in CHANGES.items()}
_ID.update({("ac_reverb", +1): "more_reverb", ("ac_reverb", -1): "less_reverb"})  # the old reverb reading
DATA_RULE = "main_ask"  # rule for keeping generated examples (pipeline); scoring uses check()'s default
_ZERO_MEANS_UNMEASURED = ("sub", "bass", "lowmid", "mid", "uppermid", "presence", "air")  # + every ac_* rating

PROMPT = """You translate how musicians describe a change to a synth sound into measurable changes.

Context: a musician is working on a synthesizer patch in a music production session and says the phrase
below about its sound. Read every word the way producers, mixing engineers and sound designers use it to
describe timbre - the studio meaning, not the everyday one (e.g. "fat" says nothing about weight, "dirty"
nothing about hygiene). Think about how a sound designer would change the sound to match the phrase.

Measurable changes (id: meaning):
{changes}

Phrase: "{phrase}"

Which of these measurable changes does the phrase ask for? Use only ids from the list, most important first,
at most 5. Mark each as "main" (the phrase clearly means this) or "likely" (often implied, not certain).
If part of the phrase's meaning cannot be expressed with this list, describe that part under UNCOVERED.
If the phrase asks for nothing measurable, write NONE under CHANGES.

Answer in exactly this format:
CHANGES:
<id> main|likely
UNCOVERED: <short text, or none>"""


@dataclass(frozen=True)
class Part:
    feature: str
    direction: int  # +1 / -1
    weight: str     # main | likely

    @property
    def id(self) -> str:
        return _ID[(self.feature, self.direction)]


@dataclass(frozen=True)
class Breakdown:
    phrase: str
    parts: tuple[Part, ...]
    uncovered: str

    def __str__(self) -> str:
        p = ", ".join(f"{x.id} ({x.weight})" for x in self.parts) or "nothing measurable"
        return p + (f"  | uncovered: {self.uncovered}" if self.uncovered else "")


# 2026-12-01 (NSynth check, docs/feature_audit.md): "distortion" is more upper harmonics (richness), not noise
# between the harmonics, which our noisiness feature measures. The note is added only to phrases that use these
# words, so every other phrase keeps its exact prompt (and its cached LLM answer).
_GRIT = re.compile(r"\b(grit|crunch|distort|saturat|overdriv|fuzz|dirt|grain|hiss|breath|crackl)\w*", re.I)
GRIT_NOTE = """
Texture words: "distorted", "crunchy", "saturated", "overdriven", "fuzzy" mean more_harmonics (added upper
harmonics), not noisier. "hiss", "breathy", "crackle" mean noisier. "gritty", "dirty", "grainy" can mean either:
list both, the one the rest of the phrase points to as main and the other as likely (more_harmonics main if nothing
decides). Opposite requests ("clean up the distortion", "less hiss") work the same way."""


def build_prompt(phrase: str) -> str:
    changes = "\n".join(f"{k}: {m}" for k, (_, _, m) in CHANGES.items())
    if _GRIT.search(phrase):
        changes += "\n" + GRIT_NOTE
    return PROMPT.format(changes=changes, phrase=phrase)


def parse(phrase: str, text: str) -> Breakdown:
    parts, seen = [], set()
    for m in re.finditer(r"^\s*(?:[-*\u2022]|\d+[.)])?\s*`?([a-z_]+)`?\s*[:(\-\u2013]?\s*(main|likely)\b",
                         text, re.M | re.I):
        cid, w = m.group(1).lower(), m.group(2).lower()
        if cid in CHANGES and CHANGES[cid][0] not in seen:   # one direction per feature
            f, d, _ = CHANGES[cid]
            seen.add(f)
            parts.append(Part(f, d, w))
    u = re.search(r"UNCOVERED:\s*(.+)", text)
    unc = u.group(1).strip() if u else ""
    return Breakdown(phrase, tuple(parts), "" if unc.lower().strip(".-> ") in {"", "none", "n/a"} else unc)


def decompose(phrase: str, llm) -> Breakdown:
    # medium reasoning: with "low", e.g. "colder" came out darker (same as "warmer")
    return parse(phrase, llm.complete(build_prompt(phrase), temperature=0.0, reasoning="medium"))


def check(b: Breakdown, delta: dict[str, float], thresholds: dict[str, float],
          rule: str = "all_main") -> tuple[str, list[tuple[Part, str, float]], float]:
    """Verdict, per-part (part, status, ratio to threshold in the asked direction), and a ranking score."""
    rows, score = [], 0.0
    for p in b.parts:
        if p.feature == "wet" and "wet" not in delta and rule == "all_main":
            p = Part("ac_reverb", p.direction, p.weight)  # the old reading, for analyses of older results
        from .features import THRESHOLDS
        from .research_features import R_THRESHOLDS
        if p.feature not in delta:  # e.g. a research rating not computed for this (older) record
            rows.append((p, "unmeasured", 0.0))
            continue
        if rule == "main_ask" and delta[p.feature] == 0.0 and (
                p.feature in _ZERO_MEANS_UNMEASURED or p.feature.startswith("ac_")):
            rows.append((p, "unmeasured", 0.0))  # masked band / saturated rating: can't tell
            continue
        from .wet import THRESHOLD as WET_THR
        thr = (thresholds.get(p.feature) or THRESHOLDS.get(p.feature) or R_THRESHOLDS.get(p.feature)
               or {"wet": WET_THR}[p.feature])
        r = p.direction * delta[p.feature] / thr  # >0 = moved the asked way
        status = "yes" if r >= 1 else "opposite" if r <= -1 else "no"
        rows.append((p, status, r))
        score += (1.0 if p.weight == "main" else 0.5) * max(min(r, 5), -5)
    main = [s for p, s, _ in rows if p.weight == "main" and s != "unmeasured"]
    asked = main or [s for p, s, _ in rows if p.weight == "likely" and s != "unmeasured"]
    if not [r for r in rows if r[1] != "unmeasured"]:
        verdict = "no" if not rows else "partly"
    elif rule == "all_main" and main and all(s == "yes" for s in main):
        verdict = "match"
    elif rule == "main_ask" and "yes" in asked and "opposite" not in asked:
        verdict = "match"
    elif any(s == "yes" for _, s, _ in rows) and "opposite" not in main:
        verdict = "partly"
    else:
        verdict = "no"
    return verdict, rows, score


def _load(run: Path) -> list[dict]:
    return [json.loads(l) for l in (run / "examples.jsonl").open()]


def main(argv=None) -> None:
    from .llm import LLM
    ap = argparse.ArgumentParser()
    ap.add_argument("phrases", nargs="*")
    ap.add_argument("--run", default="data/runs/pilot")
    ap.add_argument("--rank", help="rank the run's kept edits by how well they deliver this phrase")
    ap.add_argument("--check-requests", action="store_true",
                    help="decompose each generated request and check it against its own edit")
    a = ap.parse_args(argv)
    llm = LLM.from_env()
    run = Path(a.run)

    for ph in a.phrases:
        print(f"{ph!r:28} -> {decompose(ph, llm)}")

    if a.rank:
        b = decompose(a.rank, llm)
        print(f"\n{a.rank!r} -> {b}\nBest matching edits in {run}:")
        scored = []
        for r in _load(run):
            if r["kept"]:
                v, rows, s = check(b, r["delta"], noise_thresholds(r["noise"]))
                scored.append((s, v, r, rows))
        for s, v, r, rows in sorted(scored, key=lambda t: -t[0])[:5]:
            print(f"  {s:+5.1f} {v:6} {r['patch'][:14]:14} {r['edit_human'].replace(chr(10), ' | ')[:70]}")
            print("         " + ", ".join(f"{p.id}:{st}" for p, st, _ in rows))

    if a.check_requests:
        print(f"\nRequests in {run}: decomposition check vs the current judge")
        agree = 0
        n = 0
        for r in _load(run):
            if not r.get("request"):
                continue
            b = decompose(r["request"], llm)
            v, rows, _ = check(b, r["delta"], noise_thresholds(r["noise"]))
            n += 1
            j = r.get("judge", "")
            agree += (v == "match") == (j == "yes")
            print(f"\n  [{v:6} | judge {j:6}] {r['request']}")
            print(f"     measured: {r['effect_words']}")
            print(f"     parts:    " + ", ".join(f"{p.id}({p.weight[0]}):{st}" for p, st, _ in rows)
                  + (f"  | uncovered: {b.uncovered}" if b.uncovered else ""))
        print(f"\nmatch-vs-judge-yes agreement: {agree}/{n}")


if __name__ == "__main__":
    main()
