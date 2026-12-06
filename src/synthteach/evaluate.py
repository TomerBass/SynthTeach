"""Shared evaluation for every method (keyword baseline, few-shot LLM, fine-tuned model) -- CLAUDE.md §9.

A method's output for one dataset example (request + patch) is a list of knob changes [(param, new value)]
(`parse_edit_text` reads the dataset's own target format, "a_filter1_cutoff: -30.000 -> -6.000").

Scores per example (every one is False when the output is missing or invalid):
    valid    real knob names, values inside each knob's range, effect knobs only where the patch has that effect
    knob     the gold edit's main knob is among the predicted changes, moved the same way
    family   the predicted main knob is in the same family (filter, envelope, ...) as the gold main knob
    request  PRIMARY. The predicted edit is rendered with Surge, measured, and checked against the request's
             measurable parts -- the same parts and check that admitted the example to the dataset: every main
             part must move the asked way by at least its audibility threshold. Any edit that does what was
             asked passes, not only the gold one.
    effect   the gold edit's strongest audible change (our 32 features) happens in the prediction too:
             same feature, same direction, audible
    amount   ... and of a similar size (0.5x-2x the gold change, in threshold units)
    side     audible feature changes the gold edit did not make (count; lower is better)

Renders are cached in data/baselines/render_cache.jsonl (key: patch + changes), so methods that propose the
same edit, and re-runs, cost nothing.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from . import features as F
from .decompose import CHANGES, Breakdown, Part, check
from .edits import Change, Edit
from .fxp import SurgePatch
from .knobs import FX_DEFAULT_TAGS, FX_KEY, KNOBS, OSC_DEFAULT_TAGS, OSC_KNOB_TYPE, PatchState, guard_artifacts, parse_patch

RUNS = Path("data/runs")
OUT = Path("data/baselines")
METRICS = ["valid", "knob", "family", "request", "effect", "amount"]


def load_examples(runs: list[str]) -> list[dict]:
    """Dataset examples (audible, request written and checked: check == match) of the given runs."""
    out = []
    for run in runs:
        if not (RUNS / run / "examples.jsonl").exists():  # a listed run not generated yet
            continue
        for r in map(json.loads, (RUNS / run / "examples.jsonl").open()):
            if r.get("kept") and r.get("request") and r.get("check") == "match":
                r["_run"] = run
                out.append(r)
    return out


def _span(p: str) -> float:
    k = KNOBS[p]
    return (k.hi - k.lo) or 1.0


def main_change(rec: dict) -> dict:
    """The gold edit's main change = the knob behind what the request asks for. For a new LFO routing, its
    depth. For a recipe edit, the tutorial step itself (stored first; the rest are its other knobs and any added
    foundation). Otherwise the change whose knob is expected to move a main part of the request (e.g. "brighter" ->
    the cutoff, not the sustain that also changed), then the edit's strongest audible effect; ties and
    no-match -> the largest step relative to the knob's range."""
    ch = rec["changes"]
    if rec["source"] in ("lfo", "recipe") or len(ch) == 1:
        return ch[0]
    step = lambda c: abs(c["new"] - c["old"]) / _span(c["param"])
    thr = rec["thresholds"]
    wanted = [CHANGES[p["id"]][0] for p in rec.get("check_parts", []) if p["weight"] == "main" and p["id"] in CHANGES]
    wanted += sorted(F.FEATURES, key=lambda k: -abs(rec["delta"].get(k, 0.0) / thr.get(k, F.THRESHOLDS[k])))[:3]
    for f in wanted:
        hits = [c for c in ch if f in KNOBS[c["param"]].targets]
        if hits:
            return max(hits, key=step)
    return max(ch, key=step)


_LINE = re.compile(r"^\s*(?:[-*]\s*)?`?([a-z][a-z0-9_]*)`?\s*[:=]\s*(?:(-?\d+(?:\.\d+)?)\s*(?:->|→|to)\s*)?"
                   r"(-?\d+(?:\.\d+)?(?:e-?\d+)?)", re.M | re.I)


def parse_edit_text(text: str) -> list[tuple[str, float]]:
    """'param: old -> new' (or 'param = new') lines before 'Explanation:' -> [(param, new)]."""
    return [(m.group(1), float(m.group(3))) for m in _LINE.finditer(text.split("Explanation:")[0])]


def validate(pred: list[tuple[str, float]], st: PatchState) -> tuple[list[Change], str]:
    """Changes ready to apply, or ([], reason) when the output is invalid."""
    if not pred:
        return [], "no prediction"
    out: dict[str, Change] = {}
    # effects added to an empty insert slot (recipe edits): slot -> key of the new effect's settings
    added = {p[3:5]: FX_KEY.get(int(round(new)), "") for p, new in pred
             if p in KNOBS and KNOBS[p].unit == "fx_type" and round(new) in FX_DEFAULT_TAGS}
    for p, new in pred:
        k = KNOBS.get(p)
        if k is None:
            return [], f"unknown knob {p}"
        if not (k.lo - 1e-6 <= new <= k.max_valid + 1e-6):
            return [], f"{p} out of range"
        if k.unit == "fx_type" and (round(new) not in FX_DEFAULT_TAGS or st.v(p) != 0):
            return [], f"{p}: can only add a delay, reverb, chorus, phaser or flanger to an empty slot"
        if p.startswith("fx_") and p not in st.values and not (p[3:5] in added and p.startswith(f"fx_{p[3:5]}_{added[p[3:5]]}_")):
            return [], f"{p}: no such effect in the patch"  # that slot does not hold (and does not get) that type
        if k.unit == "osc_type" and round(new) != st.v(p) and round(new) not in OSC_DEFAULT_TAGS:
            return [], f"{p}: can't switch to that type"
        out[p] = Change(p, st.v(p), float(round(new)) if k.is_int else float(new))
    # a type-specific oscillator setting must belong to the oscillator's type after the edit
    for p in out:
        if p in OSC_KNOB_TYPE:
            i, t = OSC_KNOB_TYPE[p]
            sw = out.get(f"a_osc{i}_type")
            if t != (int(sw.new) if sw else st.osc_type(i)):
                return [], f"{p}: osc {i} is not that type"
    return list(out.values()), ""


def _code_version() -> str:
    """Hash of the measuring code: cached measurements are reused only while it is unchanged."""
    src = Path(__file__).parent
    return hashlib.sha1(b"".join((src / f).read_bytes() for f in
                                 ("features.py", "research_features.py", "render.py"))).hexdigest()[:10]


class Scorer:
    """Renders predicted edits on the example's canonical patch and scores them (see module docstring).
    'Before' and 'after' are both measured here with the current feature code (the dataset's stored
    measurements may come from an older version); the gold edit is re-rendered as the reference."""

    def __init__(self, cache: Path = OUT / "renders.jsonl"):
        self.cache_file = cache
        self.cache: dict[str, dict] = {}
        if cache.exists():
            for line in cache.open():
                x = json.loads(line)
                self.cache[x["key"]] = x["features"]
        self.version = _code_version()
        self._r = None
        self._patch: dict[str, tuple[SurgePatch, PatchState]] = {}
        self.renders = 0

    def patch(self, rec: dict) -> tuple[SurgePatch, PatchState]:
        key = f"{rec['_run']}/{rec['patch_id']}"
        if key not in self._patch:
            canon = SurgePatch.load(RUNS / rec["_run"] / "audio" / f"{rec['patch_id']}_before.fxp")
            self._patch[key] = (canon, parse_patch(canon, rec["category"]))
        return self._patch[key]

    def features(self, rec: dict, changes: list[Change], research: bool) -> dict[str, float]:
        """Measurements of the patch with `changes` applied ([] = the unedited patch)."""
        ident = json.dumps([self.version, rec["_run"], rec["patch_id"],
                            sorted((c.param, round(c.new, 6)) for c in changes), research])
        key = hashlib.sha1(ident.encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        if self._r is None:
            from .render import SurgeRenderer
            self._r = SurgeRenderer()
        canon, _ = self.patch(rec)
        audio = self._r.render(Edit(tuple(changes), "pred", "", "").apply(canon) if changes else canon)
        f = {k: float(v) for k, v in F.features(audio, self._r.config).items()}
        if research:
            from .research_features import research_features
            f.update(research_features(audio, self._r.config.sample_rate))
        self.cache[key] = f
        self.renders += 1
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_file.open("a") as fh:
            fh.write(json.dumps({"key": key, "features": f}) + "\n")
        return f

    def measure(self, rec: dict, changes: list[Change], research: bool) -> dict[str, float]:
        """Feature changes caused by `changes` (after - before, both measured now)."""
        b, a = self.features(rec, [], research), self.features(rec, changes, research)
        d = guard_artifacts(F.delta(b, a), self.patch(rec)[1], changes)
        if research:
            from .research_features import research_delta
            d.update(research_delta(b, a))
        return d

    def score(self, rec: dict, pred: list[tuple[str, float]] | None) -> dict:
        _, st = self.patch(rec)
        gm = main_change(rec)
        row = dict(id=rec["id"], run=rec["_run"], patch=rec["patch"], category=rec["category"],
                   source=rec["source"], style=rec.get("style", ""), gold_family=KNOBS[gm["param"]].family,
                   request_text=rec["request"], gold=rec["edit_human"],
                   pred=[[p, v] for p, v in (pred or [])], why="", side=None, parts=[],
                   **{m: False for m in METRICS})
        changes, why = validate(pred or [], st)
        if not changes:
            row["why"] = why
            return row
        row["valid"] = True
        row["pred_human"] = "\n".join(f"{KNOBS[c.param].label}: {KNOBS[c.param].fmt(c.old)} -> "
                                      f"{KNOBS[c.param].fmt(c.new)}" for c in changes)
        row["knob"] = any(c.param == gm["param"] and c.new != c.old and c.direction == gm["direction"]
                          for c in changes)
        pm = max(changes, key=lambda c: abs(c.new - c.old) / _span(c.param))
        row["pred_family"] = KNOBS[pm.param].family
        row["family"] = any(KNOBS[c.param].family == row["gold_family"] and c.new != c.old for c in changes)

        # scoring keeps the pre-2026-11-30 reverb reading (ac_reverb), so learning-test results stay comparable
        parts = tuple(Part({"wet": "ac_reverb"}.get(CHANGES[p["id"]][0], CHANGES[p["id"]][0]), CHANGES[p["id"]][1],
                           p["weight"]) for p in rec["check_parts"] if p["id"] in CHANGES)
        research = any(p.weight == "main" and p.feature.startswith(("ac_", "mq_")) for p in parts)
        d = self.measure(rec, changes, research)
        thr = rec["thresholds"]
        verdict, rows, _ = check(Breakdown(rec["request"], parts, ""), d, thr)
        row["request"] = verdict == "match"
        row["verdict"] = verdict
        row["parts"] = [[p.id, p.weight, s] for p, s, _ in rows]

        gold_changes, _ = validate([(c["param"], c["new"]) for c in rec["changes"]], st)
        gd = self.measure(rec, gold_changes, research) if gold_changes else rec["delta"]
        ratio = {k: d.get(k, 0.0) / thr.get(k, F.THRESHOLDS[k]) for k in F.FEATURES}
        gold_ratio = {k: gd.get(k, 0.0) / thr.get(k, F.THRESHOLDS[k]) for k in F.FEATURES}
        top = max(F.FEATURES, key=lambda k: abs(gold_ratio[k]))
        g, p = gold_ratio[top], ratio[top]
        row["effect_feature"] = top
        row["effect"] = abs(p) >= 1 and p * g > 0
        row["amount"] = row["effect"] and 0.5 <= p / g <= 2
        gold_heard = {k for k in F.FEATURES if abs(gold_ratio[k]) >= 1}
        row["heard"] = sorted(k for k in F.FEATURES if abs(ratio[k]) >= 1)
        row["side"] = len(set(row["heard"]) - gold_heard)
        return row


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    s = {m: 100 * sum(r[m] for r in rows) / n if n else math.nan for m in METRICS}
    sides = [r["side"] for r in rows if r["side"] is not None]
    s["side"] = sum(sides) / len(sides) if sides else math.nan
    s["n"] = n
    return s


def by(rows: list[dict], key: str, metric: str = "request") -> dict[str, tuple[float, int]]:
    g: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        g[r[key]].append(r)
    return {k: (100 * sum(r[metric] for r in v) / len(v), len(v)) for k, v in sorted(g.items())}
