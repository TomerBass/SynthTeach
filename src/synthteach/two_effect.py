"""Two-effect requests (2026-11-30, Tomer): requests that need two different controls, e.g. "brighter and a longer tail".

Why: on our val set the trained model ties the keyword baseline (one knob per request). A request whose two asked
effects come from two different controls cannot be met by one knob, so it tests what the keyword table cannot do.
The keyword baseline stays as it is (Tomer: a per-part keyword vote would add moves the request did not ask for).

Source: existing edits whose changes span two or more knob families (envelope + filter, oscillator unison +
envelope, ...), already rendered and measured; no new edits are generated. Per edit, leave-one-family-out renders
attribute the measured effects to each family:
    contribution of family G = features(full edit) - features(full edit without G's changes)
An edit qualifies when two families each own an effect: feature f for family G with
    |full delta| >= 2 x threshold, G's contribution >= 1.5 x threshold in the same direction, and no other family's
    contribution reaching 1 x threshold on f (so no single control gives both effects).
Unreliable features (docs/feature_audit.md: noisiness, sweep_time, vibrato) and loudness are never targets.

Qualifying edits are copied into new runs (val_two, train_two) as records waiting for the LLM, with
    two_effects = [{family, feature, words, ratio}, ...]   (the two asked effects, biggest first)
    two_contrib = {family: {feature: contribution / threshold}}   (used by the check)
The writer must ask for both (llm.two_effect_rule); the check keeps a request only if its satisfied main parts
cover both families (pipeline.two_effect_covered). The original records are left untouched.

    PYTHONPATH=src .venv/bin/python -m synthteach.two_effect --split val      # attribute + write data/runs/val_two
    PYTHONPATH=src .venv/bin/python -m synthteach.two_effect --split train [--limit N]
Attribution results are cached in data/two_effect/attrib.jsonl (renders in data/baselines/renders.jsonl).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

from . import features as F
from .evaluate import Scorer, validate
from .knobs import KNOBS, guard_artifacts

ATTRIB = Path("data/two_effect/attrib.jsonl")
RUNS = Path("data/runs")
SOURCES = {"val": ["val_v1", "val_v2", "val_v3", "val_types"],
           "train": ["train_v1", "train_v2", "train_v3", "train_drive", "train_types"]}
NOT_TARGET = {"loudness", "noisiness", "sweep_time", "vibrato"}
FULL_MIN, OWN_MIN, OTHER_MAX = 2.0, 1.5, 1.0  # x threshold (see module docstring)
# records that are measured and audible; their request (if any) is replaced by a two-effect one
USABLE = {"", "llm_quota", "request_mismatch", "request_partly", "banned_words", "llm_unparseable"}


def families(rec: dict) -> dict[str, list[dict]]:
    g: dict[str, list[dict]] = defaultdict(list)
    for c in rec["changes"]:
        k = KNOBS.get(c["param"])
        if k is None:
            return {}
        g[k.family].append(c)
    return dict(g)


def candidates(split: str) -> list[dict]:
    out = []
    for run in SOURCES[split]:
        f = RUNS / run / "examples.jsonl"
        if not f.exists():
            continue
        for line in f.open():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:  # a half-written last line (run still generating)
                continue
            if r.get("drop_reason", "") not in USABLE or not r.get("delta") or not r.get("thresholds"):
                continue
            if len(families(r)) >= 2:
                r["_run"] = run
                out.append(r)
    return out


def attribute(rec: dict, scorer: Scorer) -> dict:
    key = f"{rec['_run']}/{rec['id']}"
    _, st = scorer.patch(rec)
    groups = families(rec)
    full, why = validate([(c["param"], c["new"]) for c in rec["changes"]], st)
    if not full:
        return dict(key=key, ok=False, note=f"edit invalid: {why}")
    f_full = scorer.features(rec, full, research=False)
    thr = {k: rec["thresholds"].get(k, F.THRESHOLDS[k]) for k in F.FEATURES}
    contrib: dict[str, dict[str, float]] = {}
    for fam, ch in groups.items():
        params = {c["param"] for c in ch}
        rest, why = validate([(x.param, x.new) for x in full if x.param not in params], st)
        if not rest:
            return dict(key=key, ok=False, note=f"without {fam} the edit is invalid: {why}")
        d = guard_artifacts(F.delta(scorer.features(rec, rest, research=False), f_full), st,
                            [x for x in full if x.param in params])
        contrib[fam] = {k: round(d.get(k, 0.0) / thr[k], 2) for k in F.FEATURES}
    picks = []
    for fam, c in contrib.items():
        best = None
        for k in F.FEATURES:
            if k in NOT_TARGET:
                continue
            full_r = rec["delta"].get(k, 0.0) / thr[k]
            if abs(full_r) < FULL_MIN or c[k] * full_r <= 0 or abs(c[k]) < OWN_MIN:
                continue
            if any(abs(o[k]) >= OTHER_MAX for g, o in contrib.items() if g != fam):
                continue
            if best is None or abs(c[k]) > abs(best[1]):
                best = (k, c[k])
        words = F.describe({**dict.fromkeys(F.FEATURES, 0.0), best[0]: rec["delta"][best[0]]}, thr,
                           numbers=False) if best else ""
        if words:
            picks.append(dict(family=fam, feature=best[0], ratio=best[1], words=words))
    picks.sort(key=lambda p: -abs(p["ratio"]))
    two = []
    for p in picks:  # the two strongest families with different features
        if all(p["feature"] != q["feature"] for q in two):
            two.append(p)
        if len(two) == 2:
            break
    return dict(key=key, ok=len(two) == 2, two_effects=two, two_contrib=contrib,
                note="" if len(two) == 2 else f"{len(picks)} family with an own effect")


def load_attrib() -> dict[str, dict]:
    return {x["key"]: x for x in map(json.loads, ATTRIB.open())} if ATTRIB.exists() else {}


def _link(src: Path, dst: Path) -> None:
    if dst.exists() or not src.exists():
        return
    try:
        os.link(src, dst)  # same disk: no copy (the files are never rewritten)
    except OSError:
        shutil.copy2(src, dst)


DROP_FIELDS = {"request", "explanation", "llm", "check", "check_parts", "check_model", "uncovered", "unchecked",
               "banned_used", "prompt", "style", "hint_arm", "hint_design", "hints", "recheck_pending", "_run"}


def build_run(split: str, recs: list[dict], attrib: dict[str, dict]) -> Path:
    """Write data/runs/<split>_two with the qualifying records (new ones appended; existing ones kept as they are)."""
    out = RUNS / f"{split}_two"
    (out / "audio").mkdir(parents=True, exist_ok=True)
    ex = out / "examples.jsonl"
    old = [json.loads(l) for l in ex.open()] if ex.exists() else []
    have = {(r["src_run"], r["id"]) for r in old}
    new = []
    for r in recs:
        a = attrib.get(f"{r['_run']}/{r['id']}")
        if not a or not a["ok"] or (r["_run"], r["id"]) in have:
            continue
        x = {k: v for k, v in r.items() if k not in DROP_FIELDS}
        x.update(src_run=r["_run"], kept=False, drop_reason="llm_quota",
                 two_effects=a["two_effects"], two_contrib=a["two_contrib"])
        new.append(x)
    # ids repeat across source runs: make them unique inside this run (src_id keeps the original)
    ids = Counter(r["id"] for r in old)
    for x in new:
        x["src_id"] = x["id"]
        if ids[x["id"]]:
            x["id"] = f"{x['src_run']}-{x['id']}"
        ids[x["id"]] += 1
    for x in old + new:  # audio files under this run's ids (also repairs links of earlier builds)
        src = RUNS / x["src_run"] / "audio"
        _link(src / f"{x['patch_id']}_before.fxp", out / "audio" / f"{x['patch_id']}_before.fxp")
        _link(src / f"{x['patch_id']}_before.wav", out / "audio" / f"{x['patch_id']}_before.wav")
        _link(src / f"{x.get('src_id', x['id'].split('-', 1)[-1])}_after.fxp", out / "audio" / f"{x['id']}_after.fxp")
    tmp = out / "examples.jsonl.tmp"
    tmp.write_text("".join(json.dumps(r) + "\n" for r in old + new))
    tmp.replace(ex)
    (out / "edit_mix.txt").write_text("two\n")
    print(f"{out}: {len(old)} records before, {len(new)} added", flush=True)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val"], required=True)
    ap.add_argument("--limit", type=int, default=0, help="attribute at most N new records this time")
    a = ap.parse_args(argv)
    recs = candidates(a.split)
    attrib = load_attrib()
    todo = [r for r in recs if f"{r['_run']}/{r['id']}" not in attrib][: a.limit or None]
    print(f"{len(recs)} {a.split} edits span 2+ knob families; {len(recs) - len(todo)} attributed before, "
          f"{len(todo)} to do", flush=True)
    scorer, t0 = Scorer(), time.time()
    ATTRIB.parent.mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(todo, 1):
        try:
            x = attribute(r, scorer)
        except Exception as e:  # one broken record must not stop a long pass
            x = dict(key=f"{r['_run']}/{r['id']}", ok=False, note=f"error: {e!r}"[:200])
        attrib[x["key"]] = x
        with ATTRIB.open("a") as fh:
            fh.write(json.dumps(x) + "\n")
        if i % 25 == 0 or i == len(todo):
            n_ok = sum(attrib[f"{q['_run']}/{q['id']}"]["ok"] for q in todo[:i])
            print(f"  {i}/{len(todo)}: {n_ok} qualify; {scorer.renders} renders, {time.time() - t0:.0f} s", flush=True)
    build_run(a.split, recs, attrib)
    ok = [attrib[k] for k in (f"{r['_run']}/{r['id']}" for r in recs) if k in attrib and attrib[k]["ok"]]
    print("qualifying:", len(ok), "| family pairs:",
          Counter(" + ".join(sorted(p["family"] for p in x["two_effects"])) for x in ok).most_common(6),
          "| features:", Counter(p["feature"] for x in ok for p in x["two_effects"]).most_common(10))


if __name__ == "__main__":
    main()
