"""Dead knob check (2026-11-29): which changes inside a multi-knob edit make no audible difference in that patch?

Leave-one-out: render the full edit, then the edit without one change. If no feature of that difference reaches its
audibility threshold (|delta| / threshold < 1 for every feature in features.FEATURES), the change is "dead" here.
Leave-one-out rather than solo, so a knob that only matters together with the others (e.g. filter env amount with a
new env decay) counts as alive. The main change (evaluate.main_change) is never dropped, nor a change whose removal
makes the rest invalid (e.g. an osc type switch that type-specific settings depend on).

Measured with our 30 features only (no research features), so a change heard only by Audio Commons / MOSQITO
features would be called dead; the main change is kept anyway.

    PYTHONPATH=src .venv/bin/python -m synthteach.dead_knobs [--split train|val|all] [--limit N]
Output: data/dead_knobs/dead.jsonl (one line per multi-knob record: key, dead params, per-change max ratio).
Renders are cached in data/baselines/renders.jsonl (shared with evaluate.Scorer).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from . import features as F
from .evaluate import Scorer, main_change, validate
from .knobs import guard_artifacts

OUT = Path("data/dead_knobs/dead.jsonl")


def leave_one_out(rec: dict, scorer: Scorer) -> dict:
    _, st = scorer.patch(rec)
    full, why = validate([(c["param"], c["new"]) for c in rec["changes"]], st)
    key = f"{rec['_run']}/{rec['id']}"
    if not full:
        return dict(key=key, dead=[], ratios={}, note=f"gold invalid: {why}")
    main = main_change(rec)["param"]
    thr = rec.get("thresholds") or {}
    f_full = scorer.features(rec, full, research=False)
    dead, ratios = [], {}
    for c in full:
        if c.param == main:
            continue
        rest, why = validate([(x.param, x.new) for x in full if x.param != c.param], st)
        if not rest:  # the others need this change to be valid -> keep it
            ratios[c.param] = None
            continue
        d = guard_artifacts(F.delta(scorer.features(rec, rest, research=False), f_full), st, [c])  # c caused d
        r = max(abs(d.get(k, 0.0)) / thr.get(k, F.THRESHOLDS[k]) for k in F.FEATURES)
        ratios[c.param] = round(r, 2)
        if r < 1:
            dead.append(c.param)
    return dict(key=key, dead=dead, ratios=ratios, main=main, n=len(full))


def load() -> dict[str, list[str]]:
    """key -> dead params (records not checked are absent)."""
    if not OUT.exists():
        return {}
    return {x["key"]: x["dead"] for x in map(json.loads, OUT.open())}


def main(argv=None) -> None:
    from .learn_test import split
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val", "all"], default="all")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    train, val, _, _ = split()
    recs = {"train": train, "val": val, "all": train + val}[a.split]
    recs = [r for r in recs if len(r["changes"]) > 1]
    done = set(load())
    todo = [r for r in recs if f"{r['_run']}/{r['id']}" not in done][: a.limit or None]
    print(f"{len(recs)} multi-knob records, {len(done & {f'{r['_run']}/{r['id']}' for r in recs})} done, "
          f"{len(todo)} to check", flush=True)
    scorer, t0 = Scorer(), time.time()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    n_dead = n_ch = 0
    for i, r in enumerate(todo, 1):
        x = leave_one_out(r, scorer)
        n_dead += len(x["dead"])
        n_ch += len(x.get("ratios", {}))
        with OUT.open("a") as fh:
            fh.write(json.dumps(x) + "\n")
        if i % 25 == 0 or i == len(todo):
            print(f"  {i}/{len(todo)}: {n_dead}/{n_ch} non-main changes dead; {scorer.renders} renders, "
                  f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
