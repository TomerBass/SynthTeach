"""Label tracker: per run, how many edits were made, passed the audio checks, wait for the LLM, got a request,
and passed the request check (= in sft.jsonl). Read-only; safe while runs are writing.

    PYTHONPATH=src .venv/bin/python -m synthteach.label_status
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

RUNS = Path(__file__).resolve().parents[2] / "data" / "runs"
AUDIO_DROPS = {"inaudible", "too_weak", "level_only", "echo_artifact", "measure_artifact"}


def run_stats(d: Path) -> dict | None:
    f = d / "examples.jsonl"
    if not f.exists():
        return None
    recs = []
    for line in f.open():
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:  # a line being written right now
            pass
    if not recs:
        return None
    reasons = Counter(r.get("drop_reason") or "" for r in recs)
    kept = [r for r in recs if r.get("kept") and r.get("request")]
    labelled = sum(1 for r in recs if r.get("request"))
    mix = (d / "edit_mix.txt").read_text().strip() if (d / "edit_mix.txt").exists() else "v1"
    return dict(run=d.name, split=recs[0].get("split", "?"), mix=mix, edits=len(recs),
                audible=len(recs) - sum(reasons[k] for k in AUDIO_DROPS), waiting=reasons["llm_quota"],
                labelled=labelled, kept=len(kept), multi=sum(1 for r in kept if len(r.get("changes", [])) > 1),
                age_min=(time.time() - f.stat().st_mtime) / 60)


def main() -> None:
    rows = [s for d in sorted(RUNS.iterdir()) if d.is_dir() and (s := run_stats(d))]
    head = f"{'run':<20}{'split':<6}{'mix':<6}{'edits':>6}{'audible':>8}{'waiting':>8}{'labelled':>9}{'kept':>6}{'pass':>6}{'multi':>6}  updated"
    print(head + "\n" + "-" * len(head))
    tot: Counter = Counter()
    for s in rows:
        rate = f"{s['kept'] / s['labelled']:.0%}" if s["labelled"] else "-"
        multi = f"{s['multi'] / s['kept']:.0%}" if s["kept"] else "-"
        upd = "now" if s["age_min"] < 5 else f"{s['age_min'] / 60:.0f} h ago" if s["age_min"] < 48 * 60 else "old"
        print(f"{s['run']:<20}{s['split']:<6}{s['mix']:<6}{s['edits']:>6}{s['audible']:>8}{s['waiting']:>8}"
              f"{s['labelled']:>9}{s['kept']:>6}{rate:>6}{multi:>6}  {upd}")
        if not s["run"].startswith(("pilot", "transplant")):
            for k in ("edits", "audible", "waiting", "labelled", "kept", "multi"):
                tot[(s["split"], k)] += s[k]
    print("-" * len(head))
    for split in ("train", "val"):
        t = {k: tot[(split, k)] for k in ("edits", "audible", "waiting", "labelled", "kept", "multi")}
        print(f"{'TOTAL ' + split + ' (no pilots)':<32}{t['edits']:>6}{t['audible']:>8}{t['waiting']:>8}"
              f"{t['labelled']:>9}{t['kept']:>6}")
    print("\nkept = request written and passed the check (in sft.jsonl); multi = kept edits that change >1 knob;"
          "\nwaiting = passed the audio checks, request not written yet (LLM quota).")


if __name__ == "__main__":
    main()
