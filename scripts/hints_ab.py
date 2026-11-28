"""Timbre-word A/B and type-switch labels: compares records labelled with and without timbre words in the prompt
(design 1, 2026-11-27: words per measured effect; design 2, from 2026-11-28: the whole lexicon, shuffled).
Run from the repo:  PYTHONPATH=src .venv/bin/python scripts/hints_ab.py   (see docs/report_notes.md)"""
import collections
import glob
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from vocab_check import W  # literature / studio timbre words -> (stem regex, source)

STOP = set("the a an it its it's to of and in on for with is this that be more less bit little some just can you "
           "could make like i me my so but too way sound sounds feel really get want there as at from up down out much "
           "need notes note when through each".split())


def words(t):
    return [w for w in re.findall(r"[a-z']+", t.lower()) if w not in STOP and len(w) > 2]


def has(word, text):
    return bool(re.search(r"\b(?:" + W[word][0] + ")", text.lower())) if word in W else word in text.lower()


def arms(recs, ok):
    for arm in (True, False):
        rs = [r for r in recs if r["hint_arm"] == arm]
        if not rs:
            continue
        ws = collections.Counter(w for r in rs for w in words(r["request"]))
        lit = {w for w in W if any(has(w, r["request"]) for r in rs)}
        print(f"  {'hints' if arm else 'no hints':8}: n={len(rs):4}  kept {sum(map(ok, rs)):4} ({100 * sum(map(ok, rs)) / len(rs):.0f}%)"
              f"  distinct words {len(ws):4} ({len(ws) / len(rs):.2f}/request)  literature words used {len(lit)}/{len(W)}")


def main():
    recs = []
    for f in sorted(glob.glob("data/runs/*/examples.jsonl")):
        for line in open(f):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            # labelled with the A/B code (2026-11-27 to 2026-11-28); "off" = hints turned off, not part of the A/B
            if "hint_arm" in r and r.get("request") and r.get("hint_design") != "off":
                r["_run"] = Path(f).parent.name
                recs.append(r)
    ok = lambda r: bool(r.get("kept") and r.get("check") == "match")
    print(f"{len(recs)} requests written with the A/B code")

    # design 1 (2026-11-27 labels): 2 words per measured effect from our feature -> word table
    feat = [r for r in recs if r.get("hint_design", "feature") == "feature"]
    if feat:
        print(f"\n[design 1: words per measured effect] {len(feat)} requests")
        arms(feat, ok)
        hinted = [r for r in feat if r["hint_arm"] and r.get("hints")]
        used = [r for r in hinted if any(re.search(rf"\b{re.escape(h)}", r["request"].lower()) for h in r["hints"])]
        if hinted:
            print(f"  hinted prompts {len(hinted)}: a hinted word used in {len(used)} ({100 * len(used) / len(hinted):.0f}%);"
                  f" kept when used {sum(map(ok, used))}/{len(used)}, when not {sum(map(ok, hinted)) - sum(map(ok, used))}/{len(hinted) - len(used)}")

    # design 2 (2026-11-28 on): the whole lexicon, shuffled, in the hinted arm
    lex = [r for r in recs if r.get("hint_design") == "lexicon"]
    if lex:
        print(f"\n[design 2: whole lexicon, shuffled] {len(lex)} requests")
        arms(lex, ok)
        h = [r for r in lex if r["hint_arm"]]
        c = [r for r in lex if not r["hint_arm"]]
        print("  word: used with list / without list (kept with list)  -- words the list added most:")
        rows = []
        for w in W:
            uh = [r for r in h if has(w, r["request"])]
            uc = [r for r in c if has(w, r["request"])]
            rows.append((len(uh) / max(len(h), 1) - len(uc) / max(len(c), 1), w, len(uh), len(uc), sum(map(ok, uh))))
        print("   ", ", ".join(f"{w} {a}/{b} ({k})" for _, w, a, b, k in sorted(rows, reverse=True)[:20] if a))
        pos = [r["hints"].index(w) / len(r["hints"]) for r in h for w in r["hints"] if has(w, r["request"])]
        if pos:
            print(f"  position of used words in the list: mean {sum(pos) / len(pos):.2f} (0 = first, 1 = last; 0.5 = no order bias), n={len(pos)}")

    types = [r for r in recs if r.get("module") in ("osc_type", "filter_type")]
    if types:
        print(f"\ntype switches labelled: {len(types)}, kept {sum(map(ok, types))} ({100 * sum(map(ok, types)) / len(types):.0f}%)")
        for m in ("osc_type", "filter_type"):
            rs = [r for r in types if r["module"] == m]
            if rs:
                print(f"  {m}: {len(rs)}, kept {sum(map(ok, rs))}")


if __name__ == "__main__":
    main()
