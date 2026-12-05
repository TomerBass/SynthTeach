"""Sound reasoning lines: a short "how does this sound?" step before the knobs (Tomer's idea, 2026-12-05).

For an imagery or multi-part request ("make it more rubbery") the model should first say what the words mean in
sound and which synth parts a sound designer would reach for, then pick the knobs. A big LLM writes that line from
the request alone (never the edit or the audio), plus the measurable changes it implies (decompose.CHANGES ids).
The line is used for training only if those changes agree with what the edit measurably did (decompose.check, the
data rule), so the model never learns to say one thing and do another ("rubbery" means 4 different things in the
data: the line is kept only where the edit matches this reading).

  PYTHONPATH=src python -m synthteach.reasoning pilot    # 50 train examples -> data/reasoning/pilot.* + review page
  PYTHONPATH=src python -m synthteach.reasoning all      # every train example (resumes; stops when quota runs out)
  PYTHONPATH=src python -m synthteach.reasoning report
Several requests share one LLM call (BATCH) to save quota; answers are cached (llm.py).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from html import escape
from pathlib import Path

from . import llm as L
from .decompose import CHANGES, DATA_RULE, GRIT_NOTE, _GRIT, Breakdown, check, parse

OUT = Path("data/reasoning")
BATCH = 10
PILOT_N = 50
PROMPT = """You are an experienced synth sound designer. Each request below was said by a musician about a Surge XT
synth patch (its category is given). Read the words the way producers and sound designers use them - the studio
meaning, not the everyday one.

For each request:
1. SOUND: one or two short sentences: what the request means in sound, and which synth parts you would reach for
   (e.g. filter, amp or filter envelope, oscillators / unison, LFO, drive, effects). Plain words, no numbers.
2. CHANGES: the measurable changes it asks for, using only ids from the list below, most important first, at most
   5, each marked "main" (the request clearly means this) or "likely" (often implied, not certain).

Measurable changes (id: meaning):
{changes}

Requests:
{requests}

Answer for every request, in order, exactly in this format:
[1]
SOUND: <one or two sentences>
CHANGES:
<id> main|likely
[2]
..."""


def build_prompt(recs: list[dict]) -> str:
    changes = "\n".join(f"{k}: {m}" for k, (_, _, m) in CHANGES.items())
    if any(_GRIT.search(r["request"]) for r in recs):
        changes += "\n" + GRIT_NOTE
    reqs = "\n".join(f'[{i}] ({r["category"]}) "{r["request"]}"' for i, r in enumerate(recs, 1))
    return PROMPT.format(changes=changes, requests=reqs)


def parse_batch(text: str, n: int) -> list[tuple[str, str] | None]:
    """-> per request (sound line, its CHANGES block) or None if missing."""
    blocks = re.split(r"^\s*\[(\d+)\]\s*$", text, flags=re.M)
    got = {}
    for num, body in zip(blocks[1::2], blocks[2::2]):
        s = re.search(r"SOUND:\s*(.+?)\s*(?:\n\s*CHANGES:|\Z)", body, re.S)
        c = re.search(r"CHANGES:\s*(.*)", body, re.S)
        if s and c:
            got[int(num)] = (" ".join(s.group(1).split()), c.group(1))
    return [got.get(i) for i in range(1, n + 1)]


def _key(r: dict) -> str:
    return f"{r['_run']}/{r['id']}"


def judge(rec: dict, sound: str, changes_text: str) -> dict:
    """The line's own measurable reading vs what the edit did (data rule): agree = it would pass the checker."""
    b = parse(rec["request"], changes_text)
    verdict, rows, _ = check(Breakdown(rec["request"], b.parts, ""), rec["delta"], rec["thresholds"], rule=DATA_RULE)
    checker = {p["id"] for p in rec.get("check_parts") or [] if p["weight"] == "main"}
    mine = {p.id for p in b.parts if p.weight == "main"}
    return dict(key=_key(rec), request=rec["request"], category=rec["category"], style=rec.get("style", ""),
                source=rec["source"], sound=sound, parts=[[p.id, p.weight, s] for p, s, _ in rows],
                verdict=verdict, agree=verdict == "match", same_main_as_checker=mine == checker,
                checker_main=sorted(checker), edit=rec["edit_human"])


def pilot_sample(train: list[dict], n: int = PILOT_N, seed: int = 0) -> list[dict]:
    """Mostly the weak spots: imagery, multi-part requests, rubber-like words; a few plain ones to compare."""
    rng = random.Random(seed)
    nmain = lambda r: sum(p["weight"] == "main" for p in r.get("check_parts") or [])
    rubber = [r for r in train if re.search(r"rubber|elastic|bouncy|boing|squish", r["request"], re.I)]
    imagery = [r for r in train if r.get("style") == "imagery" and r not in rubber]
    multi = [r for r in train if nmain(r) >= 2 and r.get("style") != "imagery" and r not in rubber]
    plain = [r for r in train if nmain(r) == 1 and r.get("style") != "imagery" and r not in rubber]
    pick = rubber[:8]
    for pool, k in ((imagery, 20), (multi, 14), (plain, n)):
        pick += rng.sample(pool, min(k, n - len(pick), len(pool)))
    return pick[:n]


def run(recs: list[dict], out_file: Path, llm) -> tuple[int, bool]:
    """Writes one line per request to out_file (resumes). -> (new lines, quota ran out)."""
    done = {json.loads(l)["key"] for l in out_file.open()} if out_file.exists() else set()
    todo = [r for r in recs if _key(r) not in done]
    new = 0
    for i in range(0, len(todo), BATCH):
        batch = todo[i:i + BATCH]
        try:
            text = llm.complete(build_prompt(batch), temperature=0.0, reasoning="medium")
        except L.QuotaExhausted as e:
            print(f"LLM quota used up -> stopping; {len(todo) - i} left for the next run ({e})", flush=True)
            return new, True
        with out_file.open("a") as fh:
            for rec, got in zip(batch, parse_batch(text, len(batch))):
                if got:  # a request the answer skipped is tried again next run (alone in a new batch prompt)
                    fh.write(json.dumps(judge(rec, *got)) + "\n")
                    new += 1
        print(f"   {len(done) + new}/{len(recs)} reasoning lines ({llm.name})", flush=True)
    return new, False


def load(out_file: Path) -> list[dict]:
    return [json.loads(l) for l in out_file.open()] if out_file.exists() else []


def report(rows: list[dict]) -> str:
    if not rows:
        return "no reasoning lines yet"
    agree = sum(r["agree"] for r in rows)
    by = lambda k: ", ".join(f"{v} {sum(r['agree'] for r in rows if r[k] == v)}/{c}"
                             for v, c in Counter(r[k] for r in rows).most_common())
    return (f"{len(rows)} lines, {agree} agree with the edit ({agree / len(rows):.0%}; used for training), "
            f"same main changes as the request checker {sum(r['same_main_as_checker'] for r in rows)}\n"
            f"  agree by style: {by('style')}\n  agree by source: {by('source')}")


def review_page(rows: list[dict], path: Path) -> None:
    """A page to read the lines: does the reasoning make sense for the request? (yes / partly / no)"""
    items = "".join(f"""
<section class="item" data-id="{escape(r['key'])}"><div class="req">“{escape(r['request'])}” <span class="meta">
{escape(r['category'])} · {escape(r['style'])}</span></div>
<div class="sound">{escape(r['sound'])}</div>
<div class="answers">Makes sense? {"".join(f'<label><input type="radio" name="{escape(r["key"])}" value="{v}"> {v}</label>'
                                            for v in ("yes", "partly", "no"))}</div>
<details><summary>{"agrees with the edit" if r['agree'] else "does not agree with the edit"} · edit and checks</summary>
<pre>{escape(r['edit'])}</pre><div class="meta">its changes: {escape(", ".join(f"{p} ({w}): {s}" for p, w, s in r['parts']))}
<br>request checker's main changes: {escape(", ".join(r['checker_main']))}</div></details></section>""" for r in rows)
    path.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Sound Reasoning Pilot</title>
<style>
:root {{ --surface:#fcfcfb; --ink:#0b0b0b; --ink2:#52514e; --line:#e4e3df; --accent:#2a78d6; --bar:#fff; --code:#f3f2ee; }}
@media (prefers-color-scheme: dark) {{ :root {{ --surface:#141413; --ink:#f0efea; --ink2:#a9a8a2; --line:#34332f;
  --accent:#5b9bea; --bar:#1c1c1a; --code:#1f1f1d; }} }}
body {{ background: var(--surface); color: var(--ink); font: 15px/1.5 -apple-system, system-ui, sans-serif;
       max-width: 780px; margin: 0 auto; padding: 24px 16px 120px; }}
h1 {{ font-size: 24px; margin: 0 0 6px; }} .intro, .meta {{ color: var(--ink2); }} .meta {{ font-size: 13px; }}
.item {{ border: 1px solid var(--line); border-radius: 10px; padding: 12px 14px; margin: 12px 0; }}
.item.done {{ border-color: var(--accent); }}
.req {{ font-weight: 600; }} .sound {{ margin: 6px 0; }}
.answers {{ display: flex; gap: 16px; flex-wrap: wrap; font-size: 14px; }}
details {{ margin-top: 6px; color: var(--ink2); font-size: 14px; }} summary {{ cursor: pointer; }}
pre {{ background: var(--code); padding: 6px 8px; border-radius: 6px; white-space: pre-wrap; font-size: 12.5px; }}
.bar {{ position: fixed; left: 0; right: 0; bottom: 0; background: var(--bar); border-top: 1px solid var(--line);
        padding: 10px 16px; display: flex; gap: 14px; align-items: center; justify-content: center; }}
button {{ font: inherit; padding: 8px 14px; border-radius: 8px; border: 0; background: var(--accent); color: #fff; cursor: pointer; }}
</style>
<h1>Sound Reasoning Pilot</h1>
<p class="intro">For each request, a big LLM wrote what it means in sound and what a sound designer would reach for,
without seeing the edit. Does the reasoning make sense for the request? Rate about 20 (more if you like). Opening
"edit and checks" shows whether the line agrees with what the edit did (only agreeing lines are used for training).
Answers are saved in this browser; press <b>Download results</b> at the end.</p>{items}
<div class="bar"><span id="progress"></span><button id="dl">Download results</button></div>
<script>
const KEY = "synthteach_reasoning_pilot";
let store = {{}};
try {{ store = JSON.parse(localStorage.getItem(KEY) || "{{}}"); }} catch (e) {{}}
const save = () => {{ try {{ localStorage.setItem(KEY, JSON.stringify(store)); }} catch (e) {{}} }};
const items = [...document.querySelectorAll(".item")];
function refresh() {{
  let n = 0;
  items.forEach(t => {{ const a = store[t.dataset.id]; t.classList.toggle("done", !!a); if (a) n++; }});
  document.getElementById("progress").textContent = n + " / " + items.length + " rated";
}}
items.forEach(t => t.querySelectorAll("input").forEach(r => {{
  if (store[t.dataset.id] === r.value) r.checked = true;
  r.addEventListener("change", () => {{ store[t.dataset.id] = r.value; save(); refresh(); }});
}}));
document.getElementById("dl").onclick = () => {{
  const blob = new Blob([JSON.stringify({{version: "reasoning_pilot", answers: store}}, null, 1)], {{type: "application/json"}});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = "synthteach_reasoning_results.json"; a.click();
}};
refresh();
</script></html>""")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["pilot", "all", "report"])
    a = ap.parse_args(argv)
    from .learn_test import split
    OUT.mkdir(parents=True, exist_ok=True)
    out_file = OUT / ("pilot.jsonl" if a.mode == "pilot" else "train.jsonl")
    if a.mode != "report":
        train = split()[0]
        recs = pilot_sample(train) if a.mode == "pilot" else train
        llm = L.LLM.from_env()
        if llm is None:
            print("no LLM configured (.env)")
            return 1
        print(f"reasoning ({a.mode}): {len(recs)} train examples, {BATCH} per LLM call; LLM: "
              + " -> ".join(m.name for m in getattr(llm, "members", [llm])), flush=True)
        _, out_of_quota = run(recs, out_file, llm)
    for f in ([OUT / "pilot.jsonl", OUT / "train.jsonl"] if a.mode == "report" else [out_file]):
        rows = load(f)
        if rows:
            print(f"{f}: {report(rows)}")
    if a.mode == "pilot" and load(out_file):
        review_page(load(out_file), OUT / "pilot.html")
        print(f"review page -> {OUT / 'pilot.html'}")
    return 3 if a.mode != "report" and out_of_quota else 0


if __name__ == "__main__":
    sys.exit(main())
