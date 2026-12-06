"""Sound reasoning lines: a short "what does this mean in sound?" step before the knobs (Tomer's idea, 2026-12-05).

For an imagery or multi-part request ("make it more rubbery") the model should first turn the vague words into
concrete ones, then pick the knobs:
  Means: 2-4 plain sound qualities (never the request's own words: "rubbery" -> "rubber-like attack" says nothing)
  Parts: the Surge XT parts to reach for and which way (e.g. "Filter env decay shorter; Filter 1 resonance up")
A big LLM writes the line from the request alone (never the edit or the audio), plus the measurable changes it implies
(decompose.CHANGES ids). A line is used for training only if those changes agree with what the edit measurably did
(decompose.check, the data rule), so the model never learns to say one thing and do another ("rubbery" means 4
different things in the data), and only if its Means does not reuse the request's words.
Recipe examples are the exception (2026-12-06, Tomer): they are kept on their recipe words without the sound check
(2026-12-02; our features miss chorus, drift, keytrack, slow LFOs), so a third of them fail it and no line could agree.
Their line is used unless the audio clearly went the opposite way on a quality it names as main.

Version 1 (2026-12-05 pilot.jsonl: one free SOUND sentence) was too vague (Tomer: "undefined in, undefined out");
version 2 asks for Means + Parts in Surge terms.

  PYTHONPATH=src python -m synthteach.reasoning pilot    # 50 train examples -> data/reasoning/pilot_v2.* + review page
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
VERSION = 2
BATCH = 10
PILOT_N = 50
REVIEW_N = 20
# what our knobs can change (knobs.KNOBS families), in Surge XT's own names
SURGE_PARTS = """- Oscillators 1-3: type (Classic, Wavetable, Modern, FM, ...), level, octave / pitch, shape / pulse width,
  sync, unison voices and detune, FM depth, ring mod, noise level and color; osc drift
- Filters 1-2: type, cutoff, resonance, filter env amount, keytrack; low cut; filter balance, feedback
- Drive: pre-filter gain, waveshaper type and drive
- Amp envelope: attack, decay, sustain, release (and their curves)
- Filter envelope: attack, decay, sustain, release
- LFOs (voice and scene): rate, shape, amount; routed to filter cutoff, pitch, oscillator level or amp level
- Amp level, stereo width
- Effects: reverb, delay, chorus, flanger, phaser, distortion, EQ (mix, time, feedback, rate, depth, drive, gain)"""
PROMPT = """You are an experienced sound designer who knows the Surge XT synthesizer well. Each request below was said
by a musician about a Surge XT patch (its category is given). Read the words the way producers and sound designers
use them - the studio meaning, not the everyday one - and turn them into concrete terms.

For each request:
1. MEANS: 2 to 4 plain sound qualities the request asks for, comma-separated (e.g. "softer onset, fewer high
   frequencies, longer tail"). Never reuse the request's own descriptive words or their forms: if it says "rubbery",
   do not write "rubber" or "rubber-like" - say what that sounds like.
2. PARTS: the Surge XT parts you would change and which way, separated by ";" (e.g. "Filter 1 cutoff down; Amp env
   attack slower"). Only parts from this list, no numbers:
{parts}
3. CHANGES: the measurable changes it asks for, using only ids from the list below, most important first, at most
   5, each marked "main" (the request clearly means this) or "likely" (often implied, not certain).

Measurable changes (id: meaning):
{changes}

Example (format only):
[0] (Pads) "make it sound like it's underwater"
MEANS: muffled highs, slow wobble in the tone, softer onset, washed-out tail
PARTS: Filter 1 cutoff down; LFO 1 rate slow and routed to Filter 1 cutoff; Amp env attack slower; Reverb mix up
CHANGES:
darker main
more_movement likely

Requests:
{requests}

Answer for every request, in order, exactly in this format:
[1]
MEANS: <2-4 qualities>
PARTS: <part and direction; part and direction>
CHANGES:
<id> main|likely
[2]
..."""
STOP = set("""the a an and or but it its this that these those to of in on for with as is are be been make makes making
more less much too very really bit little some can could would you your me my i we us please like just so than then into
from at by up down out over sound sounds sounding feel feels feeling want need give get gets keep let lot way does should
while when what how have has had not no any every each them they their there here also still even kind sort right now
patch synth thing after before about""".split())
# plain sound words a request may share with its Means without being circular ("longer release" -> "longer tail")
PLAIN = set("""attack release decay sustain bass treble high highs lows tone note notes level volume louder quieter wider
narrower stereo reverb delay echo echoes tail pitch bright brighter dark darker resonant resonance longer shorter quick
quicker slow slower fast faster clear clearer thick thicker thin thinner swell harmonic harmonics smooth smoother soft
softer sharp sharper punch punchy wide narrow movement modulation onset fade noise noisy airy presence mids midrange
distorted distortion gritty cleaner clean warm warmer rhythmic pulse pulsing tremolo vibrato wobble tight
tighter frequency frequencies upper lower brightness overall steady steadier static sustained distinct gradual start
quiet""".split())


def build_prompt(recs: list[dict]) -> str:
    changes = "\n".join(f"{k}: {m}" for k, (_, _, m) in CHANGES.items())
    if any(_GRIT.search(r["request"]) for r in recs):
        changes += "\n" + GRIT_NOTE
    reqs = "\n".join(f'[{i}] ({r["category"]}) "{r["request"]}"' for i, r in enumerate(recs, 1))
    return PROMPT.format(parts=SURGE_PARTS, changes=changes, requests=reqs)


def parse_batch(text: str, n: int) -> list[tuple[str, str, str] | None]:
    """-> per request (means, parts, its CHANGES block) or None if missing."""
    blocks = re.split(r"^\s*\[(\d+)\]\s*$", text, flags=re.M)
    got = {}
    for num, body in zip(blocks[1::2], blocks[2::2]):
        m = re.search(r"MEANS:\s*(.+?)\s*\n\s*PARTS:", body, re.S)
        p = re.search(r"PARTS:\s*(.+?)\s*(?:\n\s*CHANGES:|\Z)", body, re.S)
        c = re.search(r"CHANGES:\s*(.*)", body, re.S)
        if m and p and c:
            got[int(num)] = (" ".join(m.group(1).split()), " ".join(p.group(1).split()), c.group(1))
    return [got.get(i) for i in range(1, n + 1)]


def _key(r: dict) -> str:
    return f"{r['_run']}/{r['id']}"


def reused_words(request: str, means: str) -> list[str]:
    """Request words (beyond plain sound words) that come back in Means, matched on their first 5 letters."""
    words = lambda s: re.findall(r"[a-z]+", s.lower())
    req = {w[:5] for w in words(request) if len(w) > 3 and w not in STOP and w not in PLAIN}
    return sorted({w for w in words(means) if len(w) > 3 and w not in PLAIN and w[:5] in req})


def judge(rec: dict, means: str, parts: str, changes_text: str) -> dict:
    """The line's own measurable reading vs what the edit did (data rule): agree = it would pass the checker."""
    b = parse(rec["request"], changes_text)
    verdict, rows, _ = check(Breakdown(rec["request"], b.parts, ""), rec["delta"], rec["thresholds"], rule=DATA_RULE)
    checker = {p["id"] for p in rec.get("check_parts") or [] if p["weight"] == "main"}
    mine = {p.id for p in b.parts if p.weight == "main"}
    reused = reused_words(rec["request"], means)
    agree = verdict == "match"
    out = dict(key=_key(rec), version=VERSION, request=rec["request"], category=rec["category"],
               style=rec.get("style", ""), source=rec["source"], means=means, parts_text=parts,
               line=f"Means: {means}\nParts: {parts}", parts=[[p.id, p.weight, s] for p, s, _ in rows],
               verdict=verdict, agree=agree, reused=reused,
               same_main_as_checker=mine == checker, checker_main=sorted(checker), edit=rec["edit_human"])
    out["usable"] = usable(out)
    return out


def usable(r: dict) -> bool:
    """Train on this line: agrees with the edit (recipe: no main quality went the opposite way), no reused words."""
    opposite = any(w == "main" and st == "opposite" for _, w, st in r["parts"])
    ok = r["agree"] or (r["source"] == "recipe" and not opposite)
    return ok and not r["reused"]


# Order of the `all` run (2026-12-06, Tomer): lines first where the chain should help most -- tutorial recipe steps
# (several knobs for one musical move), two-effect requests (two asks), then vague styles; plain "direct" and "named"
# requests ("make it brighter", "more resonance") last. Within a group the learn_test train order is kept.
VAGUE = ("imagery", "indirect", "complaint", "comparison")


def by_priority(train: list[dict]) -> list[dict]:
    rank = lambda r: (0 if r["_run"] == "train_recipe" else 1 if r["_run"] == "train_two" else
                      2 if r.get("style") in VAGUE else 3)
    return sorted(train, key=rank)  # stable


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


def review_pick(rows: list[dict], n: int = REVIEW_N, seed: int = 1) -> list[dict]:
    """The lines to show Tomer: every rubber-like request, imagery (agreeing and not), multi-part, a few plain."""
    rng = random.Random(seed)
    nmain = lambda r: sum(p[1] == "main" for p in r["parts"])
    rub = [r for r in rows if re.search(r"rubber|bouncy|bubbly", r["request"], re.I)]
    img = [r for r in rows if r["style"] == "imagery" and r not in rub]
    multi = [r for r in rows if r["style"] != "imagery" and r not in rub and nmain(r) >= 2]
    plain = [r for r in rows if r not in rub and r not in img and r not in multi]
    pick = rub[:7]
    for pool, k in (([r for r in img if r["agree"]], 4), ([r for r in img if not r["agree"]], 3), (multi, 4),
                    (plain, n)):
        pick += rng.sample(pool, min(k, n - len(pick), len(pool)))
    return pick[:n]


def run(recs: list[dict], out_file: Path, llm) -> tuple[int, bool]:
    """Writes one line per request to out_file (resumes). -> (new lines, quota ran out)."""
    done = {json.loads(l)["key"] for l in out_file.open()} if out_file.exists() else set()
    todo = [r for r in recs if _key(r) not in done]
    new = 0

    def one(batch: list[dict]) -> None:
        nonlocal new
        text = llm.complete(build_prompt(batch), temperature=0.0, reasoning="medium")
        got = parse_batch(text, len(batch))
        if not any(got) and len(batch) > 1:  # an empty answer (it happens, and is cached): halves = new prompts
            one(batch[:len(batch) // 2])
            one(batch[len(batch) // 2:])
            return
        with out_file.open("a") as fh:
            for rec, g in zip(batch, got):
                if g:  # a request the answer skipped is tried again next run (in a new batch prompt)
                    fh.write(json.dumps(judge(rec, *g)) + "\n")
                    new += 1

    for i in range(0, len(todo), BATCH):
        try:
            one(todo[i:i + BATCH])
        except L.QuotaExhausted as e:
            print(f"LLM quota used up -> stopping; the rest waits for the next run ({e})", flush=True)
            return new, True
        print(f"   {len(done) + new}/{len(recs)} reasoning lines ({llm.name})", flush=True)
    return new, False


def load(out_file: Path) -> list[dict]:
    """The saved lines, with reuse and usable re-checked against the current rules (no LLM call)."""
    rows = [json.loads(l) for l in out_file.open()] if out_file.exists() else []
    for r in rows:
        r["reused"] = reused_words(r["request"], r["means"])
        r["usable"] = usable(r)
    return rows


def report(rows: list[dict]) -> str:
    if not rows:
        return "no reasoning lines yet"
    n, agree = len(rows), sum(r["agree"] for r in rows)
    reused = sum(bool(r.get("reused")) for r in rows)
    usable = sum(r.get("usable", r["agree"]) for r in rows)
    by = lambda k: ", ".join(f"{v} {sum(r.get('usable', r['agree']) for r in rows if r[k] == v)}/{c}"
                             for v, c in Counter(r[k] for r in rows).most_common())
    return (f"{n} lines: {agree} agree with the edit ({agree / n:.0%}), {reused} reuse the request's words, "
            f"{usable} usable for training ({usable / n:.0%})\n  usable by style: {by('style')}\n"
            f"  usable by source: {by('source')}")


def review_page(rows: list[dict], path: Path) -> None:
    """A page to rate the lines: could you pick Surge knobs from this line alone? (yes / partly / no)"""
    items = "".join(f"""
<section class="item" data-id="{escape(r['key'])}"><div class="req">“{escape(r['request'])}” <span class="meta">
{escape(r['category'])} · {escape(r['style'])}</span></div>
<div class="line"><b>Means:</b> {escape(r['means'])}<br><b>Parts:</b> {escape(r['parts_text'])}</div>
<div class="answers">Could you pick the knobs from this line alone? {"".join(
        f'<label><input type="radio" name="{escape(r["key"])}" value="{v}"> {v}</label>' for v in ("yes", "partly", "no"))}</div>
<details><summary>{"agrees with the edit" if r['agree'] else "does not agree with the edit"}{" · reuses: " + escape(", ".join(r['reused'])) if r.get('reused') else ""} · edit and checks</summary>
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
.req {{ font-weight: 600; }} .line {{ margin: 6px 0; }}
.answers {{ display: flex; gap: 16px; flex-wrap: wrap; font-size: 14px; }}
details {{ margin-top: 6px; color: var(--ink2); font-size: 14px; }} summary {{ cursor: pointer; }}
pre {{ background: var(--code); padding: 6px 8px; border-radius: 6px; white-space: pre-wrap; font-size: 12.5px; }}
.bar {{ position: fixed; left: 0; right: 0; bottom: 0; background: var(--bar); border-top: 1px solid var(--line);
        padding: 10px 16px; display: flex; gap: 14px; align-items: center; justify-content: center; }}
button {{ font: inherit; padding: 8px 14px; border-radius: 8px; border: 0; background: var(--accent); color: #fff; cursor: pointer; }}
</style>
<h1>Sound Reasoning Pilot</h1>
<p class="intro">For each request, a big LLM turned the words into plain sound qualities (<b>Means</b>) and the Surge
parts to change (<b>Parts</b>), without seeing the edit. Question: <b>could you pick the knobs from this line
alone?</b> Rate all {len(rows)} (about 5 minutes). "Edit and checks" shows whether the line agrees with what the edit
did (only agreeing lines are used for training). Answers are saved in this browser; press <b>Download results</b> at
the end.</p>{items}
<div class="bar"><span id="progress"></span><button id="dl">Download results</button></div>
<script>
const KEY = "synthteach_reasoning_v{VERSION}";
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
  const blob = new Blob([JSON.stringify({{version: "reasoning_v{VERSION}", answers: store}}, null, 1)], {{type: "application/json"}});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = "synthteach_reasoning_v{VERSION}_results.json"; a.click();
}};
refresh();
</script></html>""")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["pilot", "all", "report"])
    a = ap.parse_args(argv)
    from .learn_test import split
    OUT.mkdir(parents=True, exist_ok=True)
    files = {m: OUT / f"{m if m == 'pilot' else 'train'}_v{VERSION}.jsonl" for m in ("pilot", "all")}
    out_of_quota = False
    if a.mode != "report":
        train = split()[0]
        recs = pilot_sample(train) if a.mode == "pilot" else by_priority(train)
        llm = L.LLM.from_env()
        if llm is None:
            print("no LLM configured (.env)")
            return 1
        print(f"reasoning v{VERSION} ({a.mode}): {len(recs)} train examples, {BATCH} per LLM call; LLM: "
              + " -> ".join(m.name for m in getattr(llm, "members", [llm])), flush=True)
        _, out_of_quota = run(recs, files[a.mode], llm)
    for f in (files.values() if a.mode == "report" else [files[a.mode]]):
        if load(f):
            print(f"{f}: {report(load(f))}")
    if a.mode == "pilot" and load(files["pilot"]):
        review_page(review_pick(load(files["pilot"])), OUT / f"pilot_v{VERSION}.html")
        print(f"review page -> {OUT / f'pilot_v{VERSION}.html'}")
    return 3 if out_of_quota else 0


if __name__ == "__main__":
    sys.exit(main())
