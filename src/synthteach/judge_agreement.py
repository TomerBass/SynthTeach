"""Self-check bias and local-writer test.

1) Does a model judge its own requests too kindly? The pipeline checks each request with the model that wrote
   it: the LLM translates the request into measurable changes (decompose.py) and code compares them with the
   edit's measured feature changes. A model that reads its own words back with its own private meanings
   passes its own requests more easily, so odd word use is confirmed instead of caught.
   Test: a fixed sample of existing requests per writer model; every checker model re-translates every request
   (same prompt, same measurements) -> a writers x checkers table of "match" rates.
   Self-preference = how much more a checker passes its own writer's requests than the other checkers do,
   minus the same difference on other writers' requests (an interaction contrast: it cancels a checker that
   is lenient with everyone and a writer whose requests are simply better).
2) Is local gpt-oss:20b (Ollama, no quota) good enough to write requests? New requests for edits waiting for
   the LLM, timed, then checked by every checker like the rest.

    PYTHONPATH=src .venv/bin/python -m synthteach.judge_agreement sample              # fixed sample (once)
    PYTHONPATH=src .venv/bin/python -m synthteach.judge_agreement write --n 20        # local gpt-oss:20b
    PYTHONPATH=src .venv/bin/python -m synthteach.judge_agreement check ollama:gpt-oss:20b
    PYTHONPATH=src .venv/bin/python -m synthteach.judge_agreement check groq:qwen/qwen3.8-27b
    PYTHONPATH=src .venv/bin/python -m synthteach.judge_agreement check gemini:gemini-3.5-flash-lite
    PYTHONPATH=src .venv/bin/python -m synthteach.judge_agreement report              # data/llm_check/index.html

`check` resumes where it stopped (quota, Ctrl-C). LLM answers use the pipeline's cache (data/cache/llm.jsonl):
a request already checked by that model costs nothing, and a request written here is reused if the pipeline
later sends the same prompt to the same model.
"""
from __future__ import annotations

import argparse
import html
import json
import random
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from . import decompose as D
from . import llm as L
from .features import noise_thresholds

RUNS = Path("data/runs")
OUT = Path("data/llm_check")
SAMPLE, WRITTEN, CHECKS = OUT / "sample.jsonl", OUT / "written.jsonl", OUT / "checks.jsonl"
WRITERS = ["gpt-oss-20b", "gpt-oss-120b", "qwen3.8-27b", "gemini-3.5-flash-lite"]
PIPELINE_SEED = 0  # pipeline.py --seed default: same style per edit -> same prompt -> shared cache
# Phrases lifted from the writing prompt's own style examples (llm.STYLES): a sign of copying, not variety.
ECHO = re.compile(r"\b80s\b|eighties|cut through|\bboxy\b|^make it brighter\.?$", re.I)


def short(name: str) -> str:
    """'groq:openai/gpt-oss-20b' / 'ollama:gpt-oss:20b' -> 'gpt-oss-20b' (same weights, one name)."""
    m = name.split(":", 1)[1] if ":" in name else name
    return m.split("/")[-1].replace(":", "-")


def make(spec: str) -> L.LLM:
    L.load_env()
    provider, _, model = spec.partition(":")
    m = L.LLM._one(provider, judge=False, primary=False, model=model or None)
    if m is None:
        raise SystemExit(f"{spec}: unknown provider or no API key in .env")
    return m


def _jsonl(path: Path) -> list[dict]:
    out = []
    if path.exists():
        for line in path.open():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:  # a file being rewritten by a running job
                pass
    return out


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def item(r: dict, run: str, origin: str) -> dict:
    return dict(key=f"{run}/{r['id']}", run=run, id=r["id"], writer=short(r["llm"]), writer_full=r["llm"],
                origin=origin, style=r.get("style", ""), request=r["request"], explanation=r.get("explanation", ""),
                edit=r.get("edit_human", ""), effect=r.get("effect_words", ""), source=r.get("source", ""),
                family=r.get("family", ""), delta=r["delta"],
                thresholds=r.get("thresholds") or noise_thresholds(r.get("noise", {})),
                stored=r.get("check", ""), stored_by=short(r.get("check_model", "")))


def items() -> list[dict]:
    return _jsonl(SAMPLE) + [x for x in _jsonl(WRITTEN) if x.get("request")]


# ---------------------------------------------------------------- commands

def cmd_sample(per: int, seed: int) -> None:
    if SAMPLE.exists():
        raise SystemExit(f"{SAMPLE} exists: the sample is fixed so every checker sees the same requests")
    pool: dict[str, list[dict]] = defaultdict(list)
    for f in sorted(RUNS.glob("*/examples.jsonl")):
        for r in _jsonl(f):
            if r.get("request") and r.get("delta") and r.get("check") and short(r.get("llm", "")) in WRITERS:
                pool[short(r["llm"])].append(item(r, f.parent.name, "existing"))
    rng = random.Random(seed)
    OUT.mkdir(parents=True, exist_ok=True)
    with SAMPLE.open("w") as fh:
        for w in WRITERS:
            xs = sorted(pool[w], key=lambda x: x["key"])
            rng.shuffle(xs)
            for x in xs[:per]:
                fh.write(json.dumps(x) + "\n")
            print(f"{w:24} {min(per, len(xs)):3} sampled of {len(xs)}")


def cmd_write(spec: str, n: int, run: str, seed: int) -> None:
    llm = make(spec)
    done = {x["key"] for x in _jsonl(WRITTEN)}
    waiting = [r for r in _jsonl(RUNS / run / "examples.jsonl")
               if r.get("drop_reason") == "llm_quota" and f"{run}/{r['id']}" not in done]
    random.Random(seed).shuffle(waiting)
    for i, rec in enumerate(waiting[:n], 1):
        style = L.pick_style(random.Random(f"{PIPELINE_SEED}-{rec['id']}-style"))
        prompt = L.build_prompt(rec["patch_text"], rec["edit_human"], rec["effect_words"], style,
                                ratings=rec.get("ratings", "not measured"))
        cached = llm.cached(prompt) is not None
        t = time.time()
        parsed = L.parse_response(llm.complete(prompt))
        dt = None if cached else round(time.time() - t, 1)
        rec = {**rec, "style": style, "llm": llm.name, "check": "", "check_model": "",
               "request": parsed[0] if parsed else "", "explanation": parsed[1] if parsed else ""}
        _append(WRITTEN, {**item(rec, run, "new"), "write_seconds": dt, "unparseable": parsed is None,
                          "prompt_chars": len(prompt)})
        print(f"[{i}/{n}] {dt or 0:5.1f}s {style:10} {rec['request'][:90] or '(unparseable)'}", flush=True)


def cmd_check(spec: str, limit: int | None) -> None:
    llm = make(spec)
    checker = short(llm.name)
    done = {(c["key"], c["checker"]) for c in _jsonl(CHECKS)}
    pos: Counter = Counter()  # round-robin over writers, so a run cut short by quota stays balanced
    ranked = []
    for it in items():
        ranked.append((pos[row_of(it)], row_of(it), it))
        pos[row_of(it)] += 1
    todo = [it for _, _, it in sorted(ranked, key=lambda x: x[:2]) if (it["key"], checker) not in done][:limit]
    print(f"{llm.name}: {len(todo)} requests to check", flush=True)
    for i, it in enumerate(todo, 1):
        prompt = D.build_prompt(it["request"])
        cached = llm.cached(prompt, 0.0, "medium") is not None
        t = time.time()
        try:
            text = llm.complete(prompt, temperature=0.0, reasoning="medium")  # = decompose.decompose
        except L.QuotaExhausted as e:
            print(f"daily quota used up after {i - 1}: run the same command again tomorrow ({e})")
            return
        dt = None if cached else round(time.time() - t, 1)
        if not text.strip():  # no answer is not a "no": leave it unchecked, asked again on the next run
            print(f"[{i}/{len(todo)}] EMPTY   {dt or 0:5.1f}s  {it['request'][:70]}", flush=True)
            continue
        b = D.parse(it["request"], text)
        verdict, rows, _ = D.check(b, it["delta"], it["thresholds"])
        _append(CHECKS, dict(key=it["key"], checker=checker, checker_full=llm.name, verdict=verdict,
                             parts=[[p.id, p.weight, s] for p, s, _ in rows], uncovered=b.uncovered, seconds=dt))
        print(f"[{i}/{len(todo)}] {verdict:7} {dt or 0:5.1f}s  {it['writer']:22} {it['request'][:70]}", flush=True)


# ---------------------------------------------------------------- analysis

def row_of(it: dict) -> str:
    return it["writer"] + (" · new, this Mac" if it["origin"] == "new" else "")


def self_excess(V: dict, its: list[dict], checkers: list[str]) -> tuple[float | None, dict[str, float]]:
    """Mean over checkers that are also writers of: [P(c|own) - P(others|own)] - mean over other writers w of
    [P(c|w) - P(others|w)]. Positive = a model passes its own requests more than the other checkers do,
    beyond how lenient it is with everyone."""
    by_w: dict[str, list[dict]] = defaultdict(list)
    for it in its:
        by_w[it["writer"]].append(it)
    rate = lambda c, w: sum(V[(x["key"], c)] == "match" for x in by_w[w]) / len(by_w[w])

    def lean(c: str, w: str) -> float:
        return rate(c, w) - statistics.mean(rate(o, w) for o in checkers if o != c)

    per = {}
    for c in checkers:
        others = [w for w in by_w if w != c]
        if c in by_w and others and len(checkers) > 1:
            per[c] = lean(c, c) - statistics.mean(lean(c, w) for w in others)
    return (statistics.mean(per.values()) if per else None), per


def kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def words(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9']+", s.lower()))


def near_dup_share(reqs: list[str], thr: float = 0.6) -> float:
    ws = [words(r) for r in reqs]
    hit = sum(any(i != j and len(a | b) and len(a & b) / len(a | b) >= thr for j, b in enumerate(ws))
              for i, a in enumerate(ws))
    return hit / len(ws) if ws else 0.0


def analyse() -> dict:
    its = items()
    checks = _jsonl(CHECKS)
    V = {(c["key"], c["checker"]): c["verdict"] for c in checks}
    checkers = sorted({c["checker"] for c in checks})
    full = [it for it in its if all((it["key"], c) in V for c in checkers)]  # same requests in every column
    rows = sorted({row_of(it) for it in full}, key=lambda r: (WRITERS.index(r.split(" ·")[0]), r))
    matrix = {r: {c: 100 * statistics.mean(V[(it["key"], c)] == "match" for it in full if row_of(it) == r)
                  for c in checkers} for r in rows}
    n_row = Counter(row_of(it) for it in full)

    est, per = self_excess(V, full, checkers)
    rng, boots = random.Random(0), []
    if est is not None:
        groups = defaultdict(list)
        for it in full:
            groups[it["writer"]].append(it)
        for _ in range(1000):
            bs = [rng.choice(g) for g in groups.values() for _ in g]
            boots.append(self_excess(V, bs, checkers)[0])
        boots.sort()

    agree = []
    for i, a in enumerate(checkers):
        for b in checkers[i + 1:]:
            both = [it for it in its if (it["key"], a) in V and (it["key"], b) in V]
            if both:
                x = [V[(it["key"], a)] == "match" for it in both]
                y = [V[(it["key"], b)] == "match" for it in both]
                agree.append(dict(a=a, b=b, n=len(both), same=100 * sum(p == q for p, q in zip(x, y)) / len(both),
                                  kappa=kappa(x, y)))
    # Same model, another run (Groq then, Ollama now; temperature 0): the noise floor for disagreement.
    repro = {}
    for c in checkers:
        both = [it for it in its if it["stored_by"] == c and it["origin"] == "existing" and (it["key"], c) in V]
        if both:
            repro[c] = (100 * statistics.mean((it["stored"] == "match") == (V[(it["key"], c)] == "match")
                                              for it in both), len(both))

    quality = {}
    for r in sorted({row_of(it) for it in its}, key=lambda r: (WRITERS.index(r.split(" ·")[0]), r)):
        g = [it for it in its if row_of(it) == r]
        reqs = [it["request"] for it in g]
        quality[r] = dict(n=len(g), banned=100 * statistics.mean(bool(L.banned_words_used(q)) for q in reqs),
                          echo=100 * statistics.mean(bool(ECHO.search(q.strip())) for q in reqs),
                          near_dup=100 * near_dup_share(reqs), words=statistics.median(len(q.split()) for q in reqs),
                          styles=dict(Counter(it["style"] for it in g)))
    written = _jsonl(WRITTEN)
    speed = {c: [x["seconds"] for x in checks if x["checker"] == c and x["seconds"]] for c in checkers}
    wsec = [x["write_seconds"] for x in written if x.get("write_seconds")]
    return dict(its=its, V=V, checkers=checkers, rows=rows, matrix=matrix, n_row=n_row, n_full=len(full),
                est=est, per=per, ci=(boots[25], boots[974]) if boots else None, agree=agree, repro=repro,
                quality=quality, speed=speed, write_seconds=wsec,
                unparseable=sum(x.get("unparseable", False) for x in written), n_written=len(written))


# ---------------------------------------------------------------- report

def cmd_report() -> None:
    a = analyse()
    e = html.escape
    C = a["checkers"]
    med = lambda xs: statistics.median(xs) if xs else None

    cells = []
    for r in a["rows"]:
        tds = []
        for c in C:
            v = a["matrix"][r][c]
            own = r.split(" ·")[0] == c
            tds.append(f'<td class="cell{" own" if own else ""}" style="--a:{0.06 + 0.5 * v / 100:.2f}">{v:.0f}%</td>')
        cells.append(f"<tr><th>{e(r)}</th><td class='muted'>{a['n_row'][r]}</td>{''.join(tds)}</tr>")
    matrix = (f"<table class='mx'><tr><th>written by ↓ · checked by →</th><th>n</th>"
              + "".join(f"<th>{e(c)}</th>" for c in C) + "</tr>" + "".join(cells) + "</table>")

    if a["est"] is None:
        selfp = "<p class='muted'>Needs at least two checkers that are also writers (the cloud ones run after the daily quota resets).</p>"
    else:
        lo, hi = a["ci"]
        selfp = (f"<p class='big'>{100 * a['est']:+.0f} points <span class='muted'>(95% CI {100 * lo:+.0f} to "
                 f"{100 * hi:+.0f})</span></p><p>Per model: "
                 + ", ".join(f"{e(c)} {100 * v:+.0f}" for c, v in a["per"].items()) + "</p>")

    agree = "".join(f"<tr><td>{e(x['a'])} vs {e(x['b'])}</td><td>{x['n']}</td><td>{x['same']:.0f}%</td>"
                    f"<td>{x['kappa']:.2f}</td></tr>" for x in a["agree"])
    repro = "".join(f"<tr><td>{e(c)}: stored verdict vs re-check now</td><td>{n}</td><td>{v:.0f}%</td><td></td></tr>"
                    for c, (v, n) in a["repro"].items())

    q = "".join(f"<tr><th>{e(r)}</th><td>{x['n']}</td><td>{x['banned']:.0f}%</td><td>{x['echo']:.0f}%</td>"
                f"<td>{x['near_dup']:.0f}%</td><td>{x['words']:.0f}</td></tr>" for r, x in a["quality"].items())

    sp = [f"<li>{e(c)} check: median {med(v):.0f} s ({len(v)} timed)</li>" for c, v in a["speed"].items() if v]
    if a["write_seconds"]:
        w = med(a["write_seconds"])
        chk = med(a["speed"].get("gpt-oss-20b", [])) or 0
        sp.append(f"<li>gpt-oss-20b write: median {w:.0f} s ({len(a['write_seconds'])} timed); "
                  f"unparseable {a['unparseable']}/{a['n_written']}</li>")
        sp.append(f"<li>5,000 edits, written and self-checked locally: about {5000 * (w + chk) / 3600:.0f} h "
                  f"(measured while the render job was running)</li>")

    new = [it for it in a["its"] if it["origin"] == "new"]
    cards = []
    for it in new:
        vs = " · ".join(f"{e(c)}: <b>{e(a['V'].get((it['key'], c), '–'))}</b>" for c in C)
        cards.append(f"<div class='ex'><div class='kind'>{e(it['style'])} · {e(it['source'])}</div>"
                     f"<p class='req'>“{e(it['request'])}”</p>"
                     f"<div class='cols'><pre>{e(it['edit'])}</pre><pre>{e(it['effect'])}</pre></div>"
                     f"<p class='small muted'>{e(it['explanation'])}</p><p class='small'>{vs}</p></div>")

    page = f"""<!doctype html><meta charset="utf-8"><title>Checker Agreement</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root {{ --bg:#fcfcfb; --ink:#0b0b0b; --muted:#52514e; --line:#e4e3df; --soft:#f3f2ee; --acc:42,120,214; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#161615; --ink:#ecebe8; --muted:#a3a29d; --line:#33322f; --soft:#22211f; --acc:96,160,240; }} }}
body {{ background:var(--bg); color:var(--ink); font:15px/1.5 -apple-system,system-ui,sans-serif; max-width:980px; margin:0 auto; padding:24px 16px 60px; }}
table {{ border-collapse:collapse; margin:8px 0 16px; font-size:13.5px; font-variant-numeric:tabular-nums; }}
th, td {{ border-bottom:1px solid var(--line); padding:5px 10px; text-align:left; }} th {{ color:var(--muted); font-weight:600; }}
.cell {{ background:rgba(var(--acc),var(--a)); text-align:right; min-width:90px; }} .own {{ outline:2px solid var(--ink); outline-offset:-2px; font-weight:650; }}
.muted {{ color:var(--muted); }} .small {{ font-size:13px; }} .big {{ font-size:26px; font-weight:650; margin:4px 0; }}
.ex {{ border:1px solid var(--line); border-radius:8px; padding:10px 12px; margin:10px 0; }}
.kind {{ font-size:11px; font-weight:600; color:var(--muted); text-transform:uppercase; letter-spacing:.03em; }}
.req {{ margin:4px 0; font-size:16px; }} .cols {{ display:grid; grid-template-columns:1fr 1fr; gap:10px; }}
pre {{ background:var(--soft); border-radius:6px; padding:6px 8px; font-size:12px; white-space:pre-wrap; margin:4px 0; }}
@media (max-width:640px) {{ .cols {{ grid-template-columns:1fr; }} table {{ display:block; overflow-x:auto; }} }}
</style>
<h1>Checker Agreement</h1>
<p>Each request is translated into measurable changes by a <b>checker</b> model; code then compares those with the
edit's measured audio. The pipeline uses the <b>writer</b> as its own checker. Here every checker reads the same
requests. Cells = share judged a full match. Outlined cells: the checker is the model that wrote the requests.</p>
<h2>Match rate: writer × checker</h2>{matrix}
<p class="muted small">{a['n_full']} requests checked by every checker so far.</p>
<h2>Self-preference</h2>
<p class="muted small">How much more a model passes its own requests than the other checkers do, minus the same gap on
other models' requests. 0 = no self-bias. Bootstrap 95% interval over requests.</p>{selfp}
<h2>Do checkers agree?</h2>
<table><tr><th>pair</th><th>n</th><th>same verdict</th><th>kappa</th></tr>{agree}{repro}</table>
<p class="muted small">The last rows are the same model run again: its disagreement is the noise floor.</p>
<h2>Writer quality</h2>
<table><tr><th>writer</th><th>n</th><th>banned words</th><th>echoes prompt example</th><th>near-duplicates</th>
<th>median words</th></tr>{q}</table>
<p class="muted small">Echo = phrases from the writing prompt's own style examples (“80s”, “cut through the mix”,
“boxy”, “make it brighter”). Near-duplicate = word overlap ≥ 60% with another request by the same writer.</p>
<h2>Speed on this Mac</h2><ul>{''.join(sp) or '<li>no timed local calls yet</li>'}</ul>
<h2>Requests written on this Mac (gpt-oss:20b)</h2>{''.join(cards) or '<p class="muted">none yet</p>'}
"""
    (OUT / "index.html").write_text(page)
    print(f"wrote {OUT / 'index.html'}  ({a['n_full']} fully checked, checkers: {', '.join(C)})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--per-writer", type=int, default=40)
    s.add_argument("--seed", type=int, default=0)
    w = sub.add_parser("write")
    w.add_argument("--model", default="ollama:gpt-oss:20b")
    w.add_argument("--n", type=int, default=20)
    w.add_argument("--run", default="train_v2")
    w.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("check")
    c.add_argument("checker")
    c.add_argument("--limit", type=int)
    sub.add_parser("report")
    a = ap.parse_args()
    if a.cmd == "sample":
        cmd_sample(a.per_writer, a.seed)
    elif a.cmd == "write":
        cmd_write(a.model, a.n, a.run, a.seed)
    elif a.cmd == "check":
        cmd_check(a.checker, a.limit)
    else:
        cmd_report()


if __name__ == "__main__":
    main()
