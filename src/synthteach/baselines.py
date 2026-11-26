"""Text-only baselines (CLAUDE.md §9) and their evaluation.

    PYTHONPATH=src .venv/bin/python -m synthteach.baselines             # val_v1 + 5-fold CV over the train runs
    PYTHONPATH=src .venv/bin/python -m synthteach.baselines --train train_v2 --val val_v2

Methods (all see only the request text and the patch; none hears audio):
    keyword    each training request's words are linked to its edit's main change, as (knob, direction), the
               knob generalized over slot / oscillator / filter / LFO numbers ("filter* cutoff, up"). New request:
               every known word (seen >= 2 times) votes for its most frequent change; the most votes win.
               "less bright", "too muddy" etc. also count as one word. Applied to the patch on the first matching
               knob that is active and not at its limit (the patch state), by the change's typical step (median
               in training), kept inside real presets' 5-95 % range. No known word -> no prediction (= wrong).
    keyword, no patch   the same vote applied blindly: the training knob as written, no active/limit check.
    majority   always the most common training change (with the state check): the floor.
    gold       the dataset's own edit, re-rendered: the ceiling, and a check of the evaluator (~100 % expected).

Writes data/baselines/: results.json, rows_<method>_<split>.jsonl, index.html (tables + error analysis),
request_by_method.png.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from .cochange import RANGES_FILE, load_ranges
from .evaluate import METRICS, OUT, Scorer, by, load_examples, main_change, summarize
from .knobs import KNOBS, PatchState

STOP = set("""a an the and or but if so to of in on at for with from by as is are was were be been being it its it's
this that these those there here i i'm i'd i'll me my we we're our us you you're your he she they them their what
which who how why when where can could would should will may might must do does did have has had just please like
kind sort bit lot little some any into than then also very really quite make makes making made want wanted need needs
get gets give let lets sound sounds sounding synth patch tone bass lead pad pluck keys key note notes one way
something thing feel feels right now still even""".split())
MODIFIERS = {"more", "less", "too", "not", "no", "much", "way", "bit", "lot", "little"}
MIN_COUNT = 2  # a word must occur in at least this many training requests to vote

_GEN = [(re.compile(r"^fx_[asg]\d_"), "fx_*_"), (re.compile(r"s?lfo\d"), "lfo*"), (re.compile(r"osc\d"), "osc*"),
        (re.compile(r"level_o\d"), "level_o*"), (re.compile(r"filter\d"), "filter*"),
        (re.compile(r"send_fx_\d"), "send_fx_*")]


def generalize(p: str) -> str:
    for rx, rep in _GEN:
        p = rx.sub(rep, p)
    return p


CONCRETE: dict[str, list[str]] = defaultdict(list)
for _p in KNOBS:
    CONCRETE[generalize(_p)].append(_p)


def tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())
    out = {w for w in words if w not in STOP and w not in MODIFIERS and len(w) > 2}
    out |= {f"{a}_{b}" for a, b in zip(words, words[1:]) if a in MODIFIERS and b not in STOP and b not in MODIFIERS}
    return out


Label = tuple[str, str]  # (generalized knob, "up" | "down")


class Keyword:
    def __init__(self, train: list[dict], ranges: dict[str, tuple[float, float]], use_state: bool = True):
        self.use_state, self.ranges = use_state, ranges
        self.word: dict[str, Counter] = defaultdict(Counter)
        self.label_n: Counter = Counter()
        self.concrete_n: Counter = Counter()
        steps: dict[Label, list[float]] = defaultdict(list)
        for r in train:
            m = main_change(r)
            lab = (generalize(m["param"]), m["direction"])
            self.label_n[lab] += 1
            self.concrete_n[m["param"]] += 1
            k = KNOBS[m["param"]]
            steps[lab].append(abs(m["new"] - m["old"]) / ((k.hi - k.lo) or 1))
            for w in tokens(r["request"]):
                self.word[w][lab] += 1
        self.step = {lab: statistics.median(v) for lab, v in steps.items()}

    def ranking(self, request: str) -> list[Label]:
        votes: Counter = Counter()
        mass: Counter = Counter()
        for w in tokens(request):
            c = self.word.get(w)
            if not c or sum(c.values()) < MIN_COUNT:
                continue
            top = max(c, key=lambda lab: (c[lab], self.label_n[lab]))
            votes[top] += 1
            mass.update(c)
        return sorted(mass, key=lambda lab: (votes[lab], mass[lab], self.label_n[lab]), reverse=True)

    def realize(self, lab: Label, st: PatchState) -> list[tuple[str, float]] | None:
        gp, direction = lab
        sign = 1 if direction == "up" else -1
        cands = sorted(CONCRETE[gp], key=lambda p: (-self.concrete_n[p], p))
        for p in cands if self.use_state else cands[:1]:
            k = KNOBS[p]
            if self.use_state and not st.active.get(p):
                continue
            step = self.step[lab] * (k.hi - k.lo)
            old = st.v(p)
            lo, hi = self.ranges.get(p, (k.lo, k.hi)) if self.use_state else (k.lo, k.hi)
            new = min(max(old + sign * step, min(lo, old)), max(hi, old))
            if k.is_int:
                new = float(round(new))
            if self.use_state and abs(new - old) < 0.5 * step:  # already at its limit in that direction
                continue
            return [(p, new)]
        return None

    def predict(self, rec: dict, st: PatchState) -> list[tuple[str, float]] | None:
        for lab in self.ranking(rec["request"]):
            out = self.realize(lab, st)
            if out:
                return out
        return None


class Majority(Keyword):
    def predict(self, rec: dict, st: PatchState) -> list[tuple[str, float]] | None:
        for lab, _ in self.label_n.most_common():
            out = self.realize(lab, st)
            if out:
                return out
        return None


def gold(rec: dict) -> list[tuple[str, float]]:
    return [(c["param"], c["new"]) for c in rec["changes"]]


METHODS = {"majority": lambda tr, rg: Majority(tr, rg),
           "keyword": lambda tr, rg: Keyword(tr, rg),
           "keyword, no patch": lambda tr, rg: Keyword(tr, rg, use_state=False)}


def fold_of(rec: dict, k: int) -> int:
    return int(hashlib.sha1(rec["patch_id"].encode()).hexdigest(), 16) % k


def run_split(train: list[dict], test: list[dict], scorer: Scorer, ranges) -> dict[str, list[dict]]:
    rows: dict[str, list[dict]] = {}
    models = {name: make(train, ranges) for name, make in METHODS.items()}
    for name, m in models.items():
        rows[name] = [scorer.score(r, m.predict(r, scorer.patch(r)[1])) for r in test]
    rows["gold (ceiling)"] = [scorer.score(r, gold(r)) for r in test]
    if "keyword" in models:  # for the error analysis: did the right change get votes at all?
        kw = models["keyword"]
        for row, r in zip(rows["keyword"], test):
            m = main_change(r)
            rank = kw.ranking(r["request"])
            lab = (generalize(m["param"]), m["direction"])
            row["gold_label_rank"] = rank.index(lab) + 1 if lab in rank else None
            row["seen_label"] = kw.label_n[lab] > 0
            row["voters"] = sorted(w for w in tokens(r["request"]) if sum(kw.word.get(w, {}).values()) >= MIN_COUNT)
    return rows


def cross_validate(data: list[dict], k: int, scorer: Scorer, ranges) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for f in range(k):
        tr = [r for r in data if fold_of(r, k) != f]
        te = [r for r in data if fold_of(r, k) == f]
        for name, rows in run_split(tr, te, scorer, ranges).items():
            out[name] += rows
        print(f"  fold {f + 1}/{k}: {len(te)} examples ({scorer.renders} renders so far)", flush=True)
    return dict(out)


# ------------------------------------------------------------------ error analysis + report
def error_kind(row: dict) -> str:
    if row["request"]:
        return "ok: request satisfied"
    if not row["valid"]:
        return "no known word" if row["why"] == "no prediction" else "invalid output"
    if not row.get("heard"):
        return "edit inaudible"
    if not row["family"]:
        return "wrong family of knob"
    if not row["knob"]:
        return "right family, other knob or direction"
    return "right knob, request still not met"


def _pct(v: float) -> str:
    return "—" if v != v else f"{v:.0f}%"


def table(results: dict[str, list[dict]]) -> str:
    head = "".join(f"<th>{h}</th>" for h in ["Method", "Request ✓", "Effect ✓", "≈ amount", "Knob ✓", "Family ✓",
                                             "Valid", "Side effects"])
    body = ""
    for name, rows in results.items():
        s = summarize(rows)
        body += (f"<tr><td>{html.escape(name)}</td><td><b>{_pct(s['request'])}</b></td><td>{_pct(s['effect'])}</td>"
                 f"<td>{_pct(s['amount'])}</td><td>{_pct(s['knob'])}</td><td>{_pct(s['family'])}</td>"
                 f"<td>{_pct(s['valid'])}</td><td>{s['side']:.1f}</td></tr>")
    return f"<table><tr>{head}</tr>{body}</table>"


def breakdown(results: dict[str, list[dict]], key: str, title: str) -> str:
    names = [n for n in results if not n.startswith("gold")]
    groups = sorted({r[key] for rows in results.values() for r in rows})
    head = f"<th>{title}</th><th>n</th>" + "".join(f"<th>{html.escape(n)}</th>" for n in names)
    body = ""
    for g in groups:
        cells = [by(results[n], key).get(g, (float("nan"), 0)) for n in names]
        body += f"<tr><td>{html.escape(str(g))}</td><td>{cells[0][1]}</td>" + "".join(
            f"<td>{_pct(c[0])}</td>" for c in cells) + "</tr>"
    return f"<table><tr>{head}</tr>{body}</table>"


def chart(results: dict[str, dict[str, list[dict]]], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(next(iter(results.values())))
    fig, axes = plt.subplots(1, len(results), figsize=(3.6 * len(results), 2.4), dpi=130, sharey=True)
    axes = axes if len(results) > 1 else [axes]
    for ax, (split, res) in zip(axes, results.items()):
        vals = [summarize(res[n])["request"] for n in names]
        y = range(len(names))[::-1]
        ax.barh(list(y), vals, color=["#b4b2a9" if n.startswith("gold") else "#2a78d6" for n in names], height=0.6)
        for yi, v in zip(y, vals):
            ax.text(v + 1.5, yi, f"{v:.0f}%", va="center", fontsize=8, color="#0b0b0b")
        ax.set_yticks(list(y), names, fontsize=8.5, color="#52514e")
        ax.set_xlim(0, 115)
        ax.set_facecolor("#fcfcfb")
        ax.set_title(f"{split} (n={len(res[names[0]])})", fontsize=9, color="#0b0b0b", loc="left")
        ax.set_xlabel("requests satisfied (rendered + measured)", fontsize=8, color="#52514e")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color("#e4e3df")
        ax.tick_params(colors="#52514e", labelsize=8)
    fig.patch.set_facecolor("#fcfcfb")
    fig.tight_layout()
    fig.savefig(path, facecolor="#fcfcfb")
    plt.close(fig)


def examples_html(rows: list[dict], n: int = 14) -> str:
    out = []
    for r in rows[:n]:
        parts = ", ".join(f"{p[0]} ({p[1]}): {p[2]}" for p in r["parts"])
        out.append(f"""<div class="ex"><div class="kind">{html.escape(error_kind(r))}</div>
<div class="req">“{html.escape(r['request_text'])}”</div>
<div class="small muted">{html.escape(r['patch'])} · {html.escape(r['category'])} · {html.escape(r['style'])} ·
voters: {html.escape(', '.join(r.get('voters', [])) or 'none')} · right change ranked {r.get('gold_label_rank') or 'not voted'}</div>
<div class="cols"><div><b>gold</b><pre>{html.escape(r['gold'])}</pre></div>
<div><b>keyword</b><pre>{html.escape(r.get('pred_human', r['why']))}</pre></div></div>
<div class="small">check: {html.escape(parts or '—')}</div></div>""")
    return "".join(out)


def report(results: dict[str, dict[str, list[dict]]], out: Path) -> Path:
    chart(results, out / "request_by_method.png")
    sec = []
    for split, res in results.items():
        kw = res["keyword"]
        kinds = Counter(error_kind(r) for r in kw)
        kinds_html = "".join(f"<tr><td>{html.escape(k)}</td><td>{v}</td><td>{100 * v / len(kw):.0f}%</td></tr>"
                             for k, v in kinds.most_common())
        ranks = Counter(min(r["gold_label_rank"], 4) if r.get("gold_label_rank") else 0 for r in kw)
        unseen = sum(not r["seen_label"] for r in kw)
        fails = [r for r in kw if not r["request"]]
        sec.append(f"""<h2>{html.escape(split)}</h2>{table(res)}
<h3>Request ✓ by gold edit family</h3>{breakdown(res, 'gold_family', 'family')}
<h3>Request ✓ by request style</h3>{breakdown(res, 'style', 'style')}
<h3>Request ✓ by edit source</h3>{breakdown(res, 'source', 'source')}
<h3>Keyword baseline: where it fails</h3><table><tr><th>outcome</th><th>n</th><th>share</th></tr>{kinds_html}</table>
<p class="small muted">Gold change (knob, direction) ranked 1st by the vote: {ranks[1]}, 2nd: {ranks[2]}, 3rd: {ranks[3]},
lower: {ranks[4]}, not voted at all: {ranks[0]}; never seen in training: {unseen} of {len(kw)}.</p>
<h3>Keyword failures (first {min(14, len(fails))})</h3>{examples_html(fails)}""")
    page = out / "index.html"
    page.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Baseline Results</title>
<style>
:root {{ color-scheme: light; }} body {{ background:#fcfcfb; color:#0b0b0b; font:15px/1.5 -apple-system,system-ui,sans-serif;
  max-width: 980px; margin: 0 auto; padding: 24px 16px 60px; }}
table {{ border-collapse: collapse; margin: 8px 0 16px; font-size: 13.5px; font-variant-numeric: tabular-nums; }}
th, td {{ border-bottom: 1px solid #e4e3df; padding: 4px 10px; text-align: left; }} th {{ color:#52514e; font-weight:600; }}
.muted {{ color:#52514e; }} .small {{ font-size: 13px; }} img {{ max-width: 100%; }}
.ex {{ border:1px solid #e4e3df; border-radius:8px; padding:10px 12px; margin:10px 0; }}
.kind {{ font-size:11px; font-weight:600; color:#a4431b; text-transform: uppercase; letter-spacing: .03em; }}
.req {{ margin: 4px 0; }} .cols {{ display:grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
pre {{ background:#f3f2ee; border-radius:6px; padding:6px 8px; font-size:12px; white-space:pre-wrap; margin:4px 0; }}
@media (max-width: 640px) {{ .cols {{ grid-template-columns: 1fr; }} table {{ display:block; overflow-x:auto; }} }}
</style>
<h1>Baseline Results</h1>
<p class="muted">Text-only baselines on the synthetic dataset. <b>Request ✓</b> (main metric): the predicted edit is
rendered with Surge, measured, and every main measurable part of the request (the same parts that admitted the
example to the dataset) moves the asked way by at least its audibility threshold. <b>Effect ✓</b>: the gold edit's
strongest audible change also happens (same feature and direction); <b>≈ amount</b>: within 0.5–2× of it.
<b>Knob ✓</b>: gold main knob moved the same way. <b>Family ✓</b>: same knob family. <b>Side effects</b>: audible
changes the gold edit did not make (mean count). CV = 5 folds split by patch.</p>
<p class="muted small">Before and after are both re-measured with the current feature code. The gold edit's own score
is the ceiling: below 100 % means some dataset labels no longer pass with today's measurements (feature code changed
after they were made, or they sat near a threshold) or are out of today's knob ranges -- re-measure those runs before
training. The validation set is small (± ~15 points); CV over the training runs is the more reliable number.</p>
<img src="request_by_method.png" alt="Requests satisfied per method">
{''.join(sec)}</html>""")
    return page


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", default=["train_v1", "pilot_v3", "pilot_v4"])
    ap.add_argument("--val", nargs="+", default=["val_v1"])
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args(argv)
    ranges = load_ranges() if RANGES_FILE.exists() else {}
    train, val = load_examples(a.train), load_examples(a.val)
    assert not {r["patch_id"] for r in train} & {r["patch_id"] for r in val}, "train and val share patches"
    scorer = Scorer()
    print(f"train {len(train)} examples, val {len(val)}")
    results = {f"validation ({', '.join(a.val)})": run_split(train, val, scorer, ranges)}
    print(f"  validation done ({scorer.renders} renders)", flush=True)
    if a.folds > 1:
        results[f"train, {a.folds}-fold CV by patch"] = cross_validate(train, a.folds, scorer, ranges)
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {split: {name: summarize(rows) for name, rows in res.items()} for split, res in results.items()}
    (OUT / "results.json").write_text(json.dumps(summary, indent=1))
    for split, res in results.items():
        tag = "val" if split.startswith("validation") else "cv"
        for name, rows in res.items():
            safe = re.sub(r"[^a-z]+", "_", name.lower()).strip("_")
            (OUT / f"rows_{safe}_{tag}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for split, s in summary.items():
        print(f"\n{split}")
        print(f"  {'method':22} " + " ".join(f"{m:>8}" for m in METRICS + ['side']))
        for name, v in s.items():
            print(f"  {name:22} " + " ".join(f"{v[m]:8.0f}" for m in METRICS) + f" {v['side']:8.1f}")
    print(report(results, OUT))


if __name__ == "__main__":
    main()
