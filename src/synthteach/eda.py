"""EDA of the patch corpus and the generated dataset (CLAUDE.md §8; course: Dataset & EDA section).

    PYTHONPATH=src .venv/bin/python -m synthteach.eda

Writes data/eda/dataset/: one PNG per chart (for the slides) and index.html (the report).
Dataset = train runs (train_v1, pilot_v3, pilot_v4) + validation run (val_v1). pilot_v2 is excluded: it repeats
train_v1's first patches with the same edits. Examples are keyed by (run, id).
"""
from __future__ import annotations

import base64
import collections
import html
import io
import json
import re
from pathlib import Path

import numpy as np

from . import features as F

OUT = Path("data/eda/dataset")
TRAIN_RUNS = ["train_v1", "pilot_v3", "pilot_v4"]
VAL_RUNS = ["val_v1"]
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#b4b2a9"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
STOP = set("""a an the and or but so to of in on at for with from by as is are be been it its this that these those
i me my we our you your he she they them their make makes made want need needs would could can just more less
bit lot little much very really too so like into than then there here when while also some any all not no do does
get gets got sound sounds sounding feel feels have has had what which who how why way kind sort one something
up down out over back away still keep let please be it's i'm i'd don't doesn't isn't can't
notes note keys key after before instead off hold holding mix through start synth sound bass lead pad pluck pads leads
plucks track tone patch play playing hit hits each every time right now even give add bring sits sit""".split())  # generic


def load(runs: list[str]) -> list[dict]:
    out = []
    for run in runs:
        p = Path("data/runs") / run / "examples.jsonl"
        if p.exists():
            for r in map(json.loads, p.open()):
                r["_run"] = run
                out.append(r)
    return out


# ------------------------------------------------------------------ charts
def _fig(w=7.2, h=3.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(w, h), dpi=120)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8.5)
    ax.grid(True, axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    return fig, ax


def _save(fig, name: str) -> str:
    import matplotlib.pyplot as plt
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", facecolor=SURFACE)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=SURFACE)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def hbar(items: list[tuple[str, float]], name: str, xlabel: str, fmt="{:.0f}", color=BLUE, h=None) -> str:
    fig, ax = _fig(h=h or max(1.6, 0.26 * len(items) + 0.7))
    labels = [k for k, _ in items][::-1]
    vals = [v for _, v in items][::-1]
    ax.barh(labels, vals, color=color, height=0.62)
    for i, v in enumerate(vals):
        ax.text(v, i, " " + fmt.format(v), va="center", fontsize=8, color=INK2)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.tick_params(axis="y", colors=INK)
    ax.margins(x=0.12)
    return _save(fig, name)


def diverging(rows: list[tuple[str, int, int]], name: str) -> str:
    """rows: (feature, n_down, n_up)."""
    fig, ax = _fig(h=max(2.0, 0.25 * len(rows) + 0.9))
    labels = [r[0] for r in rows][::-1]
    down = [-r[1] for r in rows][::-1]
    up = [r[2] for r in rows][::-1]
    ax.barh(labels, down, color=ORANGE, height=0.62, label="went down")
    ax.barh(labels, up, color=BLUE, height=0.62, label="went up")
    for i, (d, u) in enumerate(zip(down, up)):
        if d:
            ax.text(d, i, f"{-d} ", va="center", ha="right", fontsize=8, color=INK2)
        if u:
            ax.text(u, i, f" {u}", va="center", fontsize=8, color=INK2)
    ax.axvline(0, color=INK2, lw=0.8)
    lim = max(max(up, default=1), max([-d for d in down], default=1)) * 1.25
    ax.set_xlim(-lim, lim)
    ax.set_xticks([])
    ax.tick_params(axis="y", colors=INK)
    leg = ax.legend(fontsize=8, frameon=False, loc="lower right")
    for t in leg.get_texts():
        t.set_color(INK)
    ax.set_xlabel("training examples whose biggest measured change is this feature", color=INK2, fontsize=9)
    return _save(fig, name)


def hist(values: list[float], name: str, xlabel: str, bins) -> str:
    fig, ax = _fig(h=2.6)
    ax.grid(True, axis="y", color=GRID, lw=0.6)
    ax.grid(False, axis="x")
    ax.hist(values, bins=bins, color=BLUE, rwidth=0.88)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel("examples", color=INK2, fontsize=9)
    return _save(fig, name)


# ------------------------------------------------------------------ analysis
def build() -> Path:
    train, val = load(TRAIN_RUNS), load(VAL_RUNS)
    allr = train + val
    # in the dataset = kept, has a request, and that request passed the check (robust to runs mid-remeasure)
    sft = lambda rs: [r for r in rs if r["kept"] and r.get("request") and r.get("check") == "match"]
    tr_sft, va_sft = sft(train), sft(val)
    every_sft = tr_sft + va_sft
    e = html.escape
    imgs, notes = {}, []

    # 1. funnel
    n = len(allr)
    aud = [r for r in allr if r["audible"] and r["audible"] != ["loudness"]]
    strong = [r for r in allr if r.get("drop_reason") not in ("inaudible", "level_only", "too_weak")]
    written = [r for r in allr if r.get("request")]
    passed = [r for r in written if r.get("check") == "match"]
    funnel = [("edits generated", n), ("audible change", len(aud)), ("clearly audible (≥3× threshold)", len(strong)),
              ("request written by LLM", len(written)), ("request passes the check", len(passed)),
              ("in training/validation set", len(every_sft))]
    imgs["funnel"] = hbar(funnel, "funnel", "edits")
    drops = collections.Counter(r["drop_reason"] for r in allr if not r["kept"])
    names = {"too_weak": "too weak (<3× threshold)", "inaudible": "inaudible", "level_only": "volume only",
             "request_mismatch": "request contradicts audio", "request_partly": "request only partly matches",
             "llm_quota": "waiting for LLM quota", "banned_words": "technical words in request",
             "llm_unparseable": "LLM answer unparseable"}
    imgs["drops"] = hbar([(names.get(k, k), v) for k, v in drops.most_common()], "drops", "dropped edits", color=GRAY)

    # 2. composition of the dataset
    def counts(rs, key, labels=None):
        c = collections.Counter(labels(r) if labels else r.get(key, "") for r in rs)
        return c.most_common()
    imgs["category"] = hbar(counts(every_sft, "category"), "by_category", "examples")
    src_name = {"pair": "preset pair", "move": "PCA move", "random": "random knob", "lfo": "new LFO routing",
                "transplant": "module transplant"}
    imgs["source"] = hbar([(src_name.get(k, k), v) for k, v in counts(every_sft, "source")], "by_source", "examples")
    imgs["family"] = hbar(counts(every_sft, "family"), "by_family", "examples (family of the first changed knob)")

    # pass rates
    def rate_table(key, rs, label=lambda k: k):
        g = collections.defaultdict(lambda: [0, 0])
        for r in rs:
            g[r.get(key) or "-"][0] += 1
            g[r.get(key) or "-"][1] += r.get("check") == "match"
        return "".join(f"<tr><td>{e(label(k))}</td><td>{a}</td><td>{b}</td><td>{b / a:.0%}</td></tr>"
                       for k, (a, b) in sorted(g.items(), key=lambda kv: -kv[1][0]))
    writer = lambda k: k.split(":")[-1].split("/")[-1]
    rates = {"style": rate_table("style", written), "source": rate_table("source", written, lambda k: src_name.get(k, k)),
             "family": rate_table("family", written), "writer": rate_table("llm", written, writer)}

    # 3. requests: styles, lengths, duplicates, vocabulary
    imgs["style"] = hbar(counts(every_sft, "style"), "by_style", "examples")
    words = [len(r["request"].split()) for r in every_sft]
    imgs["length"] = hist(words, "request_length", "words per request", bins=range(0, 46, 3))
    expl = [len(r.get("explanation", "").split()) for r in every_sft]
    norm = lambda s: re.sub(r"[^a-z ]", "", s.lower()).strip()
    dup_exact = sum(c - 1 for c in collections.Counter(norm(r["request"]) for r in every_sft).values() if c > 1)
    openers = collections.Counter(" ".join(norm(r["request"]).split()[:3]) for r in every_sft)
    toks = collections.Counter(w for r in every_sft for w in re.findall(r"[a-z][a-z'-]+", r["request"].lower())
                               if w not in STOP and len(w) > 2)
    distinct = len({w for r in every_sft for w in re.findall(r"[a-z][a-z'-]+", r["request"].lower())})
    imgs["words"] = hbar(toks.most_common(25), "top_words", "word count in requests (instrument names and generic words removed)")

    # 4. measured effects: main effect per kept example, by direction
    main = collections.Counter()
    for r in every_sft:
        heard = [k for k in r["audible"] if k != "loudness"] or r["audible"]
        if heard:
            k = heard[0]
            main[(k, 1 if r["delta"][k] > 0 else -1)] += 1
    feats = sorted({k for k, _ in main}, key=lambda k: -(main[(k, 1)] + main[(k, -1)]))
    imgs["features"] = diverging([(k, main[(k, -1)], main[(k, 1)]) for k in feats], "main_effect")
    any_heard = collections.Counter(k for r in every_sft for k in r["audible"])
    never = [k for k in F.FEATURES if any_heard[k] == 0]
    n_knobs = collections.Counter(len(r["changes"]) for r in every_sft)
    scales = collections.Counter(r.get("scale", 1) for r in every_sft)
    strength = [min(r.get("strength", 0), 30) for r in every_sft]
    imgs["strength"] = hist(strength, "edit_strength", "edit strength (biggest change ÷ its audible threshold, capped at 30)",
                            bins=range(0, 32, 2))

    # 5. corpus (patch table)
    corpus_html = ""
    try:
        from .patch_table import load_table
        df = load_table()
        split = df.split.value_counts().to_dict()
        cats = df.category.value_counts()
        imgs["corpus"] = hbar([(k, int(v)) for k, v in cats.head(20).items()], "corpus_categories",
                              "patches (Surge factory + 3rd party, after exclusions)")
        corpus_html = (f"<p>{len(df):,} patches after excluding templates, tutorials, MPE, splits, vocoder, drums, "
                       f"rhythms and sequences; split by patch: train {split.get('train', 0):,}, val {split.get('val', 0):,}, "
                       f"test {split.get('test', 0):,}. {int(df.scene_b.sum())} use scene B and are skipped (scene A only "
                       f"for now). Pipeline categories so far: Basses, Pads, Leads, Keys, Plucks.</p>")
    except Exception as ex:  # the patch table is optional for this report
        corpus_html = f"<p>(patch table not available: {e(str(ex))})</p>"

    # 6. split integrity
    tp = {r["patch_id"] for r in train}
    vp = {r["patch_id"] for r in val}
    leak = tp & vp

    # 7. examples
    rng = np.random.default_rng(0)
    picks = [every_sft[i] for i in rng.choice(len(every_sft), size=min(6, len(every_sft)), replace=False)] if every_sft else []
    ex_html = "".join(f"""<div class="ex"><div class="muted small">{e(r['_run'])} · {e(r['category'])} · {e(src_name.get(r['source'], r['source']))} · style {e(r.get('style', ''))} · written by {e(writer(r.get('llm', '')))}</div>
<div><b>Input</b> — Request: “{e(r['request'])}” + the patch as text ({len(r['patch_text'].splitlines())} lines)</div>
<div><b>Target</b><pre>{e(r['edit_text'])}</pre>Explanation: {e(r.get('explanation', ''))}</div>
<div class="muted small">Measured: {e(r['effect_words'])}{(' · ratings: ' + e(r['ratings'])) if r.get('ratings') else ''}</div></div>""" for r in picks)

    img = lambda k: f'<img src="data:image/png;base64,{imgs[k]}" alt="{k}">' if k in imgs else ""
    table = lambda rows, head: f'<table><tr>{"".join(f"<th>{h}</th>" for h in head)}</tr>{rows}</table>'
    page = OUT / "index.html"
    page.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Dataset EDA</title>
<style>:root {{ color-scheme: light; }} body {{ background:{SURFACE}; color:{INK}; font:15px/1.55 -apple-system,system-ui,sans-serif;
max-width: 860px; margin: 0 auto; padding: 24px 16px 60px; }} h2 {{ margin-top: 40px; border-bottom: 1px solid {GRID}; padding-bottom: 4px; }}
img {{ width: 100%; height: auto; }} table {{ border-collapse: collapse; font-size: 13px; margin: 8px 0; }}
td, th {{ border-bottom: 1px solid {GRID}; padding: 4px 10px; text-align: left; }} th {{ color: {INK2}; }}
.muted {{ color: {INK2}; }} .small {{ font-size: 12.5px; }} .ex {{ border: 1px solid {GRID}; border-radius: 8px; padding: 10px; margin: 10px 0; font-size: 14px; }}
pre {{ background: #f3f2ee; padding: 6px 8px; border-radius: 6px; font-size: 12.5px; white-space: pre-wrap; margin: 4px 0; }}
.stat {{ display: inline-block; margin: 0 22px 10px 0; }} .stat b {{ font-size: 22px; display: block; }}</style>
<h1>Dataset EDA</h1>
<p class="muted">Snapshot of the generated data (runs: train {', '.join(TRAIN_RUNS)}; validation {', '.join(VAL_RUNS)}).
Re-run <code>python -m synthteach.eda</code> as generation continues.</p>
<div><span class="stat"><b>{len(tr_sft)}</b>training examples</span><span class="stat"><b>{len(va_sft)}</b>validation examples</span>
<span class="stat"><b>{len({r['patch_id'] for r in tr_sft})}</b>training patches</span><span class="stat"><b>{len({r['patch_id'] for r in va_sft})}</b>validation patches</span>
<span class="stat"><b>{len(passed) / max(len(written), 1):.0%}</b>requests passing the check</span></div>
<p>Split integrity: training and validation patches overlap in <b>{len(leak)}</b> patches (split is by patch hash;
test patches are reserved for the human study).</p>

<h2>Patch corpus</h2>{corpus_html}{img('corpus')}

<h2>From edits to examples</h2>
<p>Most losses are before the LLM: edits too weak to hear clearly are enlarged ×2/×4 and dropped if still weak. After
the LLM, the request check removes requests that contradict or only partly match the measured change.</p>
{img('funnel')}{img('drops')}

<h2>What the dataset contains</h2>{img('source')}{img('family')}{img('category')}
<p class="muted small">Knobs per edit: {', '.join(f'{k}: {v}' for k, v in sorted(n_knobs.items()))}.
Enlarged edits: {', '.join(f'×{k:g}: {v}' for k, v in sorted(scales.items()))}.</p>
{img('strength')}

<h2>What changed in the sound</h2>
<p>The biggest measured change of each example (volume excluded), split by direction. Coverage is uneven: envelope
and brightness changes dominate; the up/down balance shows whether inverse edits exist.
Features never audible in any example yet: {e(', '.join(never)) or 'none'}.</p>{img('features')}

<h2>Requests</h2>{img('style')}{img('length')}
<p>Request length: median {int(np.median(words)) if words else 0} words (range {min(words, default=0)}–{max(words, default=0)});
explanation median {int(np.median(expl)) if expl else 0} words. Exact duplicate requests: <b>{dup_exact}</b>.
Distinct words used in requests: <b>{distinct}</b>. Most common openings:
{e('; '.join(f'“{k}…” ×{v}' for k, v in openers.most_common(6)))}.</p>{img('words')}

<h2>Check pass rates</h2>
<p>Share of written requests that match the measurements, by request style, edit source, knob family and writer model.</p>
<h3>By style</h3>{table(rates['style'], ['style', 'written', 'passed', 'rate'])}
<h3>By edit source</h3>{table(rates['source'], ['source', 'written', 'passed', 'rate'])}
<h3>By knob family</h3>{table(rates['family'], ['family', 'written', 'passed', 'rate'])}
<h3>By writer model</h3>{table(rates['writer'], ['model', 'written', 'passed', 'rate'])}

<h2>Random examples (input → target)</h2>{ex_html}
</html>""")
    print(f"{len(tr_sft)} train / {len(va_sft)} val examples -> {page}")
    return page


if __name__ == "__main__":
    build()
