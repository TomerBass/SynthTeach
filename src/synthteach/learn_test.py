"""Learning test (2026-11-24): does a small LoRA-tuned model learn from the synthetic data, before we spend weeks
of free LLM quota labelling more of it?

A small instruction model (Qwen2.5-1.5B-Instruct + LoRA) is trained on growing subsets (60 / 120 / all) of the
finished train examples and predicts the validation edits. Training runs on a free Colab T4 (colab_train.py,
embedded in a notebook; on the Mac's GPU it needed ~90 s per step and filled the RAM). The predictions are scored
here with evaluate.Scorer (Surge renders) -- the same metrics as the baselines -- next to the keyword baseline
trained on the same subset, so the learning curves compare directly.

Input  = "Request: ...\\n\\n" + the patch text in the CURRENT text.py format (rebuilt from each example's saved
         .fxp, so old and new runs look the same).
Target = the edit lines + "Explanation: ...", in one of two formats:
    raw    the dataset's format, Surge's internal values:   a_env1_release: -5.000 -> -3.180
    units  the same values as the patch text shows them:    a_env1_release: 31 ms -> 110 ms
           (the patch text says "release 31 ms", so with raw values the model must also learn each knob's
           internal scale). Unit outputs are converted back to internal values for scoring.

Pass = beats the keyword baseline and keeps improving as the training set grows.

    PYTHONPATH=src .venv/bin/python -m synthteach.learn_test export        # -> data/learn_test/learn_test_colab.ipynb
    (Colab: upload the notebook, Run all; predictions.json downloads)
    PYTHONPATH=src .venv/bin/python -m synthteach.learn_test score [path]  # default ~/Downloads/predictions.json
Output: data/learn_test/ (learn_data.json.gz, split.json, results.json, rows_<method>.jsonl).
"""
from __future__ import annotations

import argparse
import base64
import gzip
import json
import math
import random
import re
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from .baselines import RANGES_FILE, Keyword, gold, load_ranges
from .evaluate import METRICS, RUNS, Scorer, main_change, parse_edit_text, summarize
from .features import too_quiet
from .knobs import KNOBS, internal_name, model_name
from .text import edit_to_text, patch_to_text

OUT = Path("data/learn_test")
# *_types (2026-11-26): oscillator / filter type switches (edits.TYPE_KINDS)
# *_two (2026-11-30): two-effect requests (two_effect.py), from test 4; val_two is reported as its own column
# train_recipe (2026-12-03): tutorial recipe steps (recipes.py), train only; kept by the recipe's words, so the
# checker's "match" is not required for them (see load_examples)
# train_layer / train_cover (2026-12-07, labelled from Dec 9): a delayed layer or Poly<->Mono voice mode (layers.py),
# and common knobs never trained before (LFO amount -> 0, volume); from test 6, train only (val stays test 5's 660)
TRAIN_RUNS = ["train_v1", "pilot_v3", "pilot_v4", "train_v2", "train_drive", "train_v3", "train_types", "train_two",
              "train_recipe", "train_layer", "train_cover"]
VAL_RUNS = ["val_v1", "val_v2", "val_v3", "val_types", "val_two"]
# Test 2 (2026-11-26): do the new train labels help? (train_v3 = v3 mix, mostly transplant edits like val; test 1 had
# 61% multi-knob train edits but only 11 transplants vs 43/90 in val, and still output 1 knob almost always.) The train order puts the examples
# of test 1 (2026-11-24) first, so n = len(old) is ~test 1's train set and n = all adds the new labels on top.
# Test 3 (2026-11-30): test 2's train examples first instead (n = len(old) = test 2's 948 minus later check drops,
# the run that compares with 2b, so the change is the dead-knob cleanup), then the labels added since (n = all).
# Tests 2 / 2b / 2c used the test-1 split here (2026-11-24/split.json).
# Test 4 (2026-12-03): test 3's split; its val items are reported apart from the new ones (old_val / new_val).
PREV_SPLIT = OUT / "2026-11-30" / "split.json"
# 2026-11-30: val labelling continues (val_v2), so the learning tests keep PREV_SPLIT's val examples; new val
# labels would otherwise change the val set between tests and break the comparisons.
# Test 4: new features + looser checker + two-effect data = a new reference, so val = every val example that
# passes its check now (the old items still appear as the old_val slice). Freeze to test 4's split afterwards.
FREEZE_VAL = False
FORMATS = ["units"]  # test 1: units had lower val loss than raw at every size, same pass rate
# Test 2b (2026-11-28): target lines start with the main change (evaluate.main_change, the knob behind what the
# request asks for), the other knobs follow in stored order. Test 2 used the stored (block) order, where only 36% of
# multi-knob targets started with the main change and LoRA put amp attack first in 73/323 answers (11 asked for it).
MAIN_FIRST = True
# Test 2c (2026-11-29): leave out the target changes that make no audible difference in that patch (dead_knobs.py,
# leave-one-out render). The patch input and the request stay the same; only the target loses those lines.
DROP_DEAD = True
# Test 5 (planned 2026-12-08, Tomer: "in 3 days ... a test to estimate the quality" of the sound-reasoning lines,
# reasoning.py): two runs on the same train examples, the ones that have a usable line so far (they go first in the
# train order): "units" (edit + explanation, as before) and "lines" (the line "Means: ... / Parts: ...", then the
# same edit + explanation). Same val; scored the same way (parse_units skips the line).
# Test 6 (2026-12-10): one run, units only, on every train example (no reasoning lines needed), same 660 val:
# a third point on the units learning curve (test-5 preview n=659, test 5 n=1761).
REASONING_ARM = False
# 2026-12-06: targets name LFO settings by the numbers the patch text shows (lfo1_rate = LFO 1; knobs.model_name)
# instead of the XML's 0-based a_lfo0_rate. Off until learning test 5 (Dec 8) is exported, so it runs on the same
# data as its Dec 6 preview; parse_units reads both forms either way.
MODEL_LFO_NAMES = True  # on from test 6
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SYSTEM = ("You edit Surge XT synth patches. Given a request and the current patch, reply with the knob changes, "
          "one per line as 'param: old -> new', then 'Explanation:' and two sentences on what changed and what "
          "to listen for.")


# ------------------------------------------------------------------ data
OWN_RULE = ("recipe", "layer", "voice")  # = ("recipe",) + pipeline.INTENT_SOURCES


def load_examples(runs: list[str]) -> list[dict]:
    """Like evaluate.load_examples, but skips a half-written last line (train_v2 is still being generated).
    Kept examples whose request passed the checker ("match"); recipe, layer and voice examples by their own rule
    (pipeline.recipe_verdict: the edit's words, dropped only if a main ask moved the opposite way; layer / voice
    also need their own audio check, layers.py)."""
    out = []
    for run in runs:
        if not (RUNS / run / "examples.jsonl").exists():  # a listed run not generated yet
            continue
        for line in (RUNS / run / "examples.jsonl").open():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("kept") and r.get("request") and (r.get("check") == "match" or r.get("source") in OWN_RULE):
                r["_run"] = run
                out.append(r)
    return out


def edit_units(changes: list[dict], lfo_names: bool | None = None) -> str:
    """lfo_names: LFO settings by the numbers the patch text shows (None = MODEL_LFO_NAMES)."""
    name = model_name if (MODEL_LFO_NAMES if lfo_names is None else lfo_names) else (lambda p: p)
    return "\n".join(f"{name(c['param'])}: {KNOBS[c['param']].fmt(c['old'])} -> {KNOBS[c['param']].fmt(c['new'])}"
                      for c in changes)


@lru_cache(maxsize=1)
def _dead() -> dict[str, list[str]]:
    from .dead_knobs import load
    return load()


def ordered(rec: dict) -> list[dict]:
    """The edit's changes, main change first (if MAIN_FIRST), the rest in their stored order; with DROP_DEAD,
    changes that dead_knobs found inaudible in this patch (leave-one-out) are left out (never the main change)."""
    ch = rec["changes"]
    if DROP_DEAD:
        dead = set(_dead().get(_key(rec), []))
        ch = [c for c in ch if c["param"] not in dead]
    if not MAIN_FIRST or len(ch) < 2:
        return ch
    m = main_change(rec)
    return [m] + [c for c in ch if c["param"] != m["param"]]


def make_io(rec: dict, scorer: Scorer, fmt: str) -> tuple[str, str]:
    _, st = scorer.patch(rec)
    inp = f"Request: {rec['request']}\n\n{patch_to_text(st, 'structured')}"
    ch = ordered(rec)
    edit = edit_to_text([(c["param"], c["old"], c["new"]) for c in ch]) if fmt == "raw" else edit_units(ch)
    return inp, f"{edit}\n\nExplanation: {rec['explanation']}"


# ------------------------------------------------------------------ units -> internal values
_NUM = re.compile(r"[-+]?\d+(?:\.\d+)?")
_SCALE = (("khz", 1e3), ("hz", 1.0), ("ms", 1e-3), ("s", 1.0))


def _canon(s: str) -> float | None:
    s = s.strip().lower()
    if "-inf" in s:
        return -math.inf
    m = _NUM.search(s)
    if not m:
        return None
    rest = s[m.end():].strip()
    for unit, scale in _SCALE:
        if rest.startswith(unit):
            return float(m.group()) * scale
    return float(m.group())


@lru_cache(maxsize=None)
def _grid(p: str) -> tuple[np.ndarray, list[str]]:
    k = KNOBS[p]
    vals = np.arange(int(k.lo), int(k.max_valid) + 1, dtype=float) if k.is_int else np.linspace(k.lo, k.hi, 4001)
    return vals, [k.fmt(v) for v in vals]


def from_display(p: str, s: str) -> float | None:
    """Internal value whose display matches s (exact text first, else the nearest number, middle of ties)."""
    vals, shown = _grid(p)
    s = s.strip()
    exact = [v for v, t in zip(vals, shown) if t.lower() == s.lower()]
    if exact:
        return float(np.median(exact))
    want = _canon(s)
    if want is None:
        return None
    nums = np.array([_canon(t) if _canon(t) is not None else np.nan for t in shown])
    if want == -math.inf:
        return float(vals[0])
    d = np.abs(np.where(np.isinf(nums), 1e9, nums) - want)
    if np.all(np.isnan(d)):
        return None
    best = np.nanmin(d)
    return float(np.median(vals[d == best]))


_UNIT_LINE = re.compile(r"^\s*(?:[-*]\s*)?`?([a-z][a-z0-9_]*)`?\s*:\s*(.+?)\s*->\s*(.+?)\s*$", re.M | re.I)


def parse_units(text: str) -> list[tuple[str, float]]:
    out = []
    for m in _UNIT_LINE.finditer(text.split("Explanation:")[0]):
        p = internal_name(m.group(1))  # lfo1_rate -> a_lfo0_rate; XML names pass through
        if p not in KNOBS:
            out.append((p, 0.0))  # unknown knob: validate() rejects it, as for raw outputs
            continue
        v = from_display(p, m.group(3))
        if v is not None:
            out.append((p, v))
    return out


# ------------------------------------------------------------------ export (data + Colab notebook)
def _key(r: dict) -> str:
    return f"{r['_run']}/{r['id']}"  # ids repeat across runs


def split(seed: int = 0) -> tuple[list[dict], list[dict], int, int]:
    """-> train (PREV_SPLIT's examples first, then the new ones; each part shuffled), val, patches dropped, n old."""
    train, val = load_examples(TRAIN_RUNS), load_examples(VAL_RUNS)
    # 2026-12-05: no train edits that leave the sound near-silent or >= 15 dB quieter (features.too_quiet); val is
    # left as is, so its results stay comparable with test 4
    train = [r for r in train if not too_quiet(r["features_before"], r["features_after"])]
    prev_val = set(json.loads(PREV_SPLIT.read_text()).get("val", [])) if PREV_SPLIT.exists() else set()
    if FREEZE_VAL and prev_val:  # same val examples as PREV_SPLIT (those still passing their check)
        val = [r for r in val if _key(r) in prev_val]
    clash = {r["patch_id"] for r in train} & {r["patch_id"] for r in val}
    train = [r for r in train if r["patch_id"] not in clash]
    prev = set(json.loads(PREV_SPLIT.read_text())["train"]) if PREV_SPLIT.exists() else set()
    old, new = [r for r in train if _key(r) in prev], [r for r in train if _key(r) not in prev]
    random.Random(seed).shuffle(old)  # nested subsets: the first n of one fixed order
    random.Random(seed).shuffle(new)
    return old + new, val, len(clash), len(old)


def _notebook(data_b64: str, n_train: int, n_val: int, sizes: list[int], formats: list[str]) -> dict:
    trainer = Path(__file__).with_name("colab_train.py").read_text().split('\nif __name__ == "__main__":')[0]
    md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
    code = lambda s, **meta: {"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [],
                              "source": s}
    return {"nbformat": 4, "nbformat_minor": 0,
            "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                         "kernelspec": {"name": "python3", "display_name": "Python 3"},
                         "language_info": {"name": "python"}},
            "cells": [
                md("# SynthTeach learning test\n\nDoes a small model (Qwen2.5-1.5B-Instruct + LoRA) learn to edit "
                   f"synth patches from the synthetic data? Trains on {n_train} examples (subsets of "
                   f"{' / '.join(str(n) if n else 'all' for n in sizes)}, output format {' + '.join(formats)}) "
                   f"and predicts {n_val} validation edits. Scoring happens on the Mac (it renders with Surge).\n\n"
                   "1. **Runtime → Change runtime type → T4 GPU** (should already be set).\n"
                   f"2. **Runtime → Run all.** About {len(sizes)} hour{'s' if len(sizes) > 1 else ''}; keep this tab open.\n"
                   "3. At the end `predictions.json` downloads (to Downloads); if it does not, click the "
                   "**Download predictions.json** link under the last cell. Tell Claude it is there."),
                code("!pip -q uninstall -y torchao  # Colab's old torchao makes peft refuse to load; not needed here\n"
                     "!pip -q install peft\nimport os\n"
                     "os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'  # less fragmentation\n"
                     "import torch\n"
                     "print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "
                     "'NO GPU: Runtime > Change runtime type > T4 GPU')"),
                code(f"#@title Training data (hidden: {n_train} train + {n_val} val examples)\n"
                     f'DATA = "{data_b64}"', cellView="form"),
                code(trainer),
                code(f"results = run(load_data(DATA), sizes={sizes}, formats={formats})\n"
                     "try:  # Colab: download; Kaggle (run as Save Version): the file is in the version's Output tab\n"
                     "    from google.colab import files\n    files.download('predictions.json')\n"
                     "except Exception as e:\n    print('predictions.json saved in', __import__('os').getcwd())\n"
                     "# backup link with the file inside it: works on Kaggle too, and after the session ends\n"
                     "import base64\nfrom IPython.display import HTML, display\n"
                     "b64 = base64.b64encode(open('predictions.json', 'rb').read()).decode()\n"
                     "display(HTML(f'<a download=\"predictions.json\" href=\"data:application/json;base64,{b64}\" '\n"
                     "             'style=\"font-size:18px\">Download predictions.json</a>'))"),
            ]}


def export(out: Path) -> None:
    from transformers import AutoTokenizer
    train, val, clash, n_old = split()
    # 0 = all. From test 4 (2026-12-01) only the full train set: the gaps between tests are too small for a
    # learning curve to say much; it is measured once, later, when the data has grown.
    sizes, formats, lines = [0], FORMATS, {}
    if REASONING_ARM:  # test 5: the examples with a usable reasoning line first; both runs train on exactly those
        from . import reasoning
        lines = {r["key"]: r["line"] for r in reasoning.load(reasoning.OUT / f"train_v{reasoning.VERSION}.jsonl")
                 if r["usable"]}
        train = [r for r in train if _key(r) in lines] + [r for r in train if _key(r) not in lines]
        sizes, formats = [sum(_key(r) in lines for r in train)], ["units", "lines"]
    scorer = Scorer()

    def row(r):
        inp, raw = make_io(r, scorer, "raw")
        x = dict(key=_key(r), input=inp, raw=raw, units=make_io(r, scorer, "units")[1])
        if _key(r) in lines:  # no "->" in the line, so the scorer can never read it as a knob change
            x["lines"] = lines[_key(r)].replace("->", "to") + "\n\n" + x["units"]
        return x
    data = dict(model=MODEL, system=SYSTEM, train=[row(r) for r in train], val=[row(r) for r in val],
                export=dict(date=time.strftime("%Y-%m-%d %H:%M"), train_runs=TRAIN_RUNS, val_runs=VAL_RUNS,
                            main_first=MAIN_FIRST, drop_dead=DROP_DEAD, reasoning_lines=len(lines)))
    out.mkdir(parents=True, exist_ok=True)
    blob = gzip.compress(json.dumps(data).encode())
    (out / "learn_data.json.gz").write_bytes(blob)
    (out / "split.json").write_text(json.dumps({"train": [x["key"] for x in data["train"]],
                                                "val": [x["key"] for x in data["val"]]}, indent=0))
    nb = _notebook(base64.b64encode(blob).decode(), len(train), len(val), sizes, formats)
    (out / "learn_test_colab.ipynb").write_text(json.dumps(nb, indent=1))
    tok = AutoTokenizer.from_pretrained(MODEL)
    lens = [len(tok(x["input"] + x["raw"])["input_ids"]) for x in data["train"]]
    multi = lambda recs: f"{sum(len(r['changes']) > 1 for r in recs) / max(len(recs), 1):.0%} multi-knob"
    quiet = sum(too_quiet(r["features_before"], r["features_after"]) for r in load_examples(TRAIN_RUNS))
    print(f"train {len(train)} = {n_old} from {PREV_SPLIT.parent.name} + {len(train) - n_old} new ({multi(train[n_old:])}); "
          f"sizes {sizes}, formats {formats}; ({clash} patches shared with val dropped, {quiet} too-quiet edits left out), "
          f"val {len(val)} ({multi(val)}) "
          f"{dict(Counter(r['_run'] for r in val))}; tokens per example median {int(np.median(lens))}, "
          f"max {max(lens)}; data {len(blob) / 1e6:.1f} MB -> {out / 'learn_test_colab.ipynb'}")


# ------------------------------------------------------------------ score (Surge renders, on the Mac)
def _ci(rows_a: list[dict], rows_b: list[dict] | None = None, metric: str = "request", n: int = 2000):
    """Bootstrap 95% interval of the metric (%), or of a - b on the same examples (paired)."""
    a = np.array([bool(r[metric]) for r in rows_a], float)
    b = np.array([bool(r[metric]) for r in rows_b], float) if rows_b else np.zeros_like(a)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(a), (n, len(a)))
    d = (a[idx] - b[idx]).mean(1) * 100
    return round(float(np.quantile(d, 0.025)), 1), round(float(np.quantile(d, 0.975)), 1)


def score(pred_path: Path, out: Path) -> None:
    preds = json.loads(pred_path.read_text())
    keys = json.loads((out / "split.json").read_text())
    by_key = {_key(r): r for r in load_examples(TRAIN_RUNS) + load_examples(VAL_RUNS)}
    train = [by_key[k] for k in keys["train"] if k in by_key]
    val = [by_key[k] for k in keys["val"] if k in by_key]
    if len(val) < len(keys["val"]):
        print(f"note: {len(keys['val']) - len(val)} val examples no longer pass their check (relabelled?)")
    scorer = Scorer()
    ranges = load_ranges() if RANGES_FILE.exists() else {}
    results, rows_of = {}, {}

    def record(name, rows, extra):
        for row, r in zip(rows, val):  # rows are in val order
            row["gold_n"] = len(r["changes"])
        s = summarize(rows)
        s["ci"] = _ci(rows)
        pct = lambda xs: round(100 * sum(bool(x["request"]) for x in xs) / len(xs)) if xs else None
        s["single"] = pct([x for x in rows if x["gold_n"] == 1])   # request pass when the true edit is 1 knob
        s["multi"] = pct([x for x in rows if x["gold_n"] > 1])     # ... and when it changes several knobs
        s["out_multi"] = round(100 * sum(len(x["pred"]) > 1 for x in rows) / len(rows))  # outputs with >1 knob
        s["by_run"] = {run: round(summarize([x for x in rows if x["run"] == run])["request"])
                       for run in VAL_RUNS if any(x["run"] == run for x in rows)}
        results[name], rows_of[name] = {**s, **extra}, rows
        safe = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        (out / f"rows_{safe}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    record("gold", [scorer.score(r, gold(r)) for r in val], {})
    # keyword with its state rules (skip inactive knobs / knobs at their limit) and without them (2026-11-30);
    # the "state slice" = val items where the rules change keyword's edit, i.e. where the patch state matters
    state_items = {}
    for n in sorted({x["n"] for x in preds["runs"].values()}):
        p_state = [Keyword(train[:n], ranges).predict(r, scorer.patch(r)[1]) for r in val]
        p_free = [Keyword(train[:n], ranges, use_state=False).predict(r, scorer.patch(r)[1]) for r in val]
        record(f"keyword n={n}", [scorer.score(r, p) for r, p in zip(val, p_state)], {"n": n})
        record(f"keyword no-state n={n}", [scorer.score(r, p) for r, p in zip(val, p_free)], {"n": n})
        state_items[n] = [a != b for a, b in zip(p_state, p_free)]
    for name, run in preds["runs"].items():
        parse = parse_edit_text if run["format"] == "raw" else parse_units
        rows = []
        for r in val:
            txt = run["outputs"].get(_key(r), "")
            row = scorer.score(r, parse(txt))
            row["output"] = txt
            rows.append(row)
        kw_rows = rows_of[f"keyword n={run['n']}"]
        record(name, rows, {k: run[k] for k in ("format", "n", "val_loss", "train_seconds")} |
               {"vs_keyword_ci": _ci(rows, kw_rows)})
    # slices: state (keyword's state rules change its edit) vs the rest; val items already in PREV_SPLIT vs new ones
    prev_val = set(json.loads(PREV_SPLIT.read_text()).get("val", [])) if PREV_SPLIT.exists() else set()
    old = [_key(r) in prev_val for r in val]
    first_n = next(iter(state_items))
    for name, rows in rows_of.items():
        st = state_items.get(results[name].get("n"), state_items[first_n])
        pick = lambda xs, mask, keep: [x for x, m in zip(xs, mask) if m == keep]
        pct = lambda xs: [round(100 * sum(bool(x["request"]) for x in xs) / len(xs)) if xs else None, len(xs)]
        sl = dict(state=pct(pick(rows, st, True)), no_state=pct(pick(rows, st, False)),
                  old_val=pct(pick(rows, old, True)), new_val=pct(pick(rows, old, False)))
        kw = rows_of.get(f"keyword n={results[name].get('n')}")
        if name.startswith("lora") and kw:
            sl["state_vs_keyword_ci"] = _ci(pick(rows, st, True), pick(kw, st, True))
        results[name]["slices"] = sl
    (out / "results.json").write_text(json.dumps(results, indent=1))
    print(f"\nval {len(val)} examples; request = rendered edit does what was asked (95% interval)")
    print(f"  {'method':26} {'request':>8} {'interval':>13} " + " ".join(f"{m:>7}" for m in METRICS if m != "request")
          + "  side " + " ".join(f"{run:>7}" for run in VAL_RUNS)
          + "  1-knob  multi  out>1  vs keyword  val loss")
    for name, s in results.items():
        print(f"  {name:26} {s['request']:8.0f} {str(s['ci']):>13} "
              + " ".join(f"{s[m]:7.0f}" for m in METRICS if m != "request")
              + f"  {s['side']:4.1f} " + " ".join(f"{s['by_run'].get(run, '-'):>7}" for run in VAL_RUNS)
              + f"  {str(s['single']):>6} {str(s['multi']):>6} {s['out_multi']:6}"
              + (f"  {str(s['vs_keyword_ci']):>10}  {s['val_loss']:.3f}" if "vs_keyword_ci" in s else ""))
    print(f"\nslices (request %, items): state = keyword's state rules change its edit; old_val = in {PREV_SPLIT.parent.name}")
    for name, s in results.items():
        sl = s["slices"]
        print(f"  {name:28} state {str(sl['state']):>11}  rest {str(sl['no_state']):>11}  old_val {str(sl['old_val']):>11}  "
              f"new_val {str(sl['new_val']):>11}" + (f"  state vs keyword {sl['state_vs_keyword_ci']}" if "state_vs_keyword_ci" in sl else ""))
    print(f"renders: {scorer.renders} new")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("export")
    sc = sub.add_parser("score")
    sc.add_argument("predictions", nargs="?", default=str(Path.home() / "Downloads" / "predictions.json"))
    a = ap.parse_args(argv)
    if a.cmd == "export":
        export(OUT)
    else:
        score(Path(a.predictions), OUT)


if __name__ == "__main__":
    main()
