"""Zero-shot and few-shot baselines without fine-tuning, scored like the LoRA model (learn_test val, same Scorer).

Two models get the same prompts: a large LLM (2026-11-29, below) and the small model we fine-tune, untrained
(2026-12-11, Qwen2.5-1.5B-Instruct: what does the fine-tuning add?).

Same input as the LoRA model ("Request: ...\\n\\n" + patch text) and the same output format (units:
"param: old -> new" lines). One fixed model (Groq openai/gpt-oss-120b, free tier) for every example, so the
baseline is one model, not a fallback mix; when its daily quota runs out the run stops and resumes from the
LLM cache next time.
    zero-shot: system instruction + the knob names that exist in the patch text, then the example.
    few-shot:  + K train examples (input + target edit lines) most similar to the request (TF-IDF over request
               words), from the learn_test train split (never val patches).

    PYTHONPATH=src .venv/bin/python -m synthteach.fewshot run [--mode zero|few|both] [--limit N]
    PYTHONPATH=src .venv/bin/python -m synthteach.fewshot score     # needs learn_test score rows for keyword/LoRA
Output: data/fewshot/outputs_<mode>.json, rows_<mode>.jsonl, score.log

Small model: every val request, on a free GPU (colab_generate.py), same greedy decoding as the LoRA model.
    PYTHONPATH=src .venv/bin/python -m synthteach.fewshot export    # -> data/untrained/prompts.json.gz
    (GPU: python colab_generate.py prompts.json.gz -> predictions_untrained.json)
    PYTHONPATH=src .venv/bin/python -m synthteach.fewshot score-small <predictions_untrained.json>
Output: data/untrained/rows_<run>.jsonl, score.log
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import time
from pathlib import Path

from .evaluate import Scorer
from .knobs import KNOBS
from .knobs import internal_name
from .learn_test import (MODEL, OUT as LT, SYSTEM, _UNIT_LINE, _ci, _key, edit_units, from_display, ordered, parse_units,
                         split)
from .llm import LLM, QuotaExhausted, load_env
from .text import patch_to_text

OUT = Path("data/fewshot")
OUT_SMALL = Path("data/untrained")
REFS = ("keyword_n_3169", "lora_units_n_3169", "lora_lines_n_1761")  # learn_test rows to compare with (same val)
K = 3
RULES = ("Use only parameter names from the list after the patch, e.g. a_filter1_cutoff. Write values "
         "in the same units the patch shows (st, Hz, ms, s, %, dB, voices, or the option name). Change only what the "
         "request needs. Reply with the change lines only, no explanation.")


def _inp(rec: dict, scorer: Scorer) -> str:
    return f"Request: {rec['request']}\n\n{patch_to_text(scorer.patch(rec)[1], 'structured')}"


def _target(rec: dict) -> str:
    # the glossary names LFO settings as the XML does (a_lfo0 = LFO 1), so the examples must too, whatever
    # learn_test.MODEL_LFO_NAMES says
    return edit_units(ordered(rec), lfo_names=False)


PATTERNS = ("Also allowed although not listed: a_filter1_type / a_filter2_type (e.g. 'LP Legacy Ladder', 'HP 24 dB', "
            "'Off'); LFO settings a_lfo0 ... a_lfo5 _rate, _magnitude, _shape, _deform, _phase, _attack, _decay, "
            "_sustain, _release (a_lfo0 = LFO 1, a_lfo5 = LFO 6); a new LFO routing depth mod_lfoN_<target>, N = 1..6 "
            "(the same LFO N), target vca_level (dB), pitch (st), filter1_cutoff / filter2_cutoff (st), "
            "level_o1..level_o3, osc1_pitch..osc3_pitch.")


def glossary(rec: dict, scorer: Scorer) -> str:
    """The LoRA model learned which parameter name belongs to each line of the patch text; an untrained LLM gets
    the names of the knobs that are active in this patch, plus the common inactive ones as patterns."""
    st = scorer.patch(rec)[1]
    names = "\n".join(f"{p} = {KNOBS[p].label}" for p in KNOBS if st.active.get(p))
    return f"Parameter names in this patch:\n{names}\n{PATTERNS}"


def prompt(rec: dict, scorer: Scorer, shots: list[dict]) -> str:
    parts = [SYSTEM, RULES]
    for i, s in enumerate(shots, 1):
        parts.append(f"### Example {i}\n{_inp(s, scorer)}\n\nAnswer:\n{_target(s)}")
    parts.append(f"### Now this one\n{_inp(rec, scorer)}\n\n{glossary(rec, scorer)}\n\nAnswer:")
    return "\n\n".join(parts)


SUBSET = OUT / "subset.json"  # the val keys of the first limited run, reused so later runs and scoring use the same items


def subset(val: list[dict], limit: int) -> list[dict]:
    """A fixed random subset (same for every mode and run), in val order; all of val if limit = 0.
    The first limited run saves its keys (SUBSET), so the subset stays put when the val set grows."""
    if SUBSET.exists():
        keys = set(json.loads(SUBSET.read_text()))
        return [r for r in val if _key(r) in keys]
    if not limit or limit >= len(val):
        return val
    import random
    out = [val[i] for i in sorted(random.Random(0).sample(range(len(val)), limit))]
    OUT.mkdir(parents=True, exist_ok=True)
    SUBSET.write_text(json.dumps([_key(r) for r in out], indent=0))
    return out


class Retriever:
    def __init__(self, train: list[dict]):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.train = train
        self.vec = TfidfVectorizer(stop_words="english", sublinear_tf=True)
        self.m = self.vec.fit_transform([r["request"] for r in train])

    def top(self, rec: dict, k: int) -> list[dict]:
        sims = (self.m @ self.vec.transform([rec["request"]]).T).toarray().ravel()
        return [self.train[i] for i in sims.argsort()[::-1][:k]]


def run(mode: str, limit: int) -> None:
    train, val, _, _ = split()
    val = subset(val, limit)
    load_env()
    llm = LLM._one("groq", judge=False, primary=False)
    print(f"model {llm.name}")
    scorer, ret = Scorer(), Retriever(train)
    OUT.mkdir(parents=True, exist_ok=True)
    for m in (["zero", "few"] if mode == "both" else [mode]):
        path = OUT / f"outputs_{m}.json"
        outs = json.loads(path.read_text()) if path.exists() else {}
        t0, new = time.time(), 0
        for i, r in enumerate(val, 1):
            if _key(r) in outs:
                continue
            p = prompt(r, scorer, ret.top(r, K) if m == "few" else [])
            try:
                outs[_key(r)] = llm.complete(p, temperature=0.0)
            except QuotaExhausted as e:
                print(f"{m}: quota used up after {new} new ({e}); re-run later to continue")
                break
            new += 1
            path.write_text(json.dumps(outs, indent=0))
            if i % 10 == 0:
                print(f"  {m} {i}/{len(val)} ({time.time() - t0:.0f} s)", flush=True)
        print(f"{m}: {len(outs)} of {len(val)} answered ({new} new) -> {path}")


def _refs(val: list[dict]) -> dict[str, list[dict]]:
    """learn_test rows that pair with val by position (rows of this same val set)."""
    L = lambda p: [json.loads(l) for l in open(p)] if Path(p).exists() else []
    ref = {n: L(LT / f"rows_{n}.jsonl") for n in REFS}
    return {n: rr for n, rr in ref.items() if [f"{r['run']}/{r['id']}" for r in rr] == [_key(r) for r in val]}


_LOOSE = re.compile(r"^\s*(?:[-*]\s*)?`?([a-z][a-z0-9]*_[a-z0-9_]+)`?\s*(->|:|=|\()\s*(.+?)\s*$", re.I)
_STEP = re.compile(r"^([+-])\s+([\d.]+)")


def parse_loose(text: str, st) -> list[tuple[str, float]]:
    """parse_units, plus lines that name a knob and a new value but not the old one: 'knob -> new', 'knob: new',
    'knob = new', 'knob (new)', 'knob -> knob new'; 'knob -> knob + 3 dB' is read as a step from the current value.
    An untrained model often answers that way: clear enough to apply, so not counted as an empty answer.
    A line that is not about a known knob is skipped unless it has the asked format."""
    out = []
    for line in text.split("Explanation:")[0].splitlines():
        if _UNIT_LINE.match(line):
            out += parse_units(line)
            continue
        m = _LOOSE.match(line)
        p = internal_name(m.group(1)) if m else None
        if p not in KNOBS:
            continue
        new = m.group(3).rstrip(")") if m.group(2) == "(" else m.group(3)
        own = re.match(re.escape(m.group(1)) + r"\s*", new)
        if own:
            new = new[own.end():].strip()
            new = new[1:-1] if new.startswith("(") and new.endswith(")") else new
            step = _STEP.match(new)
            if step:
                out.append((p, st.v(p) + float(step.group(1) + step.group(2))))
                continue
        v = from_display(p, new) if new else None
        if v is not None:
            out.append((p, v))
    return out


def _rows(val: list[dict], outs: dict[str, str], scorer: Scorer) -> list[dict]:
    rows = []
    for r in val:
        row = scorer.score(r, parse_loose(outs[_key(r)], scorer.patch(r)[1]))
        row["output"] = outs[_key(r)]
        rows.append(row)
    return rows


def _line(name: str, rows: list[dict], refs: dict[str, list[dict]]) -> str:
    """refs: rows of the same items, in the same order."""
    pct = lambda k, rr=rows: 100 * sum(bool(r[k]) for r in rr) / len(rr)
    out = (f"{name} n={len(rows)}: request {pct('request'):.1f}% {_ci(rows)}  valid {pct('valid'):.0f}  "
           f"knob {pct('knob'):.0f}  family {pct('family'):.0f}  "
           f"out>1 {100 * sum(len(r['pred']) > 1 for r in rows) / len(rows):.0f}%")
    return out + "".join(f"\n    minus {n} ({pct('request', rr):.1f}%): {_ci(rows, rr)}" for n, rr in refs.items())


def _write(text: str, out: Path) -> None:
    (out / "score.log").write_text(text + "\n")
    print(text)


def score() -> None:
    _, val, _, _ = split()
    scorer, ref, lines = Scorer(), _refs(val), []
    keep = set(json.loads(SUBSET.read_text())) if SUBSET.exists() else None  # not the 10-item pilot's extras
    for m in ("zero", "few"):
        path = OUT / f"outputs_{m}.json"
        if not path.exists():
            continue
        outs = json.loads(path.read_text())
        idx = [i for i, r in enumerate(val) if _key(r) in outs and (keep is None or _key(r) in keep)]
        rows = _rows([val[i] for i in idx], outs, scorer)
        (OUT / f"rows_{m}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        lines.append(_line(f"{m}-shot", rows, {n: [rr[i] for i in idx] for n, rr in ref.items()}))
    _write("\n".join(lines) + f"\nrenders: {scorer.renders} new", OUT)


def export(path: Path = OUT_SMALL / "prompts.json.gz") -> None:
    """Every val request's zero- and few-shot prompt (the large LLM's prompts), for colab_generate.py."""
    train, val, _, _ = split()
    scorer, ret = Scorer(), Retriever(train)
    runs = {"zero": {_key(r): prompt(r, scorer, []) for r in val},
            "few": {_key(r): prompt(r, scorer, ret.top(r, K)) for r in val}}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(json.dumps(dict(model=MODEL, prompts=runs)).encode()))
    print(f"{len(val)} val requests x {list(runs)} (examples from {len(train)} train) -> {path} "
          f"({path.stat().st_size / 1e6:.1f} MB)")


def score_small(pred: Path) -> None:
    """The untrained small model on all of val, and on the large LLM's fixed subset."""
    _, val, _, _ = split()
    scorer, ref, lines = Scorer(), _refs(val), []
    keep = set(json.loads(SUBSET.read_text())) if SUBSET.exists() else set()
    sub = [i for i, r in enumerate(val) if _key(r) in keep]
    for name, run in json.loads(pred.read_text())["runs"].items():
        rows = _rows(val, run["outputs"], scorer)
        safe = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        (OUT_SMALL / f"rows_{safe}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        lines.append(_line(name, rows, ref))
        if sub:
            lines.append(_line(f"{name}, large LLM's subset", [rows[i] for i in sub], {}))
    _write("\n".join(lines) + f"\nrenders: {scorer.renders} new", OUT_SMALL)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--mode", choices=["zero", "few", "both"], default="both")
    r.add_argument("--limit", type=int, default=0)
    sub.add_parser("score")
    sub.add_parser("export")
    sub.add_parser("score-small").add_argument("predictions", type=Path)
    a = ap.parse_args(argv)
    {"run": lambda: run(a.mode, a.limit), "score": score, "export": export,
     "score-small": lambda: score_small(a.predictions)}[a.cmd]()


if __name__ == "__main__":
    main()
