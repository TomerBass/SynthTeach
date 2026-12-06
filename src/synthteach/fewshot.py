"""Zero-shot and few-shot large-LLM baselines (2026-11-29), scored like the LoRA model (learn_test val, same Scorer).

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
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .evaluate import Scorer
from .knobs import KNOBS
from .learn_test import OUT as LT, SYSTEM, _ci, _key, edit_units, ordered, parse_units, split
from .llm import LLM, QuotaExhausted, load_env
from .text import patch_to_text

OUT = Path("data/fewshot")
K = 3
RULES = ("Use only parameter names from the list after the patch, e.g. a_filter1_cutoff. Write values "
         "in the same units the patch shows (st, Hz, ms, s, %, dB, voices, or the option name). Change only what the "
         "request needs. Reply with the change lines only, no explanation.")


def _inp(rec: dict, scorer: Scorer) -> str:
    return f"Request: {rec['request']}\n\n{patch_to_text(scorer.patch(rec)[1], 'structured')}"


def _target(rec: dict) -> str:
    return edit_units(ordered(rec))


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


def score() -> None:
    train, val, _, _ = split()
    scorer = Scorer()
    L = lambda p: [json.loads(l) for l in open(p)] if Path(p).exists() else None
    ref = {n: L(LT / f"rows_{n}.jsonl") for n in ("keyword_n_948", "lora_units_n_948")}
    lines = []
    for m in ("zero", "few"):
        path = OUT / f"outputs_{m}.json"
        if not path.exists():
            continue
        outs = json.loads(path.read_text())
        keep = set(json.loads(SUBSET.read_text())) if SUBSET.exists() else None  # not the 10-item pilot's extras
        idx = [i for i, r in enumerate(val) if _key(r) in outs and (keep is None or _key(r) in keep)]
        rows = []
        for i in idx:
            row = scorer.score(val[i], parse_units(outs[_key(val[i])]))
            row["output"] = outs[_key(val[i])]
            rows.append(row)
        (OUT / f"rows_{m}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        pct = lambda k: 100 * sum(bool(r[k]) for r in rows) / len(rows)
        line = (f"{m}-shot n={len(rows)}: request {pct('request'):.0f}% {_ci(rows)}  valid {pct('valid'):.0f}  "
                f"knob {pct('knob'):.0f}  out>1 {100 * sum(len(r['pred']) > 1 for r in rows) / len(rows):.0f}%")
        for name, rr in ref.items():
            if rr and len(rr) == len(val):  # reference rows pair by position, so only rows of this same val set
                line += f"  | vs {name}: {_ci(rows, [rr[i] for i in idx])}"
        lines.append(line)
    text = "\n".join(lines) + f"\nrenders: {scorer.renders} new"
    (OUT / "score.log").write_text(text + "\n")
    print(text)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--mode", choices=["zero", "few", "both"], default="both")
    r.add_argument("--limit", type=int, default=0)
    sub.add_parser("score")
    a = ap.parse_args(argv)
    run(a.mode, a.limit) if a.cmd == "run" else score()


if __name__ == "__main__":
    main()
