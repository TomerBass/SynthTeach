"""End-to-end data generation: patches -> edits -> renders -> features -> audibility -> LLM -> check -> dataset.

    PYTHONPATH=src .venv/bin/python -m synthteach.pipeline --n-patches 5 --edits-per-patch 6 --out data/runs/pilot
    # at scale (resumable; re-run the same command to continue after an LLM quota stop):
    PYTHONPATH=src .venv/bin/python -m synthteach.pipeline --n-patches 100 --edits-per-patch 6 \
        --split train --audio sample --out data/runs/train_v1

Per kept edit, the LLM writes a REQUEST + EXPLANATION from the measured facts; then the request is broken into
measurable changes (decompose.py) and checked against the measurements: only "match" goes to sft.jsonl.

Outputs in --out (written after every patch, so a stopped run loses nothing):
    examples.jsonl   every generated edit (kept or dropped) with all metadata
    sft.jsonl        model-ready pairs for kept examples: {"input", "target", "unchecked", ...}
    audio/           before/after WAVs + listening aids (all edits, a sample, or none: --audio), edited .fxp files
    index.html       listening page for edits that have audio
    summary.md       counts and drop reasons
Resuming: patches already in examples.jsonl are skipped; their records still waiting for the LLM
(drop_reason "llm_quota") are labelled first. LLM answers are cached, so re-running costs no quota.
Edit mix (--mix, see edits.MIXES): stored in edit_mix.txt; a resumed run keeps its mix (runs from before
mixes existed are "v1").
--mix recipe (2026-12-02, recipes.py): tutorial steps as edits, nothing else (no random fill, no enlarging). The
request is written from the step's own words (its goal, or its style name); kept = clearly audible, for reverb /
delay / unison steps the expected feature moved, and the request does not ask for the opposite of what an asked
feature did (no full feature match needed: style words have no feature). Train / val only.
--mix layer (2026-12-07, layers.py): a second note joining after a delay, and voice mode Poly <-> Mono (rendered on a
two-note chord). Labelled like recipe steps, from the edit's intent; kept = its own audio check passed (features
can't tell "a note joins later" or "two notes at once"), then dropped only if the request asks for the opposite.
--mix macro (2026-12-07): one routed macro moved (edits.macro_edit); patches without a routed macro are skipped.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf

from . import llm as L
from . import layers as LY
from . import recipes as R
from .catalog import PatchEntry, list_patches
from .patch_table import canonical_patch, load_state
from .cochange import MOVES_FILE, RANGES_FILE, load_block_stats, load_moves, load_ranges
from .edits import MACRO_KNOBS, MIXES, make_edits
from .features import (FEATURES, MIN_STRENGTH, audible, delta, describe, features, noise_thresholds, strength,
                       too_quiet)
from .recipes import expected_moved
from .knobs import KNOBS, PatchState, guard_artifacts, parse_patch
from .render import SurgeRenderer
from .text import edit_to_human, edit_to_text, patch_to_text

DEFAULT_CATEGORIES = ["Basses", "Pads", "Leads", "Keys", "Plucks"]


@dataclass
class Prepared:
    entry: PatchEntry
    state: PatchState


def select_patches(n: int, categories: list[str], split: str, rng: random.Random) -> list[PatchEntry]:
    """n patches from `split`, spread round-robin over `categories`."""
    by_cat = {c: [p for p in list_patches() if p.category == c and p.split == split] for c in categories}
    for c in by_cat.values():
        rng.shuffle(c)
    out: list[PatchEntry] = []
    while len(out) < n and any(by_cat.values()):
        for c in categories:
            if by_cat[c] and len(out) < n:
                out.append(by_cat[c].pop())
    return out


def build_pool(r: SurgeRenderer, entry: PatchEntry, size: int, rng: random.Random) -> list[PatchState]:
    """Same-category, same-split patches used as partners for preset-pair edits."""
    cands = [p for p in list_patches() if p.category == entry.category and p.split == entry.split
             and p.rel != entry.rel]
    rng.shuffle(cands)
    pool = []
    for p in cands[:size]:
        try:
            st = load_state(p, r)  # canonical XML from data/cache/canonical (Surge only if not cached)
        except Exception as e:  # a broken third-party file must not stop the run
            print(f"  skip pool patch {p.rel}: {e}")
            continue
        if not st.uses_scene_b:
            pool.append(st)
    return pool


def sft_row(r: dict) -> dict:
    return dict(id=r["id"], split=r["split"], input=f"Request: {r['request']}\n\n{r['patch_text']}",
                target=f"{r['edit_text']}\n\nExplanation: {r['explanation']}", unchecked=r.get("unchecked", False),
                style=r.get("style", ""), family=r["family"], source=r["source"])


GUARD_VERSION = 3  # 1 = no echo without delay/reverb (2026-11-24); 2 = knobs.guard_artifacts (2026-11-29);
                   # 3 = + the unison rule for the new noisiness detector (2026-11-30)


def guard_echo(rec: dict, out: Path) -> bool:
    """Apply knobs.guard_artifacts to a record measured before its current rules existed, so its request is not
    written (or checked) from a false 'echo' or 'noisiness' reading. False = the edit is no longer clearly audible
    -> dropped. A record whose effect changed but stays audible keeps its new delta; --recheck-only then re-checks
    its request against it (a request that asked for the false effect no longer matches)."""
    d, thr = rec["delta"], rec["thresholds"]
    if rec.get("artifact_guard") == GUARD_VERSION or all(
            abs(d.get(k, 0.0)) < thr.get(k, float("inf")) for k in ("echo", "noisiness")):
        return True
    from .fxp import SurgePatch
    st = parse_patch(SurgePatch.load(out / "audio" / f"{rec['patch_id']}_before.fxp"), rec["category"])
    nd = guard_artifacts(d, st, rec["changes"])
    rec.update(echo_guard=True, artifact_guard=GUARD_VERSION)
    if nd is d:
        return True
    rec["delta_before_guard"] = d
    heard = audible(nd, thr)
    rec.update(delta=nd, audible=heard, effect=describe(nd, thr),
               effect_words=describe(nd, thr, numbers=False, max_items=6), strength=strength(nd, thr))
    if strength(nd, thr) < MIN_STRENGTH or heard == ["loudness"] or not heard:
        rec.update(kept=False, drop_reason="echo_artifact" if d.get("echo") != nd.get("echo") else "measure_artifact")
        return False
    return True


_WET = None


def add_wet(rec: dict, out: Path, b) -> None:
    """Reverb parts are checked against wet.py (reverb off vs on), measured on demand and stored in the record."""
    global _WET
    if "wet" in rec["delta"] or not any(p.feature == "wet" for p in b.parts):
        return
    from .wet import THRESHOLD, Wet
    _WET = _WET or Wet()
    d = _WET.delta(out, rec)
    if d is not None:
        rec["delta"] = {**rec["delta"], "wet": round(d, 2)}
        rec["thresholds"] = {**rec["thresholds"], "wet": THRESHOLD}


def two_effect_covered(rec: dict, rows) -> bool:
    """Two-effect records (two_effect.py): the request must ask for both families' results. A satisfied main part
    counts for a family only when that family alone moved its feature the asked way (>= 1 x threshold), so one
    shared effect ("brighter", moved by both) covers neither. Other records: always True."""
    if not rec.get("two_effects"):
        return True
    covered = set()
    for p, status, _ in rows:
        if p.weight != "main" or status != "yes":
            continue
        owners = [g for g, c in rec["two_contrib"].items() if p.direction * c.get(p.feature, 0.0) >= 1]
        if len(owners) == 1:
            covered.add(owners[0])
    return {e["family"] for e in rec["two_effects"]} <= covered


def label(rec: dict, writer, seed: int, out: Path | None = None) -> None:
    """LLM part for one audibly-kept record: write REQUEST/EXPLANATION, then check the request against the
    measurements (request -> measurable changes -> compare with this edit's feature changes).
    Only a full "match" stays kept. Raises L.QuotaExhausted when every provider is out of quota."""
    from .decompose import DATA_RULE, check, decompose
    style = L.pick_style(random.Random(f"{seed}-{rec['id']}-style"))
    hrng = random.Random(f"{seed}-{rec['id']}-hints")  # timbre lexicon on half the records (A/B, see llm.py)
    hint_arm = hrng.random() < L.HINT_SHARE
    hints = L.lexicon_order(hrng) if hint_arm else []
    ask = L.two_effect_rule(rec["two_effects"]) if rec.get("two_effects") else ""
    recipe = style_text = ""
    if rec.get("source") == "recipe":  # the step's own words; half the requests name its style (when it has one)
        style, style_text, ask = L.recipe_request(random.Random(f"{seed}-{rec['id']}-recipe"), rec["recipe_style"],
                                                  rec["recipe_expect_text"])
        recipe = L.recipe_line(rec["recipe_goal"], rec["recipe_expect_text"], rec.get("foundation", []))
        hint_arm, hints = False, []
    elif rec.get("source") in INTENT_SOURCES:  # layer / voice edits: written from what the edit is for
        style, style_text, ask = L.recipe_request(random.Random(f"{seed}-{rec['id']}-recipe"), "",
                                                  rec["intent_expect_text"])
        recipe = L.intent_line(rec["intent_goal"])
        hint_arm, hints = False, []
    prompt = L.build_prompt(rec["patch_text"], rec["edit_human"], rec["effect_words"], style,
                            ratings=rec.get("ratings", "not measured"), examples_seed=f"{seed}-{rec['id']}-examples",
                            hints=hints, ask=ask, recipe=recipe, style_text=style_text)
    rec.update(style=style, prompt=prompt, request="", explanation="", llm="", kept=True, drop_reason="",
               hint_arm=hint_arm, hint_design="lexicon" if L.HINT_SHARE > 0 else "off", hints=hints)
    if writer is None:
        return  # no LLM configured: keep the prompt only
    parsed = L.parse_response(writer.complete(prompt, temperature=L.STYLE_TEMPERATURE.get(style, 0.9)))
    if parsed is None:
        rec.update(kept=False, drop_reason="llm_unparseable")
        return
    rec.update(request=parsed[0], explanation=parsed[1], llm=writer.name,
               banned_used=L.banned_words_used(parsed[0]))
    b = decompose(parsed[0], writer)
    if out is not None:
        add_wet(rec, out, b)
    verdict, rows, _ = check(b, rec["delta"], rec["thresholds"], rule=DATA_RULE)
    rec.update(check=verdict, check_model=writer.name, uncovered=b.uncovered, unchecked=bool(b.uncovered),
               check_parts=[dict(id=pt.id, weight=pt.weight, status=st, ratio=round(x, 2)) for pt, st, x in rows])
    if rec.get("source") in ("recipe",) + INTENT_SOURCES:  # labelled by the recipe's / edit's words: recipe_verdict
        ok, why = recipe_verdict(rec, rows)
        rec.update(kept=ok, drop_reason=why, unchecked=verdict != "match")
        return
    if verdict != "match":
        rec.update(kept=False, drop_reason="request_mismatch" if verdict == "no" else "request_partly")
    elif not two_effect_covered(rec, rows):
        rec.update(kept=False, drop_reason="two_effect_one_asked")
    elif rec["banned_used"]:
        rec.update(kept=False, drop_reason="banned_words")


INTENT_SOURCES = ("layer", "voice")  # layers.py: kept by their own audio check (rec["intent_check"])


def recipe_verdict(rec: dict, rows) -> tuple[bool, str]:
    """Recipe requests are labelled by the recipe's words, which our features can't check ("more 80s"); they are
    dropped only when a main ask moved audibly the OTHER way (the writer turned the step around) or uses banned
    words."""
    if any(p.weight == "main" and status == "opposite" for p, status, _ in rows):
        return False, "request_opposite"
    if rec.get("banned_used"):
        return False, "banned_words"
    return True, ""


def recheck(out: Path) -> None:
    """Re-run only the request check (e.g. after changing decompose.py) on an existing run; requests are kept."""
    from .decompose import DATA_RULE, check, decompose
    writer = L.LLM.from_env()
    records = [json.loads(l) for l in (out / "examples.jsonl").open()]
    pending = 0
    for rec in records:
        if not rec.get("request") or rec.get("drop_reason") in ("inaudible", "level_only", "too_weak",
                                                                   "echo_artifact", "measure_artifact"):
            continue
        if not guard_echo(rec, out):  # its only audible change was a false reading (knobs.guard_artifacts)
            continue
        if pending:  # quota ran out earlier in this pass: leave the rest for the next --recheck-only
            pending += 1
            rec["recheck_pending"] = True
            continue
        try:
            b = decompose(rec["request"], writer)
        except L.QuotaExhausted:
            pending = 1
            rec["recheck_pending"] = True
            continue
        rec.pop("recheck_pending", None)
        rec["thresholds"] = rec.get("thresholds") or noise_thresholds(rec["noise"])
        add_wet(rec, out, b)
        verdict, rows, _ = check(b, rec["delta"], rec["thresholds"], rule=DATA_RULE)
        rec.update(check=verdict, check_model=writer.name, uncovered=b.uncovered, unchecked=bool(b.uncovered),
                   check_parts=[dict(id=pt.id, weight=pt.weight, status=st, ratio=round(x, 2)) for pt, st, x in rows])
        if rec.get("source") in ("recipe",) + INTENT_SOURCES:
            ok, why = recipe_verdict(rec, rows)
            rec.update(kept=ok, drop_reason=why, unchecked=verdict != "match")
            continue
        both = two_effect_covered(rec, rows)
        ok = verdict == "match" and both and not rec.get("banned_used")
        rec.update(kept=ok, drop_reason="" if ok else ("request_mismatch" if verdict == "no" else
                                                       "request_partly" if verdict != "match" else
                                                       "two_effect_one_asked" if not both else "banned_words"))
    _save(out, records)
    write_summary(out, records, writer)
    write_listening_page(out, [x for x in records if x.get("audio", True)])
    print(f"rechecked -> {sum(1 for x in records if x['kept'] and x.get('request'))} in sft.jsonl"
          + (f"; {pending} still to re-check (LLM quota) — run --recheck-only again later" if pending else ""))


RESEARCH_KEYS = ("research_before", "research_after", "ratings")


def _shard_file(out: Path, shard: tuple[int, int]) -> Path:
    return out / f"remeasure_shard{shard[0]}of{shard[1]}.jsonl"


def remeasure(out: Path, research: bool = True, keep_research: bool = False,
              shard: tuple[int, int] | None = None) -> None:
    """Re-render every record from its saved .fxp files and recompute all measurements (after a feature
    definition changed), keeping the requests; then re-check the requests against the new measurements
    (the LLM breakdowns come from the cache). Edits that became audible and have no request yet are marked
    'llm_quota' so the next run writes one.
    keep_research: keep each record's published-model readings (Audio Commons / MoSQITo: ~10 s per render) and their
    delta entries, re-measuring only our own features; valid when only features.py changed, as renders are repeatable.
    shard=(i, k): only the patches with hash % k == i, written to remeasure_shard<i>of<k>.jsonl (resumable) instead of
    examples.jsonl, so k processes can share one run; then remeasure_merge() writes them back and re-checks."""
    import hashlib
    import time
    from .fxp import SurgePatch
    if (out / "edit_mix.txt").exists() and (out / "edit_mix.txt").read_text().strip() == "layer":
        raise SystemExit("--mix layer runs are kept by their own audio checks (layers.py), not by these features")
    r = SurgeRenderer()
    cfg = r.config
    records = [json.loads(l) for l in (out / "examples.jsonl").open()]
    by_patch: dict[str, list[dict]] = {}
    for rec in records:
        by_patch.setdefault(rec["patch_id"], []).append(rec)
    todo = sorted(by_patch)
    sf = None
    if shard:
        todo = [p for p in todo if int(hashlib.sha1(p.encode()).hexdigest(), 16) % shard[1] == shard[0]]
        sf = _shard_file(out, shard)
        done = {json.loads(l)["patch_id"] for l in sf.open()} if sf.exists() else set()
        todo = [p for p in todo if p not in done]
    t0 = time.time()
    for n, pid in enumerate(todo, 1):
        recs = by_patch[pid]
        canon = SurgePatch.load(out / "audio" / f"{pid}_before.fxp")
        st = parse_patch(canon, recs[0]["category"])
        before = r.render(canon)
        f0 = features(before, cfg)
        reps = [r.render(canon) for _ in range(3)]
        noise = {k: max(abs(delta(f0, features(a, cfg))[k]) for a in reps) for k in FEATURES}
        thr = noise_thresholds(noise)
        rf0 = rthr = None
        for rec in recs:
            after = r.render(SurgePatch.load(out / "audio" / f"{rec['id']}_after.fxp"))
            f1 = features(after, cfg)
            d = guard_artifacts(delta(f0, f1), st, rec["changes"])
            heard = audible(d, thr)
            strong = strength(d, thr) >= MIN_STRENGTH
            gate_ok = not rec.get("recipe_gate") or expected_moved({"expect": rec.get("recipe_expect")}, d, thr)
            quiet = too_quiet(f0, f1)
            audio_ok = strong and heard != ["loudness"] and gate_ok and not quiet
            # what the published models (and wet.py) measured is not ours to change: carry it over
            extra_d = {k: v for k, v in (rec.get("delta") or {}).items() if k not in FEATURES} if keep_research else {}
            extra_t = {k: v for k, v in (rec.get("thresholds") or {}).items() if k not in FEATURES} if keep_research else {}
            kept_research = {k: rec[k] for k in RESEARCH_KEYS if k in rec} if keep_research else {}
            rec.update(features_before=f0, features_after=f1, delta=d, noise=noise, thresholds=dict(thr), audible=heard,
                       effect=describe(d, thr), effect_words=describe(d, thr, numbers=False, max_items=6),
                       strength=strength(d, thr), remeasured=True, artifact_guard=GUARD_VERSION)
            for k in RESEARCH_KEYS:
                rec.pop(k, None)
            if keep_research:
                rec.update(kept_research)
                rec["delta"] = {**rec["delta"], **extra_d}
                rec["thresholds"] = {**rec["thresholds"], **extra_t}
            elif audio_ok and research:
                from .research_features import (describe_research, research_delta, research_features,
                                                research_thresholds)
                if rf0 is None:
                    rf0 = research_features(before, cfg.sample_rate)
                    rthr = research_thresholds(research_delta(rf0, research_features(reps[0], cfg.sample_rate)))
                rf1 = research_features(after, cfg.sample_rate)
                rd = research_delta(rf0, rf1)
                rec.update(research_before=rf0, research_after=rf1, ratings=describe_research(rd, rthr),
                           delta={**rec["delta"], **rd}, thresholds={**rec["thresholds"], **rthr})
            if not audio_ok:
                rec.update(kept=False, drop_reason="inaudible" if not heard else "level_only" if heard == ["loudness"]
                           else "too_quiet" if quiet else "too_weak" if not strong else "recipe_gate")
            elif not rec.get("request"):
                rec.update(kept=False, drop_reason="llm_quota")
            else:
                rec.update(kept=True, drop_reason="")
        if sf:
            with sf.open("a") as fh:
                fh.write("".join(json.dumps(x) + "\n" for x in recs))
        else:
            _save(out, records)
        el = time.time() - t0
        print(f"  {n}/{len(todo)} patches ({el / 60:.1f} min, ~{el / n * (len(todo) - n) / 60:.0f} min left)", flush=True)
    if not shard:
        recheck(out)


def remeasure_merge(out: Path) -> None:
    """Write the shard files of a sharded remeasure back into examples.jsonl, check that every record was
    re-measured, re-check the requests, and move the shard files to remeasure_done/."""
    records = [json.loads(l) for l in (out / "examples.jsonl").open()]
    files = sorted(out.glob("remeasure_shard*of*.jsonl"))
    new = {}
    for f in files:
        for l in f.open():
            x = json.loads(l)
            new[x["id"]] = x
    missing = [r["id"] for r in records if r["id"] not in new]
    if missing:
        raise SystemExit(f"{out}: {len(missing)} records not re-measured yet (e.g. {missing[:3]}); nothing written")
    records = [new[r["id"]] for r in records]
    _save(out, records)
    (out / "remeasure_done").mkdir(exist_ok=True)
    for f in files:
        f.replace(out / "remeasure_done" / f.name)
    print(f"{out}: merged {len(records)} re-measured records from {len(files)} shard file(s)", flush=True)
    recheck(out)


def refresh_patch_text(out: Path) -> None:
    """Re-write the model-input patch text of every record from its saved canonical .fxp (e.g. after effects
    and LFO routings were added to the text), so all examples describe patches the same way."""
    from .fxp import SurgePatch
    records = [json.loads(l) for l in (out / "examples.jsonl").open()]
    cache: dict[str, tuple[str, str]] = {}
    for rec in records:
        if rec["patch_id"] not in cache:
            st = parse_patch(SurgePatch.load(out / "audio" / f"{rec['patch_id']}_before.fxp"), rec["category"])
            cache[rec["patch_id"]] = (patch_to_text(st, "structured"), patch_to_text(st, "flat"))
        rec["patch_text"], rec["patch_text_flat"] = cache[rec["patch_id"]]
    _save(out, records)
    print(f"refreshed patch text for {len(records)} records ({len(cache)} patches) in {out}")


def _save(out: Path, records: list[dict]) -> None:
    for name, rows in (("examples.jsonl", records),
                       ("sft.jsonl", [sft_row(r) for r in records if r["kept"] and r.get("request")])):
        tmp = out / (name + ".tmp")
        tmp.write_text("".join(json.dumps(x) + "\n" for x in rows))
        tmp.replace(out / name)


def _wav(path: Path, x, sr: int) -> None:
    import numpy as np
    sf.write(path, np.clip(x, -1, 1).T, sr, subtype="PCM_16")


def run(args: argparse.Namespace) -> None:
    import time
    rng = random.Random(args.seed)
    out = Path(args.out)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    r = SurgeRenderer()
    cfg = r.config
    writer = None if args.no_llm else L.LLM.from_env()
    chain = [m.name for m in getattr(writer, "members", [writer])] if writer else []
    print(f"LLM: {' -> '.join(chain) if writer else 'none -> prompts only'}")

    moves = load_moves() if MOVES_FILE.exists() else []
    ranges = load_ranges() if RANGES_FILE.exists() else {}
    block_stats = load_block_stats()  # multi-block transplants (cochange.block_stats)
    print(f"PCA moves: {len(moves) or 'none (run synthteach.cochange first)'}")

    entries = ([] if args.label_only else [e for e in list_patches() if e.rel in set(args.patches)] if args.patches
               else select_patches(args.n_patches, args.categories, args.split, rng))
    ex_file = out / "examples.jsonl"
    records = [json.loads(l) for l in ex_file.open()] if (args.resume and ex_file.exists()) else []
    done = {x["patch_id"] for x in records}
    # A run keeps one edit mix, so resuming never mixes data made two ways.
    mix_file = out / "edit_mix.txt"
    stored = mix_file.read_text().strip() if (records and mix_file.exists()) else ("v1" if records else None)
    if args.label_only:  # a run of copied records (two_effect.py): label what waits, make no new edits
        stored = args.mix = None
    if stored and args.mix and args.mix != stored:
        raise SystemExit(f"{out} was made with --mix {stored}; use a new --out for --mix {args.mix}")
    mix = stored or args.mix or "v3"
    rmoves, rcounts = [], {}
    if args.label_only:
        print("label only: no new edits")
    elif mix == "recipe":
        if args.split == "test":
            raise SystemExit("recipe edits are for training only: the test set's edits must not come from recipes")
        mix_file.write_text(mix + "\n")
        rmoves = R.load_moves()
        # how many patches each move fits, on a fixed sample of train patches (balances the moves, see recipes.py)
        sample = [e for e in list_patches() if e.split == "train" and e.category in args.categories]
        random.Random(f"{args.seed}-recipe-fit").shuffle(sample)
        states = [(parse_patch(c := canonical_patch(e, r), e.category), c) for e in sample[:150]]
        rcounts = R.fit_counts(rmoves, [(st, c) for st, c in states if not st.uses_scene_b])
        print(f"edit mix: recipe ({len(rmoves)} tutorial steps; {sum(1 for v in rcounts.values() if v)} fit "
              f"sample patches)")
    elif mix == "layer":
        mix_file.write_text(mix + "\n")
        print("edit mix: layer (a note joining after a delay; voice mode Poly <-> Mono on a chord render)")
    else:
        mix_file.write_text(mix + "\n")
        print(f"edit mix: {mix} {MIXES[mix]} (rest: random single knobs)")
    chord_r = None  # a second Surge instance for the chord renders of voice edits, made when first needed
    llm_out = False  # set once all LLM providers hit their daily quota

    def do_label(rec: dict) -> None:
        nonlocal llm_out
        if llm_out or args.no_llm:  # --no-llm: audio now, the request on a later run with an LLM
            rec.update(kept=False, drop_reason="llm_quota")
            return
        if not guard_echo(rec, out):
            return
        if too_quiet(rec["features_before"], rec["features_after"]):  # don't spend LLM quota on it
            rec.update(kept=False, drop_reason="too_quiet")
            return
        try:
            label(rec, writer, args.seed, out)
        except L.QuotaExhausted as e:
            llm_out = True
            print(f"   LLM quota used up -> the rest waits for the next run ({e})")
            rec.update(kept=False, drop_reason="llm_quota")

    # 1) records from an earlier run that are still waiting for the LLM
    waiting = [x for x in records if x.get("drop_reason") == "llm_quota"]
    if waiting and writer:
        print(f"labelling {len(waiting)} records left from an earlier run")
        for i, x in enumerate(waiting, 1):
            do_label(x)
            if i % 10 == 0 or i == len(waiting):  # a stopped labelling pass keeps what it wrote
                _save(out, records)
                print(f"   labelled {i}/{len(waiting)}: {sum(1 for r in waiting[:i] if r['kept'])} kept"
                      + (" (LLM quota used up)" if llm_out else ""), flush=True)
            if llm_out:  # the rest stays 'llm_quota' for the next run
                _save(out, records)
                break

    # 2) new patches
    todo = [e for e in entries if e.id not in done]
    print(f"{len(entries)} patches selected, {len(entries) - len(todo)} already done, {len(todo)} to do")
    t0 = time.time()
    for n_done, entry in enumerate(todo, 1):
        canon = canonical_patch(entry, r)
        st = parse_patch(canon, entry.category)
        print(f"\n== [{n_done}/{len(todo)}] {entry.name} ({entry.category}, {entry.author}, split={entry.split})")
        if st.uses_scene_b:
            print("   skipped: uses scene B")
            continue
        if mix == "macro" and not any(st.active.get(p) for p in MACRO_KNOBS):
            print("   skipped: no routed macro")
            continue
        before = r.render(canon)
        f0 = features(before, cfg)
        # Render-to-render noise (Surge randomness): largest change over 3 repeat renders, per feature.
        repeat_audio = [r.render(canon) for _ in range(3)]
        repeats = [delta(f0, features(a, cfg)) for a in repeat_audio]
        noise = {k: max(abs(d[k]) for d in repeats) for k in FEATURES}
        # waveform-level randomness left after repeatable rendering (0 = sample-identical; drift adds some)
        repeat_db = max(change_db(before, a) for a in repeat_audio)
        thr = noise_thresholds(noise)
        if args.research:  # published perceptual models (Audio Commons, MOSQITO); noise from one repeat render
            from .research_features import research_delta, research_features, research_thresholds
            rf0 = research_features(before, cfg.sample_rate)
            rthr = research_thresholds(research_delta(rf0, research_features(repeat_audio[0], cfg.sample_rate)))
        if args.audio != "none":
            _wav(out / "audio" / f"{entry.id}_before.wav", before, cfg.sample_rate)
        canon.save(out / "audio" / f"{entry.id}_before.fxp")
        patch_struct, patch_flat = patch_to_text(st, "structured"), patch_to_text(st, "flat")

        # One RNG per patch (seeded by run seed + patch id): results don't depend on run order or on
        # what happened to other patches.
        prng = random.Random(f"{args.seed}-{entry.id}")
        pool = build_pool(r, entry, args.pool_size, prng)
        new = []
        chord_before = None
        if mix == "recipe":
            redits = R.recipe_edits(st, canon, rmoves, rcounts, prng, args.edits_per_patch)
            todo_edits = [(x.edit, x) for x in redits]
        elif mix == "layer":
            todo_edits = [(x.edit, x) for x in LY.intent_edits(st, canon, prng, args.edits_per_patch)]
        else:
            todo_edits = [(e, None) for e in make_edits(st, pool, prng, args.edits_per_patch, moves, ranges, mix=mix,
                                                         block_stats=block_stats)]
        for j, (edit, rx) in enumerate(todo_edits):
            ex_id = f"{entry.id}_{j:02d}"
            intent = isinstance(rx, LY.IntentEdit)
            vol = edit.source == "volume"  # a plain volume change: loudness is the point, so it is never enlarged
            rr, b0, fb = r, before, f0  # renderer, "before" audio and its features for this edit
            if intent and rx.chord:
                chord_r = chord_r or SurgeRenderer(config=LY.CHORD)
                chord_before = chord_before if chord_before is not None else chord_r.render(canon)
                rr, b0, fb = chord_r, chord_before, features(chord_before, chord_r.config)
            # Too weak to hear clearly? Same knobs and direction, bigger step (x2, then x4). Not recipe steps:
            # their amounts are the tutorial's.
            for factor in ((1,) if rx or vol else (1, 2, 2)):
                cand = edit.scaled(factor, ranges)
                if factor > 1 and cand.changes == edit.changes:  # already at the knob limit
                    break
                edit = cand
                edited = edit.apply(canon).with_name(f"{canon.name} edit {j}")
                after = rr.render(edited)
                f1 = features(after, rr.config)
                d = guard_artifacts(delta(fb, f1), st, edit.changes)
                if strength(d, thr) >= MIN_STRENGTH:
                    break
            heard = audible(d, thr)
            strong = strength(d, thr) >= MIN_STRENGTH
            if intent:
                rx.check_audio(b0, after, rr.config.sample_rate, repeat_db)
            gate_ok = rx.gate_ok(d, thr) if rx else True
            quiet = too_quiet(fb, f1)
            targets = {t for c in edit.changes for t in KNOBS[c.param].targets}
            has_audio = args.audio == "all" or (
                args.audio == "sample" and int(hashlib.sha1(ex_id.encode()).hexdigest(), 16) % 1000 < args.audio_sample * 1000)
            timbre_db = change_db(b0, b0 + level_matched_residual(b0, after, cfg.sample_rate))
            if has_audio:
                _wav(out / "audio" / f"{ex_id}_after.wav", after, cfg.sample_rate)
                if b0 is not before:  # chord render: its own "before"
                    _wav(out / "audio" / f"{ex_id}_before.wav", b0, cfg.sample_rate)
                write_listening_aids(out / "audio", ex_id, b0, after, cfg.sample_rate)
            edited.save(out / "audio" / f"{ex_id}_after.fxp")

            rec = dict(id=ex_id, patch_id=entry.id, patch=entry.name, patch_path=entry.rel,
                       category=entry.category, author=entry.author, split=entry.split, **edit.to_dict(),
                       edit_text=edit_to_text(edit.as_tuples()), edit_human=edit_to_human(edit.as_tuples()),
                       features_before=fb, features_after=f1, delta=d, noise=noise, thresholds=thr, audible=heard,
                       change_db=change_db(b0, after), timbre_db=timbre_db, repeat_db=repeat_db, audio=has_audio,
                       target_features=sorted(targets), target_moved=bool(targets & set(heard)),
                       effect=describe(d, thr), effect_words=describe(d, thr, numbers=False, max_items=6),
                       strength=strength(d, thr), kept=strong and heard != ["loudness"] and gate_ok and not quiet,
                       drop_reason=("inaudible" if not heard else "level_only" if heard == ["loudness"]
                                    else "too_quiet" if quiet else "too_weak" if not strong
                                    else "recipe_gate" if not gate_ok else ""),
                       patch_text=patch_struct, patch_text_flat=patch_flat)
            if vol:  # kept when the loudness change is clearly heard (2x its threshold), whatever else moved
                ok = abs(d.get("loudness", 0.0)) >= 2 * thr["loudness"] and not quiet
                rec.update(kept=ok, drop_reason="" if ok else "too_quiet" if quiet else "too_weak")
            if intent:  # kept by its own audio check, whatever the features say
                rec.update(kept=gate_ok and not quiet, drop_reason="too_quiet" if quiet else "" if gate_ok
                           else "intent_check", intent_goal=rx.goal, intent_expect_text=rx.expect_text,
                           intent_info=rx.info, intent_check=rx.check, chord=rx.chord)
            if rx and not intent:  # what the tutorial step means (the request is written from it), and what was added first
                mv = rx.move
                rec.update(recipe_goal=mv["goal"], recipe_style=mv.get("style") or "",
                           recipe_expect_text=mv["expect_text"], recipe_expect=mv.get("expect") or {},
                           recipe_gate=rx.gate, recipe_source=mv["source"], foundation=rx.foundation)
            if rec["kept"] and args.research:
                from .research_features import describe_research
                rf1 = research_features(after, cfg.sample_rate)
                rd = research_delta(rf0, rf1)
                rec.update(research_before=rf0, research_after=rf1, ratings=describe_research(rd, rthr),
                           delta={**rec["delta"], **rd}, thresholds={**rec["thresholds"], **rthr})
            if rec["kept"]:
                do_label(rec)
            new.append(rec)
            mark = "keep" if rec["kept"] else "wait" if rec["drop_reason"] == "llm_quota" else "drop"
            src = (f"move{edit.move + 1}" if edit.source == "move" else
                   f"{edit.source}:{rec['intent_check']}" if intent else
                   f"tx:{edit.module}" if edit.source == "transplant" else
                   f"rcp:{edit.recipe}" if edit.source == "recipe" else edit.source)
            why = rec["drop_reason"] or ""
            print(f"   [{mark}] {src:6} {rec['edit_human'].replace(chr(10), ' | ')[:90]}  {why}")
            if rec.get("ratings"):
                print(f"          ratings: {rec['ratings']}")
            if rec.get("request"):
                parts = ", ".join(f"{x['id']}:{x['status']}" for x in rec.get("check_parts", []))
                print(f"          \"{rec['request']}\"  [{rec.get('check')}: {parts}]")
        records += new
        _save(out, records)
        el = time.time() - t0
        print(f"   ({el / 60:.1f} min, ~{el / n_done * (len(todo) - n_done) / 60:.0f} min left for audio)")

    _save(out, records)
    write_summary(out, records, writer)
    write_listening_page(out, [x for x in records if x.get("audio", True)])
    n_sft = sum(1 for x in records if x["kept"] and x.get("request"))
    print(f"\n{len(records)} edits, {n_sft} in sft.jsonl, "
          f"{sum(x.get('drop_reason') == 'llm_quota' for x in records)} waiting for LLM quota -> {out}")


def change_db(before, after) -> float:
    """Level of (after - before) relative to before, in dB. -inf = identical."""
    import numpy as np
    num = float(np.sqrt(((after - before) ** 2).mean()))
    den = float(np.sqrt((before ** 2).mean())) + 1e-12
    return 20 * np.log10(num / den) if num > 0 else -200.0


def level_matched_residual(before, after, sr: int, frame_s: float = 0.04):
    """after minus a time-varying gain x before (gain fitted per short frame, smoothly interpolated).

    A pure volume/envelope change leaves ~nothing; timbre (and phase) changes remain.
    """
    import numpy as np
    x, y = before.mean(0), after.mean(0)
    n = int(frame_s * sr)
    centers, gains = [], []
    for i in range(0, len(x) - n, n // 2):
        xs, ys = x[i:i + n], y[i:i + n]
        e = float(xs @ xs)
        if e > 1e-9:
            centers.append(i + n // 2)
            gains.append(float(xs @ ys) / e)
    if not centers:
        return after.copy()
    g = np.interp(np.arange(x.shape[0]), centers, gains)
    return after - g[None, :] * before


def write_listening_aids(folder: Path, ex_id: str, before, after, sr: int) -> float:
    """Write listening files for one edit; returns the timbre change in dB (vs the before level).

    {id}_diff.wav    after - before
    {id}_timbre.wav  after - (level-matched before): volume/envelope changes removed
    {id}_ab.wav      before, 0.6 s silence, after
    Both difference files use the same fixed gain (before's peak -> 0.5), so a small change sounds small.
    """
    import numpy as np
    gain = 0.5 / max(float(np.abs(before).max()), 1e-6)
    timbre = level_matched_residual(before, after, sr)
    _wav(folder / f"{ex_id}_diff.wav", (after - before) * gain, sr)
    _wav(folder / f"{ex_id}_timbre.wav", timbre * gain, sr)
    gap = np.zeros((2, int(0.6 * sr)), dtype=before.dtype)
    _wav(folder / f"{ex_id}_ab.wav", np.concatenate([before, gap, after], axis=1), sr)
    return change_db(before, before + timbre)


def write_summary(out: Path, records: list[dict], model) -> None:
    kept = [r for r in records if r["kept"]]
    c = lambda key, rs: ", ".join(f"{k}: {v}" for k, v in Counter(r.get(key, "") for r in rs).most_common())
    lines = [
        f"# Run summary\n",
        f"- LLM: {model.name if model else 'none (prompts only)'}",
        f"- edits: {len(records)}, kept: {len(kept)}, with text: {sum(bool(r.get('request')) for r in records)}",
        f"- drop reasons: {c('drop_reason', [r for r in records if not r['kept']]) or '-'}",
        f"- kept by source: {c('source', kept)}",
        f"- kept by family: {c('family', kept)}",
        f"- kept by style: {c('style', kept)}",
        f"- target feature moved (kept): {sum(r['target_moved'] for r in kept)}/{len(kept)}",
        f"- check (request vs measurements), all with text: {c('check', [r for r in records if r.get('request')])}",
        f"- kept with unmeasurable meaning ('unchecked'): {sum(bool(r.get('unchecked')) for r in kept)}/{len(kept)}",
        f"- written by: {c('llm', [r for r in records if r.get('request')])}",
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def write_listening_page(out: Path, records: list[dict]) -> None:
    rows = []
    for r in records:
        e = html.escape
        badge = {"move": f"PCA move {r.get('move', -1) + 1}", "pair": "preset pair", "random": "random",
                 "lfo": "new LFO routing", "transplant": f"transplant: {r.get('module', '')}"}.get(r["source"], r["source"])
        if r.get("partner"):
            badge += f" ← {r['partner']}"
        rows.append(f"""<tr class="{'keep' if r['kept'] or r.get('drop_reason') == 'llm_quota' else 'drop'} src-{r['source']}">
<td><span class="badge {r['source']}">{e(badge)}</span><br><b>{e(r['patch'])}</b><br><small>{e(r['category'])} · {e(r['family'])} · {e(r['amount'])}{f" · enlarged ×{r['scale']:g}" if r.get('scale', 1) > 1 else ""}<br>strength ×{r.get('strength', 0):.1f}</small></td>
<td><span class="lbl">before</span><audio controls preload="none" src="audio/{r['id'] if r.get('chord') else r['patch_id']}_before.wav"></audio><br>
    <span class="lbl">after</span><audio controls preload="none" src="audio/{r['id']}_after.wav"></audio><br>
    <span class="lbl">A→B</span><audio controls preload="none" src="audio/{r['id']}_ab.wav"></audio><br>
    <span class="lbl">diff</span><audio controls preload="none" src="audio/{r['id']}_diff.wav"></audio><br>
    <span class="lbl">timbre</span><audio controls preload="none" src="audio/{r['id']}_timbre.wav"></audio><br>
    <small>diff {r.get('change_db', 0):.0f} dB · timbre {r.get('timbre_db', 0):.0f} dB · randomness {(f"{r['repeat_db']:.0f} dB" if r.get('repeat_db', -200) > -150 else "none")}</small></td>
<td><pre>{e(r['edit_human'])}</pre><small>{e(r['effect_words'])}</small></td>
<td>{e(r.get('request', '')) or '<i>-</i>'}<br><small>{e(r.get('style', ''))}</small></td>
<td>{e(r.get('explanation', ''))}</td>
<td>{'kept' if r['kept'] else e(r['drop_reason'])}<br><small>{('check: ' + e(r['check']) + ' - ' + e(', '.join(x['id'] + ':' + x['status'] for x in r.get('check_parts', []))) + ((' | uncovered: ' + e(r['uncovered'])) if r.get('uncovered') else '')) if r.get('check') else ''}</small></td></tr>""")
    (out / "index.html").write_text(f"""<!doctype html><meta charset="utf-8"><title>SynthTeach run</title>
<style>body{{font:14px system-ui;margin:16px}}table{{border-collapse:collapse}}td{{border-top:1px solid #ccc;padding:8px;vertical-align:top}}
pre{{margin:0;font-size:12px}}tr.drop{{opacity:.55}}audio{{width:220px;height:30px}}
.badge{{display:inline-block;padding:2px 8px;border-radius:10px;font-size:12px;font-weight:600;margin-bottom:4px}}
.badge.move{{background:#7d3c98;color:#fff}}.badge.pair{{background:#d6eaf8;color:#1b4f72}}.badge.random{{background:#eee;color:#555}}.badge.lfo{{background:#fdebd0;color:#7e5109}}.badge.transplant{{background:#d5f5e3;color:#145a32}}
tr.src-move td:first-child{{border-left:4px solid #7d3c98}}
.filters button{{margin-right:6px}}.lbl{{display:inline-block;width:42px;font-size:11px;color:#666}}</style>
<h2>SynthTeach run</h2>
<p><small><b>A→B</b> = before, short gap, after. <b>diff</b> = after minus before. <b>timbre</b> = the same, but with the volume matched moment by moment first,
so pure volume/envelope changes disappear and only tone changes remain. Both play at the same fixed gain
(relative to the original sound), so small changes sound small.<br>
Numbers = level of each difference relative to the sound (dB); "randomness" = the same for two renders of the
unchanged patch (only oscillator drift is still random). A difference not clearly above randomness is mostly random.</small></p>
<p class="filters">Show: <button onclick="f('')">all</button><button onclick="f('src-move')">PCA moves only</button>
<button onclick="f('src-pair')">preset pairs</button><button onclick="f('src-random')">random</button>
<label><input type="checkbox" id="kept" onchange="f(cur)"> kept only</label></p>
<script>let cur='';function f(c){{cur=c;const k=document.getElementById('kept').checked;
document.querySelectorAll('tbody tr.keep,tbody tr.drop').forEach(r=>{{r.style.display=((!c||r.classList.contains(c))&&(!k||r.classList.contains('keep')))?'':'none'}})}}</script>
<table><thead><tr><th>Patch</th><th>Audio</th><th>Edit / measured</th><th>Request</th><th>Explanation</th><th>Status</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>""")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-patches", type=int, default=5)
    ap.add_argument("--edits-per-patch", type=int, default=4)
    ap.add_argument("--categories", nargs="+", default=DEFAULT_CATEGORIES)
    ap.add_argument("--split", default="train", choices=["train", "val", "test"])
    ap.add_argument("--patches", nargs="*", help="explicit patch paths relative to the Surge folder")
    ap.add_argument("--pool-size", type=int, default=30, help="candidate partners for preset-pair/transplant edits")
    ap.add_argument("--mix", choices=sorted(MIXES) + ["recipe", "layer"], default=None,
                    help="edit sources (edits.MIXES, or recipe: recipes.py); default v3 for a new run, the stored mix "
                         "when resuming")
    ap.add_argument("--no-llm", action="store_true", help="render and measure only; kept edits wait for a later run with an LLM (drop_reason llm_quota)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/runs/pilot")
    ap.add_argument("--audio", default="all", choices=["all", "sample", "none"],
                    help="listening WAVs for every edit, a random sample, or none (features are always computed)")
    ap.add_argument("--audio-sample", type=float, default=0.1, help="fraction of edits with WAVs when --audio sample")
    ap.add_argument("--no-resume", dest="resume", action="store_false", help="start over instead of continuing")
    ap.add_argument("--no-research", dest="research", action="store_false",
                    help="skip the published perceptual models (Audio Commons, MOSQITO): ~12 s per render")
    ap.add_argument("--recheck-only", action="store_true", help="only re-run the request check on --out")
    ap.add_argument("--refresh-text-only", action="store_true", help="only re-write the patch text on --out")
    ap.add_argument("--label-only", action="store_true",
                    help="only label the records waiting for the LLM (runs of copied records, e.g. two_effect.py)")
    ap.add_argument("--remeasure-only", action="store_true",
                    help="re-render and re-measure every record on --out (after a feature change), then re-check")
    ap.add_argument("--keep-research", action="store_true",
                    help="with --remeasure-only: keep the published-model readings (only features.py changed)")
    ap.add_argument("--shard", default="", help="with --remeasure-only: i/k, this process's share of the patches")
    ap.add_argument("--remeasure-merge", action="store_true",
                    help="write the shard files of a sharded --remeasure-only back to --out, then re-check")
    args = ap.parse_args(argv)
    if args.recheck_only:
        recheck(Path(args.out))
    elif args.refresh_text_only:
        refresh_patch_text(Path(args.out))
    elif args.remeasure_only:
        shard = tuple(int(x) for x in args.shard.split("/")) if args.shard else None
        remeasure(Path(args.out), research=args.research, keep_research=args.keep_research, shard=shard)
    elif args.remeasure_merge:
        remeasure_merge(Path(args.out))
    else:
        run(args)


if __name__ == "__main__":
    main()
