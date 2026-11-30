"""Do our requests' spectral words mean what people mean? A check against crowd-sourced EQ curves (2026-11-30).

Source: SocialFX (Zheng, Seetharaman & Pardo, ACM MM 2016), which includes the SocialEQ data (Cartwright & Pardo,
ISMIR 2013): people taught an EQ a word ("warm", "muffled") by rating EQ'd versions of a guitar, piano or drum clip;
each contribution is a 40-band relative EQ curve (20 Hz-20 kHz) + a consistency score. Downloaded from the paper's
link (bit.ly/1WmTP6v -> Dropbox socialfx_data.zip, 8.9 MB) into data/external/socialfx/ (not in git).

Per crowd word (English, >= MIN_CONTRIB contributions):
    crowd agreement   mean pairwise correlation of its contributors' curves (do people agree what it means?)
    signature         mean curve (weighted by consistency) -> our 7 bands (mean dB-like value per band, then the
                      median across bands removed, as our band deltas are) + tilt (slope vs log2 frequency)
Per labelled request using the word (base form or comparative), with its direction from the words around it
("less muddy", "too harsh", a complaint "it sounds muffled" -> -1; "brighter", "make it warm" -> +1):
    measured agreement   is the measured band change on the crowd's side? sign(dot(direction x signature, delta)),
                         over the bands measured in this edit (masked bands are 0 and drop out)
    checker              which band / brighter / darker parts the checker read from the request
Chance level: the same agreement with a random other crowd word's signature.

    PYTHONPATH=src .venv/bin/python -m synthteach.socialfx_check
Writes data/socialfx/report.md and data/socialfx/words.json.
"""
from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

RAW = Path("data/external/socialfx/raw/eq_contributions.csv")
OUT = Path("data/socialfx")
RUNS = ["train_v1", "pilot_v3", "pilot_v4", "train_v2", "train_v3", "train_types", "train_drive",
        "val_v1", "val_v2", "val_v3", "val_types"]
FREQS = [20, 50, 83, 120, 161, 208, 259, 318, 383, 455, 537, 628, 729, 843, 971, 1114, 1273, 1452, 1652, 1875,
         2126, 2406, 2719, 3070, 3462, 3901, 4392, 4941, 5556, 6244, 7014, 7875, 8839, 9917, 11124, 12474, 13984,
         15675, 17566, 19682]
BANDS = {"sub": (20, 60), "bass": (60, 250), "lowmid": (250, 500), "mid": (500, 2000),
         "uppermid": (2000, 4000), "presence": (4000, 8000), "air": (8000, 20001)}
MIN_CONTRIB = 5
MIN_OURS = 10
# words whose use in our requests is not about the spectrum (tempo, level, genre)
NOT_SPECTRAL = {"fast", "slow", "loud", "quiet", "rock", "flat", "happy", "sad", "fun", "funky", "love"}
NEG = {"less", "not", "too", "no", "reduce", "without", "lose", "tame", "remove", "fewer", "overly", "kill",
       "away", "rid", "nor", "n't", "never", "instead", "rather", "off", "than"}
POS = {"more", "make", "want", "need", "needs", "should", "could", "add", "bring", "give", "bit", "little", "extra"}
# the word is about the note's start, not the overall tone ("that bright burst at the start")
ONSET = {"burst", "snap", "attack", "start", "hit", "transient", "click", "pluck", "onset", "spike"}


def load_crowd() -> dict[str, list[tuple[float, np.ndarray]]]:
    by: dict[str, list] = defaultdict(list)
    for r in list(csv.reader(RAW.open()))[1:]:
        if r[1] == "English":  # columns: descriptor, language, audio id, consistency, 40 band values
            by[r[0].strip().lower()].append((float(r[3]), np.array([float(x) for x in r[4:]])))
    return by


def signature(contribs) -> tuple[np.ndarray, float, float]:
    """(7-band signature with the median removed, tilt per octave, crowd agreement)."""
    C = np.array([c for _, c in contribs])
    w = np.array([max(s, 0.05) for s, _ in contribs])
    mean = (w[:, None] * C).sum(0) / w.sum()
    f = np.array(FREQS, float)
    bands = np.array([mean[(f >= lo) & (f < hi)].mean() for lo, hi in BANDS.values()])
    bands -= np.median(bands)
    tilt = float(np.polyfit(np.log2(f), mean, 1)[0])
    agree = float(np.corrcoef(C)[np.triu_indices(len(C), 1)].mean()) if len(C) > 1 else float("nan")
    return bands, tilt, agree


def forms(w: str) -> set[str]:
    out = {w, w + "er", w + "r", w + w[-1] + "er"}
    if w.endswith("y"):
        out.add(w[:-1] + "ier")
    return out


def direction(tokens: list[str], i: int, style: str) -> int:
    """+1 = asks for more of the word, -1 = less, 0 = about the onset (left out). A rough rule: its mistakes make
    the agreement below look worse than it is, not better."""
    if ONSET & set(tokens[i + 1:i + 4]):
        return 0
    before = tokens[max(0, i - 4):i]
    if NEG & set(before):
        return -1
    if tokens[i].endswith("er") and len(tokens[i]) > 4:  # a comparative asks for more of it
        return 1
    if style == "complaint" and not (POS & set(before)):
        return -1
    return 1


def load_requests() -> list[dict]:
    out = []
    for run in RUNS:
        for line in open(f"data/runs/{run}/examples.jsonl"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("request") and r.get("delta") and r.get("check_parts") is not None:
                r["_run"] = run
                out.append(r)
    return out


def main() -> None:
    from .decompose import CHANGES
    crowd = load_crowd()
    sigs = {w: signature(c) for w, c in crowd.items() if len(c) >= MIN_CONTRIB}
    reqs = load_requests()
    band_ids = {k: (v[0], v[1]) for k, v in CHANGES.items() if v[0] in BANDS}
    names = list(BANDS)
    rng = random.Random(0)
    words = {}
    for w, (sig, tilt, agree) in sigs.items():
        if w in NOT_SPECTRAL:
            continue
        fs = forms(w)
        hits = []
        for r in reqs:
            toks = re.findall(r"[a-z]+(?:'[a-z]+)?", r["request"].lower().replace("n't", " n't"))
            idx = [i for i, t in enumerate(toks) if t in fs]
            if not idx:
                continue
            d = direction(toks, idx[0], r.get("style", ""))
            if d == 0:
                continue
            delta = np.array([r["delta"].get(b, 0.0) for b in names])
            valid = delta != 0
            if valid.sum() < 3:
                continue
            dot = float((d * sig[valid]) @ delta[valid])
            other = sigs[rng.choice([x for x in sigs if x != w and x not in NOT_SPECTRAL])][0]
            dot_chance = float((d * other[valid]) @ delta[valid])
            checker = Counter()
            for p in r["check_parts"]:
                if p["id"] in band_ids:
                    feat, sign = band_ids[p["id"]]
                    checker[f"{'+' if sign > 0 else '-'}{feat}"] += 1 if p["weight"] == "main" else 0.5
                elif p["id"] in ("brighter", "darker"):
                    checker[p["id"]] += 1 if p["weight"] == "main" else 0.5
            bright = r["delta"].get("brightness", 0.0)
            hits.append(dict(key=f"{r['_run']}/{r['id']}", dir=d, kept=bool(r.get("kept") and r.get("check") == "match"),
                             agree=dot > 0, chance=dot_chance > 0, bright_agree=(bright * d * tilt) > 0,
                             checker=dict(checker), request=r["request"]))
        if len(hits) < MIN_OURS:
            continue
        top_up, top_down = names[int(np.argmax(sig))], names[int(np.argmin(sig))]
        chk = Counter()
        for h in hits:  # the checker's reading, flipped to "the word itself" (direction removed)
            for k, v in h["checker"].items():
                if k in ("brighter", "darker"):
                    k2 = k if h["dir"] > 0 else {"brighter": "darker", "darker": "brighter"}[k]
                else:
                    k2 = k if h["dir"] > 0 else ({"+": "-", "-": "+"}[k[0]] + k[1:])
                chk[k2] += v
        words[w] = dict(
            n_crowd=len(crowd[w]), crowd_agreement=round(agree, 2), tilt=round(tilt, 3),
            signature={b: round(float(x), 2) for b, x in zip(names, sig)}, crowd_up=top_up, crowd_down=top_down,
            n_requests=len(hits), n_kept=sum(h["kept"] for h in hits),
            measured_agree=round(float(np.mean([h["agree"] for h in hits])), 2),
            measured_agree_kept=round(float(np.mean([h["agree"] for h in hits if h["kept"]] or [np.nan])), 2),
            measured_agree_dropped=round(float(np.mean([h["agree"] for h in hits if not h["kept"]] or [np.nan])), 2),
            chance=round(float(np.mean([h["chance"] for h in hits])), 2),
            brightness_agree=round(float(np.mean([h["bright_agree"] for h in hits])), 2),
            checker_top=[k for k, _ in chk.most_common(3)],
            examples=[h["request"] for h in hits[:3]])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "words.json").write_text(json.dumps(words, indent=1))
    order = sorted(words, key=lambda w: -words[w]["n_requests"])
    lines = ["| word | people | crowd agreement | crowd: up / down | crowd tilt | our requests (kept) | "
             "bands agree | chance | kept / dropped agree | brightness agrees | checker reads |",
             "|" + "---|" * 11]
    for w in order:
        x = words[w]
        lines.append(f"| {w} | {x['n_crowd']} | {x['crowd_agreement']} | {x['crowd_up']} / {x['crowd_down']} | "
                     f"{'brighter' if x['tilt'] > 0 else 'darker'} | {x['n_requests']} ({x['n_kept']}) | "
                     f"{x['measured_agree']:.0%} | {x['chance']:.0%} | {x['measured_agree_kept']:.0%} / "
                     f"{x['measured_agree_dropped']:.0%} | {x['brightness_agree']:.0%} | {', '.join(x['checker_top'])} |")
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
