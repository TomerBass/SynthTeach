"""The floor of the "request pass" metric (2026-12-11): what do edits that ignore the request score?

    random    as many changes as our model made on that request; each is a (knob, direction) drawn from the training
              edits' main changes by how often they occur, applied like the keyword baseline does (first matching
              active knob not at its limit, the change's median training step). Mean of SEEDS draws per request.
    swapped   our model's own edits given to the wrong request: each request is scored with the edits the model made
              for the other requests on the same patch (mean over them), next to its own edit on the same items.
              Same patch, same kind and size of edit, so the difference is what reading the request adds.

    PYTHONPATH=src .venv/bin/python -m synthteach.floor        # after learn_test score
Output: data/floor/rows_random_<seed>.jsonl, rows_swapped.jsonl, score.log
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from .baselines import RANGES_FILE, Keyword, load_ranges
from .evaluate import Scorer
from .learn_test import OUT as LT, _key, split

OUT = Path("data/floor")
MODEL_ROWS = LT / "rows_lora_units_n_3169.jsonl"
SEEDS = 3


class RandomEdit(Keyword):
    """The keyword baseline's way of applying a change, with the changes drawn at random instead of voted for."""

    def draw(self, n: int, st, rng: random.Random) -> list[tuple[str, float]]:
        labels, weights = zip(*self.label_n.items())
        out: dict[str, float] = {}
        for _ in range(50 * n):
            if len(out) == n:
                break
            for p, new in self.realize(rng.choices(labels, weights)[0], st) or []:
                out.setdefault(p, new)
        return list(out.items())


def _mean_ci(x: list[float], n: int = 2000) -> str:
    """Mean (%) of per-request values with a bootstrap 95% interval over requests."""
    a = np.array(x) * 100
    m = a[np.random.default_rng(0).integers(0, len(a), (n, len(a)))].mean(1)
    return f"{a.mean():.1f}% ({np.quantile(m, 0.025):.1f}, {np.quantile(m, 0.975):.1f})"


def main() -> None:
    train, val, _, _ = split()
    ours = [json.loads(line) for line in MODEL_ROWS.open()]
    assert [f"{r['run']}/{r['id']}" for r in ours] == [_key(r) for r in val], "model rows are of another val set"
    OUT.mkdir(parents=True, exist_ok=True)
    scorer, lines = Scorer(), []

    by_patch = defaultdict(list)
    for i, r in enumerate(val):
        by_patch[r["_run"], r["patch_id"]].append(i)
    own, other = [], []
    with (OUT / "rows_swapped.jsonl").open("w") as f:
        for i, r in enumerate(val):
            rows = [scorer.score(r, ours[j]["pred"]) for j in by_patch[r["_run"], r["patch_id"]] if j != i]
            if rows:
                own.append(float(ours[i]["request"]))
                other.append(float(np.mean([x["request"] for x in rows])))
                f.writelines(json.dumps(x) + "\n" for x in rows)
    lines.append(f"swapped requests, same patch (n={len(own)}): own edit {_mean_ci(own)}, another request's edit "
                 f"{_mean_ci(other)}, difference {_mean_ci([a - b for a, b in zip(own, other)])}")
    print(lines[-1], flush=True)

    rnd = RandomEdit(train, load_ranges() if RANGES_FILE.exists() else {})
    passed = np.zeros((SEEDS, len(val)))
    for seed in range(SEEDS):
        rng, rows = random.Random(seed), []
        for r, o in zip(val, ours):
            rows.append(scorer.score(r, rnd.draw(max(len(o["pred"]), 1), scorer.patch(r)[1], rng)))
        passed[seed] = [r["request"] for r in rows]
        (OUT / f"rows_random_{seed}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"  random, seed {seed}: {passed[seed].mean():.1%}, valid {np.mean([r['valid'] for r in rows]):.0%}", flush=True)
    diff = [float(o["request"]) - m for o, m in zip(ours, passed.mean(0))]
    lines.append(f"random edits, {SEEDS} draws (n={len(val)}): {_mean_ci(list(passed.mean(0)))}; our model minus random "
                 f"{_mean_ci(diff)}")
    (OUT / "score.log").write_text("\n".join(lines) + f"\nrenders: {scorer.renders} new\n")
    print(lines[-1], f"\nrenders: {scorer.renders} new")


if __name__ == "__main__":
    main()
