"""Reverb amount ("wet"), measured by switching the reverb off (2026-11-30).

Why: requests like "more space" / "drier" were checked against ac_reverb (Audio Commons), which is ~0/1 and stuck
at 1 for most patches: it read exactly no change in 79% of edits, 119 of 151 edits that change a reverb knob.
Our "tail" (energy after key-up) can't tell reverb from a long amp release.

Measure: render the patch as it is, and again with its reverb slots switched off (fx type -> off); the difference
is what the reverb adds. wet = level of that difference relative to the whole sound, in dB (floor -60 = no
reverb). A longer release is in both renders, so it cancels; more reverb mix, size or send raises it.
Only Reverb 1 / Reverb 2 slots (the reverbs our edits can change); other effects are left on.

Needs the patch, not only the audio, so it is measured on demand (two renders per patch) where a request asks
about reverb: delta(rec) = wet(after patch) - wet(before patch), cached in data/wet/cache.jsonl.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .fxp import SurgePatch
from .knobs import FX_SLOTS

REVERB_TYPES = {2, 11}  # Reverb 1, Reverb 2 (knobs.FX_TYPES)
FLOOR = -60.0
THRESHOLD = 3.0  # dB; first guess (see validate() in the module's test notes, docs/report_notes.md)
CACHE = Path("data/wet/cache.jsonl")


def reverb_slots(p: SurgePatch) -> list[int]:
    out = []
    for n in FX_SLOTS.values():
        try:
            if int(p.get(f"fx{n}_type")) in REVERB_TYPES:
                out.append(n)
        except (KeyError, ValueError, AttributeError):
            continue
    return out


def _db(x: float) -> float:
    return 10 * np.log10(x + 1e-20)


class Wet:
    def __init__(self, renderer=None):
        self._r = renderer
        self.cache: dict[str, float] = {}
        if CACHE.exists():
            for line in CACHE.open():
                x = json.loads(line)
                self.cache[x["key"]] = x["wet"]
        self.renders = 0

    @property
    def r(self):
        if self._r is None:
            from .render import SurgeRenderer
            self._r = SurgeRenderer()
        return self._r

    def level(self, p: SurgePatch) -> float:
        key = hashlib.sha1(p.to_bytes()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        slots = reverb_slots(p)
        if not slots:
            w = FLOOR
        else:
            full = self.r.render(p)
            dry_p = p
            for n in slots:
                dry_p = dry_p.set(f"fx{n}_type", 0)
            dry = self.r.render(dry_p)
            self.renders += 2
            e_full = float((full ** 2).mean())
            w = float(np.clip(_db(float(((full - dry) ** 2).mean())) - _db(e_full), FLOOR, 20.0)) if e_full > 0 else FLOOR
        self.cache[key] = w
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with CACHE.open("a") as fh:
            fh.write(json.dumps({"key": key, "wet": w}) + "\n")
        return w

    def delta(self, run_dir: Path, rec: dict) -> float | None:
        """wet(after) - wet(before) for a record of `run_dir`; None if its patch files are missing."""
        b = run_dir / "audio" / f"{rec['patch_id']}_before.fxp"
        a = run_dir / "audio" / f"{rec['id']}_after.fxp"
        if not (b.exists() and a.exists()):
            return None
        return self.level(SurgePatch.load(a)) - self.level(SurgePatch.load(b))
