"""List the Surge XT patch library, drop unsuitable categories, and split by patch (train/val/test).

The split is a deterministic hash of the patch's relative path, so it never changes between runs
and is decided before any data is generated.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

SURGE_ROOT = Path("/Library/Application Support/Surge XT")

# Init/teaching patches and patches that need special input (CLAUDE.md §4).
EXCLUDE = {"Templates", "Tutorials", "MPE", "Splits", "Vocoder"}
# Sequenced material is hard to describe; excluded for now (revisit later).
EXCLUDE_SEQUENCED = {"Drums", "Rhythms", "Sequences"}

SPLIT_FRACTIONS = (("train", 0.8), ("val", 0.1), ("test", 0.1))


@dataclass(frozen=True)
class PatchEntry:
    path: Path
    name: str
    category: str
    author: str
    source: str  # factory | 3rdparty

    @property
    def rel(self) -> str:
        return str(self.path.relative_to(SURGE_ROOT))

    @property
    def id(self) -> str:
        """Short stable id, safe for filenames."""
        return hashlib.sha1(self.rel.encode()).hexdigest()[:10]

    @property
    def split(self) -> str:
        return split_of(self.rel)


def split_of(key: str) -> str:
    u = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    acc = 0.0
    for name, frac in SPLIT_FRACTIONS:
        acc += frac
        if u < acc:
            return name
    return SPLIT_FRACTIONS[-1][0]


def list_patches(root: Path = SURGE_ROOT, exclude_sequenced: bool = True) -> list[PatchEntry]:
    skip = EXCLUDE | (EXCLUDE_SEQUENCED if exclude_sequenced else set())
    out = []
    for f in sorted((root / "patches_factory").glob("*/*.fxp")):
        out.append(PatchEntry(f, f.stem, f.parent.name, "Surge Team", "factory"))
    for f in sorted((root / "patches_3rdparty").glob("*/*/*.fxp")):
        out.append(PatchEntry(f, f.stem, f.parent.name, f.parent.parent.name, "3rdparty"))
    return [p for p in out if p.category not in skip]
