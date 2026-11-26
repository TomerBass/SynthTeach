"""Build the patch table: one row per patch, every catalogue knob (raw + normalized) and its active flag.

    PYTHONPATH=src .venv/bin/python -m synthteach.patch_table      # ~3 min for ~2,500 patches

Each patch is loaded into Surge and read back (canonical values; see SurgeRenderer.canonicalize).
The canonical XML is cached in data/cache/canonical/, so later steps don't need the plugin.
Output: data/patch_table.parquet
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .catalog import PatchEntry, list_patches
from .fxp import SurgePatch
from .knobs import KNOBS, PatchState, parse_patch

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "cache" / "canonical"
TABLE = ROOT / "data" / "patch_table.parquet"


def canonical_patch(entry: PatchEntry, renderer=None) -> SurgePatch:
    """Canonical patch from cache, or via Surge (needs `renderer`) and then cached."""
    f = CACHE / f"{entry.id}.fxp"
    if f.exists():
        return SurgePatch.load(f)
    if renderer is None:
        raise FileNotFoundError(f"{entry.rel} not cached; pass a SurgeRenderer")
    p = renderer.canonicalize(entry.path)
    p.save(f)
    return p


def load_state(entry: PatchEntry, renderer=None) -> PatchState:
    return parse_patch(canonical_patch(entry, renderer), entry.category)


def build(entries: list[PatchEntry] | None = None) -> pd.DataFrame:
    from .render import SurgeRenderer
    entries = entries or list_patches()
    r = SurgeRenderer()
    rows, failed = [], []
    for i, e in enumerate(entries):
        try:
            st = load_state(e, r)
        except Exception as ex:  # broken third-party files must not stop the build
            failed.append((e.rel, str(ex)[:80]))
            continue
        row = dict(id=e.id, name=e.name, category=e.category, author=e.author, source=e.source,
                   split=e.split, rel=e.rel, scene_b=st.uses_scene_b,
                   osc_types="/".join(str(st.osc_type(i)) for i in (1, 2, 3) if st.osc_on(i)),
                   filter1_type=int(st.v("a_filter1_type")), ws_type=int(st.v("a_ws_type")))
        for p, k in KNOBS.items():
            row[p] = st.v(p)
            row[f"n:{p}"] = k.norm(st.v(p))
            row[f"act:{p}"] = bool(st.active[p])
        rows.append(row)
        if (i + 1) % 250 == 0:
            print(f"  {i + 1}/{len(entries)}")
    df = pd.DataFrame(rows)
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(TABLE)
    print(f"{len(df)} patches -> {TABLE}  ({len(failed)} failed)")
    for f in failed[:10]:
        print("  failed:", *f)
    return df


def load_table() -> pd.DataFrame:
    return pd.read_parquet(TABLE)


if __name__ == "__main__":
    build()
