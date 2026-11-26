"""Which knobs change together between similar presets (CLAUDE.md §8, steps 4-5).

    PYTHONPATH=src .venv/bin/python -m synthteach.cochange        # needs data/patch_table.parquet

1. For each (train-split, scene-A-only) patch, find its k nearest presets in the same category, comparing
   normalized values of knobs active in both.
2. Diff = neighbour - patch, kept only for knobs active in both (others missing).
3. Co-change: correlation of the diffs between knobs (+ = move together, - = move opposite).
4. PCA on the diffs: the main multi-knob "moves" real presets differ by. Saved for the edit generator.
Also saves each knob's 5th-95th percentile in real presets (edits stay inside it).

Outputs (data/eda/): cochange_corr.png, pca_moves.png, moves.json, knob_ranges.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .knobs import KNOBS
from .patch_table import ROOT, load_table

OUT = ROOT / "data" / "eda"
MOVES_FILE = OUT / "moves.json"
RANGES_FILE = OUT / "knob_ranges.json"


def analysis_knobs(df: pd.DataFrame, min_active: float = 0.05) -> list[str]:
    """Editable knobs that are active in at least `min_active` of patches."""
    return [p for p, k in KNOBS.items() if k.editable and not k.extra and df[f"act:{p}"].mean() >= min_active]


def knob_ranges(df: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """5th-95th percentile of each knob's raw value over patches where it is active."""
    out = {}
    for p in KNOBS:
        v = df.loc[df[f"act:{p}"], p]
        if len(v) >= 20:
            out[p] = (float(v.quantile(0.05)), float(v.quantile(0.95)))
    return out


def neighbour_diffs(df: pd.DataFrame, knobs: list[str], k: int = 5, min_shared: int = 5) -> pd.DataFrame:
    """One row per (patch, neighbour) pair; NaN where a knob is not active in both."""
    rows = []
    for cat, g in df.groupby("category"):
        X = g[[f"n:{p}" for p in knobs]].to_numpy(float)
        M = g[[f"act:{p}" for p in knobs]].to_numpy(bool)
        seen = set()
        for i in range(len(g)):
            both = M & M[i]
            n = both.sum(1)
            d = np.sqrt(((X - X[i]) ** 2 * both).sum(1) / np.maximum(n, 1))
            d[(n < min_shared) | (np.arange(len(g)) == i) | (d == 0)] = np.inf
            for j in np.argsort(d)[:k]:
                if not np.isfinite(d[j]) or (min(i, j), max(i, j)) in seen:
                    continue
                seen.add((min(i, j), max(i, j)))
                diff = np.where(both[j], X[j] - X[i], np.nan)
                rows.append(diff)
                rows.append(-diff)  # both directions: no arbitrary sign, mean ~ 0
    return pd.DataFrame(rows, columns=knobs)


def short(p: str) -> str:
    return KNOBS[p].label.replace("Amp env", "AmpEnv").replace("Filter env", "FiltEnv")


def plot_corr(corr: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [short(p) for p in corr.columns]
    fig, ax = plt.subplots(figsize=(11, 9.5))
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-0.6, vmax=0.6)
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_title("Co-change between similar presets (correlation of knob differences)\n"
                 "red = move together, blue = move opposite")
    fig.colorbar(im, ax=ax, shrink=0.7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_moves(moves: list[dict], path: Path, top: int = 6) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(moves), figsize=(3.2 * len(moves), 3.6), sharey=False)
    for ax, m in zip(np.atleast_1d(axes), moves):
        items = sorted(m["loadings"].items(), key=lambda kv: -abs(kv[1]))[:top][::-1]
        ax.barh([short(p) for p, _ in items], [v for _, v in items],
                color=["#c0392b" if v > 0 else "#2471a3" for _, v in items])
        ax.set_title(f"Move {m['index'] + 1} ({m['explained'] * 100:.0f}%)", fontsize=10)
        ax.tick_params(labelsize=8)
        ax.axvline(0, color="#888", lw=0.8)
    fig.suptitle("PCA of differences between similar presets: main multi-knob moves", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(n_moves: int = 8, k: int = 5) -> None:
    from sklearn.decomposition import PCA
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_table()
    df = df[(df.split == "train") & (~df.scene_b)]  # never learn anything from val/test patches
    knobs = analysis_knobs(df)
    ranges = knob_ranges(df)
    RANGES_FILE.write_text(json.dumps(ranges, indent=1))

    diffs = neighbour_diffs(df, knobs, k=k)
    print(f"{len(df)} train patches, {len(knobs)} knobs, {len(diffs) // 2} neighbour pairs")

    # Correlation needs enough pairs where both knobs are active, else rare knobs give spurious +-0.8.
    corr = diffs.corr(min_periods=300).fillna(0)
    plot_corr(corr, OUT / "cochange_corr.png")
    pairs = [(corr.iloc[i, j], knobs[i], knobs[j]) for i in range(len(knobs)) for j in range(i + 1, len(knobs))]
    print("\nStrongest co-changes:")
    for c, a, b in sorted(pairs, key=lambda t: -abs(t[0]))[:12]:
        print(f"  {c:+.2f}  {KNOBS[a].label}  &  {KNOBS[b].label}")

    # PCA on common knobs only (active in >= 40% of patches): rare knobs are mostly missing and
    # would only add noise. Diffs are standardized per knob (correlation PCA), so long-range knobs
    # like envelope times don't dominate; missing = 0 = "no change".
    pca_knobs = analysis_knobs(df, min_active=0.4)
    D = diffs[pca_knobs]
    std = D.std()
    X = (D / std).fillna(0).to_numpy()
    pca = PCA(n_components=n_moves).fit(X)
    proj_std = (X @ pca.components_.T).std(0)
    moves = []
    for i, (comp, ev, sd) in enumerate(zip(pca.components_, pca.explained_variance_ratio_, proj_std)):
        comp = comp if comp[np.argmax(np.abs(comp))] > 0 else -comp  # sign convention: biggest loading +
        moves.append(dict(index=i, explained=float(ev), proj_std=float(sd),
                          loadings={p: float(v) for p, v in zip(pca_knobs, comp)},
                          knob_std={p: float(std[p]) for p in pca_knobs}))
    MOVES_FILE.write_text(json.dumps(moves, indent=1))
    plot_moves(moves[:6], OUT / "pca_moves.png")
    print("\nPCA moves (top loadings):")
    for m in moves:
        top = sorted(m["loadings"].items(), key=lambda kv: -abs(kv[1]))[:4]
        print(f"  move {m['index'] + 1} ({m['explained'] * 100:4.1f}%): "
              + ", ".join(f"{KNOBS[p].label} {v:+.2f}" for p, v in top))
    print(f"\n-> {OUT}")


BLOCKS_FILE = OUT / "block_stats.json"


def block_stats(k: int = 5) -> dict:
    """Block-level co-change for module transplants (edits.module_blocks): for every train patch and each of
    its k nearest same-category presets, how far each copyable block (filter, amp env, unison, LFO, effect)
    differs. Saves the typical (median) size per block, which edits._compound uses to find the blocks in which
    a partner stands out (size / typical >= 1), and, as EDA, which blocks stand out together (lift).

        PYTHONPATH=src .venv/bin/python -c "from synthteach.cochange import block_stats; block_stats()"
    """
    from collections import Counter, defaultdict
    from itertools import combinations

    from .catalog import list_patches
    from .edits import block_size, module_blocks
    from .knobs import knob_vector
    from .patch_table import load_state
    from .render import SurgeRenderer
    r = SurgeRenderer()
    by_cat: dict[str, list] = defaultdict(list)
    for p in list_patches():
        if p.split != "train":  # never learn anything from val/test patches
            continue
        try:
            st = load_state(p, r)
        except Exception as e:
            print(f"  skip {p.rel}: {e}")
            continue
        if not st.uses_scene_b:
            by_cat[p.category].append(st)
    params = [p for p, kb in KNOBS.items() if kb.editable and not kb.extra]
    sizes: dict[str, list[float]] = defaultdict(list)
    pair_blocks = []  # per neighbour pair: {block: size}
    for cat, sts in by_cat.items():
        vecs = [knob_vector(s, params) for s in sts]
        X = np.array([v for v, _ in vecs], float)
        M = np.array([a for _, a in vecs], bool)
        for i, st in enumerate(sts):  # same metric as edits.ranked_partners
            both = M & M[i]
            n = both.sum(1)
            d = np.sqrt(((X - X[i]) ** 2 * both).sum(1) / np.maximum(n, 1))
            d[(n < 5) | (np.arange(len(sts)) == i) | (d == 0)] = np.inf
            for j in np.argsort(d)[:k]:
                if not np.isfinite(d[j]):
                    continue
                blocks = {}
                for m, ch in module_blocks(st, sts[j]):
                    blocks[m] = max(blocks.get(m, 0.0), block_size(ch))  # several LFOs: the biggest
                for m, s in blocks.items():
                    sizes[m].append(s)
                pair_blocks.append(blocks)
    typical = {m: float(np.median(v)) for m, v in sizes.items() if len(v) >= 30}
    # which blocks stand out (more different than usual) in the same neighbour pair
    out_sets = [{m for m, s in b.items() if m in typical and s >= typical[m]} for b in pair_blocks]
    n_out = Counter(min(len(s), 4) for s in out_sets)
    single = Counter(m for s in out_sets for m in s)
    joint = Counter(frozenset(c) for s in out_sets for c in combinations(sorted(s), 2))
    N = len(out_sets)
    together = sorted(((joint[frozenset((a, b))] / N) / ((single[a] / N) * (single[b] / N)), a, b,
                       joint[frozenset((a, b))]) for a, b in combinations(sorted(typical), 2)
                      if single[a] and single[b] and joint[frozenset((a, b))] >= 20)
    stats = dict(k=k, pairs=N, typical=typical, offered={m: len(v) / N for m, v in sizes.items()},
                 n_standing_out={str(n): c / N for n, c in sorted(n_out.items())},
                 together=[dict(blocks=[a, b], lift=round(l, 2), pairs=c) for l, a, b, c in sorted(together, reverse=True)])
    OUT.mkdir(parents=True, exist_ok=True)
    BLOCKS_FILE.write_text(json.dumps(stats, indent=1))
    print(f"{sum(map(len, by_cat.values()))} train patches, {N} neighbour pairs")
    print("typical block size (median) and how often a near pair has the block to copy:")
    for m in sorted(typical, key=lambda m: -stats["offered"][m]):
        print(f"  {m:12} {typical[m]:.3f}   {stats['offered'][m] * 100:3.0f}%")
    print("blocks standing out per pair:", {n: f"{v * 100:.0f}%" for n, v in stats["n_standing_out"].items()})
    print("stand out together (lift > 1: more often than chance):")
    for t in stats["together"]:
        print(f"  {t['lift']:.2f}  {' + '.join(t['blocks'])}  ({t['pairs']} pairs)")
    print(f"-> {BLOCKS_FILE}")
    return stats


def load_block_stats() -> dict | None:
    return json.loads(BLOCKS_FILE.read_text()) if BLOCKS_FILE.exists() else None


def load_moves() -> list[dict]:
    return json.loads(MOVES_FILE.read_text())


def load_ranges() -> dict[str, tuple[float, float]]:
    return {k: tuple(v) for k, v in json.loads(RANGES_FILE.read_text()).items()}


if __name__ == "__main__":
    run()
