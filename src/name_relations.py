"""Find Surge XT patches whose names are related (e.g. 'Bass' and 'Massive Bass', 'FM Bass 1' and 'FM Bass 2')."""
import re, csv, sys
from collections import defaultdict
from pathlib import Path

ROOT = Path("/Library/Application Support/Surge XT")
OUT = Path(__file__).resolve().parent.parent / "data"

def load():
    rows = []
    for f in sorted(ROOT.glob("patches_factory/*/*.fxp")):
        rows.append(dict(name=f.stem, source="factory", author="Surge Team", category=f.parent.name, path=str(f.relative_to(ROOT))))
    for f in sorted(ROOT.glob("patches_3rdparty/*/*/*.fxp")):
        rows.append(dict(name=f.stem, source="3rdparty", author=f.parent.parent.name, category=f.parent.name, path=str(f.relative_to(ROOT))))
    return rows

ROMAN = {"i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x"}

def tokens(name):
    return re.findall(r"[a-z0-9]+", name.lower())

def stem(toks):
    """Drop trailing version markers: numbers, roman numerals, v2, mk2, a/b."""
    t = list(toks)
    while len(t) > 1 and (t[-1].isdigit() or t[-1] in ROMAN or re.fullmatch(r"(v|mk|ver)\d+", t[-1]) or len(t[-1]) == 1):
        t.pop()
    if len(t) == 1:  # 'Bass2' -> 'bass'
        m = re.fullmatch(r"([a-z]+?)\d+", t[0])
        if m: t = [m.group(1)]
    return " ".join(t)

def contains(short, long):
    """True if token list `short` appears as a contiguous run inside `long` (and is shorter)."""
    n = len(short)
    return n < len(long) and any(long[i:i + n] == short for i in range(len(long) - n + 1))

def main():
    rows = load()
    for r in rows:
        r["tokens"] = tokens(r["name"])
        r["stem"] = stem(r["tokens"])

    # 1) Variant series: same stem, different full names (FM Bass 1/2/3, Sub 1/2/3)
    by_stem = defaultdict(list)
    for r in rows:
        by_stem[r["stem"]].append(r)
    series = {s: g for s, g in by_stem.items() if s and len({r["name"].lower() for r in g}) > 1}

    # 2) Containment: one stem is a whole-word phrase inside another name ('bass' in 'massive bass')
    stems = sorted(by_stem)
    stem_toks = {s: s.split() for s in stems}
    contained = defaultdict(set)  # base stem -> set of longer stems
    for a in stems:
        ta = stem_toks[a]
        if not ta: continue
        for b in stems:
            if a != b and contains(ta, stem_toks[b]):
                contained[a].add(b)

    # Write: one row per (group, patch)
    out = OUT / "patch_name_relations.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["relation", "group", "group_size", "role", "name", "category", "author", "source", "path"])
        for s, g in sorted(series.items(), key=lambda kv: -len(kv[1])):
            for r in sorted(g, key=lambda r: r["name"]):
                w.writerow(["series", s, len(g), "variant", r["name"], r["category"], r["author"], r["source"], r["path"]])
        for a, bs in sorted(contained.items(), key=lambda kv: -len(kv[1])):
            members = [(r, "base") for r in by_stem[a]] + [(r, "contains_base") for b in sorted(bs) for r in by_stem[b]]
            for r, role in members:
                w.writerow(["contains", a, len(members), role, r["name"], r["category"], r["author"], r["source"], r["path"]])

    # Summary
    in_series = {r["path"] for g in series.values() for r in g}
    in_contain = {r["path"] for a, bs in contained.items() for s in [a, *bs] for r in by_stem[s]}
    print(f"patches: {len(rows)}")
    print(f"series groups: {len(series)}  patches in them: {len(in_series)}")
    print(f"containment groups: {len(contained)}  patches in them: {len(in_contain)}")
    print(f"patches with any relation: {len(in_series | in_contain)}")
    print("\nTop series:")
    for s, g in sorted(series.items(), key=lambda kv: -len(kv[1]))[:15]:
        print(f"  {s!r:28} {len(g):3}  e.g. {', '.join(sorted({r['name'] for r in g})[:5])}")
    print("\nTop containment bases:")
    for a, bs in sorted(contained.items(), key=lambda kv: -len(kv[1]))[:15]:
        print(f"  {a!r:20} {len(bs):3} longer names  e.g. {', '.join(sorted(bs)[:5])}")
    print(f"\nwritten: {out}")

if __name__ == "__main__":
    main()
