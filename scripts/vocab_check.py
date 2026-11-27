"""Timbre words from the literature vs the words in our generated requests (all written vs kept after the check).
Run from the repo:  .venv/bin/python scripts/vocab_check.py   (2026-11-26; see docs/report_notes.md)"""
import glob, json, re, collections
# word -> (regex stem, source). Sources: Z = Zacharakis et al. 2012; RH = Reymore & Huron 2020 scales;
# PD = Pratt & Doak 1976; H = Howard (via Zacharakis); HY = Hayes et al. 2022 (synth); AC = Audio Commons models;
# SL = synth / producer slang (not from a study)
W = {
 "bright": (r"bright", "Z RH PD AC"), "dark": (r"dark", "Z"), "dull": (r"dull", "Z PD"), "brilliant": (r"brillian", "Z RH"),
 "sparkling": (r"sparkl", "RH"), "warm": (r"warm", "Z PD AC"), "cold": (r"cold", "PD"), "rough": (r"rough", "Z AC"),
 "smooth": (r"smooth", "Z"), "harsh": (r"harsh", "Z RH"), "shrill": (r"shrill", "Z RH"), "sharp": (r"sharp", "Z AC"),
 "soft": (r"soft", "Z HY"), "gentle": (r"gentl", "H"), "clear": (r"clear|clarity", "Z HY"), "pure": (r"pure", "PD HY"),
 "rich": (r"rich", "Z PD"), "full": (r"full(?!y)", "Z"), "thick": (r"thick", "Z RH HY"), "thin": (r"thin(?!g)", "H"),
 "dense": (r"dens", "Z"), "compact": (r"compact", "Z"), "heavy": (r"heav", "RH"), "deep": (r"deep|depth", "RH AC"),
 "hollow": (r"hollow", "Z RH"), "nasal": (r"nasal", "Z RH HY"), "reedy": (r"reed", "HY"), "pinched": (r"pinch", "RH"),
 "buzzy": (r"buzz", "RH"), "metallic": (r"metal", "Z RH H"), "brassy": (r"brass", "RH"), "woody": (r"wood", "RH H"),
 "noisy": (r"nois", "RH"), "percussive": (r"percuss", "H"), "rumbling": (r"rumbl", "HY"), "singing": (r"singing|vocal", "HY"),
 "watery": (r"water|fluid|liquid", "HY"), "boomy": (r"boom", "AC"), "reverberant": (r"reverb|echo", "AC"),
 "sweet": (r"sweet", "Zacharakis 2025"), "fresh": (r"fresh", "Zacharakis 2025"),
 "fat": (r"\bfat", "SL"), "punchy": (r"punch", "SL"), "airy": (r"\bair|breath", "SL"), "muddy": (r"mud", "SL"),
 "tinny": (r"tinn", "SL"), "crisp": (r"crisp", "SL"), "glassy": (r"glass", "SL"), "gritty": (r"grit|dirt|crunch", "SL"),
 "lush": (r"lush", "SL"), "wobbly": (r"wobbl|wobbl|pulsing|throb", "SL"), "squelchy": (r"squelch|acid", "SL"),
 "aggressive": (r"aggress", "SL"), "dreamy": (r"dream|ethereal", "SL"), "analog": (r"analog", "SL"),
 "round": (r"round", "SL"), "wide": (r"wide|wider|width|spacious", "SL"), "distant": (r"distan|far away", "SL"),
 "bell-like": (r"\bbell", "SL"), "plucky": (r"pluck", "SL"),
}


def main():
    written, kept = [], []
    for f in glob.glob("data/runs/*/examples.jsonl"):
        for l in open(f):
            try: r = json.loads(l)
            except json.JSONDecodeError: continue
            if r.get("request"):
                written.append(r["request"].lower())
                if r.get("kept") and r.get("check") == "match": kept.append(r["request"].lower())
    cnt = lambda reqs, rx: sum(1 for t in reqs if re.search(r"\b(?:" + rx + ")", t))
    rows = [(w, cnt(written, rx), cnt(kept, rx), src) for w, (rx, src) in W.items()]
    print(f"{len(written)} written requests, {len(kept)} kept (check = match)\n")
    print(f"{'word':12} {'written':>7} {'kept':>5} {'kept%':>6}  source")
    for w, a, b, s in sorted(rows, key=lambda t: -t[2]):
        print(f"{w:12} {a:7} {b:5} {(f'{100*b/a:.0f}%' if a else '-'):>6}  {s}")
    json.dump(rows, open("data/eda/vocab_rows.json", "w"))


if __name__ == "__main__":
    main()
