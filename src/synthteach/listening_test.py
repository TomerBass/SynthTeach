"""Listening test to calibrate the 'audible' thresholds (CLAUDE.md §6: hand-check edits by ear).

    PYTHONPATH=src .venv/bin/python -m synthteach.listening_test build            # -> data/listening/calib_v1/
    PYTHONPATH=src .venv/bin/python -m synthteach.listening_test analyze RESULTS.json

For each feature, one deliberate change on a plain saw (Surge "Init Saw", low-pass at ~2.5 kHz) is rendered at
four sizes: 0.5x, 1x, 2x and 4x the feature's current threshold (chosen from a sweep of the knob so the
*measured* change hits those sizes). Six catch pairs with no change measure false alarms. Pairs are shuffled and
blind: the listener answers "changed / no change / not sure" and may say in their own words what changed.
Answers are kept in the browser and downloaded as JSON at the end.

Analysis: per feature, the smallest size that was heard, with every larger size also heard, is taken as the
audible size; the proposed threshold = that size x the current threshold (a single listener and one repeat per
size is a coarse calibration, so the result is a correction factor, not a precise JND).
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .features import THRESHOLDS, delta, features
from .textbook import base_patch, insert_fx

OUT = Path("data/listening/calib_v1")
LEVELS = (0.5, 1.0, 2.0, 4.0)
T = np.log2


@dataclass
class Series:
    feature: str
    setup: dict[str, float]
    param: str                       # knob swept in "after" (or "route:<target>:<source>" for an LFO depth)
    grid: list[float]
    before_value: float | None = None  # param value in "before" (default: as in setup / base)
    fx: tuple | None = None
    extra_after: dict[str, float] = field(default_factory=dict)


LP = {"a_filter1_type": 2, "a_filter1_cutoff": 30.0}
SERIES = [
    Series("loudness", LP, "a_vca_level", [-0.25, -0.5, -0.75, -1, -1.5, -2, -3, -4, -6], before_value=0.0),
    Series("brightness", LP, "a_filter1_cutoff", [29, 28, 27, 26, 24, 22, 19, 15, 10, 4], before_value=30.0),
    Series("resonance", {**LP, "a_filter1_cutoff": 20.0, "a_filter1_resonance": 0.0}, "a_filter1_resonance",
           [0.05, 0.1, 0.2, 0.3, 0.45, 0.55, 0.6, 0.65, 0.7, 0.75, 0.9]),
    Series("attack", LP, "a_env1_attack", [T(x) for x in (0.008, 0.011, 0.013, 0.016, 0.02, 0.03, 0.045, 0.06, 0.12, 0.25, 0.5)],
           before_value=-8.0),
    Series("release", {**LP, "a_env1_release": T(0.03)}, "a_env1_release",
           [T(x) for x in (0.035, 0.045, 0.06, 0.08, 0.12, 0.2, 0.35, 0.6)]),
    Series("noisiness", {**LP, "a_mute_noise": 0, "a_level_noise": 0.0}, "a_level_noise",
           [0.3, 0.45, 0.55, 0.6, 0.7, 0.8, 0.9, 1.0]),
    Series("spread", {**LP, "a_osc1_param6": 3, "a_osc1_param5": 0.0}, "a_osc1_param5",
           [0.003, 0.005, 0.01, 0.02, 0.035, 0.05, 0.08, 0.12, 0.18, 0.27, 0.4]),
    Series("tremolo", {**LP, "a_lfo0_rate": T(5.0), "a_lfo0_shape": 0, "a_lfo0_magnitude": 1.0},
           "route:a_level_o1:17", [-0.005, -0.01, -0.02, -0.035, -0.05, -0.08, -0.12, -0.2, -0.3]),
    Series("vibrato", {**LP, "a_lfo0_rate": T(5.5), "a_lfo0_shape": 0, "a_lfo0_magnitude": 1.0},
           "route:a_pitch:17", [0.01, 0.02, 0.035, 0.05, 0.08, 0.12, 0.2, 0.3, 0.5]),
    Series("echo", LP, "fx1_p10", [0.003, 0.006, 0.01, 0.02, 0.04, 0.07, 0.1, 0.15, 0.22, 0.32, 0.45, 0.6], before_value=0.0,
           fx=(1, "Delay", "Basic 1-8", {10: 0.0})),
    Series("bass", {**LP, "a_filter2_type": 5, "a_filter2_cutoff": -45.0}, "a_filter2_cutoff",
           [-40, -36, -33, -30, -27, -24, -20, -15, -10]),
]


def _patch(base, s: Series, value: float | None):
    p = base
    if s.fx:
        p = insert_fx(p, *s.fx)
    for k, v in s.setup.items():
        p = p.set(k, v)
    if value is None:
        return p
    if s.param.startswith("route:"):
        _, tgt, src = s.param.split(":")
        return p.set_route(tgt, int(src), value)
    p = p.set(s.param, value)
    for k, v in s.extra_after.items():
        p = p.set(k, v)
    return p


def build(out: Path = OUT, seed: int = 0) -> Path:
    import soundfile as sf
    from .pipeline import _wav
    from .render import SurgeRenderer
    r = SurgeRenderer()
    cfg, sr = r.config, r.config.sample_rate
    (out / "audio").mkdir(parents=True, exist_ok=True)
    base = base_patch(r)
    trials = []
    for s in SERIES:
        bp = _patch(base, s, s.before_value)
        before = r.render(bp)
        f0 = features(before, cfg)
        sweep = []
        for v in s.grid:
            after = r.render(_patch(base, s, v))
            d = delta(f0, features(after, cfg))
            sweep.append((abs(d[s.feature]) / THRESHOLDS[s.feature], v, after))
        print(f"{s.feature:11} sweep ratios: " + " ".join(f"{x:.2f}" for x, _, _ in sweep))
        for lvl in LEVELS:
            ratio, v, after = min(sweep, key=lambda t: abs(np.log((t[0] + 1e-3) / lvl)))
            tid = hashlib.sha1(f"{s.feature}-{lvl}".encode()).hexdigest()[:8]
            gap = np.zeros((2, int(0.6 * sr)))
            _wav(out / "audio" / f"{tid}.wav", np.concatenate([before, gap, after], axis=1), sr)
            trials.append(dict(id=tid, feature=s.feature, level=lvl, measured_ratio=round(float(ratio), 2),
                               value=float(v), threshold=THRESHOLDS[s.feature], catch=False))
        s.before_audio = before
    rng = random.Random(seed)
    for s in rng.sample(SERIES, 6):  # catch trials: the same sound twice
        tid = hashlib.sha1(f"catch-{s.feature}".encode()).hexdigest()[:8]
        gap = np.zeros((2, int(0.6 * sr)))
        _wav(out / "audio" / f"{tid}.wav", np.concatenate([s.before_audio, gap, s.before_audio], axis=1), sr)
        trials.append(dict(id=tid, feature=s.feature, level=0.0, measured_ratio=0.0, value=None,
                           threshold=THRESHOLDS[s.feature], catch=True))
    rng.shuffle(trials)
    (out / "manifest.json").write_text(json.dumps(trials, indent=1))
    _page(out, trials)
    print(f"{len(trials)} pairs -> {out / 'index.html'}")
    return out / "index.html"


def _page(out: Path, trials: list[dict]) -> None:
    items = "".join(f"""
<section class="trial" data-id="{t['id']}"><div class="num">{i + 1}</div>
<div class="body"><audio controls preload="none" src="audio/{t['id']}.wav"></audio>
<div class="answers">
<label><input type="radio" name="a{t['id']}" value="changed"> Changed</label>
<label><input type="radio" name="a{t['id']}" value="same"> No change</label>
<label><input type="radio" name="a{t['id']}" value="unsure"> Not sure</label></div>
<input class="words" type="text" placeholder="Optional: what changed, in your own words" aria-label="What changed">
</div></section>""" for i, t in enumerate(trials))
    (out / "index.html").write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Listening Calibration</title>
<style>
:root {{ color-scheme: light; --surface:#fcfcfb; --ink:#0b0b0b; --ink2:#52514e; --line:#e4e3df; --soft:#f3f2ee; --accent:#2a78d6; }}
body {{ background: var(--surface); color: var(--ink); font: 15px/1.5 -apple-system, system-ui, sans-serif;
       max-width: 760px; margin: 0 auto; padding: 24px 16px 120px; }}
h1 {{ font-size: 24px; margin: 0 0 6px; }} .intro {{ color: var(--ink2); }}
.trial {{ display: flex; gap: 14px; border: 1px solid var(--line); border-radius: 10px; padding: 12px 14px; margin: 12px 0; }}
.trial.done {{ border-color: var(--accent); }}
.num {{ font-weight: 700; color: var(--ink2); min-width: 26px; padding-top: 6px; }}
.body {{ flex: 1; min-width: 0; }} audio {{ width: 100%; height: 34px; }}
.answers {{ display: flex; flex-wrap: wrap; gap: 6px 18px; margin: 8px 0 6px; }}
.words {{ width: 100%; box-sizing: border-box; padding: 6px 8px; border: 1px solid var(--line); border-radius: 6px; font: inherit; }}
.bar {{ position: fixed; left: 0; right: 0; bottom: 0; background: #fff; border-top: 1px solid var(--line);
        padding: 10px 16px; display: flex; gap: 14px; align-items: center; justify-content: center; }}
button {{ font: inherit; padding: 8px 14px; border-radius: 8px; border: 0; background: var(--accent); color: #fff; cursor: pointer; }}
</style>
<h1>Listening Calibration</h1>
<p class="intro">Each clip plays a sound, a short gap, then the same sound again — sometimes slightly changed,
sometimes identical. Use headphones at a comfortable fixed volume. For each pair, answer whether anything changed
(listen as often as you like). Optionally write what changed in your own words. About 20 minutes; answers are
saved in this browser as you go. When done, press <b>Download results</b>.</p>
{items}
<div class="bar"><span id="progress">0 / {len(trials)} answered</span><button id="dl">Download results</button></div>
<script>
const KEY = "synthteach_calib_v1";
let store = {{}};
try {{ store = JSON.parse(localStorage.getItem(KEY) || "{{}}"); }} catch (e) {{}}
const save = () => {{ try {{ localStorage.setItem(KEY, JSON.stringify(store)); }} catch (e) {{}} }};
const trials = [...document.querySelectorAll(".trial")];
function refresh() {{
  let n = 0;
  trials.forEach(t => {{ const a = store[t.dataset.id]; if (a && a.answer) {{ n++; t.classList.add("done"); }} }});
  document.getElementById("progress").textContent = n + " / " + trials.length + " answered";
}}
trials.forEach(t => {{
  const id = t.dataset.id, a = store[id] || {{}};
  t.querySelectorAll("input[type=radio]").forEach(r => {{
    if (a.answer === r.value) r.checked = true;
    r.addEventListener("change", () => {{ store[id] = {{...(store[id] || {{}}), answer: r.value, t: Date.now()}}; save(); refresh(); }});
  }});
  const w = t.querySelector(".words"); w.value = a.words || "";
  w.addEventListener("input", () => {{ store[id] = {{...(store[id] || {{}}), words: w.value}}; save(); }});
  t.querySelector("audio").addEventListener("play", () => {{ store[id] = {{...(store[id] || {{}}), plays: ((store[id] || {{}}).plays || 0) + 1}}; save(); }});
}});
document.getElementById("dl").onclick = () => {{
  const blob = new Blob([JSON.stringify({{version: "calib_v1", answers: store}}, null, 1)], {{type: "application/json"}});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = "synthteach_listening_results.json"; a.click();
}};
refresh();
</script></html>""")


def analyze(results_path: str | Path, out: Path = OUT) -> None:
    trials = {t["id"]: t for t in json.loads((out / "manifest.json").read_text())}
    ans = json.loads(Path(results_path).read_text())["answers"]
    catch = [ans.get(t["id"], {}).get("answer") for t in trials.values() if t["catch"]]
    print(f"catch pairs (identical): answered 'changed' in {sum(a == 'changed' for a in catch)}/{len(catch)}")
    by_f: dict[str, list] = {}
    for tid, t in trials.items():
        if not t["catch"]:
            by_f.setdefault(t["feature"], []).append((t["level"], t["measured_ratio"], ans.get(tid, {}).get("answer"),
                                                      ans.get(tid, {}).get("words", "")))
    print(f"\n{'feature':11} {'heard at sizes (x threshold)':34} proposed threshold")
    proposal = {}
    for f, rows in by_f.items():
        rows.sort()
        heard = [a == "changed" for _, _, a, _ in rows]
        idx = next((i for i in range(len(rows)) if all(heard[i:])), None)
        if idx is None:
            prop, note = THRESHOLDS[f] * 4 * 1.5, "never reliably heard: raise (> 4x)"
        else:
            prop, note = THRESHOLDS[f] * rows[idx][1], f"heard from {rows[idx][1]:.2f}x"
        proposal[f] = prop
        marks = " ".join(f"{m:.1f}{'✓' if h else '·'}" for (_, m, _, _), h in zip(rows, heard))
        print(f"{f:11} {marks:34} {THRESHOLDS[f]:g} -> {prop:.3g}   ({note})")
        for lvl, m, a, w in rows:
            if w:
                print(f"{'':13}{m:.1f}x: \"{w}\"")
    (out / "proposed_thresholds.json").write_text(json.dumps(proposal, indent=1))
    print(f"\n-> {out / 'proposed_thresholds.json'}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["analyze"]:
        analyze(sys.argv[2])
    else:
        build()
