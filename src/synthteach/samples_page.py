"""A page of generated examples next to their full measurement vectors (new edit types first).

    PYTHONPATH=src .venv/bin/python -m synthteach.samples_page data/runs/pilot_v3 data/runs/pilot_v4

Writes data/runs/samples.html. Each example: the edit, the LLM's request and explanation, the check result, audio
players (when the run kept audio) and the measurement vector: every feature's change divided by its audibility
threshold (|value| >= 1 = audible), our 32 features and the research ratings (Audio Commons, MOSQITO).
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

from . import features as F
from .research_features import NAMES as R_NAMES, R_THRESHOLDS, R_WORDS

UP, DOWN, MUTED = "#2a78d6", "#eb6834", "#c9c7c0"
GROUP_OF = {"loudness": "Spectrum", "brightness": "Spectrum", "tilt": "Spectrum", "rolloff": "Spectrum",
            **{b: "Bands" for b in F.BANDS}, "resonance": "Spectrum",
            **{k: "Harmonics" for k in ("fundamental", "oddeven", "harmslope", "richness", "spread", "noisiness")},
            **{k: "Envelope & space" for k in ("attack", "decay", "sustain", "release", "tail", "echo")},
            **{k: "Movement" for k in ("onset_bright", "sweep_time", "movement", "tremolo", "beating", "vibrato",
                                       "mod_rate")},
            "width": "Stereo", "correlation": "Stereo"}


def is_new_type(r: dict) -> bool:
    return r["source"] == "lfo" or any(c["param"].startswith(("fx_", "mod_", "a_send")) or c["param"].endswith("_shape")
                                       for c in r["changes"]) or any(f in r["audible"] for f in ("echo", "vibrato"))


def _bar(name: str, ratio: float, label: str) -> str:
    v = max(min(ratio, 8.0), -8.0)
    heard = abs(ratio) >= 1
    color = (UP if v > 0 else DOWN) if heard else MUTED
    w = abs(v) / 8 * 50  # percent of the full width; centre line at 50 %
    left = 50 if v >= 0 else 50 - w
    return (f'<div class="row{" heard" if heard else ""}"><span class="fname">{html.escape(name)}</span>'
            f'<span class="track"><span class="tick" style="left:{50 - 50 / 8:.2f}%"></span>'
            f'<span class="tick" style="left:{50 + 50 / 8:.2f}%"></span><span class="mid"></span>'
            f'<span class="bar" style="left:{left:.2f}%;width:{max(w, 0.4):.2f}%;background:{color}"></span></span>'
            f'<span class="val">{html.escape(label)}</span></div>')


def vector(r: dict) -> str:
    thr = r.get("thresholds") or F.noise_thresholds(r["noise"])
    rows, last = [], None
    for k in F.FEATURES:
        g = GROUP_OF[k]
        if g != last:
            rows.append(f'<div class="grp">{g}</div>')
            last = g
        d = r["delta"].get(k, 0.0)
        ratio = d / thr.get(k, F.THRESHOLDS[k])
        up, down, fmt = F._WORDS[k]
        val = fmt.format(2 ** d if k in F._LOG2 else d)
        rows.append(_bar(k, ratio, f"{ratio:+.1f}×  {val}"))
    if any(k in r["delta"] for k in R_NAMES):
        rows.append('<div class="grp">Research ratings (Audio Commons · MOSQITO)</div>')
        for k in R_NAMES:
            d = r["delta"].get(k, 0.0)
            ratio = d / thr.get(k, R_THRESHOLDS[k])
            rows.append(_bar(k.replace("ac_", "AC ").replace("mq_", "MQ ").replace("_", " "), ratio, f"{ratio:+.1f}×  {d:+.2f}"))
    return '<div class="vec">' + "".join(rows) + "</div>"


def card(r: dict, run: Path, page_dir: Path) -> str:
    e = html.escape
    rel = Path("..") / run.name if page_dir != run.parent else Path(run.name)
    audio = ""
    if (run / "audio" / f"{r['id']}_after.wav").exists():
        audio = f"""<div class="players"><span>before</span><audio controls preload="none" src="{rel}/audio/{r['patch_id']}_before.wav"></audio>
<span>after</span><audio controls preload="none" src="{rel}/audio/{r['id']}_after.wav"></audio>
<span>A→B</span><audio controls preload="none" src="{rel}/audio/{r['id']}_ab.wav"></audio></div>"""
    parts = ", ".join(f"{p['id']} ({p['weight']}): {p['status']}" for p in r.get("check_parts", []))
    verdict = r.get("check", "—")
    tag = {"lfo": "new LFO routing", "pair": "preset pair", "move": "PCA move", "random": "random", "transplant": "module transplant"}.get(r["source"], r["source"])
    kept = "in training set" if r["kept"] and r.get("request") else f"dropped: {r['drop_reason']}"
    return f"""<section class="card"><div class="head"><span class="tag">{e(tag)}</span>
<b>{e(r['patch'])}</b> <span class="muted">({e(r['category'])}, {e(run.name)} · {e(r['id'])})</span>
<span class="status {'ok' if r['kept'] else 'no'}">{e(kept)}</span></div>
<pre class="edit">{e(r['edit_human'])}</pre>
<div class="req">“{e(r.get('request', ''))}”</div>
<div class="muted small">{e(r.get('explanation', ''))}</div>
<div class="small"><b>Measured facts given to the LLM:</b> {e(r['effect_words'])}<br>
<b>Perceptual ratings:</b> {e(r.get('ratings', 'not measured for this record'))}<br>
<b>Check:</b> {e(verdict)} — {e(parts)}{(' · uncovered: ' + e(r['uncovered'])) if r.get('uncovered') else ''}</div>
{audio}{vector(r)}</section>"""


def build(runs: list[Path], out: Path = Path("data/runs/samples.html"), only_new: bool = True) -> Path:
    cards = []
    for run in runs:
        for r in map(json.loads, (run / "examples.jsonl").open()):
            if r.get("request") and (not only_new or is_new_type(r)):
                cards.append(card(r, run, out.parent))
    out.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Sample Examples</title>
<style>
:root {{ color-scheme: light; }} body {{ background:#fcfcfb; color:#0b0b0b; font:15px/1.5 -apple-system,system-ui,sans-serif;
  max-width: 920px; margin: 0 auto; padding: 24px 16px 60px; }}
.card {{ border:1px solid #e4e3df; border-radius:10px; padding:14px; margin:16px 0; }}
.head {{ display:flex; flex-wrap:wrap; gap:6px 10px; align-items:baseline; }} .muted {{ color:#52514e; }} .small {{ font-size:13px; margin:6px 0; }}
.tag {{ font-size:11px; font-weight:600; padding:1px 8px; border-radius:9px; background:#eef4fc; color:#1f5fae; }}
.status {{ margin-left:auto; font-size:12px; font-weight:600; }} .status.ok {{ color:#0f6e56; }} .status.no {{ color:#a4431b; }}
pre.edit {{ background:#f3f2ee; border-radius:6px; padding:6px 8px; font-size:12.5px; white-space:pre-wrap; margin:8px 0; }}
.req {{ font-size:16px; margin:6px 0; }}
.players {{ display:flex; flex-wrap:wrap; gap:6px 10px; align-items:center; margin:8px 0; }} .players span {{ font-size:12px; color:#52514e; }}
audio {{ height:30px; width:220px; max-width:100%; }}
.vec {{ margin-top:10px; font-size:12px; columns: 2 380px; column-gap: 28px; }}
.grp {{ font-weight:600; color:#52514e; margin:6px 0 2px; break-after: avoid; }}
.row {{ display:flex; align-items:center; gap:6px; height:17px; break-inside: avoid; color:#8a8880; }} .row.heard {{ color:#0b0b0b; }}
.fname {{ width:92px; flex:none; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
.track {{ position:relative; flex:1; height:9px; background:#f3f2ee; border-radius:2px; min-width:90px; }}
.mid {{ position:absolute; left:50%; top:-2px; bottom:-2px; width:1px; background:#b4b2a9; }}
.tick {{ position:absolute; top:-2px; bottom:-2px; width:0; border-left:1px dashed #b4b2a9; }}
.bar {{ position:absolute; top:1px; height:7px; border-radius:2px; }}
.val {{ width:150px; flex:none; text-align:right; font-variant-numeric: tabular-nums; }}
</style>
<h1>Sample Examples</h1>
<p class="muted">New edit types (LFO routings, effects, LFO shapes) and edits that moved echo or vibrato. Bars: each
feature's change divided by its audibility threshold, centre = no change, dashed lines = ±1× (audible),
clipped at ±8×. <span style="color:{UP}">■</span> went up · <span style="color:{DOWN}">■</span> went down ·
<span style="color:{MUTED}">■</span> below threshold. {len(cards)} examples.</p>
{''.join(cards)}</html>""")
    return out


if __name__ == "__main__":
    print(build([Path(a) for a in sys.argv[1:]]))
