"""Spoken A/B test pages (2026-11-29, CLAUDE.md §10): pairs from TEST-split patches, answered by voice.

Each pair is one audible edit (data/runs/test_pilot, rendered with --no-llm, never labelled or trained on). Play order
is random per pair: A = before and B = after (truth = the edit) or the reverse (truth = its inverse). Both sounds are
loudness-matched (pyloudnorm, -20 LUFS) so "louder" is not the cue (listening calibration 2026-11-23: level changes
were never described as volume).

v1 (Tomer's own pilot, done 2026-11-29): one answer per pair to "What would you change in the first sound (A) to get
    the second (B)?", word list shown (logged per take). Answers: data/listening/pilot_v1/answers/.
v2 (for testers): one recording per pair that answers both questions, said as comparisons:
    1. "How is A different from B?" ("A is more ... than B")   2. "How is B different from A?" ("B is more ... than A")
    An LLM later splits it into the two directions and turns each into a request (A-vs-B -> the request on B's sound,
    B-vs-A -> the request on A's sound), so every pair gives two test items. The word list starts hidden on every
    pair; "Need word ideas?" opens it, and the log records per answer whether it was open while recording.

    PYTHONPATH=src .venv/bin/python -m synthteach.pilot_test build [--version 2]
    PYTHONPATH=src .venv/bin/python -m synthteach.pilot_test serve [--version 2]     # http://localhost:8765 (Chrome)
    PYTHONPATH=src .venv/bin/python -m synthteach.pilot_test transcribe [--version 2]
The answer key is data/listening/pilot_v<N>_key.json, outside the served folder.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import soundfile as sf

RUN = Path("data/runs/test_pilot")
PICK = ["a509170583_01", "a8bb2fc9b2_00", "7bb8f12c04_01", "034c90472c_00", "5a7ccc2eaa_00",
        "d4f26e88ae_01", "53880771b2_00", "52dc9e46b5_01", "c99cc72295_00", "518c987f52_01"]
QUESTION = "What would you change in the first sound (A) to get the second (B)?"  # v1
SIDES = {"AvsB": "How is A different from B?", "BvsA": "How is B different from A?"}  # v2
LUFS = -20.0
PORT = 8765


def paths(version: int) -> tuple[Path, Path]:
    return Path(f"data/listening/pilot_v{version}"), Path(f"data/listening/pilot_v{version}_key.json")


def _match(x: np.ndarray, sr: int) -> np.ndarray:
    import pyloudnorm as pyln
    y = pyln.normalize.loudness(x, pyln.Meter(sr).integrated_loudness(x), LUFS)
    peak = float(np.max(np.abs(y)))
    return y / peak * 0.95 if peak > 0.95 else y


def build(version: int, seed: int = 29) -> None:
    out, key_path = paths(version)
    recs = {r["id"]: r for r in map(json.loads, (RUN / "examples.jsonl").open())}
    rng = random.Random(seed)
    order = PICK[:]
    rng.shuffle(order)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    (out / "answers").mkdir(exist_ok=True)
    key = []
    for i, rid in enumerate(order, 1):
        r = recs[rid]
        before, sr = sf.read(RUN / "audio" / f"{r['patch_id']}_before.wav")
        after, _ = sf.read(RUN / "audio" / f"{rid}_after.wav")
        flip = rng.random() < 0.5  # True: A = after, B = before -> A->B is the inverse edit
        a, b = (after, before) if flip else (before, after)
        for name, x in (("A", a), ("B", b)):  # each sound to the same loudness (one gain per pair would keep the gap)
            sf.write(out / "audio" / f"pair_{i:02d}_{name}.wav", _match(x, sr), sr, subtype="PCM_16")
        key.append(dict(pair=i, id=rid, patch=r["patch"], category=r["category"], source=r["source"],
                        a_is="after" if flip else "before", truth="inverse of the edit" if flip else "the edit",
                        edit=r["edit_human"], effect=r["effect_words"]))
    from .llm import LEXICON  # the 76 timbre words of the writer-hint A/B (listening studies + studio words)
    page = (PAGE_V1 if version == 1 else PAGE_V2).replace("__N__", str(len(order))).replace("__Q__", QUESTION)
    (out / "index.html").write_text(page.replace("__WORDS__", json.dumps(LEXICON)))
    key_path.write_text(json.dumps(dict(version=version, question=QUESTION if version == 1 else SIDES,
                                        lufs=LUFS, pairs=key), indent=1))
    print(f"{len(order)} pairs -> {out}/ (key: {key_path})")


def make_handler(out: Path):
    class Handler(SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(out), **kw)

        def do_POST(self):  # POST /save/<pair>?ext=webm&words=0|1[&side=AvsB|BvsA]   body = the recording
            m = re.fullmatch(r"/save/(\d{1,2})\?ext=(webm|mp4|ogg|wav)&words=([01])(?:&side=(AvsB|BvsA))?", self.path)
            if not m:
                self.send_error(404)
                return
            data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            ans = out / "answers"
            ans.mkdir(exist_ok=True)
            stem = f"pair_{int(m[1]):02d}" + (f"_{m[4]}" if m[4] else "")
            take = len(list(ans.glob(f"{stem}_take*"))) + 1  # every take is kept; the last one counts
            path = ans / f"{stem}_take{take}.{m[2]}"
            path.write_bytes(data)
            with (ans / "log.jsonl").open("a") as fh:  # words_shown: was the word list on screen for this answer?
                fh.write(json.dumps(dict(pair=int(m[1]), side=m[4], file=path.name, words_shown=m[3] == "1",
                                         time=time.strftime("%Y-%m-%d %H:%M:%S"))) + "\n")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"saved": path.name, "bytes": len(data)}).encode())

        def log_message(self, fmt, *args):
            if self.command == "POST":
                super().log_message(fmt, *args)
    return Handler


def serve(version: int, port: int = PORT) -> None:
    out, _ = paths(version)
    print(f"open http://localhost:{port} in Chrome (answers -> {out / 'answers'})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), make_handler(out)).serve_forever()


GLOSSARY = ("Comparing two synth sounds, A and B. Synth terms: filter, cutoff, resonance, attack, decay, sustain, "
            "release, envelope, unison, detune, LFO, vibrato, tremolo, reverb, delay, chorus, stereo, mono, lows, mids, "
            "highs, sub, transient. ")


def transcribe(version: int, model: str = "small.en") -> None:
    """Every take with faster-whisper (local, CPU); the last take of each pair (and side) is the answer.
    The prompt (synth terms + the word list) only helps spelling."""
    from faster_whisper import WhisperModel
    from .llm import LEXICON
    out, _ = paths(version)
    w = WhisperModel(model, device="cpu", compute_type="int8")
    prompt = GLOSSARY + "Timbre words: " + ", ".join(LEXICON) + "."
    texts, last = {}, {}
    files = sorted((out / "answers").glob("pair_*_take*.*"),
                   key=lambda f: (f.name.rsplit("_take", 1)[0], int(re.search(r"_take(\d+)", f.name)[1])))
    for f in files:
        # decode with the ffmpeg CLI (faster-whisper's own PyAV call fails with the installed av 19)
        pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                             capture_output=True, check=True).stdout
        segs, _ = w.transcribe(np.frombuffer(pcm, np.float32), language="en", initial_prompt=prompt, beam_size=5,
                               vad_filter=True)
        texts[f.name] = " ".join(s.text.strip() for s in segs).strip()
        last[f.name.rsplit("_take", 1)[0]] = f.name  # files are in take order: the last one wins
        print(f"{f.name}: {texts[f.name]}", flush=True)
    res = dict(model=model, takes=texts, answers={k: dict(file=n, text=texts[n]) for k, n in sorted(last.items())})
    (out / "answers" / "transcripts.json").write_text(json.dumps(res, indent=1))
    print(f"-> {out / 'answers' / 'transcripts.json'}")


CSS = r"""
:root{--bg:#f6f5f2;--card:#fff;--ink:#1d1d1f;--mute:#6b6b70;--line:#e2e0da;--acc:#2f5bd3;--rec:#d23b2f;--ok:#1f8a4c}
@media (prefers-color-scheme:dark){:root{--bg:#141416;--card:#1f1f23;--ink:#ececef;--mute:#9a9aa2;--line:#33333a;--acc:#7c9cff;--rec:#ff6b5e;--ok:#4cc27e}}
*{box-sizing:border-box}[hidden]{display:none!important}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.45 -apple-system,system-ui,sans-serif}
main{max-width:640px;margin:0 auto;padding:28px 16px 48px}
h1{font-size:20px;margin:0 0 4px}.q{color:var(--mute);margin:0 0 20px}
.dots{display:flex;gap:6px;margin:0 0 18px;flex-wrap:wrap}.dot{width:26px;height:26px;border-radius:50%;border:1px solid var(--line);
display:grid;place-items:center;font-size:12px;color:var(--mute);cursor:pointer;background:var(--card)}
.dot.cur{border-color:var(--acc);color:var(--acc);font-weight:600}.dot.done{background:var(--ok);border-color:var(--ok);color:#fff}
.dot.half{border-color:var(--ok);color:var(--ok)}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:22px}
.pair{font-size:14px;color:var(--mute);margin:0 0 6px}.ask{font-size:19px;font-weight:600;margin:0 0 16px}
.row{display:flex;gap:10px;flex-wrap:wrap;margin:0 0 18px}
button{font:inherit;border-radius:10px;border:1px solid var(--line);background:var(--card);color:var(--ink);padding:12px 18px;cursor:pointer}
button:hover{border-color:var(--acc)}button.playing{border-color:var(--acc);color:var(--acc)}
.recb{width:100%;padding:18px;font-size:17px;font-weight:600;background:var(--rec);border-color:var(--rec);color:#fff}
.recb.on{animation:pulse 1s infinite}@keyframes pulse{50%{opacity:.7}}.recb.saved{background:var(--card);color:var(--ok);border-color:var(--ok)}
.status{min-height:24px;margin:12px 0 0;color:var(--mute);font-size:14px}.status.ok{color:var(--ok)}
.nav{display:flex;justify-content:space-between;margin-top:18px}
.words{margin-top:16px}.words p{margin:0 0 8px;color:var(--mute);font-size:14px}
.chips{display:flex;flex-wrap:wrap;gap:6px}.chips span{border:1px solid var(--line);border-radius:999px;padding:3px 10px;
font-size:14px;background:var(--card)}#tw{font-size:14px;padding:8px 12px}
.side{border-top:1px solid var(--line);padding-top:16px;margin-top:16px}.side h3{font-size:17px;margin:0 0 2px}
.side .say{color:var(--mute);margin:0 0 10px;font-size:15px}.mini{font-size:14px;padding:6px 12px;margin-top:8px}
.keys{color:var(--mute);font-size:13px;margin-top:22px}kbd{border:1px solid var(--line);border-radius:4px;padding:0 5px;font-size:12px}
"""

PAGE_V1 = "<!-- v1 page: see git history (2026-11-29); kept as built in data/listening/pilot_v1/index.html -->"

PAGE_V2 = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SynthTeach A/B listening</title><style>""" + CSS + r"""</style></head><body><main>
<h1>A/B listening</h1>
<p class="q">Each pair has two synth sounds, A and B. Listen to both as often as you like, then press record and
answer both questions in one go, in your own words. Say how much, too ("a bit", "much").</p>
<div class="dots" id="dots"></div>
<div class="card">
  <p class="pair" id="label"></p>
  <div class="row">
    <button id="pa">▶ A</button><button id="pb">▶ B</button><button id="pab">▶ A then B</button>
  </div>
  <div class="side"><h3>1. How is A different from B?</h3><p class="say">Say: “A is more … than B”, “A is less … than B”</p>
    <h3>2. How is B different from A?</h3><p class="say">Say: “B is more … than A”, “B is less … than A”</p></div>
  <button class="recb" id="rec">● Record answer</button>
  <div class="status" id="status"></div>
  <div class="row" style="margin:12px 0 0" id="mine" hidden><button id="pm">▶ My answer</button></div>
</div>
<p style="margin-top:14px"><button id="tw">Need word ideas?</button></p>
<div class="words" id="words" hidden><p>Some words people use for sounds (in random order):</p><div class="chips" id="chips"></div></div>
<div class="nav"><button id="prev">← Previous</button><button id="next">Next →</button></div>
<p class="keys"><kbd>1</kbd> A · <kbd>2</kbd> B · <kbd>3</kbd> A then B · <kbd>space</kbd> record / stop · <kbd>←</kbd> <kbd>→</kbd> pairs</p>
</main>
<script>
const N=__N__, WORDS=__WORDS__;
const $=id=>document.getElementById(id), pad=n=>String(n).padStart(2,'0');
let cur=1, rec=null, chunks=[], stream=null, showWords=false; const done=new Set(), mine={}; const audio=new Audio(); let queue=[];
function rnd(seed){ return ()=>{ seed=(seed*1664525+1013904223)%4294967296; return seed/4294967296; }; }
function chips(){ $('words').hidden=!showWords; $('tw').textContent=showWords?'Hide word ideas':'Need word ideas?'; if(!showWords) return;
  const r=rnd(cur*7919), w=WORDS.slice(); for(let i=w.length-1;i>0;i--){const j=Math.floor(r()*(i+1)); [w[i],w[j]]=[w[j],w[i]];}
  $('chips').innerHTML=w.map(x=>`<span>${x}</span>`).join(''); }
function dots(){ $('dots').innerHTML=''; for(let i=1;i<=N;i++){const d=document.createElement('div');
  d.className='dot'+(i===cur?' cur':'')+(done.has(i)?' done':''); d.textContent=i; d.onclick=()=>go(i); $('dots').append(d);} }
// the word list starts hidden on every pair: it is a reminder on request, and each answer logs whether it was open
function go(i){ if(rec) return; cur=Math.max(1,Math.min(N,i)); stop(); showWords=false; $('label').textContent=`Pair ${cur} of ${N}`;
  $('status').textContent=done.has(cur)?'Answer saved. Record again to replace it.':''; $('status').className='status'+(done.has(cur)?' ok':'');
  $('mine').hidden=!mine[cur]; dots(); chips(); }
function stop(){ audio.pause(); queue=[]; document.querySelectorAll('.playing').forEach(b=>b.classList.remove('playing')); }
function play(list, btn){ stop(); queue=list.slice(); if(btn) btn.classList.add('playing'); next(); }
function next(){ if(!queue.length){ document.querySelectorAll('.playing').forEach(b=>b.classList.remove('playing')); return; } audio.src=queue.shift(); audio.play(); }
audio.onended=()=>{ if(queue.length) setTimeout(next, 600); else next(); };
const src=s=>`audio/pair_${pad(cur)}_${s}.wav`;
$('pa').onclick=()=>play([src('A')],$('pa')); $('pb').onclick=()=>play([src('B')],$('pb')); $('pab').onclick=()=>play([src('A'),src('B')],$('pab'));
$('pm').onclick=()=>play([mine[cur]]);
let usedWords=false;
async function toggle(){
  if(rec){ rec.stop(); return; }
  stop();
  try{ stream=stream||await navigator.mediaDevices.getUserMedia({audio:true}); }
  catch(e){ $('status').textContent='Microphone blocked: allow it in the address bar and try again.'; return; }
  chunks=[]; usedWords=showWords; rec=new MediaRecorder(stream); const p=cur;
  rec.ondataavailable=e=>chunks.push(e.data);
  rec.onstop=async()=>{ const type=rec.mimeType||'audio/webm'; const ext=type.includes('mp4')?'mp4':type.includes('ogg')?'ogg':'webm';
    const blob=new Blob(chunks,{type}); rec=null; $('rec').classList.remove('on'); $('rec').textContent='● Record answer';
    $('status').textContent='Saving…'; $('status').className='status';
    try{ const r=await fetch(`/save/${p}?ext=${ext}&words=${usedWords?1:0}`,{method:'POST',body:blob}); if(!r.ok) throw new Error(r.status);
      done.add(p); mine[p]=URL.createObjectURL(blob); $('mine').hidden=false;
      $('status').textContent='Saved ✓'; $('status').className='status ok'; dots();
      if(p<N) setTimeout(()=>go(p+1), 900); else $('status').textContent='Saved ✓ That was the last pair. Thank you!';
    }catch(e){ $('status').textContent='Could not save (is the server running?)'; }
  };
  rec.start(); $('rec').classList.add('on'); $('rec').textContent='■ Stop'; $('status').textContent='Recording… press again (or space) to stop.';
}
document.addEventListener('click',e=>{ const b=e.target.closest('button'); if(b) b.blur(); }); // space must not re-click
$('tw').onclick=()=>{ showWords=!showWords; if(rec&&showWords) usedWords=true; chips(); };
$('rec').onclick=toggle; $('prev').onclick=()=>go(cur-1); $('next').onclick=()=>go(cur+1);
document.addEventListener('keydown',e=>{ if(e.repeat) return;
  if(e.key==='1') $('pa').click(); else if(e.key==='2') $('pb').click(); else if(e.key==='3') $('pab').click();
  else if(e.key===' '){ e.preventDefault(); toggle(); } else if(e.key==='ArrowRight') go(cur+1); else if(e.key==='ArrowLeft') go(cur-1); });
go(1);
</script></body></html>
"""


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "serve", "transcribe"):
        p = sub.add_parser(name)
        p.add_argument("--version", type=int, default=2, choices=[1, 2])
        if name == "serve":
            p.add_argument("--port", type=int, default=PORT)
        if name == "transcribe":
            p.add_argument("--model", default="small.en")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        if a.version == 1:
            raise SystemExit("v1 is done (Tomer's pilot); its page is kept in data/listening/pilot_v1/")
        build(a.version)
    elif a.cmd == "serve":
        serve(a.version, a.port)
    else:
        transcribe(a.version, a.model)


if __name__ == "__main__":
    main()
