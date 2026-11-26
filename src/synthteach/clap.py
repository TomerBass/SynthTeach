"""CLAP word scores for before/after renders (CLAUDE.md §6).

    PYTHONPATH=src .venv/bin/python -m synthteach.clap data/runs/pilot [laion-music | laion/larger_clap_general]

Purpose: does CLAP hear the change the way the measured features do? Only differences are used
(absolute CLAP scores mean little). For each word pair (e.g. bright/dark):
    text direction  t = mean_text_emb(pos) - mean_text_emb(neg)          (several templates averaged)
    pair delta      = (cos(after, pos) - cos(after, neg)) - (same for before) = (a_after - a_before) . t
    directional     = cos(a_after - a_before, t)   (Text2FX-style; scale-free, -1..1)
A positive value = the change moved toward `pos`.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

# Backends:
#   "laion-music"  LAION's original music checkpoint (music_audioset_epoch_15_esc_90.14.pt) via the
#                  laion_clap package; the checkpoint is downloaded to data/cache/clap/ckpt/ (2.3 GB).
#   HF model id    e.g. "laion/larger_clap_general" via transformers.
# laion/larger_clap_music (the HF conversion of the music checkpoint) is broken on the Hub: logit scale ~0
# and every text gets the same embedding (checked with transformers 4.57 and 5.24; only one revision).
MODEL = "laion-music"
LAION_CKPT = ("lukewys/laion_clap", "music_audioset_epoch_15_esc_90.14.pt")
SR = 48000
ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "cache" / "clap"

TEMPLATES = ["a {} synth sound", "this sound is {}", "a {} synthesizer tone"]
# (pos, neg, measured feature it should agree with, sign: +1 if pos = feature up)
PAIRS = [
    ("bright", "dark", "brightness", +1),
    ("muddy", "clear", "lowmid", +1),
    ("soft, slow attack", "punchy, sharp attack", "attack", +1),
    ("sustained", "plucky", "sustain", +1),
    ("long ringing tail", "short abrupt ending", "tail", +1),
    ("wide stereo", "narrow mono", "width", +1),
    ("wobbly, moving", "steady, static", "movement", +1),
    ("noisy, gritty", "clean, pure", "noisiness", +1),
    ("warm", "cold", None, +1),
    ("aggressive", "gentle", None, +1),
]


def _unit(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def _tensor(out):
    """transformers versions differ: features come back as a tensor or as a model output."""
    return out if hasattr(out, "detach") else (out.pooler_output if getattr(out, "pooler_output", None) is not None
                                              else out[0])


class Clap:
    def __init__(self, model: str = MODEL):
        import torch
        self.torch, self.name = torch, model
        if model == "laion-music":
            import functools
            from huggingface_hub import hf_hub_download
            ckpt = hf_hub_download(*LAION_CKPT, local_dir=CACHE / "ckpt")
            _load = torch.load
            torch.load = functools.partial(_load, weights_only=False)  # old pickle format (LAION's own file)
            try:
                import laion_clap
                self.model = laion_clap.CLAP_Module(enable_fusion=False, amodel="HTSAT-base")
                self.model.load_ckpt(ckpt, verbose=False)
            finally:
                torch.load = _load
            self.model.eval()
        else:
            from transformers import ClapModel, ClapProcessor
            self.model = ClapModel.from_pretrained(model).eval()
            self.proc = ClapProcessor.from_pretrained(model)
        self.cache = CACHE / model.replace("/", "__")
        self.cache.mkdir(parents=True, exist_ok=True)

    def text(self, phrases: list[str]) -> np.ndarray:
        with self.torch.no_grad():
            if self.name == "laion-music":
                return _unit(np.asarray(self.model.get_text_embedding(phrases)))
            inp = self.proc(text=phrases, return_tensors="pt", padding=True)
            return _unit(_tensor(self.model.get_text_features(**inp)).numpy())

    def audio(self, y: np.ndarray) -> np.ndarray:
        """Unit embedding of mono 48 kHz audio."""
        with self.torch.no_grad():
            if self.name == "laion-music":
                return _unit(self.model.get_audio_embedding_from_data(x=y[None].astype(np.float32),
                                                                      use_tensor=False)[0])
            try:
                inp = self.proc(audio=[y], sampling_rate=SR, return_tensors="pt")
            except TypeError:  # older transformers
                inp = self.proc(audios=[y], sampling_rate=SR, return_tensors="pt")
            return _unit(_tensor(self.model.get_audio_features(**inp)).numpy()[0])

    def audio_file(self, path: str | Path) -> np.ndarray:
        """Embedding of a wav (mono mix), cached by file content."""
        path = Path(path)
        key = hashlib.sha1(path.read_bytes()).hexdigest()[:16]
        f = self.cache / f"{key}.npy"
        if f.exists():
            return np.load(f)
        import librosa
        y, _ = librosa.load(path, sr=SR, mono=True)
        e = self.audio(y)
        np.save(f, e)
        return e

    def directions(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Per pair: (mean pos embedding, mean neg embedding), both over templates."""
        out = {}
        for pos, neg, *_ in PAIRS:
            p = self.text([t.format(pos) for t in TEMPLATES]).mean(0)
            n = self.text([t.format(neg) for t in TEMPLATES]).mean(0)
            out[f"{pos}/{neg}"] = (p, n)
        return out


def pair_scores(before: np.ndarray, after: np.ndarray, dirs: dict) -> dict[str, dict[str, float]]:
    da = after - before
    out = {}
    for name, (p, n) in dirs.items():
        t = p - n
        out[name] = dict(delta=float(da @ t) * 100,  # x100 ~ CLAP's logit scale
                         directional=float(_unit(da) @ _unit(t)))
    return out


def sanity(run_dir: str | Path, model: str = MODEL) -> None:
    from .features import audible
    run_dir = Path(run_dir)
    rows = [json.loads(l) for l in (run_dir / "examples.jsonl").open()]
    clap = Clap(model)
    dirs = clap.directions()
    names = list(dirs)
    feat_of = {f"{p}/{n}": f for p, n, f, _ in PAIRS}

    # CLAP's own render-to-render noise: same patch, nothing changed, rendered again.
    results, agree = [], {n: [] for n in names}
    for r in rows:
        a0 = clap.audio_file(run_dir / "audio" / f"{r['patch_id']}_before.wav")
        a1 = clap.audio_file(run_dir / "audio" / f"{r['id']}_after.wav")
        s = pair_scores(a0, a1, dirs)
        r["clap"] = s
        results.append(r)
        heard = set(r["audible"])
        for n in names:
            f = feat_of[n]
            if f and f in heard:
                agree[n].append(np.sign(s[n]["delta"]) == np.sign(r["delta"][f]))

    print(f"\n{len(rows)} edits. CLAP 'delta' = change toward the first word (x100); "
          f"[measured] = feature direction when audible.\n")
    for r in results:
        if not r["kept"]:
            continue
        print(f"{r['patch'][:14]:14} {r['source'][:6]:6} {r['edit_human'].replace(chr(10), ' | ')[:80]}")
        print(f"   measured: {r['effect_words']}")
        top = sorted(names, key=lambda n: -abs(r['clap'][n]['delta']))[:4]
        print("   CLAP top: " + ", ".join(
            f"{(n.split('/')[0] if r['clap'][n]['delta'] > 0 else n.split('/')[1])} "
            f"{r['clap'][n]['delta']:+.1f} (dir {r['clap'][n]['directional']:+.2f})" for n in top))
    print("\nAgreement CLAP sign vs measured feature sign (audible edits only):")
    for n in names:
        if feat_of[n]:
            v = agree[n]
            print(f"  {n:42} {sum(v)}/{len(v)}" if v else f"  {n:42} -")
    out = run_dir / f"clap_{model.replace('/', '__')}.json"
    out.write_text(json.dumps({r["id"]: r["clap"] for r in results}, indent=1))
    print(f"\n-> {out}")


if __name__ == "__main__":
    sanity(sys.argv[1] if len(sys.argv) > 1 else ROOT / "data" / "runs" / "pilot",
           sys.argv[2] if len(sys.argv) > 2 else MODEL)


def write_page(run_dir: str | Path) -> Path:
    """clap.html: per kept edit, audio + measured effect + what each CLAP model says (top word pairs)."""
    import html
    run_dir = Path(run_dir)
    rows = [json.loads(l) for l in (run_dir / "examples.jsonl").open()]
    models = {f.stem[5:]: json.loads(f.read_text()) for f in sorted(run_dir.glob("clap_*.json"))}
    feat_of = {f"{p}/{n}": f for p, n, f, _ in PAIRS}

    def says(scores: dict, r: dict, k: int = 4) -> str:
        out = []
        for name in sorted(scores, key=lambda n: -abs(scores[n]["delta"]))[:k]:
            d = scores[name]["delta"]
            pos, neg = name.split("/")
            f = feat_of[name]
            mark = ""
            if f and f in r["audible"]:
                mark = " ✓" if (d > 0) == (r["delta"][f] > 0) else " ✗"
            out.append(f"<b>{html.escape('more ' + pos if d > 0 else 'more ' + neg)}</b> {d:+.1f}{mark}")
        return "<br>".join(out)

    trs = []
    for r in rows:
        if not r["kept"]:
            continue
        cells = "".join(f"<td>{says(m[r['id']], r)}</td>" for m in models.values())
        trs.append(f"""<tr><td><b>{html.escape(r['patch'])}</b><br><small>{r['source']}</small><br>
<audio controls preload="none" src="audio/{r['id']}_ab.wav"></audio></td>
<td><pre>{html.escape(r['edit_human'])}</pre></td><td>{html.escape(r['effect_words'])}</td>{cells}</tr>""")
    heads = "".join(f"<th>CLAP: {html.escape(n)}</th>" for n in models)
    page = run_dir / "clap.html"
    page.write_text(f"""<!doctype html><meta charset="utf-8"><title>CLAP check</title>
<style>body{{font:14px system-ui;margin:16px}}table{{border-collapse:collapse}}td,th{{border-top:1px solid #ccc;padding:8px;vertical-align:top;text-align:left}}
pre{{margin:0;font-size:12px;white-space:pre-wrap;max-width:280px}}audio{{width:220px;height:30px}}</style>
<h2>What CLAP says about each edit</h2>
<p><small>Audio = before, gap, after. CLAP columns: the 4 word pairs whose score moved most from before to after
(x100, bigger = stronger). ✓ / ✗ = agrees / disagrees with the measured feature for that word (only when that
feature changed audibly); no mark = nothing measured to compare with.</small></p>
<table><tr><th>Patch / listen</th><th>Edit</th><th>Measured</th>{heads}</tr>{''.join(trs)}</table>""")
    return page
