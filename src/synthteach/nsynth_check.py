"""Do our audio features agree with NSynth's quality labels? An outside check of the features (2026-11-30).

Source: NSynth (Engel et al., ICML 2017), test split (4,096 four-second notes, key-up at 3 s, 16 kHz, from
acoustic, electronic and synthetic instruments), downloaded from download.magenta.tensorflow.org into
data/external/nsynth/nsynth-test/ (not in git). Each note carries 0+ of 10 quality labels (bright, dark,
distortion, fast_decay, long_release, multiphonic, nonlinear_env, percussive, reverb, tempo-synced), set "based on
a combination of human evaluation and heuristic algorithms". A label present is reliable (Tomer listened to ~40
on 2026-11-30: all fit); a label absent only means "not marked".

Step 1 (measure): our 32 features on every note, as one held note (0-3 s) + 1 s tail, resampled to 48 kHz, mono
copied to both channels (so width / correlation say nothing here).
Step 2 (report): per label, how well each feature separates notes WITH the label from notes WITHOUT it, as an AUC
(0.5 = no separation, 1 = every labelled note scores higher, 0 = every labelled note scores lower). To keep the
instrument family from doing the work (basses are dark, mallets are percussive), the AUC is computed within each
instrument family and octave and averaged, weighted by the smaller class. bright vs dark is also tested head to head.

    PYTHONPATH=src .venv/bin/python -m synthteach.nsynth_check measure   # ~4k notes, parallel
    PYTHONPATH=src .venv/bin/python -m synthteach.nsynth_check report
Writes data/nsynth_check/features.csv, report.md.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path("data/external/nsynth/nsynth-test")
OUT = Path("data/nsynth_check")
LABELS = ["bright", "dark", "distortion", "fast_decay", "long_release", "multiphonic", "nonlinear_env",
          "percussive", "reverb", "tempo-synced"]
# the feature(s) we'd expect to carry each label, and in which direction (+1 = higher with the label)
EXPECTED = {"bright": [("brightness", 1)], "dark": [("brightness", -1)], "distortion": [("noisiness", 1)],
            "fast_decay": [("decay", -1), ("sustain", -1)], "long_release": [("release", 1), ("tail", 1)],
            "percussive": [("onset_bright", 1), ("attack", -1)], "reverb": [("tail", 1)],
            "nonlinear_env": [("tremolo", 1), ("movement", 1)], "tempo-synced": [("tremolo", 1)],
            "multiphonic": [("beating", 1)]}


def _one(item):
    key, pitch = item
    import librosa
    import soundfile as sf
    from .features import features
    from .render import NoteEvent, RenderConfig
    x, sr = sf.read(ROOT / "audio" / f"{key}.wav", dtype="float32")
    x = librosa.resample(x, orig_sr=sr, target_sr=48_000)
    stereo = np.stack([x, x])
    cfg = RenderConfig(events=(NoteEvent(int(pitch), 0.0, 3.0),), duration_s=len(x) / 48_000)
    try:
        f = features(stereo, cfg)
    except Exception as e:  # a feature failing on one note shouldn't stop the run
        return key, {"error": repr(e)[:200]}
    return key, f


def measure(workers: int = 3) -> None:
    import pandas as pd
    meta = json.load(open(ROOT / "examples.json"))
    OUT.mkdir(parents=True, exist_ok=True)
    items = sorted((k, v["pitch"]) for k, v in meta.items())
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        for n, (key, f) in enumerate(ex.map(_one, items, chunksize=16), 1):
            v = meta[key]
            rows.append({"key": key, "family": v["instrument_family_str"], "source": v["instrument_source_str"],
                         "instrument": v["instrument_str"], "pitch": v["pitch"], "velocity": v["velocity"],
                         **{f"q_{q}": int(q in v["qualities_str"]) for q in LABELS}, **f})
            if n % 256 == 0:
                print(f"  {n}/{len(items)}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "features.csv", index=False)
    print(f"-> {OUT / 'features.csv'} ({len(rows)} notes)")


def _auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(a labelled note scores higher than an unlabelled one), ties half."""
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def family_auc(df, feat: str, pos_mask, neg_mask) -> tuple[float, int]:
    """AUC within each instrument family and octave (both classes >= 5 notes), averaged weighted by the smaller
    class. The octave matters: brightness, decay and release all change with pitch."""
    num = den = 0.0
    n_pos = 0
    for _, g in df.groupby([df["family"], df["pitch"] // 12]):
        p, q = g.loc[pos_mask[g.index], feat].dropna().values, g.loc[neg_mask[g.index], feat].dropna().values
        if len(p) >= 5 and len(q) >= 5:
            w = min(len(p), len(q))
            num += w * _auc(p, q)
            den += w
            n_pos += len(p)
    return (num / den if den else float("nan")), n_pos


def report() -> None:
    import pandas as pd
    from .features import FEATURES
    df = pd.read_csv(OUT / "features.csv")
    feats = [f for f in FEATURES if f not in ("width", "correlation") and df[f].notna().mean() > 0.3]
    lines = ["# Our features vs NSynth labels", "",
             f"{len(df)} notes; AUC within instrument family and octave (0.5 = no separation). 'all' = every source; "
             "'synth' = electronic + synthetic only.", "",
             "| label | notes (synth) | expected feature | AUC all | AUC synth | best 3 features (all) |", "|---|---|---|---|---|---|"]
    out = {}
    synth = df["source"].isin(["electronic", "synthetic"])
    comparisons = [(q, df[f"q_{q}"] == 1, df[f"q_{q}"] == 0) for q in LABELS]
    comparisons.append(("bright vs dark", (df["q_bright"] == 1) & (df["q_dark"] == 0), (df["q_dark"] == 1) & (df["q_bright"] == 0)))
    for name, pos, neg in comparisons:
        scores = {f: family_auc(df, f, pos, neg)[0] for f in feats}
        best = sorted(scores, key=lambda f: -abs(scores[f] - 0.5) if np.isfinite(scores[f]) else 0)[:3]
        exp = EXPECTED.get(name, [("brightness", 1)])
        exp_txt = []
        for f, s in exp:
            a_all = family_auc(df, f, pos, neg)[0]
            a_syn = family_auc(df[synth], f, pos, neg)[0]
            # flip so that 1 = "as expected"
            a_all, a_syn = (a_all, a_syn) if s > 0 else (1 - a_all, 1 - a_syn)
            exp_txt.append((f"{f} {'up' if s > 0 else 'down'}", a_all, a_syn))
        n_all, n_syn = int(pos.sum()), int((pos & synth).sum())
        for i, (t, a, b) in enumerate(exp_txt):
            lines.append(f"| {name if i == 0 else ''} | {f'{n_all} ({n_syn})' if i == 0 else ''} | {t} | {a:.2f} | {b:.2f} | "
                         + (", ".join(f"{f} {scores[f]:.2f}" for f in best) if i == 0 else "") + " |")
        out[name] = dict(n=n_all, n_synth=n_syn, expected=[dict(feature=t, auc_all=round(a, 3), auc_synth=round(b, 3)) for t, a, b in exp_txt],
                         all_features={f: round(scores[f], 3) for f in feats})
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    (OUT / "report.json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    {"measure": measure, "report": report}[sys.argv[1]]()
