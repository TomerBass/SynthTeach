"""Research-backed perceptual features, computed with published models (not our own definitions).

Audio Commons timbral models (Pearce, Brookes & Mason, University of Surrey; `timbral_models` 0.4):
    hardness, depth, brightness, roughness, warmth, sharpness, boominess (0-100 style ratings) and reverb
    (probability) -- regression models fitted to listening-test ratings of these words.
MOSQITO (Modular Sound Quality Integrated Toolbox; `mosqito` 1.2) -- standardised psychoacoustic metrics:
    loudness (Zwicker, ISO 532-1, sone), sharpness (DIN 45692, acum), roughness (Daniel & Weber, asper).

The Audio Commons code dates from 2019 and calls numpy/librosa functions whose signatures have changed;
small compatibility shims are installed below before importing it (the package itself is not modified).
Signals are passed as mono at 48 kHz; for MOSQITO, digital full scale 1.0 is taken as 1 Pa (94 dB SPL),
the same for every render, so differences between renders are meaningful.

    PYTHONPATH=src .venv/bin/python -m synthteach.research_features path/to/file.wav
"""
from __future__ import annotations

import sys
import warnings

import numpy as np

AC_NAMES = ["hardness", "depth", "brightness", "roughness", "warmth", "sharpness", "boominess", "reverb"]
MQ_NAMES = ["loudness_sone", "sharpness_acum", "roughness_asper"]
NAMES = [f"ac_{n}" for n in AC_NAMES] + [f"mq_{n}" for n in MQ_NAMES]

# Change needed to count as audible. The *scales* come from the published models; these thresholds are first
# guesses (Audio Commons ratings are on a 0-100 scale; reverb is a 0-1 probability; loudness and roughness are
# compared as log2 ratios: 0.1 ~ 7 % ~ 1 dB of loudness). Raised per patch to 3x render-to-render noise.
R_THRESHOLDS = {"ac_hardness": 5.0, "ac_depth": 5.0, "ac_brightness": 5.0, "ac_roughness": 5.0, "ac_warmth": 5.0,
                "ac_sharpness": 5.0, "ac_boominess": 5.0, "ac_reverb": 0.3,
                "mq_loudness_sone": 0.1, "mq_sharpness_acum": 0.1, "mq_roughness_asper": 0.3}
_LOG = {"mq_loudness_sone", "mq_roughness_asper"}
R_WORDS = {  # (went up, went down) -- the models' own words
    "ac_hardness": ("harder", "softer (less hard)"), "ac_depth": ("deeper", "less deep"),
    "ac_brightness": ("brighter", "less bright"), "ac_roughness": ("rougher", "less rough"),
    "ac_warmth": ("warmer", "less warm"), "ac_sharpness": ("sharper", "less sharp"),
    "ac_boominess": ("boomier", "less boomy"), "ac_reverb": ("more reverberant", "less reverberant"),
    "mq_loudness_sone": ("louder", "quieter"), "mq_sharpness_acum": ("sharper", "less sharp"),
    "mq_roughness_asper": ("rougher", "less rough"),
}


def research_delta(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    out = {}
    for k in NAMES:
        b, a = before.get(k, np.nan), after.get(k, np.nan)
        v = np.log2((a + 0.05) / (b + 0.05)) if k in _LOG else a - b
        out[k] = float(v) if np.isfinite(v) else 0.0
    return out


def research_thresholds(noise: dict[str, float], factor: float = 3.0) -> dict[str, float]:
    return {k: max(R_THRESHOLDS[k], factor * abs(noise.get(k, 0.0))) for k in NAMES}


def describe_research(d: dict[str, float], thr: dict[str, float], max_items: int = 4) -> str:
    """Perceptual-rating changes in the models' own words, biggest first (Audio Commons + MOSQITO)."""
    hits = sorted(((abs(d[k]) / thr[k], k) for k in NAMES if abs(d[k]) >= thr[k] and k != "mq_loudness_sone"),
                  reverse=True)
    seen, out = set(), []
    for ratio, k in hits:
        word = R_WORDS[k][0 if d[k] > 0 else 1]
        if word in seen:  # sharpness / brightness may be reported by both toolboxes
            continue
        seen.add(word)
        out.append(f"{'slightly' if ratio < 2 else 'noticeably' if ratio < 5 else 'much'} {word}")
    return "; ".join(out[:max_items]) if out else "no clear change"


_SHIMMED = False


def _shim() -> None:
    """Make the 2019 Audio Commons code run on current numpy / librosa."""
    global _SHIMMED
    if _SHIMMED:
        return
    import librosa
    np.lib.pad = np.pad
    for name, typ in (("float", float), ("int", int), ("complex", complex), ("bool", bool)):
        if name not in np.__dict__:
            setattr(np, name, typ)
    _os, _od, _rs = librosa.onset.onset_strength, librosa.onset.onset_detect, librosa.resample

    def onset_strength(y=None, sr=22050, *a, **k):
        return _os(y=y, sr=sr, *a, **k)

    def onset_detect(y=None, sr=22050, *a, **k):
        return _od(y=y, sr=sr, *a, **k)

    def resample(y, orig_sr=None, target_sr=None, *a, **k):
        return _rs(y, orig_sr=orig_sr, target_sr=target_sr, **k)

    librosa.onset.onset_strength, librosa.onset.onset_detect = onset_strength, onset_detect
    librosa.resample = librosa.core.resample = resample
    _SHIMMED = True


def audio_commons(mono: np.ndarray, sr: int) -> dict[str, float]:
    _shim()
    import timbral_models as tm
    fns = {"hardness": tm.timbral_hardness, "depth": tm.timbral_depth, "brightness": tm.timbral_brightness,
           "roughness": tm.timbral_roughness, "warmth": tm.timbral_warmth, "sharpness": tm.timbral_sharpness,
           "boominess": tm.timbral_booming, "reverb": tm.timbral_reverb}
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, fn in fns.items():
            try:
                v = fn(mono.astype(np.float64), fs=sr)
                out[f"ac_{name}"] = float(v)
            except Exception as e:  # one model failing must not lose the others
                print(f"  audio commons {name} failed: {type(e).__name__}: {str(e)[:80]}", file=sys.stderr)
                out[f"ac_{name}"] = float("nan")
    return out


def mosqito(mono: np.ndarray, sr: int) -> dict[str, float]:
    from mosqito.sq_metrics import loudness_zwtv, roughness_dw, sharpness_din_from_loudness
    x = mono.astype(np.float64)  # full scale 1.0 = 1 Pa
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        N, N_spec, _, t = loudness_zwtv(x, sr, field_type="free")
        active = N > 0.05 * N.max()                      # frames with sound
        out["mq_loudness_sone"] = float(np.mean(N[active])) if active.any() else 0.0
        S = np.asarray(sharpness_din_from_loudness(N, N_spec, weighting="din"))  # reuses the loudness
        out["mq_sharpness_acum"] = float(np.mean(S[active])) if active.any() else 0.0
        R, _, _, tr = roughness_dw(x, sr, overlap=0.5)
        R = np.asarray(R)
        act_r = np.interp(tr, t, N) > 0.05 * N.max()
        out["mq_roughness_asper"] = float(np.mean(R[act_r])) if act_r.any() else 0.0
    return out


def research_features(stereo: np.ndarray, sr: int) -> dict[str, float]:
    """All research features for one whole render (both notes and their tails), mono mix."""
    mono = stereo.mean(0) if stereo.ndim == 2 else stereo
    return {**audio_commons(mono, sr), **mosqito(mono, sr)}


if __name__ == "__main__":
    import time
    import soundfile as sf
    y, sr = sf.read(sys.argv[1], always_2d=True)
    t0 = time.time()
    print({k: round(v, 3) for k, v in research_features(y.T, sr).items()}, f"({time.time() - t0:.1f} s)")
