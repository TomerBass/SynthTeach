"""Audio features for before/after comparison: Tier 1 of docs/sound_descriptors.md (Part B).

Computed per note on the held part (+ the release window), then averaged over the notes.
Every feature is on a scale where a *difference* is meaningful (dB, octaves, log2 seconds, ...).

Spectrum (S)        loudness, brightness (centroid), tilt (dB/oct), rolloff (95 %, octaves),
                    7 band levels sub/bass/lowmid/mid/uppermid/presence/air (dB share of total; deltas have
                    the common shift removed, so a pure level change moves no band), resonance (dB a harmonic
                    sticks out above its neighbours)
Harmonics (H)       fundamental (dB share of h1), oddeven (dB odd vs even), harmslope (dB per octave of
                    harmonic number), richness (log2 count of harmonics within 60 dB), spread (log2 cents:
                    how smeared each harmonic is = detune/unison/chorus), noisiness (dB: noise floor in the middle
                    of the gaps between harmonics 1-5 vs the harmonics; rebuilt 2026-11-30, see _noisiness)
Envelope (T)        attack, decay, sustain, release (log2 s / dB), tail (dB energy after note-off),
                    echo (0..40: level of delay-like repeats after key-up, re the held note; 0 = none or < -40 dB)
Evolution/mod (E/M) onset_bright (oct: start of note vs held part), sweep_time (log2 s of that brightness
                    excess; NaN = not measured when there is no burst, since 2026-11-30), movement (std of brightness),
                    tremolo (dB level pulsing), beating (dB pulsing inside harmonics, with the common level pulsing
                    removed), vibrato (cents of the pitch wobble all harmonics share; fixed 2026-11-30, see _vibrato),
                    mod_rate (log2 Hz: how fast the audible pulsing / wobble / vibrato goes = the LFO speed; NaN =
                    no clear periodic modulation; 2026-12-04, see _mod_rate)
Stereo (W)          width (dB side/mid), correlation (L-R)

Harmonic features need a clear pitch; they are NaN when there isn't one, and a NaN delta counts as
"no measurable change". f0 is found from the MIDI note, choosing the octave that explains the spectrum.
Thresholds are first guesses for "audible"; per patch they are raised to 3x render-to-render noise.
Calibrated by ear 2026-11-23 (listening_test.py, one listener, plain saw = best case, no masking):
loudness, brightness, resonance, release, noisiness, spread, tremolo; the rest are still guesses.
"""
from __future__ import annotations

import numpy as np

from .render import RenderConfig

N_FFT, HOP = 2048, 512
EPS = 1e-12
BANDS = {"sub": (20, 60), "bass": (60, 250), "lowmid": (250, 500), "mid": (500, 2000),
         "uppermid": (2000, 4000), "presence": (4000, 8000), "air": (8000, 20000)}
BAND_FLOOR = -30.0  # a band quieter than this (dB of total) in both sounds is masked: its change is ignored
BAND_FLOORS = {"sub": -20.0}  # the ear is much less sensitive below 60 Hz
NOISE_FLOOR = -50.0  # noisiness below this in both sounds: noise far under the tone, inaudible either way;
                     # its change is ignored (synthetic: white noise 40 dB under a saw reads about -57)

THRESHOLDS = {
    # spectrum
    # listening test 2026-11-23: loudness 1.0->2.0, brightness 0.10->0.05, resonance 3.0->1.8, release 0.32->1.9,
    # noisiness 1.5->0.5, spread 0.5->0.3, tremolo 1.0->1.5; attack, echo, bass, vibrato confirmed at ~1x
    "loudness": 2.0, "brightness": 0.05, "tilt": 1.0, "rolloff": 0.25,
    **{b: 2.0 for b in BANDS}, "resonance": 1.8,
    # harmonics
    "fundamental": 2.0, "oddeven": 3.0, "harmslope": 2.0, "richness": 0.32, "spread": 0.3,
    # noisiness: new detector 2026-11-30 (noise floor between the harmonics, dB); 3 dB is a first guess, to check by ear
    "noisiness": 3.0,
    # envelope and space
    "attack": 0.5, "decay": 0.32, "sustain": 2.0, "release": 1.9, "tail": 3.0, "echo": 5.0,
    # evolution / modulation
    "onset_bright": 0.2, "sweep_time": 0.4, "movement": 0.05, "tremolo": 1.5, "beating": 1.5, "vibrato": 8.0,
    # mod_rate (octaves of LFO speed): 0.3 = x1.23. Listening check 2026-12-04 (one listener, plain saw, tremolo /
    # vibrato / filter wobble): x1.23 and x1.52 heard in the right direction 6/6, x1.11 2/3, x1.05 0/3, identical pairs
    # never called faster/slower. On 6 real presets x1.41 / x0.71 was heard right only 2/6 (busy sounds mask it).
    "mod_rate": 0.3,
    # stereo
    "width": 3.0, "correlation": 0.1,
}
FEATURES = list(THRESHOLDS)


# ---------------------------------------------------------------- helpers
def _frames_db(x: np.ndarray) -> np.ndarray:
    import librosa
    return np.maximum(20 * np.log10(librosa.feature.rms(y=x, frame_length=N_FFT, hop_length=HOP)[0] + EPS), -120)


def _db(x) -> float:
    return float(10 * np.log10(x + EPS))


def _mod_depth(track: np.ndarray, fps: float) -> float:
    """Peak-to-peak depth of the fast (> ~2.5 Hz) periodic part of a track: the slow envelope is removed
    with a 0.4 s running median, which follows decays and pluck->sustain knees. NaN if too short."""
    from scipy.ndimage import median_filter
    if len(track) < int(0.6 * fps):
        return np.nan  # too short to tell (not "no modulation")
    resid = track - median_filter(track, size=max(int(0.4 * fps), 3), mode="nearest")
    return float(2 * np.sqrt(2) * resid.std())


RATE_RANGE = (1.0, 20.0)  # Hz: up to where pulsing turns into roughness; the low end is 2.5 cycles per note
# (~1.3 Hz on the 2 s note, ~1.8 Hz on the 1.5 s one): slower LFOs, common in pads, are not measured


def _rate(track: np.ndarray, fps: float) -> tuple[float, float]:
    """Speed of the periodic part of a track, as the Timbre Toolbox measures the frequency of energy modulation
    (Peeters et al. 2011): remove a slow trend (here a 2nd-order polynomial, which keeps slow LFOs that a running
    median would remove) and take the strongest spectral peak in RATE_RANGE. Returns (log2 Hz, peak-to-peak depth
    of that sinusoid in the track's unit). The rate is NaN when the track is too short for 2.5 cycles or the peak
    explains < 30 % of what moves (no clear rate: noise, random sample & hold, a one-way sweep), or the track does
    not repeat itself one period later (autocorrelation < 0.6). Real presets (2026-12-04): without that check and
    with only 2 cycles, the note's own swell / decay read as a ~1.1 Hz "LFO" in most patches whose real LFOs are
    slower than a note (0.05-0.5 Hz), and the rate followed a doubled / halved LFO knob in only ~1 of 4 presets."""
    n = len(track)
    lo = max(RATE_RANGE[0], 2.5 * fps / max(n, 1))
    if n < int(0.6 * fps) or lo >= RATE_RANGE[1]:
        return np.nan, 0.0
    t = np.arange(n) / fps
    resid = track - np.polyval(np.polyfit(t, track, 2), t)
    win = np.hanning(n)
    nfft = 8 * (1 << int(np.ceil(np.log2(n))))
    X = np.abs(np.fft.rfft(resid * win, nfft))
    f = np.fft.rfftfreq(nfft, 1 / fps)
    band = np.nonzero((f >= lo) & (f <= RATE_RANGE[1]))[0]
    if not len(band):
        return np.nan, 0.0
    k = band[np.argmax(X[band])]
    if k in (band[0], band[-1]):  # peak at the edge of the range = leakage from a slower / faster one
        return np.nan, 0.0
    kf = float(k)
    if 0 < k < len(X) - 1:  # parabolic interpolation of the peak on log magnitude
        a, b, c = np.log(X[k - 1:k + 2] + EPS)
        if a - 2 * b + c < 0:
            kf = k + 0.5 * (a - c) / (a - 2 * b + c)
    amp = 2 * X[k] / win.sum()  # amplitude of the sinusoid at the peak
    lag = int(round(nfft / kf))  # one period, in frames
    a, b = resid[:-lag], resid[lag:]
    repeats = (a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + EPS) if 0 < lag < n else 0.0
    if (amp ** 2 / 2) / (resid.var() + EPS) < 0.3 or repeats < 0.6:
        return np.nan, float(2 * amp)
    return float(np.log2(kf * fps / nfft)), float(2 * amp)


def _mod_rate(mono: np.ndarray, sr: int, t0_s: float, t1_s: float, vibrato: tuple[float, float]) -> float:
    """How fast the audible modulation goes (log2 Hz), whatever it moves: level (tremolo), tone colour (filter
    wobble) or pitch (vibrato). Each of the three counts only when its depth is audible (tremolo / movement /
    vibrato thresholds); with more than one, the rate of the one furthest above its threshold is used (not an
    average: a resonant filter wobble also pulses the level, sometimes twice per cycle, and averaging 6 and 12 Hz
    gave 8.5). NaN = no audible periodic modulation.
    Tracks come from a finer analysis than the other features (21 ms frames, 187.5 per second), so pulsing up to
    ~20 Hz is not smoothed away. Measured from when the note is near full level (t0_s) to its last loud frame."""
    import librosa
    seg = mono[int(t0_s * sr):int(t1_s * sr)]
    if len(seg) < sr // 2:
        return np.nan
    n_fft, hop = 1024, 256
    S = np.abs(librosa.stft(seg, n_fft=n_fft, hop_length=hop, center=False)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    e = S.sum(0)
    fps = sr / hop
    level = 10 * np.log10(e + EPS)
    bright = np.log2((freqs[:, None] * S).sum(0) / (e + EPS) + 1.0)
    found = []  # (log2 Hz, depth / threshold)
    for track, gate in ((level, THRESHOLDS["tremolo"]), (bright, 2 * np.sqrt(2) * THRESHOLDS["movement"])):
        r, depth = _rate(track, fps)
        if np.isfinite(r) and depth >= gate:
            found.append((r, depth / gate))
    if np.isfinite(vibrato[1]) and vibrato[0] >= THRESHOLDS["vibrato"]:
        found.append((vibrato[1], vibrato[0] / THRESHOLDS["vibrato"]))
    return float(max(found, key=lambda x: x[1])[0]) if found else np.nan


def _ltas(mono: np.ndarray, n_fft: int, loud_db: float = 30.0) -> np.ndarray:
    """Average power spectrum over the loud frames."""
    import librosa
    if len(mono) < n_fft:
        mono = np.pad(mono, (0, n_fft - len(mono)))
    S = np.abs(librosa.stft(mono, n_fft=n_fft, hop_length=n_fft // 4, center=False)) ** 2
    e = 10 * np.log10(S.sum(0) + EPS)
    return S[:, e > e.max() - loud_db].mean(1)


def _pick_f0(P: np.ndarray, freqs: np.ndarray, note: int) -> tuple[float, float]:
    """Octave of the MIDI note that explains the spectrum best: the highest candidate whose harmonic grid
    holds >= 80 % of what the best one holds; the note's own octave is kept if it holds >= 60 %. Returns (f0, share of energy on that grid)."""
    base = 440 * 2 ** ((note - 69) / 12)
    df = freqs[1] - freqs[0]
    cands = [base * 2 ** k for k in (2, 1, 0, -1, -2)]
    region = (freqs >= 0.75 * min(cands)) & (freqs <= 8000)
    total = P[region].sum() + EPS
    fracs = []
    for f0 in cands:
        dist = np.abs(freqs - np.round(freqs / f0) * f0)
        tol = np.minimum(np.maximum(2 * df, 0.015 * freqs), 0.25 * f0)
        fracs.append(P[region & (freqs >= 0.75 * f0) & (dist <= tol)].sum() / total)
    best = max(fracs)
    if fracs[2] >= 0.6 * best:          # the note's own pitch explains the spectrum well enough
        return cands[2], fracs[2]
    for f0, fr in zip(cands, fracs):
        if fr >= 0.8 * best:
            return f0, fr
    return cands[-1], fracs[-1]


def _period(mono: np.ndarray, sr: int, note: int, t_full_s: float) -> tuple[float, float]:
    """(f0 in Hz, periodicity) of the held part from short-time autocorrelation (as Praat's pitch tracker,
    Boersma 1993): the note's nominal period or an octave either side (sub oscillators, transposed layers),
    whichever is clearly most periodic; periodicity = median normalized autocorrelation peak over 12 frames
    (1 = perfectly periodic). Used to gate the vibrato detector: vibrato smears the long-term spectrum, so the
    spectrum-based pitch clarity (_pick_f0) called a clear vibrato "no pitch" and vibrato came out NaN."""
    seg = mono[int(t_full_s * sr):][: int(1.0 * sr)]
    f_note = 440 * 2 ** ((note - 69) / 12)
    if len(seg) < int(0.1 * sr) or not np.any(seg):
        return f_note, 0.0

    def acf(x: np.ndarray, n: int) -> np.ndarray:
        w = np.hanning(len(x))
        nfft = 1 << int(np.ceil(np.log2(2 * len(x))))
        a = np.fft.irfft(np.abs(np.fft.rfft((x - x.mean()) * w, nfft)) ** 2)[:n]
        aw = np.fft.irfft(np.abs(np.fft.rfft(w, nfft)) ** 2)[:n]
        return (a / (a[0] + EPS)) / (aw / aw[0])

    best = None
    for k in (-1, 0, 1):
        T = sr / f_note * 2.0 ** k
        frame = int(max(4.5 * T, 0.015 * sr))
        lo, hi = int(T / 2 ** 0.25), int(T * 2 ** 0.25) + 1
        if 2 * frame > len(seg) or hi + 2 >= frame // 2:
            continue
        rs = [float(acf(seg[s:s + frame], hi + 2)[lo:hi].max())
              for s in range(0, len(seg) - frame, max((len(seg) - frame) // 12, 1))]
        score = float(np.median(rs))
        if best is None or score > best[1] + 0.02:  # shorter periods first; a longer one must be clearly better
            best = (sr / T, score)
    return best if best else (f_note, 0.0)


def _noisiness(mono: np.ndarray, sr: int, f0: float) -> float:
    """Noise floor between the harmonics vs the harmonics themselves, dB (2026-11-30, replaces a per-frame
    harmonic-grid detector that read unison detune and vibrato as noise and barely saw added noise:
    docs/feature_audit.md). Same idea as a harmonics-to-noise ratio (de Krom 1993; Timbre Toolbox 'noisiness'),
    measured on a fine long-term spectrum (32768-point, Blackman-Harris window: its low sidelobes keep a strong
    partial from leaking into the gaps):
      noise  = per harmonic h = 1..5 (below 6 kHz), the 20th percentile of the power in the middle of the gap to
               the next harmonic, (h + 0.35)..(h + 0.65) x f0, times the bins in one harmonic spacing;
      tone   = the power in each harmonic's cell (h +- 0.5) x f0, which includes its detuned copies.
    Unison detune and vibrato smear a low harmonic by a fraction of f0 (h = 5 at +-85 cents: +-0.25 f0), so the
    middle of the gaps stays clean; discrete extra partials (a sub oscillator, FM sidebands) fill only a few bins
    and the low percentile ignores them. Broadband noise raises the whole floor.
    Synthetic checks (scratch test, 2026-11-30): clean saw -92 dB; + white noise 40 / 30 / 20 dB down -56 / -46 /
    -35; 7-voice unison +-60 cents -86; vibrato +-55 cents, a sub-octave square and tanh drive stay near the
    clean value."""
    import librosa
    n_fft = 32768
    if len(mono) < n_fft:
        mono = np.pad(mono, (0, n_fft - len(mono)))
    S = np.abs(librosa.stft(mono, n_fft=n_fft, hop_length=n_fft // 4, center=False, window="blackmanharris")) ** 2
    e = 10 * np.log10(S.sum(0) + EPS)
    P = S[:, e > e.max() - 30].mean(1)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    df = freqs[1] - freqs[0]
    noise = tone = 0.0
    for h in range(1, 6):
        if (h + 1) * f0 > 6000:
            break
        gap = P[(freqs >= (h + 0.35) * f0) & (freqs <= (h + 0.65) * f0)]
        if len(gap) < 8:
            return np.nan  # spectrum too coarse for this pitch
        noise += np.percentile(gap, 20) * f0 / df
        tone += P[np.abs(freqs - h * f0) < 0.5 * f0].sum()
    if tone <= 0:
        return np.nan
    return float(np.clip(_db(noise / tone), -100, 20))


_HARM = ("fundamental", "oddeven", "harmslope", "richness", "resonance", "spread")


def _harmonic_features(P: np.ndarray, freqs: np.ndarray, f0: float, clarity: float) -> dict[str, float]:
    """fundamental, oddeven, harmslope, richness, resonance, spread from a fine (32k-point) average spectrum."""
    H = int(min(12000, freqs[-1] - f0) // f0)
    if clarity < 0.5 or H < 4:
        return dict.fromkeys(_HARM, np.nan)  # no clear pitch: harmonic measures would be meaningless
    # energy per harmonic "cell" (h*f0 +- f0/2): also catches broadened (detuned) partials
    A = np.array([P[np.abs(freqs - h * f0) < 0.5 * f0].sum() for h in range(1, H + 1)]) + EPS
    env = 10 * np.log10(A)
    hs = np.arange(1, H + 1)
    out = {"fundamental": _db(A[0] / A.sum())}
    floor = 1e-4 * A.sum()
    odd, even = A[2:min(H, 21):2].sum(), A[1:min(H, 20):2].sum()  # h = 3,5,.. vs 2,4,..
    out["oddeven"] = float(np.clip(_db((odd + floor) / (even + floor)), -40, 40))
    ok = env > env.max() - 80
    out["harmslope"] = float(np.polyfit(np.log2(hs[ok]), env[ok], 1)[0]) if ok.sum() >= 3 else np.nan
    out["richness"] = float(np.log2(max((env > env.max() - 60).sum(), 1)))
    # resonance: how far a harmonic sticks out above the median of its neighbours (+-1/2 octave)
    lh = np.log2(hs)
    up = np.maximum(np.maximum(env, np.append(env[1:], -np.inf)), env.max() - 60)  # upper envelope
    base = np.array([np.median(up[np.abs(lh - x) <= 0.5]) for x in lh])
    out["resonance"] = float(np.max((up - base)[1:])) if H >= 6 else np.nan
    # spread: power-weighted frequency spread (cents) inside each strong harmonic's peak region
    df = freqs[1] - freqs[0]
    cents = []
    for h in hs:
        if not (300 <= h * f0 <= 5000 and env[h - 1] > env.max() - 25):
            continue
        sel = np.abs(freqs - h * f0) <= 0.3 * f0
        p, f = P[sel], freqs[sel]
        keep = p >= p.max() / 100  # within 20 dB of this harmonic's peak
        fm = np.average(f[keep], weights=p[keep])
        sd = np.sqrt(np.average((f[keep] - fm) ** 2, weights=p[keep]))
        cents.append(1200 * np.log2((fm + sd + df / 4) / max(fm - sd, df)) / 2)
    out["spread"] = float(np.log2(1 + np.median(cents))) if cents else np.nan
    return out


def _beating(mono: np.ndarray, sr: int, f0: float, clarity: float, t_full: int) -> float:
    """Level pulsing inside the strongest harmonics, with the common (whole-sound) pulsing removed:
    the beating of detuned copies (unison, chorus, detuned oscillators)."""
    import librosa
    if clarity < 0.5 or f0 < 60:
        return np.nan
    n_fft = 4096
    S = np.abs(librosa.stft(mono, n_fft=n_fft, hop_length=HOP)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    total = 10 * np.log10(S.sum(0) + EPS)
    hs = [h for h in range(1, int(8000 // f0)) if h * f0 >= 150]
    if not hs:
        return np.nan
    cells = np.array([S[np.abs(freqs - h * f0) < 0.4 * f0].sum(0) for h in hs]) + EPS
    top = np.argsort(-cells.mean(1))[:6]
    idx = np.arange(len(total))
    use = (total > total.max() - 30) & (idx >= t_full)
    fps = sr / HOP
    if use.sum() < int(0.6 * fps):
        return np.nan
    return float(np.mean([_mod_depth((10 * np.log10(cells[i]) - total)[use], fps) for i in top]))


def _echo(tail: np.ndarray, sr: int, held_db: float) -> float:
    """Discrete repeats after key-up, and how loud they are. A delay makes the level after key-up fall in
    *steps* (a repeat holds, then drops when it ends); a release or reverb fades smoothly. If a clear step exists
    (a 21 ms drop at least 3 dB larger than the typical drop, from 50 ms after key-up), echo = the level just
    before that step relative to the held note, mapped to 0..40 (0 = 40 dB or more below the note, 40 = as loud
    as the note); otherwise 0. So a quiet echo reads small and a loud one large.
    Only meaningful when the patch has a delay or reverb: without one, a fast release reads as a step too, so
    the pipeline and scorer zero this feature for such patches (knobs.has_space_fx)."""
    fps = sr / HOP
    if len(tail) < int(0.4 * sr):
        return np.nan
    db = _frames_db(tail)
    start = int(0.05 * fps)
    alive = np.nonzero(db[start:] > max(held_db - 60, -90))[0]
    if len(alive) < int(0.1 * fps):
        return 0.0  # (almost) silent right after key-up: nothing repeats
    seg = db[start: start + alive[-1] + 2]
    drops = seg[:-2] - seg[2:]                  # fall over 2 frames (~21 ms); positive = falling
    if len(drops) < 3:
        return 0.0
    i = int(np.argmax(drops))
    if drops[i] - np.median(drops) < 3.0:
        return 0.0
    return float(np.clip(seg[i] - held_db + 40, 0, 40))


def _vibrato(mono: np.ndarray, sr: int, f0: float, periodicity: float, t_full_s: float) -> tuple[float, float]:
    """Pitch wobble: track the energy-weighted centre frequency of each of the 3 strongest harmonics
    (200 Hz-3 kHz), remove each one's slow trend (0.4 s running median), and measure the peak-to-peak depth (cents)
    of the part all three share: a real vibrato moves all harmonics together, while detuned copies make each one
    wander on its own. A sweeping resonant filter also shifts the tracks together, but it makes the harmonics'
    levels swing together too, so that case is discounted.
    Synthetic checks (2026-11-30; true peak-to-peak 10 / 30 / 110 cents): 7.5 / 22.5 / 86; +-55 cents under a
    7-voice unison 80; unison alone 0; resonant sweeps (Q 4-12, 1-6 Hz) <= 7, threshold 8."""
    import librosa
    from scipy.ndimage import median_filter
    # 2026-11-30: gate on time-domain periodicity (_period); the old gate, spectral pitch clarity, is
    # destroyed by the very vibrato it should measure (NaN before and after on the pilot vibrato pair)
    if periodicity < 0.5:
        return np.nan, np.nan
    n_fft, hop = 4096, 256
    P = np.abs(librosa.stft(mono, n_fft=n_fft, hop_length=hop)) ** 2 + 1e-14
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    hs = [h for h in range(1, 40) if 200 <= h * f0 <= 3000]
    if not hs:
        return np.nan, np.nan
    t = np.arange(P.shape[1])
    level = 10 * np.log10(P.sum(0))
    use = (level > level.max() - 30) & (t * hop / sr >= t_full_s)
    # the 3 strongest over the measured frames (median: a decaying or swept harmonic does not win on one burst)
    hs = sorted(hs, key=lambda h: -np.median(P[np.abs(freqs - h * f0) < 0.3 * f0][:, use].sum(0)) if use.any() else 0)[:3]
    fps = sr / hop
    if use.sum() < int(0.6 * fps):
        return np.nan, np.nan
    tracks, strong, levs, raw = [], np.ones(int(use.sum()), bool), [], []
    total = 10 * np.log10(P[:, use].sum(0))
    for h in hs:
        band = np.abs(freqs - h * f0) < 0.25 * f0
        Pb = P[band][:, use]
        lev = 10 * np.log10(Pb.sum(0))
        rel = lev - total  # level relative to the whole sound: a tremolo (whole-sound pulsing) cancels
        levs.append(rel - median_filter(rel, size=int(0.4 * fps), mode="nearest"))
        # skip frames where a harmonic is weak (a closed wah). 2026-11-30: 30 dB (was 20), and 0.4 s needed (was
        # 0.5): decaying sounds lost almost every frame (pilot vibrato pair: 26 of 176 frames left -> NaN)
        strong &= lev > lev.max() - 30
        Pb = np.where(Pb >= Pb.max(0, keepdims=True) / 100, Pb, 0.0)  # bins within 20 dB of this frame's peak
        fc = (freqs[band][:, None] * Pb).sum(0) / Pb.sum(0)
        c = 1200 * np.log2(fc / np.median(fc))
        tracks.append(c - median_filter(c, size=int(0.4 * fps), mode="nearest"))
        raw.append(c)  # for the rate: the 0.4 s median distorts slow ramps (a 1.5 Hz saw read as 3 Hz)
    if strong.sum() < int(0.4 * fps):
        return np.nan, np.nan
    tr = np.array(tracks)[:, strong]
    # The common (coherent) part: a vibrato moves all harmonics together; beating copies (unison) and filter
    # sweeps make each wander on its own. With k tracks t_i = v + n_i (n_i independent), var(mean) = var(v) +
    # var(n)/k and the residuals t_i - mean have var(n)(1 - 1/k), so var(v) = var(mean) - var(resid)/(k - 1).
    # 2026-11-30: replaces a multiplier by the tracks' correlation, which a vibrato under unison (common in synth
    # patches) drove to ~0 (synthetic +-55 cents with 7-voice unison: 1 cent instead of ~86).
    k = len(tr)
    m = tr.mean(0)
    v_var = m.var() - ((tr - m) ** 2).mean() / (k - 1) if k > 1 else m.var()
    # A sweeping resonant filter shifts the tracks together too, but it makes the harmonics' levels swing together
    # (relative to the whole sound) by 10-35 dB; unison beating makes each swing on its own, so their common part
    # stays at 6-8 dB (synthetic). 2026-11-30: discount on the common level pulsing (was the mean of each
    # harmonic's own pulsing, which unison beating pushed past the cut-off).
    lev_common = 2 * np.sqrt(2) * np.array(levs).mean(0).std()  # all frames: 'strong' would hide the closed-filter dips
    filter_like = float(np.clip((11 - lev_common) / 3, 0, 1))
    depth = float(2 * np.sqrt(2) * np.sqrt(max(v_var, 0.0)) * filter_like)
    return depth, _rate(np.array(raw)[:, strong].mean(0), fps)[0]  # rate of the common pitch track (for mod_rate)


# ---------------------------------------------------------------- per note
def note_features(stereo: np.ndarray, sr: int, start: float, off: float, end: float,
                  note: int) -> dict[str, float]:
    import librosa
    s, o, e = (int(t * sr) for t in (start, off, end))
    held = stereo[:, s:o]
    mono = held.mean(0)
    mid, side = (held[0] + held[1]) / 2, (held[0] - held[1]) / 2
    fps = sr / HOP

    rms_db = _frames_db(mono)
    peak_db = rms_db.max()
    loud = rms_db > peak_db - 30
    S = np.abs(librosa.stft(mono, n_fft=N_FFT, hop_length=HOP)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    n = min(S.shape[1], len(rms_db))
    S, rms_db, loud = S[:, :n], rms_db[:n], loud[:n]
    w = S.sum(0)
    centroid = (freqs[:, None] * S).sum(0) / (w + EPS)
    log_c = np.log2(centroid + 1.0)
    out: dict[str, float] = {}

    # --- spectrum
    out["loudness"] = _db((mono ** 2).mean())
    out["brightness"] = float(np.log2(np.average(centroid, weights=w + EPS) + 1.0))
    P = S[:, loud].mean(1)
    tot = P.sum() + EPS
    for b, (lo, hi) in BANDS.items():
        out[b] = max(_db(P[(freqs >= lo) & (freqs < hi)].sum() / tot), -60.0)
    f0n = 440 * 2 ** ((note - 69) / 12)
    centers = np.array([c for c in 50 * 2 ** (np.arange(0, 30) / 3) if max(50, 0.7 * f0n) <= c <= 12000])
    lv = np.array([_db(P[(freqs >= c * 2 ** (-1 / 6)) & (freqs < c * 2 ** (1 / 6))].sum()) for c in centers])
    lv = np.maximum(lv, lv.max() - 60)
    out["tilt"] = float(np.polyfit(np.log2(centers), lv, 1)[0])
    cs = np.cumsum(P) / tot
    out["rolloff"] = float(np.log2(freqs[min(np.searchsorted(cs, 0.95), len(freqs) - 1)] + 1.0))

    # --- harmonics (fine spectrum, f0 from the note)
    P32 = _ltas(mono, 32768)
    freqs32 = librosa.fft_frequencies(sr=sr, n_fft=32768)
    f0, clarity = _pick_f0(P32, freqs32, note)
    out.update(_harmonic_features(P32, freqs32, f0, clarity))
    out["f0_oct"] = float(np.log2(f0 / f0n))
    out["noisiness"] = _noisiness(mono, sr, f0)

    # --- envelope
    env = 10 ** (rms_db / 20)
    pk = env.max()
    t10, t90 = int(np.argmax(env >= 0.1 * pk)), int(np.argmax(env >= 0.9 * pk))
    out["attack"] = float(np.log2(max(t90 - t10, 0) / fps + 0.002))
    from scipy.ndimage import uniform_filter1d
    smooth = uniform_filter1d(rms_db, size=max(int(0.2 * fps), 1), mode="nearest")  # tremolo averaged out
    held_level = np.median(smooth[-24:])
    out["sustain"] = float(np.clip(held_level - smooth.max(), -60, 0))
    drop = min(smooth.max() - held_level, 60)
    if drop >= 3:  # decay = time from the peak until half of the fall (in dB) to the held level is done
        tpk = int(np.argmax(smooth))
        hit = np.nonzero(smooth[tpk:] <= smooth.max() - drop / 2)[0]
        out["decay"] = float(np.log2((hit[0] if len(hit) else n - tpk) / fps + 0.01))
    else:
        out["decay"] = np.nan  # barely decays: no decay time to speak of
    rel = stereo[:, o:min(e, stereo.shape[1])].mean(0)
    if len(rel) >= N_FFT:
        rel_db = _frames_db(rel)
        level_off = rms_db[-3:].mean()
        if level_off < -90:
            t_rel = 0.0  # already silent at key-up
        else:
            hit = np.nonzero(rel_db <= max(level_off - 40, -100))[0]
            t_rel = (hit[0] if len(hit) else len(rel_db)) / fps  # capped at the window
        out["release"] = float(np.log2(t_rel + 0.01))
    else:
        out["release"] = np.nan
    out["echo"] = _echo(stereo[:, o:min(e, stereo.shape[1])].mean(0), sr, float(np.median(rms_db[-10:])))
    tail_seg = stereo[:, o:min(o + sr // 2, e)].mean(0)
    out["tail"] = float(np.clip(_db((tail_seg ** 2).mean()) - _db((mono ** 2).mean()), -60, 20))

    # --- evolution / modulation
    idx = np.arange(n)
    onset = (idx < int(0.1 * fps)) & (rms_db > peak_db - 40)
    later = loud & (idx >= n // 2)
    if onset.any() and later.any():
        out["onset_bright"] = float(np.average(log_c[onset], weights=w[onset] + EPS)
                                    - np.average(log_c[later], weights=w[later] + EPS))
    else:
        out["onset_bright"] = 0.0
    lf = np.nonzero(loud)[0]
    last = lf[-1] if len(lf) else n - 1
    k = min(5, last + 1)  # "same" returns max(len, k) values: a note loud for < 5 frames needs a shorter kernel
    track = np.convolve(log_c[: last + 1], np.ones(k) / k, mode="same")  # ~50 ms smoothing
    c_end = np.median(track[int(0.7 * len(track)):]) if len(track) > 3 else track.mean()
    excess = np.maximum(track - c_end - 0.05, 0) * loud[: last + 1]
    t = np.arange(len(track)) / fps
    # 2026-11-30: no burst (onset_bright under its threshold) = not measured (NaN), not a floor value; the floor made
    # a small onset change that crossed the gate read as a huge sweep_time jump (docs/feature_audit.md)
    out["sweep_time"] = (float(np.log2((t * excess).sum() / excess.sum() + 0.02))
                         if out["onset_bright"] >= THRESHOLDS["onset_bright"] and excess.sum() / fps > 0.01
                         else np.nan)
    after_attack = loud.copy()
    after_attack[: t90 + 1] = False
    out["movement"] = float(log_c[after_attack].std()) if after_attack.sum() > 3 else 0.0
    t_full = int(np.argmax(rms_db >= peak_db - 6))  # modulation measured once the note is near full level
    out["tremolo"] = _mod_depth(rms_db[(idx >= t_full) & (idx <= last)], fps)
    out["beating"] = _beating(mono, sr, f0, clarity, t_full)
    f_per, periodicity = _period(mono, sr, note, t_full / fps)
    vib = _vibrato(mono, sr, f_per, periodicity, t_full / fps)
    out["vibrato"] = vib[0]
    out["mod_rate"] = _mod_rate(mono, sr, t_full / fps, (last + 1) / fps, vib)

    # --- stereo
    out["width"] = max(_db((side ** 2).mean()) - _db((mid ** 2).mean()), -40.0)
    if held[0].std() > 1e-6 and held[1].std() > 1e-6:
        out["correlation"] = float(np.corrcoef(held[0], held[1])[0, 1])
    else:
        out["correlation"] = 1.0
    return out


def features(stereo: np.ndarray, cfg: RenderConfig) -> dict[str, float]:
    """Average of per-note features over the configured notes (NaN only if NaN for every note)."""
    per_note = [note_features(stereo, cfg.sample_rate, *seg, note=ev.note)
                for seg, ev in zip(cfg.segments(), cfg.events)]
    out = {}
    for k in FEATURES + ["f0_oct"]:
        v = np.array([f[k] for f in per_note], float)
        out[k] = float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")
    return out


# ---------------------------------------------------------------- comparing
def delta(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    """after - before. NaN (unmeasurable) -> 0. Band levels: the common shift across non-empty bands is
    removed, so a pure level change or an overall rebalance doesn't light up every band."""
    d = {}
    for k in FEATURES:
        v = after.get(k, np.nan) - before.get(k, np.nan)  # a feature added later is missing from older measurements
        d[k] = float(v) if np.isfinite(v) else 0.0
    if max(before["noisiness"], after["noisiness"]) < NOISE_FLOOR:  # NaN compares False: kept as is (0 above)
        d["noisiness"] = 0.0
    if abs(after.get("f0_oct", 0) - before.get("f0_oct", 0)) > 0.1:  # analysed at different octaves
        for k in _HARM + ("beating",):
            d[k] = 0.0
    valid = [b for b in BANDS if max(before[b], after[b]) > BAND_FLOORS.get(b, BAND_FLOOR)]
    med = float(np.median([d[b] for b in valid])) if valid else 0.0
    for b in BANDS:
        d[b] = d[b] - med if b in valid else 0.0
    return d


def noise_thresholds(noise: dict[str, float], base: dict[str, float] = THRESHOLDS,
                     factor: float = 3.0) -> dict[str, float]:
    """Per-patch thresholds: at least `factor` x the change seen between two renders of the same patch
    (Surge's randomness), and never below the base threshold."""
    return {k: max(base[k], factor * abs(noise.get(k, 0.0))) for k in FEATURES}


def audible(d: dict[str, float], thresholds: dict[str, float] = THRESHOLDS) -> list[str]:
    """Features whose change exceeds its threshold, largest (relative) first."""
    # .get: records measured before a feature existed (mod_rate, 2026-12-04) lack it -> no change
    thr = lambda k: thresholds.get(k, THRESHOLDS[k])
    hits = [(abs(d.get(k, 0.0)) / thr(k), k) for k in FEATURES if abs(d.get(k, 0.0)) >= thr(k)]
    return [k for _, k in sorted(hits, reverse=True)]


MIN_STRENGTH = 3.0  # main (non-loudness) effect must be >= 3x its audibility threshold to be kept

# An edit that makes the sound (nearly) vanish is not kept: its "after" features describe near-silence (e.g. cutoff
# to 14 Hz read as "darker x49" while the note is 39 dB quieter), and the request written from them can't be heard.
# Listening check 2026-12-05 (Tomer): such an original edit was "can't be heard". ~4% of kept train edits.
SILENCE_DB = -50.0      # loudness after the edit at or below this = near-silent
MAX_LEVEL_DROP = 15.0   # dB: a bigger drop in loudness drowns the edit's other changes


def too_quiet(before: dict[str, float], after: dict[str, float]) -> bool:
    """True if the edit leaves the sound near-silent or much quieter (see SILENCE_DB, MAX_LEVEL_DROP)."""
    return after["loudness"] <= SILENCE_DB or after["loudness"] - before["loudness"] <= -MAX_LEVEL_DROP


def strength(d: dict[str, float], thresholds: dict[str, float] = THRESHOLDS) -> float:
    """How far the biggest non-loudness change is above its threshold (1 = just audible)."""
    return max(abs(d.get(k, 0.0)) / thresholds.get(k, THRESHOLDS[k]) for k in FEATURES if k != "loudness")


# Plain physical facts (not style adjectives): the writer LLM picks its own words from these.
_WORDS = {  # feature: (if it went up, if it went down, number format for logs)
    "loudness": ("louder", "quieter", "{:+.1f} dB"),
    "brightness": ("brighter (spectral balance higher)", "darker (spectral balance lower)", "{:+.2f} oct centroid"),
    "tilt": ("spectrum tilted toward the highs", "spectrum tilted toward the lows", "{:+.1f} dB/oct"),
    "rolloff": ("high frequencies reach higher", "high frequencies stop lower", "{:+.2f} oct"),
    "sub": ("more sub (below 60 Hz)", "less sub (below 60 Hz)", "{:+.1f} dB"),
    "bass": ("more bass (60-250 Hz)", "less bass (60-250 Hz)", "{:+.1f} dB"),
    "lowmid": ("more low-mids (250-500 Hz)", "fewer low-mids (250-500 Hz)", "{:+.1f} dB"),
    "mid": ("more mids (500 Hz-2 kHz)", "fewer mids (500 Hz-2 kHz)", "{:+.1f} dB"),
    "uppermid": ("more upper-mids (2-4 kHz)", "fewer upper-mids (2-4 kHz)", "{:+.1f} dB"),
    "presence": ("more presence (4-8 kHz)", "less presence (4-8 kHz)", "{:+.1f} dB"),
    "air": ("more air (above 8 kHz)", "less air (above 8 kHz)", "{:+.1f} dB"),
    "resonance": ("a stronger resonant peak", "a weaker resonant peak", "{:+.1f} dB"),
    "fundamental": ("stronger fundamental (the note's own pitch)", "weaker fundamental", "{:+.1f} dB"),
    "oddeven": ("odd harmonics stronger vs even (more square-like)", "even harmonics stronger vs odd (more saw-like)",
                "{:+.1f} dB"),
    "harmslope": ("upper harmonics fall off more gently", "upper harmonics fall off more steeply", "{:+.1f} dB/oct"),
    "richness": ("more audible harmonics", "fewer audible harmonics", "x{:.2f} count"),
    "spread": ("each harmonic smeared wider (more detuned copies)", "harmonics tighter, more focused pitch",
               "x{:.2f} cents"),
    "noisiness": ("more noise between the harmonics", "less noise between the harmonics", "{:+.1f} dB"),
    "attack": ("slower, softer start of each note", "faster, sharper start of each note", "x{:.1f} rise time"),
    "decay": ("notes fall from their peak more slowly", "notes fall from their peak faster", "x{:.1f} time"),
    "sustain": ("holds its level more while held", "fades more while held", "{:+.1f} dB"),
    "release": ("takes longer to die away after key-up", "dies away sooner after key-up", "x{:.1f} time"),
    "tail": ("more sound after key-up", "less sound after key-up", "{:+.1f} dB"),
    "echo": ("distinct repeats (echoes) after each note", "fewer or weaker echoes after each note", "{:+.1f} dB"),
    "onset_bright": ("brighter burst at the start of each note than the held part",
                     "less of a bright burst at the start of each note", "{:+.2f} oct"),
    "sweep_time": ("that brightness burst lasts longer", "that brightness burst is shorter", "x{:.1f} time"),
    "movement": ("brightness moves more over time", "brightness steadier over time", "{:+.2f}"),
    "tremolo": ("more level pulsing (tremolo)", "less level pulsing", "{:+.1f} dB"),
    "beating": ("more beating/shimmer inside the harmonics", "less beating inside the harmonics", "{:+.1f} dB"),
    "vibrato": ("more pitch wobble (vibrato)", "less pitch wobble", "{:+.0f} cents"),
    "mod_rate": ("the pulsing / wobble goes faster", "the pulsing / wobble goes slower", "x{:.2f} speed"),
    "width": ("wider stereo image", "narrower stereo image", "{:+.1f} dB side/mid"),
    "correlation": ("left and right more alike (more mono)", "left and right less alike (more diffuse)", "{:+.2f}"),
}
_LOG2 = {"attack", "decay", "release", "sweep_time", "richness", "spread", "mod_rate"}  # shown as ratios


def _size(ratio: float) -> str:
    """How far above the audibility threshold, in words."""
    return "slightly" if ratio < 2 else "noticeably" if ratio < 5 else "much"


def describe(d: dict[str, float], thresholds: dict[str, float] = THRESHOLDS, numbers: bool = True,
             max_items: int | None = None) -> str:
    """Summary of a feature delta, biggest effect first.

    numbers=True  -> for logs/humans:  "brighter (...) (+0.32 oct centroid); quieter (-5.0 dB)"
    numbers=False -> for the LLM:      "much brighter (...); slightly quieter" (no units to copy)
    """
    out = []
    for k in audible(d, thresholds)[:max_items]:
        up, down, fmt = _WORDS[k]
        word = up if d[k] > 0 else down
        if numbers:
            val = 2 ** d[k] if k in _LOG2 else d[k]
            out.append(f"{word} ({fmt.format(val)})")
        else:
            out.append(f"{_size(abs(d[k]) / thresholds.get(k, THRESHOLDS[k]))} {word}")
    return "; ".join(out) if out else "no clearly audible change"
