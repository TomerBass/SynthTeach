"""Render Surge XT patches to audio through the Surge XT VST3 plugin (via Spotify's pedalboard).

How a patch gets into the plugin:
    The VST3's state (pedalboard `raw_state`) is JUCE's wrapper:
        b'VC2!' | uint32 LE length | <VST3PluginState><IComponent>{juce-base64(chunk)}</IComponent></VST3PluginState>
    and the IComponent bytes are exactly the Surge patch chunk (`SurgePatch.chunk()`).

Usage:
    r = SurgeRenderer()                        # loads the plugin once (~2 s); reuse it
    audio = r.render(SurgePatch.load(p))       # float32, shape (2, n_samples)
    r.render_to_file(p, "out/bass.wav")
    canon = r.canonicalize(p)                  # patch as Surge sees it (use this for parsing)

Notes:
    * Surge has randomness (unison/oscillator start phases, noise, random LFOs). Two renders of the same
      patch are close but not bit-identical; compare renders with features, not sample by sample.
    * One renderer is not thread-safe. For parallel rendering, use one renderer per process.
"""
from __future__ import annotations

import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf

from .fxp import SurgePatch

DEFAULT_PLUGIN = Path("/Library/Audio/Plug-Ins/VST3/Surge XT.vst3")

_JUCE_B64 = ".ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+"
_JUCE_LUT = {c: i for i, c in enumerate(_JUCE_B64)}
_WEIGHTS = 1 << np.arange(6)


def juce_b64_encode(data: bytes) -> str:
    """JUCE MemoryBlock::toBase64Encoding: '<size>.' + 6-bit groups, LSB first, custom alphabet."""
    bits = np.unpackbits(np.frombuffer(data, np.uint8), bitorder="little")
    bits = np.pad(bits, (0, -len(bits) % 6)).reshape(-1, 6)
    alphabet = np.frombuffer(_JUCE_B64.encode(), np.uint8)
    return f"{len(data)}." + alphabet[bits @ _WEIGHTS].tobytes().decode()


def juce_b64_decode(s: str) -> bytes:
    size, payload = s.split(".", 1)
    vals = np.array([_JUCE_LUT[c] for c in payload], np.uint8)
    bits = ((vals[:, None] >> np.arange(6)) & 1).astype(np.uint8).ravel()
    return np.packbits(bits[: int(size) * 8], bitorder="little").tobytes()


def chunk_to_vst3_state(chunk: bytes) -> bytes:
    # Same layout as JUCE's copyXmlToBinary: magic, length (excluding the NUL), text, NUL.
    xml = ('<?xml version="1.0" encoding="UTF-8"?> <VST3PluginState><IComponent>'
           f"{juce_b64_encode(chunk)}</IComponent></VST3PluginState>").encode()
    return b"VC2!" + struct.pack("<I", len(xml)) + xml + b"\0"


def vst3_state_to_chunk(state: bytes) -> bytes:
    if state[:4] != b"VC2!":
        raise ValueError("unexpected VST3 state header")
    xml = state[8:].decode("utf-8", "replace")
    m = re.search(r"<IComponent>([^<]*)</IComponent>", xml)
    if m is None:
        raise ValueError("no IComponent in VST3 state")
    return juce_b64_decode(m.group(1))


@dataclass(frozen=True)
class NoteEvent:
    note: int        # MIDI note number (60 = middle C)
    start_s: float
    end_s: float     # note-off time


@dataclass(frozen=True)
class RenderConfig:
    sample_rate: int = 48_000      # CLAP (larger_clap_music) expects 48 kHz
    # Default: two notes, an octave apart, with a gap so the release is audible.
    events: tuple[NoteEvent, ...] = (NoteEvent(48, 0.0, 2.0), NoteEvent(60, 2.5, 4.0))
    duration_s: float = 5.0        # total length (last note-off + 1 s tail)
    velocity: int = 100
    buffer_size: int = 512
    warmup_s: float = 0.25         # silent audio run after loading a patch, then discarded
    flush_s: float = 2.0           # silent audio run after each render so tails don't leak
    # Repeatable renders: reload the patch before every render (Surge re-seeds its randomness on load)
    # and make oscillators/LFOs restart at each note instead of free-running. The patch the model
    # sees is unchanged; this only affects how we *measure* it. Osc drift stays random by nature.
    repeatable: bool = True

    def segments(self) -> list[tuple[float, float, float]]:
        """(start, note_off, end) per note; a note's segment ends where the next note starts."""
        out = []
        for i, e in enumerate(self.events):
            end = self.events[i + 1].start_s if i + 1 < len(self.events) else self.duration_s
            out.append((e.start_s, e.end_s, end))
        return out


@dataclass
class SurgeRenderer:
    plugin_path: Path = DEFAULT_PLUGIN
    config: RenderConfig = field(default_factory=RenderConfig)

    def __post_init__(self):
        import pedalboard  # imported here so the rest of the package works without it
        self.plugin = pedalboard.load_plugin(str(self.plugin_path))
        if not self.plugin.is_instrument:
            raise RuntimeError(f"{self.plugin_path} is not an instrument plugin")
        self._loaded: bytes | None = None

    # ---------- loading ----------
    def load(self, patch: SurgePatch | str | Path) -> SurgePatch:
        if not isinstance(patch, SurgePatch):
            patch = SurgePatch.load(patch)
        chunk = patch.chunk()
        if chunk != self._loaded:
            self.plugin.raw_state = chunk_to_vst3_state(chunk)
            self._run_silence(self.config.warmup_s)  # Surge applies the patch on the audio thread
            self._loaded = chunk
        return patch

    def canonicalize(self, patch: SurgePatch | str | Path) -> SurgePatch:
        """Load `patch` and read it back from Surge.

        Surge upgrades old patch formats on load (e.g. some old files store floats as raw int bits),
        so values must be read from the canonical XML, never from the original file text.
        """
        patch = self.load(patch)
        chunk = vst3_state_to_chunk(self.plugin.raw_state)
        name = patch.name.encode("utf-8")[:27].ljust(28, b"\0")
        return SurgePatch.from_bytes(patch.header + name + struct.pack(">I", len(chunk)) + chunk, patch.path)

    # ---------- rendering ----------
    def render(self, patch: SurgePatch | str | Path) -> np.ndarray:
        """Play the configured notes on `patch`. Returns float32 array, shape (2, n_samples)."""
        if self.config.repeatable:
            if not isinstance(patch, SurgePatch):
                patch = SurgePatch.load(patch)
            patch = make_repeatable(patch)
            self._loaded = None  # force a reload -> same random seed every render
        self.load(patch)
        c = self.config
        midi = []
        for e in c.events:
            midi += [(bytes([0x90, e.note, c.velocity]), e.start_s), (bytes([0x80, e.note, 0]), e.end_s)]
        audio = self.plugin(midi, duration=c.duration_s, sample_rate=c.sample_rate,
                            num_channels=2, buffer_size=c.buffer_size, reset=False)
        self._run_silence(c.flush_s)
        return np.asarray(audio, dtype=np.float32)

    def render_to_file(self, patch: SurgePatch | str | Path, out_path: str | Path) -> Path:
        audio = self.render(patch)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(out_path, audio.T, self.config.sample_rate, subtype="FLOAT")
        return out_path

    def _run_silence(self, seconds: float) -> None:
        if seconds > 0:
            self.plugin([], duration=seconds, sample_rate=self.config.sample_rate,
                        num_channels=2, buffer_size=self.config.buffer_size, reset=False)


def make_repeatable(patch: SurgePatch) -> SurgePatch:
    """Oscillators retrigger (phase reset) and all LFOs key-trigger, in both scenes."""
    for scene in "ab":
        for i in (1, 2, 3):
            try:
                patch = patch.set(f"{scene}_osc{i}_retrigger", 1)
            except KeyError:
                pass
        for i in range(12):  # 6 voice LFOs + 6 scene LFOs
            try:
                patch = patch.set(f"{scene}_lfo{i}_trigmode", 1)
            except KeyError:
                pass
    return patch


def check_audio(audio: np.ndarray) -> list[str]:
    """Cheap sanity warnings for a render."""
    peak = float(np.abs(audio).max())
    warnings = []
    if not np.isfinite(audio).all():
        warnings.append("non-finite samples")
    if peak < 1e-4:
        warnings.append("silent")
    if peak > 1.0:
        warnings.append(f"clips (peak {peak:.2f})")
    return warnings


def main(argv: list[str] | None = None) -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Render Surge XT .fxp patches to WAV (48 kHz float, stereo).")
    ap.add_argument("patches", nargs="+", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path("data/renders"))
    ap.add_argument("--plugin", type=Path, default=DEFAULT_PLUGIN)
    args = ap.parse_args(argv)

    cfg = RenderConfig()
    r = SurgeRenderer(args.plugin, cfg)
    args.out.mkdir(parents=True, exist_ok=True)
    for path in args.patches:
        audio = r.render(path)
        out = args.out / f"{path.stem}.wav"
        sf.write(out, audio.T, cfg.sample_rate, subtype="FLOAT")
        rms_db = 20 * np.log10(np.sqrt((audio ** 2).mean()) + 1e-12)
        flags = check_audio(audio)
        print(f"{path.stem:30} peak {np.abs(audio).max():.3f}  rms {rms_db:6.1f} dBFS  -> {out}"
              + (f"  WARNING: {', '.join(flags)}" if flags else ""))


if __name__ == "__main__":
    main()
