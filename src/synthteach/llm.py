"""Free-tier LLM access (OpenAI-compatible) + the prompt that writes REQUEST / EXPLANATION.

Configure in a `.env` file at the repo root (never committed), e.g.
    LLM_PROVIDER=groq            # groq | gemini | openrouter | nvidia | ollama
    LLM_FALLBACK=gemini:gemini-3.5-flash,gemini:gemini-3.5-flash-lite
                                 # optional, comma list of provider[:model]; each is used when the one before
                                 # it hits a daily quota (quotas are per model)
    GROQ_API_KEY=...
    GEMINI_API_KEY=...
    LLM_MODEL=...                # optional, overrides the primary provider's default model
    GEMINI_MODEL=...             # optional, per-provider override (GROQ_MODEL, OPENROUTER_MODEL, ...)
Responses are cached on disk (keyed by model + prompt), so re-running costs nothing; a prompt answered by a
fallback model is reused from the cache on later runs instead of asking the primary again.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

PROVIDERS = {
    #             base_url                                                    key env               default model                                  min seconds between calls
    "groq":       ("https://api.groq.com/openai/v1",                          "GROQ_API_KEY",       "openai/gpt-oss-120b",                        2.1),
    "gemini":     ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY",     "gemini-3.5-flash",                           4.1),
    "openrouter": ("https://openrouter.ai/api/v1",                            "OPENROUTER_API_KEY", "meta-llama/llama-3.3-70b-instruct:free",     3.1),
    # NVIDIA build.nvidia.com: same gpt-oss-120b weights as Groq; free, ~40 requests/min, no daily cap reported (2026-11)
    "nvidia":     ("https://integrate.api.nvidia.com/v1",                     "NVIDIA_API_KEY",     "openai/gpt-oss-120b",                        1.6),
    "ollama":    ("http://localhost:11434/v1",                               "",                   "llama3.1:8b",                                0.0),
}

# Smaller/cheaper model for the request-vs-change check (override with LLM_JUDGE_MODEL).
# gemini-2.5-* are retired (404); gemini-3.7/3.8-flash and flash-latest gave 503s on the free tier (2026-11-22).
# Free-tier quotas are per model (gemini-3.5-flash: 20 requests/day), so the judge uses a different model.
JUDGE_DEFAULTS = {"groq": "openai/gpt-oss-20b", "gemini": "gemini-3.1-flash-lite"}


class QuotaExhausted(RuntimeError):
    """Daily quota used up: retrying later in this run is pointless, switch provider instead."""


def _is_daily_quota(e: Exception) -> bool:
    body = getattr(e, "body", None)  # Gemini puts the details in the body; str(e) is just "Error code: 429"
    msg = (str(e) + " " + (json.dumps(body) if body is not None else "")).lower()
    return ("429" in msg or "ratelimit" in type(e).__name__.lower() or "resource_exhausted" in msg) and \
        any(t in msg for t in ("per day", "(tpd)", "(rpd)", "perday", "daily", "free_tier_requests"))

STYLES = {  # CLAUDE.md §7 had 4 styles (20/40/20/20); "imagery" added 2026-11-24 (Tomer: metaphoric musical language)
    "direct": (0.15, 'names the sound quality with a plain everyday word (e.g. "make it brighter")'),
    "indirect": (0.3, 'describes the goal or context, not the quality itself (e.g. "I need this to cut through the mix")'),
    "comparison": (0.15, 'compares to a familiar sound, instrument, era or genre (e.g. "more like {examples}")'),
    "complaint": (0.2, 'says what is wrong with the sound now (e.g. "it sounds boxy and dull")'),
    "imagery": (0.2, 'uses ONE image, metaphor or feeling the way musicians talk, instead of plain words like brighter, '
                     'darker, airy or wider. Keep it short, as said aloud in a studio. If one of these fits this '
                     'change, use it: {examples}; otherwise pick your own image that fits'),
}
# Rotating examples (3 imagery / 2 comparison per request, picked by code): one fixed example gets copied
# (the old "old 80s pad" example produced 51 of 124 comparison requests).
EXAMPLES = {
    "imagery": [
        "more cloudy", "hazier", "like it's in fog", "more light in the sound", "sunnier", "more golden",
        "not heavenly enough", "more angelic", "like it's floating in the sky", "more cosmic", "ghostly",
        "glassier", "more crystal", "icier", "frostier", "more velvety", "silkier", "creamier", "smoky", "dusty",
        "rusty", "woody", "rubbery", "like a toy", "more liquid", "like it's underwater", "bubbly", "chewy",
        "breathier", "fluffier", "heavier", "like it's behind a curtain", "under a blanket", "through a wall",
        "from far away", "like it's in a cathedral", "more cinematic", "sparkling like stars", "more alive",
        "sleepier", "angrier", "sadder", "more hopeful", "more nervous", "more mysterious", "more dreamy",
    ],
    "comparison": [
        "an old 80s pad", "a church organ", "a music box", "a vintage analog bass", "a 70s string machine",
        "a dubstep growl", "a trance lead", "a film-score drone", "a chiptune game sound", "an electric piano",
        "lo-fi hip-hop keys", "a prog-rock lead", "a modern pop pluck", "a house piano stab", "a choir", "a harp",
        "a distorted guitar", "a flute", "a bell", "a synthwave bass", "an acid techno line", "a cello",
        "an ambient pad", "a steel drum", "a brass section",
    ],
}
N_EXAMPLES = {"imagery": 3, "comparison": 2}
STYLE_TEMPERATURE = {"imagery": 1.0}  # a little more freedom for images (others 0.9)
BANNED = ["cutoff", "filter", "resonance", "envelope", "LFO", "oscillator", "detune", "unison",
          "waveshaper", "semitone", "Hz", "dB", "parameter", "knob", "FM", "ring mod", "formant", "wavetable"]

PROMPT = """You are helping build training data for a tool that edits synthesizer patches from plain language.

A user is playing this Surge XT patch:
{patch}

Then this change was made:
{change}

How the sound changed (measured, biggest effect first): {effect}.
Perceptual ratings (published models fitted to listening tests): {ratings}.{hints}

Write:
1. REQUEST: one sentence the user might say while hearing the ORIGINAL sound, asking for this result.
   - It must ask for the first (biggest) effect above, in the right direction. Do not ask for anything that did not change.
   - Style: {style} - the request {style_desc}.
   - Sound like a real musician talking. Do not use these words in the request: {banned}.
2. EXPLANATION: two or three short sentences to the user, like a friendly synth teacher.
   - Say what was changed, naming every changed control as written above with its value before -> after,
     and in plain words what that control does in this patch.
   - Then say what to listen for, using only the effects listed above (mainly the biggest ones).
   - If the request uses an image or feeling word, say in a few words how this change gives that quality.
   - Do not add any other numbers, and do not claim effects that are not listed.

Answer in exactly this format:
REQUEST: ...
EXPLANATION: ..."""

JUDGE_PROMPT = """A musician asked a synthesizer tool for a change to the sound.

Musician's request: "{request}"

What the tool's change actually did to the sound (biggest effect first): {effect}.

Does the change give the musician what they asked for? Consider the direction (e.g. brighter vs darker)
and whether the main thing they asked for actually happened. Small side effects are fine.

Answer in exactly this format:
MATCH: yes | partly | no
REASON: one short sentence"""


def pick_style(rng: random.Random) -> str:
    names = list(STYLES)
    return rng.choices(names, [STYLES[n][0] for n in names])[0]


def style_desc(style: str, examples_seed: str = "") -> str:
    """The style's description, with its rotating examples picked deterministically from examples_seed."""
    pool = EXAMPLES.get(style)
    if not pool:
        return STYLES[style][1]
    picks = random.Random(examples_seed).sample(pool, N_EXAMPLES[style])
    return STYLES[style][1].format(examples=" or ".join(picks) if style == "comparison"
                                   else ", ".join(f'"{p}"' for p in picks))


# ---------------------------------------------------------------- timbre word hints (2026-11-26)
# Tomer: the requests use few timbre words (bright, dark, sharp, soft ...) and almost none of the ones listening
# studies find (hollow, nasal, thin, fat, rich, pure ...; scripts/vocab_check.py, docs/report_notes.md). So half
# of the prompts (HINT_SHARE, chosen per record) get optional words for the measured effects: a word is offered
# only when its effect really happened, a couple at a time, rotated (AttrPrompt-style attributes, not one fixed
# list, which would be copied everywhere). The other half gets the old prompt unchanged: an A/B for the report.
# The check is not told about the hints, so a hinted word is kept only if the checker reads it the same way.
# Sources: listening-study adjectives (Zacharakis et al. 2012, Reymore & Huron 2020, Pratt & Doak 1976, Hayes et al.
# 2022) where they fit an effect, else common studio words. None of these is in BANNED.
HINT_SHARE = 0.5
HINT_WORDS = {  # (feature, +1 = went up / -1 = went down): words for the result
    # no brightness / tilt words: bright / dark already fill the requests (183 / 71 of 756 kept), and as the
    # most common biggest effect they took most hint slots (first draft: "open" / "brilliant" ~800x each)
    ("sub", 1): ["rumbling", "subby"], ("bass", 1): ["fat", "full"], ("bass", -1): ["thin", "tinny"],
    ("lowmid", 1): ["thick", "warm"], ("lowmid", -1): ["less muddy", "clearer"],
    ("mid", 1): ["nasal", "honky"], ("mid", -1): ["scooped"],
    ("uppermid", 1): ["edgy", "shrill"], ("uppermid", -1): ["less shrill", "smoother"],
    ("presence", 1): ["crisp", "cutting"], ("presence", -1): ["muffled", "distant"],
    ("air", 1): ["open", "breathy"], ("air", -1): ["closed", "muffled"],
    ("resonance", 1): ["squelchy", "peaky"], ("resonance", -1): ["less peaky", "smoother"],
    ("fundamental", 1): ["round", "solid"], ("fundamental", -1): ["thin"],
    ("oddeven", 1): ["hollow", "clarinet-like"], ("oddeven", -1): ["full", "buzzy"],
    ("harmslope", 1): ["buzzy", "brassy"], ("harmslope", -1): ["mellow", "round"],
    ("richness", 1): ["rich", "complex"], ("richness", -1): ["pure", "simple"],
    ("spread", 1): ["thick", "lush", "chorused"], ("spread", -1): ["focused", "tight"],
    # no noisiness words: "noise between the harmonics" also rises with drive and heavy detune, so "breathy" /
    # "hissy" would mislabel those edits (and noisy / gritty are common already)
    ("attack", 1): ["swelling"], ("attack", -1): ["snappy", "punchy"],
    ("decay", 1): ["ringing"], ("decay", -1): ["tight", "percussive"],
    ("sustain", 1): ["sustained"], ("sustain", -1): ["percussive"],
    ("release", 1): ["lingering"], ("release", -1): ["tight", "dry"],
    ("tail", 1): ["lingering", "washy"], ("tail", -1): ["dry", "tight"],
    ("echo", 1): ["echoey"], ("echo", -1): ["dry"],
    ("onset_bright", 1): ["plucky", "snappy"], ("onset_bright", -1): ["soft-edged"],
    ("sweep_time", 1): ["sweeping", "wah-like"], ("sweep_time", -1): ["snappier"],
    ("movement", 1): ["animated", "evolving"], ("movement", -1): ["static", "steady"],
    ("tremolo", 1): ["pulsing", "throbbing"], ("tremolo", -1): ["steady"],
    ("beating", 1): ["shimmering", "lush"], ("beating", -1): ["steady", "focused"],
    ("vibrato", 1): ["warbly", "wobbly"], ("vibrato", -1): ["steady"],
    ("width", 1): ["spacious", "wide"], ("width", -1): ["focused", "centered"],
    ("correlation", 1): ["centered"], ("correlation", -1): ["spacious", "diffuse"],
}


def word_hints(delta: dict[str, float], thresholds: dict[str, float], rng: random.Random,
               n_effects: int = 2, per_effect: int = 2, look: int = 3) -> list[tuple[str, str]]:
    """[(word, effect)] for up to `n_effects` of the `look` biggest audible effects that have words, up to
    `per_effect` words each, picked at random."""
    from . import features as F
    out = []
    effects = [k for k in F.audible(delta, thresholds)[:look] if HINT_WORDS.get((k, 1 if delta[k] > 0 else -1))]
    for k in effects[:n_effects]:
        sign = 1 if delta[k] > 0 else -1
        words = HINT_WORDS[(k, sign)]
        effect = F._WORDS[k][0 if sign > 0 else 1].split(" (")[0]
        out += [(w, effect) for w in rng.sample(words, min(per_effect, len(words)))]
    return out


def hint_line(hints: list[tuple[str, str]]) -> str:
    if not hints:
        return ""
    by_effect: dict[str, list[str]] = {}
    for w, e in hints:
        by_effect.setdefault(e, []).append(w)
    return ("\nTimbre words musicians often use for these effects (optional: use one only if it fits the change "
            "and the style, otherwise your own words): " + "; ".join(f"{' or '.join(ws)} ({e})"
                                                                     for e, ws in by_effect.items()) + ".")


def build_prompt(patch_text: str, change_text: str, effect: str, style: str, ratings: str = "not measured",
                 examples_seed: str = "", hints: list[tuple[str, str]] = ()) -> str:
    return PROMPT.format(patch=patch_text, change=change_text, effect=effect, style=style, ratings=ratings,
                         hints=hint_line(list(hints)), style_desc=style_desc(style, examples_seed),
                         banned=", ".join(BANNED))


def build_judge_prompt(request: str, effect: str) -> str:
    return JUDGE_PROMPT.format(request=request, effect=effect)


def parse_judge(text: str) -> tuple[str, str] | None:
    m = re.search(r"MATCH:\s*(yes|partly|no)", text, re.I)
    r = re.search(r"REASON:\s*(.+)", text, re.S)
    if not m:
        return None
    return m.group(1).lower(), (r.group(1).strip() if r else "")


def parse_response(text: str) -> tuple[str, str] | None:
    m_req = re.search(r"REQUEST:\s*(.+?)\s*(?:\n|EXPLANATION:)", text, re.S)
    m_exp = re.search(r"EXPLANATION:\s*(.+)", text, re.S)
    if not (m_req and m_exp):
        return None
    def clean(s: str) -> str:  # normalize typographic spaces/hyphens/quotes some models emit
        s = s.translate(str.maketrans({"\u202f": " ", "\u00a0": " ", "\u2011": "-", "\u2010": "-",
                                       "\u2019": "'", "\u201c": '"', "\u201d": '"'}))
        return re.sub(r"\s+", " ", s).strip().strip('"').strip()
    return clean(m_req.group(1)), clean(m_exp.group(1))


def banned_words_used(request: str) -> list[str]:
    return [w for w in BANNED if re.search(rf"\b{re.escape(w)}\b", request, re.I)]


def load_env(path: Path = ROOT / ".env") -> None:
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                v = v.split(" #", 1)[0]  # allow inline comments
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


@dataclass
class LLM:
    """One provider + model."""
    provider: str
    model: str
    client: object
    min_interval: float
    cache_path: Path = ROOT / "data" / "cache" / "llm.jsonl"
    _last: float = 0.0

    @classmethod
    def from_env(cls, judge: bool = False) -> "LLM | LLMChain | None":
        """The configured provider, followed by LLM_FALLBACK providers that have a key (an LLMChain if any).
        None if nothing is configured (pipeline then stores prompts only).
        judge=True gives the clients for the consistency check (LLM_JUDGE_MODEL / JUDGE_DEFAULTS)."""
        load_env()
        names = [os.environ.get("LLM_PROVIDER", "").lower()]
        names += [x.strip().lower() for x in os.environ.get("LLM_FALLBACK", "").split(",") if x.strip()]
        members, seen = [], set()
        for i, entry in enumerate(names):
            provider, _, model = entry.partition(":")
            m = cls._one(provider, judge, primary=i == 0, model=model or None)
            if m and m.name not in seen:  # judge entries collapse to one judge model per provider
                seen.add(m.name)
                members.append(m)
        if not members:
            return None
        return members[0] if len(members) == 1 else LLMChain(members)

    @classmethod
    def _one(cls, provider: str, judge: bool, primary: bool, model: str | None = None) -> "LLM | None":
        if provider not in PROVIDERS:
            return None
        base, key_env, default, interval = PROVIDERS[provider]
        key = os.environ.get(key_env, "") if key_env else "ollama"
        if not key:
            return None
        from openai import OpenAI
        model = model or os.environ.get(f"{provider.upper()}_MODEL", default)
        if primary:
            model = os.environ.get("LLM_MODEL", model)
        if judge:  # the judge ignores per-entry models: it uses its own (cheaper, separate-quota) model
            model = (os.environ.get("LLM_JUDGE_MODEL") if primary else None) or JUDGE_DEFAULTS.get(provider, model)
        return cls(provider, model, OpenAI(base_url=base, api_key=key), interval)

    @property
    def name(self) -> str:
        return f"{self.provider}:{self.model}"

    def _key(self, prompt: str, temperature: float, reasoning: str) -> str:
        tag = "" if reasoning == "low" else f"\n{reasoning}"  # keeps existing cache keys valid
        return hashlib.sha256(f"{self.model}\n{temperature}{tag}\n{prompt}".encode()).hexdigest()

    def cached(self, prompt: str, temperature: float = 0.9, reasoning: str = "low") -> str | None:
        return self._read_cache().get(self._key(prompt, temperature, reasoning))

    def complete(self, prompt: str, temperature: float = 0.9, retries: int = 5, reasoning: str = "low") -> str:
        """reasoning: effort for reasoning models (gpt-oss, gemini-2.5): low | medium | high.
        Raises QuotaExhausted at once when the provider's daily quota is used up."""
        key = self._key(prompt, temperature, reasoning)
        hit = self._read_cache().get(key)
        if hit is not None:
            return hit
        thinks = "gpt-oss" in self.model or self.provider == "gemini"
        qwen = "qwen" in self.model.lower()
        for attempt in range(retries):
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            try:
                self._last = time.time()
                extra = {"reasoning_effort": reasoning} if thinks else {}
                if qwen and self.provider == "groq":  # keep Qwen's <think> text out of the answer
                    extra = {"reasoning_format": "hidden"}
                r = self.client.chat.completions.create(
                    model=self.model, temperature=temperature,
                    max_tokens=1500 if (reasoning == "low" and self.provider != "gemini" and not qwen) else 4000,
                    messages=[{"role": "user", "content": prompt}], extra_body=extra or None)
                text = r.choices[0].message.content or ""
                if text.strip():  # an empty answer (all tokens spent reasoning) is not cached: asked again next run
                    self._write_cache(key, text)
                return text
            except Exception as e:  # per-minute limits / transient errors: back off and retry
                if _is_daily_quota(e):
                    raise QuotaExhausted(f"{self.name}: {str(e)[:160]}") from e
                if "request too large" in str(e).lower():  # Groq qwen: max_tokens > its per-minute output limit;
                    raise QuotaExhausted(f"{self.name}: request too large for its per-minute limit") from e  # skip it
                if attempt == retries - 1:
                    raise
                time.sleep(min(60, 5 * 2 ** attempt))
                print(f"  LLM retry {attempt + 1}: {type(e).__name__}: {str(e)[:120]}")
        raise RuntimeError("unreachable")

    def _read_cache(self) -> dict[str, str]:
        mem = _CACHES.get(self.cache_path)
        if mem is None:
            mem = {}
            if self.cache_path.exists():
                for line in self.cache_path.read_text().splitlines():
                    if line.strip():
                        d = json.loads(line)
                        mem[d["key"]] = d["text"]
            _CACHES[self.cache_path] = mem
        return mem

    def _write_cache(self, key: str, text: str) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a") as f:
            f.write(json.dumps({"key": key, "model": self.name, "text": text}) + "\n")
        self._read_cache()[key] = text


_CACHES: dict[Path, dict[str, str]] = {}


class LLMChain:
    """Primary + fallbacks. Cached answers from any member are reused (primary first); otherwise members are
    tried in order, skipping those whose daily quota ran out in this run. `name` = the member that answered last."""

    def __init__(self, members: list[LLM]):
        self.members = members
        self.exhausted: set[str] = set()
        self._used = members[0]

    @property
    def name(self) -> str:
        return self._used.name

    def complete(self, prompt: str, temperature: float = 0.9, retries: int = 5, reasoning: str = "low") -> str:
        for m in self.members:
            hit = m.cached(prompt, temperature, reasoning)
            if hit is not None:
                self._used = m
                return hit
        for m in self.members:
            if m.name in self.exhausted:
                continue
            try:
                text = m.complete(prompt, temperature, retries, reasoning)
                self._used = m
                return text
            except QuotaExhausted as e:
                self.exhausted.add(m.name)
                print(f"  daily quota used up -> next provider ({e})")
            except Exception as e:  # still failing after its retries (e.g. 503 overloaded): skip it for this run
                self.exhausted.add(m.name)
                print(f"  {m.name} keeps failing -> next provider ({type(e).__name__}: {str(e)[:120]})")
        raise QuotaExhausted("all providers' daily quotas are used up: " + ", ".join(self.exhausted))
