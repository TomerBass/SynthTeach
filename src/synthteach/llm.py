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
{change}{recipe}

How the sound changed (measured, biggest effect first): {effect}.
Perceptual ratings (published models fitted to listening tests): {ratings}.{hints}

Write:
1. REQUEST: one sentence the user might say while hearing the ORIGINAL sound, asking for this result.
{ask}   - Style: {style} - the request {style_desc}.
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


# ---------------------------------------------------------------- timbre lexicon (2026-11-27)
# Tomer: the requests use few timbre words (bright, dark, sharp, soft ...) and almost none of the ones listening
# studies find (hollow, nasal, thin, fat, rich, pure ...; scripts/vocab_check.py, docs/report_notes.md). So half of
# the prompts (HINT_SHARE, chosen per record) list the whole timbre lexicon below as bare words, shuffled per prompt
# (words early in a list get picked more). The writer decides whether a word fits the change; we do not map words
# to effects. The other half gets the plain prompt: an A/B for the report. The check is not told about the list,
# so a word is kept only if the checker reads it the same way.
# First design (2026-11-26, commit 82d4999): 2 words per measured effect from a hand-made feature -> word table. It
# put our own word mapping into the data (the early 50% vs 62% kept gap at 248 requests was noise: 54% vs 53% at 532).
# Words: the 76 of scripts/vocab_check.py: listening studies (Zacharakis et al. 2012, Reymore & Huron 2020, Pratt &
# Doak 1976, Hayes et al. 2022, Audio Commons) plus common studio words; 16 of these added 2026-11-27 (scooped,
# snappy, dry, washy ...) so the list is not only timbre adjectives. None is in BANNED.
# OFF since 2026-11-28: neither design changed the kept rate or the words used (1,039 requests; the writer already
# uses these words without the list, docs/report_notes.md), so the list only cost prompt tokens. 0.5 = the A/B.
HINT_SHARE = 0.0
LEXICON = [
    "bright", "dark", "dull", "brilliant", "sparkling", "warm", "cold", "rough", "smooth", "harsh", "shrill", "sharp",
    "soft", "gentle", "clear", "pure", "rich", "full", "thick", "thin", "dense", "compact", "heavy", "deep",
    "hollow", "nasal", "reedy", "pinched", "buzzy", "metallic", "brassy", "woody", "noisy", "percussive", "rumbling",
    "singing", "watery", "boomy", "reverberant", "sweet", "fresh", "fat", "punchy", "airy", "muddy", "tinny", "crisp",
    "glassy", "gritty", "lush", "wobbly", "squelchy", "aggressive", "dreamy", "analog", "round", "wide", "distant",
    "bell-like", "plucky",
    # common studio words (added 2026-11-27): mid-range, envelope, space and movement
    "scooped", "honky", "boxy", "muffled", "snappy", "dry", "washy", "pulsing",
    "swelling", "tight", "focused", "edgy", "shimmering", "evolving", "creamy", "warbly",
]


def lexicon_order(rng: random.Random) -> list[str]:
    """The whole lexicon in a random order."""
    return rng.sample(LEXICON, len(LEXICON))


def hint_line(words: list[str]) -> str:
    if not words:
        return ""
    return ("\nTimbre words musicians use (optional: use one only if it describes the change you ask for and fits "
            "the style, otherwise use your own words): " + ", ".join(words) + ".")


ASK_ONE = ("   - It must ask for the first (biggest) effect above, in the right direction. Do not ask for anything that "
           "did not change.\n")


def two_effect_rule(effects: list[dict]) -> str:
    """The REQUEST rule for a two-effect record (two_effect.py): ask for both effects, each made by its own control."""
    a, b = (e["words"] for e in effects[:2])
    return (f"   - It must ask for BOTH of these results, each in the right direction: ({a}) AND ({b}). Two different "
            "controls made them, so a request for only one of them is wrong. Say them in your own words, joined "
            "naturally in one sentence. Do not ask for anything that did not change.\n")


def recipe_line(goal: str, expect_text: str, foundation: list[str]) -> str:
    """For recipe edits (recipes.py): what the step is for, in the tutorial's terms, and what was added first."""
    added = (" The patch lacked what this step needs, so the change first added: " + "; ".join(foundation) + "."
             if foundation else "")
    return (f"\n\nThis change is a sound-design step from a synth tutorial: {goal}. "
            f"What it should do to the sound: {expect_text}.{added}")


def intent_line(goal: str) -> str:
    """For layer / voice edits (layers.py): what the change is for, in plain words."""
    return f"\n\nWhat this change is for: {goal}."


RECIPE_STYLES = ("direct", "indirect", "complaint")  # no imagery (no checker keeps it on the recipe's meaning), no
# comparison (it would compare to an unrelated genre from EXAMPLES); half the requests name the recipe's own style


def recipe_request(rng: random.Random, style_name: str, expect_text: str) -> tuple[str, str, str]:
    """(request style, its description, REQUEST rule) for a recipe edit (recipes.py)."""
    if style_name and rng.random() < 0.5:
        desc = (f'names the sound or style the user wants, the way musicians do (e.g. "make it more {style_name}" or '
                f'"can it sound like a {style_name}?")')
        ask = (f"   - It must ask for this result by naming that sound or style ({style_name}); it may add a few words "
               f"on what should change ({expect_text}). Do not ask for anything that did not change.\n")
        return "named", desc, ask
    style = rng.choices(RECIPE_STYLES, [STYLES[x][0] for x in RECIPE_STYLES])[0]
    ask = (f"   - It must ask for this result ({expect_text}) in your own words, in the right direction. Do not ask "
           "for anything that did not change.\n")
    return style, STYLES[style][1], ask


def build_prompt(patch_text: str, change_text: str, effect: str, style: str, ratings: str = "not measured",
                 examples_seed: str = "", hints: list[str] = (), ask: str = "", recipe: str = "",
                 style_text: str = "") -> str:
    """ask: the REQUEST rule line; default = ask for the biggest effect (two_effect_rule for two-effect records).
    recipe, style_text: recipe_line() and recipe_request()'s description for recipe edits (empty: the prompt is
    exactly as before recipes existed)."""
    return PROMPT.format(patch=patch_text, change=change_text, effect=effect, style=style, ratings=ratings,
                         hints=hint_line(list(hints)), style_desc=style_text or style_desc(style, examples_seed),
                         banned=", ".join(BANNED), ask=ask or ASK_ONE, recipe=recipe)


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


CLIENT_TIMEOUT = 180  # s per network read (the openai client's default is 600, x3 with its own retries)
HARD_TIMEOUT = 600  # s per attempt, wall clock (covers the client's 3 tries of CLIENT_TIMEOUT)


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
        timeout = {} if provider == "ollama" else {"timeout": CLIENT_TIMEOUT}  # local models may be slow
        return cls(provider, model, OpenAI(base_url=base, api_key=key, **timeout), interval)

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
                r = self._create(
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

    def _create(self, **kw):
        """client.chat.completions.create with a wall-clock limit. The client's own timeout is per network read,
        and on 2026-11-28 one read stalled for 80+ minutes without it firing, which stopped the whole label queue.
        The call runs in a daemon thread; if it has not answered in HARD_TIMEOUT s, it is abandoned (with a fresh
        client, so the stuck connection is not reused) and a TimeoutError goes to the retry loop."""
        if self.provider == "ollama":
            return self.client.chat.completions.create(**kw)
        import threading
        box: dict = {}

        def run():
            try:
                box["r"] = self.client.chat.completions.create(**kw)
            except Exception as e:  # handed to the caller's retry loop
                box["e"] = e

        t = threading.Thread(target=run, daemon=True)
        t.start()
        t.join(HARD_TIMEOUT)
        if t.is_alive():
            from openai import OpenAI
            self.client = OpenAI(base_url=str(self.client.base_url), api_key=self.client.api_key, timeout=CLIENT_TIMEOUT)
            raise TimeoutError(f"no answer within {HARD_TIMEOUT} s (stalled connection)")
        if "e" in box:
            raise box["e"]
        return box["r"]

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
