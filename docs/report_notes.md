# Notes for the final report

Points to write up at the end. Add to this file as they come up.

## Limitation: words are not audio features (raised by Tomer, 2026-11-24)

Image and feeling words ("cloudy", "foggy", "not heavenly enough", "more light in the sound") have no single
acoustic meaning. Our pipeline turns them into measurable feature changes three times, and each step carries
a perspective, not a ground truth:

1. **Feature set** (`features.py`, `docs/sound_descriptors.md`): we chose which audio facts exist (brightness, air,
   noise between harmonics, …). A quality without a matching feature, such as "hollow" or "foggy" as a texture,
   cannot be confirmed. At best the checker marks it "uncovered".
2. **Writer LLM**: picks an image for a measured change, so its sense of the word becomes the label.
3. **Checker LLM** (`decompose.py`): translates the image back into features. Only examples where writer and
   checker agree are kept. Agreement is consistency between LLM readings (and our design choices, Tomer's and
   Claude's), not proof that people hear it that way.

The only outside reference is the spoken test with real people (CLAUDE.md §10).

**Evidence from the first imagery test** (30 requests, 2026-11-24): "fog" got three readings.
- Writer: "humming through a thick fog" for a detune change (smeared harmonics). The checker read it as darker
  and less sharp, so it was dropped as partly matching.
- Writer: "too foggy … strip away that blanket … crisp, cold glass" for a brighter change, a sensible reading.
  The checker read the direction backwards (darker, as the main change), so it was dropped. That was a checker error.
- Writer: "Make it sound like it's in fog" for a brighter change. The checker read it as darker, less air and more
  diffuse, so it was dropped. Here the writer's image didn't fit.
- Tomer's own guess: fog could be "hollow plus a little brightness". Plausible, and not measurable with our features.

**What to report**
- Results split by request style (imagery vs plain words): the main place where this gap shows.
- Rate of "uncovered" meaning in imagery requests (how often the checker says the features don't capture it).
- Human test: how often people use image words, and whether the model's edit for them matches the known edit.
- Optional: ask the spoken-test listeners what 2–3 words mean ("cloudy", "hollow", "warm"), to show how much people
  agree with each other.
- Phrase it as: we turn subjective musical concepts into mathematical ones, and that mapping is a modelling choice.

**Survivorship bias of the check** (val_v2, first 111 labels with the 5 styles, 2026-11-24): kept direct 15/18,
indirect 18/31, complaint 10/25, comparison 5/18, imagery 3/19. A request passes only if every "main" reading the
checker gives it is confirmed by the audio. A vague image ("sadder" → only "likely" darker / vibrato) can never pass
fully, and a rich one ("velvety" → darker yes, warmer no) passes only partly. So the strict dataset keeps images
that map cleanly onto our features ("glassier", "let more light in the sound") and loses the rest. Partly-matching
records are kept in examples.jsonl with their verdict → an ablation at training time: strict vs strict + partly imagery.
