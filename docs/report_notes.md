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

## What the model learns: words and knob combinations, through our feature vocabulary (raised by Tomer, 2026-11-26)

How a training example's words come about:
1. **The edit** (which knobs move together) comes from real presets: a block copied from a similar designer preset
   (transplant), or pair / random / LFO edits. So knob *combinations* are designers' choices, not ours.
2. **The audio** is measured with our 32 features (`features.py`) plus 11 published ratings (Audio Commons timbral
   models, MOSQITO). Each feature change is put into a fixed English phrase of ours, biggest first, e.g. odd/even
   ratio up → "odd harmonics stronger vs even (more square-like)".
3. **The writer LLM** turns those phrases (plus the edit and the patch) into a request in one of 5 styles.
4. **The check** keeps a request only if it splits into our 70 measurable change ids (`decompose.CHANGES`) and the
   audio confirms them.

So the model learns, statistically, "this kind of request on this kind of patch goes with this knob combination".
The words are the LLM's language, but limited to what our features and phrases describe (step 3) and selected by
what they can verify (step 4). Consequence: the model can only tell apart sounds that our features tell apart; two
edits that differ in an unmeasured way ("woody" vs "glassy") end up with the same words.

**Evidence: vocabulary check** (`scripts/vocab_check.py`, 1,508 written requests, 756 kept, all runs, 2026-11-26).
Word list: timbre adjectives from Zacharakis et al. 2012, Reymore & Huron 2020 scales, Pratt & Doak 1976, Howard (as
cited by Zacharakis), Hayes et al. 2022 (synth sounds), Audio Commons; plus common producer slang (not from a study).
- Frequent in kept requests: bright 183, dark 71, sharp 31, soft 29, airy 29, smooth 27, harsh 22, deep 22, gritty 21.
- Rare (1–3 kept): thick, rumbling, crisp, glassy, rich, watery, lush, rough, hollow, metallic, boomy, bell-like.
- Never kept: brilliant, cold, shrill, pure, compact, nasal, reedy, pinched, brassy, woody, sweet, fat, tinny, round,
  distant. Most literature words that describe *harmonic content* (hollow, nasal, metallic, reedy, brassy) are missing.
- The check narrows the vocabulary further: share of written requests kept, by word: dark 68%, bright 58%, but warm
  27%, thin 27%, hollow 17%, thick 14%, rough 14%. Words with a clean feature mapping survive; the rest are dropped.
- Even measured qualities get few words when the phrase is technical: we measure odd/even harmonics, but the phrase
  says "square-like", so "hollow" appears once.
- Counting caveats: matching by word stem, so "plucky" includes the noun "pluck", "noisy" includes "noise", "airy"
  includes "air"/"breath".

**Can the missing words be measured in a trustworthy way?** (trustworthy = a physical definition, tested on synthetic
signals like the tier-1 features, ideally checked against human ratings)
- *Already measurable with existing features; the gap is wording:* hollow (odd/even ratio), thin / thick / fat
  (fundamental share, bass bands, harmonic smear + beating), rich / pure (harmonic count, slope), tinny (low bass +
  upper-mid share), boomy / rumbling (sub, bass, AC boominess), brilliant / shrill (presence, sharpness), lush
  (smear, beating, width), squelchy (resonance + filter sweep).
- *Needs a new feature, feasible because we know the played notes:* metallic / bell-like / glassy = energy off the
  harmonic grid (inharmonicity, `sound_descriptors.md` H7, tier 2). With a known fundamental the grid is exact, so
  this can be tested on synthetic signals (FM with non-integer ratios).
  *Tried 2026-11-26 (branch `inharmonicity-experiment`, scripts/experiments/):* passes synthetic tests (harmonic
  sounds, fifths, sub-octaves, square, integer-ratio FM and noise at the floor; FM 1.414, ring mod, bell partials
  clearly up). Fails on real Surge edits: 5 of 16 filter / envelope edits moved it >= 6 dB, because vibrato wider
  than the detune tolerance splits harmonics, and a self-oscillating filter rings as an off-series sine. It measures
  "partials off the series" correctly, but in real patches those come from wobble and ringing as often as from
  metal, so it can't stand for "metallic". Not used. A report point in itself: a physically clean measure is not
  automatically a perceptual one.
- *Measurable in part, needs human calibration:* nasal / reedy / pinched (a resonant peak or formant around 1–3 kHz,
  S6/S9), cold (AC warmth is a published model but a weak one), distant (more reverb, less presence, quieter).
- *No trustworthy acoustic measure:* woody (a material, body resonances), sweet, fresh, watery, dreamy, aggressive,
  analog, compact. These stay as the LLM's decomposition into measurable parts and must not be claimed as measured.

**What to report**
- The vocabulary table (literature words: written / kept / kept %) and the claim that the learned language is the
  writer LLM's, limited to and selected by our feature set.
- Human test: share of the words people use that never appear in training, and whether the model's edits for those
  requests still move the sound the right way.
- If we add wording or features (e.g. "hollow" in the odd/even phrase, inharmonicity for "metallic"), say that this
  injects our own word → feature mapping too; it widens the vocabulary but is still our choice.

Sources: Zacharakis, Pastiadis, Reiss et al., ICMPC 2012
(https://joshreiss.github.io/documents/2012/ZacharakisPastiadisReissetal-musicaltimbre-ICMPC2012.pdf);
Reymore 2023 / Reymore & Huron 2020 (https://www.mcgill.ca/mpcl/files/mpcl/reymore_2023_muspercept.pdf);
Hayes et al. 2022 (https://comma.eecs.qmul.ac.uk/assets/pdf/hayes_disembodied_2022.pdf);
SocialFX, Zheng, Seetharaman & Pardo (https://pseeth.github.io/public/papers/zheng_seetharaman_pardo_acmmm.pdf).
Check the exact adjective lists against the papers before citing.

## Timbre word hints in the writer prompt: an A/B (added 2026-11-26)

From the labels written on 2026-11-27 on, half of the records (`hint_arm`, chosen per record) get one extra prompt
line: optional timbre words for their 2 largest measured effects that have words, e.g. "hollow or clarinet-like
(odd harmonics stronger vs even)", 1–2 words each, rotated (`llm.HINT_WORDS`, `hints` in the record). No words for
brightness / tilt (bright / dark already dominate) or noisiness ("breathy" would mislabel drive / detune edits).
The other half gets the old prompt, byte-identical (checked on 6,880 waiting records). The checker is not told.
Why this way: AttrPrompt (Yu et al., NeurIPS 2023) found attribute-conditioned prompts give more diverse, less
biased synthetic data; a diversity-incentive study found hints gave the best downstream models; the risk is
lexical overfitting (offered words overused), hence feature-conditioned, rotated, half the prompts.
**What to report:** per arm: distinct words and coverage of the literature list (scripts/vocab_check.py), kept
rate, kept rate per hinted word (does the independent checker read "hollow" as odd/even?), how often a hinted word
is used, and model results on val split by the arm of the training data.

**Results of design 1 and the switch to design 2 (2026-11-27).** Design 1 (words per measured effect, above), 532
requests: kept 54% with words vs 53% without; literature words seen 46/60 in both arms; a hinted word used in 27% of
hinted prompts. So no gain in vocabulary and no cost in kept rate. (At 248 requests the gap looked like 50% vs 62%,
p≈0.06, and it disappeared with more data: a reminder not to read early A/B numbers.) Tomer's objection to design 1:
the feature -> word table is one more hand-made decision ("hollow = odd harmonics" is our assumption), so the data
would teach our mapping. **Design 2 (labels from 2026-11-28 on, `hint_design = "lexicon"`):** the hinted arm gets
all 76 words of scripts/vocab_check.py (60 from listening studies and studio use, plus 16 common studio words
added the same day for mid-range, envelope, space and movement: scooped, honky, boxy, muffled, snappy, dry, washy,
pulsing, swelling, tight, focused, edgy, shimmering, evolving, creamy, warbly) as bare words, shuffled per prompt, "optional: use one only if it
describes the change you ask for". The writer LLM decides which word fits; the only choice left to us is the word
list, taken from published timbre studies. Report: per arm kept rate and literature-word coverage, which words the
list adds (used with vs without the list), kept rate of those words, and order bias (position of used words in the
shuffled list). scripts/hints_ab.py prints both designs.

**Results of design 2 (labels of 2026-11-28, 508 requests).** Kept 47% with the list vs 52% without (z = −1.2, not significant); literature words seen 57/76 vs 58/76; lexicon words per request 1.44 vs 1.62; a request has at least one lexicon word in 79% of both arms; the 16 new studio words appear in 59 vs 58 requests. The list changes which words appear a little (e.g. tight 15 vs 8, glassy 6 vs 3) but not how many or how often they are kept, and there is no order bias (mean position of used words 0.46, 0.5 = none). Both designs together (1,039 requests): kept 50% vs 53%. **Conclusion for the report:** the writer LLM already speaks the timbre vocabulary of the listening studies without being given it; word hints, per-effect or the whole lexicon, add neither variety nor kept examples. A negative result, kept as one.

**Why requests are dropped (all 1,991 checked requests to 2026-11-27).** Measured per request, at its weakest main
part: 46% ask for something that did not audibly change (or changed the other way) — essentially all the drops
(kept 1%); 5% ask for a slight change (1–2× the audibility threshold), 18% noticeable (2–5×), 31% large (≥5×), all
kept. So the writer does not drop examples by describing mild effects; drops come from words the checker reads as a
change the audio does not have (e.g. "cut through the mix" read as presence + loudness when only brightness moved).
The writer is told to ask for the biggest effect; 55% of requests aim at it, in both arms.

## Learning test 2 and 2b: LoRA vs the keyword baseline at ~1,000 examples (2026-11-28)

**Setup.** Qwen2.5-1.5B-Instruct + LoRA (r16, 3 epochs, units output format), free Colab T4. Train 948 (206 from
test 1 + 742 new, 74% multi-knob), nested subsets 120 / 206 / 948; val 323 (74% multi-knob; val_v1 28, val_v2 125,
val_v3 135, val_types 35). Metric "request pass" = the rendered edit does what the request asks (any knob counts).
Files: data/learn_test/2026-11-28/ (test 2), 2026-11-28b/ (test 2b), test 1 in 2026-11-24/. With 323 val, an
interval is about ±5 points.

| request pass (%) | n=120 | n=206 | n=948 |
|---|---|---|---|
| keyword | 31 | 33 | 41 (35.6–46.1) |
| LoRA, stored knob order (test 2) | 30 | 35 | 40 (35.0–45.8) |
| LoRA, main change first (test 2b) | 33 | 36 | 39 (33.7–44.6) |
| gold ceiling | | | 93 |

- **LoRA ties the keyword baseline.** At n=948 the paired difference is −6.5 to +5.3 (test 2), −7.7 to +4.3 (2b). LoRA picks the gold knob (+6, 2.2 to 9.9) and family (3.4 to 12.1) more often, which is significant, but that doesn't give more passes.
- **More data helps both about equally.** From 206 to 948: LoRA +5 (−0.6 to +10.8, n.s.), keyword +8 (3.1 to 13.0). Val loss 1.117 → 1.077 → 0.741.
- **Multi-knob outputs appear but don't help.** Outputs with >1 knob: about 0% at n ≤ 206 and 18% at n=948 (some copy 8–15-knob blocks). On multi-knob val edits they pass 38% vs 40% for 1-knob outputs.
- **Target order is not the cause (test 2b).** In test 2 only 36% of multi-knob targets listed the main change first, and LoRA put amp attack first in 73/323 answers (11 asked for it). Listing the main change first (same split, inputs and knob lines) removed that habit. Request pass didn't change: paired −6.2 to +3.7 at n=948. Outputs with >1 knob fell to 7%.
- **Both models play safe on families.** About 90% of both models' answers are filter or envelope knobs. In train, 38% of main changes are oscillator, modulation, FX or drive (val 41%), so this isn't a data shortage. By gold family at n=948: LoRA ahead on filter (47 vs 42) and modulation (48 vs 35), behind on envelope (43 vs 52) and oscillator (23 vs 32). All n.s.
- **They solve different examples.** Both pass 84, both fail 146, only LoRA 46, only keyword 47; picking the better of the two each time would give 55%.

**What decides the 93 disagreements (read by hand, approximate).**

| cause | ~n | winner |
|---|---|---|
| word → knob/family (understanding the request; e.g. "pulse" → LFO on amp level, "mono" → fewer unison voices) | 36 | mostly LoRA |
| direction or amount on the same knob (e.g. "more sub" → LoRA closes a lowpass to 44 Hz) | 24 | about even |
| patch state (decay moved with sustain at 100%, the filter not in the signal path moved, filter Off → LoRA turns on a lowpass) | 17 | LoRA 11, keyword 6 |
| LoRA picks a knob that does nothing audible (amp decay *curve* 6×, attack 0 → 10 ms 5×) | 15 | keyword |

The winner used the gold edit's main knob in only 28/93 cases: requests usually have several valid answers, and
the gold knob of a transplant edit is often not the one the words point to.

**Conclusion for the report.** At ~1,000 synthetic examples a 1.5B LoRA model learns the format (100% valid) and
some request understanding beyond word counting, but it does not beat a keyword table on request pass. Its gains
in word → knob mapping and state reading are cancelled by dead-knob choices and direction errors. State-dependent
cases, the ones our research question is about, are only ~5% of val (17/323), too few to measure an advantage.
Target knob order is not the explanation (test 2b, a negative result).

## Spoken A/B pilot, 1 listener (Tomer), 10 pairs (2026-11-29)

Test-split patches (data/runs/test_pilot, never labelled or trained on), random A/B order (5 reversed),
loudness-matched; question "What would you change in the first sound (A) to get the second (B)?"; answered by
voice (src/synthteach/pilot_test.py, page + local server; Whisper small.en transcripts in
data/listening/pilot_v1/answers/transcripts.json; key in data/listening/pilot_v1_key.json). The 76-word lexicon was
on screen for 10 of the 12 takes (logged per take), so the vocabulary is primed.

- Direction right whenever the change was heard: 7/10 clear matches (shorter/plucky, darker, less present, more
  aggressive and present, sharper/nasal, fuller/less clear, more movement), 1 partial (phaser heard as "echo,
  more distant", not as wider), 1 not heard (LFO tremolo on a pad, measured as a much slower attack).
- Three of our feature labels don't match what was heard: an S&H LFO on the filter is measured as "distinct
  echoes" (heard: fluctuating movement); vibrato (LFO → pitch) is measured as "more noise between the harmonics"
  (heard: detuning, stretching); pre-filter drive is measured as "less noise between the harmonics" (heard: the
  driven sound is grittier). The synthetic requests for such edits would ask for the wrong thing; a concrete case of
  "words are not audio features" (above).
- Answers are long, comparative descriptions ("B is much more X than A", plus use cases like "would use it as a
  pad"), unlike the one-sentence synthetic requests. Rewriting into a request is easy when A and B are named, but the
  request split step must keep the core change and drop the commentary.
- Whisper slips on synth words ("heat" for hit, "whiter" for wider, "plaque" for pluck); check transcripts by hand.
- **Fix applied (2026-11-29, quick version).** knobs.guard_artifacts, used wherever an edit is measured (generation,
  label time, --recheck-only, evaluate.Scorer): echo counts only if the edit touches a delay/reverb, send level or
  amp envelope knob (on top of the old "no echo without delay/reverb" rule); a noisiness rise from added pitch
  modulation (vibrato) and a noisiness fall from more drive are zeroed. On the pilot pairs it removes exactly the
  three wrong readings, and a real delay edit keeps its echo. Re-check of all runs: kept 1,427 -> 1,397 (30 dropped:
  ~14 vibrato, ~6 drive, ~12 echo; 4 of them val), 562 records (mostly unlabelled) now carry corrected effects.
  Limits: these are rules about known detector errors, not new detectors; the vibrato itself is still not measured
  (the pilot vibrato edit is now described only as "slightly brighter"), and drive has no "grit" measure. The proper
  fix is better detectors in features.py before the final dataset (full re-measure).
