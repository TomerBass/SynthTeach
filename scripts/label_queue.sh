#!/bin/zsh
# Label the edits that wait for the LLM (drop_reason llm_quota), one run at a time, in priority order:
# val_v3, then train before val_v2 (2026-11-25, Tomer: val has ~280 already; the next learning test needs
# multi-knob train examples: train_v3 is the v3 mix that matches val_v3), then val_v2, then the big train_v2.
# 2026-11-26 (Tomer): the type-switch runs (oscillator / filter type, mix "types") go right after val_v3, so they
# get labels before learning test 2 (2026-11-28); they are small (~80 + ~240 edits waiting).
# Safe to re-run every day: each step continues where it stopped (saves every 10 records; LLM answers are cached).
# A run whose generator is still rendering is skipped (two writers on one examples.jsonl would clash).
# Stops at the first "quota used up": the next run would only find the same empty quota.
# Progress:  PYTHONPATH=src .venv/bin/python -m synthteach.label_status
cd "$(dirname "$0")/.." || exit 1
export PYTHONWARNINGS=ignore PYTHONPATH=src
PY=".venv/bin/python -u -m synthteach.pipeline"
# 2026-11-30 (Tomer): two-effect runs first (requests that need two different controls; synthteach.two_effect copies
# existing edits into them, so they only label: --label-only).
QUEUE=(  # name | the run's original arguments (resuming needs the same patch selection)
  "val_two|--label-only --seed 5"
  # 2026-12-03 (Tomer): tutorial recipe steps (synthteach.recipes) first, so they reach learning test 4
  "train_recipe|--n-patches 400 --edits-per-patch 3 --mix recipe --seed 4 --split train --audio sample"
  "train_two|--label-only --seed 5"
  "val_v3|--n-patches 159 --edits-per-patch 3 --mix v3 --seed 2 --split val --audio sample"
  "val_types|--n-patches 50 --edits-per-patch 2 --mix types --seed 3 --split val --audio sample"
  "train_types|--n-patches 150 --edits-per-patch 2 --mix types --seed 3 --split train --audio sample"
  "train_v3|--n-patches 600 --edits-per-patch 4 --mix v3 --seed 2 --split train --audio sample"
  "train_drive|--n-patches 400 --edits-per-patch 3 --mix drive --seed 1 --split train --audio sample"
  "val_v2|--n-patches 1000 --edits-per-patch 6 --mix v2 --split val --audio sample"
  "train_v2|--n-patches 2000 --edits-per-patch 6 --mix v2 --split train --audio sample"
)
# 2026-12-07 (Tomer: "Yes, after Dec 8", then "new runs first"): from Dec 9 the edits for requests the panel tests
# found uncovered (edits.py cover / unroute / volume, layers.py layer / voice) are labelled right after the few-shot
# baseline, before the remaining reasoning lines (their test 5 is done by then); then a retrain.
NEW=()
if [[ $(date +%F) > 2026-12-08 ]]; then
  NEW=(
    "train_layer|--n-patches 250 --edits-per-patch 2 --mix layer --seed 6 --split train --audio sample"
    "val_layer|--n-patches 60 --edits-per-patch 2 --mix layer --seed 6 --split val --audio sample"
    "train_cover|--n-patches 250 --edits-per-patch 4 --mix cover --seed 6 --split train --audio sample"
    "val_cover|--n-patches 60 --edits-per-patch 4 --mix cover --seed 6 --split val --audio sample"
    # 2026-12-07 (Tomer: "Yes, macros next"): the patch designer's macros (edits.macro_edit)
    "train_macro|--n-patches 900 --edits-per-patch 2 --mix macro --seed 7 --split train --audio sample"
    "val_macro|--n-patches 200 --edits-per-patch 2 --mix macro --seed 7 --split val --audio sample"
  )
fi

label_runs() {  # label each "name|args" run in order; returns 1 once the LLM quota is used up
  local item name args out log start code new
  for item in "$@"; do
    name=${item%%|*}; args=${item#*|}; out=data/runs/$name; log=data/runs/label_$name.log
    if pgrep -f -- "synthteach.pipeline .*--out $out\$" >/dev/null; then
      echo "$(date '+%F %T') $name: still rendering -> skipped"; continue
    fi
    echo "$(date '+%F %T') $name: labelling"
    start=$(cat $log 2>/dev/null | wc -l)  # look only at this pass's lines (the log grows across days)
    eval $PY --refresh-text-only --out $out >> $log 2>&1  # same patch-text format in every run
    eval $PY $args --out $out >> $log 2>&1
    code=$?
    new=$(tail -n +$((start + 1)) $log)
    echo "$(date '+%F %T') $name: exit $code | $(echo $new | grep -E 'labelled [0-9]+/' | tail -1 | sed 's/^ *//')"
    if echo $new | grep -q "quota used up -> the rest waits"; then
      echo "$(date '+%F %T') LLM quota used up -> stopping; re-run this script tomorrow"; return 1
    fi
  done
  return 0
}

# 2026-12-06 (Tomer): from Dec 9 (after learning test 5) the big-LLM baseline runs first: zero- and few-shot on a fixed
# 100 val requests (synthteach.fewshot; one fixed model, Groq gpt-oss-120b, so the other providers stay for the lines);
# a no-op once all 100 are answered. ~3 days of that model's quota.
if [[ $(date +%F) > 2026-12-08 ]]; then
  echo "$(date '+%F %T') few-shot baseline: running"
  .venv/bin/python -u -m synthteach.fewshot run --mode both --limit 100 >> data/runs/fewshot.log 2>&1
  echo "$(date '+%F %T') few-shot baseline: exit $? | $(grep -E '^(zero|few): ' data/runs/fewshot.log | tail -2 | tr '\n' ' ')"
fi
label_runs "${NEW[@]}" || exit 0
# 2026-12-05 (Tomer: "prioritize it"): the sound-reasoning lines (synthteach.reasoning) get the day's quota first;
# 2026-12-05 (Tomer: "run all"): every train example (resumes; a no-op once done). Exit 3 = quota used up.
echo "$(date '+%F %T') reasoning lines: labelling"
.venv/bin/python -u -m synthteach.reasoning all >> data/runs/reasoning.log 2>&1
code=$?
echo "$(date '+%F %T') reasoning lines: exit $code | $(grep -E 'reasoning lines \(' data/runs/reasoning.log | tail -1 | sed 's/^ *//')"
if [ $code -eq 3 ]; then
  echo "$(date '+%F %T') LLM quota used up -> stopping; re-run this script tomorrow"; exit 0
fi
label_runs "${QUEUE[@]}"
