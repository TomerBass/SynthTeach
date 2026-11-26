#!/bin/zsh
# Resume the data generation chain (safe to re-run: every step continues where it stopped).
# Re-run it once a day: records rendered after the LLM quota ran out wait (drop_reason llm_quota) and are
# labelled first on the next run, val before train.
#
# v2 (from 2026-11-23): edit mix v2 = mostly module transplants, 1-3 blocks (edits.MIXES, cochange.block_stats).
# The v1 runs (single knobs + PCA moves) stay as they are, for comparison. They were re-measured once with the
# calibrated thresholds (done 2026-11-25, ~10 h of re-rendering; don't repeat):
#   eval $P --out data/runs/train_v1 --remeasure-only   (same for val_v1)
cd "$(dirname "$0")/.." || exit 1
P="PYTHONPATH=src .venv/bin/python -u -m synthteach.pipeline"
L=data/runs/overnight.log
{
  echo "== generate val_v2 (all val patches) $(date)"
  eval $P --n-patches 1000 --edits-per-patch 6 --split val --mix v2 --audio sample --out data/runs/val_v2
  echo "== generate train_v2 (all train patches) $(date)"
  eval $P --n-patches 2000 --edits-per-patch 6 --split train --mix v2 --audio sample --out data/runs/train_v2
  for r in val_v2 train_v2; do echo "== recheck $r $(date)"; eval $P --out data/runs/$r --recheck-only; done
  echo "== samples page $(date)"
  PYTHONPATH=src .venv/bin/python -m synthteach.samples_page data/runs/val_v2 data/runs/train_v2
  echo "== done $(date)"
} >> $L 2>&1
