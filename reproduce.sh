#!/usr/bin/env bash
# Regenerate the study's result tables from the released per-item outputs.
# Level 1 needs no dataset, GPU or API: it re-derives the recognition, hand-off, learned-router, decomposition and
# score-fusion results from outputs/ and overwrites outputs/results/ (compare with git diff).
# Level 2 (--with-datasets) also needs the public benchmarks: POPE, ReasonSeg, CV-Bench and GroundingME are fetched
# from the Hugging Face Hub; the D3 annotations must be downloaded to $VFMVLM_D3_ROOT (default ./dataset/d3).
set -euo pipefail
cd "$(dirname "$0")/scripts"
run() { echo ">>> python $*"; python "$@"; }
run freeze_classification.py
run freeze_handoff.py
run learned_deferral.py
for s in 1 2 3 4; do run learned_deferral.py --seed "$s"; done
run decomp_stats.py
run seg_terms.py
run score_fusion.py
run make_supplement_tables.py
if [[ "${1:-}" == "--with-datasets" ]]; then
  run freeze_cells.py
  run planner.py --prior-only
  run price_sensitivity.py
  run make_figures.py
fi
echo "done: compare outputs/results/ with the released version (git diff --stat outputs/results)"
