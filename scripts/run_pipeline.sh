#!/usr/bin/env bash
# Portable end-to-end runner for the C2-Faith pipeline.
#
# Replaces the old run_*.sh scripts, which hard-coded an absolute venv path for a
# different user. This one resolves the repo root from its own location and
# auto-selects the repo virtualenv if present. Each underlying script resumes
# from existing outputs, so re-running is safe and incremental.
#
# Usage:
#   scripts/run_pipeline.sh [all|causality|coverage-gt|coverage|analyze]
#
# Requires a populated .env (see .env.example) for the judging/generation stages.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

if [[ -x "$REPO/.venv/bin/python" ]]; then
  PY="$REPO/.venv/bin/python"
else
  PY="$(command -v python3)"
fi
echo "Repo:        $REPO"
echo "Interpreter: $PY"

SCRIPTS="$REPO/scripts"
DATASETS="$REPO/datasets"
MODELS=("gpt-4.1" "DeepSeek-V3.1" "o4-mini")
LEVELS=(10 30 50 70)
CAUSALITY_DATA="$DATASETS/faithfulness_causality.jsonl"

run_causality() {
  echo "== Causality judging (Exp1/Exp2, judged + baseline) =="
  for model in "${MODELS[@]}"; do
    "$PY" "$SCRIPTS/test_causality_exp1.py" "$CAUSALITY_DATA" --model "$model"
    "$PY" "$SCRIPTS/test_causality_exp1.py" "$CAUSALITY_DATA" --model "$model" --baseline
    "$PY" "$SCRIPTS/test_causality_exp2.py" "$CAUSALITY_DATA" --model "$model"
    "$PY" "$SCRIPTS/test_causality_exp2.py" "$CAUSALITY_DATA" --model "$model" --baseline
  done
}

run_coverage_gt() {
  echo "== Coverage ground-truth generation (GPT-4.1) =="
  for lvl in "${LEVELS[@]}"; do
    "$PY" "$SCRIPTS/generate_coverage_gt.py" "$DATASETS/faithfulness_coverage_${lvl}.jsonl" --model gpt-4.1
  done
}

run_coverage_judge() {
  echo "== Coverage judging (all models x all levels) =="
  for lvl in "${LEVELS[@]}"; do
    for model in "${MODELS[@]}"; do
      "$PY" "$SCRIPTS/test_coverage.py" "$DATASETS/faithfulness_coverage_${lvl}.jsonl" --model "$model"
    done
  done
}

analyze() {
  echo "== Analysis (metrics, tables, figures) =="
  "$PY" "$SCRIPTS/analyze_results.py"
}

case "${1:-all}" in
  causality)    run_causality ;;
  coverage-gt)  run_coverage_gt ;;
  coverage)     run_coverage_judge ;;
  analyze)      analyze ;;
  all)          run_causality; run_coverage_gt; run_coverage_judge; analyze ;;
  *) echo "usage: $0 [all|causality|coverage-gt|coverage|analyze]"; exit 2 ;;
esac
echo "Done: ${1:-all}"
