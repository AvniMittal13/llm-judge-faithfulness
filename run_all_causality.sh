#!/bin/bash

# Parallel execution script for causality experiments with different models
# Simple version: Runs both Experiment 1 and Experiment 2 with all models in parallel

set -e

VENV_PATH="/Users/user/Desktop/codeProjects/spar/venv"
PROJECT_PATH="/Users/user/Desktop/codeProjects/spar"
DATASET_FILE="faithfulness_causality.jsonl"

MODELS=("gpt-4.1" "DeepSeek-V3.1" "o4-mini")

source "$VENV_PATH/bin/activate"
cd "$PROJECT_PATH"

echo "=========================================="
echo "Causality Experiments - Parallel Execution"
echo "=========================================="
echo ""

# Experiment 1: Run all models in parallel
echo "Running Experiment 1 with all models..."
for model in "${MODELS[@]}"; do
    echo "  Starting: $model"
    python test_causality_exp1.py "$DATASET_FILE" --model "$model" &
done

# Wait for all Experiment 1 jobs
wait
echo "Experiment 1 completed!"
echo ""

# Experiment 2: Run all models in parallel
echo "Running Experiment 2 with all models..."
for model in "${MODELS[@]}"; do
    echo "  Starting: $model"
    python test_causality_exp2.py "$DATASET_FILE" --model "$model" &
done

# Wait for all Experiment 2 jobs
wait
echo "Experiment 2 completed!"
echo ""

echo "=========================================="
echo "All experiments completed!"
echo "=========================================="
echo ""
echo "Output files:"
ls -lh causality_judge_outputs/*.jsonl 2>/dev/null | tail -10
