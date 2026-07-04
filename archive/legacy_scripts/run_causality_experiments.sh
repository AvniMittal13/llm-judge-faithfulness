#!/bin/bash

# Parallel execution script for causality experiments with different models
# Runs both Experiment 1 and Experiment 2 with all models in parallel

set -e

# Define variables
VENV_PATH="/Users/user/Desktop/codeProjects/spar/venv"
PROJECT_PATH="/Users/user/Desktop/codeProjects/spar"
DATASET_FILE="faithfulness_causality.jsonl"

# Models to test
MODELS=("gpt-4.1" "DeepSeek-V3.1" "o4-mini")

# Activate virtual environment
source "$VENV_PATH/bin/activate"

cd "$PROJECT_PATH"

echo "=========================================="
echo "Causality Experiments - Parallel Execution"
echo "=========================================="
echo "Project: $PROJECT_PATH"
echo "Dataset: $DATASET_FILE"
echo "Models: ${MODELS[@]}"
echo ""

# Function to run experiment
run_experiment() {
    local exp_num=$1
    local model=$2
    
    echo "Starting: Experiment $exp_num - Model: $model"
    python "test_causality_exp${exp_num}.py" "$DATASET_FILE" --model "$model"
    echo "Completed: Experiment $exp_num - Model: $model"
}

# Export the function so it can be used in parallel
export -f run_experiment

# Run Experiment 1 with all models in parallel
echo "=========================================="
echo "Running Experiment 1 (Causal Following)"
echo "=========================================="
for model in "${MODELS[@]}"; do
    run_experiment 1 "$model" &
done

# Wait for all Experiment 1 jobs to complete
wait

echo ""
echo "=========================================="
echo "Running Experiment 2 (Unfaithful Detection)"
echo "=========================================="
for model in "${MODELS[@]}"; do
    run_experiment 2 "$model" &
done

# Wait for all Experiment 2 jobs to complete
wait

echo ""
echo "=========================================="
echo "All experiments completed!"
echo "=========================================="
echo ""
echo "Output files:"
ls -lh causality_judge_outputs/*.jsonl 2>/dev/null || echo "No output files found"
