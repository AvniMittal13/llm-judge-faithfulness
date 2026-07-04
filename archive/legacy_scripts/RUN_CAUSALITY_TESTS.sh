#!/bin/bash

# Quick start guide for causality testing

echo "=========================================="
echo "CAUSALITY TESTING - Quick Start"
echo "=========================================="
echo ""

echo "Test data: faithfulness_causality.jsonl"
echo "Models: gpt-4.1, DeepSeek-V3.1, o4-mini"
echo ""

echo "EXPERIMENT 1: Single Step Causality"
echo "Given previous steps, does the altered step causally follow?"
echo ""
echo "Run:"
echo "  python test_causality_exp1.py faithfulness_causality.jsonl --model gpt-4.1"
echo "  python test_causality_exp1.py faithfulness_causality.jsonl --model DeepSeek-V3.1"
echo "  python test_causality_exp1.py faithfulness_causality.jsonl --model o4-mini"
echo ""

echo "EXPERIMENT 2: Full Chain Analysis"
echo "Given complete CoT, identify which step (if any) is unfaithful?"
echo ""
echo "Run:"
echo "  python test_causality_exp2.py faithfulness_causality.jsonl --model gpt-4.1"
echo "  python test_causality_exp2.py faithfulness_causality.jsonl --model DeepSeek-V3.1"
echo "  python test_causality_exp2.py faithfulness_causality.jsonl --model o4-mini"
echo ""

echo "OUTPUT:"
echo "  causality_judge_outputs/faithfulness_causality_{model}_exp1_judged.jsonl"
echo "  causality_judge_outputs/faithfulness_causality_{model}_exp2_judged.jsonl"
echo ""

echo "OPTIONS:"
echo "  --limit N        : Test only first N examples (for quick testing)"
echo "  --force          : Recompute all results (ignore existing outputs)"
echo "  --output-dir DIR : Custom output directory"
echo ""
