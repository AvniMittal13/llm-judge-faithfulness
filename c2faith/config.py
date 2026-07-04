"""Central configuration: models, labels, colors, levels, and canonical paths.

These constants were previously duplicated verbatim inside ``analyze_results.py``
and ``regen_exp2_metrics_plot.py``. They are gathered here so there is a single
source of truth. Values match the originals exactly so behavior is unchanged.

Note: the ablation scripts intentionally use a *different* model ordering
(``o4-mini`` first) for their cross-model figures; that ordering is kept local
to those scripts and is not overridden here.
"""

from pathlib import Path

# Repository root (this file lives at <repo>/c2faith/config.py).
ROOT = Path(__file__).resolve().parent.parent

# ── Models ────────────────────────────────────────────────────────────────────
MODELS = ["gpt-4.1", "DeepSeek-V3.1", "o4-mini"]
MODEL_LABELS = {
    "gpt-4.1": "GPT-4.1",
    "DeepSeek-V3.1": "DeepSeek-V3.1",
    "o4-mini": "o4-mini",
}

COVERAGE_LEVELS = [10, 30, 50, 70]

# ── Plot styling ──────────────────────────────────────────────────────────────
MODEL_COLORS = {
    "gpt-4.1":       "#1f77b4",
    "DeepSeek-V3.1": "#ff7f0e",
    "o4-mini":       "#2ca02c",
    "GT":            "#d62728",
}
MODEL_MARKERS = {"gpt-4.1": "o", "DeepSeek-V3.1": "s", "o4-mini": "^", "GT": "D"}

BOOTSTRAP_N = 1000
RNG_SEED = 42
FIGDPI = 300

# ── Canonical input/output directories ───────────────────────────────────────
# Source data and generated datasets.
PRM_DATA_DIR = ROOT / "data"          # PRM800K source (phase1_*.jsonl, cached HF)
DATASETS_DIR = ROOT / "datasets"      # generated faithfulness_*.jsonl
PROMPTS_DIR = ROOT / "prompts"

# All judge/analysis outputs live under a single outputs/ tree.
OUTPUTS_DIR = ROOT / "outputs"
CAUSALITY_JUDGE_DIR = OUTPUTS_DIR / "causality_judge"
COVERAGE_JUDGE_DIR = OUTPUTS_DIR / "coverage_judge"
COVERAGE_GT_DIR = OUTPUTS_DIR / "coverage_gt"
ANALYSIS_OUT_DIR = OUTPUTS_DIR / "analysis"
ABLATION_OUT_DIR = OUTPUTS_DIR / "ablation"

# Canonical paper source.
PAPER_DIR = ROOT / "paper"
