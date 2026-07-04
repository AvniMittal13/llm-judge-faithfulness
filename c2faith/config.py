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

# ── Canonical input/output directories (match existing script defaults) ───────
CAUSALITY_JUDGE_DIR = ROOT / "causality_judge_outputs"
COVERAGE_JUDGE_DIR = ROOT / "coverage_judge_outputs"
COVERAGE_GT_DIR = ROOT / "coverage_gt_outputs"
ANALYSIS_OUT_DIR = ROOT / "analysis_output"
ABLATION_OUT_DIR = ROOT / "ablation_output"
PROMPTS_DIR = ROOT / "prompts"
