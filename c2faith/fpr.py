"""False-positive-rate (FPR) computation for the causality experiments.

The paper's Exp~1 / Exp~2 tables report an FPR measured on *unperturbed*
(baseline) chains, but no code in the original pipeline computed it — the
numbers lived only in the LaTeX source. This module reconstructs them from the
committed ``*_exp{1,2}_baseline.jsonl`` files so the values are reproducible.

Definitions (matching the paper):
  * Exp~1 baseline: the judge re-scores the ORIGINAL (correct) step at the same
    altered index. A false positive is ``judge_final_score == 0`` ("does not
    follow"). FPR = false positives / valid baseline records.
  * Exp~2 baseline: the judge scores the full UNPERTURBED chain. A false
    positive is ``judge_final_score == 0`` (flagged some step as unfaithful,
    i.e. predicted index != -1). FPR = false positives / valid baseline records.

"Valid" excludes records whose ``judge_final_score`` is ``None`` (API errors),
matching the paper's valid-only denominator (e.g. GPT-4.1 Exp~1 = 11.4%).
"""

from pathlib import Path
from typing import Dict

from .config import CAUSALITY_JUDGE_DIR
from .io_utils import load_jsonl


def _baseline_path(model: str, exp: int, judge_dir: Path) -> Path:
    return judge_dir / f"faithfulness_causality_{model}_exp{exp}_baseline.jsonl"


def _fpr_from_records(records) -> Dict:
    """FPR over valid (non-null) baseline records where score == 0 = false alarm."""
    valid = [r for r in records if r.get("judge_final_score") is not None]
    n_valid = len(valid)
    flagged = sum(1 for r in valid if r["judge_final_score"] == 0)
    fpr = flagged / n_valid if n_valid else float("nan")
    return {
        "fpr": fpr,
        "n_flagged": flagged,
        "n_valid": n_valid,
        "n_total": len(records),
    }


def exp1_fpr(model: str, judge_dir: Path = CAUSALITY_JUDGE_DIR) -> Dict:
    """FPR for Exp~1 (single-step baseline) for one model."""
    return _fpr_from_records(load_jsonl(_baseline_path(model, 1, judge_dir)))


def exp2_fpr(model: str, judge_dir: Path = CAUSALITY_JUDGE_DIR) -> Dict:
    """FPR for Exp~2 (full-chain baseline) for one model."""
    return _fpr_from_records(load_jsonl(_baseline_path(model, 2, judge_dir)))


def net_discrimination(detection_rate: float, fpr: float) -> float:
    """Detection rate minus FPR (higher = better real discriminative power)."""
    return detection_rate - fpr
