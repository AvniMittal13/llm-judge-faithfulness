"""c2faith: shared library for the C2-Faith LLM-judge faithfulness benchmark.

This package centralizes configuration, IO helpers, LLM-client construction,
PRM800K loading, false-positive-rate computation, and (optionally) analysis
helpers that were previously duplicated across the top-level scripts.

The package lives at the repository root (flat layout) so that the existing
entry-point scripts keep working with zero installation when run from the repo
root, e.g. ``python test_causality_exp1.py ...``.
"""

__all__ = ["config", "io_utils", "llm_client", "prm800k", "fpr"]
