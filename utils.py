"""Backward-compatibility shim.

The implementations moved to :mod:`c2faith.prm800k`. This module re-exports them
so existing imports (``from utils import load_local_env, load_perfect_chains,
save_jsonl``) continue to work unchanged.
"""

from c2faith.prm800k import (  # noqa: F401
    ROOT,
    extract_prompt_and_steps,
    load_dataset_source,
    load_local_env,
    load_perfect_chains,
    save_jsonl,
)

__all__ = [
    "ROOT",
    "extract_prompt_and_steps",
    "load_dataset_source",
    "load_local_env",
    "load_perfect_chains",
    "save_jsonl",
]
