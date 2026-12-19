"""Small IO helpers shared across judging and analysis code.

``load_jsonl`` matches the loader used in ``analyze_results.py`` exactly: it
reads *all* records as a list and never deduplicates by ``id`` (a subtle but
important property — see BUG_FIX_REPORT for the deduplication pitfall).
"""

import json
from pathlib import Path
from typing import Dict, List, Union

PathLike = Union[str, Path]


def load_jsonl(path: PathLike) -> List[Dict]:
    """Load ALL records from a JSONL file as a list. Never deduplicates by ID."""
    records: List[Dict] = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def row_key(row: Dict) -> str:
    """Stable key for one example, used to resume runs and join results.

    Each dataset file holds one example per PRM800K problem, so the question
    text identifies a row. (Older files carried an ``id`` field, but it was
    the PRM800K labeler id, shared by many rows, so it is not used.)
    """
    return row["question"]


def load_prompt(path: PathLike) -> str:
    """Read a prompt template, raising a clear error if it is missing."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Prompt not found at {path}")
    return path.read_text()
