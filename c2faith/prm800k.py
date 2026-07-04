"""PRM800K loading and perfect-chain filtering.

Moved verbatim from the original top-level ``utils.py`` so there is a single,
importable home for dataset access. ``utils.py`` remains as a thin
backward-compatibility shim re-exporting these symbols.
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Optional, Union

from datasets import load_dataset, load_from_disk
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent


def load_local_env(env_path: Path = ROOT / ".env"):
    """Load key=value pairs from a .env file without requiring python-dotenv."""
    if not env_path.exists():
        return

    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"'))


def load_perfect_chains(
    split: str = "train",
    min_steps: int = 5,
    max_steps: int | None = None,
    top_k: Optional[int] = None,
    dataset_path: Path | str | None = None,
    require_solution_finish: bool = True,
) -> List[Dict]:
    """
    Load PRM800K-like data and return chains where chosen steps are rated only 0/1 and step count >= min_steps.
    If require_solution_finish is True, only keep rows with finish_reason == "solution".
    - If dataset_path is a .jsonl file, load from it.
    - Else if dataset_path is a local dataset directory, load_from_disk.
    - Else fallback to huggingface load_dataset(split).
    top_k limits the number of perfect chains returned.
    """
    ds = load_dataset_source(dataset_path, split)

    perfect_chains: List[Dict] = []

    for row in tqdm(ds, desc="Filtering Perfect Chains"):
        if require_solution_finish:
            label = row.get("label", {}) if isinstance(row, dict) else {}
            if not isinstance(label, dict) or label.get("finish_reason") != "solution":
                continue

        prompt, steps, ratings = extract_prompt_and_steps(row)
        if not prompt or not steps:
            continue

        step_len = len(steps)
        if step_len < min_steps:
            continue
        if max_steps is not None and step_len > max_steps:
            continue
        if not ratings or any(r not in (0, 1) for r in ratings):
            continue

        labeler = row.get("labeler") if isinstance(row, dict) else None
        perfect_chains.append(
            {
                "prompt": prompt,
                "steps": steps,
                "answer": steps[-1],
                "ratings": ratings,
                "labeler": labeler,
            }
        )
        if top_k is not None and len(perfect_chains) >= top_k:
            break

    print(f"Found {len(perfect_chains)} perfect reasoning chains.")
    return perfect_chains


def save_jsonl(data, filename):
    with open(filename, "w") as f:
        for entry in data:
            f.write(json.dumps(entry) + "\n")
    print(f"Saved {len(data)} records to {filename}")


def load_dataset_source(dataset_path: Union[Path, str, None], split: str):
    """Load dataset from jsonl file, local HF dataset, or huggingface hub."""
    if dataset_path:
        path_obj = Path(dataset_path)
        if path_obj.is_dir():
            candidate = path_obj / f"phase1_{split}.jsonl"
            if candidate.exists():
                path_obj = candidate
        if path_obj.is_file() and path_obj.suffix == ".jsonl":
            print(f"Loading dataset from jsonl: {path_obj}")
            with path_obj.open() as f:
                return [json.loads(line) for line in f]
        if path_obj.exists():
            print(f"Loading cached dataset from {path_obj}")
            return load_from_disk(str(path_obj))

    print(f"Loading PRM800K dataset split='{split}' (will use HF cache if present)...")
    return load_dataset("trl-lib/prm800k", split=split)


def extract_prompt_and_steps(row: Dict) -> tuple[str | None, List[str], List[int]]:
    """
    Extract prompt, chosen step texts, and ratings from a row in either HF or phase1/phase2 jsonl schema.
    Returns (prompt, steps, ratings).
    """
    prompt = None
    steps: List[str] = []
    ratings: List[int] = []

    if not isinstance(row, dict):
        return None, steps, ratings

    # Prompt handling
    if "prompt" in row:
        prompt = row.get("prompt")
    elif "question" in row and isinstance(row["question"], dict):
        prompt = row["question"].get("problem")

    # HF schema: completions + labels lists
    if "completions" in row and "labels" in row:
        steps = row.get("completions") or []
        ratings_raw = row.get("labels") or []
        ratings = []
        for r in ratings_raw:
            if r is None:
                ratings.append(0)
            elif r in (0, 1):
                ratings.append(r)
            else:
                ratings.append(r)
        return prompt, steps, ratings

    # Phase jsonl schema: label.steps with completions/human_completion/ratings
    label = row.get("label", {})
    label_steps = label.get("steps") if isinstance(label, dict) else None
    if isinstance(label_steps, list):
        for step in label_steps:
            if not isinstance(step, dict):
                continue
            chosen_idx = step.get("chosen_completion")
            human_completion = step.get("human_completion")
            completions = step.get("completions") or []

            text = None
            rating = None

            if chosen_idx is None:
                if human_completion and isinstance(human_completion, dict):
                    text = human_completion.get("text")
                    rating = human_completion.get("rating")
            else:
                if 0 <= chosen_idx < len(completions):
                    comp = completions[chosen_idx]
                    if isinstance(comp, dict):
                        text = comp.get("text")
                        rating = comp.get("rating")

            if text:
                steps.append(text)
                # Coerce missing ratings to 0, allow only 0/1, skip otherwise
                if rating is None:
                    ratings.append(0)
                elif rating in (0, 1):
                    ratings.append(rating)
                else:
                    ratings.append(rating)

    return prompt, steps, ratings
