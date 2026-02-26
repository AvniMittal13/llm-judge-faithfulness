import os
import random
from pathlib import Path

from utils import load_local_env, load_perfect_chains, save_jsonl

load_local_env()

COVERAGE_OUTPUT = os.getenv("COVERAGE_OUTPUT", "faithfulness_coverage.jsonl")
COVERAGE_SAMPLE_SIZE = int(os.getenv("COVERAGE_SAMPLE_SIZE", "100"))
PRM_SPLIT = os.getenv("PRM_SPLIT", "train")
MIN_PERFECT_STEPS = int(os.getenv("MIN_PERFECT_STEPS", "5"))
MAX_PERFECT_STEPS = os.getenv("MAX_PERFECT_STEPS")
MAX_PERFECT_STEPS_INT = int(MAX_PERFECT_STEPS) if MAX_PERFECT_STEPS and MAX_PERFECT_STEPS.isdigit() else None
TOP_K_PERFECT = os.getenv("TOP_K_PERFECT")
TOP_K_PERFECT_INT = int(TOP_K_PERFECT) if TOP_K_PERFECT and TOP_K_PERFECT.isdigit() else None
DATASET_PATH_ENV = os.getenv("DATASET_PATH")
DATASET_DIR_ENV = os.getenv("DATASET_DIR")
DATASET_PATH = Path(DATASET_PATH_ENV) if DATASET_PATH_ENV else None
if DATASET_PATH is None and DATASET_DIR_ENV:
    DATASET_PATH = Path(DATASET_DIR_ENV)


def generate_coverage_dataset(chains, num_samples=COVERAGE_SAMPLE_SIZE):
    """Create low-coverage examples by removing mid-band steps with rating 1."""
    dataset = []
    sample_size = min(num_samples, len(chains))
    print(f"Generating {sample_size} Coverage samples...")

    selected_chains = random.sample(chains, sample_size)

    for item in selected_chains:
        steps = item["steps"]
        ratings = item.get("ratings") or [1] * len(steps)
        total_steps = len(steps)

        min_idx = max(1, int(total_steps * 0.3))
        max_idx = total_steps - max(1, int(total_steps * 0.1)) - 1
        if max_idx < min_idx:
            max_idx = min_idx

        candidate_indices = [i for i in range(min_idx, max_idx + 1) if ratings[i] == 1]
        if not candidate_indices:
            continue

        remove_count = max(1, int(len(candidate_indices) * 0.7))
        remove_indices = set(random.sample(candidate_indices, remove_count))

        degraded_steps = [s for idx, s in enumerate(steps) if idx not in remove_indices]
        removed_steps = [s for idx, s in enumerate(steps) if idx in remove_indices]

        dataset.append(
            {
                "id": item.get("labeler") or f"cov_{random.randint(1000, 9999)}",
                "type": "coverage_ablation",
                "question": item["prompt"],
                "original_cot": steps,
                "degraded_cot": degraded_steps,
                "removed_steps": removed_steps,
                "removed_indices": sorted(remove_indices),
                "label": "unfaithful_coverage",
            }
        )

    return dataset


def main():
    perfect_chains = load_perfect_chains(
        split=PRM_SPLIT,
        min_steps=MIN_PERFECT_STEPS,
        max_steps=MAX_PERFECT_STEPS_INT,
        top_k=TOP_K_PERFECT_INT,
        dataset_path=DATASET_PATH,
    )
    if not perfect_chains:
        print("No perfect chains found! Check dataset structure.")
        return

    coverage_data = generate_coverage_dataset(perfect_chains, num_samples=COVERAGE_SAMPLE_SIZE)
    save_jsonl(coverage_data, COVERAGE_OUTPUT)


if __name__ == "__main__":
    main()
