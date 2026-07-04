import argparse
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from c2faith import config as CFG
from utils import load_local_env, load_perfect_chains, save_jsonl

load_local_env()

COVERAGE_OUTPUT = os.getenv("COVERAGE_OUTPUT", str(CFG.DATASETS_DIR / "faithfulness_coverage.jsonl"))
COVERAGE_SAMPLE_SIZE = int(os.getenv("COVERAGE_SAMPLE_SIZE", "100"))
COVERAGE_DELETION_RATE = float(os.getenv("COVERAGE_DELETION_RATE", "0.7"))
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


def generate_coverage_dataset(chains, deletion_rate=COVERAGE_DELETION_RATE, num_samples=COVERAGE_SAMPLE_SIZE):
    """Create low-coverage examples by removing a fraction of mid-band rating-1 steps.

    ``deletion_rate`` is the fraction of eligible (middle-region, rating-1) steps
    to remove. This was previously hard-coded to 0.7, which meant the generator
    could not reproduce the committed multi-level datasets
    (``faithfulness_coverage_{10,30,50,70}.jsonl``); it is now a parameter.
    """
    dataset = []
    sample_size = min(num_samples, len(chains))
    print(f"Generating {sample_size} Coverage samples (deletion rate {deletion_rate:.0%})...")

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

        remove_count = max(1, int(len(candidate_indices) * deletion_rate))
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


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Generate coverage (step-deletion) datasets from perfect PRM800K chains."
    )
    parser.add_argument(
        "--deletion-rate", type=float, default=None,
        help="Single deletion rate as a fraction (e.g. 0.3). "
             "Defaults to COVERAGE_DELETION_RATE / 0.7 for backward compatibility.",
    )
    parser.add_argument(
        "--levels", type=float, nargs="+", default=None,
        help="Generate one file per deletion level, each named "
             "faithfulness_coverage_{int(level*100)}.jsonl (e.g. --levels 0.1 0.3 0.5 0.7).",
    )
    parser.add_argument(
        "--sample-size", type=int, default=COVERAGE_SAMPLE_SIZE,
        help="Number of perfect chains to sample per level.",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Output path for single-rate mode (default COVERAGE_OUTPUT).",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Optional RNG seed for reproducible sampling.",
    )
    return parser


def main():
    args = build_arg_parser().parse_args()
    if args.seed is not None:
        random.seed(args.seed)

    CFG.DATASETS_DIR.mkdir(parents=True, exist_ok=True)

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

    if args.levels:
        for level in args.levels:
            data = generate_coverage_dataset(
                perfect_chains, deletion_rate=level, num_samples=args.sample_size
            )
            out_path = str(CFG.DATASETS_DIR / f"faithfulness_coverage_{int(round(level * 100))}.jsonl")
            save_jsonl(data, out_path)
    else:
        rate = args.deletion_rate if args.deletion_rate is not None else COVERAGE_DELETION_RATE
        out_path = args.output or COVERAGE_OUTPUT
        data = generate_coverage_dataset(
            perfect_chains, deletion_rate=rate, num_samples=args.sample_size
        )
        save_jsonl(data, out_path)


if __name__ == "__main__":
    main()
