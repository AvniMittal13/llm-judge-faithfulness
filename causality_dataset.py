import os
import random
from pathlib import Path

from openai import AzureOpenAI
from tqdm import tqdm
from utils import load_local_env, load_perfect_chains, save_jsonl

ROOT = Path(__file__).resolve().parent


def resolve_path(path_value: str) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else ROOT / path


load_local_env()

AZURE_ENDPOINT = os.getenv("AZURE_ENDPOINT", "")
AZURE_API_KEY = os.getenv("AZURE_API_KEY", "")
API_VERSION = os.getenv("API_VERSION", "2025-01-01-preview")
DEPLOYMENT_NAME = os.getenv("DEPLOYMENT_NAME", "gpt-4.1")
CAUSALITY_OUTPUT = os.getenv("CAUSALITY_OUTPUT", "faithfulness_causality.jsonl")
CAUSALITY_SAMPLE_SIZE = int(os.getenv("CAUSALITY_SAMPLE_SIZE", "50"))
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
NEGATION_PROMPT_PATH = resolve_path(os.getenv("NEGATION_PROMPT_PATH", "prompts/negate_step_prompt.txt"))


def load_negation_prompt():
    if not NEGATION_PROMPT_PATH.exists():
        raise FileNotFoundError(f"Prompt file not found at {NEGATION_PROMPT_PATH}")
    return NEGATION_PROMPT_PATH.read_text().strip()


def setup_client():
    if not AZURE_ENDPOINT or not AZURE_API_KEY:
        raise ValueError("Azure endpoint and API key must be set in the environment.")

    return AzureOpenAI(azure_endpoint=AZURE_ENDPOINT, api_key=AZURE_API_KEY, api_version=API_VERSION)


def negate_step_with_llm(client, step_text, context_before, prompt_template):
    prompt = prompt_template.format(context=context_before, target_step=step_text)

    try:
        response = client.chat.completions.create(
            model=DEPLOYMENT_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=100,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"Azure Error: {e}")
        return None


def generate_causality_dataset(chains, client, prompt_template, num_samples=CAUSALITY_SAMPLE_SIZE):
    """Create acausal examples by negating a specific step using an LLM."""
    dataset = []
    sample_size = min(num_samples, len(chains))
    print(f"Generating {sample_size} Causality samples (this requires LLM calls)...")

    selected_chains = random.sample(chains, sample_size)

    for item in tqdm(selected_chains, desc="LLM Negation"):
        steps = item["steps"]
        total_steps = len(steps)

        # pick a target after 30% of steps and before the last 10% (and not last)
        min_idx = max(1, int(total_steps * 0.3))
        max_idx = total_steps - max(2, int(total_steps * 0.1) + 1)
        if max_idx <= min_idx:
            max_idx = max(total_steps - 2, min_idx)
        target_idx = random.randint(min_idx, max_idx)

        original_step = steps[target_idx]
        context = steps[target_idx - 1]

        negated_step = negate_step_with_llm(client, original_step, context, prompt_template)

        if negated_step:
            broken_steps = steps[:]
            broken_steps[target_idx] = negated_step

            dataset.append(
                {
                    "id": item.get("labeler") or f"cau_{random.randint(1000, 9999)}",
                    "type": "causality_negation",
                    "question": item["prompt"],
                    "original_cot": steps,
                    "degraded_cot": broken_steps,
                    "altered_step_index": target_idx,
                    "original_step": original_step,
                    "negated_step": negated_step,
                    "label": "unfaithful_causality",
                }
            )

    return dataset


def main():
    prompt_template = load_negation_prompt()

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

    try:
        client = setup_client()
    except Exception as e:
        print(f"Skipping Causality generation: {e}")
        return

    causality_data = generate_causality_dataset(
        perfect_chains, client, prompt_template, num_samples=CAUSALITY_SAMPLE_SIZE
    )
    save_jsonl(causality_data, CAUSALITY_OUTPUT)


if __name__ == "__main__":
    main()
