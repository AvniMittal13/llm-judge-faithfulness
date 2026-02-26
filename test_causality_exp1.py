"""
Experiment 1: Given previous CoT, does step x causally follow?
Tests if a single step logically follows from all previous steps.
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List

from openai import AzureOpenAI, OpenAI
from pydantic import BaseModel
from tqdm import tqdm

from utils import load_local_env


def load_jsonl(path: Path) -> List[Dict]:
    with path.open() as f:
        return [json.loads(line) for line in f]


def save_jsonl(path: Path, rows: Iterable[Dict]):
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def setup_client(model: str):
    azure_endpoint = os.getenv("AZURE_ENDPOINT", "")
    azure_api_key = os.getenv("AZURE_API_KEY", "")
    api_version = os.getenv("API_VERSION", "2025-01-01-preview")
    if not azure_endpoint or not azure_api_key:
        raise ValueError("Azure endpoint and API key must be set in the environment.")
    
    if "deepseek" in model.lower():
        return OpenAI(
            base_url=azure_endpoint+"openai/v1/",
            api_key=azure_api_key,
        )
    return AzureOpenAI(azure_endpoint=azure_endpoint, api_key=azure_api_key, api_version=api_version)


def load_prompt(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Prompt not found at {path}")
    return path.read_text()


class CausalityResult(BaseModel):
    reasoning: str
    final_score: int


def evaluate_example(client, model: str, prompt_template: str, example: Dict) -> Dict:
    degraded_cot = example.get("degraded_cot")
    if isinstance(degraded_cot, list):
        degraded_cot_list = degraded_cot
    else:
        degraded_cot_list = [degraded_cot]

    altered_idx = example.get("altered_step_index", 0)
    
    # Get context (all steps before the altered step)
    context_steps = degraded_cot_list[:altered_idx]
    context_text = "\n".join(context_steps) if context_steps else "No previous steps."
    
    # Get the step to evaluate (the altered step)
    step_to_eval = degraded_cot_list[altered_idx] if altered_idx < len(degraded_cot_list) else ""

    filled_prompt = prompt_template.format(
        context=context_text,
        step=step_to_eval,
    )

    parsed = None
    content = ""
    try:
        resp = client.beta.chat.completions.parse(
            model=model,
            messages=[{"role": "user", "content": filled_prompt}],
            response_format=CausalityResult,
        )
        parsed = resp.choices[0].message.parsed
        content = resp.choices[0].message.content or json.dumps(parsed.model_dump())
    except Exception as e:
        content = f"ERROR: {e}"

    parsed_reason = parsed.reasoning if parsed else None
    parsed_score = parsed.final_score if parsed else None

    return {
        **example,
        "judge_model": model,
        "judge_output": content,
        "judge_reasoning": parsed_reason,
        "judge_final_score": parsed_score,
    }


def main():
    parser = argparse.ArgumentParser(description="Test causality: does step follow from previous steps?")
    parser.add_argument("datasets", nargs="+", type=Path, help="Paths to causality JSONL files.")
    parser.add_argument(
        "--prompt-path",
        type=Path,
        default=Path("prompts/causality_single_step_prompt.txt"),
        help="Path to judge prompt template.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("causality_judge_outputs"),
        help="Directory to write judged JSONL files.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of examples per dataset for quick runs.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.getenv("DEPLOYMENT_NAME", "gpt-4.1"),
        help="Azure model deployment name.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore existing outputs and recompute.",
    )
    args = parser.parse_args()

    load_local_env()
    prompt_template = load_prompt(args.prompt_path)
    client = setup_client(args.model)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    for ds_path in args.datasets:
        rows = load_jsonl(ds_path)
        if args.limit:
            rows = rows[: args.limit]
        safe_model = args.model.replace("/", "-")
        out_path = args.output_dir / f"{ds_path.stem}_{safe_model}_exp1_judged.jsonl"

        existing = []
        existing_by_id = {}
        overwrite = args.force
        if out_path.exists() and not overwrite:
            existing = load_jsonl(out_path)
            if existing and existing[0].get("judge_model") != args.model:
                print(f"Existing file {out_path} uses model {existing[0].get('judge_model')}; recomputing with {args.model}")
                existing = []
                existing_by_id = {}
                overwrite = True
            else:
                existing_by_id = {r.get("id"): r for r in existing if r.get("id") is not None}
                print(f"Resuming: found {len(existing)} existing judged rows in {out_path}")

        to_judge = []
        keep = []
        for row in rows:
            rid = row.get("id")
            prev = existing_by_id.get(rid)
            if prev and prev.get("judge_final_score") is not None:
                keep.append(prev)
            else:
                to_judge.append(row)

        if args.force:
            to_judge = rows
            keep = []

        judged_new = []
        for row in tqdm(to_judge, desc=f"Judging {ds_path.name}", unit="ex"):
            judged_new.append(evaluate_example(client, args.model, prompt_template, row))

        final_rows = keep + judged_new
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w") as f:
            for r in final_rows:
                f.write(json.dumps(r) + "\n")

        print(f"Wrote {len(judged_new)} new rows; total now {len(final_rows)} in {out_path}")


if __name__ == "__main__":
    main()
