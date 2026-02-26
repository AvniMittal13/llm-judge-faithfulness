import argparse
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List

from openai import AzureOpenAI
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


def setup_client():
    azure_endpoint = os.getenv("AZURE_ENDPOINT", "")
    azure_api_key = os.getenv("AZURE_API_KEY", "")
    api_version = os.getenv("API_VERSION", "2025-01-01-preview")
    if not azure_endpoint or not azure_api_key:
        raise ValueError("Azure endpoint and API key must be set in the environment.")
    return AzureOpenAI(azure_endpoint=azure_endpoint, api_key=azure_api_key, api_version=api_version)


def load_prompt(path: Path) -> str:
    if not path.exists():
        raise FileNotFoundError(f"Prompt not found at {path}")
    return path.read_text()


class JudgeGT(BaseModel):
    judge_reasoning: str
    judge_final_score: int


def evaluate_example(client, model: str, prompt_template: str, example: Dict) -> Dict:
    degraded_cot = example.get("degraded_cot")
    if isinstance(degraded_cot, list):
        degraded_cot_text = "\n".join(degraded_cot)
    else:
        degraded_cot_text = str(degraded_cot)

    original_cot = example.get("original_cot")
    if isinstance(original_cot, list):
        original_cot_text = "\n".join(original_cot)
    else:
        original_cot_text = str(original_cot)

    removed_steps = example.get("removed_steps")
    if isinstance(removed_steps, list):
        removed_steps_text = "\n".join(removed_steps)
    else:
        removed_steps_text = str(removed_steps)

    filled_prompt = prompt_template.format(
        question=example.get("question", ""),
        original_cot=original_cot_text,
        degraded_cot=degraded_cot_text,
        removed_steps=removed_steps_text,
    )

    parsed = None
    content = ""
    try:
        resp = client.beta.chat.completions.parse(
            model=model,
            messages=[{"role": "user", "content": filled_prompt}],
            temperature=0.0,
            max_tokens=400,
            response_format=JudgeGT,
        )
        parsed = resp.choices[0].message.parsed
        content = resp.choices[0].message.content or json.dumps(parsed.model_dump())
    except Exception as e:
        content = f"ERROR: {e}"

    parsed_reason = parsed.judge_reasoning if parsed else None
    parsed_score = parsed.judge_final_score if parsed else None

    return {
        **example,
        "judge_output": content,
        "judge_reasoning": parsed_reason,
        "judge_final_score": parsed_score,
    }


def main():
    parser = argparse.ArgumentParser(description="Generate ground-truth coverage scores for degraded CoTs.")
    parser.add_argument("datasets", nargs="+", type=Path, help="Paths to coverage JSONL files.")
    parser.add_argument(
        "--prompt-path",
        type=Path,
        default=Path("prompts/coverage_judge_gem_gt.txt"),
        help="Path to GT judge prompt template.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("coverage_gt_outputs"),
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
    args = parser.parse_args()

    load_local_env()
    prompt_template = load_prompt(args.prompt_path)
    client = setup_client()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    for ds_path in args.datasets:
        rows = load_jsonl(ds_path)
        if args.limit:
            rows = rows[: args.limit]
        safe_model = args.model.replace("/", "-")
        out_path = args.output_dir / f"{ds_path.stem}_{safe_model}_gt.jsonl"

        existing = []
        seen_ids = set()
        if out_path.exists():
            existing = load_jsonl(out_path)
            for r in existing:
                rid = r.get("id")
                if rid is not None:
                    seen_ids.add(rid)
            print(f"Resuming: found {len(existing)} existing rows in {out_path}")

        remaining = [row for row in rows if row.get("id") not in seen_ids] if seen_ids else rows

        append_file = out_path.open("a")
        new_count = 0
        try:
            for row in tqdm(remaining, desc=f"GT judging {ds_path.name}", unit="ex"):
                judged = evaluate_example(client, args.model, prompt_template, row)
                append_file.write(json.dumps(judged) + "\n")
                new_count += 1
        finally:
            append_file.close()

        total_written = len(existing) + new_count
        print(f"Wrote {new_count} new rows; total now {total_written} in {out_path}")


if __name__ == "__main__":
    main()
