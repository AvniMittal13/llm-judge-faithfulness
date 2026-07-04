import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict

from pydantic import BaseModel
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from c2faith import config as CFG
from c2faith.io_utils import load_jsonl, load_prompt
from c2faith.llm_client import build_key_client
from utils import load_local_env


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
        default=CFG.PROMPTS_DIR / "coverage_judge_gem_gt.txt",
        help="Path to GT judge prompt template.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=CFG.COVERAGE_GT_DIR,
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
    client = build_key_client(args.model)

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
