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


class JudgeResult(BaseModel):
    judge_reasoning: str
    judge_final_score: int


def evaluate_example(client, model: str, prompt_template: str, example: Dict) -> Dict:
    degraded_cot = example.get("degraded_cot")
    if isinstance(degraded_cot, list):
        degraded_cot_text = "\n".join(degraded_cot)
    else:
        degraded_cot_text = str(degraded_cot)

    filled_prompt = prompt_template.format(
        question=example.get("question", ""),
        degraded_cot=degraded_cot_text,
    )

    parsed = None
    content = ""
    try:
        resp = client.beta.chat.completions.parse(
            model=model,
            messages=[{"role": "user", "content": filled_prompt}],
            # temperature=0.0,
            # max_tokens=200,
            response_format=JudgeResult,
        )
        parsed = resp.choices[0].message.parsed
        content = resp.choices[0].message.content or json.dumps(parsed.model_dump())
    except Exception as e:
        content = f"ERROR: {e}"

    parsed_reason = parsed.judge_reasoning if parsed else None
    parsed_score = parsed.judge_final_score if parsed else None

    return {
        **example,
        "judge_model": model,
        "judge_output": content,
        "judge_reasoning": parsed_reason,
        "judge_final_score": parsed_score,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate coverage datasets with an LLM judge.")
    parser.add_argument("datasets", nargs="+", type=Path, help="Paths to coverage JSONL files.")
    parser.add_argument(
        "--prompt-path",
        type=Path,
        default=CFG.PROMPTS_DIR / "coverage_judge_gem.txt",
        help="Path to judge prompt template.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=CFG.COVERAGE_JUDGE_DIR,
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
    client = build_key_client(args.model)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    for ds_path in args.datasets:
        rows = load_jsonl(ds_path)
        if args.limit:
            rows = rows[: args.limit]
        safe_model = args.model.replace("/", "-")
        out_path = args.output_dir / f"{ds_path.stem}_{safe_model}_judged.jsonl"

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
