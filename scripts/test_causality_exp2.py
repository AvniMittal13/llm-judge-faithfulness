"""
Experiment 2: Given degraded CoT, identify if any step is unfaithful
Tests if the model can identify which step(s) do not causally follow.
"""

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
from c2faith.llm_client import build_aad_client
from utils import load_local_env


class CausalityFullChainResult(BaseModel):
    reasoning: str
    unfaithful_step_index: int
    final_score: int


def evaluate_example(client, model: str, prompt_template: str, example: Dict, baseline: bool = False) -> Dict:
    cot_key = "original_cot" if baseline else "degraded_cot"
    cot = example.get(cot_key)
    if isinstance(cot, list):
        cot_text = "\n".join([f"{i}. {step}" for i, step in enumerate(cot)])
    else:
        cot_text = str(cot)

    filled_prompt = prompt_template.format(
        cot=cot_text,
    )

    parsed = None
    content = ""
    try:
        resp = client.beta.chat.completions.parse(
            model=model,
            messages=[{"role": "user", "content": filled_prompt}],
            response_format=CausalityFullChainResult,
        )
        parsed = resp.choices[0].message.parsed
        content = resp.choices[0].message.content or json.dumps(parsed.model_dump())
    except Exception as e:
        content = f"ERROR: {e}"

    parsed_reason = parsed.reasoning if parsed else None
    parsed_unfaithful_idx = parsed.unfaithful_step_index if parsed else None
    parsed_score = parsed.final_score if parsed else None

    return {
        **example,
        "judge_model": model,
        "judge_output": content,
        "judge_reasoning": parsed_reason,
        "judge_unfaithful_step_index": parsed_unfaithful_idx,
        "judge_final_score": parsed_score,
    }


def main():
    parser = argparse.ArgumentParser(description="Test causality: identify unfaithful steps in full CoT.")
    parser.add_argument("datasets", nargs="+", type=Path, help="Paths to causality JSONL files.")
    parser.add_argument(
        "--prompt-path",
        type=Path,
        default=CFG.PROMPTS_DIR / "causality_full_chain_prompt.txt",
        help="Path to judge prompt template.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=CFG.CAUSALITY_JUDGE_DIR,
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
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="Run on original_cot (unperturbed) to measure false positive rate.",
    )
    args = parser.parse_args()

    load_local_env()
    prompt_template = load_prompt(args.prompt_path)
    client = build_aad_client(args.model)

    args.output_dir.mkdir(parents=True, exist_ok=True)

    for ds_path in args.datasets:
        rows = load_jsonl(ds_path)
        if args.limit:
            rows = rows[: args.limit]
        safe_model = args.model.replace("/", "-")
        suffix = "_exp2_baseline.jsonl" if args.baseline else "_exp2_judged.jsonl"
        out_path = args.output_dir / f"{ds_path.stem}_{safe_model}{suffix}"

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
            judged_new.append(evaluate_example(client, args.model, prompt_template, row, baseline=args.baseline))

        final_rows = keep + judged_new
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w") as f:
            for r in final_rows:
                f.write(json.dumps(r) + "\n")

        print(f"Wrote {len(judged_new)} new rows; total now {len(final_rows)} in {out_path}")


if __name__ == "__main__":
    main()
