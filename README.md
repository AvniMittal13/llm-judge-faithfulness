# C2-Faith

Benchmarking LLM judges for **causal** and **coverage** faithfulness in
chain-of-thought reasoning, built from PRM800K. This repository contains the
dataset construction, judging, and analysis code behind the C2-Faith paper
(`paper/main.tex`).

**Paper:** [C2-Faith: Benchmarking LLM Judges for Causal and Coverage
Faithfulness in Chain-of-Thought Reasoning](https://aclanthology.org/2026.gem-main.62/)
(Mittal & Arike, GEM 2026) &nbsp;·&nbsp;
[PDF](https://aclanthology.org/2026.gem-main.62.pdf) &nbsp;·&nbsp;
[DOI: 10.18653/v1/2026.gem-main.62](https://doi.org/10.18653/v1/2026.gem-main.62)

**Dataset:** [huggingface.co/datasets/AvniMittal13/C2-Faith](https://huggingface.co/datasets/AvniMittal13/C2-Faith)

## Dataset

The C2-Faith dataset is in [`datasets/`](datasets/) and on the
[Hugging Face Hub](https://huggingface.co/datasets/AvniMittal13/C2-Faith).
It is built from 450 verified reasoning chains from PRM800K (at least five
steps, every step labelled +1 by human annotators).

| File | Perturbation | Rows |
|------|--------------|------|
| `datasets/faithfulness_causality.jsonl` | one middle step replaced with a plausible but acausal rewrite | 450 |
| `datasets/faithfulness_coverage_{10,30,50,70,90}.jsonl` | 10 to 90 percent of middle steps removed | 450 each |

Each row has `id`, `type`, `question`, `original_cot`, `degraded_cot` and
`label`. Causality rows also have `altered_step_index`, `original_step` and
`negated_step`; coverage rows also have `removed_steps` and `removed_indices`.

```python
from datasets import load_dataset

causality = load_dataset("AvniMittal13/C2-Faith", "causality", split="test")
coverage_30 = load_dataset("AvniMittal13/C2-Faith", "coverage_30", split="test")
```

## What it does

Three evaluation tasks over controlled perturbations of verified reasoning chains:

| Task | Script | Output |
|------|--------|--------|
| Exp 1 – binary causal detection | [scripts/test_causality_exp1.py](scripts/test_causality_exp1.py) | `outputs/causality_judge/…_exp1_{judged,baseline}.jsonl` |
| Exp 2 – causal step localization | [scripts/test_causality_exp2.py](scripts/test_causality_exp2.py) | `outputs/causality_judge/…_exp2_{judged,baseline}.jsonl` |
| Coverage scoring (0–4) | [scripts/test_coverage.py](scripts/test_coverage.py) | `outputs/coverage_judge/…_judged.jsonl` |

Ground-truth coverage labels come from [scripts/generate_coverage_gt.py](scripts/generate_coverage_gt.py).
All metrics, tables, and figures are produced by [scripts/analyze_results.py](scripts/analyze_results.py).

## Repository layout

```
c2faith/                     # shared library (importable, zero-install from repo root)
  config.py                  # models, labels, colors, levels, canonical paths
  io_utils.py                # load_jsonl / load_prompt
  llm_client.py              # build_aad_client (token), build_key_client (API key)
  prm800k.py                 # PRM800K loading + perfect-chain filtering
  fpr.py                     # false-positive-rate computation (Exp1/Exp2 baselines)
  ablation_features.py       # math-density / edit-similarity / classify_edit
utils.py                     # backward-compat shim re-exporting c2faith.prm800k
scripts/                     # runnable entry points
  causality_dataset.py       # acausal-negation dataset generator
  coverage_dataset.py        # step-deletion dataset generator (parameterized rate)
  test_causality_exp1.py / _exp2.py / test_coverage.py / generate_coverage_gt.py
  analyze_results.py         # metrics + LaTeX tables + CSVs + figures
  ablation_analysis.py / ablation_crossmodel.py / regen_exp2_metrics_plot.py
  download_prm800k.py        # fetch + cache PRM800K
  run_pipeline.sh            # portable end-to-end runner
prompts/                     # judge + negation prompt templates
data/                        # PRM800K source (phase1_*.jsonl, cached HF dataset)
datasets/                    # generated faithfulness_causality.jsonl, faithfulness_coverage_{10,30,50,70,90}.jsonl
outputs/
  causality_judge/  coverage_judge/  coverage_gt/   # judged JSONL
  analysis/  ablation/                              # metrics, tables, figures, CSVs
paper/                       # canonical paper source
archive/                     # superseded paper drafts and legacy scripts
```

## Setup

```bash
# create an environment (uv shown; venv/pip also works)
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt
# or, as an editable install:  uv pip install -e .

cp .env.example .env   # then fill in your Azure/DeepSeek credentials
```

The `c2faith` package is a flat (repo-root) package, so every script runs with
**zero installation** as long as you invoke it from the repository root, e.g.
`python scripts/test_causality_exp1.py …` (each script adds the repo root to
`sys.path` automatically).

## Configuration

Credentials and generation knobs are read from `.env` (see
[.env.example](.env.example)). Two auth profiles are used:

- **AAD token** (`AZURE_OPENAI_ENDPOINT`, `DEEPSEEK_ENDPOINT`): causality judges.
- **API key** (`AZURE_ENDPOINT`, `AZURE_API_KEY`): coverage judge, GT generator,
  and dataset generators.

## Running experiments

Individual stages (each resumes from existing outputs; `--force` recomputes):

```bash
# Causality judging (add --baseline for the unperturbed FPR runs)
python scripts/test_causality_exp1.py datasets/faithfulness_causality.jsonl --model o4-mini
python scripts/test_causality_exp2.py datasets/faithfulness_causality.jsonl --model o4-mini --baseline

# Coverage judging + ground truth
python scripts/generate_coverage_gt.py datasets/faithfulness_coverage_30.jsonl --model gpt-4.1
python scripts/test_coverage.py datasets/faithfulness_coverage_30.jsonl --model DeepSeek-V3.1

# Full analysis (metrics.json, LaTeX tables, CSVs, figures)
python scripts/analyze_results.py
```

Or run the whole pipeline portably:

```bash
scripts/run_pipeline.sh all          # or: causality | coverage-gt | coverage | analyze
```

## Regenerating the datasets

```bash
python scripts/causality_dataset.py                          # acausal negations -> datasets/
python scripts/coverage_dataset.py --levels 0.1 0.3 0.5 0.7  # writes datasets/faithfulness_coverage_{10,30,50,70}.jsonl
```

The coverage deletion rate is a parameter (`--deletion-rate` / `--levels`); with
no arguments the generator preserves its original single-file 0.7 behavior.

## Reproducing the paper's numbers

`python scripts/analyze_results.py` writes `outputs/analysis/metrics.json`, the
LaTeX tables in `outputs/analysis/tables/latex/`, and figures in
`outputs/analysis/figures/`. False-positive rate and net discrimination
(detection − FPR) are computed by `c2faith.fpr` from the `*_baseline.jsonl`
files and appear in the Exp 1 / Exp 2 tables (e.g. Exp 1 FPR = 11.4 / 29.6 /
10.4 % for GPT-4.1 / DeepSeek-V3.1 / o4-mini).

## License

The code and the C2-Faith dataset are released under the [MIT License](LICENSE).
The source chains come from [PRM800K](https://github.com/openai/prm800k),
which is also released under the MIT License.

## Citation

If you use C2-Faith, please cite our paper and PRM800K:

> Avni Mittal and Rauno Arike. 2026. C2-Faith: Benchmarking LLM Judges for
> Causal and Coverage Faithfulness in Chain-of-Thought Reasoning. In
> *Proceedings of the Fifth Workshop on Generation, Evaluation and Metrics
> (GEM)*, pages 678–691, San Diego, California, USA. Association for
> Computational Linguistics.
> [https://aclanthology.org/2026.gem-main.62/](https://aclanthology.org/2026.gem-main.62/)

```bibtex
@inproceedings{mittal-arike-2026-c2,
    title = "{C}2-{F}aith: Benchmarking {LLM} Judges for Causal and Coverage Faithfulness in Chain-of-Thought Reasoning",
    author = "Mittal, Avni  and
      Arike, Rauno",
    editor = "Mille, Simon  and
      Gehrmann, Sebastian  and
      Schmidtov{\'a}, Patr{\'i}cia  and
      Du{\v{s}}ek, Ond{\v{r}}ej  and
      Fadaee, Marzieh  and
      Lo, Kyle  and
      Santus, Enrico  and
      Stanovsky, Gabriel",
    booktitle = "Proceedings of the Fifth Workshop on Generation, Evaluation and Metrics (GEM)",
    month = jul,
    year = "2026",
    address = "San Diego, California, USA",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.gem-main.62/",
    doi = "10.18653/v1/2026.gem-main.62",
    pages = "678--691",
}
```

> Hunter Lightman, Vineet Kosaraju, Yura Burda, Harri Edwards, Bowen Baker,
> Teddy Lee, Jan Leike, John Schulman, Ilya Sutskever, and Karl Cobbe. 2023.
> Let's Verify Step by Step. arXiv preprint arXiv:2305.20050.
> [https://github.com/openai/prm800k](https://github.com/openai/prm800k)

```bibtex
@article{lightman2023lets,
    title = {Let's Verify Step by Step},
    author = {Lightman, Hunter and Kosaraju, Vineet and Burda, Yura and Edwards, Harri and Baker, Bowen and Lee, Teddy and Leike, Jan and Schulman, John and Sutskever, Ilya and Cobbe, Karl},
    journal = {arXiv preprint arXiv:2305.20050},
    year = {2023}
}
```
