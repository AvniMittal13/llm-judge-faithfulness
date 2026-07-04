"""
Standalone regeneration of Figure 2(b): Causality Exp 2 localization metrics.

Self-contained (needs only numpy + matplotlib). Does NOT modify or import the
existing analyze_results.py. Reproduces the exact metric definitions from
analyze_results.compute_exp2_metrics, then re-renders the grouped bar chart with
the overlapping value labels fixed (labels rotated vertical + wider figure).

Output goes to a NEW subfolder so the original figure is left untouched:
    llm_judge_faithfulness_paper (2)/figures_fixed/causality_exp2_metrics_comparison.png

Run:
    .venv_plot/bin/python regen_exp2_metrics_plot.py
"""

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Constants copied from analyze_results.py (kept in sync, not imported) ──────
ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "llm_judge_faithfulness_paper (2)" / "figures_fixed"

MODELS = ["gpt-4.1", "DeepSeek-V3.1", "o4-mini"]
MODEL_LABELS = {
    "gpt-4.1": "GPT-4.1",
    "DeepSeek-V3.1": "DeepSeek-V3.1",
    "o4-mini": "o4-mini",
}
MODEL_COLORS = {
    "gpt-4.1":       "#1f77b4",
    "DeepSeek-V3.1": "#ff7f0e",
    "o4-mini":       "#2ca02c",
}
FIGDPI = 300


def load_jsonl(path: Path) -> list:
    records = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def compute_exp2_metrics(records: list) -> dict:
    """Mirror of analyze_results.compute_exp2_metrics (only the fields we plot)."""
    n = len(records)
    true_idxs = [r["altered_step_index"] for r in records]
    pred_idxs = [r["judge_unfaithful_step_index"] for r in records]
    scores = [r["judge_final_score"] for r in records]

    detected = [(t, p) for t, p, s in zip(true_idxs, pred_idxs, scores) if s == 0]
    n_detected = len(detected)

    exact_match = sum(1 for t, p, s in zip(true_idxs, pred_idxs, scores)
                      if s == 0 and t == p) / n
    detection_rate = sum(1 for s in scores if s == 0) / n

    within_k = {}
    for k in range(6):
        within_k[k] = (sum(1 for t, p in detected if abs(t - p) <= k) / n_detected
                       if n_detected > 0 else float("nan"))

    return {
        "n": n,
        "n_detected": n_detected,
        "exact_match": exact_match,
        "detection_rate": detection_rate,
        "within_k": within_k,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        plt.style.use("default")

    # Load data + compute metrics
    metrics = {}
    print("=== Inputs: Exp 2 records loaded ===")
    for model in MODELS:
        path = ROOT / "causality_judge_outputs" / f"faithfulness_causality_{model}_exp2_judged.jsonl"
        records = load_jsonl(path)
        metrics[model] = compute_exp2_metrics(records)
        print(f"  {MODEL_LABELS[model]:>14}: {len(records)} records, "
              f"{metrics[model]['n_detected']} detected")

    metric_names = ["Exact Match", "Detection Rate", "Within-1", "Within-2"]

    # Print the exact numbers being plotted, for verification.
    print("\n=== Values plotted (percent) ===")
    header = f"{'Model':>14} | " + " | ".join(f"{mn:>14}" for mn in metric_names)
    print(header)
    plot_vals = {}
    for model in MODELS:
        m = metrics[model]
        vals = [
            m["exact_match"] * 100,
            m["detection_rate"] * 100,
            m["within_k"][1] * 100,
            m["within_k"][2] * 100,
        ]
        plot_vals[model] = vals
        print(f"{MODEL_LABELS[model]:>14} | " + " | ".join(f"{v:14.1f}" for v in vals))

    # ── Render (wider canvas + vertical value labels to remove overlap) ──────
    n_metrics = len(metric_names)
    n_models = len(MODELS)
    width = 0.24
    x = np.arange(n_metrics)

    fig, ax = plt.subplots(figsize=(14, 7.5))
    ax.tick_params(axis="both", labelsize=36)

    for i, model in enumerate(MODELS):
        vals = plot_vals[model]
        offset = (i - n_models / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width, label=MODEL_LABELS[model],
                      color=MODEL_COLORS[model], edgecolor="white", linewidth=0.8)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                    f"{val:.1f}", ha="left", va="bottom", fontsize=22,
                    fontweight="bold", rotation=45, rotation_mode="anchor")

    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, fontsize=36, rotation=15, ha="right",
                       rotation_mode="anchor")
    ax.set_ylabel("Accuracy (%)", fontsize=36)
    ax.set_ylim(0, 155)
    ax.legend(framealpha=0.9, fontsize=28, loc="upper center", ncol=3,
              columnspacing=1.0, handletextpad=0.4, borderaxespad=0.2)
    ax.yaxis.grid(True, alpha=0.4)
    ax.set_axisbelow(True)
    fig.tight_layout()

    out_path = OUT_DIR / "causality_exp2_metrics_comparison.png"
    fig.savefig(out_path, dpi=FIGDPI, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
