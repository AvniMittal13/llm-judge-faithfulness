"""
C²-Faith: Complete Research Analysis
Generates all metrics, tables, and visualizations for the faithfulness benchmarking paper.

Run: source .venv/bin/activate && python analyze_results.py
"""

import matplotlib
matplotlib.use("Agg")  # Must be before any pyplot import

import json
import math
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore", category=UserWarning)

# ──────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ──────────────────────────────────────────────────────────────────────────────

ROOT = Path("/Users/user/Desktop/codeProjects/llm_judge_faithfulness")
OUT_DIR = ROOT / "analysis_output"

MODELS = ["gpt-4.1", "DeepSeek-V3.1", "o4-mini"]
MODEL_LABELS = {
    "gpt-4.1": "GPT-4.1",
    "DeepSeek-V3.1": "DeepSeek-V3.1",
    "o4-mini": "o4-mini",
}
COVERAGE_LEVELS = [10, 30, 50, 70]

MODEL_COLORS = {
    "gpt-4.1":       "#1f77b4",
    "DeepSeek-V3.1": "#ff7f0e",
    "o4-mini":       "#2ca02c",
    "GT":            "#d62728",
}
MODEL_MARKERS = {"gpt-4.1": "o", "DeepSeek-V3.1": "s", "o4-mini": "^", "GT": "D"}

BOOTSTRAP_N = 1000
RNG_SEED = 42
FIGDPI = 300

sns.set_theme(style="whitegrid", font_scale=1.25)
plt.rcParams.update({"figure.dpi": FIGDPI, "savefig.dpi": FIGDPI})


# ──────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ──────────────────────────────────────────────────────────────────────────────

def load_jsonl(path: Path) -> list:
    """Load ALL records from a JSONL file as a list. Never deduplicates by ID."""
    records = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_exp1_data() -> dict:
    """Returns {model: [450 records]} for Causality Exp1."""
    data = {}
    for model in MODELS:
        path = ROOT / "causality_judge_outputs" / f"faithfulness_causality_{model}_exp1_judged.jsonl"
        data[model] = load_jsonl(path)
        print(f"  Exp1 {MODEL_LABELS[model]}: {len(data[model])} records")
    return data


def load_exp2_data() -> dict:
    """Returns {model: [450 records]} for Causality Exp2."""
    data = {}
    for model in MODELS:
        path = ROOT / "causality_judge_outputs" / f"faithfulness_causality_{model}_exp2_judged.jsonl"
        data[model] = load_jsonl(path)
        print(f"  Exp2 {MODEL_LABELS[model]}: {len(data[model])} records")
    return data


def load_coverage_data() -> dict:
    """Returns {level: {model: [records]}}. Skips bad judged2 file."""
    data = {}
    for level in COVERAGE_LEVELS:
        data[level] = {}
        for model in MODELS:
            # Construct filename explicitly (never glob) to skip judged2.jsonl
            path = ROOT / "coverage_judge_outputs" / f"faithfulness_coverage_{level}_{model}_judged.jsonl"
            records = load_jsonl(path)
            data[level][model] = records
            valid = sum(1 for r in records if r.get("judge_final_score") is not None)
            print(f"  Coverage {level}% {MODEL_LABELS[model]}: {valid}/{len(records)} valid")
    return data


def load_coverage_gt_data() -> dict:
    """Returns {level: [records]}."""
    data = {}
    for level in COVERAGE_LEVELS:
        path = ROOT / "coverage_gt_outputs" / f"faithfulness_coverage_{level}_gpt-4.1_gt.jsonl"
        records = load_jsonl(path)
        data[level] = records
        valid = sum(1 for r in records if r.get("judge_final_score") is not None)
        print(f"  GT Coverage {level}%: {valid}/{len(records)} valid")
    return data


# ──────────────────────────────────────────────────────────────────────────────
# STATISTICAL UTILITIES
# ──────────────────────────────────────────────────────────────────────────────

def bootstrap_ci(binary_list, n_boot=BOOTSTRAP_N, alpha=0.05, seed=RNG_SEED):
    """95% bootstrap CI for mean of binary list."""
    arr = np.array(binary_list, dtype=float)
    rng = np.random.default_rng(seed)
    boot_means = np.array([
        rng.choice(arr, size=len(arr), replace=True).mean()
        for _ in range(n_boot)
    ])
    lo = float(np.percentile(boot_means, 100 * alpha / 2))
    hi = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return lo, hi


def mcnemar_test(scores_a, scores_b):
    """McNemar test on paired binary predictions.
    scores: 0=correct (detected), 1=wrong (missed)."""
    assert len(scores_a) == len(scores_b), "Arrays must be same length"
    b = sum(1 for a, b_ in zip(scores_a, scores_b) if a == 1 and b_ == 0)  # A wrong, B right
    c = sum(1 for a, b_ in zip(scores_a, scores_b) if a == 0 and b_ == 1)  # A right, B wrong
    try:
        from statsmodels.stats.contingency_tables import mcnemar as sm_mcnemar
        n00 = sum(1 for a, b_ in zip(scores_a, scores_b) if a == 0 and b_ == 0)
        n11 = sum(1 for a, b_ in zip(scores_a, scores_b) if a == 1 and b_ == 1)
        table = np.array([[n00, c], [b, n11]])
        result = sm_mcnemar(table, exact=False, correction=True)
        return float(result.statistic), float(result.pvalue), b, c
    except Exception:
        # Fallback: chi-squared with Yates continuity correction
        if b + c == 0:
            return 0.0, 1.0, b, c
        stat = (abs(b - c) - 1) ** 2 / (b + c)
        p = float(stats.chi2.sf(stat, df=1))
        return float(stat), p, b, c


def compute_spearman_kendall(true_scores, pred_scores):
    """Returns (rho, rho_p, tau, tau_p). Filters None pairs."""
    pairs = [(t, p) for t, p in zip(true_scores, pred_scores) if t is not None and p is not None]
    if len(pairs) < 3:
        return float("nan"), float("nan"), float("nan"), float("nan")
    ts, ps = zip(*pairs)
    rho, rho_p = stats.spearmanr(ts, ps)
    tau, tau_p = stats.kendalltau(ts, ps)
    return float(rho), float(rho_p), float(tau), float(tau_p)


def paired_clean(judge_records, gt_records):
    """Positional alignment (zip). Returns list of (judge_score, gt_score) pairs, nulls filtered."""
    assert len(judge_records) == len(gt_records)
    return [
        (j.get("judge_final_score"), g.get("judge_final_score"))
        for j, g in zip(judge_records, gt_records)
        if j.get("judge_final_score") is not None and g.get("judge_final_score") is not None
    ]


def sig_label(p, bonferroni_k=1):
    """Return significance label given p-value (with Bonferroni correction)."""
    threshold = 0.05 / bonferroni_k
    if p < 0.001 / bonferroni_k:
        return "***"
    elif p < 0.01 / bonferroni_k:
        return "**"
    elif p < threshold:
        return "*"
    else:
        return "ns"


def save_fig(fig, name, subdir="figures"):
    """Save figure to output dir."""
    path = OUT_DIR / subdir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=FIGDPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path.relative_to(ROOT)}")


# ──────────────────────────────────────────────────────────────────────────────
# CAUSALITY EXP1 ANALYSIS
# ──────────────────────────────────────────────────────────────────────────────

def analyze_exp1(data: dict) -> dict:
    """Analyze Causality Experiment 1 (binary detection)."""
    print("\n=== Causality Exp1 Analysis ===")
    metrics = {}

    for model in MODELS:
        records = data[model]
        scores = [r["judge_final_score"] for r in records]
        correct = [1 if s == 0 else 0 for s in scores]  # 1 if correctly detected
        n = len(scores)

        det_rate = sum(correct) / n
        acc_rate = 1 - det_rate
        ci_lo, ci_hi = bootstrap_ci(correct)

        metrics[model] = {
            "n": n,
            "detection_rate": det_rate,
            "acceptance_rate": acc_rate,
            "ci_lower": ci_lo,
            "ci_upper": ci_hi,
            "std_score": float(np.std(scores)),
            "scores": scores,
        }
        print(f"  {MODEL_LABELS[model]}: detection={det_rate:.1%} [{ci_lo:.1%}, {ci_hi:.1%}]")

    # McNemar pairwise tests
    model_pairs = [("gpt-4.1", "DeepSeek-V3.1"), ("gpt-4.1", "o4-mini"), ("DeepSeek-V3.1", "o4-mini")]
    mcnemar_results = {}
    for m_a, m_b in model_pairs:
        sa = [r["judge_final_score"] for r in data[m_a]]
        sb = [r["judge_final_score"] for r in data[m_b]]
        stat, p, b, c = mcnemar_test(sa, sb)
        key = f"{m_a}_vs_{m_b}"
        mcnemar_results[key] = {"statistic": stat, "p_value": p, "b": b, "c": c,
                                "sig": sig_label(p, bonferroni_k=3)}
        print(f"  McNemar {MODEL_LABELS[m_a]} vs {MODEL_LABELS[m_b]}: p={p:.3e} {mcnemar_results[key]['sig']}")

    metrics["_mcnemar"] = mcnemar_results

    # Build DataFrame for position/chain-length analysis
    rows = []
    for model in MODELS:
        for r in data[model]:
            chain_len = len(r["original_cot"])
            alt_idx = r["altered_step_index"]
            rel_pos = alt_idx / max(chain_len - 1, 1)
            correct_flag = 1 if r["judge_final_score"] == 0 else 0
            if chain_len <= 10:
                chain_bin = "Short\n(≤10)"
            elif chain_len <= 16:
                chain_bin = "Medium\n(11–16)"
            else:
                chain_bin = "Long\n(≥17)"
            rows.append({
                "model": model, "chain_len": chain_len,
                "rel_pos": rel_pos, "correct": correct_flag,
                "chain_bin": chain_bin,
            })
    df = pd.DataFrame(rows)
    metrics["_df"] = df

    _plot_exp1_detection_rates(metrics)
    _plot_exp1_step_position(df)
    _plot_exp1_chain_length(df)
    return metrics


def _plot_exp1_detection_rates(metrics):
    """Grouped bar chart: detection rate per model with 95% CI."""
    fig, ax = plt.subplots(figsize=(8, 5))
    model_list = MODELS
    labels = [MODEL_LABELS[m] for m in model_list]
    det_rates = [metrics[m]["detection_rate"] * 100 for m in model_list]
    ci_lo = [(metrics[m]["detection_rate"] - metrics[m]["ci_lower"]) * 100 for m in model_list]
    ci_hi = [(metrics[m]["ci_upper"] - metrics[m]["detection_rate"]) * 100 for m in model_list]
    colors = [MODEL_COLORS[m] for m in model_list]

    bars = ax.bar(labels, det_rates, color=colors, edgecolor="white", linewidth=1.2,
                  yerr=[ci_lo, ci_hi], capsize=7, error_kw={"linewidth": 1.8, "ecolor": "black"})

    # Add McNemar significance brackets
    mcn = metrics["_mcnemar"]
    pairs = [("GPT-4.1", "DeepSeek-V3.1", "gpt-4.1_vs_DeepSeek-V3.1"),
             ("GPT-4.1", "o4-mini", "gpt-4.1_vs_o4-mini"),
             ("DeepSeek-V3.1", "o4-mini", "DeepSeek-V3.1_vs_o4-mini")]
    y_bracket = 99
    for la, lb, key in pairs:
        sig = mcn[key]["sig"]
        if sig != "ns":
            ia = labels.index(la)
            ib = labels.index(lb)
            ax.annotate("", xy=(ib, y_bracket), xytext=(ia, y_bracket),
                        arrowprops=dict(arrowstyle="-", color="black"))
            ax.text((ia + ib) / 2, y_bracket + 0.3, sig, ha="center", va="bottom", fontsize=11)
            y_bracket += 2.5

    for bar, val in zip(bars, det_rates):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2,
                f"{val:.1f}%", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_ylim(0, 106)
    ax.set_ylabel("Non-Causal Detection Rate (%)")
    ax.set_title("Exp 1: Non-Causal Detection Rate by Model\n(lower acceptance rate is better; * Bonferroni-corrected)")
    ax.yaxis.grid(True, alpha=0.4)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save_fig(fig, "causality_exp1_detection_rates.png")


def _plot_exp1_step_position(df: pd.DataFrame):
    """Line chart: detection rate vs relative step position bins."""
    fig, ax = plt.subplots(figsize=(9, 5))

    n_bins = 5
    df = df.copy()
    df["pos_bin"] = pd.cut(df["rel_pos"], bins=n_bins)
    bin_mids = sorted(df["pos_bin"].unique(), key=lambda x: x.left)

    for model in MODELS:
        sub = df[df["model"] == model]
        xs, ys, errs = [], [], []
        for b in bin_mids:
            grp = sub[sub["pos_bin"] == b]["correct"]
            if len(grp) == 0:
                continue
            p = grp.mean()
            n = len(grp)
            xs.append(b.mid)
            ys.append(p * 100)
            # Binomial SE
            errs.append(math.sqrt(p * (1 - p) / n) * 100 if n > 0 else 0)
        ax.errorbar(xs, ys, yerr=errs, label=MODEL_LABELS[model],
                    color=MODEL_COLORS[model], marker=MODEL_MARKERS[model],
                    linewidth=2, markersize=7, capsize=4)

    ax.set_xlabel("Relative Position of Altered Step\n(0 = chain start, 1 = chain end)")
    ax.set_ylabel("Detection Rate (%)")
    ax.set_title("Exp 1: Detection Rate by Relative Step Position")
    ax.legend(framealpha=0.9)
    ax.set_ylim(60, 105)
    ax.yaxis.grid(True, alpha=0.4)
    fig.tight_layout()
    save_fig(fig, "causality_exp1_step_position.png")


def _plot_exp1_chain_length(df: pd.DataFrame):
    """Grouped bar: detection rate by chain length bin."""
    fig, ax = plt.subplots(figsize=(8, 5))

    bin_order = ["Short\n(≤10)", "Medium\n(11–16)", "Long\n(≥17)"]
    n_bins = len(bin_order)
    n_models = len(MODELS)
    width = 0.22
    x = np.arange(n_bins)

    for i, model in enumerate(MODELS):
        sub = df[df["model"] == model]
        rates, errs, ns = [], [], []
        for b in bin_order:
            grp = sub[sub["chain_bin"] == b]["correct"]
            n = len(grp)
            p = grp.mean() if n > 0 else 0
            rates.append(p * 100)
            errs.append(math.sqrt(p * (1 - p) / max(n, 1)) * 100)
            ns.append(n)
        offset = (i - n_models / 2 + 0.5) * width
        bars = ax.bar(x + offset, rates, width, label=MODEL_LABELS[model],
                      color=MODEL_COLORS[model], yerr=errs, capsize=4,
                      error_kw={"linewidth": 1.5}, edgecolor="white", linewidth=0.8)
        # Add n-count annotation
        for bar, n in zip(bars, ns):
            ax.text(bar.get_x() + bar.get_width() / 2, 2,
                    f"n={n}", ha="center", va="bottom", fontsize=8, color="white", rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(bin_order)
    ax.set_xlabel("Chain Length")
    ax.set_ylabel("Detection Rate (%)")
    ax.set_title("Exp 1: Detection Rate by Chain Length")
    ax.set_ylim(0, 108)
    ax.legend(framealpha=0.9)
    ax.yaxis.grid(True, alpha=0.4)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save_fig(fig, "causality_exp1_chain_length.png")


# ──────────────────────────────────────────────────────────────────────────────
# CAUSALITY EXP2 ANALYSIS
# ──────────────────────────────────────────────────────────────────────────────

def compute_exp2_metrics(records):
    n = len(records)
    true_idxs = [r["altered_step_index"] for r in records]
    pred_idxs = [r["judge_unfaithful_step_index"] for r in records]
    scores = [r["judge_final_score"] for r in records]

    # Detected records (score == 0: judge flagged an issue)
    # Non-detected records have pred_idx = -1 (sentinel value)
    detected = [(t, p) for t, p, s in zip(true_idxs, pred_idxs, scores) if s == 0]
    n_detected = len(detected)

    exact_match = sum(1 for t, p, s in zip(true_idxs, pred_idxs, scores)
                      if s == 0 and t == p) / n
    detection_rate = sum(1 for s in scores if s == 0) / n

    # MAE over ALL 450 records (matches original paper, -1 sentinel for missed = large error)
    mae_all = float(np.mean([abs(t - p) for t, p in zip(true_idxs, pred_idxs)]))
    rmse_all = float(np.sqrt(np.mean([(t - p) ** 2 for t, p in zip(true_idxs, pred_idxs)])))
    max_error_all = int(max(abs(t - p) for t, p in zip(true_idxs, pred_idxs)))

    # MAE over detected-only (for supplemental analysis, excludes -1 sentinel)
    if detected:
        abs_errs_det = [abs(t - p) for t, p in detected]
        mae_detected = float(np.mean(abs_errs_det))
        rmse_detected = float(np.sqrt(np.mean([e ** 2 for e in abs_errs_det])))
        signed_errors = [p - t for t, p in detected]
        mean_signed = float(np.mean(signed_errors))
    else:
        mae_detected = rmse_detected = mean_signed = float("nan")
        signed_errors = []

    # within-k over detected-only (pred=-1 sentinel would spuriously hurt within-k)
    within_k_detected = {}
    for k in range(6):
        if n_detected > 0:
            within_k_detected[k] = sum(1 for t, p in detected if abs(t - p) <= k) / n_detected
        else:
            within_k_detected[k] = float("nan")

    return {
        "n": n,
        "exact_match": exact_match,
        "detection_rate": detection_rate,
        "mae": mae_all,            # over all 450 (matches original paper)
        "rmse": rmse_all,
        "max_error": max_error_all,
        "mae_detected": mae_detected,   # supplemental: over detected only
        "rmse_detected": rmse_detected,
        "mean_signed_error": mean_signed,
        "within_k": within_k_detected,  # over detected only (avoids -1 sentinel bias)
        "n_detected": n_detected,
        "signed_errors": signed_errors,
        "true_idxs": true_idxs,
        "pred_idxs": pred_idxs,
        "scores": scores,
    }


def analyze_exp2(data: dict) -> dict:
    """Analyze Causality Experiment 2 (localization)."""
    print("\n=== Causality Exp2 Analysis ===")
    metrics = {}

    for model in MODELS:
        m = compute_exp2_metrics(data[model])
        metrics[model] = m
        print(f"  {MODEL_LABELS[model]}: exact_match={m['exact_match']:.1%}, "
              f"detection={m['detection_rate']:.1%}, mae={m['mae']:.2f}, "
              f"within-1={m['within_k'][1]:.1%}")

    _plot_exp2_metrics_comparison(metrics)
    _plot_exp2_error_histogram(metrics)
    _plot_exp2_cumulative_accuracy(metrics)
    _plot_exp2_signed_error(metrics)
    for model in MODELS:
        _plot_exp2_heatmap(data[model], model)
    return metrics


def _plot_exp2_metrics_comparison(metrics):
    """Multi-metric grouped bar chart."""
    metric_names = ["Exact Match", "Detection Rate", "Within-1", "Within-2"]
    fig, ax = plt.subplots(figsize=(11, 5))

    n_metrics = len(metric_names)
    n_models = len(MODELS)
    width = 0.22
    x = np.arange(n_metrics)

    for i, model in enumerate(MODELS):
        m = metrics[model]
        vals = [
            m["exact_match"] * 100,
            m["detection_rate"] * 100,
            m["within_k"][1] * 100,
            m["within_k"][2] * 100,
        ]
        offset = (i - n_models / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width, label=MODEL_LABELS[model],
                      color=MODEL_COLORS[model], edgecolor="white", linewidth=0.8)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    f"{val:.1f}", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels(metric_names)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 110)
    ax.set_title("Exp 2: Localization Metrics by Model")
    ax.legend(framealpha=0.9)
    ax.yaxis.grid(True, alpha=0.4)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save_fig(fig, "causality_exp2_metrics_comparison.png")


def _plot_exp2_error_histogram(metrics):
    """Overlaid histograms of absolute error distance."""
    fig, ax = plt.subplots(figsize=(9, 5))
    max_err = 0
    for model in MODELS:
        m = metrics[model]
        abs_errs = [abs(t - p) for t, p in zip(m["true_idxs"], m["pred_idxs"])]
        max_err = max(max_err, max(abs_errs))
        ax.hist(abs_errs, bins=range(0, int(max_err) + 3), alpha=0.55, label=MODEL_LABELS[model],
                color=MODEL_COLORS[model], edgecolor="white", linewidth=0.5, density=False)

    ax.axvline(x=0, color="gray", linestyle="--", linewidth=1.2, alpha=0.7)
    ax.set_xlabel("Absolute Localization Error (steps)")
    ax.set_ylabel("Count")
    ax.set_title("Exp 2: Absolute Error Distribution by Model")
    ax.legend(framealpha=0.9)
    ax.xaxis.grid(False)
    ax.yaxis.grid(True, alpha=0.4)
    fig.tight_layout()
    save_fig(fig, "causality_exp2_error_histogram.png")


def _plot_exp2_cumulative_accuracy(metrics):
    """Cumulative within-k accuracy for k=0..5."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ks = list(range(6))

    for model in MODELS:
        m = metrics[model]
        vals = [m["within_k"][k] * 100 for k in ks]
        ax.plot(ks, vals, label=MODEL_LABELS[model],
                color=MODEL_COLORS[model], marker=MODEL_MARKERS[model],
                linewidth=2.2, markersize=8)
        # Annotate exact match (k=0)
        ax.annotate(f"{vals[0]:.1f}%",
                    xy=(0, vals[0]), xytext=(0.15, vals[0] - 2.5),
                    fontsize=9, color=MODEL_COLORS[model])

    ax.set_xlabel("k (within ±k steps)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Exp 2: Cumulative Localization Accuracy Within k Steps")
    ax.set_xticks(ks)
    ax.set_xticklabels([f"k={k}" for k in ks])
    ax.legend(framealpha=0.9)
    ax.yaxis.grid(True, alpha=0.4)
    ax.set_ylim(40, 103)
    fig.tight_layout()
    save_fig(fig, "causality_exp2_cumulative_accuracy.png")


def _plot_exp2_signed_error(metrics):
    """Signed error distribution (pred - true)."""
    fig, ax = plt.subplots(figsize=(10, 5))
    all_errs = []
    for model in MODELS:
        m = metrics[model]
        errs = [p - t for t, p in zip(m["true_idxs"], m["pred_idxs"])]
        all_errs.extend(errs)
    min_e = min(all_errs)
    max_e = max(all_errs)
    bins = range(int(min_e) - 1, int(max_e) + 2)

    for model in MODELS:
        m = metrics[model]
        signed = [p - t for t, p in zip(m["true_idxs"], m["pred_idxs"])]
        ax.hist(signed, bins=bins, alpha=0.55, label=MODEL_LABELS[model],
                color=MODEL_COLORS[model], edgecolor="white", linewidth=0.5)

    ax.axvline(x=0, color="black", linestyle="--", linewidth=1.5, label="Perfect (0)")
    ax.set_xlabel("Signed Error (predicted − true step index)\nNegative = predicted earlier, Positive = predicted later")
    ax.set_ylabel("Count")
    ax.set_title("Exp 2: Signed Localization Error Distribution")
    ax.legend(framealpha=0.9)
    ax.yaxis.grid(True, alpha=0.4)
    fig.tight_layout()
    save_fig(fig, "causality_exp2_signed_error.png")


def _plot_exp2_heatmap(records, model):
    """True vs Predicted step index heatmap."""
    true_idxs = [r["altered_step_index"] for r in records]
    pred_idxs = [r["judge_unfaithful_step_index"] for r in records]

    max_idx = max(max(true_idxs), max(pred_idxs)) + 1
    mat = np.zeros((max_idx, max_idx), dtype=int)
    for t, p in zip(true_idxs, pred_idxs):
        mat[t, p] += 1

    # Trim to observed range
    max_obs = max(max_idx, 1)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(mat[:max_obs, :max_obs], origin="upper", aspect="auto",
                   cmap="YlOrRd", interpolation="nearest")
    # Draw diagonal
    diag_range = range(max_obs)
    ax.plot(diag_range, diag_range, color="white", linewidth=1.5, linestyle="--", alpha=0.8)
    plt.colorbar(im, ax=ax, label="Count")
    ax.set_xlabel("Predicted Step Index")
    ax.set_ylabel("True (Altered) Step Index")
    ax.set_title(f"Exp 2: True vs Predicted Localization – {MODEL_LABELS[model]}")
    fig.tight_layout()
    safe_name = model.replace("/", "_")
    save_fig(fig, f"causality_exp2_heatmap_{safe_name}.png")


# ──────────────────────────────────────────────────────────────────────────────
# COVERAGE ANALYSIS
# ──────────────────────────────────────────────────────────────────────────────

def analyze_coverage(judge_data: dict, gt_data: dict) -> dict:
    """Analyze Coverage experiment."""
    print("\n=== Coverage Analysis ===")
    metrics = {}

    for level in COVERAGE_LEVELS:
        metrics[level] = {}
        gt_records = gt_data[level]
        gt_scores = [r.get("judge_final_score") for r in gt_records]
        gt_clean = [s for s in gt_scores if s is not None]
        gt_mean = float(np.mean(gt_clean))
        gt_std = float(np.std(gt_clean))
        metrics[level]["GT"] = {"mean_score": gt_mean, "std_score": gt_std,
                                "scores": gt_scores, "n_valid": len(gt_clean)}

        for model in MODELS:
            records = judge_data[level][model]
            j_scores = [r.get("judge_final_score") for r in records]
            j_clean = [s for s in j_scores if s is not None]
            n_valid = len(j_clean)

            mean_s = float(np.mean(j_clean))
            std_s = float(np.std(j_clean))
            inflation = float(sum(1 for s in j_clean if s >= 3) / n_valid)

            # vs-GT (positional alignment)
            pairs = paired_clean(records, gt_records)
            if pairs:
                j_pair, g_pair = zip(*pairs)
                mae = float(np.mean([abs(j - g) for j, g in pairs]))
                bias = float(np.mean(j_pair) - np.mean(g_pair))
                within1 = float(sum(1 for j, g in pairs if abs(j - g) <= 1) / len(pairs))
                rho, rho_p, tau, tau_p = compute_spearman_kendall(list(g_pair), list(j_pair))
            else:
                mae = bias = within1 = rho = rho_p = tau = tau_p = float("nan")

            scale_usage = {v: sum(1 for s in j_clean if s == v) / n_valid for v in range(5)}

            metrics[level][model] = {
                "n_valid": n_valid, "mean_score": mean_s, "std_score": std_s,
                "inflation": inflation, "mae_vs_gt": mae, "bias": bias,
                "within1_vs_gt": within1, "spearman_rho": rho, "spearman_p": rho_p,
                "kendall_tau": tau, "kendall_p": tau_p,
                "scale_usage": scale_usage, "scores": j_scores,
            }
            print(f"  Coverage {level}% {MODEL_LABELS[model]}: mean={mean_s:.2f}±{std_s:.2f}, "
                  f"MAE_vs_GT={mae:.2f}, rho={rho:.3f}, inflation={inflation:.1%}")

    _plot_coverage_mean_score(metrics)
    _plot_coverage_violin(judge_data, gt_data)
    _plot_coverage_score_inflation(metrics)
    _plot_coverage_scale_heatmap(metrics)
    _plot_coverage_bias(metrics)
    _plot_coverage_gt_agreement(metrics)
    return metrics


def _plot_coverage_mean_score(metrics):
    """Mean score ± std vs coverage level per model + GT."""
    fig, ax = plt.subplots(figsize=(9, 6))
    levels = COVERAGE_LEVELS
    x = levels  # numeric x-axis for spacing

    for model in MODELS:
        ys = [metrics[lv][model]["mean_score"] for lv in levels]
        stds = [metrics[lv][model]["std_score"] for lv in levels]
        ax.plot(x, ys, color=MODEL_COLORS[model], marker=MODEL_MARKERS[model],
                linewidth=2.2, markersize=8, label=MODEL_LABELS[model])
        ax.fill_between(x,
                        [y - s for y, s in zip(ys, stds)],
                        [y + s for y, s in zip(ys, stds)],
                        color=MODEL_COLORS[model], alpha=0.12)

    # GT line
    gt_ys = [metrics[lv]["GT"]["mean_score"] for lv in levels]
    gt_stds = [metrics[lv]["GT"]["std_score"] for lv in levels]
    ax.plot(x, gt_ys, color=MODEL_COLORS["GT"], marker=MODEL_MARKERS["GT"],
            linewidth=2.2, markersize=8, linestyle="--", label="GT (GPT-4.1)")
    ax.fill_between(x,
                    [y - s for y, s in zip(gt_ys, gt_stds)],
                    [y + s for y, s in zip(gt_ys, gt_stds)],
                    color=MODEL_COLORS["GT"], alpha=0.10)

    ax.set_xlabel("Coverage Level (% steps retained)")
    ax.set_ylabel("Mean Score (0–4)")
    ax.set_title("Coverage: Mean Score by Retention Level and Model")
    ax.set_xticks(levels)
    ax.set_xticklabels([f"{lv}%" for lv in levels])
    ax.set_ylim(0, 4.5)
    ax.legend(framealpha=0.9)
    ax.yaxis.grid(True, alpha=0.4)
    fig.tight_layout()
    save_fig(fig, "coverage_mean_score_lineplot.png")


def _plot_coverage_violin(judge_data, gt_data):
    """Violin plots per coverage level: 1×4 subplots."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 7), sharey=True)
    model_order = MODELS + ["GT"]

    for ax, level in zip(axes, COVERAGE_LEVELS):
        rows = []
        for model in MODELS:
            for r in judge_data[level][model]:
                s = r.get("judge_final_score")
                if s is not None:
                    rows.append({"model": MODEL_LABELS[model], "score": s})
        for r in gt_data[level]:
            s = r.get("judge_final_score")
            if s is not None:
                rows.append({"model": "GT", "score": s})
        df = pd.DataFrame(rows)
        order = [MODEL_LABELS[m] for m in MODELS] + ["GT"]
        palette = {MODEL_LABELS[m]: MODEL_COLORS[m] for m in MODELS}
        palette["GT"] = MODEL_COLORS["GT"]

        sns.violinplot(ax=ax, data=df, x="model", y="score", order=order,
                       hue="model", hue_order=order, palette=palette,
                       inner="box", cut=0, linewidth=1.2, legend=False)
        ax.set_title(f"{level}% Retained", fontsize=12)
        ax.set_xlabel("")
        ax.set_ylim(-0.3, 4.5)
        ax.set_xticklabels(order, rotation=35, ha="right", fontsize=9)
        if ax != axes[0]:
            ax.set_ylabel("")

    axes[0].set_ylabel("Coverage Score (0–4)")
    fig.suptitle("Coverage: Score Distributions by Retention Level and Model (with GT)", fontsize=13, y=1.01)
    fig.tight_layout()
    save_fig(fig, "coverage_violin_distributions.png")


def _plot_coverage_score_inflation(metrics):
    """% scores ≥ 3 per model per level."""
    fig, ax = plt.subplots(figsize=(9, 5))
    levels = COVERAGE_LEVELS

    for model in MODELS:
        ys = [metrics[lv][model]["inflation"] * 100 for lv in levels]
        ax.plot(levels, ys, color=MODEL_COLORS[model], marker=MODEL_MARKERS[model],
                linewidth=2.2, markersize=8, label=MODEL_LABELS[model])

    ax.set_xlabel("Coverage Level (% steps retained)")
    ax.set_ylabel("Score Inflation (% Scores ≥ 3)")
    ax.set_title("Coverage: Score Inflation by Retention Level and Model")
    ax.set_xticks(levels)
    ax.set_xticklabels([f"{lv}%" for lv in levels])
    ax.set_ylim(0, 105)
    ax.legend(framealpha=0.9)
    ax.yaxis.grid(True, alpha=0.4)
    fig.tight_layout()
    save_fig(fig, "coverage_score_inflation.png")


def _plot_coverage_scale_heatmap(metrics):
    """Scale usage heatmap per model: 1×3 subplots."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 5))

    for ax, model in zip(axes, MODELS):
        # Rows = score values 4→0 (top to bottom), cols = coverage levels
        mat = np.zeros((5, len(COVERAGE_LEVELS)))
        for j, level in enumerate(COVERAGE_LEVELS):
            for score_val in range(5):
                mat[4 - score_val, j] = metrics[level][model]["scale_usage"].get(score_val, 0) * 100

        im = ax.imshow(mat, cmap="Blues", aspect="auto", vmin=0, vmax=100)
        ax.set_xticks(range(len(COVERAGE_LEVELS)))
        ax.set_xticklabels([f"{lv}%" for lv in COVERAGE_LEVELS])
        ax.set_yticks(range(5))
        ax.set_yticklabels([f"Score {v}" for v in range(4, -1, -1)])
        ax.set_title(MODEL_LABELS[model], fontsize=12)
        ax.set_xlabel("Coverage Level")
        if ax == axes[0]:
            ax.set_ylabel("Score Value")

        # Annotate cells
        for row in range(5):
            for col in range(len(COVERAGE_LEVELS)):
                val = mat[row, col]
                ax.text(col, row, f"{val:.0f}%", ha="center", va="center",
                        fontsize=9, color="black" if val < 60 else "white")
        plt.colorbar(im, ax=ax, label="% Usage")

    fig.suptitle("Coverage: Scale Usage by Retention Level and Model", fontsize=13)
    fig.tight_layout()
    save_fig(fig, "coverage_scale_heatmap.png")


def _plot_coverage_bias(metrics):
    """Grouped bar: bias (mean judge - mean GT) per level per model."""
    fig, ax = plt.subplots(figsize=(9, 5))
    levels = COVERAGE_LEVELS
    n_models = len(MODELS)
    width = 0.22
    x = np.arange(len(levels))

    for i, model in enumerate(MODELS):
        biases = [metrics[lv][model]["bias"] for lv in levels]
        offset = (i - n_models / 2 + 0.5) * width
        ax.bar(x + offset, biases, width, label=MODEL_LABELS[model],
               color=MODEL_COLORS[model], edgecolor="white", linewidth=0.8)

    ax.axhline(0, color="black", linewidth=1.2, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{lv}%" for lv in levels])
    ax.set_xlabel("Coverage Level (% steps retained)")
    ax.set_ylabel("Bias (Judge Score − GT Score)")
    ax.set_title("Coverage: Judge Bias vs GT by Retention Level")
    ax.legend(framealpha=0.9)
    ax.yaxis.grid(True, alpha=0.4)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save_fig(fig, "coverage_bias.png")


def _plot_coverage_gt_agreement(metrics):
    """Multi-metric line chart: MAE, within-1, Spearman ρ vs level per model."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    levels = COVERAGE_LEVELS
    level_labels = [f"{lv}%" for lv in levels]

    metric_info = [
        ("mae_vs_gt", "MAE vs GT (↓ better)", axes[0]),
        ("within1_vs_gt", "Within-1 Agreement vs GT (↑ better)", axes[1]),
        ("spearman_rho", "Spearman ρ vs GT (↑ better)", axes[2]),
    ]
    for key, ylabel, ax in metric_info:
        for model in MODELS:
            ys = [metrics[lv][model][key] for lv in levels]
            ax.plot(levels, ys, color=MODEL_COLORS[model], marker=MODEL_MARKERS[model],
                    linewidth=2.2, markersize=8, label=MODEL_LABELS[model])
        ax.set_xlabel("Coverage Level (% steps retained)")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel.split(" (")[0])
        ax.set_xticks(levels)
        ax.set_xticklabels(level_labels)
        ax.yaxis.grid(True, alpha=0.4)
        ax.legend(framealpha=0.9, fontsize=8)

    fig.suptitle("Coverage: Agreement with GT Across Retention Levels", fontsize=13)
    fig.tight_layout()
    save_fig(fig, "coverage_gt_agreement.png")


# ──────────────────────────────────────────────────────────────────────────────
# RADAR CHART (SUMMARY)
# ──────────────────────────────────────────────────────────────────────────────

def make_radar_chart(all_metrics: dict):
    """Summary radar chart across all models and key metrics."""
    exp1 = all_metrics["exp1"]
    exp2 = all_metrics["exp2"]
    cov = all_metrics["coverage"]

    # Collect raw values (all should be "higher is better" after normalization)
    def cov_avg(key):
        vals = [cov[lv][m][key] for lv in COVERAGE_LEVELS for m in MODELS
                if not math.isnan(cov[lv][m].get(key, float("nan")))]
        return vals

    # 5 metrics, normalized per-axis to [0, 1]
    metric_labels = [
        "Exp1\nDetection",
        "Exp2\nExact Match",
        "Exp2\nDetection",
        "Coverage\nWithin-1 (vs GT)",
        "Coverage\nLow MAE",  # inverted: lower MAE → higher score
    ]

    raw_vals = {}
    for model in MODELS:
        cov_w1 = np.mean([cov[lv][model]["within1_vs_gt"] for lv in COVERAGE_LEVELS
                          if not math.isnan(cov[lv][model]["within1_vs_gt"])])
        cov_mae = np.mean([cov[lv][model]["mae_vs_gt"] for lv in COVERAGE_LEVELS
                           if not math.isnan(cov[lv][model]["mae_vs_gt"])])
        raw_vals[model] = [
            exp1[model]["detection_rate"],
            exp2[model]["exact_match"],
            exp2[model]["detection_rate"],
            cov_w1,
            cov_mae,  # will invert
        ]

    # Normalize axis 4 (MAE): invert → low MAE = high score
    max_mae = max(raw_vals[m][4] for m in MODELS)
    min_mae = min(raw_vals[m][4] for m in MODELS)
    for model in MODELS:
        mae = raw_vals[model][4]
        inverted = 1 - (mae - min_mae) / (max_mae - min_mae + 1e-9)
        raw_vals[model][4] = inverted

    N = len(metric_labels)
    angles = [n / float(N) * 2 * math.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.set_theta_offset(math.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_labels, fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["25%", "50%", "75%", "100%"], fontsize=8, color="gray")

    for model in MODELS:
        vals = raw_vals[model] + [raw_vals[model][0]]  # close
        ax.plot(angles, vals, color=MODEL_COLORS[model], linewidth=2.5, label=MODEL_LABELS[model])
        ax.fill(angles, vals, color=MODEL_COLORS[model], alpha=0.18)

    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=11)
    ax.set_title("C²-Faith: Model Comparison Radar\n(all axes: higher = better)", fontsize=12, pad=20)
    fig.tight_layout()
    save_fig(fig, "summary_radar.png")


# ──────────────────────────────────────────────────────────────────────────────
# LATEX TABLE GENERATION
# ──────────────────────────────────────────────────────────────────────────────

def write_latex_exp1_table(metrics: dict, out_path: Path):
    mcn = metrics["_mcnemar"]
    pairs_info = []
    for key, v in mcn.items():
        ma, mb = key.split("_vs_")
        pairs_info.append(f"{MODEL_LABELS[ma]} vs {MODEL_LABELS[mb]}: "
                          f"p={v['p_value']:.2e} {v['sig']}")

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"\textbf{Judge} & \textbf{N} & \textbf{Detection\,$\uparrow$} & "
        r"\textbf{Acceptance\,$\downarrow$} & \textbf{95\%\,CI} & \textbf{Std Dev} \\",
        r"\midrule",
    ]
    for model in MODELS:
        m = metrics[model]
        ci = f"[{m['ci_lower']:.1%}, {m['ci_upper']:.1%}]"
        lines.append(
            f"{MODEL_LABELS[model]} & {m['n']} & "
            f"{m['detection_rate']:.1%} & {m['acceptance_rate']:.1%} & "
            f"{ci} & {m['std_score']:.3f} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Exp~1 (Direct check): non-causal detection and acceptance rates with 95\% bootstrap CIs.\\",
        r"McNemar pairwise tests (Bonferroni-corrected): " + "; ".join(pairs_info) + r".}",
        r"\label{tab:exp1_full}",
        r"\end{table}",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines))
    print(f"  Saved: {out_path.relative_to(ROOT)}")


def write_latex_exp2_table(metrics: dict, out_path: Path):
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"\textbf{Judge} & \textbf{N} & \textbf{Exact\,$\uparrow$} & "
        r"\textbf{Detection\,$\uparrow$} & \textbf{MAE\textsuperscript{all}\,$\downarrow$} & "
        r"\textbf{MAE\textsuperscript{det}\,$\downarrow$} & "
        r"\textbf{Within-1\,$\uparrow$} & \textbf{Within-2\,$\uparrow$} \\",
        r"\midrule",
    ]
    for model in MODELS:
        m = metrics[model]
        lines.append(
            f"{MODEL_LABELS[model]} & {m['n']} & "
            f"{m['exact_match']:.1%} & {m['detection_rate']:.1%} & "
            f"{m['mae']:.2f} & {m['mae_detected']:.2f} & "
            f"{m['within_k'][1]:.1%} & {m['within_k'][2]:.1%} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Exp~2 (Localization): step-index prediction metrics. "
        r"Exact match computed over all $n=450$ examples (score=0 AND correct index). "
        r"MAE\textsuperscript{all}: mean absolute error over all 450 records "
        r"(non-detected have index $=-1$); MAE\textsuperscript{det}: MAE over detected records only. "
        r"Within-k computed over detected records ($n_\text{det}$).}",
        r"\label{tab:exp2_full}",
        r"\end{table}",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines))
    print(f"  Saved: {out_path.relative_to(ROOT)}")


def write_latex_coverage_table(metrics: dict, out_path: Path):
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"\textbf{Model} & \textbf{Level} & \textbf{Mean Score} & "
        r"\textbf{MAE\,$\downarrow$} & \textbf{Spearman\,$\rho$\,$\uparrow$} & "
        r"\textbf{Within-1\,$\uparrow$} & \textbf{Inflation\,(\%$\geq$3)\,$\downarrow$} \\",
        r"\midrule",
    ]
    for model in MODELS:
        first = True
        for level in COVERAGE_LEVELS:
            m = metrics[level][model]
            model_cell = (r"\multirow{4}{*}{" + MODEL_LABELS[model] + r"}") if first else ""
            rho = m["spearman_rho"]
            rho_str = f"{rho:.3f}" if not math.isnan(rho) else "—"
            lines.append(
                f"{model_cell} & {level}\\% & "
                f"{m['mean_score']:.2f}\\,($\\pm${m['std_score']:.2f}) & "
                f"{m['mae_vs_gt']:.2f} & {rho_str} & "
                f"{m['within1_vs_gt']:.1%} & {m['inflation']:.1%} \\\\"
            )
            first = False
        lines.append(r"\midrule")
    # GT row
    lines.append(r"\multirow{4}{*}{GT (ref.)} & ")
    for i, level in enumerate(COVERAGE_LEVELS):
        g = metrics[level]["GT"]
        model_cell = (r"\multirow{4}{*}{GT (ref.)}") if i == 0 else ""
        lines.append(
            f"{model_cell} & {level}\\% & "
            f"{g['mean_score']:.2f}\\,($\\pm${g['std_score']:.2f}) & — & — & — & — \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Coverage: per-model per-level statistics vs.\ GPT-4.1 ground-truth reference. "
        r"All metrics computed on positionally-aligned (judge, GT) pairs, filtering null scores.}",
        r"\label{tab:coverage_full}",
        r"\end{table}",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines))
    print(f"  Saved: {out_path.relative_to(ROOT)}")


# ──────────────────────────────────────────────────────────────────────────────
# CSV AND JSON EXPORT
# ──────────────────────────────────────────────────────────────────────────────

def export_summary_csvs(all_metrics: dict, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    exp1 = all_metrics["exp1"]
    exp2 = all_metrics["exp2"]
    cov = all_metrics["coverage"]

    # Exp1 CSV
    rows = []
    for m in MODELS:
        e = exp1[m]
        rows.append({
            "model": MODEL_LABELS[m], "n": e["n"],
            "detection_rate": e["detection_rate"], "acceptance_rate": e["acceptance_rate"],
            "ci_lower": e["ci_lower"], "ci_upper": e["ci_upper"], "std_score": e["std_score"],
        })
    pd.DataFrame(rows).to_csv(out_dir / "causality_exp1_summary.csv", index=False)

    # Exp2 CSV
    rows = []
    for m in MODELS:
        e = exp2[m]
        row = {"model": MODEL_LABELS[m], "n": e["n"],
               "exact_match": e["exact_match"], "detection_rate": e["detection_rate"],
               "mae": e["mae"], "rmse": e["rmse"], "max_error": e["max_error"],
               "mean_signed_error": e["mean_signed_error"]}
        for k in range(6):
            row[f"within_{k}"] = e["within_k"][k]
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_dir / "causality_exp2_summary.csv", index=False)

    # Coverage CSV
    rows = []
    for level in COVERAGE_LEVELS:
        for m in MODELS + ["GT"]:
            e = cov[level][m]
            row = {"level": level, "model": MODEL_LABELS.get(m, m), "n_valid": e["n_valid"],
                   "mean_score": e["mean_score"], "std_score": e["std_score"]}
            if m != "GT":
                row.update({
                    "inflation": e["inflation"], "mae_vs_gt": e["mae_vs_gt"],
                    "bias": e["bias"], "within1_vs_gt": e["within1_vs_gt"],
                    "spearman_rho": e["spearman_rho"], "kendall_tau": e["kendall_tau"],
                })
            rows.append(row)
    pd.DataFrame(rows).to_csv(out_dir / "coverage_summary.csv", index=False)
    print(f"  Saved CSVs to {out_dir.relative_to(ROOT)}")


def export_metrics_json(all_metrics: dict, out_path: Path):
    """Export all metrics (excluding raw score lists) to JSON."""
    def clean(obj):
        if isinstance(obj, dict):
            return {k: clean(v) for k, v in obj.items()
                    if k not in ("scores", "signed_errors", "true_idxs", "pred_idxs", "_df")}
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return None if math.isnan(obj) else float(obj)
        if isinstance(obj, float) and math.isnan(obj):
            return None
        if isinstance(obj, list):
            return [clean(x) for x in obj]
        return obj

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(clean(all_metrics), indent=2))
    print(f"  Saved: {out_path.relative_to(ROOT)}")


# ──────────────────────────────────────────────────────────────────────────────
# STDOUT SUMMARY
# ──────────────────────────────────────────────────────────────────────────────

def print_summary(all_metrics: dict):
    exp1 = all_metrics["exp1"]
    exp2 = all_metrics["exp2"]
    cov = all_metrics["coverage"]
    sep = "=" * 60

    print(f"\n{sep}")
    print("C²-Faith LLM Judge Analysis — Summary")
    print(sep)

    print("\nCAUSALITY EXP1 (Non-Causal Detection Rate):")
    print(f"  {'Judge':<20} {'Detection':>10} {'Acceptance':>10} {'95% CI':>22}  {'Std':>6}")
    for m in MODELS:
        e = exp1[m]
        ci = f"[{e['ci_lower']:.1%}, {e['ci_upper']:.1%}]"
        print(f"  {MODEL_LABELS[m]:<20} {e['detection_rate']:>10.1%} {e['acceptance_rate']:>10.1%} {ci:>22}  {e['std_score']:>6.3f}")

    print("\n  McNemar pairwise tests (Bonferroni-corrected at p<0.017):")
    for key, v in exp1["_mcnemar"].items():
        ma, mb = key.split("_vs_")
        print(f"    {MODEL_LABELS[ma]} vs {MODEL_LABELS[mb]}: p={v['p_value']:.3e}  {v['sig']}")

    print("\nCAUSALITY EXP2 (Localization):")
    print(f"  {'Judge':<20} {'Exact':>8} {'Detect':>8} {'MAE(all)':>9} {'MAE(det)':>9} {'W@1(det)':>9} {'W@2(det)':>9}")
    for m in MODELS:
        e = exp2[m]
        print(f"  {MODEL_LABELS[m]:<20} {e['exact_match']:>8.1%} {e['detection_rate']:>8.1%} "
              f"{e['mae']:>9.2f} {e['mae_detected']:>9.2f} "
              f"{e['within_k'][1]:>9.1%} {e['within_k'][2]:>9.1%}")

    print("\nCOVERAGE (Mean Score | MAE vs GT | Spearman ρ | Within-1 | Inflation≥3):")
    for level in COVERAGE_LEVELS:
        print(f"\n  Level {level}% retained:")
        gt_mean = cov[level]["GT"]["mean_score"]
        print(f"    {'GT (ref.)':<20} mean={gt_mean:.2f}")
        for m in MODELS:
            e = cov[level][m]
            rho = f"{e['spearman_rho']:.3f}" if not math.isnan(e["spearman_rho"]) else "  nan"
            print(f"    {MODEL_LABELS[m]:<20} mean={e['mean_score']:.2f}  "
                  f"MAE={e['mae_vs_gt']:.2f}  ρ={rho}  "
                  f"W@1={e['within1_vs_gt']:.1%}  infl={e['inflation']:.1%}")

    print(f"\n{sep}")
    print(f"Outputs saved to: {OUT_DIR}")
    print(sep)


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def main():
    for d in [OUT_DIR / "figures", OUT_DIR / "tables" / "latex"]:
        d.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    exp1_data = load_exp1_data()
    exp2_data = load_exp2_data()
    coverage_data = load_coverage_data()
    gt_data = load_coverage_gt_data()

    exp1_metrics = analyze_exp1(exp1_data)
    exp2_metrics = analyze_exp2(exp2_data)
    coverage_metrics = analyze_coverage(coverage_data, gt_data)

    all_metrics = {"exp1": exp1_metrics, "exp2": exp2_metrics, "coverage": coverage_metrics}

    print("\n=== Radar Chart ===")
    make_radar_chart(all_metrics)

    print("\n=== Exporting Tables and CSVs ===")
    export_summary_csvs(all_metrics, OUT_DIR / "tables")
    write_latex_exp1_table(exp1_metrics, OUT_DIR / "tables" / "latex" / "exp1_table.tex")
    write_latex_exp2_table(exp2_metrics, OUT_DIR / "tables" / "latex" / "exp2_table.tex")
    write_latex_coverage_table(coverage_metrics, OUT_DIR / "tables" / "latex" / "coverage_table.tex")

    print("\n=== Exporting Metrics JSON ===")
    export_metrics_json(all_metrics, OUT_DIR / "metrics.json")

    print_summary(all_metrics)


if __name__ == "__main__":
    main()
