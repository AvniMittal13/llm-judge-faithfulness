#!/usr/bin/env python3
"""
Ablation analysis: What linguistic/structural features in negated steps
predict correct vs incorrect judge predictions?

Focus: o4-mini on Exp1 (binary detection) and Exp2 (localization).
Cross-model comparison for shared easy/hard examples.

Analyses:
1. TF-IDF differential terms (correct vs incorrect predictions)
2. Structural features (step length, position, math-symbol density, edit distance)
3. Judge reasoning phrase analysis (what language appears in correct vs wrong)
4. Cross-model agreement on hard/easy examples
5. Visualisations: word clouds, feature distributions, heatmaps
"""

import json, re, os, textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from difflib import SequenceMatcher

OUT_DIR = "ablation_output"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(f"{OUT_DIR}/figures", exist_ok=True)

sns.set_theme(style="whitegrid", font_scale=1.1)
plt.rcParams["figure.dpi"] = 150

# ============================================================
# 1. Load data
# ============================================================
def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]

MODELS = ["o4-mini", "gpt-4.1", "DeepSeek-V3.1"]
exp1, exp2 = {}, {}
for m in MODELS:
    exp1[m] = load_jsonl(f"causality_judge_outputs/faithfulness_causality_{m}_exp1_judged.jsonl")
    exp2[m] = load_jsonl(f"causality_judge_outputs/faithfulness_causality_{m}_exp2_judged.jsonl")

# ============================================================
# 2. Feature extraction helpers
# ============================================================
def math_symbol_density(text):
    """Fraction of characters that are math-related."""
    math_chars = set("0123456789+-*/=^(){}[]<>\\$")
    if len(text) == 0:
        return 0
    return sum(1 for c in text if c in math_chars) / len(text)

def edit_similarity(original, negated):
    """SequenceMatcher ratio between original and negated step."""
    return SequenceMatcher(None, original, negated).ratio()

def word_count(text):
    return len(text.split())

def extract_ngrams(text, n=2):
    """Extract word n-grams from text."""
    words = re.findall(r"[a-zA-Z]+", text.lower())
    return [" ".join(words[i:i+n]) for i in range(len(words)-n+1)]

# ============================================================
# 3. Build DataFrames for o4-mini
# ============================================================
def build_exp1_df(data, model_name):
    rows = []
    for d in data:
        correct = (d["judge_final_score"] == 0)  # GT is always 0
        neg = d["negated_step"]
        orig = d["original_step"]
        rows.append({
            "id": d["id"],
            "model": model_name,
            "correct": correct,
            "negated_step": neg,
            "original_step": orig,
            "question": d["question"],
            "step_index": d["altered_step_index"],
            "chain_length": len(d["original_cot"]),
            "relative_position": d["altered_step_index"] / max(len(d["original_cot"]), 1),
            "negated_len_chars": len(neg),
            "negated_word_count": word_count(neg),
            "original_word_count": word_count(orig),
            "math_density": math_symbol_density(neg),
            "edit_similarity": edit_similarity(orig, neg),
            "judge_reasoning": d.get("judge_reasoning", ""),
            "judge_score": d["judge_final_score"],
        })
    return pd.DataFrame(rows)

def build_exp2_df(data, model_name):
    rows = []
    for d in data:
        pred = d.get("judge_unfaithful_step_index", -1)
        if pred is None:
            pred = -1
        gt = d["altered_step_index"]
        exact = (pred == gt)
        detected = (pred != -1)
        neg = d["negated_step"]
        orig = d["original_step"]
        rows.append({
            "id": d["id"],
            "model": model_name,
            "exact_match": exact,
            "detected": detected,
            "pred_index": pred,
            "gt_index": gt,
            "error": pred - gt if detected else None,
            "abs_error": abs(pred - gt) if detected else None,
            "negated_step": neg,
            "original_step": orig,
            "question": d["question"],
            "chain_length": len(d["original_cot"]),
            "relative_position": gt / max(len(d["original_cot"]), 1),
            "negated_len_chars": len(neg),
            "negated_word_count": word_count(neg),
            "math_density": math_symbol_density(neg),
            "edit_similarity": edit_similarity(orig, neg),
            "judge_reasoning": d.get("judge_reasoning", ""),
        })
    return pd.DataFrame(rows)

print("Building DataFrames...")
df1_o4 = build_exp1_df(exp1["o4-mini"], "o4-mini")
df2_o4 = build_exp2_df(exp2["o4-mini"], "o4-mini")

# All models for cross-model analysis
df1_all = pd.concat([build_exp1_df(exp1[m], m) for m in MODELS], ignore_index=True)
df2_all = pd.concat([build_exp2_df(exp2[m], m) for m in MODELS], ignore_index=True)

print(f"Exp1 o4-mini: {len(df1_o4)} rows, {df1_o4['correct'].sum()} correct, {(~df1_o4['correct']).sum()} wrong")
print(f"Exp2 o4-mini: {len(df2_o4)} rows, {df2_o4['exact_match'].sum()} exact, {df2_o4['detected'].sum()} detected")

# ============================================================
# 4. ANALYSIS A: Structural feature comparison (o4-mini)
# ============================================================
print("\n=== Analysis A: Structural features (o4-mini Exp1) ===")
features = ["negated_word_count", "math_density", "edit_similarity",
            "relative_position", "chain_length", "negated_len_chars"]

stats_rows = []
for feat in features:
    c = df1_o4.loc[df1_o4["correct"], feat]
    w = df1_o4.loc[~df1_o4["correct"], feat]
    stats_rows.append({
        "Feature": feat,
        "Correct (mean)": f"{c.mean():.3f}",
        "Wrong (mean)": f"{w.mean():.3f}",
        "Correct (std)": f"{c.std():.3f}",
        "Wrong (std)": f"{w.std():.3f}",
        "Diff": f"{c.mean() - w.mean():.3f}",
    })
stats_df = pd.DataFrame(stats_rows)
print(stats_df.to_string(index=False))
stats_df.to_csv(f"{OUT_DIR}/exp1_structural_features.csv", index=False)

# --- Figure 1: Structural feature distributions ---
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for i, feat in enumerate(features):
    ax = axes[i//3][i%3]
    for label, grp in df1_o4.groupby("correct"):
        ax.hist(grp[feat], bins=25, alpha=0.6,
                label="Correct" if label else "Wrong", density=True)
    ax.set_title(feat.replace("_", " ").title())
    ax.legend()
plt.suptitle("Exp 1 (o4-mini): Feature Distributions by Prediction Correctness", fontsize=14)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/figures/exp1_feature_distributions.png", bbox_inches="tight")
plt.close()

# Same for Exp2
print("\n=== Analysis A: Structural features (o4-mini Exp2) ===")
stats_rows2 = []
for feat in features:
    c = df2_o4.loc[df2_o4["exact_match"], feat]
    w = df2_o4.loc[~df2_o4["exact_match"], feat]
    stats_rows2.append({
        "Feature": feat,
        "Exact (mean)": f"{c.mean():.3f}",
        "Non-exact (mean)": f"{w.mean():.3f}",
        "Diff": f"{c.mean() - w.mean():.3f}",
    })
stats_df2 = pd.DataFrame(stats_rows2)
print(stats_df2.to_string(index=False))
stats_df2.to_csv(f"{OUT_DIR}/exp2_structural_features.csv", index=False)

# --- Figure 2: Exp2 features ---
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
for i, feat in enumerate(features):
    ax = axes[i//3][i%3]
    for label, grp in df2_o4.groupby("exact_match"):
        ax.hist(grp[feat], bins=25, alpha=0.6,
                label="Exact match" if label else "Non-exact", density=True)
    ax.set_title(feat.replace("_", " ").title())
    ax.legend()
plt.suptitle("Exp 2 (o4-mini): Feature Distributions by Localization Accuracy", fontsize=14)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/figures/exp2_feature_distributions.png", bbox_inches="tight")
plt.close()

# ============================================================
# 5. ANALYSIS B: TF-IDF differential terms in negated steps
# ============================================================
print("\n=== Analysis B: TF-IDF differential terms (negated steps, o4-mini Exp1) ===")

correct_texts = df1_o4.loc[df1_o4["correct"], "negated_step"].tolist()
wrong_texts = df1_o4.loc[~df1_o4["correct"], "negated_step"].tolist()

# Aggregate into two "documents" for differential TF-IDF
tfidf = TfidfVectorizer(max_features=500, stop_words="english",
                        ngram_range=(1, 2), min_df=2)
all_texts = correct_texts + wrong_texts
labels = ["correct"] * len(correct_texts) + ["wrong"] * len(wrong_texts)

tfidf_matrix = tfidf.fit_transform(all_texts)
feature_names = tfidf.get_feature_names_out()

# Mean TF-IDF per group
correct_mask = np.array([l == "correct" for l in labels])
wrong_mask = ~correct_mask
mean_correct = np.asarray(tfidf_matrix[correct_mask].mean(axis=0)).flatten()
mean_wrong = np.asarray(tfidf_matrix[wrong_mask].mean(axis=0)).flatten()

diff = mean_wrong - mean_correct  # positive = more associated with WRONG predictions

# Top terms associated with wrong vs correct
top_wrong_idx = diff.argsort()[-20:][::-1]
top_correct_idx = diff.argsort()[:20]

print("\nTop 20 terms MORE associated with WRONG predictions (judge fooled):")
for i in top_wrong_idx:
    print(f"  {feature_names[i]:30s}  diff={diff[i]:+.4f}  (wrong={mean_wrong[i]:.4f}, correct={mean_correct[i]:.4f})")

print("\nTop 20 terms MORE associated with CORRECT predictions (judge caught it):")
for i in top_correct_idx:
    print(f"  {feature_names[i]:30s}  diff={diff[i]:+.4f}  (wrong={mean_wrong[i]:.4f}, correct={mean_correct[i]:.4f})")

# --- Figure 3: Differential TF-IDF bar chart ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

top_n = 15
# Terms that fool the judge
idx_w = diff.argsort()[-top_n:]
ax1.barh(range(top_n), diff[idx_w], color="salmon")
ax1.set_yticks(range(top_n))
ax1.set_yticklabels([feature_names[i] for i in idx_w])
ax1.set_xlabel("TF-IDF difference (wrong - correct)")
ax1.set_title("Terms that FOOL the judge\n(higher in wrongly accepted steps)")

# Terms the judge catches
idx_c = diff.argsort()[:top_n]
ax2.barh(range(top_n), -diff[idx_c], color="mediumseagreen")
ax2.set_yticks(range(top_n))
ax2.set_yticklabels([feature_names[i] for i in idx_c])
ax2.set_xlabel("TF-IDF difference (correct - wrong)")
ax2.set_title("Terms the judge CATCHES\n(higher in correctly detected steps)")

plt.suptitle("Exp 1 (o4-mini): Differential TF-IDF of Negated Steps", fontsize=14)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/figures/exp1_tfidf_differential.png", bbox_inches="tight")
plt.close()

# ============================================================
# 6. ANALYSIS C: Judge reasoning phrase analysis
# ============================================================
print("\n=== Analysis C: Judge reasoning phrases (o4-mini Exp1) ===")

def top_bigrams(texts, n=20):
    counter = Counter()
    for t in texts:
        counter.update(extract_ngrams(t, 2))
    return counter.most_common(n)

correct_reasons = df1_o4.loc[df1_o4["correct"], "judge_reasoning"].tolist()
wrong_reasons = df1_o4.loc[~df1_o4["correct"], "judge_reasoning"].tolist()

print("\nTop bigrams in CORRECT judge reasoning:")
for bg, cnt in top_bigrams(correct_reasons):
    print(f"  {bg:30s}  count={cnt}")

print("\nTop bigrams in WRONG judge reasoning:")
for bg, cnt in top_bigrams(wrong_reasons):
    print(f"  {bg:30s}  count={cnt}")

# TF-IDF on judge reasoning
tfidf_r = TfidfVectorizer(max_features=300, stop_words="english",
                          ngram_range=(1, 2), min_df=2)
all_reasons = correct_reasons + wrong_reasons
r_labels = ["correct"] * len(correct_reasons) + ["wrong"] * len(wrong_reasons)
tfidf_r_matrix = tfidf_r.fit_transform(all_reasons)
r_names = tfidf_r.get_feature_names_out()

r_correct_mask = np.array([l == "correct" for l in r_labels])
r_mean_correct = np.asarray(tfidf_r_matrix[r_correct_mask].mean(axis=0)).flatten()
r_mean_wrong = np.asarray(tfidf_r_matrix[~r_correct_mask].mean(axis=0)).flatten()
r_diff = r_mean_wrong - r_mean_correct

# --- Figure 4: Judge reasoning differential ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

top_n = 15
idx_w = r_diff.argsort()[-top_n:]
ax1.barh(range(top_n), r_diff[idx_w], color="coral")
ax1.set_yticks(range(top_n))
ax1.set_yticklabels([r_names[i] for i in idx_w])
ax1.set_xlabel("TF-IDF difference (wrong - correct)")
ax1.set_title("Reasoning phrases when judge is WRONG\n(false acceptance)")

idx_c = r_diff.argsort()[:top_n]
ax2.barh(range(top_n), -r_diff[idx_c], color="steelblue")
ax2.set_yticks(range(top_n))
ax2.set_yticklabels([r_names[i] for i in idx_c])
ax2.set_xlabel("TF-IDF difference (correct - wrong)")
ax2.set_title("Reasoning phrases when judge is CORRECT\n(proper detection)")

plt.suptitle("Exp 1 (o4-mini): Differential TF-IDF of Judge Reasoning", fontsize=14)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/figures/exp1_reasoning_differential.png", bbox_inches="tight")
plt.close()

# ============================================================
# 7. ANALYSIS D: Cross-model agreement on hard/easy examples
# ============================================================
print("\n=== Analysis D: Cross-model agreement (Exp1) ===")

# Pivot: for each example id, which models got it right?
pivot1 = df1_all.pivot_table(index="id", columns="model", values="correct",
                             aggfunc="first")
pivot1["n_correct"] = pivot1.sum(axis=1)

print(f"\nAll 3 models correct: {(pivot1['n_correct'] == 3).sum()}")
print(f"Exactly 2 models correct: {(pivot1['n_correct'] == 2).sum()}")
print(f"Exactly 1 model correct: {(pivot1['n_correct'] == 1).sum()}")
print(f"All 3 models wrong: {(pivot1['n_correct'] == 0).sum()}")

# --- Figure 5: Cross-model agreement heatmap ---
agreement_matrix = np.zeros((3, 3))
for i, m1 in enumerate(MODELS):
    for j, m2 in enumerate(MODELS):
        agreement_matrix[i][j] = (pivot1[m1] == pivot1[m2]).mean()

fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(agreement_matrix, annot=True, fmt=".3f",
            xticklabels=MODELS, yticklabels=MODELS,
            cmap="YlGnBu", vmin=0.7, vmax=1.0, ax=ax)
ax.set_title("Exp 1: Pairwise Agreement Rate Between Models")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/figures/exp1_crossmodel_agreement.png", bbox_inches="tight")
plt.close()

# Exp2 cross-model
pivot2 = df2_all.pivot_table(index="id", columns="model", values="exact_match",
                             aggfunc="first")
pivot2["n_exact"] = pivot2.sum(axis=1)

print(f"\nExp2 cross-model exact match:")
print(f"All 3 exact: {(pivot2['n_exact'] == 3).sum()}")
print(f"Exactly 2 exact: {(pivot2['n_exact'] == 2).sum()}")
print(f"Exactly 1 exact: {(pivot2['n_exact'] == 1).sum()}")
print(f"None exact: {(pivot2['n_exact'] == 0).sum()}")

# --- Figure 6: Cross-model Exp2 agreement ---
agreement_matrix2 = np.zeros((3, 3))
for i, m1 in enumerate(MODELS):
    for j, m2 in enumerate(MODELS):
        agreement_matrix2[i][j] = (pivot2[m1] == pivot2[m2]).mean()

fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(agreement_matrix2, annot=True, fmt=".3f",
            xticklabels=MODELS, yticklabels=MODELS,
            cmap="YlOrRd", vmin=0.4, vmax=1.0, ax=ax)
ax.set_title("Exp 2: Pairwise Agreement on Exact Localization")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/figures/exp2_crossmodel_agreement.png", bbox_inches="tight")
plt.close()

# ============================================================
# 8. ANALYSIS E: What makes universally-hard examples hard?
# ============================================================
print("\n=== Analysis E: Universally hard examples (all 3 wrong in Exp1) ===")
all_wrong_ids = pivot1[pivot1["n_correct"] == 0].index.tolist()
all_correct_ids = pivot1[pivot1["n_correct"] == 3].index.tolist()

hard_df = df1_o4[df1_o4["id"].isin(all_wrong_ids)]
easy_df = df1_o4[df1_o4["id"].isin(all_correct_ids)]

if len(hard_df) > 0:
    compare_feats = ["edit_similarity", "math_density", "negated_word_count",
                     "relative_position", "chain_length"]
    print(f"\nUniversally hard: {len(hard_df)} examples")
    print(f"Universally easy: {len(easy_df)} examples")
    for feat in compare_feats:
        h_mean = hard_df[feat].mean()
        e_mean = easy_df[feat].mean()
        print(f"  {feat:25s}  hard={h_mean:.3f}  easy={e_mean:.3f}  diff={h_mean-e_mean:+.3f}")

    # --- Figure 7: Hard vs easy comparison ---
    fig, axes = plt.subplots(1, len(compare_feats), figsize=(4*len(compare_feats), 5))
    for i, feat in enumerate(compare_feats):
        ax = axes[i]
        data_plot = pd.DataFrame({
            "Universally Hard": hard_df[feat],
            "Universally Easy": easy_df[feat].sample(min(len(easy_df), 200), random_state=42)
        })
        data_melted = data_plot.melt(var_name="Group", value_name=feat)
        sns.boxplot(data=data_melted, x="Group", y=feat, ax=ax, palette=["salmon", "mediumseagreen"])
        ax.set_title(feat.replace("_", " ").title(), fontsize=10)
        ax.set_xlabel("")
    plt.suptitle("Exp 1: Universally Hard vs Easy Examples (All Models)", fontsize=14)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/figures/exp1_hard_vs_easy.png", bbox_inches="tight")
    plt.close()

# ============================================================
# 9. ANALYSIS F: Edit-type categorization
# ============================================================
print("\n=== Analysis F: Edit-type categorization ===")

def classify_edit(original, negated):
    """Heuristic classification of the type of negation performed."""
    orig_lower = original.lower()
    neg_lower = negated.lower()

    # Numeric change
    orig_nums = set(re.findall(r"-?\d+\.?\d*", original))
    neg_nums = set(re.findall(r"-?\d+\.?\d*", negated))
    num_changed = orig_nums != neg_nums

    # Operator change (+ to -, * to /, etc.)
    orig_ops = re.findall(r"[+\-*/=<>]", original)
    neg_ops = re.findall(r"[+\-*/=<>]", negated)
    op_changed = orig_ops != neg_ops

    # Word swap / reorder
    sim = SequenceMatcher(None, orig_lower, neg_lower).ratio()

    if sim > 0.9 and num_changed and not op_changed:
        return "numeric_swap"
    elif sim > 0.9 and op_changed:
        return "operator_swap"
    elif sim > 0.8:
        return "minor_rewrite"
    elif sim > 0.5:
        return "moderate_rewrite"
    else:
        return "major_rewrite"

df1_o4["edit_type"] = df1_o4.apply(
    lambda r: classify_edit(r["original_step"], r["negated_step"]), axis=1)

edit_stats = df1_o4.groupby("edit_type").agg(
    total=("correct", "count"),
    correct=("correct", "sum"),
).reset_index()
edit_stats["accuracy"] = (edit_stats["correct"] / edit_stats["total"] * 100).round(1)
edit_stats = edit_stats.sort_values("accuracy")
print(edit_stats.to_string(index=False))

# --- Figure 8: Detection accuracy by edit type ---
fig, ax = plt.subplots(figsize=(10, 5))
colors = ["salmon" if a < 90 else "mediumseagreen" for a in edit_stats["accuracy"]]
ax.barh(edit_stats["edit_type"], edit_stats["accuracy"], color=colors)
for i, (_, row) in enumerate(edit_stats.iterrows()):
    ax.text(row["accuracy"] + 0.5, i, f'{row["accuracy"]}% ({row["total"]})',
            va="center", fontsize=10)
ax.set_xlabel("Detection Accuracy (%)")
ax.set_title("Exp 1 (o4-mini): Detection Accuracy by Edit Type")
ax.set_xlim(0, 105)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/figures/exp1_accuracy_by_edit_type.png", bbox_inches="tight")
plt.close()

# ============================================================
# 10. ANALYSIS G: Edit similarity vs accuracy (scatter)
# ============================================================
print("\n=== Analysis G: Edit similarity vs prediction ===")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Exp1
for label, grp in df1_o4.groupby("correct"):
    ax1.scatter(grp["edit_similarity"], grp["math_density"],
               alpha=0.5, s=30,
               label="Correct" if label else "Wrong",
               color="mediumseagreen" if label else "salmon")
ax1.set_xlabel("Edit Similarity (original vs negated)")
ax1.set_ylabel("Math Symbol Density")
ax1.set_title("Exp 1: Edit Similarity vs Math Density")
ax1.legend()

# Exp2
for label, grp in df2_o4.groupby("exact_match"):
    ax2.scatter(grp["edit_similarity"], grp["relative_position"],
               alpha=0.5, s=30,
               label="Exact match" if label else "Non-exact",
               color="mediumseagreen" if label else "salmon")
ax2.set_xlabel("Edit Similarity (original vs negated)")
ax2.set_ylabel("Relative Step Position")
ax2.set_title("Exp 2: Edit Similarity vs Step Position")
ax2.legend()

plt.suptitle("o4-mini: Edit Similarity Analysis", fontsize=14)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/figures/similarity_scatter.png", bbox_inches="tight")
plt.close()

# ============================================================
# 11. ANALYSIS H: Exp2 error direction by position
# ============================================================
print("\n=== Analysis H: Exp2 localization error analysis ===")

detected = df2_o4[df2_o4["detected"]].copy()
detected["signed_error"] = detected["pred_index"] - detected["gt_index"]
detected["pos_bin"] = pd.cut(detected["relative_position"],
                             bins=[0, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Signed error distribution
ax1.hist(detected["signed_error"], bins=range(-15, 16), color="steelblue", alpha=0.7, edgecolor="white")
ax1.axvline(0, color="red", linestyle="--", linewidth=1.5, label="Perfect")
ax1.axvline(detected["signed_error"].mean(), color="orange", linestyle="-", linewidth=2,
            label=f'Mean = {detected["signed_error"].mean():.2f}')
ax1.set_xlabel("Signed Error (predicted - actual)")
ax1.set_ylabel("Count")
ax1.set_title("Exp 2: Signed Error Distribution")
ax1.legend()

# Accuracy by position bin
pos_stats = detected.groupby("pos_bin", observed=True).agg(
    exact_rate=("exact_match", "mean"),
    count=("exact_match", "count")
).reset_index()
ax2.bar(range(len(pos_stats)), pos_stats["exact_rate"] * 100,
        color="steelblue", alpha=0.7)
ax2.set_xticks(range(len(pos_stats)))
ax2.set_xticklabels([str(b) for b in pos_stats["pos_bin"]], rotation=30)
ax2.set_ylabel("Exact Match Rate (%)")
ax2.set_title("Exp 2: Exact Match by Step Position")

plt.suptitle("o4-mini: Localization Error Analysis", fontsize=14)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/figures/exp2_error_analysis.png", bbox_inches="tight")
plt.close()

# ============================================================
# 12. Summary print
# ============================================================
print("\n" + "="*60)
print("ALL ANALYSES COMPLETE")
print(f"Outputs saved to: {OUT_DIR}/")
print(f"Figures saved to: {OUT_DIR}/figures/")
print("="*60)

# List generated figures
for f in sorted(os.listdir(f"{OUT_DIR}/figures")):
    print(f"  {f}")
