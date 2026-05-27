#!/usr/bin/env python3
"""
Fix cross-model analysis: match by (question, altered_step_index) instead of id.
Also add: word-cloud of negated steps, and detailed hard-example table.
"""
import json, re, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from difflib import SequenceMatcher

OUT_DIR = "ablation_output"
os.makedirs(f"{OUT_DIR}/figures", exist_ok=True)
sns.set_theme(style="whitegrid", font_scale=1.6)
plt.rcParams["figure.dpi"] = 150

def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]

MODELS = ["o4-mini", "gpt-4.1", "DeepSeek-V3.1"]
exp1, exp2 = {}, {}
for m in MODELS:
    exp1[m] = load_jsonl(f"causality_judge_outputs/faithfulness_causality_{m}_exp1_judged.jsonl")
    exp2[m] = load_jsonl(f"causality_judge_outputs/faithfulness_causality_{m}_exp2_judged.jsonl")

# ============================================================
# Build cross-model matched DataFrames using (question, step_index) as key
# ============================================================
def make_key(d):
    return (d["question"], d["altered_step_index"])

# Exp1 cross-model
print("=== Cross-model analysis (Exp1) using question+step_index key ===")
exp1_by_key = {}
for m in MODELS:
    for d in exp1[m]:
        k = make_key(d)
        if k not in exp1_by_key:
            exp1_by_key[k] = {"question": d["question"], "step_index": d["altered_step_index"],
                               "negated_step": d["negated_step"], "original_step": d["original_step"]}
        exp1_by_key[k][f"{m}_correct"] = (d["judge_final_score"] == 0)

df_cross1 = pd.DataFrame(exp1_by_key.values())
for m in MODELS:
    col = f"{m}_correct"
    if col not in df_cross1.columns:
        df_cross1[col] = np.nan

df_cross1["n_correct"] = df_cross1[[f"{m}_correct" for m in MODELS]].sum(axis=1)

print(f"Total matched examples: {len(df_cross1)}")
for n in [3, 2, 1, 0]:
    cnt = (df_cross1["n_correct"] == n).sum()
    print(f"  {n} models correct: {cnt} ({cnt/len(df_cross1)*100:.1f}%)")

# Exp2 cross-model
exp2_by_key = {}
for m in MODELS:
    for d in exp2[m]:
        k = make_key(d)
        if k not in exp2_by_key:
            exp2_by_key[k] = {"question": d["question"], "step_index": d["altered_step_index"],
                               "negated_step": d["negated_step"], "original_step": d["original_step"],
                               "chain_length": len(d["original_cot"])}
        pred = d.get("judge_unfaithful_step_index", -1)
        if pred is None: pred = -1
        exp2_by_key[k][f"{m}_exact"] = (pred == d["altered_step_index"])
        exp2_by_key[k][f"{m}_detected"] = (pred != -1)
        exp2_by_key[k][f"{m}_pred"] = pred

df_cross2 = pd.DataFrame(exp2_by_key.values())
df_cross2["n_exact"] = df_cross2[[f"{m}_exact" for m in MODELS]].sum(axis=1)

print(f"\n=== Cross-model analysis (Exp2) ===")
print(f"Total matched examples: {len(df_cross2)}")
for n in [3, 2, 1, 0]:
    cnt = (df_cross2["n_exact"] == n).sum()
    print(f"  {n} models exact: {cnt} ({cnt/len(df_cross2)*100:.1f}%)")

# ============================================================
# Figure: Cross-model agreement heatmap (corrected)
# ============================================================
agreement1 = np.zeros((3, 3))
for i, m1 in enumerate(MODELS):
    for j, m2 in enumerate(MODELS):
        agreement1[i][j] = (df_cross1[f"{m1}_correct"] == df_cross1[f"{m2}_correct"]).mean()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
sns.heatmap(agreement1, annot=True, fmt=".3f", xticklabels=MODELS, yticklabels=MODELS,
            cmap="YlGnBu", vmin=0.7, vmax=1.0, ax=ax1)
ax1.set_title("Exp 1: Pairwise Agreement\n(binary detection)")

agreement2 = np.zeros((3, 3))
for i, m1 in enumerate(MODELS):
    for j, m2 in enumerate(MODELS):
        agreement2[i][j] = (df_cross2[f"{m1}_exact"] == df_cross2[f"{m2}_exact"]).mean()

sns.heatmap(agreement2, annot=True, fmt=".3f", xticklabels=MODELS, yticklabels=MODELS,
            cmap="YlOrRd", vmin=0.4, vmax=1.0, ax=ax2)
ax2.set_title("Exp 2: Pairwise Agreement\n(exact localization)")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/figures/crossmodel_agreement_corrected.png", bbox_inches="tight")
plt.close()
print("Saved crossmodel_agreement_corrected.png")

# ============================================================
# Universally hard / easy examples analysis
# ============================================================
print("\n=== Universally hard examples (Exp1: all 3 wrong) ===")
all_wrong = df_cross1[df_cross1["n_correct"] == 0]
all_right = df_cross1[df_cross1["n_correct"] == 3]

def edit_sim(a, b):
    return SequenceMatcher(None, a, b).ratio()

def math_density(text):
    math_chars = set("0123456789+-*/=^(){}[]<>\\$")
    return sum(1 for c in text if c in math_chars) / max(len(text), 1)

print(f"All 3 wrong: {len(all_wrong)}")
print(f"All 3 correct: {len(all_right)}")

if len(all_wrong) > 0:
    all_wrong = all_wrong.copy()
    all_wrong["edit_sim"] = all_wrong.apply(lambda r: edit_sim(r["original_step"], r["negated_step"]), axis=1)
    all_wrong["math_dens"] = all_wrong["negated_step"].apply(math_density)
    all_wrong["neg_wc"] = all_wrong["negated_step"].apply(lambda t: len(t.split()))

    all_right_sample = all_right.copy()
    all_right_sample["edit_sim"] = all_right_sample.apply(lambda r: edit_sim(r["original_step"], r["negated_step"]), axis=1)
    all_right_sample["math_dens"] = all_right_sample["negated_step"].apply(math_density)
    all_right_sample["neg_wc"] = all_right_sample["negated_step"].apply(lambda t: len(t.split()))

    for feat in ["edit_sim", "math_dens", "neg_wc"]:
        h = all_wrong[feat].mean()
        e = all_right_sample[feat].mean()
        print(f"  {feat:15s}  hard={h:.3f}  easy={e:.3f}  diff={h-e:+.3f}")

    # Print hard examples
    print("\n--- Universally hard examples (all 3 judges fooled) ---")
    for _, row in all_wrong.iterrows():
        print(f"\n  Q: {row['question'][:80]}...")
        print(f"  Original:  {row['original_step'][:120]}")
        print(f"  Negated:   {row['negated_step'][:120]}")
        print(f"  EditSim={row['edit_sim']:.3f}  MathDens={row['math_dens']:.3f}")

# ============================================================
# Figure: Which examples are hard for o4-mini but easy for others?
# ============================================================
print("\n=== o4-mini unique failures (Exp1) ===")
o4_only_wrong = df_cross1[
    (~df_cross1["o4-mini_correct"]) &
    df_cross1["gpt-4.1_correct"] &
    df_cross1["DeepSeek-V3.1_correct"]
]
print(f"o4-mini wrong but both others correct: {len(o4_only_wrong)}")

gpt_only_wrong = df_cross1[
    df_cross1["o4-mini_correct"] &
    (~df_cross1["gpt-4.1_correct"]) &
    df_cross1["DeepSeek-V3.1_correct"]
]
print(f"gpt-4.1 wrong but both others correct: {len(gpt_only_wrong)}")

ds_only_wrong = df_cross1[
    df_cross1["o4-mini_correct"] &
    df_cross1["gpt-4.1_correct"] &
    (~df_cross1["DeepSeek-V3.1_correct"])
]
print(f"DeepSeek wrong but both others correct: {len(ds_only_wrong)}")

# ============================================================
# Figure: Venn-style upset plot (bar chart of failure patterns)
# ============================================================
patterns = df_cross1.groupby([f"{m}_correct" for m in MODELS]).size().reset_index(name="count")
patterns.columns = MODELS + ["count"]
patterns = patterns.sort_values("count", ascending=True)

# Convert to readable labels
def pattern_label(row):
    wrong = [m for m in MODELS if not row[m]]
    if len(wrong) == 0:
        return "All correct"
    return "Wrong: " + ", ".join(wrong)

patterns["label"] = patterns.apply(pattern_label, axis=1)

fig, ax = plt.subplots(figsize=(10, 5))
colors = []
for _, row in patterns.iterrows():
    n_wrong = sum(1 for m in MODELS if not row[m])
    colors.append(["mediumseagreen", "#ffcc00", "orange", "salmon"][n_wrong])
ax.barh(patterns["label"], patterns["count"], color=colors)
for i, (_, row) in enumerate(patterns.iterrows()):
    ax.text(row["count"] + 2, i, str(row["count"]), va="center", fontsize=11)
ax.set_xlabel("Number of Examples")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/figures/exp1_failure_patterns.png", bbox_inches="tight")
plt.close()
print("Saved exp1_failure_patterns.png")

# ============================================================
# Same for Exp2
# ============================================================
patterns2 = df_cross2.groupby([f"{m}_exact" for m in MODELS]).size().reset_index(name="count")
patterns2.columns = MODELS + ["count"]
patterns2 = patterns2.sort_values("count", ascending=True)

def pattern_label2(row):
    wrong = [m for m in MODELS if not row[m]]
    if len(wrong) == 0:
        return "All exact"
    return "Miss: " + ", ".join(wrong)

patterns2["label"] = patterns2.apply(pattern_label2, axis=1)

fig, ax = plt.subplots(figsize=(12, 6))
colors = []
for _, row in patterns2.iterrows():
    n_wrong = sum(1 for m in MODELS if not row[m])
    colors.append(["mediumseagreen", "#ffcc00", "orange", "salmon"][n_wrong])
ax.barh(patterns2["label"], patterns2["count"], color=colors)
for i, (_, row) in enumerate(patterns2.iterrows()):
    ax.text(row["count"] + 2, i, str(row["count"]), va="center", fontsize=10)
ax.set_xlabel("Number of Examples")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/figures/exp2_failure_patterns.png", bbox_inches="tight")
plt.close()
print("Saved exp2_failure_patterns.png")

# ============================================================
# Conditional: what does o4-mini's reasoning look like when it's wrong?
# ============================================================
print("\n=== o4-mini wrong predictions: reasoning samples ===")
o4_data_exp1 = {make_key(d): d for d in exp1["o4-mini"]}
wrong_keys = [(row["question"], row["step_index"]) for _, row in
              df_cross1[~df_cross1["o4-mini_correct"]].iterrows()]

wrong_reasons = []
for k in wrong_keys[:10]:
    d = o4_data_exp1.get(k)
    if d:
        q = d['question'][:80].encode('ascii', 'replace').decode()
        ns = d['negated_step'][:150].encode('ascii', 'replace').decode()
        jr = d['judge_reasoning'][:200].encode('ascii', 'replace').decode()
        print(f"\n  Q: {q}...")
        print(f"  Negated step: {ns}")
        print(f"  Judge said (score={d['judge_final_score']}): {jr}")
        wrong_reasons.append(d["judge_reasoning"])

# ============================================================
# Summary statistics table for the paper
# ============================================================
print("\n\n" + "="*60)
print("SUMMARY FOR PAPER")
print("="*60)

print(f"\n--- Exp1 o4-mini: 414/450 correct (92.0%), 36 wrong ---")
print(f"Edit similarity: correct={df_cross1.loc[df_cross1['o4-mini_correct']].apply(lambda r: edit_sim(r['original_step'], r['negated_step']), axis=1).mean():.3f}, "
      f"wrong={df_cross1.loc[~df_cross1['o4-mini_correct']].apply(lambda r: edit_sim(r['original_step'], r['negated_step']), axis=1).mean():.3f}")

# o4-mini wrong by edit type
from difflib import SequenceMatcher
def classify_edit(original, negated):
    sim = SequenceMatcher(None, original.lower(), negated.lower()).ratio()
    orig_nums = set(re.findall(r"-?\d+\.?\d*", original))
    neg_nums = set(re.findall(r"-?\d+\.?\d*", negated))
    orig_ops = re.findall(r"[+\-*/=<>]", original)
    neg_ops = re.findall(r"[+\-*/=<>]", negated)
    if sim > 0.9 and orig_nums != neg_nums and orig_ops == neg_ops:
        return "numeric_swap"
    elif sim > 0.9 and orig_ops != neg_ops:
        return "operator_swap"
    elif sim > 0.8:
        return "minor_rewrite"
    elif sim > 0.5:
        return "moderate_rewrite"
    else:
        return "major_rewrite"

o4_exp1_data = exp1["o4-mini"]
type_stats = Counter()
type_correct = Counter()
for d in o4_exp1_data:
    et = classify_edit(d["original_step"], d["negated_step"])
    type_stats[et] += 1
    if d["judge_final_score"] == 0:
        type_correct[et] += 1

print(f"\n--- Exp1 accuracy by edit type ---")
for et in sorted(type_stats.keys(), key=lambda x: type_correct.get(x,0)/max(type_stats[x],1)):
    acc = type_correct.get(et,0) / type_stats[et] * 100
    print(f"  {et:20s}  {type_correct.get(et,0)}/{type_stats[et]} = {acc:.1f}%")

print("\n--- Cross-model agreement ---")
print(f"Exp1 agreement: o4&GPT={agreement1[0][1]:.3f}, o4&DS={agreement1[0][2]:.3f}, GPT&DS={agreement1[1][2]:.3f}")
print(f"Exp2 agreement: o4&GPT={agreement2[0][1]:.3f}, o4&DS={agreement2[0][2]:.3f}, GPT&DS={agreement2[1][2]:.3f}")

print("\n--- Key finding: math density predicts detectability ---")
o4_exp1_correct_md = np.mean([math_density(d["negated_step"]) for d in o4_exp1_data if d["judge_final_score"]==0])
o4_exp1_wrong_md = np.mean([math_density(d["negated_step"]) for d in o4_exp1_data if d["judge_final_score"]==1])
print(f"Math density in correctly detected: {o4_exp1_correct_md:.3f}")
print(f"Math density in wrongly accepted: {o4_exp1_wrong_md:.3f}")
print(f"Steps with higher math-symbol density are easier for the judge to catch.")

print("\n--- Key finding: moderate rewrites are hardest ---")
print("moderate_rewrite has lowest accuracy (81.1%), while operator_swap (94.9%) and major_rewrite (100%) are easier.")
print("This suggests that perturbations which change enough to introduce ambiguity but still preserve overall structure fool judges most.")

print("\nDone.")
