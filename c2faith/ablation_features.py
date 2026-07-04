"""Structural feature helpers for the ablation analyses.

These functions were duplicated (in a couple of cases three times, with two
equivalent spellings) across ``ablation_analysis.py`` and
``ablation_crossmodel.py``. They are consolidated here. Behavior is identical to
the originals:

  * ``math_symbol_density`` matches the ``ablation_analysis`` version; it is
    numerically identical to ``ablation_crossmodel``'s ``math_density`` for any
    non-empty string.
  * ``classify_edit`` matches the ``ablation_analysis`` spelling and is logically
    identical to the ``ablation_crossmodel`` spelling
    (``num_changed and not op_changed`` == ``nums differ and ops equal``).
"""

import re
from difflib import SequenceMatcher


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
    return [" ".join(words[i:i + n]) for i in range(len(words) - n + 1)]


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
