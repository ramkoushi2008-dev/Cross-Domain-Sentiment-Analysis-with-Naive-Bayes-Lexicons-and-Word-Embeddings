"""Error-analysis support (proposal, method 5): error sampling, label scheme, agreement.

Per test set, 30 misclassified texts are sampled: 10 errors of each of three models
(baseline, best single feature design on validation, combined), without repeats, so a
text wrong under several models is labelled once and all its model errors are recorded.
Each error gets one primary cause from a fixed scheme. A random 10% is re-labelled at
least a week later, and the two passes are compared with Cohen's kappa (Cohen, 1960).
"""
import random
from collections import Counter

# Fixed label scheme from the proposal. Definitions are in annotation/GUIDE.md.
CAUSES = ["negation", "contrast", "sarcasm", "context_dependent_polarity",
          "domain_vocabulary", "other"]


def sample_errors(gold, preds, models, per_model=10, seed=42):
    """[(index, sampled_from_model)] - per_model errors of each model, no index twice.

    Models are processed in the given order; each draws from its own errors that have not
    been drawn yet. If a model has fewer unused errors than per_model, all are taken.
    """
    rng = random.Random(seed)
    chosen, out = set(), []
    for m in models:
        cand = [i for i, (g, p) in enumerate(zip(gold, preds[m])) if p != g and i not in chosen]
        for i in sorted(rng.sample(cand, min(per_model, len(cand)))):
            chosen.add(i)
            out.append((i, m))
    return out


def cohen_kappa(labels_a, labels_b):
    """Cohen's kappa for two label sequences over the same items.

    kappa = (p_o - p_e) / (1 - p_e), with p_o the observed agreement and
    p_e = sum_k pA(k) * pB(k) the agreement expected by chance from each pass's
    label distribution. Returns 1.0 when both passes use one identical label only.
    """
    assert len(labels_a) == len(labels_b) and labels_a, "need two equal, non-empty label lists"
    n = len(labels_a)
    p_o = sum(a == b for a, b in zip(labels_a, labels_b)) / n
    ca, cb = Counter(labels_a), Counter(labels_b)
    p_e = sum(ca[k] * cb[k] for k in ca.keys() | cb.keys()) / (n * n)
    return 1.0 if p_e == 1 else (p_o - p_e) / (1 - p_e)
