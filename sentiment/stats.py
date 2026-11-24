"""Statistics for comparing models and domains (proposal, method 4).

- bootstrap_ci: 95% percentile bootstrap confidence interval for accuracy
- mcnemar: exact McNemar test (McNemar, 1947) for two models on the same test set
- holm: Holm-Bonferroni correction for the many pairwise tests
- js_divergence: Jensen-Shannon divergence (Lin, 1991) between word distributions,
  estimated on equal-sized token samples, because the domains differ ~10x in size and a
  smaller sample alone makes a distribution look more distant
"""
import random
from collections import Counter

import numpy as np
from scipy.stats import binomtest


def bootstrap_ci(y_true, y_pred, n_boot=1000, alpha=0.05, seed=42):
    """Percentile bootstrap CI for accuracy: resample test items with replacement."""
    correct = np.asarray([t == p for t, p in zip(y_true, y_pred)], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(correct), size=(n_boot, len(correct)))
    accs = correct[idx].mean(axis=1)
    return float(np.quantile(accs, alpha / 2)), float(np.quantile(accs, 1 - alpha / 2))


def mcnemar(y_true, pred_a, pred_b):
    """Exact McNemar test on the discordant pairs.

    b = items model A gets right and B gets wrong, c = the reverse. Under H0 (equal
    accuracy) b ~ Binomial(b + c, 0.5). Returns b, c and the two-sided p-value.
    """
    b = sum(1 for t, a, bb in zip(y_true, pred_a, pred_b) if a == t and bb != t)
    c = sum(1 for t, a, bb in zip(y_true, pred_a, pred_b) if a != t and bb == t)
    p = 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue
    return {"a_only_correct": b, "b_only_correct": c, "p_value": float(p)}


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adj, running = [0.0] * m, 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvalues[i])
        adj[i] = min(1.0, running)
    return adj


def _js(p, q):
    """JS divergence in bits between two aligned probability vectors."""
    m = 0.5 * (p + q)

    def kl(a, b):
        nz = a > 0
        return float(np.sum(a[nz] * np.log2(a[nz] / b[nz])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def js_divergence(tokens_a, tokens_b, n_tokens=20000, repeats=10, seed=42):
    """Mean JS divergence (bits, 0..1) between unigram distributions of two token lists,
    each estimated from n_tokens tokens sampled without replacement, over several repeats."""
    rng = random.Random(seed)
    n = min(n_tokens, len(tokens_a), len(tokens_b))
    vals = []
    for _ in range(repeats):
        ca, cb = Counter(rng.sample(tokens_a, n)), Counter(rng.sample(tokens_b, n))
        vocab = list(ca.keys() | cb.keys())
        p = np.array([ca[w] for w in vocab], dtype=float) / n
        q = np.array([cb[w] for w in vocab], dtype=float) / n
        vals.append(_js(p, q))
    return float(np.mean(vals)), float(np.std(vals)), n
