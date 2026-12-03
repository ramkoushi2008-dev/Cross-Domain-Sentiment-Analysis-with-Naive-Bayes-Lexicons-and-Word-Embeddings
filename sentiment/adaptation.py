"""Unsupervised domain adaptation for Naive Bayes with EM (Nigam et al., 2000).

Labelled source texts (IMDB) and unlabelled target texts are combined:

  start: train Naive Bayes on the labelled source texts
  E-step: compute the posterior P(c | d) of every unlabelled target text
  M-step: re-estimate the model from the source counts plus the target counts, each
          target text counted with weight lam * P(c | d) for class c
  repeat for a fixed number of iterations, or until no target prediction changes

Target words never seen in the source get probabilities from the texts they occur in,
so the model can learn domain vocabulary ("refund", "tasty") without target labels.
`lam` sets how much the target texts count relative to the source texts.

Plain EM trusts its own guesses, so a model that starts biased toward one class (as the
IMDB model is toward negative outside movies) drifts further toward it. With `balance`
set, each E-step applies class-mass normalisation (Zhu, Ghahramani and Lafferty, 2003):
all target log-odds are shifted by one constant so that the expected share of positive
texts equals `balance` (here the source class prior, i.e. assuming the target's class
balance is like the source's). The same shift is used for the final predictions.
"""
import math
from collections import Counter

from .naive_bayes import NaiveBayes


def nb_from_counts(counts, class_mass, alpha=1.0):
    """A NaiveBayes model from (possibly fractional) word counts and class masses.

    counts: {class: {word: count}}; class_mass: {class: number of documents (weighted)}.
    Same smoothing as NaiveBayes.fit.
    """
    nb = NaiveBayes(alpha)
    nb.classes = sorted(counts)
    total_docs = sum(class_mass.values())
    nb.logprior = {c: math.log(class_mass[c] / total_docs) for c in nb.classes}
    nb.counts = {c: Counter(counts[c]) for c in nb.classes}
    nb.V = set()
    for c in nb.classes:
        nb.V |= {w for w, n in counts[c].items() if n > 0}
    nb.total = {c: sum(counts[c].values()) for c in nb.classes}
    nb.loglik = {c: {} for c in nb.classes}
    for c in nb.classes:
        denom = nb.total[c] + alpha * len(nb.V)
        for w in nb.V:
            nb.loglik[c][w] = math.log((nb.counts[c].get(w, 0.0) + alpha) / denom)
    return nb


def posteriors(nb, feats):
    """P(c | d) for one document, normalised from the log scores (log-sum-exp)."""
    sc = nb.scores(feats)
    m = max(sc.values())
    z = sum(math.exp(v - m) for v in sc.values())
    return {c: math.exp(v - m) / z for c, v in sc.items()}


def log_odds(nb, X):
    """log P(pos | d) - log P(neg | d) for each document (classes 0/1)."""
    out = []
    for x in X:
        sc = nb.scores(x)
        out.append(sc[1] - sc[0])
    return out


def _sigmoid(z):
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))


def balance_shift(log_odds_list, pos_share, iterations=100):
    """The constant t such that mean(sigmoid(s - t)) = pos_share (found by bisection)."""
    lo, hi = min(log_odds_list) - 50.0, max(log_odds_list) + 50.0
    for _ in range(iterations):
        mid = (lo + hi) / 2
        mean = sum(_sigmoid(v - mid) for v in log_odds_list) / len(log_odds_list)
        if mean > pos_share:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def balanced_predict(nb, X, pos_share=0.5):
    """Predictions after shifting the decision threshold so that the expected share of
    positive predictions is pos_share (class-mass normalisation without retraining)."""
    s = log_odds(nb, X)
    t = balance_shift(s, pos_share)
    return [1 if v - t > 0 else 0 for v in s], t


def em_adapt(X_src, y_src, X_tgt, lam=1.0, iterations=10, alpha=1.0, balance=None):
    """Semi-supervised NB on source (labelled) + target (unlabelled) feature Counters.

    Returns (model, predictions on X_tgt, history). The history records, per iteration,
    the share of target texts predicted positive and the share whose prediction changed.
    """
    classes = sorted(set(y_src))
    src_counts = {c: Counter() for c in classes}
    src_mass = Counter(y_src)
    for x, y in zip(X_src, y_src):
        src_counts[y].update(x)

    def e_step(model):
        s = log_odds(model, X_tgt)
        t = balance_shift(s, balance) if balance is not None else 0.0
        post1 = [_sigmoid(v - t) for v in s]
        return post1, [1 if v - t > 0 else 0 for v in s]

    nb = nb_from_counts(src_counts, src_mass, alpha)
    post1, prev = e_step(nb)
    history = [{"iteration": 0, "pos_rate": sum(prev) / len(prev), "changed": None}]
    for it in range(1, iterations + 1):
        counts = {c: Counter(src_counts[c]) for c in classes}
        mass = {c: float(src_mass[c]) for c in classes}
        for x, p1 in zip(X_tgt, post1):
            post = {0: 1.0 - p1, 1: p1}
            for c in classes:
                w = lam * post[c]
                if w > 1e-12:
                    mass[c] += w
                    cc = counts[c]
                    for word, n in x.items():
                        cc[word] += w * n
        nb = nb_from_counts(counts, mass, alpha)
        post1, pred = e_step(nb)
        changed = sum(a != b for a, b in zip(pred, prev)) / len(pred)
        history.append({"iteration": it, "pos_rate": sum(pred) / len(pred), "changed": changed})
        prev = pred
        if changed == 0:
            break
    return nb, prev, history
