"""Learned word polarity per domain (proposal, method 5).

The polarity of word w in a domain is the Naive Bayes log ratio estimated on that
domain's own labelled texts, with add-one smoothing:

    polarity(w) = log P(w | positive) - log P(w | negative)

> 0 means the word is evidence for positive in that domain, < 0 for negative.
Estimates from rare words are unreliable, so only words seen at least `min_count`
times in the domain are kept.
"""
import math
from collections import Counter


def domain_polarity(token_lists, labels, min_count=10):
    """word -> (log ratio, count in domain) for words seen >= min_count times."""
    pos, neg = Counter(), Counter()
    for toks, y in zip(token_lists, labels):
        (pos if y == 1 else neg).update(toks)
    vocab = set(pos) | set(neg)
    n_pos, n_neg, V = sum(pos.values()), sum(neg.values()), len(vocab)
    out = {}
    for w in vocab:
        c = pos[w] + neg[w]
        if c >= min_count:
            lr = math.log((pos[w] + 1) / (n_pos + V)) - math.log((neg[w] + 1) / (n_neg + V))
            out[w] = (lr, c)
    return out


def sign(x, threshold=0.0):
    """+1 / -1 / 0 with a dead zone of +-threshold."""
    return 1 if x > threshold else (-1 if x < -threshold else 0)


def lexicon_agreement(polarity, lexicon, threshold=0.0):
    """Among lexicon words present in the domain, the share whose learned polarity has the
    lexicon's sign, the share with the opposite sign (flipped), and the mean |polarity|."""
    shared = [w for w in lexicon if w in polarity]
    if not shared:
        return {"n_shared": 0}
    agree = sum(1 for w in shared if sign(polarity[w][0], threshold) == lexicon[w])
    flip = sum(1 for w in shared if sign(polarity[w][0], threshold) == -lexicon[w])
    return {"n_shared": len(shared), "agree": agree / len(shared), "flipped": flip / len(shared),
            "mean_abs_polarity": sum(abs(polarity[w][0]) for w in shared) / len(shared)}


def flips(polarities, source="imdb", strength=0.7):
    """Words with polarity of at least `strength` in the source domain and at least
    `strength` of the opposite sign in some other domain. Returns
    (word, source polarity, {domain: polarity}, largest flip) sorted by flip size."""
    out = []
    src = polarities[source]
    for w, (lr_src, _) in src.items():
        if abs(lr_src) < strength:
            continue
        row, best = {}, 0.0
        for d, pol in polarities.items():
            if d == source or w not in pol:
                continue
            lr = pol[w][0]
            row[d] = lr
            if lr * lr_src < 0 and abs(lr) >= strength:
                best = max(best, min(abs(lr), abs(lr_src)))
        if best > 0:
            out.append((w, lr_src, row, best))
    return sorted(out, key=lambda r: (-r[3], r[0]))   # ties broken by word: reproducible order
