"""Extension: unsupervised domain adaptation for Naive Bayes.

For each target domain, the IMDB-trained model is adapted using that domain's texts
WITHOUT their labels (transductive setting: the test texts are the unlabelled data;
labels are used only to score the result). Four variants, for the bag of words
(baseline) and the combined model:

  source    - the IMDB model as is
  balance   - class-mass normalisation only: shift the decision threshold so the expected
              share of positive predictions equals the source prior (0.5); no retraining
  em        - semi-supervised Naive Bayes with EM (Nigam et al., 2000)
  em+bal    - EM with class-mass normalisation in every E-step (Zhu et al., 2003)

`balance` and `em+bal` assume the target's class balance is like the source's; this holds
for the balanced target sets used here and is stated as an assumption.

The weight of the target texts (lam) is chosen without the test domain's labels:
leave-one-domain-out - for each domain, the lam with the best mean accuracy on the OTHER
five domains is used.

    python scripts/run_adaptation.py
Outputs: results/adaptation_by_domain.csv, results/adaptation.json,
         results/figures/adaptation.png
"""
import json
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sentiment.adaptation import balanced_predict, em_adapt, nb_from_counts
from sentiment.data import TARGET_DOMAINS, load_imdb, load_target, train_val_split
from sentiment.evaluate import report
from sentiment.models import build_models
from sentiment.preprocess import tokenize
from sentiment.stats import bootstrap_ci, mcnemar

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
LAMBDAS = [0.1, 0.3, 1.0, 3.0, 10.0]
ITERATIONS = 10
FEATURE_SETS = ["baseline", "combined"]
VARIANTS = ["source", "balance", "em", "em+bal"]
NAMES = {"amazon_dvd": "DVD", "amazon_books": "Books", "yelp": "Yelp", "amazon_kitchen": "Kitchen",
         "amazon_electronics": "Electronics", "finphrase": "Fin. news"}


def new_word_lists(nb, source_vocab, T, min_count=10, k=10):
    """Target words unknown to the source model, ranked by their adapted polarity."""
    tc = Counter(w for t in T for w in t)
    cand = [w for w, n in tc.items() if n >= min_count and w not in source_vocab and w.isalpha()]
    lr = {w: nb.log_ratio(w) for w in cand if w in nb.V}
    return {"n_new_words": len(lr),
            "positive": sorted(lr, key=lambda w: -lr[w])[:k],
            "negative": sorted(lr, key=lambda w: lr[w])[:k]}


def main():
    t0 = time.time()
    models, _ = build_models()
    train, _ = train_val_split(load_imdb("train"), n_val=5000, seed=42)
    y_src = [l for _, l in train]
    prior_pos = sum(y_src) / len(y_src)
    T_src = [tokenize(t) for t, _ in train]
    targets = {}
    for d in TARGET_DOMAINS:
        try:
            docs = load_target(d)
        except FileNotFoundError:
            continue
        targets[d] = ([tokenize(t) for t, _ in docs], [l for _, l in docs])
    print(f"loaded in {time.time() - t0:.0f}s; source positive share {prior_pos:.3f}")

    runs, words = {}, {}
    for fs in FEATURE_SETS:
        tr = models[fs]
        X_src = [Counter(tr(t) if tr else t) for t in T_src]
        cnt = {c: Counter() for c in (0, 1)}
        for x, y in zip(X_src, y_src):
            cnt[y].update(x)
        source_nb = nb_from_counts(cnt, Counter(y_src))
        for d, (T, y) in targets.items():
            X_t = [Counter(tr(t) if tr else t) for t in T]
            runs[(fs, d, "source", None)] = source_nb.predict(X_t)
            runs[(fs, d, "balance", None)] = balanced_predict(source_nb, X_t, prior_pos)[0]
            for lam in LAMBDAS:
                for v, bal in (("em", None), ("em+bal", prior_pos)):
                    nb, pred, hist = em_adapt(X_src, y_src, X_t, lam=lam, iterations=ITERATIONS, balance=bal)
                    runs[(fs, d, v, lam)] = pred
                    runs[("hist", fs, d, v, lam)] = hist
                    if fs == "baseline" and v == "em+bal":
                        words[(d, lam)] = new_word_lists(nb, source_nb.V, T)
                acc = lambda key: sum(p == g for p, g in zip(runs[key], y)) / len(y)
                print(f"{fs:<9}{d:<20} lam={lam:<5} source {acc((fs, d, 'source', None)):.3f} "
                      f"balance {acc((fs, d, 'balance', None)):.3f} em {acc((fs, d, 'em', lam)):.3f} "
                      f"em+bal {acc((fs, d, 'em+bal', lam)):.3f}  ({time.time() - t0:.0f}s)")

    def accuracy(fs, d, v, lam):
        y = targets[d][1]
        return sum(p == g for p, g in zip(runs[(fs, d, v, lam)], y)) / len(y)

    rows = []
    out = {"lambdas": LAMBDAS, "iterations": ITERATIONS, "source_positive_share": prior_pos, "by_domain": {},
           "new_words_em_bal_baseline": {}}
    for fs in FEATURE_SETS:
        for d, (_, y) in targets.items():
            others = [o for o in targets if o != d]
            src_pred = runs[(fs, d, "source", None)]
            for v in VARIANTS:
                lam = None
                if v in ("em", "em+bal"):
                    lam = max(LAMBDAS, key=lambda l: sum(accuracy(fs, o, v, l) for o in others))
                pred = runs[(fs, d, v, lam)]
                r = report(y, pred)
                lo, hi = bootstrap_ci(y, pred)
                mc = mcnemar(y, pred, src_pred)
                row = {"features": fs, "domain": d, "variant": v, "lambda": lam if lam is not None else "",
                       "accuracy": r["accuracy"], "ci_low": lo, "ci_high": hi,
                       "change_vs_source_points": 100 * (r["accuracy"] - accuracy(fs, d, "source", None)),
                       "p_vs_source": mc["p_value"] if v != "source" else "",
                       "pos_recall": r["pos"]["recall"], "neg_recall": r["neg"]["recall"],
                       "pos_rate": sum(pred) / len(pred)}
                rows.append(row)
                if v in ("em", "em+bal"):
                    out["by_domain"][f"{fs}/{d}/{v}"] = {
                        "lambda_chosen": lam, "history": runs[("hist", fs, d, v, lam)],
                        "accuracy_by_lambda": {str(l): accuracy(fs, d, v, l) for l in LAMBDAS}}
                if fs == "baseline" and v == "em+bal":
                    out["new_words_em_bal_baseline"][d] = {"lambda": lam, **words[(d, lam)]}
    out["mean_over_targets"] = {
        fs: {v: sum(r["accuracy"] for r in rows if r["features"] == fs and r["variant"] == v) / len(targets)
             for v in VARIANTS} for fs in FEATURE_SETS}

    cols = list(rows[0])
    with open(os.path.join(RESULTS, "adaptation_by_domain.csv"), "w", newline="") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join((f"{r[c]:.4g}" if isinstance(r[c], float) else str(r[c])) for c in cols) + "\n")
    with open(os.path.join(RESULTS, "adaptation.json"), "w", newline="\n") as f:
        json.dump(out, f, indent=2)
    plot(rows, targets)

    for r in rows:
        print(f"{r['features']:<9}{r['domain']:<20}{r['variant']:<8} lam={str(r['lambda']):<5} "
              f"acc={r['accuracy']:.3f} ({r['change_vs_source_points']:+.1f}) p={r['p_vs_source'] if r['p_vs_source'] == '' else format(r['p_vs_source'], '.3g')} "
              f"recall pos/neg {r['pos_recall']:.2f}/{r['neg_recall']:.2f} pos_rate {r['pos_rate']:.2f}")
    print("mean:", json.dumps(out["mean_over_targets"], indent=1))
    for d, nw in out["new_words_em_bal_baseline"].items():
        print(d, nw)
    print(f"done in {time.time() - t0:.0f}s")


def plot(rows, targets):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    order = [d for d in ["amazon_dvd", "amazon_books", "yelp", "amazon_kitchen", "amazon_electronics", "finphrase"]
             if d in targets]
    get = {(r["features"], r["domain"], r["variant"]): r["accuracy"] for r in rows}
    series = [("Combined", "source", "#1f3f66"), ("+ balance", "balance", "#4a7fb5"),
              ("+ EM", "em", "#c9c9c9"), ("+ EM + balance", "em+bal", "#c0392b")]
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7.2, 2.8), dpi=200)
    for i, (name, v, c) in enumerate(series):
        ax.bar(x + (i - 1.5) * 0.2, [get[("combined", d, v)] for d in order], 0.2, label=name, color=c)
    ax.axhline(0.5, color="#888", lw=0.8, ls="--")
    ax.set_xticks(x, [NAMES[d] for d in order], fontsize=8)
    ax.set_ylim(0.45, 0.9)
    ax.set_ylabel("Accuracy", fontsize=8)
    ax.tick_params(axis="y", labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7, ncol=4, frameon=False, loc="upper right")
    fig.tight_layout()
    os.makedirs(os.path.join(RESULTS, "figures"), exist_ok=True)
    fig.savefig(os.path.join(RESULTS, "figures", "adaptation.png"))


if __name__ == "__main__":
    main()
