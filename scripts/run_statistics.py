"""Confidence intervals, significance tests and domain distances (proposal, method 4).

1. Retrains the six ablation models on IMDB (same data and settings as
   run_ablation_crossdomain.py) and saves every prediction to results/predictions/,
   for the significance tests here and the error analysis later.
2. Per model and test set: accuracy with a 95% bootstrap CI, per-class precision/recall
   and the confusion matrix -> results/metrics_by_domain.csv
3. Every pair of models on the same test set: exact McNemar test, Holm-corrected within
   each test set -> results/mcnemar_tests.csv
4. Each domain's Jensen-Shannon divergence from IMDB training text (equal-sized token
   samples), against the accuracy drop from IMDB test, with Spearman's rank correlation
   -> results/domain_distance.json, results/figures/distance_vs_drop.png

    python scripts/run_statistics.py
"""
import csv
import itertools
import json
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scipy.stats import spearmanr

from sentiment.data import TARGET_DOMAINS, load_imdb, load_target, train_val_split
from sentiment.evaluate import report
from sentiment.models import build_models
from sentiment.naive_bayes import NaiveBayes
from sentiment.preprocess import tokenize
from sentiment.stats import bootstrap_ci, holm, js_divergence, mcnemar

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
LABELS = {"imdb_test": "IMDB test", "amazon_dvd": "DVD", "amazon_books": "Books", "yelp": "Yelp",
          "amazon_kitchen": "Kitchen", "amazon_electronics": "Electronics", "finphrase": "Fin. news"}


def main():
    t0 = time.time()
    models, _ = build_models()
    train, val = train_val_split(load_imdb("train"), n_val=5000, seed=42)
    sets = {"imdb_val": val, "imdb_test": load_imdb("test")}
    for d in TARGET_DOMAINS:
        try:
            sets[d] = load_target(d)
        except FileNotFoundError:
            print(f"skip {d}: data not available")
    T_train = [tokenize(t) for t, _ in train]
    y_train = [l for _, l in train]
    T = {s: [tokenize(t) for t, _ in docs] for s, docs in sets.items()}
    Y = {s: [l for _, l in docs] for s, docs in sets.items()}
    print(f"loaded in {time.time() - t0:.0f}s")

    # 1. train and predict
    preds = {s: {} for s in sets}
    for name, tr in models.items():
        nb = NaiveBayes(alpha=1.0).fit([Counter(tr(t) if tr else t) for t in T_train], y_train)
        for s in sets:
            preds[s][name] = nb.predict([Counter(tr(t) if tr else t) for t in T[s]])
        print(f"trained {name} ({time.time() - t0:.0f}s)")
    pdir = os.path.join(RESULTS, "predictions")
    os.makedirs(pdir, exist_ok=True)
    for s in sets:
        with open(os.path.join(pdir, f"{s}.csv"), "w", newline="\n") as f:
            f.write("index,gold," + ",".join(models) + "\n")
            for i, gold in enumerate(Y[s]):
                f.write(f"{i},{gold}," + ",".join(str(preds[s][m][i]) for m in models) + "\n")

    # 2. metrics with bootstrap CIs
    metrics = []
    for s in sets:
        for m in models:
            r = report(Y[s], preds[s][m])
            lo, hi = bootstrap_ci(Y[s], preds[s][m])
            (tn, fp), (fn, tp) = r["confusion"]
            metrics.append({"model": m, "test_set": s, "n": r["n"], "accuracy": r["accuracy"],
                            "ci_low": lo, "ci_high": hi,
                            "precision_pos": r["pos"]["precision"], "recall_pos": r["pos"]["recall"],
                            "precision_neg": r["neg"]["precision"], "recall_neg": r["neg"]["recall"],
                            "macro_f1": r["macro_f1"], "tn": tn, "fp": fp, "fn": fn, "tp": tp})
    with open(os.path.join(RESULTS, "metrics_by_domain.csv"), "w", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(metrics[0]))
        w.writeheader()
        for row in metrics:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in row.items()})

    # 3. McNemar for every pair, Holm-corrected within each test set
    tests = []
    for s in sets:
        rows = []
        for a, b in itertools.combinations(models, 2):
            r = mcnemar(Y[s], preds[s][a], preds[s][b])
            acc_a = sum(p == t for p, t in zip(preds[s][a], Y[s])) / len(Y[s])
            acc_b = sum(p == t for p, t in zip(preds[s][b], Y[s])) / len(Y[s])
            rows.append({"test_set": s, "model_a": a, "model_b": b, "acc_a": acc_a, "acc_b": acc_b,
                         "a_only_correct": r["a_only_correct"], "b_only_correct": r["b_only_correct"],
                         "p_value": r["p_value"]})
        for row, adj in zip(rows, holm([r["p_value"] for r in rows])):
            row["p_holm"] = adj
            row["significant_0.05"] = adj < 0.05
        tests += rows
    with open(os.path.join(RESULTS, "mcnemar_tests.csv"), "w", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(tests[0]))
        w.writeheader()
        for row in tests:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in row.items()})

    # 4. domain distance vs accuracy drop
    imdb_tokens = [w for toks in T_train for w in toks]
    acc = {(r["model"], r["test_set"]): r["accuracy"] for r in metrics}
    dist = {}
    for s in sets:
        if s == "imdb_val":
            continue
        toks = [w for t in T[s] for w in t]
        mean, sd, n = js_divergence(toks, imdb_tokens, n_tokens=20000, repeats=10)
        dist[s] = {"js_divergence": mean, "js_sd": sd, "tokens_per_sample": n,
                   "drop_baseline": acc[("baseline", "imdb_test")] - acc[("baseline", s)],
                   "drop_combined": acc[("combined", "imdb_test")] - acc[("combined", s)]}
    targets = [s for s in dist if s != "imdb_test"]
    corr = {}
    for m in ("baseline", "combined"):
        rho, p = spearmanr([dist[s]["js_divergence"] for s in targets],
                           [dist[s][f"drop_{m}"] for s in targets])
        corr[m] = {"spearman_rho": float(rho), "p_value": float(p), "n_domains": len(targets)}
    with open(os.path.join(RESULTS, "domain_distance.json"), "w", newline="\n") as f:
        json.dump({"distances": dist, "spearman": corr,
                   "note": "JS divergence in bits from IMDB training text; equal-sized token "
                           "samples, mean of 10 repeats. imdb_test is the in-domain reference."}, f, indent=2)
    plot(dist, targets, corr)

    # summary
    for s in sets:
        print(s, " ".join(f"{m}={acc[(m, s)]:.3f}" for m in models))
    for s, d in dist.items():
        print(f"{s:<20} JS={d['js_divergence']:.4f}±{d['js_sd']:.4f} drop base={100 * d['drop_baseline']:+.1f} "
              f"comb={100 * d['drop_combined']:+.1f}")
    print("spearman:", corr)
    print(f"done in {time.time() - t0:.0f}s")


def plot(dist, targets, corr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=200)
    for m, color, marker in (("baseline", "#9a9a9a", "o"), ("combined", "#1f3f66", "s")):
        xs = [dist[s]["js_divergence"] for s in targets]
        ys = [100 * dist[s][f"drop_{m}"] for s in targets]
        ax.scatter(xs, ys, color=color, marker=marker, s=28, zorder=3,
                   label=f"{m.capitalize()} (Spearman ρ = {corr[m]['spearman_rho']:.2f})")
    for s in targets:
        ax.annotate(LABELS[s], (dist[s]["js_divergence"], 100 * dist[s]["drop_baseline"]),
                    textcoords="offset points", xytext=(5, 4), fontsize=7, color="#333")
    ax.set_xlabel("Jensen–Shannon divergence from IMDB (bits)", fontsize=8)
    ax.set_ylabel("Accuracy drop from IMDB test (points)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout()
    os.makedirs(os.path.join(RESULTS, "figures"), exist_ok=True)
    fig.savefig(os.path.join(RESULTS, "figures", "distance_vs_drop.png"))


if __name__ == "__main__":
    main()
