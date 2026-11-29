"""Accuracy by text length (proposal, Dataset section).

Domains range from 25-token financial sentences to 270-token movie reviews, and length
affects how much evidence Naive Bayes has. Accuracy is reported per length band for the
baseline and the combined model, using the saved predictions of run_statistics.py.
Bands with fewer than 100 texts are reported but marked as too small.

    python scripts/run_statistics.py      # (once, to create results/predictions/)
    python scripts/run_length_bands.py
Output: results/accuracy_by_length.csv
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sentiment.data import TARGET_DOMAINS, load_imdb, load_target, train_val_split
from sentiment.preprocess import tokenize
from sentiment.stats import bootstrap_ci

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
BANDS = [(0, 50), (50, 150), (150, 300), (300, 10 ** 9)]
MIN_N = 100
MODELS = ("baseline", "combined")


def band_name(lo, hi):
    return f"{lo}+" if hi >= 10 ** 9 else f"{lo}-{hi - 1}"


def main():
    _, val = train_val_split(load_imdb("train"), n_val=5000, seed=42)
    sets = {"imdb_val": val, "imdb_test": load_imdb("test")}
    for d in TARGET_DOMAINS:
        try:
            sets[d] = load_target(d)
        except FileNotFoundError:
            pass
    rows = []
    for s, docs in sets.items():
        with open(os.path.join(RESULTS, "predictions", f"{s}.csv")) as f:
            preds = list(csv.DictReader(f))
        assert len(preds) == len(docs), f"{s}: predictions out of date, rerun run_statistics.py"
        lengths = [len(tokenize(t)) for t, _ in docs]
        assert all(int(p["gold"]) == l for p, (_, l) in zip(preds, docs)), f"{s}: label mismatch"
        for lo, hi in BANDS:
            idx = [i for i, n in enumerate(lengths) if lo <= n < hi]
            if not idx:
                continue
            row = {"test_set": s, "band": band_name(lo, hi), "n": len(idx),
                   "too_small": len(idx) < MIN_N}
            gold = [int(preds[i]["gold"]) for i in idx]
            for m in MODELS:
                pr = [int(preds[i][m]) for i in idx]
                row[f"acc_{m}"] = sum(p == g for p, g in zip(pr, gold)) / len(idx)
                lo_ci, hi_ci = bootstrap_ci(gold, pr)
                row[f"ci_{m}"] = f"[{lo_ci:.3f}, {hi_ci:.3f}]"
            rows.append(row)
    with open(os.path.join(RESULTS, "accuracy_by_length.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    for r in rows:
        flag = "  (n<100)" if r["too_small"] else ""
        print(f"{r['test_set']:<20}{r['band']:>8} n={r['n']:<6} base={r['acc_baseline']:.3f} "
              f"comb={r['acc_combined']:.3f}{flag}")


if __name__ == "__main__":
    main()
