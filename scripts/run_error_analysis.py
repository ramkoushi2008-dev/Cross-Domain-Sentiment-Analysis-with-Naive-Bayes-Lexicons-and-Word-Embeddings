"""Summarise the labelled errors and the re-labelling agreement (proposal, method 5).

Reads annotation/error_labels_pass1.xlsx (and pass2 when present) and writes text-free
results that can be committed:
  results/error_analysis/labels_pass1.csv   - item_id + labels only
  results/error_analysis/causes_by_domain.csv
  results/error_analysis/causes_by_model.csv - cause shares among each model's errors
                                                (items sampled from that model)
  results/error_analysis/fixed_by_combined.csv - share of sampled baseline errors the
                                                combined model fixes, by cause
  results/error_analysis/agreement.json     - Cohen's kappa between pass 1 and pass 2

    python scripts/run_error_analysis.py
Partially labelled sheets are fine: only labelled rows are counted.
"""
import csv
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openpyxl import load_workbook

from sentiment.annotation import CAUSES, cohen_kappa

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANN = os.path.join(ROOT, "annotation")
OUT = os.path.join(ROOT, "results", "error_analysis")
MODELS = ["baseline", "best_single", "combined"]


def read_labels(path):
    """item_id -> {cause, second_cause, gold_label_wrong}; rows without a cause are skipped."""
    ws = load_workbook(path, read_only=True)["Label"]
    rows = ws.iter_rows(values_only=True)
    head = list(next(rows))
    out, bad = {}, []
    for r in rows:
        rec = dict(zip(head, r))
        cause = (rec.get("cause") or "").strip()
        if not cause:
            continue
        second = (rec.get("second_cause") or "").strip()
        if cause not in CAUSES or (second and second not in CAUSES):
            bad.append(rec["item_id"])
            continue
        out[rec["item_id"]] = {"cause": cause, "second_cause": second,
                               "gold_label_wrong": (rec.get("gold_label_wrong") or "").strip()}
    if bad:
        print(f"WARNING: {len(bad)} rows with labels outside the scheme skipped: {bad[:5]}")
    return out


def write_table(name, rows, cols):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in r.items()})


def main():
    p1_path = os.path.join(ANN, "error_labels_pass1.xlsx")
    if not os.path.exists(p1_path):
        sys.exit("No pass-1 sheet; run scripts/make_error_sheet.py first.")
    with open(os.path.join(OUT, "sample_manifest.csv")) as f:
        manifest = {r["item_id"]: r for r in csv.DictReader(f)}
    p1 = read_labels(p1_path)
    print(f"pass 1: {len(p1)} of {len(manifest)} items labelled")
    if not p1:
        return

    with open(os.path.join(OUT, "labels_pass1.csv"), "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["item_id", "cause", "second_cause", "gold_label_wrong"])
        for i, lab in sorted(p1.items()):
            w.writerow([i, lab["cause"], lab["second_cause"], lab["gold_label_wrong"]])

    # cause distribution per test set
    by_set = defaultdict(Counter)
    for i, lab in p1.items():
        by_set[manifest[i]["test_set"]][lab["cause"]] += 1
    rows = []
    for s, c in by_set.items():
        n = sum(c.values())
        rows.append({"test_set": s, "n": n, **{k: c[k] / n for k in CAUSES}})
    write_table("causes_by_domain.csv", rows, ["test_set", "n", *CAUSES])

    # cause shares among each model's errors. Only the items sampled FROM that model are a
    # random sample of its errors; counting every item it got wrong would over-weight the
    # errors it shares with the other models.
    rows = []
    for m in MODELS:
        c = Counter(lab["cause"] for i, lab in p1.items() if manifest[i]["sampled_from"] == m)
        n = sum(c.values())
        if n:
            rows.append({"model": m, "n_errors": n, **{k: c[k] / n for k in CAUSES}})
    write_table("causes_by_model.csv", rows, ["model", "n_errors", *CAUSES])

    # which baseline errors does the combined model fix, by cause? Uses only the items
    # sampled from the baseline's errors (items sampled from the combined model's errors
    # are wrong under it by construction and would bias the share downwards).
    rows = []
    for k in CAUSES:
        base_wrong = [i for i, lab in p1.items() if lab["cause"] == k
                      and manifest[i]["sampled_from"] == "baseline"]
        fixed = [i for i in base_wrong if manifest[i]["pred_combined"] == manifest[i]["gold"]]
        if base_wrong:
            rows.append({"cause": k, "baseline_errors": len(base_wrong), "fixed_by_combined": len(fixed),
                         "share_fixed": len(fixed) / len(base_wrong)})
    write_table("fixed_by_combined.csv", rows, ["cause", "baseline_errors", "fixed_by_combined", "share_fixed"])

    gold_wrong = sum(1 for lab in p1.values() if lab["gold_label_wrong"] == "yes")
    print(f"gold label judged wrong: {gold_wrong} of {len(p1)}")

    # agreement between passes
    p2_path = os.path.join(ANN, "error_labels_pass2.xlsx")
    if os.path.exists(p2_path):
        p2 = read_labels(p2_path)
        both = sorted(set(p1) & set(p2))
        if both:
            a, b = [p1[i]["cause"] for i in both], [p2[i]["cause"] for i in both]
            res = {"n_items": len(both), "observed_agreement": sum(x == y for x, y in zip(a, b)) / len(both),
                   "cohen_kappa": cohen_kappa(a, b),
                   "disagreements": [{"item_id": i, "pass1": p1[i]["cause"], "pass2": p2[i]["cause"]}
                                     for i in both if p1[i]["cause"] != p2[i]["cause"]]}
            with open(os.path.join(OUT, "agreement.json"), "w", newline="\n") as f:
                json.dump(res, f, indent=2)
            print(f"agreement on {len(both)} items: observed {res['observed_agreement']:.2f}, "
                  f"kappa {res['cohen_kappa']:.2f}")
    else:
        print("pass 2 not created yet (python scripts/make_error_sheet.py --pass2, >= 7 days after pass 1)")

    for r in csv.DictReader(open(os.path.join(OUT, "causes_by_domain.csv"))):
        print(r)


if __name__ == "__main__":
    main()
