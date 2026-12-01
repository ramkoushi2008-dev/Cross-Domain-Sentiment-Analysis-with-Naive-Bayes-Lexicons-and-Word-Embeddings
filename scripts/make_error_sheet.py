"""Create the error-analysis labelling sheets (proposal, method 5).

Pass 1 (now):
    python scripts/make_error_sheet.py
  Samples 30 errors per test set (IMDB test + each target domain): 10 from each of the
  baseline, the best single feature design on validation (+ Hu & Liu, flipped) and the
  combined model, using the predictions saved by run_statistics.py. Writes
    annotation/error_labels_pass1.xlsx       - the sheet to label (contains review text:
                                               git-ignored, never committed)
    results/error_analysis/sample_manifest.csv - which items were sampled (no text)

Pass 2 (at least 7 days after finishing pass 1):
    python scripts/make_error_sheet.py --pass2
  Writes annotation/error_labels_pass2.xlsx with a random 10% of the items, in a new
  order and without the pass-1 labels, for the agreement check.

Existing sheets are never overwritten, so labels cannot be lost by re-running.
"""
import argparse
import csv
import datetime as dt
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from sentiment.annotation import CAUSES, sample_errors
from sentiment.data import TARGET_DOMAINS, load_imdb, load_target
from sentiment.preprocess import clean, tokenize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANN = os.path.join(ROOT, "annotation")
OUT = os.path.join(ROOT, "results", "error_analysis")
MANIFEST = os.path.join(OUT, "sample_manifest.csv")
MODELS = {"baseline": "baseline", "best_single": "+hu_liu_flip_k2", "combined": "combined"}
PER_MODEL = 10
PASS2_SHARE = 0.10
MIN_GAP_DAYS = 7
LABEL = {1: "positive", 0: "negative"}

GUIDE_ROWS = [
    ("negation", "A negation changes the meaning and the model misses it: \"not bad at all\", \"won't disappoint\", \"no complaints\"."),
    ("contrast", "The text weighs two sides and the verdict sits in one part: \"great cast, but a boring story\", \"my only complaint is...\"."),
    ("sarcasm", "The literal words say the opposite of what is meant: \"oh great, it broke on day two\"."),
    ("context_dependent_polarity", "A word's polarity depends on the domain or what it describes: \"unpredictable plot\" vs \"unpredictable steering\", \"thin laptop\" vs \"thin plot\"."),
    ("domain_vocabulary", "The sentiment is carried by words the movie-trained model does not know or reads wrongly: \"returned it\", \"stopped working\", \"profit rose\", food or product terms."),
    ("other", "None of the above, e.g. mixed or neutral text, very short text, or a wrong gold label (also mark gold_label_wrong = yes)."),
]


def load_sets():
    sets = {"imdb_test": load_imdb("test")}
    for d in TARGET_DOMAINS:
        try:
            sets[d] = load_target(d)
        except FileNotFoundError:
            print(f"skip {d}: data not available")
    return sets


def read_predictions(name):
    with open(os.path.join(ROOT, "results", "predictions", f"{name}.csv")) as f:
        return list(csv.DictReader(f))


def build_manifest():
    sets = load_sets()
    items = []
    for s, docs in sets.items():
        preds = read_predictions(s)
        assert len(preds) == len(docs), f"{s}: predictions out of date, rerun run_statistics.py"
        gold = [int(p["gold"]) for p in preds]
        assert gold == [l for _, l in docs], f"{s}: label mismatch with saved predictions"
        cols = {m: [int(p[col]) for p in preds] for m, col in MODELS.items()}
        sample = sample_errors(gold, cols, list(MODELS), per_model=PER_MODEL, seed=42)
        rng = random.Random(f"order-{s}")
        rng.shuffle(sample)                      # hide which model each item came from
        for i, src in sample:
            items.append({"item_id": f"{s}-{i}", "test_set": s, "index": i, "sampled_from": src,
                          "gold": gold[i], "n_tokens": len(tokenize(docs[i][0])),
                          **{f"pred_{m}": cols[m][i] for m in MODELS},
                          "text": clean(docs[i][0]).strip()})
    return items


def write_sheet(path, items, show_predictions):
    wb = Workbook()
    ws = wb.active
    ws.title = "Label"
    head = ["item_id", "test_set", "gold", "text", "cause", "second_cause", "gold_label_wrong", "notes"]
    if show_predictions:
        head += [f"pred_{m}" for m in MODELS]
    ws.append(head)
    for it in items:
        row = [it["item_id"], it["test_set"], LABEL[it["gold"]], it["text"][:32000], "", "", "", ""]
        if show_predictions:
            row += [LABEL[it[f"pred_{m}"]] for m in MODELS]
        ws.append(row)
    widths = {"A": 22, "B": 18, "C": 10, "D": 95, "E": 26, "F": 26, "G": 16, "H": 30, "I": 12, "J": 12, "K": 12}
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    fill = PatternFill("solid", fgColor="DCE6F1")
    for c in ws[1]:
        c.font = Font(bold=True)
        c.fill = fill
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "E2"
    n = len(items) + 1
    for col, options in (("E", CAUSES), ("F", CAUSES), ("G", ["yes", "no"])):
        dv = DataValidation(type="list", formula1='"' + ",".join(options) + '"', allow_blank=True,
                            showErrorMessage=True, errorTitle="Invalid label",
                            error="Pick a value from the list (see the Guide sheet).")
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{n}")

    g = wb.create_sheet("Guide")
    g.append(["cause", "use when"])
    for r in GUIDE_ROWS:
        g.append(list(r))
    g.append([])
    g.append(["rules", "Pick ONE primary cause: the reason the classifier most likely failed. Use second_cause only "
                       "if a second reason clearly also applies. Judge from the text, not from which model failed. "
                       "Full guide: annotation/GUIDE.md"])
    g.column_dimensions["A"].width = 28
    g.column_dimensions["B"].width = 110
    for c in g[1]:
        c.font = Font(bold=True)
        c.fill = fill
    for row in g.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    wb.save(path)


def make_pass1():
    path = os.path.join(ANN, "error_labels_pass1.xlsx")
    if os.path.exists(path):
        sys.exit(f"{os.path.relpath(path, ROOT)} already exists; not overwriting your labels.")
    items = build_manifest()
    os.makedirs(ANN, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    with open(MANIFEST, "w", newline="") as f:
        cols = [k for k in items[0] if k != "text"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(items)
    write_sheet(path, items, show_predictions=True)
    per_set = {}
    for it in items:
        per_set[it["test_set"]] = per_set.get(it["test_set"], 0) + 1
    print(f"wrote {os.path.relpath(path, ROOT)}: {len(items)} errors {per_set}")
    print(f"wrote {os.path.relpath(MANIFEST, ROOT)}")


def make_pass2():
    path = os.path.join(ANN, "error_labels_pass2.xlsx")
    p1 = os.path.join(ANN, "error_labels_pass1.xlsx")
    if os.path.exists(path):
        sys.exit(f"{os.path.relpath(path, ROOT)} already exists; not overwriting your labels.")
    if not os.path.exists(p1):
        sys.exit("Pass 1 sheet not found; create and label it first.")
    finished = dt.datetime.fromtimestamp(os.path.getmtime(p1))
    gap = (dt.datetime.now() - finished).days
    if gap < MIN_GAP_DAYS:
        sys.exit(f"Pass 1 was last saved {gap} day(s) ago; wait until "
                 f"{(finished + dt.timedelta(days=MIN_GAP_DAYS)).date()} so the re-labelling is independent.")
    items = {it["item_id"]: it for it in build_manifest()}
    rng = random.Random("pass2")
    chosen = rng.sample(sorted(items), max(1, round(PASS2_SHARE * len(items))))
    with open(os.path.join(OUT, "pass2_items.csv"), "w", newline="") as f:
        f.write("item_id\n" + "\n".join(chosen) + "\n")
    write_sheet(path, [items[i] for i in chosen], show_predictions=False)
    print(f"wrote {os.path.relpath(path, ROOT)}: {len(chosen)} items, without pass-1 labels")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pass2", action="store_true", help="create the re-labelling sheet (10%%)")
    if ap.parse_args().pass2:
        make_pass2()
    else:
        make_pass1()
