"""Regenerate the cross-domain part of README.md from the result files.

Everything between the markers <!-- results:start --> and <!-- results:end --> is
rewritten, so the README's numbers always match results/ (the IMDB-only sections above
the markers do not depend on the target domains).

    python scripts/update_readme_results.py
"""
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
START, END = "<!-- results:start -->", "<!-- results:end -->"
SETS = ["imdb_test", "amazon_dvd", "amazon_books", "yelp", "amazon_kitchen", "amazon_electronics", "finphrase"]
NAME = {"imdb_test": "IMDB test", "amazon_dvd": "DVD", "amazon_books": "Books", "yelp": "Yelp",
        "amazon_kitchen": "Kitchen", "amazon_electronics": "Electr.", "finphrase": "Fin. news", "imdb_2k": "IMDB control"}
MODEL = {"baseline": "Baseline", "+hu_liu": "+ Hu & Liu", "+expanded": "+ Expanded", "NOT_k2": "NOT_ k = 2",
         "+hu_liu_flip_k2": "+ Hu & Liu, flipped", "combined": "**Combined**"}


def rcsv(n):
    with open(os.path.join(RES, n), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def rjson(n):
    with open(os.path.join(RES, n), encoding="utf-8") as f:
        return json.load(f)


def p(v):
    v = float(v)
    return "<0.001" if v < 0.001 else f"{v:.3f}"


def build():
    acc = {r["model"]: r for r in rcsv("accuracy_by_domain.csv")}
    met = {(r["model"], r["test_set"]): r for r in rcsv("metrics_by_domain.csv")}
    mcn = {(r["test_set"], r["model_a"], r["model_b"]): r for r in rcsv("mcnemar_tests.csv")}
    dist = rjson("domain_distance.json")
    pol = {r["domain"]: r for r in rcsv("polarity_stability.csv")}
    emb = rcsv("embedding_vs_learned.csv")
    lengths = rcsv("accuracy_by_length.csv")
    ad = rcsv("adaptation_by_domain.csv")
    adj = rjson("adaptation.json")
    L = []
    a = lambda m, s: float(acc[m][s])

    L += ["### Cross-domain results", "",
          "All models are trained once on the 20,000 IMDB training reviews and tested on IMDB and six target "
          "domains (balanced samples; Drugs.com unavailable). Settings come from validation tuning (expansion "
          "margin 0.15, negation k = 2). The full write-up, with figures, is `report/final_report.pdf`; every "
          "number below is generated from `results/` by `scripts/update_readme_results.py`.", "",
          "| Model | " + " | ".join(NAME[s] for s in SETS) + " | Mean (6) |",
          "|---" * (len(SETS) + 2) + "|"]
    for m in MODEL:
        if m == "baseline":
            cells = [f"{a(m, s):.3f}" for s in SETS]
        else:
            cells = []
            for s in SETS:
                sig = float(mcn[(s, "baseline", m)]["p_holm"]) < 0.05
                cells.append(f"{100 * (a(m, s) - a('baseline', s)):+.1f}{'*' if sig else ''}")
        L.append(f"| {MODEL[m]} | " + " | ".join(cells) + f" | {float(acc[m]['mean_target_domains']):.3f} |")
    L += ["", "First row: baseline accuracy; other rows: change vs the baseline in points, * = significant "
              "(exact McNemar, Holm-corrected over the 15 model pairs per test set). All accuracies with 95% "
              "bootstrap intervals, per-class precision/recall and confusion matrices: `results/metrics_by_domain.csv`.", ""]
    rec = lambda m, s: float(met[(m, s)]["recall_pos"])
    L += [f"- The combined model is significantly better than the baseline on every test set; the mean over the "
          f"target domains rises from {float(acc['baseline']['mean_target_domains']):.3f} to "
          f"{float(acc['combined']['mean_target_domains']):.3f}.",
          f"- Outside movies the baseline mostly misses positive texts: positive recall "
          f"{rec('baseline', 'amazon_electronics'):.2f} (electronics), {rec('baseline', 'amazon_kitchen'):.2f} "
          f"(kitchen), {rec('baseline', 'yelp'):.2f} (Yelp), against negative recall of about 0.9.",
          f"- The GloVe expansion never differs significantly from Hu & Liu alone; Hu & Liu's gain on books is not "
          f"significant (p = {p(mcn[('amazon_books', 'baseline', '+hu_liu')]['p_holm'])}).", ""]

    L += ["### Domain distance vs accuracy drop (`results/domain_distance.json`)", "",
          "Jensen–Shannon divergence between each domain's unigram distribution and IMDB training text, on equal "
          "20,000-token samples (mean of 10 repeats); IMDB test gives the in-domain floor.", "",
          "| Domain | JS (bits) | Drop, baseline | Drop, combined |", "|---|---|---|---|"]
    for s in SETS:
        d = dist["distances"][s]
        L.append(f"| {NAME[s]} | {d['js_divergence']:.3f} | "
                 + ("– | – |" if s == "imdb_test" else f"{100 * d['drop_baseline']:.1f} | {100 * d['drop_combined']:.1f} |"))
    sp = dist["spearman"]
    L += ["", f"Spearman ρ between distance and drop: {sp['baseline']['spearman_rho']:.2f} (p = "
              f"{sp['baseline']['p_value']:.3f}) for the baseline, {sp['combined']['spearman_rho']:.2f} (p = "
              f"{sp['combined']['p_value']:.3f}) for the combined model, over six domains.", "",
          "![Distance vs drop](results/figures/distance_vs_drop.png)", ""]

    order = ["imdb_2k", "amazon_dvd", "amazon_books", "yelp", "amazon_electronics", "amazon_kitchen", "finphrase"]
    L += ["### Word polarity across domains (`results/polarity_*.csv`, `results/embedding_vs_learned.csv`)", "",
          "Learned polarity = smoothed log P(w|pos) − log P(w|neg) on a domain's own texts (words seen ≥ 10 times; "
          "|polarity| ≥ 0.7 is strong). The IMDB control is 2,000 IMDB test reviews, the same size as each target "
          "sample, so its column shows sampling noise alone.", "",
          "| | " + " | ".join(NAME[d] for d in order) + " |", "|---" * (len(order) + 1) + "|",
          "| Polarity correlation with IMDB | " + " | ".join(f"{float(pol[d]['spearman_vs_imdb']):.3f}" for d in order) + " |",
          "| Strong IMDB words that flip | " + " | ".join(f"{100 * float(pol[d]['strong_flipped']):.1f}%" for d in order) + " |",
          "| Hu & Liu words agreeing strongly | " + " | ".join(
              (f"{float(pol[d]['hu_liu_strong_agree']):.3f}" if int(pol[d]["hu_liu_words_present"]) >= 50 else "–")
              for d in order) + " |", ""]
    e = {(r["domain"], r["words"]): r for r in emb}
    L += ["Sign agreement of the leave-one-out GloVe polarity with each domain's learned polarity, on strongly "
          "polar words:", "",
          "| Words | " + " | ".join(NAME.get(d, d) for d in order) + " |", "|---" * (len(order) + 1) + "|"]
    for grp, label in (("lexicon", "Hu & Liu words: GloVe / Hu & Liu label"), ("other", "Other words: GloVe")):
        cells = []
        for d in order:
            r = e.get((d, grp))
            if not r or not r["glove_sign_agrees_on_strong"]:
                cells.append("–")
            elif grp == "lexicon":
                cells.append(f"{float(r['glove_sign_agrees_on_strong']):.2f} / {float(r['hu_liu_sign_agrees_on_strong']):.2f}")
            else:
                cells.append(f"{float(r['glove_sign_agrees_on_strong']):.2f}")
        L.append(f"| {label} | " + " | ".join(cells) + " |")
    L += ["", "For lexicon words GloVe nearly matches the hand-built labels; for all other words it is close to "
              "chance, which is why the GloVe-expanded lexicon adds nothing. Context-dependent words, the polarity "
              "flip table and contradicted lexicon words are in `results/context_words.csv`, "
              "`results/polarity_flip_table.csv` and `results/lexicon_word_stability.csv`.", ""]

    L += ["### Accuracy by text length (`results/accuracy_by_length.csv`)", "",
          "| Test set | < 50 tokens | 50–149 | 150–299 | ≥ 300 |", "|---|---|---|---|---|"]
    bands = ["0-49", "50-149", "150-299", "300+"]
    for s in SETS:
        by = {r["band"]: r for r in lengths if r["test_set"] == s}
        L.append(f"| {NAME[s]} | " + " | ".join(
            (f"{float(by[b]['acc_baseline']):.3f} / {float(by[b]['acc_combined']):.3f}"
             if b in by and by[b]["too_small"] == "False" else "–") for b in bands) + " |")
    L += ["", "Baseline / combined accuracy; bands under 100 texts omitted.", ""]

    g = {(r["features"], r["domain"], r["variant"]): r for r in ad}
    doms = ["amazon_dvd", "amazon_books", "yelp", "amazon_kitchen", "amazon_electronics", "finphrase"]
    mean = adj["mean_over_targets"]
    L += ["### Extension: unsupervised domain adaptation (`results/adaptation_by_domain.csv`, `results/adaptation.json`)", "",
          "The IMDB model is adapted to each target domain using that domain's texts **without their labels** "
          "(labels only score the result). Four variants: the source model as is; **balance**, class-mass "
          "normalisation (Zhu et al., 2003), which shifts the decision threshold so that half of the target texts "
          "are predicted positive, as in training; **EM**, semi-supervised Naive Bayes (Nigam et al., 2000), which "
          "re-estimates word probabilities from the target texts' guessed labels; and **EM + balance**. Balance "
          "assumes the target's class balance is like the source's, which holds for these balanced test sets. The "
          "weight of the target texts in EM is chosen leave-one-domain-out, so no test label picks it.", "",
          "| Combined model | " + " | ".join(NAME[d] for d in doms) + " | Mean |", "|---" * (len(doms) + 2) + "|"]
    for v, label in (("source", "Source"), ("balance", "+ balance"), ("em", "+ EM"), ("em+bal", "+ EM + balance")):
        cells = []
        for d in doms:
            r = g[("combined", d, v)]
            if v == "source":
                cells.append(f"{float(r['accuracy']):.3f}")
            else:
                sig = r["p_vs_source"] and float(r["p_vs_source"]) < 0.05
                cells.append(f"{float(r['change_vs_source_points']):+.1f}{'*' if sig else ''}")
        L.append(f"| {label} | " + " | ".join(cells) + f" | {mean['combined'][v]:.3f} |")
    el_s, el_b = g[("combined", "amazon_electronics", "source")], g[("combined", "amazon_electronics", "balance")]
    L += ["", "Change vs the source model in points; * = significant (exact McNemar, uncorrected).", "",
          f"- **Plain EM collapses**: starting from a model biased toward negative, it trusts its own guesses and "
          f"drifts until almost every text is negative (mean {mean['combined']['em']:.3f}).",
          f"- **Re-centring the threshold helps most** (mean {mean['combined']['source']:.3f} → "
          f"{mean['combined']['balance']:.3f}); on electronics positive recall rises from "
          f"{float(el_s['pos_recall']):.2f} to {float(el_b['pos_recall']):.2f}. Much of the cross-domain error is a "
          "miscalibrated decision threshold rather than missing knowledge.",
          f"- **EM + balance adds nothing beyond balance** (mean {mean['combined']['em+bal']:.3f}): the new target "
          "words it learns from 2,000 unlabelled texts are mostly brand and product names (*router*, *netgear*, "
          "*warranty* negative; *cupcakes*, *gelato* positive), topic associations rather than sentiment, echoing "
          "the GloVe expansion.", ""]
    return "\n".join(L)


def main():
    path = os.path.join(ROOT, "README.md")
    s = open(path, encoding="utf-8").read()
    if START not in s or END not in s:
        raise SystemExit("README markers not found")
    head, rest = s.split(START, 1)
    _, tail = rest.split(END, 1)
    open(path, "w", encoding="utf-8", newline="\n").write(head + START + "\n" + build() + "\n" + END + tail)
    print("README results updated")


if __name__ == "__main__":
    main()
