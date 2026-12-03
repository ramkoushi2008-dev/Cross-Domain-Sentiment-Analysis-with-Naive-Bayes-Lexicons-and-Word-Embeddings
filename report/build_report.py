"""Build the final project report (PDF) from the result files.

Every table is read from results/, so the report always matches the committed results.
The error-analysis section fills itself in once results/error_analysis/ holds labels
(scripts/run_error_analysis.py); until then it is marked as pending and the report is
stamped DRAFT.

    python report/build_report.py
Output: report/final_report.pdf, results/figures/accuracy_by_domain.png
"""
import csv
import datetime as dt
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
OUT = os.path.join(ROOT, "report", "final_report.pdf")
EA = os.path.join(RES, "error_analysis")

SETS = ["imdb_test", "amazon_dvd", "amazon_books", "yelp", "amazon_kitchen", "amazon_electronics", "finphrase"]
TARGETS = SETS[1:]
SET_NAME = {"imdb_val": "IMDB val", "imdb_test": "IMDB test", "amazon_dvd": "DVD", "amazon_books": "Books",
            "yelp": "Yelp", "amazon_kitchen": "Kitchen", "amazon_electronics": "Electronics",
            "finphrase": "Fin. news", "imdb": "IMDB", "imdb_2k": "IMDB control"}
MODEL_NAME = {"baseline": "Baseline", "+hu_liu": "+ Hu & Liu", "+expanded": "+ Expanded lexicon",
              "NOT_k2": "NOT_ next 2 words", "+hu_liu_flip_k2": "+ Hu & Liu, flipped", "combined": "Combined"}
MODELS = list(MODEL_NAME)
SHORT = {"amazon_electronics": "Electr.", "imdb_2k": "IMDB control"}


# ------------------------------------------------------------------------- data
def rcsv(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def rjson(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return json.load(f)


stats = {r["domain"]: r for r in rcsv("dataset_stats.csv")}
hw = rjson("homework_reproduction.json")
acc = {r["model"]: {k: float(v) for k, v in r.items() if k != "model"} for r in rcsv("accuracy_by_domain.csv")}
metrics = {(r["model"], r["test_set"]): r for r in rcsv("metrics_by_domain.csv")}
ktune = rcsv("negation_k_tuning.csv")
expn = rjson("expansion_imdb.json")
mcn = {(r["test_set"], r["model_a"], r["model_b"]): r for r in rcsv("mcnemar_tests.csv")}
dist = rjson("domain_distance.json")
polstab = {r["domain"]: r for r in rcsv("polarity_stability.csv")}
ctx = {r["word"]: r for r in rcsv("context_words.csv")}
flip = {r["word"]: r for r in rcsv("polarity_flip_table.csv")}
lexstab = {r["word"]: r for r in rcsv("lexicon_word_stability.csv")}
polsum = rjson("polarity_summary.json")
lengths = rcsv("accuracy_by_length.csv")
neg = rjson("negation_imdb.json")
manifest = list(csv.DictReader(open(os.path.join(EA, "sample_manifest.csv"))))
adapt = {(r["features"], r["domain"], r["variant"]): r for r in rcsv("adaptation_by_domain.csv")}
adapt_j = rjson("adaptation.json")
embl = {(r["domain"], r["words"]): r for r in rcsv("embedding_vs_learned.csv")}
labelled = os.path.exists(os.path.join(EA, "causes_by_domain.csv"))
agreement = rjson("error_analysis/agreement.json") if os.path.exists(os.path.join(EA, "agreement.json")) else None
FINAL = labelled and agreement is not None


def a(model, s):
    return acc[model][s]


def p_holm(s, x, y):
    r = mcn.get((s, x, y)) or mcn.get((s, y, x))
    return float(r["p_holm"])


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


# ------------------------------------------------------------------------- figures
def figure_accuracy():
    path = os.path.join(FIG, "accuracy_by_domain.png")
    show = [("baseline", "#b9b9b9"), ("NOT_k2", "#8fb3d9"), ("+hu_liu", "#4a7fb5"), ("combined", "#1f3f66")]
    x = np.arange(len(SETS))
    fig, ax = plt.subplots(figsize=(7.2, 2.8), dpi=200)
    for i, (m, c) in enumerate(show):
        ax.bar(x + (i - 1.5) * 0.2, [a(m, s) for s in SETS], 0.2, label=MODEL_NAME[m], color=c)
    ax.axhline(0.5, color="#888", lw=0.8, ls="--")
    ax.set_xlim(-0.95, len(SETS) - 0.5)
    ax.text(-0.9, 0.505, "chance", fontsize=7, color="#666")
    ax.set_xticks(x, [SET_NAME[s].replace(" ", "\n", 1) if s == "imdb_test" else SET_NAME[s] for s in SETS], fontsize=8)
    ax.set_ylim(0.45, 0.88)
    ax.set_ylabel("Accuracy", fontsize=8)
    ax.tick_params(axis="y", labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=7, ncol=4, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


# ------------------------------------------------------------------------- styles
fdir = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
for n, f in [("Serif", "DejaVuSerif.ttf"), ("Serif-B", "DejaVuSerif-Bold.ttf"), ("Serif-I", "DejaVuSerif-Italic.ttf"),
             ("Serif-BI", "DejaVuSerif-BoldItalic.ttf"), ("Sans", "DejaVuSans.ttf"),
             ("Sans-B", "DejaVuSans-Bold.ttf"), ("Mono", "DejaVuSansMono.ttf")]:
    pdfmetrics.registerFont(TTFont(n, os.path.join(fdir, f)))
pdfmetrics.registerFontFamily("Serif", normal="Serif", bold="Serif-B", italic="Serif-I", boldItalic="Serif-BI")

INK, ACCENT = colors.HexColor("#1a1a1a"), colors.HexColor("#1f3f66")
body = ParagraphStyle("body", fontName="Serif", fontSize=9.2, leading=12.6, textColor=INK, alignment=TA_JUSTIFY, spaceAfter=4)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=12, bulletIndent=2, spaceAfter=2)
h1 = ParagraphStyle("h1", fontName="Sans-B", fontSize=11.5, leading=14, textColor=ACCENT, spaceBefore=9, spaceAfter=4, keepWithNext=1)
h2 = ParagraphStyle("h2", fontName="Sans-B", fontSize=9.6, leading=12, textColor=INK, spaceBefore=5, spaceAfter=2, keepWithNext=1)
title_s = ParagraphStyle("title", fontName="Serif-B", fontSize=16.5, leading=21, alignment=TA_CENTER, spaceAfter=4)
sub = ParagraphStyle("sub", fontName="Sans", fontSize=9, leading=12, alignment=TA_CENTER, textColor=colors.HexColor("#444444"))
abstract = ParagraphStyle("abs", parent=body, fontSize=8.9, leading=12, leftIndent=18, rightIndent=18)
cell = ParagraphStyle("cell", fontName="Sans", fontSize=7.5, leading=9.3, textColor=INK)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Sans-B")
cap = ParagraphStyle("cap", fontName="Serif-I", fontSize=8, leading=10.5, textColor=colors.HexColor("#444444"), spaceBefore=2, spaceAfter=7)
ref = ParagraphStyle("ref", fontName="Serif", fontSize=7.8, leading=10, leftIndent=10, firstLineIndent=-10, spaceAfter=1.5)
pending = ParagraphStyle("pending", parent=body, backColor=colors.HexColor("#fff4d6"), borderColor=colors.HexColor("#e0b84c"),
                         borderWidth=0.6, borderPadding=6, spaceBefore=6, spaceAfter=10)
W = A4[0] - 4 * cm


def P(t, s=body):
    return Paragraph(t, s)


def B(t):
    return Paragraph(t, bullet, bulletText="•")


def table(rows, widths, bold_rows=(), caption=None):
    data = [[Paragraph(str(c), cellb if i == 0 or i in bold_rows else cell) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, hAlign="LEFT", repeatRows=1)
    st = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 1.8),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 1.8), ("LEFTPADDING", (0, 0), (-1, -1), 3),
          ("RIGHTPADDING", (0, 0), (-1, -1), 3), ("LINEABOVE", (0, 0), (-1, 0), 0.8, INK),
          ("LINEBELOW", (0, 0), (-1, 0), 0.5, INK), ("LINEBELOW", (0, -1), (-1, -1), 0.6, INK),
          ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2f7"))]
    st += [("BACKGROUND", (0, r), (-1, r), colors.HexColor("#f6f6f6")) for r in bold_rows]
    t.setStyle(TableStyle(st))
    return KeepTogether([t, P(caption, cap)]) if caption else t


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Sans", 7.5)
    canvas.setFillColor(colors.HexColor("#666666"))
    tag = "" if FINAL else "  ·  DRAFT: error analysis pending"
    canvas.drawString(2 * cm, 1.2 * cm, "CL2 Project P21: Cross-domain sentiment analysis" + tag)
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


# ------------------------------------------------------------------------- content
def build():
    fig_acc = figure_accuracy()
    fig_dist = os.path.join(FIG, "distance_vs_drop.png")
    base_t, comb_t = a("baseline", "imdb_test"), a("combined", "imdb_test")
    base_m, comb_m = a("baseline", "mean_target_domains"), a("combined", "mean_target_domains")
    drop_b = base_t - base_m
    drop_c = comb_t - comb_m
    rho = dist["spearman"]["baseline"]["spearman_rho"]
    rho_p = dist["spearman"]["baseline"]["p_value"]
    best_k = neg["best_k"]
    best_exp = expn["best_validation"]
    s = []

    s += [P("Cross-Domain Sentiment Analysis with Naive Bayes, Polarity Lexicons and Word Embeddings", title_s),
          P(f"Final project report · CL2 Project P21 · Ramkowshik (2025114011) · {dt.date.today():%d %B %Y}"
            + ("" if FINAL else " · <b>DRAFT</b>"), sub),
          P("Code, results and README: github.com/ramkoushi2008-dev/Cross-Domain-Sentiment-Analysis-with-Naive-Bayes-Lexicons-and-Word-Embeddings", sub),
          Spacer(1, 8)]

    s += [P("<b>Abstract.</b> A multinomial Naive Bayes classifier is trained on IMDB movie reviews and tested on "
            f"IMDB and six other domains: four Amazon product categories, Yelp restaurant reviews and financial news. "
            f"Features are added only as extra tokens, so each comparison isolates one design: polarity-lexicon "
            f"markers, a lexicon expanded with GloVe embeddings, and three negation methods. The combined model raises "
            f"IMDB test accuracy from {base_t:.3f} to {comb_t:.3f} and the mean over the target domains from "
            f"{base_m:.3f} to {comb_m:.3f}, and is significantly better than the baseline on every test set (McNemar, "
            f"Holm-corrected). Lexicon features transfer better than they help in-domain, while the embedding "
            f"expansion adds topical rather than evaluative words and gives no significant gain. Negation works best "
            f"with a short scope of {best_k} words. The accuracy drop grows with the Jensen–Shannon distance of a "
            f"domain from IMDB (Spearman ρ = {rho:.2f}, p = {rho_p:.3f}, six domains), word polarities become less "
            f"stable with distance, and outside movies the baseline mostly misses positive texts. As an extension, "
            f"unsupervised adaptation shows that re-centring the decision threshold on unlabelled target text helps "
            f"(mean {adapt_j['mean_over_targets']['combined']['source']:.3f} → "
            f"{adapt_j['mean_over_targets']['combined']['balance']:.3f}), while semi-supervised EM does not.",
            abstract), Spacer(1, 4)]

    # 1 ----------------------------------------------------------------------
    s += [P("1. Introduction", h1),
          P("A bag-of-words sentiment classifier treats every word on its own, and the words it learns depend on the "
            "domain it was trained on. A review calling a film \"not good\" still contains <i>good</i>, and "
            "<i>unpredictable</i> praises a plot but criticises a car's steering. This project trains one Naive Bayes "
            "classifier on movie reviews and asks three questions:"),
          B("<b>RQ1.</b> Which feature designs improve Naive Bayes over a plain bag-of-words baseline — polarity "
            "lexicon features, a lexicon expanded with word embeddings, or negation handling — and which negation "
            "method works best?"),
          B("<b>RQ2.</b> How well does each design transfer from movie reviews to other domains, and does the "
            "accuracy drop grow with the distance between domains?"),
          B("<b>RQ3.</b> How do word polarities compare across the lexicons, the embeddings and each domain's own "
            "data, and which linguistic phenomena explain the remaining errors?"),
          P("The scope is binary (positive/negative) classification of English text with one classifier. Models are "
            "trained on movie reviews only; the other domains are used only for testing and for measuring how word "
            "polarity changes. Neutral texts, other languages, aspect-level sentiment and neural classifiers are out "
            "of scope.")]

    # 2 ----------------------------------------------------------------------
    s += [P("2. Related work", h1),
          P("Pang et al. (2002) showed that Naive Bayes on bag-of-words features works well on movie reviews, and "
            "Wang and Manning (2012) confirmed it as a strong baseline; Pang and Lee (2008) survey the field. "
            "Lexicon-based methods (Turney, 2002; Hu and Liu, 2004; Taboada et al., 2011) give each word a prior "
            "polarity, but Wilson et al. (2005) showed that context, especially negation, often changes it. Negation "
            "handling ranges from simple scope marking (Das and Chen, 2001) to learned scope detection (Councill et "
            "al., 2010), surveyed by Wiegand et al. (2010). Classifiers trained on one domain lose accuracy on others "
            "(Blitzer et al., 2007; Pan et al., 2010), partly because words change polarity between domains (Wang et "
            "al., 2021). Embeddings can induce domain-specific lexicons (Hamilton et al., 2016), but standard "
            "embeddings place antonyms close together, which motivated sentiment-aware vectors (Maas et al., 2011). "
            "This project brings these threads together in one controlled comparison on a single interpretable "
            "classifier.")]

    # 3 ----------------------------------------------------------------------
    rows = [["Domain", "Source", "Pos / neg available", "Used", "Mean tokens"]]
    rows.append(["IMDB train / val / test", "Maas et al. (2011)", "12,500 / 12,500 per split",
                 f"{int(stats['imdb_train']['used']):,} / {int(stats['imdb_val']['used']):,} / {int(stats['imdb_test']['used']):,}",
                 f"{float(stats['imdb_train']['mean_tokens']):.0f} / {float(stats['imdb_val']['mean_tokens']):.0f} / {float(stats['imdb_test']['mean_tokens']):.0f}"])
    src = {"amazon_books": "Blitzer et al. (2007)", "amazon_dvd": "Blitzer et al. (2007)",
           "amazon_electronics": "Blitzer et al. (2007)", "amazon_kitchen": "Blitzer et al. (2007)",
           "yelp": "Zhang et al. (2015)", "finphrase": "Malo et al. (2014), 50% agreement"}
    for d in ["amazon_books", "amazon_dvd", "amazon_electronics", "amazon_kitchen", "yelp", "finphrase"]:
        r = stats[d]
        rows.append([SET_NAME[d], src[d], f"{int(r['raw_pos']):,} / {int(r['raw_neg']):,}", f"{int(r['used']):,}",
                     f"{float(r['mean_tokens']):.0f}"])
    rows.append(["Drug reviews", "Gräßer et al. (2018)", "withdrawn from UCI", "–", "–"])
    s += [P("3. Data", h1),
          P("All data is fetched by a download script and never committed. From the 25,000 IMDB training reviews a "
            "stratified validation set of 5,000 is held out (seed 42); <b>every tuning choice is made on it</b>, and "
            "the test sets are used only for final evaluation. Each target domain is a balanced sample of up to 1,000 "
            "texts per class."),
          table(rows, [3.6 * cm, 3.9 * cm, 3.6 * cm, 3.1 * cm, W - 14.2 * cm],
                caption="Table 1. Datasets after preprocessing (results/dataset_stats.csv). Yelp uses its test split."),
          P("<b>Changes from the proposal.</b> (i) The Stanford server was unreachable, so IMDB comes from the Hugging "
            "Face mirror <i>stanfordnlp/imdb</i> (same 50,000 labelled reviews). (ii) UCI withdrew the Drugs.com "
            "dataset from public download; its terms forbid redistribution, so unofficial copies were not used and "
            "six target domains remain. (iii) The MPQA lexicon (Wilson et al., 2005) requires a request form and was "
            + ("" if os.path.exists(os.path.join(ROOT, "data", "raw", "mpqa")) else "not received; ")
            + "its loader is in the code, but all results here use the Hu and Liu (2004) lexicon only.")]

    # 4 ----------------------------------------------------------------------
    s += [P("4. Methods", h1),
          P("4.1 Preprocessing", h2),
          P("HTML tags are removed, text is lower-cased and tokenized with a regular expression. Stopwords are kept, "
            "because standard lists remove <i>not</i>, <i>never</i> and <i>but</i>. The clitic <i>n't</i> is split off "
            "(<i>didn't</i> → <i>did n't</i>), clause punctuation is kept because it bounds negation scope, accented "
            "letters stay inside words, decimals stay whole, and emoticons such as <i>&lt;/3</i> are kept as text. "
            "The Yelp texts store escape sequences as literal characters (a backslash and <i>n</i> for a line break in "
            "48% of reviews, escaped quotes and Unicode codes); they are decoded before tokenizing."),
          P("4.2 Classifier", h2),
          P("Multinomial Naive Bayes with add-one smoothing, from my Assignment 3. A document <i>d</i> is assigned "
            "ĉ = argmax<sub>c</sub> [ log P(c) + Σ<sub>w∈d</sub> n(w,d) · log P(w|c) ], with P(c) = N<sub>c</sub>/N and "
            "P(w|c) = (count(w,c) + 1) / (Σ<sub>w′</sub> count(w′,c) + |V|); unseen words are skipped. Rebuilding the "
            f"Assignment 3 split on the Pang and Lee (2004) polarity data gives accuracy "
            f"{hw['whitespace_tokens']['accuracy']:.4f} with a vocabulary of {hw['whitespace_tokens']['vocab_size']:,}, "
            "an exact match with the homework."),
          P("4.3 Feature designs", h2),
          P("Every design appends marker tokens or rewrites tokens before counting, so the classifier never changes."),
          B("<b>Lexicon markers.</b> Each Hu and Liu word in a review adds a <font name='Mono'>LEX_POS</font> or "
            "<font name='Mono'>LEX_NEG</font> token (6,783 unambiguous entries; 7.3% of IMDB tokens)."),
          B("<b>Embedding-expanded lexicon.</b> For the 9,023 IMDB training words seen ≥ 20 times, missing from the "
            "lexicon and present in GloVe 6B-100d (Pennington et al., 2014): score(w) = mean cos(w, 10 nearest "
            "positive lexicon words) − mean cos(w, 10 nearest negative ones); words with |score| above a margin are "
            "added with its sign. The margin was tuned over nine values for the proposed score and a median-centred "
            f"variant; the best on validation was the {best_exp['variant']} score at margin {best_exp['margin']:.2f} "
            f"({best_exp['added']} words). Hiding 10% of the lexicon (623 words) and relabelling them from the rest gives "
            f"accuracy {expn['heldout_label_check'][0]['accuracy']:.3f} at margin 0 and "
            f"{[r for r in expn['heldout_label_check'] if r['margin'] == 0.06][0]['accuracy']:.3f} at 0.06."),
          B("<b>Negation.</b> Cues are <i>not, never, n't</i> plus <i>no</i> and <i>cannot</i>; a scope runs from a "
            "cue to the next clause punctuation. Three methods: (1) prefix <font name='Mono'>NOT_</font> to every word "
            "in the scope (Das and Chen, 2001; Pang et al., 2002); (2) prefix only the next <i>k</i> words, <i>k</i> "
            "tuned on validation; (3) on top of the lexicon model, flip lexicon markers inside the scope."),
          B(f"<b>Combined.</b> Expanded-lexicon markers, flipped within {best_k}-word negation scopes and looked up on "
            f"the original tokens, plus <font name='Mono'>NOT_</font> marking of the next {best_k} words."),
          P("4.4 Evaluation and statistics", h2),
          P("Accuracy, per-class precision and recall, macro-F1 and confusion matrices for every model and test set; "
            "95% percentile bootstrap intervals (1,000 resamples); exact McNemar tests (McNemar, 1947) for all 15 model "
            "pairs per test set, Holm-corrected within each set. Domain distance is the Jensen–Shannon divergence (Lin, "
            "1991), JS = ½ KL(P‖M) + ½ KL(Q‖M) with M = ½(P+Q), between a domain's unigram distribution and IMDB's, "
            "estimated on equal 20,000-token samples (10 repeats) because a smaller sample alone looks more distant; "
            "its relation to the accuracy drop is measured with Spearman's ρ."),
          P("4.5 Word polarity and error analysis", h2),
          P("A word's polarity in a domain is its smoothed log ratio log P(w|+) − log P(w|−) on that domain's labelled "
            "texts (words seen ≥ 10 times; |polarity| ≥ 0.7 counts as strong). Because target samples are ten times "
            "smaller than IMDB training, a same-size IMDB control (2,000 test reviews) measures how much disagreement "
            "sampling noise alone produces. For the error analysis, 30 errors per test set are sampled (10 from each of "
            "the baseline, the best single design on validation and the combined model; 210 in total) and labelled "
            "with one cause: negation, contrast, sarcasm, context-dependent polarity, domain vocabulary or other. A "
            "random 10% is re-labelled at least a week later and compared with Cohen's kappa, "
            "κ = (p<sub>o</sub> − p<sub>e</sub>)/(1 − p<sub>e</sub>) (Cohen, 1960)."),
          P("4.6 Extension: unsupervised domain adaptation", h2),
          P("The IMDB model is adapted to each target domain using that domain's texts without their labels (a "
            "transductive setting: labels only score the result). <b>Balance</b> is class-mass normalisation (Zhu et "
            "al., 2003): all target log-odds are shifted by one constant so that the expected share of positive "
            "predictions equals the source prior (0.5); it assumes the target's class balance is like the source's, "
            "which holds for these balanced test sets. <b>EM</b> is semi-supervised Naive Bayes (Nigam et al., 2000): "
            "the target texts' posteriors P(c|d) are used as fractional counts, weighted by λ, to re-estimate the model, "
            "for up to 10 iterations. <b>EM + balance</b> applies the shift in every E-step. λ ∈ {0.1, 0.3, 1, 3, 10} is "
            "chosen leave-one-domain-out (best mean accuracy on the other five domains), so no test label picks it.")]

    # 5 ----------------------------------------------------------------------
    s += [P("5. Results", h1), P("5.1 RQ1: feature designs on IMDB", h2)]
    rows = [["Model", "Val acc", "Test acc (95% CI)", "Change", "Recall pos / neg", "vs baseline (p)"]]
    for m in MODELS:
        r = metrics[(m, "imdb_test")]
        ch = "–" if m == "baseline" else f"{100 * (a(m, 'imdb_test') - base_t):+.2f}"
        pv = "–" if m == "baseline" else fmt_p(p_holm("imdb_test", "baseline", m))
        rows.append([MODEL_NAME[m], f"{a(m, 'imdb_val'):.3f}",
                     f"{float(r['accuracy']):.3f} [{float(r['ci_low']):.3f}, {float(r['ci_high']):.3f}]", ch,
                     f"{float(r['recall_pos']):.3f} / {float(r['recall_neg']):.3f}", pv])
    s += [table(rows, [4.2 * cm, 1.6 * cm, 3.7 * cm, 1.5 * cm, 2.9 * cm, W - 13.9 * cm], bold_rows=(len(rows) - 1,),
                caption="Table 2. IMDB results (train 20,000; val 5,000; test 25,000). Change in percentage points; "
                        "p = Holm-corrected McNemar test against the baseline on IMDB test.")]
    kv = {r["scope"]: float(r["val_accuracy"]) for r in ktune if r["method"] in ("NOT_next_k", "NOT_to_punct")}
    s += [P("Every design helps a little in-domain and the gains add up: the combined model gains "
            f"{100 * (comb_t - base_t):.1f} points. The baseline over-predicts the negative class, and the gains come "
            "mainly from positive recall. For negation, validation accuracy falls steadily as the scope grows "
            f"(k = 1: {kv['1']:.3f}, k = 2: {kv['2']:.3f}, k = 10: {kv['10']:.3f}, to punctuation: {kv['punct']:.3f}): "
            "the classic scope-to-punctuation method gives no gain, plausibly because long scopes rename words the "
            "negation does not target and split their counts. Lexicon flipping is not significantly better than the "
            f"plain lexicon on IMDB (p = {fmt_p(p_holm('imdb_test', '+hu_liu', '+hu_liu_flip_k2'))}). The most "
            "predictive <font name='Mono'>NOT_</font> features show that negation is not a simple reversal: "
            "<i>NOT_waste</i> and <i>NOT_worst</i> remain negative (\"don't waste your time\"), while "
            "<i>NOT_disappoint</i> and <i>NOT_miss</i> are positive."),
          P("<b>The embedding expansion adds nothing.</b> All 18 tuned settings lie within about one standard error on "
            "validation, the expanded lexicon never differs significantly from Hu and Liu on any test set, and its most "
            "confident additions are topical rather than evaluative — <i>oscar, academy, tribute</i> (positive) and "
            "<i>murders, bombing, theft</i> (negative): GloVe captures what a word is about, the weakness noted by Maas "
            "et al. (2011). The held-out check above is therefore optimistic: lexicon words are already sentiment "
            "words, while most IMDB candidates are not.")]

    s += [P("5.2 RQ2: transfer to other domains", h2),
          Image(fig_acc, width=W, height=W * 2.8 / 7.2),
          P("Figure 1. Accuracy of four models, trained on IMDB only (results/accuracy_by_domain.csv).", cap)]
    rows = [["Model"] + [SHORT.get(x, SET_NAME[x]) for x in SETS] + ["Mean (6)"]]
    for m in MODELS:
        if m == "baseline":
            rows.append([MODEL_NAME[m]] + [f"{a(m, x):.3f}" for x in SETS] + [f"{a(m, 'mean_target_domains'):.3f}"])
        else:
            cells = []
            for x in SETS:
                sig = p_holm(x, "baseline", m) < 0.05
                cells.append(f"{100 * (a(m, x) - a('baseline', x)):+.1f}{'*' if sig else ''}")
            rows.append([MODEL_NAME[m]] + cells + [f"{a(m, 'mean_target_domains'):.3f}"])
    s += [table(rows, [3.3 * cm] + [1.47 * cm] * 7 + [W - 3.3 * cm - 7 * 1.47 * cm], bold_rows=(len(rows) - 1,),
                caption="Table 3. First row: baseline accuracy. Other rows: change vs the baseline in points; "
                        "* = significant (Holm-corrected McNemar, p &lt; 0.05). Last column: mean accuracy over the six "
                        "target domains.")]
    b_rec = {x: float(metrics[("baseline", x)]["recall_pos"]) for x in SETS}
    c_rec = {x: float(metrics[("combined", x)]["recall_pos"]) for x in SETS}
    s += [B(f"<b>Accuracy drops outside movies</b>, from {100 * (base_t - a('baseline', 'amazon_dvd')):.1f} points "
            f"(DVD) to {100 * (base_t - a('baseline', 'finphrase')):.1f} (financial news) for the baseline."),
          B("<b>Lexicon features transfer better than they help in-domain:</b> Hu and Liu adds "
            f"{100 * (a('+hu_liu', 'imdb_test') - base_t):.1f} points on IMDB but "
            f"{100 * (a('+hu_liu', 'amazon_electronics') - a('baseline', 'amazon_electronics')):.1f}–"
            f"{100 * (a('+hu_liu', 'yelp') - a('baseline', 'yelp')):.1f} on electronics, kitchen and Yelp. Its gain "
            f"on books is not significant (p = {fmt_p(p_holm('amazon_books', 'baseline', '+hu_liu'))})."),
          B("<b>Outside movies the baseline mostly misses positive texts:</b> positive recall "
            f"{b_rec['amazon_electronics']:.2f} (electronics), {b_rec['amazon_kitchen']:.2f} (kitchen) and "
            f"{b_rec['yelp']:.2f} (Yelp), against negative recall near 0.9. The combined model raises it to "
            f"{c_rec['amazon_electronics']:.2f} / {c_rec['amazon_kitchen']:.2f} / {c_rec['yelp']:.2f}."),
          B(f"<b>The combined model is significantly better than the baseline on every test set</b> and narrows the "
            f"mean drop from IMDB from {100 * drop_b:.1f} to {100 * drop_c:.1f} points. Negation alone does not change "
            f"financial news (p = {fmt_p(p_holm('finphrase', 'baseline', 'NOT_k2'))}), where only 1% of sentences "
            "contain a negation.")]

    rows = [["Domain", "JS divergence (bits)", "Drop, baseline", "Drop, combined"]]
    for x in SETS:
        d = dist["distances"][x]
        rows.append([SET_NAME[x] + (" (reference)" if x == "imdb_test" else ""), f"{d['js_divergence']:.3f}",
                     "–" if x == "imdb_test" else f"{100 * d['drop_baseline']:.1f}",
                     "–" if x == "imdb_test" else f"{100 * d['drop_combined']:.1f}"])
    s += [KeepTogether([table(rows, [4.4 * cm, 3.6 * cm, 3.2 * cm, 3.2 * cm]),
                        P("Table 4. Distance from IMDB training text and accuracy drop from IMDB test (points).", cap)]),
          Image(fig_dist, width=W * 0.78, height=W * 0.78 * 3.4 / 6.4),
          P(f"Figure 2. Domain distance vs accuracy drop (Spearman ρ = {rho:.2f}, p = {rho_p:.3f}, n = 6).", cap),
          P("Distance orders the domains as expected: DVD is barely farther from IMDB than IMDB test itself, financial "
            f"news three times as far. The drop grows with distance (ρ = {rho:.2f}, p = {rho_p:.3f}); the correlation is "
            "significant, but it rests on six points. The features recover part of the drop where the sentiment "
            "vocabulary is shared — "
            + ", ".join(f"{100 * (dist['distances'][x]['drop_baseline'] - dist['distances'][x]['drop_combined']):.1f} "
                        f"points on {SET_NAME[x].lower() if x != 'yelp' else 'Yelp'}"
                        for x in ["amazon_electronics", "amazon_kitchen", "yelp"])
            + f" — but only {100 * (dist['distances']['finphrase']['drop_baseline'] - dist['distances']['finphrase']['drop_combined']):.1f} "
              "on financial news, where sentiment is expressed in different words.")]

    s += [P("5.3 RQ3: word polarity across domains", h2)]
    order = ["imdb_2k", "amazon_dvd", "amazon_books", "yelp", "amazon_electronics", "amazon_kitchen", "finphrase"]
    rows = [["", *[SHORT.get(d, SET_NAME[d]) for d in order]],
            ["Polarity correlation with IMDB", *[f"{float(polstab[d]['spearman_vs_imdb']):.3f}" for d in order]],
            ["Strong IMDB words that flip", *[f"{100 * float(polstab[d]['strong_flipped']):.1f}%" for d in order]],
            ["Hu & Liu words agreeing (sign)",
             *[(f"{float(polstab[d]['hu_liu_agree']):.3f}" if int(polstab[d]['hu_liu_words_present']) >= 50 else "(few)") for d in order]],
            ["… agreeing strongly",
             *[(f"{float(polstab[d]['hu_liu_strong_agree']):.3f}" if int(polstab[d]['hu_liu_words_present']) >= 50 else "–") for d in order]]]
    s += [table(rows, [4.3 * cm] + [(W - 4.3 * cm) / 7] * 7,
                caption="Table 5. Word-polarity stability. IMDB control = 2,000 IMDB test reviews, the same size as each "
                        "target sample: its values show the effect of sampling noise alone.")]
    s += [B("<b>Polarity stability follows domain distance.</b> DVD and books flip about as often as the same-domain "
            "control (4–6%); kitchen flips at about 2.4 times and financial news at 5 times the noise rate."),
          B("<b>Lexicon labels fit product and restaurant reviews better than movie reviews</b>, even at equal sample "
            "size. In movie reviews many negative lexicon words describe the plot: <i>tragic</i> "
            "(+1.06), <i>crime</i> (+0.55) and <i>dark</i> (+0.32) are neutral or positive there. This explains why "
            "lexicon features transfer so well.")]
    er = [["Strongly polar words", *[SHORT.get(d, SET_NAME[d]) for d in order]]]
    for grp, label in (("lexicon", "Hu & Liu words: GloVe / label"), ("other", "Other words: GloVe")):
        cells = []
        for d in order:
            r = embl.get((d, grp))
            if not r or not r["glove_sign_agrees_on_strong"]:
                cells.append("–")
            elif grp == "lexicon":
                cells.append(f"{float(r['glove_sign_agrees_on_strong']):.2f} / {float(r['hu_liu_sign_agrees_on_strong']):.2f}")
            else:
                cells.append(f"{float(r['glove_sign_agrees_on_strong']):.2f}")
        er.append([label, *cells])
    s += [table(er, [4.3 * cm] + [(W - 4.3 * cm) / 7] * 7,
                caption="Table 6. Share of strongly polar words whose embedding polarity (leave-one-out GloVe score) has "
                        "the sign learned from each domain's data, compared with the Hu &amp; Liu label. For lexicon words "
                        "GloVe nearly matches the hand-built labels; for all other words it is close to chance, which is "
                        "why the expanded lexicon adds nothing. Financial news is the exception."),
          ]
    cw = [["Word", "IMDB", "Electronics", "Kitchen", "Yelp", "Books"]]
    for w in ["thin", "fast", "loud", "expensive", "heavy", "predictable"]:
        r = ctx[w]
        cw.append([f"<i>{w}</i>", *[(r[d] or "–") for d in ["imdb", "amazon_electronics", "amazon_kitchen", "yelp", "amazon_books"]]])
    s += [table(cw, [2.6 * cm] + [(W - 2.6 * cm) / 5] * 5,
                caption="Table 7. Polarity (count) of context-dependent words chosen before looking at the data. "
                        "<i>thin</i> (thin plot vs thin laptop), <i>fast</i> and <i>loud</i> change sign between movies "
                        "and products; <i>predictable</i> stays negative. The proposal's <i>unpredictable</i> is too rare "
                        "in the 2,000-text targets to measure.")]
    ft = [["Word", "Hu & Liu", "IMDB", "Flipped in"]]
    flips_show = [("convenient", "kitchen", "amazon_kitchen"), ("knife", "kitchen", "amazon_kitchen"),
                  ("charged", "Yelp", "yelp"), ("manager", "Yelp", "yelp"), ("fixed", "electronics", "amazon_electronics")]
    for w, nm, col in flips_show:
        r = flip[w]
        ft.append([f"<i>{w}</i>", r["hu_liu"], f"{float(r['imdb']):+.2f}", f"{nm} {float(r[col]):+.2f}"])
    contra = ", ".join(f"<i>{w}</i> ({lexstab[w]['label']} label, contradicted in {lexstab[w]['contradict']} of "
                       f"{lexstab[w]['domains']} domains)" for w in ["complaint", "better", "excited", "regret"])
    s += [table(ft, [3 * cm, 2.5 * cm, 2.2 * cm, 4 * cm],
                caption=f"Table 8. Examples from the polarity flip table ({polsum['n_flip_words']} words after filtering; "
                        f"{polsum['n_flip_words_in_imdb_control']} also flip in the IMDB control, i.e. noise)."),
          P(f"Of {polsum['lexicon_words_in_4plus_domains']} lexicon words present in at least four domains, "
            f"{polsum['lexicon_words_contradicted_somewhere']} have the opposite sign somewhere. Some are contradicted "
            f"almost everywhere because of how they are used: {contra} — \"my only complaint is…\", \"could have been "
            "better\", \"I was so excited… but\", \"you won't regret it\". These are contrast, faint-praise and negation "
            "patterns.")]

    lrows = [["Test set", "< 50 tokens", "50–149", "150–299", "≥ 300"]]
    bands = ["0-49", "50-149", "150-299", "300+"]
    for x in SETS:
        by = {r["band"]: r for r in lengths if r["test_set"] == x}
        lrows.append([SET_NAME[x], *[(f"{float(by[b]['acc_baseline']):.3f} / {float(by[b]['acc_combined']):.3f}"
                                      if b in by and by[b]["too_small"] == "False" else "–") for b in bands]])
    s += [table(lrows, [3.2 * cm] + [(W - 3.2 * cm) / 4] * 4,
                caption="Table 9. Baseline / combined accuracy by text length; bands with fewer than 100 texts omitted."),
          P("In movie reviews length hardly matters, but longer product and restaurant reviews are classified worse. "
            "Short texts are the easiest in every other domain, so length does not explain the financial-news failure: "
            "the problem there is vocabulary.")]

    # extension
    fig_ad = os.path.join(FIG, "adaptation.png")
    doms = ["amazon_dvd", "amazon_books", "yelp", "amazon_kitchen", "amazon_electronics", "finphrase"]
    mean_a = adapt_j["mean_over_targets"]
    rows = [["Combined model", *[SHORT.get(d, SET_NAME[d]) for d in doms], "Mean"]]
    for v, label in (("source", "Source"), ("balance", "+ balance"), ("em", "+ EM"), ("em+bal", "+ EM + balance")):
        cells = []
        for d in doms:
            r = adapt[("combined", d, v)]
            if v == "source":
                cells.append(f"{float(r['accuracy']):.3f}")
            else:
                sig = r["p_vs_source"] and float(r["p_vs_source"]) < 0.05
                cells.append(f"{float(r['change_vs_source_points']):+.1f}{'*' if sig else ''}")
        rows.append([label, *cells, f"{mean_a['combined'][v]:.3f}"])
    el_s, el_b = adapt[("combined", "amazon_electronics", "source")], adapt[("combined", "amazon_electronics", "balance")]
    s += [P("5.4 Extension: can unlabelled target text close the gap?", h2),
          table(rows, [3.4 * cm] + [(W - 5.2 * cm) / 6] * 6 + [1.8 * cm],
                caption="Table 10. Accuracy of the combined model (first row) and change in points after unsupervised "
                        "adaptation; * = significant vs the source model (exact McNemar). Last column: mean of the six domains."),
          Image(fig_ad, width=W, height=W * 2.8 / 7.2),
          P("Figure 3. The combined model before and after adaptation (results/adaptation_by_domain.csv).", cap),
          B(f"<b>Plain EM collapses.</b> Starting from a model biased toward negative, EM trusts its own guesses and "
            f"drifts until almost every text is predicted negative (mean {mean_a['combined']['em']:.3f})."),
          B(f"<b>Re-centring the threshold helps most</b> (mean {mean_a['combined']['source']:.3f} → "
            f"{mean_a['combined']['balance']:.3f}). On electronics positive recall rises from "
            f"{float(el_s['pos_recall']):.2f} to {float(el_b['pos_recall']):.2f}. Much of the cross-domain error is a "
            "miscalibrated decision threshold, not missing knowledge."),
          B(f"<b>EM + balance adds nothing beyond balance</b> (mean {mean_a['combined']['em+bal']:.3f}). The target words it "
            "learns from 2,000 unlabelled texts are mostly brand and product names (<i>router</i>, <i>netgear</i>, "
            "<i>warranty</i> negative; <i>cupcakes</i>, <i>gelato</i> positive): topic associations rather than sentiment, "
            "the same weakness as the GloVe expansion.")]

    # error analysis
    s += [P("5.5 RQ3: error analysis", h2)]
    if labelled:
        cbd = list(csv.DictReader(open(os.path.join(EA, "causes_by_domain.csv"))))
        causes = ["negation", "contrast", "sarcasm", "context_dependent_polarity", "domain_vocabulary", "other"]
        short = {"negation": "Negation", "contrast": "Contrast", "sarcasm": "Sarcasm",
                 "context_dependent_polarity": "Context pol.", "domain_vocabulary": "Domain vocab.", "other": "Other"}
        rows = [["Test set", "n", *[short[c] for c in causes]]]
        for r in cbd:
            rows.append([SET_NAME.get(r["test_set"], r["test_set"]), r["n"], *[f"{100 * float(r[c]):.0f}%" for c in causes]])
        s += [table(rows, [2.6 * cm, 0.9 * cm] + [(W - 3.5 * cm) / 6] * 6,
                    caption="Table 12. Share of each error cause per test set (labelled errors).")]
        fx = list(csv.DictReader(open(os.path.join(EA, "fixed_by_combined.csv"))))
        rows = [["Cause", "Baseline errors", "Fixed by combined", "Share"]] + \
               [[short[r["cause"]], r["baseline_errors"], r["fixed_by_combined"], f"{100 * float(r['share_fixed']):.0f}%"] for r in fx]
        s += [table(rows, [3.5 * cm, 3 * cm, 3.2 * cm, 2 * cm],
                    caption="Table 13. Baseline errors (sampled from the baseline) fixed by the combined model, by cause.")]
        if agreement:
            s += [P(f"Re-labelling {agreement['n_items']} items at least a week later gave observed agreement "
                    f"{agreement['observed_agreement']:.2f} and Cohen's κ = {agreement['cohen_kappa']:.2f}.")]
        s += [P("<i>[Interpretation of the error analysis to be written after labelling.]</i>", pending)]
    else:
        s += [P(f"<b>PENDING.</b> The {len(manifest)} errors are sampled (results/error_analysis/sample_manifest.csv) "
                "and the labelling sheet, guide and analysis scripts are in place, but the errors have not been "
                "labelled yet. This section will report the share of each cause per domain and per model, which causes "
                "the combined model fixes, and the re-labelling agreement (Cohen's κ). The polarity results above "
                "suggest what to look for: contrast and faint praise (<i>complaint</i>, <i>better</i>, <i>decent</i>), "
                "negation (<i>regret</i>, <i>waste</i>) and domain-specific complaint vocabulary (<i>charged</i>, "
                "<i>manager</i>, <i>fixed</i>).", pending)]

    # 6-8 --------------------------------------------------------------------
    s += [P("6. Discussion", h1),
          B(f"<b>RQ1.</b> Lexicon markers and short-scope negation each improve Naive Bayes, and together they add "
            f"{100 * (comb_t - base_t):.1f} points on IMDB. The best negation method marks only the next {best_k} "
            "words; marking to the punctuation gives nothing. Embedding expansion gives nothing, because similarity in "
            "GloVe space reflects topic more than evaluation."),
          B(f"<b>RQ2.</b> All designs lose accuracy outside movies, and the loss grows with distance (ρ = {rho:.2f}). "
            "Lexicon-based designs transfer best: a general lexicon is independent of movie vocabulary, and its labels "
            "fit product and restaurant reviews even better than movie reviews. Most of the transfer failure is missed "
            "positive texts. Part of this is a shifted decision threshold, which the extension partly corrects without "
            "labels; the rest, plausibly praise in vocabulary the movie-trained model has not learned, is what the "
            "error analysis is designed to test."),
          B("<b>RQ3.</b> Word polarity becomes less stable with distance; some words flip sign with the domain "
            "(<i>thin</i>, <i>fast</i>, <i>convenient</i>) and some lexicon words are contradicted by how they are "
            "used (<i>complaint</i>, <i>better</i>). "
            + ("The error analysis quantifies these phenomena (Section 5.5)." if labelled else
               "The error analysis (Section 5.5, pending) will quantify these phenomena.")),
          B("<b>Extension.</b> Without any target labels, re-centring the decision threshold recovers part of the "
            "cross-domain loss, while learning target vocabulary with EM does not: from a few thousand texts, both EM "
            "and embeddings pick up what words are about, not how the writer feels.")]
    s += [P("7. Limitations", h1),
          P("Six target domains (Drugs.com unavailable): the distance–drop correlation is significant but rests on six "
            "points. MPQA could not "
            "be included. Target samples of 2,000 texts limit word-level polarity estimates, which the same-size "
            "control quantifies but cannot remove. Domains differ in text length (25 to 270 tokens). The error "
            "analysis has a single annotator, so its consistency check is within one person, not between annotators. "
            "All main models are trained on movie reviews only. The extension uses the target test texts, without "
            "labels, as its unlabelled data, and its balance step assumes the target class balance matches the source's.")]
    s += [P("8. Conclusion", h1),
          P("A simple, interpretable classifier makes it possible to isolate each feature design and to look inside its "
            "failures. General-purpose lexicon features and short negation scopes give small in-domain gains but larger, "
            "significant gains across domains, while embedding-based lexicon expansion does not help. The remaining "
            "cross-domain gap shows up as missed positive texts and as words whose polarity depends on the domain. Part "
            "of it is a miscalibrated decision threshold that can be corrected without labels; the rest points to "
            "vocabulary the movie domain never taught.")]
    s += [P("Ethics and licences", h2),
          P("All resources are free for non-commercial research; raw data is never redistributed (the repository holds "
            "download scripts and text-free results), and the error-analysis sheets that contain review text stay local. "
            "No personal data is collected; drug reviews were planned only for studying language.")]

    s += [P("References", h1)]
    for r in REFERENCES:
        s.append(P(r, ref))

    doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.7 * cm,
                            bottomMargin=1.8 * cm, title="CL2 Project P21 - Final report", author="Ramkowshik")
    doc.build(s, onFirstPage=footer, onLaterPages=footer)
    print(f"wrote {os.path.relpath(OUT, ROOT)} ({'final' if FINAL else 'DRAFT: error analysis pending'})")


REFERENCES = [
    "Blitzer, J., Dredze, M., &amp; Pereira, F. (2007). Biographies, Bollywood, Boom-boxes and Blenders: Domain Adaptation for Sentiment Classification. <i>ACL 2007</i>, 440–447.",
    "Cohen, J. (1960). A Coefficient of Agreement for Nominal Scales. <i>Educational and Psychological Measurement</i>, 20(1), 37–46.",
    "Councill, I. G., McDonald, R., &amp; Velikovich, L. (2010). What's Great and What's Not: Learning to Classify the Scope of Negation for Improved Sentiment Analysis. <i>Workshop on Negation and Speculation in NLP</i>, 51–59.",
    "Das, S. R., &amp; Chen, M. Y. (2001). Yahoo! for Amazon: Extracting Market Sentiment from Stock Message Boards. <i>APFA 2001</i>.",
    "Gräßer, F., Kallumadi, S., Malberg, H., &amp; Zaunseder, S. (2018). Aspect-Based Sentiment Analysis of Drug Reviews Applying Cross-Domain and Cross-Data Learning. <i>Digital Health 2018</i>, 121–125.",
    "Hamilton, W. L., Clark, K., Leskovec, J., &amp; Jurafsky, D. (2016). Inducing Domain-Specific Sentiment Lexicons from Unlabeled Corpora. <i>EMNLP 2016</i>, 595–605.",
    "Hu, M., &amp; Liu, B. (2004). Mining and Summarizing Customer Reviews. <i>KDD 2004</i>, 168–177.",
    "Lin, J. (1991). Divergence Measures Based on the Shannon Entropy. <i>IEEE Transactions on Information Theory</i>, 37(1), 145–151.",
    "Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., &amp; Potts, C. (2011). Learning Word Vectors for Sentiment Analysis. <i>ACL 2011</i>, 142–150.",
    "Malo, P., Sinha, A., Korhonen, P., Wallenius, J., &amp; Takala, P. (2014). Good Debt or Bad Debt: Detecting Semantic Orientations in Economic Texts. <i>JASIST</i>, 65(4), 782–796.",
    "McNemar, Q. (1947). Note on the Sampling Error of the Difference between Correlated Proportions or Percentages. <i>Psychometrika</i>, 12(2), 153–157.",
    "Nigam, K., McCallum, A. K., Thrun, S., &amp; Mitchell, T. (2000). Text Classification from Labeled and Unlabeled Documents using EM. <i>Machine Learning</i>, 39(2–3), 103–134.",
    "Pan, S. J., Ni, X., Sun, J.-T., Yang, Q., &amp; Chen, Z. (2010). Cross-Domain Sentiment Classification via Spectral Feature Alignment. <i>WWW 2010</i>, 751–760.",
    "Pang, B., &amp; Lee, L. (2004). A Sentimental Education: Sentiment Analysis Using Subjectivity Summarization Based on Minimum Cuts. <i>ACL 2004</i>, 271–278.",
    "Pang, B., &amp; Lee, L. (2008). Opinion Mining and Sentiment Analysis. <i>Foundations and Trends in Information Retrieval</i>, 2(1–2), 1–135.",
    "Pang, B., Lee, L., &amp; Vaithyanathan, S. (2002). Thumbs up? Sentiment Classification using Machine Learning Techniques. <i>EMNLP 2002</i>, 79–86.",
    "Pennington, J., Socher, R., &amp; Manning, C. D. (2014). GloVe: Global Vectors for Word Representation. <i>EMNLP 2014</i>, 1532–1543.",
    "Taboada, M., Brooke, J., Tofiloski, M., Voll, K., &amp; Stede, M. (2011). Lexicon-Based Methods for Sentiment Analysis. <i>Computational Linguistics</i>, 37(2), 267–307.",
    "Turney, P. D. (2002). Thumbs Up or Thumbs Down? Semantic Orientation Applied to Unsupervised Classification of Reviews. <i>ACL 2002</i>, 417–424.",
    "Wang, S., &amp; Manning, C. D. (2012). Baselines and Bigrams: Simple, Good Sentiment and Topic Classification. <i>ACL 2012</i>, 90–94.",
    "Wang, S., Lv, G., Mazumder, S., &amp; Liu, B. (2021). Detecting Domain Polarity-Changes of Words in a Sentiment Lexicon. <i>Findings of ACL-IJCNLP 2021</i>, 3657–3668.",
    "Wiegand, M., Balahur, A., Roth, B., Klakow, D., &amp; Montoyo, A. (2010). A Survey on the Role of Negation in Sentiment Analysis. <i>Workshop on Negation and Speculation in NLP</i>, 60–68.",
    "Wilson, T., Wiebe, J., &amp; Hoffmann, P. (2005). Recognizing Contextual Polarity in Phrase-Level Sentiment Analysis. <i>HLT/EMNLP 2005</i>, 347–354.",
    "Zhang, X., Zhao, J., &amp; LeCun, Y. (2015). Character-level Convolutional Networks for Text Classification. <i>NeurIPS 2015</i>, 649–657.",
    "Zhu, X., Ghahramani, Z., &amp; Lafferty, J. (2003). Semi-Supervised Learning Using Gaussian Fields and Harmonic Functions. <i>ICML 2003</i>, 912–919.",
    "Software: NLTK (Bird et al., 2009), gensim (Řehůřek and Sojka, 2010), scikit-learn (Pedregosa et al., 2011), SciPy (Virtanen et al., 2020), pandas (McKinney, 2010), NumPy (Harris et al., 2020), Matplotlib (Hunter, 2007), Hugging Face Datasets (Lhoest et al., 2021); full entries in the repository README.",
]

if __name__ == "__main__":
    build()
