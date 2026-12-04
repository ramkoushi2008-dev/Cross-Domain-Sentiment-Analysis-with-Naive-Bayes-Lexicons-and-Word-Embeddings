"""Build the ACL-format LaTeX report (an Overleaf-ready project) from the result files.

    python report/acl/build_latex.py
Writes report/acl/main.tex, report/acl/generated/*.tex and report/acl/figures/*.png,
and zips the whole project to report/acl_overleaf.zip (upload it to Overleaf and compile
with pdfLaTeX). Every number and table comes from results/, so the report always
matches the committed results. The error-analysis section fills in once
results/error_analysis/ holds labels (scripts/run_error_analysis.py).
"""
import csv
import json
import os
import shutil
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(ROOT, "results")
EA = os.path.join(RES, "error_analysis")
GEN = os.path.join(HERE, "generated")
FIGS = os.path.join(HERE, "figures")

SETS = ["imdb_test", "amazon_dvd", "amazon_books", "yelp", "amazon_kitchen", "amazon_electronics", "finphrase"]
TARGETS = SETS[1:]
NAME = {"imdb_val": "IMDB val", "imdb_test": "IMDB", "amazon_dvd": "DVD", "amazon_books": "Books", "yelp": "Yelp",
        "amazon_kitchen": "Kitchen", "amazon_electronics": "Electr.", "finphrase": "Finance", "imdb": "IMDB",
        "imdb_2k": "IMDB ctrl"}
MODEL = {"baseline": "Baseline", "NOT_k2": "\\texttt{NOT\\_} next 2", "+hu_liu": "+ Hu \\& Liu",
         "+expanded": "+ Expanded lexicon", "+hu_liu_flip_k2": "+ Hu \\& Liu, flipped", "combined": "Combined"}
MODELS = ["baseline", "+hu_liu", "+expanded", "NOT_k2", "+hu_liu_flip_k2", "combined"]


def rcsv(n):
    with open(os.path.join(RES, n), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def rjson(n):
    with open(os.path.join(RES, n), encoding="utf-8") as f:
        return json.load(f)


acc = {r["model"]: {k: float(v) for k, v in r.items() if k != "model"} for r in rcsv("accuracy_by_domain.csv")}
met = {(r["model"], r["test_set"]): r for r in rcsv("metrics_by_domain.csv")}
mcn = {(r["test_set"], r["model_a"], r["model_b"]): r for r in rcsv("mcnemar_tests.csv")}
stats = {r["domain"]: r for r in rcsv("dataset_stats.csv")}
dist = rjson("domain_distance.json")
ktune = {r["scope"]: float(r["val_accuracy"]) for r in rcsv("negation_k_tuning.csv")
         if r["method"] in ("NOT_next_k", "NOT_to_punct")}
expn = rjson("expansion_imdb.json")
neg = rjson("negation_imdb.json")
hw = rjson("homework_reproduction.json")
pol = {r["domain"]: r for r in rcsv("polarity_stability.csv")}
emb = {(r["domain"], r["words"]): r for r in rcsv("embedding_vs_learned.csv")}
ctx = {r["word"]: r for r in rcsv("context_words.csv")}
flip = {r["word"]: r for r in rcsv("polarity_flip_table.csv")}
lexs = {r["word"]: r for r in rcsv("lexicon_word_stability.csv")}
polsum = rjson("polarity_summary.json")
lengths = rcsv("accuracy_by_length.csv")
ad = {(r["features"], r["domain"], r["variant"]): r for r in rcsv("adaptation_by_domain.csv")}
adj = rjson("adaptation.json")
manifest = list(csv.DictReader(open(os.path.join(EA, "sample_manifest.csv"))))
labelled = os.path.exists(os.path.join(EA, "causes_by_domain.csv"))
agreement = rjson("error_analysis/agreement.json") if os.path.exists(os.path.join(EA, "agreement.json")) else None

a = lambda m, s: acc[m][s]
ph = lambda s, x, y: float((mcn.get((s, x, y)) or mcn[(s, y, x)])["p_holm"])


def num(v, d=3):
    """Number for LaTeX: a real minus sign in math mode for negatives."""
    t = f"{v:.{d}f}"
    return f"$-${t[1:]}" if t.startswith("-") else t


def sgn(v, d=1):
    t = f"{v:+.{d}f}"
    return f"$-${t[1:]}" if t.startswith("-") else t


def pv(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def polval(s):
    """'-0.63 (252)' -> '$-$0.63 (252)'"""
    if not s:
        return "--"
    return s.replace("-", "$-$", 1) if s.startswith("-") else "+" + s


def write(name, text):
    with open(os.path.join(GEN, name), "w", encoding="utf-8", newline="\n") as f:
        f.write(text.strip() + "\n")


# ----------------------------------------------------------------- tables
def tab_data():
    src = {"amazon_books": "\\citet{blitzer2007}", "amazon_dvd": "\\citet{blitzer2007}",
           "amazon_electronics": "\\citet{blitzer2007}", "amazon_kitchen": "\\citet{blitzer2007}",
           "yelp": "\\citet{zhang2015}", "finphrase": "\\citet{malo2014}"}
    full = {"amazon_books": "Amazon books", "amazon_dvd": "Amazon DVD", "amazon_electronics": "Amazon electronics",
            "amazon_kitchen": "Amazon kitchen", "yelp": "Yelp", "finphrase": "Financial news"}
    rows = [f"IMDB train / val / test & \\citet{{maas2011}} & {int(stats['imdb_train']['used']):,} / "
            f"{int(stats['imdb_val']['used']):,} / {int(stats['imdb_test']['used']):,} & "
            f"{float(stats['imdb_test']['mean_tokens']):.0f} \\\\"]
    for d in ["amazon_books", "amazon_dvd", "amazon_electronics", "amazon_kitchen", "yelp", "finphrase"]:
        r = stats[d]
        rows.append(f"{full[d]} & {src[d]} & {int(r['used']):,} & {float(r['mean_tokens']):.0f} \\\\")
    rows.append("Drug reviews & \\citet{grasser2018} & \\multicolumn{2}{l}{withdrawn} \\\\")
    write("tab_data.tex", r"""
\begin{table}[t]
\centering\small
\resizebox{\columnwidth}{!}{%
\begin{tabular}{llrr}
\toprule
Domain & Source & Texts used & Tokens \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\caption{Data. Target domains are balanced samples (at most 1,000 texts per class); Tokens is the mean length.}
\label{tab:data}
\end{table}""")


def tab_imdb():
    rows = []
    for m in MODELS:
        r = met[(m, "imdb_test")]
        ch = "--" if m == "baseline" else sgn(100 * (a(m, "imdb_test") - a("baseline", "imdb_test")), 2)
        p = "--" if m == "baseline" else pv(ph("imdb_test", "baseline", m))
        row = (f"{MODEL[m]} & {a(m, 'imdb_val'):.3f} & {float(r['accuracy']):.3f} & "
               f"[{float(r['ci_low']):.3f}, {float(r['ci_high']):.3f}] & {ch} & {p} \\\\")
        rows.append(("\\midrule\n" if m == "combined" else "") + row)
    write("tab_imdb.tex", r"""
\begin{table}[t]
\centering\small
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lccccc}
\toprule
Model & Val & Test & 95\% CI & $\Delta$ & $p$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\caption{IMDB results (train 20,000; val 5,000; test 25,000). $\Delta$: change in test accuracy vs the baseline (points); $p$: Holm-corrected McNemar test vs the baseline.}
\label{tab:imdb}
\end{table}""")


def tab_cross():
    head = " & ".join(NAME[s] for s in SETS)
    rows = ["Baseline & " + " & ".join(f"{a('baseline', s):.3f}" for s in SETS)
            + f" & {a('baseline', 'mean_target_domains'):.3f} \\\\", "\\midrule"]
    for m in MODELS[1:]:
        cells = []
        for s in SETS:
            star = "$^*$" if ph(s, "baseline", m) < 0.05 else ""
            cells.append(sgn(100 * (a(m, s) - a("baseline", s))) + star)
        rows.append(f"{MODEL[m]} & " + " & ".join(cells) + f" & {a(m, 'mean_target_domains'):.3f} \\\\")
    write("tab_cross.tex", r"""
\begin{table*}[t]
\centering\small
\begin{tabular}{lccccccc|c}
\toprule
Model & """ + head + r""" & Mean (6) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Cross-domain results. First row: baseline accuracy; other rows: change vs the baseline in points ($^*$: significant, Holm-corrected McNemar, $p<0.05$). Last column: mean accuracy over the six target domains. Per-class precision, recall, confusion matrices and bootstrap intervals are in the repository.}
\label{tab:cross}
\end{table*}""")


def tab_distance():
    rows = []
    for s in SETS:
        d = dist["distances"][s]
        if s == "imdb_test":
            rows.append(f"IMDB test (floor) & {d['js_divergence']:.3f} & -- & -- \\\\")
        else:
            rows.append(f"{NAME[s]} & {d['js_divergence']:.3f} & {100 * d['drop_baseline']:.1f} & "
                        f"{100 * d['drop_combined']:.1f} \\\\")
    write("tab_distance.tex", r"""
\begin{table}[t]
\centering\small
\begin{tabular}{lccc}
\toprule
Domain & JS (bits) & Drop (base) & Drop (comb.) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Jensen--Shannon distance from IMDB training text and accuracy drop from IMDB test (points).}
\label{tab:distance}
\end{table}""")


def tab_polarity():
    order = ["imdb_2k", "amazon_dvd", "amazon_books", "yelp", "amazon_electronics", "amazon_kitchen", "finphrase"]
    few = lambda d: int(pol[d]["hu_liu_words_present"]) < 50

    def embc(d, grp):
        r = emb.get((d, grp))
        if not r or not r["glove_sign_agrees_on_strong"]:
            return "--"
        if grp == "lexicon":
            return f"{float(r['glove_sign_agrees_on_strong']):.2f} / {float(r['hu_liu_sign_agrees_on_strong']):.2f}"
        return f"{float(r['glove_sign_agrees_on_strong']):.2f}"
    rows = [
        "Polarity correlation with IMDB & " + " & ".join(f"{float(pol[d]['spearman_vs_imdb']):.2f}" for d in order) + " \\\\",
        "Strong IMDB words that flip & " + " & ".join(f"{100 * float(pol[d]['strong_flipped']):.1f}\\%" for d in order) + " \\\\",
        "Hu \\& Liu words agreeing strongly & " + " & ".join(
            "--" if few(d) else f"{float(pol[d]['hu_liu_strong_agree']):.2f}" for d in order) + " \\\\",
        "\\midrule",
        "Lexicon words: GloVe / label agree & " + " & ".join(embc(d, "lexicon") for d in order) + " \\\\",
        "Other words: GloVe agrees & " + " & ".join(embc(d, "other") for d in order) + " \\\\",
    ]
    write("tab_polarity.tex", r"""
\begin{table*}[t]
\centering\small
\begin{tabular}{lccccccc}
\toprule
 & """ + " & ".join(NAME[d] for d in order) + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Word polarity across domains. Top: stability of learned polarity relative to IMDB; the IMDB control (2,000 IMDB test reviews, the size of each target sample) shows the effect of sampling noise alone. Bottom: share of strongly polar words whose leave-one-out GloVe polarity (or Hu \& Liu label) has the sign learned from the domain's own data.}
\label{tab:polarity}
\end{table*}""")


def tab_context():
    rows = []
    for w in ["thin", "fast", "loud", "expensive", "heavy", "predictable"]:
        r = ctx[w]
        rows.append(f"\\textit{{{w}}} & " + " & ".join(polval(r[c]) for c in
                    ["imdb", "amazon_electronics", "amazon_kitchen", "yelp"]) + " \\\\")
    write("tab_context.tex", r"""
\begin{table}[t]
\centering\small
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lcccc}
\toprule
Word & IMDB & Electronics & Kitchen & Yelp \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\caption{Polarity (count) of context-dependent words chosen before looking at the data.}
\label{tab:context}
\end{table}""")


def tab_length():
    bands = ["0-49", "50-149", "150-299", "300+"]
    rows = []
    for s in SETS:
        by = {r["band"]: r for r in lengths if r["test_set"] == s}
        rows.append(f"{NAME[s]} & " + " & ".join(
            (f"{float(by[b]['acc_baseline']):.2f} / {float(by[b]['acc_combined']):.2f}"
             if b in by and by[b]["too_small"] == "False" else "--") for b in bands) + " \\\\")
    write("tab_length.tex", r"""
\begin{table}[t]
\centering\small
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lcccc}
\toprule
Test set & $<$50 & 50--149 & 150--299 & $\geq$300 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\caption{Baseline / combined accuracy by text length (tokens); bands with fewer than 100 texts omitted.}
\label{tab:length}
\end{table}""")


def tab_adapt():
    mean = adj["mean_over_targets"]["combined"]
    rows = []
    for v, label in (("source", "Combined (source)"), ("balance", "+ balance"), ("em", "+ EM"), ("em+bal", "+ EM + balance")):
        cells = []
        for d in TARGETS:
            r = ad[("combined", d, v)]
            if v == "source":
                cells.append(f"{float(r['accuracy']):.3f}")
            else:
                star = "$^*$" if r["p_vs_source"] and float(r["p_vs_source"]) < 0.05 else ""
                cells.append(sgn(float(r["change_vs_source_points"])) + star)
        rows.append(f"{label} & " + " & ".join(cells) + f" & {mean[v]:.3f} \\\\")
    write("tab_adapt.tex", r"""
\begin{table*}[t]
\centering\small
\begin{tabular}{lcccccc|c}
\toprule
Model & """ + " & ".join(NAME[d] for d in TARGETS) + r""" & Mean \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Unsupervised adaptation of the combined model using the target texts without labels. First row: accuracy; other rows: change in points ($^*$: significant vs the source model, exact McNemar). Last column: mean over the six domains.}
\label{tab:adapt}
\end{table*}""")


def error_section():
    if not labelled:
        return (f"The {len(manifest)} errors are sampled (30 per test set, 10 from each of the baseline, the best "
                "single design on validation and the combined model) and the annotation scheme, guide and analysis "
                "scripts are in the repository. The manual labelling could not be completed before the submission "
                "deadline, so this report does not include the distribution of error causes or the re-labelling "
                "agreement (Cohen's $\\kappa$); both are listed under Limitations. The polarity analysis in "
                "Section~\\ref{sec:polarity} points to the phenomena it is designed to count: contrast and faint "
                "praise (\\textit{complaint}, \\textit{better}), negation (\\textit{regret}) and domain-specific "
                "complaint vocabulary (\\textit{charged}, \\textit{manager}, \\textit{fixed}).")
    cbd = list(csv.DictReader(open(os.path.join(EA, "causes_by_domain.csv"))))
    causes = ["negation", "contrast", "sarcasm", "context_dependent_polarity", "domain_vocabulary", "other"]
    short = {"negation": "Neg.", "contrast": "Contr.", "sarcasm": "Sarc.", "context_dependent_polarity": "Context",
             "domain_vocabulary": "Vocab.", "other": "Other"}
    rows = [f"{NAME.get(r['test_set'], r['test_set'])} & {r['n']} & " +
            " & ".join(f"{100 * float(r[c]):.0f}" for c in causes) + " \\\\" for r in cbd]
    n = sum(int(r["n"]) for r in cbd)
    write("tab_errors.tex", r"""
\begin{table}[t]
\centering\small
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lccccccc}
\toprule
Test set & $n$ & """ + " & ".join(short[c] for c in causes) + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\caption{Share (\%) of each error cause per test set among the labelled errors.}
\label{tab:errors}
\end{table}""")
    f = error_facts()
    by = {r["test_set"]: r for r in cbd}
    reviews = [s for s in by if s != "finphrase"]
    cover = ", ".join(f"{NAME[s] if s != 'imdb_test' else 'IMDB'} {by[s]['n']}" for s in SETS if s in by)
    missing = [NAME[s] for s in SETS if s not in by]
    rng = lambda c: (f"{min(100 * float(by[s][c]) for s in reviews):.0f}--"
                     f"{max(100 * float(by[s][c]) for s in reviews):.0f}\\%")
    if n == len(manifest):
        text = f"All {n} sampled errors were labelled, 30 per test set (Table~\\ref{{tab:errors}}). "
    else:
        text = (f"{n} of the {len(manifest)} sampled errors were labelled ({cover}"
                + (f"; {', '.join(missing)} not labelled" if missing else "") + "; Table~\\ref{tab:errors}). ")
    text += (f"In the review domains, apart from texts with no single clear cause (other, {rng('other')} per "
             f"domain), the labelled errors are mostly contrast ({rng('contrast')}) and sarcasm ({rng('sarcasm')}); "
             f"negation accounts for {rng('negation')}. In financial news every labelled error is domain vocabulary, "
             "consistent with the low lexicon coverage there and the polarity results in "
             "Section~\\ref{sec:polarity}: financial sentiment is often carried by factual words rather than opinion "
             "words. ")
    if f["ctx_zero"]:
        text += ("No error was labelled context-dependent polarity: in whole texts, the words whose polarity shifts "
                 "between domains were not judged the deciding factor. ")
    text += (f"Among errors sampled from each model, negation falls from {f['neg_base']:.0f}\\% of the baseline's "
             f"errors to {f['neg_comb']:.0f}\\% of the combined model's, which reflects the negation features. Among "
             f"the errors sampled from the baseline, the combined model fixes {f['fix']['negation']} and "
             f"{f['fix']['domain_vocabulary']}, but "
             + (f"none of the {f['n']['contrast']} contrast errors" if f["contrast_fixed"] == 0
                else f"only {f['contrast_fixed']} of the {f['n']['contrast']} contrast errors")
             + ": weighing two sides of a review is beyond a bag of words. These shares rest on small numbers per "
             "domain and one annotator, so they are indicative. ")
    if agreement:
        text += (f"Re-labelling {agreement['n_items']} items gave observed agreement "
                 f"{agreement['observed_agreement']:.2f} and Cohen's $\\kappa$ = {agreement['cohen_kappa']:.2f}.")
    else:
        text += ("The re-labelling agreement check needs a gap of a week between the passes and could not be done "
                 "before the deadline (see Limitations).")
    return "\\input{generated/tab_errors}\n" + text


def error_placeholders():
    """Sentences for the abstract, discussion and limitations that depend on the labels."""
    if not labelled:
        return {"ERR_ABSTRACT": "",
                "ERR_DISCUSSION": "",
                "ERR_LIMIT": ("The manual error analysis could not be labelled before the submission deadline, and "
                              "its re-labelling agreement check needs a gap of a week.")}
    f = error_facts()
    complete = f["total"] == len(manifest)
    limit = ("The manual error analysis has a single annotator, and its re-labelling agreement check needs a gap "
             "of a week, which did not fit before the submission deadline." if complete else
             f"The manual error analysis covers {f['total']} of the {len(manifest)} sampled errors, with uneven "
             "coverage across domains, and has a single annotator; its re-labelling agreement check needs a gap of "
             "a week, which did not fit before the submission deadline.")
    return {"ERR_ABSTRACT": (f" A manual analysis of {f['total']} errors finds contrast to be the most common cause "
                             "of review errors and domain vocabulary behind every financial-news error."),
            "ERR_DISCUSSION": (" The error analysis adds that the remaining review errors are mostly contrast and "
                               "sarcasm, which no bag-of-words feature captures, while financial news fails on "
                               "vocabulary."),
            "ERR_LIMIT": limit}


def error_facts():
    """Numbers from the labelled error analysis used across the report."""
    by_model = {r["model"]: r for r in csv.DictReader(open(os.path.join(EA, "causes_by_model.csv")))}
    fixed = {r["cause"]: r for r in csv.DictReader(open(os.path.join(EA, "fixed_by_combined.csv")))}
    cbd = list(csv.DictReader(open(os.path.join(EA, "causes_by_domain.csv"))))
    fx = lambda c: (f"{fixed[c]['fixed_by_combined']} of {fixed[c]['baseline_errors']} "
                    f"{c.replace('domain_vocabulary', 'domain-vocabulary')} errors") if c in fixed else f"no {c} errors"
    return {"neg_base": 100 * float(by_model["baseline"]["negation"]),
            "neg_comb": 100 * float(by_model["combined"]["negation"]),
            "fix": {c: fx(c) for c in ["negation", "domain_vocabulary"]},
            "n": {c: (fixed[c]["baseline_errors"] if c in fixed else "0") for c in ["contrast"]},
            "contrast_fixed": int(fixed["contrast"]["fixed_by_combined"]) if "contrast" in fixed else 0,
            "ctx_zero": all(float(r["context_dependent_polarity"]) == 0 for r in cbd),
            "total": sum(int(r["n"]) for r in cbd)}


# ----------------------------------------------------------------- main
def build():
    os.makedirs(GEN, exist_ok=True)
    os.makedirs(FIGS, exist_ok=True)
    for f in ["accuracy_by_domain.png", "distance_vs_drop.png", "adaptation.png"]:
        shutil.copy(os.path.join(RES, "figures", f), os.path.join(FIGS, f))
    for t in (tab_data, tab_imdb, tab_cross, tab_distance, tab_polarity, tab_context, tab_length, tab_adapt):
        t()
    with open(os.path.join(HERE, "main_template.tex"), encoding="utf-8") as f:
        tpl = f.read()
    b_t, c_t = a("baseline", "imdb_test"), a("combined", "imdb_test")
    b_m, c_m = a("baseline", "mean_target_domains"), a("combined", "mean_target_domains")
    rho = dist["spearman"]["baseline"]
    mean_a = adj["mean_over_targets"]["combined"]
    rp = lambda m, s: float(met[(m, s)]["recall_pos"])
    rn = lambda m, s: float(met[(m, s)]["recall_neg"])
    d = dist["distances"]
    rec = lambda s: 100 * (d[s]["drop_baseline"] - d[s]["drop_combined"])
    el_s, el_b = ad[("combined", "amazon_electronics", "source")], ad[("combined", "amazon_electronics", "balance")]
    vals = {
        "BASE_TEST": f"{b_t:.3f}", "COMB_TEST": f"{c_t:.3f}", "BASE_MEAN": f"{b_m:.3f}", "COMB_MEAN": f"{c_m:.3f}",
        "GAIN_IMDB": f"{100 * (c_t - b_t):.1f}",
        "RHO": f"{rho['spearman_rho']:.2f}", "RHO_P": f"{rho['p_value']:.3f}",
        "RHO_C": f"{dist['spearman']['combined']['spearman_rho']:.2f}",
        "RHO_C_P": f"{dist['spearman']['combined']['p_value']:.3f}",
        "BEST_K": str(neg["best_k"]),
        "K1": f"{ktune['1']:.3f}", "K2": f"{ktune['2']:.3f}", "K10": f"{ktune['10']:.3f}", "KPUNCT": f"{ktune['punct']:.3f}",
        "HW_ACC": f"{hw['whitespace_tokens']['accuracy']:.4f}", "HW_V": f"{hw['whitespace_tokens']['vocab_size']:,}",
        "EXP_ADDED": str(expn["best_validation"]["added"]), "EXP_MARGIN": f"{expn['best_validation']['margin']:.2f}",
        "HELD0": f"{expn['heldout_label_check'][0]['accuracy']:.3f}",
        "HELD06": f"{[r for r in expn['heldout_label_check'] if r['margin'] == 0.06][0]['accuracy']:.3f}",
        "P_FLIP_IMDB": pv(ph("imdb_test", "+hu_liu", "+hu_liu_flip_k2")),
        "P_HL_BOOKS": pv(ph("amazon_books", "baseline", "+hu_liu")),
        "P_NEG_FIN": pv(ph("finphrase", "baseline", "NOT_k2")),
        "HL_IMDB": f"{100 * (a('+hu_liu', 'imdb_test') - b_t):.1f}",
        "HL_EL": f"{100 * (a('+hu_liu', 'amazon_electronics') - a('baseline', 'amazon_electronics')):.1f}",
        "HL_YELP": f"{100 * (a('+hu_liu', 'yelp') - a('baseline', 'yelp')):.1f}",
        "DROP_DVD": f"{100 * d['amazon_dvd']['drop_baseline']:.1f}", "DROP_FIN": f"{100 * d['finphrase']['drop_baseline']:.1f}",
        "MEANDROP_B": f"{100 * (b_t - b_m):.1f}", "MEANDROP_C": f"{100 * (c_t - c_m):.1f}",
        "RP_EL": f"{rp('baseline', 'amazon_electronics'):.2f}", "RP_KI": f"{rp('baseline', 'amazon_kitchen'):.2f}",
        "RP_YE": f"{rp('baseline', 'yelp'):.2f}",
        "RN_MIN": f"{min(rn('baseline', s) for s in ['amazon_electronics', 'amazon_kitchen', 'yelp']):.2f}",
        "RN_MAX": f"{max(rn('baseline', s) for s in ['amazon_electronics', 'amazon_kitchen', 'yelp']):.2f}",
        "RPC_EL": f"{rp('combined', 'amazon_electronics'):.2f}", "RPC_KI": f"{rp('combined', 'amazon_kitchen'):.2f}",
        "RPC_YE": f"{rp('combined', 'yelp'):.2f}",
        "REC_EL": f"{rec('amazon_electronics'):.1f}", "REC_KI": f"{rec('amazon_kitchen'):.1f}",
        "REC_YE": f"{rec('yelp'):.1f}", "REC_FIN": f"{rec('finphrase'):.1f}",
        "FLIP_KI": f"{100 * float(pol['amazon_kitchen']['strong_flipped']) / (100 * float(pol['imdb_2k']['strong_flipped'])):.1f}",
        "FLIP_FIN": f"{float(pol['finphrase']['strong_flipped']) / float(pol['imdb_2k']['strong_flipped']):.0f}",
        "CONV_IMDB": num(float(flip["convenient"]["imdb"]), 2), "CONV_KI": "+" + f"{float(flip['convenient']['amazon_kitchen']):.2f}",
        "CHARGED_YE": num(float(flip["charged"]["yelp"]), 2), "MANAGER_YE": num(float(flip["manager"]["yelp"]), 2),
        "FIXED_EL": num(float(flip["fixed"]["amazon_electronics"]), 2),
        "N_FLIPS": str(polsum["n_flip_words"]), "N_FLIPS_CTRL": str(polsum["n_flip_words_in_imdb_control"]),
        "LEX4": str(polsum["lexicon_words_in_4plus_domains"]), "LEX_CONTRA": str(polsum["lexicon_words_contradicted_somewhere"]),
        "COMPLAINT_N": lexs["complaint"]["contradict"], "COMPLAINT_D": lexs["complaint"]["domains"],
        "REGRET_N": lexs["regret"]["contradict"], "REGRET_D": lexs["regret"]["domains"],
        "BETTER_N": lexs["better"]["contradict"], "BETTER_D": lexs["better"]["domains"],
        "EMB_OTHER_LO": f"{100 * min(float(emb[(x, 'other')]['glove_sign_agrees_on_strong']) for x in ['imdb'] + TARGETS[:-1]):.0f}",
        "EMB_OTHER_HI": f"{100 * max(float(emb[(x, 'other')]['glove_sign_agrees_on_strong']) for x in ['imdb'] + TARGETS[:-1]):.0f}",
        "EMB_FIN": f"{100 * float(emb[('finphrase', 'other')]['glove_sign_agrees_on_strong']):.0f}",
        "AD_SRC": f"{mean_a['source']:.3f}", "AD_BAL": f"{mean_a['balance']:.3f}", "AD_EM": f"{mean_a['em']:.3f}",
        "AD_EMBAL": f"{mean_a['em+bal']:.3f}",
        "AD_EL_RP0": f"{float(el_s['pos_recall']):.2f}", "AD_EL_RP1": f"{float(el_b['pos_recall']):.2f}",
        "AD_EL_GAIN": f"{float(el_b['change_vs_source_points']):.1f}", "AD_EL_P": pv(float(el_b["p_vs_source"])),
        "N_ERRORS": str(len(manifest)),
        "ERROR_ANALYSIS": error_section(),
        **error_placeholders(),
    }
    for k, v in vals.items():
        tpl = tpl.replace("<<" + k + ">>", str(v))
    assert "<<" not in tpl, tpl[tpl.index("<<"):tpl.index("<<") + 40]
    with open(os.path.join(HERE, "main.tex"), "w", encoding="utf-8", newline="\n") as f:
        f.write(tpl)
    non_ascii = sorted({ch for ch in tpl if ord(ch) > 127})
    assert not non_ascii, f"non-ASCII characters in main.tex: {non_ascii}"

    zpath = os.path.join(ROOT, "report", "acl_overleaf.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ["main.tex", "references.bib", "acl.sty", "acl_natbib.bst"]:
            z.write(os.path.join(HERE, name), name)
        for sub in ["generated", "figures"]:
            for f in sorted(os.listdir(os.path.join(HERE, sub))):
                z.write(os.path.join(HERE, sub, f), f"{sub}/{f}")
    print(f"wrote main.tex, generated/, figures/ and {os.path.relpath(zpath, ROOT)}"
          f" ({'error analysis included' if labelled else 'error analysis not labelled'})")


if __name__ == "__main__":
    build()
