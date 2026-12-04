# Cross-Domain Sentiment Analysis with Naive Bayes, Lexicons and Word Embeddings

CL2 course project (P21). A multinomial Naive Bayes classifier is trained on IMDB movie
reviews and tested on seven other domains, to measure which feature designs help and
how well they transfer.

## Research questions

1. Which feature designs improve Naive Bayes over a plain bag-of-words baseline:
   polarity features from two sentiment lexicons (Hu & Liu, MPQA), a lexicon expanded
   with GloVe embeddings, or negation handling? Which negation method works best?
2. How well does each feature design transfer from movie reviews to other domains, and
   does the accuracy drop grow with the distance between domains?
3. How do word polarities compare across the lexicons, the embeddings and each domain's
   own data, and which linguistic phenomena explain the remaining errors?

## Repository layout

```
sentiment/          library code (preprocessing, data loading, classifier, evaluation)
scripts/            command-line entry points (download data, run experiments)
results/            experiment outputs (JSON / CSV tables, figures)
data/raw/           downloaded datasets (git-ignored, created by the download script)
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on Linux/macOS)
pip install -r requirements.txt
```

## Usage

```bash
python scripts/download_data.py      # fetch all datasets into data/raw/
python scripts/reproduce_homework.py # check against Assignment 3 -> results/homework_reproduction.json
python scripts/dataset_stats.py      # sizes, class balance, text length -> results/dataset_stats.csv
python scripts/run_baseline.py       # IMDB baseline -> results/baseline_imdb.json
python scripts/run_lexicon_features.py  # + Hu & Liu / MPQA markers -> results/lexicon_features_imdb.json
python scripts/run_expansion.py     # GloVe-expanded lexicon, margin tuned on validation -> results/expansion_*.json/csv
python scripts/run_negation.py      # three negation methods, k tuned on validation -> results/negation_*.json/csv
python scripts/run_ablation_crossdomain.py  # ablation + cross-domain tests -> results/accuracy_by_domain.csv etc.
python scripts/run_statistics.py    # CIs, McNemar tests, domain distances, saved predictions
python scripts/run_polarity.py      # word polarity per domain, flip table, lexicon stability
python scripts/run_length_bands.py  # accuracy by text length (uses saved predictions)
python scripts/run_adaptation.py    # extension: unsupervised domain adaptation (balance, EM)
python scripts/update_readme_results.py  # regenerate the cross-domain tables below from results/
python scripts/make_error_sheet.py  # error-analysis sheet to label (see annotation/GUIDE.md)
python scripts/run_error_analysis.py  # summarise labels, Cohen's kappa between passes
python report/acl/build_latex.py    # ACL-format LaTeX report -> report/acl/ and report/acl_overleaf.zip
python report/build_report.py       # quick PDF draft of the report (not ACL format)
python tests/test_core.py            # unit tests
```

## Data and licenses

Raw data is never committed to this repository; the download script fetches every
resource from its official source. All resources are free for non-commercial academic
research.

| Resource | License / terms | Source |
|---|---|---|
| IMDB Large Movie Review Dataset (Maas et al., 2011) | Free for research with citation | ai.stanford.edu/~amaas/data/sentiment (mirror: HF `stanfordnlp/imdb`) |
| Polarity dataset v2.0 (Pang & Lee, 2004), homework check only | Free for research with citation | cs.cornell.edu/people/pabo/movie-review-data |
| Multi-Domain Sentiment Dataset (Blitzer et al., 2007) | Free for research; cite ACL 2007 | cs.jhu.edu/~mdredze/datasets/sentiment |
| Yelp Review Polarity (Zhang et al., 2015) | Yelp dataset terms, non-commercial academic use | HF `fancyzhx/yelp_polarity` |
| Drug Review Dataset, Drugs.com (Gräßer et al., 2018) | CC BY 4.0; research only, no redistribution | UCI ML Repository, dataset 462 |
| Financial PhraseBank (Malo et al., 2014) | CC BY-NC-SA 3.0 | HF `takala/financial_phrasebank` (data zip) |
| Opinion Lexicon (Hu & Liu, 2004) | Free; distributed with NLTK | NLTK `opinion_lexicon` |
| MPQA Subjectivity Lexicon (Wilson et al., 2005) | GNU GPL; request form | mpqa.cs.pitt.edu (place file manually, see below) |
| GloVe 6B, 100d (Pennington et al., 2014) | PDDL 1.0 | nlp.stanford.edu/projects/glove |

**Availability notes (checked 17 Nov 2026).** ai.stanford.edu timed out from our network,
so the download script falls back to the Hugging Face mirror `stanfordnlp/imdb` (same
25k/25k labeled reviews). UCI has withdrawn the Drugs.com dataset (id 462) from public
download; because its terms forbid redistribution, unofficial mirrors are not used, and
the drug domain is pending until the files are obtained from the authors. The MPQA lexicon
must be placed in `data/raw/mpqa/` by hand after the request form.

## Progress

- [x] Week 1 – download scripts, preprocessing, validation split, homework reproduction, IMDB baseline
- [ ] Week 2 – Hu & Liu and MPQA lexicon features, GloVe-expanded lexicon
  - [x] Hu & Liu lexicon feature (LEX_POS / LEX_NEG markers), evaluated on IMDB
  - [x] MPQA loader (runs automatically once the lexicon file is in `data/raw/mpqa/`)
  - [x] GloVe-expanded lexicon with margin tuned on validation
  - [ ] MPQA results and MPQA check of the expanded labels (waiting for the lexicon file)
- [ ] Week 3 – negation methods, IMDB ablation, cross-domain tests
  - [x] Three negation methods implemented and compared on IMDB (k tuned on validation)
  - [x] Combined model and full IMDB ablation
  - [x] Cross-domain tests on the six available target domains
  - [x] Precision, recall, accuracy and confusion matrix for every model and domain (`results/metrics_by_domain.csv`)
  - [ ] MPQA lexicon features (waiting for the lexicon file) and Drugs.com domain (withdrawn; decision pending)
- [ ] Week 4 – domain distances, word polarities, confidence intervals, significance tests
  - [x] 95% bootstrap confidence intervals for every accuracy
  - [x] McNemar tests for every model pair on every test set (Holm-corrected)
  - [x] Jensen–Shannon distance of each domain from IMDB vs accuracy drop, Spearman correlation
  - [x] Per-domain word polarities and the polarity flip table
  - [x] Accuracy by text-length band
- [x] Extension – unsupervised domain adaptation (class-mass normalisation, semi-supervised EM)
- [ ] Week 5 – error analysis, agreement check, report
  - [x] Error sample (210 errors: 30 per test set, 10 from each of three models), labelling
        sheet, guide and analysis scripts
  - [x] Labelling pass 1: 139 of 210 errors labelled (`results/error_analysis/`)
  - [ ] Re-labelling 10% after at least a week, Cohen's kappa (did not fit before the deadline)
  - [x] Final report in ACL format (`report/acl/`, compiled on Overleaf from `report/acl_overleaf.zip`)

## Results so far

### Homework reproduction (`results/homework_reproduction.json`)

The project classifier was checked against the Assignment 3 result on the Pang & Lee
polarity dataset, using the same 80/20 stratified split (seed 42) and whitespace tokens.

| Setting | Accuracy | Vocabulary |
|---|---|---|
| Assignment 3, variant i (reported) | 0.8375 | 45,621 |
| Project code, whitespace tokens | 0.8375 | 45,621 (exact match) |
| Project code, project tokenizer | 0.8375 | 42,854 |

### Datasets after preprocessing (`results/dataset_stats.csv`)

| Domain | Raw pos / neg | Used (balanced) | Mean tokens |
|---|---|---|---|
| IMDB train | 12,500 / 12,500 | 20,000 | 268 |
| IMDB validation | (held out from train) | 5,000 | 270 |
| IMDB test | 12,500 / 12,500 | 25,000 | 262 |
| Amazon books | 1,000 / 1,000 | 2,000 | 198 |
| Amazon DVD | 1,000 / 1,000 | 2,000 | 194 |
| Amazon electronics | 1,000 / 1,000 | 2,000 | 125 |
| Amazon kitchen | 1,000 / 1,000 | 2,000 | 105 |
| Yelp | 19,000 / 19,000 | 2,000 | 157 |
| Financial PhraseBank (50% agree) | 1,363 / 604 | 1,208 | 25 |

### Baseline: multinomial NB, unigram counts, add-one smoothing (`results/baseline_imdb.json`)

| IMDB split | Accuracy | Macro F1 | P / R (pos) | P / R (neg) |
|---|---|---|---|---|
| Validation (5,000) | 0.8346 | 0.8343 | 0.864 / 0.795 | 0.810 / 0.874 |
| Test (25,000) | 0.8085 | 0.8077 | 0.855 / 0.743 | 0.773 / 0.874 |

The baseline over-predicts the negative class (recall 0.87 vs 0.74). Its most polar words
(`results/baseline_top_features.csv`) are mostly names (e.g. *seagal*, *boll* negative;
*paulie*, *edie* positive): movie-specific vocabulary that cannot transfer to other
domains, which motivates the lexicon features of Week 2.

### Lexicon features on IMDB (`results/lexicon_features_imdb.json`)

Each lexicon word in a review adds a `LEX_POS` or `LEX_NEG` marker token to its bag of
words; the classifier is unchanged. The Hu & Liu lexicon has 6,783 unambiguous entries
(2,003 positive, 4,780 negative); its words make up 7.3% of IMDB training tokens and occur
in 99.96% of reviews.

| Model | Val acc | Test acc | Δ test | P / R (pos) | P / R (neg) |
|---|---|---|---|---|---|
| Baseline | 0.8346 | 0.8085 | – | 0.855 / 0.743 | 0.773 / 0.874 |
| + Hu & Liu | 0.8448 | 0.8232 | +1.47 | 0.862 / 0.769 | 0.792 / 0.877 |
| + MPQA | pending lexicon file | | | | |

The gain comes mostly from positive recall (0.743 → 0.769), partly correcting the
baseline's bias toward the negative class. The learned marker weights are moderate
(log ratio +0.35 for `LEX_POS`, −0.40 for `LEX_NEG`), a likely reason being that many
lexicon words also occur in reviews of the opposite polarity, for example under negation
("not good"). Negation handling (Week 3) tests this directly.
Whether the gains are significant is tested in Week 4 (McNemar).

### GloVe-expanded lexicon (`results/expansion_imdb.json`, `results/expansion_tuning.csv`)

Candidates are the 9,023 IMDB training words that occur at least 20 times, are missing
from Hu & Liu and have a GloVe vector. Each gets a score: its mean cosine similarity to its
10 nearest positive Hu & Liu words minus that to its 10 nearest negative words. Words
whose |score| exceeds a margin are added to the lexicon with the sign of the score.

**Label quality on known words.** Until the MPQA lexicon is available, the labels are
checked by hiding 10% of the Hu & Liu words (623) and labelling them from the rest:

| Margin | 0.00 | 0.02 | 0.04 | 0.06 | 0.10 | 0.15 |
|---|---|---|---|---|---|---|
| Held-out words labelled | 100% | 90% | 80% | 66% | 41% | 18% |
| Accuracy of those labels | 0.894 | 0.938 | 0.956 | 0.988 | 0.996 | 1.000 |

**Margin tuning on validation.** Two scoring variants were tuned over 9 margins each: the
raw score (as proposed) and a centred score (raw minus the median over all candidates),
added because the raw labels skew negative at larger margins (863 negative vs 400
positive words at margin 0.10). All 18 settings fall between 0.8416 and 0.8462 validation
accuracy, a spread of about one standard error on 5,000 reviews (±0.005), so no margin is
clearly better. The best by validation is the raw score at margin 0.15 (412 words added:
77 positive, 335 negative).

| Model | Val acc | Test acc | Δ test vs baseline |
|---|---|---|---|
| Baseline | 0.8346 | 0.8085 | – |
| + Hu & Liu | 0.8448 | 0.8232 | +1.47 |
| + Hu & Liu expanded (raw, margin 0.15) | 0.8462 | 0.8233 | +1.48 |

**Finding: the expansion adds almost nothing on IMDB.** The words it adds with the most
confidence are topical rather than evaluative: positive *oscar, academy, tribute, medal,
artistic*; negative *murders, bombing, theft, homicide, sniper* (`results/expanded_lexicon.csv`).
GloVe similarity captures what a word is *about* (crime, awards) and its general
connotation, not whether a reviewer liked the film; a crime film full of "murders" can be
excellent. This also shows the held-out check above is optimistic: Hu & Liu words are
already sentiment words, while most IMDB candidates are not. The MPQA comparison and the
cross-domain tests (Week 3) will show whether these topical labels hurt or help outside
movies.

### Negation handling (`results/negation_imdb.json`, `results/negation_k_tuning.csv`)

Negation cues are *not, no, never, n't, cannot*; a scope opens after a cue and closes at
clause punctuation (`. , ; : ! ?`). In IMDB training reviews, 87% of reviews contain a
negation scope and 8.7% of all tokens fall inside one (mean scope length 7.2 tokens,
median 5).

Three methods were compared, with every choice made on the validation set:

1. **NOT_ to punctuation**: prefix `NOT_` to every word in the scope (Das & Chen, 2001; Pang et al., 2002).
2. **NOT_ on the next k words**: k tuned over {1, 2, 3, 4, 5, 6, 8, 10}.
3. **Lexicon flipping**: on top of the Hu & Liu model, a lexicon word inside the scope
   produces the opposite marker ("not good" → `LEX_NEG`); its scope (to punctuation or
   the best k) was also chosen on validation.

| k (method 2) | 1 | **2** | 3 | 4 | 5 | 6 | 8 | 10 | to punct. |
|---|---|---|---|---|---|---|---|---|---|
| Val accuracy | 0.8414 | **0.8448** | 0.8410 | 0.8396 | 0.8386 | 0.8366 | 0.8344 | 0.8322 | 0.8292 |

| Model | Val acc | Test acc | Δ test vs baseline |
|---|---|---|---|
| Baseline | 0.8346 | 0.8085 | – |
| NOT_ to punctuation | 0.8292 | 0.8088 | +0.04 |
| NOT_ next k = 2 | 0.8448 | 0.8168 | +0.83 |
| + Hu & Liu | 0.8448 | 0.8232 | +1.47 |
| + Hu & Liu, flipped in scope (k = 2) | 0.8470 | 0.8239 | +1.54 |

**Findings.**
- **Shorter scopes work better.** Validation accuracy falls steadily as k grows, and the
  classic scope-to-punctuation method gives no gain at all. A likely reason: long scopes
  rename many words that the negation does not actually affect ("n't think the *NOT_actors*…"), which
  splits their counts between two features and makes both estimates noisier, while k = 2
  covers the word a negation usually targets ("not good", "n't funny").
- **Negation does not simply reverse polarity.** The most negative `NOT_` features include
  `NOT_waste`, `NOT_worst`, `NOT_worth`, `NOT_redeeming` ("don't waste your time", "not
  worth it", "no redeeming qualities"), and the most positive include `NOT_disappoint`,
  `NOT_miss`, `NOT_perfect` ("won't disappoint", "don't miss it", "not perfect, but…").
  `NOT_waste` and `NOT_worst` stay negative although the negated word is negative,
  because these are fixed expressions. This is why the NOT_ methods, which learn each
  negated word's polarity from data, are more flexible than flipping.
- **Flipping adds little on top of the lexicon** (+0.07 points test). Lexicon words make
  up 7.3% of tokens, and only those inside a short scope change, so few markers flip.
- Significance of these differences is tested with McNemar's test in Week 4; the ones
  under about half a point are likely within noise.

<!-- results:start -->
### Cross-domain results

All models are trained once on the 20,000 IMDB training reviews and tested on IMDB and six target domains (balanced samples; Drugs.com unavailable). Settings come from validation tuning (expansion margin 0.15, negation k = 2). The full write-up, with figures, is `report/final_report.pdf`; every number below is generated from `results/` by `scripts/update_readme_results.py`.

| Model | IMDB test | DVD | Books | Yelp | Kitchen | Electr. | Fin. news | Mean (6) |
|---|---|---|---|---|---|---|---|---|
| Baseline | 0.808 | 0.774 | 0.761 | 0.717 | 0.665 | 0.634 | 0.589 | 0.690 |
| + Hu & Liu | +1.5* | +1.6* | +0.6 | +6.2* | +4.4* | +3.9* | +2.1* | 0.721 |
| + Expanded | +1.5* | +1.8* | +0.7 | +6.2* | +4.2* | +3.9* | +2.0* | 0.722 |
| NOT_ k = 2 | +0.8* | +1.5* | +1.9* | +1.5* | +3.1* | +2.1* | +0.3 | 0.708 |
| + Hu & Liu, flipped | +1.5* | +2.0* | +1.5* | +6.6* | +5.4* | +4.6* | +2.3* | 0.727 |
| **Combined** | +2.2* | +3.3* | +3.4* | +8.3* | +6.8* | +7.0* | +2.5* | 0.742 |

First row: baseline accuracy; other rows: change vs the baseline in points, * = significant (exact McNemar, Holm-corrected over the 15 model pairs per test set). All accuracies with 95% bootstrap intervals, per-class precision/recall and confusion matrices: `results/metrics_by_domain.csv`.

- The combined model is significantly better than the baseline on every test set; the mean over the target domains rises from 0.690 to 0.742.
- Outside movies the baseline mostly misses positive texts: positive recall 0.35 (electronics), 0.45 (kitchen), 0.48 (Yelp), against negative recall of about 0.9.
- The GloVe expansion never differs significantly from Hu & Liu alone; Hu & Liu's gain on books is not significant (p = 0.883).

### Domain distance vs accuracy drop (`results/domain_distance.json`)

Jensen–Shannon divergence between each domain's unigram distribution and IMDB training text, on equal 20,000-token samples (mean of 10 repeats); IMDB test gives the in-domain floor.

| Domain | JS (bits) | Drop, baseline | Drop, combined |
|---|---|---|---|
| IMDB test | 0.165 | – | – |
| DVD | 0.173 | 3.4 | 2.3 |
| Books | 0.214 | 4.7 | 3.5 |
| Yelp | 0.256 | 9.2 | 3.1 |
| Kitchen | 0.272 | 14.3 | 9.7 |
| Electr. | 0.270 | 17.4 | 12.7 |
| Fin. news | 0.499 | 21.9 | 21.6 |

Spearman ρ between distance and drop: 0.94 (p = 0.005) for the baseline, 0.89 (p = 0.019) for the combined model, over six domains.

![Distance vs drop](results/figures/distance_vs_drop.png)

### Word polarity across domains (`results/polarity_*.csv`, `results/embedding_vs_learned.csv`)

Learned polarity = smoothed log P(w|pos) − log P(w|neg) on a domain's own texts (words seen ≥ 10 times; |polarity| ≥ 0.7 is strong). The IMDB control is 2,000 IMDB test reviews, the same size as each target sample, so its column shows sampling noise alone.

| | IMDB control | DVD | Books | Yelp | Electr. | Kitchen | Fin. news |
|---|---|---|---|---|---|---|---|
| Polarity correlation with IMDB | 0.548 | 0.473 | 0.383 | 0.324 | 0.261 | 0.251 | 0.141 |
| Strong IMDB words that flip | 4.5% | 4.3% | 5.5% | 8.5% | 6.6% | 10.9% | 22.6% |
| Hu & Liu words agreeing strongly | 0.295 | 0.356 | 0.271 | 0.490 | 0.441 | 0.443 | – |

Sign agreement of the leave-one-out GloVe polarity with each domain's learned polarity, on strongly polar words:

| Words | IMDB control | DVD | Books | Yelp | Electr. | Kitchen | Fin. news |
|---|---|---|---|---|---|---|---|
| Hu & Liu words: GloVe / Hu & Liu label | 0.79 / 0.83 | 0.79 / 0.83 | 0.76 / 0.78 | 0.85 / 0.89 | 0.84 / 0.86 | 0.83 / 0.88 | – |
| Other words: GloVe | 0.59 | 0.55 | 0.57 | 0.55 | 0.53 | 0.55 | 0.73 |

For lexicon words GloVe nearly matches the hand-built labels; for all other words it is close to chance, which is why the GloVe-expanded lexicon adds nothing. Context-dependent words, the polarity flip table and contradicted lexicon words are in `results/context_words.csv`, `results/polarity_flip_table.csv` and `results/lexicon_word_stability.csv`.

### Accuracy by text length (`results/accuracy_by_length.csv`)

| Test set | < 50 tokens | 50–149 | 150–299 | ≥ 300 |
|---|---|---|---|---|
| IMDB test | 0.831 / 0.854 | 0.815 / 0.847 | 0.800 / 0.822 | 0.815 / 0.825 |
| DVD | 0.751 / 0.785 | 0.776 / 0.807 | 0.773 / 0.804 | 0.794 / 0.830 |
| Books | 0.749 / 0.808 | 0.772 / 0.803 | 0.785 / 0.817 | 0.712 / 0.737 |
| Yelp | 0.761 / 0.836 | 0.708 / 0.807 | 0.696 / 0.771 | 0.721 / 0.775 |
| Kitchen | 0.693 / 0.778 | 0.666 / 0.737 | 0.649 / 0.687 | – |
| Electr. | 0.643 / 0.729 | 0.643 / 0.717 | 0.635 / 0.677 | 0.542 / 0.600 |
| Fin. news | 0.590 / 0.615 | – | – | – |

Baseline / combined accuracy; bands under 100 texts omitted.

### Extension: unsupervised domain adaptation (`results/adaptation_by_domain.csv`, `results/adaptation.json`)

The IMDB model is adapted to each target domain using that domain's texts **without their labels** (labels only score the result). Four variants: the source model as is; **balance**, class-mass normalisation (Zhu et al., 2003), which shifts the decision threshold so that half of the target texts are predicted positive, as in training; **EM**, semi-supervised Naive Bayes (Nigam et al., 2000), which re-estimates word probabilities from the target texts' guessed labels; and **EM + balance**. Balance assumes the target's class balance is like the source's, which holds for these balanced test sets. The weight of the target texts in EM is chosen leave-one-domain-out, so no test label picks it.

| Combined model | DVD | Books | Yelp | Kitchen | Electr. | Fin. news | Mean |
|---|---|---|---|---|---|---|---|
| Source | 0.807 | 0.795 | 0.799 | 0.733 | 0.704 | 0.614 | 0.742 |
| + balance | -0.1 | -0.5 | +0.9 | +1.3 | +3.1* | +0.2 | 0.751 |
| + EM | +0.0 | -0.5 | -11.1* | -8.1* | -10.9* | +1.0 | 0.693 |
| + EM + balance | +0.1 | -1.8* | +0.6 | -0.1 | +1.6 | -1.1 | 0.741 |

Change vs the source model in points; * = significant (exact McNemar, uncorrected).

- **Plain EM collapses**: starting from a model biased toward negative, it trusts its own guesses and drifts until almost every text is negative (mean 0.693).
- **Re-centring the threshold helps most** (mean 0.742 → 0.751); on electronics positive recall rises from 0.48 to 0.74. Much of the cross-domain error is a miscalibrated decision threshold rather than missing knowledge.
- **EM + balance adds nothing beyond balance** (mean 0.741): the new target words it learns from 2,000 unlabelled texts are mostly brand and product names (*router*, *netgear*, *warranty* negative; *cupcakes*, *gelato* positive), topic associations rather than sentiment, echoing the GloVe expansion.

<!-- results:end -->

### Error analysis setup (`annotation/GUIDE.md`, `results/error_analysis/`)

For each of the seven test sets, 30 misclassified texts are sampled from the saved
predictions: 10 errors each from the baseline, the best single feature design on
validation (Hu & Liu with negation flipping, val 0.847) and the combined model, with no
text sampled twice (210 in total; list in `results/error_analysis/sample_manifest.csv`).
Each is labelled with one primary cause from the proposal's scheme: negation, contrast,
sarcasm, context-dependent polarity, domain vocabulary, or other; the guide gives
definitions, a fixed tie-break order and the rule separating context-dependent polarity
from domain vocabulary. Rows are shuffled so the annotator cannot see which model an item
came from.

Because each model's items are a random sample of *its* errors, the cause mix per model
and the share of baseline errors that the combined model fixes are computed only from the
items sampled from that model (counting every item a model gets wrong would over-weight
errors shared by several models). In the current sample the combined model fixes 15 of
the 70 baseline errors.

A random 10% is re-labelled at least seven days after pass 1, blind to the first labels,
and agreement is reported as Cohen's kappa, κ = (p<sub>o</sub> − p<sub>e</sub>) / (1 − p<sub>e</sub>)
(Cohen, 1960). The labelling sheets contain review text and stay local
(git-ignored); only item ids and labels are committed.

### Preprocessing notes

Real HTML tags (`<br />`, `<i>`, `<hr>`) are removed, but emoticons such as `>.<` and
`</3` are kept as text because they carry sentiment. Accented letters stay inside words
(*café*), decimals stay whole (*9.99*), and Windows-1252 dashes and quotes that survive as
control characters in some IMDB reviews are normalised to ASCII. The Yelp texts store
escape sequences as literal characters (a backslash followed by `n` in 48% of reviews,
escaped quotes, and Unicode codes such as `é`); the Yelp loader decodes them, since
otherwise a line break followed by "the" would become the token *nthe*.

## References

- Bird, S., Klein, E., & Loper, E. (2009). *Natural Language Processing with Python*. O'Reilly Media.
- Blitzer, J., Dredze, M., & Pereira, F. (2007). Biographies, Bollywood, Boom-boxes and Blenders: Domain Adaptation for Sentiment Classification. *Proceedings of ACL 2007*, 440–447.
- Cohen, J. (1960). A Coefficient of Agreement for Nominal Scales. *Educational and Psychological Measurement*, 20(1), 37–46.
- Councill, I. G., McDonald, R., & Velikovich, L. (2010). What's Great and What's Not: Learning to Classify the Scope of Negation for Improved Sentiment Analysis. *Proceedings of the Workshop on Negation and Speculation in NLP*, 51–59.
- Das, S. R., & Chen, M. Y. (2001). Yahoo! for Amazon: Extracting Market Sentiment from Stock Message Boards. *Proceedings of APFA 2001*.
- Gräßer, F., Kallumadi, S., Malberg, H., & Zaunseder, S. (2018). Aspect-Based Sentiment Analysis of Drug Reviews Applying Cross-Domain and Cross-Data Learning. *Proceedings of the 2018 International Conference on Digital Health*, 121–125.
- Hamilton, W. L., Clark, K., Leskovec, J., & Jurafsky, D. (2016). Inducing Domain-Specific Sentiment Lexicons from Unlabeled Corpora. *Proceedings of EMNLP 2016*, 595–605.
- Harris, C. R., et al. (2020). Array Programming with NumPy. *Nature*, 585, 357–362.
- Hu, M., & Liu, B. (2004). Mining and Summarizing Customer Reviews. *Proceedings of ACM SIGKDD 2004*, 168–177.
- Hunter, J. D. (2007). Matplotlib: A 2D Graphics Environment. *Computing in Science & Engineering*, 9(3), 90–95.
- Kallumadi, S., & Gräßer, F. (2018). Drug Reviews (Drugs.com) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5SK5S
- Lhoest, Q., et al. (2021). Datasets: A Community Library for Natural Language Processing. *Proceedings of EMNLP 2021: System Demonstrations*.
- Lin, J. (1991). Divergence Measures Based on the Shannon Entropy. *IEEE Transactions on Information Theory*, 37(1), 145–151.
- Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). Learning Word Vectors for Sentiment Analysis. *Proceedings of ACL 2011*, 142–150.
- Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). Good Debt or Bad Debt: Detecting Semantic Orientations in Economic Texts. *JASIST*, 65(4), 782–796.
- McKinney, W. (2010). Data Structures for Statistical Computing in Python. *Proceedings of the 9th Python in Science Conference*, 56–61.
- McNemar, Q. (1947). Note on the Sampling Error of the Difference between Correlated Proportions or Percentages. *Psychometrika*, 12(2), 153–157.
- Nigam, K., McCallum, A. K., Thrun, S., & Mitchell, T. (2000). Text Classification from Labeled and Unlabeled Documents using EM. *Machine Learning*, 39(2–3), 103–134.
- Pan, S. J., Ni, X., Sun, J.-T., Yang, Q., & Chen, Z. (2010). Cross-Domain Sentiment Classification via Spectral Feature Alignment. *Proceedings of WWW 2010*, 751–760.
- Pang, B., & Lee, L. (2004). A Sentimental Education: Sentiment Analysis Using Subjectivity Summarization Based on Minimum Cuts. *Proceedings of ACL 2004*, 271–278.
- Pang, B., & Lee, L. (2008). Opinion Mining and Sentiment Analysis. *Foundations and Trends in Information Retrieval*, 2(1–2), 1–135.
- Pang, B., Lee, L., & Vaithyanathan, S. (2002). Thumbs up? Sentiment Classification using Machine Learning Techniques. *Proceedings of EMNLP 2002*, 79–86.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
- Pennington, J., Socher, R., & Manning, C. D. (2014). GloVe: Global Vectors for Word Representation. *Proceedings of EMNLP 2014*, 1532–1543.
- Řehůřek, R., & Sojka, P. (2010). Software Framework for Topic Modelling with Large Corpora. *Proceedings of the LREC 2010 Workshop on New Challenges for NLP Frameworks*, 45–50.
- Taboada, M., Brooke, J., Tofiloski, M., Voll, K., & Stede, M. (2011). Lexicon-Based Methods for Sentiment Analysis. *Computational Linguistics*, 37(2), 267–307.
- Turney, P. D. (2002). Thumbs Up or Thumbs Down? Semantic Orientation Applied to Unsupervised Classification of Reviews. *Proceedings of ACL 2002*, 417–424.
- Virtanen, P., et al. (2020). SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python. *Nature Methods*, 17, 261–272.
- Wang, S., & Manning, C. D. (2012). Baselines and Bigrams: Simple, Good Sentiment and Topic Classification. *Proceedings of ACL 2012*, 90–94.
- Wang, S., Lv, G., Mazumder, S., & Liu, B. (2021). Detecting Domain Polarity-Changes of Words in a Sentiment Lexicon. *Findings of ACL-IJCNLP 2021*, 3657–3668.
- Wiegand, M., Balahur, A., Roth, B., Klakow, D., & Montoyo, A. (2010). A Survey on the Role of Negation in Sentiment Analysis. *Proceedings of the Workshop on Negation and Speculation in NLP*, 60–68.
- Wilson, T., Wiebe, J., & Hoffmann, P. (2005). Recognizing Contextual Polarity in Phrase-Level Sentiment Analysis. *Proceedings of HLT/EMNLP 2005*, 347–354.
- Zhang, X., Zhao, J., & LeCun, Y. (2015). Character-level Convolutional Networks for Text Classification. *NeurIPS 2015*, 649–657.
- Zhu, X., Ghahramani, Z., & Lafferty, J. (2003). Semi-Supervised Learning Using Gaussian Fields and Harmonic Functions. *Proceedings of ICML 2003*, 912–919.
