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
python scripts/make_error_sheet.py  # error-analysis sheet to label (see annotation/GUIDE.md)
python scripts/run_error_analysis.py  # summarise labels, Cohen's kappa between passes
python report/build_report.py       # final report PDF, built from results/ -> report/final_report.pdf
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
- [ ] Week 5 – error analysis, agreement check, report
  - [x] Error sample (210 errors: 30 per test set, 10 from each of three models), labelling
        sheet, guide and analysis scripts
  - [ ] Labelling pass 1 (in progress)
  - [ ] Re-labelling 10% after at least a week, Cohen's kappa
  - [ ] Final report (draft in `report/final_report.pdf`; error-analysis section pending)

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
| Yelp | 19,000 / 19,000 | 2,000 | 163 |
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

### Feature ablation and cross-domain tests (`results/accuracy_by_domain.csv`, `results/delta_by_domain.csv`)

All models are trained once on the 20,000 IMDB training reviews and tested on IMDB and
on six target domains (balanced samples; Drugs.com unavailable, see above). Settings come
from validation tuning: expansion margin 0.15, negation k = 2. **Combined** = GloVe-expanded
Hu & Liu lexicon markers, flipped inside negation scopes and looked up on the original
tokens, plus `NOT_` marking of the next 2 words. MPQA is not yet included.

Accuracy:

| Model | IMDB test | Books | DVD | Electronics | Kitchen | Yelp | FinPhrase | Mean (targets) |
|---|---|---|---|---|---|---|---|---|
| Baseline | 0.808 | 0.761 | 0.775 | 0.634 | 0.665 | 0.673 | 0.589 | 0.683 |
| + Hu & Liu | 0.823 | 0.767 | 0.790 | 0.673 | 0.710 | 0.729 | 0.610 | 0.713 |
| + Expanded | 0.823 | 0.768 | 0.792 | 0.674 | 0.708 | 0.732 | 0.609 | 0.714 |
| NOT_ k = 2 | 0.817 | 0.780 | 0.790 | 0.655 | 0.696 | 0.691 | 0.593 | 0.701 |
| + Hu & Liu, flipped | 0.824 | 0.777 | 0.794 | 0.681 | 0.719 | 0.732 | 0.613 | 0.719 |
| **Combined** | **0.830** | **0.796** | **0.808** | **0.704** | **0.733** | **0.749** | **0.614** | **0.734** |

Change vs baseline (percentage points):

| Model | IMDB test | Books | DVD | Electronics | Kitchen | Yelp | FinPhrase |
|---|---|---|---|---|---|---|---|
| + Hu & Liu | +1.47 | +0.60 | +1.55 | +3.90 | +4.45 | +5.60 | +2.07 |
| + Expanded | +1.48 | +0.70 | +1.75 | +3.95 | +4.25 | +5.90 | +1.99 |
| NOT_ k = 2 | +0.83 | +1.90 | +1.50 | +2.10 | +3.10 | +1.75 | +0.33 |
| + Hu & Liu, flipped | +1.54 | +1.55 | +1.95 | +4.65 | +5.40 | +5.85 | +2.32 |
| Combined | +2.16 | +3.45 | +3.30 | +6.95 | +6.80 | +7.60 | +2.48 |

**Preliminary findings (significance tests and domain distances follow in Week 4).**
- **Every domain loses accuracy outside movies.** Relative to IMDB test, the baseline
  loses 3.4 points on DVDs and 4.7 on books (the domains closest to movies), 13.5–17.4
  on Yelp, kitchen and electronics, and 21.9 on financial news.
- **Lexicon features transfer better than they help in-domain.** Hu & Liu adds +1.5
  points on IMDB but +3.9 to +5.6 on electronics, kitchen and Yelp. A general-purpose
  lexicon does not depend on movie vocabulary, so its value grows as the vocabulary
  shifts. The GloVe expansion adds nothing beyond Hu & Liu in any domain.
- **The baseline's errors outside movies are mostly missed positives.** Its positive
  recall drops to 0.35 (electronics), 0.45 (kitchen) and 0.38 (Yelp), while negative
  recall stays at 0.89–0.97. The combined model raises positive recall to 0.48 / 0.57 /
  0.53, which accounts for most of its gain. Why the positive vocabulary of these domains
  transfers worse than the negative one is a question for the Week 4 polarity comparison.
- **Negation (NOT_ k = 2) helps most on books (+1.9)**, the domain with long, movie-like
  reviews, and helps least on financial news (+0.3): only 1.0% of financial sentences contain a
  negation, against 72–74% of book and Yelp reviews.
- **The combined model is the best in every domain** and narrows the mean drop from
  IMDB test to the targets from 12.6 to 9.6 points.
- **Financial news stays near chance (0.59–0.61).** 10% of its tokens never occur in
  IMDB training (1–3% for the other domains), and Hu & Liu words make up only 2.4% of its
  tokens (6–7% elsewhere): financial sentiment is often carried by factual words such as
  *profit*, *rose* or *decline*, which are not opinion words.

### Confidence intervals and significance (`results/metrics_by_domain.csv`, `results/mcnemar_tests.csv`)

Every accuracy now has a 95% percentile bootstrap interval (1,000 resamples), and every
pair of the six models is compared on each test set with an exact McNemar test
(McNemar, 1947); p-values are Holm-corrected over the 15 pairs within each test set.
All predictions are saved in `results/predictions/` (labels only, no text).

| Test set | Baseline (95% CI) | Combined (95% CI) |
|---|---|---|
| IMDB test (25,000) | 0.809 [0.803, 0.813] | 0.830 [0.825, 0.835] |
| DVD (2,000) | 0.775 [0.756, 0.792] | 0.808 [0.791, 0.824] |
| Books (2,000) | 0.761 [0.742, 0.781] | 0.796 [0.779, 0.814] |
| Yelp (2,000) | 0.673 [0.651, 0.694] | 0.749 [0.729, 0.769] |
| Kitchen (2,000) | 0.665 [0.644, 0.684] | 0.733 [0.713, 0.751] |
| Electronics (2,000) | 0.634 [0.614, 0.655] | 0.704 [0.683, 0.722] |
| Financial news (1,208) | 0.589 [0.561, 0.618] | 0.614 [0.585, 0.642] |

Holm-corrected McNemar p-values for the key comparisons (* = significant at 0.05):

| Comparison | IMDB test | Books | DVD | Electr. | Kitchen | Yelp | Fin. |
|---|---|---|---|---|---|---|---|
| Baseline vs + Hu & Liu | <0.001* | 0.88 | 0.003* | <0.001* | <0.001* | <0.001* | <0.001* |
| Baseline vs NOT_ k = 2 | <0.001* | <0.001* | 0.002* | <0.001* | <0.001* | <0.001* | 1.00 |
| Baseline vs combined | <0.001* | <0.001* | <0.001* | <0.001* | <0.001* | <0.001* | 0.001* |
| + Hu & Liu vs + expanded | 0.86 | 1.00 | 1.00 | 1.00 | 0.29 | 0.44 | 1.00 |
| + Hu & Liu vs flipped | 0.54 | 0.003* | 0.58 | 0.018* | 0.003* | 0.60 | 1.00 |
| Flipped vs combined | <0.001* | 0.002* | 0.005* | <0.001* | 0.011* | <0.001* | 1.00 |

- **The combined model is significantly better than the baseline on every test set**,
  including financial news, and significantly better than every single feature design
  on IMDB test and all five review domains (not on financial news, where only
  `NOT_` k = 2 is beaten).
- **The GloVe expansion never differs significantly from Hu & Liu alone**, on any test
  set, confirming the Week 2 finding that it adds nothing.
- **Lexicon flipping is significant only on books, electronics and kitchen**, not on
  IMDB itself, so its in-domain gain (+0.07) is within noise.
- **Correction to the earlier reading:** the +0.6 gain of Hu & Liu on books is not
  significant (p = 0.88); the lexicon helps on books only together with negation.
- **Negation (NOT_ k = 2) does not change financial news at all** (p = 1.00), consistent
  with only 1% of its sentences being negated.

### Domain distance vs accuracy drop (`results/domain_distance.json`, `results/figures/distance_vs_drop.png`)

Distance is the Jensen–Shannon divergence (Lin, 1991) between a domain's unigram
distribution and that of IMDB training text. Because the domains differ about tenfold in
size, and a small sample alone makes a distribution look distant, both sides are
estimated from equal samples of 20,000 tokens (mean of 10 repeats; standard deviation
≤ 0.003). IMDB test, at 0.166, gives the in-domain floor of this measure.

| Domain | JS divergence (bits) | Drop, baseline (points) | Drop, combined (points) |
|---|---|---|---|
| IMDB test (reference) | 0.166 | – | – |
| DVD | 0.173 | 3.4 | 2.3 |
| Books | 0.214 | 4.7 | 3.5 |
| Electronics | 0.270 | 17.4 | 12.7 |
| Kitchen | 0.272 | 14.3 | 9.7 |
| Yelp | 0.273 | 13.5 | 8.1 |
| Financial news | 0.499 | 21.9 | 21.6 |

![Distance vs drop](results/figures/distance_vs_drop.png)

- **Distance orders the domains as expected**: DVD, which is closest to movies, is
  barely farther from IMDB than IMDB test itself; financial news is three times as far.
- **The drop grows with distance**: Spearman ρ = 0.77 for both models (p = 0.07, n = 6).
  As planned in the proposal, with six domains this is suggestive, not conclusive.
- **Distance does not explain everything.** Electronics, kitchen and Yelp are equally
  distant (0.270–0.273) yet lose 13.5–17.4 points; and the combined model shrinks the drop
  by 4.7–5.4 points on these three but by only 0.3 on financial news. The features recover
  part of the gap where the *sentiment* vocabulary is shared, but not where the domain
  expresses sentiment in different words.

### Word polarity across domains (`results/polarity_*.csv`, `results/context_words.csv`, `results/lexicon_word_stability.csv`)

A word's learned polarity in a domain is its smoothed Naive Bayes log ratio on that
domain's own labelled texts, polarity(w) = log P(w | pos) − log P(w | neg), for words
seen at least 10 times; |polarity| ≥ 0.7 (about twice as likely in one class) counts as
*strong*. IMDB polarity comes from the 20,000 training reviews and each target domain
from its 2,000-text test sample. Because the targets are 10× smaller, a **control** is
added: a balanced 2,000-review sample of IMDB test, the same domain at the same size,
which shows how much disagreement sampling noise alone produces.

| | IMDB control | DVD | Books | Yelp | Electr. | Kitchen | Fin. news |
|---|---|---|---|---|---|---|---|
| Polarity rank correlation with IMDB (Spearman) | 0.548 | 0.474 | 0.383 | 0.323 | 0.261 | 0.251 | 0.141 |
| Strong IMDB words that flip strongly | 4.5% | 4.3% | 5.5% | 8.2% | 6.6% | 10.9% | 22.6% |
| Hu & Liu words agreeing in sign with the data | 0.685 | 0.718 | 0.680 | 0.785 | 0.759 | 0.786 | (11 words) |
| … agreeing *strongly* (same sign, ≥ 0.7) | 0.295 | 0.356 | 0.271 | 0.495 | 0.441 | 0.443 | – |

- **Polarity stability follows domain distance.** Correlation with IMDB polarity falls
  from 0.47 (DVD) to 0.14 (financial news), in nearly the same order as the
  Jensen–Shannon distance. DVD and books flip no more often than the same-domain control
  (4–6%), while kitchen flips at 2.4 times the noise rate and financial news at 5 times.
- **Lexicon labels fit product and restaurant reviews better than movie reviews**, even
  at equal sample size: about half of Hu & Liu words are strongly polar in the expected
  direction in Yelp, electronics and kitchen reviews, against under a third in movie
  reviews. In movie reviews many negative lexicon words describe the plot, not the
  reviewer's opinion: *tragic* (+1.06), *crime* (+0.55), *dark* (+0.32) and *disturbing*
  (+0.09) are neutral or even positive there. This explains the cross-domain result that
  lexicon features help most in exactly these domains.

**Context-dependent words chosen in advance** (from the sentiment literature, before
looking at the data), polarity with count in brackets:

| Word | IMDB | Electronics | Kitchen | Yelp | Books |
|---|---|---|---|---|---|
| *thin* | −0.63 (252) | +1.04 (17) | −0.69 (52) | +0.41 (42) | −0.88 (23) |
| *fast* | −0.26 (574) | +0.94 (79) | +0.44 (49) | +0.83 (91) | +0.60 (36) |
| *loud* | −0.42 (320) | +0.57 (61) | −0.27 (35) | −0.76 (35) | – |
| *expensive* | −0.43 (101) | +0.40 (102) | −0.26 (60) | −0.11 (80) | −0.63 (22) |
| *heavy* | +0.05 (289) | +0.64 (44) | +0.98 (115) | +1.33 (14) | −0.63 (25) |
| *predictable* | −1.06 (692) | – | – | – | −1.84 (21) |

*thin* (a thin plot vs a thin laptop), *fast* and *loud* (loud speakers) change sign
between movies and products; *predictable* stays negative wherever it occurs. The
proposal's own example, *unpredictable*, is positive in movies (+0.92, 62 times) but too
rare in the 2,000-text target samples to be measured, a limit of the sample sizes.

**Polarity flip table** (`results/polarity_flip_table.csv`): 30 words are strongly
polar in IMDB and strongly polar the other way in some domain (alphabetic words, at
least 20 occurrences in both). Two of them flip in the IMDB control as well, so roughly
that share is noise. Clear cases:

| Word | Hu & Liu | IMDB | Flipped in | Likely reason |
|---|---|---|---|---|
| *convenient* | positive | −0.75 | kitchen +1.90 | "conveniently" contrived plots vs convenient appliances |
| *knife* | negative | −0.74 | kitchen +0.73 | a violent scene vs a product being reviewed |
| *charged* | – | +0.70 | Yelp −2.48 | "charged" (overcharged) is a complaint in restaurants |
| *manager* | – | +0.73 | Yelp −1.53 | asking for the manager signals a bad visit |
| *fixed* | – | +0.78 | electronics −1.42 | a product that had to be fixed |
| *loved* | positive | +1.09 | electronics −0.80 | plausibly "loved it until it broke"; to check in error analysis |

**Lexicon words the data contradicts.** Of 270 Hu & Liu words present in at least four
domains, 146 have the opposite sign in at least one. Some are contradicted almost
everywhere, because of how they are used rather than what they mean: *complaint*
(negative label, positive in all 6 domains: "my only complaint is…"), *better*
(positive label, negative in 5 of 6: "could have been better"), *excited* (negative in
all 6: "I was so excited… but"), *decent* and *fair* (faint praise), and *regret*
(positive in all 5: "you won't regret it", a negation). These are the contrast,
faint-praise and negation patterns the error analysis will label.

### Accuracy by text length (`results/accuracy_by_length.csv`)

| Test set | < 50 tokens | 50–149 | 150–299 | ≥ 300 |
|---|---|---|---|---|
| IMDB test | 0.831 / 0.854 | 0.815 / 0.847 | 0.800 / 0.822 | 0.815 / 0.825 |
| Books | 0.749 / 0.808 | 0.772 / 0.804 | 0.785 / 0.817 | 0.712 / 0.737 |
| DVD | 0.751 / 0.785 | 0.776 / 0.807 | 0.773 / 0.804 | 0.794 / 0.830 |
| Electronics | 0.643 / 0.729 | 0.643 / 0.716 | 0.635 / 0.677 | 0.542 / 0.600 |
| Kitchen | 0.693 / 0.778 | 0.666 / 0.737 | 0.649 / 0.687 | (72 texts) |
| Yelp | 0.763 / 0.826 | 0.659 / 0.760 | 0.640 / 0.698 | 0.653 / 0.707 |
| Financial news | 0.590 / 0.615 | (25 texts) | – | – |

Baseline / combined accuracy; bands under 100 texts are not reported.

- **In movie reviews length hardly matters, but in product and restaurant reviews
  longer texts are classified worse.** Yelp falls from 0.763 (short) to 0.640 (150–299
  tokens), electronics from 0.643 to 0.542 (≥ 300). A plausible explanation, to be
  checked in the error analysis: long reviews contain more domain-specific, non-opinion
  words, each carrying an IMDB-learned bias that Naive Bayes adds up, and long product
  reviews often narrate a problem before the verdict.
- **Length does not explain the financial-news failure.** Short texts are the easiest
  in every other target domain (0.64–0.76), yet financial sentences, almost all under 50
  tokens, stay at 0.59: the problem there is vocabulary, not length.
- **The combined model helps most on short texts** (+6 to +9 points under 50 tokens in
  electronics, kitchen and Yelp), where each lexicon marker is a larger share of the evidence.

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
errors shared by several models). In the current sample the combined model fixes 13 of
the 70 baseline errors.

A random 10% is re-labelled at least seven days after pass 1, blind to the first labels,
and agreement is reported as Cohen's kappa, κ = (p<sub>o</sub> − p<sub>e</sub>) / (1 − p<sub>e</sub>)
(Cohen, 1960). The labelling sheets contain review text and stay local
(git-ignored); only item ids and labels are committed.

### Preprocessing notes

Real HTML tags (`<br />`, `<i>`, `<hr>`) are removed, but emoticons such as `>.<` and
`</3` are kept as text because they carry sentiment. Accented letters stay inside words
(*café*), decimals stay whole (*9.99*), and Windows-1252 dashes and quotes that survive as
control characters in some IMDB reviews are normalised to ASCII.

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
