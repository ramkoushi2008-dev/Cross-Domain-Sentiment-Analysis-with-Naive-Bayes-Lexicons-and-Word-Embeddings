# Error-analysis labelling guide

The sheet `annotation/error_labels_pass1.xlsx` (created by `scripts/make_error_sheet.py`,
kept local because it contains review text) lists **210 misclassified texts**: 30 per test
set (IMDB test, four Amazon domains, Yelp, financial news), 10 sampled from the errors of
each of three models: the baseline, the best single feature design on validation (Hu & Liu
with negation flipping) and the combined model. Rows are shuffled, so you cannot tell which
model an item came from; the `pred_*` columns on the right show what each model predicted.

For every row, read the text and its gold label, and fill in:

| Column | What to enter |
|---|---|
| `cause` | **One** primary reason the classifier most likely failed (dropdown) |
| `second_cause` | Optional: a second reason, only if it clearly also applies |
| `gold_label_wrong` | `yes` if you think the dataset's label itself is wrong, else leave empty or `no` |
| `notes` | Optional: a short phrase pointing to the key words (useful for the report) |

## Causes

The examples below are invented for illustration; they are not taken from the datasets.

| Cause | Use when | Examples |
|---|---|---|
| `negation` | A negation changes the meaning and the bag of words misses it. | "not bad at all", "it won't disappoint", "no complaints", "never felt bored" |
| `contrast` | The text weighs two sides and the verdict is in one part, usually after *but*, *although*, *however*, or in the last sentence. | "great cast, but the story is a mess"; "my only complaint is the price" (positive) |
| `sarcasm` | The literal words say the opposite of what is meant. | "Oh perfect, it broke on day two." "What a masterpiece of boredom." |
| `context_dependent_polarity` | A word's polarity depends on the domain or on what it describes, and the movie-trained model reads it the movie way. | "unpredictable steering", "thin laptop", "loud speakers", "a dark roast" |
| `domain_vocabulary` | The sentiment is carried by words or phrases that are rare or neutral in movie reviews. | "returned it after a week", "stopped charging", "overcharged us", "profit rose 12%" |
| `other` | None of the above: mixed or neutral text, too little evidence, off-topic text, or a wrong gold label. | "Arrived on Tuesday." / a 3-star review labelled positive |

## Rules (apply them the same way in both passes)

1. **Judge from the text, not from the model.** Ask: *what in this text would a reader use
   to get the label right, and why would counting words miss it?*
2. **One primary cause.** If several apply, choose the one that, if handled, would most
   likely fix the prediction. If still unsure, use this order:
   `negation` > `contrast` > `sarcasm` > `context_dependent_polarity` > `domain_vocabulary` > `other`.
3. **`context_dependent_polarity` vs `domain_vocabulary`:** if the key word is common in
   movie reviews but means something else here (*thin*, *fast*, *convenient*), it is
   context-dependent; if the key phrase barely occurs in movie reviews (*refund*,
   *battery*, *waiter*, *shares*), it is domain vocabulary.
4. **Wrong gold label:** choose `other` and set `gold_label_wrong = yes`.
5. **Do not spend more than about a minute per item.** For very long reviews, read the
   first and last few sentences, where the verdict usually is.

## Workflow

1. **Pass 1:** label all 210 rows (about 3–4 hours; it can be split over several days).
   Save the file in Excel as `.xlsx` (not CSV) so the dropdowns and text are kept.
2. Run `python scripts/run_error_analysis.py` at any point; it counts only labelled rows and
   writes text-free summaries to `results/error_analysis/`.
3. **Pass 2, at least 7 days after pass 1 was last saved:** run
   `python scripts/make_error_sheet.py --pass2`. It creates
   `annotation/error_labels_pass2.xlsx` with a random 10% of the items, in a new order and
   without your pass-1 labels. Label them **without looking at pass 1**.
4. Run `python scripts/run_error_analysis.py` again: it reports Cohen's kappa between the two
   passes and lists the disagreements.

Neither sheet is ever overwritten by the scripts, so re-running them cannot lose labels.
