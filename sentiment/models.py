"""The six feature designs compared in the ablation, with settings fixed by validation tuning
(expansion margin 0.15 -> results/expanded_lexicon.csv; negation k = 2)."""
import csv
import os

from .features import combined, negate_words, with_flipped_lexicon, with_lexicon
from .lexicons import load_hu_liu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
NEGATION_K = 2
EXPANSION_MARGIN = 0.15


def load_expanded(hl):
    """Hu & Liu plus the GloVe words selected on validation (seed labels win)."""
    lex = dict(hl)
    with open(os.path.join(RESULTS, "expanded_lexicon.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lex.setdefault(row["word"], 1 if row["label"] == "positive" else -1)
    return lex


def build_models():
    """name -> token transform (None = plain bag of words)."""
    hl = load_hu_liu()
    exp = load_expanded(hl)
    k = NEGATION_K
    return {
        "baseline": None,
        "+hu_liu": with_lexicon(hl),
        "+expanded": with_lexicon(exp),
        f"NOT_k{k}": negate_words(k),
        f"+hu_liu_flip_k{k}": with_flipped_lexicon(hl, k=k),
        "combined": combined(exp, k=k),
    }, {"hu_liu": hl, "expanded": exp}
