"""Unit tests for preprocessing, the data split, the classifier and the metrics.

Run with:  python -m pytest tests   (or: python tests/test_core.py)
"""
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sentiment.data import balanced_sample, train_val_split
from sentiment.evaluate import report
from sentiment.naive_bayes import NaiveBayes
from sentiment.preprocess import tokenize


def test_tokenize_keeps_negation_and_strips_html():
    assert tokenize("Not good.<br /><br />I didn't LIKE it") == \
        ["not", "good", ".", "i", "did", "n't", "like", "it"]
    assert tokenize("can't won't") == ["ca", "n't", "wo", "n't"]
    assert tokenize("a &amp; b") == ["a", "&", "b"]


def test_tokenize_edge_cases():
    # real tags removed, emoticons kept
    assert tokenize("see <i>Boomerang</i>.<hr>Yuck >.< </3") == \
        ["see", "boomerang", ".", "yuck", ">", ".", "<", "<", "/", "3"]
    # accented letters stay inside words; decimals stay whole
    assert tokenize("Café Señor costs $9.99") == ["café", "señor", "costs", "$", "9.99"]
    # Windows-1252 dashes/quotes and typographic apostrophes normalised
    assert tokenize("good\x96really \x93fun\x94 shouldn’t") == \
        ["good", "-", "really", '"', "fun", '"', "should", "n't"]
    assert tokenize("well-made, must_see") == ["well-made", ",", "must", "_", "see"]


def test_unescape_yelp():
    from sentiment.data import unescape_yelp
    bs = chr(92)
    raw = "Great food." + bs + "n" + bs + "nThe staff said " + bs + '"hi' + bs + '".'
    assert unescape_yelp(raw) == 'Great food.  The staff said "hi".'
    assert tokenize(unescape_yelp(raw))[:5] == ["great", "food", ".", "the", "staff"]
    assert unescape_yelp("caf" + bs + "u00e9 " + bs + "u00e0 la") == "café à la"


def test_train_val_split_is_stratified_and_disjoint():
    docs = [(f"d{i}", i % 2) for i in range(100)]
    train, val = train_val_split(docs, n_val=20, seed=0)
    assert len(val) == 20 and len(train) == 80
    assert sum(l for _, l in val) == 10
    assert not set(t for t, _ in train) & set(t for t, _ in val)
    assert train_val_split(docs, 20, 0) == (train, val)  # deterministic


def test_balanced_sample_caps_at_smaller_class():
    docs = [("p", 1)] * 50 + [("n", 0)] * 8
    s = balanced_sample(docs, max_per_class=1000)
    assert len(s) == 16 and sum(l for _, l in s) == 8


def test_naive_bayes_matches_hand_computation():
    # Jurafsky & Martin (3rd ed.) worked example, section 4.3
    train = [("just plain boring", 0), ("entirely predictable and lacks energy", 0),
             ("no surprises and very few laughs", 0), ("very powerful", 1),
             ("the most fun film of the summer", 1)]
    X = [Counter(t.split()) for t, _ in train]
    y = [l for _, l in train]
    nb = NaiveBayes(alpha=1.0).fit(X, y)
    test = Counter("predictable with no fun".split())
    sc = nb.scores(test)
    # P(-)P(S|-) = 3/5 * (2*2*1)/34^3 ; P(+)P(S|+) = 2/5 * (1*1*2)/29^3
    import math
    assert math.isclose(sc[0], math.log(3 / 5 * 4 / 34 ** 3))
    assert math.isclose(sc[1], math.log(2 / 5 * 2 / 29 ** 3))
    assert nb.predict_one(test) == 0


def test_report_matches_sklearn():
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
    y_true = [1, 1, 1, 0, 0, 0, 1, 0, 1, 1]
    y_pred = [1, 0, 1, 0, 1, 0, 1, 0, 0, 1]
    r = report(y_true, y_pred)
    p, rc, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1])
    assert abs(r["accuracy"] - accuracy_score(y_true, y_pred)) < 1e-12
    assert abs(r["pos"]["precision"] - p[1]) < 1e-12 and abs(r["neg"]["recall"] - rc[0]) < 1e-12
    assert abs(r["macro_f1"] - f.mean()) < 1e-12
    assert r["confusion"] == confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()


def test_lexicon_markers_appended_not_replacing():
    from sentiment.features import lexicon_markers, with_lexicon
    lex = {"good": 1, "boring": -1, "great": 1}
    toks = ["a", "good", "but", "boring", "film", ",", "good"]
    assert lexicon_markers(toks, lex) == ["LEX_POS", "LEX_NEG", "LEX_POS"]
    assert lexicon_markers(toks, lex, name="HL") == ["HL_POS", "HL_NEG", "HL_POS"]
    assert with_lexicon(lex)(toks) == toks + ["LEX_POS", "LEX_NEG", "LEX_POS"]


def test_hu_liu_lexicon_loads():
    from sentiment.lexicons import HU_LIU_DIR, load_hu_liu
    if not os.path.isdir(HU_LIU_DIR):
        return  # data not downloaded
    lex = load_hu_liu()
    assert 6700 < len(lex) < 6800
    assert lex["good"] == 1 and lex["bad"] == -1 and lex["naïve"] == -1


def test_parse_mpqa_line():
    from sentiment.lexicons import parse_mpqa_line
    e = parse_mpqa_line("type=strongsubj len=1 word1=abandoned pos1=adj stemmed1=n priorpolarity=negative")
    assert e["word1"] == "abandoned" and e["priorpolarity"] == "negative"


def test_negation_scope_and_not_prefix():
    from sentiment.features import negate_words, negation_scope
    toks = ["it", "was", "n't", "a", "good", "film", ",", "but", "fun", "."]
    assert negation_scope(toks) == [False, False, False, True, True, True, False, False, False, False]
    assert negate_words()(toks) == ["it", "was", "n't", "NOT_a", "NOT_good", "NOT_film",
                                    ",", "but", "fun", "."]
    # k words, still stopping at punctuation
    assert negate_words(k=1)(toks)[3:6] == ["NOT_a", "good", "film"]
    assert negate_words(k=5)(toks)[6:] == [",", "but", "fun", "."]
    # "no" and "never" are cues; a new negator restarts the scope
    assert negate_words(k=2)("no plot never ever again".split()) == \
        ["no", "NOT_plot", "never", "NOT_ever", "NOT_again"]


def test_flipped_lexicon_markers():
    from sentiment.features import compose, lexicon_markers_flipped, negate_words, with_flipped_lexicon
    lex = {"good": 1, "bad": -1}
    toks = ["not", "good", ",", "not", "bad", ",", "good"]
    assert lexicon_markers_flipped(toks, lex) == ["LEX_NEG", "LEX_POS", "LEX_POS"]
    assert with_flipped_lexicon(lex)(toks) == toks + ["LEX_NEG", "LEX_POS", "LEX_POS"]
    # composition: NOT_ marking then lexicon lookup sees NOT_good, so no marker for it
    assert compose(negate_words(), None)(["not", "good"]) == ["not", "NOT_good"]


def test_combined_looks_up_lexicon_before_not_marking():
    from sentiment.features import combined
    lex = {"good": 1, "boring": -1}
    toks = ["not", "good", ",", "boring", "film"]
    assert combined(lex, k=2)(toks) == ["not", "NOT_good", ",", "boring", "film", "LEX_NEG", "LEX_NEG"]


def test_mcnemar_and_holm():
    from sentiment.stats import holm, mcnemar
    y = [1] * 20
    a = [1] * 15 + [0] * 5          # A right on the first 15
    b = [1] * 10 + [0] * 10         # B right on the first 10
    r = mcnemar(y, a, b)
    assert r["a_only_correct"] == 5 and r["b_only_correct"] == 0
    assert abs(r["p_value"] - 2 * 0.5 ** 5) < 1e-12        # exact two-sided binomial
    assert mcnemar(y, a, a)["p_value"] == 1.0
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]


def test_bootstrap_ci_and_js():
    from sentiment.stats import bootstrap_ci, js_divergence
    y = [1] * 1000
    pred = [1] * 800 + [0] * 200
    lo, hi = bootstrap_ci(y, pred)
    assert lo < 0.8 < hi and 0.02 < hi - lo < 0.07          # ~ +-1.96*sqrt(.16/1000)
    same, _, _ = js_divergence(["a", "b"] * 500, ["a", "b"] * 500, n_tokens=1000, repeats=2)
    disjoint, _, _ = js_divergence(["a"] * 100, ["b"] * 100, n_tokens=100, repeats=1)
    assert same < 0.01 and abs(disjoint - 1.0) < 1e-12


def test_domain_polarity_agreement_and_flips():
    import math
    from sentiment.polarity import domain_polarity, flips, lexicon_agreement
    docs = [["good", "plot"], ["good", "fun"], ["bad", "plot"], ["bad", "slow"]]
    y = [1, 1, 0, 0]
    pol = domain_polarity(docs, y, min_count=1)
    # V = {good, plot, fun, bad, slow} = 5; 4 tokens per class
    assert math.isclose(pol["good"][0], math.log(3 / 9) - math.log(1 / 9))
    assert math.isclose(pol["plot"][0], 0.0) and pol["plot"][1] == 2
    assert "fun" not in domain_polarity(docs, y, min_count=2)
    agr = lexicon_agreement(pol, {"good": 1, "bad": -1, "slow": 1, "absent": 1})
    assert agr["n_shared"] == 3 and math.isclose(agr["agree"], 2 / 3) and math.isclose(agr["flipped"], 1 / 3)
    polarities = {"imdb": {"slow": (-1.0, 50), "good": (1.0, 90)},
                  "kitchen": {"slow": (0.9, 30), "good": (1.2, 40)}}
    f = flips(polarities, strength=0.7)
    assert [r[0] for r in f] == ["slow"] and math.isclose(f[0][3], 0.9)


def test_error_sampling_and_kappa():
    from sentiment.annotation import cohen_kappa, sample_errors
    gold = [1, 1, 0, 0, 1, 0]
    preds = {"a": [0, 0, 0, 1, 1, 0],    # errors at 0, 1, 3
             "b": [0, 1, 1, 0, 1, 0]}    # errors at 0, 2
    s = sample_errors(gold, preds, ["a", "b"], per_model=2, seed=1)
    idx = [i for i, _ in s]
    assert len(idx) == len(set(idx))                           # no text twice
    assert all(gold[i] != preds[m][i] for i, m in s)          # every sample is that model's error
    from_a = {i for i, m in s if m == "a"}
    from_b = {i for i, m in s if m == "b"}
    assert len(from_a) == 2 and from_a <= {0, 1, 3}
    assert from_b == {0, 2} - from_a                           # b takes its unused errors (<= 2)
    assert s == sample_errors(gold, preds, ["a", "b"], per_model=2, seed=1)   # deterministic
    # kappa: 2 categories, worked example
    a = ["x", "x", "y", "y", "x", "y", "x", "x", "y", "y"]
    b = ["x", "x", "y", "x", "x", "y", "y", "x", "y", "y"]
    # p_o = 0.8, p_e = 0.5*0.5 + 0.5*0.5 = 0.5 -> kappa = 0.6
    assert abs(cohen_kappa(a, b) - 0.6) < 1e-12
    assert cohen_kappa(["x"] * 3, ["x"] * 3) == 1.0


def test_nb_from_counts_matches_fit_and_em_learns_new_words():
    from sentiment.adaptation import em_adapt, nb_from_counts, posteriors
    X = [Counter("good fun".split()), Counter("good".split()), Counter("bad dull".split()), Counter("bad".split())]
    y = [1, 1, 0, 0]
    fit = NaiveBayes().fit(X, y)
    cnt = {c: Counter() for c in (0, 1)}
    for x, l in zip(X, y):
        cnt[l].update(x)
    built = nb_from_counts(cnt, Counter(y))
    assert built.V == fit.V and all(abs(built.loglik[c][w] - fit.loglik[c][w]) < 1e-12
                                    for c in (0, 1) for w in fit.V)
    p = posteriors(fit, Counter(["good"]))
    assert abs(p[0] + p[1] - 1) < 1e-12 and p[1] > 0.5
    # target texts: "tasty" never appears in the source but co-occurs with "good"
    X_t = [Counter("good tasty".split()), Counter("tasty good".split()), Counter("bad soggy".split()),
           Counter("soggy bad".split()), Counter(["tasty"]), Counter(["soggy"])]
    before = fit.predict([Counter(["tasty"]), Counter(["soggy"])])
    nb, pred, hist = em_adapt(X, y, X_t, lam=1.0, iterations=5)
    assert "tasty" not in fit.V and "tasty" in nb.V
    assert nb.predict([Counter(["tasty"]), Counter(["soggy"])]) == [1, 0]
    assert pred == nb.predict(X_t)   # without balance, predictions are the model's own
    assert before[0] == before[1]    # before adaptation both words are unknown: no distinction
    assert hist[0]["iteration"] == 0 and len(hist) >= 2


def test_class_mass_normalisation():
    from sentiment.adaptation import _sigmoid, balance_shift, balanced_predict
    s = [-6.0, -4.0, -3.0, -2.0, -1.0, 5.0]          # a model biased toward negative
    t = balance_shift(s, 0.5)
    assert abs(sum(_sigmoid(v - t) for v in s) / len(s) - 0.5) < 1e-6
    X = [Counter(["good"])] * 3 + [Counter(["bad"])] * 3
    nb = NaiveBayes().fit([Counter(["good"])] + [Counter(["bad"])] * 9, [1] + [0] * 9)
    assert nb.predict(X) == [0] * 6                  # prior 9:1 negative swamps one "good"
    pred, _ = balanced_predict(nb, X, 0.5)
    assert pred == [1, 1, 1, 0, 0, 0]


class _FakeKV:
    """Tiny stand-in for gensim KeyedVectors with 2-d vectors."""
    def __init__(self, vecs):
        import numpy as np
        self.vecs = {w: np.array(v, dtype=float) for w, v in vecs.items()}
        self.key_to_index = {w: i for i, w in enumerate(vecs)}

    def __getitem__(self, w):
        return self.vecs[w]


def test_expansion_gaps_margin_and_seed_priority():
    from sentiment.expansion import compare_labels, expand, label_by_margin, polarity_gaps
    kv = _FakeKV({"good": [1, 0], "great": [0.9, 0.1], "bad": [0, 1], "awful": [0.1, 0.9],
                  "superb": [0.95, 0.05], "dreadful": [0.05, 0.95], "meh": [0.7, 0.7]})
    seed = {"good": 1, "great": 1, "bad": -1, "awful": -1}
    gaps = polarity_gaps(["superb", "dreadful", "meh"], seed, kv, k=2)
    assert gaps["superb"] > 0.5 and gaps["dreadful"] < -0.5 and abs(gaps["meh"]) < 1e-6
    assert label_by_margin(gaps, 0.1) == {"superb": 1, "dreadful": -1}  # "meh" left out
    # seed labels always win over embedding labels
    assert expand(seed, {"good": -0.9, "superb": 0.8}, 0.1) == {**seed, "superb": 1}
    rows = compare_labels({"superb": 0.8, "dreadful": 0.2}, {"superb": 1, "dreadful": -1}, [0.0, 0.5])
    assert rows[0]["accuracy"] == 0.5 and rows[1]["labelled"] == 1 and rows[1]["accuracy"] == 1.0


def test_polarity_gaps_leave_one_out():
    from sentiment.expansion import polarity_gaps, polarity_gaps_loo
    kv = _FakeKV({"good": [1, 0], "great": [0.9, 0.1], "bad": [0, 1], "awful": [0.1, 0.9]})
    seed = {"good": 1, "great": 1, "bad": -1, "awful": -1}
    # with k=1, plain scoring lets "good" match itself (cos = 1); LOO must use "great" instead
    plain = polarity_gaps(["good"], seed, kv, k=1)["good"]
    loo = polarity_gaps_loo(["good"], seed, kv, k=1)["good"]
    import numpy as np
    great = np.array([0.9, 0.1]) / np.linalg.norm([0.9, 0.1])
    awful = np.array([0.1, 0.9]) / np.linalg.norm([0.1, 0.9])
    assert abs(plain - (1.0 - awful[0])) < 1e-6
    assert abs(loo - (great[0] - awful[0])) < 1e-6 and loo < plain


def test_candidate_words_filters():
    from sentiment.expansion import candidate_words
    kv = _FakeKV({"plot": [1, 0], "good": [1, 0], "rare": [0, 1], "well-made": [1, 1], "!": [0, 1]})
    counts = {"plot": 50, "good": 90, "rare": 3, "well-made": 25, "!": 900, "oov": 99}
    assert candidate_words(counts, {"good": 1}, kv, min_count=20) == ["plot", "well-made"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
