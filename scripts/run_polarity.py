"""Word polarity across domains (proposal, method 5; RQ3).

For every domain, each word's learned polarity is its smoothed log ratio
log P(w|pos) - log P(w|neg) on that domain's own labelled texts (words seen >= 10 times).
IMDB polarity comes from the 20,000 training reviews; each target domain from its
balanced test sample (the same texts the models are evaluated on). Because the target
samples are 10x smaller, a balanced 2,000-review sample of IMDB *test* is added as a
control ("imdb_2k"): same domain, same size as the targets, so its numbers show how
much disagreement and "flipping" sampling noise alone produces.

Flips are only counted for alphabetic words seen >= 20 times in both domains, and a
list of context-dependent adjectives chosen in advance (from the sentiment literature,
not from the data) is reported separately, so the analysis does not rely only on words
that survive the filters.

Outputs:
  results/polarity_stability.csv  - per domain: rank correlation of word polarity with
                                    IMDB, share of strong words that flip sign, and how
                                    well Hu & Liu labels agree with the domain's own data
  results/polarity_flip_table.csv - words strongly polar in IMDB that are strongly polar
                                    the other way in some domain, with their polarity in
                                    every domain, Hu & Liu label and GloVe score
  results/lexicon_word_stability.csv - each Hu & Liu word present in >= 4 domains: in how
                                    many it agrees with / contradicts its lexicon label
  results/context_words.csv       - polarity of pre-chosen context-dependent words
  results/embedding_vs_learned.csv - how well the GloVe (leave-one-out) polarity predicts each
                                    domain's learned polarity, for lexicon and other words

    python scripts/run_polarity.py
"""
import csv
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scipy.stats import spearmanr

from sentiment.data import TARGET_DOMAINS, balanced_sample, load_imdb, load_target, train_val_split
from sentiment.expansion import load_glove, polarity_gaps, polarity_gaps_loo
from sentiment.lexicons import load_hu_liu
from sentiment.polarity import domain_polarity, flips, lexicon_agreement, sign
from sentiment.preprocess import tokenize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
MIN_COUNT = 10
STRONG = 0.7   # |log ratio| >= 0.7 means about 2x more likely in one class
FLIP_MIN_COUNT = 20
_ALPHA = re.compile(r"^[a-z]+(?:[-'][a-z]+)*$")
# chosen before looking at the data: adjectives whose polarity is known to depend on
# context (Turney, 2002; Wilson et al., 2005; Hamilton et al., 2016)
CONTEXT_WORDS = ["unpredictable", "predictable", "long", "short", "small", "big", "cheap",
                 "expensive", "quiet", "loud", "simple", "complex", "hot", "cold", "light",
                 "heavy", "dark", "sharp", "slow", "fast", "funny", "scary", "sweet", "thin"]


def main():
    t0 = time.time()
    hl = load_hu_liu()
    train, _ = train_val_split(load_imdb("train"), n_val=5000, seed=42)
    texts = {"imdb": train, "imdb_2k": balanced_sample(load_imdb("test"), 1000)}
    for d in TARGET_DOMAINS:
        try:
            texts[d] = load_target(d)
        except FileNotFoundError:
            print(f"skip {d}: data not available")
    pol = {d: domain_polarity([tokenize(t) for t, _ in docs], [l for _, l in docs], MIN_COUNT)
           for d, docs in texts.items()}
    print(f"polarities computed in {time.time() - t0:.0f}s: "
          + ", ".join(f"{d}={len(p)} words" for d, p in pol.items()))

    # 1. stability of polarity relative to IMDB, and lexicon agreement, per domain
    stability = []
    for d, p in pol.items():
        row = {"domain": d, "words": len(p)}
        if d != "imdb":
            shared = [w for w in p if w in pol["imdb"]]
            rho, _ = spearmanr([pol["imdb"][w][0] for w in shared], [p[w][0] for w in shared])
            strong = [w for w in shared if abs(pol["imdb"][w][0]) >= STRONG]
            flipped = [w for w in strong if sign(p[w][0], STRONG) == -sign(pol["imdb"][w][0])]
            row.update({"shared_with_imdb": len(shared), "spearman_vs_imdb": rho,
                        "strong_imdb_words_present": len(strong),
                        "strong_flipped": len(flipped) / len(strong) if strong else 0.0})
        a = lexicon_agreement(p, hl)
        a_strong = lexicon_agreement(p, hl, threshold=STRONG)
        row.update({"hu_liu_words_present": a["n_shared"], "hu_liu_agree": a["agree"],
                    "hu_liu_contradict": a["flipped"], "hu_liu_strong_agree": a_strong["agree"],
                    "hu_liu_strong_contradict": a_strong["flipped"],
                    "hu_liu_mean_abs_polarity": a["mean_abs_polarity"]})
        stability.append(row)

    # 2. flip table, with Hu & Liu label and a leave-one-out GloVe score
    pol_f = {d: {w: v for w, v in p.items() if v[1] >= FLIP_MIN_COUNT and _ALPHA.match(w)}
             for d, p in pol.items()}
    all_flips = flips(pol_f, source="imdb", strength=STRONG)
    table = all_flips[:30]
    kv = load_glove()
    glove = {}
    for w, *_ in table:
        if w in kv.key_to_index:
            seed = {k: v for k, v in hl.items() if k != w}   # do not let a word vote for itself
            glove[w] = polarity_gaps([w], seed, kv)[w]
    domains = [d for d in pol if d != "imdb"]

    # 3. lexicon words: in how many domains does the data agree with the label?
    words = []
    for w, lab in hl.items():
        present = {d: pol[d][w][0] for d in pol if d != "imdb_2k" and w in pol[d]}
        if len(present) >= 4:
            agree = sum(1 for v in present.values() if sign(v) == lab)
            words.append({"word": w, "label": "positive" if lab == 1 else "negative",
                          "domains": len(present), "agree": agree, "contradict": len(present) - agree,
                          **{d: round(v, 3) for d, v in present.items()}})
    words.sort(key=lambda r: (-r["contradict"], r["word"]))

    # 4. embedding polarity vs learned polarity (proposal step 5): leave-one-out GloVe score
    #    for every alphabetic word seen in any domain, compared with each domain's own polarity
    vocab = sorted({w for p in pol.values() for w in p if _ALPHA.match(w) and w in kv.key_to_index})
    emb = {}
    for i in range(0, len(vocab), 2000):
        emb.update(polarity_gaps_loo(vocab[i:i + 2000], hl, kv))
    emb_rows = []
    for d, p in pol.items():
        for group, keep in (("lexicon", lambda w: w in hl), ("other", lambda w: w not in hl)):
            ws = [w for w in p if w in emb and keep(w)]
            if len(ws) < 20:
                continue
            rho, _ = spearmanr([emb[w] for w in ws], [p[w][0] for w in ws])
            strong = [w for w in ws if abs(p[w][0]) >= STRONG]
            emb_agree = (sum(1 for w in strong if sign(emb[w]) == sign(p[w][0])) / len(strong)) if strong else None
            row = {"domain": d, "words": group, "n": len(ws), "spearman_glove_vs_learned": rho,
                   "n_strong": len(strong), "glove_sign_agrees_on_strong": emb_agree}
            if group == "lexicon":
                row["hu_liu_sign_agrees_on_strong"] = (sum(1 for w in strong if hl[w] == sign(p[w][0])) / len(strong)
                                                       if strong else None)
            emb_rows.append(row)

    # save
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "polarity_stability.csv"), "w", newline="") as f:
        cols = list(stability[-1])
        w_ = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w_.writeheader()
        for r in stability:
            w_.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    with open(os.path.join(RESULTS, "polarity_flip_table.csv"), "w", newline="", encoding="utf-8") as f:
        f.write("word,hu_liu,glove_score,imdb," + ",".join(domains) + ",largest_flip\n")
        for w, lr, row, best in table:
            lab = {1: "positive", -1: "negative"}.get(hl.get(w), "-")
            g = f"{glove[w]:.3f}" if w in glove else ""
            f.write(f"{w},{lab},{g},{lr:.2f}," + ",".join(f"{row[d]:.2f}" if d in row else ""
                                                         for d in domains) + f",{best:.2f}\n")
    with open(os.path.join(RESULTS, "lexicon_word_stability.csv"), "w", newline="", encoding="utf-8") as f:
        cols = ["word", "label", "domains", "agree", "contradict", *[d for d in pol if d != "imdb_2k"]]
        w_ = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w_.writeheader()
        w_.writerows(words)
    with open(os.path.join(RESULTS, "context_words.csv"), "w", newline="", encoding="utf-8") as f:
        f.write("word,hu_liu," + ",".join(pol) + "\n")
        for w in CONTEXT_WORDS:
            lab = {1: "positive", -1: "negative"}.get(hl.get(w), "-")
            f.write(f"{w},{lab}," + ",".join(f"{pol[d][w][0]:.2f} ({pol[d][w][1]})" if w in pol[d] else ""
                                            for d in pol) + "\n")
    with open(os.path.join(RESULTS, "embedding_vs_learned.csv"), "w", newline="") as f:
        cols = ["domain", "words", "n", "spearman_glove_vs_learned", "n_strong",
                "glove_sign_agrees_on_strong", "hu_liu_sign_agrees_on_strong"]
        w_ = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w_.writeheader()
        for r in emb_rows:
            w_.writerow({k: (f"{v:.4f}" if isinstance(v, float) else ("" if v is None else v))
                         for k, v in r.items()})
    with open(os.path.join(RESULTS, "polarity_summary.json"), "w", newline="\n") as f:
        json.dump({"min_count": MIN_COUNT, "strong_threshold": STRONG, "stability": stability,
                   "n_flip_words": len(all_flips),
                   "n_flip_words_in_imdb_control": sum(1 for r in all_flips if "imdb_2k" in r[2]
                                                       and r[2]["imdb_2k"] * r[1] < 0
                                                       and abs(r[2]["imdb_2k"]) >= STRONG),
                   "lexicon_words_in_4plus_domains": len(words),
                   "lexicon_words_contradicted_somewhere": sum(1 for r in words if r["contradict"] > 0)},
                  f, indent=2)

    for r in stability:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    print("\nflip table (top 30):")
    for w, lr, row, best in table:
        print(f"{w:<13} HL={hl.get(w, 0):+d} glove={glove.get(w, float('nan')):+.3f} imdb={lr:+.2f} "
              + " ".join(f"{d.replace('amazon_', '')}={v:+.2f}" for d, v in row.items()))
    print("\ncontext words (polarity(count)):")
    for w in CONTEXT_WORDS:
        print(f"{w:<13}" + " ".join(f"{d.replace('amazon_', '')}={pol[d][w][0]:+.2f}({pol[d][w][1]})"
                                    for d in pol if w in pol[d]))
    print(f"\n{len(words)} lexicon words in >=4 domains; most contradicted:")
    for r in words[:12]:
        print(r)
    print("\nembedding vs learned:")
    for r in emb_rows:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
