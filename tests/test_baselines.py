#Unit tests for the dictionary, CV folds, scoring, and feature importance
#Run from the repo folder : pytest tests/
#Only uses made-up sentences and toy arrays (no bios, no GPU)
#LLM and DistilBERT scripts aren't tested here (they need Ollama or a GPU)

import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

#scripts/ isn't a package, so add it to the import path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from baselines import SIGNALS, cluster_bootstrap, dict_predict, make_folds, prf
from feature_importance import term_spans
from score_heldout import prf_w


#DICTIONARY -> frozen dictionary should behave exactly as it did when scored on batch 3
@pytest.mark.parametrize("text, signal, expected", [
    ("I offer a sliding scale.", "sliding_scale", 1),
    ("I do not offer a sliding scale.", "sliding_scale", 0),
    ("I don’t offer a sliding scale.", "sliding_scale", 0),        #curly apostrophe still counts as negation
    ("Not accepting couples right now, but I offer a sliding scale.", "sliding_scale", 1),     #negation too far back
    ("LGBTQ+ affirming therapist.", "lgbtq_affirming", 1),
    ("LGBTQ+ affirming therapist.", "trans_specific", 0),              #acronym alone isn't trans
    ("I help adults through life transitions.", "trans_specific", 0),  #look-alike word
    ("I welcome clients of every gender.", "trans_specific", 0),       #known gap (no welcome-list pattern)
], ids=["keyword", "negation", "curly-apostrophe", "negation-window", "acronym-lgbtq", "acronym-not-trans",
        "life-transitions", "welcome-list-gap"])
def test_dictionary(text, signal, expected):
    assert dict_predict(text)[signal] == expected


#codebook rule: trans = 1 means LGBTQ = 1
def test_trans_sets_lgbtq():
    out = dict_predict("I provide gender-affirming care.")
    assert out["trans_specific"] == 1 and out["lgbtq_affirming"] == 1


#missing text -> all 0 instead of an error
def test_missing_text():
    assert dict_predict(None) == {s: 0 for s in SIGNALS}


#FOLDS -> toy data: 120 bios in 40 provider groups of 3
def toy_folds(seed=2026):
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(40), 3)
    y = rng.integers(0, 2, len(groups))
    return groups, make_folds(y, groups, 5, seed)


#no provider group in both training and testing (no leakage)
def test_folds_keep_groups_together():
    groups, folds = toy_folds()
    for train, test in folds:
        assert not set(groups[train]) & set(groups[test])


#every bio is tested exactly once
def test_every_bio_tested_once():
    groups, folds = toy_folds()
    tested = np.sort(np.concatenate([test for _, test in folds]))
    assert np.array_equal(tested, np.arange(len(groups)))


#same seed -> same folds (reproducible runs)
def test_folds_reproducible():
    _, a = toy_folds(2026)
    _, b = toy_folds(2026)
    assert all(np.array_equal(ta, tb) for (_, ta), (_, tb) in zip(a, b))


#SCORING
#hand-worked example: 1 true positive, 1 false positive, 1 miss -> P = R = F1 = 0.5
def test_prf_hand_example():
    p, r, f1 = prf(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0]))
    assert (p, r, f1) == pytest.approx((0.5, 0.5, 0.5))


#weights all 1 -> weighted scores match the plain ones
def test_prf_w_equal_weights_matches_prf():
    rng = np.random.default_rng(1)
    y, p = rng.integers(0, 2, 200), rng.integers(0, 2, 200)
    assert prf_w(y, p, np.ones(200)) == pytest.approx(prf(y, p))


#a heavier false positive lowers precision but not recall (why the pool weights matter)
def test_prf_w_heavy_false_positive():
    y, p = np.array([1, 1, 0, 0]), np.array([1, 1, 1, 0])
    p_equal, r_equal, _ = prf_w(y, p, np.array([1, 1, 1, 1]))
    p_heavy, r_heavy, _ = prf_w(y, p, np.array([1, 1, 10, 1]))
    assert p_equal == pytest.approx(2 / 3) and p_heavy == pytest.approx(2 / 12)
    assert r_equal == r_heavy == 1.0


#bootstrap -> 2 x 4 array (lower/upper for 3 signals + macro), each interval contains the actual score
def test_cluster_bootstrap_bounds():
    rng = np.random.default_rng(2)
    groups = np.repeat(np.arange(60), 2)
    Y = rng.integers(0, 2, (120, 3))
    P = np.where(rng.random((120, 3)) < 0.8, Y, 1 - Y)     #about 80% right
    ci = cluster_bootstrap(Y, P, groups, 300, 2026)
    point = [prf(Y[:, j], P[:, j])[2] for j in range(3)]
    point.append(np.mean(point))
    assert ci.shape == (2, 4)
    assert np.all(ci[0] <= np.array(point)) and np.all(np.array(point) <= ci[1])


#FEATURE IMPORTANCE -> term_spans has to split text the same way as the TF-IDF vectorizer
def test_term_spans_match_vectorizer():
    text = "I welcome clients of every gender, and I offer a sliding-scale fee."
    analyzer = TfidfVectorizer(ngram_range=(1, 2)).build_analyzer()
    assert {t for t, _, _ in term_spans(text)} == set(analyzer(text))


#each single word's start/end points back to that word in the text
def test_term_spans_positions():
    text = "Sliding scale available for students."
    for t, a, b in term_spans(text):
        if " " not in t:
            assert text[a:b].lower() == t