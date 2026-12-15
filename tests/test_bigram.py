import numpy as np

from keytremor import bigram, bigrambeam, keys, lm

COUNTS = {"the": 500, "car": 12, "cat": 10, "sat": 40, "dog": 30}


def probs(text, ambiguous=None):
    """(m, 29) character probabilities; at index ambiguous[0], letters ambiguous[1:] share 0.9."""
    p = np.full((len(text), len(lm.CHARS)), 0.1 / (len(lm.CHARS) - 1))
    for i, c in enumerate(text):
        p[i, lm.CHARS.index(c)] = 0.9
    if ambiguous:
        i, *letters = ambiguous
        p[i] = 0.1 / (len(lm.CHARS) - len(letters))
        for c in letters:
            p[i, lm.CHARS.index(c)] = 0.9 / len(letters)
    return p


def test_previous_word_breaks_a_tie_the_unigram_gets_wrong():
    model = lm.build(COUNTS)
    p = probs("the cat sat", ambiguous=(6, "r", "t"))  # "ca?": car is the more frequent word alone
    pairs = bigram.Bigrams({"the": {"cat": 50.0}}, {"the": 50.0}, {"the": 1})
    assert bigrambeam.decode_text(p, model, bigram.Bigrams()) == "the car sat"
    assert bigrambeam.decode_text(p, model, pairs) == "the cat sat"


def test_period_forgets_the_previous_word():
    model = lm.build(COUNTS)
    p = probs("the. cat", ambiguous=(7, "r", "t"))
    pairs = bigram.Bigrams({"the": {"cat": 50.0}}, {"the": 50.0}, {"the": 1})
    assert bigrambeam.decode_text(p, model, pairs) == "the. car"


def test_shipped_pairs_load_and_missing_file_falls_back(tmp_path):
    bi = bigram.default()
    assert bi.total and max(bi.total, key=bi.total.get) in {"of", "in", "the", "and", "to"}
    assert bigram.read(tmp_path / "none.txt").total == {}
    text = "we hold these truths to be self evident, that all men are created equal."
    onehot = np.full((len(text), len(keys.CLASSES)), 0.2 / 30)
    for i, c in enumerate(text):
        onehot[i, keys.CLASS_INDEX[c]] = 0.8
    assert lm.decode(onehot) == lm.decode_unigram(onehot) == text
