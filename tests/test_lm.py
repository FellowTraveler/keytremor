import numpy as np

import build_words
from keytremor import eval as ev
from keytremor import keys, lm


def onehot(text, p=1.0):
    out = np.full((len(text), len(keys.CLASSES)), (1 - p) / (len(keys.CLASSES) - 1))
    for i, c in enumerate(text):
        out[i, keys.CLASS_INDEX[c]] = p
    return out


def test_word_list_is_shipped_and_ranked():
    words = lm.read_words()
    assert len(words) > 10000
    assert max(words, key=words.get) == "the"
    assert all(w.isalpha() and w.islower() for w in words)


def test_backspace_erases_and_enter_types_nothing():
    p = onehot("cat" + keys.BACKSPACE + "r" + keys.ENTER)
    assert lm.surviving(p) == [0, 1, 4]
    assert "".join(c for c, _ in lm.raw_conf(p)) == "car"
    assert lm.decode(p) == ev.apply_keys(p.argmax(axis=1))


def test_clean_input_decodes_exactly_even_unknown_words():
    text = "black quartz, judge my vow. zebras"  # quartz and zebras are not in the list
    p = onehot(text + keys.ENTER, 0.9)
    assert lm.decode(p) == lm.decode_unigram(p) == text


def test_lm_fixes_a_letter_the_classifier_ranked_second():
    text = "she said that the house was quiet"
    p = onehot(text, 0.9)
    i = text.index("house")
    p[i] = 0.0
    p[i, keys.CLASS_INDEX["j"]], p[i, keys.CLASS_INDEX["h"]] = 0.55, 0.45
    assert "".join(c for c, _ in lm.raw_conf(p)).split()[4] == "jouse"
    assert lm.decode(p) == text


def test_one_character_per_surviving_keystroke():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(len(keys.CLASSES)), size=40)
    conf = lm.decode_conf(p)
    assert len(conf) == len(lm.surviving(p))
    assert all(0.0 <= c <= 1.0 for _, c in conf)


def test_eval_uses_the_lm():
    assert ev.lm_decoder() is lm.decode


def test_build_words_strips_gutenberg_boilerplate():
    book = ("licence licence\n*** START OF THE PROJECT GUTENBERG EBOOK X ***\n"
            "Don't stop; the cat, the cat. The CAT!\n*** END OF THE PROJECT GUTENBERG EBOOK X ***\nlicence")
    counts = build_words.count_words([book])
    assert dict(counts) == {"dont": 1, "stop": 1, "the": 3, "cat": 3}
    assert "licence" not in build_words.render(counts + counts + counts)


def test_word_decoder_places_a_space_the_classifier_ranked_second():
    text = "the house was quiet"
    p = onehot(text, 0.9)
    i = text.index(" was")
    p[i] = 0.0
    p[i, keys.CLASS_INDEX["e"]], p[i, keys.CLASS_INDEX[" "]] = 0.6, 0.4
    assert "".join(c for c, _ in lm.raw_conf(p)) == "the houseewas quiet"
    assert lm.decode(p) == text


def test_word_and_char_decoders_agree_on_clean_input():
    text = "it was the best of times, it was the worst of times."
    p = onehot(text + keys.ENTER, 0.9)
    assert lm.decode(p) == lm.decode_chars(p) == text


def test_char_errors_is_levenshtein():
    assert ev.char_errors("kitten", "sitting") == (3, 6)
    assert ev.char_errors("abc", "abc") == (0, 3)
    assert ev.char_errors("", "ab") == (2, 0)
