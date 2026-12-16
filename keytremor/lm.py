"""Language-model decoder: per-keystroke class probabilities → most likely typed text.

A character n-gram (Witten-Bell, order 4) trained on the shipped word list guides a beam search
over the keystrokes; when a word is closed (space, comma, period or end of line) its partial
character score is replaced by a word score: unigram frequency from corpus/words.txt mixed with
the character model, so unknown words are allowed but cost more. The default decoder
(keytremor/bigrambeam.py) also conditions each word on the previous one (corpus/bigrams.txt). The
word list and pairs come from public-domain books (scripts/build_words.py, build_bigrams.py),
never from the typing corpus.

Decoded ⌫ erases the previous keystroke and decoded ⏎ types nothing, both taken from the
classifier's top guess, before the search. Every surviving keystroke yields exactly one
character: the LM can re-rank a key's candidates but never adds or drops keystrokes. Deciding ⌫/⏎
softly is not worth it: given the true ⌫/⏎ positions, character accuracy rises by only 0.3 points
(0.7 with AdaBN) on the 7 gyro sessions.
LM_WEIGHT and UNIFORM were set on simulated classifier noise over corpus text (tests/test_lm.py
checks the clean case only). TEMPERATURE flattens the classifier's probabilities (p^(1/T),
renormalised) before the search only; the confidences decode_conf returns stay the classifier's own.
It stays at 1. Measured on the 7 gyro sessions (leave one session out, rescnn+aug, word-pair
decoder, 10-novel word list): T = 2 lifts character accuracy from 89.2% to 90.4% without AdaBN,
but nothing with AdaBN (91.5% vs 91.4%), and it lets the LM overwrite out-of-list words typed
with 0.98 confidence ("zebras" → "he was"): names and passwords are exactly those words.
LM_WEIGHT = 1.0 does the same and is not used either (leave-one-session-out pick: +0.7 points with
AdaBN and the 2026-12-16 word list, under the noise of 42 lines).

    decode(probas (n, 31)) -> str                       eval.py and live.py use this
        (word-pair decoder, keytremor/bigrambeam.py)
    decode_unigram(probas) -> str                       the word decoder without pairs (wordbeam.py)
    decode_chars(probas) -> str                         the character beam, for comparison
    decode_conf(probas) / raw_conf(probas) -> [(char, classifier probability)]
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from keytremor import keys
from keytremor.paths import REPO

WORDS = REPO / "corpus" / "words.txt"
CHARS = keys.CLASSES[:29]  # a-z, space, period, comma
LETTERS = set(CHARS[:26])
I_BACKSPACE, I_ENTER = keys.CLASS_INDEX[keys.BACKSPACE], keys.CLASS_INDEX[keys.ENTER]
END = "$"  # end of word in the character model
ORDER = 4
P_OOV = 0.05  # probability mass for words not in the list
DELIM_AFTER_WORD = {" ": 0.85, ",": 0.08, ".": 0.07}
P_SPACE_AFTER_PUNCT = 0.95
P_OTHER_DELIM = 0.01  # double space, punctuation after punctuation, delimiter at line start
P_LETTER_AFTER_PUNCT = 0.05
UNIFORM = 0.05  # share of the character model spread evenly: no letter is ever near-impossible
FLOOR = 1e-3  # lowest probability given to any classifier output
BEAM, CANDIDATES, LM_WEIGHT = 64, 10, 0.7
TEMPERATURE = 1.0
WORD_CACHE = 1 << 18  # CharLM.word_logp results kept


class CharLM:
    """Witten-Bell interpolated character n-gram over a–z plus end-of-word, trained on words."""

    def __init__(self, counts: dict[str, int], order: int = ORDER):
        self.order = order
        self.next: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for word, n in counts.items():
            weight = math.sqrt(n)  # flatten Zipf so frequent words don't drown the letters
            seq = "^" * (order - 1) + word + END
            for i in range(order - 1, len(seq)):
                for k in range(order):
                    self.next[seq[i - k:i]][seq[i]] += weight
        self.total = {h: sum(d.values()) for h, d in self.next.items()}
        self.vocab = len(LETTERS) + 1
        self.logp = lru_cache(maxsize=None)(self._logp)
        # the word-pair decoder asks for the same word under every previous word; bounded so a
        # long live session cannot grow it without limit
        self.word_logp = lru_cache(maxsize=WORD_CACHE)(self._word_logp)

    def _prob(self, hist: str, c: str) -> float:
        if hist == "":
            d = self.next.get("", {})
            return (d.get(c, 0.0) + 1.0) / (self.total.get("", 0.0) + self.vocab)
        lower = self._prob(hist[1:], c)
        d = self.next.get(hist)
        if not d:
            return lower
        types = len(d)
        return (d.get(c, 0.0) + types * lower) / (self.total[hist] + types)

    def _logp(self, hist: str, c: str) -> float:
        hist = ("^" * (self.order - 1) + hist)[-(self.order - 1):]
        return math.log((1 - UNIFORM) * self._prob(hist, c) + UNIFORM / self.vocab)

    def _word_logp(self, word: str) -> float:
        return sum(self.logp(word[:i], c) for i, c in enumerate(word + END))


@dataclass
class LM:
    chars: CharLM
    unigram: dict[str, float]  # log probability among listed words

    def word_logp(self, word: str) -> float:
        oov = math.log(P_OOV) + self.chars.word_logp(word)
        if word in self.unigram:
            return float(np.logaddexp(math.log(1 - P_OOV) + self.unigram[word], oov))
        return oov


def read_words(path: Path = WORDS) -> dict[str, int]:
    out = {}
    for line in Path(path).read_text().splitlines():
        if line and not line.startswith("#"):
            word, n = line.split()
            out[word] = int(n)
    return out


def build(counts: dict[str, int]) -> LM:
    total = sum(counts.values())
    return LM(CharLM(counts), {w: math.log(n / total) for w, n in counts.items()})


@lru_cache(maxsize=1)
def default() -> LM:
    return build(read_words())


# ---- keystrokes → character distributions ---------------------------------------------------

def surviving(probas: np.ndarray) -> list[int]:
    """Indices of keystrokes left after applying decoded ⌫ (erase previous) and ⏎ (nothing)."""
    out: list[int] = []
    for i, k in enumerate(np.asarray(probas).argmax(axis=1)):
        if k == I_BACKSPACE:
            if out:
                out.pop()
        elif k != I_ENTER:
            out.append(i)
    return out


def char_probs(probas: np.ndarray) -> np.ndarray:
    """(m, 29) probabilities over the typed characters for the surviving keystrokes."""
    probas = np.asarray(probas, dtype=float)
    p = probas[surviving(probas)][:, :len(CHARS)] if len(probas) else np.zeros((0, len(CHARS)))
    return p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)


def raw_conf(probas: np.ndarray) -> list[tuple[str, float]]:
    """No LM: the classifier's top character per surviving keystroke, with its probability."""
    p = char_probs(probas)
    return [(CHARS[j], float(p[i, j])) for i, j in enumerate(p.argmax(axis=1))]


# ---- beam search ----------------------------------------------------------------------------

@dataclass
class Hyp:
    text: str
    word: str  # current partial word
    emit: float  # sum of log classifier probabilities
    lm: float  # LM log probability of closed words + delimiters
    partial: float  # character-model log probability of the partial word

    @property
    def score(self) -> float:
        return self.emit + LM_WEIGHT * (self.lm + self.partial)


def close_word(lm: LM, h: Hyp) -> float:
    return h.lm + lm.word_logp(h.word) if h.word else h.lm


def extend(lm: LM, h: Hyp, c: str, logp_emit: float) -> Hyp:
    emit = h.emit + logp_emit
    if c in LETTERS:
        bonus = math.log(P_LETTER_AFTER_PUNCT) if h.text[-1:] in (".", ",") else 0.0
        return Hyp(h.text + c, h.word + c, emit, h.lm + bonus, h.partial + lm.chars.logp(h.word, c))
    if h.word:
        trans = DELIM_AFTER_WORD[c]
    elif c == " " and h.text[-1:] in (".", ","):
        trans = P_SPACE_AFTER_PUNCT
    else:
        trans = P_OTHER_DELIM
    return Hyp(h.text + c, "", emit, close_word(lm, h) + math.log(trans), 0.0)


def beam_search(p: np.ndarray, lm: LM, beam: int = BEAM, candidates: int = CANDIDATES) -> str:
    hyps = [Hyp("", "", 0.0, 0.0, 0.0)]
    logp = np.log(np.maximum(p, FLOOR))
    for row in logp:
        best = np.argsort(-row)[:candidates]
        pool: dict[str, Hyp] = {}
        for h in hyps:
            for j in best:
                n = extend(lm, h, CHARS[j], float(row[j]))
                if n.text not in pool or n.score > pool[n.text].score:
                    pool[n.text] = n
        hyps = sorted(pool.values(), key=lambda x: -x.score)[:beam]
    final = max(hyps, key=lambda h: h.emit + LM_WEIGHT * close_word(lm, h))
    return final.text


def decode_conf(probas: np.ndarray, lm: LM | None = None, how: str = "pairs") -> list[tuple[str, float]]:
    """LM-decoded characters, each with the classifier's probability for that character.
    how: "pairs" word-pair decoder (keytremor.bigrambeam), "words" unigram word decoder
    (keytremor.wordbeam), "chars" the character beam. The search sees TEMPERATURE-flattened
    probabilities; the returned confidences are the classifier's own."""
    p = char_probs(probas)
    if not len(p):
        return []
    q = p ** (1.0 / TEMPERATURE)
    q /= q.sum(axis=1, keepdims=True)
    if how == "pairs":
        from keytremor import bigrambeam

        text = bigrambeam.decode_text(q, lm)
    elif how == "words":
        from keytremor import wordbeam

        text = wordbeam.decode_text(q, lm)
    else:
        text = beam_search(q, lm or default())
    return [(c, float(p[i, CHARS.index(c)])) for i, c in enumerate(text)]


def decode(probas: np.ndarray, lm: LM | None = None) -> str:
    """Most likely typed text for one line of keystrokes (eval's LM word accuracy hook)."""
    return "".join(c for c, _ in decode_conf(probas, lm))


def decode_chars(probas: np.ndarray, lm: LM | None = None) -> str:
    """The character beam, kept as a comparison row in the attack report."""
    return "".join(c for c, _ in decode_conf(probas, lm, how="chars"))


def decode_unigram(probas: np.ndarray, lm: LM | None = None) -> str:
    """The word decoder without word pairs, kept as a comparison row in the attack report."""
    return "".join(c for c, _ in decode_conf(probas, lm, how="words"))
